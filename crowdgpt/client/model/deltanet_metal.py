"""Custom Metal Gated DeltaNet kernels for Apple Silicon MPS (fp32, chunk_size=64, head_dim=96).

Exact fp32 counterpart of ``_v17_GatedDeltaNetAttention``'s chunkwise WY recurrence on MPS:
  - Fuses Q/K L2-normalization, logsigmoid/sigmoid gating, chunk prefix-sums, and output
    RMSNorm * SiLU(g) directly on the fused ``[B, T, 4*H*D]`` QKVG and ``[B, T, 2*H]`` AB
    projections (avoiding 5 transpose+contiguous copies and the saved 192 MiB QKVG buffer).
  - Runs the 64x64 unit-lower-triangular WY inverse via block-recursive Schur complement in
    threadgroup memory using ``simdgroup_matrix<float, 8, 8>`` (5 barriers).
  - Keeps the ``96 x 96`` recurrent state resident in ``BV=16`` register slices across all
    chunks in forward and reverse passes, fusing ``o_state = q_sc @ S`` and ``u_adj = u - w @ S``.
  - Exposed via ``torch.library.custom_op`` so ``torch.compile`` keeps one graph per block
    with zero graph breaks (cutting cold compile time from ~26 s to ~1.6 s on M1 Max).

Measured on M1 Max (bs=2, sl=4096, 16 heads, head_dim=96, fp32):
  - Cuts saved activations per DeltaNet block by ~500 MiB (-6.0 GiB across 12 layers).
  - Cuts uncheckpointed DeltaNet block time from ~301 ms to ~262 ms.
  - Full 661M audit vs pure-PyTorch DeltaNet: loss rel ~1.4e-7, 286/286 grads pass (max abs ~5e-7).

Disable via ``CROWDGPT_GDN_METAL=0`` to force the pure-PyTorch path on MPS.
"""
import logging
import os
import torch

log = logging.getLogger("client")

_GDN_METAL_SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef simdgroup_matrix<float, 8, 8> M8;

constant constexpr uint C = __C__u;        // 64
constant constexpr uint D = __D__u;        // 96
constant constexpr uint N = __N__u;        // T / 64
constant constexpr uint H = __H__u;        // num_heads
constant constexpr uint HD_TOT = H * D;
constant constexpr uint BV = 16;
constant constexpr uint NV = D / BV;       // 6 slices of 16 cols -> 6 M8 regs/thread
constant constexpr uint CP = C + 4;        // 68 (padding avoids bank conflicts)
constant constexpr uint DP = D + 4;        // 100
constant constexpr uint BVP = BV + 4;      // 20

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_in_prep(
    device const float* qkvg,
    device const float* ab,
    device float* q_n,
    device float* k_n,
    device float* v_c,
    device float* g_c,
    device float* a_c,
    device float* rhs_w,
    device float* rhs_u,
    device float* k_end,
    device float* q_sc,
    device float* g_cum,
    device float* bt_out,
    device float* dec_out,
    device float* q_inv_out,
    device float* k_inv_out,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint t = c * C + tid;
    uint T_tot = N * C;
    uint tok = b * T_tot + t;

    uint ab_base = tok * (2 * H);
    float av = ab[ab_base + h];
    float bv_raw = ab[ab_base + H + h];
    a_c[tg * C + tid] = av;
    float la = (av >= 0.0f) ? (-log(1.0f + exp(-av))) : (av - log(1.0f + exp(av)));
    la = max(la, -8.0f);
    float bv = 1.0f / (1.0f + exp(-bv_raw));
    bt_out[tg * C + tid] = bv;

    float p = simd_prefix_inclusive_sum(la);
    G[tid] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_val = (tid >= 32) ? (p + G[31]) : p;
    G[tid] = g_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    g_cum[tg * C + tid] = g_val;
    float g_end_val = G[C - 1];
    if (tid == 0) dec_out[tg] = exp(g_end_val);

    float g_exp = exp(g_val);
    float k_end_e = exp(clamp(g_end_val - g_val, -20.0f, 20.0f));
    float bt_gexp = bv * g_exp;

    uint tok_off = tok * (4 * HD_TOT) + h * D;
    uint dst_off = (tg * C + tid) * D;

    float qsq = 0.0f, ksq = 0.0f;
    for (uint d = 0; d < D; d += 4) {
        float4 q4 = ((device const float4*)(qkvg + tok_off + d))[0];
        float4 k4 = ((device const float4*)(qkvg + tok_off + HD_TOT + d))[0];
        qsq += dot(q4, q4);
        ksq += dot(k4, k4);
    }
    float q_inv = 1.0f / max(sqrt(qsq), 1e-6f);
    float k_inv = 1.0f / max(sqrt(ksq), 1e-6f);
    q_inv_out[tg * C + tid] = q_inv;
    k_inv_out[tg * C + tid] = k_inv;

    for (uint d = 0; d < D; d += 4) {
        float4 q4 = ((device const float4*)(qkvg + tok_off + d))[0] * q_inv;
        float4 k4 = ((device const float4*)(qkvg + tok_off + HD_TOT + d))[0] * k_inv;
        float4 v4 = ((device const float4*)(qkvg + tok_off + 2 * HD_TOT + d))[0];
        float4 g4 = ((device const float4*)(qkvg + tok_off + 3 * HD_TOT + d))[0];
        ((device float4*)(q_n + dst_off + d))[0] = q4;
        ((device float4*)(k_n + dst_off + d))[0] = k4;
        ((device float4*)(v_c + dst_off + d))[0] = v4;
        ((device float4*)(g_c + dst_off + d))[0] = g4;
        ((device float4*)(q_sc + dst_off + d))[0] = q4 * g_exp;
        ((device float4*)(rhs_w + dst_off + d))[0] = k4 * bt_gexp;
        ((device float4*)(rhs_u + dst_off + d))[0] = v4 * bv;
        ((device float4*)(k_end + dst_off + d))[0] = k4 * k_end_e;
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_recompute_qk_scaled(
    device const float* q_n,
    device const float* k_n,
    device const float* g_cum,
    device float* q_sc,
    device float* k_end,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    float gv = g_cum[tg * C + tid];
    G[tid] = gv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_exp = exp(gv);
    float ke_exp = exp(clamp(G[C - 1] - gv, -20.0f, 20.0f));
    uint off = (tg * C + tid) * D;
    for (uint d = 0; d < D; d += 4) {
        ((device float4*)(q_sc + off + d))[0] = ((device const float4*)(q_n + off + d))[0] * g_exp;
        ((device float4*)(k_end + off + d))[0] = ((device const float4*)(k_n + off + d))[0] * ke_exp;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_wy_inv_fast(
    device const float* kk,
    device const float* g_cum,
    device const float* bt,
    device float* a_inv,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float A[C][CP];
    threadgroup float Tmp[32][36];
    threadgroup float G[C];
    threadgroup float B[C];

    uint base_1d = tg * C;
    uint base_2d = tg * C * C;
    if (tid < C) {
        G[tid] = g_cum[base_1d + tid];
        B[tid] = bt[base_1d + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < C * C; idx += 256) {
        uint i = idx / C;
        uint j = idx % C;
        float val = 0.0f;
        if (i == j) val = 1.0f;
        else if (j < i) {
            float gd = clamp(G[i] - G[j], -20.0f, 20.0f);
            val = B[i] * exp(gd) * kk[base_2d + idx];
        }
        A[i][j] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid / 32;
    uint lane = tid % 32;

    if (sg < 4) {
        uint b0 = sg * 16;
        for (uint i = 1; i < 16; i++) {
            float sum = 0.0f;
            if (lane < i) {
                sum = A[b0 + i][b0 + lane];
                for (uint m = lane + 1; m < i; m++) {
                    sum = fma(A[b0 + i][b0 + m], A[b0 + m][b0 + lane], sum);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) A[b0 + i][b0 + lane] = -sum;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint half_id = sg / 4, tile = sg % 4;
        uint tr = (tile / 2) * 8, tc = (tile % 2) * 8;
        uint r0 = half_id * 32 + 16, c0 = half_id * 32;
        M8 Acc(0);
        for (uint k = 0; k < 16; k += 8) {
            M8 I1, L21;
            simdgroup_load(I1, &A[r0 + tr][r0 + k], CP);
            simdgroup_load(L21, &A[r0 + k][c0 + tc], CP);
            simdgroup_multiply_accumulate(Acc, I1, L21, Acc);
        }
        simdgroup_store(Acc, &Tmp[half_id * 16 + tr][tc], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint half_id = sg / 4, tile = sg % 4;
        uint tr = (tile / 2) * 8, tc = (tile % 2) * 8;
        uint r0 = half_id * 32 + 16, c0 = half_id * 32;
        M8 Acc(0);
        for (uint k = 0; k < 16; k += 8) {
            M8 T8, I0;
            simdgroup_load(T8, &Tmp[half_id * 16 + tr][k], 36);
            simdgroup_load(I0, &A[c0 + k][c0 + tc], CP);
            simdgroup_multiply_accumulate(Acc, T8, I0, Acc);
        }
        thread auto& e = Acc.thread_elements(); e[0] = -e[0]; e[1] = -e[1];
        simdgroup_store(Acc, &A[r0 + tr][c0 + tc], CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint tr = (sg / 2) * 8, tc0 = (sg % 2) * 16;
        M8 Acc0(0), Acc1(0);
        for (uint k = 0; k < 32; k += 8) {
            M8 Ib, L0, L1;
            simdgroup_load(Ib, &A[32 + tr][32 + k], CP);
            simdgroup_load(L0, &A[32 + k][tc0], CP);
            simdgroup_load(L1, &A[32 + k][tc0 + 8], CP);
            simdgroup_multiply_accumulate(Acc0, Ib, L0, Acc0);
            simdgroup_multiply_accumulate(Acc1, Ib, L1, Acc1);
        }
        simdgroup_store(Acc0, &Tmp[tr][tc0], 36);
        simdgroup_store(Acc1, &Tmp[tr][tc0 + 8], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint tr = (sg / 2) * 8, tc0 = (sg % 2) * 16;
        M8 Acc0(0), Acc1(0);
        for (uint k = 0; k < 32; k += 8) {
            M8 T8, It0, It1;
            simdgroup_load(T8, &Tmp[tr][k], 36);
            simdgroup_load(It0, &A[k][tc0], CP);
            simdgroup_load(It1, &A[k][tc0 + 8], CP);
            simdgroup_multiply_accumulate(Acc0, T8, It0, Acc0);
            simdgroup_multiply_accumulate(Acc1, T8, It1, Acc1);
        }
        thread auto& e0 = Acc0.thread_elements(); e0[0] = -e0[0]; e0[1] = -e0[1];
        thread auto& e1 = Acc1.thread_elements(); e1[0] = -e1[0]; e1[1] = -e1[1];
        simdgroup_store(Acc0, &A[32 + tr][tc0], CP);
        simdgroup_store(Acc1, &A[32 + tr][tc0 + 8], CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < C * C; idx += 256) {
        a_inv[base_2d + idx] = A[idx / C][idx % C];
    }
}

// BV=16 (NV=6 -> 6 M8 regs/thread; U_s stays in SRAM -> zero u_adj DRAM re-read).
// SRAM: S_s[96][20] (7,680 B) + W_s[32][100] (12,800 B) + U_s[64][20] (5,120 B) = 25,600 B < 32 KiB.
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_state_fwd_bv16(
    device const float* w_all,
    device const float* u_all,
    device const float* k_end_all,
    device const float* q_sc_all,
    device const float* dec_all,
    device float* S_hist,
    device float* u_adj_all,
    device float* o_state_all,
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]])
{
    threadgroup float S_s[D][BVP];
    threadgroup float W_s[32][DP];
    threadgroup float U_s[C][BVP];

    uint bh = tg / NV;
    uint vb = tg % NV;
    uint v0 = vb * BV;
    uint sg = ltid / 32;
    uint r_base = sg * 24;

    M8 S_reg[3][2];
    for (uint ri = 0; ri < 3; ri++) { S_reg[ri][0] = M8(0); S_reg[ri][1] = M8(0); }

    uint r_sg = sg * 8;
    for (uint c = 0; c < N; c++) {
        uint cd_off = ((bh * N + c) * C) * D;
        uint dd_off = ((bh * N + c) * D) * D;

        for (uint ri = 0; ri < 3; ri++) {
            uint r = r_base + ri * 8;
            simdgroup_store(S_reg[ri][0], S_hist + dd_off + r * D + v0, D);
            simdgroup_store(S_reg[ri][1], S_hist + dd_off + r * D + v0 + 8, D);
            simdgroup_store(S_reg[ri][0], &S_s[r][0], BVP);
            simdgroup_store(S_reg[ri][1], &S_s[r][8], BVP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row0 = 0; row0 < C; row0 += 32) {
            for (uint idx = ltid; idx < 32 * (D / 4); idx += 128) {
                uint r = idx / (D / 4), c4 = idx % (D / 4);
                ((threadgroup float4*)&W_s[r][c4 * 4])[0] =
                    ((device const float4*)(w_all + cd_off + (row0 + r) * D))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            M8 WS0(0), WS1(0);
            for (uint k = 0; k < D; k += 8) {
                M8 W8, S0, S1;
                simdgroup_load(W8, &W_s[r_sg][k], DP);
                simdgroup_load(S0, &S_s[k][0], BVP);
                simdgroup_load(S1, &S_s[k][8], BVP);
                simdgroup_multiply_accumulate(WS0, W8, S0, WS0);
                simdgroup_multiply_accumulate(WS1, W8, S1, WS1);
            }
            M8 U0, U1;
            simdgroup_load(U0, u_all + cd_off + (row0 + r_sg) * D + v0, D);
            simdgroup_load(U1, u_all + cd_off + (row0 + r_sg) * D + v0 + 8, D);
            thread auto& ue0 = U0.thread_elements(); thread auto& we0 = WS0.thread_elements();
            thread auto& ue1 = U1.thread_elements(); thread auto& we1 = WS1.thread_elements();
            ue0[0] -= we0[0]; ue0[1] -= we0[1]; ue1[0] -= we1[0]; ue1[1] -= we1[1];
            simdgroup_store(U0, &U_s[row0 + r_sg][0], BVP);
            simdgroup_store(U1, &U_s[row0 + r_sg][8], BVP);
            simdgroup_store(U0, u_adj_all + cd_off + (row0 + r_sg) * D + v0, D);
            simdgroup_store(U1, u_adj_all + cd_off + (row0 + r_sg) * D + v0 + 8, D);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = ltid; idx < 32 * (D / 4); idx += 128) {
                uint r = idx / (D / 4), c4 = idx % (D / 4);
                ((threadgroup float4*)&W_s[r][c4 * 4])[0] =
                    ((device const float4*)(q_sc_all + cd_off + (row0 + r) * D))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            M8 OS0(0), OS1(0);
            for (uint k = 0; k < D; k += 8) {
                M8 Q8, S0, S1;
                simdgroup_load(Q8, &W_s[r_sg][k], DP);
                simdgroup_load(S0, &S_s[k][0], BVP);
                simdgroup_load(S1, &S_s[k][8], BVP);
                simdgroup_multiply_accumulate(OS0, Q8, S0, OS0);
                simdgroup_multiply_accumulate(OS1, Q8, S1, OS1);
            }
            simdgroup_store(OS0, o_state_all + cd_off + (row0 + r_sg) * D + v0, D);
            simdgroup_store(OS1, o_state_all + cd_off + (row0 + r_sg) * D + v0 + 8, D);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float dec = dec_all[bh * N + c];
        for (uint ri = 0; ri < 3; ri++) {
            thread auto& s0 = S_reg[ri][0].thread_elements();
            thread auto& s1 = S_reg[ri][1].thread_elements();
            s0[0] *= dec; s0[1] *= dec; s1[0] *= dec; s1[1] *= dec;
        }

        for (uint row0 = 0; row0 < C; row0 += 32) {
            for (uint idx = ltid; idx < 32 * (D / 4); idx += 128) {
                uint r = idx / (D / 4), c4 = idx % (D / 4);
                ((threadgroup float4*)&W_s[r][c4 * 4])[0] =
                    ((device const float4*)(k_end_all + cd_off + (row0 + r) * D))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint m = 0; m < 32; m += 8) {
                M8 U0, U1;
                simdgroup_load(U0, &U_s[row0 + m][0], BVP);
                simdgroup_load(U1, &U_s[row0 + m][8], BVP);
                for (uint ri = 0; ri < 3; ri++) {
                    M8 KT;
                    simdgroup_load(KT, &W_s[m][r_base + ri * 8], DP, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_reg[ri][0], KT, U0, S_reg[ri][0]);
                    simdgroup_multiply_accumulate(S_reg[ri][1], KT, U1, S_reg[ri][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_state_bwd_bv16(
    device const float* w_all,
    device const float* k_end_all,
    device const float* dec_all,
    device const float* dS_from_o,
    device const float* du_from_o,
    device float* dS_hist,
    device float* du_adj_all,
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]])
{
    threadgroup float S_s[D][BVP];
    threadgroup float W_s[32][DP];
    threadgroup float U_s[C][BVP];

    uint bh = tg / NV;
    uint vb = tg % NV;
    uint v0 = vb * BV;
    uint sg = ltid / 32;
    uint r_base = sg * 24;

    M8 dS_reg[3][2];
    for (uint ri = 0; ri < 3; ri++) { dS_reg[ri][0] = M8(0); dS_reg[ri][1] = M8(0); }

    uint r_sg = sg * 8;
    for (int ci_loop = int(N) - 1; ci_loop >= 0; ci_loop--) {
        uint c = uint(ci_loop);
        uint cd_off = ((bh * N + c) * C) * D;
        uint dd_off = ((bh * N + c) * D) * D;

        for (uint ri = 0; ri < 3; ri++) {
            uint r = r_base + ri * 8;
            simdgroup_store(dS_reg[ri][0], dS_hist + dd_off + r * D + v0, D);
            simdgroup_store(dS_reg[ri][1], dS_hist + dd_off + r * D + v0 + 8, D);
            simdgroup_store(dS_reg[ri][0], &S_s[r][0], BVP);
            simdgroup_store(dS_reg[ri][1], &S_s[r][8], BVP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row0 = 0; row0 < C; row0 += 32) {
            for (uint idx = ltid; idx < 32 * (D / 4); idx += 128) {
                uint r = idx / (D / 4), c4 = idx % (D / 4);
                ((threadgroup float4*)&W_s[r][c4 * 4])[0] =
                    ((device const float4*)(k_end_all + cd_off + (row0 + r) * D))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            M8 KD0, KD1;
            simdgroup_load(KD0, du_from_o + cd_off + (row0 + r_sg) * D + v0, D);
            simdgroup_load(KD1, du_from_o + cd_off + (row0 + r_sg) * D + v0 + 8, D);
            for (uint k = 0; k < D; k += 8) {
                M8 K8, S0, S1;
                simdgroup_load(K8, &W_s[r_sg][k], DP);
                simdgroup_load(S0, &S_s[k][0], BVP);
                simdgroup_load(S1, &S_s[k][8], BVP);
                simdgroup_multiply_accumulate(KD0, K8, S0, KD0);
                simdgroup_multiply_accumulate(KD1, K8, S1, KD1);
            }
            simdgroup_store(KD0, &U_s[row0 + r_sg][0], BVP);
            simdgroup_store(KD1, &U_s[row0 + r_sg][8], BVP);
            simdgroup_store(KD0, du_adj_all + cd_off + (row0 + r_sg) * D + v0, D);
            simdgroup_store(KD1, du_adj_all + cd_off + (row0 + r_sg) * D + v0 + 8, D);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float dec = dec_all[bh * N + c];
        for (uint ri = 0; ri < 3; ri++) {
            uint r = r_base + ri * 8;
            M8 O0, O1;
            simdgroup_load(O0, dS_from_o + dd_off + r * D + v0, D);
            simdgroup_load(O1, dS_from_o + dd_off + r * D + v0 + 8, D);
            thread auto& s0 = dS_reg[ri][0].thread_elements(); thread auto& o0 = O0.thread_elements();
            thread auto& s1 = dS_reg[ri][1].thread_elements(); thread auto& o1 = O1.thread_elements();
            s0[0] = fma(s0[0], dec, o0[0]); s0[1] = fma(s0[1], dec, o0[1]);
            s1[0] = fma(s1[0], dec, o1[0]); s1[1] = fma(s1[1], dec, o1[1]);
        }

        for (uint row0 = 0; row0 < C; row0 += 32) {
            for (uint idx = ltid; idx < 32 * (D / 4); idx += 128) {
                uint r = idx / (D / 4), c4 = idx % (D / 4);
                ((threadgroup float4*)&W_s[r][c4 * 4])[0] =
                    ((device const float4*)(w_all + cd_off + (row0 + r) * D))[c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint m = 0; m < 32; m += 8) {
                M8 U0, U1;
                simdgroup_load(U0, &U_s[row0 + m][0], BVP);
                simdgroup_load(U1, &U_s[row0 + m][8], BVP);
                thread auto& u0 = U0.thread_elements(); u0[0] = -u0[0]; u0[1] = -u0[1];
                thread auto& u1 = U1.thread_elements(); u1[0] = -u1[0]; u1[1] = -u1[1];
                for (uint ri = 0; ri < 3; ri++) {
                    M8 WT;
                    simdgroup_load(WT, &W_s[m][r_base + ri * 8], DP, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(dS_reg[ri][0], WT, U0, dS_reg[ri][0]);
                    simdgroup_multiply_accumulate(dS_reg[ri][1], WT, U1, dS_reg[ri][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_apply_causal_decay(
    device float* qk,
    device const float* g_cum,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = tg * C * C;
    for (uint idx = tid; idx < C * C; idx += 256) {
        uint i = idx / C, j = idx % C;
        if (j <= i) {
            qk[base + idx] *= exp(clamp(G[i] - G[j], -20.0f, 20.0f));
        } else {
            qk[base + idx] = 0.0f;
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_bwd_qk_elem(
    device const float* qk_raw,
    device const float* dM_qk,
    device const float* g_cum,
    device float* M_qk,
    device float* dqk_raw,
    device float* dG_qk,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float M_dg[C][CP];
    G[tid] = g_cum[tg * C + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = tg * C * C;
    float g_j = G[tid];
    for (uint i = 0; i < C; i++) {
        uint idx = base + i * C + tid;
        if (tid <= i) {
            float raw_d = G[i] - g_j;
            float e = exp(clamp(raw_d, -20.0f, 20.0f));
            float qv = qk_raw[idx] * e;
            float dv = dM_qk[idx];
            M_qk[idx] = qv;
            dqk_raw[idx] = dv * e;
            M_dg[i][tid] = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
        } else {
            M_qk[idx] = 0.0f; dqk_raw[idx] = 0.0f; M_dg[i][tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rs = 0.0f, cs_v = 0.0f;
    for (uint k = 0; k <= tid; k++) rs += M_dg[tid][k];
    for (uint k = tid; k < C; k++) cs_v += M_dg[k][tid];
    dG_qk[tg * C + tid] = rs - cs_v;
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_bwd_wy_elem(
    device const float* dA_raw,
    device const float* kk,
    device const float* g_cum,
    device const float* bt,
    device float* dkk_sym,
    device float* dbt_A,
    device float* dG_A,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float B[C];
    threadgroup float M[C][CP];

    G[tid] = g_cum[tg * C + tid];
    B[tid] = bt[tg * C + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = tg * C * C;
    float g_j = G[tid];
    for (uint i = 0; i < C; i++) {
        uint idx = base + i * C + tid;
        if (tid < i) {
            float raw_d = G[i] - g_j;
            float e = exp(clamp(raw_d, -20.0f, 20.0f));
            float da = -dA_raw[idx];
            float kv = kk[idx];
            float da_e = da * e;
            float dkk_v = da_e * B[i];
            dkk_sym[idx] = dkk_v;
            dkk_sym[base + tid * C + i] = dkk_v;
            M[i][tid] = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
            M[tid][i] = da_e * kv;
        } else if (tid == i) {
            dkk_sym[idx] = 0.0f;
            M[i][tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b_acc = 0.0f;
    for (uint j = 0; j < tid; j++) b_acc += M[j][tid];
    dbt_A[tg * C + tid] = b_acc;

    float rs = 0.0f, cs_v = 0.0f;
    for (uint k = 0; k < tid; k++) rs += M[tid][k];
    for (uint k = tid + 1; k < C; k++) cs_v += M[k][tid];
    dG_A[tg * C + tid] = rs - cs_v;
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_out_fuse(
    device const float* o_state,
    device const float* o_local,
    device const float* g_c,
    device const float* o_norm_w,
    device float* o_sum_out,
    device float* o_rstd_out,
    device float* y_out,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint t = c * C + tid;
    uint T_tot = N * C;

    uint c_off = (tg * C + tid) * D;
    uint bt_off = ((b * T_tot + t) * H + h) * D;

    float sq = 0.0f;
    for (uint d = 0; d < D; d += 4) {
        float4 os = ((device const float4*)(o_state + c_off + d))[0]
                  + ((device const float4*)(o_local + c_off + d))[0];
        ((device float4*)(o_sum_out + c_off + d))[0] = os;
        sq += dot(os, os);
    }
    float rstd = rsqrt(sq / float(D) + 1e-6f);
    o_rstd_out[tg * C + tid] = rstd;

    for (uint d = 0; d < D; d += 4) {
        float4 os = ((device const float4*)(o_sum_out + c_off + d))[0];
        float4 w4 = ((device const float4*)(o_norm_w + d))[0];
        float4 g4 = ((device const float4*)(g_c + c_off + d))[0];
        float4 sg = g4 / (1.0f + exp(-g4));
        ((device float4*)(y_out + bt_off + d))[0] = (os * rstd * w4) * sg;
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_out_bwd(
    device const float* dy,
    device const float* o_sum,
    device const float* o_rstd,
    device const float* g_c,
    device const float* o_norm_w,
    device float* do_out,
    device float* dqkvg,
    device float* dw_part,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float W_acc[C][DP];
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint t = c * C + tid;
    uint T_tot = N * C;
    uint tok = b * T_tot + t;

    uint c_off = (tg * C + tid) * D;
    uint bt_off = (tok * H + h) * D;
    uint dg_off = tok * (4 * HD_TOT) + 3 * HD_TOT + h * D;
    float rstd = o_rstd[tg * C + tid];

    float dot_val = 0.0f;
    for (uint d = 0; d < D; d += 4) {
        float4 dy4 = ((device const float4*)(dy + bt_off + d))[0];
        float4 os4 = ((device const float4*)(o_sum + c_off + d))[0];
        float4 w4  = ((device const float4*)(o_norm_w + d))[0];
        float4 g4  = ((device const float4*)(g_c + c_off + d))[0];
        float4 sig = 1.0f / (1.0f + exp(-g4));
        float4 sg  = g4 * sig;
        float4 dsg = sig * (1.0f + g4 * (1.0f - sig));
        float4 norm4 = os4 * rstd;
        ((device float4*)(dqkvg + dg_off + d))[0] = dy4 * (norm4 * w4) * dsg;
        ((threadgroup float4*)&W_acc[tid][d])[0] = dy4 * sg * norm4;
        dot_val += dot(dy4 * sg * w4, os4);
    }
    float coeff = (dot_val * rstd * rstd * rstd) / float(D);

    for (uint d = 0; d < D; d += 4) {
        float4 dy4 = ((device const float4*)(dy + bt_off + d))[0];
        float4 os4 = ((device const float4*)(o_sum + c_off + d))[0];
        float4 w4  = ((device const float4*)(o_norm_w + d))[0];
        float4 g4  = ((device const float4*)(g_c + c_off + d))[0];
        float4 sg  = g4 / (1.0f + exp(-g4));
        ((device float4*)(do_out + c_off + d))[0] = dy4 * sg * w4 * rstd - os4 * coeff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < D; d += 64) {
        float s = 0.0f;
        for (uint r = 0; r < C; r++) s += W_acc[r][d];
        dw_part[tg * D + d] = s;
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_in_bwd(
    device const float* dq_in,
    device const float* dk_in,
    device const float* drhs_w,
    device const float* drhs_u,
    device const float* dk_end,
    device const float* dq_sc,
    device const float* q_n,
    device const float* k_n,
    device const float* v_c,
    device const float* q_inv,
    device const float* k_inv,
    device const float* g_cum,
    device const float* bt,
    device const float* a_c,
    device const float* dG_qk,
    device const float* dG_A,
    device const float* dbt_A,
    device const float* d_dec,
    device float* dqkvg,
    device float* dab,
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float DG[C];
    threadgroup float DKEND_G[C];

    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint t = c * C + tid;
    uint T_tot = N * C;
    uint tok = b * T_tot + t;

    uint id1 = tg * C + tid;
    uint c_off = id1 * D;
    uint tok_off = tok * (4 * HD_TOT) + h * D;

    float gv = g_cum[id1];
    float bv = bt[id1];
    G[tid] = gv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_end = G[C - 1];
    float g_exp = exp(gv);
    float ge_raw = g_end - gv;
    float ke_exp = exp(clamp(ge_raw, -20.0f, 20.0f));
    float ke_in = (ge_raw > -20.0f && ge_raw < 20.0f) ? 1.0f : 0.0f;

    float q_i = q_inv[id1];
    float k_i = k_inv[id1];
    float bt_gexp = bv * g_exp;

    float dG_qsc = 0.0f, dG_rw = 0.0f, dG_ke = 0.0f;
    float dbt_rw = 0.0f, dbt_ru = 0.0f;
    float dq_dot_q = 0.0f, dk_dot_k = 0.0f;

    for (uint d = 0; d < D; d += 4) {
        float4 q4 = ((device const float4*)(q_n + c_off + d))[0];
        float4 k4 = ((device const float4*)(k_n + c_off + d))[0];
        float4 v4 = ((device const float4*)(v_c + c_off + d))[0];
        float4 dqs = ((device const float4*)(dq_sc + c_off + d))[0];
        float4 drw = ((device const float4*)(drhs_w + c_off + d))[0];
        float4 dru = ((device const float4*)(drhs_u + c_off + d))[0];
        float4 dke = ((device const float4*)(dk_end + c_off + d))[0];
        float4 dq_t = ((device const float4*)(dq_in + c_off + d))[0] + dqs * g_exp;
        float4 dk_t = ((device const float4*)(dk_in + c_off + d))[0] + dke * ke_exp + drw * bt_gexp;

        dG_qsc += dot(dqs, q4 * g_exp);
        dG_rw  += dot(drw, k4 * bt_gexp);
        dG_ke  += dot(dke, k4 * ke_exp) * ke_in;
        dbt_rw += dot(drw, k4 * g_exp);
        dbt_ru += dot(dru, v4);
        dq_dot_q += dot(dq_t, q4);
        dk_dot_k += dot(dk_t, k4);
    }

    float q_proj = (q_i < 9.99999e5f) ? dq_dot_q : 0.0f;
    float k_proj = (k_i < 9.99999e5f) ? dk_dot_k : 0.0f;
    for (uint d = 0; d < D; d += 4) {
        float4 q4 = ((device const float4*)(q_n + c_off + d))[0];
        float4 k4 = ((device const float4*)(k_n + c_off + d))[0];
        float4 dqs = ((device const float4*)(dq_sc + c_off + d))[0];
        float4 drw = ((device const float4*)(drhs_w + c_off + d))[0];
        float4 dru = ((device const float4*)(drhs_u + c_off + d))[0];
        float4 dke = ((device const float4*)(dk_end + c_off + d))[0];
        float4 dq_t = ((device const float4*)(dq_in + c_off + d))[0] + dqs * g_exp;
        float4 dk_t = ((device const float4*)(dk_in + c_off + d))[0] + dke * ke_exp + drw * bt_gexp;

        ((device float4*)(dqkvg + tok_off + d))[0]              = (dq_t - q4 * q_proj) * q_i;
        ((device float4*)(dqkvg + tok_off + HD_TOT + d))[0]     = (dk_t - k4 * k_proj) * k_i;
        ((device float4*)(dqkvg + tok_off + 2 * HD_TOT + d))[0] = dru * bv;
    }

    DKEND_G[tid] = dG_ke;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_ke = 0.0f;
    if (tid == C - 1) {
        for (uint m = 0; m < C; m++) sum_ke += DKEND_G[m];
    }
    float dg_tot = dG_qk[id1] + dG_A[id1] + dG_qsc + dG_rw - dG_ke;
    if (tid == C - 1) dg_tot += sum_ke + d_dec[tg] * exp(g_end);
    DG[tid] = dg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rtid = (C - 1) - tid;
    float rv = DG[rtid];
    float rp = simd_prefix_inclusive_sum(rv);
    float r_hi = rp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DG[tid] = rp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dla = (tid >= 32) ? (r_hi + DG[31]) : r_hi;

    float av_r = a_c[tg * C + rtid];
    float la_r = (av_r >= 0.0f) ? (-log(1.0f + exp(-av_r))) : (av_r - log(1.0f + exp(av_r)));
    float sig_a = 1.0f / (1.0f + exp(-av_r));
    uint tok_r = b * T_tot + c * C + rtid;
    dab[tok_r * (2 * H) + h] = (la_r > -8.0f) ? (dla * (1.0f - sig_a)) : 0.0f;

    float dbt_tot = dbt_A[id1] + dbt_rw + dbt_ru;
    dab[tok * (2 * H) + H + h] = dbt_tot * bv * (1.0f - bv);
}
"""

_GDN_LIBS = {}


def _get_gdn_lib(cs, hd, n_chunks, nh):
    key = (int(cs), int(hd), int(n_chunks), int(nh))
    lib = _GDN_LIBS.get(key)
    if lib is None:
        src = (
            _GDN_METAL_SRC
            .replace("__C__", str(cs))
            .replace("__D__", str(hd))
            .replace("__N__", str(n_chunks))
            .replace("__H__", str(nh))
        )
        lib = _GDN_LIBS[key] = torch.mps.compile_shader(src)
    return lib


def _gdn_fwd_impl(qkvg, ab, o_norm_w, cs, nh, hd):
    qkvg = qkvg.contiguous()
    ab = ab.contiguous()
    o_norm_w = o_norm_w.contiguous()
    B, T, _ = qkvg.shape
    N = T // cs
    BH = B * nh
    BHN = BH * N
    lib = _get_gdn_lib(cs, hd, N, nh)
    dev = qkvg.device

    q_n = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    k_n = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    v_c = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    g_c = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    a_c = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    rhs_w = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    rhs_u = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    k_end = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    q_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    g_cum = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    bt = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    dec = torch.empty((BHN,), dtype=torch.float32, device=dev)
    q_inv = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    k_inv = torch.empty((BHN, cs), dtype=torch.float32, device=dev)

    lib.gdn_in_prep(
        qkvg, ab, q_n, k_n, v_c, g_c, a_c, rhs_w, rhs_u, k_end, q_sc, g_cum, bt, dec, q_inv, k_inv,
        threads=BHN * 64, group_size=64,
    )

    kk = torch.bmm(k_n, k_n.transpose(-1, -2))
    a_inv = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    lib.gdn_wy_inv_fast(kk, g_cum, bt, a_inv, threads=BHN * 256, group_size=256)
    del kk

    w_all = torch.bmm(a_inv, rhs_w)
    u_all = torch.bmm(a_inv, rhs_u)
    del rhs_w, rhs_u

    S_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
    u_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    o_state = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    nv = hd // 16
    lib.gdn_state_fwd_bv16(
        w_all, u_all, k_end, q_sc, dec, S_hist, u_adj, o_state,
        threads=BH * nv * 128, group_size=128,
    )
    del k_end, q_sc

    qk = torch.bmm(q_n, k_n.transpose(-1, -2))
    lib.gdn_apply_causal_decay(qk, g_cum, threads=BHN * 256, group_size=256)
    o_local = torch.bmm(qk, u_adj)
    del qk

    o_sum = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    o_rstd = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    y_out = torch.empty((B, T, nh * hd), dtype=torch.float32, device=dev)
    lib.gdn_out_fuse(
        o_state, o_local, g_c, o_norm_w, o_sum, o_rstd, y_out,
        threads=BHN * 64, group_size=64,
    )
    del o_state, o_local
    return (
        y_out, q_n, k_n, v_c, g_c, a_c, q_inv, k_inv, g_cum, bt, dec,
        a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd,
    )


def _gdn_bwd_impl(
    o_norm_w, q_n, k_n, v_c, g_c, a_c, q_inv, k_inv, g_cum, bt, dec,
    a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd, dy, cs, nh, hd,
):
    dy = dy.contiguous()
    B, T, _ = dy.shape
    N = T // cs
    BH = B * nh
    BHN = BH * N
    lib = _get_gdn_lib(cs, hd, N, nh)
    dev = dy.device
    S_f = S_hist.view(BHN, hd, hd)

    dqkvg = torch.empty((B, T, 4 * nh * hd), dtype=torch.float32, device=dev)
    dab = torch.empty((B, T, 2 * nh), dtype=torch.float32, device=dev)

    do_c = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    dw_part = torch.empty((BHN, hd), dtype=torch.float32, device=dev)
    lib.gdn_out_bwd(
        dy, o_sum, o_rstd, g_c, o_norm_w, do_c, dqkvg, dw_part,
        threads=BHN * 64, group_size=64,
    )
    d_onorm_w = dw_part.sum(dim=0)
    del dw_part

    q_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    k_end = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_recompute_qk_scaled(q_n, k_n, g_cum, q_sc, k_end, threads=BHN * 64, group_size=64)

    dq_sc = torch.bmm(do_c, S_f.transpose(-1, -2))
    dS_from_o = torch.bmm(q_sc.transpose(-1, -2), do_c)
    del q_sc
    dM_qk = torch.bmm(do_c, u_adj.transpose(-1, -2))
    qk_raw = torch.bmm(q_n, k_n.transpose(-1, -2))
    M_qk = torch.empty_like(qk_raw)
    dqk_raw = torch.empty_like(qk_raw)
    dG_qk = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    lib.gdn_bwd_qk_elem(qk_raw, dM_qk, g_cum, M_qk, dqk_raw, dG_qk, threads=BHN * 64, group_size=64)
    del qk_raw, dM_qk

    du_from_o = torch.bmm(M_qk.transpose(-1, -2), do_c)
    del M_qk
    dq_in = torch.bmm(dqk_raw, k_n)
    dk_in = torch.bmm(dqk_raw.transpose(-1, -2), q_n)
    del dqk_raw

    dS_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
    du_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    nv = hd // 16
    lib.gdn_state_bwd_bv16(
        w_all, k_end, dec, dS_from_o, du_from_o, dS_hist, du_adj,
        threads=BH * nv * 128, group_size=128,
    )
    del dS_from_o, du_from_o, k_end
    dS_f = dS_hist.view(BHN, hd, hd)

    dk_end = torch.bmm(u_adj, dS_f.transpose(-1, -2))
    d_dec = (dS_f * S_f).sum(dim=(-1, -2)).contiguous()
    dw = -torch.bmm(du_adj, S_f.transpose(-1, -2))
    del dS_hist, dS_f

    drhs_w = torch.bmm(a_inv.transpose(-1, -2), dw)
    drhs_u = torch.bmm(a_inv.transpose(-1, -2), du_adj)
    del dw, du_adj
    dA_raw = torch.bmm(drhs_w, w_all.transpose(-1, -2))
    dA_raw.baddbmm_(drhs_u, u_all.transpose(-1, -2))
    kk = torch.bmm(k_n, k_n.transpose(-1, -2))
    dkk_sym = torch.empty_like(dA_raw)
    dbt_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    dG_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    lib.gdn_bwd_wy_elem(dA_raw, kk, g_cum, bt, dkk_sym, dbt_A, dG_A, threads=BHN * 64, group_size=64)
    del dA_raw, kk
    dk_in.baddbmm_(dkk_sym, k_n)
    del dkk_sym

    lib.gdn_in_bwd(
        dq_in, dk_in, drhs_w, drhs_u, dk_end, dq_sc,
        q_n, k_n, v_c, q_inv, k_inv, g_cum, bt, a_c, dG_qk, dG_A, dbt_A, d_dec,
        dqkvg, dab, threads=BHN * 64, group_size=64,
    )
    return dqkvg, dab, d_onorm_w


def _gdn_register_ops():
    """Expose Gated DeltaNet Metal kernels as custom ops so torch.compile keeps one graph."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "deltanet_metal_fwd"):
        return True
    lib = torch.library

    @lib.custom_op("crowdgpt::deltanet_metal_fwd", mutates_args=())
    def _fwd_op(
        qkvg: torch.Tensor, ab: torch.Tensor, o_norm_w: torch.Tensor,
        cs: int, nh: int, hd: int,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        return _gdn_fwd_impl(qkvg, ab, o_norm_w, cs, nh, hd)

    @_fwd_op.register_fake
    def _(qkvg, ab, o_norm_w, cs, nh, hd):
        B, T, _ = qkvg.shape
        N = T // cs
        BH = B * nh
        BHN = BH * N
        e = qkvg.new_empty
        return (
            e(B, T, nh * hd), e(BHN, cs, hd), e(BHN, cs, hd), e(BHN, cs, hd),
            e(BHN, cs, hd), e(BHN, cs), e(BHN, cs), e(BHN, cs), e(BHN, cs),
            e(BHN, cs), e(BHN), e(BHN, cs, cs), e(BHN, cs, hd), e(BHN, cs, hd),
            e(BHN, cs, hd), e(BH, N, hd, hd), e(BHN, cs, hd), e(BHN, cs),
        )

    @lib.custom_op("crowdgpt::deltanet_metal_bwd", mutates_args=())
    def _bwd_op(
        o_norm_w: torch.Tensor,
        q_n: torch.Tensor, k_n: torch.Tensor, v_c: torch.Tensor,
        g_c: torch.Tensor, a_c: torch.Tensor,
        q_inv: torch.Tensor, k_inv: torch.Tensor, g_cum: torch.Tensor,
        bt: torch.Tensor, dec: torch.Tensor,
        a_inv: torch.Tensor, w_all: torch.Tensor, u_all: torch.Tensor,
        u_adj: torch.Tensor, S_hist: torch.Tensor, o_sum: torch.Tensor, o_rstd: torch.Tensor,
        dy: torch.Tensor, cs: int, nh: int, hd: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn_bwd_impl(
            o_norm_w, q_n, k_n, v_c, g_c, a_c, q_inv, k_inv, g_cum, bt, dec,
            a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd, dy, cs, nh, hd,
        )

    @_bwd_op.register_fake
    def _(
        o_norm_w, q_n, k_n, v_c, g_c, a_c, q_inv, k_inv, g_cum, bt, dec,
        a_inv, w_all, u_all, u_adj, S_hist, o_sum, o_rstd, dy, cs, nh, hd,
    ):
        B, T, _ = dy.shape
        return (
            dy.new_empty(B, T, 4 * nh * hd),
            dy.new_empty(B, T, 2 * nh),
            o_norm_w.new_empty(o_norm_w.shape),
        )

    def _setup(ctx, inputs, output):
        _qkvg, _ab, o_norm_w, cs, nh, hd = inputs
        ctx.save_for_backward(o_norm_w, *output[1:])
        ctx.cs, ctx.nh, ctx.hd = cs, nh, hd

    def _backward(ctx, dy, *_rest):
        dqkvg, dab, dw = torch.ops.crowdgpt.deltanet_metal_bwd(
            *ctx.saved_tensors, dy.contiguous(), ctx.cs, ctx.nh, ctx.hd,
        )
        return dqkvg, dab, dw, None, None, None

    _fwd_op.register_autograd(_backward, setup_context=_setup)
    return True


try:
    _GDN_METAL_OK = (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.library, "custom_op")
        and _gdn_register_ops()
    )
except Exception as _gdn_exc:  # pragma: no cover - old torch or registration clash
    log.debug(f"deltanet_metal unavailable: {_gdn_exc}")
    _GDN_METAL_OK = False


def can_use(h, chunk_size, head_dim, rms_eps, o_norm_w):
    """True when the custom Metal Gated DeltaNet kernel covers this call."""
    if not _GDN_METAL_OK:
        return False
    if os.environ.get("CROWDGPT_GDN_METAL", "1").strip().lower() in ("0", "false", "no"):
        return False
    return (
        h.device.type == "mps"
        and h.dtype == torch.float32
        and o_norm_w.dtype == torch.float32
        and chunk_size == 64
        and head_dim == 96
        and abs(float(rms_eps) - 1e-6) < 1e-12
        and h.shape[1] >= 64
        and h.shape[1] % 64 == 0
    )


def forward(qkvg, ab, o_norm_w, chunk_size, num_heads, head_dim):
    """Run fused Metal Gated DeltaNet + output RMSNorm * SiLU(g) on MPS fp32."""
    y, *_ = torch.ops.crowdgpt.deltanet_metal_fwd(
        qkvg, ab, o_norm_w, int(chunk_size), int(num_heads), int(head_dim),
    )
    return y
