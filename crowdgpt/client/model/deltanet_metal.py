"""Custom Metal Gated DeltaNet kernels for Apple Silicon MPS (fp32, chunk_size=64, head_dim=96).

Exact fp32 counterpart of ``_v17_GatedDeltaNetAttention``'s chunkwise WY recurrence on MPS:
  - Coalesced 256-thread simdgroup-matrix / ``float4`` IO shaders fuse Q/K L2-normalization,
    logsigmoid/sigmoid gating, chunk prefix-sums, and output RMSNorm * SiLU(g) directly on the
    fused ``[B, T, 4*H*D]`` QKVG and ``[B, T, 2*H]`` AB projections (avoiding 5 transpose+copy
    passes and the saved 192 MiB QKVG buffer).
  - Replaces PyTorch MPS's low-utilization small batched GEMMs (``[BHN, 64, 96]`` / ``[64, 64]`` /
    ``[96, 96]``) with MLX Steel batched GEMMs (including in-place ``TransformAdd`` accumulation).
  - Runs the 64x64 unit-lower-triangular WY inverse via block-recursive Schur complement in
    threadgroup memory using ``simdgroup_matrix<float, 8, 8>`` (5 barriers).
  - High-occupancy 256-thread ``BV=32`` state recurrence uses exact 16 KiB unioned threadgroup
    memory (2 threadgroups = 16 simdgroups per core, halving ``W``/``K_end`` DRAM traffic) with
    ``o_state = q_sc @ S_hist`` decoupled to a parallel Steel batched GEMM.
  - Coalesced 256-thread backward elementwise (``gdn_bwd_qk_elem``, ``gdn_bwd_wy_elem``) and
    ``float4`` decay-dot (``gdn_ddec_dot``) shaders.
  - Exposed via ``torch.library.custom_op`` so ``torch.compile`` keeps one graph per block
    with zero graph breaks (cutting cold compile time from ~26 s to ~1.6 s on M1 Max).

Measured on M1 Max (bs=2, sl=4096, 16 heads, head_dim=96, fp32):
  - Isolated DeltaNet op (fwd+bwd): ~19.7 ms (vs ~23.8 ms in v5, ~57.2 ms in v2.2), using
    zero-spill direct-Morton state kernels plus fused ``qk_causal``, negated ``dw``, dual-K ``dA``,
    and dual-output ``a_inv`` shaders.
  - Cuts saved activations per DeltaNet block by ~500 MiB (-6.0 GiB across 12 layers).
  - Full 661M audit vs pure-PyTorch DeltaNet: loss rel ~8.8e-8, 286/286 grads pass (max abs ~1.2e-7).

Disable via ``CROWDGPT_GDN_METAL=0`` to force the pure-PyTorch path on MPS.
"""

import logging
import os

import torch

from crowdgpt.client.model.mlx_metal_source import _MLX_COMMON, _MLX_GEMM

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
constant constexpr uint D4 = D / 4;        // 24
constant constexpr uint BV = 32;
constant constexpr uint NV = D / BV;       // 3 slices of 32 cols
constant constexpr uint CP = C + 4;        // 68 (padding avoids bank conflicts)
constant constexpr uint BVP = BV + 4;      // 36

inline M8 ld_m8(threadgroup const float* p) {
    M8 m;
    float2 v = *(threadgroup const float2*)p;
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
    return m;
}
inline M8 ld_m8_t(threadgroup const float* p, uint ld) {
    M8 m;
    m.thread_elements()[0] = p[0];
    m.thread_elements()[1] = p[ld];
    return m;
}
inline void st_m8_tg(threadgroup float* p, M8 m) {
    *(threadgroup float2*)p = float2(m.thread_elements()[0], m.thread_elements()[1]);
}
inline M8 ld_m8_dev(device const float* p) {
    M8 m;
    float2 v = *(device const float2*)p;
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
    return m;
}
inline void st_m8_dev(device float* p, M8 m) {
    *(device float2*)p = float2(m.thread_elements()[0], m.thread_elements()[1]);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_in_prep(
    device const float* qkvg, device const float* ab,
    device float* q_n, device float* k_n, device float* v_c, device float* g_c, device float* a_c,
    device float* rhs_w, device float* rhs_u, device float* k_end, device float* q_sc,
    device float* g_cum, device float* bt_out, device float* dec_out,
    device float* q_inv_out, device float* k_inv_out,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float B_s[C];
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint T_tot = N * C;

    if (tid < C) {
        uint tok = b * T_tot + c * C + tid;
        uint ab_base = tok * (2 * H);
        float av = ab[ab_base + h];
        float bv_raw = ab[ab_base + H + h];
        a_c[tg * C + tid] = av;
        float la = (av >= 0.0f) ? (-log(1.0f + exp(-av))) : (av - log(1.0f + exp(av)));
        la = max(la, -8.0f);
        float bv = 1.0f / (1.0f + exp(-bv_raw));
        bt_out[tg * C + tid] = bv;
        B_s[tid] = bv;
        G[tid] = simd_prefix_inclusive_sum(la);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        float g_val = (tid >= 32) ? (G[tid] + G[31]) : G[tid];
        G[tid] = g_val;
        g_cum[tg * C + tid] = g_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_end_val = G[C - 1];
    if (tid == 0) dec_out[tg] = exp(g_end_val);

    uint sg = tid / 32;
    uint lane = tid % 32;
    for (uint step = 0; step < 8; step++) {
        uint row = step * 8 + sg;
        uint tok = b * T_tot + c * C + row;
        uint tok_off = tok * (4 * HD_TOT) + h * D;
        uint dst_off = (tg * C + row) * D;

        float4 q4 = (lane < D4) ? ((device const float4*)(qkvg + tok_off))[lane] : float4(0.0f);
        float4 k4 = (lane < D4) ? ((device const float4*)(qkvg + tok_off + HD_TOT))[lane] : float4(0.0f);
        float q_inv = 1.0f / max(sqrt(simd_sum(dot(q4, q4))), 1e-6f);
        float k_inv = 1.0f / max(sqrt(simd_sum(dot(k4, k4))), 1e-6f);
        if (lane == 0) {
            q_inv_out[tg * C + row] = q_inv;
            k_inv_out[tg * C + row] = k_inv;
        }
        if (lane < D4) {
            float gv = G[row];
            float bv = B_s[row];
            float g_exp = exp(gv);
            float ke_exp = exp(clamp(g_end_val - gv, -20.0f, 20.0f));
            float4 qn = q4 * q_inv;
            float4 kn = k4 * k_inv;
            float4 v4 = ((device const float4*)(qkvg + tok_off + 2 * HD_TOT))[lane];
            float4 g4 = ((device const float4*)(qkvg + tok_off + 3 * HD_TOT))[lane];
            ((device float4*)(q_n + dst_off))[lane]   = qn;
            ((device float4*)(k_n + dst_off))[lane]   = kn;
            ((device float4*)(v_c + dst_off))[lane]   = v4;
            ((device float4*)(g_c + dst_off))[lane]   = g4;
            ((device float4*)(q_sc + dst_off))[lane]  = qn * g_exp;
            ((device float4*)(rhs_w + dst_off))[lane] = kn * (bv * g_exp);
            ((device float4*)(rhs_u + dst_off))[lane] = v4 * bv;
            ((device float4*)(k_end + dst_off))[lane] = kn * ke_exp;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_recompute_qk(
    device const float* q_n, device const float* k_n, device const float* g_cum,
    device float* q_sc, device float* k_end,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_end = G[C - 1];
    uint sg = tid / 32;
    uint lane = tid % 32;
    if (lane < D4) {
        for (uint step = 0; step < 8; step++) {
            uint row = step * 8 + sg;
            float gv = G[row];
            float g_exp = exp(gv);
            float ke_exp = exp(clamp(g_end - gv, -20.0f, 20.0f));
            uint off = (tg * C + row) * D;
            ((device float4*)(q_sc + off))[lane]  = ((device const float4*)(q_n + off))[lane] * g_exp;
            ((device float4*)(k_end + off))[lane] = ((device const float4*)(k_n + off))[lane] * ke_exp;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_wy_inv_fast(
    device const float* kk, device const float* g_cum, device const float* bt, device float* a_inv,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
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
        else if (j < i) val = B[i] * exp(clamp(G[i] - G[j], -20.0f, 20.0f)) * kk[base_2d + idx];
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
                for (uint m = lane + 1; m < i; m++) sum = fma(A[b0 + i][b0 + m], A[b0 + m][b0 + lane], sum);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) A[b0 + i][b0 + lane] = -sum;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint half_id = sg / 4;
        uint tile = sg % 4;
        uint tr = (tile / 2) * 8;
        uint tc = (tile % 2) * 8;
        uint r0 = half_id * 32 + 16;
        uint c0 = half_id * 32;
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
        uint half_id = sg / 4;
        uint tile = sg % 4;
        uint tr = (tile / 2) * 8;
        uint tc = (tile % 2) * 8;
        uint r0 = half_id * 32 + 16;
        uint c0 = half_id * 32;
        M8 Acc(0);
        for (uint k = 0; k < 16; k += 8) {
            M8 T8, I0;
            simdgroup_load(T8, &Tmp[half_id * 16 + tr][k], 36);
            simdgroup_load(I0, &A[c0 + k][c0 + tc], CP);
            simdgroup_multiply_accumulate(Acc, T8, I0, Acc);
        }
        thread auto& e = Acc.thread_elements();
        e[0] = -e[0];
        e[1] = -e[1];
        simdgroup_store(Acc, &A[r0 + tr][c0 + tc], CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint tr = (sg / 2) * 8;
        uint tc0 = (sg % 2) * 16;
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
        uint tr = (sg / 2) * 8;
        uint tc0 = (sg % 2) * 16;
        M8 Acc0(0), Acc1(0);
        for (uint k = 0; k < 32; k += 8) {
            M8 T8, It0, It1;
            simdgroup_load(T8, &Tmp[tr][k], 36);
            simdgroup_load(It0, &A[k][tc0], CP);
            simdgroup_load(It1, &A[k][tc0 + 8], CP);
            simdgroup_multiply_accumulate(Acc0, T8, It0, Acc0);
            simdgroup_multiply_accumulate(Acc1, T8, It1, Acc1);
        }
        thread auto& e0 = Acc0.thread_elements();
        e0[0] = -e0[0];
        e0[1] = -e0[1];
        thread auto& e1 = Acc1.thread_elements();
        e1[0] = -e1[0];
        e1[1] = -e1[1];
        simdgroup_store(Acc0, &A[32 + tr][tc0], CP);
        simdgroup_store(Acc1, &A[32 + tr][tc0 + 8], CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < C * C; idx += 256) a_inv[base_2d + idx] = A[idx / C][idx % C];
}

// 256 threads (8 sgs = 4 K-groups x 2 V-halves of 16 cols), exact 16,384 B SRAM -> 2 TGs/core.
// Scalar M8 accumulators (S00..S21) eliminate LLVM stack spills; direct Morton float2 loads avoid sr58.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_state_fwd(
    device const float* w_all, device const float* u_all, device const float* k_end_all,
    device const float* dec_all,
    device float* S_hist, device float* u_adj_all,
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float SU_buf[C * BVP]; // 9,216 B (unions S_tile[24][36] & U_s[64][36])
    threadgroup float WK_s[64 * 28];   // 7,168 B -> total = 16,384 B

    uint bh = tg / NV;
    uint vb = tg % NV;
    uint v0 = vb * BV;
    uint kg = sg >> 1;
    uint vg = sg & 1;
    uint r_base = kg * 24;
    uint r_sg = sg * 8;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);

    threadgroup float* su_st_s = SU_buf + fr * BVP + vg * 16 + fc;
    threadgroup const float* wk_ld = WK_s + (r_sg + fr) * 28 + fc;
    threadgroup const float* su_ld = SU_buf + fr * BVP + fc;
    threadgroup float* su_st_u = SU_buf + (r_sg + fr) * BVP + fc;
    threadgroup const float* su_ld_v = SU_buf + fr * BVP + vg * 16 + fc;
    threadgroup const float* k16_ld_t = WK_s + fc * 100 + (r_base + fr);

    uint wr0 = ltid / 6, wc0 = ltid % 6;
    uint wr1 = (ltid + 256) / 6, wc1 = (ltid + 256) % 6;
    uint kr0 = ltid / 24, kc0 = ltid % 24;
    uint kr1 = (ltid + 256) / 24, kc1 = (ltid + 256) % 24;

    M8 S00(0), S01(0), S10(0), S11(0), S20(0), S21(0);

    for (uint c = 0; c < N; c++) {
        uint cd_off = ((bh * N + c) * C) * D;
        uint dd_off = ((bh * N + c) * D) * D;

        device float* sd = S_hist + dd_off + (r_base + fr) * D + v0 + vg * 16 + fc;
        st_m8_dev(sd +  0 * D + 0, S00); st_m8_dev(sd +  0 * D + 8, S01);
        st_m8_dev(sd +  8 * D + 0, S10); st_m8_dev(sd +  8 * D + 8, S11);
        st_m8_dev(sd + 16 * D + 0, S20); st_m8_dev(sd + 16 * D + 8, S21);

        M8 WS0(0), WS1(0), WS2(0), WS3(0);
        for (uint k_blk = 0; k_blk < 4; k_blk++) {
            if (kg == k_blk) {
                st_m8_tg(su_st_s +  0 * BVP + 0, S00); st_m8_tg(su_st_s +  0 * BVP + 8, S01);
                st_m8_tg(su_st_s +  8 * BVP + 0, S10); st_m8_tg(su_st_s +  8 * BVP + 8, S11);
                st_m8_tg(su_st_s + 16 * BVP + 0, S20); st_m8_tg(su_st_s + 16 * BVP + 8, S21);
            }
            uint k0 = k_blk * 24;
            ((threadgroup float4*)(WK_s + wr0 * 28 + wc0 * 4))[0] = ((device const float4*)(w_all + cd_off + wr0 * D + k0))[wc0];
            if (ltid < 128)
                ((threadgroup float4*)(WK_s + wr1 * 28 + wc1 * 4))[0] = ((device const float4*)(w_all + cd_off + wr1 * D + k0))[wc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 24; kk += 8) {
                M8 W8 = ld_m8(wk_ld + kk);
                M8 T0 = ld_m8(su_ld + kk * BVP +  0);
                M8 T1 = ld_m8(su_ld + kk * BVP +  8);
                M8 T2 = ld_m8(su_ld + kk * BVP + 16);
                M8 T3 = ld_m8(su_ld + kk * BVP + 24);
                simdgroup_multiply_accumulate(WS0, W8, T0, WS0);
                simdgroup_multiply_accumulate(WS1, W8, T1, WS1);
                simdgroup_multiply_accumulate(WS2, W8, T2, WS2);
                simdgroup_multiply_accumulate(WS3, W8, T3, WS3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* up = u_all + cd_off + (r_sg + fr) * D + v0 + fc;
        device float* uap      = u_adj_all + cd_off + (r_sg + fr) * D + v0 + fc;
        M8 U0 = ld_m8_dev(up +  0), U1 = ld_m8_dev(up +  8), U2 = ld_m8_dev(up + 16), U3 = ld_m8_dev(up + 24);
        U0.thread_elements()[0] -= WS0.thread_elements()[0]; U0.thread_elements()[1] -= WS0.thread_elements()[1];
        U1.thread_elements()[0] -= WS1.thread_elements()[0]; U1.thread_elements()[1] -= WS1.thread_elements()[1];
        U2.thread_elements()[0] -= WS2.thread_elements()[0]; U2.thread_elements()[1] -= WS2.thread_elements()[1];
        U3.thread_elements()[0] -= WS3.thread_elements()[0]; U3.thread_elements()[1] -= WS3.thread_elements()[1];

        st_m8_tg(su_st_u +  0, U0); st_m8_tg(su_st_u +  8, U1); st_m8_tg(su_st_u + 16, U2); st_m8_tg(su_st_u + 24, U3);
        st_m8_dev(uap +  0, U0); st_m8_dev(uap +  8, U1); st_m8_dev(uap + 16, U2); st_m8_dev(uap + 24, U3);

        float dec = dec_all[bh * N + c];
        S00.thread_elements()[0] *= dec; S00.thread_elements()[1] *= dec;
        S01.thread_elements()[0] *= dec; S01.thread_elements()[1] *= dec;
        S10.thread_elements()[0] *= dec; S10.thread_elements()[1] *= dec;
        S11.thread_elements()[0] *= dec; S11.thread_elements()[1] *= dec;
        S20.thread_elements()[0] *= dec; S20.thread_elements()[1] *= dec;
        S21.thread_elements()[0] *= dec; S21.thread_elements()[1] *= dec;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m0 = 0; m0 < 64; m0 += 16) {
            ((threadgroup float4*)(WK_s + kr0 * 100 + kc0 * 4))[0] = ((device const float4*)(k_end_all + cd_off + (m0 + kr0) * D))[kc0];
            if (ltid < 128)
                ((threadgroup float4*)(WK_s + kr1 * 100 + kc1 * 4))[0] = ((device const float4*)(k_end_all + cd_off + (m0 + kr1) * D))[kc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0; m < 16; m += 8) {
                M8 Ua = ld_m8(su_ld_v + (m0 + m) * BVP + 0);
                M8 Ub = ld_m8(su_ld_v + (m0 + m) * BVP + 8);
                M8 KT0 = ld_m8_t(k16_ld_t + m * 100 +  0, 100);
                M8 KT1 = ld_m8_t(k16_ld_t + m * 100 +  8, 100);
                M8 KT2 = ld_m8_t(k16_ld_t + m * 100 + 16, 100);
                simdgroup_multiply_accumulate(S00, KT0, Ua, S00); simdgroup_multiply_accumulate(S01, KT0, Ub, S01);
                simdgroup_multiply_accumulate(S10, KT1, Ua, S10); simdgroup_multiply_accumulate(S11, KT1, Ub, S11);
                simdgroup_multiply_accumulate(S20, KT2, Ua, S20); simdgroup_multiply_accumulate(S21, KT2, Ub, S21);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_state_bwd(
    device const float* w_all, device const float* k_end_all, device const float* dec_all,
    device const float* dS_from_o, device const float* du_from_o,
    device float* dS_hist, device float* du_adj_all,
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float SU_buf[C * BVP];
    threadgroup float WK_s[64 * 28];

    uint bh = tg / NV;
    uint vb = tg % NV;
    uint v0 = vb * BV;
    uint kg = sg >> 1;
    uint vg = sg & 1;
    uint r_base = kg * 24;
    uint r_sg = sg * 8;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);

    threadgroup float* su_st_s = SU_buf + fr * BVP + vg * 16 + fc;
    threadgroup const float* wk_ld = WK_s + (r_sg + fr) * 28 + fc;
    threadgroup const float* su_ld = SU_buf + fr * BVP + fc;
    threadgroup float* su_st_u = SU_buf + (r_sg + fr) * BVP + fc;
    threadgroup const float* su_ld_v = SU_buf + fr * BVP + vg * 16 + fc;
    threadgroup const float* k16_ld_t = WK_s + fc * 100 + (r_base + fr);

    uint wr0 = ltid / 6, wc0 = ltid % 6;
    uint wr1 = (ltid + 256) / 6, wc1 = (ltid + 256) % 6;
    uint kr0 = ltid / 24, kc0 = ltid % 24;
    uint kr1 = (ltid + 256) / 24, kc1 = (ltid + 256) % 24;

    M8 S00(0), S01(0), S10(0), S11(0), S20(0), S21(0);

    for (int ci = int(N) - 1; ci >= 0; ci--) {
        uint c = uint(ci);
        uint cd_off = ((bh * N + c) * C) * D;
        uint dd_off = ((bh * N + c) * D) * D;

        device float* sd = dS_hist + dd_off + (r_base + fr) * D + v0 + vg * 16 + fc;
        st_m8_dev(sd +  0 * D + 0, S00); st_m8_dev(sd +  0 * D + 8, S01);
        st_m8_dev(sd +  8 * D + 0, S10); st_m8_dev(sd +  8 * D + 8, S11);
        st_m8_dev(sd + 16 * D + 0, S20); st_m8_dev(sd + 16 * D + 8, S21);

        device const float* dup = du_from_o + cd_off + (r_sg + fr) * D + v0 + fc;
        M8 KD0 = ld_m8_dev(dup +  0), KD1 = ld_m8_dev(dup +  8), KD2 = ld_m8_dev(dup + 16), KD3 = ld_m8_dev(dup + 24);

        for (uint k_blk = 0; k_blk < 4; k_blk++) {
            if (kg == k_blk) {
                st_m8_tg(su_st_s +  0 * BVP + 0, S00); st_m8_tg(su_st_s +  0 * BVP + 8, S01);
                st_m8_tg(su_st_s +  8 * BVP + 0, S10); st_m8_tg(su_st_s +  8 * BVP + 8, S11);
                st_m8_tg(su_st_s + 16 * BVP + 0, S20); st_m8_tg(su_st_s + 16 * BVP + 8, S21);
            }
            uint k0 = k_blk * 24;
            ((threadgroup float4*)(WK_s + wr0 * 28 + wc0 * 4))[0] = ((device const float4*)(k_end_all + cd_off + wr0 * D + k0))[wc0];
            if (ltid < 128)
                ((threadgroup float4*)(WK_s + wr1 * 28 + wc1 * 4))[0] = ((device const float4*)(k_end_all + cd_off + wr1 * D + k0))[wc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 24; kk += 8) {
                M8 K8 = ld_m8(wk_ld + kk);
                M8 T0 = ld_m8(su_ld + kk * BVP +  0);
                M8 T1 = ld_m8(su_ld + kk * BVP +  8);
                M8 T2 = ld_m8(su_ld + kk * BVP + 16);
                M8 T3 = ld_m8(su_ld + kk * BVP + 24);
                simdgroup_multiply_accumulate(KD0, K8, T0, KD0);
                simdgroup_multiply_accumulate(KD1, K8, T1, KD1);
                simdgroup_multiply_accumulate(KD2, K8, T2, KD2);
                simdgroup_multiply_accumulate(KD3, K8, T3, KD3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* duap = du_adj_all + cd_off + (r_sg + fr) * D + v0 + fc;
        st_m8_tg(su_st_u +  0, KD0); st_m8_tg(su_st_u +  8, KD1); st_m8_tg(su_st_u + 16, KD2); st_m8_tg(su_st_u + 24, KD3);
        st_m8_dev(duap +  0, KD0); st_m8_dev(duap +  8, KD1); st_m8_dev(duap + 16, KD2); st_m8_dev(duap + 24, KD3);

        float dec = dec_all[bh * N + c];
        device const float* os = dS_from_o + dd_off + (r_base + fr) * D + v0 + vg * 16 + fc;
        M8 O00 = ld_m8_dev(os +  0 * D + 0), O01 = ld_m8_dev(os +  0 * D + 8);
        M8 O10 = ld_m8_dev(os +  8 * D + 0), O11 = ld_m8_dev(os +  8 * D + 8);
        M8 O20 = ld_m8_dev(os + 16 * D + 0), O21 = ld_m8_dev(os + 16 * D + 8);
        S00.thread_elements()[0] = fma(S00.thread_elements()[0], dec, O00.thread_elements()[0]);
        S00.thread_elements()[1] = fma(S00.thread_elements()[1], dec, O00.thread_elements()[1]);
        S01.thread_elements()[0] = fma(S01.thread_elements()[0], dec, O01.thread_elements()[0]);
        S01.thread_elements()[1] = fma(S01.thread_elements()[1], dec, O01.thread_elements()[1]);
        S10.thread_elements()[0] = fma(S10.thread_elements()[0], dec, O10.thread_elements()[0]);
        S10.thread_elements()[1] = fma(S10.thread_elements()[1], dec, O10.thread_elements()[1]);
        S11.thread_elements()[0] = fma(S11.thread_elements()[0], dec, O11.thread_elements()[0]);
        S11.thread_elements()[1] = fma(S11.thread_elements()[1], dec, O11.thread_elements()[1]);
        S20.thread_elements()[0] = fma(S20.thread_elements()[0], dec, O20.thread_elements()[0]);
        S20.thread_elements()[1] = fma(S20.thread_elements()[1], dec, O20.thread_elements()[1]);
        S21.thread_elements()[0] = fma(S21.thread_elements()[0], dec, O21.thread_elements()[0]);
        S21.thread_elements()[1] = fma(S21.thread_elements()[1], dec, O21.thread_elements()[1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m0 = 0; m0 < 64; m0 += 16) {
            ((threadgroup float4*)(WK_s + kr0 * 100 + kc0 * 4))[0] = ((device const float4*)(w_all + cd_off + (m0 + kr0) * D))[kc0];
            if (ltid < 128)
                ((threadgroup float4*)(WK_s + kr1 * 100 + kc1 * 4))[0] = ((device const float4*)(w_all + cd_off + (m0 + kr1) * D))[kc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0; m < 16; m += 8) {
                M8 Ua = ld_m8(su_ld_v + (m0 + m) * BVP + 0);
                M8 Ub = ld_m8(su_ld_v + (m0 + m) * BVP + 8);
                Ua.thread_elements()[0] = -Ua.thread_elements()[0]; Ua.thread_elements()[1] = -Ua.thread_elements()[1];
                Ub.thread_elements()[0] = -Ub.thread_elements()[0]; Ub.thread_elements()[1] = -Ub.thread_elements()[1];
                M8 WT0 = ld_m8_t(k16_ld_t + m * 100 +  0, 100);
                M8 WT1 = ld_m8_t(k16_ld_t + m * 100 +  8, 100);
                M8 WT2 = ld_m8_t(k16_ld_t + m * 100 + 16, 100);
                simdgroup_multiply_accumulate(S00, WT0, Ua, S00); simdgroup_multiply_accumulate(S01, WT0, Ub, S01);
                simdgroup_multiply_accumulate(S10, WT1, Ua, S10); simdgroup_multiply_accumulate(S11, WT1, Ub, S11);
                simdgroup_multiply_accumulate(S20, WT2, Ua, S20); simdgroup_multiply_accumulate(S21, WT2, Ub, S21);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fused qk_causal = (q_n @ k_n^T) * causal_exp(g_cum) [BHN, 64, 64]
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_qk_causal_fused(
    device const float* Q, device const float* K, device const float* g_cum, device float* Out,
    uint bhn [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[64 * S_LD];
    threadgroup float G[64];

    if (tid < 64) G[tid] = g_cum[bhn * 64u + tid];

    device const float* Ap = Q + bhn * (64u * 96u);
    device const float* Bp = K + bhn * (64u * 96u);
    device float*       Dp = Out + bhn * (64u * 64u);

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    uint sm = (sg >> 1) * 32, sn = (sg & 1) * 32;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    uint r = tid >> 2, c4 = tid & 3;
    device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
    device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4);

    M8 C00(0), C01(0), C02(0), C03(0);
    M8 C10(0), C11(0), C12(0), C13(0);
    M8 C20(0), C21(0), C22(0), C23(0);
    M8 C30(0), C31(0), C32(0), C33(0);

    for (uint k = 0; k < 96; k += 16) {
        as_p[0] = Ap0[0]; as_p[32 * (S_LD / 4)] = Ap0[32 * 24];
        bs_p[0] = Bp0[0]; bs_p[32 * (S_LD / 4)] = Bp0[32 * 24];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            M8 Ma0 = ld_m8(a_sm +  0 * S_LD + kk), Ma1 = ld_m8(a_sm +  8 * S_LD + kk);
            M8 Ma2 = ld_m8(a_sm + 16 * S_LD + kk), Ma3 = ld_m8(a_sm + 24 * S_LD + kk);
            M8 Mb0 = ld_m8_t(b_sm +  0 * S_LD + kk, S_LD), Mb1 = ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
            M8 Mb2 = ld_m8_t(b_sm + 16 * S_LD + kk, S_LD), Mb3 = ld_m8_t(b_sm + 24 * S_LD + kk, S_LD);
            simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
            simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02); simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
            simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
            simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12); simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
            simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
            simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22); simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
            simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
            simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32); simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
        }
        Ap0 += 4; Bp0 += 4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dp = Dp + (sm + fr) * 64u + sn + fc;
    uint r0 = sm + fr, c0 = sn + fc;
    #define ST_QK(C, ro, co) { \
        uint rr = r0 + (ro), cc = c0 + (co); \
        float gr = G[rr]; \
        float2 v = float2(C.thread_elements()[0], C.thread_elements()[1]); \
        v.x = (cc     <= rr) ? v.x * exp(clamp(gr - G[cc],     -20.0f, 20.0f)) : 0.0f; \
        v.y = (cc + 1 <= rr) ? v.y * exp(clamp(gr - G[cc + 1], -20.0f, 20.0f)) : 0.0f; \
        *(device float2*)(dp + (ro) * 64u + (co)) = v; \
    }
    ST_QK(C00,  0,  0); ST_QK(C01,  0,  8); ST_QK(C02,  0, 16); ST_QK(C03,  0, 24);
    ST_QK(C10,  8,  0); ST_QK(C11,  8,  8); ST_QK(C12,  8, 16); ST_QK(C13,  8, 24);
    ST_QK(C20, 16,  0); ST_QK(C21, 16,  8); ST_QK(C22, 16, 16); ST_QK(C23, 16, 24);
    ST_QK(C30, 24,  0); ST_QK(C31, 24,  8); ST_QK(C32, 24, 16); ST_QK(C33, 24, 24);
    #undef ST_QK
}

// Fused dual-K: dA_raw = drhs_w @ w_all^T + drhs_u @ u_all^T [BHN, 64, 64]
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_da_dual_k(
    device const float* A1, device const float* B1,
    device const float* A2, device const float* B2,
    device float* Out,
    uint bhn [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[64 * S_LD];

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    uint sm = (sg >> 1) * 32, sn = (sg & 1) * 32;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    uint r = tid >> 2, c4 = tid & 3;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4);

    M8 C00(0), C01(0), C02(0), C03(0);
    M8 C10(0), C11(0), C12(0), C13(0);
    M8 C20(0), C21(0), C22(0), C23(0);
    M8 C30(0), C31(0), C32(0), C33(0);

    for (uint pass = 0; pass < 2; pass++) {
        device const float* Ap = (pass == 0 ? A1 : A2) + bhn * (64u * 96u);
        device const float* Bp = (pass == 0 ? B1 : B2) + bhn * (64u * 96u);
        device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
        device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
        for (uint k = 0; k < 96; k += 16) {
            as_p[0] = Ap0[0]; as_p[32 * (S_LD / 4)] = Ap0[32 * 24];
            bs_p[0] = Bp0[0]; bs_p[32 * (S_LD / 4)] = Bp0[32 * 24];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 16; kk += 8) {
                M8 Ma0 = ld_m8(a_sm +  0 * S_LD + kk), Ma1 = ld_m8(a_sm +  8 * S_LD + kk);
                M8 Ma2 = ld_m8(a_sm + 16 * S_LD + kk), Ma3 = ld_m8(a_sm + 24 * S_LD + kk);
                M8 Mb0 = ld_m8_t(b_sm +  0 * S_LD + kk, S_LD), Mb1 = ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
                M8 Mb2 = ld_m8_t(b_sm + 16 * S_LD + kk, S_LD), Mb3 = ld_m8_t(b_sm + 24 * S_LD + kk, S_LD);
                simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
                simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02); simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
                simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
                simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12); simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
                simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
                simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22); simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
                simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
                simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32); simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
            }
            Ap0 += 4; Bp0 += 4;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* dp = Out + bhn * (64u * 64u) + (sm + fr) * 64u + sn + fc;
    st_m8_dev(dp +  0 * 64 +  0, C00); st_m8_dev(dp +  0 * 64 +  8, C01); st_m8_dev(dp +  0 * 64 + 16, C02); st_m8_dev(dp +  0 * 64 + 24, C03);
    st_m8_dev(dp +  8 * 64 +  0, C10); st_m8_dev(dp +  8 * 64 +  8, C11); st_m8_dev(dp +  8 * 64 + 16, C12); st_m8_dev(dp +  8 * 64 + 24, C13);
    st_m8_dev(dp + 16 * 64 +  0, C20); st_m8_dev(dp + 16 * 64 +  8, C21); st_m8_dev(dp + 16 * 64 + 16, C22); st_m8_dev(dp + 16 * 64 + 24, C23);
    st_m8_dev(dp + 24 * 64 +  0, C30); st_m8_dev(dp + 24 * 64 +  8, C31); st_m8_dev(dp + 24 * 64 + 16, C32); st_m8_dev(dp + 24 * 64 + 24, C33);
}

// Fused negated NT GEMM: dw = -(du_adj @ S_f^T) [BHN, 64, 96]
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_neg_nt_64x48(
    device const float* A, device const float* B, device float* Out,
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[48 * S_LD];

    uint n0 = tgp.x * 48u, bhn = tgp.y;
    device const float* Ap = A + bhn * (64u * 96u);
    device const float* Bp = B + bhn * (96u * 96u) + n0 * 96u;
    device float*       Dp = Out + bhn * (64u * 96u) + n0;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    uint sm = (sg >> 1) * 32, sn = (sg & 1) * 24;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    uint r = tid >> 2, c4 = tid & 3;
    device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
    device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4);

    M8 C00(0), C01(0), C02(0);
    M8 C10(0), C11(0), C12(0);
    M8 C20(0), C21(0), C22(0);
    M8 C30(0), C31(0), C32(0);

    for (uint k = 0; k < 96; k += 16) {
        as_p[0] = Ap0[0]; as_p[32 * (S_LD / 4)] = Ap0[32 * 24];
        bs_p[0] = Bp0[0];
        if (r < 16) bs_p[32 * (S_LD / 4)] = Bp0[32 * 24];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            M8 Ma0 = ld_m8(a_sm +  0 * S_LD + kk), Ma1 = ld_m8(a_sm +  8 * S_LD + kk);
            M8 Ma2 = ld_m8(a_sm + 16 * S_LD + kk), Ma3 = ld_m8(a_sm + 24 * S_LD + kk);
            M8 Mb0 = ld_m8_t(b_sm +  0 * S_LD + kk, S_LD);
            M8 Mb1 = ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
            M8 Mb2 = ld_m8_t(b_sm + 16 * S_LD + kk, S_LD);
            simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01); simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02);
            simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11); simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12);
            simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21); simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22);
            simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31); simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32);
        }
        Ap0 += 4; Bp0 += 4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dp = Dp + (sm + fr) * 96u + sn + fc;
    #define ST_NEG(C, ro, co) *(device float2*)(dp + (ro) * 96u + (co)) = -float2(C.thread_elements()[0], C.thread_elements()[1])
    ST_NEG(C00,  0,  0); ST_NEG(C01,  0,  8); ST_NEG(C02,  0, 16);
    ST_NEG(C10,  8,  0); ST_NEG(C11,  8,  8); ST_NEG(C12,  8, 16);
    ST_NEG(C20, 16,  0); ST_NEG(C21, 16,  8); ST_NEG(C22, 16, 16);
    ST_NEG(C30, 24,  0); ST_NEG(C31, 24,  8); ST_NEG(C32, 24, 16);
    #undef ST_NEG
}

// Fused dual-output GEMM: (O1, O2) = op(A) @ (B1, B2), reading A [BHN, 64, 64] once.
template<bool TA>
inline void gdn_dual_out_impl(
    device const float* A, device const float* B1, device const float* B2,
    device float* O1, device float* O2,
    threadgroup float* As, threadgroup float* B1s, threadgroup float* B2s,
    uint2 tgp, uint tid, ushort sg, ushort lane)
{
    constexpr uint AS_LD = 20, BS_LD = 52;

    uint n0 = tgp.x * 48u, bhn = tgp.y;
    device const float* Ap  = A  + bhn * (64u * 64u);
    device const float* B1p = B1 + bhn * (64u * 96u) + n0;
    device const float* B2p = B2 + bhn * (64u * 96u) + n0;
    device float*       O1p = O1 + bhn * (64u * 96u) + n0;
    device float*       O2p = O2 + bhn * (64u * 96u) + n0;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    uint sm = (sg >> 1) * 32, sn = (sg & 1) * 24;

    threadgroup const float* a_sm  = As  + (sm + fr) * AS_LD + fc;
    threadgroup const float* b1_sm = B1s + fr * BS_LD + (sn + fc);
    threadgroup const float* b2_sm = B2s + fr * BS_LD + (sn + fc);

    uint br = tid >> 3, bc4 = tid & 7;
    device const float4* B1p0 = (device const float4*)(B1p + br * 96u) + bc4;
    device const float4* B2p0 = (device const float4*)(B2p + br * 96u) + bc4;
    threadgroup float4* b1_st0 = (threadgroup float4*)(B1s + br * BS_LD + bc4 * 4);
    threadgroup float4* b1_st1 = (threadgroup float4*)(B1s + br * BS_LD + (bc4 + 8) * 4);
    threadgroup float4* b2_st0 = (threadgroup float4*)(B2s + br * BS_LD + bc4 * 4);
    threadgroup float4* b2_st1 = (threadgroup float4*)(B2s + br * BS_LD + (bc4 + 8) * 4);

    M8 C1_00(0), C1_01(0), C1_02(0), C1_10(0), C1_11(0), C1_12(0);
    M8 C1_20(0), C1_21(0), C1_22(0), C1_30(0), C1_31(0), C1_32(0);
    M8 C2_00(0), C2_01(0), C2_02(0), C2_10(0), C2_11(0), C2_12(0);
    M8 C2_20(0), C2_21(0), C2_22(0), C2_30(0), C2_31(0), C2_32(0);

    for (uint k = 0; k < 64; k += 16) {
        if (!TA) {
            uint ar = tid >> 2, ac4 = tid & 3;
            device const float4* Ap0 = (device const float4*)(Ap + ar * 64u + k) + ac4;
            ((threadgroup float4*)(As + (ar +  0) * AS_LD + ac4 * 4))[0] = Ap0[0];
            ((threadgroup float4*)(As + (ar + 32) * AS_LD + ac4 * 4))[0] = Ap0[32 * 16];
        } else {
            uint ar = tid >> 3, ac4 = tid & 7;
            device const float4* Ap0 = (device const float4*)(Ap + (k + ar) * 64u) + ac4;
            float4 a0 = Ap0[0], a1 = Ap0[8];
            uint off0 = (ac4 * 4) * AS_LD + ar;
            uint off1 = ((ac4 + 8) * 4) * AS_LD + ar;
            As[off0 + 0 * AS_LD] = a0.x; As[off0 + 1 * AS_LD] = a0.y; As[off0 + 2 * AS_LD] = a0.z; As[off0 + 3 * AS_LD] = a0.w;
            As[off1 + 0 * AS_LD] = a1.x; As[off1 + 1 * AS_LD] = a1.y; As[off1 + 2 * AS_LD] = a1.z; As[off1 + 3 * AS_LD] = a1.w;
        }
        *b1_st0 = B1p0[0]; *b2_st0 = B2p0[0];
        if (bc4 < 4) { *b1_st1 = B1p0[8]; *b2_st1 = B2p0[8]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            M8 Ma0 = ld_m8(a_sm +  0 * AS_LD + kk);
            M8 Ma1 = ld_m8(a_sm +  8 * AS_LD + kk);
            M8 Ma2 = ld_m8(a_sm + 16 * AS_LD + kk);
            M8 Ma3 = ld_m8(a_sm + 24 * AS_LD + kk);
            {
                M8 Mb0 = ld_m8(b1_sm + kk * BS_LD + 0), Mb1 = ld_m8(b1_sm + kk * BS_LD + 8), Mb2 = ld_m8(b1_sm + kk * BS_LD + 16);
                simdgroup_multiply_accumulate(C1_00, Ma0, Mb0, C1_00); simdgroup_multiply_accumulate(C1_01, Ma0, Mb1, C1_01); simdgroup_multiply_accumulate(C1_02, Ma0, Mb2, C1_02);
                simdgroup_multiply_accumulate(C1_10, Ma1, Mb0, C1_10); simdgroup_multiply_accumulate(C1_11, Ma1, Mb1, C1_11); simdgroup_multiply_accumulate(C1_12, Ma1, Mb2, C1_12);
                simdgroup_multiply_accumulate(C1_20, Ma2, Mb0, C1_20); simdgroup_multiply_accumulate(C1_21, Ma2, Mb1, C1_21); simdgroup_multiply_accumulate(C1_22, Ma2, Mb2, C1_22);
                simdgroup_multiply_accumulate(C1_30, Ma3, Mb0, C1_30); simdgroup_multiply_accumulate(C1_31, Ma3, Mb1, C1_31); simdgroup_multiply_accumulate(C1_32, Ma3, Mb2, C1_32);
            }
            {
                M8 Mb0 = ld_m8(b2_sm + kk * BS_LD + 0), Mb1 = ld_m8(b2_sm + kk * BS_LD + 8), Mb2 = ld_m8(b2_sm + kk * BS_LD + 16);
                simdgroup_multiply_accumulate(C2_00, Ma0, Mb0, C2_00); simdgroup_multiply_accumulate(C2_01, Ma0, Mb1, C2_01); simdgroup_multiply_accumulate(C2_02, Ma0, Mb2, C2_02);
                simdgroup_multiply_accumulate(C2_10, Ma1, Mb0, C2_10); simdgroup_multiply_accumulate(C2_11, Ma1, Mb1, C2_11); simdgroup_multiply_accumulate(C2_12, Ma1, Mb2, C2_12);
                simdgroup_multiply_accumulate(C2_20, Ma2, Mb0, C2_20); simdgroup_multiply_accumulate(C2_21, Ma2, Mb1, C2_21); simdgroup_multiply_accumulate(C2_22, Ma2, Mb2, C2_22);
                simdgroup_multiply_accumulate(C2_30, Ma3, Mb0, C2_30); simdgroup_multiply_accumulate(C2_31, Ma3, Mb1, C2_31); simdgroup_multiply_accumulate(C2_32, Ma3, Mb2, C2_32);
            }
        }
        B1p0 += 16 * 24;
        B2p0 += 16 * 24;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* d1 = O1p + (sm + fr) * 96u + sn + fc;
    device float* d2 = O2p + (sm + fr) * 96u + sn + fc;
    st_m8_dev(d1 +  0 * 96 + 0, C1_00); st_m8_dev(d1 +  0 * 96 + 8, C1_01); st_m8_dev(d1 +  0 * 96 + 16, C1_02);
    st_m8_dev(d1 +  8 * 96 + 0, C1_10); st_m8_dev(d1 +  8 * 96 + 8, C1_11); st_m8_dev(d1 +  8 * 96 + 16, C1_12);
    st_m8_dev(d1 + 16 * 96 + 0, C1_20); st_m8_dev(d1 + 16 * 96 + 8, C1_21); st_m8_dev(d1 + 16 * 96 + 16, C1_22);
    st_m8_dev(d1 + 24 * 96 + 0, C1_30); st_m8_dev(d1 + 24 * 96 + 8, C1_31); st_m8_dev(d1 + 24 * 96 + 16, C1_32);
    st_m8_dev(d2 +  0 * 96 + 0, C2_00); st_m8_dev(d2 +  0 * 96 + 8, C2_01); st_m8_dev(d2 +  0 * 96 + 16, C2_02);
    st_m8_dev(d2 +  8 * 96 + 0, C2_10); st_m8_dev(d2 +  8 * 96 + 8, C2_11); st_m8_dev(d2 +  8 * 96 + 16, C2_12);
    st_m8_dev(d2 + 16 * 96 + 0, C2_20); st_m8_dev(d2 + 16 * 96 + 8, C2_21); st_m8_dev(d2 + 16 * 96 + 16, C2_22);
    st_m8_dev(d2 + 24 * 96 + 0, C2_30); st_m8_dev(d2 + 24 * 96 + 8, C2_31); st_m8_dev(d2 + 24 * 96 + 16, C2_32);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_dual_out_nn(
    device const float* A, device const float* B1, device const float* B2,
    device float* O1, device float* O2,
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64 * 20];
    threadgroup float B1s[16 * 52];
    threadgroup float B2s[16 * 52];
    gdn_dual_out_impl<false>(A, B1, B2, O1, O2, As, B1s, B2s, tgp, tid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_dual_out_tn(
    device const float* A, device const float* B1, device const float* B2,
    device float* O1, device float* O2,
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64 * 20];
    threadgroup float B1s[16 * 52];
    threadgroup float B2s[16 * 52];
    gdn_dual_out_impl<true>(A, B1, B2, O1, O2, As, B1s, B2s, tgp, tid, sg, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_ddec_dot(
    device const float* dS, device const float* S, device float* out,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[8];
    device const float4* a = (device const float4*)(dS + tg * (D * D));
    device const float4* b = (device const float4*)(S + tg * (D * D));
    float acc = 0.0f;
    for (uint i = tid; i < (D * D) / 4; i += 256) acc += dot(a[i], b[i]);
    acc = simd_sum(acc);
    uint sg = tid / 32;
    uint lane = tid % 32;
    if (lane == 0) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) out[tg] = s;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_bwd_qk_elem(
    device const float* qk_raw, device const float* dM_qk, device const float* g_cum,
    device float* M_qk, device float* dqk_raw, device float* dG_qk,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float RowSum[C];
    threadgroup float ColSum[8][C];
    if (tid < C) G[tid] = g_cum[tg * C + tid];
    uint sg = tid / 32;
    uint lane = tid % 32;
    ColSum[sg][lane] = 0.0f;
    ColSum[sg][lane + 32] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = tg * C * C;
    for (uint r_off = 0; r_off < 8; r_off++) {
        uint i = sg * 8 + r_off;
        float gi = G[i];
        float r_acc = 0.0f;
        for (uint h2 = 0; h2 < 2; h2++) {
            uint j = lane + h2 * 32;
            uint idx = base + i * C + j;
            if (j <= i) {
                float raw_d = gi - G[j];
                float e = exp(clamp(raw_d, -20.0f, 20.0f));
                float qv = qk_raw[idx] * e;
                float dv = dM_qk[idx];
                M_qk[idx] = qv;
                dqk_raw[idx] = dv * e;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
                r_acc += mdg;
                ColSum[sg][j] += mdg;
            } else {
                M_qk[idx] = 0.0f;
                dqk_raw[idx] = 0.0f;
            }
        }
        r_acc = simd_sum(r_acc);
        if (lane == 0) RowSum[i] = r_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        float cs_v = 0.0f;
        for (uint s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_qk[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_bwd_wy_elem(
    device const float* dA_raw, device const float* kk, device const float* g_cum, device const float* bt,
    device float* dkk_sym, device float* dbt_A, device float* dG_A,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float B[C];
    threadgroup float RowSum[C];
    threadgroup float ColSum[8][C];
    if (tid < C) {
        G[tid] = g_cum[tg * C + tid];
        B[tid] = bt[tg * C + tid];
    }
    uint sg = tid / 32;
    uint lane = tid % 32;
    ColSum[sg][lane] = 0.0f;
    ColSum[sg][lane + 32] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = tg * C * C;
    for (uint r_off = 0; r_off < 8; r_off++) {
        uint i = sg * 8 + r_off;
        float gi = G[i];
        float bi = B[i];
        float r_acc = 0.0f;
        float b_acc = 0.0f;
        for (uint h2 = 0; h2 < 2; h2++) {
            uint j = lane + h2 * 32;
            uint idx = base + i * C + j;
            if (j < i) {
                float raw_d = gi - G[j];
                float e = exp(clamp(raw_d, -20.0f, 20.0f));
                float da = -dA_raw[idx];
                float kv = kk[idx];
                float da_e = da * e;
                float dkk_v = da_e * bi;
                dkk_sym[idx] = dkk_v;
                dkk_sym[base + j * C + i] = dkk_v;
                float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
                r_acc += mdg;
                ColSum[sg][j] += mdg;
                b_acc += da_e * kv;
            } else if (j == i) {
                dkk_sym[idx] = 0.0f;
            }
        }
        r_acc = simd_sum(r_acc);
        b_acc = simd_sum(b_acc);
        if (lane == 0) {
            RowSum[i] = r_acc;
            dbt_A[tg * C + i] = b_acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        float cs_v = 0.0f;
        for (uint s = 0; s < 8; s++) cs_v += ColSum[s][tid];
        dG_A[tg * C + tid] = RowSum[tid] - cs_v;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_fuse(
    device const float* o_state, device const float* o_local, device const float* g_c, device const float* o_norm_w,
    device float* o_sum_out, device float* o_rstd_out, device float* y_out,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint T_tot = N * C;
    uint sg = tid / 32;
    uint lane = tid % 32;
    float4 w4 = (lane < D4) ? ((device const float4*)o_norm_w)[lane] : float4(0.0f);
    for (uint step = 0; step < 8; step++) {
        uint row = step * 8 + sg;
        uint c_off = (tg * C + row) * D;
        uint bt_off = ((b * T_tot + c * C + row) * H + h) * D;
        float4 os = (lane < D4) ? (((device const float4*)(o_state + c_off))[lane]
                                 + ((device const float4*)(o_local + c_off))[lane]) : float4(0.0f);
        float rstd = rsqrt(simd_sum(dot(os, os)) / float(D) + 1e-6f);
        if (lane == 0) o_rstd_out[tg * C + row] = rstd;
        if (lane < D4) {
            ((device float4*)(o_sum_out + c_off))[lane] = os;
            float4 g4 = ((device const float4*)(g_c + c_off))[lane];
            ((device float4*)(y_out + bt_off))[lane] = (os * rstd * w4) * (g4 / (1.0f + exp(-g4)));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_bwd(
    device const float* dy, device const float* o_sum, device const float* o_rstd,
    device const float* g_c, device const float* o_norm_w,
    device float* do_out, device float* dqkvg, device float* dw_part,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float4 W_acc[8][D4];
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint T_tot = N * C;
    uint sg = tid / 32;
    uint lane = tid % 32;
    float4 w4 = (lane < D4) ? ((device const float4*)o_norm_w)[lane] : float4(0.0f);
    float4 dw_local = float4(0.0f);
    for (uint step = 0; step < 8; step++) {
        uint row = step * 8 + sg;
        uint tok = b * T_tot + c * C + row;
        uint c_off = (tg * C + row) * D;
        uint bt_off = (tok * H + h) * D;
        uint dg_off = tok * (4 * HD_TOT) + 3 * HD_TOT + h * D;
        float rstd = o_rstd[tg * C + row];
        float4 dy4 = (lane < D4) ? ((device const float4*)(dy + bt_off))[lane] : float4(0.0f);
        float4 os4 = (lane < D4) ? ((device const float4*)(o_sum + c_off))[lane] : float4(0.0f);
        float4 g4  = (lane < D4) ? ((device const float4*)(g_c + c_off))[lane] : float4(0.0f);
        float4 sig = 1.0f / (1.0f + exp(-g4));
        float4 sg4 = g4 * sig;
        float4 norm4 = os4 * rstd;
        float coeff = (simd_sum(dot(dy4 * sg4 * w4, os4)) * rstd * rstd * rstd) / float(D);
        if (lane < D4) {
            float4 dsg = sig * (1.0f + g4 * (1.0f - sig));
            ((device float4*)(dqkvg + dg_off))[lane] = dy4 * (norm4 * w4) * dsg;
            ((device float4*)(do_out + c_off))[lane] = dy4 * sg4 * w4 * rstd - os4 * coeff;
            dw_local += dy4 * sg4 * norm4;
        }
    }
    if (lane < D4) W_acc[sg][lane] = dw_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < D4) {
        float4 s = float4(0.0f);
        for (uint k = 0; k < 8; k++) s += W_acc[k][lane];
        ((device float4*)(dw_part + tg * D))[lane] = s;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_in_bwd(
    device const float* dq_in, device const float* dk_in, device const float* drhs_w, device const float* drhs_u,
    device const float* dk_end, device const float* dq_sc,
    device const float* q_n, device const float* k_n, device const float* v_c,
    device const float* q_inv, device const float* k_inv, device const float* g_cum,
    device const float* bt, device const float* a_c,
    device const float* dG_qk, device const float* dG_A, device const float* dbt_A, device const float* d_dec,
    device float* dqkvg, device float* dab,
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float G[C];
    threadgroup float B_s[C];
    threadgroup float DG[C];
    threadgroup float DKEND_G[C];
    uint bh = tg / N;
    uint c = tg % N;
    uint b = bh / H;
    uint h = bh % H;
    uint T_tot = N * C;
    if (tid < C) {
        G[tid] = g_cum[tg * C + tid];
        B_s[tid] = bt[tg * C + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_end = G[C - 1];
    uint sg = tid / 32;
    uint lane = tid % 32;
    for (uint step = 0; step < 8; step++) {
        uint row = step * 8 + sg;
        uint id1 = tg * C + row;
        uint c_off = id1 * D;
        uint tok = b * T_tot + c * C + row;
        uint tok_off = tok * (4 * HD_TOT) + h * D;
        float gv = G[row];
        float bv = B_s[row];
        float g_exp = exp(gv);
        float ge_raw = g_end - gv;
        float ke_exp = exp(clamp(ge_raw, -20.0f, 20.0f));
        float ke_in = (ge_raw > -20.0f && ge_raw < 20.0f) ? 1.0f : 0.0f;
        float q_i = q_inv[id1];
        float k_i = k_inv[id1];
        float bt_gexp = bv * g_exp;
        float4 q4 = float4(0), k4 = float4(0), v4 = float4(0);
        float4 dqs = float4(0), drw = float4(0), dru = float4(0), dke = float4(0), dq_t = float4(0), dk_t = float4(0);
        if (lane < D4) {
            q4 = ((device const float4*)(q_n + c_off))[lane];
            k4 = ((device const float4*)(k_n + c_off))[lane];
            v4 = ((device const float4*)(v_c + c_off))[lane];
            dqs = ((device const float4*)(dq_sc + c_off))[lane];
            drw = ((device const float4*)(drhs_w + c_off))[lane];
            dru = ((device const float4*)(drhs_u + c_off))[lane];
            dke = ((device const float4*)(dk_end + c_off))[lane];
            dq_t = ((device const float4*)(dq_in + c_off))[lane] + dqs * g_exp;
            dk_t = ((device const float4*)(dk_in + c_off))[lane] + dke * ke_exp + drw * bt_gexp;
        }
        float dG_qsc = simd_sum(dot(dqs, q4 * g_exp));
        float dG_rw  = simd_sum(dot(drw, k4 * bt_gexp));
        float dG_ke  = simd_sum(dot(dke, k4 * ke_exp)) * ke_in;
        float dbt_rw = simd_sum(dot(drw, k4 * g_exp));
        float dbt_ru = simd_sum(dot(dru, v4));
        float dq_dot_q = simd_sum(dot(dq_t, q4));
        float dk_dot_k = simd_sum(dot(dk_t, k4));
        if (lane < D4) {
            float q_proj = (q_i < 9.99999e5f) ? dq_dot_q : 0.0f;
            float k_proj = (k_i < 9.99999e5f) ? dk_dot_k : 0.0f;
            ((device float4*)(dqkvg + tok_off))[lane]              = (dq_t - q4 * q_proj) * q_i;
            ((device float4*)(dqkvg + tok_off + HD_TOT))[lane]     = (dk_t - k4 * k_proj) * k_i;
            ((device float4*)(dqkvg + tok_off + 2 * HD_TOT))[lane] = dru * bv;
        }
        if (lane == 0) {
            DKEND_G[row] = dG_ke;
            DG[row] = dG_qk[id1] + dG_A[id1] + dG_qsc + dG_rw - dG_ke;
            dab[tok * (2 * H) + H + h] = (dbt_A[id1] + dbt_rw + dbt_ru) * bv * (1.0f - bv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum_ke = 0.0f;
        for (uint m = 0; m < C; m++) sum_ke += DKEND_G[m];
        DG[C - 1] += sum_ke + d_dec[tg] * exp(g_end);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        uint rtid = (C - 1) - tid;
        DKEND_G[tid] = simd_prefix_inclusive_sum(DG[rtid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        uint rtid = (C - 1) - tid;
        float dla = (tid >= 32) ? (DKEND_G[tid] + DKEND_G[31]) : DKEND_G[tid];
        float av_r = a_c[tg * C + rtid];
        float la_r = (av_r >= 0.0f) ? (-log(1.0f + exp(-av_r))) : (av_r - log(1.0f + exp(av_r)));
        float sig_a = 1.0f / (1.0f + exp(-av_r));
        uint tok_r = b * T_tot + c * C + rtid;
        dab[tok_r * (2 * H) + h] = (la_r > -8.0f) ? (dla * (1.0f - sig_a)) : 0.0f;
    }
}
"""

_GDN_LIBS = {}
_STEEL_LIBS = {}


def _get_gdn_lib(cs, hd, n_chunks, num_heads):
    key = (int(cs), int(hd), int(n_chunks), int(num_heads))
    lib = _GDN_LIBS.get(key)
    if lib is None:
        src = (
            _GDN_METAL_SRC.replace("__C__", str(int(cs)))
            .replace("__D__", str(int(hd)))
            .replace("__N__", str(int(n_chunks)))
            .replace("__H__", str(int(num_heads)))
        )
        lib = _GDN_LIBS[key] = torch.mps.compile_shader(src)
    return lib


def _steel_bmm(a, b, out, M, N, K, ta, tb, lda, ldb, tiles, bhn, astr, bstr, add_out=False):
    """Batched MLX Steel fp32 GEMM over ``bhn`` contiguous slices, optionally accumulating into ``out``."""
    bm, bn, bk, wm, wn = tiles
    tn, tm = -(-N // bn), -(-M // bm)
    db = M * N
    key = (M, N, K, ta, tb, lda, ldb, db, bhn, astr, bstr, tiles, add_out)
    lib = _STEEL_LIBS.get(key)
    if lib is None:
        tf = lambda x: "true" if x else "false"
        pre = (
            f"constant constexpr mlx::steel::GEMMParams MLXG_PARAMS = {{{int(M)}, {int(N)}, {int(K)}, {int(lda)}, {int(ldb)}, {int(N)}, {int(tn)}, {int(tm)}, {int(astr)}, {int(bstr)}, {int(db)}, 0, {int(K // bk)}, 1}};\n"
            f"constant constexpr mlx::steel::GEMMAddMMParams MLXG_ADDMM_PARAMS = {{{int(N)}, 1, {int(db)}, 1.0f, 1.0f}};\n"
            f"constant int MLXG_BSHAPE[] = {{{int(bhn)}}};\n"
            f"constant int64_t MLXG_BSTRIDES[] = {{{int(astr)}, {int(bstr)}}};"
        )
        src = (
            _MLX_GEMM.replace("MLXG_PRELUDE", pre)
            .replace("MLXG_HAS_BATCH", "false")
            .replace("MLXG_USE_OUT_SOURCE", tf(add_out))
            .replace("MLXG_DO_AXPBY", "false")
            .replace("MLXG_ALIGN_M", tf(M % bm == 0))
            .replace("MLXG_ALIGN_N", tf(N % bn == 0))
            .replace("MLXG_ALIGN_K", tf(K % bk == 0))
            .replace(
                "const device T* C = nullptr; const constant GEMMAddMMParams* addmm_params = nullptr;",
                f"const device T* C = {'D' if add_out else 'nullptr'}; const constant GEMMAddMMParams* addmm_params = &MLXG_ADDMM_PARAMS;",
            )
        )
        inst = f"gemm<float, {bm}, {bn}, {bk}, {wm}, {wn}, {tf(ta)}, {tf(tb)}, float>"
        lib = _STEEL_LIBS[key] = torch.mps.compile_shader(
            _MLX_COMMON + src + f'\ntemplate [[host_name("mx_gemm")]] [[kernel]] decltype({inst}) {inst};\n'
        )
    lib.mx_gemm(a, b, out, threads=(tn * 32, tm * wn, bhn * wm), group_size=(32, wn, wm))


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
    cd_str = cs * hd
    cc_str = cs * cs
    dd_str = hd * hd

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
        qkvg,
        ab,
        q_n,
        k_n,
        v_c,
        g_c,
        a_c,
        rhs_w,
        rhs_u,
        k_end,
        q_sc,
        g_cum,
        bt,
        dec,
        q_inv,
        k_inv,
        threads=BHN * 256,
        group_size=256,
    )

    kk = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    _steel_bmm(k_n, k_n, kk, cs, cs, hd, False, True, hd, hd, (64, 64, 16, 2, 2), BHN, cd_str, cd_str)
    a_inv = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    lib.gdn_wy_inv_fast(kk, g_cum, bt, a_inv, threads=BHN * 256, group_size=256)
    del kk

    w_all = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    u_all = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_dual_out_nn(a_inv, rhs_w, rhs_u, w_all, u_all, threads=(2 * 128, BHN), group_size=(128, 1))
    del rhs_w, rhs_u

    S_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
    u_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_state_fwd(
        w_all,
        u_all,
        k_end,
        dec,
        S_hist,
        u_adj,
        threads=BH * (hd // 32) * 256,
        group_size=256,
    )
    del k_end

    o_state = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(
        q_sc,
        S_hist.view(BHN, hd, hd),
        o_state,
        cs,
        hd,
        hd,
        False,
        False,
        hd,
        hd,
        (64, 32, 16, 2, 2),
        BHN,
        cd_str,
        dd_str,
    )
    del q_sc

    qk = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    lib.gdn_qk_causal_fused(q_n, k_n, g_cum, qk, threads=BHN * 128, group_size=128)
    o_local = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(qk, u_adj, o_local, cs, hd, cs, False, False, cs, hd, (64, 32, 16, 2, 2), BHN, cc_str, cd_str)
    del qk

    o_sum = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    o_rstd = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    y_out = torch.empty((B, T, nh * hd), dtype=torch.float32, device=dev)
    lib.gdn_out_fuse(
        o_state,
        o_local,
        g_c,
        o_norm_w,
        o_sum,
        o_rstd,
        y_out,
        threads=BHN * 256,
        group_size=256,
    )
    del o_state, o_local
    return (
        y_out,
        q_n,
        k_n,
        v_c,
        g_c,
        a_c,
        q_inv,
        k_inv,
        g_cum,
        bt,
        dec,
        a_inv,
        w_all,
        u_all,
        u_adj,
        S_hist,
        o_sum,
        o_rstd,
    )


def _gdn_bwd_impl(
    o_norm_w,
    q_n,
    k_n,
    v_c,
    g_c,
    a_c,
    q_inv,
    k_inv,
    g_cum,
    bt,
    dec,
    a_inv,
    w_all,
    u_all,
    u_adj,
    S_hist,
    o_sum,
    o_rstd,
    dy,
    cs,
    nh,
    hd,
):
    dy = dy.contiguous()
    B, T, _ = dy.shape
    N = T // cs
    BH = B * nh
    BHN = BH * N
    lib = _get_gdn_lib(cs, hd, N, nh)
    dev = dy.device
    cd_str = cs * hd
    cc_str = cs * cs
    dd_str = hd * hd
    S_f = S_hist.view(BHN, hd, hd)

    dqkvg = torch.empty((B, T, 4 * nh * hd), dtype=torch.float32, device=dev)
    dab = torch.empty((B, T, 2 * nh), dtype=torch.float32, device=dev)
    do_c = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    dw_part = torch.empty((BHN, hd), dtype=torch.float32, device=dev)
    lib.gdn_out_bwd(
        dy,
        o_sum,
        o_rstd,
        g_c,
        o_norm_w,
        do_c,
        dqkvg,
        dw_part,
        threads=BHN * 256,
        group_size=256,
    )
    d_onorm_w = dw_part.sum(dim=0)
    del dw_part

    q_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    k_end = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_recompute_qk(q_n, k_n, g_cum, q_sc, k_end, threads=BHN * 256, group_size=256)

    dq_sc = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(do_c, S_f, dq_sc, cs, hd, hd, False, True, hd, hd, (64, 32, 16, 2, 2), BHN, cd_str, dd_str)
    dS_from_o = torch.empty((BHN, hd, hd), dtype=torch.float32, device=dev)
    _steel_bmm(q_sc, do_c, dS_from_o, hd, hd, cs, True, False, hd, hd, (32, 32, 16, 2, 2), BHN, cd_str, cd_str)
    del q_sc

    dM_qk = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    _steel_bmm(do_c, u_adj, dM_qk, cs, cs, hd, False, True, hd, hd, (64, 64, 16, 2, 2), BHN, cd_str, cd_str)
    qk_raw = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    _steel_bmm(q_n, k_n, qk_raw, cs, cs, hd, False, True, hd, hd, (64, 64, 16, 2, 2), BHN, cd_str, cd_str)
    M_qk = torch.empty_like(qk_raw)
    dqk_raw = torch.empty_like(qk_raw)
    dG_qk = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    lib.gdn_bwd_qk_elem(qk_raw, dM_qk, g_cum, M_qk, dqk_raw, dG_qk, threads=BHN * 256, group_size=256)
    del qk_raw, dM_qk

    du_from_o = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(M_qk, do_c, du_from_o, cs, hd, cs, True, False, cs, hd, (64, 32, 16, 2, 2), BHN, cc_str, cd_str)
    del M_qk
    dq_in = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(dqk_raw, k_n, dq_in, cs, hd, cs, False, False, cs, hd, (64, 32, 16, 2, 2), BHN, cc_str, cd_str)
    dk_in = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(dqk_raw, q_n, dk_in, cs, hd, cs, True, False, cs, hd, (64, 32, 16, 2, 2), BHN, cc_str, cd_str)
    del dqk_raw

    dS_hist = torch.empty((BH, N, hd, hd), dtype=torch.float32, device=dev)
    du_adj = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_state_bwd(
        w_all,
        k_end,
        dec,
        dS_from_o,
        du_from_o,
        dS_hist,
        du_adj,
        threads=BH * (hd // 32) * 256,
        group_size=256,
    )
    del dS_from_o, du_from_o, k_end
    dS_f = dS_hist.view(BHN, hd, hd)

    dk_end = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    _steel_bmm(u_adj, dS_f, dk_end, cs, hd, hd, False, True, hd, hd, (64, 32, 16, 2, 2), BHN, cd_str, dd_str)
    d_dec = torch.empty((BHN,), dtype=torch.float32, device=dev)
    lib.gdn_ddec_dot(dS_f, S_f, d_dec, threads=BHN * 256, group_size=256)
    dw = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_neg_nt_64x48(du_adj, S_f, dw, threads=(2 * 128, BHN), group_size=(128, 1))
    del dS_hist, dS_f

    drhs_w = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    drhs_u = torch.empty((BHN, cs, hd), dtype=torch.float32, device=dev)
    lib.gdn_dual_out_tn(a_inv, dw, du_adj, drhs_w, drhs_u, threads=(2 * 128, BHN), group_size=(128, 1))
    del dw, du_adj

    dA_raw = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    lib.gdn_da_dual_k(drhs_w, w_all, drhs_u, u_all, dA_raw, threads=BHN * 128, group_size=128)
    kk = torch.empty((BHN, cs, cs), dtype=torch.float32, device=dev)
    _steel_bmm(k_n, k_n, kk, cs, cs, hd, False, True, hd, hd, (64, 64, 16, 2, 2), BHN, cd_str, cd_str)
    dkk_sym = torch.empty_like(dA_raw)
    dbt_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    dG_A = torch.empty((BHN, cs), dtype=torch.float32, device=dev)
    lib.gdn_bwd_wy_elem(dA_raw, kk, g_cum, bt, dkk_sym, dbt_A, dG_A, threads=BHN * 256, group_size=256)
    del dA_raw, kk

    _steel_bmm(
        dkk_sym, k_n, dk_in, cs, hd, cs, False, False, cs, hd, (64, 32, 16, 2, 2), BHN, cc_str, cd_str, add_out=True
    )
    del dkk_sym

    lib.gdn_in_bwd(
        dq_in,
        dk_in,
        drhs_w,
        drhs_u,
        dk_end,
        dq_sc,
        q_n,
        k_n,
        v_c,
        q_inv,
        k_inv,
        g_cum,
        bt,
        a_c,
        dG_qk,
        dG_A,
        dbt_A,
        d_dec,
        dqkvg,
        dab,
        threads=BHN * 256,
        group_size=256,
    )
    return dqkvg, dab, d_onorm_w


def _gdn_register_ops():
    """Expose Metal Gated DeltaNet as custom ops so torch.compile keeps one graph per block."""
    if hasattr(torch.ops, "crowdgpt") and hasattr(torch.ops.crowdgpt, "deltanet_metal_fwd"):
        return True
    lib = torch.library

    @lib.custom_op("crowdgpt::deltanet_metal_fwd", mutates_args=())
    def _fwd_op(
        qkvg: torch.Tensor,
        ab: torch.Tensor,
        o_norm_w: torch.Tensor,
        cs: int,
        nh: int,
        hd: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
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
            e(B, T, nh * hd),
            e(BHN, cs, hd),
            e(BHN, cs, hd),
            e(BHN, cs, hd),
            e(BHN, cs, hd),
            e(BHN, cs),
            e(BHN, cs),
            e(BHN, cs),
            e(BHN, cs),
            e(BHN, cs),
            e(BHN),
            e(BHN, cs, cs),
            e(BHN, cs, hd),
            e(BHN, cs, hd),
            e(BHN, cs, hd),
            e(BH, N, hd, hd),
            e(BHN, cs, hd),
            e(BHN, cs),
        )

    @lib.custom_op("crowdgpt::deltanet_metal_bwd", mutates_args=())
    def _bwd_op(
        o_norm_w: torch.Tensor,
        q_n: torch.Tensor,
        k_n: torch.Tensor,
        v_c: torch.Tensor,
        g_c: torch.Tensor,
        a_c: torch.Tensor,
        q_inv: torch.Tensor,
        k_inv: torch.Tensor,
        g_cum: torch.Tensor,
        bt: torch.Tensor,
        dec: torch.Tensor,
        a_inv: torch.Tensor,
        w_all: torch.Tensor,
        u_all: torch.Tensor,
        u_adj: torch.Tensor,
        S_hist: torch.Tensor,
        o_sum: torch.Tensor,
        o_rstd: torch.Tensor,
        dy: torch.Tensor,
        cs: int,
        nh: int,
        hd: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn_bwd_impl(
            o_norm_w,
            q_n,
            k_n,
            v_c,
            g_c,
            a_c,
            q_inv,
            k_inv,
            g_cum,
            bt,
            dec,
            a_inv,
            w_all,
            u_all,
            u_adj,
            S_hist,
            o_sum,
            o_rstd,
            dy,
            cs,
            nh,
            hd,
        )

    @_bwd_op.register_fake
    def _(
        o_norm_w,
        q_n,
        k_n,
        v_c,
        g_c,
        a_c,
        q_inv,
        k_inv,
        g_cum,
        bt,
        dec,
        a_inv,
        w_all,
        u_all,
        u_adj,
        S_hist,
        o_sum,
        o_rstd,
        dy,
        cs,
        nh,
        hd,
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
            *ctx.saved_tensors,
            dy.contiguous(),
            ctx.cs,
            ctx.nh,
            ctx.hd,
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
except Exception as _gdn_exc:  # noqa: BLE001  # pragma: no cover - old torch or registration clash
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
        qkvg,
        ab,
        o_norm_w,
        int(chunk_size),
        int(num_heads),
        int(head_dim),
    )
    return y
