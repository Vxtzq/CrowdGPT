// Apple Silicon Metal Gated DeltaNet kernels (fp32, chunk_size = 64, head_dim = 96).
//
// Zero-spill direct-Morton 16 KiB state recurrence (`gdn_state_fwd`, `gdn_state_bwd`),
// block-recursive simdgroup_matrix 64x64 WY inverse (`gdn_wy_inv_fast`), fused
// `gdn_qk_causal_fused`, `gdn_da_dual_k`, `gdn_neg_nt_64x48`, dual-output
// `gdn_dual_out_nn`/`gdn_dual_out_tn`, and coalesced float4 IO/elementwise passes.
// Parameterized at runtime via `GdnParams` (zero per-shape recompilation).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

typedef simdgroup_matrix<float, 8, 8> M8;

constant constexpr uint GDN_C   = 64u;
constant constexpr uint GDN_D   = 96u;
constant constexpr uint GDN_D4  = GDN_D / 4u;  // 24
constant constexpr uint GDN_BV  = 32u;
constant constexpr uint GDN_NV  = GDN_D / GDN_BV; // 3 slices of 32 cols
constant constexpr uint GDN_CP  = GDN_C + 4u;  // 68
constant constexpr uint GDN_BVP = GDN_BV + 4u; // 36

struct GdnParams {
    uint N;   // T / 64
    uint H;   // num_heads
    uint B;   // batch
    uint BHN; // B * H * N
};
static_assert(sizeof(GdnParams) == 16, "GdnParams layout mismatch");

inline M8 gdn_ld_m8(threadgroup const float* p) {
    M8 m;
    float2 v = *(threadgroup const float2*)p;
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
    return m;
}
inline M8 gdn_ld_m8_t(threadgroup const float* p, uint ld) {
    M8 m;
    m.thread_elements()[0] = p[0];
    m.thread_elements()[1] = p[ld];
    return m;
}
inline void gdn_st_m8_tg(threadgroup float* p, M8 m) {
    *(threadgroup float2*)p = float2(m.thread_elements()[0], m.thread_elements()[1]);
}
inline M8 gdn_ld_m8_dev(device const float* p) {
    M8 m;
    float2 v = *(device const float2*)p;
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
    return m;
}
inline void gdn_st_m8_dev(device float* p, M8 m) {
    *(device float2*)p = float2(m.thread_elements()[0], m.thread_elements()[1]);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_in_prep(
    device const float* q_flat [[buffer(0)]],
    device const float* k_flat [[buffer(1)]],
    device const float* v_flat [[buffer(2)]],
    device const float* g_flat [[buffer(3)]],
    device const float* alpha_flat [[buffer(4)]],
    device const float* beta_flat [[buffer(5)]],
    device float* q_n [[buffer(6)]],
    device float* k_n [[buffer(7)]],
    device float* v_c [[buffer(8)]],
    device float* g_c [[buffer(9)]],
    device float* a_c [[buffer(10)]],
    device float* rhs_w [[buffer(11)]],
    device float* rhs_u [[buffer(12)]],
    device float* k_end [[buffer(13)]],
    device float* q_sc [[buffer(14)]],
    device float* g_cum [[buffer(15)]],
    device float* bt_out [[buffer(16)]],
    device float* dec_out [[buffer(17)]],
    device float* q_inv_out [[buffer(18)]],
    device float* k_inv_out [[buffer(19)]],
    constant GdnParams& p [[buffer(20)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float G[GDN_C];
    threadgroup float B_s[GDN_C];
    const uint bh = tg / p.N;
    const uint c = tg % p.N;
    const uint b = bh / p.H;
    const uint h = bh % p.H;
    const uint T_tot = p.N * GDN_C;
    const ulong hd_tot = ulong(p.H) * GDN_D;

    if (tid < GDN_C) {
        const ulong tok = ulong(b) * T_tot + ulong(c) * GDN_C + tid;
        const ulong ab_off = tok * p.H + h;
        const float av = alpha_flat[ab_off];
        const float bv_raw = beta_flat[ab_off];
        a_c[ulong(tg) * GDN_C + tid] = av;
        float la = (av >= 0.0f) ? (-log(1.0f + exp(-av))) : (av - log(1.0f + exp(av)));
        la = max(la, -8.0f);
        const float bv = 1.0f / (1.0f + exp(-bv_raw));
        bt_out[ulong(tg) * GDN_C + tid] = bv;
        B_s[tid] = bv;
        G[tid] = simd_prefix_inclusive_sum(la);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GDN_C) {
        const float g_val = (tid >= 32u) ? (G[tid] + G[31]) : G[tid];
        G[tid] = g_val;
        g_cum[ulong(tg) * GDN_C + tid] = g_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_end_val = G[GDN_C - 1u];
    if (tid == 0u) dec_out[tg] = exp(g_end_val);

    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    for (uint step = 0u; step < 8u; step++) {
        const uint row = step * 8u + sg;
        const ulong tok = ulong(b) * T_tot + ulong(c) * GDN_C + row;
        const ulong tok_off = tok * hd_tot + ulong(h) * GDN_D;
        const ulong dst_off = (ulong(tg) * GDN_C + row) * GDN_D;

        const float4 q4 = (lane < GDN_D4) ? ((device const float4*)(q_flat + tok_off))[lane] : float4(0.0f);
        const float4 k4 = (lane < GDN_D4) ? ((device const float4*)(k_flat + tok_off))[lane] : float4(0.0f);
        const float q_inv = 1.0f / max(sqrt(simd_sum(dot(q4, q4))), 1e-6f);
        const float k_inv = 1.0f / max(sqrt(simd_sum(dot(k4, k4))), 1e-6f);
        if (lane == 0u) {
            q_inv_out[ulong(tg) * GDN_C + row] = q_inv;
            k_inv_out[ulong(tg) * GDN_C + row] = k_inv;
        }
        if (lane < GDN_D4) {
            const float gv = G[row];
            const float bv = B_s[row];
            const float g_exp = exp(gv);
            const float ke_exp = exp(clamp(g_end_val - gv, -20.0f, 20.0f));
            const float4 qn = q4 * q_inv;
            const float4 kn = k4 * k_inv;
            const float4 v4 = ((device const float4*)(v_flat + tok_off))[lane];
            const float4 g4 = ((device const float4*)(g_flat + tok_off))[lane];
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
kernel void gdn_wy_inv_fast(
    device const float* kk [[buffer(0)]],
    device const float* g_cum [[buffer(1)]],
    device const float* bt [[buffer(2)]],
    device float* a_inv [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float A[GDN_C][GDN_CP];
    threadgroup float Tmp[32][36];
    threadgroup float G[GDN_C];
    threadgroup float B[GDN_C];
    const ulong base_1d = ulong(tg) * GDN_C;
    const ulong base_2d = ulong(tg) * GDN_C * GDN_C;
    if (tid < GDN_C) {
        G[tid] = g_cum[base_1d + tid];
        B[tid] = bt[base_1d + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < GDN_C * GDN_C; idx += 256u) {
        const uint i = idx / GDN_C;
        const uint j = idx % GDN_C;
        float val = 0.0f;
        if (i == j) val = 1.0f;
        else if (j < i) val = B[i] * exp(clamp(G[i] - G[j], -20.0f, 20.0f)) * kk[base_2d + idx];
        A[i][j] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    if (sg < 4u) {
        const uint b0 = sg * 16u;
        for (uint i = 1u; i < 16u; i++) {
            float sum = 0.0f;
            if (lane < i) {
                sum = A[b0 + i][b0 + lane];
                for (uint m = lane + 1u; m < i; m++) sum = fma(A[b0 + i][b0 + m], A[b0 + m][b0 + lane], sum);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) A[b0 + i][b0 + lane] = -sum;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint half_id = sg / 4u;
        const uint tile = sg % 4u;
        const uint tr = (tile / 2u) * 8u;
        const uint tc = (tile % 2u) * 8u;
        const uint r0 = half_id * 32u + 16u;
        const uint c0 = half_id * 32u;
        M8 Acc(0);
        for (uint k = 0u; k < 16u; k += 8u) {
            M8 I1, L21;
            simdgroup_load(I1, &A[r0 + tr][r0 + k], GDN_CP);
            simdgroup_load(L21, &A[r0 + k][c0 + tc], GDN_CP);
            simdgroup_multiply_accumulate(Acc, I1, L21, Acc);
        }
        simdgroup_store(Acc, &Tmp[half_id * 16u + tr][tc], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint half_id = sg / 4u;
        const uint tile = sg % 4u;
        const uint tr = (tile / 2u) * 8u;
        const uint tc = (tile % 2u) * 8u;
        const uint r0 = half_id * 32u + 16u;
        const uint c0 = half_id * 32u;
        M8 Acc(0);
        for (uint k = 0u; k < 16u; k += 8u) {
            M8 T8, I0;
            simdgroup_load(T8, &Tmp[half_id * 16u + tr][k], 36);
            simdgroup_load(I0, &A[c0 + k][c0 + tc], GDN_CP);
            simdgroup_multiply_accumulate(Acc, T8, I0, Acc);
        }
        thread auto& e = Acc.thread_elements();
        e[0] = -e[0];
        e[1] = -e[1];
        simdgroup_store(Acc, &A[r0 + tr][c0 + tc], GDN_CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint tr = (sg / 2u) * 8u;
        const uint tc0 = (sg % 2u) * 16u;
        M8 Acc0(0), Acc1(0);
        for (uint k = 0u; k < 32u; k += 8u) {
            M8 Ib, L0, L1;
            simdgroup_load(Ib, &A[32u + tr][32u + k], GDN_CP);
            simdgroup_load(L0, &A[32u + k][tc0], GDN_CP);
            simdgroup_load(L1, &A[32u + k][tc0 + 8u], GDN_CP);
            simdgroup_multiply_accumulate(Acc0, Ib, L0, Acc0);
            simdgroup_multiply_accumulate(Acc1, Ib, L1, Acc1);
        }
        simdgroup_store(Acc0, &Tmp[tr][tc0], 36);
        simdgroup_store(Acc1, &Tmp[tr][tc0 + 8u], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint tr = (sg / 2u) * 8u;
        const uint tc0 = (sg % 2u) * 16u;
        M8 Acc0(0), Acc1(0);
        for (uint k = 0u; k < 32u; k += 8u) {
            M8 T8, It0, It1;
            simdgroup_load(T8, &Tmp[tr][k], 36);
            simdgroup_load(It0, &A[k][tc0], GDN_CP);
            simdgroup_load(It1, &A[k][tc0 + 8u], GDN_CP);
            simdgroup_multiply_accumulate(Acc0, T8, It0, Acc0);
            simdgroup_multiply_accumulate(Acc1, T8, It1, Acc1);
        }
        thread auto& e0 = Acc0.thread_elements();
        e0[0] = -e0[0];
        e0[1] = -e0[1];
        thread auto& e1 = Acc1.thread_elements();
        e1[0] = -e1[0];
        e1[1] = -e1[1];
        simdgroup_store(Acc0, &A[32u + tr][tc0], GDN_CP);
        simdgroup_store(Acc1, &A[32u + tr][tc0 + 8u], GDN_CP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < GDN_C * GDN_C; idx += 256u) a_inv[base_2d + idx] = A[idx / GDN_C][idx % GDN_C];
}

// 256 threads (8 sgs = 4 K-groups x 2 V-halves of 16 cols), exact 16,384 B SRAM -> 2 TGs/core.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_state_fwd(
    device const float* w_all [[buffer(0)]],
    device const float* u_all [[buffer(1)]],
    device const float* k_end_all [[buffer(2)]],
    device const float* dec_all [[buffer(3)]],
    device float* S_hist [[buffer(4)]],
    device float* u_adj_all [[buffer(5)]],
    constant GdnParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float SU_buf[GDN_C * GDN_BVP]; // 9,216 B
    threadgroup float WK_s[64 * 28];           // 7,168 B -> total = 16,384 B

    const uint bh = tg / GDN_NV;
    const uint vb = tg % GDN_NV;
    const uint v0 = vb * GDN_BV;
    const uint kg = sg >> 1;
    const uint vg = sg & 1u;
    const uint r_base = kg * 24u;
    const uint r_sg = sg * 8u;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);

    threadgroup float* su_st_s = SU_buf + fr * GDN_BVP + vg * 16u + fc;
    threadgroup const float* wk_ld = WK_s + (r_sg + fr) * 28u + fc;
    threadgroup const float* su_ld = SU_buf + fr * GDN_BVP + fc;
    threadgroup float* su_st_u = SU_buf + (r_sg + fr) * GDN_BVP + fc;
    threadgroup const float* su_ld_v = SU_buf + fr * GDN_BVP + vg * 16u + fc;
    threadgroup const float* k16_ld_t = WK_s + fc * 100u + (r_base + fr);

    const uint wr0 = ltid / 6u, wc0 = ltid % 6u;
    const uint wr1 = (ltid + 256u) / 6u, wc1 = (ltid + 256u) % 6u;
    const uint kr0 = ltid / 24u, kc0 = ltid % 24u;
    const uint kr1 = (ltid + 256u) / 24u, kc1 = (ltid + 256u) % 24u;

    M8 S00(0), S01(0), S10(0), S11(0), S20(0), S21(0);

    for (uint c = 0u; c < p.N; c++) {
        const ulong cd_off = (ulong(bh) * p.N + c) * (GDN_C * GDN_D);
        const ulong dd_off = (ulong(bh) * p.N + c) * (GDN_D * GDN_D);

        device float* sd = S_hist + dd_off + (r_base + fr) * GDN_D + v0 + vg * 16u + fc;
        gdn_st_m8_dev(sd +  0 * GDN_D + 0, S00); gdn_st_m8_dev(sd +  0 * GDN_D + 8, S01);
        gdn_st_m8_dev(sd +  8 * GDN_D + 0, S10); gdn_st_m8_dev(sd +  8 * GDN_D + 8, S11);
        gdn_st_m8_dev(sd + 16 * GDN_D + 0, S20); gdn_st_m8_dev(sd + 16 * GDN_D + 8, S21);

        M8 WS0(0), WS1(0), WS2(0), WS3(0);
        for (uint k_blk = 0u; k_blk < 4u; k_blk++) {
            if (kg == k_blk) {
                gdn_st_m8_tg(su_st_s +  0 * GDN_BVP + 0, S00); gdn_st_m8_tg(su_st_s +  0 * GDN_BVP + 8, S01);
                gdn_st_m8_tg(su_st_s +  8 * GDN_BVP + 0, S10); gdn_st_m8_tg(su_st_s +  8 * GDN_BVP + 8, S11);
                gdn_st_m8_tg(su_st_s + 16 * GDN_BVP + 0, S20); gdn_st_m8_tg(su_st_s + 16 * GDN_BVP + 8, S21);
            }
            const uint k0 = k_blk * 24u;
            ((threadgroup float4*)(WK_s + wr0 * 28u + wc0 * 4u))[0] = ((device const float4*)(w_all + cd_off + wr0 * GDN_D + k0))[wc0];
            if (ltid < 128u)
                ((threadgroup float4*)(WK_s + wr1 * 28u + wc1 * 4u))[0] = ((device const float4*)(w_all + cd_off + wr1 * GDN_D + k0))[wc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 24u; kk += 8u) {
                M8 W8 = gdn_ld_m8(wk_ld + kk);
                M8 T0 = gdn_ld_m8(su_ld + kk * GDN_BVP +  0);
                M8 T1 = gdn_ld_m8(su_ld + kk * GDN_BVP +  8);
                M8 T2 = gdn_ld_m8(su_ld + kk * GDN_BVP + 16);
                M8 T3 = gdn_ld_m8(su_ld + kk * GDN_BVP + 24);
                simdgroup_multiply_accumulate(WS0, W8, T0, WS0);
                simdgroup_multiply_accumulate(WS1, W8, T1, WS1);
                simdgroup_multiply_accumulate(WS2, W8, T2, WS2);
                simdgroup_multiply_accumulate(WS3, W8, T3, WS3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* up = u_all + cd_off + (r_sg + fr) * GDN_D + v0 + fc;
        device float* uap      = u_adj_all + cd_off + (r_sg + fr) * GDN_D + v0 + fc;
        M8 U0 = gdn_ld_m8_dev(up +  0), U1 = gdn_ld_m8_dev(up +  8), U2 = gdn_ld_m8_dev(up + 16), U3 = gdn_ld_m8_dev(up + 24);
        U0.thread_elements()[0] -= WS0.thread_elements()[0]; U0.thread_elements()[1] -= WS0.thread_elements()[1];
        U1.thread_elements()[0] -= WS1.thread_elements()[0]; U1.thread_elements()[1] -= WS1.thread_elements()[1];
        U2.thread_elements()[0] -= WS2.thread_elements()[0]; U2.thread_elements()[1] -= WS2.thread_elements()[1];
        U3.thread_elements()[0] -= WS3.thread_elements()[0]; U3.thread_elements()[1] -= WS3.thread_elements()[1];

        gdn_st_m8_tg(su_st_u +  0, U0); gdn_st_m8_tg(su_st_u +  8, U1); gdn_st_m8_tg(su_st_u + 16, U2); gdn_st_m8_tg(su_st_u + 24, U3);
        gdn_st_m8_dev(uap +  0, U0); gdn_st_m8_dev(uap +  8, U1); gdn_st_m8_dev(uap + 16, U2); gdn_st_m8_dev(uap + 24, U3);

        const float dec = dec_all[ulong(bh) * p.N + c];
        S00.thread_elements()[0] *= dec; S00.thread_elements()[1] *= dec;
        S01.thread_elements()[0] *= dec; S01.thread_elements()[1] *= dec;
        S10.thread_elements()[0] *= dec; S10.thread_elements()[1] *= dec;
        S11.thread_elements()[0] *= dec; S11.thread_elements()[1] *= dec;
        S20.thread_elements()[0] *= dec; S20.thread_elements()[1] *= dec;
        S21.thread_elements()[0] *= dec; S21.thread_elements()[1] *= dec;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m0 = 0u; m0 < 64u; m0 += 16u) {
            ((threadgroup float4*)(WK_s + kr0 * 100u + kc0 * 4u))[0] = ((device const float4*)(k_end_all + cd_off + (m0 + kr0) * GDN_D))[kc0];
            if (ltid < 128u)
                ((threadgroup float4*)(WK_s + kr1 * 100u + kc1 * 4u))[0] = ((device const float4*)(k_end_all + cd_off + (m0 + kr1) * GDN_D))[kc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0u; m < 16u; m += 8u) {
                M8 Ua = gdn_ld_m8(su_ld_v + (m0 + m) * GDN_BVP + 0);
                M8 Ub = gdn_ld_m8(su_ld_v + (m0 + m) * GDN_BVP + 8);
                M8 KT0 = gdn_ld_m8_t(k16_ld_t + m * 100u +  0, 100u);
                M8 KT1 = gdn_ld_m8_t(k16_ld_t + m * 100u +  8, 100u);
                M8 KT2 = gdn_ld_m8_t(k16_ld_t + m * 100u + 16, 100u);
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
    device const float* w_all [[buffer(0)]],
    device const float* k_end_all [[buffer(1)]],
    device const float* dec_all [[buffer(2)]],
    device const float* dS_from_o [[buffer(3)]],
    device const float* du_from_o [[buffer(4)]],
    device float* dS_hist [[buffer(5)]],
    device float* du_adj_all [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float SU_buf[GDN_C * GDN_BVP];
    threadgroup float WK_s[64 * 28];

    const uint bh = tg / GDN_NV;
    const uint vb = tg % GDN_NV;
    const uint v0 = vb * GDN_BV;
    const uint kg = sg >> 1;
    const uint vg = sg & 1u;
    const uint r_base = kg * 24u;
    const uint r_sg = sg * 8u;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);

    threadgroup float* su_st_s = SU_buf + fr * GDN_BVP + vg * 16u + fc;
    threadgroup const float* wk_ld = WK_s + (r_sg + fr) * 28u + fc;
    threadgroup const float* su_ld = SU_buf + fr * GDN_BVP + fc;
    threadgroup float* su_st_u = SU_buf + (r_sg + fr) * GDN_BVP + fc;
    threadgroup const float* su_ld_v = SU_buf + fr * GDN_BVP + vg * 16u + fc;
    threadgroup const float* k16_ld_t = WK_s + fc * 100u + (r_base + fr);

    const uint wr0 = ltid / 6u, wc0 = ltid % 6u;
    const uint wr1 = (ltid + 256u) / 6u, wc1 = (ltid + 256u) % 6u;
    const uint kr0 = ltid / 24u, kc0 = ltid % 24u;
    const uint kr1 = (ltid + 256u) / 24u, kc1 = (ltid + 256u) % 24u;

    M8 S00(0), S01(0), S10(0), S11(0), S20(0), S21(0);

    for (int ci = int(p.N) - 1; ci >= 0; ci--) {
        const uint c = uint(ci);
        const ulong cd_off = (ulong(bh) * p.N + c) * (GDN_C * GDN_D);
        const ulong dd_off = (ulong(bh) * p.N + c) * (GDN_D * GDN_D);

        device float* sd = dS_hist + dd_off + (r_base + fr) * GDN_D + v0 + vg * 16u + fc;
        gdn_st_m8_dev(sd +  0 * GDN_D + 0, S00); gdn_st_m8_dev(sd +  0 * GDN_D + 8, S01);
        gdn_st_m8_dev(sd +  8 * GDN_D + 0, S10); gdn_st_m8_dev(sd +  8 * GDN_D + 8, S11);
        gdn_st_m8_dev(sd + 16 * GDN_D + 0, S20); gdn_st_m8_dev(sd + 16 * GDN_D + 8, S21);

        device const float* dup = du_from_o + cd_off + (r_sg + fr) * GDN_D + v0 + fc;
        M8 KD0 = gdn_ld_m8_dev(dup +  0), KD1 = gdn_ld_m8_dev(dup +  8), KD2 = gdn_ld_m8_dev(dup + 16), KD3 = gdn_ld_m8_dev(dup + 24);

        for (uint k_blk = 0u; k_blk < 4u; k_blk++) {
            if (kg == k_blk) {
                gdn_st_m8_tg(su_st_s +  0 * GDN_BVP + 0, S00); gdn_st_m8_tg(su_st_s +  0 * GDN_BVP + 8, S01);
                gdn_st_m8_tg(su_st_s +  8 * GDN_BVP + 0, S10); gdn_st_m8_tg(su_st_s +  8 * GDN_BVP + 8, S11);
                gdn_st_m8_tg(su_st_s + 16 * GDN_BVP + 0, S20); gdn_st_m8_tg(su_st_s + 16 * GDN_BVP + 8, S21);
            }
            const uint k0 = k_blk * 24u;
            ((threadgroup float4*)(WK_s + wr0 * 28u + wc0 * 4u))[0] = ((device const float4*)(k_end_all + cd_off + wr0 * GDN_D + k0))[wc0];
            if (ltid < 128u)
                ((threadgroup float4*)(WK_s + wr1 * 28u + wc1 * 4u))[0] = ((device const float4*)(k_end_all + cd_off + wr1 * GDN_D + k0))[wc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 24u; kk += 8u) {
                M8 K8 = gdn_ld_m8(wk_ld + kk);
                M8 T0 = gdn_ld_m8(su_ld + kk * GDN_BVP +  0);
                M8 T1 = gdn_ld_m8(su_ld + kk * GDN_BVP +  8);
                M8 T2 = gdn_ld_m8(su_ld + kk * GDN_BVP + 16);
                M8 T3 = gdn_ld_m8(su_ld + kk * GDN_BVP + 24);
                simdgroup_multiply_accumulate(KD0, K8, T0, KD0);
                simdgroup_multiply_accumulate(KD1, K8, T1, KD1);
                simdgroup_multiply_accumulate(KD2, K8, T2, KD2);
                simdgroup_multiply_accumulate(KD3, K8, T3, KD3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* duap = du_adj_all + cd_off + (r_sg + fr) * GDN_D + v0 + fc;
        gdn_st_m8_tg(su_st_u +  0, KD0); gdn_st_m8_tg(su_st_u +  8, KD1); gdn_st_m8_tg(su_st_u + 16, KD2); gdn_st_m8_tg(su_st_u + 24, KD3);
        gdn_st_m8_dev(duap +  0, KD0); gdn_st_m8_dev(duap +  8, KD1); gdn_st_m8_dev(duap + 16, KD2); gdn_st_m8_dev(duap + 24, KD3);

        const float dec = dec_all[ulong(bh) * p.N + c];
        device const float* os = dS_from_o + dd_off + (r_base + fr) * GDN_D + v0 + vg * 16u + fc;
        M8 O00 = gdn_ld_m8_dev(os +  0 * GDN_D + 0), O01 = gdn_ld_m8_dev(os +  0 * GDN_D + 8);
        M8 O10 = gdn_ld_m8_dev(os +  8 * GDN_D + 0), O11 = gdn_ld_m8_dev(os +  8 * GDN_D + 8);
        M8 O20 = gdn_ld_m8_dev(os + 16 * GDN_D + 0), O21 = gdn_ld_m8_dev(os + 16 * GDN_D + 8);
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
        for (uint m0 = 0u; m0 < 64u; m0 += 16u) {
            ((threadgroup float4*)(WK_s + kr0 * 100u + kc0 * 4u))[0] = ((device const float4*)(w_all + cd_off + (m0 + kr0) * GDN_D))[kc0];
            if (ltid < 128u)
                ((threadgroup float4*)(WK_s + kr1 * 100u + kc1 * 4u))[0] = ((device const float4*)(w_all + cd_off + (m0 + kr1) * GDN_D))[kc1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0u; m < 16u; m += 8u) {
                M8 Ua = gdn_ld_m8(su_ld_v + (m0 + m) * GDN_BVP + 0);
                M8 Ub = gdn_ld_m8(su_ld_v + (m0 + m) * GDN_BVP + 8);
                Ua.thread_elements()[0] = -Ua.thread_elements()[0]; Ua.thread_elements()[1] = -Ua.thread_elements()[1];
                Ub.thread_elements()[0] = -Ub.thread_elements()[0]; Ub.thread_elements()[1] = -Ub.thread_elements()[1];
                M8 WT0 = gdn_ld_m8_t(k16_ld_t + m * 100u +  0, 100u);
                M8 WT1 = gdn_ld_m8_t(k16_ld_t + m * 100u +  8, 100u);
                M8 WT2 = gdn_ld_m8_t(k16_ld_t + m * 100u + 16, 100u);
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
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* g_cum [[buffer(2)]],
    device float* Out [[buffer(3)]],
    uint bhn [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20u;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[64 * S_LD];
    threadgroup float G[64];

    if (tid < 64u) G[tid] = g_cum[ulong(bhn) * 64u + tid];

    device const float* Ap = Q + ulong(bhn) * (64u * 96u);
    device const float* Bp = K + ulong(bhn) * (64u * 96u);
    device float*       Dp = Out + ulong(bhn) * (64u * 64u);

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 32u;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    const uint r = tid >> 2, c4 = tid & 3u;
    device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
    device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

    M8 C00(0), C01(0), C02(0), C03(0);
    M8 C10(0), C11(0), C12(0), C13(0);
    M8 C20(0), C21(0), C22(0), C23(0);
    M8 C30(0), C31(0), C32(0), C33(0);

    for (uint k = 0u; k < 96u; k += 16u) {
        as_p[0] = Ap0[0]; as_p[32u * (S_LD / 4u)] = Ap0[32u * 24u];
        bs_p[0] = Bp0[0]; bs_p[32u * (S_LD / 4u)] = Bp0[32u * 24u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            M8 Ma0 = gdn_ld_m8(a_sm +  0 * S_LD + kk), Ma1 = gdn_ld_m8(a_sm +  8 * S_LD + kk);
            M8 Ma2 = gdn_ld_m8(a_sm + 16 * S_LD + kk), Ma3 = gdn_ld_m8(a_sm + 24 * S_LD + kk);
            M8 Mb0 = gdn_ld_m8_t(b_sm +  0 * S_LD + kk, S_LD), Mb1 = gdn_ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
            M8 Mb2 = gdn_ld_m8_t(b_sm + 16 * S_LD + kk, S_LD), Mb3 = gdn_ld_m8_t(b_sm + 24 * S_LD + kk, S_LD);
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
    const uint r0 = sm + fr, c0 = sn + fc;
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
    device const float* A1 [[buffer(0)]],
    device const float* B1 [[buffer(1)]],
    device const float* A2 [[buffer(2)]],
    device const float* B2 [[buffer(3)]],
    device float* Out [[buffer(4)]],
    uint bhn [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20u;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[64 * S_LD];

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 32u;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    const uint r = tid >> 2, c4 = tid & 3u;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

    M8 C00(0), C01(0), C02(0), C03(0);
    M8 C10(0), C11(0), C12(0), C13(0);
    M8 C20(0), C21(0), C22(0), C23(0);
    M8 C30(0), C31(0), C32(0), C33(0);

    for (uint pass = 0u; pass < 2u; pass++) {
        device const float* Ap = (pass == 0u ? A1 : A2) + ulong(bhn) * (64u * 96u);
        device const float* Bp = (pass == 0u ? B1 : B2) + ulong(bhn) * (64u * 96u);
        device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
        device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
        for (uint k = 0u; k < 96u; k += 16u) {
            as_p[0] = Ap0[0]; as_p[32u * (S_LD / 4u)] = Ap0[32u * 24u];
            bs_p[0] = Bp0[0]; bs_p[32u * (S_LD / 4u)] = Bp0[32u * 24u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                M8 Ma0 = gdn_ld_m8(a_sm +  0 * S_LD + kk), Ma1 = gdn_ld_m8(a_sm +  8 * S_LD + kk);
                M8 Ma2 = gdn_ld_m8(a_sm + 16 * S_LD + kk), Ma3 = gdn_ld_m8(a_sm + 24 * S_LD + kk);
                M8 Mb0 = gdn_ld_m8_t(b_sm +  0 * S_LD + kk, S_LD), Mb1 = gdn_ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
                M8 Mb2 = gdn_ld_m8_t(b_sm + 16 * S_LD + kk, S_LD), Mb3 = gdn_ld_m8_t(b_sm + 24 * S_LD + kk, S_LD);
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

    device float* dp = Out + ulong(bhn) * (64u * 64u) + (sm + fr) * 64u + sn + fc;
    gdn_st_m8_dev(dp +  0 * 64 +  0, C00); gdn_st_m8_dev(dp +  0 * 64 +  8, C01); gdn_st_m8_dev(dp +  0 * 64 + 16, C02); gdn_st_m8_dev(dp +  0 * 64 + 24, C03);
    gdn_st_m8_dev(dp +  8 * 64 +  0, C10); gdn_st_m8_dev(dp +  8 * 64 +  8, C11); gdn_st_m8_dev(dp +  8 * 64 + 16, C12); gdn_st_m8_dev(dp +  8 * 64 + 24, C13);
    gdn_st_m8_dev(dp + 16 * 64 +  0, C20); gdn_st_m8_dev(dp + 16 * 64 +  8, C21); gdn_st_m8_dev(dp + 16 * 64 + 16, C22); gdn_st_m8_dev(dp + 16 * 64 + 24, C23);
    gdn_st_m8_dev(dp + 24 * 64 +  0, C30); gdn_st_m8_dev(dp + 24 * 64 +  8, C31); gdn_st_m8_dev(dp + 24 * 64 + 16, C32); gdn_st_m8_dev(dp + 24 * 64 + 24, C33);
}

// Fused negated NT GEMM: dw = -(du_adj @ S_f^T) [BHN, 64, 96]
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_neg_nt_64x48(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint S_LD = 20u;
    threadgroup float As[64 * S_LD];
    threadgroup float Bs[48 * S_LD];

    const uint n0 = tgp.x * 48u, bhn = tgp.y;
    device const float* Ap = A + ulong(bhn) * (64u * 96u);
    device const float* Bp = B + ulong(bhn) * (96u * 96u) + ulong(n0) * 96u;
    device float*       Dp = Out + ulong(bhn) * (64u * 96u) + n0;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 24u;

    threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
    threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

    const uint r = tid >> 2, c4 = tid & 3u;
    device const float4* Ap0 = (device const float4*)(Ap + r * 96u) + c4;
    device const float4* Bp0 = (device const float4*)(Bp + r * 96u) + c4;
    threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
    threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

    M8 C00(0), C01(0), C02(0);
    M8 C10(0), C11(0), C12(0);
    M8 C20(0), C21(0), C22(0);
    M8 C30(0), C31(0), C32(0);

    for (uint k = 0u; k < 96u; k += 16u) {
        as_p[0] = Ap0[0]; as_p[32u * (S_LD / 4u)] = Ap0[32u * 24u];
        bs_p[0] = Bp0[0];
        if (r < 16u) bs_p[32u * (S_LD / 4u)] = Bp0[32u * 24u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            M8 Ma0 = gdn_ld_m8(a_sm +  0 * S_LD + kk), Ma1 = gdn_ld_m8(a_sm +  8 * S_LD + kk);
            M8 Ma2 = gdn_ld_m8(a_sm + 16 * S_LD + kk), Ma3 = gdn_ld_m8(a_sm + 24 * S_LD + kk);
            M8 Mb0 = gdn_ld_m8_t(b_sm +  0 * S_LD + kk, S_LD);
            M8 Mb1 = gdn_ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
            M8 Mb2 = gdn_ld_m8_t(b_sm + 16 * S_LD + kk, S_LD);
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

template<bool TA>
inline void gdn_dual_out_impl(
    device const float* A, device const float* B1, device const float* B2,
    device float* O1, device float* O2,
    threadgroup float* As, threadgroup float* B1s, threadgroup float* B2s,
    uint2 tgp, uint tid, ushort sg, ushort lane)
{
    constexpr uint AS_LD = 20u, BS_LD = 52u;

    const uint n0 = tgp.x * 48u, bhn = tgp.y;
    device const float* Ap  = A  + ulong(bhn) * (64u * 64u);
    device const float* B1p = B1 + ulong(bhn) * (64u * 96u) + n0;
    device const float* B2p = B2 + ulong(bhn) * (64u * 96u) + n0;
    device float*       O1p = O1 + ulong(bhn) * (64u * 96u) + n0;
    device float*       O2p = O2 + ulong(bhn) * (64u * 96u) + n0;

    ushort qid = lane >> 2;
    ushort fr = (qid & 4) + ((lane >> 1) & 3);
    ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
    const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 24u;

    threadgroup const float* a_sm  = As  + (sm + fr) * AS_LD + fc;
    threadgroup const float* b1_sm = B1s + fr * BS_LD + (sn + fc);
    threadgroup const float* b2_sm = B2s + fr * BS_LD + (sn + fc);

    const uint br = tid >> 3, bc4 = tid & 7u;
    device const float4* B1p0 = (device const float4*)(B1p + br * 96u) + bc4;
    device const float4* B2p0 = (device const float4*)(B2p + br * 96u) + bc4;
    threadgroup float4* b1_st0 = (threadgroup float4*)(B1s + br * BS_LD + bc4 * 4u);
    threadgroup float4* b1_st1 = (threadgroup float4*)(B1s + br * BS_LD + (bc4 + 8u) * 4u);
    threadgroup float4* b2_st0 = (threadgroup float4*)(B2s + br * BS_LD + bc4 * 4u);
    threadgroup float4* b2_st1 = (threadgroup float4*)(B2s + br * BS_LD + (bc4 + 8u) * 4u);

    M8 C1_00(0), C1_01(0), C1_02(0), C1_10(0), C1_11(0), C1_12(0);
    M8 C1_20(0), C1_21(0), C1_22(0), C1_30(0), C1_31(0), C1_32(0);
    M8 C2_00(0), C2_01(0), C2_02(0), C2_10(0), C2_11(0), C2_12(0);
    M8 C2_20(0), C2_21(0), C2_22(0), C2_30(0), C2_31(0), C2_32(0);

    for (uint k = 0u; k < 64u; k += 16u) {
        if (!TA) {
            const uint ar = tid >> 2, ac4 = tid & 3u;
            device const float4* Ap0 = (device const float4*)(Ap + ar * 64u + k) + ac4;
            ((threadgroup float4*)(As + (ar +  0u) * AS_LD + ac4 * 4u))[0] = Ap0[0];
            ((threadgroup float4*)(As + (ar + 32u) * AS_LD + ac4 * 4u))[0] = Ap0[32u * 16u];
        } else {
            const uint ar = tid >> 3, ac4 = tid & 7u;
            device const float4* Ap0 = (device const float4*)(Ap + (k + ar) * 64u) + ac4;
            float4 a0 = Ap0[0], a1 = Ap0[8];
            const uint off0 = (ac4 * 4u) * AS_LD + ar;
            const uint off1 = ((ac4 + 8u) * 4u) * AS_LD + ar;
            As[off0 + 0 * AS_LD] = a0.x; As[off0 + 1 * AS_LD] = a0.y; As[off0 + 2 * AS_LD] = a0.z; As[off0 + 3 * AS_LD] = a0.w;
            As[off1 + 0 * AS_LD] = a1.x; As[off1 + 1 * AS_LD] = a1.y; As[off1 + 2 * AS_LD] = a1.z; As[off1 + 3 * AS_LD] = a1.w;
        }
        *b1_st0 = B1p0[0]; *b2_st0 = B2p0[0];
        if (bc4 < 4u) { *b1_st1 = B1p0[8]; *b2_st1 = B2p0[8]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            M8 Ma0 = gdn_ld_m8(a_sm +  0 * AS_LD + kk);
            M8 Ma1 = gdn_ld_m8(a_sm +  8 * AS_LD + kk);
            M8 Ma2 = gdn_ld_m8(a_sm + 16 * AS_LD + kk);
            M8 Ma3 = gdn_ld_m8(a_sm + 24 * AS_LD + kk);
            {
                M8 Mb0 = gdn_ld_m8(b1_sm + kk * BS_LD + 0), Mb1 = gdn_ld_m8(b1_sm + kk * BS_LD + 8), Mb2 = gdn_ld_m8(b1_sm + kk * BS_LD + 16);
                simdgroup_multiply_accumulate(C1_00, Ma0, Mb0, C1_00); simdgroup_multiply_accumulate(C1_01, Ma0, Mb1, C1_01); simdgroup_multiply_accumulate(C1_02, Ma0, Mb2, C1_02);
                simdgroup_multiply_accumulate(C1_10, Ma1, Mb0, C1_10); simdgroup_multiply_accumulate(C1_11, Ma1, Mb1, C1_11); simdgroup_multiply_accumulate(C1_12, Ma1, Mb2, C1_12);
                simdgroup_multiply_accumulate(C1_20, Ma2, Mb0, C1_20); simdgroup_multiply_accumulate(C1_21, Ma2, Mb1, C1_21); simdgroup_multiply_accumulate(C1_22, Ma2, Mb2, C1_22);
                simdgroup_multiply_accumulate(C1_30, Ma3, Mb0, C1_30); simdgroup_multiply_accumulate(C1_31, Ma3, Mb1, C1_31); simdgroup_multiply_accumulate(C1_32, Ma3, Mb2, C1_32);
            }
            {
                M8 Mb0 = gdn_ld_m8(b2_sm + kk * BS_LD + 0), Mb1 = gdn_ld_m8(b2_sm + kk * BS_LD + 8), Mb2 = gdn_ld_m8(b2_sm + kk * BS_LD + 16);
                simdgroup_multiply_accumulate(C2_00, Ma0, Mb0, C2_00); simdgroup_multiply_accumulate(C2_01, Ma0, Mb1, C2_01); simdgroup_multiply_accumulate(C2_02, Ma0, Mb2, C2_02);
                simdgroup_multiply_accumulate(C2_10, Ma1, Mb0, C2_10); simdgroup_multiply_accumulate(C2_11, Ma1, Mb1, C2_11); simdgroup_multiply_accumulate(C2_12, Ma1, Mb2, C2_12);
                simdgroup_multiply_accumulate(C2_20, Ma2, Mb0, C2_20); simdgroup_multiply_accumulate(C2_21, Ma2, Mb1, C2_21); simdgroup_multiply_accumulate(C2_22, Ma2, Mb2, C2_22);
                simdgroup_multiply_accumulate(C2_30, Ma3, Mb0, C2_30); simdgroup_multiply_accumulate(C2_31, Ma3, Mb1, C2_31); simdgroup_multiply_accumulate(C2_32, Ma3, Mb2, C2_32);
            }
        }
        B1p0 += 16u * 24u;
        B2p0 += 16u * 24u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* d1 = O1p + (sm + fr) * 96u + sn + fc;
    device float* d2 = O2p + (sm + fr) * 96u + sn + fc;
    gdn_st_m8_dev(d1 +  0 * 96 + 0, C1_00); gdn_st_m8_dev(d1 +  0 * 96 + 8, C1_01); gdn_st_m8_dev(d1 +  0 * 96 + 16, C1_02);
    gdn_st_m8_dev(d1 +  8 * 96 + 0, C1_10); gdn_st_m8_dev(d1 +  8 * 96 + 8, C1_11); gdn_st_m8_dev(d1 +  8 * 96 + 16, C1_12);
    gdn_st_m8_dev(d1 + 16 * 96 + 0, C1_20); gdn_st_m8_dev(d1 + 16 * 96 + 8, C1_21); gdn_st_m8_dev(d1 + 16 * 96 + 16, C1_22);
    gdn_st_m8_dev(d1 + 24 * 96 + 0, C1_30); gdn_st_m8_dev(d1 + 24 * 96 + 8, C1_31); gdn_st_m8_dev(d1 + 24 * 96 + 16, C1_32);
    gdn_st_m8_dev(d2 +  0 * 96 + 0, C2_00); gdn_st_m8_dev(d2 +  0 * 96 + 8, C2_01); gdn_st_m8_dev(d2 +  0 * 96 + 16, C2_02);
    gdn_st_m8_dev(d2 +  8 * 96 + 0, C2_10); gdn_st_m8_dev(d2 +  8 * 96 + 8, C2_11); gdn_st_m8_dev(d2 +  8 * 96 + 16, C2_12);
    gdn_st_m8_dev(d2 + 16 * 96 + 0, C2_20); gdn_st_m8_dev(d2 + 16 * 96 + 8, C2_21); gdn_st_m8_dev(d2 + 16 * 96 + 16, C2_22);
    gdn_st_m8_dev(d2 + 24 * 96 + 0, C2_30); gdn_st_m8_dev(d2 + 24 * 96 + 8, C2_31); gdn_st_m8_dev(d2 + 24 * 96 + 16, C2_32);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_dual_out_nn(
    device const float* A [[buffer(0)]],
    device const float* B1 [[buffer(1)]],
    device const float* B2 [[buffer(2)]],
    device float* O1 [[buffer(3)]],
    device float* O2 [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64 * 20];
    threadgroup float B1s[16 * 52];
    threadgroup float B2s[16 * 52];
    gdn_dual_out_impl<false>(A, B1, B2, O1, O2, As, B1s, B2s, tgp, tid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_dual_out_tn(
    device const float* A [[buffer(0)]],
    device const float* B1 [[buffer(1)]],
    device const float* B2 [[buffer(2)]],
    device float* O1 [[buffer(3)]],
    device float* O2 [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64 * 20];
    threadgroup float B1s[16 * 52];
    threadgroup float B2s[16 * 52];
    gdn_dual_out_impl<true>(A, B1, B2, O1, O2, As, B1s, B2s, tgp, tid, sg, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_ddec_dot(
    device const float* dS [[buffer(0)]],
    device const float* S [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sm[8];
    device const float4* a = (device const float4*)(dS + ulong(tg) * (GDN_D * GDN_D));
    device const float4* b = (device const float4*)(S + ulong(tg) * (GDN_D * GDN_D));
    float acc = 0.0f;
    for (uint i = tid; i < (GDN_D * GDN_D) / 4u; i += 256u) acc += dot(a[i], b[i]);
    acc = simd_sum(acc);
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? sm[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) out[tg] = s;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_bwd_qk_elem(
    device const float* qk_raw [[buffer(0)]],
    device const float* dM_qk [[buffer(1)]],
    device const float* g_cum [[buffer(2)]],
    device float* M_qk [[buffer(3)]],
    device float* dqk_raw [[buffer(4)]],
    device float* dG_qk [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float G[GDN_C];
    threadgroup float RowSum[GDN_C];
    threadgroup float ColSum[8][GDN_C];
    if (tid < GDN_C) G[tid] = g_cum[ulong(tg) * GDN_C + tid];
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    ColSum[sg][lane] = 0.0f;
    ColSum[sg][lane + 32u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong base = ulong(tg) * GDN_C * GDN_C;
    for (uint r_off = 0u; r_off < 8u; r_off++) {
        const uint i = sg * 8u + r_off;
        const float gi = G[i];
        float r_acc = 0.0f;
        for (uint h2 = 0u; h2 < 2u; h2++) {
            const uint j = lane + h2 * 32u;
            const ulong idx = base + ulong(i) * GDN_C + j;
            if (j <= i) {
                const float raw_d = gi - G[j];
                const float e = exp(clamp(raw_d, -20.0f, 20.0f));
                const float qv = qk_raw[idx] * e;
                const float dv = dM_qk[idx];
                M_qk[idx] = qv;
                dqk_raw[idx] = dv * e;
                const float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dv * qv) : 0.0f;
                r_acc += mdg;
                ColSum[sg][j] += mdg;
            } else {
                M_qk[idx] = 0.0f;
                dqk_raw[idx] = 0.0f;
            }
        }
        r_acc = simd_sum(r_acc);
        if (lane == 0u) RowSum[i] = r_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GDN_C) {
        float cs_v = 0.0f;
        for (uint s = 0u; s < 8u; s++) cs_v += ColSum[s][tid];
        dG_qk[ulong(tg) * GDN_C + tid] = RowSum[tid] - cs_v;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_bwd_wy_elem(
    device const float* dA_raw [[buffer(0)]],
    device const float* kk [[buffer(1)]],
    device const float* g_cum [[buffer(2)]],
    device const float* bt [[buffer(3)]],
    device float* dkk_sym [[buffer(4)]],
    device float* dbt_A [[buffer(5)]],
    device float* dG_A [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float G[GDN_C];
    threadgroup float B[GDN_C];
    threadgroup float RowSum[GDN_C];
    threadgroup float ColSum[8][GDN_C];
    if (tid < GDN_C) {
        G[tid] = g_cum[ulong(tg) * GDN_C + tid];
        B[tid] = bt[ulong(tg) * GDN_C + tid];
    }
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    ColSum[sg][lane] = 0.0f;
    ColSum[sg][lane + 32u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong base = ulong(tg) * GDN_C * GDN_C;
    for (uint r_off = 0u; r_off < 8u; r_off++) {
        const uint i = sg * 8u + r_off;
        const float gi = G[i];
        const float bi = B[i];
        float r_acc = 0.0f;
        float b_acc = 0.0f;
        for (uint h2 = 0u; h2 < 2u; h2++) {
            const uint j = lane + h2 * 32u;
            const ulong idx = base + ulong(i) * GDN_C + j;
            if (j < i) {
                const float raw_d = gi - G[j];
                const float e = exp(clamp(raw_d, -20.0f, 20.0f));
                const float da = -dA_raw[idx];
                const float kv = kk[idx];
                const float da_e = da * e;
                const float dkk_v = da_e * bi;
                dkk_sym[idx] = dkk_v;
                dkk_sym[base + ulong(j) * GDN_C + i] = dkk_v;
                const float mdg = (raw_d > -20.0f && raw_d < 20.0f) ? (dkk_v * kv) : 0.0f;
                r_acc += mdg;
                ColSum[sg][j] += mdg;
                b_acc += da_e * kv;
            } else if (j == i) {
                dkk_sym[idx] = 0.0f;
            }
        }
        r_acc = simd_sum(r_acc);
        b_acc = simd_sum(b_acc);
        if (lane == 0u) {
            RowSum[i] = r_acc;
            dbt_A[ulong(tg) * GDN_C + i] = b_acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GDN_C) {
        float cs_v = 0.0f;
        for (uint s = 0u; s < 8u; s++) cs_v += ColSum[s][tid];
        dG_A[ulong(tg) * GDN_C + tid] = RowSum[tid] - cs_v;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_fuse(
    device const float* o_state [[buffer(0)]],
    device const float* o_local [[buffer(1)]],
    device const float* g_c [[buffer(2)]],
    device const float* o_norm_w [[buffer(3)]],
    device float* o_sum_out [[buffer(4)]],
    device float* o_rstd_out [[buffer(5)]],
    device float* y_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint bh = tg / p.N;
    const uint c = tg % p.N;
    const uint b = bh / p.H;
    const uint h = bh % p.H;
    const uint T_tot = p.N * GDN_C;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const float4 w4 = (lane < GDN_D4) ? ((device const float4*)o_norm_w)[lane] : float4(0.0f);
    for (uint step = 0u; step < 8u; step++) {
        const uint row = step * 8u + sg;
        const ulong c_off = (ulong(tg) * GDN_C + row) * GDN_D;
        const ulong bt_off = ((ulong(b) * T_tot + ulong(c) * GDN_C + row) * p.H + h) * GDN_D;
        const float4 os = (lane < GDN_D4) ? (((device const float4*)(o_state + c_off))[lane]
                                           + ((device const float4*)(o_local + c_off))[lane]) : float4(0.0f);
        const float rstd = rsqrt(simd_sum(dot(os, os)) / float(GDN_D) + 1e-6f);
        if (lane == 0u) o_rstd_out[ulong(tg) * GDN_C + row] = rstd;
        if (lane < GDN_D4) {
            ((device float4*)(o_sum_out + c_off))[lane] = os;
            const float4 g4 = ((device const float4*)(g_c + c_off))[lane];
            ((device float4*)(y_out + bt_off))[lane] = (os * rstd * w4) * (g4 / (1.0f + exp(-g4)));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_bwd(
    device const float* dy [[buffer(0)]],
    device const float* o_sum [[buffer(1)]],
    device const float* o_rstd [[buffer(2)]],
    device const float* g_c [[buffer(3)]],
    device const float* o_norm_w [[buffer(4)]],
    device float* do_out [[buffer(5)]],
    device float* dg_flat [[buffer(6)]],
    device float* dw_part [[buffer(7)]],
    constant GdnParams& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 W_acc[8][GDN_D4];
    const uint bh = tg / p.N;
    const uint c = tg % p.N;
    const uint b = bh / p.H;
    const uint h = bh % p.H;
    const uint T_tot = p.N * GDN_C;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const float4 w4 = (lane < GDN_D4) ? ((device const float4*)o_norm_w)[lane] : float4(0.0f);
    float4 dw_local = float4(0.0f);
    for (uint step = 0u; step < 8u; step++) {
        const uint row = step * 8u + sg;
        const ulong tok = ulong(b) * T_tot + ulong(c) * GDN_C + row;
        const ulong c_off = (ulong(tg) * GDN_C + row) * GDN_D;
        const ulong bt_off = (tok * p.H + h) * GDN_D;
        const float rstd = o_rstd[ulong(tg) * GDN_C + row];
        const float4 dy4 = (lane < GDN_D4) ? ((device const float4*)(dy + bt_off))[lane] : float4(0.0f);
        const float4 os4 = (lane < GDN_D4) ? ((device const float4*)(o_sum + c_off))[lane] : float4(0.0f);
        const float4 g4  = (lane < GDN_D4) ? ((device const float4*)(g_c + c_off))[lane] : float4(0.0f);
        const float4 sig = 1.0f / (1.0f + exp(-g4));
        const float4 sg4 = g4 * sig;
        const float4 norm4 = os4 * rstd;
        const float coeff = (simd_sum(dot(dy4 * sg4 * w4, os4)) * rstd * rstd * rstd) / float(GDN_D);
        if (lane < GDN_D4) {
            const float4 dsg = sig * (1.0f + g4 * (1.0f - sig));
            ((device float4*)(dg_flat + bt_off))[lane] = dy4 * (norm4 * w4) * dsg;
            ((device float4*)(do_out + c_off))[lane] = dy4 * sg4 * w4 * rstd - os4 * coeff;
            dw_local += dy4 * sg4 * norm4;
        }
    }
    if (lane < GDN_D4) W_acc[sg][lane] = dw_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < GDN_D4) {
        float4 s = float4(0.0f);
        for (uint k = 0u; k < 8u; k++) s += W_acc[k][lane];
        ((device float4*)(dw_part + ulong(tg) * GDN_D))[lane] = s;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_sum_rows_d96(
    device const float* dw_part [[buffer(0)]],
    device float* d_onorm_w [[buffer(1)]],
    constant GdnParams& p [[buffer(2)]],
    uint col [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sm[8];
    float acc = 0.0f;
    for (uint r = tid; r < p.BHN; r += 256u) {
        acc += dw_part[ulong(r) * GDN_D + col];
    }
    acc = simd_sum(acc);
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? sm[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) d_onorm_w[col] += s;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_in_bwd(
    device const float* dq_in [[buffer(0)]],
    device const float* dk_in [[buffer(1)]],
    device const float* drhs_w [[buffer(2)]],
    device const float* drhs_u [[buffer(3)]],
    device const float* dk_end [[buffer(4)]],
    device const float* dq_sc [[buffer(5)]],
    device const float* q_n [[buffer(6)]],
    device const float* k_n [[buffer(7)]],
    device const float* v_c [[buffer(8)]],
    device const float* q_inv [[buffer(9)]],
    device const float* k_inv [[buffer(10)]],
    device const float* g_cum [[buffer(11)]],
    device const float* bt [[buffer(12)]],
    device const float* a_c [[buffer(13)]],
    device const float* dG_qk [[buffer(14)]],
    device const float* dG_A [[buffer(15)]],
    device const float* dbt_A [[buffer(16)]],
    device const float* d_dec [[buffer(17)]],
    device float* dq_flat [[buffer(18)]],
    device float* dk_flat [[buffer(19)]],
    device float* dv_flat [[buffer(20)]],
    device float* dalpha_flat [[buffer(21)]],
    device float* dbeta_flat [[buffer(22)]],
    constant GdnParams& p [[buffer(23)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float G[GDN_C];
    threadgroup float B_s[GDN_C];
    threadgroup float DG[GDN_C];
    threadgroup float DKEND_G[GDN_C];
    const uint bh = tg / p.N;
    const uint c = tg % p.N;
    const uint b = bh / p.H;
    const uint h = bh % p.H;
    const uint T_tot = p.N * GDN_C;
    const ulong hd_tot = ulong(p.H) * GDN_D;

    if (tid < GDN_C) {
        G[tid] = g_cum[ulong(tg) * GDN_C + tid];
        B_s[tid] = bt[ulong(tg) * GDN_C + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_end = G[GDN_C - 1u];
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    for (uint step = 0u; step < 8u; step++) {
        const uint row = step * 8u + sg;
        const ulong id1 = ulong(tg) * GDN_C + row;
        const ulong c_off = id1 * GDN_D;
        const ulong tok = ulong(b) * T_tot + ulong(c) * GDN_C + row;
        const ulong tok_off = tok * hd_tot + ulong(h) * GDN_D;
        const float gv = G[row];
        const float bv = B_s[row];
        const float g_exp = exp(gv);
        const float ge_raw = g_end - gv;
        const float ke_exp = exp(clamp(ge_raw, -20.0f, 20.0f));
        const float ke_in = (ge_raw > -20.0f && ge_raw < 20.0f) ? 1.0f : 0.0f;
        const float q_i = q_inv[id1];
        const float k_i = k_inv[id1];
        const float bt_gexp = bv * g_exp;
        float4 q4 = float4(0), k4 = float4(0), v4 = float4(0);
        float4 dqs = float4(0), drw = float4(0), dru = float4(0), dke = float4(0), dq_t = float4(0), dk_t = float4(0);
        if (lane < GDN_D4) {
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
        const float dG_qsc = simd_sum(dot(dqs, q4 * g_exp));
        const float dG_rw  = simd_sum(dot(drw, k4 * bt_gexp));
        const float dG_ke  = simd_sum(dot(dke, k4 * ke_exp)) * ke_in;
        const float dbt_rw = simd_sum(dot(drw, k4 * g_exp));
        const float dbt_ru = simd_sum(dot(dru, v4));
        const float dq_dot_q = simd_sum(dot(dq_t, q4));
        const float dk_dot_k = simd_sum(dot(dk_t, k4));
        if (lane < GDN_D4) {
            const float q_proj = (q_i < 9.99999e5f) ? dq_dot_q : 0.0f;
            const float k_proj = (k_i < 9.99999e5f) ? dk_dot_k : 0.0f;
            ((device float4*)(dq_flat + tok_off))[lane] = (dq_t - q4 * q_proj) * q_i;
            ((device float4*)(dk_flat + tok_off))[lane] = (dk_t - k4 * k_proj) * k_i;
            ((device float4*)(dv_flat + tok_off))[lane] = dru * bv;
        }
        if (lane == 0u) {
            DKEND_G[row] = dG_ke;
            DG[row] = dG_qk[id1] + dG_A[id1] + dG_qsc + dG_rw - dG_ke;
            dbeta_flat[tok * p.H + h] = (dbt_A[id1] + dbt_rw + dbt_ru) * bv * (1.0f - bv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum_ke = 0.0f;
        for (uint m = 0u; m < GDN_C; m++) sum_ke += DKEND_G[m];
        DG[GDN_C - 1u] += sum_ke + d_dec[tg] * exp(g_end);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GDN_C) {
        const uint rtid = (GDN_C - 1u) - tid;
        DKEND_G[tid] = simd_prefix_inclusive_sum(DG[rtid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GDN_C) {
        const uint rtid = (GDN_C - 1u) - tid;
        const float dla = (tid >= 32u) ? (DKEND_G[tid] + DKEND_G[31]) : DKEND_G[tid];
        const float av_r = a_c[ulong(tg) * GDN_C + rtid];
        const float la_r = (av_r >= 0.0f) ? (-log(1.0f + exp(-av_r))) : (av_r - log(1.0f + exp(av_r)));
        const float sig_a = 1.0f / (1.0f + exp(-av_r));
        const ulong tok_r = ulong(b) * T_tot + ulong(c) * GDN_C + rtid;
        dalpha_flat[tok_r * p.H + h] = (la_r > -8.0f) ? (dla * (1.0f - sig_a)) : 0.0f;
    }
}
