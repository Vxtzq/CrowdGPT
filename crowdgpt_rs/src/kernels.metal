// Metal Shading Language port of ../kernels.cu.
//
// Kernel parameter lists mirror the CUDA/HIP source: every pointer argument is
// a `device float*` (or `device int*`), every scalar is a `constant int&`,
// `constant int64_t&` (where the C source uses `long long`) or `constant float&`,
// because Metal only takes scalars by constant reference. The Metal backend
// packs arguments into the same ABI slots used by the CUDA/HIP launch path, so
// the engine calls all three backends identically.
//
// Written with `#define` helpers for thread indexing so a single template can
// be compiled by both the Apple Metal compiler (at runtime, via
// newLibraryWithSource) and, on Linux, syntax-checked by the build when clang
// is available. All math uses float; bf16 parity is obtained by explicit RNE
// rounding (`bf16_rne`), identical to the CUDA/HIP kernels.

#include <metal_stdlib>
using namespace metal;

constant uint WARP = 32;

static inline float bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    u &= 0xffff0000u;
    return as_type<float>(u);
}

static inline float warp_sum(float v) {
    v += simd_shuffle_down(v, 16);
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}
static inline float warp_max(float v) {
    v = max(v, simd_shuffle_down(v, 16));
    v = max(v, simd_shuffle_down(v, 8));
    v = max(v, simd_shuffle_down(v, 4));
    v = max(v, simd_shuffle_down(v, 2));
    v = max(v, simd_shuffle_down(v, 1));
    return v;
}

// Shared-memory reducers: threadgroup float[32] scratch.
static inline float block_sum(float v, threadgroup float* sh, uint lid, uint lsz) {
    uint lane = lid % WARP;
    uint wid = lid / WARP;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint real_nw = (uint)(lsz / WARP);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < real_nw) ? sh[lane] : 0.f;
        r = warp_sum(r);
        if (lane == 0) sh[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float block_max(float v, threadgroup float* sh, uint lid, uint lsz) {
    uint lane = lid % WARP;
    uint wid = lid / WARP;
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint real_nw = (uint)(lsz / WARP);
    float r = -1e38f;
    if (wid == 0) {
        r = (lane < real_nw) ? sh[lane] : -1e38f;
        r = warp_max(r);
        if (lane == 0) sh[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ---------------------------------------------------------------------------
// Elementwise utilities
// ---------------------------------------------------------------------------
kernel void k_zero(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] = 0.f;
}
kernel void k_copy(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] = src[i];
}
kernel void k_scale(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], constant float& s [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] *= s;
}
kernel void k_add_inplace(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) a[i] += b[i];
}
kernel void k_add_out(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = a[i] + b[i];
}
kernel void k_add_scaled(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant float& alpha [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) a[i] += alpha * b[i];
}
kernel void k_bf16_round(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] = bf16_rne(x[i]);
}
kernel void k_copy_round_bf16(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] = bf16_rne(src[i]);
}
kernel void k_add_round_bf16(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) dst[i] += bf16_rne(src[i]);
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
kernel void k_embed_add(device float* x [[buffer(0)]], device const float* wte [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device float* xr = x + (int64_t)t * D;
    device const float* wr = wte + row;
    for (int d = (int)lid; d < D; d += (int)lsz) xr[d] += wr[d];
}
kernel void k_embed_bwd(device const float* dx [[buffer(0)]], device float* gwte [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device const float* xr = dx + (int64_t)t * D;
    device float* wr = gwte + row;
    for (int d = (int)lid; d < D; d += (int)lsz) atomic_fetch_add_explicit((device atomic_float*)(wr + d), xr[d], memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// RoPE and layout transforms
// ---------------------------------------------------------------------------
kernel void k_rope_fwd(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    device const float* src = in + (int64_t)row * Dh;
    int hlf = Dh >> 1;
    for (int d = (int)lid; d < Dh; d += (int)lsz) {
        float v = src[d];
        float other = (d < hlf) ? src[d + hlf] : src[d - hlf];
        if (rnd) { v = bf16_rne(v); other = bf16_rne(other); }
        float rot = (d < hlf) ? -other : other;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        int64_t o = (((int64_t)b * H + h) * T + t) * Dh + d;
        float y = v * c + rot * s;
        out[o] = rnd ? bf16_rne(y) : y;
    }
}
kernel void k_rope_bwd_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    device const float* g = grad_in + (((int64_t)b * H + h) * T + t) * Dh;
    int hlf = Dh >> 1;
    for (int d = (int)lid; d < Dh; d += (int)lsz) {
        float v = g[d];
        float other = (d < hlf) ? g[d + hlf] : g[d - hlf];
        if (rnd) { v = bf16_rne(v); other = bf16_rne(other); }
        float rot = (d < hlf) ? -other : other;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        out[(int64_t)row * Dh + d] = v * c - rot * s;
    }
}
kernel void k_kv_expand(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    int64_t sbase = (((int64_t)b * Nkv + g) * T + t) * Dh;
    int64_t dbase = (((int64_t)b * H + h) * T + t) * Dh;
    for (int d = (int)lid; d < Dh; d += (int)lsz) out[dbase + d] = in[sbase + d];
}
kernel void k_expand_flat(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    int64_t sbase = (((int64_t)b * T + t) * Nkv + g) * Dh;
    int64_t dbase = (((int64_t)b * H + h) * T + t) * Dh;
    for (int d = (int)lid; d < Dh; d += (int)lsz) out[dbase + d] = in[sbase + d];
}
kernel void k_k_reduce_rope_bwd_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& Nkv [[buffer(6)]], constant int& H [[buffer(7)]], constant int& Dh [[buffer(8)]], constant int& nrep [[buffer(9)]], constant int& rnd [[buffer(10)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    int hlf = Dh >> 1;
    for (int d = (int)lid; d < Dh; d += (int)lsz) {
        int dp = (d < hlf) ? d + hlf : d - hlf;
        float acc = 0.f, accp = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            device const float* p = grad_in + (((int64_t)b * H + h) * T + t) * Dh;
            float vd = p[d], vp = p[dp];
            if (rnd) { vd = bf16_rne(vd); vp = bf16_rne(vp); }
            acc += vd;
            accp += vp;
        }
        float rot = (d < hlf) ? -accp : accp;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        out[(int64_t)row * Dh + d] = acc * c - rot * s;
    }
}
kernel void k_v_reduce_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    for (int d = (int)lid; d < Dh; d += (int)lsz) {
        float acc = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            float v = grad_in[(((int64_t)b * H + h) * T + t) * Dh + d];
            acc += rnd ? bf16_rne(v) : v;
        }
        out[(int64_t)row * Dh + d] = acc;
    }
}
kernel void k_oh_to_flat(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& H [[buffer(4)]], constant int& Dh [[buffer(5)]], constant int& rnd [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    device float* dst = out + (int64_t)row * W;
    for (int i = (int)lid; i < W; i += (int)lsz) {
        int h = i / Dh, d = i - h * Dh;
        float v = in[(((int64_t)b * H + h) * T + t) * Dh + d];
        dst[i] = rnd ? bf16_rne(v) : v;
    }
}
kernel void k_flat_to_oh(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& H [[buffer(4)]], constant int& Dh [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    device const float* src = in + (int64_t)row * W;
    for (int i = (int)lid; i < W; i += (int)lsz) {
        int h = i / Dh, d = i - h * Dh;
        out[(((int64_t)b * H + h) * T + t) * Dh + d] = src[i];
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (fp32)
// ---------------------------------------------------------------------------
kernel void k_ln_fwd(device float* out [[buffer(0)]], device float* mean_out [[buffer(1)]], device float* rstd_out [[buffer(2)]], device const float* x [[buffer(3)]], device const float* gamma [[buffer(4)]], device const float* beta [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], constant float& eps [[buffer(8)]], constant int& rnd [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* xr = x + (int64_t)r * D;
    device float* yr = out + (int64_t)r * D;
    float s = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) s += xr[d];
    float mean = block_sum(s, sh, lid, lsz) / (float)D;
    float v = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float diff = xr[d] - mean;
        v += diff * diff;
    }
    float rstd = rsqrt(block_sum(v, sh, lid, lsz) / (float)D + eps);
    if (lid == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float yv = (xr[d] - mean) * rstd * gamma[d] + beta[d];
        yr[d] = rnd ? bf16_rne(yv) : yv;
    }
}
kernel void k_ln_bwd_dx(device float* dx [[buffer(0)]], device const float* dout [[buffer(1)]], device const float* x [[buffer(2)]], device const float* mean [[buffer(3)]], device const float* rstd [[buffer(4)]], device const float* gamma [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], constant int& accum [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* dr = dout + (int64_t)r * D;
    device const float* xr = x + (int64_t)r * D;
    device float* orow = dx + (int64_t)r * D;
    float mu = mean[r], rs = rstd[r];
    float su = 0.f, sx = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        su += u;
        sx += u * xh;
    }
    float mu_u = block_sum(su, sh, lid, lsz) / (float)D;
    float mu_x = block_sum(sx, sh, lid, lsz) / (float)D;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float u = dr[d] * gamma[d];
        float xh = (xr[d] - mu) * rs;
        float g = rs * (u - mu_u - xh * mu_x);
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
// 8 row lanes x 32 cols, 256 threads.
kernel void k_ln_bwd_params(device float* g [[buffer(0)]], constant int& beta_off [[buffer(1)]], device const float* dout [[buffer(2)]], device const float* x [[buffer(3)]], device const float* mean [[buffer(4)]], device const float* rstd [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float shg[8][32];
    threadgroup float shb[8][32];
    int tx = (int)(lid & 31), ty = (int)(lid >> 5);
    int col = (int)tg * 32 + tx;
    if (col >= D) return;
    float sg = 0.f, sb = 0.f;
    for (int r = ty; r < rows; r += 8) {
        float d = dout[(int64_t)r * D + col];
        float xh = (x[(int64_t)r * D + col] - mean[r]) * rstd[r];
        sg += d * xh;
        sb += d;
    }
    shg[ty][tx] = sg; shb[ty][tx] = sb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float gg = 0.f, bb = 0.f;
        for (int k = 0; k < 8; k++) { gg += shg[k][tx]; bb += shb[k][tx]; }
        g[col] += gg;
        g[beta_off + col] += bb;
    }
}

// ---------------------------------------------------------------------------
// Attention softmax (fp32)
// ---------------------------------------------------------------------------
kernel void k_softmax_causal(device float* s [[buffer(0)]], constant int& BH [[buffer(1)]], constant int& QS [[buffer(2)]], constant int& T [[buffer(3)]], constant int& q0 [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int row = (int)tg;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    device float* r = s + (int64_t)row * T;
    float mx = -1e38f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) mx = fmax(mx, r[j]);
    mx = block_max(mx, sh, lid, lsz);
    float sum = 0.f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) sum += exp(r[j] - mx);
    sum = block_sum(sum, sh, lid, lsz);
    float inv = 1.f / sum;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) r[j] = exp(r[j] - mx) * inv;
    for (int j = allowed + 1 + (int)lid; j < T; j += (int)lsz) r[j] = 0.f;
}
kernel void k_softmax_causal_bwd(device float* dp [[buffer(0)]], device const float* p [[buffer(1)]], constant int& BH [[buffer(2)]], constant int& QS [[buffer(3)]], constant int& T [[buffer(4)]], constant int& q0 [[buffer(5)]], constant float& scale [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int row = (int)tg;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    device float* dpr = dp + (int64_t)row * T;
    device const float* pr = p + (int64_t)row * T;
    float dot = 0.f;
    for (int j = (int)lid; j <= allowed; j += (int)lsz) dot += dpr[j] * pr[j];
    dot = block_sum(dot, sh, lid, lsz);
    for (int j = (int)lid; j <= allowed; j += (int)lsz)
        dpr[j] = pr[j] * (dpr[j] - dot) * scale;
    for (int j = allowed + 1 + (int)lid; j < T; j += (int)lsz) dpr[j] = 0.f;
}

// ---------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------
kernel void k_swiglu_fwd(device float* out [[buffer(0)]], device const float* w1 [[buffer(1)]], device const float* w2 [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& bf16 [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const bool rin = (bf16 & 2) != 0;
    for (int64_t i = gid; i < n; i += gsz) {
        float a = rin ? bf16_rne(w1[i]) : w1[i];
        float b = rin ? bf16_rne(w2[i]) : w2[i];
        float s = a / (1.f + exp(-a));
        if (bf16) { s = bf16_rne(s); out[i] = bf16_rne(s * b); }
        else out[i] = s * b;
    }
}
kernel void k_swiglu_bwd(device float* w1_io [[buffer(0)]], device float* w2_io [[buffer(1)]], device const float* da [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& bf16 [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const bool rin = (bf16 & 2) != 0, rda = (bf16 & 4) != 0;
    for (int64_t i = gid; i < n; i += gsz) {
        float x = rin ? bf16_rne(w1_io[i]) : w1_io[i];
        float y = rin ? bf16_rne(w2_io[i]) : w2_io[i];
        float g = rda ? bf16_rne(da[i]) : da[i];
        float sig = 1.f / (1.f + exp(-x));
        float s = x * sig;
        float ds = sig * (1.f + x * (1.f - sig));
        if (bf16) {
            float s_bf = bf16_rne(s);
            w1_io[i] = bf16_rne(g * y * ds);
            w2_io[i] = bf16_rne(g * s_bf);
        } else {
            w1_io[i] = g * y * ds;
            w2_io[i] = g * s;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused head cross-entropy
// ---------------------------------------------------------------------------
kernel void k_ce_grad(device float* logits [[buffer(0)]], device const int* tgt [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& V [[buffer(3)]], constant float& scale [[buffer(4)]], device float* loss [[buffer(5)]], constant int& bf16 [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    int t = tgt[r];
    device float* lr = logits + (int64_t)r * V;
    if (t < 0) {
        for (int j = (int)lid; j < V; j += (int)lsz) lr[j] = 0.f;
        return;
    }
    float tlog = bf16 ? bf16_rne(lr[t]) : lr[t];
    float mx = -1e38f;
    for (int j = (int)lid; j < V; j += (int)lsz) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        mx = fmax(mx, v);
    }
    mx = block_max(mx, sh, lid, lsz);
    float sum = 0.f;
    for (int j = (int)lid; j < V; j += (int)lsz) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        sum += exp(v - mx);
    }
    sum = block_sum(sum, sh, lid, lsz);
    if (lid == 0) atomic_fetch_add_explicit((device atomic_float*)loss, (mx + log(sum) - tlog) * scale, memory_order_relaxed);
    float inv = scale / sum;
    for (int j = (int)lid; j < V; j += (int)lsz) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        float g = exp(v - mx) * inv;
        if (j == t) g -= scale;
        lr[j] = bf16 ? bf16_rne(g) : g;
    }
}

// ---------------------------------------------------------------------------
// Gradient norm
// ---------------------------------------------------------------------------
kernel void k_sumsq(device const float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], device float* out [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    float s = 0.f;
    for (int64_t i = (int64_t)tg * lsz + lid; i < n; i += (int64_t)gsz) s += x[i] * x[i];
    s = block_sum(s, sh, lid, lsz);
    if (lid == 0) atomic_fetch_add_explicit((device atomic_float*)out, s, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Head chunk pack / unpack
// ---------------------------------------------------------------------------
kernel void k_pack_rows(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], constant int& t0 [[buffer(5)]], constant int& len [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    device const float* src = in + ((int64_t)b * T + t0 + i) * D;
    device float* dst = out + (int64_t)row * D;
    for (int d = (int)lid; d < D; d += (int)lsz) dst[d] = src[d];
}
kernel void k_unpack_rows(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], constant int& t0 [[buffer(5)]], constant int& len [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    device float* dst = out + ((int64_t)b * T + t0 + i) * D;
    device const float* src = in + (int64_t)row * D;
    for (int d = (int)lid; d < D; d += (int)lsz) dst[d] = src[d];
}

// ---------------------------------------------------------------------------
// v1.7: RMSNorm (optional FiLM), interleaved RoPE, L2 norm, activations
// ---------------------------------------------------------------------------
kernel void k_mul_out(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = a[i] * b[i];
}
kernel void k_mul_inplace(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) a[i] *= b[i];
}
kernel void k_exp_vec(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = exp(in[i]);
}
kernel void k_rmsnorm_fwd(device float* out [[buffer(0)]], device float* rstd_out [[buffer(1)]], device const float* x [[buffer(2)]], device const float* w [[buffer(3)]], device const float* mod [[buffer(4)]], constant int& has_mod [[buffer(5)]], constant int& rows [[buffer(6)]], constant int& D [[buffer(7)]], constant float& eps [[buffer(8)]], constant int& rnd [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* xr = x + (int64_t)r * D;
    device float* yr = out + (int64_t)r * D;
    float s = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) { float v = xr[d]; s += v * v; }
    float rs = rsqrt(block_sum(s, sh, lid, lsz) / (float)D + eps);
    if (lid == 0) rstd_out[r] = rs;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        float yv;
        if (rnd == 2) {
            float wn = bf16_rne(we);
            float an = xr[d] * rs;
            yv = bf16_rne(an * wn);
        } else {
            yv = xr[d] * rs * we;
            if (rnd == 1) yv = bf16_rne(yv);
        }
        yr[d] = yv;
    }
}
kernel void k_rmsnorm_bwd_dx(device float* dx [[buffer(0)]], device const float* dout [[buffer(1)]], device const float* x [[buffer(2)]], device const float* rstd [[buffer(3)]], device const float* w [[buffer(4)]], device const float* mod [[buffer(5)]], constant int& has_mod [[buffer(6)]], constant int& rows [[buffer(7)]], constant int& D [[buffer(8)]], constant int& accum [[buffer(9)]], constant int& rnd [[buffer(10)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* dr = dout + (int64_t)r * D;
    device const float* xr = x + (int64_t)r * D;
    device float* orow = dx + (int64_t)r * D;
    float rs = rstd[r];
    float dot = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        dot += dr[d] * we * xr[d];
    }
    float dot_s = block_sum(dot, sh, lid, lsz);
    float coef = rs * rs * rs * dot_s / (float)D;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        float g = rs * we * dr[d] - coef * xr[d];
        if (rnd) g = bf16_rne(g);
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
kernel void k_rmsnorm_bwd_w(device float* dw [[buffer(0)]], device float* dmod [[buffer(1)]], device const float* dout [[buffer(2)]], device const float* x [[buffer(3)]], device const float* rstd [[buffer(4)]], device const float* w [[buffer(5)]], device const float* mod [[buffer(6)]], constant int& has_mod [[buffer(7)]], constant int& rows [[buffer(8)]], constant int& D [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[8][32];
    int tx = (int)(lid & 31), ty = (int)(lid >> 5);
    int col = (int)tg * 32 + tx;
    if (col >= D) return;
    float acc = 0.f;
    for (int r = ty; r < rows; r += 8) acc += dout[(int64_t)r * D + col] * x[(int64_t)r * D + col] * rstd[r];
    sh[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += sh[k][tx];
        float wf = has_mod ? (1.f + mod[col]) : 1.f;
        dw[col] += s * wf;
        if (has_mod) dmod[col] += s * w[col];
    }
}
kernel void k_rope_interleaved_fwd(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int hlf = Dh >> 1;
    int64_t base = (((int64_t)b * H + h) * T + t) * Dh;
    device const float* src = in + base;
    device float* dst = out + base;
    for (int j = (int)lid; j < hlf; j += (int)lsz) {
        float x1 = src[2 * j], x2 = src[2 * j + 1];
        if (rnd) { x1 = bf16_rne(x1); x2 = bf16_rne(x2); }
        float c = cos_tab[t * hlf + j], s = sin_tab[t * hlf + j];
        if (rnd) { c = bf16_rne(c); s = bf16_rne(s); }
        float y1 = rnd ? bf16_rne(x1 * c) - bf16_rne(x2 * s) : x1 * c - x2 * s;
        float y2 = rnd ? bf16_rne(x1 * s) + bf16_rne(x2 * c) : x1 * s + x2 * c;
        dst[2 * j] = rnd ? bf16_rne(y1) : y1;
        dst[2 * j + 1] = rnd ? bf16_rne(y2) : y2;
    }
}
kernel void k_rope_interleaved_bwd_flat(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], device const float* cos_tab [[buffer(2)]], device const float* sin_tab [[buffer(3)]], constant int& B [[buffer(4)]], constant int& T [[buffer(5)]], constant int& H [[buffer(6)]], constant int& Dh [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int hlf = Dh >> 1;
    int64_t base = (((int64_t)b * H + h) * T + t) * Dh;
    device const float* g = grad_in + base;
    device float* dst = out + base;
    for (int j = (int)lid; j < hlf; j += (int)lsz) {
        float g1 = g[2 * j], g2 = g[2 * j + 1];
        if (rnd) { g1 = bf16_rne(g1); g2 = bf16_rne(g2); }
        float c = cos_tab[t * hlf + j], s = sin_tab[t * hlf + j];
        if (rnd) { c = bf16_rne(c); s = bf16_rne(s); }
        dst[2 * j] = rnd ? bf16_rne(bf16_rne(g1 * c) + bf16_rne(g2 * s)) : g1 * c + g2 * s;
        dst[2 * j + 1] = rnd ? bf16_rne(bf16_rne(g2 * c) - bf16_rne(g1 * s)) : -g1 * s + g2 * c;
    }
}
kernel void k_l2norm_fwd(device float* out [[buffer(0)]], device float* norm_out [[buffer(1)]], device const float* x [[buffer(2)]], constant int& rows [[buffer(3)]], constant int& D [[buffer(4)]], constant float& eps [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* xr = x + (int64_t)r * D;
    device float* yr = out + (int64_t)r * D;
    float s = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) s += xr[d] * xr[d];
    float norm = sqrt(block_sum(s, sh, lid, lsz));
    if (lid == 0) norm_out[r] = norm;
    float inv = 1.f / max(norm, eps);
    for (int d = (int)lid; d < D; d += (int)lsz) yr[d] = xr[d] * inv;
}
kernel void k_l2norm_bwd_dx(device float* dx [[buffer(0)]], device const float* dout [[buffer(1)]], device const float* x [[buffer(2)]], device const float* norm_in [[buffer(3)]], constant int& rows [[buffer(4)]], constant int& D [[buffer(5)]], constant int& accum [[buffer(6)]], constant float& eps [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    device const float* dr = dout + (int64_t)r * D;
    device const float* xr = x + (int64_t)r * D;
    device float* orow = dx + (int64_t)r * D;
    float norm = norm_in[r];
    if (norm <= eps) {
        float inv = 1.f / eps;
        for (int d = (int)lid; d < D; d += (int)lsz) { if (accum) orow[d] += dr[d] * inv; else orow[d] = dr[d] * inv; }
        return;
    }
    float dot = 0.f;
    for (int d = (int)lid; d < D; d += (int)lsz) dot += dr[d] * xr[d];
    float ds = block_sum(dot, sh, lid, lsz);
    float inv = 1.f / norm;
    float coef = inv * inv * inv * ds;
    for (int d = (int)lid; d < D; d += (int)lsz) {
        float g = inv * dr[d] - coef * xr[d];
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
kernel void k_unit_lower_inv(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], constant int& nbatch [[buffer(2)]], constant int& n [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[64 * 64];
    int b = (int)tg;
    int j = (int)lid;
    if (b >= nbatch || j >= n) return;
    device const float* ab = a + (int64_t)b * n * n;
    device float* ob = out + (int64_t)b * n * n;
    for (int i = 0; i < n; i++) {
        if (i < j) sh[i * 64 + j] = 0.f;
        else if (i == j) sh[i * 64 + j] = 1.f;
        else {
            float s = 0.f;
            for (int k = j; k < i; k++) s -= ab[i * n + k] * sh[k * 64 + j];
            sh[i * 64 + j] = s;
        }
    }
    for (int i = 0; i < n; i++) ob[i * n + j] = sh[i * 64 + j];
}
kernel void k_silu_fwd(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], constant int64_t& n [[buffer(2)]], constant int& rnd [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float v = x[i];
        float y = v / (1.f + exp(-v));
        out[i] = rnd ? bf16_rne(y) : y;
    }
}
kernel void k_silu_bwd(device float* dx [[buffer(0)]], device const float* x [[buffer(1)]], device const float* dy [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& rnd [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float v = x[i];
        float sig = 1.f / (1.f + exp(-v));
        float g = dy[i] * sig * (1.f + v * (1.f - sig));
        dx[i] = rnd ? bf16_rne(g) : g;
    }
}
kernel void k_sigmoid_fwd(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], constant int64_t& n [[buffer(2)]], constant int& rnd [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float y = 1.f / (1.f + exp(-x[i]));
        out[i] = rnd ? bf16_rne(y) : y;
    }
}

kernel void k_lincomb(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant float& sa [[buffer(3)]], constant float& sb [[buffer(4)]], constant int64_t& n [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = sa * a[i] + sb * b[i];
}
kernel void k_vres_mix_fwd(device float* out [[buffer(0)]], device const float* raw [[buffer(1)]], device const float* v0 [[buffer(2)]], constant float& lam [[buffer(3)]], constant int& has_v0 [[buffer(4)]], constant int& rnd [[buffer(5)]], constant int64_t& n [[buffer(6)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    float l = rnd ? bf16_rne(lam) : lam;
    float om = rnd ? bf16_rne(1.f - l) : (1.f - l);
    for (int64_t j = gid; j < n; j += gsz) {
        float a = rnd ? bf16_rne(raw[j]) : raw[j];
        float t1 = rnd ? bf16_rne(om * a) : om * a;
        if (has_v0) {
            float b = rnd ? bf16_rne(v0[j]) : v0[j];
            float t2 = rnd ? bf16_rne(l * b) : l * b;
            float s = t1 + t2;
            out[j] = rnd ? bf16_rne(s) : s;
        } else out[j] = t1;
    }
}
kernel void k_vres_mix_bwd(device float* draw [[buffer(0)]], device float* dv0 [[buffer(1)]], device float* dalpha_accum [[buffer(2)]], device const float* dout [[buffer(3)]], device const float* raw [[buffer(4)]], device const float* v0 [[buffer(5)]], constant float& lam [[buffer(6)]], constant int& has_v0 [[buffer(7)]], constant int& rnd [[buffer(8)]], constant int64_t& n [[buffer(9)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    float l = rnd ? bf16_rne(lam) : lam;
    float om = rnd ? bf16_rne(1.f - l) : (1.f - l);
    float sigder = l * (1.f - l);
    float local_dl = 0.f;
    for (int64_t j = (int64_t)tg * lsz + lid; j < n; j += (int64_t)gsz) {
        float g = rnd ? bf16_rne(dout[j]) : dout[j];
        float a = rnd ? bf16_rne(raw[j]) : raw[j];
        float d0 = has_v0 ? (rnd ? bf16_rne(v0[j]) : v0[j]) : 0.f;
        float gr = rnd ? bf16_rne(om * g) : om * g;
        draw[j] += gr;
        if (has_v0) {
            float gv = rnd ? bf16_rne(l * g) : l * g;
            dv0[j] += gv;
            local_dl += dout[j] * (d0 - a);
        }
    }
    float v = block_sum(local_dl, sh, lid, lsz);
    if (lid == 0 && has_v0) atomic_fetch_add_explicit((device atomic_float*)dalpha_accum, v * sigder, memory_order_relaxed);
}
kernel void k_bias_add_round(device float* y [[buffer(0)]], device const float* bias [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& n [[buffer(3)]], constant int& rnd [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int r = (int)tg;
    if (r >= rows) return;
    device float* yr = y + (int64_t)r * n;
    for (int d = (int)lid; d < n; d += (int)lsz) {
        float v = yr[d] + bias[d];
        yr[d] = rnd ? bf16_rne(v) : v;
    }
}
kernel void k_sum_rows(device float* db [[buffer(0)]], device const float* dy [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& n [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float sh[8][32];
    int tx = (int)(lid & 31), ty = (int)(lid >> 5);
    int col = (int)tg * 32 + tx;
    if (col >= n) return;
    float acc = 0.f;
    for (int r = ty; r < rows; r += 8) acc += dy[(int64_t)r * n + col];
    sh[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += sh[k][tx];
        db[col] += s;
    }
}
kernel void k_tanh1(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) out[0] = tanh(x[0]);
}
kernel void k_scale_vec(device float* x [[buffer(0)]], device const float* s [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    float sv = s[0];
    for (int64_t j = gid; j < n; j += gsz) x[j] *= sv;
}
kernel void k_dot(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant int64_t& n [[buffer(2)]], device float* out [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32];
    float s = 0.f;
    for (int64_t i = (int64_t)tg * lsz + lid; i < n; i += (int64_t)gsz) s += a[i] * b[i];
    s = block_sum(s, sh, lid, lsz);
    if (lid == 0) atomic_fetch_add_explicit((device atomic_float*)out, s, memory_order_relaxed);
}
kernel void k_gate_bwd(device float* gate_grad [[buffer(0)]], device const float* dot [[buffer(1)]], device const float* tanh_val [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) { float t = tanh_val[0]; gate_grad[0] += dot[0] * (1.f - t * t); }
}
kernel void k_emb_gather(device float* out [[buffer(0)]], device const float* wte [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device float* dst = out + (int64_t)t * D;
    device const float* wr = wte + row;
    for (int d = (int)lid; d < D; d += (int)lsz) dst[d] = wr[d];
}
kernel void k_scale_flat_scalar(device float* x [[buffer(0)]], constant float& s [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t j = gid; j < n; j += gsz) x[j] *= s;
}
kernel void k_engram_grad_scatter(device float* gw [[buffer(0)]], device const float* dout [[buffer(1)]], device const int* idx [[buffer(2)]], constant int& ntok [[buffer(3)]], constant int& D [[buffer(4)]], constant float& scale [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int t = (int)tg;
    if (t >= ntok) return;
    int64_t row = (int64_t)idx[t] * D;
    device const float* src = dout + (int64_t)t * D;
    device float* dst = gw + row;
    for (int d = (int)lid; d < D; d += lsz) atomic_fetch_add_explicit((device atomic_float*)(dst + d), src[d] * scale, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// v1.7 DeltaNet chunk helpers
// ---------------------------------------------------------------------------
kernel void k_dn_pack_hd(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& NH [[buffer(3)]], constant int& T [[buffer(4)]], constant int& HD [[buffer(5)]], constant int& CS [[buffer(6)]], constant int& NCHUNK [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = NCHUNK * B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, q2 = q / NH, b = q2 % B, c = q2 / B;
    int t = c * CS + pos;
    device float* d = dst + (int64_t)gid * HD;
    if (t < T) {
        device const float* s = src + (((int64_t)b * NH + h) * T + t) * HD;
        for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = s[i];
    } else for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = 0.f;
}
kernel void k_dn_pack_s(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& NH [[buffer(3)]], constant int& T [[buffer(4)]], constant int& CS [[buffer(5)]], constant int& NCHUNK [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int gid = (int)tg;
    int total = NCHUNK * B * NH * CS;
    if (gid >= total || lid != 0) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, q2 = q / NH, b = q2 % B, c = q2 / B;
    int t = c * CS + pos;
    dst[gid] = (t < T) ? src[((int64_t)b * NH + h) * T + t] : 0.f;
}
kernel void k_dn_unpack_hd(device float* dst [[buffer(0)]], device const float* src_chunk [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& HD [[buffer(6)]], constant int& CS [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    device const float* s = src_chunk + (((int64_t)c * B * NH + (int64_t)b * NH + h) * CS + pos) * HD;
    device float* d = dst + (((int64_t)b * NH + h) * T + t) * HD;
    for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = s[i];
}
kernel void k_dn_scatter_add_hd(device float* dst [[buffer(0)]], device const float* src_chunk [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& HD [[buffer(6)]], constant int& CS [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    device const float* s = src_chunk + (((int64_t)c * B * NH + (int64_t)b * NH + h) * CS + pos) * HD;
    device float* d = dst + (((int64_t)b * NH + h) * T + t) * HD;
    for (int i = (int)lid; i < HD; i += (int)lsz) d[i] += s[i];
}
kernel void k_dn_cumsum(device float* g_cum [[buffer(0)]], device const float* la [[buffer(1)]], constant int& M [[buffer(2)]], constant int& CS [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    uint m = tg;
    if ((int)m >= M || lid != 0) return;
    float s = 0.f;
    for (int i = 0; i < CS; i++) { s += la[(int64_t)m * CS + i]; g_cum[(int64_t)m * CS + i] = s; }
}
kernel void k_dn_decay(device float* decay_strict [[buffer(0)]], device float* decay_causal [[buffer(1)]], device float* flag [[buffer(2)]], device const float* g_cum [[buffer(3)]], constant int& M [[buffer(4)]], constant int& CS [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * CS;
    for (int64_t i = gid; i < total; i += gsz) {
        int j = (int)(i % CS); int64_t q = i / CS; int r = (int)(q % CS); int m = (int)(q / CS);
        float raw = g_cum[(int64_t)m * CS + r] - g_cum[(int64_t)m * CS + j];
        float cl = clamp(raw, -20.f, 20.f);
        float e = exp(cl);
        decay_strict[i] = (r > j) ? e : 0.f;
        decay_causal[i] = (r >= j) ? e : 0.f;
        flag[i] = (raw > -20.f && raw < 20.f) ? 1.f : 0.f;
    }
}
kernel void k_dn_build_a(device float* a [[buffer(0)]], device const float* kk [[buffer(1)]], device const float* decay_strict [[buffer(2)]], device const float* beta [[buffer(3)]], constant int& M [[buffer(4)]], constant int& CS [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * CS;
    for (int64_t i = gid; i < total; i += gsz) {
        int j = (int)(i % CS); int64_t q = i / CS; int r = (int)(q % CS); int m = (int)(q / CS);
        float v = beta[(int64_t)m * CS + r] * decay_strict[i] * kk[i];
        a[i] = (r == j) ? 1.f : v;
    }
}
kernel void k_dn_rhs(device float* rhs_w [[buffer(0)]], device float* rhs_u [[buffer(1)]], device const float* k_c [[buffer(2)]], device const float* v_c [[buffer(3)]], device const float* g_cum [[buffer(4)]], device const float* beta [[buffer(5)]], constant int& M [[buffer(6)]], constant int& CS [[buffer(7)]], constant int& HD [[buffer(8)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * HD;
    for (int64_t i = gid; i < total; i += gsz) {
        int64_t q = i / HD; int r = (int)(q % CS); int m = (int)(q / CS);
        float b = beta[(int64_t)m * CS + r];
        rhs_w[i] = b * exp(g_cum[(int64_t)m * CS + r]) * k_c[i];
        rhs_u[i] = b * v_c[i];
    }
}
kernel void k_dn_mul_decay_mat(device float* mat [[buffer(0)]], device const float* decay [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) mat[i] *= decay[i];
}
kernel void k_dn_scale_rows(device float* out [[buffer(0)]], device const float* src [[buffer(1)]], device const float* g_cum [[buffer(2)]], constant int& M [[buffer(3)]], constant int& CS [[buffer(4)]], constant int& HD [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * HD;
    for (int64_t i = gid; i < total; i += gsz) {
        int64_t q = i / HD; int r = (int)(q % CS); int m = (int)(q / CS);
        out[i] = src[i] * exp(g_cum[(int64_t)m * CS + r]);
    }
}
kernel void k_dn_kdecay(device float* k_decay [[buffer(0)]], device const float* k_c [[buffer(1)]], device const float* g_cum [[buffer(2)]], device float* chunk_decay [[buffer(3)]], constant int& M [[buffer(4)]], constant int& CS [[buffer(5)]], constant int& HD [[buffer(6)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * HD;
    for (int64_t i = gid; i < total; i += gsz) {
        int64_t q = i / HD; int r = (int)(q % CS); int m = (int)(q / CS);
        float g_end = g_cum[(int64_t)m * CS + CS - 1];
        float diff = clamp(g_end - g_cum[(int64_t)m * CS + r], -20.f, 20.f);
        k_decay[i] = k_c[i] * exp(diff);
    }
}
kernel void k_dn_chunk_decay(device float* chunk_decay [[buffer(0)]], device const float* g_cum [[buffer(1)]], constant int& M [[buffer(2)]], constant int& CS [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    uint m = tg;
    if ((int)m >= M || lid != 0) return;
    chunk_decay[m] = exp(g_cum[(int64_t)m * CS + CS - 1]);
}
kernel void k_dn_sub(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = a[i] - b[i];
}
kernel void k_logsigmoid_clamp8(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float v = x[i];
        float m = min(v, 0.f);
        float l = m - log(1.f + exp(-fabs(v)));
        out[i] = max(l, -8.f);
    }
}
kernel void k_logsigmoid_clamp8_bwd(device float* dx [[buffer(0)]], device const float* x [[buffer(1)]], device const float* dout [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float v = x[i];
        float m = min(v, 0.f);
        float l = m - log(1.f + exp(-fabs(v)));
        if (l < -8.f) { dx[i] = 0.f; continue; }
        float sig = 1.f / (1.f + exp(-v));
        dx[i] = dout[i] * (1.f - sig);
    }
}
kernel void k_bt_to_bht(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& NH [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)B * T * NH;
    for (int64_t i = gid; i < total; i += gsz) {
        int h = (int)(i % NH); int64_t q = i / NH; int t = (int)(q % T); int b = (int)(q / T);
        dst[((int64_t)b * NH + h) * T + t] = src[i];
    }
}
kernel void k_bht_to_bt(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& accum [[buffer(5)]], constant int& rnd [[buffer(6)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)B * T * NH;
    for (int64_t i = gid; i < total; i += gsz) {
        int h = (int)(i % NH); int64_t q = i / NH; int t = (int)(q % T); int b = (int)(q / T);
        float v = src[((int64_t)b * NH + h) * T + t];
        if (rnd) v = bf16_rne(v);
        if (accum) dst[i] += v; else dst[i] = v;
    }
}
kernel void k_reduce_heads_hm(device float* out [[buffer(0)]], device const float* grad_in [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& Nkv [[buffer(4)]], constant int& H [[buffer(5)]], constant int& Dh [[buffer(6)]], constant int& nrep [[buffer(7)]], constant int& rnd [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    int64_t obase = (((int64_t)b * Nkv + g) * T + t) * Dh;
    for (int d = (int)lid; d < Dh; d += (int)lsz) {
        float acc = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            float v = grad_in[(((int64_t)b * H + h) * T + t) * Dh + d];
            if (rnd) v = bf16_rne(v);
            acc += v;
        }
        out[obase + d] = acc;
    }
}
kernel void k_make_rope_tables(device float* cos_tab [[buffer(0)]], device float* sin_tab [[buffer(1)]], constant int& T [[buffer(2)]], constant int& Dh [[buffer(3)]], constant float& base [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int hlf = Dh >> 1;
    int total = T * hlf;
    for (int idx = (int)gid; idx < total; idx += (int)gsz) {
        int t = idx / hlf, j = idx - t * hlf;
        float inv = 1.f / pow(base, (float)(2 * j) / (float)Dh);
        float e = (float)t * inv;
        cos_tab[idx] = cos(e);
        sin_tab[idx] = sin(e);
    }
}

kernel void k_dn_pack_chunk_hd(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& HD [[buffer(6)]], constant int& CS [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    device float* d = dst + (int64_t)gid * HD;
    if (t < T) {
        device const float* s = src + (((int64_t)b * NH + h) * T + t) * HD;
        for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = s[i];
    } else for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = 0.f;
}
kernel void k_dn_pack_chunk_s(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& CS [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total || lid != 0) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    dst[gid] = (t < T) ? src[((int64_t)b * NH + h) * T + t] : 0.f;
}
kernel void k_dn_scatter_chunk_hd_add(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& HD [[buffer(6)]], constant int& CS [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    device const float* s = src + (int64_t)gid * HD;
    device float* d = dst + (((int64_t)b * NH + h) * T + t) * HD;
    for (int i = (int)lid; i < HD; i += (int)lsz) d[i] += s[i];
}
kernel void k_dn_scatter_chunk_s_add(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& CS [[buffer(6)]], constant int& accum [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total || lid != 0) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    int64_t di = ((int64_t)b * NH + h) * T + t;
    if (accum) dst[di] += src[gid]; else dst[di] = src[gid];
}
kernel void k_dn_revcumsum(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], constant int& M [[buffer(2)]], constant int& CS [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    uint m = tg;
    if ((int)m >= M || lid != 0) return;
    float s = 0.f;
    for (int i = CS - 1; i >= 0; i--) { s += in[(int64_t)m * CS + i]; out[(int64_t)m * CS + i] = s; }
}
kernel void k_sigmoid_bwd(device float* dx [[buffer(0)]], device const float* x [[buffer(1)]], device const float* dy [[buffer(2)]], constant int64_t& n [[buffer(3)]], constant int& rnd [[buffer(4)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) {
        float v = x[i];
        float y = 1.f / (1.f + exp(-v));
        float g = dy[i] * y * (1.f - y);
        dx[i] = rnd ? bf16_rne(g) : g;
    }
}

kernel void k_add_row_broadcast(device float* x [[buffer(0)]], device const float* row [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& D [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int r = (int)tg;
    if (r >= rows) return;
    device float* xr = x + (int64_t)r * D;
    for (int d = (int)lid; d < D; d += (int)lsz) xr[d] += row[d];
}
kernel void k_pack_mtp_rows(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg, Tm = T - 1;
    if (row >= B * Tm) return;
    int b = row / Tm, t = row - b * Tm;
    device const float* s = src + ((int64_t)b * T + t) * D;
    device float* d = dst + (int64_t)row * D;
    for (int i = (int)lid; i < D; i += (int)lsz) d[i] = s[i];
}
kernel void k_unpack_mtp_add(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant int& B [[buffer(2)]], constant int& T [[buffer(3)]], constant int& D [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int row = (int)tg, Tm = T - 1;
    if (row >= B * Tm) return;
    int b = row / Tm, t = row - b * Tm;
    device float* d = dst + ((int64_t)b * T + t) * D;
    device const float* s = src + (int64_t)row * D;
    for (int i = (int)lid; i < D; i += (int)lsz) d[i] += s[i];
}
kernel void k_ce_z_grad(device float* logits [[buffer(0)]], device const int* tgt [[buffer(1)]], constant int& rows [[buffer(2)]], constant int& V [[buffer(3)]], constant float& scale [[buffer(4)]], constant float& z_weight [[buffer(5)]], device float* loss [[buffer(6)]], device float* ce [[buffer(7)]], constant int& bf16 [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int r = (int)tg;
    if (r >= rows) return;
    int t = tgt[r];
    device float* lr = logits + (int64_t)r * V;
    if (t < 0) {
        for (int j = (int)lid; j < V; j += (int)lsz) lr[j] = 0.f;
        return;
    }
    float tlog = bf16 ? bf16_rne(lr[t]) : lr[t];
    float mx = -1e38f;
    for (int j = (int)lid; j < V; j += (int)lsz) { float v = bf16 ? bf16_rne(lr[j]) : lr[j]; mx = fmax(mx, v); }
    mx = block_max(mx, sh, lid, lsz);
    float sum = 0.f;
    for (int j = (int)lid; j < V; j += (int)lsz) { float v = bf16 ? bf16_rne(lr[j]) : lr[j]; sum += exp(v - mx); }
    sum = block_sum(sum, sh, lid, lsz);
    float logz = mx + log(sum);
    if (lid == 0) {
        atomic_fetch_add_explicit((device atomic_float*)loss, ((logz - tlog) + z_weight * logz * logz) * scale, memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)ce, (logz - tlog) * scale, memory_order_relaxed);
    }
    float pm = 1.f + 2.f * z_weight * logz;
    float inv = scale / sum;
    for (int j = (int)lid; j < V; j += (int)lsz) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        float g = exp(v - mx) * inv * pm;
        if (j == t) g -= scale;
        lr[j] = bf16 ? bf16_rne(g) : g;
    }
}

kernel void k_dn_gdiff_grad(device float* dG [[buffer(0)]], device const float* tmat [[buffer(1)]], device const float* flag [[buffer(2)]], constant int& M [[buffer(3)]], constant int& CS [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg, tid = (int)lid;
    if (m >= M || tid >= CS) return;
    int64_t base = (int64_t)m * CS * CS;
    int64_t gbase = (int64_t)m * CS;
    float rsum = 0.f;
    for (int j = 0; j < CS; j++) { int64_t p = base + (int64_t)tid * CS + j; rsum += tmat[p] * flag[p]; }
    float csum = 0.f;
    for (int i = 0; i < CS; i++) { int64_t p = base + (int64_t)i * CS + tid; csum += tmat[p] * flag[p]; }
    dG[gbase + tid] += rsum - csum;
}
kernel void k_dn_decay_from_da(device float* out [[buffer(0)]], device const float* dA [[buffer(1)]], device const float* beta [[buffer(2)]], device const float* kk [[buffer(3)]], device const float* decay_strict [[buffer(4)]], constant int& M [[buffer(5)]], constant int& CS [[buffer(6)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * CS;
    for (int64_t i = gid; i < total; i += gsz) {
        int64_t q = i / CS; int r = (int)(q % CS); int m = (int)(q / CS);
        out[i] = dA[i] * beta[(int64_t)m * CS + r] * kk[i] * decay_strict[i];
    }
}
kernel void k_dn_beta_from_da(device float* dbeta [[buffer(0)]], device const float* dA [[buffer(1)]], device const float* kk [[buffer(2)]], device const float* decay_strict [[buffer(3)]], constant int& M [[buffer(4)]], constant int& CS [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg, r = (int)lid;
    if (m >= M || r >= CS) return;
    int64_t base = (int64_t)m * CS * CS;
    float s = 0.f;
    for (int j = 0; j < CS; j++) { int64_t p = base + (int64_t)r * CS + j; s += dA[p] * kk[p] * decay_strict[p]; }
    dbeta[(int64_t)m * CS + r] += s;
}
kernel void k_neg(device float* x [[buffer(0)]], constant int64_t& n [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) x[i] = -x[i];
}
kernel void k_dn_mul(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = a[i] * b[i];
}
kernel void k_dn_qscaled_grad(device float* dqn [[buffer(0)]], device float* dgcum [[buffer(1)]], device const float* dqscaled [[buffer(2)]], device const float* qn [[buffer(3)]], device const float* gcum [[buffer(4)]], constant int& M [[buffer(5)]], constant int& CS [[buffer(6)]], constant int& HD [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg, r = (int)lid;
    if (m >= M || r >= CS) return;
    int64_t base = (int64_t)m * CS * HD + (int64_t)r * HD;
    float eg = exp(gcum[(int64_t)m * CS + r]);
    float dot = 0.f;
    for (int d = 0; d < HD; d++) {
        float ds = dqscaled[base + d];
        dqn[base + d] += ds * eg;
        dot += ds * qn[base + d];
    }
    dgcum[(int64_t)m * CS + r] += dot * eg;
}

kernel void k_dn_kdecay_grad_plain(device float* dk [[buffer(0)]], device const float* dKd [[buffer(1)]], device const float* g_cum [[buffer(2)]], device const float* kd_exp [[buffer(3)]], device const float* kd_flag [[buffer(4)]], device float* dG_add [[buffer(5)]], constant int& M [[buffer(6)]], constant int& CS [[buffer(7)]], constant int& HD [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int m = (int)tg;
    if (m >= M) return;
    int64_t mbase = (int64_t)m * CS * HD;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[(int64_t)m * CS + r];
        float flag = kd_flag[(int64_t)m * CS + r];
        for (int d = (int)lid; d < HD; d += (int)lsz) {
            int64_t p = mbase + (int64_t)r * HD + d;
            dk[p] += dKd[p] * eg;
        }
        if (lid == 0) {
            float s = 0.f;
            for (int d2 = 0; d2 < HD; d2++) { int64_t p = mbase + (int64_t)r * HD + d2; s += dKd[p] * g_cum[mbase + (int64_t)r * HD + d2] * eg; }
            dG_add[(int64_t)m * CS + r] -= s * flag;
            atomic_fetch_add_explicit((device atomic_float*)(dG_add + (int64_t)m * CS + CS - 1), s * flag, memory_order_relaxed);
        }
    }
}
kernel void k_dn_gdiff_nonstrict_grad(device float* dG [[buffer(0)]], device const float* dX [[buffer(1)]], device const float* mult [[buffer(2)]], device const float* decc [[buffer(3)]], device const float* flag [[buffer(4)]], constant int& M [[buffer(5)]], constant int& CS [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg, tid = (int)lid;
    if (m >= M || tid >= CS) return;
    int64_t base = (int64_t)m * CS * CS;
    int64_t gbase = (int64_t)m * CS;
    float rsum = 0.f;
    for (int j = 0; j < CS; j++) { int64_t p = base + (int64_t)tid * CS + j; rsum += dX[p] * mult[p] * decc[p] * flag[p]; }
    float csum = 0.f;
    for (int i = 0; i < CS; i++) { int64_t p = base + (int64_t)i * CS + tid; csum += dX[p] * mult[p] * decc[p] * flag[p]; }
    dG[gbase + tid] += rsum - csum;
}
kernel void k_dn_gend_grad(device float* dG [[buffer(0)]], device const float* dKd [[buffer(1)]], device const float* k_c [[buffer(2)]], device const float* kd_exp [[buffer(3)]], device const float* kd_flag [[buffer(4)]], constant int& M [[buffer(5)]], constant int& CS [[buffer(6)]], constant int& HD [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg;
    if (m >= M || lid != 0) return;
    int64_t mbase = (int64_t)m * CS * HD;
    float add_last = 0.f;
    for (int r = 0; r < CS - 1; r++) {
        float eg = kd_exp[(int64_t)m * CS + r];
        float flag = kd_flag[(int64_t)m * CS + r];
        float dot = 0.f;
        for (int d = 0; d < HD; d++) { int64_t p = mbase + (int64_t)r * HD + d; dot += dKd[p] * k_c[p] * eg; }
        float v = dot * flag; dG[(int64_t)m * CS + r] -= v; add_last += v;
    }
    dG[(int64_t)m * CS + CS - 1] += add_last;
}

kernel void k_dn_a_decay_grad(device float* dG [[buffer(0)]], device float* dbeta_add [[buffer(1)]], device float* dkk [[buffer(2)]], device const float* dA [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* kk [[buffer(5)]], device const float* decs [[buffer(6)]], device const float* flag [[buffer(7)]], constant int& M [[buffer(8)]], constant int& CS [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg, i = (int)lid;
    if (m >= M || i >= CS) return;
    int64_t base = (int64_t)m * CS * CS;
    int64_t gb = (int64_t)m * CS;
    float bi = beta[gb + i];
    float db = 0.f, rsum = 0.f, csum = 0.f;
    for (int j = 0; j < CS; j++) {
        int64_t p = base + (int64_t)i * CS + j;
        float da = dA[p], ds = decs[p], kv = kk[p];
        if (i > j) { db += da * ds * kv; dkk[p] = da * bi * ds; } else dkk[p] = 0.f;
        rsum += da * bi * ds * kv * flag[p];
    }
    for (int r = 0; r < CS; r++) {
        int64_t p = base + (int64_t)r * CS + i;
        if (r > i) csum += dA[p] * beta[gb + r] * decs[p] * kk[p] * flag[p];
    }
    dbeta_add[gb + i] += db;
    dG[gb + i] += rsum - csum;
}

kernel void k_dn_mask_mat(device float* mat [[buffer(0)]], constant int& M [[buffer(1)]], constant int& CS [[buffer(2)]], constant int& strict [[buffer(3)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * CS;
    for (int64_t i = gid; i < total; i += gsz) {
        int j = (int)(i % CS); int64_t q = i / CS; int r = (int)(q % CS);
        int ok = strict ? (r > j) : (r >= j);
        if (!ok) mat[i] = 0.f;
    }
}

kernel void k_dn_cdec_dot(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], constant int& batch [[buffer(3)]], constant int& hd2 [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    int bb = (int)tg;
    if (bb >= batch) return;
    device const float* pa = a + (int64_t)bb * hd2;
    device const float* pb = b + (int64_t)bb * hd2;
    float s = 0.f;
    for (int i = (int)lid; i < hd2; i += (int)lsz) s += pa[i] * pb[i];
    s = block_sum(s, sh, lid, lsz);
    if (lid == 0) out[bb] = s;
}
kernel void k_dn_add_last(device float* dgcum [[buffer(0)]], device const float* vals [[buffer(1)]], constant int& c [[buffer(2)]], constant int& nchunk [[buffer(3)]], constant int& bh [[buffer(4)]], constant int& CS [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int b = (int)tg;
    if (b >= bh || lid != 0) return;
    dgcum[((int64_t)c * bh + b) * CS + CS - 1] += vals[b];
}
kernel void k_dn_state_update_strided(device float* out [[buffer(0)]], device const float* gs_o [[buffer(1)]], device const float* prev [[buffer(2)]], device const float* cdecay [[buffer(3)]], constant int& batch [[buffer(4)]], constant int& hd2 [[buffer(5)]], constant int64_t& bstride [[buffer(6)]], constant int& cstride [[buffer(7)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)batch * hd2;
    for (int64_t i = gid; i < total; i += gsz) {
        int b = (int)(i / hd2);
        int64_t p = (int64_t)b * bstride + (i - (int64_t)b * hd2);
        out[p] = gs_o[p] + prev[p] * cdecay[(int64_t)b * cstride];
    }
}
kernel void k_dn_state_update(device float* out [[buffer(0)]], device const float* gs_o [[buffer(1)]], device const float* gs_prev [[buffer(2)]], device const float* cdecay [[buffer(3)]], constant int& batch [[buffer(4)]], constant int& hd2 [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)batch * hd2;
    for (int64_t i = gid; i < total; i += gsz) {
        int b = (int)(i / hd2);
        out[i] = gs_o[i] + gs_prev[i] * cdecay[b];
    }
}
kernel void k_neg_copy(device float* out [[buffer(0)]], device const float* src [[buffer(1)]], constant int64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (int64_t i = gid; i < n; i += gsz) out[i] = -src[i];
}
kernel void k_dn_unpack_s_add(device float* dst [[buffer(0)]], device const float* chunk [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& CS [[buffer(6)]], constant int& accum [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total || lid != 0) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    int64_t di = ((int64_t)b * NH + h) * T + t;
    if (accum) dst[di] += chunk[gid]; else dst[di] = chunk[gid];
}
kernel void k_zero_chunk_tail(device float* dgcum [[buffer(0)]], constant int& M [[buffer(1)]], constant int& CS [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg;
    if (m >= M || lid != 0) return;
    dgcum[(int64_t)m * CS + CS - 1] = 0.f;
}

kernel void k_dn_rhs_bwd(device float* dk [[buffer(0)]], device float* dv [[buffer(1)]], device float* dbeta [[buffer(2)]], device float* dgcum [[buffer(3)]], device const float* d_rhsw [[buffer(4)]], device const float* d_rhsu [[buffer(5)]], device const float* k_c [[buffer(6)]], device const float* v_c [[buffer(7)]], device const float* gcum [[buffer(8)]], device const float* bt [[buffer(9)]], constant int& B [[buffer(10)]], constant int& CS [[buffer(11)]], constant int& HD [[buffer(12)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int b = (int)tg;
    if (b >= B) return;
    int64_t base = (int64_t)b * CS * HD;
    int64_t rb = (int64_t)b * CS;
    for (int r = 0; r < CS; r++) {
        float btv = bt[rb + r];
        float eg = exp(gcum[rb + r]);
        for (int d = (int)lid; d < HD; d += (int)lsz) {
            int64_t p = base + (int64_t)r * HD + d;
            float drw = d_rhsw[p], dru = d_rhsu[p];
            dv[p] += dru * btv;
            dk[p] += drw * btv * eg;
        }
        if (lid == 0) {
            float sb2 = 0.f, sg2 = 0.f;
            for (int d = 0; d < HD; d++) {
                int64_t p = base + (int64_t)r * HD + d;
                float kw = k_c[p], vv = v_c[p];
                float drw = d_rhsw[p], dru = d_rhsu[p];
                sb2 += drw * eg * kw + dru * vv;
                sg2 += drw * btv * eg * kw;
            }
            dbeta[rb + r] += sb2;
            dgcum[rb + r] += sg2;
        }
    }
}
kernel void k_dn_kd_ef(device float* kd_exp [[buffer(0)]], device float* kd_flag [[buffer(1)]], device const float* gcum [[buffer(2)]], constant int& M [[buffer(3)]], constant int& CS [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg;
    if (m >= M || lid != 0) return;
    int64_t b = (int64_t)m * CS;
    float g_end = gcum[b + CS - 1];
    for (int r = 0; r < CS; r++) {
        float raw = g_end - gcum[b + r];
        float cl = clamp(raw, -20.f, 20.f);
        kd_exp[b + r] = exp(cl);
        kd_flag[b + r] = (raw > -20.f && raw < 20.f) ? 1.f : 0.f;
    }
}
kernel void k_dn_kd_add_dk(device float* dk [[buffer(0)]], device const float* d_kdec [[buffer(1)]], device const float* kd_exp [[buffer(2)]], constant int& M [[buffer(3)]], constant int& CS [[buffer(4)]], constant int& HD [[buffer(5)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    int64_t total = (int64_t)M * CS * HD;
    for (int64_t i = gid; i < total; i += gsz) {
        int64_t q = i / HD; int r = (int)(q % CS); int m = (int)(q / CS);
        dk[i] += d_kdec[i] * kd_exp[(int64_t)m * CS + r];
    }
}

kernel void k_dn_kdec_grad_final(device float* dk [[buffer(0)]], device float* dgcum [[buffer(1)]], device const float* dKd [[buffer(2)]], device const float* k_c [[buffer(3)]], device const float* kd_exp [[buffer(4)]], device const float* kd_flag [[buffer(5)]], constant int& M [[buffer(6)]], constant int& CS [[buffer(7)]], constant int& HD [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    int m = (int)tg;
    if (m >= M) return;
    int64_t mbase = (int64_t)m * CS * HD;
    int64_t rb = (int64_t)m * CS;
    // use single thread for simplicity and correctness on Metal
    if (lid != 0) return;
    float addl = 0.f;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[rb + r];
        float fl = kd_flag[rb + r];
        float dot = 0.f;
        for (int d = 0; d < HD; d++) {
            int64_t p = mbase + (int64_t)r * HD + d;
            dk[p] += dKd[p] * eg;
            dot += dKd[p] * k_c[p];
        }
        float v = dot * eg * fl;
        if (r < CS - 1) { dgcum[rb + r] -= v; addl += v; }
    }
    dgcum[rb + CS - 1] += addl;
}

kernel void k_dn_unpack_chunk_hd(device float* dst [[buffer(0)]], device const float* src_chunk [[buffer(1)]], constant int& c [[buffer(2)]], constant int& B [[buffer(3)]], constant int& NH [[buffer(4)]], constant int& T [[buffer(5)]], constant int& HD [[buffer(6)]], constant int& CS [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint lsz [[threads_per_threadgroup]]) {
    int gid = (int)tg;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS, q = gid / CS, h = q % NH, b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    device const float* s = src_chunk + (int64_t)gid * HD;
    device float* d = dst + (((int64_t)b * NH + h) * T + t) * HD;
    for (int i = (int)lid; i < HD; i += (int)lsz) d[i] = s[i];
}
