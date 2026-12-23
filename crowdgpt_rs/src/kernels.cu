// Kernels for the CrowdGPT training step.
//
// This single source is compiled at runtime by NVRTC (CUDA) and hipRTC (ROCm).
// The only differences handled here are the warp shuffle intrinsic and the
// runtime-provided builtins; all kernels use portable reduction helpers so the
// same code runs on NVIDIA waves of 32 and AMD waves of 32/64.
//
// Numerical contract (fp32 mode): plain IEEE fp32 math matching the official
// client.py fp32 path.
//
// Numerical contract (bf16 mode): explicit round-to-nearest-even (RNE) to
// bfloat16 at the exact points where PyTorch autocast inserts a bf16 cast.
// All buffers stay fp32; bf16 values are stored as fp32 with the low 16
// mantissa bits cleared. This is bit-identical to PyTorch's autocast matmuls
// (bf16 operands, fp32 accumulate, bf16 output) while requiring no native
// bf16 tensor cores and only one code path across CUDA/ROCm/Metal.

#ifdef __HIP_PLATFORM_AMD__
#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>
#endif
#define WARP_SHFL_DOWN(v, o) __shfl_down((v), (o))
#define WARP_SHFL(v, l) __shfl((v), (l))
#else
#define WARP_SHFL_DOWN(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#define WARP_SHFL(v, l) __shfl_sync(0xffffffffu, (v), (l))
#endif

// Round-to-nearest-even fp32 -> bf16 -> fp32 (matches torch.bfloat16 cast).
__device__ __forceinline__ float bf16_rne(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u; // quiet NaN
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    u &= 0xffff0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int aligned16(const void* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}
__device__ __forceinline__ float4 bf16_rne4(float4 v) {
    float4 r;
    r.x = bf16_rne(v.x);
    r.y = bf16_rne(v.y);
    r.z = bf16_rne(v.z);
    r.w = bf16_rne(v.w);
    return r;
}

__device__ __forceinline__ int warp_lane() {
    return (int)(threadIdx.x % (unsigned int)warpSize);
}
__device__ __forceinline__ int warp_id() {
    return (int)(threadIdx.x / (unsigned int)warpSize);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += WARP_SHFL_DOWN(v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v = fmaxf(v, WARP_SHFL_DOWN(v, o));
    return v;
}
// blockDim must be a multiple of warpSize; sh must hold >= blockDim/warpSize floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = warp_lane(), wid = warp_id();
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < nw) ? sh[lane] : 0.f;
        r = warp_sum(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    float res = sh[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    int lane = warp_lane(), wid = warp_id();
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    float r = 0.f;
    if (wid == 0) {
        r = (lane < nw) ? sh[lane] : -1e38f;
        r = warp_max(r);
        if (lane == 0) sh[0] = r;
    }
    __syncthreads();
    float res = sh[0];
    __syncthreads();
    return res;
}

// ---------------------------------------------------------------------------
// Elementwise utilities (vectorized float4 when both pointers are 16B aligned)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_zero(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(x)) {
        long long nv = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        float4 z;
        z.x = z.y = z.z = z.w = 0.f;
        for (long long v = i; v < nv; v += stride) x4[v] = z;
        long long tail = n - (nv << 2);
        if (i < tail) x[(nv << 2) + i] = 0.f;
    } else {
        for (long long j = i; j < n; j += stride) x[j] = 0.f;
    }
}
extern "C" __global__ void k_copy(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(dst) && aligned16(src)) {
        long long nv = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (long long v = i; v < nv; v += stride) d4[v] = s4[v];
        long long tail = n - (nv << 2);
        if (i < tail) dst[(nv << 2) + i] = src[(nv << 2) + i];
    } else {
        for (long long j = i; j < n; j += stride) dst[j] = src[j];
    }
}
extern "C" __global__ void k_scale(float* x, long long n, float s) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(x)) {
        long long nv = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (long long v = i; v < nv; v += stride) {
            float4 r = x4[v];
            r.x *= s; r.y *= s; r.z *= s; r.w *= s;
            x4[v] = r;
        }
        long long tail = n - (nv << 2);
        if (i < tail) x[(nv << 2) + i] *= s;
    } else {
        for (long long j = i; j < n; j += stride) x[j] *= s;
    }
}
extern "C" __global__ void k_add_inplace(float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(a) && aligned16(b)) {
        long long nv = n >> 2;
        float4* a4 = reinterpret_cast<float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (long long v = i; v < nv; v += stride) {
            float4 x = a4[v], y = b4[v];
            x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
            a4[v] = x;
        }
        long long tail = n - (nv << 2);
        if (i < tail) a[(nv << 2) + i] += b[(nv << 2) + i];
    } else {
        for (long long j = i; j < n; j += stride) a[j] += b[j];
    }
}
extern "C" __global__ void k_add_out(float* out, const float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(out) && aligned16(a) && aligned16(b)) {
        long long nv = n >> 2;
        float4* o4 = reinterpret_cast<float4*>(out);
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (long long v = i; v < nv; v += stride) {
            float4 x = a4[v], y = b4[v], r;
            r.x = x.x + y.x; r.y = x.y + y.y; r.z = x.z + y.z; r.w = x.w + y.w;
            o4[v] = r;
        }
        long long tail = n - (nv << 2);
        if (i < tail) out[(nv << 2) + i] = a[(nv << 2) + i] + b[(nv << 2) + i];
    } else {
        for (long long j = i; j < n; j += stride) out[j] = a[j] + b[j];
    }
}
extern "C" __global__ void k_add_scaled(float* a, const float* b, float alpha, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(a) && aligned16(b)) {
        long long nv = n >> 2;
        float4* a4 = reinterpret_cast<float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (long long v = i; v < nv; v += stride) {
            float4 x = a4[v], y = b4[v];
            x.x += alpha * y.x; x.y += alpha * y.y;
            x.z += alpha * y.z; x.w += alpha * y.w;
            a4[v] = x;
        }
        long long tail = n - (nv << 2);
        if (i < tail) a[(nv << 2) + i] += alpha * b[(nv << 2) + i];
    } else {
        for (long long j = i; j < n; j += stride) a[j] += alpha * b[j];
    }
}

// bf16 rounding helpers (autocast parity).
extern "C" __global__ void k_bf16_round(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(x)) {
        long long nv = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (long long v = i; v < nv; v += stride) x4[v] = bf16_rne4(x4[v]);
        long long tail = n - (nv << 2);
        if (i < tail) x[(nv << 2) + i] = bf16_rne(x[(nv << 2) + i]);
    } else {
        for (long long j = i; j < n; j += stride) x[j] = bf16_rne(x[j]);
    }
}
extern "C" __global__ void k_copy_round_bf16(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(dst) && aligned16(src)) {
        long long nv = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (long long v = i; v < nv; v += stride) d4[v] = bf16_rne4(s4[v]);
        long long tail = n - (nv << 2);
        if (i < tail) dst[(nv << 2) + i] = bf16_rne(src[(nv << 2) + i]);
    } else {
        for (long long j = i; j < n; j += stride) dst[j] = bf16_rne(src[j]);
    }
}
// out[b] = transpose(in[b]): in[b] is rows x cols with row stride ld_in, out[b]
// is cols x rows, packed. Used by the GEMM autotuner to change an operand's
// layout. Grid (ceil(cols/32), ceil(rows/32), batch), block (32, 8).
extern "C" __global__ void k_transpose_f32(float* out, const float* in, int rows, int cols,
                                           long long ld_in, long long stride_in, long long stride_out) {
    __shared__ float tile[32][33];
    const float* src = in + (long long)blockIdx.z * stride_in;
    float* dst = out + (long long)blockIdx.z * stride_out;
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int j = ty; j < 32; j += 8) {
        int r = r0 + j, c = c0 + tx;
        if (r < rows && c < cols) tile[j][tx] = src[(long long)r * ld_in + c];
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int c = c0 + j, r = r0 + tx;
        if (c < cols && r < rows) dst[(long long)c * rows + r] = tile[tx][j];
    }
}

// Packed bf16 operands for the tensor-core GEMM: dst[i] = bf16_rne(src[i]) as
// raw bf16 bits. On a value that is already bf16 this is exact truncation.
extern "C" __global__ void k_f32_to_bf16_bits(unsigned short* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(src) && ((reinterpret_cast<unsigned long long>(dst) & 7ULL) == 0ULL)) {
        long long nv = n >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        ushort4* d4 = reinterpret_cast<ushort4*>(dst);
        for (long long v = i; v < nv; v += stride) {
            float4 r = bf16_rne4(s4[v]);
            ushort4 o;
            o.x = (unsigned short)(__float_as_uint(r.x) >> 16);
            o.y = (unsigned short)(__float_as_uint(r.y) >> 16);
            o.z = (unsigned short)(__float_as_uint(r.z) >> 16);
            o.w = (unsigned short)(__float_as_uint(r.w) >> 16);
            d4[v] = o;
        }
        long long tail = n - (nv << 2);
        if (i < tail) {
            long long j = (nv << 2) + i;
            dst[j] = (unsigned short)(__float_as_uint(bf16_rne(src[j])) >> 16);
        }
    } else {
        for (long long j = i; j < n; j += stride)
            dst[j] = (unsigned short)(__float_as_uint(bf16_rne(src[j])) >> 16);
    }
}
// dst += bf16_rne(src): the gradient-accumulation contract of bf16 autocast
// (each micro-batch contributes its bf16-rounded gradient to fp32 masters).
extern "C" __global__ void k_add_round_bf16(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(dst) && aligned16(src)) {
        long long nv = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (long long v = i; v < nv; v += stride) {
            float4 x = d4[v], y = bf16_rne4(s4[v]);
            x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
            d4[v] = x;
        }
        long long tail = n - (nv << 2);
        if (i < tail) dst[(nv << 2) + i] += bf16_rne(src[(nv << 2) + i]);
    } else {
        for (long long j = i; j < n; j += stride) dst[j] += bf16_rne(src[j]);
    }
}

// dst = bf16_rne(dst) + src: a residual add whose addend `dst` is the fp32
// output of a bf16 GEMM, rounded here instead of in a separate pass.
extern "C" __global__ void k_round_add_bf16(float* dst, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (aligned16(dst) && aligned16(src)) {
        long long nv = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (long long v = i; v < nv; v += stride) {
            float4 x = bf16_rne4(d4[v]), y = s4[v];
            x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
            d4[v] = x;
        }
        long long tail = n - (nv << 2);
        if (i < tail) {
            long long j = (nv << 2) + i;
            dst[j] = bf16_rne(dst[j]) + src[j];
        }
    } else {
        for (long long j = i; j < n; j += stride) dst[j] = bf16_rne(dst[j]) + src[j];
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
// x (already holding engram term) += wte[idx[t]]
extern "C" __global__ void k_embed_add(float* x, const float* wte, const int* idx, int ntok, int D) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    float* xr = x + (long long)t * D;
    const float* wr = wte + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xr[d] += wr[d];
}
extern "C" __global__ void k_embed_bwd(const float* dx, float* gwte, const int* idx, int ntok, int D) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    const float* xr = dx + (long long)t * D;
    float* wr = gwte + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(wr + d, xr[d]);
}

// ---------------------------------------------------------------------------
// RoPE and layout transforms
// ---------------------------------------------------------------------------
// in: [B*T, H*Dh] contiguous q/k projection; out: [B, H, T, Dh] rotated.
extern "C" __global__ void k_rope_fwd(float* out, const float* in, const float* cos_tab, const float* sin_tab,
                                      int B, int T, int H, int Dh, int rnd) {
    int row = blockIdx.x;             // row = (b*T+t)*H + h
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    const float* src = in + (long long)row * Dh;
    int half = Dh >> 1;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float v = src[d];
        float other = (d < half) ? src[d + half] : src[d - half];
        if (rnd) { v = bf16_rne(v); other = bf16_rne(other); }
        float rot = (d < half) ? -other : other;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        long long o = (((long long)b * H + h) * T + t) * Dh + d;
        float y = v * c + rot * s;
        out[o] = rnd ? bf16_rne(y) : y;
    }
}
// grad_in: [B, H, T, Dh] rotated-layout gradient; out: [B*T, H*Dh] layout gradient (R^T applied)
extern "C" __global__ void k_rope_bwd_flat(float* out, const float* grad_in, const float* cos_tab, const float* sin_tab,
                                           int B, int T, int H, int Dh, int rnd) {
    int row = blockIdx.x;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    const float* g = grad_in + (((long long)b * H + h) * T + t) * Dh;
    int half = Dh >> 1;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float v = g[d];
        float other = (d < half) ? g[d + half] : g[d - half];
        if (rnd) { v = bf16_rne(v); other = bf16_rne(other); }
        float rot = (d < half) ? -other : other;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        out[(long long)row * Dh + d] = v * c - rot * s;
    }
}
// expand [B, Nkv, T, Dh] -> [B, H, T, Dh], H = Nkv * nrep (h = kv*nrep + r)
extern "C" __global__ void k_kv_expand(float* out, const float* in, int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    long long sbase = (((long long)b * Nkv + g) * T + t) * Dh;
    long long dbase = (((long long)b * H + h) * T + t) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) out[dbase + d] = in[sbase + d];
}
// expand flat projection [B*T, Nkv*Dh] -> [B, H, T, Dh]
extern "C" __global__ void k_expand_flat(float* out, const float* in, int B, int T, int Nkv, int H, int Dh, int nrep) {
    int row = blockIdx.x;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    int g = h / nrep;
    long long sbase = (((long long)b * T + t) * Nkv + g) * Dh;
    long long dbase = (((long long)b * H + h) * T + t) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) out[dbase + d] = in[sbase + d];
}
// sum gradient over the nrep query heads per kv head and apply inverse RoPE.
extern "C" __global__ void k_k_reduce_rope_bwd_flat(float* out, const float* grad_in, const float* cos_tab, const float* sin_tab,
                                                    int B, int T, int Nkv, int H, int Dh, int nrep, int rnd) {
    int row = blockIdx.x;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    int half = Dh >> 1;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        int dp = (d < half) ? d + half : d - half;
        float acc = 0.f, accp = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            const float* p = grad_in + (((long long)b * H + h) * T + t) * Dh;
            float vd = p[d], vp = p[dp];
            if (rnd) { vd = bf16_rne(vd); vp = bf16_rne(vp); }
            acc += vd;
            accp += vp;
        }
        float rot = (d < half) ? -accp : accp;
        float c = cos_tab[t * Dh + d], s = sin_tab[t * Dh + d];
        out[(long long)row * Dh + d] = acc * c - rot * s;
    }
}
// sum gradient over nrep query heads for V.
extern "C" __global__ void k_v_reduce_flat(float* out, const float* grad_in, int B, int T, int Nkv, int H, int Dh, int nrep, int rnd) {
    int row = blockIdx.x;
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            float v = grad_in[(((long long)b * H + h) * T + t) * Dh + d];
            acc += rnd ? bf16_rne(v) : v;
        }
        out[(long long)row * Dh + d] = acc;
    }
}
// [B,H,T,Dh] -> [B*T, H*Dh]
extern "C" __global__ void k_oh_to_flat(float* out, const float* in, int B, int T, int H, int Dh, int rnd) {
    int row = blockIdx.x;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    float* dst = out + (long long)row * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        int h = i / Dh, d = i - h * Dh;
        float v = in[(((long long)b * H + h) * T + t) * Dh + d];
        dst[i] = rnd ? bf16_rne(v) : v;
    }
}
// [B*T, H*Dh] -> [B,H,T,Dh]
extern "C" __global__ void k_flat_to_oh(float* out, const float* in, int B, int T, int H, int Dh) {
    int row = blockIdx.x;
    if (row >= B * T) return;
    int b = row / T, t = row - b * T;
    int W = H * Dh;
    const float* src = in + (long long)row * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        int h = i / Dh, d = i - h * Dh;
        out[(((long long)b * H + h) * T + t) * Dh + d] = src[i];
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (always fp32 in both precisions, matching torch autocast)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_ln_fwd(float* out, float* mean_out, float* rstd_out,
                                    const float* x, const float* gamma, const float* beta,
                                    int rows, int D, float eps, int rnd) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (long long)r * D;
    float* yr = out + (long long)r * D;
    if (D <= 8 * (int)blockDim.x) {
        // Cache the row in registers; read x, gamma and beta only once.
        float xv[8];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = (int)threadIdx.x + k * (int)blockDim.x;
            if (d < D) {
                float val = xr[d];
                xv[k] = val;
                s += val;
            }
        }
        float mean = block_sum(s, sh) / (float)D;
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = (int)threadIdx.x + k * (int)blockDim.x;
            if (d < D) {
                float diff = xv[k] - mean;
                v += diff * diff;
            }
        }
        float rstd = rsqrtf(block_sum(v, sh) / (float)D + eps);
        if (threadIdx.x == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = (int)threadIdx.x + k * (int)blockDim.x;
            if (d < D) {
                float yv = (xv[k] - mean) * rstd * gamma[d] + beta[d];
                yr[d] = rnd ? bf16_rne(yv) : yv;
            }
        }
    } else {
        float s = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) s += xr[d];
        float mean = block_sum(s, sh) / (float)D;
        float v = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float diff = xr[d] - mean;
            v += diff * diff;
        }
        float rstd = rsqrtf(block_sum(v, sh) / (float)D + eps);
        if (threadIdx.x == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float yv = (xr[d] - mean) * rstd * gamma[d] + beta[d];
            yr[d] = rnd ? bf16_rne(yv) : yv;
        }
    }
}
extern "C" __global__ void k_ln_bwd_dx(float* dx, const float* dout, const float* x,
                                       const float* mean, const float* rstd, const float* gamma,
                                       int rows, int D, int accum) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* dr = dout + (long long)r * D;
    const float* xr = x + (long long)r * D;
    float* orow = dx + (long long)r * D;
    float mu = mean[r], rs = rstd[r];
    if (D <= 8 * (int)blockDim.x) {
        float drv[8], xrv[8], gav[8];
        float su = 0.f, sx = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = (int)threadIdx.x + k * (int)blockDim.x;
            if (d < D) {
                drv[k] = dr[d];
                xrv[k] = xr[d];
                gav[k] = gamma[d];
                float u = drv[k] * gav[k];
                float xh = (xrv[k] - mu) * rs;
                su += u;
                sx += u * xh;
            }
        }
        float mu_u = block_sum(su, sh) / (float)D;
        float mu_x = block_sum(sx, sh) / (float)D;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = (int)threadIdx.x + k * (int)blockDim.x;
            if (d < D) {
                float u = drv[k] * gav[k];
                float xh = (xrv[k] - mu) * rs;
                float g = rs * (u - mu_u - xh * mu_x);
                if (accum) orow[d] += g; else orow[d] = g;
            }
        }
    } else {
        float su = 0.f, sx = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float u = dr[d] * gamma[d];
            float xh = (xr[d] - mu) * rs;
            su += u;
            sx += u * xh;
        }
        float mu_u = block_sum(su, sh) / (float)D;
        float mu_x = block_sum(sx, sh) / (float)D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float u = dr[d] * gamma[d];
            float xh = (xr[d] - mu) * rs;
            float g = rs * (u - mu_u - xh * mu_x);
            if (accum) orow[d] += g; else orow[d] = g;
        }
    }
}
// dgamma[d] += sum_r dout[r,d]*xhat[r,d]; dbeta[d] += sum_r dout[r,d]
extern "C" __global__ void k_ln_bwd_params(float* g, int beta_off, const float* dout, const float* x,
                                           const float* mean, const float* rstd, int rows, int D) {
    __shared__ float shg[8][32];
    __shared__ float shb[8][32];
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    int col = blockIdx.x * 32 + tx;
    if (col >= D) return;
    float sg = 0.f, sb = 0.f;
    for (int r = ty; r < rows; r += 8) {
        float d = dout[(long long)r * D + col];
        float xh = (x[(long long)r * D + col] - mean[r]) * rstd[r];
        sg += d * xh;
        sb += d;
    }
    shg[ty][tx] = sg; shb[ty][tx] = sb;
    __syncthreads();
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
extern "C" __global__ void k_softmax_causal(float* s, int BH, int QS, int T, int q0) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    float* r = s + (long long)row * T;
    if (T <= 8 * (int)blockDim.x) {
        // Keep the row in registers: one global read and one expf per element
        // instead of three reads / two expf.
        float vv[8];
        float mx = -1e38f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = (int)threadIdx.x + k * (int)blockDim.x;
            if (j <= allowed) {
                float v = r[j];
                vv[k] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = block_max(mx, sh);
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = (int)threadIdx.x + k * (int)blockDim.x;
            if (j <= allowed) {
                float e = expf(vv[k] - mx);
                vv[k] = e;
                sum += e;
            }
        }
        sum = block_sum(sum, sh);
        float inv = 1.f / sum;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = (int)threadIdx.x + k * (int)blockDim.x;
            if (j <= allowed) r[j] = vv[k] * inv;
        }
        for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) r[j] = 0.f;
    } else {
        float mx = -1e38f;
        for (int j = threadIdx.x; j <= allowed; j += blockDim.x) mx = fmaxf(mx, r[j]);
        mx = block_max(mx, sh);
        float sum = 0.f;
        for (int j = threadIdx.x; j <= allowed; j += blockDim.x) sum += expf(r[j] - mx);
        sum = block_sum(sum, sh);
        float inv = 1.f / sum;
        for (int j = threadIdx.x; j <= allowed; j += blockDim.x) r[j] = expf(r[j] - mx) * inv;
        for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) r[j] = 0.f;
    }
}
extern "C" __global__ void k_softmax_causal_bwd(float* dp, const float* p, int BH, int QS, int T, int q0, float scale) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= BH * QS) return;
    int i = row % QS;
    int allowed = q0 + i;
    if (allowed >= T) allowed = T - 1;
    float* dpr = dp + (long long)row * T;
    const float* pr = p + (long long)row * T;
    if (T <= 8 * (int)blockDim.x) {
        // Keep the row in registers: read dp and p once, write dp once.
        float dv[8], pv[8];
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = (int)threadIdx.x + k * (int)blockDim.x;
            if (j <= allowed) {
                float a = dpr[j], b = pr[j];
                dv[k] = a;
                pv[k] = b;
                dot += a * b;
            }
        }
        dot = block_sum(dot, sh);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = (int)threadIdx.x + k * (int)blockDim.x;
            if (j <= allowed) dpr[j] = pv[k] * (dv[k] - dot) * scale;
        }
        for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) dpr[j] = 0.f;
    } else {
        float dot = 0.f;
        for (int j = threadIdx.x; j <= allowed; j += blockDim.x) dot += dpr[j] * pr[j];
        dot = block_sum(dot, sh);
        for (int j = threadIdx.x; j <= allowed; j += blockDim.x)
            dpr[j] = pr[j] * (dpr[j] - dot) * scale;
        for (int j = allowed + 1 + threadIdx.x; j < T; j += blockDim.x) dpr[j] = 0.f;
    }
}

// ---------------------------------------------------------------------------
// SwiGLU (bf16 flag reproduces autocast's rounded silu/mul)
// ---------------------------------------------------------------------------
// `bf16` bit 0: bf16 autocast rounding of the intermediate and the output;
// bit 1: also round the inputs w1, w2 (fp32 outputs of bf16 GEMMs) on read.
extern "C" __global__ void k_swiglu_fwd(float* out, const float* w1, const float* w2, long long n, int bf16) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    const bool rin = (bf16 & 2) != 0;
    if (aligned16(out) && aligned16(w1) && aligned16(w2)) {
        long long nv = n >> 2;
        float4* o4 = reinterpret_cast<float4*>(out);
        const float4* a4 = reinterpret_cast<const float4*>(w1);
        const float4* b4 = reinterpret_cast<const float4*>(w2);
        for (long long v = i; v < nv; v += stride) {
            float4 a = a4[v], b = b4[v], r;
            if (rin) { a = bf16_rne4(a); b = bf16_rne4(b); }
            float s0 = a.x / (1.f + expf(-a.x));
            float s1 = a.y / (1.f + expf(-a.y));
            float s2 = a.z / (1.f + expf(-a.z));
            float s3 = a.w / (1.f + expf(-a.w));
            if (bf16) {
                s0 = bf16_rne(s0); r.x = bf16_rne(s0 * b.x);
                s1 = bf16_rne(s1); r.y = bf16_rne(s1 * b.y);
                s2 = bf16_rne(s2); r.z = bf16_rne(s2 * b.z);
                s3 = bf16_rne(s3); r.w = bf16_rne(s3 * b.w);
            } else {
                r.x = s0 * b.x; r.y = s1 * b.y; r.z = s2 * b.z; r.w = s3 * b.w;
            }
            o4[v] = r;
        }
        long long tail = n - (nv << 2);
        if (i < tail) {
            long long j = (nv << 2) + i;
            float a = rin ? bf16_rne(w1[j]) : w1[j];
            float b = rin ? bf16_rne(w2[j]) : w2[j];
            float s = a / (1.f + expf(-a));
            if (bf16) { s = bf16_rne(s); out[j] = bf16_rne(s * b); }
            else out[j] = s * b;
        }
    } else {
        for (long long j = i; j < n; j += stride) {
            float a = rin ? bf16_rne(w1[j]) : w1[j];
            float b = rin ? bf16_rne(w2[j]) : w2[j];
            float s = a / (1.f + expf(-a));
            if (bf16) { s = bf16_rne(s); out[j] = bf16_rne(s * b); }
            else out[j] = s * b;
        }
    }
}
// `bf16` bit 0: bf16 autocast rounding; bit 1: round the inputs w1, w2 on
// read; bit 2: round the output gradient `da` on read.
extern "C" __global__ void k_swiglu_bwd(float* w1_io, float* w2_io, const float* da, long long n, int bf16) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    const bool rin = (bf16 & 2) != 0, rda = (bf16 & 4) != 0;
    if (aligned16(w1_io) && aligned16(w2_io) && aligned16(da)) {
        long long nv = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(w1_io);
        float4* y4 = reinterpret_cast<float4*>(w2_io);
        const float4* g4 = reinterpret_cast<const float4*>(da);
        for (long long v = i; v < nv; v += stride) {
            float4 x = x4[v], y = y4[v], g = g4[v], rx, ry;
            if (rin) { x = bf16_rne4(x); y = bf16_rne4(y); }
            if (rda) g = bf16_rne4(g);
            float sig, s, ds;
            sig = 1.f / (1.f + expf(-x.x)); s = x.x * sig; ds = sig * (1.f + x.x * (1.f - sig));
            if (bf16) { float sb = bf16_rne(s); rx.x = bf16_rne(g.x * y.x * ds); ry.x = bf16_rne(g.x * sb); }
            else { rx.x = g.x * y.x * ds; ry.x = g.x * s; }
            sig = 1.f / (1.f + expf(-x.y)); s = x.y * sig; ds = sig * (1.f + x.y * (1.f - sig));
            if (bf16) { float sb = bf16_rne(s); rx.y = bf16_rne(g.y * y.y * ds); ry.y = bf16_rne(g.y * sb); }
            else { rx.y = g.y * y.y * ds; ry.y = g.y * s; }
            sig = 1.f / (1.f + expf(-x.z)); s = x.z * sig; ds = sig * (1.f + x.z * (1.f - sig));
            if (bf16) { float sb = bf16_rne(s); rx.z = bf16_rne(g.z * y.z * ds); ry.z = bf16_rne(g.z * sb); }
            else { rx.z = g.z * y.z * ds; ry.z = g.z * s; }
            sig = 1.f / (1.f + expf(-x.w)); s = x.w * sig; ds = sig * (1.f + x.w * (1.f - sig));
            if (bf16) { float sb = bf16_rne(s); rx.w = bf16_rne(g.w * y.w * ds); ry.w = bf16_rne(g.w * sb); }
            else { rx.w = g.w * y.w * ds; ry.w = g.w * s; }
            x4[v] = rx; y4[v] = ry;
        }
        long long tail = n - (nv << 2);
        if (i < tail) {
            long long j = (nv << 2) + i;
            float x = w1_io[j], y = w2_io[j], g = da[j];
            if (rin) { x = bf16_rne(x); y = bf16_rne(y); }
            if (rda) g = bf16_rne(g);
            float sig = 1.f / (1.f + expf(-x));
            float s = x * sig;
            float ds = sig * (1.f + x * (1.f - sig));
            if (bf16) {
                float s_bf = bf16_rne(s);
                w1_io[j] = bf16_rne(g * y * ds);
                w2_io[j] = bf16_rne(g * s_bf);
            } else {
                w1_io[j] = g * y * ds;
                w2_io[j] = g * s;
            }
        }
    } else {
        for (long long j = i; j < n; j += stride) {
            float x = w1_io[j], y = w2_io[j], g = da[j];
            if (rin) { x = bf16_rne(x); y = bf16_rne(y); }
            if (rda) g = bf16_rne(g);
            float sig = 1.f / (1.f + expf(-x));
            float s = x * sig;
            float ds = sig * (1.f + x * (1.f - sig));
            if (bf16) {
                float s_bf = bf16_rne(s);
                w1_io[j] = bf16_rne(g * y * ds);
                w2_io[j] = bf16_rne(g * s_bf);
            } else {
                w1_io[j] = g * y * ds;
                w2_io[j] = g * s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused head cross-entropy
// ---------------------------------------------------------------------------
extern "C" __global__ void k_ce_grad(float* logits, const int* tgt, int rows, int V, float scale, float* loss, int bf16) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    int t = tgt[r];
    float* lr = logits + (long long)r * V;
    if (t < 0) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) lr[j] = 0.f;
        return;
    }
    // In bf16 autocast mode the logits and their gradient are bf16-rounded;
    // apply the round-to-nearest-even cast on the fly instead of making two
    // extra full passes over this large buffer.
    float tlog = bf16 ? bf16_rne(lr[t]) : lr[t];
    float mx = -1e38f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        sum += expf(v - mx);
    }
    sum = block_sum(sum, sh);
    if (threadIdx.x == 0) atomicAdd(loss, (mx + logf(sum) - tlog) * scale);
    float inv = scale / sum;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        float g = expf(v - mx) * inv;
        if (j == t) g -= scale;
        lr[j] = bf16 ? bf16_rne(g) : g;
    }
}

// ---------------------------------------------------------------------------
// Gradient norm
// ---------------------------------------------------------------------------
extern "C" __global__ void k_sumsq(const float* x, long long n, float* out) {
    __shared__ float sh[32];
    float s = 0.f;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) s += x[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) atomicAdd(out, s);
}

// ---------------------------------------------------------------------------
// Head chunk pack / unpack
// ---------------------------------------------------------------------------
extern "C" __global__ void k_pack_rows(float* out, const float* in, int B, int T, int D, int t0, int len) {
    int row = blockIdx.x;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    const float* src = in + ((long long)b * T + t0 + i) * D;
    float* dst = out + (long long)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}
extern "C" __global__ void k_unpack_rows(float* out, const float* in, int B, int T, int D, int t0, int len) {
    int row = blockIdx.x;
    if (row >= B * len) return;
    int b = row / len, i = row - b * len;
    float* dst = out + ((long long)b * T + t0 + i) * D;
    const float* src = in + (long long)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// ---------------------------------------------------------------------------
// v1.7: RMSNorm (optional FiLM scale), interleaved RoPE, L2 norm, activations
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mul_out(float* out, const float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) out[j] = a[j] * b[j];
}
extern "C" __global__ void k_mul_inplace(float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) a[j] *= b[j];
}
extern "C" __global__ void k_exp_vec(float* out, const float* in, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) out[j] = expf(in[j]);
}
// out = w * (1 + mod) when has_mod else w
extern "C" __global__ void k_rmsnorm_fwd(float* out, float* rstd_out, const float* x,
                                         const float* w, const float* mod, int has_mod,
                                         int rows, int D, float eps, int rnd) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (long long)r * D;
    float* yr = out + (long long)r * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        s += v * v;
    }
    float ms = block_sum(s, sh) / (float)D;
    float rs = rsqrtf(ms + eps);
    if (threadIdx.x == 0) rstd_out[r] = rs;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        float yv;
        if (rnd == 2) {
            float wn = bf16_rne(we);
            // Fused RMSNorm rounds the weight and final value, not x * rs.
            float an = xr[d] * rs;
            yv = bf16_rne(an * wn);
        } else {
            yv = xr[d] * rs * we;
            if (rnd == 1) yv = bf16_rne(yv);
        }
        yr[d] = yv;
    }
}
extern "C" __global__ void k_rmsnorm_bwd_dx(float* dx, const float* dout, const float* x,
                                            const float* rstd, const float* w, const float* mod,
                                            int has_mod, int rows, int D, int accum, int rnd) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* dr = dout + (long long)r * D;
    const float* xr = x + (long long)r * D;
    float* orow = dx + (long long)r * D;
    float rs = rstd[r];
    float dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        dot += dr[d] * we * xr[d];
    }
    float dot_s = block_sum(dot, sh);
    float coef = rs * rs * rs * dot_s / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float we = has_mod ? w[d] * (1.f + mod[d]) : w[d];
        float g = rs * we * dr[d] - coef * xr[d];
        if (rnd) g = bf16_rne(g);
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
// dw[col] += sum_r dy * wfactor; dmod[col] += sum_r dy * w[col]
extern "C" __global__ void k_rmsnorm_bwd_w(float* dw, float* dmod, const float* dout, const float* x,
                                           const float* rstd, const float* w, const float* mod,
                                           int has_mod, int rows, int D) {
    __shared__ float sh[8][32];
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    int col = blockIdx.x * 32 + tx;
    if (col >= D) return;
    float acc = 0.f;
    for (int r = ty; r < rows; r += 8) {
        acc += dout[(long long)r * D + col] * x[(long long)r * D + col] * rstd[r];
    }
    sh[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += sh[k][tx];
        float wf = has_mod ? (1.f + mod[col]) : 1.f;
        dw[col] += s * wf;
        if (has_mod) dmod[col] += s * w[col];
    }
}
// Row-split RMSNorm weight gradient (CUDA/ROCm only, see EXTRA_KERNEL_NAMES):
// k_rmsnorm_bwd_w runs only ceil(D/32) blocks, three for a 96-wide q/k norm.
// Pass 1: grid (ceil(D/32), splits), block 256 = 32 columns x 8 row groups;
// part[s*D + col] = sum over rows [s*rps, (s+1)*rps) of dout*x*rstd.
extern "C" __global__ void k_rmsnorm_bwd_w_part(float* part, const float* dout, const float* x,
                                                const float* rstd, int rows, int D, int rps) {
    __shared__ float sh[8][33];
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    int col = blockIdx.x * 32 + tx;
    int r0 = blockIdx.y * rps;
    int r1 = min(rows, r0 + rps);
    float acc = 0.f;
    if (col < D)
        for (int r = r0 + ty; r < r1; r += 8)
            acc += dout[(long long)r * D + col] * x[(long long)r * D + col] * rstd[r];
    sh[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < D) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += sh[k][tx];
        part[(long long)blockIdx.y * D + col] = s;
    }
}
// Pass 2: sum the splits in order (deterministic) and accumulate like k_rmsnorm_bwd_w.
extern "C" __global__ void k_rmsnorm_bwd_w_fin(float* dw, float* dmod, const float* part,
                                               const float* w, const float* mod, int has_mod,
                                               int splits, int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    float s = 0.f;
    for (int k = 0; k < splits; k++) s += part[(long long)k * D + col];
    float wf = has_mod ? (1.f + mod[col]) : 1.f;
    dw[col] += s * wf;
    if (has_mod) dmod[col] += s * w[col];
}

// Warp-per-row variants for rows of at most 4 * warpSize elements (q/k head
// norms, D = 96), CUDA/ROCm only: blockDim / warpSize rows per block, the row
// kept in registers, warp reductions and no block barriers. Same arguments
// and results (up to summation order) as the one-block-per-row kernels.
#define WR_MAXV 4
extern "C" __global__ void k_rmsnorm_fwd_wr(float* out, float* rstd_out, const float* x,
                                            const float* w, const float* mod, int has_mod,
                                            int rows, int D, float eps, int rnd) {
    // The weights are read by every row: stage them once per block (global
    // loads skip L1 on Pascal, so each row would fetch them from L2).
    __shared__ float sw[4 * 64];
    for (int d = threadIdx.x; d < D; d += blockDim.x) sw[d] = has_mod ? w[d] * (1.f + mod[d]) : w[d];
    __syncthreads();
    int lane = warp_lane();
    // Grid-stride over rows: the host sizes the grid for 32-wide warps, and
    // 64-wide waves simply take two rows each.
    int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const float* xr = x + (long long)r * D;
        float* yr = out + (long long)r * D;
        float v[WR_MAXV];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            v[i] = (d < D) ? xr[d] : 0.f;
            s += v[i] * v[i];
        }
        float ms = warp_sum(s);
        ms = WARP_SHFL(ms, 0) / (float)D;
        float rs = rsqrtf(ms + eps);
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d >= D) break;
            float we = sw[d];
            float yv;
            if (rnd == 2) {
                float wn = bf16_rne(we);
                float an = v[i] * rs;
                yv = bf16_rne(an * wn);
            } else {
                yv = v[i] * rs * we;
                if (rnd == 1) yv = bf16_rne(yv);
            }
            yr[d] = yv;
        }
        if (lane == 0) rstd_out[r] = rs;
    }
}
extern "C" __global__ void k_rmsnorm_bwd_dx_wr(float* dx, const float* dout, const float* x,
                                               const float* rstd, const float* w, const float* mod,
                                               int has_mod, int rows, int D, int accum, int rnd) {
    // The weights are read by every row: stage them once per block (global
    // loads skip L1 on Pascal, so each row would fetch them from L2).
    __shared__ float sw[4 * 64];
    for (int d = threadIdx.x; d < D; d += blockDim.x) sw[d] = has_mod ? w[d] * (1.f + mod[d]) : w[d];
    __syncthreads();
    int lane = warp_lane();
    // Grid-stride over rows: the host sizes the grid for 32-wide warps, and
    // 64-wide waves simply take two rows each.
    int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const float* dr = dout + (long long)r * D;
        const float* xr = x + (long long)r * D;
        float* orow = dx + (long long)r * D;
        float rs = rstd[r];
        float xv[WR_MAXV], dv[WR_MAXV], wv[WR_MAXV];
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            bool ok = d < D;
            xv[i] = ok ? xr[d] : 0.f;
            dv[i] = ok ? dr[d] : 0.f;
            wv[i] = ok ? sw[d] : 0.f;
            dot += dv[i] * wv[i] * xv[i];
        }
        // Load the accumulator before any store (dx may alias dout or x).
        float ov[WR_MAXV];
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            ov[i] = (accum && d < D) ? orow[d] : 0.f;
        }
        float dot_s = warp_sum(dot);
        dot_s = WARP_SHFL(dot_s, 0);
        float coef = rs * rs * rs * dot_s / (float)D;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d >= D) break;
            float g = rs * wv[i] * dv[i] - coef * xv[i];
            if (rnd) g = bf16_rne(g);
            orow[d] = accum ? ov[i] + g : g;
        }
    }
}
extern "C" __global__ void k_l2norm_fwd_wr(float* out, float* norm_out, const float* x,
                                           int rows, int D, float eps) {
    int lane = warp_lane();
    // Grid-stride over rows: the host sizes the grid for 32-wide warps, and
    // 64-wide waves simply take two rows each.
    int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const float* xr = x + (long long)r * D;
        float* yr = out + (long long)r * D;
        float v[WR_MAXV];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            v[i] = (d < D) ? xr[d] : 0.f;
            s += v[i] * v[i];
        }
        float norm = sqrtf(WARP_SHFL(warp_sum(s), 0));
        if (lane == 0) norm_out[r] = norm;
        float inv = 1.f / fmaxf(norm, eps);
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d < D) yr[d] = v[i] * inv;
        }
    }
}
extern "C" __global__ void k_l2norm_bwd_dx_wr(float* dx, const float* dout, const float* x,
                                              const float* norm_in, int rows, int D, int accum,
                                              float eps) {
    int lane = warp_lane();
    // Grid-stride over rows: the host sizes the grid for 32-wide warps, and
    // 64-wide waves simply take two rows each.
    int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const float* dr = dout + (long long)r * D;
        const float* xr = x + (long long)r * D;
        float* orow = dx + (long long)r * D;
        float norm = norm_in[r];
        if (norm <= eps) {
            float inv = 1.f / eps;
            for (int d = lane; d < D; d += warpSize) {
                if (accum) orow[d] += dr[d] * inv; else orow[d] = dr[d] * inv;
            }
            continue;
        }
        float xv[WR_MAXV], dv[WR_MAXV];
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            bool ok = d < D;
            xv[i] = ok ? xr[d] : 0.f;
            dv[i] = ok ? dr[d] : 0.f;
            dot += dv[i] * xv[i];
        }
        float ov[WR_MAXV];
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            ov[i] = (accum && d < D) ? orow[d] : 0.f;
        }
        float ds = WARP_SHFL(warp_sum(dot), 0);
        float inv = 1.f / norm;
        float coef = inv * inv * inv * ds;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d >= D) break;
            float g = inv * dv[i] - coef * xv[i];
            orow[d] = accum ? ov[i] + g : g;
        }
    }
}
// Head-major [B, H, T, Dh] RoPE (interleaved even/odd pairs); cos_tab [T, Dh/2].
extern "C" __global__ void k_rope_interleaved_fwd(float* out, const float* in,
                                                  const float* cos_tab, const float* sin_tab,
                                                  int B, int T, int H, int Dh, int rnd) {
    int row = blockIdx.x;             // row = (b*H+h)*T + t
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    (void)b;
    int half = Dh >> 1;
    long long base = (((long long)b * H + h) * T + t) * Dh;
    const float* src = in + base;
    float* dst = out + base;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        float x1 = src[2 * j], x2 = src[2 * j + 1];
        if (rnd) { x1 = bf16_rne(x1); x2 = bf16_rne(x2); }
        float c = cos_tab[t * half + j], s = sin_tab[t * half + j];
        if (rnd) { c = bf16_rne(c); s = bf16_rne(s); }
        // Eager BF16 RoPE rounds both products before combining the pair.
        float y1 = rnd ? bf16_rne(x1 * c) - bf16_rne(x2 * s) : x1 * c - x2 * s;
        float y2 = rnd ? bf16_rne(x1 * s) + bf16_rne(x2 * c) : x1 * s + x2 * c;
        dst[2 * j] = rnd ? bf16_rne(y1) : y1;
        dst[2 * j + 1] = rnd ? bf16_rne(y2) : y2;
    }
}
// Fused GQA q/k preparation, one warp per head-major row (b, h, t) with
// D <= 4 * warpSize and D even. Reads the projection, flat [B*T, H*D] when
// src_flat or head-major [B, H, T, D], and in one pass:
//   - copies it raw to `pre` (if not null);
//   - applies the q/k RMSNorm like k_rmsnorm_fwd_wr (if has_norm; rstd_out);
//   - applies the interleaved RoPE like k_rope_interleaved_fwd;
//   - writes the result to `out` and, if `out_exp` is not null, to its nrep
//     expanded heads [B, H*nrep, T, D] like k_kv_expand.
// The arithmetic per element is the same as those kernels'.
extern "C" __global__ void k_gqa_qk_prep(float* out, float* out_exp, float* pre, float* rstd_out,
                                         const float* src, int src_flat, const float* w,
                                         int has_norm, float eps, int rmode,
                                         const float* cos_tab, const float* sin_tab, int rope_rnd,
                                         int B, int T, int H, int D, int nrep) {
    __shared__ float sw[4 * 64];
    if (has_norm)
        for (int d = threadIdx.x; d < D; d += blockDim.x) sw[d] = w[d];
    __syncthreads();
    const int lane = warp_lane();
    const int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    const int rows = B * H * T, half = D >> 1, hx = H * nrep;
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const int t = r % T, bh = r / T;
        const int h = bh % H, b = bh / H;
        const float* xr = src_flat ? src + ((long long)(b * T + t) * H + h) * D : src + (long long)r * D;
        float v[WR_MAXV];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            v[i] = (d < D) ? xr[d] : 0.f;
            s += v[i] * v[i];
        }
        if (pre) {
#pragma unroll
            for (int i = 0; i < WR_MAXV; i++) {
                int d = lane + i * warpSize;
                if (d < D) pre[(long long)r * D + d] = v[i];
            }
        }
        if (has_norm) {
            float ms = warp_sum(s);
            ms = WARP_SHFL(ms, 0) / (float)D;
            float rs = rsqrtf(ms + eps);
#pragma unroll
            for (int i = 0; i < WR_MAXV; i++) {
                int d = lane + i * warpSize;
                if (d >= D) break;
                float we = sw[d];
                float yv;
                if (rmode == 2) {
                    float wn = bf16_rne(we);
                    float an = v[i] * rs;
                    yv = bf16_rne(an * wn);
                } else {
                    yv = v[i] * rs * we;
                    if (rmode == 1) yv = bf16_rne(yv);
                }
                v[i] = yv;
            }
            if (lane == 0) rstd_out[r] = rs;
        }
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            // Lanes 2j and 2j+1 hold the pair (all lanes take part in the shuffle).
            const float p = WARP_SHFL(v[i], lane ^ 1);
            const int d = lane + i * warpSize;
            if (d >= D) break;
            const bool even = (d & 1) == 0;
            float x1 = even ? v[i] : p, x2 = even ? p : v[i];
            const int j = d >> 1;
            if (rope_rnd) { x1 = bf16_rne(x1); x2 = bf16_rne(x2); }
            float c = cos_tab[t * half + j], sn = sin_tab[t * half + j];
            if (rope_rnd) { c = bf16_rne(c); sn = bf16_rne(sn); }
            float y;
            if (even) {
                float y1 = rope_rnd ? bf16_rne(x1 * c) - bf16_rne(x2 * sn) : x1 * c - x2 * sn;
                y = rope_rnd ? bf16_rne(y1) : y1;
            } else {
                float y2 = rope_rnd ? bf16_rne(x1 * sn) + bf16_rne(x2 * c) : x1 * sn + x2 * c;
                y = rope_rnd ? bf16_rne(y2) : y2;
            }
            out[(long long)r * D + d] = y;
            if (out_exp)
                for (int e = 0; e < nrep; e++)
                    out_exp[(((long long)b * hx + h * nrep + e) * T + t) * D + d] = y;
        }
    }
}
// Fused GQA v preparation over head-major elements of [B, Nkv, T, D]: reads
// the projection (flat [B*T, Nkv*D] when src_flat, else head-major), writes it
// raw to `raw`, `pre` and `v0_out` (each if not null), mixes in the value
// residual like k_vres_mix_fwd (if has_vres) and writes the mixed value to
// `mix` and its nrep expanded heads to `v_exp` like k_kv_expand.
extern "C" __global__ void k_gqa_v_prep(float* raw, float* mix, float* v_exp, float* pre,
                                        float* v0_out, const float* src, int src_flat,
                                        const float* v0, float lam, int has_vres, int rnd,
                                        int B, int T, int Nkv, int D, int nrep) {
    const long long n = (long long)B * Nkv * T * D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int hx = Nkv * nrep;
    float l = rnd ? bf16_rne(lam) : lam;
    float om = rnd ? bf16_rne(1.f - l) : (1.f - l);
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += stride) {
        const int d = (int)(j % D);
        const long long row = j / D;
        const int t = (int)(row % T);
        const long long bg = row / T;
        const int g = (int)(bg % Nkv), b = (int)(bg / Nkv);
        const float x = src_flat ? src[((long long)(b * T + t) * Nkv + g) * D + d] : src[j];
        raw[j] = x;
        if (pre) pre[j] = x;
        if (v0_out) v0_out[j] = x;
        float m = x;
        if (has_vres && rnd) {
            float t1 = bf16_rne(om * bf16_rne(x));
            float t2 = bf16_rne(l * bf16_rne(v0[j]));
            m = bf16_rne(t1 + t2);
        } else if (has_vres) {
            // The fused multiply-add NVRTC makes of k_vres_mix_fwd's fp32 path.
            m = fmaf(l, v0[j], om * x);
        }
        mix[j] = m;
        for (int e = 0; e < nrep; e++)
            v_exp[(((long long)b * hx + g * nrep + e) * T + t) * D + d] = m;
    }
}
// Fused DeltaNet input and output passes (CUDA/ROCm), head-major rows
// (b, h, t) of D <= 4 * warpSize, one warp per row. Same arithmetic as the
// kernels they replace.
// q or k: flat [B*T, H*D] -> head-major `raw`, L2-normalized `out` and the
// norm (k_flat_to_oh, then k_l2norm_fwd_wr).
extern "C" __global__ void k_dn_l2_prep(float* raw, float* out, float* norm_out, const float* src,
                                        int B, int T, int H, int D, float eps) {
    const int lane = warp_lane();
    const int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    const int rows = B * H * T;
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const int t = r % T, bh = r / T;
        const int h = bh % H, b = bh / H;
        const float* xr = src + ((long long)(b * T + t) * H + h) * D;
        float v[WR_MAXV];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            v[i] = (d < D) ? xr[d] : 0.f;
            s += v[i] * v[i];
        }
        float norm = sqrtf(WARP_SHFL(warp_sum(s), 0));
        if (lane == 0) norm_out[r] = norm;
        float inv = 1.f / fmaxf(norm, eps);
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d < D) {
                raw[(long long)r * D + d] = v[i];
                out[(long long)r * D + d] = v[i] * inv;
            }
        }
    }
}
// g: flat [B*T, H*D] -> head-major `g_raw` and silu(g) (k_flat_to_oh, then
// k_silu_fwd). Elementwise over the head-major output.
extern "C" __global__ void k_dn_g_prep(float* g_raw, float* gout, const float* src, int B, int T,
                                       int H, int D, int rnd) {
    const long long n = (long long)B * H * T * D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += stride) {
        const int d = (int)(j % D);
        const long long row = j / D;
        const int t = (int)(row % T);
        const long long bh = row / T;
        const int h = (int)(bh % H), b = (int)(bh / H);
        float v = src[((long long)(b * T + t) * H + h) * D + d];
        g_raw[j] = v;
        float y = v / (1.f + expf(-v));
        gout[j] = rnd ? bf16_rne(y) : y;
    }
}
// Output: onv = RMSNorm(o_raw) with weight w (k_rmsnorm_fwd_wr, rmode 0;
// rstd into rstd_out), then out_flat = onv * gout in the flat layout,
// rounded when rnd (k_mul_out, then k_oh_to_flat).
extern "C" __global__ void k_dn_out(float* out_flat, float* onv, float* rstd_out, const float* o_raw,
                                    const float* gout, const float* w, int B, int T, int H, int D,
                                    float eps, int rnd) {
    __shared__ float sw[4 * 64];
    for (int d = threadIdx.x; d < D; d += blockDim.x) sw[d] = w[d];
    __syncthreads();
    const int lane = warp_lane();
    const int rpb = (int)(blockDim.x / (unsigned int)warpSize);
    const int rows = B * H * T;
    for (int r = blockIdx.x * rpb + warp_id(); r < rows; r += gridDim.x * rpb) {
        const int t = r % T, bh = r / T;
        const int h = bh % H, b = bh / H;
        const float* xr = o_raw + (long long)r * D;
        float v[WR_MAXV];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            v[i] = (d < D) ? xr[d] : 0.f;
            s += v[i] * v[i];
        }
        float ms = warp_sum(s);
        ms = WARP_SHFL(ms, 0) / (float)D;
        float rs = rsqrtf(ms + eps);
        float* of = out_flat + ((long long)(b * T + t) * H + h) * D;
#pragma unroll
        for (int i = 0; i < WR_MAXV; i++) {
            int d = lane + i * warpSize;
            if (d >= D) break;
            float y = v[i] * rs * sw[d];
            onv[(long long)r * D + d] = y;
            float val = y * gout[(long long)r * D + d];
            of[d] = rnd ? bf16_rne(val) : val;
        }
        if (lane == 0) rstd_out[r] = rs;
    }
}
// Head-major inverse RoPE: out [B,H,T,Dh] from grad_in [B,H,T,Dh].
extern "C" __global__ void k_rope_interleaved_bwd_flat(float* out, const float* grad_in,
                                                       const float* cos_tab, const float* sin_tab,
                                                       int B, int T, int H, int Dh, int rnd) {
    int row = blockIdx.x;
    int bt = row / H, h = row - bt * H;
    int b = bt / T, t = bt - b * T;
    (void)b;
    int half = Dh >> 1;
    long long base = (((long long)b * H + h) * T + t) * Dh;
    const float* g = grad_in + base;
    float* dst = out + base;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        float g1 = g[2 * j], g2 = g[2 * j + 1];
        if (rnd) { g1 = bf16_rne(g1); g2 = bf16_rne(g2); }
        float c = cos_tab[t * half + j], s = sin_tab[t * half + j];
        if (rnd) { c = bf16_rne(c); s = bf16_rne(s); }
        dst[2 * j] = rnd ? bf16_rne(bf16_rne(g1 * c) + bf16_rne(g2 * s)) : g1 * c + g2 * s;
        dst[2 * j + 1] = rnd ? bf16_rne(bf16_rne(g2 * c) - bf16_rne(g1 * s)) : -g1 * s + g2 * c;
    }
}
// Sum query-head grads [B,H,T,Dh] -> [B,Nkv,T,Dh] (head-major); optionally round each grad.
extern "C" __global__ void k_reduce_heads_hm(float* out, const float* grad_in,
                                             int B, int T, int Nkv, int H, int Dh, int nrep, int rnd) {
    int row = blockIdx.x;             // (b*Nkv+g)*T + t
    int bt = row / Nkv, g = row - bt * Nkv;
    int b = bt / T, t = bt - b * T;
    (void)b; (void)t;
    long long obase = (((long long)b * Nkv + g) * T + t) * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < nrep; r++) {
            int h = g * nrep + r;
            float v = grad_in[(((long long)b * H + h) * T + t) * Dh + d];
            if (rnd) v = bf16_rne(v);
            acc += v;
        }
        out[obase + d] = acc;
    }
}
// Generate v17 interleaved rope tables [T, Dh/2] (fp32 cos/sin).
extern "C" __global__ void k_make_rope_tables(float* cos_tab, float* sin_tab, int T, int Dh, float base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = Dh >> 1;
    int total = T * half;
    if (idx >= total) return;
    int t = idx / half, j = idx - t * half;
    float inv = 1.f / powf(base, (float)(2 * j) / (float)Dh);
    float e = (float)t * inv;
    cos_tab[idx] = cosf(e);
    sin_tab[idx] = sinf(e);
}
// Tiled heads transpositions; working on [B,H,T,Dh] <-> [B*T,H*Dh] already exists
// (k_flat_to_oh / k_oh_to_flat). Additional DeltaNet helpers follow.
// L2 normalize each row, storing the true L2 norm (not clamped) for backward.
extern "C" __global__ void k_l2norm_fwd(float* out, float* norm_out, const float* x,
                                        int rows, int D, float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (long long)r * D;
    float* yr = out + (long long)r * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += xr[d] * xr[d];
    float norm = sqrtf(block_sum(s, sh));
    if (threadIdx.x == 0) norm_out[r] = norm;
    float denom = fmaxf(norm, eps);
    float inv = 1.f / denom;
    for (int d = threadIdx.x; d < D; d += blockDim.x) yr[d] = xr[d] * inv;
}
extern "C" __global__ void k_l2norm_bwd_dx(float* dx, const float* dout, const float* x,
                                           const float* norm_in, int rows, int D, int accum,
                                           float eps) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* dr = dout + (long long)r * D;
    const float* xr = x + (long long)r * D;
    float* orow = dx + (long long)r * D;
    float norm = norm_in[r];
    if (norm <= eps) {
        float inv = 1.f / eps;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            if (accum) orow[d] += dr[d] * inv; else orow[d] = dr[d] * inv;
        }
        return;
    }
    float dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dot += dr[d] * xr[d];
    float ds = block_sum(dot, sh);
    float inv = 1.f / norm;
    float coef = inv * inv * inv * ds;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = inv * dr[d] - coef * xr[d];
        if (accum) orow[d] += g; else orow[d] = g;
    }
}
// Invert a unit lower-triangular matrix (n <= 64). One block per matrix, one
// thread per column (independent forward substitution).
extern "C" __global__ void k_unit_lower_inv(float* out, const float* a, int nbatch, int n) {
    // Column-parallel forward substitution: thread j computes column j of the
    // inverse. The input is staged in shared memory (coalesced). For n == 64
    // the column lives in registers and every thread runs the same fully
    // unrolled k = 0..i-1 loop; the extra terms multiply exact zeros, so the
    // result is bit-identical to summing k = j..i-1, and warps no longer
    // diverge on their trip counts.
    __shared__ float sa[64 * 65];
    int b = blockIdx.x;
    if (b >= nbatch) return;
    const float* ab = a + (long long)b * n * n;
    float* ob = out + (long long)b * n * n;
    for (int i = 0; i < n; i++)
        for (int k = threadIdx.x; k < n; k += blockDim.x) sa[i * 65 + k] = ab[i * n + k];
    __syncthreads();
    int j = threadIdx.x;
    if (j >= n) return;
    if (n == 64) {
        float x[64];
#pragma unroll
        for (int i = 0; i < 64; i++) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < i; k++) s -= sa[i * 65 + k] * x[k];
            x[i] = (i < j) ? 0.f : ((i == j) ? 1.f : s);
        }
#pragma unroll
        for (int i = 0; i < 64; i++) ob[i * 64 + j] = x[i];
        return;
    }
    // Generic n < 64: the column is kept in the output (private to this thread).
    for (int i = 0; i < n; i++) {
        float v;
        if (i < j) {
            v = 0.f;
        } else if (i == j) {
            v = 1.f;
        } else {
            float s = 0.f;
            for (int k = j; k < i; k++) s -= sa[i * 65 + k] * ob[k * n + j];
            v = s;
        }
        ob[i * n + j] = v;
    }
}
extern "C" __global__ void k_silu_fwd(float* out, const float* x, long long n, int rnd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) {
        float v = x[j];
        float y = v / (1.f + expf(-v));
        out[j] = rnd ? bf16_rne(y) : y;
    }
}
extern "C" __global__ void k_silu_bwd(float* dx, const float* x, const float* dy, long long n, int rnd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) {
        float v = x[j];
        float sig = 1.f / (1.f + expf(-v));
        float g = dy[j] * sig * (1.f + v * (1.f - sig));
        dx[j] = rnd ? bf16_rne(g) : g;
    }
}
extern "C" __global__ void k_sigmoid_fwd(float* out, const float* x, long long n, int rnd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) {
        float y = 1.f / (1.f + expf(-x[j]));
        out[j] = rnd ? bf16_rne(y) : y;
    }
}

// ---------------------------------------------------------------------------
// v1.7 extra elementwise / reduction helpers
// ---------------------------------------------------------------------------
// out = sa * a + sb * b
extern "C" __global__ void k_lincomb(float* out, const float* a, const float* b,
                                     float sa, float sb, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) out[j] = sa * a[j] + sb * b[j];
}
// out = (1-lam)*raw + lam*v0 (v0 optional when has_v0=0), lam rounded when rnd
extern "C" __global__ void k_vres_mix_fwd(float* out, const float* raw, const float* v0,
                                          float lam, int has_v0, int rnd, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    float l = rnd ? bf16_rne(lam) : lam;
    float om = rnd ? bf16_rne(1.f - l) : (1.f - l);
    for (long long j = i; j < n; j += stride) {
        float a = raw[j];
        if (rnd) a = bf16_rne(a);
        float t1 = om * a;
        if (rnd) t1 = bf16_rne(t1);
        if (has_v0) {
            float b = rnd ? bf16_rne(v0[j]) : v0[j];
            float t2 = l * b;
            if (rnd) t2 = bf16_rne(t2);
            float s = t1 + t2;
            out[j] = rnd ? bf16_rne(s) : s;
        } else {
            out[j] = t1;
        }
    }
}
// grad raw/v0 and d_alpha_accum (scalar buffer) for the mix above.
extern "C" __global__ void k_vres_mix_bwd(float* draw, float* dv0, float* dalpha_accum,
                                          const float* dout, const float* raw, const float* v0,
                                          float lam, int has_v0, int rnd, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    float l = rnd ? bf16_rne(lam) : lam;
    float om = rnd ? bf16_rne(1.f - l) : (1.f - l);
    float sigder = l * (1.f - l);
    float local_dl = 0.f;
    for (long long j = i; j < n; j += stride) {
        float g = rnd ? bf16_rne(dout[j]) : dout[j];
        float a = raw[j];
        if (rnd) a = bf16_rne(a);
        float d0 = has_v0 ? (rnd ? bf16_rne(v0[j]) : v0[j]) : 0.f;
        float gr = om * g;
        if (rnd) gr = bf16_rne(gr);
        draw[j] += gr;
        if (has_v0) {
            float gv = l * g;
            if (rnd) gv = bf16_rne(gv);
            dv0[j] += gv;
            local_dl += dout[j] * (d0 - a);
        }
    }
    // reduce local_dl within the block via shared memory
    __shared__ float sh[32];
    float v = local_dl;
    for (int o = warpSize / 2; o > 0; o >>= 1) v += WARP_SHFL_DOWN(v, o);
    int lane = (int)(threadIdx.x % (unsigned int)warpSize);
    int wid = (int)(threadIdx.x / (unsigned int)warpSize);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int nw = (int)(blockDim.x / (unsigned int)warpSize);
        v = (lane < nw) ? sh[lane] : 0.f;
        for (int o = warpSize / 2; o > 0; o >>= 1) v += WARP_SHFL_DOWN(v, o);
        if (lane == 0 && has_v0) atomicAdd(dalpha_accum, v * sigder);
    }
}
extern "C" __global__ void k_bias_add_round(float* y, const float* bias, int rows, int n, int rnd) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* yr = y + (long long)r * n;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = yr[d] + bias[d];
        yr[d] = rnd ? bf16_rne(v) : v;
    }
}
// db[col] += sum_r dy[r,col]
extern "C" __global__ void k_sum_rows(float* db, const float* dy, int rows, int n) {
    __shared__ float sh[8][32];
    int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    int col = blockIdx.x * 32 + tx;
    if (col >= n) return;
    float acc = 0.f;
    for (int r = ty; r < rows; r += 8) acc += dy[(long long)r * n + col];
    sh[ty][tx] = acc;
    __syncthreads();
    if (ty == 0) {
        float s = 0.f;
        for (int k = 0; k < 8; k++) s += sh[k][tx];
        db[col] += s;
    }
}
extern "C" __global__ void k_tanh1(float* out, const float* x) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = tanhf(x[0]);
}
extern "C" __global__ void k_scale_vec(float* x, const float* s, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    float sv = s[0];
    for (long long j = i; j < n; j += stride) x[j] *= sv;
}
extern "C" __global__ void k_dot(const float* a, const float* b, long long n, float* out) {
    __shared__ float sh[32];
    float s = 0.f;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) s += a[i] * b[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) atomicAdd(out, s);
}
extern "C" __global__ void k_gate_bwd(float* gate_grad, const float* dot, const float* tanh_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float t = tanh_val[0];
        gate_grad[0] += dot[0] * (1.f - t * t);
    }
}
extern "C" __global__ void k_emb_gather(float* out, const float* wte, const int* idx, int ntok, int D) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    float* dst = out + (long long)t * D;
    const float* wr = wte + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = wr[d];
}
extern "C" __global__ void k_scale_flat_scalar(float* x, float s, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long j = i; j < n; j += stride) x[j] *= s;
}
// sparse engram gradient scatter: add 0.5 * dout[t] into gw row idx[t]
extern "C" __global__ void k_engram_grad_scatter(float* gw, const float* dout, const int* idx,
                                                 int ntok, int D, float scale) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    long long row = (long long)idx[t] * D;
    const float* src = dout + (long long)t * D;
    float* dst = gw + row;
    for (int d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(dst + d, src[d] * scale);
}

// ---------------------------------------------------------------------------
// v1.7 DeltaNet chunk helpers
// ---------------------------------------------------------------------------
// Pack [B,NH,T,HD] -> [NCHUNK,B,NH,CS,HD] zero padded. One block per (c,b,h,pos)? use threads over hd.
extern "C" __global__ void k_dn_pack_hd(float* dst, const float* src,
                                        int B, int NH, int T, int HD, int CS, int NCHUNK) {
    int gid = blockIdx.x;
    int total = NCHUNK * B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int q2 = q / NH;
    int b = q2 % B;
    int c = q2 / B;
    int t = c * CS + pos;
    long long dbase = ((long long)gid) * HD;
    float* d = dst + dbase;
    if (t < T) {
        long long sbase = (((long long)b * NH + h) * T + t) * HD;
        const float* s = src + sbase;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = s[i];
    } else {
        for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = 0.f;
    }
}
// Pack scalar [B,NH,T] -> [NCHUNK,B,NH,CS] zero padded.
extern "C" __global__ void k_dn_pack_s(float* dst, const float* src,
                                       int B, int NH, int T, int CS, int NCHUNK) {
    int gid = blockIdx.x;
    int total = NCHUNK * B * NH * CS;
    if (gid >= total || threadIdx.x != 0) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int q2 = q / NH;
    int b = q2 % B;
    int c = q2 / B;
    int t = c * CS + pos;
    if (t < T) dst[gid] = src[((long long)b * NH + h) * T + t];
    else dst[gid] = 0.f;
}
// Unpack chunk c [B,NH,CS,HD] -> [B,NH,T,HD] (only t<T).
extern "C" __global__ void k_dn_unpack_hd(float* dst, const float* src_chunk,
                                          int c, int B, int NH, int T, int HD, int CS) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    long long sbase = ((long long)c * B * NH + (long long)b * NH + h) * CS * HD + (long long)pos * HD;
    long long dbase = (((long long)b * NH + h) * T + t) * HD;
    const float* s = src_chunk + sbase;
    float* d = dst + dbase;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = s[i];
}
// g_cum = cumsum(la) along cs; row layout [M, CS].
extern "C" __global__ void k_dn_cumsum(float* g_cum, const float* la, int M, int CS) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    float s = 0.f;
    for (int i = 0; i < CS; i++) {
        s += la[(long long)m * CS + i];
        g_cum[(long long)m * CS + i] = s;
    }
}
// decay matrices: strict = exp(clamp(g_cum[i]-g_cum[j])) for i>j; causal for i>=j;
// flag[i,j] = 1 when clamp is active (-20 < raw diff < 20), else 0.
extern "C" __global__ void k_dn_decay(float* decay_strict, float* decay_causal, float* flag,
                                      const float* g_cum, int M, int CS) {
    long long total = (long long)M * CS * CS;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int j = (int)(i % CS);
        long long q = i / CS;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        float raw = g_cum[(long long)m * CS + r] - g_cum[(long long)m * CS + j];
        float cl = fminf(fmaxf(raw, -20.f), 20.f);
        float e = expf(cl);
        decay_strict[i] = (r > j) ? e : 0.f;
        decay_causal[i] = (r >= j) ? e : 0.f;
        flag[i] = (raw > -20.f && raw < 20.f) ? 1.f : 0.f;
    }
}
// Build A = I + beta_i * decay_strict * kk.
extern "C" __global__ void k_dn_build_a(float* a, const float* kk, const float* decay_strict,
                                        const float* beta, int M, int CS) {
    long long total = (long long)M * CS * CS;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int j = (int)(i % CS);
        long long q = i / CS;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        float v = beta[(long long)m * CS + r] * decay_strict[i] * kk[i];
        a[i] = (r == j) ? 1.f : v;
    }
}
// rhs_w[i,:] = (beta_i * exp(g_cum_i)) * k[i,:]; rhs_u[i,:] = beta_i * v[i,:]
extern "C" __global__ void k_dn_rhs(float* rhs_w, float* rhs_u, const float* k_c, const float* v_c,
                                    const float* g_cum, const float* beta, int M, int CS, int HD) {
    long long total = (long long)M * CS * HD;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int d = (int)(i % HD);
        long long q = i / HD;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        float b = beta[(long long)m * CS + r];
        rhs_w[i] = b * expf(g_cum[(long long)m * CS + r]) * k_c[i];
        rhs_u[i] = b * v_c[i];
        (void)d;
    }
}
// out[i,:] = src[i,:] * exp(g_cum[i]); also qk_causal *= decay_causal.
extern "C" __global__ void k_dn_mul_decay_mat(float* mat, const float* decay, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) mat[i] *= decay[i];
}
extern "C" __global__ void k_dn_scale_rows(float* out, const float* src, const float* g_cum,
                                           int M, int CS, int HD) {
    long long total = (long long)M * CS * HD;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        long long q = i / HD;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        out[i] = src[i] * expf(g_cum[(long long)m * CS + r]);
    }
}
// k_decay_end[i,:] = k[i,:] * exp(clamp(g_end-g_cum[i], -20,20)).
extern "C" __global__ void k_dn_kdecay(float* k_decay, const float* k_c, const float* g_cum,
                                       float* chunk_decay, int M, int CS, int HD) {
    long long total = (long long)M * CS * HD;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    (void)chunk_decay;
    for (; i < total; i += stride) {
        long long q = i / HD;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        float g_end = g_cum[(long long)m * CS + CS - 1];
        float diff = g_end - g_cum[(long long)m * CS + r];
        float cl = fminf(fmaxf(diff, -20.f), 20.f);
        k_decay[i] = k_c[i] * expf(cl);
    }
}
extern "C" __global__ void k_dn_chunk_decay(float* chunk_decay, const float* g_cum, int M, int CS) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    chunk_decay[m] = expf(g_cum[(long long)m * CS + CS - 1]);
}
// out = U - W @ state (done via gemm into raw then kernel); this kernel does u_adj = U - prod.
extern "C" __global__ void k_dn_sub(float* out, const float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = a[i] - b[i];
}
// state = state * decay + kd^T @ u_adj is done with gemm into temp then lincomb; no kernel.
// q_norm/beta/la forward helpers.
extern "C" __global__ void k_logsigmoid_clamp8(float* out, const float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = x[i];
        // stable logsigmoid: min(v,0) - log1p(exp(-|v|))
        float m = fminf(v, 0.f);
        float l = m - log1pf(expf(-fabsf(v)));
        out[i] = fmaxf(l, -8.f);
    }
}
// backprop logsigmoid_clamp8: dx = dout * (1 - sigmoid(x)) where raw > threshold else 0.
extern "C" __global__ void k_logsigmoid_clamp8_bwd(float* dx, const float* x, const float* dout, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = x[i];
        float m = fminf(v, 0.f);
        float l = m - log1pf(expf(-fabsf(v)));
        if (l < -8.f) { dx[i] = 0.f; continue; }
        float sig = 1.f / (1.f + expf(-v));
        dx[i] = dout[i] * (1.f - sig);
    }
}
// Copy/transpose [B,T,NH] -> [B,NH,T] for alpha/beta scalars.
extern "C" __global__ void k_bt_to_bht(float* dst, const float* src, int B, int T, int NH) {
    long long total = (long long)B * T * NH;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int h = (int)(i % NH);
        long long q = i / NH;
        int t = (int)(q % T);
        int b = (int)(q / T);
        dst[((long long)b * NH + h) * T + t] = src[i];
    }
}
// Accumulate [B,NH,T] grad into [B,T,NH] layout.
extern "C" __global__ void k_bht_to_bt(float* dst, const float* src, int B, int T, int NH, int accum, int rnd) {
    long long total = (long long)B * T * NH;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int h = (int)(i % NH);
        long long q = i / NH;
        int t = (int)(q % T);
        int b = (int)(q / T);
        float v = src[((long long)b * NH + h) * T + t];
        if (rnd) v = bf16_rne(v);
        if (accum) dst[i] += v; else dst[i] = v;
    }
}
// Scatter per-token grads from chunk [NCHUNK,B,NH,CS,HD] into [B,NH,T,HD] adding.
extern "C" __global__ void k_dn_scatter_add_hd(float* dst, const float* src_chunk,
                                               int c, int B, int NH, int T, int HD, int CS) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    long long sbase = ((long long)c * B * NH + (long long)b * NH + h) * CS * HD + (long long)pos * HD;
    long long dbase = (((long long)b * NH + h) * T + t) * HD;
    const float* s = src_chunk + sbase;
    float* d = dst + dbase;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] += s[i];
}

// Pack one chunk c of [B,NH,T,HD] into [B*NH*CS, HD] (zero padded).
extern "C" __global__ void k_dn_pack_chunk_hd(float* dst, const float* src, int c,
                                              int B, int NH, int T, int HD, int CS) {
    int gid = blockIdx.x;             // (b*NH+h)*CS + pos
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    float* d = dst + (long long)gid * HD;
    if (t < T) {
        const float* s = src + (((long long)b * NH + h) * T + t) * HD;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = s[i];
    } else {
        for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = 0.f;
    }
}
extern "C" __global__ void k_dn_pack_chunk_s(float* dst, const float* src, int c,
                                             int B, int NH, int T, int CS) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total || threadIdx.x != 0) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    dst[gid] = (t < T) ? src[((long long)b * NH + h) * T + t] : 0.f;
}
// Scatter-add a chunk [B*NH*CS, HD] into [B,NH,T,HD].
extern "C" __global__ void k_dn_scatter_chunk_hd_add(float* dst, const float* src, int c,
                                                     int B, int NH, int T, int HD, int CS) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    const float* s = src + (long long)gid * HD;
    float* d = dst + (((long long)b * NH + h) * T + t) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] += s[i];
}
// Scatter a chunk scalar [B*NH*CS] into [B,NH,T] (accumulate).
extern "C" __global__ void k_dn_scatter_chunk_s_add(float* dst, const float* src, int c,
                                                    int B, int NH, int T, int CS, int accum) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total || threadIdx.x != 0) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    long long di = ((long long)b * NH + h) * T + t;
    if (accum) dst[di] += src[gid]; else dst[di] = src[gid];
}
// Reverse cumsum of [M, CS] along CS: out[m,i] = sum_{j>=i} in[m,j].
extern "C" __global__ void k_dn_revcumsum(float* out, const float* in, int M, int CS) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    float s = 0.f;
    for (int i = CS - 1; i >= 0; i--) {
        s += in[(long long)m * CS + i];
        out[(long long)m * CS + i] = s;
    }
}
// Copy a [M, N] slice from src offset rows -> dst (for Ainv^T etc).
extern "C" __global__ void k_sigmoid_bwd(float* dx, const float* x, const float* dy, long long n, int rnd) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = x[i];
        float y = 1.f / (1.f + expf(-v));
        float g = dy[i] * y * (1.f - y);
        dx[i] = rnd ? bf16_rne(g) : g;
    }
}

extern "C" __global__ void k_add_row_broadcast(float* x, const float* row, int rows, int D) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = x + (long long)r * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xr[d] += row[d];
}
// Copy rows t=0..T-2 of [B,T,D] into [B*(T-1), D].
extern "C" __global__ void k_pack_mtp_rows(float* dst, const float* src, int B, int T, int D) {
    int row = blockIdx.x;
    int Tm = T - 1;
    if (row >= B * Tm) return;
    int b = row / Tm, t = row - b * Tm;
    const float* s = src + ((long long)b * T + t) * D;
    float* d = dst + (long long)row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}
// Add grad rows [B*(T-1),D] into [B,T,D] at t=0..T-2.
extern "C" __global__ void k_unpack_mtp_add(float* dst, const float* src, int B, int T, int D) {
    int row = blockIdx.x;
    int Tm = T - 1;
    if (row >= B * Tm) return;
    int b = row / Tm, t = row - b * Tm;
    float* d = dst + ((long long)b * T + t) * D;
    const float* s = src + (long long)row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] += s[i];
}
extern "C" __global__ void k_ce_z_grad(float* logits, const int* tgt, int rows, int V, float scale,
                                       float z_weight, float* loss, float* ce, int bf16) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= rows) return;
    int t = tgt[r];
    float* lr = logits + (long long)r * V;
    if (t < 0) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) lr[j] = 0.f;
        return;
    }
    float tlog = bf16 ? bf16_rne(lr[t]) : lr[t];
    float mx = -1e38f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        sum += expf(v - mx);
    }
    sum = block_sum(sum, sh);
    float logz = mx + logf(sum);
    float loss_v = (logz - tlog) + z_weight * logz * logz;
    if (threadIdx.x == 0) {
        atomicAdd(loss, loss_v * scale);
        atomicAdd(ce, (logz - tlog) * scale);
    }
    float pm = 1.f + 2.f * z_weight * logz;
    float inv = scale / sum;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float v = bf16 ? bf16_rne(lr[j]) : lr[j];
        float g = expf(v - mx) * inv * pm;
        if (j == t) g -= scale;
        lr[j] = bf16 ? bf16_rne(g) : g;
    }
}

// Strided state update for the batched DeltaNet path: for b < batch, j < hd2,
// out[b*bstride + j] = gs_o[b*bstride + j] + prev[b*bstride + j] * cdecay[b*cstride].
extern "C" __global__ void k_dn_state_update_strided(float* out, const float* gs_o, const float* prev,
                                                     const float* cdecay, int batch, int hd2,
                                                     long long bstride, int cstride) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)batch * hd2;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int b = (int)(i / hd2);
        long long p = (long long)b * bstride + (i - (long long)b * hd2);
        out[p] = gs_o[p] + prev[p] * cdecay[(long long)b * cstride];
    }
}
// ---------------------------------------------------------------------------
// DeltaNet chunk recurrence, fused (batched path, CS = 64, HD = 96).
//
// The state S of a head is HD x HD (key dim x value dim). Its value columns
// evolve independently, so block (g, h) owns columns g*DNR_CW .. +DNR_CW of
// head h and walks all chunks itself, with its slice of S in shared memory,
// instead of five launches per chunk. Head-major chunk layout, row-major:
// chunk c of head h is entry m = h * nc + c of
//   states, dstates [M, HD, HD]; uadj, o, d_o, duadj, wm, qs, kdec [M, CS, HD];
//   qkc [M, CS, CS]; cdec [M].
// Thread (r = tid / 32, j = tid % 32): every lane of a warp shares r, so reads
// of the staged CS x HD matrix are broadcasts and reads of S / U by j are
// conflict-free.
// ---------------------------------------------------------------------------
#define DNR_CS 64
#define DNR_HD 96
#define DNR_CW 32
#define DNR_T 256

__device__ __forceinline__ void dnr_stage(float* dst, const float* __restrict__ src, int n) {
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = threadIdx.x; i < (n >> 2); i += DNR_T) d4[i] = s4[i];
}

// Forward: for each chunk c, states[c] = S; u_adj = u - W S (in place in
// uadj); o = qs S + qkc u_adj; S = kdec^T u_adj + S * cdec.
extern "C" __global__ void __launch_bounds__(DNR_T) k_dn_recur_fwd(
    float* __restrict__ states, float* __restrict__ uadj, float* __restrict__ o,
    const float* __restrict__ wm, const float* __restrict__ qs, const float* __restrict__ qkc,
    const float* __restrict__ kdec, const float* __restrict__ cdec, int nc) {
    __shared__ float4 m4[DNR_CS * DNR_HD / 4];
    __shared__ float S[DNR_HD][DNR_CW];
    __shared__ float U[DNR_CS][DNR_CW];
    float* M = reinterpret_cast<float*>(m4);
    const int tid = threadIdx.x, j = tid % DNR_CW, r = tid / DNR_CW;
    const int h = blockIdx.y, j0 = blockIdx.x * DNR_CW;
    for (int i = tid; i < DNR_HD * DNR_CW; i += DNR_T) S[i / DNR_CW][i % DNR_CW] = 0.f;
    __syncthreads();
    for (int c = 0; c < nc; ++c) {
        const long long mc = (long long)h * nc + c;
        const long long vb = mc * (DNR_CS * DNR_HD);
        float* st = states + mc * (DNR_HD * DNR_HD);
        for (int i = tid; i < DNR_HD * DNR_CW; i += DNR_T)
            st[(i / DNR_CW) * DNR_HD + j0 + i % DNR_CW] = S[i / DNR_CW][i % DNR_CW];
        // u_adj = u - W S; rows r*8 .. r*8+7, column j.
        dnr_stage(M, wm + vb, DNR_CS * DNR_HD);
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int a = 0; a < 8; ++a) acc[a] = 0.f;
        for (int k = 0; k < DNR_HD; k += 4) {
            const float s0 = S[k][j], s1 = S[k + 1][j], s2 = S[k + 2][j], s3 = S[k + 3][j];
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float4 w = *reinterpret_cast<const float4*>(&M[(r * 8 + a) * DNR_HD + k]);
                acc[a] = fmaf(w.x, s0, fmaf(w.y, s1, fmaf(w.z, s2, fmaf(w.w, s3, acc[a]))));
            }
        }
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            const int t = r * 8 + a;
            const long long p = vb + (long long)t * DNR_HD + j0 + j;
            const float u = uadj[p] - acc[a];
            uadj[p] = u;
            U[t][j] = u;
        }
        __syncthreads();
        // o = qs S + qkc u_adj
        dnr_stage(M, qs + vb, DNR_CS * DNR_HD);
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 8; ++a) acc[a] = 0.f;
        for (int k = 0; k < DNR_HD; k += 4) {
            const float s0 = S[k][j], s1 = S[k + 1][j], s2 = S[k + 2][j], s3 = S[k + 3][j];
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float4 w = *reinterpret_cast<const float4*>(&M[(r * 8 + a) * DNR_HD + k]);
                acc[a] = fmaf(w.x, s0, fmaf(w.y, s1, fmaf(w.z, s2, fmaf(w.w, s3, acc[a]))));
            }
        }
        __syncthreads();
        dnr_stage(M, qkc + mc * (DNR_CS * DNR_CS), DNR_CS * DNR_CS);
        __syncthreads();
        for (int k = 0; k < DNR_CS; k += 4) {
            const float u0 = U[k][j], u1 = U[k + 1][j], u2 = U[k + 2][j], u3 = U[k + 3][j];
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float4 w = *reinterpret_cast<const float4*>(&M[(r * 8 + a) * DNR_CS + k]);
                acc[a] = fmaf(w.x, u0, fmaf(w.y, u1, fmaf(w.z, u2, fmaf(w.w, u3, acc[a]))));
            }
        }
#pragma unroll
        for (int a = 0; a < 8; ++a) o[vb + (long long)(r * 8 + a) * DNR_HD + j0 + j] = acc[a];
        if (c + 1 == nc) break;
        __syncthreads();
        // S = kdec^T u_adj + S * cdec; rows k = r*12 .. r*12+11.
        dnr_stage(M, kdec + vb, DNR_CS * DNR_HD);
        __syncthreads();
        float sa[12];
#pragma unroll
        for (int b = 0; b < 12; ++b) sa[b] = 0.f;
        for (int t = 0; t < DNR_CS; ++t) {
            const float u = U[t][j];
            const float4* row = reinterpret_cast<const float4*>(&M[t * DNR_HD + r * 12]);
            const float4 w0 = row[0], w1 = row[1], w2 = row[2];
            sa[0] = fmaf(w0.x, u, sa[0]); sa[1] = fmaf(w0.y, u, sa[1]);
            sa[2] = fmaf(w0.z, u, sa[2]); sa[3] = fmaf(w0.w, u, sa[3]);
            sa[4] = fmaf(w1.x, u, sa[4]); sa[5] = fmaf(w1.y, u, sa[5]);
            sa[6] = fmaf(w1.z, u, sa[6]); sa[7] = fmaf(w1.w, u, sa[7]);
            sa[8] = fmaf(w2.x, u, sa[8]); sa[9] = fmaf(w2.y, u, sa[9]);
            sa[10] = fmaf(w2.z, u, sa[10]); sa[11] = fmaf(w2.w, u, sa[11]);
        }
        const float cd = cdec[mc];
#pragma unroll
        for (int b = 0; b < 12; ++b) S[r * 12 + b][j] = sa[b] + S[r * 12 + b][j] * cd;
        __syncthreads();
    }
}

// Backward: dS = gradient of the state after chunk c (0 after the last), and
// for c = nc-1 .. 0: dstates[c] = dS; du_adj = qkc^T dO + kdec dS (into
// duadj); dS = qs^T dO - W^T du_adj + dS * cdec (for c > 0).
extern "C" __global__ void __launch_bounds__(DNR_T) k_dn_recur_bwd(
    float* __restrict__ dstates, float* __restrict__ duadj, const float* __restrict__ d_o,
    const float* __restrict__ wm, const float* __restrict__ qs, const float* __restrict__ qkc,
    const float* __restrict__ kdec, const float* __restrict__ cdec, int nc) {
    __shared__ float4 m4[DNR_CS * DNR_HD / 4];
    __shared__ float D[DNR_HD][DNR_CW];
    __shared__ float U[DNR_CS][DNR_CW];
    float* M = reinterpret_cast<float*>(m4);
    const int tid = threadIdx.x, j = tid % DNR_CW, r = tid / DNR_CW;
    const int h = blockIdx.y, j0 = blockIdx.x * DNR_CW;
    for (int i = tid; i < DNR_HD * DNR_CW; i += DNR_T) D[i / DNR_CW][i % DNR_CW] = 0.f;
    __syncthreads();
    for (int c = nc - 1; c >= 0; --c) {
        const long long mc = (long long)h * nc + c;
        const long long vb = mc * (DNR_CS * DNR_HD);
        const float* dob = d_o + vb + j0 + j;
        float* st = dstates + mc * (DNR_HD * DNR_HD);
        for (int i = tid; i < DNR_HD * DNR_CW; i += DNR_T)
            st[(i / DNR_CW) * DNR_HD + j0 + i % DNR_CW] = D[i / DNR_CW][i % DNR_CW];
        // du_adj = qkc^T dO + kdec dS; rows r*8 .. r*8+7.
        dnr_stage(M, qkc + mc * (DNR_CS * DNR_CS), DNR_CS * DNR_CS);
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int a = 0; a < 8; ++a) acc[a] = 0.f;
        for (int t = 0; t < DNR_CS; ++t) {
            const float g = dob[(long long)t * DNR_HD];
            const float4* row = reinterpret_cast<const float4*>(&M[t * DNR_CS + r * 8]);
            const float4 w0 = row[0], w1 = row[1];
            acc[0] = fmaf(w0.x, g, acc[0]); acc[1] = fmaf(w0.y, g, acc[1]);
            acc[2] = fmaf(w0.z, g, acc[2]); acc[3] = fmaf(w0.w, g, acc[3]);
            acc[4] = fmaf(w1.x, g, acc[4]); acc[5] = fmaf(w1.y, g, acc[5]);
            acc[6] = fmaf(w1.z, g, acc[6]); acc[7] = fmaf(w1.w, g, acc[7]);
        }
        __syncthreads();
        dnr_stage(M, kdec + vb, DNR_CS * DNR_HD);
        __syncthreads();
        for (int k = 0; k < DNR_HD; k += 4) {
            const float s0 = D[k][j], s1 = D[k + 1][j], s2 = D[k + 2][j], s3 = D[k + 3][j];
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                const float4 w = *reinterpret_cast<const float4*>(&M[(r * 8 + a) * DNR_HD + k]);
                acc[a] = fmaf(w.x, s0, fmaf(w.y, s1, fmaf(w.z, s2, fmaf(w.w, s3, acc[a]))));
            }
        }
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            const int t = r * 8 + a;
            duadj[vb + (long long)t * DNR_HD + j0 + j] = acc[a];
            U[t][j] = acc[a];
        }
        if (c == 0) break;
        __syncthreads();
        // dS = qs^T dO - W^T du_adj + dS * cdec; rows k = r*12 .. r*12+11.
        dnr_stage(M, qs + vb, DNR_CS * DNR_HD);
        __syncthreads();
        float sa[12];
#pragma unroll
        for (int b = 0; b < 12; ++b) sa[b] = 0.f;
        for (int t = 0; t < DNR_CS; ++t) {
            const float g = dob[(long long)t * DNR_HD];
            const float4* row = reinterpret_cast<const float4*>(&M[t * DNR_HD + r * 12]);
            const float4 w0 = row[0], w1 = row[1], w2 = row[2];
            sa[0] = fmaf(w0.x, g, sa[0]); sa[1] = fmaf(w0.y, g, sa[1]);
            sa[2] = fmaf(w0.z, g, sa[2]); sa[3] = fmaf(w0.w, g, sa[3]);
            sa[4] = fmaf(w1.x, g, sa[4]); sa[5] = fmaf(w1.y, g, sa[5]);
            sa[6] = fmaf(w1.z, g, sa[6]); sa[7] = fmaf(w1.w, g, sa[7]);
            sa[8] = fmaf(w2.x, g, sa[8]); sa[9] = fmaf(w2.y, g, sa[9]);
            sa[10] = fmaf(w2.z, g, sa[10]); sa[11] = fmaf(w2.w, g, sa[11]);
        }
        __syncthreads();
        dnr_stage(M, wm + vb, DNR_CS * DNR_HD);
        __syncthreads();
        for (int t = 0; t < DNR_CS; ++t) {
            const float u = U[t][j];
            const float4* row = reinterpret_cast<const float4*>(&M[t * DNR_HD + r * 12]);
            const float4 w0 = row[0], w1 = row[1], w2 = row[2];
            sa[0] = fmaf(-w0.x, u, sa[0]); sa[1] = fmaf(-w0.y, u, sa[1]);
            sa[2] = fmaf(-w0.z, u, sa[2]); sa[3] = fmaf(-w0.w, u, sa[3]);
            sa[4] = fmaf(-w1.x, u, sa[4]); sa[5] = fmaf(-w1.y, u, sa[5]);
            sa[6] = fmaf(-w1.z, u, sa[6]); sa[7] = fmaf(-w1.w, u, sa[7]);
            sa[8] = fmaf(-w2.x, u, sa[8]); sa[9] = fmaf(-w2.y, u, sa[9]);
            sa[10] = fmaf(-w2.z, u, sa[10]); sa[11] = fmaf(-w2.w, u, sa[11]);
        }
        const float cd = cdec[mc];
#pragma unroll
        for (int b = 0; b < 12; ++b) D[r * 12 + b][j] = sa[b] + D[r * 12 + b][j] * cd;
        __syncthreads();
    }
}

// out[b, i] = gs_o[b,i] + gs_prev[b,i] * cdecay[b]
extern "C" __global__ void k_dn_state_update(float* out, const float* gs_o, const float* gs_prev,
                                             const float* cdecay, int batch, int hd2) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)batch * hd2;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int b = (int)(i / hd2);
        out[i] = gs_o[i] + gs_prev[i] * cdecay[b];
    }
}
// dst += src * exp(gcum) row-wise (chunk layout, gcum is [M, CS], rows of HD).
extern "C" __global__ void k_dn_scale_rows_add(float* dst, const float* src, const float* gcum,
                                               int M, int CS, int HD) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * CS * HD;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        long long q = i / HD;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        dst[i] += src[i] * expf(gcum[(long long)m * CS + r]);
    }
}
// out[m,r] = sum_d a[m,r,d] * b[m,r,d]
extern "C" __global__ void k_dn_rowdot(float* out, const float* a, const float* b, int M, int CS, int HD) {
    int row = blockIdx.x;             // m*CS + r
    int total = M * CS;
    if (row >= total) return;
    const float* pa = a + (long long)row * HD;
    const float* pb = b + (long long)row * HD;
    float s = 0.f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) s += pa[d] * pb[d];
    __shared__ float sh[32];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) out[row] += s;
}
// dG[m,r] += sum_j t_{rj}; dG[m,j] -= sum_i t_{ij}, where
// t_{ij} = dX_ij * scale_i * mult_ij * decay_ij * flag_ij  (only i>j when strict=1,
// i>=j when strict=0). Used for A (dX=dA, scale=bt, mult=kk, decay=decay_strict,
// strict=1) and QKcausal (dX=dQKc, scale=1, mult=qk, decay=decay_causal, strict=0).
extern "C" __global__ void k_dn_decay_grad(float* dG, const float* dX, const float* scale_i,
                                           const float* mult, const float* decay, const float* flag,
                                           int M, int CS, int strict) {
    int m = blockIdx.x;
    if (m >= M) return;
    long long base = (long long)m * CS * CS;
    long long gbase = (long long)m * CS;
    // one thread per (row r) loops over j or i using shared accumulation
    __shared__ float row_acc[64];
    __shared__ float col_acc[64];
    if (threadIdx.x < CS) { row_acc[threadIdx.x] = 0.f; col_acc[threadIdx.x] = 0.f; }
    __syncthreads();
    for (int idx = threadIdx.x; idx < CS * CS; idx += blockDim.x) {
        int i = idx / CS, j = idx - i * CS;
        int ok = strict ? (i > j) : (i >= j);
        if (!ok) continue;
        long long p = base + idx;
        float t = dX[p] * (scale_i ? scale_i[gbase + i] : 1.f) * mult[p] * decay[p] * flag[p];
        atomicAdd(&row_acc[i], t);
        atomicAdd(&col_acc[j], t);
    }
    __syncthreads();
    if (threadIdx.x < CS) {
        dG[gbase + threadIdx.x] += row_acc[threadIdx.x] - col_acc[threadIdx.x];
    }
}
// dkk_ij = dA_ij * bt_i * decay_strict_ij (only i>j).
extern "C" __global__ void k_dn_dkk_from_da(float* dkk, const float* dA, const float* beta,
                                            const float* decay_strict, int M, int CS) {
    long long total = (long long)M * CS * CS;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int j = (int)(i % CS);
        long long q = i / CS;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        dkk[i] = (r > j) ? dA[i] * beta[(long long)m * CS + r] * decay_strict[i] : 0.f;
    }
}
// From d_rhsw, d_rhsu into dk, dv, dbeta, dG:
// rhsw_i = bt_i*exp(G_i)*k_i ; rhsu_i = bt_i*v_i
extern "C" __global__ void k_dn_rhs_grad(float* dk, float* dv, float* dbeta_add, float* dG_add,
                                         const float* d_rhsw, const float* d_rhsu,
                                         const float* k_c, const float* v_c, const float* g_cum,
                                         const float* beta, int M, int CS, int HD) {
    int m = blockIdx.x;
    if (m >= M) return;
    long long base = (long long)m * CS * HD;
    __shared__ float sh[32];
    for (int r = 0; r < CS; r++) {
        float b = beta[(long long)m * CS + r];
        float eg = expf(g_cum[(long long)m * CS + r]);
        float s_k = 0.f, s_v = 0.f, s_g = 0.f, s_bk = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = base + (long long)r * HD + d;
            float drw = d_rhsw[p], dru = d_rhsu[p];
            float kv = k_c[p], vv = v_c[p];
            dk[p] += drw * b * eg;
            dv[p] += dru * b;
            s_k += drw * eg * kv;
            s_v += dru * vv;
            s_g += drw * (b * eg * kv);
        }
        s_bk = s_k + s_v;
        s_g = block_sum(s_g, sh);
        s_bk = block_sum(s_bk, sh);
        if (threadIdx.x == 0) {
            dbeta_add[(long long)m * CS + r] += s_bk;
            dG_add[(long long)m * CS + r] += s_g;
        }
    }
}
// kdecay_i = k_i * exp(clamp(gend-G_i)); backward into dk, dG.
extern "C" __global__ void k_dn_kdecay_grad(float* dk, float* dG_add, const float* dKd,
                                            const float* k_c, const float* kdecay,
                                            const float* kd_exp, const float* kd_flag,
                                            int M, int CS, int HD) {
    int m = blockIdx.x;
    if (m >= M) return;
    long long base = (long long)m * CS * HD;
    __shared__ float sh[32];
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[(long long)m * CS + r];
        float flag = kd_flag[(long long)m * CS + r];
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = base + (long long)r * HD + d;
            dk[p] += dKd[p] * eg;
            dot += dKd[p] * kdecay[p];
        }
        dot = block_sum(dot, sh);
        if (threadIdx.x == 0) {
            float d_raw = dot * flag;
            dG_add[(long long)m * CS + r] -= d_raw;
            atomicAdd(&dG_add[(long long)m * CS + CS - 1], d_raw);
        }
    }
}


// Simple (no shared atomics): thread t computes row/col sums for dG.
extern "C" __global__ void k_dn_gdiff_grad(float* dG, const float* tmat, const float* flag, int M, int CS) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    if (m >= M || tid >= CS) return;
    long long base = (long long)m * CS * CS;
    long long gbase = (long long)m * CS;
    // row sum for row tid
    float rsum = 0.f;
    for (int j = 0; j < CS; j++) {
        long long p = base + (long long)tid * CS + j;
        rsum += tmat[p] * flag[p];
    }
    // col sum for col tid
    float csum = 0.f;
    for (int i = 0; i < CS; i++) {
        long long p = base + (long long)i * CS + tid;
        csum += tmat[p] * flag[p];
    }
    dG[gbase + tid] += rsum - csum;
}
// tA_ij = dA_ij * beta_i * decay_strict_ij * kk_ij (for decay_strict grad)

extern "C" __global__ void k_dn_decay_from_da(float* out, const float* dA, const float* beta,
                                              const float* kk, const float* decay_strict, int M, int CS) {
    long long total = (long long)M * CS * CS;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        long long q = i / CS;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        out[i] = dA[i] * beta[(long long)m * CS + r] * kk[i] * decay_strict[i];
    }
}
extern "C" __global__ void k_dn_beta_from_da(float* dbeta, const float* dA, const float* kk,
                                             const float* decay_strict, int M, int CS) {
    int m = blockIdx.x;
    int r = threadIdx.x;
    if (m >= M || r >= CS) return;
    long long base = (long long)m * CS * CS;
    float s = 0.f;
    for (int j = 0; j < CS; j++) {
        long long p = base + (long long)r * CS + j;
        s += dA[p] * kk[p] * decay_strict[p];
    }
    dbeta[(long long)m * CS + r] += s;
}
// out = -in
extern "C" __global__ void k_neg(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] = -x[i];
}
// d_qk = d_qkc * decay_causal (elementwise)
extern "C" __global__ void k_dn_mul(float* out, const float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = a[i] * b[i];
}
// dgcum_i += sum_d q_scaled_grad_d * q_norm_d ; dq_norm_d += dq_scaled_d * exp(gcum_i)
extern "C" __global__ void k_dn_qscaled_grad(float* dqn, float* dgcum, const float* dqscaled,
                                             const float* qn, const float* gcum, int M, int CS, int HD) {
    // One block per chunk matrix m; each warp walks rows, lanes stride over HD
    // (coalesced), and the row dot is a warp reduction.
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = warp_lane(), w = warp_id();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    for (int r = w; r < CS; r += nw) {
        long long base = ((long long)m * CS + r) * HD;
        float eg = expf(gcum[(long long)m * CS + r]);
        float dot = 0.f;
        for (int d = lane; d < HD; d += warpSize) {
            float ds = dqscaled[base + d];
            dqn[base + d] += ds * eg;
            dot += ds * qn[base + d];
        }
        dot = warp_sum(dot);
        if (lane == 0) dgcum[(long long)m * CS + r] += dot * eg;
    }
}
// dk from qk/dkk sums: dst += src @ k ; and src^T @ q; use gemm instead. Aggregate dk matrix add kernel:
extern "C" __global__ void k_add_out(float* out, const float* a, const float* b, long long n);

// dst += src * exp(gcum) row-wise (same as k_dn_scale_rows_add signature)
extern "C" __global__ void k_dn_kdecay_grad_rows(float* dk, float* dG_add, const float* dKd,
                                                 const float* k_c, const float* g_cum,
                                                 const float* kd_exp, const float* kd_flag,
                                                 int M, int CS, int HD) {
    int m = blockIdx.x;
    __shared__ float sh[32];
    long long mbase = (long long)m * CS * HD;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[(long long)m * CS + r];
        float flag = kd_flag[(long long)m * CS + r];
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = mbase + (long long)r * HD + d;
            dk[p] += dKd[p] * eg;
            dot += dKd[p] * k_c[p] * eg;
        }
        dot = block_sum(dot, sh);
        if (threadIdx.x == 0) {
            float d_raw = dot * flag;
            dG_add[(long long)m * CS + r] -= d_raw;
            atomicAdd(&dG_add[(long long)m * CS + CS - 1], d_raw);
        }
    }
}
extern "C" __global__ void k_dn_kdecay_grad_plain(float* dk, const float* dKd, const float* g_cum,
                                                  const float* kd_exp, const float* kd_flag,
                                                  float* dG_add, int M, int CS, int HD) {
    int m = blockIdx.x;
    __shared__ float sh[32];
    long long mbase = (long long)m * CS * HD;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[(long long)m * CS + r];
        float flag = kd_flag[(long long)m * CS + r];
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = mbase + (long long)r * HD + d;
            dk[p] += dKd[p] * eg;
            dot += dKd[p] * g_cum[mbase + (long long)r * HD + d] * eg;
        }
        dot = block_sum(dot, sh);
        if (threadIdx.x == 0) {
            dG_add[(long long)m * CS + r] -= dot * flag;
            atomicAdd(&dG_add[(long long)m * CS + CS - 1], dot * flag);
        }
    }
}
// Similar for qk_causal decay_causal (non-strict):
// dG contributions: row r: sum_{j<=r} T[r,j], col j: -sum_{i>=j} T[i,j] where T = dQK*qk*flag
extern "C" __global__ void k_dn_gdiff_nonstrict_grad(float* dG, const float* dX,
                                                     const float* mult, const float* decc,
                                                     const float* flag, int M, int CS) {
    // One block per chunk matrix (CS <= 64): stage T = dX*mult*decc*flag in
    // shared memory with coalesced loads, then thread t reduces row t and column t.
    __shared__ float tT[64][65];
    int m = blockIdx.x;
    if (m >= M) return;
    long long base = (long long)m * CS * CS;
    long long gbase = (long long)m * CS;
    for (int i = 0; i < CS; i++) {
        for (int j = threadIdx.x; j < CS; j += blockDim.x) {
            long long p = base + (long long)i * CS + j;
            tT[i][j] = dX[p] * mult[p] * decc[p] * flag[p];
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < CS; t += blockDim.x) {
        float rsum = 0.f, csum = 0.f;
        for (int j = 0; j < CS; j++) rsum += tT[t][j];
        for (int i = 0; i < CS; i++) csum += tT[i][t];
        dG[gbase + t] += rsum - csum;
    }
}
// d(kdec)_i from g_end - g_cum_i where g_end is g_cum at last position.
// dG[r] -= dot_r; dG[last] += sum_r dot_r (implemented with atomics).
extern "C" __global__ void k_dn_gend_grad(float* dG, const float* dKd, const float* k_c,
                                          const float* kd_exp, const float* kd_flag,
                                          int M, int CS, int HD) {
    int m = blockIdx.x;
    __shared__ float sh[32];
    __shared__ float addl;
    if (threadIdx.x == 0) addl = 0.f;
    __syncthreads();
    long long mbase = (long long)m * CS * HD;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[(long long)m * CS + r];
        float flag = kd_flag[(long long)m * CS + r];
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = mbase + (long long)r * HD + d;
            dot += dKd[p] * k_c[p] * eg;
        }
        dot = block_sum(dot, sh);
        if (threadIdx.x == 0 && r < CS - 1) {
            float v = dot * flag;
            dG[(long long)m * CS + r] -= v;
            addl += v;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) dG[(long long)m * CS + CS - 1] += addl;
}

// out[b] = sum_{ij} a[b,ij] * b[b,ij]
// For A = I + beta_i*decs*kk (strict lower):
//   dbeta_i += sum_j dA_ij*decs_ij*kk_ij
//   t_ij = dA_ij*beta_i*decs_ij*kk_ij*flag_ij; dG_i += rowsum_i; dG_j -= colsum_j
//   dkk_ij = dA_ij*beta_i*decs_ij (i>j, enforced by decs=0 elsewhere)
extern "C" __global__ void k_dn_a_decay_grad(float* dG, float* dbeta_add, float* dkk,
                                             const float* dA, const float* beta,
                                             const float* kk, const float* decs,
                                             const float* flag, int M, int CS) {
    // One block per chunk matrix (CS <= 64). The CS x CS products are staged in
    // shared memory with coalesced row loads; thread t then reduces row t and
    // column t. Same expressions and summation order as the per-thread version.
    __shared__ float tT[64][65];  // dA*beta_i*decs*kk*flag
    __shared__ float tD[64][65];  // dA*decs*kk where i > j, else 0
    int m = blockIdx.x;
    if (m >= M) return;
    long long base = (long long)m * CS * CS;
    long long gb = (long long)m * CS;
    for (int i = 0; i < CS; i++) {
        float bi = beta[gb + i];
        for (int j = threadIdx.x; j < CS; j += blockDim.x) {
            long long p = base + (long long)i * CS + j;
            float da = dA[p];
            float ds = decs[p];
            float kv = kk[p];
            tD[i][j] = (i > j) ? da * ds * kv : 0.f;
            dkk[p] = (i > j) ? da * bi * ds : 0.f;
            tT[i][j] = da * bi * ds * kv * flag[p];
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < CS; t += blockDim.x) {
        float db = 0.f, rsum = 0.f, csum = 0.f;
        for (int j = 0; j < CS; j++) {
            db += tD[t][j];
            rsum += tT[t][j];
        }
        for (int r = t + 1; r < CS; r++) csum += tT[r][t];
        dbeta_add[gb + t] += db;
        dG[gb + t] += rsum - csum;
    }
}

// Mask entries of mat: keep only strict lower (i>j) or lower (i>=j) by mode.
extern "C" __global__ void k_dn_mask_mat(float* mat, int M, int CS, int strict) {
    long long total = (long long)M * CS * CS;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int j = (int)(i % CS);
        long long q = i / CS;
        int r = (int)(q % CS);
        int ok = strict ? (r > j) : (r >= j);
        if (!ok) mat[i] = 0.f;
    }
}

// out[b] = sum_{ij} a[b,ij] * b[b,ij]
extern "C" __global__ void k_dn_cdec_dot(float* out, const float* a, const float* b, int batch, int hd2) {
    __shared__ float sh[32];
    int bb = blockIdx.x;
    if (bb >= batch) return;
    const float* pa = a + (long long)bb * hd2;
    const float* pb = b + (long long)bb * hd2;
    float s = 0.f;
    for (int i = threadIdx.x; i < hd2; i += blockDim.x) s += pa[i] * pb[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) out[bb] = s;
}
// dgcum[(c*bh+b)*CS + CS-1] += vals[b]
extern "C" __global__ void k_dn_add_last(float* dgcum, const float* vals, int c, int nchunk, int bh, int CS) {
    int b = blockIdx.x;
    if (b >= bh) return;
    dgcum[((long long)c * bh + b) * CS + CS - 1] += vals[b];
}
// out = -src
extern "C" __global__ void k_neg_copy(float* out, const float* src, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = -src[i];
}
// pad token [B,NH,T] (T not multiple of CS) gradient rows: zero dgcum and dbeta computed after
// and scatter must ignore padded rows; the chunk kernels naturally only map t<T.
// out[gid] = value of src at [B,NH,T] if t<T else 0 is done by pack. reverse pack helpers:
// add d_la/d_bt chunk [M,CS] into token [B,NH,T] (accumulate, ignoring padding).
extern "C" __global__ void k_dn_unpack_s_add(float* dst, const float* chunk, int c,
                                             int B, int NH, int T, int CS, int accum) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total || threadIdx.x != 0) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    long long di = ((long long)b * NH + h) * T + t;
    if (accum) dst[di] += chunk[gid]; else dst[di] = chunk[gid];
}
// Reverse cumsum input layout [M, CS] -> out [M, CS].
// out[gid] = chunk[gid] * scale for final element etc: helper to zero last entry of dgcum
// per chunk before adding g_end contributions:
extern "C" __global__ void k_zero_chunk_tail(float* dgcum, int M, int CS) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    dgcum[(long long)m * CS + CS - 1] = 0.f;
}

// rhs gemm grads: for each batch m and position r:
//   dk += d_rhsw * bt * exp(gcum)  (plus separately kk grad already in dk)
//   dv += d_rhsu * bt
//   dbeta += dot(d_rhsw, exp(gcum)*k) + dot(d_rhsu, v)
//   dgcum += dot(d_rhsw, bt*exp(gcum)*k)
extern "C" __global__ void k_dn_rhs_bwd(float* dk, float* dv, float* dbeta, float* dgcum,
                                        const float* d_rhsw, const float* d_rhsu,
                                        const float* k_c, const float* v_c, const float* gcum,
                                        const float* bt, int B, int CS, int HD) {
    // One block per chunk; each warp walks rows (lanes stride over HD) and the
    // two row dots are warp reductions.
    int b = blockIdx.x;
    if (b >= B) return;
    int lane = warp_lane(), w = warp_id();
    int nw = (int)(blockDim.x / (unsigned int)warpSize);
    long long base = (long long)b * CS * HD;
    long long rb = (long long)b * CS;
    for (int r = w; r < CS; r += nw) {
        float btv = bt[rb + r];
        float eg = expf(gcum[rb + r]);
        float sb = 0.f, sg = 0.f;
        for (int d = lane; d < HD; d += warpSize) {
            long long p = base + (long long)r * HD + d;
            float kw = k_c[p], vv = v_c[p];
            float drw = d_rhsw[p], dru = d_rhsu[p];
            dv[p] += dru * btv;
            dk[p] += drw * btv * eg;
            sb += drw * eg * kw + dru * vv;
            sg += drw * btv * eg * kw;
        }
        sb = warp_sum(sb);
        sg = warp_sum(sg);
        if (lane == 0) {
            dbeta[rb + r] += sb;
            dgcum[rb + r] += sg;
        }
    }
}
// per-row kdecay factors: kd_exp = exp(clamp(g_end - gcum_r, -20,20)), kd_flag = in range
extern "C" __global__ void k_dn_kd_ef(float* kd_exp, float* kd_flag, const float* gcum,
                                      int M, int CS) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    long long b = (long long)m * CS;
    float g_end = gcum[b + CS - 1];
    for (int r = 0; r < CS; r++) {
        float raw = g_end - gcum[b + r];
        float cl = fminf(fmaxf(raw, -20.f), 20.f);
        kd_exp[b + r] = expf(cl);
        kd_flag[b + r] = (raw > -20.f && raw < 20.f) ? 1.f : 0.f;
    }
}
// dk += d_kdec * kd_exp
extern "C" __global__ void k_dn_kd_add_dk(float* dk, const float* d_kdec, const float* kd_exp,
                                          int M, int CS, int HD) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * CS * HD;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        long long q = i / HD;
        int r = (int)(q % CS);
        int m = (int)(q / CS);
        dk[i] += d_kdec[i] * kd_exp[(long long)m * CS + r];
    }
}

extern "C" __global__ void k_dn_kdec_grad_final(float* dk, float* dgcum, const float* dKd,
                                               const float* k_c, const float* kd_exp,
                                               const float* kd_flag, int M, int CS, int HD) {
    int m = blockIdx.x;
    __shared__ float sh[32];
    long long mbase = (long long)m * CS * HD;
    long long rb = (long long)m * CS;
    float addl = 0.f;
    for (int r = 0; r < CS; r++) {
        float eg = kd_exp[rb + r];
        float fl = kd_flag[rb + r];
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            long long p = mbase + (long long)r * HD + d;
            dk[p] += dKd[p] * eg;
            dot += dKd[p] * k_c[p];
        }
        dot = block_sum(dot, sh);
        if (threadIdx.x == 0) {
            float v = dot * eg * fl;
            if (r < CS - 1) { dgcum[rb + r] -= v; addl += v; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) dgcum[rb + CS - 1] += addl;
}

extern "C" __global__ void k_dn_unpack_chunk_hd(float* dst, const float* src_chunk, int c,
                                                int B, int NH, int T, int HD, int CS) {
    int gid = blockIdx.x;
    int total = B * NH * CS;
    if (gid >= total) return;
    int pos = gid % CS;
    int q = gid / CS;
    int h = q % NH;
    int b = q / NH;
    int t = c * CS + pos;
    if (t >= T) return;
    const float* s = src_chunk + (long long)gid * HD;
    float* d = dst + (((long long)b * NH + h) * T + t) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = s[i];
}
