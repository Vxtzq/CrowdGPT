// MLX Steel FP32 GEMM kernels for Apple Silicon Metal.
//
// Adapted from ml-explore/mlx (https://github.com/ml-explore/mlx), MIT License:
//   Copyright © 2023 Apple Inc.
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//
// Parameterized at runtime via `SteelGemmParams` so all 2D and strided-batched
// fp32 GEMMs share 8 precompiled pipelines (2 tile shapes x 4 transpose modes)
// inside the active MTLComputeCommandEncoder with zero per-shape recompilation.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef METAL_FUNC
#define METAL_FUNC inline __attribute__((__always_inline__))
#endif
#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

namespace mlx {
namespace steel {

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;
  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};

template <int val>
using Int = integral_constant<int, val>;

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short alignment = 1,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoader {
  STEEL_CONST short n_rows = (BROWS + TROWS - 1) / TROWS;
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int64_t tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup T* dst;
  const device T* src;
  struct alignas(alignment * sizeof(T)) ReadVector {
    uint8_t v[sizeof(T) * vec_size];
  };

  METAL_FUNC BlockLoader(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? (int64_t)BCOLS : (int64_t)BROWS * src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size * (thread_idx % TCOLS)),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + (int64_t)bi * src_ld + bj) {}

  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      *((threadgroup ReadVector*)(&dst[i * dst_ld])) =
          *((const device ReadVector*)(&src[(int64_t)i * src_ld]));
    }
  }

  METAL_FUNC void load_safe(short2 src_tile_dim) const thread {
    src_tile_dim = src_tile_dim - short2(bj, bi);
    if (src_tile_dim.x <= 0 || src_tile_dim.y <= 0) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BROWS; i += TROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < vec_size; j++) {
          dst[i * dst_ld + j] = T(0);
        }
      }
      return;
    }
    bool tmp_idx[vec_size];
    T tmp_val[vec_size];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_idx[j] = (i < src_tile_dim.y) && (j < src_tile_dim.x);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = src[(tmp_idx[j] ? (int64_t)i * src_ld + j : 0)];
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        tmp_val[j] = tmp_idx[j] ? tmp_val[j] : T(0);
      }
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = tmp_val[j];
      }
    }
  }

  METAL_FUNC void next() thread {
    src += tile_stride;
  }
};

struct TransformAdd {
  METAL_FUNC static float apply(float x, float c) {
    return x + c;
  }
};

struct TransformScale {
  const float alpha;
  METAL_FUNC TransformScale(const float alpha_) thread : alpha(alpha_) {}
  METAL_FUNC float apply(float x) const thread {
    return x * alpha;
  }
};

struct TransformAxpby {
  const float alpha;
  const float beta;
  METAL_FUNC TransformAxpby(const float alpha_, const float beta_) thread
      : alpha(alpha_), beta(beta_) {}
  METAL_FUNC float apply(float x, float c) const thread {
    return x * alpha + beta * c;
  }
};

template <typename T>
struct BaseMMAFrag8x8 {
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;
  STEEL_CONST int kElemsPerFrag = 2;
  STEEL_CONST int kElemRows = 1;
  STEEL_CONST int kElemCols = 2;
  typedef metal::simdgroup_matrix<T, 8, 8> mat_type;
  typedef metal::vec<T, 2> frag_type;

  METAL_FUNC static constexpr short2 get_coord(ushort simd_lane_id) {
    const short qid = simd_lane_id / 4;
    const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
    const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
    return short2{fn, fm};
  }

  template <typename SrcPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  load(thread frag_type& dst, SrcPtrType src, StrX str_x, StrY str_y) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * kElemCols + j] = static_cast<T>(src[i * str_x + j * str_y]);
      }
    }
  }

  template <typename DstPtrType>
  METAL_FUNC static constexpr void
  store(const thread frag_type& src, DstPtrType dst, int64_t str_x) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * str_x + j] = src[i * kElemCols + j];
      }
    }
  }

  template <typename DstPtrType>
  METAL_FUNC static constexpr void store_safe(
      const thread frag_type& src,
      DstPtrType dst,
      int64_t str_x,
      short lim_x,
      short lim_y,
      short off_x,
      short off_y) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((off_x + i) < lim_x && (off_y + j) < lim_y) {
          dst[(int64_t)(off_x + i) * str_x + (off_y + j)] =
              src[i * kElemCols + j];
        }
      }
    }
  }

  METAL_FUNC static constexpr void mma(
      thread frag_type& D,
      thread frag_type& A,
      thread frag_type& B,
      thread frag_type& C) {
    mat_type D_mat, A_mat, B_mat, C_mat;
    reinterpret_cast<thread frag_type&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread frag_type&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread frag_type&>(C_mat.thread_elements()) = C;
    simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
    D = reinterpret_cast<thread frag_type&>(D_mat.thread_elements());
  }
};

template <typename T, int kTileRows_, int kTileCols_>
struct MMATile {
  using MMAFrag_t = BaseMMAFrag8x8<T>;
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;
  STEEL_CONST int kElemsPerFrag = 2;
  STEEL_CONST int kTileRows = kTileRows_;
  STEEL_CONST int kTileCols = kTileCols_;
  STEEL_CONST int kNumFrags = kTileRows * kTileCols;
  STEEL_CONST int kElemsPerTile = kNumFrags * kElemsPerFrag;
  typedef typename MMAFrag_t::frag_type frag_type;
  frag_type val_frags[kNumFrags] = {frag_type(0)};

  METAL_FUNC MMATile() thread {}

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC thread T* elems() thread {
    return reinterpret_cast<thread T*>(val_frags);
  }

  template <int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup T* src) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::load(
            frag_at(i, j),
            &(src[(i * kFragRows) * w_x * str_x + (j * kFragCols) * w_y * str_y]),
            Int<str_x>{},
            Int<str_y>{});
      }
    }
  }

  template <int w_x, int w_y>
  METAL_FUNC void store(device T* dst, const int64_t ld) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(dst[(int64_t)(i * kFragRows * w_x) * ld + (j * kFragCols * w_y)]),
            ld);
      }
    }
  }

  template <int w_x, int w_y>
  METAL_FUNC void
  store_safe(device T* dst, const int64_t ld, const short2 dst_tile_dims)
      const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store_safe(
            frag_at(i, j),
            dst,
            ld,
            dst_tile_dims.y,
            dst_tile_dims.x,
            (i * kFragRows) * w_x,
            (j * kFragCols) * w_y);
      }
    }
  }
};

template <typename T, int M, int N, int K>
METAL_FUNC void tile_matmad(
    thread MMATile<T, M, N>& D,
    thread MMATile<T, M, K>& A,
    thread MMATile<T, K, N>& B,
    thread MMATile<T, M, N>& C) {
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < M; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < N; ++n) {
      short n_serp = (m % 2) ? (N - 1 - n) : n;
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < K; ++k) {
        MMATile<T, M, N>::MMAFrag_t::mma(
            D.frag_at(m, n_serp),
            A.frag_at(m, k),
            B.frag_at(k, n_serp),
            C.frag_at(m, n_serp));
      }
    }
  }
}

template <
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    short lda_tgp,
    short ldb_tgp>
struct BlockMMA {
  STEEL_CONST short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag8x8<float>;
  STEEL_CONST short TM_stride = kFragSize * WM;
  STEEL_CONST short TN_stride = kFragSize * WN;
  STEEL_CONST short TM = BM / (kFragSize * WM);
  STEEL_CONST short TN = BN / (kFragSize * WN);
  STEEL_CONST short A_str_m = transpose_a ? 1 : lda_tgp;
  STEEL_CONST short A_str_k = transpose_a ? lda_tgp : 1;
  STEEL_CONST short B_str_k = transpose_b ? 1 : ldb_tgp;
  STEEL_CONST short B_str_n = transpose_b ? ldb_tgp : 1;
  STEEL_CONST short tile_stride_a = kFragSize * A_str_k;
  STEEL_CONST short tile_stride_b = kFragSize * B_str_k;
  MMATile<float, TM, 1> Atile;
  MMATile<float, 1, TN> Btile;
  MMATile<float, TM, TN> Ctile;
  short sm;
  short sn;
  short As_offset;
  short Bs_offset;

  METAL_FUNC BlockMMA(ushort simd_group_id, ushort simd_lane_id) thread {
    short tm = kFragSize * (simd_group_id / WN);
    short tn = kFragSize * (simd_group_id % WN);
    short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
    sm = simd_coord.y;
    sn = simd_coord.x;
    As_offset = (tm + sm) * A_str_m + sn * A_str_k;
    Bs_offset = sm * B_str_k + (tn + sn) * B_str_n;
    sm += tm;
    sn += tn;
  }

  METAL_FUNC void mma(const threadgroup float* As, const threadgroup float* Bs)
      thread {
    As += As_offset;
    Bs += Bs_offset;
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < BK; kk += kFragSize) {
      simdgroup_barrier(mem_flags::mem_none);
      Atile.template load<WM, 1, A_str_m, A_str_k>(As);
      simdgroup_barrier(mem_flags::mem_none);
      Btile.template load<1, WN, B_str_k, B_str_n>(Bs);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Ctile, Atile, Btile, Ctile);
      As += tile_stride_a;
      Bs += tile_stride_b;
    }
  }

  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(thread const UnaryEpilogue& epilogue_op)
      thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);
    }
  }

  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue(
      const device float* C,
      const int64_t ldc,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (int64_t)sm * ldc + sn;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int64_t offset_c = (int64_t)(i * TM_stride) * ldc + (j * TN_stride);
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < decltype(Ctile)::kElemsPerFrag; k++) {
          accum[k] = epilogue_op.apply(accum[k], C[offset_c + k]);
        }
      }
    }
  }

  template <typename BinaryEpilogue>
  METAL_FUNC void apply_epilogue_safe(
      const device float* C,
      const int64_t ldc,
      short2 dst_tile_dims,
      thread const BinaryEpilogue& epilogue_op) thread {
    C += (int64_t)sm * ldc + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      const bool row_ok = (i * TM_stride) < dst_tile_dims.y;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& accum = Ctile.frag_at(i, j);
        int64_t offset_c = (int64_t)(i * TM_stride) * ldc + (j * TN_stride);
        constexpr short kelems = decltype(Ctile)::kElemsPerFrag;
        float c_elems[kelems] = {0.f, 0.f};
        if (row_ok) {
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < kelems; k++) {
            if ((j * TN_stride + k) < dst_tile_dims.x) {
              c_elems[k] = C[offset_c + k];
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short k = 0; k < kelems; k++) {
          accum[k] = epilogue_op.apply(accum[k], c_elems[k]);
        }
      }
    }
  }

  METAL_FUNC void store_result(device float* D, const int64_t ldd) const thread {
    D += (int64_t)sm * ldd + sn;
    Ctile.template store<WM, WN>(D, ldd);
  }

  METAL_FUNC void store_result_safe(
      device float* D,
      const int64_t ldd,
      short2 dst_tile_dims) const thread {
    D += (int64_t)sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    Ctile.template store_safe<WM, WN>(D, ldd, dst_tile_dims);
  }
};

struct SteelGemmParams {
  int M;
  int N;
  int K;
  int lda;
  int ldb;
  int ldd;
  int tiles_n;
  int tiles_m;
  int swizzle_log;
  int use_c;
  float alpha;
  float beta;
  int64_t batch_stride_a;
  int64_t batch_stride_b;
  int64_t batch_stride_d;
};

template <bool M_aligned, bool N_aligned>
struct LoopAlign {};

template <
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b>
struct SteelGemmKernel {
  STEEL_CONST short pad_a = 4; // 16 bytes for float
  STEEL_CONST short pad_b = 4;
  STEEL_CONST short tgp_mem_size_a =
      transpose_a ? BK * (BM + pad_a) : BM * (BK + pad_a);
  STEEL_CONST short tgp_mem_size_b =
      transpose_b ? BN * (BK + pad_b) : BK * (BN + pad_b);
  STEEL_CONST short tgp_size = WM * WN * 32;

  using loader_a_t = BlockLoader<
      float,
      transpose_a ? BK : BM,
      transpose_a ? BM : BK,
      transpose_a ? BM + pad_a : BK + pad_a,
      !transpose_a,
      tgp_size>;
  using loader_b_t = BlockLoader<
      float,
      transpose_b ? BN : BK,
      transpose_b ? BK : BN,
      transpose_b ? BK + pad_b : BN + pad_b,
      transpose_b,
      tgp_size>;
  using mma_t = BlockMMA<
      BM,
      BN,
      BK,
      WM,
      WN,
      transpose_a,
      transpose_b,
      transpose_a ? BM + pad_a : BK + pad_a,
      transpose_b ? BK + pad_b : BN + pad_b>;

  template <bool M_aligned, bool N_aligned>
  static METAL_FUNC void main_loop(
      threadgroup float* As,
      threadgroup float* Bs,
      const int k_iters,
      thread loader_a_t& loader_a,
      thread loader_b_t& loader_b,
      thread mma_t& mma_op,
      const short tgp_bm,
      const short tgp_bn,
      LoopAlign<M_aligned, N_aligned>) {
    short2 tile_dims_A = transpose_a ? short2(tgp_bm, BK) : short2(BK, tgp_bm);
    short2 tile_dims_B = transpose_b ? short2(BK, tgp_bn) : short2(tgp_bn, BK);
    for (int k = 0; k < k_iters; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (M_aligned) {
        loader_a.load_unsafe();
      } else {
        loader_a.load_safe(tile_dims_A);
      }
      if (N_aligned) {
        loader_b.load_unsafe();
      } else {
        loader_b.load_safe(tile_dims_B);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
  }
};

template <
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void steel_gemm(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* D [[buffer(2)]],
    constant SteelGemmParams& params [[buffer(3)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using kern_t = SteelGemmKernel<BM, BN, BK, WM, WN, transpose_a, transpose_b>;
  using loader_a_t = typename kern_t::loader_a_t;
  using loader_b_t = typename kern_t::loader_b_t;
  using mma_t = typename kern_t::mma_t;

  const int tid_y = ((int)tid.y << params.swizzle_log) +
      ((int)tid.x & ((1 << params.swizzle_log) - 1));
  const int tid_x = (int)tid.x >> params.swizzle_log;
  if (tid_x >= params.tiles_n || tid_y >= params.tiles_m) {
    return;
  }

  A += params.batch_stride_a * (int64_t)tid.z;
  B += params.batch_stride_b * (int64_t)tid.z;
  D += params.batch_stride_d * (int64_t)tid.z;

  threadgroup float As[kern_t::tgp_mem_size_a];
  threadgroup float Bs[kern_t::tgp_mem_size_b];

  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  A += transpose_a ? (int64_t)c_row : (int64_t)c_row * params.lda;
  B += transpose_b ? (int64_t)c_col * params.ldb : (int64_t)c_col;
  D += (int64_t)c_row * params.ldd + (int64_t)c_col;

  thread mma_t mma_op(simd_group_id, simd_lane_id);
  thread loader_a_t loader_a(A, params.lda, As, simd_group_id, simd_lane_id);
  thread loader_b_t loader_b(B, params.ldb, Bs, simd_group_id, simd_lane_id);

  const short tgp_bm = (short)min(BM, params.M - c_row);
  const short tgp_bn = (short)min(BN, params.N - c_col);
  const int k_iters = params.K / BK;
  const int k_rem = params.K - k_iters * BK;

  if (k_rem > 0) {
    const int k_last = k_iters * BK;
    const int64_t k_jump_a =
        transpose_a ? (int64_t)params.lda * k_last : (int64_t)k_last;
    const int64_t k_jump_b =
        transpose_b ? (int64_t)k_last : (int64_t)params.ldb * k_last;
    loader_a.src += k_jump_a;
    loader_b.src += k_jump_b;
    const short2 tile_dims_A =
        transpose_a ? short2(tgp_bm, (short)k_rem) : short2((short)k_rem, tgp_bm);
    const short2 tile_dims_B =
        transpose_b ? short2((short)k_rem, tgp_bn) : short2(tgp_bn, (short)k_rem);
    loader_a.load_safe(tile_dims_A);
    loader_b.load_safe(tile_dims_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
    loader_a.src -= k_jump_a;
    loader_b.src -= k_jump_b;
  }

  const bool full_m = (tgp_bm == BM);
  const bool full_n = (tgp_bn == BN);
  if (full_m && full_n) {
    kern_t::main_loop(
        As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, LoopAlign<true, true>{});
    if (params.use_c) {
      if (params.alpha == 1.0f && params.beta == 1.0f) {
        mma_op.apply_epilogue(D, params.ldd, TransformAdd{});
      } else {
        mma_op.apply_epilogue(D, params.ldd, TransformAxpby(params.alpha, params.beta));
      }
    } else if (params.alpha != 1.0f) {
      mma_op.apply_epilogue(TransformScale(params.alpha));
    }
    mma_op.store_result(D, params.ldd);
    return;
  }

  if (full_n) {
    kern_t::main_loop(
        As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, LoopAlign<false, true>{});
  } else if (full_m) {
    kern_t::main_loop(
        As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, LoopAlign<true, false>{});
  } else {
    kern_t::main_loop(
        As, Bs, k_iters, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, LoopAlign<false, false>{});
  }

  const short2 dst_dims = short2(tgp_bn, tgp_bm);
  if (params.use_c) {
    if (params.alpha == 1.0f && params.beta == 1.0f) {
      mma_op.apply_epilogue_safe(D, params.ldd, dst_dims, TransformAdd{});
    } else {
      mma_op.apply_epilogue_safe(
          D, params.ldd, dst_dims, TransformAxpby(params.alpha, params.beta));
    }
  } else if (params.alpha != 1.0f) {
    mma_op.apply_epilogue(TransformScale(params.alpha));
  }
  mma_op.store_result_safe(D, params.ldd, dst_dims);
}

} // namespace steel
} // namespace mlx

#define INST_STEEL_GEMM(NAME, BM, BN, BK, WM, WN, TA, TB) \
  template [[host_name(#NAME)]] [[kernel]]                \
  decltype(mlx::steel::steel_gemm<BM, BN, BK, WM, WN, TA, TB>) \
      mlx::steel::steel_gemm<BM, BN, BK, WM, WN, TA, TB>;

INST_STEEL_GEMM(steel_gemm_64x64_nn, 64, 64, 16, 2, 2, false, false)
INST_STEEL_GEMM(steel_gemm_64x64_nt, 64, 64, 16, 2, 2, false, true)
INST_STEEL_GEMM(steel_gemm_64x64_tn, 64, 64, 16, 2, 2, true,  false)
INST_STEEL_GEMM(steel_gemm_64x64_tt, 64, 64, 16, 2, 2, true,  true)

INST_STEEL_GEMM(steel_gemm_64x32_nn, 64, 32, 16, 2, 2, false, false)
INST_STEEL_GEMM(steel_gemm_64x32_nt, 64, 32, 16, 2, 2, false, true)
INST_STEEL_GEMM(steel_gemm_64x32_tn, 64, 32, 16, 2, 2, true,  false)
INST_STEEL_GEMM(steel_gemm_64x32_tt, 64, 32, 16, 2, 2, true,  true)

// ============================================================================
// Direct-Morton aligned 64x64x16 fp32 GEMMs (NN, NT, TN)
//
// Used when M % 64 == 0, N % 64 == 0, K % 16 == 0, lda/ldb 16B-aligned,
// ldd 8B-aligned, alpha == 1.0, beta in {0.0, 1.0}. Eliminates boundary-check
// register bloat and uses float4 loads + direct Morton float2 fragment loads.
// ============================================================================

typedef simdgroup_matrix<float, 8, 8> FastM8;

static inline FastM8 fast_ld_m8(threadgroup const float* p) {
  FastM8 m;
  float2 v = *(threadgroup const float2*)p;
  m.thread_elements()[0] = v.x;
  m.thread_elements()[1] = v.y;
  return m;
}
static inline FastM8 fast_ld_m8_t(threadgroup const float* p, uint ld) {
  FastM8 m;
  m.thread_elements()[0] = p[0];
  m.thread_elements()[1] = p[ld];
  return m;
}
static inline float2 fast_ld_dev2(device const float* p) {
  return *(device const float2*)p;
}
static inline void fast_st_dev2(device float* p, float2 v) {
  *(device float2*)p = v;
}

#define FAST_GEMM_EPILOGUE(Dp, ldd, sm, sn, fr, fc, use_c)                     \
  do {                                                                         \
    device float* dp = (Dp) + ulong((sm) + (fr)) * (ldd) + (sn) + (fc);        \
    if (use_c) {                                                               \
      float2 t00 = fast_ld_dev2(dp +  0 * (ldd) +  0),                         \
             t01 = fast_ld_dev2(dp +  0 * (ldd) +  8),                         \
             t02 = fast_ld_dev2(dp +  0 * (ldd) + 16),                         \
             t03 = fast_ld_dev2(dp +  0 * (ldd) + 24);                         \
      float2 t10 = fast_ld_dev2(dp +  8 * (ldd) +  0),                         \
             t11 = fast_ld_dev2(dp +  8 * (ldd) +  8),                         \
             t12 = fast_ld_dev2(dp +  8 * (ldd) + 16),                         \
             t13 = fast_ld_dev2(dp +  8 * (ldd) + 24);                         \
      float2 t20 = fast_ld_dev2(dp + 16 * (ldd) +  0),                         \
             t21 = fast_ld_dev2(dp + 16 * (ldd) +  8),                         \
             t22 = fast_ld_dev2(dp + 16 * (ldd) + 16),                         \
             t23 = fast_ld_dev2(dp + 16 * (ldd) + 24);                         \
      float2 t30 = fast_ld_dev2(dp + 24 * (ldd) +  0),                         \
             t31 = fast_ld_dev2(dp + 24 * (ldd) +  8),                         \
             t32 = fast_ld_dev2(dp + 24 * (ldd) + 16),                         \
             t33 = fast_ld_dev2(dp + 24 * (ldd) + 24);                         \
      fast_st_dev2(dp +  0*(ldd) +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1]) + t00); \
      fast_st_dev2(dp +  0*(ldd) +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1]) + t01); \
      fast_st_dev2(dp +  0*(ldd) + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1]) + t02); \
      fast_st_dev2(dp +  0*(ldd) + 24, float2(C03.thread_elements()[0], C03.thread_elements()[1]) + t03); \
      fast_st_dev2(dp +  8*(ldd) +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1]) + t10); \
      fast_st_dev2(dp +  8*(ldd) +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1]) + t11); \
      fast_st_dev2(dp +  8*(ldd) + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1]) + t12); \
      fast_st_dev2(dp +  8*(ldd) + 24, float2(C13.thread_elements()[0], C13.thread_elements()[1]) + t13); \
      fast_st_dev2(dp + 16*(ldd) +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1]) + t20); \
      fast_st_dev2(dp + 16*(ldd) +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1]) + t21); \
      fast_st_dev2(dp + 16*(ldd) + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1]) + t22); \
      fast_st_dev2(dp + 16*(ldd) + 24, float2(C23.thread_elements()[0], C23.thread_elements()[1]) + t23); \
      fast_st_dev2(dp + 24*(ldd) +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1]) + t30); \
      fast_st_dev2(dp + 24*(ldd) +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1]) + t31); \
      fast_st_dev2(dp + 24*(ldd) + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1]) + t32); \
      fast_st_dev2(dp + 24*(ldd) + 24, float2(C33.thread_elements()[0], C33.thread_elements()[1]) + t33); \
    } else {                                                                   \
      fast_st_dev2(dp +  0*(ldd) +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1])); \
      fast_st_dev2(dp +  0*(ldd) +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1])); \
      fast_st_dev2(dp +  0*(ldd) + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1])); \
      fast_st_dev2(dp +  0*(ldd) + 24, float2(C03.thread_elements()[0], C03.thread_elements()[1])); \
      fast_st_dev2(dp +  8*(ldd) +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1])); \
      fast_st_dev2(dp +  8*(ldd) +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1])); \
      fast_st_dev2(dp +  8*(ldd) + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1])); \
      fast_st_dev2(dp +  8*(ldd) + 24, float2(C13.thread_elements()[0], C13.thread_elements()[1])); \
      fast_st_dev2(dp + 16*(ldd) +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1])); \
      fast_st_dev2(dp + 16*(ldd) +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1])); \
      fast_st_dev2(dp + 16*(ldd) + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1])); \
      fast_st_dev2(dp + 16*(ldd) + 24, float2(C23.thread_elements()[0], C23.thread_elements()[1])); \
      fast_st_dev2(dp + 24*(ldd) +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1])); \
      fast_st_dev2(dp + 24*(ldd) +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1])); \
      fast_st_dev2(dp + 24*(ldd) + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1])); \
      fast_st_dev2(dp + 24*(ldd) + 24, float2(C33.thread_elements()[0], C33.thread_elements()[1])); \
    }                                                                          \
  } while (0)

[[max_total_threads_per_threadgroup(128)]]
kernel void fast_gemm_64x64_nn(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* D [[buffer(2)]],
    constant mlx::steel::SteelGemmParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint AS_LD = 20u, BS_LD = 68u;
  threadgroup float As[64 * AS_LD];
  threadgroup float Bs[16 * BS_LD];
  const int ty = ((int)tgp.y << p.swizzle_log) + ((int)tgp.x & ((1 << p.swizzle_log) - 1));
  const int tx = (int)tgp.x >> p.swizzle_log;
  if (tx >= p.tiles_n || ty >= p.tiles_m) return;
  const uint m0 = uint(ty) * 64u, n0 = uint(tx) * 64u;
  const uint lda = uint(p.lda), ldb = uint(p.ldb), ldd = uint(p.ldd);
  device const float* Ap = A + p.batch_stride_a * (int64_t)tgp.z + ulong(m0) * lda;
  device const float* Bp = B + p.batch_stride_b * (int64_t)tgp.z + n0;
  device float* Dp = D + p.batch_stride_d * (int64_t)tgp.z + ulong(m0) * ldd + n0;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 32u;
  threadgroup const float* a_sm = As + (sm + fr) * AS_LD + fc;
  threadgroup const float* b_sm = Bs + fr * BS_LD + (sn + fc);

  const uint lda4 = lda >> 2, ldb4 = ldb >> 2;
  const uint ar = tid >> 2, ac4 = tid & 3u;
  const uint br = tid >> 4, bc4 = tid & 15u;
  device const float4* Ap0 = (device const float4*)(Ap + ulong(ar) * lda) + ac4;
  device const float4* Bp0 = (device const float4*)(Bp + ulong(br) * ldb) + bc4;
  threadgroup float4* as_p = (threadgroup float4*)(As + ar * AS_LD + ac4 * 4u);
  threadgroup float4* bs_p = (threadgroup float4*)(Bs + br * BS_LD + bc4 * 4u);

  FastM8 C00(0), C01(0), C02(0), C03(0);
  FastM8 C10(0), C11(0), C12(0), C13(0);
  FastM8 C20(0), C21(0), C22(0), C23(0);
  FastM8 C30(0), C31(0), C32(0), C33(0);

  for (uint k = 0u; k < uint(p.K); k += 16u) {
    as_p[0] = Ap0[0]; as_p[32u * 5u] = Ap0[32u * lda4];
    bs_p[0] = Bp0[0]; bs_p[8u * 17u] = Bp0[8u * ldb4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 16u; kk += 8u) {
      FastM8 Ma0 = fast_ld_m8(a_sm +  0 * AS_LD + kk);
      FastM8 Ma1 = fast_ld_m8(a_sm +  8 * AS_LD + kk);
      FastM8 Ma2 = fast_ld_m8(a_sm + 16 * AS_LD + kk);
      FastM8 Ma3 = fast_ld_m8(a_sm + 24 * AS_LD + kk);
      FastM8 Mb0 = fast_ld_m8(b_sm + kk * BS_LD +  0);
      FastM8 Mb1 = fast_ld_m8(b_sm + kk * BS_LD +  8);
      FastM8 Mb2 = fast_ld_m8(b_sm + kk * BS_LD + 16);
      FastM8 Mb3 = fast_ld_m8(b_sm + kk * BS_LD + 24);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02); simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12); simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22); simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32); simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
    }
    Ap0 += 4;
    Bp0 += 16u * ldb4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  FAST_GEMM_EPILOGUE(Dp, ldd, sm, sn, fr, fc, p.use_c);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void fast_gemm_64x64_nt(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* D [[buffer(2)]],
    constant mlx::steel::SteelGemmParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint S_LD = 20u;
  threadgroup float As[64 * S_LD];
  threadgroup float Bs[64 * S_LD];
  const int ty = ((int)tgp.y << p.swizzle_log) + ((int)tgp.x & ((1 << p.swizzle_log) - 1));
  const int tx = (int)tgp.x >> p.swizzle_log;
  if (tx >= p.tiles_n || ty >= p.tiles_m) return;
  const uint m0 = uint(ty) * 64u, n0 = uint(tx) * 64u;
  const uint lda = uint(p.lda), ldb = uint(p.ldb), ldd = uint(p.ldd);
  device const float* Ap = A + p.batch_stride_a * (int64_t)tgp.z + ulong(m0) * lda;
  device const float* Bp = B + p.batch_stride_b * (int64_t)tgp.z + ulong(n0) * ldb;
  device float* Dp = D + p.batch_stride_d * (int64_t)tgp.z + ulong(m0) * ldd + n0;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 32u;
  threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
  threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

  const uint lda4 = lda >> 2, ldb4 = ldb >> 2;
  const uint r = tid >> 2, c4 = tid & 3u;
  device const float4* Ap0 = (device const float4*)(Ap + ulong(r) * lda) + c4;
  device const float4* Bp0 = (device const float4*)(Bp + ulong(r) * ldb) + c4;
  threadgroup float4* as_p = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
  threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

  FastM8 C00(0), C01(0), C02(0), C03(0);
  FastM8 C10(0), C11(0), C12(0), C13(0);
  FastM8 C20(0), C21(0), C22(0), C23(0);
  FastM8 C30(0), C31(0), C32(0), C33(0);

  for (uint k = 0u; k < uint(p.K); k += 16u) {
    as_p[0] = Ap0[0]; as_p[32u * 5u] = Ap0[32u * lda4];
    bs_p[0] = Bp0[0]; bs_p[32u * 5u] = Bp0[32u * ldb4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 16u; kk += 8u) {
      FastM8 Ma0 = fast_ld_m8(a_sm +  0 * S_LD + kk);
      FastM8 Ma1 = fast_ld_m8(a_sm +  8 * S_LD + kk);
      FastM8 Ma2 = fast_ld_m8(a_sm + 16 * S_LD + kk);
      FastM8 Ma3 = fast_ld_m8(a_sm + 24 * S_LD + kk);
      FastM8 Mb0 = fast_ld_m8_t(b_sm +  0 * S_LD + kk, S_LD);
      FastM8 Mb1 = fast_ld_m8_t(b_sm +  8 * S_LD + kk, S_LD);
      FastM8 Mb2 = fast_ld_m8_t(b_sm + 16 * S_LD + kk, S_LD);
      FastM8 Mb3 = fast_ld_m8_t(b_sm + 24 * S_LD + kk, S_LD);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02); simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12); simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22); simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32); simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
    }
    Ap0 += 4;
    Bp0 += 4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  FAST_GEMM_EPILOGUE(Dp, ldd, sm, sn, fr, fc, p.use_c);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void fast_gemm_64x64_tn(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* D [[buffer(2)]],
    constant mlx::steel::SteelGemmParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint AS_LD = 68u, BS_LD = 68u;
  threadgroup float As[16 * AS_LD];
  threadgroup float Bs[16 * BS_LD];
  const int ty = ((int)tgp.y << p.swizzle_log) + ((int)tgp.x & ((1 << p.swizzle_log) - 1));
  const int tx = (int)tgp.x >> p.swizzle_log;
  if (tx >= p.tiles_n || ty >= p.tiles_m) return;
  const uint m0 = uint(ty) * 64u, n0 = uint(tx) * 64u;
  const uint lda = uint(p.lda), ldb = uint(p.ldb), ldd = uint(p.ldd);
  device const float* Ap = A + p.batch_stride_a * (int64_t)tgp.z + m0;
  device const float* Bp = B + p.batch_stride_b * (int64_t)tgp.z + n0;
  device float* Dp = D + p.batch_stride_d * (int64_t)tgp.z + ulong(m0) * ldd + n0;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  const uint sm = (sg >> 1) * 32u, sn = (sg & 1u) * 32u;
  threadgroup const float* a_sm = As + fc * AS_LD + (sm + fr);
  threadgroup const float* b_sm = Bs + fr * BS_LD + (sn + fc);

  const uint lda4 = lda >> 2, ldb4 = ldb >> 2;
  const uint r = tid >> 4, c4 = tid & 15u;
  device const float4* Ap0 = (device const float4*)(Ap + ulong(r) * lda) + c4;
  device const float4* Bp0 = (device const float4*)(Bp + ulong(r) * ldb) + c4;
  threadgroup float4* as_p = (threadgroup float4*)(As + r * AS_LD + c4 * 4u);
  threadgroup float4* bs_p = (threadgroup float4*)(Bs + r * BS_LD + c4 * 4u);

  FastM8 C00(0), C01(0), C02(0), C03(0);
  FastM8 C10(0), C11(0), C12(0), C13(0);
  FastM8 C20(0), C21(0), C22(0), C23(0);
  FastM8 C30(0), C31(0), C32(0), C33(0);

  for (uint k = 0u; k < uint(p.K); k += 16u) {
    as_p[0] = Ap0[0]; as_p[8u * 17u] = Ap0[8u * lda4];
    bs_p[0] = Bp0[0]; bs_p[8u * 17u] = Bp0[8u * ldb4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 16u; kk += 8u) {
      FastM8 Ma0 = fast_ld_m8_t(a_sm + kk * AS_LD +  0, AS_LD);
      FastM8 Ma1 = fast_ld_m8_t(a_sm + kk * AS_LD +  8, AS_LD);
      FastM8 Ma2 = fast_ld_m8_t(a_sm + kk * AS_LD + 16, AS_LD);
      FastM8 Ma3 = fast_ld_m8_t(a_sm + kk * AS_LD + 24, AS_LD);
      FastM8 Mb0 = fast_ld_m8(b_sm + kk * BS_LD +  0);
      FastM8 Mb1 = fast_ld_m8(b_sm + kk * BS_LD +  8);
      FastM8 Mb2 = fast_ld_m8(b_sm + kk * BS_LD + 16);
      FastM8 Mb3 = fast_ld_m8(b_sm + kk * BS_LD + 24);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00); simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02); simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10); simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12); simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20); simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22); simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30); simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32); simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
    }
    Ap0 += 16u * lda4;
    Bp0 += 16u * ldb4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  FAST_GEMM_EPILOGUE(Dp, ldd, sm, sn, fr, fc, p.use_c);
}

#undef FAST_GEMM_EPILOGUE
