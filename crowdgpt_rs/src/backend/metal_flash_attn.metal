// Apple Silicon Metal FlashAttention (fp32, head_dim = 96, causal GQA).
//
// Forward attention (`mlx_flash_attn_fwd_d96`) is adapted from ml-explore/mlx
// (commit 4c6d207f4632606d12113efbb8cc4496fcf1b1c6), licensed under MIT:
//
//   MIT License
//   Copyright (c) 2023 Apple Inc.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Backward attention (`sdpa_vjp_prep`, `bwd_fused_p_64x64`, `bwd_fused_ds_64x64`,
// `bwd_nn_64x48`, `bwd_tn_64x48`, `sdpa_vjp_reduce_set`) uses fused-epilogue
// 64x64 / 64x48 direct-Morton simdgroup_matrix kernels with triangular skipping
// and runtime-parameterized block/sequence dimensions (zero per-shape recompile).

#include <metal_math>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#ifndef METAL_FUNC
#define METAL_FUNC static inline
#endif

#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

#pragma METAL internals : enable
namespace metal {
template <typename T>
struct flash_pointer_element {};
template <typename T>
struct flash_pointer_element<thread T*> { using type = remove_cv_t<T>; };
template <typename T>
struct flash_pointer_element<device T*> { using type = remove_cv_t<T>; };
template <typename T>
struct flash_pointer_element<constant T*> { using type = remove_cv_t<T>; };
template <typename T>
struct flash_pointer_element<threadgroup T*> { using type = remove_cv_t<T>; };
template <typename T>
using flash_pointer_element_t = typename flash_pointer_element<remove_cv_t<T>>::type;
}
#pragma METAL internals : disable

namespace mlx {
namespace steel {

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  METAL_FUNC constexpr operator value_type() const thread noexcept { return value; }
};
template <int val>
using Int = integral_constant<int, val>;

template <typename U>
struct Limits {
  static constexpr constant U finite_min = -metal::numeric_limits<U>::max();
};

template <
    typename T,
    short BROWS,
    short BCOLS,
    short kDstStrRow,
    short kDstStrCol,
    short reduction_dim,
    short tgp_size,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct BlockLoaderT {
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup T* dst;
  const device T* src;

  METAL_FUNC BlockLoaderT(
      const device T* src_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS * src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size * (thread_idx % TCOLS)),
        dst(dst_ + bi * kDstStrRow + bj * kDstStrCol),
        src(src_ + bi * src_ld + bj) {}

  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * kDstStrRow + j * kDstStrCol] = src[i * src_ld + j];
      }
    }
  }

  METAL_FUNC void next() thread { src += tile_stride; }
};

template <typename T, int kFragRows_, int kFragCols_>
struct BaseMMAFrag {};

template <typename T>
struct BaseMMAFrag<T, 8, 8> {
  STEEL_CONST int kFragRows = 8;
  STEEL_CONST int kFragCols = 8;
  STEEL_CONST int kElemsPerFrag = 2;
  STEEL_CONST int kElemRows = 1;
  STEEL_CONST int kElemCols = 2;
  typedef metal::simdgroup_matrix<T, 8, 8> mat_type;
  typedef metal::vec<T, 2> frag_type;
  template <typename U>
  using dtype_mat_t = typename metal::simdgroup_matrix<U, 8, 8>;
  template <typename U>
  using dtype_frag_t = typename metal::vec<U, 2>;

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

  template <typename DstPtrType, typename StrX, typename StrY>
  METAL_FUNC static constexpr void
  store(const thread frag_type& src, DstPtrType dst, StrX str_x, StrY str_y) {
    using U = metal::flash_pointer_element_t<DstPtrType>;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * str_x + j * str_y] = static_cast<U>(src[i * kElemCols + j]);
      }
    }
  }

  template <typename Atype, typename Btype, typename Ctype>
  METAL_FUNC static constexpr void mma(
      thread frag_type& D,
      thread dtype_frag_t<Atype>& A,
      thread dtype_frag_t<Btype>& B,
      thread dtype_frag_t<Ctype>& C) {
    mat_type D_mat;
    dtype_mat_t<Atype> A_mat;
    dtype_mat_t<Btype> B_mat;
    dtype_mat_t<Ctype> C_mat;
    reinterpret_cast<thread dtype_frag_t<Atype>&>(A_mat.thread_elements()) = A;
    reinterpret_cast<thread dtype_frag_t<Btype>&>(B_mat.thread_elements()) = B;
    reinterpret_cast<thread dtype_frag_t<Ctype>&>(C_mat.thread_elements()) = C;
    simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
    D = reinterpret_cast<thread frag_type&>(D_mat.thread_elements());
  }

  template <typename Op>
  METAL_FUNC static constexpr void row_reduce(
      thread const frag_type& inp_vals,
      thread T* reduced_vals) {
    T thr_reduce = Op::apply(inp_vals.x, inp_vals.y);
    T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
    qgr_reduce = Op::apply(thr_reduce, qgr_reduce);
    T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
    sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);
    reduced_vals[0] = Op::apply(reduced_vals[0], sgr_reduce);
  }

  template <typename Op>
  METAL_FUNC static constexpr void row_bin_op(
      thread frag_type& inp_vals,
      thread T* row_vals) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }
};

template <
    typename T,
    int kTileRows_,
    int kTileCols_,
    class MMAFrag_ = BaseMMAFrag<T, 8, 8>>
struct MMATile {
  using MMAFrag_t = MMAFrag_;
  using elem_type = T;
  STEEL_CONST int kFragRows = MMAFrag_t::kFragRows;
  STEEL_CONST int kFragCols = MMAFrag_t::kFragCols;
  STEEL_CONST int kElemsPerFrag = MMAFrag_t::kElemsPerFrag;
  STEEL_CONST int kTileRows = kTileRows_;
  STEEL_CONST int kTileCols = kTileCols_;
  STEEL_CONST int kNumFrags = kTileRows * kTileCols;
  STEEL_CONST int kElemsPerTile = kNumFrags * kElemsPerFrag;
  STEEL_CONST int kRowsPerThread = kTileRows * MMAFrag_t::kElemRows;
  typedef typename MMAFrag_t::frag_type frag_type;
  frag_type val_frags[kNumFrags];

  METAL_FUNC MMATile() thread {}

  METAL_FUNC constexpr void clear() thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j) thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC constexpr const thread frag_type& frag_at(const short i, const short j) const thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }

  template <typename Op>
  METAL_FUNC void row_reduce(thread T vals[kRowsPerThread]) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::template row_reduce<Op>(
            frag_at(i, j), &vals[i * MMAFrag_t::kElemRows]);
      }
    }
  }

  template <typename Op>
  METAL_FUNC void row_bin_op(thread T vals[kRowsPerThread]) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::template row_bin_op<Op>(
            frag_at(i, j), &vals[i * MMAFrag_t::kElemRows]);
      }
    }
  }

  template <typename U, int w_x, int w_y, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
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

  template <typename U, int w_x, int w_y>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        MMAFrag_t::store(
            frag_at(i, j),
            &(dst[(i * kFragRows) * w_x * ld + (j * kFragCols) * w_y]),
            ld,
            Int<1>{});
      }
    }
  }
};

template <
    typename Dtype, typename Atype, typename Btype, typename Ctype,
    int M, int N, int K,
    class MMAFragD, class MMAFragA, class MMAFragB, class MMAFragC>
METAL_FUNC void tile_matmad(
    thread MMATile<Dtype, M, N, MMAFragD>& D,
    thread MMATile<Atype, M, K, MMAFragA>& A,
    thread MMATile<Btype, K, N, MMAFragB>& B,
    thread MMATile<Ctype, M, N, MMAFragC>& C) {
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < M; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < N; ++n) {
      short m_serp = m;
      short n_serp = (m % 2) ? (N - 1 - n) : n;
      STEEL_PRAGMA_UNROLL
      for (short k = 0; k < K; ++k) {
        MMAFragD::mma(
            D.frag_at(m_serp, n_serp),
            A.frag_at(m_serp, k),
            B.frag_at(k, n_serp),
            C.frag_at(m_serp, n_serp));
      }
    }
  }
}

struct AttnParams {
  int B;
  int H;
  int D;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  int NQ;
  int NK;
  int NQ_aligned;
  int NK_aligned;
  int qL_rem;
  int kL_rem;
  int qL_off;
  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};
static_assert(sizeof(AttnParams) == 152, "AttnParams layout mismatch");

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};
struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x / y; }
};

template <typename T, int BQ, int BK, int BD, int BV, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void flash_attn_fwd(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    device float* lse [[buffer(4)]],
    const constant AttnParams* params [[buffer(5)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  ulong3 tidl{tid.x, tid.y, tid.z};
  Q += tidl.z * params->Q_strides[0] +
      tidl.y * params->Q_strides[1] +
      tidl.x * BQ * params->Q_strides[2];
  ulong kv_head_idx = ulong(int(tid.y) / params->gqa_factor);
  K += tidl.z * params->K_strides[0] + kv_head_idx * params->K_strides[1];
  V += tidl.z * params->V_strides[0] + kv_head_idx * params->V_strides[1];
  O += tidl.z * params->O_strides[0] +
      tidl.y * params->O_strides[1] +
      tidl.x * BQ * params->O_strides[2];
  lse += tidl.z * params->H * params->qL + tidl.y * params->qL + tidl.x * BQ;

  const int q_max = (int(tid.x) + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);
  const int kb_lim = min(params->NK, (q_max + BK - 1) / BK);
  const int kb_min_causal = q_min / BK;

  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BV + padV;
  constexpr short tgp_mem_0 = (BK + padK) * BD;
  constexpr short tgp_mem_1 = BK * (BV + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;

  threadgroup T KV_smem[tgp_mem_s];
  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = KV_smem;

  using KBlockLoader = BlockLoaderT<T, BK, BD, 1, LDK_tgp, 0, WM * WN * 32>;
  using VBlockLoader = BlockLoaderT<T, BK, BV, LDV_tgp, 1, 0, WM * WN * 32>;
  KBlockLoader loader_k(K, int(params->K_strides[2]), Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(V, int(params->V_strides[2]), Vs, simd_group_id, simd_lane_id);

  const float scale = params->scale * M_LOG2E_F;
  constexpr short kFragSize = 8;
  using MMAFrag_t = BaseMMAFrag<float, kFragSize, kFragSize>;
  constexpr int TQ = BQ / (WM * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;
  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;
  constexpr int TVh = BV / (kFragSize * WN);
  constexpr int BVh = BV / WN;
  static_assert(TQ == 1 && WN == 2, "Expected TQ=1, WN=2 for D=96");

  MMATile<float, 1, TK, MMAFrag_t> Ktile;
  MMATile<float, TQ, TK, MMAFrag_t> Stile;
  MMATile<float, 1, 1, MMAFrag_t> Vtile;
  MMATile<float, TQ, TVh, MMAFrag_t> Otile;
  MMATile<float, 1, 1, MMAFrag_t> Qtiles[TDh];
  Otile.clear();

  const short2 simd_coord = MMAFrag_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short row_group = simd_group_id / WN;
  const short d_half = simd_group_id % WN;
  const short tm = kFragSize * TQ * row_group;
  const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  // Keep Q slice resident in registers across all K/V blocks.
  STEEL_PRAGMA_UNROLL
  for (short dd = 0; dd < TDh; dd++) {
    const device T* q_src = Q + (tm + sm) * params->Q_strides[2] +
        d_half * BDh + dd * kFragSize + sn;
    MMAFrag_t::load(
        Qtiles[dd].frag_at(0, 0), q_src, params->Q_strides[2], Int<1>{});
  }

  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  float max_score[kRowsPT];
  float sum_score[kRowsPT] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<float>::finite_min;
  }

  for (int kb = 0; kb < kb_lim; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_k.load_unsafe();
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDh; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(&Ks[Ks_offset + dd * Ks_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
    }

    // Exchange partial QK dot products between the two D-halves via KV_smem.
    constexpr int s_xchg_stride = decltype(Stile)::kElemsPerTile * 32;
    constexpr int s_xchg_size = WM * WN * s_xchg_stride;
    static_assert(s_xchg_size <= tgp_mem_s, "Score exchange exceeds KV_smem");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s_xchg = KV_smem;
    threadgroup float* slot = s_xchg + (row_group * WN + d_half) * s_xchg_stride;
    const short base = short(simd_lane_id) * decltype(Stile)::kElemsPerTile;
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      slot[base + ii] = Stile.elems()[ii];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* peer =
        s_xchg + (row_group * WN + 1 - d_half) * s_xchg_stride;
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] += peer[base + ii];
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

    if (kb >= kb_min_causal) {
      using stile_t = decltype(Stile);
      constexpr float neg_inf = Limits<float>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        const int row_pos =
            int(tid.x) * BQ + params->qL_off + tm + sm + (i * stile_t::kFragRows);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if (row_pos < (col_pos + jj)) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_v.load_unsafe();

    float new_max[kRowsPT];
    float factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    float sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<SumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }
    Otile.template row_bin_op<MulOp>(factor);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TVh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short kk = ik * kFragSize;
          const short dd = id * kFragSize;
          Vtile.template load<T, 1, 1, LDV_tgp, 1>(&Vs[Vs_offset + kk * LDV_tgp + dd]);
          MMAFrag_t::mma(
              Otile.frag_at(iq, id),
              Stile.frag_at(iq, ik),
              Vtile.frag_at(0, 0),
              Otile.frag_at(iq, id));
        }
      }
    }
    loader_k.next();
    loader_v.next();
  }

  Otile.template row_bin_op<DivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);
  if (sn == 0 && d_half == 0) {
    using stile_t = decltype(Stile);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const short r = tm + sm + i * stile_t::kFragRows;
      lse[r] = M_LN2_F * (max_score[i] + metal::log2(sum_score[i]));
    }
  }
  O += (tm + sm) * params->O_strides[2] + d_half * BVh + sn;
  Otile.template store<T, 1, 1>(O, int(params->O_strides[2]));
}

} // namespace steel
} // namespace mlx

template [[host_name("mlx_flash_attn_fwd_d96")]] [[kernel]]
decltype(mlx::steel::flash_attn_fwd<float, 32, 16, 96, 96, 4, 2>)
    mlx::steel::flash_attn_fwd<float, 32, 16, 96, 96, 4, 2>;

// ============================================================================
// Fused-epilogue FlashAttention backward (bwd_v4, head_dim = 96, bl % 64 == 0)
// ============================================================================

typedef simdgroup_matrix<float, 8, 8> M8;
constant constexpr float FA_LOG2E = 1.4426950408889634f;
constant constexpr uint FA_D = 96u;
constant constexpr uint FA_D4 = FA_D / 4u;

inline M8 fa_ld_m8(threadgroup const float* base, uint off) {
  M8 m;
  float2 v = *(threadgroup const float2*)(base + off);
  m.thread_elements()[0] = v.x;
  m.thread_elements()[1] = v.y;
  return m;
}
inline M8 fa_ld_m8_t(threadgroup const float* base, uint off, uint ld) {
  M8 m;
  m.thread_elements()[0] = base[off];
  m.thread_elements()[1] = base[off + ld];
  return m;
}
inline float2 fa_ld_dev2(device const float* p) { return *(device const float2*)p; }
inline void   fa_st_dev2(device float* p, float2 v) { *(device float2*)p = v; }

struct VjpPrepParams {
  uint H;
  uint T;
};
static_assert(sizeof(VjpPrepParams) == 8, "VjpPrepParams layout mismatch");

[[max_total_threads_per_threadgroup(256)]]
kernel void sdpa_vjp_prep_d96(
    device const float* o [[buffer(0)]],
    device const float* do_in [[buffer(1)]],
    device float* g_out [[buffer(2)]],
    device float* delta_out [[buffer(3)]],
    constant VjpPrepParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  uint sg = tid / 32u, lane = tid % 32u;
  uint t = tg.x * 8u + sg, h = tg.y, b = tg.z;
  if (t >= p.T) return;
  ulong in_off = (ulong(b * p.T + t) * p.H + h) * FA_D;
  ulong out_off = (ulong(b * p.H + h) * p.T + t) * FA_D;
  float4 d4 = (lane < FA_D4) ? ((device const float4*)(do_in + in_off))[lane] : float4(0.0f);
  float4 o4 = (lane < FA_D4) ? ((device const float4*)(o + in_off))[lane] : float4(0.0f);
  float s = simd_sum(dot(d4, o4));
  if (lane < FA_D4) ((device float4*)(g_out + out_off))[lane] = d4;
  if (lane == 0u) delta_out[ulong(b * p.H + h) * p.T + t] = s;
}

struct BwdV4Params {
  uint bl;
  uint t_len;
  uint g_rep;
  uint i0;
  uint j0;
  uint g0_kv;
  uint is_diag;
  uint add_out;
  float scale;
  uint _pad;
};
static_assert(sizeof(BwdV4Params) == 40, "BwdV4Params layout mismatch");

[[max_total_threads_per_threadgroup(128)]]
kernel void bwd_fused_p_64x64(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* lse [[buffer(2)]],
    device float* P_out [[buffer(3)]],
    constant BwdV4Params& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  constexpr uint S_LD = 20u;
  threadgroup float As[64 * S_LD];
  threadgroup float Bs[64 * S_LD];

  const uint bl = p.bl;
  const uint m0 = tgp.y * 64u, n0 = tgp.x * 64u, bh = tgp.z;
  const uint bh_abs = p.g0_kv * p.g_rep + bh;
  const uint kv_abs = p.g0_kv + bh / p.g_rep;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  uint sm = (sg >> 1) * 32u;
  uint sn = (sg & 1)  * 32u;

  device float* Dp = P_out + ulong(bh) * (ulong(bl) * bl)
      + ulong(m0 + sm + fr) * bl + (n0 + sn + fc);

  if (p.is_diag && n0 >= m0 + 64u) {
    float2 z = float2(0.0f);
    fa_st_dev2(Dp +  0 * bl +  0, z); fa_st_dev2(Dp +  0 * bl +  8, z); fa_st_dev2(Dp +  0 * bl + 16, z); fa_st_dev2(Dp +  0 * bl + 24, z);
    fa_st_dev2(Dp +  8 * bl +  0, z); fa_st_dev2(Dp +  8 * bl +  8, z); fa_st_dev2(Dp +  8 * bl + 16, z); fa_st_dev2(Dp +  8 * bl + 24, z);
    fa_st_dev2(Dp + 16 * bl +  0, z); fa_st_dev2(Dp + 16 * bl +  8, z); fa_st_dev2(Dp + 16 * bl + 16, z); fa_st_dev2(Dp + 16 * bl + 24, z);
    fa_st_dev2(Dp + 24 * bl +  0, z); fa_st_dev2(Dp + 24 * bl +  8, z); fa_st_dev2(Dp + 24 * bl + 16, z); fa_st_dev2(Dp + 24 * bl + 24, z);
    return;
  }

  device const float* Ap = Q + ulong(bh_abs) * (ulong(p.t_len) * FA_D) + ulong(p.i0 + m0) * FA_D;
  device const float* Bp = K + ulong(kv_abs) * (ulong(p.t_len) * FA_D) + ulong(p.j0 + n0) * FA_D;

  threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
  threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

  uint r = tid >> 2, c4 = tid & 3u;
  device const float4* Ap0 = (device const float4*)(Ap + r * FA_D) + c4;
  device const float4* Bp0 = (device const float4*)(Bp + r * FA_D) + c4;
  threadgroup float4* as_p0 = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
  threadgroup float4* bs_p0 = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

  M8 C00(0), C01(0), C02(0), C03(0);
  M8 C10(0), C11(0), C12(0), C13(0);
  M8 C20(0), C21(0), C22(0), C23(0);
  M8 C30(0), C31(0), C32(0), C33(0);

  for (uint k = 0; k < FA_D; k += 16u) {
    as_p0[0] = Ap0[0]; as_p0[32u * (S_LD / 4u)] = Ap0[32u * (FA_D / 4u)];
    bs_p0[0] = Bp0[0]; bs_p0[32u * (S_LD / 4u)] = Bp0[32u * (FA_D / 4u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < 16u; kk += 8u) {
      M8 Ma0 = fa_ld_m8(a_sm,  0 * S_LD + kk);
      M8 Ma1 = fa_ld_m8(a_sm,  8 * S_LD + kk);
      M8 Ma2 = fa_ld_m8(a_sm, 16 * S_LD + kk);
      M8 Ma3 = fa_ld_m8(a_sm, 24 * S_LD + kk);
      M8 Mb0 = fa_ld_m8_t(b_sm,  0 * S_LD + kk, S_LD);
      M8 Mb1 = fa_ld_m8_t(b_sm,  8 * S_LD + kk, S_LD);
      M8 Mb2 = fa_ld_m8_t(b_sm, 16 * S_LD + kk, S_LD);
      M8 Mb3 = fa_ld_m8_t(b_sm, 24 * S_LD + kk, S_LD);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00);
      simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02);
      simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10);
      simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12);
      simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20);
      simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22);
      simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30);
      simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32);
      simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
    }
    Ap0 += 4;
    Bp0 += 4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ulong lbase = ulong(bh_abs) * p.t_len + p.i0 + m0 + sm + fr;
  float s_l2e = p.scale * FA_LOG2E;
  float nl0 = -lse[lbase +  0] * FA_LOG2E;
  float nl1 = -lse[lbase +  8] * FA_LOG2E;
  float nl2 = -lse[lbase + 16] * FA_LOG2E;
  float nl3 = -lse[lbase + 24] * FA_LOG2E;

  if (!p.is_diag || (n0 + 64u <= m0)) {
    #define ST_P(C, ro, co, nl) { \
      float2 v = float2(C.thread_elements()[0], C.thread_elements()[1]); \
      fa_st_dev2(Dp + (ro) * bl + (co), exp2(fma(v, s_l2e, nl))); \
    }
    ST_P(C00,  0,  0, nl0); ST_P(C01,  0,  8, nl0); ST_P(C02,  0, 16, nl0); ST_P(C03,  0, 24, nl0);
    ST_P(C10,  8,  0, nl1); ST_P(C11,  8,  8, nl1); ST_P(C12,  8, 16, nl1); ST_P(C13,  8, 24, nl1);
    ST_P(C20, 16,  0, nl2); ST_P(C21, 16,  8, nl2); ST_P(C22, 16, 16, nl2); ST_P(C23, 16, 24, nl2);
    ST_P(C30, 24,  0, nl3); ST_P(C31, 24,  8, nl3); ST_P(C32, 24, 16, nl3); ST_P(C33, 24, 24, nl3);
    #undef ST_P
  } else {
    int q0 = int(m0 + sm + fr);
    int c0 = int(n0 + sn + fc);
    #define ST_PM(C, ro, co, nl) { \
      float2 v = exp2(fma(float2(C.thread_elements()[0], C.thread_elements()[1]), s_l2e, nl)); \
      int qr = q0 + (ro), kc = c0 + (co); \
      if (kc     > qr) v.x = 0.0f; \
      if (kc + 1 > qr) v.y = 0.0f; \
      fa_st_dev2(Dp + (ro) * bl + (co), v); \
    }
    ST_PM(C00,  0,  0, nl0); ST_PM(C01,  0,  8, nl0); ST_PM(C02,  0, 16, nl0); ST_PM(C03,  0, 24, nl0);
    ST_PM(C10,  8,  0, nl1); ST_PM(C11,  8,  8, nl1); ST_PM(C12,  8, 16, nl1); ST_PM(C13,  8, 24, nl1);
    ST_PM(C20, 16,  0, nl2); ST_PM(C21, 16,  8, nl2); ST_PM(C22, 16, 16, nl2); ST_PM(C23, 16, 24, nl2);
    ST_PM(C30, 24,  0, nl3); ST_PM(C31, 24,  8, nl3); ST_PM(C32, 24, 16, nl3); ST_PM(C33, 24, 24, nl3);
    #undef ST_PM
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void bwd_fused_ds_64x64(
    device const float* dO [[buffer(0)]],
    device const float* V [[buffer(1)]],
    device const float* P_in [[buffer(2)]],
    device const float* delta [[buffer(3)]],
    device float* dS_out [[buffer(4)]],
    constant BwdV4Params& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  constexpr uint S_LD = 20u;
  threadgroup float As[64 * S_LD];
  threadgroup float Bs[64 * S_LD];

  const uint bl = p.bl;
  const uint m0 = tgp.y * 64u, n0 = tgp.x * 64u, bh = tgp.z;
  const uint bh_abs = p.g0_kv * p.g_rep + bh;
  const uint kv_abs = p.g0_kv + bh / p.g_rep;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  uint sm = (sg >> 1) * 32u;
  uint sn = (sg & 1)  * 32u;

  ulong out_off = ulong(bh) * (ulong(bl) * bl) + ulong(m0 + sm + fr) * bl + (n0 + sn + fc);
  device const float* Pp = P_in + out_off;
  device float*       Dp = dS_out + out_off;

  if (p.is_diag && n0 >= m0 + 64u) {
    float2 z = float2(0.0f);
    fa_st_dev2(Dp +  0 * bl +  0, z); fa_st_dev2(Dp +  0 * bl +  8, z); fa_st_dev2(Dp +  0 * bl + 16, z); fa_st_dev2(Dp +  0 * bl + 24, z);
    fa_st_dev2(Dp +  8 * bl +  0, z); fa_st_dev2(Dp +  8 * bl +  8, z); fa_st_dev2(Dp +  8 * bl + 16, z); fa_st_dev2(Dp +  8 * bl + 24, z);
    fa_st_dev2(Dp + 16 * bl +  0, z); fa_st_dev2(Dp + 16 * bl +  8, z); fa_st_dev2(Dp + 16 * bl + 16, z); fa_st_dev2(Dp + 16 * bl + 24, z);
    fa_st_dev2(Dp + 24 * bl +  0, z); fa_st_dev2(Dp + 24 * bl +  8, z); fa_st_dev2(Dp + 24 * bl + 16, z); fa_st_dev2(Dp + 24 * bl + 24, z);
    return;
  }

  device const float* Ap = dO + ulong(bh_abs) * (ulong(p.t_len) * FA_D) + ulong(p.i0 + m0) * FA_D;
  device const float* Bp = V  + ulong(kv_abs) * (ulong(p.t_len) * FA_D) + ulong(p.j0 + n0) * FA_D;

  threadgroup const float* a_sm = As + (sm + fr) * S_LD + fc;
  threadgroup const float* b_sm = Bs + (sn + fc) * S_LD + fr;

  uint r = tid >> 2, c4 = tid & 3u;
  device const float4* Ap0 = (device const float4*)(Ap + r * FA_D) + c4;
  device const float4* Bp0 = (device const float4*)(Bp + r * FA_D) + c4;
  threadgroup float4* as_p0 = (threadgroup float4*)(As + r * S_LD + c4 * 4u);
  threadgroup float4* bs_p0 = (threadgroup float4*)(Bs + r * S_LD + c4 * 4u);

  M8 C00(0), C01(0), C02(0), C03(0);
  M8 C10(0), C11(0), C12(0), C13(0);
  M8 C20(0), C21(0), C22(0), C23(0);
  M8 C30(0), C31(0), C32(0), C33(0);

  for (uint k = 0; k < FA_D; k += 16u) {
    as_p0[0] = Ap0[0]; as_p0[32u * (S_LD / 4u)] = Ap0[32u * (FA_D / 4u)];
    bs_p0[0] = Bp0[0]; bs_p0[32u * (S_LD / 4u)] = Bp0[32u * (FA_D / 4u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < 16u; kk += 8u) {
      M8 Ma0 = fa_ld_m8(a_sm,  0 * S_LD + kk);
      M8 Ma1 = fa_ld_m8(a_sm,  8 * S_LD + kk);
      M8 Ma2 = fa_ld_m8(a_sm, 16 * S_LD + kk);
      M8 Ma3 = fa_ld_m8(a_sm, 24 * S_LD + kk);
      M8 Mb0 = fa_ld_m8_t(b_sm,  0 * S_LD + kk, S_LD);
      M8 Mb1 = fa_ld_m8_t(b_sm,  8 * S_LD + kk, S_LD);
      M8 Mb2 = fa_ld_m8_t(b_sm, 16 * S_LD + kk, S_LD);
      M8 Mb3 = fa_ld_m8_t(b_sm, 24 * S_LD + kk, S_LD);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00);
      simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02);
      simdgroup_multiply_accumulate(C03, Ma0, Mb3, C03);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10);
      simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12);
      simdgroup_multiply_accumulate(C13, Ma1, Mb3, C13);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20);
      simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22);
      simdgroup_multiply_accumulate(C23, Ma2, Mb3, C23);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30);
      simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32);
      simdgroup_multiply_accumulate(C33, Ma3, Mb3, C33);
    }
    Ap0 += 4;
    Bp0 += 4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ulong dbase = ulong(bh_abs) * p.t_len + p.i0 + m0 + sm + fr;
  float sc = p.scale;
  #define DO_ROW(C0, C1, C2, C3, ro) { \
    float dl = delta[dbase + (ro)]; \
    float2 p0 = fa_ld_dev2(Pp + (ro) * bl +  0), p1 = fa_ld_dev2(Pp + (ro) * bl +  8); \
    float2 p2 = fa_ld_dev2(Pp + (ro) * bl + 16), p3 = fa_ld_dev2(Pp + (ro) * bl + 24); \
    fa_st_dev2(Dp + (ro) * bl +  0, p0 * (float2(C0.thread_elements()[0], C0.thread_elements()[1]) - dl) * sc); \
    fa_st_dev2(Dp + (ro) * bl +  8, p1 * (float2(C1.thread_elements()[0], C1.thread_elements()[1]) - dl) * sc); \
    fa_st_dev2(Dp + (ro) * bl + 16, p2 * (float2(C2.thread_elements()[0], C2.thread_elements()[1]) - dl) * sc); \
    fa_st_dev2(Dp + (ro) * bl + 24, p3 * (float2(C3.thread_elements()[0], C3.thread_elements()[1]) - dl) * sc); \
  }
  DO_ROW(C00, C01, C02, C03,  0);
  DO_ROW(C10, C11, C12, C13,  8);
  DO_ROW(C20, C21, C22, C23, 16);
  DO_ROW(C30, C31, C32, C33, 24);
  #undef DO_ROW
}

[[max_total_threads_per_threadgroup(128)]]
kernel void bwd_tn_64x48(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant BwdV4Params& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  constexpr uint AS_LD = 20u, BS_LD = 52u;
  threadgroup float As[64 * AS_LD];
  threadgroup float Bs[16 * BS_LD];

  const uint bl = p.bl;
  const uint m0 = tgp.y * 64u, n0 = tgp.x * 48u, bh = tgp.z;
  const uint bh_abs = p.g0_kv * p.g_rep + bh;
  const uint k_start = p.is_diag ? m0 : 0u;

  device const float* Ap = A + ulong(bh) * (ulong(bl) * bl) + ulong(k_start) * bl + m0;
  device const float* Bp = B + ulong(bh_abs) * (ulong(p.t_len) * FA_D) + ulong(p.i0 + k_start) * FA_D + n0;
  device float*       Dp = Out + ulong(bh) * (ulong(bl) * FA_D) + ulong(m0) * FA_D + n0;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  uint sm = (sg >> 1) * 32u;
  uint sn = (sg & 1)  * 24u;

  threadgroup const float* a_sm = As + (sm + fr) * AS_LD + fc;
  threadgroup const float* b_sm = Bs + fr * BS_LD + (sn + fc);

  uint a_r = tid >> 3, a_c4 = tid & 7u;
  device const float4* Ap0 = (device const float4*)(Ap + a_r * bl) + a_c4;
  device const float4* Bp0 = (device const float4*)(Bp + a_r * FA_D) + a_c4;
  uint as_off0 = (a_c4 * 4u) * AS_LD + a_r;
  uint as_off1 = ((a_c4 + 8u) * 4u) * AS_LD + a_r;
  threadgroup float4* bs_p0 = (threadgroup float4*)(Bs + a_r * BS_LD + a_c4 * 4u);
  threadgroup float4* bs_p1 = (threadgroup float4*)(Bs + a_r * BS_LD + (a_c4 + 8u) * 4u);

  M8 C00(0), C01(0), C02(0);
  M8 C10(0), C11(0), C12(0);
  M8 C20(0), C21(0), C22(0);
  M8 C30(0), C31(0), C32(0);

  const uint a_step = (16u * bl) / 4u;
  const uint b_step = (16u * FA_D) / 4u;

  for (uint k = k_start; k < bl; k += 16u) {
    float4 a0 = Ap0[0];
    float4 a1 = Ap0[8];
    float4 b0 = Bp0[0];
    float4 b1 = (a_c4 < 4u) ? Bp0[8] : float4(0.0f);
    As[as_off0 + 0 * AS_LD] = a0.x; As[as_off0 + 1 * AS_LD] = a0.y;
    As[as_off0 + 2 * AS_LD] = a0.z; As[as_off0 + 3 * AS_LD] = a0.w;
    As[as_off1 + 0 * AS_LD] = a1.x; As[as_off1 + 1 * AS_LD] = a1.y;
    As[as_off1 + 2 * AS_LD] = a1.z; As[as_off1 + 3 * AS_LD] = a1.w;
    *bs_p0 = b0;
    if (a_c4 < 4u) *bs_p1 = b1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < 16u; kk += 8u) {
      M8 Ma0 = fa_ld_m8(a_sm,  0 * AS_LD + kk);
      M8 Ma1 = fa_ld_m8(a_sm,  8 * AS_LD + kk);
      M8 Ma2 = fa_ld_m8(a_sm, 16 * AS_LD + kk);
      M8 Ma3 = fa_ld_m8(a_sm, 24 * AS_LD + kk);
      M8 Mb0 = fa_ld_m8(b_sm, kk * BS_LD +  0);
      M8 Mb1 = fa_ld_m8(b_sm, kk * BS_LD +  8);
      M8 Mb2 = fa_ld_m8(b_sm, kk * BS_LD + 16);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00);
      simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10);
      simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20);
      simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30);
      simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32);
    }
    Ap0 += a_step;
    Bp0 += b_step;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* dp = Dp + (sm + fr) * FA_D + sn + fc;
  if (p.add_out) {
    float2 t00 = fa_ld_dev2(dp +  0 * FA_D +  0), t01 = fa_ld_dev2(dp +  0 * FA_D +  8), t02 = fa_ld_dev2(dp +  0 * FA_D + 16);
    float2 t10 = fa_ld_dev2(dp +  8 * FA_D +  0), t11 = fa_ld_dev2(dp +  8 * FA_D +  8), t12 = fa_ld_dev2(dp +  8 * FA_D + 16);
    float2 t20 = fa_ld_dev2(dp + 16 * FA_D +  0), t21 = fa_ld_dev2(dp + 16 * FA_D +  8), t22 = fa_ld_dev2(dp + 16 * FA_D + 16);
    float2 t30 = fa_ld_dev2(dp + 24 * FA_D +  0), t31 = fa_ld_dev2(dp + 24 * FA_D +  8), t32 = fa_ld_dev2(dp + 24 * FA_D + 16);
    fa_st_dev2(dp +  0 * FA_D +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1]) + t00);
    fa_st_dev2(dp +  0 * FA_D +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1]) + t01);
    fa_st_dev2(dp +  0 * FA_D + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1]) + t02);
    fa_st_dev2(dp +  8 * FA_D +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1]) + t10);
    fa_st_dev2(dp +  8 * FA_D +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1]) + t11);
    fa_st_dev2(dp +  8 * FA_D + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1]) + t12);
    fa_st_dev2(dp + 16 * FA_D +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1]) + t20);
    fa_st_dev2(dp + 16 * FA_D +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1]) + t21);
    fa_st_dev2(dp + 16 * FA_D + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1]) + t22);
    fa_st_dev2(dp + 24 * FA_D +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1]) + t30);
    fa_st_dev2(dp + 24 * FA_D +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1]) + t31);
    fa_st_dev2(dp + 24 * FA_D + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1]) + t32);
  } else {
    fa_st_dev2(dp +  0 * FA_D +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1]));
    fa_st_dev2(dp +  0 * FA_D +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1]));
    fa_st_dev2(dp +  0 * FA_D + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1]));
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void bwd_nn_64x48(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant BwdV4Params& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  constexpr uint AS_LD = 36u, BS_LD = 52u;
  threadgroup float As[64 * AS_LD];
  threadgroup float Bs[32 * BS_LD];

  const uint bl = p.bl;
  const uint m0 = tgp.y * 64u, n0 = tgp.x * 48u, bh = tgp.z;
  const uint bh_abs = p.g0_kv * p.g_rep + bh;
  const uint kv_abs = p.g0_kv + bh / p.g_rep;
  const uint k_end = p.is_diag ? (m0 + 64u) : bl;

  device const float* Ap = A + ulong(bh) * (ulong(bl) * bl) + ulong(m0) * bl;
  device const float* Bp = B + ulong(kv_abs) * (ulong(p.t_len) * FA_D) + ulong(p.j0) * FA_D + n0;
  device float*       Dp = Out + ulong(bh_abs) * (ulong(p.t_len) * FA_D) + ulong(p.i0 + m0) * FA_D + n0;

  ushort qid = lane >> 2;
  ushort fr = (qid & 4) + ((lane >> 1) & 3);
  ushort fc = ((qid & 2) << 1) + ((lane & 1) << 1);
  uint sm = (sg >> 1) * 32u;
  uint sn = (sg & 1)  * 24u;

  threadgroup const float* a_sm = As + (sm + fr) * AS_LD + fc;
  threadgroup const float* b_sm = Bs + fr * BS_LD + (sn + fc);

  uint a_r = tid >> 3, a_c4 = tid & 7u;
  uint b_r = tid >> 2, b_c4 = tid & 3u;
  device const float4* Ap0 = (device const float4*)(Ap + a_r * bl) + a_c4;
  device const float4* Bp0 = (device const float4*)(Bp + b_r * FA_D) + b_c4;
  threadgroup float4* as_p0 = (threadgroup float4*)(As + a_r * AS_LD + a_c4 * 4u);
  threadgroup float4* bs_p0 = (threadgroup float4*)(Bs + b_r * BS_LD + b_c4 * 4u);

  M8 C00(0), C01(0), C02(0);
  M8 C10(0), C11(0), C12(0);
  M8 C20(0), C21(0), C22(0);
  M8 C30(0), C31(0), C32(0);

  const uint bl4 = bl / 4u;
  for (uint k = 0; k < k_end; k += 32u) {
    as_p0[ 0 * (AS_LD / 4u)] = Ap0[ 0 * bl4];
    as_p0[16 * (AS_LD / 4u)] = Ap0[16 * bl4];
    as_p0[32 * (AS_LD / 4u)] = Ap0[32 * bl4];
    as_p0[48 * (AS_LD / 4u)] = Ap0[48 * bl4];
    bs_p0[0] = Bp0[0];
    bs_p0[4] = Bp0[4];
    bs_p0[8] = Bp0[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < 32u; kk += 8u) {
      M8 Ma0 = fa_ld_m8(a_sm,  0 * AS_LD + kk);
      M8 Ma1 = fa_ld_m8(a_sm,  8 * AS_LD + kk);
      M8 Ma2 = fa_ld_m8(a_sm, 16 * AS_LD + kk);
      M8 Ma3 = fa_ld_m8(a_sm, 24 * AS_LD + kk);
      M8 Mb0 = fa_ld_m8(b_sm, kk * BS_LD +  0);
      M8 Mb1 = fa_ld_m8(b_sm, kk * BS_LD +  8);
      M8 Mb2 = fa_ld_m8(b_sm, kk * BS_LD + 16);
      simdgroup_multiply_accumulate(C00, Ma0, Mb0, C00);
      simdgroup_multiply_accumulate(C01, Ma0, Mb1, C01);
      simdgroup_multiply_accumulate(C02, Ma0, Mb2, C02);
      simdgroup_multiply_accumulate(C10, Ma1, Mb0, C10);
      simdgroup_multiply_accumulate(C11, Ma1, Mb1, C11);
      simdgroup_multiply_accumulate(C12, Ma1, Mb2, C12);
      simdgroup_multiply_accumulate(C20, Ma2, Mb0, C20);
      simdgroup_multiply_accumulate(C21, Ma2, Mb1, C21);
      simdgroup_multiply_accumulate(C22, Ma2, Mb2, C22);
      simdgroup_multiply_accumulate(C30, Ma3, Mb0, C30);
      simdgroup_multiply_accumulate(C31, Ma3, Mb1, C31);
      simdgroup_multiply_accumulate(C32, Ma3, Mb2, C32);
    }
    Ap0 += 8;
    Bp0 += (32u * FA_D) / 4u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* dp = Dp + (sm + fr) * FA_D + sn + fc;
  if (p.add_out) {
    float2 t00 = fa_ld_dev2(dp +  0 * FA_D +  0), t01 = fa_ld_dev2(dp +  0 * FA_D +  8), t02 = fa_ld_dev2(dp +  0 * FA_D + 16);
    float2 t10 = fa_ld_dev2(dp +  8 * FA_D +  0), t11 = fa_ld_dev2(dp +  8 * FA_D +  8), t12 = fa_ld_dev2(dp +  8 * FA_D + 16);
    float2 t20 = fa_ld_dev2(dp + 16 * FA_D +  0), t21 = fa_ld_dev2(dp + 16 * FA_D +  8), t22 = fa_ld_dev2(dp + 16 * FA_D + 16);
    float2 t30 = fa_ld_dev2(dp + 24 * FA_D +  0), t31 = fa_ld_dev2(dp + 24 * FA_D +  8), t32 = fa_ld_dev2(dp + 24 * FA_D + 16);
    fa_st_dev2(dp +  0 * FA_D +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1]) + t00);
    fa_st_dev2(dp +  0 * FA_D +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1]) + t01);
    fa_st_dev2(dp +  0 * FA_D + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1]) + t02);
    fa_st_dev2(dp +  8 * FA_D +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1]) + t10);
    fa_st_dev2(dp +  8 * FA_D +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1]) + t11);
    fa_st_dev2(dp +  8 * FA_D + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1]) + t12);
    fa_st_dev2(dp + 16 * FA_D +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1]) + t20);
    fa_st_dev2(dp + 16 * FA_D +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1]) + t21);
    fa_st_dev2(dp + 16 * FA_D + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1]) + t22);
    fa_st_dev2(dp + 24 * FA_D +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1]) + t30);
    fa_st_dev2(dp + 24 * FA_D +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1]) + t31);
    fa_st_dev2(dp + 24 * FA_D + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1]) + t32);
  } else {
    fa_st_dev2(dp +  0 * FA_D +  0, float2(C00.thread_elements()[0], C00.thread_elements()[1]));
    fa_st_dev2(dp +  0 * FA_D +  8, float2(C01.thread_elements()[0], C01.thread_elements()[1]));
    fa_st_dev2(dp +  0 * FA_D + 16, float2(C02.thread_elements()[0], C02.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D +  0, float2(C10.thread_elements()[0], C10.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D +  8, float2(C11.thread_elements()[0], C11.thread_elements()[1]));
    fa_st_dev2(dp +  8 * FA_D + 16, float2(C12.thread_elements()[0], C12.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D +  0, float2(C20.thread_elements()[0], C20.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D +  8, float2(C21.thread_elements()[0], C21.thread_elements()[1]));
    fa_st_dev2(dp + 16 * FA_D + 16, float2(C22.thread_elements()[0], C22.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D +  0, float2(C30.thread_elements()[0], C30.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D +  8, float2(C31.thread_elements()[0], C31.thread_elements()[1]));
    fa_st_dev2(dp + 24 * FA_D + 16, float2(C32.thread_elements()[0], C32.thread_elements()[1]));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void sdpa_vjp_reduce_set_d96(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant BwdV4Params& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
  uint c = gid.x;
  uint row = gid.y;
  uint kv_local = gid.z;
  if (c >= FA_D || row >= p.bl) return;
  ulong sbase = ulong(kv_local) * p.g_rep * p.bl * FA_D;
  float sum = 0.0f;
  for (uint g = 0; g < p.g_rep; ++g) {
    ulong si = sbase + (ulong(g) * p.bl + row) * FA_D + c;
    sum += src[si];
  }
  ulong ai = (ulong(p.g0_kv + kv_local) * p.t_len + p.j0 + row) * FA_D + c;
  out[ai] = sum;
}
