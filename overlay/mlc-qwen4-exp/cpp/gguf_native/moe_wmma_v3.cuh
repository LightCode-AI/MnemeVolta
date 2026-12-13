// SPDX-License-Identifier: Apache-2.0
// Private extension: include inside mlc::llm::gguf_native, after the anonymous
// namespace in moe_wmma_v2.cu. Shares v2's route, row decoders and B permutation.
#ifndef MLC_LLM_GGUF_NATIVE_MOE_WMMA_V3_CUH_
#define MLC_LLM_GGUF_NATIVE_MOE_WMMA_V3_CUH_

namespace {

// Unroll four independent row loads here instead of v2's two. The operand
// conversions (including scale/min rounding) stay in the original helpers.
template <int TK, int R, GGMLType Type>
__device__ __forceinline__ void unpack_v3(const uint8_t* packed, int offset, int base, int lane,
                                         __half (*b)[TK + 8], float code) {
#pragma unroll 4
  for (int i = 0; i < R; ++i) {
    const auto* row = packed + __shfl_sync(kAll, offset, i);
    if constexpr (Type == kQ4_K || Type == kQ5_K) {
      decode_k<TK, Type == kQ5_K>(row, base, lane, b[i]);
    } else if constexpr (Type == kIQ4_XS) {
      decode_iq<TK>(row, base, lane, b[i], code);
    } else {
      decode_q6<TK>(row, base, lane, b[i]);
    }
  }
}

// Keep one CTA per *32* routed rows. A fixed M16 launch would read and unpack
// the entire expert twice even for 17 rows. Here each 8-row warp group skips
// its MMAs if out of range; all 8 warps still cooperate to unpack B. Where
// TK=256 and TN=32 this costs just one accumulator per thread.
//
// DirectA instead fetches A fragments from the original contiguous FP16 X.
// It saves A's shared allocation and staging instructions. A final fragment
// crossing the physical end of X is shifted back (see epilogue). Reading
// other experts' X as padding is safe: no reduction ever mixes two rows.
template <int TN, int TK, bool DirectA>
__global__ __launch_bounds__(kThreads, 2) void project_v3(
    const __half* __restrict__ x, const int32_t* __restrict__ indptr,
    const uint8_t* __restrict__ packed, const int2* __restrict__ rows, int m, int n, int k,
    __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int TM = 32, kPitch = TK + 8, kRows = TN / kWarps;
  constexpr int kWarpsN = TN / 32, kWarpsM = kWarps / (2 * kWarpsN);
  constexpr int kRepeat = TM / (8 * kWarpsM);
  static_assert((TN == 32 || TN == 64) && (TK == 128 || TK == 256));
  static_assert(kRepeat == 1 || kRepeat == 2);
  // In DirectA the partial sums fit under B even at TK=128, and 64x256
  // becomes feasible without exceeding SM70's 48 KiB static shared limit.
  static_assert(DirectA || TN * TK <= 8192);
  union Tile {
    __half in[TN + (DirectA ? 0 : TM)][kPitch];
    float partial[2][TM][TN];
  };
  __shared__ __align__(32) Tile smem;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const auto r = route<TM>(indptr, blockIdx.y, m, lane);
  if (!r.count) return;

  const int col = blockIdx.x * TN;
  const int2 desc = rows[r.expert * n + col + warp * kRows + lane % kRows];
  const int type = desc.x < 0 ? -1 : desc.y;
  const int first_type = __shfl_sync(kAll, type, 0);
  const int align = type == kQ6_K ? 2 : type == kIQ4_XS ? 8 : 16;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(packed) + desc.x;
  const bool uniform = __all_sync(kAll, type == first_type && !(addr & (align - 1)));
  const int format = uniform ? first_type : -1;
  const float code = iq4_code(lane & 15);
  const int wk = warp & 1, wn = (warp / 2 % kWarpsN) * 32;
  // Interleave the two 16-row halves, so the common short tail uses exactly
  // one accumulator in each of its active warps and reuses B for longer runs.
  const int wm = warp / (2 * kWarpsN) * 8;
  constexpr int kStep = 8 * kWarpsM;
  wmma::fragment<wmma::accumulator, 8, 32, 16, float> sum[kRepeat];
#pragma unroll
  for (int i = 0; i < kRepeat; ++i) wmma::fill_fragment(sum[i], 0.f);
#pragma unroll 1
  for (int base = 0; base < k; base += TK) {
    if constexpr (!DirectA) {
#pragma unroll
      for (int i = 0; i < TM * TK / (8 * kThreads); ++i) {
        const int j = (tid + i * kThreads) * 8;
        const int tr = j / TK, c = j % TK;
        if (tr < ((r.count + 7) & ~7)) {
          const int row = min(m - 1, r.first + tr);
          *reinterpret_cast<uint4*>(&smem.in[TN + tr][c]) =
              *reinterpret_cast<const uint4*>(x + row * k + base + c);
        }
      }
    }
    auto* b = &smem.in[warp * kRows];
    switch (format) {
      case kQ4_K: unpack_v3<TK, kRows, kQ4_K>(packed, desc.x, base, lane, b, code); break;
      case kQ5_K: unpack_v3<TK, kRows, kQ5_K>(packed, desc.x, base, lane, b, code); break;
      case kIQ4_XS: unpack_v3<TK, kRows, kIQ4_XS>(packed, desc.x, base, lane, b, code); break;
      case kQ6_K: unpack_v3<TK, kRows, kQ6_K>(packed, desc.x, base, lane, b, code); break;
      default:
#pragma unroll 1
        for (int i = 0; i < kRows; ++i) {
          const int off = __shfl_sync(kAll, desc.x, i);
          generic<TK>(packed + max(off, 0), __shfl_sync(kAll, type, i), base, lane, b[i]);
        }
    }
    __syncthreads();
    // Exactly v2's two ordered m8n32k16 chains. Only the warp-uniform
    // predicate and A addresses change. Never skip a CTA barrier.
    if (wm < r.count) {
      // Limit live direct-load fragments for the widest shape on Volta.
      constexpr int kUnroll = TN == 64 ? 4 : TK / 32;
#pragma unroll kUnroll
      for (int j = 0; j < TK / 2; j += 16) {
        const int ka = (j / 32) * 64 + wk * 32 + j % 32;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(bf, &smem.in[wn][wk * (TK / 2) + j], kPitch);
#pragma unroll
        for (int i = 0; i < kRepeat; ++i) {
          const int tr = wm + i * kStep;
          if (tr < r.count) {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> af;
            if constexpr (DirectA) {
              const int row = min(m - 8, r.first + tr);
              wmma::load_matrix_sync(af, x + row * k + base + ka, k);
            } else {
              wmma::load_matrix_sync(af, &smem.in[TN + tr][ka], kPitch);
            }
            wmma::mma_sync(sum[i], af, bf, sum[i]);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kRepeat; ++i) {
    const int tr = wm + i * kStep;
    if (tr < r.count) {
      wmma::store_matrix_sync(&smem.partial[wk][tr][wn], sum[i], TN, wmma::mem_row_major);
    }
  }
  __syncthreads();
  for (int j = tid * 2; j < r.count * TN; j += 2 * kThreads) {
    const int tr = j / TN, tc = j % TN;
    // Undo the DirectA shift *within* the final 8-row fragment. Only this
    // fragment can shift, and tr < r.count implies src < (tr & ~7) + 8.
    const int src = tr + (DirectA ? max(0, r.first + (tr & ~7) + 8 - m) : 0);
    const auto a = *reinterpret_cast<float2*>(&smem.partial[0][src][tc]);
    const auto b = *reinterpret_cast<float2*>(&smem.partial[1][src][tc]);
    *reinterpret_cast<__half2*>(out + (r.first + tr) * n + col + tc) =
        __floats2half2_rn(a.x + b.x, a.y + b.y);
  }
#else
  asm volatile("trap;");
#endif
}

// Called after v2_mode's shape, alignment and pointer checks. Direct WMMA
// loads require 32-byte alignment (v2's vector loads only require 16).
template <int TN, int TK, bool DirectA>
cudaError_t launch_v3(const __half* x, const int32_t* indptr, const uint8_t* packed,
                      const int32_t* rows, int m, int n, int k, __half* out, cudaStream_t stream) {
  if (DirectA && (reinterpret_cast<uintptr_t>(x) & 31)) {
    return n == 512 ? launch<32, 32, 256>(x, indptr, packed, rows, m, n, k, out, stream)
                    : launch<32, 64, 128>(x, indptr, packed, rows, m, n, k, out, stream);
  }
  const dim3 grid(n / TN, m / 32 + kExperts);
  project_v3<TN, TK, DirectA><<<grid, kThreads, 0, stream>>>(
      x, indptr, packed, reinterpret_cast<const int2*>(rows), m, n, k, out);
  return cudaGetLastError();
}

}  // namespace
#endif  // MLC_LLM_GGUF_NATIVE_MOE_WMMA_V3_CUH_
