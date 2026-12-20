// SPDX-License-Identifier: Apache-2.0
// GGML block decoding is adapted from gguf_prefill.cu in this directory, whose block formulas
// and IQ4 codebook are based on https://github.com/ggml-org/llama.cpp/tree/master/ggml/src.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "gguf_blas_prefill.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <limits>
#include "mhc45.cuh"
#include <cstring>
namespace {
thread_local int64_t mhc_calls = 0;
__device__ unsigned int mhc_error = 0;
__global__ void CompareMhc47(const __half* ref, const __half* got) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < mhc45::M*mhc45::N && __half_as_ushort(ref[idx]) != __half_as_ushort(got[idx]))
    atomicCAS(&mhc_error, 0u, unsigned(idx+1));
}
int Plan47() {
  const char* p = std::getenv("MLC_NATIVE_MHC47");
  if (!p || std::strcmp(p,"0")==0) return 0;
  if (std::strcmp(p,"verify")==0) return 2;
  return std::strcmp(p,"6")==0 ? 1 : -1;
}
}  // namespace

// One process per rank. The driver queries only after synchronizing both workers.
extern "C" int64_t gguf_mhc47_calls() {
  unsigned idx = 0;
  if (Plan47()==2 && cudaMemcpyFromSymbol(&idx,mhc_error,sizeof(idx))!=cudaSuccess) return -1;
  return idx ? -1-int64_t(idx) : mhc_calls;
}


namespace {
using namespace mlc::llm::gguf_native;

constexpr int kWarp = 32;
constexpr int kSlice = 64;
constexpr int kWarps = 4;
constexpr int kThreads = kWarp * kWarps;
constexpr int kStripe = kWarps * kSlice;
constexpr int kTile = 4 * kStripe;

__device__ __forceinline__ unsigned bits16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ __half half16(const uint8_t* p) {
  return __ushort_as_half(static_cast<uint16_t>(bits16(p)));
}

__device__ __forceinline__ float fp16(const uint8_t* p) { return __half2float(half16(p)); }

__device__ __forceinline__ int signed8(uint8_t x) { return static_cast<int8_t>(x); }

__device__ __forceinline__ int iq4_value(unsigned q) {
  const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return signed8(static_cast<uint8_t>(__byte_perm(a, b, q & 7)));
}

template <GGMLType Type>
__device__ __forceinline__ __half scalar_weight(const uint8_t* row, std::size_t col) {
  if constexpr (Type == kF16) {
    return half16(row + 2 * col);
  } else if constexpr (Type == kBF16) {
    return __float2half_rn(__uint_as_float(bits16(row + 2 * col) << 16));
  } else {
    static_assert(Type == kF32);
    const uint8_t* p = row + 4 * col;
    return __float2half_rn(__uint_as_float(bits16(p) | (bits16(p + 2) << 16)));
  }
}

template <bool Permuted>
__device__ __forceinline__ void store(__half* dst, const int32_t* columns, int c, __half v) {
  if constexpr (Permuted) dst[columns[c]] = v;
  else dst[c] = v;
}

// One warp decodes 64 storage columns, matching WMMA's load_slice. Preserve its FP32
// expressions (including contraction with default nvcc flags) and final half rounding.
template <GGMLType Type, bool Permuted>
__device__ __forceinline__ void decode_slice(const uint8_t* row, int base, int k, int lane,
                                            __half* dst, const int32_t* columns) {
  if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int kBytes = Type == kQ4_K ? 144 : 176;
    constexpr int kPayload = Type == kQ4_K ? 16 : 48;
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * kBytes;
    const int pair = (base >> 6) & 3;
    const int even_group = 2 * pair;
    const unsigned lo = block[kPayload + pair * kWarp + lane];
    const unsigned hi = Type == kQ5_K ? block[16 + lane] >> even_group : 0;
    const float d = fp16(block), dm = fp16(block + 2);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = even_group + j;
      const uint8_t* s = block + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int q = ((lo >> (4 * j)) & 15) | (((hi >> j) & 1) << 4);
      store<Permuted>(dst, columns, base + lane + kWarp * j,
                      __float2half_rn((d * scale) * q - dm * minimum));
    }
  } else if constexpr (Type == kQ6_K) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * 210;
    const int half = (base >> 7) & 1;
    const int pair = (base >> 6) & 1;
    const int hi = block[128 + half * kWarp + lane] >> (4 * pair);
    const float d = fp16(block + 208);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lo = block[half * 64 + j * kWarp + lane];
      const int q = (((lo >> (pair * 4)) & 15) | (((hi >> (2 * j)) & 3) << 4)) - 32;
      const int s = signed8(block[192 + half * 8 + pair * 4 + 2 * j + lane / 16]);
      store<Permuted>(dst, columns, base + lane + kWarp * j, __float2half_rn((d * s) * q));
    }
  } else if constexpr (Type == kIQ4_XS) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * 136;
    const int pair = (base >> 6) & 3;
    const int sub = lane >> 4;
    const int g = pair * 2 + sub;
    const int scale_lo = (block[4 + pair] >> (sub * 4)) & 15;
    const int scale_hi = (bits16(block + 2) >> (2 * g)) & 3;
    const float d = fp16(block) * ((scale_lo | (scale_hi << 4)) - 32);
    const unsigned qs = block[8 + g * 16 + (lane & 15)];
    const int c = base + sub * kWarp + (lane & 15);
    store<Permuted>(dst, columns, c, __float2half_rn(d * iq4_value(qs & 15)));
    store<Permuted>(dst, columns, c + 16, __float2half_rn(d * iq4_value(qs >> 4)));
  } else if constexpr (Type == kQ8_0) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 5) * 34;
    store<Permuted>(dst, columns, base + lane,
                    __float2half_rn(fp16(block) * signed8(block[2 + lane])));
    // A valid Q8_0 row can end after only one of the two 32-column blocks.
    if (k - base > kWarp) {
      store<Permuted>(dst, columns, base + lane + kWarp,
                      __float2half_rn(fp16(block + 34) * signed8(block[36 + lane])));
    }
  } else {
    if (lane < k - base) {
      store<Permuted>(dst, columns, base + lane, scalar_weight<Type>(row, base + lane));
    }
    if (lane + kWarp < k - base) {
      store<Permuted>(dst, columns, base + lane + kWarp,
                      scalar_weight<Type>(row, base + lane + kWarp));
    }
  }
}

template <GGMLType Type, bool Permuted>
__device__ __forceinline__ void decode_tile(const uint8_t* row, int tile, int k, __half* dst,
                                           const int32_t* columns) {
  const int lane = threadIdx.x % kWarp;
  // Each CTA processes up to four K-blocks of one row, with a warp per 64-value stripe.
  // Put the type branch outside this loop; the common K=2048 has two CTAs per row.
#pragma unroll 1
  for (int c = (threadIdx.x / kWarp) * kSlice; c < kTile && c < k - tile; c += kStripe) {
    if constexpr (static_cast<int>(Type) == -1) {
      // All columns are written, so permutation has no effect on a NaN row.
      const __half nan = __ushort_as_half(0x7e00);
      if (lane < k - tile - c) dst[tile + c + lane] = nan;
      if (lane + kWarp < k - tile - c) dst[tile + c + lane + kWarp] = nan;
    } else {
      decode_slice<Type, Permuted>(row, tile + c, k, lane, dst, columns);
    }
  }
}

template <bool Permuted, bool Selected>
__global__ void dequantize(const uint8_t* packed, const int32_t* rows, const int32_t* columns,
                           const int32_t* row_ids, int source_n, int n, int k, __half* scratch) {
  const int tile = blockIdx.x * kTile;
  for (int64_t rid = blockIdx.y; rid < n; rid += gridDim.y) {
    const int source = Selected ? row_ids[rid] : static_cast<int>(rid);
    __half* dst = scratch + static_cast<std::size_t>(rid) * k;
    if (source >= 0 && source < source_n) {
      const int32_t* desc = rows + 2 * static_cast<std::size_t>(source);
      const int offset = desc[0];
      if (offset >= 0) {
        const uint8_t* row = packed + offset;
        switch (desc[1]) {
          case kF32: decode_tile<kF32, Permuted>(row, tile, k, dst, columns); continue;
          case kF16: decode_tile<kF16, Permuted>(row, tile, k, dst, columns); continue;
          case kBF16: decode_tile<kBF16, Permuted>(row, tile, k, dst, columns); continue;
          case kQ8_0:
            if (k % 32 == 0) {
              decode_tile<kQ8_0, Permuted>(row, tile, k, dst, columns);
              continue;
            }
            break;
          case kQ4_K:
            if (k % 256 == 0) {
              decode_tile<kQ4_K, Permuted>(row, tile, k, dst, columns);
              continue;
            }
            break;
          case kQ5_K:
            if (k % 256 == 0) {
              decode_tile<kQ5_K, Permuted>(row, tile, k, dst, columns);
              continue;
            }
            break;
          case kQ6_K:
            if (k % 256 == 0) {
              decode_tile<kQ6_K, Permuted>(row, tile, k, dst, columns);
              continue;
            }
            break;
          case kIQ4_XS:
            if (k % 256 == 0) {
              decode_tile<kIQ4_XS, Permuted>(row, tile, k, dst, columns);
              continue;
            }
            break;
        }
      }
    }
    decode_tile<static_cast<GGMLType>(-1), false>(nullptr, tile, k, dst, nullptr);
  }
}

// Identity-order PP only. A warp writes 256 halves in one 16-byte store per lane.
// Keep the scalar decoder's FP32 multiply and RN conversion, including signed zero.
__device__ __forceinline__ unsigned q8_pair(unsigned q, float d) {
  const unsigned lo = __half_as_ushort(__float2half_rn(d * signed8(q)));
  const unsigned hi = __half_as_ushort(__float2half_rn(d * signed8(q >> 8)));
  return lo | (hi << 16);
}

__device__ __forceinline__ uint4 q8_eight(const uint8_t* row, int col) {
  // Two 34-byte blocks occupy exactly 17 aligned words. Their scales are in
  // the low half of word 0 and high half of word 8; only the first payload
  // needs realignment. Never read word 17, even for the last lane of a row.
  const unsigned* pair = reinterpret_cast<const unsigned*>(row) + (col >> 6) * 17;
  const int odd = (col >> 5) & 1;
  const int i = 9 * odd + ((col & 31) >> 2);
  const unsigned scale = pair[8 * odd] >> (16 * odd);
  const unsigned a = pair[i], b = pair[i + 1], c = pair[i + 2 - odd];
  const unsigned x = __funnelshift_r(a, b, 16 - 16 * odd);
  const unsigned y = __funnelshift_r(b, c, 16 - 16 * odd);
  const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(scale)));
  return make_uint4(q8_pair(x, d), q8_pair(x >> 16, d), q8_pair(y, d), q8_pair(y >> 16, d));
}

// Mixed or misaligned rows in a target shape still use the original formulas.
// All supported K here are multiples of 256, so four complete slices fit.
template <GGMLType Type>
__device__ __forceinline__ void decode_warp(const uint8_t* row, int tile, int k, __half* dst) {
#pragma unroll 1
  for (int c = 0; c < 256; c += kSlice) {
    decode_slice<Type, false>(row, tile + c, k, threadIdx.x % kWarp, dst, nullptr);
  }
}

__global__ void dequantize_next(const uint8_t* packed, const int32_t* rows, int log_warps_per_row,
                                int k, __half* scratch) {
  const int warp = blockIdx.x * kWarps + threadIdx.x / kWarp;
  const int rid = warp >> log_warps_per_row;
  const int tile = (warp * 256) & (k - 1);
  const int col = tile + (threadIdx.x % kWarp) * 8;
  __half* dst = scratch + rid * k;
  uint4* out = reinterpret_cast<uint4*>(dst + col);
  // No type or offset inference from total packed size, shape or adjacent rows.
  const int offset = rows[2 * rid], type = rows[2 * rid + 1];
  if (offset >= 0) {
    const uint8_t* row = packed + offset;
    switch (type) {
      case kQ8_0:
        if ((reinterpret_cast<std::uintptr_t>(row) & 3) == 0) {
          *out = q8_eight(row, col);
        } else {
          decode_warp<kQ8_0>(row, tile, k, dst);
        }
        return;
      case kF16:
        if ((reinterpret_cast<std::uintptr_t>(row) & 15) == 0) {
          *out = reinterpret_cast<const uint4*>(row)[col / 8];
        } else {
          decode_warp<kF16>(row, tile, k, dst);
        }
        return;
      case kF32: decode_warp<kF32>(row, tile, k, dst); return;
      case kBF16: decode_warp<kBF16>(row, tile, k, dst); return;
      case kQ4_K: decode_warp<kQ4_K>(row, tile, k, dst); return;
      case kQ5_K: decode_warp<kQ5_K>(row, tile, k, dst); return;
      case kQ6_K: decode_warp<kQ6_K>(row, tile, k, dst); return;
      case kIQ4_XS: decode_warp<kIQ4_XS>(row, tile, k, dst); return;
    }
  }
  constexpr unsigned nan2 = 0x7e007e00u;
  *out = make_uint4(nan2, nan2, nan2, nan2);
}

bool next_dequant_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLC_NEXT_DEQUANT");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool next_dequant_shape(int n, int k) {
  // Power-of-two K, full CTAs, and n*k fits signed int. K=256 packs four
  // independent rows into each CTA rather than leaving 3/4 of a tile empty.
  return (k == 256 && (n == 2048 || n == 8192)) || (k == 8192 && n == 260) ||
         (k == 2048 && (n == 512 || n == 640 || n == 2048 || n == 4608 || n == 8192));
}

cublasStatus_t blas_status(cudaError_t status) {
  switch (status) {
    case cudaSuccess: return CUBLAS_STATUS_SUCCESS;
    case cudaErrorInvalidValue: return CUBLAS_STATUS_INVALID_VALUE;
    case cudaErrorNoKernelImageForDevice: return CUBLAS_STATUS_ARCH_MISMATCH;
    default: return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}
}  // namespace

extern "C" std::size_t gguf_blas_prefill_scratch_bytes(int n, int k) {
  if (n <= 0 || k <= 0) return 0;
  if (static_cast<std::size_t>(n) > std::numeric_limits<std::size_t>::max() / sizeof(__half) / k) {
    return 0;
  }
  return static_cast<std::size_t>(n) * k * sizeof(__half);
}

extern "C" cudaError_t gguf_blas_prefill_dequantize(const uint8_t* packed, const int32_t* rows,
                                                   const int32_t* columns, const int32_t* row_ids,
                                                   int source_n, int n, int k, __half* scratch,
                                                   std::size_t scratch_bytes,
                                                   cudaStream_t stream) {
  const std::size_t required = gguf_blas_prefill_scratch_bytes(n, k);
  if (!required || scratch_bytes < required || !scratch || !packed || !rows || source_n <= 0 ||
      (!row_ids && n > source_n)) {
    return cudaErrorInvalidValue;
  }
  if (!columns && !row_ids && next_dequant_enabled() && next_dequant_shape(n, k) &&
      (reinterpret_cast<std::uintptr_t>(scratch) & 15) == 0) {
    const int shift = k == 256 ? 0 : (k == 2048 ? 3 : 5);
    dequantize_next<<<n * k / (256 * kWarps), kThreads, 0, stream>>>(packed, rows, shift, k,
                                                                    scratch);
    return cudaGetLastError();
  }
  const dim3 grid(1 + (k - 1) / kTile, n < 65535 ? n : 65535);
  if (columns) {
    if (row_ids) {
      dequantize<true, true><<<grid, kThreads, 0, stream>>>(packed, rows, columns, row_ids,
                                                          source_n, n, k, scratch);
    } else {
      dequantize<true, false><<<grid, kThreads, 0, stream>>>(packed, rows, columns, nullptr,
                                                           source_n, n, k, scratch);
    }
  } else if (row_ids) {
    dequantize<false, true><<<grid, kThreads, 0, stream>>>(packed, rows, nullptr, row_ids,
                                                         source_n, n, k, scratch);
  } else {
    dequantize<false, false><<<grid, kThreads, 0, stream>>>(packed, rows, nullptr, nullptr,
                                                          source_n, n, k, scratch);
  }
  return cudaGetLastError();
}

extern "C" cublasStatus_t gguf_blas_prefill_configure(cublasHandle_t handle, cudaStream_t stream) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  auto status = cublasSetStream(handle, stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  return cublasSetMathMode(handle, static_cast<cublasMath_t>(
                                       CUBLAS_DEFAULT_MATH |
                                       CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
}

extern "C" cublasStatus_t gguf_blas_prefill_linear(cublasHandle_t handle, const __half* x,
                                                  const uint8_t* packed, const int32_t* rows,
                                                  const int32_t* columns, int m, int n, int k,
                                                  __half* out, void* scratch,
                                                  std::size_t scratch_bytes) {
  if (m < 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0) return CUBLAS_STATUS_SUCCESS;
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!x || !out) return CUBLAS_STATUS_INVALID_VALUE;

  cudaStream_t stream;
  auto status = cublasGetStream(handle, &stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = blas_status(gguf_blas_prefill_dequantize(packed, rows, columns, nullptr, n, n, k,
                                                   static_cast<__half*>(scratch), scratch_bytes,
                                                   stream));
  if (status != CUBLAS_STATUS_SUCCESS) return status;

  if (m==512 && n==260 && k==8192) {
    static thread_local const int mode = Plan47();
    if (mode) {
      const auto* weights = static_cast<const __half*>(scratch);
      if (mode<0 || columns || !mhc45::eligible(x,weights,out,m,n,k)) return CUBLAS_STATUS_INVALID_VALUE;
      if (mhc_calls==0) {
        int dev=-1,major=0,minor=0;
        if (cudaGetDevice(&dev)!=cudaSuccess ||
            cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)!=cudaSuccess ||
            cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev)!=cudaSuccess ||
            major!=7 || minor!=0) return CUBLAS_STATUS_ARCH_MISMATCH;
      }
      ++mhc_calls;
      if (mode==1) return blas_status(mhc45::run<6>(x, weights, out, stream));
      // For diagnostic runs, use the unused tail of the existing 32 MiB BLAS slab.
      // Keep the stock output live in the graph. Compare before the next BLAS call.
      if (scratch_bytes < sizeof(__half)*(k+m)*n) return CUBLAS_STATUS_INVALID_VALUE;
      auto* mirror = static_cast<__half*>(scratch)+n*k;
      if (mhc45::run<6>(x, weights, mirror, stream)!=cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
      const float a=1.f,b=0.f;
      const auto rc=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,scratch,CUDA_R_16F,k,
                                x,CUDA_R_16F,k,&b,out,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
      if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
      CompareMhc47<<<(m*n+255)/256,256,0,stream>>>(out,mirror);
      return blas_status(cudaGetLastError());
    }
  }

  // cuBLAS is column-major: [N,M] = W^T[N,K] * X^T[K,M], i.e. row-major [M,N] in memory.
  // The default algorithm enables Tensor Cores when appropriate in cuBLAS 11+ (including
  // SM70). cuBLAS may select a non-Tensor-Core kernel for inefficient/tail shapes.
  const float alpha = 1.0f, beta = 0.0f;
  return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, scratch, CUDA_R_16F, k,
                      x, CUDA_R_16F, k, &beta, out, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT);
}
