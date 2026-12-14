// SPDX-License-Identifier: Apache-2.0
// Q8_0 arithmetic / reduction adapted from q8_direct_v2.cu and
// gguf_decode_fast.cu (mlc-qwen4-exp), based on llama.cpp:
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

#include "q8fast.h"

#include <cuda_runtime.h>

namespace mlc::llm::gguf_native {
namespace {

__device__ __forceinline__ float fp16(unsigned bits) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

// Offset binary: low byte of the mantissa at 2^23 has unit weight. PRMT
// and FADD can trade I2F pressure for INT/FP32 issue slots on Volta.
template <int J, bool Bias>
__device__ __forceinline__ float quant(unsigned w) {
  if constexpr (Bias) {
    const unsigned bits = __byte_perm(w ^ 0x80808080u, 0x4b000000u, 0x7650u + J);
    return __fsub_rn(__uint_as_float(bits), 8388736.0f);
  } else {
    return static_cast<float>(static_cast<int8_t>(w >> (8 * J)));
  }
}

template <int Lanes, int Depth, bool Bias>
__global__ void project(const __half* __restrict__ x, const uint8_t* __restrict__ q,
                        const uint2* __restrict__ d, __half* __restrict__ out) {
  constexpr int Width = 32 / Lanes;
  static_assert(64 % Depth == 0 && Depth % 4 == 0);
  const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
  const unsigned lane = threadIdx.x % Lanes;
  float acc[Width] = {};
  // One aligned 32-byte quant sector per subwarp, contiguous within each row.
  // Load four adjacent scales at once; no descriptor or native-byte reads.
#pragma unroll 1
  for (int base = 0; base < 64; base += Depth) {
    const auto* qp = q + row * 2048 + base * 32;
    const auto* xp = x + base * 32;
#pragma unroll
    for (int t = 0; t < Depth; t += 4) {
      const uint2 scales = d[row * 16 + (base + t) / 4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s = fp16((i < 2 ? scales.x : scales.y) >> (16 * (i & 1)));
        const auto* qb = qp + (t + i) * 32;
        const auto* xb = xp + (t + i) * 32;
        if constexpr (Width == 1) {
          const int v = reinterpret_cast<const int8_t*>(qb)[lane];
          acc[0] = __fmaf_rn(s * v, __half2float(xb[lane]), acc[0]);
        } else {
          unsigned w;
          uint2 v;
          if constexpr (Width == 2) {
            w = reinterpret_cast<const uint16_t*>(qb)[lane];
            v.x = reinterpret_cast<const unsigned*>(xb)[lane];
          } else {
            static_assert(Width == 4);
            w = reinterpret_cast<const unsigned*>(qb)[lane];
            v = reinterpret_cast<const uint2*>(xb)[lane];
          }
          acc[0] = __fmaf_rn(s * quant<0, Bias>(w), fp16(v.x), acc[0]);
          acc[1] = __fmaf_rn(s * quant<1, Bias>(w), fp16(v.x >> 16), acc[1]);
          if constexpr (Width == 4) {
            acc[2] = __fmaf_rn(s * quant<2, Bias>(w), fp16(v.y), acc[2]);
            acc[3] = __fmaf_rn(s * quant<3, Bias>(w), fp16(v.y >> 16), acc[3]);
          }
        }
      }
    }
  }

  // Original logical lane = lane * Width + j. Combine with offsets
  // 16,8,...,Width by shuffle, then Width/2,...,1 in registers.
#pragma unroll
  for (int delta = Lanes / 2; delta; delta >>= 1) {
#pragma unroll
    for (int j = 0; j < Width; ++j) {
      acc[j] = __fadd_rn(acc[j], __shfl_down_sync(0xffffffffu, acc[j], delta, Lanes));
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int delta = Width / 2; delta; delta >>= 1) {
#pragma unroll
      for (int j = 0; j < delta; ++j) acc[j] = __fadd_rn(acc[j], acc[j + delta]);
    }
    out[row] = __float2half_rn(acc[0]);
  }
}

}  // namespace

cudaError_t q8fast(const __half* x, const uint8_t* repacked, int n, int k, __half* out,
                   cudaStream_t stream, int mode) {
  if (!x || !repacked || !out || k != 2048 ||
      (n != 2048 && n != 4608 && n != 6176 && n != 124160) ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(repacked)) & 7) ||
      mode < 0 || mode > kQ8FastModes) {
    return cudaErrorInvalidValue;
  }

  if (!mode) mode = n == 2048 ? 10 : n == 4608 ? 2 : n == 6176 ? 13 : 11;
  const int threads = mode > 9 ? 128 : 64;
  const auto* scales = reinterpret_cast<const uint2*>(repacked + n * 2048);
  // All supported n are multiples of 16, so every warp is full.
#define LAUNCH(lanes, depth, bias) \
  project<lanes, depth, bias><<<n * lanes / threads, threads, 0, stream>>>(x, repacked, scales, out)
  switch ((mode - 1) % 9 + 1) {
    case 1: LAUNCH(32, 16, false); break;
    case 2: LAUNCH(16, 8, false); break;
    case 3: LAUNCH(16, 16, false); break;
    case 4: LAUNCH(16, 8, true); break;
    case 5: LAUNCH(8, 4, false); break;
    case 6: LAUNCH(8, 8, false); break;
    case 7: LAUNCH(8, 4, true); break;
    case 8: LAUNCH(8, 8, true); break;
    case 9: LAUNCH(16, 16, true); break;
  }
#undef LAUNCH
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
