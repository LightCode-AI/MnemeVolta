// SPDX-License-Identifier: Apache-2.0
// Include alongside lp48's qsa_score_tiled.cuh, inside the same namespace.
// Volta mma.m8n8k4: put the four heads in *columns*, not rows.  All four
// heads of each score then live in one lane; there is no dot spill or shuffle.
#pragma once
namespace qsa_score50 {
static_assert(kIndexHeads == 4 && kIndexDim == 128 && kIndexGroup == 4 && kWarp == 32);

__device__ __forceinline__ void mma(float (&v)[8], unsigned a, unsigned b,
                                    unsigned c, unsigned d) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                 "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
               : "r"(a), "r"(b), "r"(c), "r"(d));
}

// Physical pitch is 16 vectors. For A the low three row bits are distinct
// within each LDS.128 octet. For B bit 1 selects heads 0:1 vs 2:3 (lane 16);
// use bits 0,2,3 instead. Each group of eight STS.128 lanes is a permutation.
template<bool Query>
__device__ __forceinline__ int swizzle(int row) {
  return Query ? ((row & 1) | ((row >> 1) & 6)) : (row & 7);
}

template<bool Query, int Count, int Threads>
__device__ __forceinline__ void stage(uint4* dest, const uint4* src, int first, int end) {
  static_assert(Count * 16 % Threads == 0);
#pragma unroll
  for (int i = 0; i < Count * 16 / Threads; ++i) {
    const int j = threadIdx.x + i * Threads;
    const int r = j / 16;
    const uint4 v = first + r < end ? src[first * 16 + j] : make_uint4(0, 0, 0, 0);
    dest[j ^ swizzle<Query>(r)] = v;
  }
}

template<int T>
__device__ __forceinline__ float score(const float (&dots)[8]) {
  // PTX C column bits 0 and 2 come from the accumulator index. Map them
  // to the two head bits. Keep the serial h=0,1,2,3 FP32 addition chain.
  float v = 0.0f;
  v += fmaxf(0.0f, dots[T]);
  v += fmaxf(0.0f, dots[T + 1]);
  v += fmaxf(0.0f, dots[T + 4]);
  v += fmaxf(0.0f, dots[T + 5]);
  return v * rsqrtf(static_cast<float>(kIndexDim));
}

// G,Q count groups and query-heads per CTA. WG,WQ count 16x16 tiles per warp.
template<int G, int Q, int WG, int WQ>
__global__ __launch_bounds__(32 * (G / (16 * WG)) * (Q / (16 * WQ)))
void kernel(const uint4* __restrict__ query, const uint4* __restrict__ pool,
            int start, int rows, int groups, float* __restrict__ keys) {
  constexpr int NG = G / (16 * WG), NQ = Q / (16 * WQ), Threads = NG * NQ * 32;
  static_assert(NG * 16 * WG == G && NQ * 16 * WQ == Q && (G + Q) * 256 <= 49152);
  __shared__ uint4 sm[(G + Q) * 16];
  const int g0 = blockIdx.y * G, q0 = blockIdx.x * Q;
  stage<false, G, Threads>(sm, pool, g0, groups);
  stage<true, Q, Threads>(sm + G * 16, query, q0, rows * 4);
  __syncthreads();

  const int l = threadIdx.x & 31, w = threadIdx.x / 32;
  // Each quad pair owns one 8x8 submatrix. On input, raw row/column =
  // (lane & 3) + (lane & 16)/4. Swap group bits 0 and 1 so that C[t+2]
  // is the adjacent group. As in mhc45, swap A halves in odd quads.
  const int ga = (w % NG) * (16 * WG) + (l & 8) + (((l & 16) >> 2) ^ (l & 4));
  const int qa = (w / NG) * (16 * WQ) + ((l & 6) << 1);
  const int ar = ga + ((l & 1) << 1) + ((l & 2) >> 1);
  const int br = qa + ((l & 16) >> 3) + (l & 1);
  float acc[WG][WQ][8] = {};
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    uint4 a[WG], b[WQ];
#pragma unroll
    for (int i = 0; i < WG; ++i)
      a[i] = sm[(ar + 16 * i) * 16 + (c ^ swizzle<false>(ar))];
#pragma unroll
    for (int j = 0; j < WQ; ++j)
      b[j] = sm[(G + br + 16 * j) * 16 + (c ^ swizzle<true>(br))];
#pragma unroll
    for (int i = 0; i < WG; ++i) {
#pragma unroll
      for (int j = 0; j < WQ; ++j) {
        // Same K=0,4,...,124 order as sm_70 WMMA. No split-K or partial sums.
        mma(acc[i][j], a[i].x, a[i].y, b[j].x, b[j].y);
        mma(acc[i][j], a[i].z, a[i].w, b[j].z, b[j].w);
      }
    }
  }

  // Raw C row = lane[4]:t[1]:lane[0], column = t[2]:lane[1]:t[0].
  // After the permutations: group parity = t[1], head = t[2]:t[0].
#pragma unroll
  for (int j = 0; j < WQ; ++j) {
    const int row = (q0 + qa) / 4 + j * 4;
    const int visible = (start + row + 1) / kIndexGroup;
#pragma unroll
    for (int i = 0; i < WG; ++i) {
      const int g = g0 + ga + ((l & 1) << 1) + i * 16;
      if (row < rows && g < groups) {
        const float s0 = g < visible ? score<0>(acc[i][j]) : -CUDART_INF_F;
        const float s1 = g + 1 < visible ? score<2>(acc[i][j]) : -CUDART_INF_F;
        float* dst = keys + std::size_t(row) * groups + g;
        // Every g is even. Even pitch implies g+1 exists for every valid g.
        if ((groups & 1) == 0 && (reinterpret_cast<std::uintptr_t>(keys) & 7) == 0) {
          *reinterpret_cast<float2*>(dst) = make_float2(s0, s1);
        } else {
          dst[0] = s0;
          if (g + 1 < groups) dst[1] = s1;
        }
      }
    }
  }
}

template<int G, int Q, int WG, int WQ>
inline void launch(const __half* q, const __half* pool, int start, int rows,
                   int groups, float* keys, cudaStream_t s) {
  constexpr int nt = 32 * (G / (16 * WG)) * (Q / (16 * WQ));
  const dim3 grid((rows + Q/4 - 1) / (Q/4), (groups + G - 1) / G);
  kernel<G, Q, WG, WQ><<<grid, nt, 0, s>>>(reinterpret_cast<const uint4*>(q),
      reinterpret_cast<const uint4*>(pool), start, rows, groups, keys);
}

// Called under lp48's mode=2 alignment and shape checks. No change to workspace.
inline bool run(int plan, const __half* q, const __half* pool, int start, int rows,
                int groups, float* keys, cudaStream_t s) {
  switch (plan) {
    case 1: launch<64, 64, 2, 1>(q, pool, start, rows, groups, keys, s); break;
    case 2: launch<64, 64, 1, 2>(q, pool, start, rows, groups, keys, s); break;
    case 3: launch<128, 64, 2, 1>(q, pool, start, rows, groups, keys, s); break;
    case 4: launch<128, 64, 2, 2>(q, pool, start, rows, groups, keys, s); break;
    default: return false;
  }
  return true;
}

inline int mode() {
  static const int value = [] {
    const char* p = std::getenv("MLC_QSA_SCORE50");
    return p && p[0] >= '1' && p[0] <= '4' && !p[1] ? p[0] - '0' : 0;
  }();
  return value;
}
}  // namespace qsa_score50
