// SPDX-License-Identifier: Apache-2.0
// Included inside volta_attention.cu's anonymous namespace. Each list is
// ordered by (nonnegative FP32 score descending, original group ascending).
// A candidate below rank 512 in its own tile cannot enter the global top 512.
#pragma once

using QsaKey = unsigned long long;
constexpr int kQsaWinners = 512;
// Full 512K context contains 131072 groups. Reserve key zero for padding
// even if the last real group has a score of zero.
constexpr unsigned kQsaGroupLimit = 131072;
constexpr int kQsaGroupBits = 18;
constexpr unsigned kQsaGroupMask = (1u << kQsaGroupBits) - 1;

__device__ __forceinline__ QsaKey qsa_key(float score, int group) {
  const unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
  return (QsaKey(bits) << kQsaGroupBits) | (kQsaGroupLimit - group);
}

__device__ __forceinline__ void qsa_emit(int* pos, QsaKey key, int slot, int start) {
  const int token = (kQsaGroupLimit - unsigned(key & kQsaGroupMask)) * kIndexGroup;
  // Stride is 2051, so not every prefill row is aligned for vector stores.
  #pragma unroll
  for (int t = 0; t < kIndexGroup; ++t) pos[slot * kIndexGroup + t] = token + t;
  if (slot < kIndexGroup - 1) {
    const int tail = (start + 1) / kIndexGroup * kIndexGroup + slot;
    pos[kQsaWinners * kIndexGroup + slot] = tail <= start ? tail : -1;
  }
}

// BlockRadixSort is stable, so there is no need to sort another 16 bits
// for the index inside a tile. Pad with -inf, below every real score.
template <int Threads, int Items>
__global__ void qsa_tile_top(const float* scores, int start, int groups, QsaKey* lists,
                             int stride, int* positions) {
  using Sort = cub::BlockRadixSort<float, Threads, Items, unsigned>;
  __shared__ typename Sort::TempStorage storage;
  float keys[Items];
  unsigned ids[Items];
  const int row = blockIdx.y, tid = threadIdx.x;
  const int visible = (start + row + 1) / kIndexGroup;
  #pragma unroll
  for (int j = 0; j < Items; ++j) {
    const unsigned group = (blockIdx.x * Threads + tid) * Items + j;
    ids[j] = group;
    keys[j] = group < visible ? scores[row * groups + group] : -CUDART_INF_F;
    if (keys[j] == 0.f) keys[j] = 0.f;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, ids);
  #pragma unroll
  for (int j = 0; j < kQsaWinners / Threads; ++j) {
    const int slot = j * Threads + tid;
    const QsaKey key = ids[j] < visible ? qsa_key(keys[j], ids[j]) : 0;
    if (gridDim.x == 1) qsa_emit(positions + row * stride, key, slot, start + row);
    else lists[(row * gridDim.x + blockIdx.x) * kQsaWinners + slot] = key;
  }
}

// The first bitonic comparator keeps the upper half of two lists. For the
// rest, exchange partners via shared memory only across warp boundaries.
__global__ void qsa_merge_top(const QsaKey* src, QsaKey* dst, int n, int start,
                              int stride, int* positions) {
  __shared__ QsaKey buf[2][kQsaWinners];
  const int row = blockIdx.y, pair = blockIdx.x * 2, i = threadIdx.x;
  const QsaKey* a = src + (row * n + pair) * kQsaWinners;
  QsaKey k = a[i];
  if (pair + 1 < n) {
    const QsaKey b = a[2 * kQsaWinners - 1 - i];
    k = k > b ? k : b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int delta = 256 >> j;
      buf[j & 1][i] = k;
      __syncthreads();
      const QsaKey other = buf[j & 1][i ^ delta];
      k = ((i & delta) ? k > other : k < other) ? other : k;
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      const QsaKey other = __shfl_xor_sync(0xffffffff, k, delta);
      k = ((i & delta) ? k > other : k < other) ? other : k;
    }
  }
  if (n == 2) qsa_emit(positions + row * stride, k, i, start + row);
  else dst[(row * gridDim.x + blockIdx.x) * kQsaWinners + i] = k;
}

// For one short row, rank a few pivots per CTA instead of serializing the
// selection through two large sorts and a merge. Bound the quadratic work.
constexpr int kQsaRankLimit = 2304;

__device__ __forceinline__ unsigned qsa_rank_bits(float score) {
  // Visible scores are nonnegative. Clear the sign of -0 without discarding
  // low mantissa bits or coalescing adjacent floating-point values.
  return __float_as_uint(score) & 0x7fffffffu;
}

template <int Threads>
__device__ __forceinline__ void RankOne8(const float* __restrict__ scores,int start,int visible,int* __restrict__ positions) {
  constexpr int warps = Threads / 32, pivots = 2 * warps;
  static_assert(Threads % 32 == 0 && pivots <= 32 && kQsaRankLimit < 65536);
  __shared__ unsigned partial[warps][Threads];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int base = blockIdx.x * pivots;
  const unsigned p = lane < pivots && base + lane < visible
                         ? qsa_rank_bits(scores[base + lane]) : 0u;
  unsigned pivot[pivots];
  #pragma unroll
  for (int i = 0; i < pivots; ++i) pivot[i] = __shfl_sync(0xffffffff, p, i);

  // Count all greater scores and all equal scores *before this tile*.
  // Incrementing an earlier candidate's integer key implements >= instead
  // of >, even for +inf. Count earlier ties within the tile separately.
  const unsigned ties = __popc(__match_any_sync(0xffffffff, p) & ((1u << lane) - 1u));
  const int local = 2 * warp + (lane & 1);
  const unsigned earlier = __shfl_sync(0xffffffff, ties, local);
  unsigned counts[warps] = {};
  #pragma unroll
  for (int j = 0; j < kQsaRankLimit; j += Threads) {
    const int g = j + tid;
    const unsigned key = g < visible ? qsa_rank_bits(scores[g]) + unsigned(g < base) : 0u;
    #pragma unroll
    for (int i = 0; i < warps; ++i) {
      if (key > pivot[2 * i]) counts[i] += 1u;
      if (key > pivot[2 * i + 1]) counts[i] += 65536u;
    }
  }
  // Each half-word holds at most visible votes, so sums cannot carry
  // between the two pivots. One warp reduces each pair of counters.
  #pragma unroll
  for (int i = 0; i < warps; ++i) partial[i][tid] = counts[i];
  __syncthreads();
  unsigned sum = 0;
  #pragma unroll
  for (int i = 0; i < Threads; i += 32) sum += partial[warp][i + lane];
  #pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
  const unsigned rank = ((sum >> (16 * (lane & 1))) & 65535u) + earlier;
  const int group = base + local;
  if (lane < 2 && group < visible && rank < kQsaWinners) {
    qsa_emit(positions, kQsaGroupLimit - group, rank, start);
  }
}
template <int Threads>
__global__ void qsa_rank_top(const float* __restrict__ scores, int start, int visible,
                             int* __restrict__ positions) {
  RankOne8<Threads>(scores,start,visible,positions);
}

template <int Threads>
void qsa_launch_rank(const float* scores, int start, int visible, int* positions,
                     cudaStream_t stream) {
  constexpr int pivots = 2 * (Threads / 32);
  qsa_rank_top<Threads><<<(visible + pivots - 1) / pivots, Threads, 0, stream>>>(
      scores, start, visible, positions);
}

template <int Threads, int Items>
std::size_t qsa_list_bytes(int rows, int groups) {
  constexpr int tile = Threads * Items;
  const int n = (groups + tile - 1) / tile;
  return n <= 1 ? 0 : size_t(n + (n + 1) / 2) * rows * kQsaWinners * sizeof(QsaKey);
}

template <int Threads, int Items>
bool qsa_split_top_original(const float* scores, int start, int rows, int groups, int stride,
                            QsaKey* scratch, size_t bytes, int* positions, cudaStream_t stream) {
  static_assert(kQsaWinners % Threads == 0 && Threads * Items >= kQsaWinners);
  constexpr int tile = Threads * Items;
  int n = (groups + tile - 1) / tile;
  const size_t list = size_t(rows) * kQsaWinners;
  if (bytes < qsa_list_bytes<Threads, Items>(rows, groups)) return false;
  qsa_tile_top<Threads, Items><<<dim3(n, rows), Threads, 0, stream>>>(
      scores, start, groups, scratch, stride, positions);
  if (n == 1) return true;
  QsaKey *src = scratch, *dst = scratch + n * list;
  while (n > 1) {
    qsa_merge_top<<<dim3((n + 1) / 2, rows), kQsaWinners, 0, stream>>>(
        src, dst, n, start, stride, positions);
    QsaKey* tmp = src;
    src = dst;
    dst = tmp;
    n = (n + 1) / 2;
  }
  return true;
}

template <int Threads, int Items>
bool qsa_split_top(const float* scores, int start, int rows, int groups, int stride,
                   QsaKey* scratch, size_t bytes, int* positions, cudaStream_t stream) {
  if constexpr (Threads == 256 && Items == 5) {
    static const int mode = [] {
      const char* value = std::getenv("MLC_QSA_TOP_V2");
      if (value && std::strcmp(value, "1") == 0) return 128;
      if (value && std::strcmp(value, "64") == 0) return 64;
      if (value && std::strcmp(value, "256") == 0) return 256;
      return 0;
    }();
    const int visible = (start + 1) / kIndexGroup;
    if (mode && rows == 1 && groups <= kQsaRankLimit && visible <= groups &&
        visible > kQsaWinners && stride == (kQsaWinners + 1) * kIndexGroup - 1) {
      if (mode == 128) qsa_launch_rank<128>(scores, start, visible, positions, stream);
      else if (mode == 64) qsa_launch_rank<64>(scores, start, visible, positions, stream);
      else qsa_launch_rank<256>(scores, start, visible, positions, stream);
      return true;
    }
  }
  return qsa_split_top_original<Threads, Items>(scores, start, rows, groups, stride,
                                               scratch, bytes, positions, stream);
}
