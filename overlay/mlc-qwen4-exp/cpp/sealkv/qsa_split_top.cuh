// SPDX-License-Identifier: Apache-2.0
// Included inside volta_attention.cu's anonymous namespace. Each list is
// ordered by (nonnegative FP32 score descending, original group ascending).
// A candidate below rank 512 in its own tile cannot enter the global top 512.
#pragma once

using QsaKey = unsigned long long;
constexpr int kQsaWinners = 512;

__device__ __forceinline__ QsaKey qsa_key(float score, int group) {
  const unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
  return (QsaKey(bits) << 16) | (65535u - group);
}

__device__ __forceinline__ void qsa_emit(int* pos, QsaKey key, int slot, int start) {
  const int token = (65535 - int(key & 65535u)) * kIndexGroup;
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

template <int Threads, int Items>
bool qsa_split_top(const float* scores, int start, int rows, int groups, int stride,
                   QsaKey* scratch, size_t bytes, int* positions, cudaStream_t stream) {
  static_assert(kQsaWinners % Threads == 0 && Threads * Items >= kQsaWinners);
  constexpr int tile = Threads * Items;
  int n = (groups + tile - 1) / tile;
  const size_t list = size_t(rows) * kQsaWinners;
  const size_t required = (n + (n + 1) / 2) * list * sizeof(QsaKey);
  if (n > 1 && bytes < required) return false;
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
