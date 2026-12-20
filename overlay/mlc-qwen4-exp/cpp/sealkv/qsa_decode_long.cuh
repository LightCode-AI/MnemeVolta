// SPDX-License-Identifier: Apache-2.0
// Include inside volta_attention.cu after qsa_split_top.cuh and qsa_radix_top.cuh.
// Only for a single long, sparse row. All thresholds are derived from full
// histograms. The sample adjusts bucket widths and cannot exclude a winner.
#pragma once

namespace qsa_decode_long {
using qsa_radix_detail::make_key;
using qsa_radix_detail::score_bits;
using qsa_radix_detail::RowPlan;
constexpr int kMin = 8192, kThreads = 256, kTile = 2048, kBins = 256;
constexpr int kBound = 2048, kPivots = 8;
constexpr unsigned kMask = 0xffffffffu;
static_assert(kIndexGroup == 4 && kQsaWinners == 512 && kQsaGroupLimit == 131072);
static_assert(kThreads == qsa_radix_detail::kThreads && kThreads == kBins);
static_assert(kTile < 65536 && kBound < 65536 && kBound % kPivots == 0);

struct Window { unsigned base, shift; };
struct Workspace {
  RowPlan plan;
  Window window;
  unsigned nonuniform;
  unsigned pad;
  QsaKey keys[kBound];
  unsigned short through[kQsaGroupLimit / kTile][kBins];
};
// keys_out, vals_in and vals_out alone provide this much room. Reuse starts
// after the original score kernel, and does not touch its float score plane.
static_assert(sizeof(Workspace) <= 3 * kMin * sizeof(int));

// Estimate the high-score region from four maxima over 64 sampled groups.
// Let the outer pair control width too, so coincident middle maxima do not
// shrink a wide distribution to a few ULPs. The shift is in [0,23].
__device__ __forceinline__ Window window_for(const float* scores, int n, int lane) {
  unsigned v[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g = n * (2 * i + 1) / 8 - 32 + lane;
    v[i] = max(score_bits(scores[g]), score_bits(scores[g + 32]));
  }
  #pragma unroll
  for (int d = 16; d; d >>= 1) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = max(v[i], __shfl_xor_sync(kMask, v[i], d));
  }
  const unsigned lo = min(min(v[0], v[1]), min(v[2], v[3]));
  const unsigned hi = max(max(v[0], v[1]), max(v[2], v[3]));
  const unsigned center = lo + (hi - lo) / 2;
  const unsigned shift = min(23, max(0, 27 - __clz(hi - lo)));
  return {unsigned(max(1, int(center >> shift) - 126)), shift};
}

// Ascending bin 0 contains both zeros. Bins 1 and 255 saturate. Bins
// [2,254] each represent one complete prefix, including every low bit.
__device__ __forceinline__ unsigned bucket(unsigned bits, Window w) {
  if (!bits) return 0;
  return min(255, max(1, 2 + int(bits >> w.shift) - int(w.base)));
}

__device__ __forceinline__ unsigned lower(unsigned bin, Window w) {
  return bin < 2 ? bin : (w.base + bin - 2) << w.shift;
}

// First launch: one cumulative histogram per tile, with high bins first.
// Each warp owns its counters, including the hot zero bin. The only global
// writes are the 16-bit prefix counts and a few words of metadata.
__global__ void histogram(const float* __restrict__ scores, int n, Workspace* __restrict__ work) {
  using Scan = cub::BlockScan<unsigned, kThreads, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ unsigned hist[kThreads / 32][kBins];
  __shared__ Window map;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int first = blockIdx.x * kTile + tid;
  constexpr int items = kTile / kThreads;
  unsigned bits[items];
  const unsigned first_bits = score_bits(scores[0]);
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    const int g = first + i * kThreads;
    bits[i] = g < n ? score_bits(scores[g]) : first_bits;
  }
  if (warp == 0) {
    const Window w = window_for(scores, n, lane);
    if (lane == 0) {
      map = w;
      if (blockIdx.x == 0) work->window = w;
    }
  }
  #pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) hist[i][tid] = 0;
  __syncthreads();
  const Window w = map;
  unsigned different = 0;
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    different |= bits[i] ^ first_bits;
    const unsigned b = bucket(bits[i], w);
    const unsigned valid = __ballot_sync(kMask, first + i * kThreads < n);
    const unsigned same = __match_any_sync(kMask, b) & valid;
    if (lane == __ffs(same) - 1) hist[warp][b] += __popc(same);
    __syncwarp();
  }
  const unsigned mixed = __syncthreads_or(different != 0) != 0;
  unsigned total = 0;
  #pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) total += hist[i][kBins - 1 - tid];
  unsigned sum;
  Scan(temp).InclusiveSum(total, sum);
  // High bit is an independent per-tile flag, used only on the overflow path.
  work->through[blockIdx.x][tid] = static_cast<unsigned short>(sum | (mixed << 15));
}

// Replicating the short plan across gather CTAs removes a serial kernel.
// There are <=64 tiles, with <=32 KiB of cumulative counts shared via L2.
// The same pass computes a deterministic output interval per CTA. No global
// append cursor, scratch initialization kernel or host synchronization.
__global__ void gather(const float* __restrict__ scores, int n, Workspace* __restrict__ work) {
  __shared__ unsigned count[kBins + 1];
  __shared__ unsigned threshold, cursor, size;
  const int tid = threadIdx.x, lane = tid & 31, tile = blockIdx.x;
  const Window w = work->window;
  constexpr int items = kTile / kThreads;
  const int first = tile * kTile + tid;
  unsigned bits[items];
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    const int g = first + i * kThreads;
    bits[i] = g < n ? score_bits(scores[g]) : 0;
  }
  unsigned all = 0, previous = 0, mixed = 0;
  #pragma unroll 8
  for (int t = 0; t < int(gridDim.x); ++t) {
    const unsigned raw = work->through[t][tid];
    mixed |= raw;
    const unsigned x = raw & 32767u;
    all += x;
    previous += t < tile ? x : 0u;
  }
  count[tid + 1] = all;
  if (!tid) count[0] = 0;
  __syncthreads();
  const unsigned above = count[tid];
  if (above < kQsaWinners && all >= kQsaWinners) {
    const unsigned bin = kBins - 1 - tid;
    const unsigned low = lower(bin, w);
    cursor = previous;
    size = all;
    threshold = low;
    if (tile == 0) {
      // Interior buckets have an aligned prefix. Saturated intervals may
      // cover unrelated exponents, so restart all 31 bits on overflow there.
      const bool restart = bin == 1 || bin == 255;
      work->plan = {restart ? 0 : int(low), restart ? kQsaWinners : int(kQsaWinners - above),
                    int(all), restart ? 31 : bin == 0 ? 0 : int(w.shift)};
      work->nonuniform = mixed >> 15;
    }
  }
  __syncthreads();
  if (size > kBound) return;
  const unsigned low = threshold;
  unsigned masks[items], matches = 0;
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    masks[i] = __ballot_sync(kMask, first + i * kThreads < n && bits[i] >= low);
    matches += __popc(masks[i]);
  }
  if (!matches) return;
  unsigned offset = lane == 0 ? atomicAdd(&cursor, matches) : 0u;
  offset = __shfl_sync(kMask, offset, 0);
  const unsigned earlier = (1u << lane) - 1;
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    if (masks[i] & (1u << lane)) {
      const unsigned index = offset + __popc(masks[i] & earlier);
      work->keys[index] = make_key(bits[i], first + i * kThreads);
    }
    offset += __popc(masks[i]);
  }
}

// Only reached when a very wide cutoff bin prevents bounded compaction.
// Use the existing exact refinement, then a 512-key block sort. No second
// device-wide sort, CPU decision, or distribution assumption is involved.
union RankStorage {
  unsigned partial[kPivots / 2][kThreads];
  qsa_radix_detail::RefineStorage refine;
  typename qsa_radix_detail::Sort<2>::TempStorage sort;
};

__device__ __noinline__ void overflow(const float* scores, int n, int start, const RowPlan p,
                                      int* positions, RankStorage& storage) {
  __shared__ QsaKey best[kQsaWinners];
  qsa_radix_detail::refine(scores, n, p, storage.refine, best);
  const int tid = threadIdx.x;
  QsaKey keys[2] = {best[tid], best[tid + kThreads]};
  qsa_radix_detail::Sort<2>(storage.sort).SortDescendingBlockedToStriped(
      keys, 0, 31 + kQsaGroupBits);
  qsa_emit(positions, keys[0], tid, start);
  qsa_emit(positions, keys[1], tid + kThreads, start);
}

// The compact list has unique 49-bit keys. Count strictly greater keys,
// two independent counts per word, so warp append order is immaterial.
// Each of the eight warps then reduces one pivot and emits its exact rank.
__global__ void rank(const float* __restrict__ scores, int n, int start,
                     const Workspace* __restrict__ work, int* __restrict__ positions) {
  static_assert(kThreads == kPivots * 32);
  __shared__ RankStorage storage;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int count = work->plan.count;
  if (count > kBound) {
    if (blockIdx.x != 0) return;
    if (!work->nonuniform) {
      qsa_emit(positions, make_key(0, tid), tid, start);
      qsa_emit(positions, make_key(0, tid + kThreads), tid + kThreads, start);
    } else {
      overflow(scores, n, start, work->plan, positions, storage);
    }
    return;
  }
  const int base = blockIdx.x * kPivots;
  if (base >= count) return;
  const QsaKey p = lane < kPivots && base + lane < count ? work->keys[base + lane] : 0;
  QsaKey pivots[kPivots];
  #pragma unroll
  for (int i = 0; i < kPivots; ++i) pivots[i] = __shfl_sync(kMask, p, i);
  unsigned sums[kPivots / 2] = {};
  #pragma unroll 4
  for (int j = tid; j < count; j += kThreads) {
    const QsaKey key = work->keys[j];
    #pragma unroll
    for (int i = 0; i < kPivots / 2; ++i) {
      sums[i] += key > pivots[2 * i] ? 1u : 0u;
      sums[i] += key > pivots[2 * i + 1] ? 65536u : 0u;
    }
  }
  #pragma unroll
  for (int i = 0; i < kPivots / 2; ++i) storage.partial[i][tid] = sums[i];
  __syncthreads();
  unsigned total = 0;
  #pragma unroll
  for (int j = 0; j < kThreads; j += 32) total += storage.partial[warp / 2][j + lane];
  #pragma unroll
  for (int d = 16; d; d >>= 1) total += __shfl_down_sync(kMask, total, d);
  const unsigned slot = (total >> (16 * (warp & 1))) & 65535u;
  const QsaKey key = __shfl_sync(kMask, p, warp);
  if (lane == 0 && base + warp < count && slot < kQsaWinners) qsa_emit(positions, key, slot, start);
}

inline bool enabled() {
  static const bool on = [] {
    const char* s = std::getenv("MLC_QSA_DECODE_LONG");
    return s && std::strcmp(s, "1") == 0;
  }();
  return on;
}

inline bool launch(const float* scores, int start, int rows, int groups, int top, int stride,
                   void* scratch, std::size_t bytes, int* positions, cudaStream_t stream) {
  if (rows != 1 || top != kQsaWinners || groups < kMin || groups > int(kQsaGroupLimit) ||
      stride != kQsaWinners * kIndexGroup + kIndexGroup - 1 || !scores || !positions || !scratch ||
      bytes < sizeof(Workspace) || (reinterpret_cast<std::uintptr_t>(scratch) % alignof(Workspace)) ||
      start < kMin * kIndexGroup - 1 || start >= (groups + 1) * kIndexGroup - 1) return false;
  const int n = (start + 1) / kIndexGroup, tiles = (n + kTile - 1) / kTile;
  auto* work = static_cast<Workspace*>(scratch);
  histogram<<<tiles, kThreads, 0, stream>>>(scores, n, work);
  gather<<<tiles, kThreads, 0, stream>>>(scores, n, work);
  rank<<<kBound / kPivots, kThreads, 0, stream>>>(scores, n, start, work, positions);
  return true;
}
}  // namespace qsa_decode_long
