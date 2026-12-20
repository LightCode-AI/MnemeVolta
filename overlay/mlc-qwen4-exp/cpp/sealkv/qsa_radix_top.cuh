// SPDX-License-Identifier: Apache-2.0
// Include after qsa_split_top.cuh, inside volta_attention.cu's anonymous
// namespace. Include <cub/block/block_scan.cuh> at file scope first.
#pragma once

namespace qsa_radix_detail {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kCoarseBits = 10;
constexpr int kLowBits = 31 - kCoarseBits;
constexpr int kBins = 1 << kCoarseBits;
constexpr int kHistTile = 8192;
constexpr int kGatherTile = 2048;
constexpr int kCapacity = 4096;
constexpr int kHistReplicas = 4;
constexpr int kDense = -1;
constexpr int kUniform = -2;
constexpr unsigned kFullWarp = 0xffffffffu;

static_assert(kQsaWinners == 2 * kThreads && kQsaGroupLimit == 131072);
static_assert(kBins % kThreads == 0 && kLowBits == 21 && kHistTile < 65536);

struct RowPlan {
  int bin;      // Inclusive lower score_bits bound, or kDense/kUniform.
  int rank;     // One-based rank within bin, after removing higher bins.
  int count;    // Number of scores in bin or a higher bin.
  int written;  // Append cursor for compact rows; #unknown bits for overflow.
};
static_assert(sizeof(RowPlan) == 16);

struct HistTile {
  unsigned short bins[kBins];
  unsigned lowest, highest;
};

constexpr std::size_t row_bytes(int hist_tiles) {
  const std::size_t hist = sizeof(HistTile) * hist_tiles;
  const std::size_t keys = sizeof(QsaKey) * kCapacity;
  // The two scratch uses are separated by a kernel boundary.
  return hist > keys ? hist : keys;
}

__device__ __forceinline__ unsigned score_bits(float score) {
  // The visible score producer sums nonnegative activations. Only -0 has
  // a possible sign bit. This keeps all mantissa bits, including subnormals.
  return __float_as_uint(score) & 0x7fffffffu;
}

__device__ __forceinline__ QsaKey make_key(unsigned bits, int group) {
  return (QsaKey{bits} << kQsaGroupBits) | (kQsaGroupLimit - group);
}

__device__ __forceinline__ void vote_bin(unsigned* bins, int bin, unsigned active, int lane) {
  const unsigned same = __match_any_sync(active, bin);
  if (lane == __ffs(same) - 1) atomicAdd(bins + bin, __popc(same));
}

// One histogram per warp: no other warp can touch `bins`, so the one thread
// representing each distinct bin in a warp can update it without an atomic.
template <typename Counter>
__device__ __forceinline__ void vote_bin_private(Counter* bins, int bin, unsigned active, int lane) {
  const unsigned same = __match_any_sync(active, bin);
  if (lane == __ffs(same) - 1) bins[bin] = Counter(bins[bin] + __popc(same));
}

// A fixed, row-local sample is shared logically by every tile; no extra launch
// or inter-CTA dependency. The sample changes efficiency only. Use four maxima
// of 64 values to estimate the high tail; the inner pair ignores an outlier.
struct Window { int base, shift; };

__device__ __forceinline__ Window sample_window(const float* in, int visible, int lane) {
  unsigned high[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int a = (visible * (2 * i + 1) / 8) - 32 + lane;
    high[i] = max(score_bits(in[a]), score_bits(in[a + 32]));
  }
  #pragma unroll
  for (int d = 16; d; d >>= 1) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) high[i] = max(high[i], __shfl_xor_sync(kFullWarp, high[i], d));
  }
  const unsigned a = max(min(high[0], high[1]), min(high[2], high[3]));
  const unsigned b = min(max(high[0], high[1]), max(high[2], high[3]));
  const unsigned center = max(a, b), spread = center - min(a, b);
  // Each half-window covers 4..8 times the observed inter-maxima gap.
  const int shift = spread ? min(kLowBits, max(0, 25 - __clz(spread))) : 12;
  return {max(1, int(center >> shift) - kBins / 2), shift};
}

// Reserve bin 0 for exactly +/-0, 1 and 1023 for out-of-window positives.
// Start positive buckets at quotient >=1. Thus an interior prefix of 0
// cannot also cover zeros that were counted separately in bin 0.
__device__ __forceinline__ int fine_bin(unsigned bits, Window w) {
  const int q = int(bits >> w.shift);
  const int bin = max(1, min(kBins - 1, 2 + q - w.base));
  return bits ? bin : 0;
}

// Spread work over contiguous tiles, including when the launch has one row.
// Per-warp aggregation removes hot-bin contention for ties and rectified zero.
template <bool Fine, bool Packed = false>
__global__ void hist(const float* __restrict__ scores, int start, int groups,
                     char* __restrict__ work, std::size_t row_stride, RowPlan* plans) {
  constexpr int replicas = Fine ? kWarps : kHistReplicas;
  using Counter = std::conditional_t<Packed, unsigned short, unsigned>;
  static_assert(!Packed || Fine);
  __shared__ Counter counters[replicas][kBins];
  __shared__ unsigned extrema[kWarps][2];
  __shared__ Window window;
  const int row = blockIdx.y, tile = blockIdx.x;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int visible = (start + row + 1) / kIndexGroup;
  if (visible <= kQsaWinners) return;
  const int begin = tile * kHistTile, end = min(visible, begin + kHistTile);
  if (begin >= end) return;
  const float* in = scores + std::size_t(row) * groups;
  auto* out = reinterpret_cast<HistTile*>(work + std::size_t(row) * row_stride) + tile;
  if (Fine && warp == 0) {
    const Window w = sample_window(in, visible, lane);
    if (lane == 0) {
      window = w;
      // Tile zero alone publishes the map for plan, after a kernel boundary.
      if (tile == 0) plans[row] = {w.base, w.shift, 0, 0};
    }
  }
  for (int b = tid; b < kBins; b += kThreads) {
    #pragma unroll
    for (int i = 0; i < replicas; ++i) counters[i][b] = 0;
  }
  __syncthreads();
  unsigned lowest = 0xffffffffu, highest = 0;
  const Window w = Fine ? window : Window{0, kLowBits};
  Counter* local = counters[Fine ? warp : warp % kHistReplicas];
  // A uniform number of iterations within the CTA (including the final
  // partial warp) is required by the full-mask ballots.
  #pragma unroll 4
  for (int g = begin; g < end; g += kThreads) {
    const bool valid = g + tid < end;
    const unsigned active = __ballot_sync(kFullWarp, valid);
    if (valid) {
      const unsigned bits = score_bits(in[g + tid]);
      lowest = min(lowest, bits);
      highest = max(highest, bits);
      if constexpr (Fine) {
        vote_bin_private(local, fine_bin(bits, w), active, lane);
      } else {
        vote_bin(local, int(bits >> kLowBits), active, lane);
      }
    }
    // Warp-private counters use plain read/modify/write. All lanes must join
    // the barrier, including lanes outside the final partial tile.
    if constexpr (Fine) __syncwarp(kFullWarp);
  }
  #pragma unroll
  for (int d = 16; d; d >>= 1) {
    lowest = min(lowest, __shfl_xor_sync(kFullWarp, lowest, d));
    highest = max(highest, __shfl_xor_sync(kFullWarp, highest, d));
  }
  if (lane == 0) {
    extrema[warp][0] = lowest;
    extrema[warp][1] = highest;
  }
  __syncthreads();
  for (int b = tid; b < kBins; b += kThreads) {
    unsigned count = 0;
    #pragma unroll
    for (int i = 0; i < replicas; ++i) count += counters[i][b];
    out->bins[b] = static_cast<unsigned short>(count);
  }
  if (tid == 0) {
    #pragma unroll
    for (int i = 1; i < kWarps; ++i) {
      lowest = min(lowest, extrema[i][0]);
      highest = max(highest, extrema[i][1]);
    }
    out->lowest = lowest;
    out->highest = highest;
  }
}

using Scan = cub::BlockScan<unsigned, kThreads>;

template <bool Fine>
__global__ void plan(const char* __restrict__ work, std::size_t row_stride, int start,
                     RowPlan* __restrict__ plans) {
  constexpr int items = kBins / kThreads;
  __shared__ typename Scan::TempStorage scan;
  __shared__ int uniform;
  __shared__ Window window;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int visible = (start + row + 1) / kIndexGroup;
  if (visible <= kQsaWinners) {
    if (tid == 0) plans[row] = {kDense, 0, 0, 0};
    return;
  }
  const int tiles = (visible + kHistTile - 1) / kHistTile;
  const auto* hist = reinterpret_cast<const HistTile*>(work + std::size_t(row) * row_stride);
  if (tid == 0) {
    if (Fine) window = {plans[row].bin, plans[row].rank};
    unsigned lowest = 0xffffffffu, highest = 0;
    for (int t = 0; t < tiles; ++t) {
      lowest = min(lowest, hist[t].lowest);
      highest = max(highest, hist[t].highest);
    }
    uniform = lowest == highest;
    if (uniform) plans[row] = {kUniform, 0, 0, 0};
  }
  unsigned count[items] = {}, before[items];
  // Vector load the four bins assigned to this thread and use descending
  // (blocked) order in the scan. HistTile rows and bin chunks are 8B aligned.
  static_assert(items == 4 && sizeof(HistTile) % 8 == 0);
  for (int t = 0; t < tiles; ++t) {
    const auto v = reinterpret_cast<const uint2*>(hist[t].bins)[kThreads - 1 - tid];
    count[0] += v.y >> 16;
    count[1] += v.y & 65535u;
    count[2] += v.x >> 16;
    count[3] += v.x & 65535u;
  }
  __syncthreads();
  if (uniform) return;
  Scan(scan).ExclusiveSum(count, before);
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    if (before[j] < kQsaWinners && before[j] + count[j] >= kQsaWinners) {
      const int bin = kBins - 1 - tid * items - j;
      const int n = int(before[j] + count[j]);
      int rank = int(kQsaWinners - before[j]);
      int threshold = bin << kLowBits, shift = kLowBits;
      if (Fine) {
        shift = window.shift;
        threshold = bin <= 1 ? bin : int((unsigned(window.base) + bin - 2u) << shift);
        if (bin == 0) shift = 0;  // Exact zero: only stable tie resolution remains.
        if (n > kCapacity && (bin == 1 || bin == kBins - 1)) {
          // A saturated bin is not a fixed prefix. Restart from all 31 bits.
          threshold = 0;
          shift = 31;
          rank = kQsaWinners;
        }
      }
      plans[row] = {threshold, rank, n, n <= kCapacity ? 0 : shift};
    }
  }
}

// Compact the entire cutoff bucket plus all superior buckets when bounded.
// CTA append order does not matter: the packed key encodes the stable tie.
__global__ void gather(const float* __restrict__ scores, int start, int groups,
                       char* __restrict__ work, std::size_t row_stride, RowPlan* plans) {
  constexpr int items = kGatherTile / kThreads;
  __shared__ typename Scan::TempStorage scan;
  __shared__ unsigned base;
  const int row = blockIdx.y, tid = threadIdx.x;
  const int bin = plans[row].bin;
  if (bin < 0 || plans[row].count > kCapacity) return;
  const int visible = (start + row + 1) / kIndexGroup;
  const int first = blockIdx.x * kGatherTile;
  if (first >= visible) return;
  const float* in = scores + std::size_t(row) * groups;
  auto* out = reinterpret_cast<QsaKey*>(work + std::size_t(row) * row_stride);
  const int threshold = bin;
  int bits[items];
  unsigned count = 0;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    const int g = first + tid + j * kThreads;
    bits[j] = g < visible ? int(score_bits(in[g])) : -1;
    count += bits[j] >= threshold;
  }
  unsigned offset, total;
  Scan(scan).ExclusiveSum(count, offset, total);
  if (total == 0) return;
  if (tid == 0) base = atomicAdd(&plans[row].written, int(total));
  __syncthreads();
  offset += base;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    if (bits[j] >= threshold) out[offset++] = make_key(bits[j], first + tid + j * kThreads);
  }
}

struct RefineStorage {
  typename Scan::TempStorage scan;
  // Eleven-bit radix: at most two passes cover all 31 score bits. One
  // private histogram per warp avoids serialising distinct digits through
  // two shared atomic replicas. A warp sees at most ceil(65536/8)=8192
  // scores, so uint16 counters cannot overflow (even for ties).
  static constexpr int kBins = 1 << 11;
  unsigned short digit[kWarps][kBins];
  unsigned prefix;
  unsigned rank;
  unsigned warp_offsets[kWarps][2];
};

// Cold overflow path: neither assumes a distribution nor spills a candidate.
// Refine the one radix bucket in up-to-11-bit steps on the original FP32 input.
// Then two coalesced reads find/emit the strict winners and first `rank` ties.
__device__ void refine(const float* in, int visible, RowPlan p, RefineStorage& s,
                       QsaKey* winners) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  unsigned prefix = unsigned(p.bin);
  unsigned rank = p.rank;
  for (int remaining = p.written; remaining > 0;) {
    const int width = min(11, remaining);
    const int shift = remaining - width;
    const unsigned digit_mask = (1u << width) - 1u;
    for (int i = tid; i < kWarps * RefineStorage::kBins; i += kThreads)
      (&s.digit[0][0])[i] = 0;
    __syncthreads();
    const unsigned mask = 0xffffffffu << (shift + width);
    for (int base = 0; base < visible; base += kThreads) {
      const int g = base + tid;
      const unsigned b = g < visible ? score_bits(in[g]) : 0xffffffffu;
      const bool keep = (b & mask) == prefix;
      const unsigned active = __ballot_sync(kFullWarp, keep);
      if (keep) {
        const int digit = (b >> shift) & digit_mask;
        const unsigned same = __match_any_sync(active, digit);
        if (lane == __ffs(same) - 1) {
          unsigned short& count = s.digit[warp][digit];
          count = static_cast<unsigned short>(count + __popc(same));
        }
      }
      __syncwarp(kFullWarp);
    }
    __syncthreads();
    constexpr int kItems = RefineStorage::kBins / kThreads;
    unsigned n[kItems] = {}, before[kItems];
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int digit = RefineStorage::kBins - 1 - tid * kItems - j;
      if (digit <= int(digit_mask)) {
#pragma unroll
        for (int i = 0; i < kWarps; ++i) n[j] += s.digit[i][digit];
      }
    }
    Scan(s.scan).ExclusiveSum(n, before);
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int digit = RefineStorage::kBins - 1 - tid * kItems - j;
      if (digit <= int(digit_mask) && before[j] < rank && before[j] + n[j] >= rank) {
        s.prefix = prefix | (unsigned(digit) << shift);
        s.rank = rank - before[j];
      }
    }
    __syncthreads();
    prefix = s.prefix;
    rank = s.rank;
    remaining -= width;
    __syncthreads();  // All readers finish before the next step overwrites state.
  }

  // Give each warp an ordered, disjoint segment. A short scan of warp totals
  // lets each warp compact its segment independently, without CTA barriers
  // for each 32-group window. Warp and lane order decide equal-score winners.
  const int span = ((visible + (32 * kWarps - 1)) / (32 * kWarps)) * 32;
  const int begin = warp * span, end = min(begin + span, visible);
  unsigned n_above = 0, n_eq = 0;
  for (int base = begin; base < end; base += 32) {
    if (base + lane < end) {
      const unsigned b = score_bits(in[base + lane]);
      n_above += b > prefix;
      n_eq += b == prefix;
    }
  }
  #pragma unroll
  for (int d = 16; d; d >>= 1) {
    n_above += __shfl_xor_sync(kFullWarp, n_above, d);
    n_eq += __shfl_xor_sync(kFullWarp, n_eq, d);
  }
  if (lane == 0) {
    s.warp_offsets[warp][0] = n_above;
    s.warp_offsets[warp][1] = n_eq;
  }
  __syncthreads();
  if (tid == 0) {
    unsigned above = 0, eq = 0;
    #pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      const unsigned a = s.warp_offsets[i][0], e = s.warp_offsets[i][1];
      s.warp_offsets[i][0] = above;
      s.warp_offsets[i][1] = eq;
      above += a;
      eq += e;
    }
  }
  __syncthreads();
  unsigned above = s.warp_offsets[warp][0], eq = s.warp_offsets[warp][1];
  const unsigned tie_base = kQsaWinners - rank;
  const unsigned lower = (1u << lane) - 1u;
  for (int base = begin; base < end && (n_above > 0 || (n_eq > 0 && eq < rank)); base += 32) {
    const int g = base + lane;
    const bool valid = g < end;
    const unsigned b = valid ? score_bits(in[g]) : 0;
    const unsigned a = __ballot_sync(kFullWarp, valid && b > prefix);
    const unsigned e = __ballot_sync(kFullWarp, valid && b == prefix);
    const unsigned tie = eq + __popc(e & lower);
    if (valid && b > prefix) winners[above + __popc(a & lower)] = make_key(b, g);
    if (valid && b == prefix && tie < rank) winners[tie_base + tie] = make_key(b, g);
    above += __popc(a);
    n_above -= __popc(a);
    eq += __popc(e);
    n_eq -= __popc(e);
  }
  __syncthreads();
}

// Opt-in cooperative refinement for rows whose first-pass cutoff bin has more
// than kCapacity elements. Instead of one 256-thread CTA re-reading a whole
// long row for every radix digit, every score tile contributes to a small
// global histogram for its row. After each 10-bit step, refine_plan narrows
// that row's threshold/rank/count. Three steps cover the 21-bit coarse bucket;
// a rare finer-path remainder falls back to the exact single-row refinement.
constexpr int kRefineBins = 1024;

__global__ void refine_hist(const float* __restrict__ scores, int start, int groups,
                            char* __restrict__ work, std::size_t row_stride, RowPlan* plans) {
  __shared__ unsigned short local[kWarps][kRefineBins];
  const int row = blockIdx.y, tile = blockIdx.x;
  const RowPlan p = plans[row];
  if (p.count <= kCapacity || p.written <= 0) return;
  const int visible = (start + row + 1) / kIndexGroup;
  const int begin = tile * kHistTile, end = min(visible, begin + kHistTile);
  if (begin >= end) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int width = min(10, p.written), shift = p.written - width;
  const unsigned digits = 1u << width;
  const unsigned mask = 0xffffffffu << p.written;
  for (int i = tid; i < kWarps * kRefineBins; i += kThreads) (&local[0][0])[i] = 0;
  __syncthreads();
  const float* in = scores + std::size_t(row) * groups;
  for (int base = begin; base < end; base += kThreads) {
    const int g = base + tid;
    const bool valid = g < end;
    const unsigned bits = valid ? score_bits(in[g]) : 0xffffffffu;
    const bool keep = valid && (bits & mask) == unsigned(p.bin);
    const unsigned active = __ballot_sync(kFullWarp, keep);
    if (keep) {
      const int digit = (bits >> shift) & int(digits - 1);
      const unsigned same = __match_any_sync(active, digit);
      if (lane == __ffs(same) - 1) {
        unsigned short& count = local[warp][digit];
        count = static_cast<unsigned short>(count + __popc(same));
      }
    }
    __syncwarp(kFullWarp);
  }
  __syncthreads();
  auto* out = reinterpret_cast<unsigned*>(work) + std::size_t(row) * kRefineBins;
  for (int b = tid; b < int(digits); b += kThreads) {
    unsigned count = 0;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) count += local[w][b];
    if (count) atomicAdd(out + b, count);
  }
}

__global__ void refine_plan(char* __restrict__ work, std::size_t row_stride, RowPlan* plans) {
  __shared__ typename Scan::TempStorage scan;
  __shared__ unsigned old_total;
  const int row = blockIdx.x, tid = threadIdx.x;
  RowPlan p = plans[row];
  if (p.count <= kCapacity || p.written <= 0) return;
  constexpr int items = kRefineBins / kThreads;
  const int width = min(10, p.written), shift = p.written - width;
  const unsigned digits = 1u << width;
  const auto* counts = reinterpret_cast<const unsigned*>(work) + std::size_t(row) * kRefineBins;
  unsigned count[items] = {}, before[items];
#pragma unroll
  for (int j = 0; j < items; ++j) {
    const int digit = kRefineBins - 1 - tid * items - j;
    if (digit < int(digits)) count[j] = counts[digit];
  }
  Scan(scan).ExclusiveSum(count, before);
  if (tid == kThreads - 1) old_total = before[items - 1] + count[items - 1];
  __syncthreads();
  const unsigned total = old_total;
#pragma unroll
  for (int j = 0; j < items; ++j) {
    const int digit = kRefineBins - 1 - tid * items - j;
    if (digit < int(digits) && before[j] < unsigned(p.rank) &&
        before[j] + count[j] >= unsigned(p.rank)) {
      p.bin |= int(unsigned(digit) << shift);
      p.rank -= int(before[j]);
      p.count = p.count - int(total) + int(before[j] + count[j]);
      // written doubles as the compact-gather append cursor once the cutoff
      // becomes bounded. Reset it before gather can run for this row.
      p.written = p.count <= kCapacity ? 0 : shift;
      plans[row] = p;
    }
  }
}

template <int Items>
using Sort = cub::BlockRadixSort<QsaKey, kThreads, Items>;

template <int Items>
__device__ __forceinline__ void finish_compact(const QsaKey* in, int count, int* out, int last,
                                               typename Sort<Items>::TempStorage& storage) {
  QsaKey keys[Items];
  const int tid = threadIdx.x;
  #pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int i = j * kThreads + tid;
    keys[j] = i < count ? in[i] : 0;
  }
  // The keys are unique; striped loads into blocked registers are fine.
  Sort<Items>(storage).SortDescendingBlockedToStriped(keys, 0, 31 + kQsaGroupBits);
  qsa_emit(out, keys[0], tid, last);
  qsa_emit(out, keys[1], tid + kThreads, last);
}

__global__ void finish(const float* __restrict__ scores, int start, int groups, int stride,
                       const char* __restrict__ work, std::size_t row_stride,
                       const RowPlan* __restrict__ plans, int* __restrict__ positions) {
  __shared__ union {
    typename Sort<2>::TempStorage small;
    typename Sort<4>::TempStorage medium;
    typename Sort<8>::TempStorage large;
    typename Sort<kCapacity / kThreads>::TempStorage wide;
    RefineStorage refine;
  } s;
  __shared__ QsaKey winners[kQsaWinners];
  const int row = blockIdx.x, tid = threadIdx.x, last = start + row;
  int* out = positions + std::size_t(row) * stride;
  const RowPlan p = plans[row];
  if (p.bin == kDense) {
    for (int i = tid; i < stride; i += kThreads) out[i] = i <= last ? i : -1;
  } else if (p.bin == kUniform) {
    qsa_emit(out, make_key(0, tid), tid, last);
    qsa_emit(out, make_key(0, tid + kThreads), tid + kThreads, last);
  } else if (p.count <= kCapacity) {
    const auto* in = reinterpret_cast<const QsaKey*>(work + std::size_t(row) * row_stride);
    if (p.count <= 512) finish_compact<2>(in, p.count, out, last, s.small);
    else if (p.count <= 1024) finish_compact<4>(in, p.count, out, last, s.medium);
    else if (p.count <= 2048) finish_compact<8>(in, p.count, out, last, s.large);
    else finish_compact<kCapacity / kThreads>(in, p.count, out, last, s.wide);
  } else {
    const int visible = (last + 1) / kIndexGroup;
    refine(scores + std::size_t(row) * groups, visible, p, s.refine, winners);
    QsaKey keys[2] = {winners[tid], winners[tid + kThreads]};
    Sort<2>(s.small).SortDescendingBlockedToStriped(keys, 0, 31 + kQsaGroupBits);
    qsa_emit(out, keys[0], tid, last);
    qsa_emit(out, keys[1], tid + kThreads, last);
  }
}

__global__ void count_outcomes(const RowPlan* __restrict__ plans, int rows,
                               unsigned* __restrict__ counts) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) atomicAdd(counts + (plans[row].count > kCapacity), 1u);
}
}  // namespace qsa_radix_detail

std::size_t qsa_radix_top_bytes(int rows, int groups) {
  using namespace qsa_radix_detail;
  if (rows <= 0 || rows > 65535 || groups <= 0 || groups > int(kQsaGroupLimit)) return 0;
  const int tiles = (groups + kHistTile - 1) / kHistTile;
  return std::size_t(rows) * (sizeof(RowPlan) + row_bytes(tiles));
}

bool qsa_radix_top(const float* scores, int start, int rows, int groups, int stride,
                   void* scratch, std::size_t bytes, int* positions, cudaStream_t stream) {
  using namespace qsa_radix_detail;
  const std::size_t required = qsa_radix_top_bytes(rows, groups);
  if (!required || bytes < required || !scratch || !scores || !positions || start < 0 ||
      (static_cast<long long>(start) + rows) / kIndexGroup > groups ||
      (reinterpret_cast<std::uintptr_t>(scratch) & (alignof(QsaKey) - 1)) ||
      stride != kQsaWinners * kIndexGroup + kIndexGroup - 1) return false;
  const int tiles = (groups + kHistTile - 1) / kHistTile;
  const std::size_t row_stride = row_bytes(tiles);
  auto* plans = static_cast<RowPlan*>(scratch);
  auto* work = reinterpret_cast<char*>(plans + rows);
  static const bool fine = [] {
    const char* value = std::getenv("MLC_QSA_PREFILL_FINE");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  static const bool packed = [] {
    const char* value = std::getenv("MLC_QSA_FINE16");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  if (fine && packed) {
    hist<true, true><<<dim3(tiles, rows), kThreads, 0, stream>>>(scores, start, groups, work, row_stride, plans);
    plan<true><<<rows, kThreads, 0, stream>>>(work, row_stride, start, plans);
  } else if (fine) {
    hist<true, false><<<dim3(tiles, rows), kThreads, 0, stream>>>(scores, start, groups, work, row_stride, plans);
    plan<true><<<rows, kThreads, 0, stream>>>(work, row_stride, start, plans);
  } else {
    hist<false, false><<<dim3(tiles, rows), kThreads, 0, stream>>>(scores, start, groups, work, row_stride, plans);
    plan<false><<<rows, kThreads, 0, stream>>>(work, row_stride, start, plans);
  }
  static const bool parallel_refine = [] {
    const char* value = std::getenv("MLC_QSA_PARALLEL_REFINE");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  if (parallel_refine) {
    // Counts occupy the first 4 KiB of each work row (row_bytes >= 32 KiB).
    // Plan data is already computed and the old histogram is dead here.
    for (int level = 0; level < 3; ++level) {
      cudaMemsetAsync(work, 0, std::size_t(rows) * kRefineBins * sizeof(unsigned), stream);
      refine_hist<<<dim3(tiles, rows), kThreads, 0, stream>>>(
          scores, start, groups, work, row_stride, plans);
      refine_plan<<<rows, kThreads, 0, stream>>>(work, row_stride, plans);
    }
  }
  static const bool count_selection = [] {
    const char* value = std::getenv("MLC_QSA_SELECTION_COUNTS");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  gather<<<dim3((groups + kGatherTile - 1) / kGatherTile, rows), kThreads, 0, stream>>>(
      scores, start, groups, work, row_stride, plans);
  finish<<<rows, kThreads, 0, stream>>>(scores, start, groups, stride, work, row_stride, plans,
                                        positions);
  if (count_selection && bytes >= required + 2 * sizeof(unsigned)) {
    auto* counts = reinterpret_cast<unsigned*>(work + std::size_t(rows) * row_stride);
    cudaMemsetAsync(counts, 0, 2 * sizeof(unsigned), stream);
    count_outcomes<<<(rows + 127) / 128, 128, 0, stream>>>(plans, rows, counts);
  }
  return true;
}
