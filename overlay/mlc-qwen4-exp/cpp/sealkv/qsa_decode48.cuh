// SPDX-License-Identifier: Apache-2.0
// Include after the original select_score_decode and qsa_decode_long.cuh.
#pragma once

namespace qsa_decode48 {
namespace old = qsa_decode_long;
using old::Workspace;
using old::Window;
using old::score_bits;
using old::kMask;
constexpr int kMin = 16384, kMaxTop = 40960, kTile = 1024, kBins = 256;
static_assert(kIndexHeads == 4 && kIndexDim == 128 && kIndexGroup == 4);
static_assert(old::kBins == kBins && old::kThreads == kBins && old::kBound == 2048);
static_assert(kMaxTop < 65536 && kTile < 32768 && kMin >= old::kMin);
static_assert(kMaxTop / kTile <= kQsaGroupLimit / old::kTile);
static_assert(alignof(Workspace) >= 4 && offsetof(Workspace, through) % 4 == 0);

// 1: selector only. 2/3: m8n8k4 score without/with selector.
// 4/5: WMMA 8x32 score without/with selector. The caller keeps the old
// MV_BOOST_ATTN and MLC_QSA_DECODE_LONG gates and original dispatch intact.
inline int mode() {
  static const int value = [] {
    const char* s = std::getenv("MLC_QSA_DECODE48");
    return s && *s >= '1' && *s <= '5' && !s[1] ? *s - '0' : 0;
  }();
  return value;
}

// Native 8x8x4, four independent tiles per warp. PTX row.col FP32 layout
// on Volta. Never split K, reorder heads or round partial sums through FP16.
__device__ __forceinline__ void mma4(float (&d)[8], unsigned a, unsigned b,
                                    unsigned c, unsigned e) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                 "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a), "r"(b), "r"(c), "r"(e));
}

// Two warps share one 1 KiB query and stage two 32x128 pool tiles. Each
// warp loads contiguous 512-byte runs. A row-dependent XOR spreads the
// later K-slice LDS.128 accesses over distinct banks for each 8 lanes.
__global__ void score_mma(const uint4* __restrict__ query, const uint4* __restrict__ pool,
                          int n, float* __restrict__ scores) {
  constexpr int pitch = 16;
  __shared__ uint4 q[4 * pitch], b[64 * pitch];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int base = blockIdx.x * 64 + warp * 32, first = min(base, n - 32);
  uint4 pack[pitch];
  #pragma unroll
  for (int i = 0; i < pitch; ++i) pack[i] = pool[first * pitch + i * 32 + lane];
  q[t ^ (t / pitch)] = query[t];
  #pragma unroll
  for (int i = 0; i < pitch; ++i) {
    const int slot = warp * 32 * pitch + i * 32 + lane;
    b[slot ^ ((slot / pitch) & 7)] = pack[i];
  }
  __syncthreads();
  float acc[8] = {};
  #pragma unroll
  for (int i = 0; i < pitch; ++i) {
    // Duplicate the four query rows into both halves of each 8-row tile.
    const uint4 x = q[(lane & 3) * pitch + (i ^ (lane & 3))];
    const uint4 y = b[t * pitch + (i ^ (lane & 7))];
    mma4(acc, x.x, x.y, y.x, y.y);
    mma4(acc, x.z, x.w, y.z, y.w);
  }
  // PTX FP32 accumulator: d[i] belongs to row (lane&1)+(i&2)+4*(lane/16),
  // col (lane&2)+(i&1)+(i&4). B row indices are the natural lane IDs.
  // The lower/upper half warp writes columns 0..3/4..7 of each 8x8.
  const bool upper = lane >= 16;
  const bool odd = (lane & 1) != 0;
  const float v0 = upper ? acc[4] : acc[0], v1 = upper ? acc[5] : acc[1];
  const float v2 = upper ? acc[6] : acc[2], v3 = upper ? acc[7] : acc[3];
  const float lo = odd ? v1 : v0, hi = odd ? v3 : v2;
  const float lo_other = __shfl_xor_sync(kMask, odd ? v0 : v1, 1);
  const float hi_other = __shfl_xor_sync(kMask, odd ? v2 : v3, 1);
  float sum = 0.0f;
  sum += fmaxf(0.0f, odd ? lo_other : lo);
  sum += fmaxf(0.0f, odd ? lo : lo_other);
  sum += fmaxf(0.0f, odd ? hi_other : hi);
  sum += fmaxf(0.0f, odd ? hi : hi_other);
  const int g = first + lane;
  if (g >= base) scores[g] = sum * rsqrtf(static_cast<float>(kIndexDim));
}

// An independent WMMA implementation with the original K and head order.
// One warp writes 32 groups. Overlap the last full tile, suppress stale stores.
__global__ void score_wide(const __half* __restrict__ query, const __half* __restrict__ pool,
                           int n, float* __restrict__ scores) {
  namespace w = nvcuda::wmma;
  constexpr int pitch = kIndexDim + 16;
  __shared__ __align__(32) __half q[8 * pitch];
  __shared__ __align__(32) float dots[8 * 32];
  const int lane = threadIdx.x, base = blockIdx.x * 32, first = min(base, n - 32);
  #pragma unroll
  for (int h = 0; h < 8; h += 2) {
    const int row = h + lane / 16, off = (lane % 16) * 8;
    const uint4 p = h < 4 ? *reinterpret_cast<const uint4*>(query + row * kIndexDim + off)
                          : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(q + row * pitch + off) = p;
  }
  __syncwarp();
  w::fragment<w::matrix_a, 8, 32, 16, __half, w::row_major> a;
  w::fragment<w::matrix_b, 8, 32, 16, __half, w::col_major> b;
  w::fragment<w::accumulator, 8, 32, 16, float> c;
  w::fill_fragment(c, 0.f);
  #pragma unroll
  for (int d = 0; d < kIndexDim; d += 16) {
    w::load_matrix_sync(a, q + d, pitch);
    w::load_matrix_sync(b, pool + first * kIndexDim + d, kIndexDim);
    w::mma_sync(c, a, b, c);
  }
  w::store_matrix_sync(dots, c, 32, w::mem_row_major);
  __syncwarp();
  float sum = 0.f;
  #pragma unroll
  for (int h = 0; h < 4; ++h) sum += fmaxf(0.f, dots[h * 32 + lane]);
  if (first + lane >= base) scores[first + lane] = sum * rsqrtf(static_cast<float>(kIndexDim));
}

// Shorter tiles keep the 64K row off the long serial path in each warp.
// Two warps share each histogram. Fold equal lanes before a shared atomic
// so the saturated and zero bins cost at most one increment/warp/stripe.
__global__ void histogram48(const float* __restrict__ scores, int n, Workspace* __restrict__ work) {
  using Scan = cub::BlockScan<unsigned, kBins, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ unsigned hist[4][kBins];
  __shared__ Window map;
  const int t = threadIdx.x, warp = t / 32, lane = t & 31, first = blockIdx.x * kTile + t;
  constexpr int items = kTile / kBins;
  unsigned bits[items];
  const unsigned anchor = score_bits(scores[0]);
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    const int g = first + i * kBins;
    bits[i] = g < n ? score_bits(scores[g]) : anchor;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) hist[i][t] = 0;
  if (!warp) {
    const Window w = old::window_for(scores, n, lane);
    if (!lane) {
      map = w;
      if (!blockIdx.x) work->window = w;
    }
  }
  __syncthreads();
  unsigned changed = 0;
  const Window w = map;
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    changed |= bits[i] ^ anchor;
    const unsigned bin = old::bucket(bits[i], w);
    const unsigned live = __ballot_sync(kMask, first + i * kBins < n);
    const unsigned peers = __match_any_sync(kMask, bin) & live;
    if (lane == __ffs(peers) - 1) atomicAdd(&hist[warp / 2][bin], __popc(peers));
  }
  const unsigned mixed = __syncthreads_or(changed != 0) != 0;
  unsigned total = 0, sum;
  #pragma unroll
  for (int j = 0; j < 4; ++j) total += hist[j][kBins - 1 - t];
  Scan(temp).InclusiveSum(total, sum);
  work->through[blockIdx.x][t] = static_cast<unsigned short>(sum | (mixed << 15));
}

// One thread reads adjacent cumulative counts as one word. After removing
// the two mixed flags, the low half sums to <= n < 65536. It cannot carry
// into the high half. Search pair boundaries first, then the internal cut.
__global__ void gather48(const float* __restrict__ scores, int n, Workspace* __restrict__ work) {
  constexpr int threads = kBins / 2, items = kTile / threads;
  __shared__ unsigned end[threads + 1];
  __shared__ unsigned cursor, size, threshold;
  const int t = threadIdx.x, lane = t & 31, tile = blockIdx.x, first = tile * kTile + t;
  const Window w = work->window;
  unsigned bits[items];
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    const int g = first + i * threads;
    bits[i] = g < n ? score_bits(scores[g]) : 0;
  }
  unsigned all = 0, previous = 0, flags = 0;
  #pragma unroll 8
  for (int i = 0; i < int(gridDim.x); ++i) {
    const unsigned raw = reinterpret_cast<const unsigned*>(work->through[i])[t];
    const unsigned pair = raw & 0x7fff7fffu;
    flags |= raw;
    all += pair;
    previous += i < tile ? pair : 0u;
  }
  end[t + 1] = all >> 16;
  if (!t) end[0] = 0;
  __syncthreads();
  const unsigned before = end[t];
  if (before < kQsaWinners && (all >> 16) >= kQsaWinners) {
    const unsigned right = (all & 65535u) < kQsaWinners;
    const unsigned above = right ? all & 65535u : before;
    const unsigned kept = (all >> (16 * right)) & 65535u;
    const unsigned bin = kBins - 1 - 2 * t - right;
    const unsigned low = old::lower(bin, w);
    threshold = low;
    size = kept;
    cursor = (previous >> (16 * right)) & 65535u;
    if (!tile) {
      const bool restart = bin == 1 || bin == 255;
      work->plan = {restart ? 0 : int(low), restart ? kQsaWinners : int(kQsaWinners - above),
                    int(kept), restart ? 31 : bin == 0 ? 0 : int(w.shift)};
      work->nonuniform = flags >> 31;
    }
  }
  __syncthreads();
  if (size > old::kBound) return;
  unsigned mask[items], count = 0;
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    mask[i] = __ballot_sync(kMask, first + i * threads < n && bits[i] >= threshold);
    count += __popc(mask[i]);
  }
  if (!count) return;
  unsigned offset = lane == 0 ? atomicAdd(&cursor, count) : 0u;
  offset = __shfl_sync(kMask, offset, 0);
  #pragma unroll
  for (int i = 0; i < items; ++i) {
    if (mask[i] & (1u << lane)) {
      const unsigned slot = offset + __popc(mask[i] & ((1u << lane) - 1));
      work->keys[slot] = old::make_key(bits[i], first + i * threads);
    }
    offset += __popc(mask[i]);
  }
}

inline bool can_run(int m, const __half* q, const __half* pool, int start, int rows, int groups,
                    int top, int stride, float* scores, int* ids, void* scratch, std::size_t bytes,
                    int* positions) {
  return m >= 1 && m <= 5 && rows == 1 && groups >= kMin && groups <= int(kQsaGroupLimit) &&
         (m != 1 || groups <= kMaxTop) && top == kQsaWinners && stride == 2051 &&
         start >= groups * 4 - 1 && start < groups * 4 + 3 && q && pool && scores && ids &&
         scratch && positions && bytes >= sizeof(Workspace) &&
         !(reinterpret_cast<std::uintptr_t>(q) & 15u) && !(reinterpret_cast<std::uintptr_t>(pool) & 31u) &&
         !(reinterpret_cast<std::uintptr_t>(scratch) % alignof(Workspace));
}

inline void score(int m, const __half* q, const __half* pool, int groups,
                  float* scores, int* ids, cudaStream_t stream) {
  if (m >= 4) score_wide<<<(groups + 31) / 32, 32, 0, stream>>>(q, pool, groups, scores);
  else if (m >= 2) score_mma<<<(groups + 63) / 64, 64, 0, stream>>>(
      reinterpret_cast<const uint4*>(q), reinterpret_cast<const uint4*>(pool), groups, scores);
  else select_score_decode<<<(groups + 15) / 16, 32, 0, stream>>>(q, pool, groups, scores, ids);
}

inline void top48(const float* scores, int start, int groups, Workspace* work, int* positions,
                  cudaStream_t stream) {
  const int tiles = (groups + kTile - 1) / kTile;
  histogram48<<<tiles, kBins, 0, stream>>>(scores, groups, work);
  gather48<<<tiles, kBins / 2, 0, stream>>>(scores, groups, work);
  old::rank<<<old::kBound / old::kPivots, old::kThreads, 0, stream>>>(
      scores, groups, start, work, positions);
}

inline bool launch(int m, const __half* q, const __half* pool, int start, int rows, int groups,
                   int top, int stride, float* scores, int* ids, void* scratch, std::size_t bytes,
                   int* positions, cudaStream_t stream) {
  if (!can_run(m, q, pool, start, rows, groups, top, stride, scores, ids, scratch, bytes, positions))
    return false;
  score(m, q, pool, groups, scores, ids, stream);
  if ((m & 1) && groups <= kMaxTop) {
    top48(scores, start, groups, static_cast<Workspace*>(scratch), positions, stream);
    return true;
  }
  return old::launch(scores, start, rows, groups, top, stride, scratch, bytes, positions, stream);
}
}  // namespace qsa_decode48
