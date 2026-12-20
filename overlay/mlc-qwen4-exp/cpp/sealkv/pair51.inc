// Generated from the SHA-locked lp50 implementation. Slots never exchange data.
namespace qsa_decode48 {
struct Pair51 {
  const uint4* query;
  const uint4* pool;
  int n,start;
  float* scores;
  Workspace* work;
  int* positions;
};
__device__ __forceinline__ void score51_row(const Pair51& r) {
  const uint4 *query=r.query, *pool=r.pool;
  const int n=r.n;
  if (blockIdx.x*64>=n) return;
  float* scores=r.scores;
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
__global__ void score51(Pair51 row0,Pair51 row1) {
  score51_row(blockIdx.y ? row1 : row0);
}
__device__ __forceinline__ void histogram51_row(const Pair51& r) {
  const int n=r.n, tiles51=(n+kTile-1)/kTile;
  if (blockIdx.x>=tiles51) return;
  Workspace* work=r.work;
  const float* scores=r.scores;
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
__global__ void histogram51(Pair51 row0, Pair51 row1) {
  histogram51_row(blockIdx.y ? row1 : row0);
}
__device__ __forceinline__ void gather51_row(const Pair51& r) {
  const int n=r.n, tiles51=(n+kTile-1)/kTile;
  if (blockIdx.x>=tiles51) return;
  Workspace* work=r.work;
  const float* scores=r.scores;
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
  for (int i = 0; i < tiles51; ++i) {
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
__global__ void gather51(Pair51 row0, Pair51 row1) {
  gather51_row(blockIdx.y ? row1 : row0);
}
} // namespace qsa_decode48
namespace qsa_decode_long {
__device__ __forceinline__ void rank51_row(const qsa_decode48::Pair51& r) {
  const int n=r.n,start=r.start;
  const float* scores=r.scores;
  const Workspace* work=r.work;
  int* positions=r.positions;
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
__global__ void rank51(qsa_decode48::Pair51 row0,qsa_decode48::Pair51 row1) {
  rank51_row(blockIdx.y ? row1 : row0);
}
} // namespace qsa_decode_long
template <int Heads>
__global__ __launch_bounds__(Heads*kHeadDim,2/Heads)
void scan51(const __half* q,const int* positions,const __half* keys,const __half* values,
            int stride,float* partial) {
  const int r=blockIdx.z;
  q+=r*kHeadDim*kQueryHeads; positions+=r*stride;
  keys+=r*stride*kHeadDim; values+=r*stride*kHeadDim;
  partial+=r*kQueryHeads*gridDim.y*kStride;
  static_assert(Heads == 1 || Heads == 2);
  static_assert(kHeadDim == 256 && kWarp == 32 && kTokensPerSplit == 128 && kQueryHeads == 8);
  constexpr int threads = Heads * kHeadDim, warps = threads / kWarp;
  constexpr int tile = 4 * warps;
  const int head = blockIdx.x * Heads, split = blockIdx.y, tid = threadIdx.x;
  const int warp = tid / kWarp, lane = tid % kWarp;
  const int base = split * kTokensPerSplit;
  const int count = min(kTokensPerSplit, stride - base);
  const __half* k = keys + base * kHeadDim;
  const __half* v = values + base * kHeadDim;
  const int step = gridDim.y * kStride;
  float* dst = partial + head * step + split * kStride;
  __shared__ int valid[kTokensPerSplit];
  __shared__ float scores[Heads * kTokensPerSplit], maxima[Heads * 4];
  __shared__ float2 factors[Heads * kTokensPerSplit];

  const bool live = tid < count && positions[base + tid] >= 0;
  if (tid < kTokensPerSplit) valid[tid] = live;
  float query[Heads][8];
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      query[h][d] = __half2float(q[(head + h) * kHeadDim + lane + kWarp * d]);
    }
  }
  const bool dense = __syncthreads_and(tid >= kTokensPerSplit || live);

  // Keep the full-tile path independent of shared masks, including the K
  // loads. Sparse splits (usually just the final 0..3 live tokens) must
  // not read uninitialized or out-of-range scratch, even speculatively.
  if (dense) {
#pragma unroll 1
    for (int t = 0; t < kTokensPerSplit; t += tile) {
      float dots[Heads][4] = {};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = t + warp + i * warps;
          const float x = __half2float(k[j * kHeadDim + lane + kWarp * d]);
#pragma unroll
          for (int h = 0; h < Heads; ++h) dots[h][i] = fmaf(query[h][d], x, dots[h][i]);
        }
      }
#pragma unroll
      for (int delta = 16; delta; delta /= 2) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dots[h][i] += __shfl_down_sync(0xffffffff, dots[h][i], delta);
          }
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            scores[h * kTokensPerSplit + t + warp + i * warps] = dots[h][i] * 0.0625f;
          }
        }
      }
    }
  } else {
    for (int j = warp; j < count; j += warps) {
      if (!valid[j]) continue;
      float dots[Heads] = {};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const float x = __half2float(k[j * kHeadDim + lane + kWarp * d]);
#pragma unroll
        for (int h = 0; h < Heads; ++h) dots[h] = fmaf(query[h][d], x, dots[h]);
      }
#pragma unroll
      for (int delta = 16; delta; delta /= 2) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) dots[h] += __shfl_down_sync(0xffffffff, dots[h], delta);
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) scores[h * kTokensPerSplit + j] = dots[h] * 0.0625f;
      }
    }
  }
  __syncthreads();

  // Issue V loads ahead of the two prefix barriers. For Heads=2 the
  // upper eight warps compute the factors while the lower eight prefetch.
  constexpr int window = Heads == 2 ? 16 : 32;
  __half pending[window];
  if (dense && tid < kHeadDim) {
#pragma unroll
    for (int i = 0; i < window; ++i) pending[i] = v[i * kHeadDim + tid];
  }
  const int p = tid - threads / 2;
  const int h = p / kTokensPerSplit, group = (p / kWarp) % 4;
  float score = -CUDART_INF_F, prefix = -CUDART_INF_F;
  bool present = false;
  if (p >= 0) {
    present = dense || valid[p % kTokensPerSplit];
    if (present) score = prefix = scores[p];
#pragma unroll
    for (int delta = 1; delta < kWarp; delta *= 2) {
      const float x = __shfl_up_sync(0xffffffff, prefix, delta);
      if (lane >= delta) prefix = fmaxf(prefix, x);
    }
    if (lane == 31) maxima[h * 4 + group] = prefix;
  }
  __syncthreads();
  if (p >= 0) {
    float carry = -CUDART_INF_F;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (g < group) carry = fmaxf(carry, maxima[h * 4 + g]);
    }
    const float before = __shfl_up_sync(0xffffffff, prefix, 1);
    const float prev = lane == 0 ? carry : fmaxf(carry, before);
    const float mx = fmaxf(carry, prefix);
    if (present) factors[p] = make_float2(expf(prev - mx), expf(score - mx));
    if (p % kTokensPerSplit == kTokensPerSplit - 1) dst[h * step + kHeadDim] = mx;
  }
  __syncthreads();
  if (tid >= kHeadDim) return;

  float result[Heads] = {}, norm[Heads] = {};
  if (dense) {
    // Overlap the next group of independent half loads with the current
    // group's dependent recurrences. The final group never reads past V.
#pragma unroll 1
    for (int t = 0; t < kTokensPerSplit - window; t += window) {
      __half next[window];
#pragma unroll
      for (int i = 0; i < window; ++i) next[i] = v[(t + window + i) * kHeadDim + tid];
#pragma unroll
      for (int i = 0; i < window; ++i) {
        scan_v2_update(__half2float(pending[i]), factors + t + i, result, norm);
        pending[i] = next[i];
      }
    }
#pragma unroll
    for (int i = 0; i < window; ++i) {
      scan_v2_update(__half2float(pending[i]), factors + kTokensPerSplit - window + i,
                     result, norm);
    }
  } else {
    for (int j = 0; j < count; ++j) {
      if (!valid[j]) continue;
      scan_v2_update(__half2float(v[j * kHeadDim + tid]), factors + j, result, norm);
    }
  }
#pragma unroll
  for (int i = 0; i < Heads; ++i) {
    dst[i * step + tid] = result[i];
    if (tid == 0) dst[i * step + kHeadDim + 1] = norm[i];
  }
}
