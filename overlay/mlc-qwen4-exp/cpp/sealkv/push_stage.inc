// SPDX-License-Identifier: Apache-2.0
// Included after bounded_stage.inc in volta_seal_codec.cu.
namespace mlc::llm::volta_kv {
namespace {
static_assert(kIndexGroup == 4 && kBoundStride == 512 * kIndexGroup + 3 &&
              kBoundGroups == 32 * 512 && kBoundRows == 64);

// The counter lives at the lp31 offset for compatibility with bounded_test.
// The four words immediately before it are free in lp31's unused second map.
template<bool Shallow>
__global__ void ClearPush(int32_t* map, int n, int32_t* list) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) map[i] = Shallow ? -1 : 0;
  if (i == 0) {
    list[0] = -1;
    if constexpr (!Shallow) {
      list[-1] = list[-2] = list[-3] = 0;
      list[kBoundGroups + 1] = -1;
    }
  }
}

// All 32 lanes enter, even on an empty warp. Return a distinct ordinal
// only to participating lanes. The counter is a size, or last index if
// initialized to -1 and only the resulting count is needed.
__device__ __forceinline__ int ReservePush(int32_t* counter, bool take) {
  const int lane = threadIdx.x & 31;
  const unsigned active = __ballot_sync(0xffffffffu, take);
  int base = 0;
  if (lane == 0 && active) base = atomicAdd(counter, __popc(active));
  base = __shfl_sync(0xffffffffu, base, 0);
  return base + __popc(active & ((1u << lane) - 1u));
}

// Two bits per group. The first atomicOr on either half increments the
// union counter. A second hit from the other half sets the shared flag.
__global__ void MarkPush(const int32_t* positions, int start, int32_t* bits,
                         int32_t* list) {
  const int row = blockIdx.y;
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) * kIndexGroup;
  const int p = positions[row * kBoundStride + j];
  const int bound = (start + row - kSealCold) / kBlock * kBlock;
  bool first = false;
  if (p >= kSink && p < bound) {
    const int g = (p - kSink) / kIndexGroup;
    const int shift = 2 * (g & 15);
    const unsigned bit = (row < 32 ? 1u : 2u) << shift;
    const unsigned old = atomicOr(reinterpret_cast<unsigned*>(bits) + (g >> 4), bit);
    first = ((old >> shift) & 3u) == 0;
  }
  ReservePush(list, first);
}

// A,B are sets of groups needed by rows [0,32) and [32,rows).
// d = max(0, |A union B| - C). Each half has at most C entries, so both
// |A minus B| and |B minus A| are >= d. Pair exactly d such groups in slots
// [0,d), leaving every shared slot untouched across the stream boundary.
__global__ void PackPush(const int32_t* bits, int n, int32_t* rank, int32_t* list) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int last = *list;
  const int d = max(0, last + 1 - kBoundGroups);
  const unsigned flags = g < n ? (static_cast<unsigned>(bits[g >> 4]) >> (2 * (g & 15))) & 3u : 0u;
  int32_t* second = list + kBoundGroups + 1;
  int a = 0, b = 0;
  if (d) {
    if (g == 0) *second = d - 1;
    a = ReservePush(list - 1, flags == 1);
    b = ReservePush(list - 2, flags == 2);
  }
  const bool first_only = flags == 1 && a < d;
  const bool next_only = flags == 2 && b < d;
  const bool stay = flags && !first_only && !next_only;
  const int unique = d + ReservePush(list - 3, stay);
  if (flags) {
    const int slot = first_only ? a : next_only ? b : unique;
    rank[g] = slot;
    (next_only ? second : list)[slot + 1] = g;
  }
}
}  // namespace

cudaError_t push_stage(const vsc_pool& pool, const int32_t* positions, int start,
                       int rows, int32_t* rank, int32_t* list, __half* k, __half* v,
                       bool second, cudaStream_t stream) {
  if (!positions || !rank || !list || !k || !v || !IsPoolValid(&pool) ||
      !IsSideValid(pool.k) || !IsSideValid(pool.v) || pool.k.bits != 4 || pool.v.bits != 4 ||
      rows <= 32 || rows > kPushRows || start < kSink + kSealCold + kBlock ||
      start > 524288 - rows) return cudaErrorInvalidValue;
  const int boundary = (start + rows - 1 - kSealCold) / kBlock * kBlock;
  const int n = (boundary - kSink) / kIndexGroup;
  const bool shallow = n <= kBoundGroups;
  if ((shallow && second) || (!shallow && rows > kBoundRows)) return cudaErrorInvalidValue;
  if (!second) {
    // Only one map is live. The packed masks occupy at most 8192 words at
    // the beginning of lp31's second-map reservation, well below list[-3].
    static_assert((kBoundRanks + 15) / 16 + 3 <= kBoundRanks);
    int32_t* bits = list - kBoundRanks;
    const int words = (n + 15) / 16;
    if (shallow) ClearPush<true><<<(n + 255) / 256, 256, 0, stream>>>(rank, n, list);
    else ClearPush<false><<<(words + 255) / 256, 256, 0, stream>>>(bits, words, list);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (shallow) {
      MarkTile4<<<dim3(4,rows),128,0,stream>>>(positions, start, kBoundStride,
                                              kSink, kSealCold, rank, list + 1, list);
    } else {
      MarkPush<<<dim3(4,rows),128,0,stream>>>(positions, start, bits, list);
      status = cudaGetLastError();
      if (status != cudaSuccess) return status;
      PackPush<<<(n + 255) / 256, 256, 0, stream>>>(bits, n, rank, list);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  } else {
    list += kBoundGroups + 1;
  }
  if (UseFastStage4(pool, boundary, k, v)) {
    DecodeTileFast4<<<dim3(320,2),128,0,stream>>>(pool,kSink,list+1,list,k,v,kBoundGroups);
  } else {
    DecodeTile4<<<dim3(320,2),128,0,stream>>>(pool,kSink,list+1,list,k,v,kBoundGroups);
  }
  return cudaGetLastError();
}
}  // namespace mlc::llm::volta_kv
