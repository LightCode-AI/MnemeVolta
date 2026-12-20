// SPDX-License-Identifier: Apache-2.0
// Included in volta_seal_codec.cu's anonymous namespace after DecodeVector.
#ifndef MLC_LLM_SEALKV_SEAL_TILE_GATHER_CUH_
#define MLC_LLM_SEALKV_SEAL_TILE_GATHER_CUH_

constexpr int kGatherGroup = 4;
constexpr int kGatherLogGroup = 2;
constexpr int kGatherInit = -1;

// QSA writes each selected complete four-token group at ordinals 4j..4j+3;
// only its final incomplete group can be padded, and that group is not sealed.
// Seal visibility is group-aligned. Mark only the first lane of each group in
// the ordinal list, using the boundary for this row, not the whole GQA tile.
__global__ void MarkTile4(const int32_t* positions, int start, int stride,
                         int sink, int cold, int32_t* group_rank, int32_t* unique_groups,
                         int32_t* unique_last, const int32_t* overflow = nullptr) {
  if (overflow && *overflow < mlc::llm::volta_kv::kBoundGroups) return;
  const int row = blockIdx.y;
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) * kGatherGroup;
  const int lane = threadIdx.x % kLanes;
  const int boundary = max(sink, (start + row - cold) / kTokens * kTokens);
  int group = kGatherInit;
  bool first = false;
  if (j < stride - (kGatherGroup - 1)) {
    const int p = positions[row * stride + j];
    if (p >= sink && p < boundary) {
      group = (p - sink) >> kGatherLogGroup;
      // The owning lane publishes its final rank below (atomically because
      // other threads can still be attempting the CAS). No rank is negative.
      first = atomicCAS(group_rank + group, kGatherInit, -2) == kGatherInit;
    }
  }
  const unsigned owners = __ballot_sync(kWarpMask, first);
  if (first) {
    const int leader = __ffs(owners) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(unique_last, __popc(owners)) + 1;
    base = __shfl_sync(owners, base, leader);
    const int rank = base + __popc(owners & ((1u << lane) - 1u));
    unique_groups[rank] = group;
    atomicExch(group_rank + group, rank);
  }
}

// One warp per token, one CTA per unique group. No decode or staging is done
// for a duplicate selection. An SM-bounded grid walks the compact list via
// device count; no CPU readback, host synchronization, or inactive CTA tail.
__global__ void DecodeTile4(vsc_pool pool, int sink, const int32_t* unique_groups,
                           const int32_t* unique_last, __half* keys, __half* values, int capacity = 2147483647) {
  static_assert(kWarps == kGatherGroup);
  const bool val = blockIdx.y != 0;
  const vsc_side_buf buf = val ? pool.v : pool.k;
  auto* output = val ? values : keys;
  const int t = threadIdx.x / kLanes;
  const int count = min(capacity, *unique_last + 1);
  for (int rank = blockIdx.x; rank < count; rank += gridDim.x) {
    const int pos = sink + unique_groups[rank] * kGatherGroup + t;
    DecodeVector<4>(buf, pool.n_blocks, pool.codebook, pool.rht_sign, pos,
                    output + (static_cast<size_t>(rank) * kGatherGroup + t) * kDim);
  }
}

#endif  // MLC_LLM_SEALKV_SEAL_TILE_GATHER_CUH_
