// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdlib>
#include <cstring>
#include "bounded.h"

namespace mlc::llm::volta_kv {
constexpr int kPushRows = 112;

inline int push_mode() {
  static const int mode = [] {
    const char* p = std::getenv("MLC_SEAL_PUSH");
    if (p && std::strcmp(p, "2") == 0) return 2;
    return p && std::strcmp(p, "1") == 0 ? 1 : 0;
  }();
  return mode;
}

inline bool push_fits(int start, int rows) {
  const int boundary = (start + rows - 1 - kSealCold) / kBlock * kBlock;
  return boundary <= kSink + kBoundGroups * kIndexGroup;
}

inline size_t push_bytes(int rows) {
  return bounded_bytes() + (rows > kBoundRows ?
      attention_workspace(rows - kBoundRows, kBoundStride) * sizeof(float) : 0);
}

inline int push_tile(int start, int rows, size_t bytes) {
  // Check the last row of this entire RunTile, including any second slice.
  if (push_mode() == 2 && rows > kBoundRows && push_fits(start, rows) &&
      bytes >= push_bytes(kPushRows)) return kPushRows;
  return kBoundRows;
}

cudaError_t push_stage(const vsc_pool& pool, const int32_t* positions, int start,
                       int rows, int32_t* rank, int32_t* list, __half* k, __half* v,
                       bool second, cudaStream_t stream);
}  // namespace mlc::llm::volta_kv
