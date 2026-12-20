// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>

namespace mlc::llm::volta_kv {

// Selection and split attention are ordered on the same CUDA stream. Each
// overwrites the shared workspace after its predecessor has finished, so the
// requirements combine by max, never by sum or by number of resident slots.
struct PrefillScratch {
  std::size_t bytes;
  int rows;
};

inline constexpr PrefillScratch PlanPrefillScratch(bool reuse, int append_rows,
                                                  std::size_t selection_bytes,
                                                  std::size_t attention_row_bytes) {
  if (!reuse || append_rows < 64 || !attention_row_bytes) return {selection_bytes, 0};
  // A 512-token chunk has slices of 224, 224 and 64 rows. Half a full slice
  // keeps each dispatch above the 16-row bulk cutoff without padding the tail.
  // Retain any wider tile that is already affordable at long context lengths.
  const auto target = static_cast<std::size_t>(std::min(append_rows, 112));
  const auto bytes = std::max(selection_bytes, target * attention_row_bytes);
  const int rows = static_cast<int>(
      std::min<std::size_t>(append_rows, bytes / attention_row_bytes));
  return {bytes, rows};
}

}  // namespace mlc::llm::volta_kv
