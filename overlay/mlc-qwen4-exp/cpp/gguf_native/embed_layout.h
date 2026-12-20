// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mlc::llm::gguf_native {
// TP2 vocabulary partitions are contiguous and include inactive padding.
// This check runs on the host, even when the scalar embedding shortcut is off.
struct EmbedLayout {
  static constexpr int rows = 124160, columns = 2048;
  static constexpr int row_bytes(int type) {
    return type == 8 ? columns / 32 * 34 : type == 13 ? columns / 256 * 176 : 0;
  }
  static bool possible(int64_t bytes) {
    return bytes == rows * row_bytes(8) || bytes == rows * row_bytes(13);
  }
  static int32_t word(const void* src, size_t i) {
    int32_t v;
    std::memcpy(&v, static_cast<const char*>(src) + 4 * i, 4);
    return v;
  }
  static bool valid(const void* desc, size_t desc_bytes, int64_t bytes) {
    if (!desc || desc_bytes != rows * 8 || !possible(bytes)) return false;
    const int type = word(desc, 1), size = row_bytes(type);
    if (!size || bytes != int64_t(rows) * size) return false;
    for (int i = 0; i < rows; ++i) {
      if (word(desc, 2*i) != i*size || word(desc, 2*i+1) != type) return false;
    }
    return true;
  }
};
}  // namespace mlc::llm::gguf_native
