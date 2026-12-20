// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mlc::llm::gguf_native {
// Only for contiguous, descriptor-checked Q8_0 device tensors owned by the
// current worker. No conversion of the scale bits or quantized bytes.
inline constexpr std::size_t kCompact8Scratch = 6176u * 2176u;
inline void TransposeBlocks8(const uint8_t* src, uint8_t* dst, size_t groups, bool unpack) {
  for (size_t i=0;i<groups;++i) {
    const size_t code=32*i,scale=32*groups+2*i,raw=34*i;
    if(unpack) {
      std::memcpy(dst+raw,src+scale,2);
      std::memcpy(dst+raw+2,src+code,32);
    } else {
      std::memcpy(dst+scale,src+raw,2);
      std::memcpy(dst+code,src+raw+2,32);
    }
  }
}
}  // namespace mlc::llm::gguf_native
