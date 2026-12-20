/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
#ifndef MLC_LLM_SUPPORT_QWEN4_PLE_GGUF_H_
#define MLC_LLM_SUPPORT_QWEN4_PLE_GGUF_H_

#include <cstdint>
#include <cstring>
#include <istream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace mlc::llm::qwen4_ple {

struct Layout {
  uint64_t rows;
  uint64_t offset;
  static constexpr int kDim = 128;
  static constexpr uint32_t kIQ4NL = 20, kQ5_0 = 6;
  static constexpr int kPackedRowBytes = 72;  // IQ4_NL only, retained for old callers.
  static constexpr int kQ5RowBytes = 88;
  uint32_t ggml_type = kIQ4NL;
  uint32_t row_bytes = kPackedRowBytes;
};

inline uint64_t ReadLE(std::istream& file, unsigned bytes) {
  uint64_t result = 0;
  for (unsigned i = 0; i < bytes; ++i) {
    int value = file.get();
    if (value == std::istream::traits_type::eof()) throw std::runtime_error("truncated GGUF header");
    result |= static_cast<uint64_t>(value) << (8 * i);
  }
  return result;
}

inline std::string ReadString(std::istream& file) {
  auto size = ReadLE(file, 8);
  if (size > 512) throw std::runtime_error("too large GGUF sidecar metadata string");
  std::string value(size, '\0');
  if (size != 0 && !file.read(value.data(), size)) throw std::runtime_error("truncated GGUF string");
  return value;
}

inline Layout Parse(std::istream& file, uint64_t file_size) {
  if (ReadLE(file, 4) != 0x46554747U || ReadLE(file, 4) != 3 || ReadLE(file, 8) != 1) {
    throw std::runtime_error("expected a little-endian GGUF v3 with exactly one PLE tensor");
  }
  auto count = ReadLE(file, 8);
  if (count > 32) throw std::runtime_error("too many GGUF PLE sidecar metadata entries");
  uint64_t alignment = 32;
  std::unordered_set<std::string> keys;
  while (count-- != 0) {
    auto key = ReadString(file);
    auto type = ReadLE(file, 4);
    if (!keys.insert(key).second) throw std::runtime_error("duplicate GGUF metadata key");
    if (key == "general.alignment") {
      if (type != 4) throw std::runtime_error("GGUF general.alignment must be UINT32");
      alignment = ReadLE(file, 4);
      continue;
    }
    switch (type) {
      case 0: case 1: case 7: ReadLE(file, 1); break;
      case 2: case 3: ReadLE(file, 2); break;
      case 4: case 5: case 6: ReadLE(file, 4); break;
      case 8: ReadString(file); break;
      case 10: case 11: case 12: ReadLE(file, 8); break;
      default: throw std::runtime_error("unsupported GGUF PLE sidecar metadata type");
    }
  }
  if (alignment < 8 || alignment > 65536 || (alignment & (alignment - 1)) != 0) {
    throw std::runtime_error("invalid GGUF alignment");
  }
  if (ReadString(file) != "per_layer_token_embd.weight" || ReadLE(file, 4) != 2 ||
      ReadLE(file, 8) != Layout::kDim) {
    throw std::runtime_error("expected GGUF per_layer_token_embd.weight with row width 128");
  }
  auto rows = ReadLE(file, 8);
  const auto ggml_type = static_cast<uint32_t>(ReadLE(file, 4));
  if ((ggml_type != Layout::kIQ4NL && ggml_type != Layout::kQ5_0) || !rows || rows > 0x7fffffffU) {
    throw std::runtime_error("expected IQ4_NL or Q5_0 PLE rows with positive int32 row count");
  }
  const uint32_t row_bytes = ggml_type == Layout::kQ5_0 ? Layout::kQ5RowBytes : Layout::kPackedRowBytes;
  auto offset = ReadLE(file, 8);
  const std::streamoff position = file.tellg();
  if (position < 0) throw std::runtime_error("invalid GGUF PLE header position");
  const uint64_t info_end = static_cast<uint64_t>(position);
  uint64_t data_start = (info_end + alignment - 1) & ~(alignment - 1);
  if (offset % alignment != 0 || data_start > file_size || offset > file_size - data_start) {
    throw std::runtime_error("invalid GGUF PLE payload offset");
  }
  offset += data_start;
  // Up to one final padding region is allowed, but no extra payload or partial table.
  uint64_t remaining = file_size - offset;
  if (rows > remaining / row_bytes || remaining - rows * row_bytes >= alignment ||
      (remaining != rows * row_bytes && remaining % alignment != 0)) {
    throw std::runtime_error("GGUF PLE payload size does not match row count");
  }
  return {rows, offset, ggml_type, row_bytes};
}

inline uint32_t RoundHalf(uint32_t value, unsigned shift) {
  const uint32_t round_bit = 1U << (shift - 1);
  return (value + round_bit - 1 + ((value >> shift) & 1)) >> shift;
}

inline uint16_t FloatToHalf(float value) {
  static_assert(sizeof(float) == sizeof(uint32_t));
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = (bits >> 16) & 0x8000U;
  const uint32_t fraction = bits & 0x7fffffU;
  int exponent = static_cast<int>((bits >> 23) & 0xffU) - 112;
  if (exponent >= 31) return sign | 0x7c00U;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    return sign | RoundHalf(fraction | 0x800000U, 14 - exponent);
  }
  return sign | ((exponent << 10) + RoundHalf(fraction, 13));
}

inline void DecodeRow(const unsigned char* packed, uint16_t* decoded) {
  // GGML IQ4_NL stores one IEEE binary16 scale and 16 code bytes per 32-value block.
  constexpr int kCode[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,   13,   25,  38,  53,  69,  89, 113};
  for (int block = 0; block < Layout::kDim / 32; ++block, packed += 18, decoded += 32) {
    const uint16_t raw = packed[0] | (static_cast<uint16_t>(packed[1]) << 8);
    const int exponent = (raw >> 10) & 31;
    const int significand = (raw & 1023) + (exponent ? 1024 : 0);
    if (exponent == 31) throw std::runtime_error("nonfinite GGUF IQ4_NL scale");
    // Exact power-of-two scaling, including half subnormals.
    uint32_t power_bits = static_cast<uint32_t>((exponent ? exponent : 1) + 102) << 23;
    float power;
    std::memcpy(&power, &power_bits, sizeof(power));
    const float scale = (raw & 0x8000U ? -power : power) * significand;
    for (int j = 0; j < 16; ++j) {
      decoded[j] = FloatToHalf(scale * kCode[packed[2 + j] & 15]);
      decoded[j + 16] = FloatToHalf(scale * kCode[packed[2 + j] >> 4]);
      if ((decoded[j] & 0x7c00U) == 0x7c00U || (decoded[j + 16] & 0x7c00U) == 0x7c00U) {
        throw std::runtime_error("GGUF IQ4_NL value overflows FP16");
      }
    }
  }
}

// GGML Q5_0: FP16 scale, 32 high bits in little-endian order, then
// 16 bytes pairing j with j+16. Decode by byte, including unaligned rows.
inline void DecodeRowQ5_0(const unsigned char* packed, uint16_t* decoded) {
  for (int block = 0; block < Layout::kDim / 32; ++block, packed += 22, decoded += 32) {
    const uint16_t raw = packed[0] | (static_cast<uint16_t>(packed[1]) << 8);
    const int exponent = (raw >> 10) & 31;
    if (exponent == 31) throw std::runtime_error("nonfinite GGUF Q5_0 scale");
    const int significand = (raw & 1023) + (exponent ? 1024 : 0);
    const uint32_t power_bits = static_cast<uint32_t>((exponent ? exponent : 1) + 102) << 23;
    float power;
    std::memcpy(&power, &power_bits, sizeof(power));
    // Integer significand times a 5-bit code is exact in FP32. Use the
    // existing nearest-even conversion only once, retaining signed zero.
    const float scale = (raw & 0x8000U ? -power : power) * significand;
    for (int j = 0; j < 32; ++j) {
      const int lo = (packed[6 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15;
      const int hi = (packed[2 + j / 8] >> (j & 7)) & 1;
      const int q = (lo | (hi << 4)) - 16;
      const uint16_t value = FloatToHalf(scale * q);
      if ((value & 0x7c00U) == 0x7c00U) throw std::runtime_error("GGUF Q5_0 value overflows FP16");
      decoded[j] = value;
    }
  }
}

using RowDecoder = void (*)(const unsigned char*, uint16_t*);

inline RowDecoder ScalarDecoder(const Layout& layout) {
  if (layout.ggml_type == Layout::kIQ4NL && layout.row_bytes == Layout::kPackedRowBytes)
    return DecodeRow;
  if (layout.ggml_type == Layout::kQ5_0 && layout.row_bytes == Layout::kQ5RowBytes)
    return DecodeRowQ5_0;
  throw std::runtime_error("inconsistent GGUF PLE row layout");
}

inline void DecodePackedRow(const Layout& layout, const unsigned char* packed, uint16_t* decoded) {
  ScalarDecoder(layout)(packed, decoded);
}

}  // namespace mlc::llm::qwen4_ple
#endif  // MLC_LLM_SUPPORT_QWEN4_PLE_GGUF_H_
