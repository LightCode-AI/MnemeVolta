#include "support/qwen4_ple_gguf.h"

#include <gtest/gtest.h>

#include <array>
#include <sstream>

namespace {
using mlc::llm::qwen4_ple::DecodeRow;
using mlc::llm::qwen4_ple::FloatToHalf;
using mlc::llm::qwen4_ple::Layout;
using mlc::llm::qwen4_ple::Parse;

void AppendLE(std::string* bytes, uint64_t value, unsigned size) {
  for (unsigned i = 0; i < size; ++i) bytes->push_back(static_cast<char>(value >> (i * 8)));
}

void AppendString(std::string* bytes, const std::string& value) {
  AppendLE(bytes, value.size(), 8);
  *bytes += value;
}

std::string MakeTable(uint32_t alignment, uint32_t type, uint64_t rows) {
  std::string bytes = "GGUF";
  AppendLE(&bytes, 3, 4);
  AppendLE(&bytes, 1, 8);
  AppendLE(&bytes, 1, 8);
  AppendString(&bytes, "general.alignment");
  AppendLE(&bytes, 4, 4);
  AppendLE(&bytes, alignment, 4);
  AppendString(&bytes, "per_layer_token_embd.weight");
  AppendLE(&bytes, 2, 4);
  AppendLE(&bytes, 128, 8);
  AppendLE(&bytes, rows, 8);
  AppendLE(&bytes, type, 4);
  AppendLE(&bytes, 0, 8);
  bytes.resize(128 + 72 * 2);
  return bytes;
}

TEST(Qwen4PleGguf, ParsesAndRejectsInvalidPayload) {
  const std::string bytes = MakeTable(64, 20, 2);
  std::istringstream stream(bytes);
  Layout layout = Parse(stream, bytes.size());
  EXPECT_EQ(layout.offset, 128U);
  EXPECT_EQ(layout.rows, 2U);

  std::istringstream truncated(bytes);
  EXPECT_THROW(Parse(truncated, bytes.size() - 1), std::runtime_error);
  std::istringstream wrong_quant(MakeTable(64, 8, 2));
  EXPECT_THROW(Parse(wrong_quant, bytes.size()), std::runtime_error);
  std::istringstream wrong_alignment(MakeTable(63, 20, 2));
  EXPECT_THROW(Parse(wrong_alignment, bytes.size()), std::runtime_error);
  std::istringstream overflow(MakeTable(64, 20, UINT64_MAX));
  EXPECT_THROW(Parse(overflow, bytes.size()), std::runtime_error);
}

TEST(Qwen4PleGguf, DecodesScalesAndNibbles) {
  std::array<unsigned char, 72> packed{};
  std::array<uint16_t, 128> result{};
  for (size_t block = 0; block < 4; ++block) {
    packed[block * 18 + 1] = 0x38;  // binary16 0.5
    for (int i = 2; i < 18; ++i) packed[block * 18 + i] = 0xf0;
  }
  DecodeRow(packed.data(), result.data());
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_EQ(result[i], i % 32 < 16 ? FloatToHalf(-63.5f) : FloatToHalf(56.5f));
  }
  packed[0] = 1;
  packed[1] = 0;  // Smallest binary16 subnormal
  DecodeRow(packed.data(), result.data());
  EXPECT_EQ(result[0], uint16_t{0x807f});
  EXPECT_EQ(result[16], uint16_t{0x0071});
  packed[1] = 0x7c;
  EXPECT_THROW(DecodeRow(packed.data(), result.data()), std::runtime_error);
}
}  // namespace
