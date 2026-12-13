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
// Standalone: g++ -std=c++17 -O3 -Icpp tests/cpp/qwen4_ple_fast_test.cc -o ple_test
#include "support/qwen4_ple_fast.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using mlc::llm::qwen4_ple::DecodeRow;
using mlc::llm::qwen4_ple::DecodeRowFast;
using mlc::llm::qwen4_ple::FastAvailable;
using mlc::llm::qwen4_ple::Layout;
using Decoder = void (*)(const unsigned char*, uint16_t*);

void SetScale(unsigned char* block, uint16_t scale) {
  block[0] = static_cast<unsigned char>(scale);
  block[1] = static_cast<unsigned char>(scale >> 8);
}

enum Result { kValid, kOverflow, kNonfinite };

Result Run(Decoder decode, const unsigned char* packed, uint16_t* out) {
  try {
    decode(packed, out);
    return kValid;
  } catch (const std::runtime_error& e) {
    if (std::strcmp(e.what(), "GGUF IQ4_NL value overflows FP16") == 0) return kOverflow;
    if (std::strcmp(e.what(), "nonfinite GGUF IQ4_NL scale") == 0) return kNonfinite;
    throw;
  }
}

void TestAllScalesAndCodes() {
  // Offsets of one byte and one uint16_t deliberately misalign both SIMD pointers.
  alignas(32) unsigned char storage[Layout::kPackedRowBytes + 1]{};
  unsigned char* packed = storage + 1;
  alignas(32) std::array<uint16_t, Layout::kDim + 2> reference, actual;
  unsigned counts[3]{};
  for (unsigned raw = 0; raw < 65536; ++raw) {
    for (unsigned code = 0; code < 16; ++code) {
      // Place the probed scale in every block position. Other blocks exercise
      // distinct lane orders with signed zeros and the smallest subnormals.
      constexpr uint16_t scales[] = {0, 0x8000, 1, 0x8001};
      for (unsigned b = 0; b < 4; ++b) {
        unsigned char* block = packed + b * 18;
        SetScale(block, scales[b]);
        for (int j = 0; j < 16; ++j) {
          block[2 + j] = static_cast<unsigned char>(j | ((15 - j) << 4));
        }
      }
      unsigned char* block = packed + ((raw + code) % 4) * 18;
      SetScale(block, static_cast<uint16_t>(raw));
      std::memset(block + 2, code * 0x11, 16);
      reference.fill(0xdead);
      actual.fill(0xdead);
      const Result expected = Run(DecodeRow, packed, reference.data() + 1);
      const Result got = Run(DecodeRowFast, packed, actual.data() + 1);
      // Compare all bits, including both guards and partial writes on error.
      if (got != expected || actual != reference) {
        std::fprintf(stderr, "scale=0x%04x code=%u expected=%d actual=%d\n", raw, code,
                     expected, got);
        throw std::runtime_error("IQ4_NL mismatch");
      }
      ++counts[got];
    }
  }
  std::printf("scales=65536 codes=16 valid=%u overflow=%u nonfinite=%u mismatches=0\n",
              counts[kValid], counts[kOverflow], counts[kNonfinite]);
}

void TestBoundaries() {
  unsigned char packed[Layout::kPackedRowBytes]{};
  uint16_t decoded[Layout::kDim];
  for (int i = 0; i < 4; ++i) {
    constexpr uint16_t scales[] = {0x8000, 1, 0x8001, 0x6000};
    SetScale(packed + i * 18, scales[i]);
    std::memset(packed + i * 18 + 2, 0xf0, 16);
  }
  DecodeRowFast(packed, decoded);
  if (decoded[0] != 0 || decoded[16] != 0x8000 || decoded[32] != 0x807f ||
      decoded[48] != 0x0071 || decoded[64] != 0x007f || decoded[80] != 0x8071 ||
      decoded[96] != 0xfbf0) {
    throw std::runtime_error("signed zero, subnormal or scale boundary mismatch");
  }
  // Code 8 multiplies by one. Check a valid large scale, then an overflow
  // in the last high nibble of a block preceding a non-finite scale.
  SetScale(packed + 18, 0x7bff);
  std::memset(packed + 20, 0x88, 16);
  DecodeRowFast(packed, decoded);
  if (decoded[63] != 0x7bff) throw std::runtime_error("maximum finite half mismatch");
  packed[35] = 0xf8;
  SetScale(packed + 36, 0x7c00);
  if (Run(DecodeRowFast, packed, decoded) != kOverflow) throw std::runtime_error("error order");
  packed[35] = 0x88;
  if (Run(DecodeRowFast, packed, decoded) != kNonfinite) throw std::runtime_error("missed Inf");
}

void Benchmark() {
  constexpr int kRows = 32768;
  constexpr int kTrials = 9;
  std::mt19937 rng(42);
  std::vector<unsigned char> packed(kRows * Layout::kPackedRowBytes);
  for (unsigned char& byte : packed) byte = static_cast<unsigned char>(rng());
  for (int b = 0; b < kRows * 4; ++b) {
    const unsigned sign = rng() & 0x8000u;
    SetScale(packed.data() + 18 * b, static_cast<uint16_t>(sign | (rng() % 0x3c00u)));
  }
  std::vector<uint16_t> reference(kRows * Layout::kDim), actual(reference.size());
  auto time = [&](Decoder decode, uint16_t* out) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRows; ++i) {
      decode(packed.data() + i * Layout::kPackedRowBytes, out + i * Layout::kDim);
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(elapsed).count() / kRows;
  };
  std::array<double, kTrials> portable, fast;
  // Warm both paths, alternate order, and consume every output outside timing.
  for (int trial = -1; trial < kTrials; ++trial) {
    double a, b;
    if (trial % 2 == 0) {
      a = time(DecodeRow, reference.data());
      b = time(DecodeRowFast, actual.data());
    } else {
      b = time(DecodeRowFast, actual.data());
      a = time(DecodeRow, reference.data());
    }
    if (reference != actual) throw std::runtime_error("random batch mismatch");
    if (trial >= 0) {
      portable[trial] = a;
      fast[trial] = b;
    }
  }
  std::sort(portable.begin(), portable.end());
  std::sort(fast.begin(), fast.end());
  const double a = portable[kTrials / 2], b = fast[kTrials / 2];
  std::printf("rows=%d trials=%d median_ns_per_row portable=%.2f dispatched=%.2f speedup=%.2fx\n",
              kRows, kTrials, a, b, a / b);
}
}  // namespace

int main() {
  std::printf("avx2_f16c=%d\n", static_cast<int>(FastAvailable()));
  TestBoundaries();
  TestAllScalesAndCodes();
  Benchmark();
  return 0;
}
