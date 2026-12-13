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
#ifndef MLC_LLM_SUPPORT_QWEN4_PLE_FAST_H_
#define MLC_LLM_SUPPORT_QWEN4_PLE_FAST_H_

#include "qwen4_ple_gguf.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#include <cpuid.h>
#include <immintrin.h>
#define MLC_QWEN4_PLE_AVX2 __attribute__((target("avx2,f16c")))
#endif

namespace mlc::llm::qwen4_ple {

#ifdef MLC_QWEN4_PLE_AVX2
namespace detail {

// The AVX2 builtin also checks OS support for YMM state. Some Clang versions do
// not accept "f16c" in __builtin_cpu_supports, so check that bit separately.
inline bool HasAvx2F16c() {
  unsigned eax, ebx, ecx, edx;
  return __builtin_cpu_supports("avx2") && __get_cpuid(1, &eax, &ebx, &ecx, &edx) &&
         (ecx & bit_F16C) != 0;
}

MLC_QWEN4_PLE_AVX2 inline void StoreEight(__m128i codes, __m256 scale, uint16_t* dst) {
  // An 11-bit significand times an IQ4_NL integer fits exactly in binary32.
  // F16C rounds once to nearest/even, including signed zero and half subnormals.
  const __m256 values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
  const __m128i halves = _mm256_cvtps_ph(_mm256_mul_ps(values, scale), _MM_FROUND_TO_NEAREST_INT);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), halves);
}

MLC_QWEN4_PLE_AVX2 inline void DecodeRowAvx2(const unsigned char* packed, uint16_t* decoded) {
  const __m128i table = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10,
                                     1, 13, 25, 38, 53, 69, 89, 113);
  const __m128i mask = _mm_set1_epi8(15);
  for (int block = 0; block < Layout::kDim / 32; ++block) {
    const unsigned char* src = packed + block * 18;
    uint16_t* dst = decoded + block * 32;
    const uint16_t raw = src[0] | (static_cast<uint16_t>(src[1]) << 8);
    // |scale| <= 512 implies |product| <= 512*127 = 65024. For larger
    // magnitudes (including Inf/NaN), replay the row with DecodeRow's exact
    // per-code overflow checks, first-error order and partial writes.
    if ((raw & 0x7fffU) > 0x6000U) return DecodeRow(packed, decoded);
    const __m256 scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(raw)));
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
    const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
    const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
    StoreEight(lo, scale, dst);
    StoreEight(_mm_srli_si128(lo, 8), scale, dst + 8);
    StoreEight(hi, scale, dst + 16);
    StoreEight(_mm_srli_si128(hi, 8), scale, dst + 24);
  }
}

}  // namespace detail
#endif

inline bool FastAvailable() {
#ifdef MLC_QWEN4_PLE_AVX2
  static const bool available = detail::HasAvx2F16c();
  return available;
#else
  return false;
#endif
}

inline void DecodeRowFast(const unsigned char* packed, uint16_t* decoded) {
#ifdef MLC_QWEN4_PLE_AVX2
  if (FastAvailable()) return detail::DecodeRowAvx2(packed, decoded);
#endif
  DecodeRow(packed, decoded);
}

}  // namespace mlc::llm::qwen4_ple

#undef MLC_QWEN4_PLE_AVX2
#endif  // MLC_LLM_SUPPORT_QWEN4_PLE_FAST_H_
