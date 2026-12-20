// SPDX-License-Identifier: Apache-2.0
// Standalone host regression test, no TVM/CUDA installation required.
#include "../../cpp/sealkv/prefill_scratch.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iostream>

using mlc::llm::volta_kv::PlanPrefillScratch;

constexpr std::size_t kRowBytes = 17 * 8 * 258 * sizeof(float);
constexpr auto kMeasured = PlanPrefillScratch(true, 224, 1598208, kRowBytes);
static_assert(kRowBytes == 140352);
static_assert(1598208 / kRowBytes == 11);
static_assert(kMeasured.rows == 112 && kMeasured.bytes == 15719424);
static_assert(PlanPrefillScratch(true, 224, kRowBytes * 160, kRowBytes).rows == 160);
static_assert(PlanPrefillScratch(true, 224, kRowBytes * 300, kRowBytes).rows == 224);
static_assert(PlanPrefillScratch(true, 64, 4096, kRowBytes).rows == 64);
static_assert(PlanPrefillScratch(true, 63, 4096, kRowBytes).rows == 0);
static_assert(PlanPrefillScratch(false, 224, 4096, kRowBytes).bytes == 4096);
static_assert(PlanPrefillScratch(true, 224, 4096, 0).rows == 0);

int main() {
  std::size_t checks = 0;
  for (int splits = 1; splits <= 17; ++splits) {
    const std::size_t row_bytes = splits * 8 * 258 * sizeof(float);
    for (int append = 8; append <= 224; ++append) {
      for (int rows = 0; rows <= 256; ++rows) {
        for (bool use : {false, true}) {
          const std::size_t selection = rows * row_bytes + 256;
          const auto plan = PlanPrefillScratch(use, append, selection, row_bytes);
          assert(plan.bytes >= selection);
          if (!use || append < 64) {
            assert(plan.rows == 0 && plan.bytes == selection);
          } else {
            assert(plan.rows >= std::min(append, 112) && plan.rows <= append);
            assert(plan.rows * row_bytes <= plan.bytes);
            assert(plan.rows >= std::min(append, rows));
            if (selection >= row_bytes * 112) assert(plan.bytes == selection);
          }
          ++checks;
        }
      }
    }
  }
  std::cout << "Prefill scratch PASS " << checks << " cases\n";
}
