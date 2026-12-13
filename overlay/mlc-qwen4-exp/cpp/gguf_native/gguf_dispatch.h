// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace mlc::llm::gguf_native {
// Set only in a Disco worker after validating every column map in its native
// rank checkpoint. Reset on every native load; never assume metadata identity.
inline thread_local bool all_columns_identity = false;
}  // namespace mlc::llm::gguf_native
