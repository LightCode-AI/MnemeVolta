// SPDX-License-Identifier: Apache-2.0
#include "../../cpp/gguf_native/compact8.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
#include <algorithm>

int main() {
  using namespace mlc::llm::gguf_native;
  static_assert(kCompact8Scratch==13438976);
  size_t bytes=0;
  for (const size_t groups : {1u,63u,64u,65u,65536u,2048u*64u,6176u*64u}) {
    std::vector<uint8_t> original(34*groups),recovered(original.size()+16,0x56);
    std::vector<uint8_t> planes(original.size()+16,0xa3);
    for (size_t g=0;g<groups;++g) {
      // Include every possible half scale bit pattern, signed zeros, and NaNs.
      original[34*g]=uint8_t(g);
      original[34*g+1]=uint8_t(g>>8);
      for (int i=0;i<32;++i) original[34*g+2+i]=uint8_t(17*i+39*g+(g>>9));
    }
    TransposeBlocks8(original.data(),planes.data(),groups,false);
    for (size_t g=0;g<groups;++g) {
      assert(!std::memcmp(planes.data()+32*g,original.data()+34*g+2,32));
      assert(!std::memcmp(planes.data()+32*groups+2*g,original.data()+34*g,2));
    }
    TransposeBlocks8(planes.data(),recovered.data(),groups,true);
    assert(std::equal(original.begin(),original.end(),recovered.begin()));
    for (size_t i=original.size();i<planes.size();++i) {
      assert(planes[i]==0xa3 && recovered[i]==0x56);
    }
    bytes+=original.size();
  }
  std::printf("PASS compact8 %zu bytes\n",bytes);
}
