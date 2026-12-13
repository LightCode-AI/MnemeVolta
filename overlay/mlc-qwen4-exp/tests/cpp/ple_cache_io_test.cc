// SPDX-License-Identifier: Apache-2.0
// g++ -O3 -std=c++17 -pthread -Icpp tests/cpp/ple_cache_io_test.cc -o ple_cache_io_test
#include "support/ple_cache_io.h"

#include <cstdio>
#include <stdexcept>
#include <random>

namespace io = mlc::llm::ple_cache;

void Check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

// No global cache flush: only give the kernel hints on our private fixture.
int main() {
  constexpr size_t page = 4096;
  std::mt19937 gen(8902);
  for (size_t n : {1, 4095, 4096, 4097, 8192, 2097152, 2097153, 8321497}) {
    std::vector<unsigned char> resident((n + page - 1) / page);
    for (int type = 0; type < 4; ++type) {
      for (size_t i = 0; i < resident.size(); ++i) {
        resident[i] = type == 0 ? 0 : type == 1 ? 1 : type == 2 ? i % 2 : gen() & 1;
      }
      for (bool preload : {false, true}) {
        io::Stats stats;
        const auto ranges = io::Plan(resident, n, page, preload, &stats);
        std::vector<int> covered(resident.size());
        size_t bytes = 0;
        for (const auto& r : ranges) {
          Check(r.bytes && r.bytes <= 2*1024*1024 && r.offset % page == 0 && r.offset + r.bytes <= n,
                "extent bounds");
          Check(!r.direct || (r.bytes % page == 0 && !preload), "unaligned direct extent");
          for (size_t j = r.offset; j < r.offset + r.bytes; j += page) {
            Check(!r.direct || !resident[j/page], "direct read of a resident page");
            ++covered[j/page];
          }
          bytes += r.bytes;
        }
        Check(bytes + (preload ? stats.cached : 0) == n, "bad byte total");
        for (size_t i = 0; i < covered.size(); ++i) {
          Check(covered[i] == int(!preload || !resident[i]), "duplicate or missing page");
        }
      }
    }
  }
  std::puts("PASS: 64 range plans, hot/cold/mixed pages, alignment and partial EOF");
  // The supplied fd is created exclusively here. No model files are touched.
  char name[] = "./ple-cache-test-XXXXXX";
  const int fd = ::mkstemp(name);
  Check(fd >= 0, "mkstemp");
  struct Cleanup {
    int fd;
    const char* name;
    ~Cleanup() { ::close(fd); ::unlink(name); }
  } cleanup{fd, name};
  const size_t n = 12 * 1024 * 1024 + 137;
  std::string src(n, 0), got(n, 0);
  for (auto& c : src) c = char(gen());
  Check(::write(fd, src.data(), n) == ssize_t(n) && ::fsync(fd) == 0, "write fixture");
  io::Stats s;
  Check(!io::LoadShard(name, n + 1, &got, &s), "wrong length accepted");
  Check(!io::ReadAll(fd, got.data(), 10, n - 5), "short read accepted");
  for (int round = 0; round < 3; ++round) {
    if (round) {
      const size_t stride = round == 1 ? 64*page : 512*page;
      for (size_t i = 0; i + stride < n; i += 2*stride) {
        ::posix_fadvise(fd, i, stride, POSIX_FADV_DONTNEED);
      }
    }
    got.assign(n, 0);
    Check(io::LoadShard(name, n, &got, &s) && got == src, "mixed shard bytes changed");
    std::printf("fixture %d cached=%zu direct=%zu buffered=%zu runs=%zu\n",
                round, s.cached, s.direct, s.buffered, s.runs);
    Check(io::Transfer(fd, -1, n, nullptr, &s) && s.cached + s.buffered == n, "refill");
    got.assign(n, 0);
    Check(io::Transfer(fd, -1, n, got.data(), &s) && got == src && !s.direct, "fallback");
  }
  std::puts("PASS: byte-exact shard, disabled direct IO, short reads and refill");
}
