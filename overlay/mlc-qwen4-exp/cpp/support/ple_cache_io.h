// SPDX-License-Identifier: Apache-2.0
// Linux-only, opt-in I/O for immutable native rank shards and the shared PLE.
#pragma once
#if defined(__linux__) && !defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace mlc::llm::ple_cache {

inline bool Enabled() {
  const char* mode = std::getenv("MLC_NATIVE_PLE_PAGES");
  return mode && std::strcmp(mode, "1") == 0;
}

// Opt in only on a machine with room for the immutable TP2 shards AND
// the quantized PLE table. Keep small-memory deployments on the old policy.
inline bool CoResident() {
  const char* mode = std::getenv("MLC_NATIVE_HOST64");
  return Enabled() && mode && std::strcmp(mode, "1") == 0 &&
         ::sysconf(_SC_PHYS_PAGES) > 0 && ::sysconf(_SC_PAGESIZE) == 4096 &&
         ::sysconf(_SC_PHYS_PAGES) >= 48L * 1024 * 1024 / 4;
}

struct Stats {
  size_t cached = 0, direct = 0, buffered = 0, runs = 0;
};

struct File {
  explicit File(const std::string& path, int flags) : fd(::open(path.c_str(), flags | O_CLOEXEC)) {}
  ~File() { if (fd != -1) ::close(fd); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  int fd;
};

struct Range {
  size_t offset, bytes;
  bool direct;
};

// Coalesce adjacent pages and split large runs for queue depth. The final
// partial page must go through the buffered fd, never past the end of file.
inline std::vector<Range> Plan(const std::vector<unsigned char>& resident, size_t bytes,
                               size_t page, bool preload, Stats* stats) {
  constexpr size_t kBatch = 2 * 1024 * 1024;
  std::vector<Range> work;
  for (size_t i = 0; i < resident.size();) {
    const bool hot = (resident[i] & 1) != 0;
    const size_t start = i * page;
    ++i;
    while (i < resident.size() && ((resident[i] & 1) != 0) == hot && i * page - start < kBatch) ++i;
    const size_t end = std::min(bytes, i * page);
    if (hot) {
      stats->cached += end - start;
      if (preload) continue;
    }
    const size_t direct = (!hot && !preload) ? (end - start) / page * page : 0;
    if (direct) work.push_back({start, direct, true});
    if (start + direct < end) work.push_back({start + direct, end - start - direct, false});
  }
  stats->runs = work.size();
  return work;
}

inline bool ReadAll(int fd, char* dst, size_t n, size_t offset) {
  while (n != 0) {
    const ssize_t got = ::pread(fd, dst, n, static_cast<off_t>(offset));
    if (got == -1 && errno == EINTR) continue;
    if (got <= 0) return false;
    offset += got;
    dst += got;
    n -= got;
  }
  return true;
}

// For a shard, return every original byte, including cached pages. For PLE,
// only bring absent pages into the kernel's shared, evictable file cache.
// mincore is a scheduling hint only: never use a snapshot as a data source.
inline bool Transfer(int fd, int direct_fd, size_t bytes, char* dst, Stats* stats) {
  const long page = ::sysconf(_SC_PAGESIZE);
  if (page != 4096 || !bytes || fd < 0) return false;
  const bool preload = dst == nullptr;
  std::vector<unsigned char> resident((bytes - 1) / page + 1);
  void* map = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) return false;
  const int rc = ::mincore(map, bytes, resident.data());
  ::munmap(map, bytes);
  if (rc != 0) return false;
  Stats result;
  const auto work = Plan(resident, bytes, page, preload, &result);
  std::atomic<size_t> cursor{0}, direct_bytes{0}, buffered_bytes{0};
  std::atomic<bool> ok{true};
  const auto worker = [&]() {
    constexpr size_t kBatch = 2 * 1024 * 1024;
    void* storage = nullptr;
    if (::posix_memalign(&storage, page, kBatch) != 0) {
      ok.store(false);
      return;
    }
    std::unique_ptr<void, decltype(&std::free)> owner(storage, &std::free);
    auto* scratch = static_cast<char*>(storage);
    while (ok.load()) {
      const size_t i = cursor.fetch_add(1);
      if (i >= work.size()) break;
      const auto& r = work[i];
      if (r.direct && direct_fd >= 0 && ReadAll(direct_fd, scratch, r.bytes, r.offset)) {
        std::memcpy(dst + r.offset, scratch, r.bytes);
        direct_bytes.fetch_add(r.bytes);
      } else {
        // Handles unsupported direct I/O, including an alignment mismatch.
        if (!ReadAll(fd, preload ? scratch : dst + r.offset, r.bytes, r.offset)) {
          ok.store(false);
          break;
        }
        buffered_bytes.fetch_add(r.bytes);
      }
    }
  };
  if (!work.empty()) {
    std::vector<std::thread> pool;
    const size_t count = std::min<size_t>(preload ? 8 : 4, work.size());
    pool.reserve(count - 1);
    try {
      for (size_t i = 1; i < count; ++i) pool.emplace_back(worker);
    } catch (const std::system_error&) {
      // Continue with fewer readers if the OS cannot create another thread.
    }
    worker();
    for (auto& t : pool) t.join();
  }
  result.direct = direct_bytes.load();
  result.buffered = buffered_bytes.load();
  if (!ok.load() || result.buffered + result.direct + (preload ? result.cached : 0) != bytes) {
    return false;
  }
  *stats = result;
  return true;
}

inline bool LoadShard(const std::string& path, size_t bytes, std::string* buffer, Stats* stats) {
  File file(path, O_RDONLY);
  struct stat st{};
  if (file.fd < 0 || ::fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      static_cast<size_t>(st.st_size) != bytes) return false;
  if (CoResident()) {
    // Buffered reads populate the shared cache even on the first launch.
    buffer->resize(bytes);
    return Transfer(file.fd, -1, bytes, buffer->data(), stats);
  }
  File direct(path, O_RDONLY | O_DIRECT);
  struct stat other{};
  if (direct.fd >= 0 && (::fstat(direct.fd, &other) || st.st_dev != other.st_dev ||
                        st.st_ino != other.st_ino || st.st_size != other.st_size)) return false;
  ::posix_fadvise(file.fd, 0, 0, POSIX_FADV_RANDOM);
  buffer->resize(bytes);
  return Transfer(file.fd, direct.fd, bytes, buffer->data(), stats);
}
}  // namespace mlc::llm::ple_cache
#endif
