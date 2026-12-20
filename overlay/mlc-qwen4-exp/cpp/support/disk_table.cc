// Modified for Qwen4 Volta: native GGUF and SM70 TP2 integration. See NOTICE.
/*!
 * \file support/disk_table.cc
 * \brief Embedding tables that stay on disk and are read a few rows at a time.
 *
 * File layout: a 4096-byte header (`Header` below), then `rows * dim` values row-major in the
 * table's dtype. The header is one page so that a row whose size divides the page size never
 * straddles two pages: one cold row is one page read.
 *
 * By default RowReader handles uncached pages. The opt-in high-RAM Qwen4
 * path reads an immutable, prefaulted GGUF through a shared file mapping.
 */
#include "disk_table.h"

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/tensor.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "json_parser.h"
#include "ple_cache_io.h"
#include "qwen4_ple_gguf.h"
#include "qwen4_ple_fast.h"

#if defined(__unix__) || defined(__APPLE__)
#define MLC_DISK_TABLE_HAS_POSIX 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define MLC_DISK_TABLE_HAS_POSIX 0
#endif

// Non-blocking reads with a stall watchdog (see RowReader) need preadv2(RWF_NOWAIT), thread
// affinity and Linux native AIO.
#if defined(__linux__) && !defined(__ANDROID__)
#define MLC_DISK_TABLE_HAS_NOWAIT 1
#ifdef MLC_QWEN4_VOLTA_QSA
#include <cuda_runtime_api.h>
#include <tvm/runtime/device_api.h>
#endif
#include <type_traits>
#include <linux/aio_abi.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>

#include <condition_variable>
#include <exception>
#include <future>
#include <system_error>
#include <thread>
#else
#define MLC_DISK_TABLE_HAS_NOWAIT 0
#endif

namespace mlc {
namespace llm {

using tvm::ffi::String;
using tvm::runtime::Tensor;

namespace {

constexpr size_t kHeaderBytes = 4096;
constexpr char kMagic[8] = {'M', 'L', 'C', 'D', 'T', 'B', 'L', '1'};

/*! \brief On-disk header, little-endian, padded with zeros to kHeaderBytes. */
struct Header {
  char magic[8];
  uint64_t rows;
  uint64_t dim;
  uint32_t dtype_code;  // DLDataTypeCode
  uint32_t dtype_bits;
};

/*! \brief What a read needs to know about the table file. */
struct TableFile {
  int fd = -1;         // buffered
  int direct_fd = -1;  // O_DIRECT, for the stall watchdog; -1 if the filesystem has none
  size_t file_bytes = 0;
  size_t row_bytes = 0;
  size_t data_offset = kHeaderBytes;
};

#if MLC_DISK_TABLE_HAS_NOWAIT
/*!
 * \brief Reads rows through the page cache without ever sleeping on one page's I/O.
 *
 * Why not just `pread` (or touch a mapping): on the machine this was built for (Jetson AGX
 * Orin, NVMe behind the Tegra PCIe controller, threaded NVMe interrupts) roughly one cold
 * single-page read in 10,000 loses its completion interrupt. The drive has answered, nobody
 * is told, and the reader sleeps until the kernel's 30 s command timeout polls the queue
 * ("nvme0: I/O tag ... timeout, completion polled" in the kernel log). Bulk reads never
 * notice: the next completion on the same queue delivers the lost one with it. A table read
 * is 16 isolated pages per token and then silence, so a voice agent would freeze for half a
 * minute every thousand tokens or so.
 *
 * So: ask for a row with RWF_NOWAIT; if its page is not cached, start the read
 * (POSIX_FADV_WILLNEED) and come back for it. While rows are outstanding, poll. If nothing
 * arrives for a millisecond -- a lone page takes ~0.1 ms -- do on purpose what bulk reads do
 * by accident: submit one more read (asynchronous, O_DIRECT) from this CPU, whose queue the
 * outstanding reads are on, so that its interrupt flushes the stuck completion. If the
 * thread has since moved to another CPU that misses; the next step sends one from every CPU.
 * Last resort, an ordinary blocking read.
 *
 * It runs on the calling thread. Handing a decode step's 16 rows to helper threads was
 * measured and dropped: 1.5% of fully-cached reads then took 1-4 ms waiting for a helper to
 * be scheduled, against 0.04 ms inline.
 */
class RowReader {
 public:
  /*!
   * \brief dst[i] = row index[i] for i in [begin, end).
   * \return How many times the watchdog had to step in.
   */
  static int64_t Read(const TableFile& file, const int32_t* index, char* dst, int64_t begin,
                      int64_t end) {
    static thread_local std::vector<int64_t> pending;
    pending.clear();
    for (int64_t i = begin; i < end; ++i) {
      if (!TryRow(file, index[i], dst + static_cast<size_t>(i) * file.row_bytes, true)) {
        pending.push_back(i);
      }
    }
    if (pending.empty()) return 0;

    using Clock = std::chrono::steady_clock;
    const auto patience = std::chrono::microseconds(1000);
    auto last_progress = Clock::now();
    int stage = 0;
    int64_t kicks = 0;
    while (!pending.empty()) {
      struct timespec nap = {0, 20 * 1000};
      ::nanosleep(&nap, nullptr);
      size_t kept = 0;
      for (int64_t i : pending) {
        if (!TryRow(file, index[i], dst + static_cast<size_t>(i) * file.row_bytes, false)) {
          pending[kept++] = i;
        }
      }
      bool progressed = kept < pending.size();
      pending.resize(kept);
      auto now = Clock::now();
      if (progressed) {
        last_progress = now;
        stage = 0;
        continue;
      }
      auto waited = now - last_progress;
      if (stage == 0 && waited > patience) {
        KickHere(file);
        stage = 1;
        ++kicks;
      } else if (stage == 1 && waited > 2 * patience) {
        KickEveryCpu(file);
        stage = 2;
        ++kicks;
      } else if (stage == 2 && waited > 8 * patience) {
        // Not a lost interrupt, then (a read that could not be started, say). Wait properly.
        for (int64_t i : pending) {
          BlockingRow(file, index[i], dst + static_cast<size_t>(i) * file.row_bytes);
        }
        pending.clear();
        ++kicks;
      }
    }
    return kicks;
  }

  static void BlockingRow(const TableFile& file, int32_t row, char* dst) {
    off_t at = static_cast<off_t>(file.data_offset + static_cast<size_t>(row) * file.row_bytes);
    size_t got = 0;
    while (got < file.row_bytes) {
      ssize_t r = ::pread(file.fd, dst + got, file.row_bytes - got, at + static_cast<off_t>(got));
      if (r < 0 && errno == EINTR) continue;
      TVM_FFI_ICHECK_GT(r, 0) << "disk table read failed: " << std::strerror(errno);
      got += static_cast<size_t>(r);
    }
  }

 private:
  /*! \brief Copy one row if its page is cached; otherwise (optionally) start reading it. */
  static bool TryRow(const TableFile& file, int32_t row, char* dst, bool start_read) {
    static std::atomic<bool> nowait_works{true};
    if (!nowait_works.load(std::memory_order_relaxed)) {
      BlockingRow(file, row, dst);
      return true;
    }
    off_t at = static_cast<off_t>(file.data_offset + static_cast<size_t>(row) * file.row_bytes);
    struct iovec iov = {dst, file.row_bytes};
    ssize_t r = ::preadv2(file.fd, &iov, 1, at, RWF_NOWAIT);
    if (r == static_cast<ssize_t>(file.row_bytes)) return true;
    if (r < 0 && errno != EAGAIN) {
      // a filesystem or kernel without RWF_NOWAIT for buffered reads
      nowait_works.store(false, std::memory_order_relaxed);
      BlockingRow(file, row, dst);
      return true;
    }
    // Not cached (or only the first of two pages is). RWF_NOWAIT does not start the read
    // itself on this kernel (measured: it returns EAGAIN forever), so ask for the pages.
    if (start_read) {
      off_t page = at - at % 4096;
      ::posix_fadvise(file.fd, page, at + static_cast<off_t>(file.row_bytes) - page,
                      POSIX_FADV_WILLNEED);
    }
    return false;
  }

  /*! \brief Submit one asynchronous 4 KiB O_DIRECT read from the CPU this thread is on. */
  static void KickHere(const TableFile& file) {
    struct Aio {
      aio_context_t ctx = 0;
      bool ok = false;
      void* buffer = nullptr;
      uint64_t turn = 0;
      Aio() {
        ok = ::syscall(SYS_io_setup, 64, &ctx) == 0 && ::posix_memalign(&buffer, 4096, 4096) == 0;
      }
    };
    static thread_local Aio aio;
    if (!aio.ok || file.direct_fd < 0 || file.file_bytes < 2 * 4096) return;
    // any block will do; walk the file so the drive cannot answer from a repeat
    size_t offset = (1 + (aio.turn++ * 7919) % (file.file_bytes / 4096 - 1)) * 4096;
    struct iocb cb;
    std::memset(&cb, 0, sizeof(cb));
    cb.aio_lio_opcode = IOCB_CMD_PREAD;
    cb.aio_fildes = static_cast<uint32_t>(file.direct_fd);
    cb.aio_buf = reinterpret_cast<uint64_t>(aio.buffer);
    cb.aio_nbytes = 4096;
    cb.aio_offset = static_cast<int64_t>(offset);
    struct iocb* list[1] = {&cb};
    ::syscall(SYS_io_submit, aio.ctx, 1, list);
    // collect whatever has finished, without waiting, so the completion ring never fills
    struct io_event events[16];
    struct timespec no_wait = {0, 0};
    ::syscall(SYS_io_getevents, aio.ctx, 0, 16, events, &no_wait);
  }

  /*! \brief KickHere from every CPU this thread may run on, then put the thread back. */
  static void KickEveryCpu(const TableFile& file) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &allowed)) continue;
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(cpu, &one);
      if (::sched_setaffinity(0, sizeof(one), &one) == 0) KickHere(file);
    }
    ::sched_setaffinity(0, sizeof(allowed), &allowed);
  }
};

/*!
 * \brief Helper threads for large reads (a prefill chunk: 16 rows x hundreds of tokens).
 * Starting a cold page's read costs ~7 us of CPU, so 8192 rows from one thread is ~60 ms
 * before the drive is the limit; split over threads it is ~25 ms. Not used for small reads.
 */
class ReadPool {
 public:
  static ReadPool* Global() {
    static ReadPool* inst = new ReadPool();
    return inst;
  }

  int64_t Run(const TableFile& file, const int32_t* index, char* dst, int64_t n) {
    std::lock_guard<std::mutex> serial(run_mutex_);
    int chunks = static_cast<int>(workers_.size());
    {
      std::lock_guard<std::mutex> lock(mutex_);
      file_ = file;
      index_ = index;
      dst_ = dst;
      n_ = n;
      kicks_ = 0;
      remaining_ = chunks;
      ++generation_;
    }
    work_cv_.notify_all();
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return remaining_ == 0; });
    return kicks_;
  }

 private:
  ReadPool() {
    int count = static_cast<int>(
        std::min<unsigned>(kWorkers, std::max<unsigned>(1, std::thread::hardware_concurrency())));
    for (int i = 0; i < count; ++i) {
      workers_.emplace_back([this, i, count] { Loop(i, count); });
      workers_.back().detach();
    }
  }

  void Loop(int id, int count) {
    uint64_t seen = 0;
    while (true) {
      TableFile file;
      const int32_t* index;
      char* dst;
      int64_t n;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        file = file_;
        index = index_;
        dst = dst_;
        n = n_;
      }
      int64_t kicks = RowReader::Read(file, index, dst, n * id / count, n * (id + 1) / count);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        kicks_ += kicks;
        --remaining_;
      }
      done_cv_.notify_one();
    }
  }

  static constexpr unsigned kWorkers = 8;
  std::vector<std::thread> workers_;
  std::mutex run_mutex_;
  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  TableFile file_;
  const int32_t* index_ = nullptr;
  char* dst_ = nullptr;
  int64_t n_ = 0;
  int64_t kicks_ = 0;
  int remaining_ = 0;
  uint64_t generation_ = 0;
};

// One pool per calling thread, not per table. Only a live Run borrows the
// mapping and scratch via its stack batch. Helpers sleep between prefills.
template <typename Decode>
class MappedPlePool {
 public:
  MappedPlePool() {
    try {
      for (auto& worker : workers_) worker = std::thread([this] { Loop(); });
    } catch (const std::system_error&) {
      // Thread limit: the caller and any helpers already started can drain the batch.
    } catch (...) {
      Stop();
      throw;
    }
  }

  ~MappedPlePool() { Stop(); }

  void Run(const Decode& decode, int64_t n) {
    Batch batch{decode, n};
    std::unique_lock<std::mutex> lock(mutex_);
    batch_ = &batch;
    ready_.notify_all();
    Consume(lock);
    // No unclaimed chunks remain. Wait only for helpers actually using the batch,
    // not for late wakeups. Drain even on error before releasing the caller's data.
    done_.wait(lock, [&] { return active_ == 0; });
    batch_ = nullptr;
    if (batch.error) std::rethrow_exception(batch.error);
  }

 private:
  struct Batch {
    const Decode& decode;
    int64_t n;
    int64_t next = 0;
    int64_t failed_at = n;
    std::exception_ptr error = nullptr;
  };

  void Consume(std::unique_lock<std::mutex>& lock) {
    // Claim contiguous 64 KiB output chunks to balance page and scheduling stalls.
    constexpr int64_t kChunkRows = 256;
    Batch& batch = *batch_;
    while (batch.next < batch.n) {
      const int64_t begin = batch.next;
      const int64_t end = std::min(begin + kChunkRows, batch.n);
      batch.next = end;
      lock.unlock();
      try {
        batch.decode(begin, end);
      } catch (...) {
        lock.lock();
        batch.next = batch.n;  // Earlier chunks are already claimed; preserve first-row error.
        if (begin < batch.failed_at) {
          batch.failed_at = begin;
          batch.error = std::current_exception();
        }
        return;
      }
      lock.lock();
    }
  }

  void Loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [&] { return stopping_ || (batch_ && batch_->next < batch_->n); });
      if (stopping_) return;
      ++active_;
      Consume(lock);
      if (--active_ == 0) done_.notify_one();
    }
  }

  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  std::thread workers_[3];  // Four lanes including the caller.
  std::mutex mutex_;
  std::condition_variable ready_, done_;
  Batch* batch_ = nullptr;
  int active_ = 0;
  bool stopping_ = false;
};

#ifdef MLC_QWEN4_VOLTA_QSA
// Only used for a fully populated batch on the mapped, four-lane path.
struct PleStage {
  static constexpr int kRows = 512 * 16;
  static constexpr int kDim = qwen4_ple::Layout::kDim;
  static constexpr size_t kRowBytes = kDim * sizeof(uint16_t);
  static constexpr size_t kBytes = kRows * kRowBytes;

  static int Parts() {
    const char* v = std::getenv("MLC_NATIVE_PLE_STAGE");
    if (!v || (std::strcmp(v, "1") && std::strcmp(v, "2") && std::strcmp(v, "4"))) return 0;
    return v[0] - '0';
  }

  static bool Reuse() {
    const char* v = std::getenv("MLC_NATIVE_PLE_REUSE");
    return v && !std::strcmp(v, "1");
  }

  static void Check(cudaError_t status) {
    TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  }

  bool Prepare(const Tensor& out) {
    if (disabled || out->device.device_type != kDLCUDA || !out->data ||
        (out->strides && (out->strides[0] != kDim || out->strides[1] != 1))) return false;
    int current;
    Check(cudaGetDevice(&current));
    if (current != out->device.device_id || (host && current != device)) return false;
    if (host) return true;
    Check(cudaGetLastError());
    void* ptr = nullptr;
    const auto status = cudaHostAlloc(&ptr, kBytes, cudaHostAllocDefault);
    if (status == cudaErrorMemoryAllocation) {
      const auto last = cudaGetLastError();
      if (last != cudaErrorMemoryAllocation) Check(last);
      disabled = true;
      LOG(WARNING) << "PLE staging unavailable, using pageable path";
      return false;
    }
    Check(status);
    host = static_cast<uint16_t*>(ptr);
    device = current;
    LOG(INFO) << "PLE stage parts=" << Parts() << " reuse=" << Reuse() << " bytes=" << kBytes;
    return true;
  }

  // At most four probes. A miss always decodes, even if this row was seen
  // before. A hit requires an exact int32 match to a retained source row.
  struct Plan {
    static constexpr int kSlots = 16384;
    uint16_t slots[kSlots];
    uint16_t keep[kRows];
    struct Pair { uint16_t src, dst; } copies[kRows];
    int unique, count;

    void Begin() { std::memset(slots, 0xff, sizeof(slots)); }
    void Build(const int32_t* ids, int begin, int end) {
      unique = count = 0;
      for (int i = begin; i < end; ++i) {
        const uint32_t h = (static_cast<uint32_t>(ids[i]) * 2654435761u) >> 18;
        bool hit = false;
        for (int step = 0; step < 4; ++step) {
          auto& slot = slots[(h + step) & (kSlots - 1)];
          if (slot == UINT16_MAX) {
            slot = static_cast<uint16_t>(i);
            break;
          }
          if (ids[slot] == ids[i]) {
            copies[count++] = {slot, static_cast<uint16_t>(i)};
            hit = true;
            break;
          }
        }
        if (!hit) keep[unique++] = static_cast<uint16_t>(i);
      }
    }

    void Expand(uint16_t* dst) const {
      for (int i = 0; i < count; ++i) {
        const auto pair = copies[i];
        std::memcpy(dst + pair.dst * kDim, dst + pair.src * kDim, kRowBytes);
      }
    }
  };

  // All DMA is submitted on the calling thread's current TVM stream. A
  // failed synchronization makes the allocation ineligible for reuse/free.
  template <typename Fill>
  void Upload(Tensor& out, int parts, const Fill& fill) {
    if (parts == 1) {
      fill(0, kRows);
      // Preserve the normal TVM copy and its synchronization for this arm.
      disabled = true;
      out.CopyFromBytes(host, kBytes);
      disabled = false;
      return;
    }
    const auto dev = out->device;
    auto stream = static_cast<cudaStream_t>(tvm::runtime::DeviceAPI::Get(dev)->GetCurrentStream(dev));
    auto* dst = static_cast<char*>(out->data) + out->byte_offset;
    const int step = kRows / parts;
    try {
      for (int i = 0; i < kRows; i += step) {
        fill(i, i + step);
        disabled = true;
        Check(cudaMemcpyAsync(dst + i * kRowBytes, host + i * kDim, step * kRowBytes,
                              cudaMemcpyHostToDevice, stream));
      }
    } catch (...) {
      if (disabled && cudaStreamSynchronize(stream) == cudaSuccess) disabled = false;
      throw;
    }
    Check(cudaStreamSynchronize(stream));
    disabled = false;
  }

  ~PleStage() { if (host && !disabled) cudaFreeHost(host); }
  uint16_t* host = nullptr;
  int device = -1;
  bool disabled = false;
  std::unique_ptr<Plan> plan;
};
#endif

#endif  // MLC_DISK_TABLE_HAS_NOWAIT

class DiskTable {
 public:
  DiskTable(const std::string& key, const std::string& path, bool packed_gguf)
      : key_(key), path_(path), packed_gguf_(packed_gguf) {
#if MLC_DISK_TABLE_HAS_POSIX
    file_.fd = ::open(path.c_str(), O_RDONLY);
    TVM_FFI_ICHECK_GE(file_.fd, 0) << "Cannot open disk table \"" << key << "\" at " << path
                                   << ": " << std::strerror(errno);
    try {
      struct stat st;
      TVM_FFI_ICHECK_EQ(::fstat(file_.fd, &st), 0) << "fstat failed on " << path;
      TVM_FFI_ICHECK(S_ISREG(st.st_mode) && st.st_size > 0) << path << ": expected regular file";
      file_.file_bytes = static_cast<size_t>(st.st_size);
      if (packed_gguf_) {
        std::ifstream header_stream(path, std::ios::binary);
        const auto layout = qwen4_ple::Parse(header_stream, file_.file_bytes);
        TVM_FFI_ICHECK_LE(layout.rows, std::numeric_limits<int32_t>::max());
        rows_ = static_cast<int64_t>(layout.rows);
        dim_ = qwen4_ple::Layout::kDim;
        dtype_code_ = kDLFloat;
        dtype_bits_ = 16;
        file_.data_offset = layout.offset;
        file_.row_bytes = layout.row_bytes;
        ggml_type_ = layout.ggml_type;
        row_decoder_ = qwen4_ple::ScalarDecoder(layout);
      } else {
        TVM_FFI_ICHECK_GE(file_.file_bytes, kHeaderBytes) << path << " is too small for a disk table";
        Header header;
        TVM_FFI_ICHECK_EQ(::pread(file_.fd, &header, sizeof(header), 0),
                          static_cast<ssize_t>(sizeof(header)))
            << "Cannot read the header of " << path;
        TVM_FFI_ICHECK(std::memcmp(header.magic, kMagic, sizeof(kMagic)) == 0)
            << path << " is not a disk table (bad magic)";
        TVM_FFI_ICHECK(header.rows > 0 && header.rows <= std::numeric_limits<int32_t>::max());
        TVM_FFI_ICHECK(header.dim > 0 && header.dim <= std::numeric_limits<int32_t>::max());
        rows_ = static_cast<int64_t>(header.rows);
        dim_ = static_cast<int64_t>(header.dim);
        dtype_code_ = header.dtype_code;
        dtype_bits_ = header.dtype_bits;
        file_.row_bytes = static_cast<size_t>(dim_) * (dtype_bits_ / 8);
        TVM_FFI_ICHECK(file_.row_bytes > 0 && dtype_bits_ % 8 == 0) << path << ": bad row layout";
        const size_t payload = file_.file_bytes - kHeaderBytes;
        TVM_FFI_ICHECK(payload % file_.row_bytes == 0 && payload / file_.row_bytes == header.rows)
            << path << ": size does not match its header (" << rows_ << " rows x " << dim_
            << " values) -- truncated or still being written?";
      }
    } catch (...) {
      ::close(file_.fd);
      throw;
    }
#if defined(POSIX_FADV_RANDOM)
    // Rows are hashed, so neighbouring pages are unrelated: no readahead.
    ::posix_fadvise(file_.fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#if MLC_DISK_TABLE_HAS_NOWAIT
    file_.direct_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    fast_ple_ = packed_gguf_ && ggml_type_ == qwen4_ple::Layout::kIQ4NL &&
                ple_cache::Enabled() && qwen4_ple::FastAvailable();
    if (fast_ple_) row_decoder_ = qwen4_ple::DecodeRowFast;
    const char* warm = std::getenv("MLC_NATIVE_PLE_READAHEAD");
    mapped_ple_ = packed_gguf_ && ple_cache::CoResident() && warm && !std::strcmp(warm, "1");
    const char* parallel = std::getenv("MLC_NATIVE_PLE_PARALLEL");
    if (mapped_ple_ && parallel) {
      if (!std::strcmp(parallel, "1")) parallel_ple_ = PleParallel::kAsync;
      if (!std::strcmp(parallel, "2")) parallel_ple_ = PleParallel::kPool;
    }
#endif
#else
    TVM_FFI_THROW(RuntimeError) << "On-disk tables need POSIX file I/O; not available here.";
#endif
  }

  ~DiskTable() {
#if MLC_DISK_TABLE_HAS_POSIX
    if (map_ != nullptr) ::munmap(map_, file_.file_bytes);
    if (file_.fd >= 0) ::close(file_.fd);
    if (file_.direct_fd >= 0) ::close(file_.direct_fd);
#endif
  }

  /*! \brief out[i, :] = table[rows[i], :]. `rows` and `out` may live on any device. */
  void Gather(const Tensor& rows, Tensor out) {
    auto t_start = std::chrono::steady_clock::now();
    TVM_FFI_ICHECK(rows->ndim == 1 && rows->dtype.code == kDLInt && rows->dtype.bits == 32 &&
                   rows->dtype.lanes == 1)
        << "disk table \"" << key_ << "\": rows must be a 1-D int32 tensor";
    const int64_t n = rows->shape[0];
    TVM_FFI_ICHECK(out->ndim == 2 && out->shape[0] == n && out->shape[1] == dim_)
        << "disk table \"" << key_ << "\": output must be (" << n << ", " << dim_ << ")";
    TVM_FFI_ICHECK(out->dtype.code == dtype_code_ && out->dtype.bits == dtype_bits_ &&
                   out->dtype.lanes == 1)
        << "disk table \"" << key_ << "\" at " << path_
        << " was written in a different dtype than the model lib was compiled for";
    TVM_FFI_ICHECK(n >= 0 && static_cast<uint64_t>(n) <=
                   std::numeric_limits<size_t>::max() / std::max({sizeof(int32_t), file_.row_bytes,
                     static_cast<size_t>(dim_) * sizeof(uint16_t)}));
    if (n == 0) return;

    static thread_local std::vector<int32_t> index;
    static thread_local std::vector<char> buffer;
    index.resize(n);
    rows.CopyToBytes(index.data(), static_cast<size_t>(n) * sizeof(int32_t));
    // Everything up to here is mostly the device finishing the kernels queued ahead of the
    // row ids, not table work: time it separately.
    auto t_synced = std::chrono::steady_clock::now();

    for (int64_t i = 0; i < n; ++i) {
      TVM_FFI_ICHECK(index[i] >= 0 && index[i] < rows_)
          << "disk table \"" << key_ << "\": row " << index[i] << " is outside [0, " << rows_
          << ") -- the table file does not belong to this model lib";
    }
    int64_t cold = trace_ ? CountCold(index) : -1;
#if MLC_DISK_TABLE_HAS_NOWAIT
    if (mapped_ple_) {
      // LoadNativeGGUFRank has already warmed the shared file. Install the
      // page-table entries separately in each worker during engine warm-up.
      std::call_once(map_once_, [&] {
        const auto start = std::chrono::steady_clock::now();
        const char* base = Map();
        struct stat st{};
        if (base && !::fstat(file_.fd, &st) && st.st_size == static_cast<off_t>(file_.file_bytes)) {
#ifdef MADV_POPULATE_READ
          if (::madvise(const_cast<char*>(base), file_.file_bytes, MADV_POPULATE_READ) == 0) {
            mapped_data_ = reinterpret_cast<const unsigned char*>(base) + file_.data_offset;
          }
#endif
        }
        LOG(INFO) << "PLE shared_read=" << (mapped_data_ != nullptr) << " populate_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      });
      if (mapped_data_) {
        static thread_local std::vector<uint16_t> decoded;
        const auto decode = row_decoder_;
        // Produce the same callable type for all paths, sharing the existing pool.
        const auto make_range = [decode, row_bytes = file_.row_bytes, base = mapped_data_, ids = index.data()](
            uint16_t* dst, int start, const uint16_t* keep) {
          return [=](int64_t begin, int64_t end) {
            using Layout = qwen4_ple::Layout;
            const auto run = [&](const auto& row) {
              for (int64_t i = begin; i < end; ++i) {
                if (i + 8 < end) {
                  const auto* ahead = base + static_cast<size_t>(ids[row(i + 8)]) * row_bytes;
                  __builtin_prefetch(ahead, 0, 1);
                  __builtin_prefetch(ahead + 64, 0, 1);
                }
                const int64_t j = row(i);
                decode(base + static_cast<size_t>(ids[j]) * row_bytes, dst + j * Layout::kDim);
              }
            };
            if (keep) run([=](int64_t i) { return keep[i]; });
            else run([=](int64_t i) { return start + i; });
          };
        };
        const auto pooled = [](const auto& range, int64_t count) {
          static thread_local MappedPlePool<std::decay_t<decltype(range)>> pool;
          pool.Run(range, count);
        };
#ifdef MLC_QWEN4_VOLTA_QSA
        if (n == PleStage::kRows && parallel_ple_ == PleParallel::kPool && !trace_) {
          static const int parts = PleStage::Parts();
          static const bool reuse = PleStage::Reuse();
          static thread_local PleStage stage;
          if (parts && stage.Prepare(out)) {
            if (reuse && !stage.plan) stage.plan.reset(new PleStage::Plan);
            auto* plan = stage.plan.get();
            if (plan) plan->Begin();
            int reused = 0;
            auto t_read = t_synced;
            stage.Upload(out, parts, [&](int begin, int end) {
              if (plan) {
                plan->Build(index.data(), begin, end);
                if (plan->unique) pooled(make_range(stage.host, 0, plan->keep), plan->unique);
                plan->Expand(stage.host);
                reused += plan->count;
              } else {
                pooled(make_range(stage.host, begin, nullptr), end - begin);
              }
              if (end == n) t_read = std::chrono::steady_clock::now();
            });
            mapped_rows_ += n;
            ++stage_calls_;
            reused_rows_ += reused;
            RecordGather(n, cold, t_start, t_synced, t_read);
            return;
          }
        }
#endif
        decoded.resize(static_cast<size_t>(n) * dim_);
        const auto decode_range = make_range(decoded.data(), 0, nullptr);
        constexpr int64_t kParallelMinRows = 2048;  // 128 tokens; keep decode on the caller.
        if (parallel_ple_ == PleParallel::kPool && n >= kParallelMinRows) {
          pooled(decode_range, n);
        } else if (parallel_ple_ == PleParallel::kAsync && n >= kParallelMinRows) {
          constexpr int kWorkers = 4;  // Including the caller.
          std::future<void> helpers[kWorkers - 1];
          for (int i = 1; i < kWorkers; ++i) {
            helpers[i - 1] = std::async(std::launch::async | std::launch::deferred, decode_range,
                                        n * i / kWorkers, n * (i + 1) / kWorkers);
          }
          // Observe errors in row order. On unwind the remaining async futures wait for
          // their workers before this call can release the mapping or reuse its scratch.
          decode_range(0, n / kWorkers);
          for (auto& helper : helpers) helper.get();
        } else {
          decode_range(0, n);
        }
        mapped_rows_ += n;
        auto t_read = std::chrono::steady_clock::now();
        out.CopyFromBytes(decoded.data(), decoded.size() * sizeof(decoded.front()));
        RecordGather(n, cold, t_start, t_synced, t_read);
        return;
      }
    }
#endif
    buffer.resize(static_cast<size_t>(n) * file_.row_bytes);
#if MLC_DISK_TABLE_HAS_NOWAIT
    if (n >= kPoolMinRows) {
      kicks_ += ReadPool::Global()->Run(file_, index.data(), buffer.data(), n);
    } else {
      kicks_ += RowReader::Read(file_, index.data(), buffer.data(), 0, n);
    }
#elif MLC_DISK_TABLE_HAS_POSIX
    for (int64_t i = 0; i < n; ++i) {
      off_t at =
          static_cast<off_t>(file_.data_offset + static_cast<size_t>(index[i]) * file_.row_bytes);
      char* dst = buffer.data() + static_cast<size_t>(i) * file_.row_bytes;
      TVM_FFI_ICHECK_EQ(::pread(file_.fd, dst, file_.row_bytes, at),
                        static_cast<ssize_t>(file_.row_bytes))
          << "disk table \"" << key_ << "\": short read";
    }
#endif
    // The GGUF stays in the OS page cache as IQ4_NL or Q5_0. Only this batch's requested rows
    // become FP16 in host scratch and travel into the compiled graph's output tensor.
    if (packed_gguf_) {
      static thread_local std::vector<uint16_t> decoded;
      decoded.resize(static_cast<size_t>(n) * dim_);
      const auto decode = row_decoder_;
      for (int64_t i = 0; i < n; ++i) {
        decode(reinterpret_cast<const unsigned char*>(buffer.data() + i * file_.row_bytes),
               decoded.data() + i * dim_);
      }
      auto t_read = std::chrono::steady_clock::now();
      out.CopyFromBytes(decoded.data(), decoded.size() * sizeof(decoded.front()));
      RecordGather(n, cold, t_start, t_synced, t_read);
      return;
    }
    auto t_read = std::chrono::steady_clock::now();
    out.CopyFromBytes(buffer.data(), buffer.size());
    RecordGather(n, cold, t_start, t_synced, t_read);
  }

  void RecordGather(int64_t n, int64_t cold, std::chrono::steady_clock::time_point t_start,
                    std::chrono::steady_clock::time_point t_synced,
                    std::chrono::steady_clock::time_point t_read) {
    auto t_end = std::chrono::steady_clock::now();

    auto ns_between = [](std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
      return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    };
    int64_t ns = ns_between(t_start, t_end);
    calls_ += 1;
    rows_read_ += n;
    nanoseconds_ += ns;
    sync_ns_ += ns_between(t_start, t_synced);
    read_ns_ += ns_between(t_synced, t_read);
    upload_ns_ += ns_between(t_read, t_end);
    if (cold >= 0) cold_rows_ += cold;
    if (trace_) {
      LOG(INFO) << "disk_table " << key_ << ": rows=" << n << " cold=" << cold << " "
                << ns / 1e6 << " ms";
    }
  }

  /*! \brief Drop this table's pages from the page cache (benchmarking). */
  void Evict() {
#if MLC_DISK_TABLE_HAS_POSIX && defined(POSIX_FADV_DONTNEED)
    ::posix_fadvise(file_.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
  }

  // Optional sequential warm-up of the shared OS page cache. No mlock/pinned allocation:
  // reclaimed pages fall back to disk without affecting correctness.
  void WarmPageCache() {
#if MLC_DISK_TABLE_HAS_POSIX
#if MLC_DISK_TABLE_HAS_NOWAIT
    if (packed_gguf_ && ple_cache::Enabled()) {
      ple_cache::Stats stats;
      if (ple_cache::Transfer(file_.fd, -1, file_.file_bytes, nullptr, &stats)) {
        LOG(INFO) << "PLE page refill cached=" << stats.cached << " refill=" << stats.buffered
                  << " runs=" << stats.runs << " simd=" << fast_ple_;
        return;
      }
      LOG(WARNING) << "PLE page inspection unavailable, using full sequential prefetch";
    }
#endif
    constexpr size_t kChunkBytes = 4 * 1024 * 1024;
    std::vector<char> scratch(kChunkBytes);
    for (size_t offset = 0; offset < file_.file_bytes;) {
      const size_t chunk = std::min(kChunkBytes, file_.file_bytes - offset);
      ssize_t got = ::pread(file_.fd, scratch.data(), chunk, static_cast<off_t>(offset));
      if (got < 0 && errno == EINTR) continue;
      TVM_FFI_ICHECK_GT(got, 0) << path_ << ": failed to warm page cache at " << offset;
      offset += static_cast<size_t>(got);
    }
#endif
  }

  /*! \brief Bytes of the table currently resident in the page cache. */
  int64_t ResidentBytes() {
#if defined(__linux__)
    const char* base = Map();
    if (base == nullptr) return -1;
    size_t pages = (file_.file_bytes + page_bytes_ - 1) / page_bytes_;
    std::vector<unsigned char> vec(pages);
    if (::mincore(const_cast<char*>(base), file_.file_bytes, vec.data()) != 0) return -1;
    int64_t resident = 0;
    for (unsigned char v : vec) resident += v & 1;
    return resident * static_cast<int64_t>(page_bytes_);
#else
    return -1;
#endif
  }

  std::string Stats() {
    std::ostringstream os;
    os << "{\"key\": \"" << key_ << "\", \"rows\": " << rows_ << ", \"dim\": " << dim_
       << ", \"source_format\": \"" << (packed_gguf_ ? "gguf" : "mlc") << "\""
       << ", \"ggml_type\": " << (packed_gguf_ ? static_cast<int64_t>(ggml_type_) : -1)
       << ", \"row_bytes\": " << file_.row_bytes
       << ", \"file_bytes\": " << file_.file_bytes << ", \"calls\": " << calls_.load()
       << ", \"rows_read\": " << rows_read_.load() << ", \"cold_rows\": " << cold_rows_.load()
       << ", \"seconds\": " << nanoseconds_.load() / 1e9
       << ", \"sync_seconds\": " << sync_ns_.load() / 1e9
       << ", \"read_seconds\": " << read_ns_.load() / 1e9
       << ", \"upload_seconds\": " << upload_ns_.load() / 1e9
        << ", \"stall_kicks\": " << kicks_.load()
       << ", \"mapped_rows\": " << mapped_rows_.load()
       << ", \"stage_calls\": " << stage_calls_.load()
       << ", \"reused_rows\": " << reused_rows_.load()
       << ", \"resident_bytes\": " << ResidentBytes() << "}";
    return os.str();
  }

  void ResetStats() {
    stage_calls_ = reused_rows_ = 0;
    mapped_rows_ = 0;
    calls_ = 0;
    rows_read_ = 0;
    cold_rows_ = 0;
    nanoseconds_ = 0;
    sync_ns_ = 0;
    read_ns_ = 0;
    upload_ns_ = 0;
    kicks_ = 0;
  }

  const std::string& path() const { return path_; }
  int64_t rows() const { return rows_; }
  int64_t dim() const { return dim_; }
  bool packed_gguf() const { return packed_gguf_; }

 private:
  /*!
   * \brief Shared read-only mapping for mincore and opt-in host64 PLE.
   */
  const char* Map() {
#if defined(__linux__)
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (map_ == nullptr) {
      page_bytes_ = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
      void* base = ::mmap(nullptr, file_.file_bytes, PROT_READ, MAP_SHARED, file_.fd, 0);
      if (base != MAP_FAILED) map_ = base;
    }
#endif
    return static_cast<const char*>(map_);
  }

  /*! \brief How many of the requested rows are not in the page cache yet. */
  int64_t CountCold(const std::vector<int32_t>& index) {
#if defined(__linux__)
    const char* base = Map();
    if (base == nullptr) return -1;
    int64_t cold = 0;
    unsigned char vec[2];
    for (int32_t row : index) {
      size_t begin = file_.data_offset + static_cast<size_t>(row) * file_.row_bytes;
      size_t page = begin - begin % page_bytes_;
      size_t len = begin + file_.row_bytes - page;
      if (len > 2 * page_bytes_) continue;
      if (::mincore(const_cast<char*>(base) + page, len, vec) != 0) continue;
      bool resident = (vec[0] & 1) && (len <= page_bytes_ || (vec[1] & 1));
      cold += resident ? 0 : 1;
    }
    return cold;
#else
    return -1;
#endif
  }

  // A read of this many rows or more (32 tokens) is split over the helper threads.
  static constexpr int64_t kPoolMinRows = 512;

  std::string key_;
  std::string path_;
  TableFile file_;
  std::mutex map_mutex_;
  void* map_ = nullptr;
  size_t page_bytes_ = 4096;
  int64_t rows_ = 0;
  int64_t dim_ = 0;
  uint32_t dtype_code_ = 0;
  uint32_t dtype_bits_ = 0;
  bool packed_gguf_;
  uint32_t ggml_type_ = 0;
  qwen4_ple::RowDecoder row_decoder_ = nullptr;
  bool fast_ple_ = false;
  bool mapped_ple_ = false;
  enum class PleParallel { kSerial, kAsync, kPool };
  PleParallel parallel_ple_ = PleParallel::kSerial;
  std::once_flag map_once_;
  const unsigned char* mapped_data_ = nullptr;
  std::atomic<int64_t> mapped_rows_{0};
  std::atomic<int64_t> stage_calls_{0}, reused_rows_{0};
  // MLC_DISK_TABLE_TRACE=1: log every gather, and count the rows that were not cached
  // (one mincore per row; measurable on a long prefill, so not on by default).
  bool trace_ = [] {
    const char* v = std::getenv("MLC_DISK_TABLE_TRACE");
    return v != nullptr && std::string(v) == "1";
  }();
  std::atomic<int64_t> calls_{0};
  std::atomic<int64_t> rows_read_{0};
  std::atomic<int64_t> cold_rows_{0};
  std::atomic<int64_t> nanoseconds_{0};
  // Where a gather's time goes: waiting for the row ids, reading the rows, sending the
  // result to the device.
  std::atomic<int64_t> sync_ns_{0};
  std::atomic<int64_t> read_ns_{0};
  std::atomic<int64_t> upload_ns_{0};
  // Times the read watchdog stepped in for a read that was not arriving (see RowReader).
  std::atomic<int64_t> kicks_{0};
};

class Registry {
 public:
  static Registry* Global() {
    static Registry* inst = new Registry();
    return inst;
  }

  void Open(const std::string& key, const std::string& path, bool packed_gguf = false,
            int64_t expected_rows = 0, int64_t expected_dim = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tables_.find(key);
    auto check_shape = [&](const DiskTable& table) {
      TVM_FFI_ICHECK(expected_rows == 0 || expected_rows == table.rows()) << path << ": row mismatch";
      TVM_FFI_ICHECK(expected_dim == 0 || expected_dim == table.dim()) << path << ": width mismatch";
    };
    if (it != tables_.end()) {
      if (it->second->path() == path && it->second->packed_gguf() == packed_gguf) {
        check_shape(*it->second);
        return;
      }
      // The key is compiled into the model lib, so two models that both use it cannot be
      // served from one process. Say so rather than read the wrong table silently.
      LOG(WARNING) << "disk table \"" << key << "\" was open on " << it->second->path()
                   << "; it now reads " << path;
    }
    auto table = std::make_shared<DiskTable>(key, path, packed_gguf);
    check_shape(*table);
    tables_[key] = std::move(table);
    LOG(INFO) << "disk table \"" << key << "\": " << tables_[key]->rows() << " rows x "
              << tables_[key]->dim() << " from " << path;
  }

  std::shared_ptr<DiskTable> Get(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tables_.find(key);
    TVM_FFI_ICHECK(it != tables_.end())
        << "The model lib reads its \"" << key << "\" table from disk, but none is open. The "
        << "model directory must hold " << kDiskTableManifest << " and the table file it names "
        << "(python -m mlc_llm.model.qwen4_moe.qwen4_ngram_table writes both).";
    return it->second;
  }

void Close(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    tables_.erase(key);
  }

 private:
  std::mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<DiskTable>> tables_;
};

}  // namespace

int OpenDiskTablesForModel(const std::string& model_path) {
  std::string manifest_path = model_path + "/" + kDiskTableManifest;
  std::ifstream manifest_stream(manifest_path.c_str());
  if (!manifest_stream) return 0;
  std::ostringstream content;
  content << manifest_stream.rdbuf();
  tvm::ffi::String err;
  auto parsed = tvm::ffi::json::Parse(content.str(), &err);
  TVM_FFI_ICHECK(err.empty()) << manifest_path << ": " << err;
  auto manifest = parsed.try_cast<tvm::ffi::json::Object>();
  TVM_FFI_ICHECK(manifest.has_value()) << manifest_path << ": expected a JSON object";
  auto tables = json::Lookup<tvm::ffi::json::Array>(*manifest, "tables");
  int count = 0;
  for (int i = 0; i < static_cast<int>(tables.size()); ++i) {
    auto entry = json::Lookup<tvm::ffi::json::Object>(tables, i);
    std::string key = json::Lookup<std::string>(entry, "key");
    std::string file = json::Lookup<std::string>(entry, "file");
    TVM_FFI_ICHECK(!key.empty() && !file.empty()) << manifest_path << ": empty key or file";
    auto format = json::LookupOrDefault<tvm::ffi::String>(entry, "source_format", "mlc");
    TVM_FFI_ICHECK(format == "mlc" || format == "gguf") << manifest_path << ": unknown format";
    int64_t rows = 0, dim = 0;
    if (format == "gguf") {
      TVM_FFI_ICHECK(json::Lookup<std::string>(entry, "dtype") == "float16")
          << manifest_path << ": GGUF PLE currently produces FP16 rows";
      rows = json::Lookup<int64_t>(entry, "rows");
      dim = json::Lookup<int64_t>(entry, "dim");
      TVM_FFI_ICHECK(rows > 0 && dim == qwen4_ple::Layout::kDim)
          << manifest_path << ": invalid GGUF PLE dimensions";
    }
    Registry::Global()->Open(key, file[0] == '/' ? file : model_path + "/" + file, format == "gguf",
                             rows, dim);
    ++count;
  }
  return count;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      // Called by compiled model code. The name starts with `vm.builtin.` so that
      // RewriteCUDAGraph leaves the call out of captured regions.
      .def("vm.builtin.mlc_disk_table_gather",
           [](Tensor rows, String key, Tensor out) {
             Registry::Global()->Get(key)->Gather(rows, out);
           })
      .def("mlc.disk_table.open",
           [](String key, String path) { Registry::Global()->Open(key, path); })
      .def("mlc.disk_table.open_for_model",
           [](String model_path) { return OpenDiskTablesForModel(model_path); })
      .def("mlc.disk_table.close", [](String key) { Registry::Global()->Close(key); })
      .def("mlc.disk_table.evict", [](String key) { Registry::Global()->Get(key)->Evict(); })
      .def("mlc.disk_table.warm_page_cache",
           [](String key) { Registry::Global()->Get(key)->WarmPageCache(); })
      .def("mlc.disk_table.stats",
           [](String key) { return String(Registry::Global()->Get(key)->Stats()); })
      .def("mlc.disk_table.reset_stats",
           [](String key) { Registry::Global()->Get(key)->ResetStats(); });
}

}  // namespace llm
}  // namespace mlc
