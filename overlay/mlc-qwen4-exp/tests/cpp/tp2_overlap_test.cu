// SPDX-License-Identifier: Apache-2.0
// Linux, two visible GPUs supporting mapped host memory. From the overlay root:
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/tp2_overlap_test.cu cpp/gguf_native/tp2_exchange.cu -o tp2_overlap_test
// timeout 60s ./tp2_overlap_test
#include "tp2_exchange.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using mlc::llm::gguf_native::kExchangeBytes;
using mlc::llm::gguf_native::tp2_exchange;
constexpr int kRounds = 80, kPairs = 1024, kWords = kRounds * kPairs;
constexpr int kReplays = 8;
constexpr size_t kBytes = kWords * sizeof(unsigned);
static_assert(kPairs * sizeof(unsigned) == 4096 && kExchangeBytes == 65536);

void Check(cudaError_t ret) {
  if (ret != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ret));
}

// Independent of the mailbox, so a disconnected rank fails the test instead
// of leaving the survivor waiting for the peer at a GPU barrier.
void Rendezvous(int fd) {
  char byte = 0;
  if (send(fd, &byte, 1, MSG_NOSIGNAL) != 1 || recv(fd, &byte, 1, 0) != 1) {
    throw std::runtime_error("rank rendezvous failed");
  }
}

// Introduce rank skew inside the captured sequence, alternating GPUs.
__global__ void Delay(unsigned cycles) {
  const auto start = clock64();
  while (clock64() - start < cycles) {}
}

// Vary both ranks, every pair and every replay. Use scalar addition rounded
// once to FP16, including cancellation, ties and subnormals.
void Fill(int rank, unsigned rep, std::vector<__half>& in, std::vector<__half>& ref) {
  for (unsigned i = 0; i < 2 * kWords; ++i) {
    float x = (int((i * 31 + rep * 293) % 16381) - 8190) / 2048.f;
    float y = (int((i * 173 + rep * 673) % 16381) - 8190) / 4096.f;
    if (i % 509 == 0) { x = 1.f; y = 1.f / 2048; }
    if (i % 509 == 1) y = -x;
    if (i % 509 == 2) { x = 0x1p-24f; y = 0x1p-24f; }
    const __half a = __float2half_rn(x), b = __float2half_rn(y);
    in[i] = rank ? b : a;
    ref[i] = __float2half_rn(__half2float(a) + __half2float(b));
  }
}

void Select(bool overlap) {
  const char* name = "MLC_TP2_EXCHANGE_SCHEDULE";
  if (overlap ? setenv(name, "overlap", 1) : unsetenv(name)) {
    throw std::runtime_error("cannot select exchange schedule");
  }
}

// Rank 1 stays idle. Seed its page with valid packets except for a single
// stale pair, then verify timeout, sticky fault and generation wrap handling.
void CheckFaults(void* host, void* io, unsigned epoch, unsigned* in, unsigned* out,
                 unsigned* state, cudaStream_t stream) {
  constexpr int stale = kPairs - 7;
  auto* peer = static_cast<uint64_t*>(host) + (2 + ((epoch + 1) & 1)) * kPairs;
  std::fill_n(peer, kPairs, uint64_t(epoch + 1) << 32);
  peer[stale] = uint64_t(epoch - 1) << 32;
  unsigned init[2] = {epoch, 0};
  Check(cudaMemcpyAsync(state, init, sizeof(init), cudaMemcpyHostToDevice, stream));
  for (int step = 0; step < 3; ++step) {
    if (step == 2) {
      init[0] = 0xffffffffu;
      Check(cudaMemcpyAsync(state, init, sizeof(init), cudaMemcpyHostToDevice, stream));
    }
    unsigned status[2], poison[kPairs];
    Check(cudaMemsetAsync(out, 0, sizeof(poison), stream));
    Check(tp2_exchange(io, 0, in, out, state, stream));
    Check(cudaMemcpyAsync(status, state, sizeof(status), cudaMemcpyDeviceToHost, stream));
    Check(cudaMemcpyAsync(poison, out, sizeof(poison), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));
    if (status[0] != (step == 2 ? 0 : epoch + 1) || !status[1] ||
        (step == 0 && status[1] != epoch + 1)) {
      throw std::runtime_error("fault status mismatch");
    }
    for (int i = 0; i < kPairs; ++i) {
      if ((step || i == stale) && poison[i] != 0x7e007e00u) {
        throw std::runtime_error("missing NaN after exchange fault");
      }
    }
  }
}

void Run(int rank, int fd, void* host) {
  Check(cudaSetDevice(rank));
  Check(cudaHostRegister(host, kExchangeBytes, cudaHostRegisterMapped));
  void* io = nullptr;
  Check(cudaHostGetDevicePointer(&io, host, 0));
  cudaStream_t stream;
  Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  unsigned *in, *out, *state;
  Check(cudaMalloc(&in, kBytes));
  Check(cudaMalloc(&out, kBytes));
  Check(cudaMalloc(&state, 2 * sizeof(unsigned)));
  Check(cudaMemsetAsync(state, 0, 2 * sizeof(unsigned), stream));
  Check(cudaStreamSynchronize(stream));
  std::vector<__half> input(2 * kWords), ref(2 * kWords), got(2 * kWords);
  unsigned status[2], epoch = 0, batch = 0;
  for (bool skew : {false, true}) {
    cudaGraphExec_t exec[2];
    for (bool overlap : {false, true}) {
      Select(overlap);
      cudaGraph_t graph;
      Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < kRounds; ++i) {
        if (skew && i % 8 == rank * 4) Delay<<<1, 1, 0, stream>>>(12000);
        Check(tp2_exchange(io, rank, in + i * kPairs, out + i * kPairs, state, stream));
      }
      Check(cudaStreamEndCapture(stream, &graph));
      Check(cudaGraphInstantiate(&exec[overlap], graph, nullptr, nullptr, 0));
      Check(cudaGraphDestroy(graph));
    }

    // Alternate captured schedules without resetting the device epoch or mailbox.
    for (int rep = 0; rep < kReplays; ++rep) {
      for (bool overlap : {false, true}) {
        Fill(rank, ++batch, input, ref);
        Check(cudaMemcpyAsync(in, input.data(), kBytes, cudaMemcpyHostToDevice, stream));
        Check(cudaMemsetAsync(out, 0xab, kBytes, stream));
        Check(cudaStreamSynchronize(stream));
        Rendezvous(fd);
        Check(cudaGraphLaunch(exec[overlap], stream));
        Check(cudaMemcpyAsync(status, state, sizeof(status), cudaMemcpyDeviceToHost, stream));
        Check(cudaMemcpyAsync(got.data(), out, kBytes, cudaMemcpyDeviceToHost, stream));
        Check(cudaStreamSynchronize(stream));
        epoch += kRounds;
        if (status[0] != epoch || status[1] || std::memcmp(got.data(), ref.data(), kBytes)) {
          std::fprintf(stderr, "rank=%d overlap=%d skew=%d rep=%d state=%u,%u expected=%u\n",
                       rank, overlap, skew, rep, status[0], status[1], epoch);
          throw std::runtime_error("epoch, timeout or FP16 mismatch");
        }
      }
    }
    for (auto graph : exec) Check(cudaGraphExecDestroy(graph));
  }

  Rendezvous(fd);
  for (bool overlap : {false, true}) {
    Select(overlap);
    if (!rank) CheckFaults(host, io, epoch, in, out, state, stream);
    Rendezvous(fd);
  }
  Check(cudaFree(state));
  Check(cudaFree(out));
  Check(cudaFree(in));
  Check(cudaStreamDestroy(stream));
  Check(cudaHostUnregister(host));
  if (!rank) std::printf("epochs_per_rank=%u FP16=equal timeout=PASS sticky=PASS wrap=PASS\n", epoch);
}
}  // namespace

int main() {
  // Fork before either process initializes CUDA. Only the zeroed mailbox is
  // shared, and each rank registers it on its own GPU after the fork.
  void* host = mmap(nullptr, kExchangeBytes, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  int sync[2];
  if (host == MAP_FAILED || socketpair(AF_UNIX, SOCK_STREAM, 0, sync)) {
    std::perror("mailbox or socketpair");
    return 2;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    return 2;
  }
  const int rank = pid ? 0 : 1;
  close(sync[1 - rank]);
  int rc = 0;
  try {
    Run(rank, sync[rank], host);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank=%d: %s\n", rank, e.what());
    rc = 1;
  }
  close(sync[rank]);
  if (!pid) _exit(rc);
  int status;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) rc = 1;
  munmap(host, kExchangeBytes);
  return rc;
}
