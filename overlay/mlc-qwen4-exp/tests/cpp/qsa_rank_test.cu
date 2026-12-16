// SPDX-License-Identifier: Apache-2.0
// nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/sealkv tests/cpp/qsa_rank_test.cu -o qsa_rank_test
// Times just the sort + expansion, starting with identical resident FP32 scores.
#include "volta_attention.cu"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace mlc::llm::volta_kv;
namespace {
constexpr int kWidth = kQsaWinners * kIndexGroup + kIndexGroup - 1;
constexpr int kMaxGroups = 8192;
constexpr size_t kBytes = 16 * kQsaWinners * sizeof(QsaKey);

void Check(cudaError_t err, int line) {
  if (err == cudaSuccess) return;
  std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(err));
  std::exit(2);
}
#define CUDA(expr) Check((expr), __LINE__)

struct Row {
  float* scores;
  QsaKey* scratch;
  int* positions;
  cudaStream_t stream;
  int groups, visible, start;

  void Run(int variant) const {
    bool launched = true;
    switch (variant) {
      case 0:
        launched = qsa_split_top_original<256, 5>(scores, start, 1, groups, kWidth,
                                                  scratch, kBytes, positions, stream);
        break;
      case 1:
        launched = qsa_split_top<256, 5>(scores, start, 1, groups, kWidth,
                                         scratch, kBytes, positions, stream);
        break;
      case 64: qsa_launch_rank<64>(scores, start, visible, positions, stream); break;
      case 128: qsa_launch_rank<128>(scores, start, visible, positions, stream); break;
      case 256: qsa_launch_rank<256>(scores, start, visible, positions, stream); break;
      default: std::abort();
    }
    if (!launched) std::abort();
  }

  float Time(int variant) const {
    constexpr int reps = 256;
    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));
    for (int i = 0; i < 16; ++i) Run(variant);
    std::vector<float> ms(7);
    for (float& t : ms) {
      CUDA(cudaEventRecord(a, stream));
      for (int i = 0; i < reps; ++i) Run(variant);
      CUDA(cudaEventRecord(b, stream));
      CUDA(cudaGetLastError());
      CUDA(cudaEventSynchronize(b));
      CUDA(cudaEventElapsedTime(&t, a, b));
    }
    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.f / reps;
  }
};

std::vector<int> Reference(const Row& row, const std::vector<float>& scores) {
  std::vector<int> order(row.visible);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  std::vector<int> out(kWidth, -1);
  for (int j = 0; j < kQsaWinners * kIndexGroup; ++j) {
    out[j] = order[j / kIndexGroup] * kIndexGroup + j % kIndexGroup;
  }
  for (int j = row.visible * kIndexGroup; j <= row.start; ++j) {
    out[kQsaWinners * kIndexGroup + j % kIndexGroup] = j;
  }
  return out;
}

void Verify(const Row& row, int pattern, const std::vector<float>& scores) {
  const auto expected = Reference(row, scores);
  std::vector<int> got(kWidth);
  CUDA(cudaMemcpyAsync(row.scores, scores.data(), row.groups * sizeof(float),
                       cudaMemcpyHostToDevice, row.stream));
  for (int variant : {0, 1, 64, 128, 256}) {
    if (variant > 1 && row.groups > kQsaRankLimit) continue;
    CUDA(cudaMemsetAsync(row.positions, 0x55, kWidth * sizeof(int), row.stream));
    row.Run(variant);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpyAsync(got.data(), row.positions, kWidth * sizeof(int),
                         cudaMemcpyDeviceToHost, row.stream));
    CUDA(cudaStreamSynchronize(row.stream));
    if (got != expected) {
      int j = int(std::mismatch(got.begin(), got.end(), expected.begin()).first - got.begin());
      std::fprintf(stderr, "FAIL mode=%d pattern=%d groups=%d visible=%d start=%d pos[%d]=%d want=%d\n",
                   variant, pattern, row.groups, row.visible, row.start, j, got[j], expected[j]);
      std::exit(1);
    }
  }
}
}  // namespace

int main() {
  // Exercise the opt-in dispatcher (including the over-limit fallback) and
  // call the old implementation directly, without changing cached settings.
  setenv("MLC_QSA_TOP_V2", "1", 1);
  Row row{};
  CUDA(cudaStreamCreateWithFlags(&row.stream, cudaStreamNonBlocking));
  CUDA(cudaMalloc(&row.scores, kMaxGroups * sizeof(float)));
  CUDA(cudaMalloc(&row.positions, kWidth * sizeof(int)));
  CUDA(cudaMalloc(&row.scratch, kBytes));
  std::mt19937 rng(813);
  std::vector<float> scores(kMaxGroups);
  int cases = 0;
  for (int pattern = 0; pattern < 7; ++pattern) {
    for (int g = 0; g < kMaxGroups; ++g) {
      switch (pattern) {
        case 0: scores[g] = float(rng() % 7); break;
        case 1: scores[g] = g & 1 ? 0.f : -0.f; break;
        case 2: scores[g] = 1.f + float(rng() % 2048) * std::numeric_limits<float>::epsilon(); break;
        case 3: scores[g] = g % 5 ? 1.f : std::numeric_limits<float>::infinity(); break;
        case 4: scores[g] = float(g); break;
        case 5: scores[g] = float(kMaxGroups - g); break;
        case 6: scores[g] = float(rng()) * 0x1p-32f; break;
      }
    }
    for (int n : {513, 519, 600, 1024, 1280, 1281, 2047, 2048, 2049, 2055, 2064, 2079,
                  2080, 2303, 2304, 2305, 4097, kMaxGroups}) {
      for (int tail = 0; tail < kIndexGroup; ++tail) {
        row.groups = n;
        row.visible = n;
        row.start = n * kIndexGroup + tail - 1;
        Verify(row, pattern, scores);
        ++cases;
        if (n == 2080) {
          row.groups = 2304;  // Ignore even large scores in the invisible suffix.
          Verify(row, pattern, scores);
          ++cases;
        }
      }
    }
  }
  std::printf("PASS: %d cases, CPU stable order vs split, dispatch and all rank variants\n", cases);
  // The final verification left the full random score row resident.
  for (int n : {513, 1024, 1280, 1281, 2048, 2049, 2064, 2080, 2304}) {
    row.visible = row.groups = n;
    row.start = n * kIndexGroup + 1;
    float ref = row.Time(0), a = row.Time(64), b = row.Time(128), c = row.Time(256);
    std::printf("groups=%d us: split=%.3f rank64=%.3f rank128(1)=%.3f rank256=%.3f best=%.2fx\n",
                n, ref, a, b, c, ref / std::min({a, b, c}));
  }
  CUDA(cudaFree(row.scratch));
  CUDA(cudaFree(row.positions));
  CUDA(cudaFree(row.scores));
  CUDA(cudaStreamDestroy(row.stream));
}
