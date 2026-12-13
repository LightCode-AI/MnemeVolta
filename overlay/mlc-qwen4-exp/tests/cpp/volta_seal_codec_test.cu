// SPDX-License-Identifier: Apache-2.0

#include "../../cpp/sealkv/volta_seal_codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kDim = VSC_HEAD_DIM;
constexpr int kHalf = VSC_HALF_DIM;
constexpr int kTokens = VSC_BLOCK_TOKENS;
constexpr int kSlots = 3;
constexpr int kRun = 2;
constexpr int kFirstBlock = 10;  // maps to slots 1,2; does not overwrite slot 0
constexpr int kSink = 128;
constexpr int kUntil = (kFirstBlock + kRun) * kTokens;
constexpr float kMarker = 7.f;
constexpr uint8_t kCodeMarker = 0xa5;

#define CHECK(x)                                                                      \
  do {                                                                                \
    if (!(x)) {                                                                       \
      std::fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

#define CUDA(x)                                                                         \
  do {                                                                                  \
    const cudaError_t err = (x);                                                         \
    if (err != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x,                \
                   cudaGetErrorString(err));                                             \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

template <typename T>
struct DeviceArray {
  T* data = nullptr;
  size_t size;

  explicit DeviceArray(size_t n) : size(n) { CUDA(cudaMalloc(&data, size * sizeof(T))); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  ~DeviceArray() { CUDA(cudaFree(data)); }

  void Upload(const T* values, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(data, values, size * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
  std::vector<T> Download(cudaStream_t stream) const {
    std::vector<T> values(size);
    CUDA(cudaMemcpyAsync(values.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    return values;
  }
};

struct Side {
  int bits;
  int bytes;
  DeviceArray<uint8_t> codes;
  DeviceArray<__half> scale;
  DeviceArray<__half> mean;

  Side(int b, cudaStream_t stream)
      : bits(b), bytes(kHalf * b / 8), codes(kSlots * 2 * kTokens * bytes),
        scale(kSlots * 2 * kTokens), mean(kSlots * VSC_MEAN_HALF_WORDS) {
    CUDA(cudaMemsetAsync(codes.data, kCodeMarker, codes.size, stream));
    CUDA(cudaMemsetAsync(mean.data, kCodeMarker, mean.size * sizeof(__half), stream));
  }

  vsc_side_buf Buffer() { return {codes.data, scale.data, mean.data, bits}; }
};

using Vector = std::array<float, kDim>;

// Dense CPU matrix multiplication, independent of the GPU butterfly.
int HadamardEntry(int i, int j) {
  int x = i & j;
  int sign = 1;
  while (x != 0) {
    x &= x - 1;
    sign = -sign;
  }
  return sign;
}

Vector Rotate(const Vector& x, const std::array<int8_t, kDim>& sign, bool inverse) {
  Vector y;
  for (int h = 0; h < 2; ++h) {
    for (int i = 0; i < kHalf; ++i) {
      double sum = 0.;
      for (int j = 0; j < kHalf; ++j) {
        int d = h * kHalf + j;
        sum += static_cast<double>(x[d]) * HadamardEntry(i, j) * (inverse ? 1 : sign[d]);
      }
      int d = h * kHalf + i;
      y[d] = static_cast<float>(sum / std::sqrt(128.) * (inverse ? sign[d] : 1));
    }
  }
  return y;
}

// Verify the raw 132-byte wire record against independently computed means.
Vector CheckMeanRecord(const __half* record, const Vector* rotated) {
  std::array<double, kDim> exact{};
  for (int t = 0; t < kTokens; ++t) {
    for (int d = 0; d < kDim; ++d) exact[d] += static_cast<double>(rotated[t][d]) / kTokens;
  }
  const uint8_t* nibbles = reinterpret_cast<const uint8_t*>(record);
  Vector reconstructed;
  for (int h = 0; h < 2; ++h) {
    double peak = 0.;
    for (int j = 0; j < kHalf; ++j) peak = std::max(peak, std::abs(exact[h * kHalf + j]));
    float ref_scale = __half2float(__float2half(static_cast<float>(peak / 7.)));
    float scale = __half2float(record[64 + h]);
    CHECK(std::abs(ref_scale - scale) < .0001f);
    for (int j = 0; j < kHalf; ++j) {
      int d = h * kHalf + j;
      int q = (d % 2 ? nibbles[d / 2] / 16 : nibbles[d / 2] % 16) - 8;
      if (scale == 0.f) {
        CHECK(ref_scale == 0.f && q == 0);
      } else {
        double target = exact[d] / scale;
        double best = std::clamp(std::nearbyint(target), -8., 7.);
        // The GPU butterfly and float summation tree can differ from the
        // double-precision oracle at ties; require a nearest code either way.
        CHECK(std::abs(q - target) <= std::abs(best - target) + .00005);
      }
      reconstructed[d] = q * scale;
    }
  }
  return reconstructed;
}

// This fixed Gaussian test table exercises the caller-table interface without
// depending on the runtime's Appendix-F table generator or its sign vector.
std::array<__half, VSC_CODEBOOK_SIZE> TestCodebook() {
  std::array<__half, VSC_CODEBOOK_SIZE> table;
  std::mt19937 rng(89491);
  std::normal_distribution<float> level(0.f, 2.f);
  for (auto& x : table) x = __float2half(level(rng));
  return table;
}

// Read ten circular bits individually to test the GPU two-byte extraction,
// especially indices 126,127 at 4b and 124..127 at 2b.
int Window(const uint8_t* bytes, int bits, int index) {
  int word = 0;
  for (int bit = 0; bit < VSC_TRELLIS_L; ++bit) {
    int n = (index * bits + bit) % (kHalf * bits);
    word += ((bytes[n / 8] >> (n % 8)) & 1) << bit;
  }
  return word;
}

// Independent scalar Viterbi oracle, enumerating outgoing edges rather than
// incoming. The source/destination pair is either free or the same fixed
// boundary, matching the two searches specified by the codec.
std::vector<double> PathCosts(const Vector& x, int half, int bits, float scale,
                              const std::array<__half, VSC_CODEBOOK_SIZE>& cb, int start) {
  const int states = 1 << (VSC_TRELLIS_L - bits);
  const int branches = 1 << bits;
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> costs(states, start < 0 ? 0. : inf), next(states);
  if (start >= 0) costs[start] = 0.;
  for (int t = 0; t < kHalf; ++t) {
    std::fill(next.begin(), next.end(), inf);
    for (int from = 0; from < states; ++from) {
      for (int edge = 0; edge < branches; ++edge) {
        const int window = from + edge * states;
        int to = window / branches;
        double error = static_cast<double>(x[half * kHalf + t]) / scale - __half2float(cb[window]);
        next[to] = std::min(next[to], costs[from] + error * error);
      }
    }
    costs.swap(next);
  }
  return costs;
}

void CheckSide(vsc_pool* pool, vsc_side which, const Side& side, cudaStream_t stream,
               const std::vector<__half>& input, const std::array<int8_t, kDim>& sign,
               const std::array<__half, VSC_CODEBOOK_SIZE>& cb, bool check_sparse) {
  const int bits = side.bits;
  const int bytes = side.bytes;
  std::vector<uint8_t> codes = side.codes.Download(stream);
  std::vector<__half> mean = side.mean.Download(stream);
  std::vector<__half> scale = side.scale.Download(stream);
  for (int i = 0; i < 2 * kTokens * bytes; ++i) CHECK(codes[i] == kCodeMarker);
  const uint8_t* mean_bytes = reinterpret_cast<const uint8_t*>(mean.data());
  for (int i = 0; i < 132; ++i) CHECK(mean_bytes[i] == kCodeMarker);

  std::vector<Vector> rotated(kRun * kTokens), residual(kRun * kTokens);
  std::array<Vector, kSlots> reconstructed_means;
  double residual_energy = 0.;
  for (int i = 0; i < kRun * kTokens; ++i) {
    Vector raw;
    for (int j = 0; j < kDim; ++j) raw[j] = __half2float(input[i * kDim + j]);
    rotated[i] = Rotate(raw, sign, false);
  }

  for (int block = 0; block < kRun; ++block) {
    int slot = (kFirstBlock + block) % kSlots;
    const __half* record = mean.data() + slot * VSC_MEAN_HALF_WORDS;
    const Vector mu = CheckMeanRecord(record, rotated.data() + block * kTokens);
    reconstructed_means[slot] = mu;
    for (int d = 0; d < kDim; ++d) {
      for (int t = 0; t < kTokens; ++t) {
        int i = block * kTokens + t;
        residual[i][d] = rotated[i][d] - mu[d];
        residual_energy += residual[i][d] * residual[i][d];
      }
    }
    for (int t = 0; t < kTokens; ++t) {
      int i = block * kTokens + t;
      for (int h = 0; h < 2; ++h) {
        int row = (slot * 2 + h) * kTokens + t;
        float s = __half2float(scale[row]);
        if (block == 0 && h == 1) {
          CHECK(s == 0.f);
          for (int j = 0; j < bytes; ++j) CHECK(codes[row * bytes + j] == 0);
          continue;
        }

        double u = 0., u2 = 0.;
        for (int d = 0; d < kHalf; ++d) {
          double r = residual[i][h * kHalf + d];
          u += r;
          u2 += r * r;
        }
        u /= kHalf;
        u2 /= kHalf;
        CHECK(std::abs(s - .5 * std::sqrt(u2 - u * u)) < .0005);
        if (t == 7) {
          auto free = PathCosts(residual[i], h, bits, s, cb, -1);
          int start = static_cast<int>(std::min_element(free.begin(), free.end()) - free.begin());
          const uint8_t* code = codes.data() + row * bytes;
          CHECK((Window(code, bits, 0) & ((1 << (10 - bits)) - 1)) == start);
          auto closed = PathCosts(residual[i], h, bits, s, cb, start);
          double actual = 0.;
          for (int d = 0; d < kHalf; ++d) {
            double e = static_cast<double>(residual[i][h * kHalf + d]) / s -
                       __half2float(cb[Window(code, bits, d)]);
            actual += e * e;
          }
          CHECK(std::abs(actual - closed[start]) < .001);
        }
      }
    }
  }

  std::vector<int32_t> pos;
  const int first = kFirstBlock * kTokens;
  for (int i = first; i < kUntil; ++i) pos.push_back(i);
  std::reverse(pos.begin(), pos.end());
  if (check_sparse) {
    pos.insert(pos.begin() + 1, {-1, kSink - 1, kUntil, kUntil + 120});
    pos.push_back(first + 5);  // duplicate, partial final CTA
    pos.push_back(-33);
  }
  DeviceArray<int32_t> d_pos(pos.size());
  DeviceArray<__half> d_out(pos.size() * kDim);
  std::vector<__half> markers(d_out.size, __float2half(kMarker));
  d_out.Upload(markers.data(), stream);
  d_pos.Upload(pos.data(), stream);
  CUDA(vsc_decode_positions(pool, stream, which, d_pos.data, static_cast<int>(pos.size()),
                            kSink, kUntil, d_out.data));
  auto output = d_out.Download(stream);
  DeviceArray<__half> d_mirror((kUntil - first) * kDim);
  CUDA(vsc_decode_range(pool, stream, which, first, kUntil - first, d_mirror.data));
  auto mirror = d_mirror.Download(stream);
  double error = 0.;
  for (size_t entry = 0; entry < pos.size(); ++entry) {
    int p = pos[entry];
    if (p < kSink || p >= kUntil) {
      for (int d = 0; d < kDim; ++d) CHECK(__half2float(output[entry * kDim + d]) == kMarker);
      continue;
    }
    int slot = (p / kTokens) % kSlots;
    int t = p % kTokens;
    Vector y;
    for (int d = 0; d < kDim; ++d) {
      int row = (slot * 2 + d / kHalf) * kTokens + t;
      int code = Window(codes.data() + row * bytes, bits, d % kHalf);
      y[d] = std::fma(__half2float(scale[row]), __half2float(cb[code]),
                      reconstructed_means[slot][d]);
    }
    const Vector reference = Rotate(y, sign, true);
    for (int d = 0; d < kDim; ++d) {
      float gpu = __half2float(output[entry * kDim + d]);
      CHECK(__half_as_ushort(output[entry * kDim + d]) ==
            __half_as_ushort(mirror[(p - first) * kDim + d]));
      CHECK(std::abs(gpu - reference[d]) < .0016f);
      double diff = gpu - __half2float(input[(p - first) * kDim + d]);
      error += diff * diff;
    }
  }
  const double nmse = error / residual_energy;
  std::printf("  side %s, %db, reconstruction MSE / residual energy: %.5f\n",
              which == VSC_SIDE_K ? "K" : "V", bits, nmse);
  CHECK(nmse < (bits == 4 ? .025 : .18));
}

}  // namespace

int main() {
  cudaStream_t stream;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK(VSC_MEAN_BYTES_PER_BLOCK == 132 && VSC_MEAN_HALF_WORDS == 66);
  CHECK(vsc_block_bytes(4) == 2244 && vsc_block_bytes(2) == 1220 && vsc_block_bytes(3) == 0);
  CHECK(vsc_encode_blocks(nullptr, stream, nullptr, nullptr, 0, 0) == cudaSuccess);
  CHECK(vsc_decode_positions(nullptr, stream, VSC_SIDE_K, nullptr, 0, 0, 0, nullptr) == cudaSuccess);

  const auto cb = TestCodebook();
  std::array<int8_t, kDim> sign;
  std::mt19937 rng(39103);
  for (int i = 0; i < kDim; ++i) sign[i] = (rng() & 1) == 0 ? -1 : 1;
  std::normal_distribution<float> noise(0.f, .3f);
  std::vector<__half> k_in(kRun * kTokens * kDim), v_in(k_in.size());
  for (int i = 0; i < kRun * kTokens; ++i) {
    for (int d = 0; d < kDim; ++d) {
      float common = (i < kTokens && d >= kHalf) ? 0.f : .45f * std::sin(d * .13f);
      float a = i < kTokens && d >= kHalf ? 0.f : noise(rng);
      float b = i < kTokens && d >= kHalf ? 0.f : noise(rng);
      k_in[i * kDim + d] = __float2half(common + a);
      v_in[i * kDim + d] = __float2half(-common + b);
    }
  }
  DeviceArray<__half> d_cb(cb.size()), d_k(k_in.size()), d_v(v_in.size());
  DeviceArray<int8_t> d_sign(sign.size());
  d_cb.Upload(cb.data(), stream);
  d_sign.Upload(sign.data(), stream);
  d_k.Upload(k_in.data(), stream);
  d_v.Upload(v_in.data(), stream);

  constexpr int kModes[][2] = {{4, 4}, {4, 2}, {2, 2}};
  for (const auto& bits : kModes) {
    std::printf("Seal K%d/V%d\n", bits[0], bits[1]);
    Side k(bits[0], stream), v(bits[1], stream);
    vsc_pool pool{kSlots, k.Buffer(), v.Buffer(), d_cb.data, d_sign.data};
    CHECK(vsc_encode_blocks(&pool, stream, d_k.data, d_v.data, kFirstBlock + 1, kRun) ==
          cudaErrorInvalidValue);
    CHECK(vsc_encode_blocks(&pool, stream, d_k.data, d_v.data, -1, kRun) == cudaErrorInvalidValue);
    // Use both skipped-side launches as well as the fused K/V launch.
    if (bits[0] == 2) {
      CUDA(vsc_encode_blocks(&pool, stream, d_k.data, nullptr, kFirstBlock, kRun));
      CUDA(vsc_encode_blocks(&pool, stream, nullptr, d_v.data, kFirstBlock, kRun));
    } else {
      CUDA(vsc_encode_blocks(&pool, stream, d_k.data, d_v.data, kFirstBlock, kRun));
    }
    CheckSide(&pool, VSC_SIDE_K, k, stream, k_in, sign, cb, true);
    CheckSide(&pool, VSC_SIDE_V, v, stream, v_in, sign, cb, false);
  }

  CUDA(cudaStreamDestroy(stream));
  std::puts("volta_seal_codec: PASS");
  return 0;
}
