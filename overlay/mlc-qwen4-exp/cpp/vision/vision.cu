// SPDX-License-Identifier: Apache-2.0
// Standalone FP16 Qwen4 ViT + merger for a single 512x512 RGB image on GPU 0.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

#define CUDA(x) do { auto err = (x); if (err != cudaSuccess) \
  throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(err)); } while (0)
#define BLAS(x) do { auto err = (x); if (err != CUBLAS_STATUS_SUCCESS) \
  throw std::runtime_error(std::string(#x) + ": " + std::to_string(int(err))); } while (0)

namespace {
constexpr int N = 1024, H = 1152, F = 4304, HD = 72, NH = 16, TILE = 32, LAYERS = 27;
constexpr int MERGED = 4 * H, OUT = 2048, MAX_TILE = H * F / 2;
constexpr int AUX = LAYERS * (9 * H + F) + 3 * H + MERGED + OUT;
constexpr size_t WEIGHTS = 1536 * H + LAYERS * (4 * H * H + 2 * H * F) + MERGED * (MERGED + OUT);

// All explicit device storage, including cuBLAS workspace. Keep the tile
// buffers independent of the activations so copies can overlap computation.
struct Arena {
  alignas(256) half stage[2][MAX_TILE];
  alignas(256) half x[N * H], tmp[N * H], big[N * F];
  alignas(256) float score[NH * TILE * N];
  alignas(256) half prob[NH * TILE * N];
  alignas(256) float aux[AUX];
  alignas(256) float2 rope[N * 36];
  alignas(256) unsigned char workspace[4 << 20];
};
static_assert(sizeof(Arena) <= (32 << 20));
static_assert(sizeof(half) * WEIGHTS == 887021568);

__device__ float sumwarp(float x) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
  return x;
}

__device__ float sumblock(float x, float* sh) {
  int t = threadIdx.x;
  x = sumwarp(x);
  if (!(t & 31)) sh[t / 32] = x;
  __syncthreads();
  float y = sumwarp((t & 31) < 8 ? sh[t & 31] : 0.f);
  y = __shfl_sync(0xffffffff, y, 0);
  __syncthreads();
  return y;
}

__global__ void norm(const half* x, half* y, const float* gamma, const float* beta) {
  __shared__ float sh[8];
  int t = threadIdx.x;
  x += blockIdx.x * H;
  y += blockIdx.x * H;
  float a = 0.f, v = 0.f;
  for (int i = t; i < H; i += 256) a += __half2float(x[i]);
  float mean = sumblock(a, sh) / H;
  for (int i = t; i < H; i += 256) {
    float z = __half2float(x[i]) - mean;
    v += z * z;
  }
  float inv = rsqrtf(sumblock(v, sh) / H + 1e-6f);
  for (int i = t; i < H; i += 256)
    y[i] = __float2half_rn((__half2float(x[i]) - mean) * inv * gamma[i] + beta[i]);
}

enum Activation { Linear, FastGelu, Gelu };

__global__ void epilogue(half* dst, const float* bias, const half* add, int n, int width,
                         Activation op) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  float x = __half2float(dst[i]) + bias[i % width];
  if (op == FastGelu) x = .5f * x * (1.f + tanhf(.7978845608f * x * (1.f + .044715f * x * x)));
  if (op == Gelu) x = .5f * x * (1.f + erff(x * .7071067812f));
  if (add) x += __half2float(add[i]);
  dst[i] = __float2half_rn(x);
}

__global__ void rotate(half* qkv, const float2* rope) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int r = i / H, d = i % H, k = d % 36;
  int j = r * 3 * H + (d / 36) * HD + k;
  float2 cs = rope[r * 36 + k];
  float a = __half2float(qkv[j]), b = __half2float(qkv[j + 36]);
  qkv[j] = __float2half_rn(a * cs.x - b * cs.y);
  qkv[j + 36] = __float2half_rn(a * cs.y + b * cs.x);
}

__global__ void softmax(float* x, half* prob) {
  __shared__ float sh[8];
  int t = threadIdx.x;
  x += blockIdx.x * N;
  prob += blockIdx.x * N;
  float hi = -CUDART_INF_F;
  for (int i = t; i < N; i += 256) hi = fmaxf(hi, x[i]);
  for (int d = 16; d; d >>= 1) hi = fmaxf(hi, __shfl_down_sync(0xffffffff, hi, d));
  if (!(t & 31)) sh[t / 32] = hi;
  __syncthreads();
  hi = sh[t & 7];
  for (int d = 4; d; d >>= 1) hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, d));
  __syncthreads();
  float s = 0.f;
  for (int i = t; i < N; i += 256) {
    float e = __expf(x[i] - hi);
    x[i] = e;
    s += e;
  }
  float inv = 1.f / sumblock(s, sh);
  for (int i = t; i < N; i += 256) prob[i] = __float2half_rn(x[i] * inv);
}

struct Runner {
  cudaStream_t copy = nullptr, compute = nullptr;
  cudaEvent_t ready[2]{}, freeSlot[2]{};
  cublasHandle_t handle = nullptr;
  Arena* dev = nullptr;
  half* host = nullptr;  // Borrowed from Python until close.
  size_t offset = 0;
  int slot = 0;

  void init(half* data, const float* meta, const float2* coords) {
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
    for (int j = 0; j < 2; ++j) {
      CUDA(cudaEventCreateWithFlags(ready + j, cudaEventDisableTiming));
      CUDA(cudaEventCreateWithFlags(freeSlot + j, cudaEventDisableTiming));
    }
    BLAS(cublasCreate(&handle));
    BLAS(cublasSetStream(handle, compute));
    BLAS(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    CUDA(cudaHostRegister(data, WEIGHTS * sizeof(half), cudaHostRegisterDefault));
    host = data;
    CUDA(cudaMalloc(&dev, sizeof(Arena)));
    BLAS(cublasSetWorkspace(handle, dev->workspace, sizeof(dev->workspace)));
    CUDA(cudaMemcpyAsync(dev->aux, meta, sizeof(dev->aux), cudaMemcpyHostToDevice, compute));
    CUDA(cudaMemcpyAsync(dev->rope, coords, sizeof(dev->rope), cudaMemcpyHostToDevice, compute));
    CUDA(cudaStreamSynchronize(compute));
  }

  void gemm(const half* a, half* b, int rows, int k, int width, int chunk) {
    const float one = 1.f, zero = 0.f;
    const int count = k * chunk;
    if (count > MAX_TILE || width % chunk || offset + k * width > WEIGHTS)
      throw std::runtime_error("invalid vision weight slice");
    for (int j = 0; j < width; j += chunk) {
      half* w = dev->stage[slot];
      CUDA(cudaStreamWaitEvent(copy, freeSlot[slot], 0));
      CUDA(cudaMemcpyAsync(w, host + offset, count * sizeof(half), cudaMemcpyHostToDevice, copy));
      offset += count;
      CUDA(cudaEventRecord(ready[slot], copy));
      CUDA(cudaStreamWaitEvent(compute, ready[slot], 0));
      BLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, chunk, rows, k, &one, w, CUDA_R_16F, k,
                        a, CUDA_R_16F, k, &zero, b + j, CUDA_R_16F, width,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      CUDA(cudaEventRecord(freeSlot[slot], compute));
      slot ^= 1;
    }
  }

  void attention(half* qkv, half* out) {
    const float scale = 1.f / sqrtf(float(HD)), zero = 0.f, one = 1.f;
    rotate<<<N * H / 256, 256, 0, compute>>>(qkv, dev->rope);
    CUDA(cudaGetLastError());
    for (int j = 0; j < N; j += TILE) {
      BLAS(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, TILE, HD, &scale,
            qkv + H, CUDA_R_16F, 3 * H, HD, qkv + j * 3 * H, CUDA_R_16F, 3 * H, HD, &zero,
            dev->score, CUDA_R_32F, N, TILE * N, NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      softmax<<<NH * TILE, 256, 0, compute>>>(dev->score, dev->prob);
      CUDA(cudaGetLastError());
      BLAS(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, HD, TILE, N, &one,
            qkv + 2 * H, CUDA_R_16F, 3 * H, HD, dev->prob, CUDA_R_16F, N, TILE * N, &zero,
            out + j * H, CUDA_R_16F, H, HD, NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  }

  void run(const half* pixels, const half* pos, half* output) {
    slot = 0;
    offset = 0;
    half *x = dev->x, *tmp = dev->tmp, *big = dev->big;
    const float* ptr = dev->aux;
    CUDA(cudaMemcpyAsync(big, pixels, N * 1536 * sizeof(half), cudaMemcpyHostToDevice, compute));
    CUDA(cudaMemcpyAsync(tmp, pos, sizeof(dev->tmp), cudaMemcpyHostToDevice, compute));
    auto epi = [&](half* dst, const half* add, int n, int dim, Activation op) {
      epilogue<<<(n * dim + 255) / 256, 256, 0, compute>>>(dst, ptr, add, n * dim, dim, op);
      CUDA(cudaGetLastError());
      ptr += dim;
    };
    auto ln = [&]() {
      norm<<<N, 256, 0, compute>>>(x, tmp, ptr, ptr + H);
      CUDA(cudaGetLastError());
      ptr += 2 * H;
    };
    gemm(big, x, N, 1536, H, H);
    epi(x, tmp, N, H, Linear);
    for (int layer = 0; layer < LAYERS; ++layer) {
      ln();
      gemm(tmp, big, N, H, 3 * H, 3 * H / 2);
      epi(big, nullptr, N, 3 * H, Linear);
      attention(big, tmp);
      gemm(tmp, big, N, H, H, H);
      epi(big, x, N, H, Linear);
      // Save the residual before reusing the QKV buffer for the wider FFN.
      CUDA(cudaMemcpyAsync(x, big, sizeof(dev->x), cudaMemcpyDeviceToDevice, compute));
      ln();
      gemm(tmp, big, N, H, F, F / 2);
      epi(big, nullptr, N, F, FastGelu);
      gemm(big, tmp, N, F, H, H / 2);
      epi(tmp, x, N, H, Linear);
      std::swap(x, tmp);
    }
    ln();
    gemm(tmp, big, N / 4, MERGED, MERGED, 512);
    epi(big, nullptr, N / 4, MERGED, Gelu);
    gemm(big, x, N / 4, MERGED, OUT, 512);
    epi(x, nullptr, N / 4, OUT, Linear);
    if (offset != WEIGHTS || ptr != dev->aux + AUX) throw std::runtime_error("unused vision weights");
    CUDA(cudaMemcpyAsync(output, x, N / 4 * OUT * sizeof(half), cudaMemcpyDeviceToHost, compute));
    CUDA(cudaStreamSynchronize(compute));
  }

  ~Runner() {
    if (compute) cudaStreamSynchronize(compute);
    if (copy) cudaStreamSynchronize(copy);
    if (handle) cublasDestroy(handle);
    if (host) cudaHostUnregister(host);
    if (dev) cudaFree(dev);
    for (int i = 0; i < 2; ++i) {
      if (ready[i]) cudaEventDestroy(ready[i]);
      if (freeSlot[i]) cudaEventDestroy(freeSlot[i]);
    }
    if (copy) cudaStreamDestroy(copy);
    if (compute) cudaStreamDestroy(compute);
  }
};
}  // namespace

// Synchronous C ABI. The caller serializes access to each runner, owns the
// pinned weights and supplies a 512-byte error buffer for open and encode.
API void* mneme_vision_open(half* host, size_t bytes, const float* meta, size_t count,
                            const float2* coords, size_t* arena_bytes, char* error) {
  Runner* runner = nullptr;
  try {
    if (!host || bytes != sizeof(half) * WEIGHTS || !meta || count != AUX || !coords || !arena_bytes)
      throw std::runtime_error("invalid vision layout");
    CUDA(cudaSetDevice(0));
    runner = new Runner();
    runner->init(host, meta, coords);
    *arena_bytes = sizeof(Arena);
    return runner;
  } catch (const std::exception& e) {
    delete runner;
    std::snprintf(error, 512, "%s", e.what());
    return nullptr;
  }
}

API int mneme_vision_encode(Runner* runner, const half* pixels, const half* pos, half* out, char* error) {
  try {
    CUDA(cudaSetDevice(0));
    runner->run(pixels, pos, out);
    return 0;
  } catch (const std::exception& e) {
    // Python may release the input and output arrays as soon as we return.
    cudaStreamSynchronize(runner->compute);
    cudaStreamSynchronize(runner->copy);
    std::snprintf(error, 512, "%s", e.what());
    return -1;
  }
}

API void mneme_vision_close(Runner* runner) {
  cudaSetDevice(0);
  delete runner;
}
