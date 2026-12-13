// SPDX-License-Identifier: Apache-2.0
#include "gguf_blas_group.h"

#include <cuda_runtime.h>

#include <limits>

namespace {

constexpr int kAlignment = 16;
constexpr int kThreads = 128;
constexpr int kMaxExperts = 256;

struct Layout {
  std::size_t bytes = 0;
  std::size_t weight_bytes;
  std::size_t a, b, c, tail_x, tile_y;
  int batches;
  int tails;  // E possible partial tiles, even with an arbitrarily skewed histogram.
  int outputs;  // One distinct scratch C per tail or inactive slot; see make_tables.
};

bool append(std::size_t* end, std::size_t count, std::size_t item_bytes, std::size_t* begin) {
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  if (*end > limit - (kAlignment - 1)) return false;
  *begin = (*end + kAlignment - 1) & ~std::size_t{kAlignment - 1};
  if (count > (limit - *begin) / item_bytes) return false;
  *end = *begin + count * item_bytes;
  return true;
}

bool supported(int m, int e, int n, int k, int tile_m) {
  return m >= 0 && e > 0 && e <= kMaxExperts && n > 0 && n % 8 == 0 && k > 0 && k % 8 == 0 &&
         (tile_m == 16 || tile_m == 32 || tile_m == 64) &&
         e <= std::numeric_limits<int>::max() / n &&
         e <= std::numeric_limits<int>::max() - m / tile_m;
}

Layout layout(int m, int e, int n, int k, int tile_m) {
  Layout l{};
  if (!supported(m, e, n, k, tile_m) || m == 0) return l;
  l.weight_bytes = gguf_blas_prefill_scratch_bytes(e * n, k);
  if (!l.weight_bytes) return l;
  l.batches = m / tile_m + e;
  l.tails = e;
  const int max_tiles = (tile_m - 1) * e / tile_m;
  // Let F=sum floor(count[e]/tile_m) and S=sum count[e]%tile_m. There are
  // batch-F = E+floor(S/tile_m) scratch outputs, <= E+floor(E*(tile_m-1)/tile_m).
  // In the small-M case batch itself is a tighter bound.
  l.outputs = e + (m / tile_m < max_tiles ? m / tile_m : max_tiles);
  std::size_t end = l.weight_bytes;
  if (!append(&end, l.batches, sizeof(void*), &l.a) ||
      !append(&end, l.batches, sizeof(void*), &l.b) ||
      !append(&end, l.batches, sizeof(void*), &l.c) ||
      !append(&end, static_cast<std::size_t>(l.tails) + 1,
              static_cast<std::size_t>(tile_m) * k * sizeof(__half), &l.tail_x) ||
      !append(&end, l.outputs, static_cast<std::size_t>(tile_m) * n * sizeof(__half), &l.tile_y)) {
    return Layout{};
  }
  l.bytes = end;
  return l;
}

// One small CTA computes a prefix of the number of complete tiles. The prefix is used
// only for the C scratch index: virtual batch slot b minus preceding full-tile count
// is unique among all tails and inactive slots (overlapping cuBLAS C matrices are invalid).
// Keep the prefix in the same block as table construction so it needs no global storage.
template <int Tile>
__global__ void make_tables(const __half* x, __half* out, const int32_t* indptr,
                            const __half* weight, const void** a, const void** b, void** c,
                            __half* tail_x, __half* tile_y, int e, int n, int k, int batches) {
  extern __shared__ int prefix[];
  const int t = threadIdx.x;
  if (t < e) {
    const int from = indptr[t], to = indptr[t + 1];
    prefix[t] = (to - from) / Tile;
  }
  __syncthreads();
  // Hillis-Steele scan over the (256 for Qwen4) expert histogram. It is independent of
  // tensor width or routes and runs inside a single CTA; no ordered atomics or host read.
  for (int step = 1; step < e; step *= 2) {
    // e <= kMaxExperts <= blockDim.x; in-place read and write need separate barriers.
    const bool update = t < e && t >= step;
    const int delta = update ? prefix[t - step] : 0;
    __syncthreads();
    if (update) prefix[t] += delta;
    __syncthreads();
  }

  const std::size_t weight_stride = static_cast<std::size_t>(n) * k;
  const std::size_t x_stride = static_cast<std::size_t>(Tile) * k;
  const std::size_t y_stride = static_cast<std::size_t>(Tile) * n;
  const __half* zero = tail_x + static_cast<std::size_t>(e) * x_stride;
  for (int64_t i = t; i < batches; i += blockDim.x) {
    // The virtual start floor(indptr[j]/Tile)+j is strictly increasing even for empty experts,
    // so the binary lookup also assigns spare slots. No assumption about route balance.
    int lo = 0, hi = e;
    while (hi - lo > 1) {
      const int mid = lo + (hi - lo) / 2;
      if (indptr[mid] / Tile + mid <= i) lo = mid;
      else hi = mid;
    }
    const int from = indptr[lo], to = indptr[lo + 1];
    const int whole = (to - from) / Tile;
    const int slot = static_cast<int>(i) - (from / Tile + lo);
    b[i] = weight + static_cast<std::size_t>(lo) * weight_stride;
    if (slot < whole) {
      const int begin = from + slot * Tile;
      a[i] = x + static_cast<std::size_t>(begin) * k;
      c[i] = out + static_cast<std::size_t>(begin) * n;
    } else {
      const int full_before = lo == 0 ? 0 : prefix[lo - 1];
      const int scratch_slot = static_cast<int>(i) - full_before - whole;
      const bool partial = slot == whole && (to - from) % Tile;
      // Use a shared zero B-input for inactive slots but an always distinct C output.
      // Point inactive weights at expert 0 to increase cache reuse for wasted work.
      a[i] = partial ? tail_x + static_cast<std::size_t>(lo) * x_stride : zero;
      if (!partial) b[i] = weight;
      c[i] = tile_y + static_cast<std::size_t>(scratch_slot) * y_stride;
    }
  }
}

// Each half matrix uses 16-byte vectors; row strides, pointers and tail widths are
// aligned by the public contract. Full tiles avoid the scratch copy in both directions.
template <int Tile, bool Scatter>
__global__ void copy_tails(const int32_t* indptr, const uint4* src, uint4* dst,
                           void* const* table, int e, int width) {
  for (int64_t expert = blockIdx.x; expert < e + (Scatter ? 0 : 1); expert += gridDim.x) {
    const int w = width / (sizeof(uint4) / sizeof(__half));
    const bool zero_tile = expert == e;
    const int from = zero_tile ? 0 : indptr[expert];
    const int to = zero_tile ? 0 : indptr[expert + 1];
    const int tail = (to - from) % Tile;
    const int first_row = to - tail;
    if (!tail && !zero_tile) continue;
    const int64_t count = static_cast<int64_t>(Scatter ? tail : Tile) * w;
    if constexpr (Scatter) {
      const int64_t slot = from / Tile + expert + (to - from) / Tile;
      const uint4* y = static_cast<const uint4*>(table[slot]);
      auto* d = dst + static_cast<std::size_t>(first_row) * w;
      for (int64_t i = threadIdx.x; i < count; i += blockDim.x) d[i] = y[i];
    } else {
      auto* d = dst + static_cast<std::size_t>(expert) * Tile * w;
      const auto* s = src + static_cast<std::size_t>(first_row) * w;
      const int64_t valid = static_cast<int64_t>(tail) * w;
      for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
        d[i] = i < valid ? s[i] : make_uint4(0, 0, 0, 0);
      }
    }
  }
}

cublasStatus_t blas_status(cudaError_t status) {
  switch (status) {
    case cudaSuccess: return CUBLAS_STATUS_SUCCESS;
    case cudaErrorInvalidValue: return CUBLAS_STATUS_INVALID_VALUE;
    case cudaErrorNoKernelImageForDevice: return CUBLAS_STATUS_ARCH_MISMATCH;
    default: return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

template <int Tile>
cublasStatus_t run(cublasHandle_t handle, const __half* x, const int32_t* indptr,
                   const uint8_t* packed, const int32_t* rows, const int32_t* columns,
                   int e, int n, int k, __half* out, uint8_t* scratch, const Layout& l) {
  cudaStream_t stream;
  auto status = cublasGetStream(handle, &stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;

  auto* weight = reinterpret_cast<__half*>(scratch);
  auto* a = reinterpret_cast<const void**>(scratch + l.a);
  auto* b = reinterpret_cast<const void**>(scratch + l.b);
  auto* c = reinterpret_cast<void**>(scratch + l.c);
  auto* tail_x = reinterpret_cast<__half*>(scratch + l.tail_x);
  auto* tile_y = reinterpret_cast<__half*>(scratch + l.tile_y);

  status = blas_status(gguf_blas_prefill_dequantize(packed, rows, columns, nullptr, e * n, e * n,
                                                   k, weight, l.weight_bytes, stream));
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  make_tables<Tile><<<1, kMaxExperts, static_cast<std::size_t>(e) * sizeof(int), stream>>>(
      x, out, indptr, weight, a, b, c, tail_x, tile_y, e, n, k, l.batches);
  status = blas_status(cudaGetLastError());
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  copy_tails<Tile, false><<<e + 1, kThreads, 0, stream>>>(
      indptr, reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(tail_x), nullptr, e, k);
  status = blas_status(cudaGetLastError());
  if (status != CUBLAS_STATUS_SUCCESS) return status;

  // cuBLAS takes GPU pointer arrays and a host-known batch count. X and W are row-major;
  // equivalent column-major operation is W^T[N,K] * X^T[K,Tile] -> Y^T[N,Tile].
  const float alpha = 1.f, beta = 0.f;
  status = cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, Tile, k, &alpha, b, CUDA_R_16F,
                             k, a, CUDA_R_16F, k, &beta, c, CUDA_R_16F, n, l.batches,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  copy_tails<Tile, true><<<e, kThreads, 0, stream>>>(
      indptr, nullptr, reinterpret_cast<uint4*>(out), c, e, n);
  return blas_status(cudaGetLastError());
}

bool aligned(const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % kAlignment == 0; }

}  // namespace

extern "C" std::size_t gguf_blas_group_scratch_bytes(int m, int e, int n, int k, int tile_m) {
  return layout(m, e, n, k, tile_m).bytes;
}

extern "C" cublasStatus_t gguf_blas_group(cublasHandle_t handle, const __half* x,
                                          const int32_t* indptr, const uint8_t* packed,
                                          const int32_t* rows, const int32_t* columns, int m, int e,
                                          int n, int k, int tile_m, __half* out, void* scratch,
                                          std::size_t scratch_bytes) {
  if (!supported(m, e, n, k, tile_m)) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0) return CUBLAS_STATUS_SUCCESS;
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  const auto l = layout(m, e, n, k, tile_m);
  if (!l.bytes || scratch_bytes < l.bytes || !indptr || !packed || !rows || !aligned(x) ||
      !aligned(out) || !aligned(scratch)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  auto* buf = static_cast<uint8_t*>(scratch);
  switch (tile_m) {
    case 16: return run<16>(handle, x, indptr, packed, rows, columns, e, n, k, out, buf, l);
    case 32: return run<32>(handle, x, indptr, packed, rows, columns, e, n, k, out, buf, l);
    case 64: return run<64>(handle, x, indptr, packed, rows, columns, e, n, k, out, buf, l);
    default: return CUBLAS_STATUS_INVALID_VALUE;
  }
}
