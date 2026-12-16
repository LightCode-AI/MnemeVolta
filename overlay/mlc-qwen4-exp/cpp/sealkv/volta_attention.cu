// SPDX-License-Identifier: Apache-2.0
#include "volta_attention.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace mlc::llm::volta_kv {
namespace {
constexpr int kWarp = 32;
constexpr int kWarps = 8;
constexpr int kStride = kHeadDim + 2;
constexpr int kTokensPerSplit = 128;

__device__ float sum_warp(float x) {
  for (int offset = 16; offset != 0; offset /= 2) x += __shfl_down_sync(0xffffffff, x, offset);
  return __shfl_sync(0xffffffff, x, 0);
}

__device__ float2 rope_coefficients(int coordinate, int rotary_dim, int pos, float theta) {
  // Keep phase construction in FP64: even one FP32 ULP of the angle near
  // 524288 can otherwise perturb the fastest rotary channels appreciably.
  double angle = static_cast<double>(pos) * pow(static_cast<double>(theta),
                                                -2.0 * coordinate / rotary_dim);
  double s, c;
  sincos(angle, &s, &c);
  return {static_cast<float>(s), static_cast<float>(c)};
}

__global__ void rope_table_kernel(float2* table, int context, int rotary_dim, float theta) {
  const int half = rotary_dim / 2;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < context * half) table[i] = rope_coefficients(i % half, rotary_dim, i / half, theta);
}

template <bool Cached, bool Vision>
__device__ float rotate(const __half* src, int dim, int rotary_dim, int pos, float theta,
                        const float2* rope, int first_patch) {
  float x = __half2float(src[dim]);
  if (dim >= rotary_dim) return x;
  const int half = rotary_dim / 2;
  const int coordinate = dim % half;
  // Both halves of each rotary pair use the same interleaved T/H/W axis.
  // Mapped positions never exceed the physical row, so a bounded text table
  // is still sufficient for any tile that could use it before remapping.
  if constexpr (Vision) {
    const int k = pos - first_patch;
    if (k >= kImagePatches) {
      pos -= kImagePatches - kImageGrid;
    } else if (k >= 0) {
      const int axis = (dim % 32) % 3;
      pos = first_patch + (axis == 0 ? 0 : axis == 1 ? k / kImageGrid : k % kImageGrid);
    }
  }
  const float2 sc = Cached ? rope[pos * half + coordinate]
                           : rope_coefficients(coordinate, rotary_dim, pos, theta);
  float y = __half2float(src[(dim + half) % rotary_dim]);
  return x * sc.y + (dim < half ? -y : y) * sc.x;
}

template <bool Cached, bool Vision>
__global__ void qkv_kernel(const __half* q, const __half* k, const __half* v,
                           __half* q_rot, __half* k_sink, __half* v_sink,
                           __half* k_tail, __half* v_tail, int start,
                           int tail_capacity, int rotary_dim, float theta, const float2* rope,
                           int first_patch) {
  int d = threadIdx.x;
  int row = blockIdx.x;
  int head = blockIdx.y;
  int pos = start + row;
  if (head < kQueryHeads) {
    const std::size_t i = (row * kQueryHeads + head) * kHeadDim;
    q_rot[i + d] = __float2half_rn(
        rotate<Cached, Vision>(q + i, d, rotary_dim, pos, theta, rope, first_patch));
  } else {
    std::size_t src = row * kHeadDim;
    std::size_t dst = (pos < kSink ? pos : pos % tail_capacity) * kHeadDim;
    (pos < kSink ? k_sink : k_tail)[dst + d] =
        __float2half_rn(rotate<Cached, Vision>(k + src, d, rotary_dim, pos, theta, rope, first_patch));
    (pos < kSink ? v_sink : v_tail)[dst + d] = v[src + d];
  }
}

template <bool Cached, bool Vision>
__global__ void index_write_kernel(const __half* q, const __half* k, __half* q_rot,
                                   __half* raw, int start, int raw_capacity,
                                   int rotary_dim, float theta, const float2* rope, int first_patch) {
  int d = threadIdx.x;
  int row = blockIdx.x;
  int head = blockIdx.y;
  int pos = start + row;
  if (head < kIndexHeads) {
    const std::size_t i = (row * kIndexHeads + head) * kIndexDim;
    q_rot[i + d] = __float2half_rn(
        rotate<Cached, Vision>(q + i, d, rotary_dim, pos, theta, rope, first_patch));
  } else {
    raw[(pos % raw_capacity) * kIndexDim + d] = k[row * kIndexDim + d];
  }
}

template <bool Cached, bool Vision>
__global__ void index_pool_kernel(const __half* raw, const __half* weight, __half* pool,
                                  int first_group, int raw_capacity, int rotary_dim,
                                  float theta, float eps, const float2* rope, int first_patch) {
  __shared__ __half rounded[kIndexDim];
  __shared__ float warp_sums[4];
  __shared__ float rms;
  int d = threadIdx.x;
  int g = first_group + blockIdx.x;
  const int pos = g * kIndexGroup;
  float sum = 0.0f;
  for (int i = 0; i < kIndexGroup; ++i) {
    sum += __half2float(raw[((pos + i) % raw_capacity) * kIndexDim + d]);
  }
  const float avg = sum / kIndexGroup;
  float squared = sum_warp(avg * avg);
  if (d % kWarp == 0) warp_sums[d / kWarp] = squared;
  __syncthreads();
  if (d == 0) rms = rsqrtf((warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) /
                            kIndexDim + eps);
  __syncthreads();
  rounded[d] = __float2half_rn(avg * rms * __half2float(weight[d]));
  __syncthreads();
  pool[g * kIndexDim + d] = __float2half_rn(
      rotate<Cached, Vision>(rounded, d, rotary_dim, pos, theta, rope, first_patch));
}

__global__ void positions_kernel(int32_t* positions, const int32_t* groups,
                                 int start, int top_k, int stride) {
  int row = blockIdx.x;
  int len = start + row + 1;
  int complete = len / kIndexGroup;
  for (int j = threadIdx.x; j < stride; j += blockDim.x) {
    int token = -1;
    if (complete <= top_k) {
      if (j < len) token = j;
    } else if (j < top_k * kIndexGroup) {
      int group = groups[row * top_k + j / kIndexGroup];
      if (group >= 0 && group < complete) token = group * kIndexGroup + j % kIndexGroup;
    } else {
      int tail_pos = complete * kIndexGroup + j - top_k * kIndexGroup;
      if (tail_pos < len) token = tail_pos;
    }
    positions[row * stride + j] = token;
  }
}

__global__ void tail_kernel(const int32_t* positions, int entries, int sealed_until,
                            const __half* k_sink, const __half* v_sink,
                            const __half* k_tail, const __half* v_tail,
                            int tail_capacity, __half* keys, __half* values) {
  for (int i = blockIdx.x; i < entries; i += gridDim.x) {
    int token = positions[i];
    if (token < 0 || (token >= kSink && token < sealed_until)) continue;
    int d = threadIdx.x;
    bool sink = token < kSink;
    int offset = (sink ? token : token % tail_capacity) * kHeadDim + d;
    keys[i * kHeadDim + d] = (sink ? k_sink : k_tail)[offset];
    values[i * kHeadDim + d] = (sink ? v_sink : v_tail)[offset];
  }
}

// Read visibility depends on query position, not on the width of the current launch.
// max encoded coverage is based on the last row; earlier rows still use their own FP16 tail.
__global__ void mirror_kernel(const int32_t* positions, int start, int entries, int stride,
                              const __half* k_sink, const __half* v_sink, const __half* k_tail,
                              const __half* v_tail, int tail_capacity, const __half* k_mirror,
                              const __half* v_mirror, __half* keys, __half* values) {
  for (int i = blockIdx.x; i < entries; i += gridDim.x) {
    int token = positions[i];
    if (token < 0) continue;
    const int boundary = max(kSink, (start + i / stride - kSealCold) / kBlock * kBlock);
    const bool sink = token < kSink;
    const bool sealed = !sink && token < boundary;
    const int d = threadIdx.x;
    const int offset = (sink ? token : sealed ? token - kSink : token % tail_capacity) * kHeadDim + d;
    keys[i * kHeadDim + d] = (sink ? k_sink : sealed ? k_mirror : k_tail)[offset];
    values[i * kHeadDim + d] = (sink ? v_sink : sealed ? v_mirror : v_tail)[offset];
  }
}

__global__ void partition_kernel(const int32_t* pos, int start, int stride,
                                 int32_t* packed, int32_t* dense) {
  const int row = blockIdx.x;
  const int boundary = max(kSink, (start + row - kSealCold) / kBlock * kBlock);
  for (int i = threadIdx.x; i < stride; i += blockDim.x) {
    const int off = row * stride + i;
    const int token = pos[off];
    const bool old = token >= kSink && token < boundary;
    packed[off] = old ? token : -1;
    dense[off] = old ? -1 : token;
  }
}

template <bool Mirrored, int HeadsPerBlock = kWarps>
__global__ void partial_attention(const __half* q, const int32_t* positions,
                                   const __half* k, const __half* v, int stride,
                                   int splits, float* partial, int start,
                                   const __half* k_sink, const __half* v_sink,
                                   const __half* k_tail, const __half* v_tail,
                                   int tail_capacity) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int head = blockIdx.z * HeadsPerBlock + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  float normalizer = 0.0f;
  float max_logit = -CUDART_INF_F;
  float accum[kHeadDim / kWarp] = {};
  float qr[kHeadDim / kWarp];
  const __half* qrow = q + (row * kQueryHeads + head) * kHeadDim;
#pragma unroll
  for (int d = 0; d < kHeadDim / kWarp; ++d) qr[d] = __half2float(qrow[d * kWarp + lane]);

  const int boundary = max(kSink, (start + row - kSealCold) / kBlock * kBlock);
  int end = min(stride, (split + 1) * kTokensPerSplit);
  for (int j = split * kTokensPerSplit; j < end; ++j) {
    const int token = positions[row * stride + j];
    if (token < 0) continue;
    const __half* krow;
    const __half* vrow;
    if constexpr (Mirrored) {
      const bool sink = token < kSink;
      const bool sealed = !sink && token < boundary;
      const int index = sink ? token : sealed ? token - kSink : token % tail_capacity;
      krow = (sink ? k_sink : sealed ? k : k_tail) + index * kHeadDim;
      vrow = (sink ? v_sink : sealed ? v : v_tail) + index * kHeadDim;
    } else {
      const auto offset = (row * stride + j) * kHeadDim;
      krow = k + offset;
      vrow = v + offset;
    }
    float score = 0.0f;
#pragma unroll
    for (int d = 0; d < kHeadDim / kWarp; ++d) {
      score = fmaf(qr[d], __half2float(krow[lane + d * kWarp]), score);
    }
    score = sum_warp(score) * 0.0625f;
    float new_max = fmaxf(max_logit, score);
    float alpha = expf(max_logit - new_max);
    float w = expf(score - new_max);
    normalizer = alpha * normalizer + w;
    max_logit = new_max;
#pragma unroll
    for (int d = 0; d < kHeadDim / kWarp; ++d) {
      accum[d] = fmaf(w, __half2float(vrow[lane + d * kWarp]), alpha * accum[d]);
    }
  }
  float* dst = partial + ((row * kQueryHeads + head) * splits + split) * kStride;
#pragma unroll
  for (int d = 0; d < kHeadDim / kWarp; ++d) dst[d * kWarp + lane] = accum[d];
  if (lane == 0) {
    dst[kHeadDim] = max_logit;
    dst[kHeadDim + 1] = normalizer;
  }
}

// One CTA per original (query,head,128-token split). The previous
// implementation computed all 128 scores, warp reductions and exponentials
// serially inside one warp. Only the final online-softmax updates need to run
// in order. Keep both the 32-lane dot tree and the original split boundaries.
template <bool Gathered = false>
__global__ void scan_mirrored(const __half* q, const int32_t* positions, int stride,
                              int start, const __half* k_sink, const __half* v_sink,
                              const __half* k_tail, const __half* v_tail, int tail_capacity,
                              const __half* k_mirror, const __half* v_mirror, float* partial) {
  static_assert(kHeadDim == 256 && kTokensPerSplit == 128);
  const int row_index = blockIdx.z;
  const int head = row_index * kQueryHeads + blockIdx.y, split = blockIdx.x;
  const int col = threadIdx.x, warp = col / 32, lane = col % 32;
  const int base = split * kTokensPerSplit;
  const int count = min(kTokensPerSplit, stride - base);
  const int boundary = max(kSink, (start + row_index - kSealCold) / kBlock * kBlock);
  __shared__ const __half* key[kTokensPerSplit];
  __shared__ const __half* value[kTokensPerSplit];
  __shared__ float score[kTokensPerSplit], prefix[kTokensPerSplit];
  __shared__ float alpha[kTokensPerSplit], weight[kTokensPerSplit];
  if (col < kTokensPerSplit) {
    const int pos = col < count ? positions[row_index * stride + base + col] : -1;
    if (pos < 0) {
      key[col] = value[col] = nullptr;
    } else if constexpr (Gathered) {
      // QSA already selected the absolute position; the unpacked scratch is
      // indexed by its *ordinal*, not by that absolute position.
      const int offset = (row_index * stride + base + col) * kHeadDim;
      key[col] = k_mirror + offset;
      value[col] = v_mirror + offset;
    } else {
      const bool sink = pos < kSink, sealed = !sink && pos < boundary;
      const int offset = (sink ? pos : sealed ? pos - kSink : pos % tail_capacity) * kHeadDim;
      key[col] = (sink ? k_sink : sealed ? k_mirror : k_tail) + offset;
      value[col] = (sink ? v_sink : sealed ? v_mirror : v_tail) + offset;
    }
  }
  float query[8];
  #pragma unroll
  for (int d = 0; d < 8; ++d) query[d] = __half2float(q[head * kHeadDim + lane + 32 * d]);
  __syncthreads();
  #pragma unroll 4
  for (int j = warp; j < kTokensPerSplit; j += 8) {
    const __half* row = key[j];
    float dot = -CUDART_INF_F;
    if (row) {
      dot = 0.f;
      #pragma unroll
      for (int d = 0; d < 8; ++d) dot = fmaf(query[d], __half2float(row[lane + 32 * d]), dot);
      dot = sum_warp(dot) * 0.0625f;
    }
    if (lane == 0) score[j] = dot;
  }
  __syncthreads();
  // The four local scans run independently. Prefix maxima do not reassociate
  // any floating-point additions. -inf represents every skipped/padded token.
  if (col < kTokensPerSplit) {
    float mx = score[col];
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float prev = __shfl_up_sync(0xffffffff, mx, d);
      if (lane >= d) mx = fmaxf(mx, prev);
    }
    prefix[col] = mx;
  }
  __syncthreads();
  if (col < kTokensPerSplit) {
    float carry = -CUDART_INF_F;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (g < warp) carry = fmaxf(carry, prefix[g * 32 + 31]);
    }
    const float prev = lane == 0 ? carry : fmaxf(carry, prefix[col - 1]);
    const float mx = fmaxf(carry, prefix[col]);
    if (value[col]) {
      alpha[col] = expf(prev - mx);
      weight[col] = expf(score[col] - mx);
    }
    if (col == kTokensPerSplit - 1) {
      partial[(head * gridDim.x + split) * kStride + kHeadDim] = mx;
    }
  }
  __syncthreads();
  float result = 0.f, norm = 0.f;
  #pragma unroll 8
  for (int j = 0; j < count; ++j) {
    const __half* row = value[j];
    if (!row) continue;
    const float w = weight[j], a = alpha[j];
    result = fmaf(w, __half2float(row[col]), a * result);
    norm = a * norm + w;
  }
  float* dst = partial + (head * gridDim.x + split) * kStride;
  dst[col] = result;
  if (col == 0) dst[kHeadDim + 1] = norm;
}

__global__ void merge_attention(const float* partial, int splits, __half* out) {
  int item = blockIdx.x;
  int d = threadIdx.x;
  const float* data = partial + item * splits * kStride;
  float max_logit = -CUDART_INF_F;
  for (int p = 0; p < splits; ++p) max_logit = fmaxf(max_logit, data[p * kStride + kHeadDim]);
  float sum = 0.0f, result = 0.0f;
  for (int p = 0; p < splits; ++p) {
    float norm = data[p * kStride + kHeadDim + 1];
    if (norm == 0.0f) continue;
    float w = expf(data[p * kStride + kHeadDim] - max_logit);
    sum += w * norm;
    result = fmaf(w, data[p * kStride + d], result);
  }
  out[item * kHeadDim + d] = __float2half_rn(sum == 0.0f ? 0.0f : result / sum);
}
#include "scan_gather_fast.cuh"
#include "attention_bulk_fast.cuh"
}  // namespace

void prepare_qkv(const __half* q, const __half* k, const __half* v, __half* q_rot,
                 __half* k_sink, __half* v_sink, __half* k_tail, __half* v_tail,
                 int start, int rows, int tail_capacity, int rotary_dim, float theta,
                 cudaStream_t stream, const float* rope, int first_patch) {
  auto kernel = first_patch < 0 ? (rope ? qkv_kernel<true, false> : qkv_kernel<false, false>)
                                : (rope ? qkv_kernel<true, true> : qkv_kernel<false, true>);
  kernel<<<dim3(rows, kQueryHeads + 1), kHeadDim, 0, stream>>>(
      q, k, v, q_rot, k_sink, v_sink, k_tail, v_tail, start, tail_capacity, rotary_dim, theta,
      reinterpret_cast<const float2*>(rope), first_patch);
}

void prepare_index(const __half* q, const __half* k, const __half* k_weight, __half* q_rot,
                   __half* raw, __half* pool, int start, int rows, int raw_capacity,
                   int rotary_dim, float theta, float eps, cudaStream_t stream, const float* rope,
                   int first_patch) {
  const auto* sc = reinterpret_cast<const float2*>(rope);
  auto write = first_patch < 0 ? (rope ? index_write_kernel<true, false> : index_write_kernel<false, false>)
                               : (rope ? index_write_kernel<true, true> : index_write_kernel<false, true>);
  write<<<dim3(rows, kIndexHeads + 1), kIndexDim, 0, stream>>>(
      q, k, q_rot, raw, start, raw_capacity, rotary_dim, theta, sc, first_patch);
  int first = start / kIndexGroup;
  int count = (start + rows) / kIndexGroup - first;
  if (count != 0) {
    auto merge = first_patch < 0 ? (rope ? index_pool_kernel<true, false> : index_pool_kernel<false, false>)
                                 : (rope ? index_pool_kernel<true, true> : index_pool_kernel<false, true>);
    merge<<<count, kIndexDim, 0, stream>>>(
        raw, k_weight, pool, first, raw_capacity, rotary_dim, theta, eps, sc, first_patch);
  }
}

cudaError_t make_rope_table(float* table, int context, int rotary_dim, float theta,
                            cudaStream_t stream) {
  if (!table || context <= 0 || context > 524288 || rotary_dim <= 0 ||
      rotary_dim > kIndexDim || rotary_dim % 2 != 0 || !(theta > 1.0f)) {
    return cudaErrorInvalidValue;
  }
  const int count = context * (rotary_dim / 2);
  rope_table_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<float2*>(table), context, rotary_dim, theta);
  return cudaGetLastError();
}

void make_positions(int32_t* positions, const int32_t* groups, int start, int rows,
                    int top_k, int stride, cudaStream_t stream) {
  positions_kernel<<<rows, 256, 0, stream>>>(positions, groups, start, top_k, stride);
}

void gather_tail(const int32_t* positions, int entries, int sealed_until,
                 const __half* k_sink, const __half* v_sink, const __half* k_tail,
                 const __half* v_tail, int tail_capacity, __half* keys,
                 __half* values, cudaStream_t stream) {
  tail_kernel<<<entries < 1024 ? entries : 1024, kHeadDim, 0, stream>>>(
      positions, entries, sealed_until, k_sink, v_sink, k_tail, v_tail, tail_capacity,
      keys, values);
}

void partition_sealed(const int32_t* positions, int start, int rows, int stride,
                      int32_t* packed, int32_t* dense, cudaStream_t stream) {
  partition_kernel<<<rows, 256, 0, stream>>>(positions, start, stride, packed, dense);
}

void gather_mirrored(const int32_t* positions, int start, int rows, int stride,
                     const __half* k_sink, const __half* v_sink, const __half* k_tail,
                     const __half* v_tail, int tail_capacity, const __half* k_mirror,
                     const __half* v_mirror, __half* keys, __half* values, cudaStream_t stream) {
  const int entries = rows * stride;
  mirror_kernel<<<entries < 1024 ? entries : 1024, kHeadDim, 0, stream>>>(
      positions, start, entries, stride, k_sink, v_sink, k_tail, v_tail, tail_capacity,
      k_mirror, v_mirror, keys, values);
}

std::size_t attention_workspace(int rows, int stride) {
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  return static_cast<std::size_t>(rows) * splits * kQueryHeads * kStride;
}

void attention(const __half* queries, const int32_t* positions, const __half* keys,
               const __half* values, int rows, int stride, float* workspace, __half* output,
               cudaStream_t stream) {
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  static const bool scan = [] {
    const char* mode = std::getenv("MLC_VOLTA_GATHER_SCAN");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  if (scan && rows == 1) {
    static const bool fast = [] {
      const char* mode = std::getenv("MLC_VOLTA_SCAN_FAST");
      return mode && std::strcmp(mode, "1") == 0;
    }();
    if (fast) {
      launch_scan_gather_fast(queries, positions, keys, values, stride, workspace, output, stream);
      return;
    }
    scan_mirrored<true><<<dim3(splits, kQueryHeads), kHeadDim, 0, stream>>>(
        queries, positions, stride, 0, nullptr, nullptr, nullptr, nullptr, 0, keys, values, workspace);
  } else {
    partial_attention<false><<<dim3(rows, splits), kWarp * kWarps, 0, stream>>>(
        queries, positions, keys, values, stride, splits, workspace, 0, nullptr, nullptr,
        nullptr, nullptr, 0);
  }
  merge_attention<<<rows * kQueryHeads, kHeadDim, 0, stream>>>(workspace, splits, output);
}

void attention_mirrored(const __half* queries, const int32_t* positions, int start,
                        const __half* k_sink, const __half* v_sink, const __half* k_tail,
                        const __half* v_tail, int tail_capacity, const __half* k_mirror,
                        const __half* v_mirror, int rows, int stride, float* workspace,
                        __half* output, cudaStream_t stream) {
  static const bool bulk = [] {
    const char* mode = std::getenv("MLC_VOLTA_BULK_FAST");
    return mode && std::strcmp(mode, "h8w4") == 0;
  }();
  if (bulk && rows >= 16 && rows <= 65535) {
    static const bool pair = [] {
      const char* mode = std::getenv("MLC_VOLTA_BULK_PAIR");
      return mode && std::strcmp(mode, "1") == 0;
    }();
    // Every V row spans 256 halves, and partial rows span 258 floats,
    // so base alignment is sufficient even for wrapped tails and odd splits.
    if (pair && (reinterpret_cast<std::uintptr_t>(workspace) & 7) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(v_sink) | reinterpret_cast<std::uintptr_t>(v_tail) |
          reinterpret_cast<std::uintptr_t>(v_mirror)) & 3) == 0) {
      launch_attention_bulk_fast<8, 4, 4, true>(queries, positions, start, k_sink, v_sink, k_tail,
                                                v_tail, tail_capacity, k_mirror, v_mirror, rows,
                                                stride, workspace, output, stream);
      return;
    }
    launch_attention_bulk_fast<8, 4, 4>(queries, positions, start, k_sink, v_sink, k_tail, v_tail,
                                         tail_capacity, k_mirror, v_mirror, rows, stride,
                                         workspace, output, stream);
    return;
  }
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  static const int decode_heads = [] {
    const char* value = std::getenv("MLC_VOLTA_DECODE_HEAD_TILE");
    if (value && std::strcmp(value, "1") == 0) return 1;
    if (value && std::strcmp(value, "2") == 0) return 2;
    if (value && std::strcmp(value, "4") == 0) return 4;
    return kWarps;
  }();
  // Change only which CTA owns a head. Keep every per-head warp reduction,
  // token split, and subsequent softmax merge in the original order.
  auto launch = [&](auto heads) {
    constexpr int h = decltype(heads)::value;
    partial_attention<true, h><<<dim3(rows, splits, kQueryHeads / h), kWarp * h, 0, stream>>>(
        queries, positions, k_mirror, v_mirror, stride, splits, workspace, start, k_sink, v_sink,
        k_tail, v_tail, tail_capacity);
  };
  static const bool scan = [] {
    const char* value = std::getenv("MLC_VOLTA_DECODE_SCAN");
    return value && std::strcmp(value, "1") == 0;
  }();
  if (rows == 1 && scan) {
    scan_mirrored<<<dim3(splits, kQueryHeads), kHeadDim, 0, stream>>>(
        queries, positions, stride, start, k_sink, v_sink, k_tail, v_tail, tail_capacity,
        k_mirror, v_mirror, workspace);
  } else if (rows == 1 && decode_heads == 1) launch(std::integral_constant<int, 1>{});
  else if (rows == 1 && decode_heads == 2) launch(std::integral_constant<int, 2>{});
  else if (rows == 1 && decode_heads == 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, kWarps>{});
  merge_attention<<<rows * kQueryHeads, kHeadDim, 0, stream>>>(workspace, splits, output);
}

namespace {
constexpr int kSelectThreads = 256;
#include "qsa_split_top.cuh"

std::size_t align256(std::size_t bytes) { return (bytes + 255) & ~std::size_t{255}; }

// A Volta WMMA tile maps 16 per-head queries to four token rows and 16 pooled keys.
// All four head dots are rectified independently before summing their scores.
__global__ void select_score_kernel(const __half* q_index, const __half* pool, int start,
                                    int rows, int groups, float* keys, int32_t* vals) {
  namespace w = nvcuda::wmma;
  constexpr int kM = 16, kN = 16, kK = 16, kRowsPerTile = kM / kIndexHeads;
  constexpr int kTileWarps = 4;
  __shared__ __align__(32) __half a_boundary[kTileWarps][kM * kK];
  __shared__ __align__(32) __half b_boundary[kTileWarps][kN * kK];
  __shared__ __align__(32) float dots[kTileWarps][kM * kN];
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int first_row = blockIdx.x * kRowsPerTile;
  const int first_group = (blockIdx.y * kTileWarps + warp) * kN;
  if (first_group >= groups) return;
  const bool full_rows = first_row + kRowsPerTile <= rows;
  const bool full_groups = first_group + kN <= groups;
  w::fragment<w::matrix_a, kM, kN, kK, __half, w::row_major> a;
  w::fragment<w::matrix_b, kM, kN, kK, __half, w::col_major> b;
  w::fragment<w::accumulator, kM, kN, kK, float> c;
  w::fill_fragment(c, 0.0f);
  for (int d = 0; d < kIndexDim; d += kK) {
    if (full_rows && (reinterpret_cast<std::uintptr_t>(q_index) & 31u) == 0) {
      w::load_matrix_sync(a, q_index + first_row * kIndexHeads * kIndexDim + d, kIndexDim);
    } else {
      for (int j = lane; j < kM * kK; j += kWarp) {
        const int qh = first_row * kIndexHeads + j / kK;
        a_boundary[warp][j] = qh < rows * kIndexHeads
            ? q_index[qh * kIndexDim + d + j % kK] : __float2half_rn(0.0f);
      }
      __syncwarp();
      w::load_matrix_sync(a, a_boundary[warp], kK);
    }
    if (full_groups && (reinterpret_cast<std::uintptr_t>(pool) & 31u) == 0) {
      w::load_matrix_sync(b, pool + first_group * kIndexDim + d, kIndexDim);
    } else {
      for (int j = lane; j < kN * kK; j += kWarp) {
        const int g = first_group + j / kK;
        b_boundary[warp][j] = g < groups ? pool[g * kIndexDim + d + j % kK]
                                            : __float2half_rn(0.0f);
      }
      __syncwarp();
      w::load_matrix_sync(b, b_boundary[warp], kK);
    }
    w::mma_sync(c, a, b, c);
    __syncwarp();
  }
  w::store_matrix_sync(dots[warp], c, kN, w::mem_row_major);
  __syncwarp();
  for (int j = lane; j < kRowsPerTile * kN; j += kWarp) {
    const int row = first_row + j / kN;
    const int group = first_group + j % kN;
    if (row >= rows || group >= groups) continue;
    const auto off = static_cast<std::size_t>(row) * groups + group;
    vals[off] = group;
    if (group >= (start + row + 1) / kIndexGroup) {
      keys[off] = -CUDART_INF_F;
      continue;
    }
    float score = 0.0f;
    for (int h = 0; h < kIndexHeads; ++h) {
      score += fmaxf(0.0f, dots[warp][((j / kN) * kIndexHeads + h) * kN + j % kN]);
    }
    keys[off] = score * rsqrtf(static_cast<float>(kIndexDim));
  }
}

// Single-row QSA: one warp per 16 groups, so even a 2K-group row spans
// the V100. Stage the four query heads once, not once per K step. As in
// select_score_kernel, the other twelve WMMA rows are zero padding.
__global__ void select_score_decode(const __half* q_index, const __half* pool,
                                    int groups, float* keys, int32_t* vals) {
  namespace w = nvcuda::wmma;
  static_assert(kIndexHeads == 4 && kIndexDim == 128);
  constexpr int kPitch = kIndexDim + 16;  // Avoid same-bank rows in shared memory.
  __shared__ __align__(32) __half query[16 * kPitch];
  __shared__ __align__(32) float dots[16 * 16];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * 16;
  // Overlap the last full tile instead of padding or reading past pool.
  // Each column is independent; suppress overlapping stores below.
  const int first = min(base, groups - 16);
  const int row = lane / 16, col = (lane % 16) * 8;
  #pragma unroll
  for (int h = 0; h < 16; h += 2) {
    uint4 pack = make_uint4(0, 0, 0, 0);
    if (h < kIndexHeads) {
      pack = *reinterpret_cast<const uint4*>(q_index + (h + row) * kIndexDim + col);
    }
    *reinterpret_cast<uint4*>(query + (h + row) * kPitch + col) = pack;
  }
  __syncwarp();
  w::fragment<w::matrix_a, 16, 16, 16, __half, w::row_major> a;
  w::fragment<w::matrix_b, 16, 16, 16, __half, w::col_major> b;
  w::fragment<w::accumulator, 16, 16, 16, float> c;
  w::fill_fragment(c, 0.0f);
  #pragma unroll
  for (int d = 0; d < kIndexDim; d += 16) {
    w::load_matrix_sync(a, query + d, kPitch);
    w::load_matrix_sync(b, pool + first * kIndexDim + d, kIndexDim);
    w::mma_sync(c, a, b, c);
  }
  w::store_matrix_sync(dots, c, 16, w::mem_row_major);
  __syncwarp();
  const int group = first + lane;
  if (lane < 16 && group >= base) {
    float score = 0.0f;
    #pragma unroll
    for (int h = 0; h < kIndexHeads; ++h) score += fmaxf(0.0f, dots[h * 16 + lane]);
    keys[group] = score * rsqrtf(static_cast<float>(kIndexDim));
    vals[group] = group;
  }
}

__global__ void select_offsets_kernel(int rows, int groups, int32_t* begin, int32_t* end) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) {
    begin[r] = r * groups;
    end[r] = (r + 1) * groups;
  }
}

template <int Items, bool Compact>
__global__ void sort_short_positions(const float* scores, int start, int groups,
                                      int top_groups, int stride, int32_t* positions) {
  using Sort = cub::BlockRadixSort<uint64_t, kSelectThreads, Items>;
  __shared__ typename Sort::TempStorage storage;
  uint64_t keys[Items];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int last = start + row;
  const int visible = (last + 1) / kIndexGroup;
  int32_t* out = positions + static_cast<std::size_t>(row) * stride;
  if (visible <= top_groups) {
    for (int i = tid; i < stride; i += kSelectThreads) out[i] = i <= last ? i : -1;
    return;
  }
  // Scores for visible entries are nonnegative. In descending order we want
  // larger scores, then lower group IDs, as in CUB's stable segmented sort.
  #pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int g = tid * Items + i;
    keys[i] = 0;
    if (g < visible) {
      const float score = scores[static_cast<std::size_t>(row) * groups + g];
      const auto bits = __float_as_uint(score == 0.0f ? 0.0f : score);
      if constexpr (Compact) keys[i] = (uint64_t{bits} << 12) | (4095u - g);
      else keys[i] = (uint64_t{bits} << 32) | (0xffffffffu - g);
    }
  }
  if constexpr (Compact) Sort(storage).SortDescendingBlockedToStriped(keys, 0, 44);
  else Sort(storage).SortDescendingBlockedToStriped(keys);
  #pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int slot = i * kSelectThreads + tid;
    if (slot < top_groups) {
      const auto g = Compact ? 4095u - static_cast<uint32_t>(keys[i] & 4095u)
                             : 0xffffffffu - static_cast<uint32_t>(keys[i]);
      #pragma unroll
      for (int t = 0; t < kIndexGroup; ++t) out[slot * kIndexGroup + t] = g * kIndexGroup + t;
    }
  }
  const int tail = top_groups * kIndexGroup + tid;
  if (tail < stride) {
    const int token = visible * kIndexGroup + tid;
    out[tail] = token <= last ? token : -1;
  }
}

bool EnableShortSort() {
  static const bool enabled = [] {
    const char* setting = std::getenv("MLC_QSA_SHORT_SORT");
    return setting && std::strcmp(setting, "1") == 0;
  }();
  return enabled;
}

// The first min(visible, top) sorted entries are the visible groups by descending score.
// Attention does not depend on order, so they are written in that order.
__global__ void select_positions_kernel(const int32_t* sorted, int start, int groups,
                                        int top_groups, int stride, int32_t* positions) {
  const int row = blockIdx.x;
  const int p = start + row;
  const int complete = (p + 1) / kIndexGroup;
  const int chosen = min(complete, top_groups);
  const int32_t* order = sorted + static_cast<std::size_t>(row) * groups;
  int32_t* out = positions + static_cast<std::size_t>(row) * stride;
  for (int j = threadIdx.x; j < stride; j += blockDim.x) {
    int token = -1;
    if (complete <= top_groups) {
      if (j <= p) token = j;
    } else if (j < top_groups * kIndexGroup) {
      const int slot = j / kIndexGroup;
      if (slot < chosen) token = order[slot] * kIndexGroup + j % kIndexGroup;
    } else {
      const int tail = complete * kIndexGroup + (j - top_groups * kIndexGroup);
      if (tail <= p) token = tail;
    }
    out[j] = token;
  }
}
}  // namespace

std::size_t select_scratch_bytes(int rows, int groups) {
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups);
  std::size_t temp = 0;
  (void)cub::DeviceSegmentedRadixSort::SortPairsDescending(
      nullptr, temp, static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
      static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr), static_cast<int>(n),
      rows, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr));
  return 4 * align256(n * 4) + 2 * align256(static_cast<std::size_t>(rows) * 4) +
         align256(temp);
}

cudaError_t select_positions(const __half* q_index, const __half* pool, int start, int rows,
                             int groups, int top_groups, int stride, void* scratch,
                             std::size_t scratch_bytes, int32_t* positions, cudaStream_t stream) {
  if (rows <= 0 || groups <= 0 || top_groups <= 0 || start < 0 ||
      stride != top_groups * kIndexGroup + kIndexGroup - 1 ||
      (start + rows) / kIndexGroup > groups) {
    return cudaErrorInvalidValue;
  }
  if (scratch == nullptr || scratch_bytes < select_scratch_bytes(rows, groups)) {
    return cudaErrorInvalidValue;
  }
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups);
  const std::size_t item_b = align256(n * 4);
  const std::size_t row_b = align256(static_cast<std::size_t>(rows) * 4);
  auto* base = static_cast<char*>(scratch);
  float* keys_in = reinterpret_cast<float*>(base);
  float* keys_out = reinterpret_cast<float*>(base + item_b);
  int32_t* vals_in = reinterpret_cast<int32_t*>(base + 2 * item_b);
  int32_t* vals_out = reinterpret_cast<int32_t*>(base + 3 * item_b);
  int32_t* begin = reinterpret_cast<int32_t*>(base + 4 * item_b);
  int32_t* end = reinterpret_cast<int32_t*>(base + 4 * item_b + row_b);
  char* temp = base + 4 * item_b + 2 * row_b;
  std::size_t temp_bytes = scratch_bytes - static_cast<std::size_t>(temp - base);

  static const bool boost_attn = [] {
    const char* setting = std::getenv("MV_BOOST_ATTN");
    return setting && std::strcmp(setting, "1") == 0;
  }();
  if (boost_attn && rows == 1 && groups >= 16 && groups == (start + 1) / kIndexGroup &&
      (reinterpret_cast<std::uintptr_t>(q_index) & 15u) == 0 &&
      (reinterpret_cast<std::uintptr_t>(pool) & 31u) == 0) {
    select_score_decode<<<(groups + 15) / 16, kWarp, 0, stream>>>(
        q_index, pool, groups, keys_in, vals_in);
  } else {
    const dim3 score_grid((rows + 3) / 4, (groups + 63) / 64);
    select_score_kernel<<<score_grid, 128, 0, stream>>>(q_index, pool, start, rows, groups,
                                                      keys_in, vals_in);
  }
  static const bool split_top = [] {
    const char* setting = std::getenv("MLC_QSA_SPLIT_TOP");
    return setting && std::strcmp(setting, "1") == 0;
  }();
  // The WMMA score kernel has finished writing vals_in before the next
  // launch. Reuse all scratch after keys_in; fallback needs vals_in intact
  // if sizing fails. Dense crossover rows retain their original order.
  if (split_top && top_groups == kQsaWinners && groups <= 65535 && rows <= 65535 &&
      (start + 1) / kIndexGroup > top_groups && (rows == 1 || groups > 2048)) {
    auto* lists = reinterpret_cast<QsaKey*>(keys_out);
    const auto bytes = scratch_bytes - item_b;
    const bool launched = rows == 1
        ? qsa_split_top<256, 5>(keys_in, start, rows, groups, stride, lists, bytes, positions, stream)
        : qsa_split_top<256, 9>(keys_in, start, rows, groups, stride, lists, bytes, positions, stream);
    if (launched) return cudaGetLastError();
  }
  if (groups <= 4096 && EnableShortSort()) {
    static const bool compact = [] {
      const char* value = std::getenv("MLC_QSA_COMPACT_SORT");
      return value && std::strcmp(value, "1") == 0;
    }();
    if (compact && groups <= 2304) {
      sort_short_positions<9, true><<<rows, kSelectThreads, 0, stream>>>(
          keys_in, start, groups, top_groups, stride, positions);
    } else if (compact) {
      sort_short_positions<16, true><<<rows, kSelectThreads, 0, stream>>>(
          keys_in, start, groups, top_groups, stride, positions);
    } else if (groups <= 2048) {
      sort_short_positions<8, false><<<rows, kSelectThreads, 0, stream>>>(
          keys_in, start, groups, top_groups, stride, positions);
    } else {
      sort_short_positions<16, false><<<rows, kSelectThreads, 0, stream>>>(
          keys_in, start, groups, top_groups, stride, positions);
    }
    return cudaGetLastError();
  }
  select_offsets_kernel<<<(rows + 127) / 128, 128, 0, stream>>>(rows, groups, begin, end);
  cudaError_t err = cub::DeviceSegmentedRadixSort::SortPairsDescending(
      temp, temp_bytes, keys_in, keys_out, vals_in, vals_out, static_cast<int>(n), rows, begin,
      end, 0, 32, stream);
  if (err != cudaSuccess) return err;
  select_positions_kernel<<<rows, kSelectThreads, 0, stream>>>(vals_out, start, groups,
                                                                top_groups, stride, positions);
  return cudaGetLastError();
}

}  // namespace mlc::llm::volta_kv
