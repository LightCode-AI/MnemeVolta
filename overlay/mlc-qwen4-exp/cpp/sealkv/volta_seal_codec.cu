#include "bounded.h"
// SPDX-License-Identifier: Apache-2.0

#include "volta_seal_codec.h"
#include "decode8.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kTokens = VSC_BLOCK_TOKENS;
constexpr int kDim = VSC_HEAD_DIM;
constexpr int kWidth = VSC_HALF_DIM;
constexpr int kWarps = 4;
constexpr int kLanes = 32;
constexpr int kMeanScaleIndex = kDim / 2 / sizeof(__half);
constexpr unsigned kWarpMask = 0xffffffffu;
constexpr float kInvSqrtHalf = 0.08838834764831845f;
static_assert(VSC_MEAN_HALF_WORDS == kMeanScaleIndex + 2 &&
              VSC_MEAN_BYTES_PER_BLOCK == VSC_MEAN_HALF_WORDS * sizeof(__half),
              "Packed mean record layout mismatch");

// Each lane holds eight channels, with channels contiguous across lanes. The
// first five butterfly stages are warp exchanges, the last two mix each half.
template <int Channels>
__device__ void Hadamard(float (&x)[Channels], int lane) {
  static_assert(Channels == kDim / kLanes || Channels == kWidth / kLanes);
#pragma unroll
  for (int step = 1; step < kLanes; step <<= 1) {
#pragma unroll
    for (int j = 0; j < Channels; ++j) {
      float other = __shfl_xor_sync(kWarpMask, x[j], step);
      x[j] = (lane & step) == 0 ? x[j] + other : other - x[j];
    }
  }
#pragma unroll
  for (int step = 1; step < kWidth / kLanes; step <<= 1) {
#pragma unroll
    for (int j = 0; j < Channels; ++j) {
      if ((j & step) == 0) {
        float a = x[j];
        float b = x[j + step];
        x[j] = a + b;
        x[j + step] = a - b;
      }
    }
  }
}

__device__ float WarpSum(float x) {
#pragma unroll
  for (int step = kLanes / 2; step > 0; step >>= 1) {
    x += __shfl_xor_sync(kWarpMask, x, step);
  }
  // Parallel summation order can differ between lanes. Use lane 0's scale.
  return __shfl_sync(kWarpMask, x, 0);
}

template <int Bits>
struct Trellis {
  static constexpr int kBranches = 1 << Bits;
  static constexpr int kStates = 1 << (VSC_TRELLIS_L - Bits);
  static constexpr int kGroups = kStates / kLanes;
  static constexpr int kRowBytes = kWidth * Bits / 8;
  using History = uint32_t[kWidth][kGroups][Bits];

  // With overlap state s, state numbering is lane*kGroups + group. A branch
  // to state s whose low symbol is a has window w = (s << Bits) | a, so its
  // predecessor is w & (kStates - 1). Interleaving states across lanes this
  // way makes the predecessor's group a compile-time function of (group,a).
  template <bool Trace>
  __device__ static int Pass(const float* residual, float inv_scale, int start,
                             const float (&lut)[kGroups][kBranches], History& history,
                             int lane) {
    float cost[kGroups];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      cost[g] = !Trace || lane * kGroups + g == start ? 0.f : CUDART_INF_F;
    }

    for (int t = 0; t < kWidth; ++t) {
      float target = residual[t] * inv_scale;
      float next[kGroups];
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        float best = CUDART_INF_F;
        int arg = 0;
#pragma unroll
        for (int a = 0; a < kBranches; ++a) {
          int from = ((lane * kGroups + g) * kBranches + a) & (kStates - 1);
          int from_group = (g * kBranches + a) % kGroups;
          float base = __shfl_sync(kWarpMask, cost[from_group], from / kGroups);
          float delta = target - lut[g][a];
          float value = fmaf(delta, delta, base);
          if (value < best) {
            best = value;
            arg = a;
          }
        }
        next[g] = best;
        if (Trace) {
#pragma unroll
          for (int b = 0; b < Bits; ++b) {
            uint32_t plane = __ballot_sync(kWarpMask, (arg & (1 << b)) != 0);
            if (lane == 0) history[t][g][b] = plane;
          }
        }
      }
#pragma unroll
      for (int g = 0; g < kGroups; ++g) cost[g] = next[g];
    }

    if (Trace) return start;

    float best = cost[0];
    int arg = lane * kGroups;
#pragma unroll
    for (int g = 1; g < kGroups; ++g) {
      if (cost[g] < best) {
        best = cost[g];
        arg = lane * kGroups + g;
      }
    }
#pragma unroll
    for (int step = kLanes / 2; step > 0; step >>= 1) {
      float c = __shfl_down_sync(kWarpMask, best, step);
      int a = __shfl_down_sync(kWarpMask, arg, step);
      if (lane + step < kLanes && (c < best || (c == best && a < arg))) {
        best = c;
        arg = a;
      }
    }
    return __shfl_sync(kWarpMask, arg, 0);
  }

  __device__ static float PrepareScale(const float* residual, __half* scale_out,
                                       uint8_t* code_out, int lane) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      sum += residual[j * kLanes + lane];
    }
    float mean = WarpSum(sum) / kWidth;
    float squares = 0.f;
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      float delta = residual[j * kLanes + lane] - mean;
      squares = fmaf(delta, delta, squares);
    }
    float stddev = sqrtf(WarpSum(squares) / kWidth);
    float row_scale = .5f * (stddev > 0.f ? stddev : fabsf(mean));
    __half packed_scale = __float2half_rn(fminf(row_scale, 65504.f));
    if (lane == 0) *scale_out = packed_scale;
    float scale = __half2float(packed_scale);
    if (scale == 0.f) {
      for (int i = lane; i < kRowBytes; i += kLanes) code_out[i] = 0;
    }
    return scale;
  }

  __device__ static void Encode(const float* residual, const __half* codebook, History& history,
                                __half* scale_out, uint8_t* code_out, int lane) {
    float scale = PrepareScale(residual, scale_out, code_out, lane);
    if (scale == 0.f) return;

    float lut[kGroups][kBranches];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
      for (int a = 0; a < kBranches; ++a) {
        lut[g][a] = __half2float(codebook[(lane * kGroups + g) * kBranches + a]);
      }
    }
    float inv_scale = 1.f / scale;
    // First choose a boundary from the cheapest open path. Then solve the
    // fixed-boundary problem with both ends fixed to it. A closed path is
    // required by the wire format; the boundary choice is an approximation,
    // not a search over every possible circular path.
    int boundary = Pass<false>(residual, inv_scale, 0, lut, history, lane);
    Pass<true>(residual, inv_scale, boundary, lut, history, lane);
    __syncwarp(kWarpMask);
    if (lane == 0) {
      int state = boundary;
      unsigned byte = 0;
      for (int t = kWidth - 1; t >= 0; --t) {
        unsigned symbol = 0;
#pragma unroll
        for (int b = 0; b < Bits; ++b) {
          uint32_t plane = history[t][state % kGroups][b];
          symbol |= ((plane >> (state / kGroups)) & 1u) << b;
        }
        state = ((state << Bits) | symbol) & (kStates - 1);
        int shift = (t * Bits) & 7;
        byte |= symbol << shift;
        if (shift == 0) {
          code_out[(t * Bits) >> 3] = static_cast<uint8_t>(byte);
          byte = 0;
        }
      }
    }
    __syncwarp(kWarpMask);  // All lanes wait for traceback before reusing history.
  }
};

// Compute the FP32 means with a fixed pairwise tree over the 16 tokens.
template <int Pitch>
__device__ float ChannelMean(const float* rotated, int dim) {
  float pairs[kTokens / 2];
#pragma unroll
  for (int i = 0; i < kTokens / 2; ++i) {
    pairs[i] = rotated[2 * i * Pitch + dim] + rotated[(2 * i + 1) * Pitch + dim];
  }
#pragma unroll
  for (int stride = 1; stride < kTokens / 2; stride *= 2) {
#pragma unroll
    for (int i = 0; i < kTokens / 2; ++i) {
      if (i % (2 * stride) == 0) pairs[i] += pairs[i + stride];
    }
  }
  return pairs[0] / kTokens;
}

// One warp per half: compute its shared scale, pack its nibbles, and subtract
// the reconstructed mean before residual normalization. No extra CTA shared
// storage: the 2-bit Viterbi path already uses the Volta static 48 KiB limit.
template <int Pitch = kDim>
__device__ void PackSubtractMean(float* rotated, __half* record, int h, int lane) {
  // A split CTA can hold just the selected half; record offsets stay absolute.
  const int base = Pitch == kDim ? h * kWidth : 0;
  float mean[kWidth / kLanes];
  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < kWidth / kLanes; ++j) {
    int d = base + j * kLanes + lane;
    mean[j] = ChannelMean<Pitch>(rotated, d);
    peak = fmaxf(peak, fabsf(mean[j]));
  }
#pragma unroll
  for (int step = kLanes / 2; step > 0; step >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(kWarpMask, peak, step));
  }
  // Even finite FP16 inputs can expand during the normalized Hadamard transform.
  // Saturate the metadata scale before the conversion rather than create INF * 0.
  __half stored_scale = __float2half_rn(fminf(peak / 7.f, 65504.f));
  const bool publish = Pitch == kDim || record != nullptr;
  if (publish && lane == 0) record[kMeanScaleIndex + h] = stored_scale;
  float scale = __half2float(stored_scale);
  uint8_t* packed = reinterpret_cast<uint8_t*>(record);
#pragma unroll
  for (int j = 0; j < kWidth / kLanes; ++j) {
    int d = h * kWidth + j * kLanes + lane;
    int q = scale == 0.f ? 0 : __float2int_rn(mean[j] / scale);
    q = max(-8, min(7, q));
    unsigned even_or_odd = q + 8;
    unsigned neighbor = __shfl_xor_sync(kWarpMask, even_or_odd, 1);
    if (publish && (lane & 1) == 0) {
      packed[d / 2] = static_cast<uint8_t>(even_or_odd | (neighbor << 4));
    }
    float reconstructed = scale * q;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      rotated[t * Pitch + base + j * kLanes + lane] -= reconstructed;
    }
  }
}

template <int Bits>
__device__ void EncodeBlock(const __half* input, vsc_side_buf output, int slot,
                            const __half* codebook, const int8_t* sign, float* residuals,
                            typename Trellis<Bits>::History* histories) {
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;
  for (int token = warp; token < kTokens; token += kWarps) {
    float x[kDim / kLanes];
#pragma unroll
    for (int j = 0; j < kDim / kLanes; ++j) {
      int d = j * kLanes + lane;
      x[j] = __half2float(input[token * kDim + d]) * static_cast<float>(sign[d]);
    }
    Hadamard(x, lane);
#pragma unroll
    for (int j = 0; j < kDim / kLanes; ++j) {
      residuals[token * kDim + j * kLanes + lane] = x[j] * kInvSqrtHalf;
    }
  }
  __syncthreads();

  if (warp < 2) {
    PackSubtractMean(residuals, output.mean + static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS,
                     warp, lane);
  }
  __syncthreads();

  for (int ht = warp; ht < 2 * kTokens; ht += kWarps) {
    int half = ht / kTokens;
    int token = ht % kTokens;
    size_t row = static_cast<size_t>(slot) * 2 * kTokens + ht;
    Trellis<Bits>::Encode(residuals + token * kDim + half * kWidth, codebook,
                          histories[warp], output.scale + row,
                          output.codes + row * Trellis<Bits>::kRowBytes, lane);
  }
}

// Grid y selects a side; the specializations allow one launch for both sides
// even when they have different bit widths. In the mixed case the 2-bit
// history storage also covers the smaller 4-bit history layout.
template <int BitsK, int BitsV>
__global__ void EncodeBlocks(vsc_pool pool, const __half* k_in, const __half* v_in,
                             int first_slot) {
  __shared__ float residuals[kTokens * kDim];
  __shared__ union {
    typename Trellis<BitsK>::History k[kWarps];
    typename Trellis<BitsV>::History v[kWarps];
  } histories;

  int slot = first_slot + static_cast<int>(blockIdx.x);
  size_t offset = static_cast<size_t>(blockIdx.x) * kTokens * kDim;
  if (blockIdx.y == 0 && k_in != nullptr) {
    EncodeBlock<BitsK>(k_in + offset, pool.k, slot, pool.codebook, pool.rht_sign,
                       residuals, histories.k);
  } else {
    EncodeBlock<BitsV>(v_in + offset, pool.v, slot, pool.codebook, pool.rht_sign,
                       residuals, histories.v);
  }
}

// Short decode seals one K/V block at a time. Split the trellis work for each
// side over eight CTAs, recomputing the cheap transform in shared memory.
// CTAs partition the output rows; only CTA z=0 publishes the actual mean.
__global__ void EncodeBlocksSplit4(vsc_pool pool, const __half* k_in, const __half* v_in,
                                   int first_slot) {
  constexpr int split_warps = 4;
  __shared__ float residuals[kTokens * kDim];
  __shared__ typename Trellis<4>::History histories[split_warps];
  __shared__ __align__(4) __half private_mean[VSC_MEAN_HALF_WORDS];
  int slot = first_slot + static_cast<int>(blockIdx.x);
  const auto side_offset = static_cast<size_t>(blockIdx.x) * kTokens * kDim;
  const bool k_side = blockIdx.y == 0 && k_in != nullptr;
  auto output = k_side ? pool.k : pool.v;
  const __half* input = (k_side ? k_in : v_in) + side_offset;
  const int lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
  for (int token = warp; token < kTokens; token += split_warps) {
    float x[kDim / kLanes];
    #pragma unroll
    for (int j = 0; j < kDim / kLanes; ++j) {
      const int d = j * kLanes + lane;
      x[j] = __half2float(input[token * kDim + d]) * static_cast<float>(pool.rht_sign[d]);
    }
    Hadamard(x, lane);
    #pragma unroll
    for (int j = 0; j < kDim / kLanes; ++j) {
      residuals[token * kDim + j * kLanes + lane] = x[j] * kInvSqrtHalf;
    }
  }
  __syncthreads();
  if (warp < 2) PackSubtractMean(residuals, private_mean, warp, lane);
  __syncthreads();
  if (blockIdx.z == 0 && threadIdx.x < VSC_MEAN_HALF_WORDS) {
    output.mean[static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS + threadIdx.x] =
        private_mean[threadIdx.x];
  }
  const int ht = blockIdx.z * split_warps + warp;
  const int half = ht / kTokens, token = ht % kTokens;
  const size_t row = static_cast<size_t>(slot) * 2 * kTokens + ht;
  Trellis<4>::Encode(residuals + token * kDim + half * kWidth, pool.codebook, histories[warp],
                     output.scale + row, output.codes + row * Trellis<4>::kRowBytes, lane);
}

// Seal4 has 64 states and predecessor p(s,a) = ((s & 3) << 4) | a.
// Store state s at warp-local index rotl6(s,2) = group*32 + lane. The
// two states in a lane differ in bit 3, hence share ALL 16 predecessors.
// A predecessor's group is a >> 3, a compile-time constant for each shuffle.
struct SplitTrellis4 {
  static_assert(Trellis<4>::kStates == 64 && kWidth == 128 && kLanes == 32);
  using Lut = float[2][16];
  using History = uint32_t[kWidth / 4][kLanes];

  __device__ static int State(int lane, int g) {
    return ((lane & 3) << 4) | (g << 3) | (lane >> 2);
  }

  // Reduce contiguous ranges, selecting the leftmost minimum on ties.
  // Only minima are reordered; the distance and cost FMA are unchanged.
  // fminf ignores NaNs like the reference's strict < test. If there is no
  // candidate below +inf, the reference leaves the symbol initialized to 0.
  template <bool Trace>
  __device__ __forceinline__ static float Min16(float (&v)[16], unsigned& symbol) {
    unsigned pick[16];
#pragma unroll
    for (int a = 0; a < 16; ++a) pick[a] = a;
#pragma unroll
    for (int step = 1; step < 16; step *= 2) {
#pragma unroll
      for (int i = 0; i < 16; i += 2 * step) {
        const float m = fminf(v[i], v[i + step]);
        if (Trace) pick[i] = v[i] == m ? pick[i] : pick[i + step];
        v[i] = m;
      }
    }
    const float best = fminf(v[0], CUDART_INF_F);
    if (Trace) symbol = best < CUDART_INF_F ? pick[0] : 0;
    return best;
  }

  template <bool Trace>
  __device__ static int Pass(const float* residual, float inv_scale, int start,
                             const Lut& lut, History& history, int lane) {
    float cost[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      cost[g] = !Trace || State(lane, g) == start ? 0.f : CUDART_INF_F;
    }
    uint32_t packed = 0;
#pragma unroll 1
    for (int t = 0; t < kWidth; ++t) {
      const float target = residual[t] * inv_scale;
      float values[2][16];
#pragma unroll
      for (int a = 0; a < 16; ++a) {
        const int src = ((a & 7) << 2) | ((lane >> 2) & 3);
        const float base = __shfl_sync(kWarpMask, cost[a >> 3], src);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const float delta = target - lut[g][a];
          values[g][a] = fmaf(delta, delta, base);
        }
      }
      unsigned lo, hi;
      cost[0] = Min16<Trace>(values[0], lo);
      cost[1] = Min16<Trace>(values[1], hi);
      if (Trace) {
        // Four steps per word, low/high 16 bits for states 0/1 of this
        // lane. No ballots or serialized single-lane shared-memory writes.
        packed |= (lo | (hi << 16)) << ((t & 3) * 4);
        if ((t & 3) == 3) {
          history[t / 4][lane] = packed;
          packed = 0;
        }
      }
    }
    if (Trace) return start;

    // Compare original state numbers (not rotated indices) on cost ties.
    const int g = cost[1] < cost[0];
    float best = fminf(cost[0], cost[1]);
    int arg = State(lane, g);
#pragma unroll
    for (int step = kLanes / 2; step; step >>= 1) {
      const float c = __shfl_down_sync(kWarpMask, best, step);
      const int a = __shfl_down_sync(kWarpMask, arg, step);
      if (lane + step < kLanes && (c < best || (c == best && a < arg))) {
        best = c;
        arg = a;
      }
    }
    return __shfl_sync(kWarpMask, arg, 0);
  }

  __device__ static void Encode(const float* residual, const __half* codebook,
                                History& history, __half* scale_out, uint8_t* code_out, int lane) {
    const float scale = Trellis<4>::PrepareScale(residual, scale_out, code_out, lane);
    if (scale == 0.f) return;
    Lut lut;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int a = 0; a < 16; ++a) lut[g][a] = __half2float(codebook[State(lane, g) * 16 + a]);
    }
    const float inv_scale = 1.f / scale;
    const int boundary = Pass<false>(residual, inv_scale, 0, lut, history, lane);
    Pass<true>(residual, inv_scale, boundary, lut, history, lane);

    // Every lane reads only its own writes. Broadcast the needed word from
    // the state owner, then rotate the predecessor directly in index space.
    unsigned index = ((boundary & 15) << 2) | (boundary >> 4);
    unsigned pair = 0;
#pragma unroll 1
    for (int i = kWidth / 4 - 1; i >= 0; --i) {
      const uint32_t word = history[i][lane];
      unsigned out = 0;
#pragma unroll
      for (int j = 3; j >= 0; --j) {
        const unsigned owner = __shfl_sync(kWarpMask, word, index & 31);
        const unsigned symbol = (owner >> (((index & 32) >> 1) + j * 4)) & 15;
        index = (symbol << 2) | ((index >> 2) & 3);
        out |= symbol << (j * 4);
      }
      if (lane == i) pair = out;
    }
    code_out[2 * lane] = static_cast<uint8_t>(pair);
    code_out[2 * lane + 1] = static_cast<uint8_t>(pair >> 8);
  }
};

// All four trellises in a split CTA use the same 128-channel half. Its
// transform and packed mean are independent of the other half. Compute
// only this half and let the first CTA per half publish its metadata.
__global__ void EncodeBlocksSplitFast4(vsc_pool pool, const __half* k_in, const __half* v_in,
                                       int first_slot) {
  static_assert(kTokens == 16 && kWarps == 4 && kDim == 2 * kWidth);
  __shared__ float residuals[kTokens * kWidth];
  __shared__ SplitTrellis4::History histories[kWarps];
  const int slot = first_slot + static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
  const int ht = blockIdx.z * kWarps + warp;
  const int half = ht / kTokens, base = half * kWidth;
  const bool k_side = blockIdx.y == 0 && k_in != nullptr;
  const auto output = k_side ? pool.k : pool.v;
  const auto offset = static_cast<size_t>(blockIdx.x) * kTokens * kDim;
  const __half* input = (k_side ? k_in : v_in) + offset;
  for (int t = warp; t < kTokens; t += kWarps) {
    float x[kWidth / kLanes];
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      const int d = base + j * kLanes + lane;
      x[j] = __half2float(input[t * kDim + d]) * static_cast<float>(pool.rht_sign[d]);
    }
    Hadamard(x, lane);
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      residuals[t * kWidth + j * kLanes + lane] = x[j] * kInvSqrtHalf;
    }
  }
  __syncthreads();
  if (warp == 0) {
    __half* record = ht % kTokens == 0
                         ? output.mean + static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS
                         : nullptr;
    PackSubtractMean<kWidth>(residuals, record, half, lane);
  }
  __syncthreads();
  const size_t row = static_cast<size_t>(slot) * 2 * kTokens + ht;
  SplitTrellis4::Encode(residuals + (ht % kTokens) * kWidth, pool.codebook, histories[warp],
                        output.scale + row, output.codes + row * Trellis<4>::kRowBytes, lane);
}

bool EnableSplitSeal() {
  static const bool enabled = [] {
    const char* option = std::getenv("MLC_SEAL_SPLIT_ENCODE");
    return option && std::strcmp(option, "1") == 0;
  }();
  return enabled;
}

template <int Bits>
__device__ float RotatedValue(vsc_side_buf buf, const __half* codebook, int slot, int token,
                              int dim, float mean) {
  constexpr int kBytes = Trellis<Bits>::kRowBytes;
  size_t row = (static_cast<size_t>(slot) * 2 + dim / kWidth) * kTokens + token;
  const uint8_t* bytes = buf.codes + row * kBytes;
  unsigned offset = (dim % kWidth) * Bits;
  unsigned byte = offset >> 3;
  unsigned word = static_cast<unsigned>(bytes[byte]) |
                  (static_cast<unsigned>(bytes[(byte + 1) % kBytes]) << 8);
  // The only spanning case is 2-bit payloads at shift 6: 10+6=16,
  // so two adjacent bytes cover every window including the end of a row.
  unsigned window = (word >> (offset & 7)) & (VSC_CODEBOOK_SIZE - 1);
  return fmaf(__half2float(buf.scale[row]), __half2float(codebook[window]), mean);
}

template <int Bits>
__device__ void DecodeVector(vsc_side_buf buf, int slots, const __half* codebook,
                             const int8_t* sign, int pos, __half* output) {
  int lane = threadIdx.x % kLanes;
  int slot = (pos / kTokens) % slots;
  int token = pos % kTokens;
  const __half* record = buf.mean + static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS;
  const uint8_t* packed = reinterpret_cast<const uint8_t*>(record);
  float x[kDim / kLanes];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float scale = __half2float(record[kMeanScaleIndex + h]);
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      int d = h * kWidth + j * kLanes + lane;
      int q = ((packed[d / 2] >> (4 * (d & 1))) & 15) - 8;
      x[h * (kWidth / kLanes) + j] = RotatedValue<Bits>(buf, codebook, slot, token, d,
                                                       scale * q);
    }
  }
  Hadamard(x, lane);
#pragma unroll
  for (int j = 0; j < kDim / kLanes; ++j) {
    int d = j * kLanes + lane;
    output[d] = __float2half_rn(x[j] * kInvSqrtHalf * static_cast<float>(sign[d]));
  }
}

template <int Bits>
__global__ void DecodePositions(vsc_side_buf buf, int slots, const __half* codebook,
                                const int8_t* sign, const int32_t* positions, int entries,
                                int sink, int until, __half* output) {
  unsigned entry = blockIdx.x * kWarps + threadIdx.x / kLanes;
  if (entry >= static_cast<unsigned>(entries)) return;
  int pos = positions == nullptr ? sink + entry : positions[entry];
  if (pos < sink || pos >= until) return;
  DecodeVector<Bits>(buf, slots, codebook, sign, pos, output + static_cast<size_t>(entry) * kDim);
}

// Single-token attention: replace partition + two decoder launches + tail
// gather with a single grid. K and V each get one whole warp per position;
// decode and inverse Hadamard retain the original lane order and rounding.
__global__ void GatherPair4(vsc_pool pool, const int32_t* positions, int entries, int sink,
                            int boundary, const __half* ks, const __half* vs, const __half* kt,
                            const __half* vt, int tail, __half* keys, __half* values) {
  const int entry = blockIdx.x * kWarps + threadIdx.x / kLanes;
  if (entry >= entries) return;
  const int pos = positions[entry];
  if (pos < 0) return;
  const bool val = blockIdx.y != 0;
  auto* dst = (val ? values : keys) + static_cast<size_t>(entry) * kDim;
  if (pos >= sink && pos < boundary) {
    DecodeVector<4>(val ? pool.v : pool.k, pool.n_blocks, pool.codebook, pool.rht_sign, pos, dst);
    return;
  }
  const bool early = pos < sink;
  const auto* src = (early ? (val ? vs : ks) : (val ? vt : kt)) +
                    static_cast<size_t>(early ? pos : pos % tail) * kDim;
#pragma unroll
  for (int i = 0; i < kDim; i += kLanes) {
    const int d = i + threadIdx.x % kLanes;
    dst[d] = src[d];
  }
}

#include "seal_tile_gather.cuh"
#include "seal_tile_fast4.cuh"
#include "gather50.cuh"

bool IsPoolValid(const vsc_pool* pool) {
  return pool != nullptr && pool->n_blocks > 0 && pool->codebook != nullptr &&
         pool->rht_sign != nullptr;
}

bool IsSideValid(const vsc_side_buf& b) {
  return (b.bits == 2 || b.bits == 4) && b.codes != nullptr && b.scale != nullptr &&
         b.mean != nullptr;
}

}  // namespace

namespace {
using mlc::llm::volta_kv::Batch8;
using mlc::llm::volta_kv::kSink;
// Reuse the split encoder unchanged except for row-specific input and output
// pointers. threadIdx, K/V and trellis-half dimensions keep their meanings.
__global__ void EncodeEight(const __grid_constant__ Batch8 batch, int tail) {
  const auto& task = batch.row[blockIdx.x];
  if (task.to_seal < 0) return;
  const int slot=task.to_seal / VSC_BLOCK_TOKENS;
  const auto& pool=task.seal;
  const __half* input=(blockIdx.y ? task.vt : task.kt)+(task.to_seal % tail)*VSC_HEAD_DIM;

  static_assert(kTokens == 16 && kWarps == 4 && kDim == 2 * kWidth);
  __shared__ float residuals[kTokens * kWidth];
  __shared__ SplitTrellis4::History histories[kWarps];

  const int lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
  const int ht = blockIdx.z * kWarps + warp;
  const int half = ht / kTokens, base = half * kWidth;
  const bool k_side = blockIdx.y == 0;
  const auto output = k_side ? pool.k : pool.v;


  for (int t = warp; t < kTokens; t += kWarps) {
    float x[kWidth / kLanes];
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      const int d = base + j * kLanes + lane;
      x[j] = __half2float(input[t * kDim + d]) * static_cast<float>(pool.rht_sign[d]);
    }
    Hadamard(x, lane);
#pragma unroll
    for (int j = 0; j < kWidth / kLanes; ++j) {
      residuals[t * kWidth + j * kLanes + lane] = x[j] * kInvSqrtHalf;
    }
  }
  __syncthreads();
  if (warp == 0) {
    __half* record = ht % kTokens == 0
                         ? output.mean + static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS
                         : nullptr;
    PackSubtractMean<kWidth>(residuals, record, half, lane);
  }
  __syncthreads();
  const size_t row = static_cast<size_t>(slot) * 2 * kTokens + ht;
  SplitTrellis4::Encode(residuals + (ht % kTokens) * kWidth, pool.codebook, histories[warp],
                        output.scale + row, output.codes + row * Trellis<4>::kRowBytes, lane);
}
template<int Warps, bool Shared, bool Together>
__global__ void GatherEight(const __grid_constant__ Batch8 batch, const int32_t* positions,
                            int entries, int tail, __half* keys, __half* values) {
  const int r=blockIdx.z;
  const auto& task=batch.row[r];
  const auto& pool=task.seal;
  const int sink=kSink, boundary=task.boundary;
  const auto *ks=task.ks,*vs=task.vs,*kt=task.kt,*vt=task.vt;
  positions+=r*entries;
  keys+=r*entries*VSC_HEAD_DIM;
  values+=r*entries*VSC_HEAD_DIM;

  static_assert(kDim==256 && kTokens==16 && kLanes==32 && VSC_CODEBOOK_SIZE==1024);
  const unsigned w=threadIdx.x/32, lane=threadIdx.x%32;
  const int entry=blockIdx.x*(Together ? Warps/2 : Warps)+(Together ? (w/2) : w);
  const int pos=entry<entries ? positions[entry] : -1;
  const bool val=Together ? (w&1)!=0 : blockIdx.y!=0;
  __shared__ float lut[Shared ? VSC_CODEBOOK_SIZE : 1];
  if constexpr (Shared) {
    #pragma unroll
    for(int g=0;g<1024;g+=Warps*32)lut[g+threadIdx.x]=__half2float(pool.codebook[g+threadIdx.x]);
    __syncthreads();
  }
  if(pos<0)return;
  auto* dst=reinterpret_cast<uint2*>((val ? values : keys)+entry*kDim);
  if(pos<sink || pos>=boundary){
    const auto* src=(pos<sink ? (val?vs:ks) : (val?vt:kt)) + size_t(pos<sink ? pos : pos%tail)*kDim;
    dst[lane]=reinterpret_cast<const uint2*>(src)[lane];
    dst[32+lane]=reinterpret_cast<const uint2*>(src)[32+lane];
    return;
  }
  const auto buf=val ? pool.v : pool.k;
  const int block=pos/16;
  const auto* mean=buf.mean+size_t(block)*VSC_MEAN_HALF_WORDS;
  float x[2][4];char4 signs[2];
  #pragma unroll
  for(int h=0;h<2;++h){
    const size_t row=size_t(block)*32+h*16+(pos&15);
    const unsigned word=reinterpret_cast<const uint16_t*>(buf.codes)[row*32+lane];
    const unsigned nib=reinterpret_cast<const uint16_t*>(mean)[h*32+lane];
    const float scale=__half2float(buf.scale[row]);
    const float step=__half2float(mean[kMeanScaleIndex+h]);
    signs[h]=reinterpret_cast<const char4*>(pool.rht_sign)[h*32+lane];
    const unsigned bits=word|(__shfl_sync(kWarpMask,word,(lane+1)&31)<<16);
    #pragma unroll
    for(int j=0;j<4;++j){
      const unsigned i=(bits>>(j*4))&1023u;
      const float v=Shared ? lut[i] : __half2float(pool.codebook[i]);
      x[h][j]=fmaf(scale,v,step*(int((nib>>(j*4))&15u)-8));
    }
  }
  StageHadamard4(x,lane);
  #pragma unroll
  for(int h=0;h<2;++h){
    const auto s=signs[h];
    const unsigned lo=StagePairBits4(x[h][0]*kInvSqrtHalf*s.x,x[h][1]*kInvSqrtHalf*s.y);
    const unsigned hi=StagePairBits4(x[h][2]*kInvSqrtHalf*s.z,x[h][3]*kInvSqrtHalf*s.w);
    dst[h*32+lane]=make_uint2(lo,hi);
  }
}
}  // namespace

namespace mlc::llm::volta_kv {
cudaError_t seal8(const Batch8& rows,int tail,cudaStream_t st) {
  EncodeEight<<<dim3(8,2,8),128,0,st>>>(rows,tail);
  return cudaGetLastError();
}
cudaError_t gather8(const Batch8& rows,const int32_t* pos,int stride,int tail,
                    __half* keys,__half* values,cudaStream_t st) {
  for (const auto& r: rows.row) {
    if (!CanGather50(r.seal,r.boundary,r.ks,r.vs,r.kt,r.vt,keys,values))
      return cudaErrorInvalidValue;
  }
  GatherEight<4,true,false><<<dim3((stride+3)/4,2,8),128,0,st>>>(rows,pos,stride,tail,keys,values);
  return cudaGetLastError();
}
}  // namespace mlc::llm::volta_kv

extern "C" cudaError_t vsc_stage_tile4(const vsc_pool* pool, cudaStream_t stream,
                                        const int32_t* positions, int start, int rows, int stride,
                                        int sink, int cold, int boundary, int32_t* rank,
                                        int32_t* list, __half* keys, __half* values) {
  const int64_t end = static_cast<int64_t>(start) + rows - 1;
  const int64_t limit = (end - cold) / kTokens * kTokens;
  if (!IsPoolValid(pool) || !IsSideValid(pool->k) || !IsSideValid(pool->v) ||
      pool->k.bits != 4 || pool->v.bits != 4 || !positions || !rank || !list || !keys ||
      !values || rows < 1 || rows > 224 || stride < 4 || stride > 2051 || start < 0 ||
      sink < 0 || sink % kTokens || cold < 0 || cold % kTokens || boundary <= sink ||
      end > INT32_MAX || boundary != limit) {
    return cudaErrorInvalidValue;
  }
  const auto rank_bytes = static_cast<size_t>((boundary - sink) / kGatherGroup) * sizeof(*rank);
  cudaError_t err = cudaMemsetAsync(rank, 0xff, rank_bytes, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(list, 0xff, sizeof(*list), stream);
  if (err != cudaSuccess) return err;
  constexpr int mark_threads = 128;
  const int groups = stride / kGatherGroup;
  MarkTile4<<<dim3((groups + mark_threads - 1) / mark_threads, rows), mark_threads, 0, stream>>>(
      positions, start, stride, sink, cold, rank, list + 1, list);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  // A handful of resident CTAs per V100 SM per side, capped for small lists.
  const int blocks = rows * groups < 320 ? rows * groups : 320;
  if (UseFastStage4(*pool, boundary, keys, values)) {
    DecodeTileFast4<<<dim3(blocks, 2), kWarps * kLanes, 0, stream>>>(
        *pool, sink, list + 1, list, keys, values);
  } else {
    DecodeTile4<<<dim3(blocks, 2), kWarps * kLanes, 0, stream>>>(
        *pool, sink, list + 1, list, keys, values);
  }
  return cudaGetLastError();
}

static thread_local int64_t gather50_hits = 0;
extern "C" int64_t gather50_calls() { return gather50_hits; }
extern "C" cudaError_t vsc_gather_pair4(const vsc_pool* pool, cudaStream_t stream,
                                         const int32_t* positions, int entries, int sink,
                                         int boundary, const __half* ks, const __half* vs,
                                         const __half* kt, const __half* vt, int tail,
                                         __half* k, __half* v) {
  if (!IsPoolValid(pool) || !IsSideValid(pool->k) || !IsSideValid(pool->v) ||
      pool->k.bits != 4 || pool->v.bits != 4 || !positions || !ks || !vs || !kt || !vt ||
      !k || !v || entries < 1 || entries > 2051 || sink < 0 || boundary < sink || tail <= 0) {
    return cudaErrorInvalidValue;
  }
  static const int choice50 = [] {
    const char* setting=std::getenv("MLC_SEAL_GATHER50");
    return setting && *setting>='1' && *setting<='8' && !setting[1] ? *setting-'0' : 0;
  }();
  if (choice50 && entries==2051 && CanGather50(*pool,boundary,ks,vs,kt,vt,k,v)) {
    ++gather50_hits;
    return DoGather50(choice50,*pool,stream,positions,entries,sink,boundary,ks,vs,kt,vt,tail,k,v);
  }
  GatherPair4<<<dim3((entries + kWarps - 1) / kWarps, 2), kWarps * kLanes, 0, stream>>>(
      *pool, positions, entries, sink, boundary, ks, vs, kt, vt, tail, k, v);
  return cudaGetLastError();
}

extern "C" cudaError_t vsc_encode_blocks(const vsc_pool* pool, cudaStream_t stream,
                                           const __half* k_in, const __half* v_in,
                                           int first_block, int n_blocks_run) {
  if (first_block < 0 || n_blocks_run < 0) return cudaErrorInvalidValue;
  if (n_blocks_run == 0) return cudaSuccess;
  if (!IsPoolValid(pool) || (k_in == nullptr && v_in == nullptr) ||
      (k_in != nullptr && !IsSideValid(pool->k)) ||
      (v_in != nullptr && !IsSideValid(pool->v))) {
    return cudaErrorInvalidValue;
  }
  int slot = first_block % pool->n_blocks;
  if (n_blocks_run > pool->n_blocks - slot) return cudaErrorInvalidValue;

  dim3 grid(n_blocks_run, k_in != nullptr && v_in != nullptr ? 2 : 1);
  int bits_k = k_in == nullptr ? 4 : pool->k.bits;
  int bits_v = v_in == nullptr ? 4 : pool->v.bits;
  if (bits_k == 4 && bits_v == 4) {
    // The long-cache append tile is bounded to 224 tokens, at most 14
    // committed blocks. Larger grids still use the original batch kernel.
    static const bool bulk = [] {
      const char* mode = std::getenv("MLC_SEAL_BULK_SPLIT");
      return mode && std::strcmp(mode, "1") == 0;
    }();
    if (n_blocks_run <= (bulk ? 14 : 2) && EnableSplitSeal()) {
      grid.z = 8;
      static const bool fast = [] {
        const char* mode = std::getenv("MLC_SEAL_SPLIT_FAST");
        return mode && std::strcmp(mode, "1") == 0;
      }();
      if (fast) {
        EncodeBlocksSplitFast4<<<grid, kWarps * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
      } else {
        EncodeBlocksSplit4<<<grid, 4 * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
      }
    } else {
      EncodeBlocks<4, 4><<<grid, kWarps * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
    }
  } else if (bits_k == 4) {
    EncodeBlocks<4, 2><<<grid, kWarps * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
  } else if (bits_v == 4) {
    EncodeBlocks<2, 4><<<grid, kWarps * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
  } else {
    EncodeBlocks<2, 2><<<grid, kWarps * kLanes, 0, stream>>>(*pool, k_in, v_in, slot);
  }
  return cudaGetLastError();
}

extern "C" cudaError_t vsc_decode_positions(const vsc_pool* pool, cudaStream_t stream,
                                              vsc_side side, const int32_t* positions,
                                              int n_entries, int sink_tokens, int sealed_until,
                                              __half* out) {
  if (n_entries < 0 || sink_tokens < 0 || sealed_until < 0 ||
      (side != VSC_SIDE_K && side != VSC_SIDE_V)) return cudaErrorInvalidValue;
  if (n_entries == 0) return cudaSuccess;
  if (!IsPoolValid(pool) || positions == nullptr || out == nullptr) return cudaErrorInvalidValue;
  const vsc_side_buf& buf = side == VSC_SIDE_K ? pool->k : pool->v;
  if (!IsSideValid(buf)) return cudaErrorInvalidValue;

  unsigned blocks = (static_cast<unsigned>(n_entries) + kWarps - 1) / kWarps;
  if (buf.bits == 4) {
    DecodePositions<4><<<blocks, kWarps * kLanes, 0, stream>>>(
        buf, pool->n_blocks, pool->codebook, pool->rht_sign, positions,
        n_entries, sink_tokens, sealed_until, out);
  } else {
    DecodePositions<2><<<blocks, kWarps * kLanes, 0, stream>>>(
        buf, pool->n_blocks, pool->codebook, pool->rht_sign, positions,
        n_entries, sink_tokens, sealed_until, out);
  }
  return cudaGetLastError();
}

extern "C" cudaError_t vsc_decode_range(const vsc_pool* pool, cudaStream_t stream, vsc_side side,
                                        int first, int count, __half* out) {
  if (first < 0 || count < 0 || (side != VSC_SIDE_K && side != VSC_SIDE_V) ||
      !IsPoolValid(pool) || !out || static_cast<int64_t>(first) + count > INT32_MAX) {
    return cudaErrorInvalidValue;
  }
  if (!count) return cudaSuccess;
  const vsc_side_buf& buf = side == VSC_SIDE_K ? pool->k : pool->v;
  if (!IsSideValid(buf)) return cudaErrorInvalidValue;
  unsigned blocks = (static_cast<unsigned>(count) + kWarps - 1) / kWarps;
  if (buf.bits == 4) {
    DecodePositions<4><<<blocks, kWarps * kLanes, 0, stream>>>(
        buf, pool->n_blocks, pool->codebook, pool->rht_sign, nullptr, count, first, first + count, out);
  } else {
    DecodePositions<2><<<blocks, kWarps * kLanes, 0, stream>>>(
        buf, pool->n_blocks, pool->codebook, pool->rht_sign, nullptr, count, first, first + count, out);
  }
  return cudaGetLastError();
}

#include "bounded_stage.inc"
