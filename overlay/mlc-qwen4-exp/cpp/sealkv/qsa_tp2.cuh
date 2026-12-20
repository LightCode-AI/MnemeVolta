// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_SEALKV_QSA_TP2_CUH_
#define MLC_LLM_SEALKV_QSA_TP2_CUH_

// Included once by volta_attention.cu. No scoring instructions are changed.
namespace mlc::llm::volta_kv {
namespace {

constexpr int kTp2QsaWinners = 512;
constexpr int kTp2QsaStride = kTp2QsaWinners * kIndexGroup + kIndexGroup - 1;

__global__ void qsa_tp2_pack(const int32_t* positions, uint32_t* groups) {
  const int row = blockIdx.x;
  const int32_t* pos = positions + row * kTp2QsaStride;
  for (int i = threadIdx.x; i < kTp2QsaWinners; i += blockDim.x) {
    const int token = pos[i * kIndexGroup];
    groups[row * kTp2QsaWinners + i] = token >= 0 && token % kIndexGroup == 0
                                          ? uint32_t(token / kIndexGroup) : ~uint32_t{0};
  }
}

__global__ void qsa_tp2_unpack(const uint32_t* groups, int start, int32_t* positions) {
  const int row = blockIdx.x, last = start + row;
  const uint32_t visible = (last + 1) / kIndexGroup;
  const uint32_t* winners = groups + row * kTp2QsaWinners;
  int32_t* pos = positions + row * kTp2QsaStride;
  for (int i = threadIdx.x; i < kTp2QsaStride; i += blockDim.x) {
    if (i < kTp2QsaWinners * kIndexGroup) {
      const uint32_t g = winners[i / kIndexGroup];
      pos[i] = g < visible ? int(g) * kIndexGroup + i % kIndexGroup : -1;
    } else {
      const int tail = int(visible) * kIndexGroup + i - kTp2QsaWinners * kIndexGroup;
      pos[i] = tail <= last ? tail : -1;
    }
  }
}

__global__ void qsa_tp2_compare(const int32_t* got, const int32_t* expected, int n,
                                 int32_t* mismatch) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && got[i] != expected[i]) atomicMax(mismatch, i + 1);
}

}  // namespace

cudaError_t qsa_tp2_pack_positions(const int32_t* positions, int rows, uint32_t* groups,
                                  cudaStream_t stream) {
  qsa_tp2_pack<<<rows, 256, 0, stream>>>(positions, groups);
  return cudaGetLastError();
}

cudaError_t qsa_tp2_unpack_positions(const uint32_t* groups, int start, int rows,
                                    int32_t* positions, cudaStream_t stream) {
  qsa_tp2_unpack<<<rows, 256, 0, stream>>>(groups, start, positions);
  return cudaGetLastError();
}

cudaError_t qsa_tp2_compare_positions(const int32_t* got, const int32_t* expected, int rows,
                                     int32_t* mismatch, cudaStream_t stream) {
  const int n = rows * kTp2QsaStride;
  qsa_tp2_compare<<<(n + 255) / 256, 256, 0, stream>>>(got, expected, n, mismatch);
  return cudaGetLastError();
}

}  // namespace mlc::llm::volta_kv
#endif  // MLC_LLM_SEALKV_QSA_TP2_CUH_
