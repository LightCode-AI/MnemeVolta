// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_SEALKV_VOLTA_ATTENTION_H_
#define MLC_LLM_SEALKV_VOLTA_ATTENTION_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mlc::llm::volta_kv {

inline constexpr int kHeadDim = 256;
inline constexpr int kIndexDim = 128;
inline constexpr int kIndexGroup = 4;
inline constexpr int kIndexHeads = 4;
inline constexpr int kQueryHeads = 8;
inline constexpr int kSink = 128;
inline constexpr int kBlock = 16;
inline constexpr int kSealCold = 240;
inline constexpr int kImageGrid = 16;
inline constexpr int kImagePatches = kImageGrid * kImageGrid;

// Buffers are device-resident and enqueued on the TVM caller's stream.
// first_patch is a physical row or -1 for text. For the fixed 512x512 image,
// rotary_dim=64; only phase lookup changes, never row or QSA group indices.
void prepare_qkv(const __half* q, const __half* k, const __half* v, __half* q_rot,
                 __half* k_sink, __half* v_sink, __half* k_tail, __half* v_tail,
                 int start, int rows, int tail_capacity, int rotary_dim, float theta,
                 cudaStream_t stream, const float* rope = nullptr, int first_patch = -1,
                 int rope_origin = 0);

void prepare_index(const __half* q, const __half* k, const __half* k_weight,
                   __half* q_rot, __half* raw, __half* pool, int start, int rows,
                   int raw_capacity, int rotary_dim, float theta, float eps,
                   cudaStream_t stream, const float* rope = nullptr, int first_patch = -1,
                   int rope_origin = 0);

// [context, rotary_dim / 2, 2], interleaved {sin, cos} from device FP64 phases.
cudaError_t prepare_text49(const __half* q, const __half* k, const __half* v, const __half* iq,
                           const __half* ik, const __half* weight, __half* qr, __half* ir,
                           __half* kt, __half* vt, __half* raw, __half* pool, int pos, int tail,
                           int ring, const float* table, int origin, float eps, cudaStream_t st);

cudaError_t make_rope_table(float* table, int context, int rotary_dim, float theta,
                            cudaStream_t stream);
cudaError_t make_rope_slice(float* table, int origin, int rows, int rotary_dim, float theta,
                            cudaStream_t stream);

// Collect absolute positions for a causal row (selected complete groups and the
// incomplete group). Dense rows populate contiguous positions. Padded entries are -1.
void make_positions(int32_t* positions, const int32_t* groups, int start,
                    int rows, int top_k, int stride, cudaStream_t stream);

// packedK/packedV have already been gathered/decoded for these positions; this
// fills the high-precision lanes without modifying packed rows. Nonfinite or
// out-of-range indices are never read by attention.
void gather_tail(const int32_t* positions, int entries, int sealed_until,
                 const __half* k_sink, const __half* v_sink, const __half* k_tail,
                 const __half* v_tail, int tail_capacity, __half* keys,
                 __half* values, cudaStream_t stream);
void partition_sealed(const int32_t* positions, int start, int rows, int stride,
                      int32_t* packed, int32_t* dense, cudaStream_t stream);
void gather_mirrored(const int32_t* positions, int start, int rows, int stride,
                     const __half* k_sink, const __half* v_sink, const __half* k_tail,
                     const __half* v_tail, int tail_capacity, const __half* k_mirror,
                     const __half* v_mirror, __half* keys, __half* values, cudaStream_t stream);

// Each rank has 8 Q heads, one KV head. Streams online softmax across split CTAs
// and merges their sums, with an exact causal mask from positions.
std::size_t attention_workspace(int rows, int stride);
void attention(const __half* queries, const int32_t* positions, const __half* keys,
               const __half* values, int rows, int stride, float* workspace, __half* output,
               cudaStream_t stream);
// Read the same FP16 after-decode values without a per-query staging copy.
void attention_mirrored(const __half* queries, const int32_t* positions, int start,
                        const __half* k_sink, const __half* v_sink, const __half* k_tail,
                        const __half* v_tail, int tail_capacity, const __half* k_mirror,
                        const __half* v_mirror, int rows, int stride, float* workspace,
                        __half* output, cudaStream_t stream);

// Same ordinal list and split geometry as attention(); only K/V addressing
// changes. Rank scratch comes from vsc_stage_tile4 on the same stream.
void attention_ranked(const __half* queries, const int32_t* positions, int start,
                       const __half* k_sink, const __half* v_sink, const __half* k_tail,
                       const __half* v_tail, int tail_capacity, const __half* staged_k,
                       const __half* staged_v, const int32_t* rank, int rows, int stride,
                       float* workspace, __half* output, cudaStream_t stream);

// Scores pooled QSA groups per causal row and writes absolute attended positions:
// the top_groups highest-scoring visible groups (4 tokens each), then the incomplete tail.
// Row r has start+r+1 tokens and floor((start+r+1)/4) visible complete groups.
// stride must equal top_groups*4 + 3. Unused entries are -1. The score is
// sum_h max(0, q_h . k) / sqrt(128) over the four index heads, as in the reference.
cudaError_t pair51_select(const __half* index,const __half* pool0,const __half* pool1,
                          int pos0,int pos1,void* scratch,size_t bytes,int32_t* positions,
                          int mode,cudaStream_t st);
cudaError_t pair51_scan(const __half* query,const int32_t* positions,const __half* k,
                        const __half* v,float* partial,__half* out,cudaStream_t st);
std::size_t select_scratch_bytes(int rows, int groups);
cudaError_t select_positions(const __half* q_index, const __half* pool, int start, int rows,
                             int groups, int top_groups, int stride, void* scratch,
                             std::size_t scratch_bytes, int32_t* positions, cudaStream_t stream);

// Exact batched path after the dense/sparse crossover. Scores and lists share
// the existing scratch; there are no CUB permutation or auxiliary sort arrays.
std::size_t select_prefill_scratch_bytes(int rows, int groups);
cudaError_t read_qsa_selection_counts(unsigned* out);
cudaError_t select_prefill_positions(const __half* q_index, const __half* pool, int start, int rows,
                                     int groups, int stride, void* scratch,
                                     std::size_t scratch_bytes, int32_t* positions,
                                     cudaStream_t stream);

// Sparse top-512 only; communicator transports row-major 32-bit group IDs.
cudaError_t qsa_tp2_pack_positions(const int32_t* positions, int rows, uint32_t* groups,
                                  cudaStream_t stream);
cudaError_t qsa_tp2_unpack_positions(const uint32_t* groups, int start, int rows,
                                    int32_t* positions, cudaStream_t stream);
// Accumulates one plus the last mismatching ordinal from an initial zero.
cudaError_t qsa_tp2_compare_positions(const int32_t* got, const int32_t* expected, int rows,
                                     int32_t* mismatch, cudaStream_t stream);

}  // namespace mlc::llm::volta_kv
#endif  // MLC_LLM_SEALKV_VOLTA_ATTENTION_H_
