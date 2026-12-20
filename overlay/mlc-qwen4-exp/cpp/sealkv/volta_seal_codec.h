// SPDX-License-Identifier: Apache-2.0
// volta_seal_codec.h: SM70 SealKV codec (independent implementation, not bit-exact with Seppia or the CPTC reference).
//
// Layout contract (v1, one KV head per rank, D = 256 split into two 128-value halves):
//   - Sealed block: 16 consecutive tokens, one (K or V) side per buffer, stored SoA.
//   - Per block and side:
//       codes[slot][h][t][16*bits]   CPTC bitstream of the 128 values of row (h,t), LSB-first
//       scale[slot][h][t]            fp16, half the standard deviation of the residual row
//       mean                         [slot][132 bytes] packed means in the rotated basis
//                                    bytes 0..127: INT4 offset-binary, even channel in low nibble
//                                    bytes 128..131: two naturally aligned fp16 scales, one per half
//   - Forward transform on encode, applied independently to each half:
//     y = (x * s) H / sqrt(128) with s = +-1 per channel and H a 128-wide Sylvester Hadamard.
//     The 16-token block mean is taken in the rotated basis. Each half uses a mean scale
//     fp16(max(abs(mean)) / 7), with nibbles clamp(round_to_even(mean / scale) + 8, 0, 15).
//     If the stored scale is zero, all nibbles are 8. The reconstructed mean
//     (nibble - 8) * scale is subtracted, not the original mean.
//     Each residual row is divided by its stored residual scale before CPTC coding.
//     If the row variance is zero but the row is not all zero, the scale uses half the RMS.
//   - Decode returns the ORIGINAL basis (RoPE applied, no rotation):
//     yhat = r_hat * scale + mean, x = (yhat H / sqrt(128)) * s.
//     The inverse RHT runs inside vsc_decode_positions, so the FP16 attention above sees
//     unrotated K/V, the same as sink and tail tokens.
//   - Ring slot of absolute token position p: block = p >> 4, slot = block % n_blocks, row t = p & 15.
//     n_blocks must be >= 1; the runtime keeps the ring capacity a multiple of 16 tokens.
//   - Codebook and sign vector are inputs, so the same codec can be retested with other tables.
#ifndef VOLTA_SEAL_CODEC_H_
#define VOLTA_SEAL_CODEC_H_

#include <stddef.h>
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VSC_BLOCK_TOKENS 16
#define VSC_HEAD_DIM 256
#define VSC_HALF_DIM 128
#define VSC_TRELLIS_L 10
#define VSC_CODEBOOK_SIZE 1024  /* 2^L */
#define VSC_MEAN_BYTES_PER_BLOCK 132
#define VSC_MEAN_HALF_WORDS 66

typedef enum vsc_side {
  VSC_SIDE_K = 0,
  VSC_SIDE_V = 1
} vsc_side;

/* One side (K or V) of the sealed ring. All pointers are device pointers. */
typedef struct vsc_side_buf {
  uint8_t* codes;  /* [n_blocks][2][16][16 * bits] bytes */
  __half* scale;   /* [n_blocks][2][16] */
  __half* mean;    /* [n_blocks][VSC_MEAN_HALF_WORDS] storage; internally byte packed */
  int bits;        /* 2 or 4 */
} vsc_side_buf;

/* Pool shared by encode and decode. Host struct, passed by pointer; members are device pointers. */
typedef struct vsc_pool {
  int n_blocks;               /* ring capacity in 16-token blocks, >= 1 */
  vsc_side_buf k;
  vsc_side_buf v;
  const __half* codebook;     /* [1024] reconstruction table for L = 10, scaled to stddev 2 */
  const int8_t* rht_sign;     /* [256] values in {+1, -1} */
} vsc_pool;

/*
 * Encode n_blocks_run consecutive 16-token blocks starting at block id first_block.
 *   k_in, v_in: device, token-major [n_blocks_run * 16][256], post-RoPE, un-rotated.
 *               Inputs must be finite, with mean scales representable in FP16.
 *               Pass NULL to skip that side.
 *   Slots used: (first_block + i) % pool->n_blocks. The run must not wrap the ring:
 *               (first_block % n_blocks) + n_blocks_run <= n_blocks, else cudaErrorInvalidValue.
 *   Calls enqueue work on stream; input and pool buffers must remain valid until it completes.
 */
cudaError_t vsc_encode_blocks(const vsc_pool* pool,
                              cudaStream_t stream,
                              const __half* k_in,
                              const __half* v_in,
                              int first_block,
                              int n_blocks_run);

/*
 * Gather and decode selected token positions into out.
 *   positions: device int32 [n_entries], absolute token positions.
 *   Entry i is skipped (out row not written) when positions[i] < 0, positions[i] < sink_tokens,
 *   or positions[i] >= sealed_until.
 *   out: device fp16 [n_entries][256], row i written in the original basis (inverse RHT applied).
 *   The caller must ensure each eligible position refers to a resident block (there are
 *   no slot tags) and that the block is not overwritten while it is being read.
 */
cudaError_t vsc_decode_positions(const vsc_pool* pool,
                                 cudaStream_t stream,
                                 vsc_side side,
                                 const int32_t* positions,
                                 int n_entries,
                                 int sink_tokens,
                                 int sealed_until,
                                 __half* out);

/* Materialize a consecutive, already sealed token range into out[0:count]. */
cudaError_t vsc_decode_range(const vsc_pool* pool, cudaStream_t stream, vsc_side side,
                             int first, int count, __half* out);

/* One query row, Seal4 only. Slots below sink and at/above boundary are read
 * from FP16 sink/tail, not the sealed payload. Negative entries stay unwritten. */
cudaError_t vsc_gather_pair4(const vsc_pool* pool, cudaStream_t stream, const int32_t* positions,
                             int entries, int sink, int boundary, const __half* ks, const __half* vs,
                             const __half* kt, const __half* vt, int tail, __half* k, __half* v);

/* Stage the union of sealed groups for one sparse prefill tile (Seal4 only).
 * Input positions are in QSA order: each of the first stride/4 complete groups
 * starts at an absolute multiple of four, followed by its three consecutive
 * tokens. Other positions must be padding or the final dense, incomplete group.
 * As for vsc_decode_positions, the caller guarantees residency. `boundary` is
 * the largest per-query seal boundary; `sink` and `cold` must be block-aligned.
 * Same-stream scratch: rank[(boundary-sink)/4], list[1+rows*(stride/4)]
 * (counter then group IDs), K/V[rows*stride][256]. Each sealed token p is staged
 * at row 4*rank[(p-sink)/4]+(p%4). Rank assignment is not deterministic, but
 * the FP16 vectors and the attention input order are unchanged.
 */
cudaError_t vsc_stage_tile4(const vsc_pool* pool, cudaStream_t stream, const int32_t* positions,
                            int start, int rows, int stride, int sink, int cold, int boundary,
                            int32_t* rank, int32_t* list, __half* keys, __half* values);

/* Bytes per sealed block for one side, including codes, scales and mean. */
static inline size_t vsc_block_bytes(int bits) {
  if (bits != 2 && bits != 4) return 0;
  return (size_t)2 * VSC_BLOCK_TOKENS * (VSC_HALF_DIM * bits / 8) /* codes */
       + (size_t)2 * VSC_BLOCK_TOKENS * sizeof(uint16_t)            /* scales */
       + (size_t)VSC_MEAN_BYTES_PER_BLOCK;                           /* packed means */
}

#ifdef __cplusplus
}
#endif

#endif  /* VOLTA_SEAL_CODEC_H_ */
