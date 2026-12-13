# Volta SealKV codec provenance and format

The CUDA codec and its standalone test were written for this experiment under
Apache-2.0. They do not include or adapt Seppia source or data, and they do
not require Seppia at build time or at runtime.

Algorithm reference: Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, and
Muhammed Fatih Balın, [*SealKV: Accurate Low-Bit KV Compression for Faster LLM
Inference*](https://arxiv.org/html/2612.02036v1), 2026. The paper is licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The codec
implements the overlapping circular windows of §2.1, Eq. (1), and the
rotation, block-mean subtraction, and row normalization of §3.2 and Appendix H.
No paper text or figures are reproduced in the source files.

- Each rank has one 256-channel K/V head. Each side is encoded independently,
  using two 128-channel Hadamard transforms and a caller-supplied sign vector.
  Each half stores 64 bytes of offset-binary INT4 means and one FP16 scale,
  following the coordinate reconstruction rule of Appendix H (which uses
  BF16 scales). The two packed halves are followed by their scales; a mean
  record is exactly 132 bytes per side and block, with no padding. A scale
  rounding to zero produces all nibbles equal to 8. Sealing subtracts the
  stored mean reconstruction, including any rounding error in the residual.
- The codec takes a caller-supplied 1,024-entry FP16 reconstruction table. For
  CPTC, supply the Appendix F reconstruction values (expanded from E2M5),
  including their factor of two. The test intentionally supplies its own
  seeded Gaussian table to isolate the kernel from the table generator.
- Each 128-value row uses two Viterbi passes: a free-endpoint pass picks a
  boundary, then a pass fixed at that boundary at both ends finds the best
  closed path for that boundary. This does not search every possible boundary
  and is not guaranteed to find the globally optimal circular bitstream.
  The stored scale is half the residual row's population standard deviation
  (with half the RMS used for a constant nonzero row).
- The current format stores 2,244 bytes per side and block at 4 bits or 1,220
  bytes at 2 bits. The C struct still exposes `__half* mean`, but callers must
  allocate `VSC_MEAN_HALF_WORDS` (66) half words per slot and must not interpret
  the whole buffer as FP16. Older full-FP16 mean records are incompatible.
  Neither the layout nor the encoder is claimed bit-compatible with another
  implementation. Gather writes FP16 K/V back to the original basis
  for the caller's attention; it does not implement fused attention or cache
  residency, ordering, or sealing policy.

From the repository root, build and run the standalone test on a V100:

```sh
nvcc -std=c++17 -O3 -arch=sm_70 cpp/sealkv/volta_seal_codec.cu \
  tests/cpp/volta_seal_codec_test.cu -o /tmp/volta_seal_codec_test
/tmp/volta_seal_codec_test
```

The test covers all three K/V bit pairs, checks the packed mean and circular
code formats and Viterbi cost against a scalar CPU oracle, and checks batched
sealing, ring slot mapping, zero-scale means, zero residuals, and reordered
and skipped gather positions.
