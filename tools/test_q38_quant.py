# SPDX-License-Identifier: Apache-2.0
"""Run `python tools/test_q38_quant.py -v` with CuPy, CUDA and gguf available."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
try:
    import cupy as cp
    import gguf
    import numpy as np
except (ImportError, OSError) as exc:
    _skip = str(exc)
else:
    try:
        _skip = '' if cp.cuda.runtime.getDeviceCount() else 'no CUDA device'
    except (cp.cuda.runtime.CUDARuntimeError, OSError) as exc:
        _skip = str(exc)
    if not _skip:
        import q38_quant as quant


def _fixture(qtype, n=7, blocks=3):
    """Randomize all quant bits including high planes, but use finite FP16 scales."""
    rng = np.random.default_rng(qtype)
    kind = gguf.GGMLQuantizationType(qtype)
    values, size = gguf.GGML_QUANT_SIZES[kind]
    raw = rng.integers(0, 256, (n, blocks, size), dtype=np.uint8)
    start = 208 if qtype == 14 else 0
    count = 2 if qtype in (12, 13) else 1
    scales = rng.uniform(0.0001, 0.0005, (n, blocks, count)).astype(np.float16)
    raw[:, :, start:start + 2 * count] = scales.view(np.uint8)
    raw = raw.reshape(n, -1)
    x = rng.standard_normal((5, values * blocks), dtype=np.float32)
    return raw, gguf.quants.dequantize(raw, kind), x


@unittest.skipIf(bool(_skip), _skip)
class QuantTests(unittest.TestCase):
    def test_ggml_formats(self):
        for qtype in (8, 12, 13, 14, 20, 23):
            with self.subTest(qtype=qtype), cp.cuda.Stream(non_blocking=True):
                raw, w, x = _fixture(qtype)
                # An odd byte offset is valid even though all block sizes are even.
                p = cp.empty(raw.size + 1, dtype=cp.uint8)[1:].reshape(raw.shape)
                p.set(raw)
                x_gpu = cp.asarray(x)
                emb = quant.dequantize(p, qtype)
                self.assertEqual(emb.dtype, cp.float16)
                np.testing.assert_array_equal(emb.get(), w.astype(np.float16))

                y = quant.linear(x_gpu[:1], p, qtype)
                self.assertEqual(y.dtype, cp.float32)
                np.testing.assert_allclose(y.get(), x[:1] @ w.T, rtol=2e-5, atol=3e-5)

                # Force three tiles including a tail; cuBLAS must preserve the full ldc.
                with patch.object(quant, '_SCRATCH_BYTES', 3 * w.shape[1] * 2):
                    y = quant.linear(x_gpu, p, qtype)
                self.assertEqual(y.dtype, cp.float32)
                x16 = x.astype(np.float16).astype(np.float32)
                w16 = w.astype(np.float16).astype(np.float32)
                np.testing.assert_allclose(y.get(), x16 @ w16.T, rtol=2e-5, atol=3e-5)

    def test_fast_gemv_bitwise(self):
        # Exercise every TP2 and unsplit inner dimension, plus a partial CTA.
        for qtype in (12, 13, 14, 23):
            for k in (3072, 5120, 6144, 8704, 17408):
                with self.subTest(qtype=qtype, k=k), cp.cuda.Stream(non_blocking=True):
                    raw, _, x = _fixture(qtype, n=20, blocks=k // 256)
                    p, v = cp.asarray(raw), cp.asarray(x[:1])
                    self.assertIs(quant._gemv_kernel(p, qtype, True)[0],
                                  quant._kernels()['fast', qtype])
                    with patch.object(quant, 'FAST_GEMV', False):
                        ref = quant.linear(v, p, qtype).get().view(np.uint32)
                    with patch.object(quant, 'FAST_GEMV', True):
                        got = quant.linear(v, p, qtype).get().view(np.uint32)
                    np.testing.assert_array_equal(got, ref)

    def test_gemv_fallback(self):
        for qtype in (12, 13, 14, 23):
            raw, _, x = _fixture(qtype, n=20)
            p = cp.empty(raw.size + 1, dtype=cp.uint8)[1:].reshape(raw.shape)
            p.set(raw)
            for view in (p, cp.asarray(raw[:-1])):
                with self.subTest(qtype=qtype, n=len(view)):
                    self.assertIs(quant._gemv_kernel(view, qtype, True)[0],
                                  quant._kernels()['gemv', qtype])
                    with patch.object(quant, 'FAST_GEMV', False):
                        ref = quant.linear(cp.asarray(x[:1]), view, qtype).get()
                    np.testing.assert_array_equal(
                        quant.linear(cp.asarray(x[:1]), view, qtype).get(), ref)

    def test_fp16_weights_fp32_output(self):
        # Neither the product nor the final result need fit in float16.
        w = cp.full((5, 67), 256, dtype=cp.float16)
        self.assertIs(quant.dequantize(w, 1), w)
        for m in (1, 3):
            x = cp.full((m, 67), 512, dtype=cp.float32)
            y = quant.linear(x, w, 1)
            self.assertEqual(y.dtype, cp.float32)
            np.testing.assert_array_equal(y.get(), np.full((m, 5), 67 * 256 * 512))

    def test_layout_checks(self):
        p = cp.zeros((2, 144), dtype=cp.uint8)
        with self.assertRaises(ValueError):
            quant.dequantize(p, 999)
        with self.assertRaises(ValueError):
            quant.dequantize(p[:1, :-1], 12)
        with self.assertRaises(ValueError):
            quant.dequantize(p[:, ::2], 12)
        with self.assertRaises(TypeError):
            quant.dequantize(p, 1)
        with self.assertRaises(ValueError):
            quant.linear(cp.empty((1, 255), dtype=cp.float32), p, 12)
        with self.assertRaises(TypeError):
            quant.linear(cp.empty((1, 256), dtype=cp.float16), p, 12)
        self.assertEqual(quant.dequantize(p[:0], 12).shape, (0, 256))


if __name__ == '__main__':
    unittest.main()
