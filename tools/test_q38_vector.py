# SPDX-License-Identifier: Apache-2.0
"""Run `python tools/test_q38_vector.py -v` with CuPy, CUDA and gguf."""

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
        import q38_vector as vector


def _fixture(qtype, k, n=19):
    rng = np.random.default_rng(qtype + k)
    kind = gguf.GGMLQuantizationType(qtype)
    values, size = gguf.GGML_QUANT_SIZES[kind]
    raw = rng.integers(0, 256, (n, k // values, size), dtype=np.uint8)
    offset = 208 if qtype == 14 else 0
    count = 2 if qtype in (12, 13) else 1
    scales = rng.uniform(-0.0005, 0.0005, (*raw.shape[:2], count)).astype(np.float16)
    raw[:, :, offset:offset + 2 * count] = scales.view(np.uint8)
    raw = raw.reshape(n, -1)
    x = rng.standard_normal((1, k), dtype=np.float32)
    x[:, :32] = 0.0  # all-zero groups must not divide by zero
    return raw, gguf.quants.dequantize(raw, kind), x


def _q8(x):
    groups = x.reshape(-1, 32)
    d = np.max(np.abs(groups), axis=1, keepdims=True) * np.float32(1 / 127)
    q = np.rint(np.divide(groups, d, out=np.zeros_like(groups), where=d != 0))
    return (q * d).reshape(x.shape)


@unittest.skipIf(bool(_skip), _skip)
class VectorTests(unittest.TestCase):
    def test_formats(self):
        # Odd row and block counts, TP2 widths, and full-width projections.
        for qtype in (12, 13, 14, 23):
            for k in (256, 768, 3072, 5120, 6144, 8704, 17408):
                with self.subTest(qtype=qtype, k=k), cp.cuda.Stream(non_blocking=True):
                    raw, w, x = _fixture(qtype, k)
                    if k == 768:
                        p = cp.empty(raw.size + 1, cp.uint8)[1:].reshape(raw.shape)
                        v = cp.empty(k + 1, cp.float32)[1:].reshape(x.shape)
                        p.set(raw)
                        v.set(x)
                    else:
                        p, v = cp.asarray(raw), cp.asarray(x)
                    ref = x.astype(np.float64) @ w.T
                    for integer in (False, True):
                        with self.subTest(dp4a=integer), patch.object(vector, 'DP4A', integer):
                            y = vector.linear(v, p, qtype)
                            self.assertEqual(y.shape, (1, len(raw)))
                            self.assertEqual(y.dtype, cp.float32)
                            self.assertTrue(y.flags.c_contiguous)
                            got = y.get()
                            expected = _q8(x).astype(np.float64) @ w.T if integer else ref
                            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=6e-5)
                            if integer:
                                # This also bounds activation loss for this fixture only.
                                self.assertLess(np.linalg.norm(got - ref), 0.03 * np.linalg.norm(ref))

    def test_graph_replay(self):
        raw, w, x = _fixture(23, 5120)
        for integer in (False, True):
            pool = cp.cuda.MemoryPool()
            with (self.subTest(dp4a=integer), patch.object(vector, 'DP4A', integer),
                  cp.cuda.Stream(non_blocking=True) as stream, cp.cuda.using_allocator(pool.malloc)):
                v, p = cp.asarray(x), cp.asarray(raw)
                vector.linear(v, p, 23)
                stream.synchronize()
                stream.begin_capture()
                y = vector.linear(v, p, 23)
                graph = stream.end_capture()
                for src in (x, -x):
                    v.set(src)
                    graph.launch(stream)
                    expected = (_q8(src) if integer else src).astype(np.float64) @ w.T
                    np.testing.assert_allclose(y.get(), expected, rtol=1e-5, atol=6e-5)

    def test_checks_and_empty(self):
        p = cp.zeros((3, 144), cp.uint8)
        v = cp.zeros((1, 256), cp.float32)
        for bad in (v[:, :255], cp.zeros((2, 256), cp.float32), v.ravel()):
            with self.assertRaises(ValueError):
                vector.linear(bad, p, 12)
        for qtype in (1, 8, 20, 999):
            with self.assertRaises(ValueError):
                vector.linear(v, p, qtype)
        with self.assertRaises(ValueError):
            vector.linear(v, p[:1, :-1], 12)
        with self.assertRaises(TypeError):
            vector.linear(v.astype(cp.float16), p, 12)
        self.assertEqual(vector.linear(v, p[:0], 12).shape, (1, 0))
        np.testing.assert_array_equal(vector.linear(v[:, :0], p[:, :0], 12).get(), 0)


if __name__ == '__main__':
    unittest.main()
