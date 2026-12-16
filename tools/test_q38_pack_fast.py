# SPDX-License-Identifier: Apache-2.0
"""Run `python tools/test_q38_pack_fast.py -v` with CuPy and CUDA."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    _skip = str(exc)
else:
    try:
        _skip = '' if cp.cuda.runtime.getDeviceCount() else 'no CUDA device'
    except (cp.cuda.runtime.CUDARuntimeError, OSError) as exc:
        _skip = str(exc)
    if not _skip:
        import q38_pack_fast as fast
        import q38_quant as quant
        import q38_vector as vector


def _fixture(q, n, k):
    rng = np.random.default_rng(q + n + k)
    raw = rng.integers(0, 256, (n, k // 256, quant._FORMATS[q][1]), dtype=np.uint8)
    width = 1 if q == 23 else 2
    scales = rng.uniform(-0.001, 0.001, (*raw.shape[:2], width)).astype(np.float16)
    raw[:, :, :2*width] = scales.view(np.uint8)
    x = rng.standard_normal((1, k), dtype=np.float32)
    x[:, :32] = 0
    return raw.reshape(n, -1), x


@unittest.skipIf(bool(_skip), _skip)
class PackFastTests(unittest.TestCase):
    def _same(self, y, ref):
        self.assertEqual(y.shape, ref.shape)
        self.assertEqual(y.dtype, cp.float32)
        self.assertTrue(y.flags.c_contiguous)
        np.testing.assert_array_equal(y.get().view(np.uint32), ref.get().view(np.uint32))

    def test_layouts(self):
        self.assertFalse(vector.DP4A)
        for q in fast._TYPES:
            for n, k in ((7, 256), (8, 768), (9, 512), (18, 3072), (18, 5120), (18, 8704)):
                raw, x = _fixture(q, n, k)
                p, v = cp.asarray(raw), cp.asarray(x)
                expected = vector.linear(v, p, q)
                for mode in fast._MODES:
                    with self.subTest(q=q, n=n, k=k, mode=mode):
                        cache = fast._Cache()
                        if n % int(mode[1]) or (mode[0] == 'P' and k % 512):
                            with self.assertRaises(ValueError):
                                cache._add(p, q, mode)
                            continue
                        cache._add(p, q, mode)
                        self.assertEqual(cache.nbytes, fast._cost(q, n, k, mode))
                        self._same(cache.linear(v, p, q), expected)
                np.testing.assert_array_equal(p.get(), raw)

    def test_budget_and_identity(self):
        q, n, k = 13, 512, 5120
        raw, x = _fixture(q, n, k)
        p, v = cp.asarray(raw), cp.asarray(x)
        p2 = p.copy()
        mode, _ = fast._policy(q, n, k)
        size = fast._cost(q, n, k, mode)
        with self.assertRaises(ValueError):
            fast.prepare([], -1)
        for budget in (0, size - 1):
            cache = fast.prepare([(p, q)], budget)
            self.assertEqual(cache.nbytes, 0)
            self.assertIsNone(cache.linear(v, p, q))
        for budget in (size, 2 * size - 1, 2 * size):
            pairs = [(p, q), (p[:], q), (p2, q), (p, 14), (p, 1), (p[:0], q)]
            cache = fast.prepare(iter(pairs), budget)
            self.assertEqual(cache.nbytes, (budget // size) * size)
            self._same(cache.linear(v, p[:], q), vector.linear(v, p, q))
            self.assertEqual(cache.linear(v, p2, q) is None, budget < 2 * size)
            self.assertIsNone(cache.linear(v, p[:1], q))
            self.assertIsNone(cache.linear(v, p, 12))  # a different supported type
            self.assertIsNone(cache.linear(v, p, 14))
            self.assertIsNone(cache.linear(cp.zeros((2, k), cp.float32), p, q))
            self.assertIsNone(cache.linear(cp.zeros(k + 1, cp.float32)[1:].reshape(1, k), p, q))

    def test_unmeasured_shape_is_not_cached(self):
        raw, x = _fixture(23, 18, 5120)
        p = cp.asarray(raw)
        cache = fast.prepare([(p, 23)], 2 << 30)
        self.assertEqual(cache.nbytes, 0)
        self.assertIsNone(cache.linear(cp.asarray(x), p, 23))

    def test_graph_replay(self):
        q, n, k = 23, 5120, 3072
        raw, x = _fixture(q, n, k)
        with cp.cuda.Stream(non_blocking=True):
            p = cp.asarray(raw, blocking=True)
            cache = fast.prepare([(p, q)], 2 << 30)
            self.assertGreater(cache.nbytes, 0)
        with cp.cuda.Stream(non_blocking=True) as stream:
            v = cp.asarray(x)
            cache.linear(v, p, q)
            stream.synchronize()
            stream.begin_capture()
            out = cache.linear(v, p, q)
            graph = stream.end_capture()
            for src in (x, -x, np.zeros_like(x)):
                v.set(src)
                graph.launch(stream)
                self._same(out, vector.linear(v, p, q))


if __name__ == '__main__':
    unittest.main()
