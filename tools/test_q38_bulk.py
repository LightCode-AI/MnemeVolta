# SPDX-License-Identifier: Apache-2.0
"""Check opt-in dense prefill against independently masked FP32 attention."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
    import cupy as cp
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    import q38_bulk


def reference(q, k, v, pos, qg, rows):
    """Only sample query rows; every visible key and every head participates."""
    n, kv, _ = k.shape
    heads = 6 * kv
    queries = q[rows].reshape(len(rows), heads, 256)
    future = np.arange(n)[None, :] > (pos + rows)[:, None]
    result = np.empty_like(queries)
    for i in range(kv):
        group = slice(6*i, 6*i + 6)
        s = queries[:, group].reshape(-1, 256) @ k[:, i].astype(np.float32).T / 16.
        s = s.reshape(len(rows), 6, n)
        s = np.where(future[:, None, :], -np.inf, s)
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        y = p.reshape(-1, n) @ v[:, i].astype(np.float32)
        result[:, group] = y.reshape(len(rows), 6, 256)
    gate = qg[rows].reshape(len(rows), heads, 512)[:, :, 256:]
    result *= np.exp(-np.logaddexp(0., -gate))
    return result.reshape(len(rows), -1)


@unittest.skipIf(SKIP is not None, SKIP or '')
class BulkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_prepared_queries_and_ragged_tiles(self):
        rng = np.random.default_rng(38)
        rand = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
        # Both head layouts, short and long reductions, and both query tile
        # boundaries. Use a non-default stream for pack -> GEMM -> epilogue.
        for m, n, kv in ((128, 128, 4), (133, 751, 2), (271, 1377, 4), (529, 8192, 2)):
            with self.subTest(m=m, n=n, kv=kv), cp.cuda.Stream(non_blocking=True):
                pos = n - m
                qg = rand(m, 6 * kv * 512)
                qg[:, 256::512] = -100
                qg[:, 257::512] = 100
                gate = cp.asarray(qg)
                k, v = (cp.asarray(rand(n, kv, 256).astype(np.float16)) for _ in range(2))
                norm = cp.ones(256, cp.float32)
                q = q38_attn.gqa_prepare(gate, cp.asarray(rand(m, kv*256)),
                                         cp.asarray(rand(m, kv*256)), norm, norm, k, v, pos)
                result = q38_bulk.attention(q, k, v, pos, gate)
                self.assertEqual(result.shape, (m, 6 * kv * 256))
                self.assertEqual(result.dtype, cp.float32)
                self.assertTrue(result.flags.c_contiguous)
                rows = np.array([i for i in (0, 1, 63, 127, 255, 256, 511, 512, m-1) if i < m])
                got = result.get()[rows]
                expected = reference(q.get(), k.get(), v.get(), pos, qg, rows)
                np.testing.assert_allclose(got, expected, atol=1e-3, rtol=2e-3)
                self.assertLess(np.linalg.norm(got - expected) / np.linalg.norm(expected), 8e-4)

    def test_full_softmax_stats_and_weights(self):
        rng = np.random.default_rng(15)
        rows = 12 * 7
        logits = rng.standard_normal((rows, 4096), dtype=np.float32)
        logits[:16] *= 64
        logits[16:32] = 0
        scores = cp.asarray(logits)
        prior = cp.zeros((rows, 4), cp.float32)
        prior[:, 0] = cp.asarray(rng.uniform(-8, 8, rows).astype(np.float32))
        prior[:, 1] = cp.asarray(rng.uniform(1, 128, rows).astype(np.float32))
        kernels = q38_bulk._kernels()
        for first, name in ((True, 'full_first'), (False, 'full_next')):
            with self.subTest(first=first):
                stats, ref = prior.copy(), prior.copy()
                weights = cp.full(scores.shape, cp.nan, cp.float16)
                expected = cp.empty_like(weights)
                kernels[4096]((6, 7, 2), (256,), (scores, expected, ref, np.int32(4096),
                                                  np.int32(4096), np.int32(4095), np.int32(first)))
                kernels[name]((rows,), (256,), (scores, weights, stats))
                cp.testing.assert_array_equal(stats.view(cp.uint32), ref.view(cp.uint32))
                cp.testing.assert_array_equal(weights.view(cp.uint16), expected.view(cp.uint16))

    def test_full_softmax_dispatch_and_output_bits(self):
        rng = np.random.default_rng(17)
        # (kv heads, pos, queries, full first tiles, full continuation tiles).
        # At pos=7679 only the second group (begin=512) sees key 8191 from
        # its first row. At pos=8190 even a nonfinal full tile needs masking.
        cases = ((2, 3968, 128, 0, 0), (2, 4095, 128, 1, 0), (4, 4096, 128, 0, 0),
                 (2, 7679, 529, 2, 1), (2, 8190, 128, 1, 0), (2, 8192, 128, 1, 1),
                 (2, 16256, 128, 1, 2))
        for kv, pos, m, nfirst, nnext in cases:
            with self.subTest(kv=kv, pos=pos, m=m), cp.cuda.Stream(non_blocking=True):
                q = cp.asarray(rng.standard_normal((m, 6*kv*256), dtype=np.float32))
                gate = cp.asarray(rng.standard_normal((m, 6*kv*512), dtype=np.float32))
                shape = (pos + m, kv, 256)
                k, v = (cp.asarray(rng.standard_normal(shape, dtype=np.float32).astype(np.float16))
                        for _ in range(2))
                kernels = q38_bulk._kernels()
                first = Mock(wraps=kernels['full_first'])
                onward = Mock(wraps=kernels['full_next'])
                with patch.dict(kernels, full_first=first, full_next=onward):
                    with patch.object(q38_bulk, 'FULL_SOFTMAX', False):
                        expected = q38_bulk.attention(q, k, v, pos, gate)
                    first.assert_not_called()
                    onward.assert_not_called()
                    with patch.object(q38_bulk, 'FULL_SOFTMAX', True):
                        got = q38_bulk.attention(q, k, v, pos, gate)
                self.assertEqual((first.call_count, onward.call_count), (nfirst, nnext))
                cp.testing.assert_array_equal(got.view(cp.uint32), expected.view(cp.uint32))

    def test_running_max_and_fully_masked_last_tile(self):
        # Some rows cannot see any key in tile three. Others see one or two
        # new record logits. Even the first record would overflow naive expf.
        m, n = 131, 8199
        pos = n - m
        q = cp.zeros((m, 12 * 256), cp.float32)
        q[:, ::256] = 16
        qg = cp.zeros((m, 12 * 512), cp.float32)
        k = cp.zeros((n, 2, 256), cp.float16)
        v = cp.zeros_like(k)
        loc = np.array([31, 8190, 8192, 8198])
        logits = np.array([90., 91., 93., 94.])
        values = np.array([-3., 2., -1., 4.])
        for i, score, value in zip(loc, logits, values):
            k[int(i), :, 0] = score
            v[int(i)] = value
        with patch.object(q38_bulk, 'FULL_SOFTMAX', True):
            got = q38_bulk.attention(q, k, v, pos, qg).get()
        # Non-record keys have zero values and negligible mass (<1e-34).
        p = np.exp(logits - logits.max()) * (loc <= pos + np.arange(m)[:, None])
        expected = .5 * (p @ values) / p.sum(axis=1)
        np.testing.assert_allclose(got, np.broadcast_to(expected[:, None], got.shape), atol=7e-4)

    def test_full_chunk_and_deep_cache(self):
        for m, n in ((2048, 32768), (128, 131072)):
            with self.subTest(m=m, n=n):
                q = cp.zeros((m, 12 * 256), cp.float32)
                qg = cp.zeros((m, 12 * 512), cp.float32)
                k = cp.zeros((n, 2, 256), cp.float16)
                v = cp.zeros_like(k)
                v[-m:] = 1
                got = q38_bulk.attention(q, k, v, n-m, qg).get()
                t = np.arange(1, m+1)
                expected = .5 * t / (n-m + t)
                np.testing.assert_allclose(got, np.broadcast_to(expected[:, None], got.shape),
                                           atol=1e-9, rtol=3e-6)

    def test_inputs(self):
        q = cp.empty((128, 3072), cp.float32)
        qg = cp.empty((128, 6144), cp.float32)
        k = cp.empty((256, 2, 256), cp.float16)
        with self.assertRaises(TypeError):
            q38_bulk.attention(q, k, k.astype(cp.float32), 128, qg)
        for args in ((q, k, k, 127, qg), (q, k, k[:-1], 128, qg),
                     (q, k, k, 128, qg[:, ::-1]), (q[:, ::2], k, k, 128, qg),
                     (q[:0], k, k, 256, qg[:0])):
            with self.assertRaises(ValueError):
                q38_bulk.attention(*args)


if __name__ == '__main__':
    unittest.main()
