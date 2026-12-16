# SPDX-License-Identifier: Apache-2.0
"""Run `python tools/test_q38_verify_dot.py -v` with CuPy and CUDA."""

from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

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
        import q38_quant as quant
        import q38_vector as vector
        import q38_verify_dot as verify


_TYPES = (12, 13, 14, 23, 1, 8, 20)
_ROWS = (2, 3, 4, 6)


def _fixture(qtype, k, n=19):
    rng = np.random.default_rng(3800 + k + qtype)
    x = rng.standard_normal((6, k), dtype=np.float32)
    x[1, ::3] *= 128
    x[2, :32] = -0.0
    x[3, 1::2] *= 0.0001
    x[4] = -x[1]
    x[5, ::2] *= 4096
    if qtype == 1:
        return x, rng.standard_normal((n, k)).astype(np.float16)
    values, size = quant._FORMATS[qtype]
    raw = rng.integers(0, 256, (n, k // values, size), dtype=np.uint8)
    offset = 208 if qtype == 14 else 0
    count = 2 if qtype in (12, 13) else 1
    scales = rng.uniform(-0.0005, 0.0005, (*raw.shape[:2], count)).astype(np.float16)
    raw[:, :, offset:offset + 2 * count] = scales.view(np.uint8)
    return x, raw.reshape(n, -1)


def _reference(x, p, qtype):
    with patch.object(quant, 'VECTOR', True), patch.object(vector, 'DP4A', False):
        rows = [quant.linear(x[t:t + 1], p, qtype) for t in range(x.shape[0])]
    return np.concatenate([row.get() for row in rows])


def _upload(a, offset):
    if not offset:
        return cp.asarray(a)
    out = cp.empty(a.size + 1, a.dtype)[1:].reshape(a.shape)
    out.set(a)
    return out


@unittest.skipIf(bool(_skip), _skip)
class VerifyDotTests(unittest.TestCase):
    def check_bits(self, y, ref):
        self.assertEqual(y.shape, ref.shape)
        self.assertEqual(y.dtype, cp.float32)
        self.assertTrue(y.flags.c_contiguous)
        self.assertTrue(np.isfinite(ref).all())
        np.testing.assert_array_equal(y.get().view(np.uint32), ref.view(np.uint32))

    def test_bitwise(self):
        # Tail warps, odd block counts, misaligned contiguous views, TP2 and
        # full FFN widths. No GGUF, independent of runtime decode flags.
        with cp.cuda.Stream(non_blocking=True):
            for qtype in _TYPES:
                short = (1, 97) if qtype == 1 else (32, 96) if qtype in (8, 20) else (256, 768)
                for k in (*short, 3072, 5120, 6144, 8704, 17408):
                    with self.subTest(qtype=qtype, k=k):
                        x, p = (_upload(a, k == short[1]) for a in _fixture(qtype, k))
                        ref = _reference(x, p, qtype)
                        with patch.object(quant, 'VECTOR', False), patch.object(vector, 'DP4A', True):
                            self.check_bits(verify.linear(x[:4], p, qtype), ref[:4])
                            for rows in _ROWS:
                                with self.subTest(rows=rows):
                                    self.check_bits(verify.linear_rows(x[:rows], p, qtype), ref[:rows])

    def test_paired_channels_and_tail(self):
        # A four-channel tile, a pair, and a one-channel odd tail.
        # Three superblocks also alternate the Q6_K header alignment by row.
        with cp.cuda.Stream(non_blocking=True):
            for qtype in vector._ALIGN:
                with self.subTest(qtype=qtype):
                    x, p = (_upload(a, True) for a in _fixture(qtype, 768, n=4101))
                    ref = _reference(x, p, qtype)
                    self.check_bits(verify.linear_rows(x, p, qtype), ref)
                    self.check_bits(verify.linear_rows(x, p[:-1], qtype), ref[:, :-1])
                    self.check_bits(verify.linear_rows(x, p[:-3], qtype), ref[:, :-3])
                    self.check_bits(verify._linear(x, p[:-1], qtype, single_channel=True),
                                    ref[:, :-1])

    def test_scalar_six_row_plans(self):
        # Include unaligned byte views: their scale loads cannot use half*,
        # and should fall back to the original byte-addressed projection.
        with cp.cuda.Stream(non_blocking=True):
            for qtype, n, k in verify._SCALAR6:
                with self.subTest(qtype=qtype, n=n, k=k):
                    src, weights = _fixture(qtype, k, n)
                    x, p = cp.asarray(src), cp.asarray(weights)
                    ref = _reference(x, p, qtype)
                    self.check_bits(verify.linear_rows(x, p, qtype), ref)
                    if qtype != 1:
                        self.check_bits(verify.linear_rows(x, _upload(weights, 1), qtype), ref)
                    self.check_bits(verify.linear_rows(x, p[:-1], qtype), ref[:, :-1])

    def test_short_geometry_replay(self):
        # Exercise the actual dispatch, including both full vocabulary shards.
        # Build the Q6_K head from a repeated collection of valid blocks to
        # avoid a 500 MiB CPU fixture. Distinct x rows and a changed last row
        # of weights expose errors in token indexing and grid coverage.
        with patch.object(verify, '_USE_SHORT', True):
            for rows, qtype, n, k in verify._SHORT:
                with (self.subTest(rows=rows, qtype=qtype, n=n, k=k),
                      cp.cuda.Stream(non_blocking=True) as stream):
                    src, raw = _fixture(qtype, k, min(n, 512))
                    x = cp.asarray(src[:rows], blocking=True)
                    p = cp.tile(cp.asarray(raw, blocking=True), ((n + 511)//512, 1))[:n]
                    p[-1] = p[3]
                    pool = cp.cuda.MemoryPool()
                    with cp.cuda.using_allocator(pool.malloc):
                        verify.linear_rows(x, p, qtype)
                        stream.synchronize()
                        stream.begin_capture()
                        try:
                            y = verify.linear_rows(x, p, qtype)
                        finally:
                            graph = stream.end_capture()
                    for data in (src[:rows], -src[:rows][::-1]):
                        x.set(np.ascontiguousarray(data))
                        y.fill(cp.nan)
                        graph.launch(stream)
                        self.check_bits(y, _reference(x, p, qtype))
                    self.check_bits(verify.linear_rows(x, p[:-1], qtype),
                                    _reference(x, p[:-1], qtype))
                    del graph, pool, p, y

    def test_specialized_six_row_replay(self):
        shapes = [*verify._QK6, *((23, n, k) for n, k in verify._IQ6)]
        for qtype, n, k in shapes:
            with (self.subTest(qtype=qtype, n=n, k=k),
                  cp.cuda.Stream(non_blocking=True) as stream, patch.object(verify, '_USE_SIX', True)):
                src, weights = _fixture(qtype, k, n)
                x, p = cp.asarray(src), cp.asarray(weights)
                pool = cp.cuda.MemoryPool()
                with cp.cuda.using_allocator(pool.malloc):
                    verify.linear_rows(x, p, qtype)
                    stream.synchronize()
                    stream.begin_capture()
                    try:
                        out = verify.linear_rows(x, p, qtype)
                    finally:
                        graph = stream.end_capture()
                for data in (src, -src[::-1], np.zeros_like(src)):
                    x.set(np.ascontiguousarray(data))
                    out.fill(cp.nan)
                    graph.launch(stream)
                    self.check_bits(out, _reference(x, p, qtype))
                del graph, out, pool

    def test_graph_replay(self):
        for qtype, rows in product(_TYPES, _ROWS):
            with self.subTest(qtype=qtype, rows=rows), cp.cuda.Stream(non_blocking=True) as stream:
                n = 4100 if rows == 6 and qtype in vector._ALIGN else 37
                src, raw = _fixture(qtype, 5120, n=n)
                src = src[:rows]
                x, p = cp.asarray(src), cp.asarray(raw)
                pool = cp.cuda.MemoryPool()
                with cp.cuda.using_allocator(pool.malloc):
                    verify.linear_rows(x, p, qtype)
                    stream.synchronize()
                    stream.begin_capture()
                    y = verify.linear_rows(x, p, qtype)
                    graph = stream.end_capture()
                for data in (src, -src[::-1], np.zeros_like(src)):
                    x.set(np.ascontiguousarray(data))
                    graph.launch(stream)
                    self.check_bits(y, _reference(x, p, qtype))

    def test_contract(self):
        p = cp.zeros((3, 144), cp.uint8)
        x = cp.zeros((7, 256), cp.float32)
        for rows in (0, 1, 2, 3, 5, 6, 7):
            with self.assertRaises(ValueError):
                verify.linear(x[:rows], p, 12)
        for rows in (0, 1, 5, 7):
            with self.assertRaises(ValueError):
                verify.linear_rows(x[:rows], p, 12)
        for fn, rows in [(verify.linear, 4)] + [(verify.linear_rows, r) for r in _ROWS]:
            a = x[:rows]
            for bad in (a.ravel(), a[:, ::-1], cp.zeros((rows, 255), cp.float32)):
                with self.assertRaises(ValueError):
                    fn(bad, p, 12)
            with self.assertRaises(ValueError):
                fn(a, p[:1, :-1], 12)
            with self.assertRaises(ValueError):
                fn(a, p, 999)
            with self.assertRaises(TypeError):
                fn(a.astype(cp.float16), p, 12)
            with self.assertRaises(TypeError):
                fn(a, p, 1)
            self.assertEqual(fn(a, p[:0], 12).shape, (rows, 0))
            self.check_bits(fn(a[:, :0], p[:, :0], 12), np.zeros((rows, 3), np.float32))


if __name__ == '__main__':
    unittest.main()
