# SPDX-License-Identifier: Apache-2.0
"""Check that Seal4's shared 512-row prefix preserves chronological semantics."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import cupy as cp
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_bulk
    import q38_seal


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealBatchScheduleTests(unittest.TestCase):
    def test_shared_tiles_and_private_remainders(self):
        # Simulate tile dispatch on the CPU, asserting live scratch lifetime,
        # per-band online state independence, and no unsealed prefix reads.
        for pos in (8192 + 240, 8192 + 241, 8192 + 240 - 129, 16384 + 11, 262144 - 512):
            with self.subTest(pos=pos):
                self.check_schedule(pos)

    def check_schedule(self, pos):
        sealed = q38_seal._boundary(pos - 1)
        shared = sealed // 4096 * 4096
        layer = object.__new__(q38_seal.SealGQA)
        layer.pos, layer._kv = pos, 2
        events, dispatched, merges, packed = [], [], [], {}
        current = None

        def gather(first, until, boundary, scratch):
            nonlocal current
            self.assertEqual(scratch.shape, (2, 4096, 2, 256))
            self.assertLessEqual(first, until)
            self.assertLessEqual(until - first, 4096)
            self.assertLessEqual(until, boundary)
            current = (first, until)
            events.append(('gather', layer.pos, first, until))
            return current, current

        def append(new):
            self.assertEqual(int(new[0, 0]), layer.pos)
            events.append(('append', layer.pos))
            return q38_seal._boundary(layer.pos + 127)

        def finish(q, qg, first, common, last, scratch, partial, stats):
            self.assertEqual(first, common)
            self.assertEqual(first, q38_seal._boundary(layer.pos))
            self.assertEqual(last, q38_seal._boundary(layer.pos + 127))
            self.assertTrue(np.all(stats == layer.pos - pos))
            events.append(('finish', layer.pos))
            layer.pos += 128
            return np.broadcast_to(q, (128, 3072))

        class Tiles:
            def __init__(self, rows, length):
                self.packed = np.empty(1)
                self.stats = np.empty(1)
                self.partial = None
                self.kernels = {'merge_prefix': self.merge}

            def pack(self, grid, q):
                band = int(q[0, 0]) - pos
                self.packed[:] = band
                packed[band] = id(self.stats)

            def tile(self, grid, k, v, offset, width, relative, first):
                band = int(self.packed[0])
                assert id(self.stats) == packed[band]
                assert k is current and v is current and width == k[1] - k[0]
                assert offset == 0 and relative == width - 1 and first == (k[0] == 0)
                dispatched.append((band, *k))

            def merge(self, grid, threads, args):
                _, stat, partial, scan_stats, first, last = args
                band = int(self.packed[0])
                merges.append((band, *current, bool(first), bool(last)))
                assert stat is self.stats
                if last:
                    scan_stats.fill(band)

        coords = np.arange(pos, pos + 512)[:, None]
        layer._prepare = lambda qg, k, v, qn, kn, p, axes: (qg, axes)
        layer._gather, layer._append, layer._finish_band = gather, append, finish
        bulk = SimpleNamespace(_KEYS=4096, _Tiles=Tiles)
        with patch.object(q38_seal, 'cp', np), patch.object(q38_seal, '_EARLY_CODEC', False):
            got = layer._forward_512(bulk, shared, sealed, coords, coords, coords, None, None, coords)
        np.testing.assert_array_equal(got, np.broadcast_to(coords, (512, 3072)))
        self.assertEqual(layer.pos, pos + 512)
        shared_tiles = [(a, a + 4096) for a in range(0, shared, 4096)]
        expected = [('gather', pos, *tile) for tile in shared_tiles]
        for band in range(0, 512, 128):
            p = pos + band
            common = q38_seal._boundary(p)
            want = [(a, min(a + 4096, common)) for a in range(0, common, 4096)]
            self.assertEqual([(a, b) for n, a, b in dispatched if n == band], want)
            self.assertEqual([(a, b, first, last) for n, a, b, first, last in merges if n == band],
                             [(a, b, a == 0, b == common) for a, b in want])
            expected += [('append', p)] + [('gather', p, *tile) for tile in want[len(shared_tiles):]]
            expected += [('finish', p)]
        self.assertEqual(events, expected)
        if pos == 262144 - 512:
            self.assertEqual(sum(e[0] == 'gather' for e in events), 67)
            self.assertEqual(len(dispatched), 256)


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealBatchGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_512_matches_serial_and_continues_through_raw_wrap(self):
        rng = np.random.default_rng(380512)
        # At pos 8432 the next query needs the block ending at 8192,
        # but that block wasn't sealed before the call. At pos 8433 it
        # is safe to reuse the second tile. Both batches wrap the raw ring.
        for pos, suffix_reuse, shards, early in ((8432, False, 1, False), (8433, True, 2, False),
                                                (641, True, 2, True), (8433, True, 2, True)):
            with self.subTest(pos=pos, suffix_reuse=suffix_reuse, shards=shards, early=early), cp.cuda.Stream(non_blocking=True):
                kv, m = 4 // shards, 512
                end = pos + m + 1
                qg, k, v = [cp.asarray(rng.standard_normal((m + 1, kv * width), dtype=np.float32))
                            for width in (3072, 256, 256)]
                norms = (cp.ones(256, cp.float32), cp.ones(256, cp.float32))
                coords = cp.asarray(rng.integers(0, end, (m + 1, 3), dtype=np.int32))
                base, batch = [q38_seal.SealGQA(end, shards) for _ in range(2)]
                # Seed real ring data, including the last raw block that
                # will be sealed by the first append. Make older tiles visibly
                # nonzero without encoding hundreds of expensive blocks.
                raw = rng.standard_normal(base._raw.shape, dtype=np.float32).astype(np.float16)
                for layer in (base, batch):
                    for a in (layer._codes, layer._scales, layer._means):
                        a.fill(0)
                    layer._means[1, 128 // 16 * kv:8192 // 16 * kv, 64:] = np.float16(.125)
                    layer._raw[...] = cp.asarray(raw)
                    layer.pos = pos
                with patch.object(q38_seal, '_BULK', True), patch.object(q38_seal, '_EARLY_CODEC', False), patch.object(
                        q38_seal, '_SUFFIX_REUSE', suffix_reuse), patch.object(q38_bulk, 'FULL_SOFTMAX', True):
                    args = qg[:m], k[:m], v[:m], *norms, coords[:m]
                    with patch.object(q38_seal, '_BATCH_PREFIX', False):
                        want = base.forward(*args).get()
                    with patch.object(q38_seal, '_BATCH_PREFIX', True), patch.object(q38_seal, '_EARLY_CODEC', early), patch.object(
                            batch, '_gather', wraps=batch._gather) as gather:
                        got = batch.forward(*args).get()
                    threshold = q38_seal._boundary(pos - 1) // 4096 * 4096
                    ranges = [(a, b) for a, b, _, _ in (c.args for c in gather.call_args_list)]
                    for a in range(0, threshold, 4096):
                        self.assertEqual(ranges.count((a, a + 4096)), 1)
                    self.assertTrue(all(len(call.args[3][0]) <= 4096 for call in gather.call_args_list))
                    self.assertEqual(batch.pos, pos + m)
                    # FP16 GEMM precision is shared by both paths. Allow tiny
                    # FP32 variation if cuBLAS selects different aligned kernels.
                    np.testing.assert_allclose(got, want, atol=2e-6, rtol=2e-5)
                    for field in ('_raw', '_codes', '_scales', '_means'):
                        # Packed mean nibbles can look like FP16 NaNs; compare bits.
                        np.testing.assert_array_equal(getattr(batch, field).get().view(np.uint8),
                                                      getattr(base, field).get().view(np.uint8))
                    tail = qg[m:], k[m:], v[m:], *norms, coords[m:]
                    np.testing.assert_array_equal(batch.forward(*tail).get(), base.forward(*tail).get())
                    self.assertEqual(batch.pos, end)


if __name__ == '__main__':
    unittest.main()
