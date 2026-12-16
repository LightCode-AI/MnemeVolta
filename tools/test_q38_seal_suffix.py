# SPDX-License-Identifier: Apache-2.0
"""Check the fused Seal4 suffix schedule and bitwise equivalence to eager scans."""

from pathlib import Path
import sys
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
    import q38_attn
    import q38_seal
    import q38_seal_suffix as suffix


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealSuffixScheduleTests(unittest.TestCase):
    def test_gate_matches_original_dispatch(self):
        boundary = q38_seal._boundary
        for shards in (1, 2):
            heads = 24 // shards
            batch = 3 if shards == 1 else 2
            for pos in (*range(256, 640), *range(8192 + 240, 8192 + 256), 262144 - 128):
                common, last = boundary(pos), boundary(pos + 127)
                if common == last:
                    continue
                start = 0
                any_prefill = False
                while start < 128:
                    cutoff = boundary(pos + start)
                    stop = min(128, cutoff + 256 - pos)
                    m = stop - start
                    width = pos + stop - common
                    local = pos + start - common
                    warps = m * heads
                    any_prefill |= (m >= 16 and warps >= batch * 768 and warps % (4 * batch) == 0
                                    and min(width, local + m) >= 256)
                    start = stop
                self.assertEqual(suffix._uses_prefill(pos, common, common, heads), any_prefill, (pos, shards))
                self.assertEqual(any_prefill, shards == 1 and 257 <= pos <= 288, (pos, shards))

    def test_two_disjoint_gathers_and_one_scan(self):
        pos, shards = 399, 2  # Max width (383) and decoded span (128).
        common, last = [q38_seal._boundary(p) for p in (pos, pos + 127)]
        q = np.empty((128, 3072), np.float32)
        partial = np.empty((128 * 12, 1, 256), np.float32)
        stats = np.empty((128 * 12, 1, 2), np.float32)
        scratch = np.empty((2, 511, 2, 256), np.float16)
        events = []

        def gather(start, stop, cutoff, buf):
            events.append((start, stop, cutoff))
            return buf[0, :stop-start], buf[1, :stop-start]

        def launch(grid, threads, args):
            self.assertEqual(grid, (384,))
            self.assertEqual(threads, (128,))
            self.assertIs(args[0], q)
            self.assertIs(args[5], partial)
            self.assertIs(args[6], stats)
            self.assertEqual(args[7:], (pos, common))
            for actual, expected in zip(args[1:5], (*scratch[:, :383], *scratch[:, 383:])):
                self.assertTrue(actual.flags.c_contiguous)
                self.assertTrue(np.shares_memory(actual, expected))
                self.assertEqual(actual.shape, expected.shape)
            events.append('launch')

        with patch.object(suffix, '_ENABLED', True), patch.object(suffix, '_kernel', return_value=launch):
            self.assertTrue(suffix.try_scan(gather, q, pos, common, common, last, scratch, partial, stats, shards))
        self.assertEqual(events, [(common, pos + 128, common), (common, last, last), 'launch'])

    def test_fallback_has_no_side_effects(self):
        for enabled, m, pos, first, splits, capacity, shards in (
            (False, 128, 399, 144, 1, 511, 2),  # Disabled.
            (True, 127, 399, 144, 1, 511, 2),   # Short append.
            (True, 128, 399, 0, 1, 511, 2),     # Prefix not scanned.
            (True, 128, 256, 128, 1, 511, 2),   # Boundary unchanged.
            (True, 128, 399, 144, 2, 511, 2),   # Split state.
            (True, 128, 399, 144, 1, 510, 2),   # No room for both views.
            (True, 128, 288, 128, 1, 511, 1),   # Original uses gqa_prefill.
        ):
            common, last = [q38_seal._boundary(p) for p in (pos, pos + m - 1)]
            with self.subTest(enabled=enabled, m=m, pos=pos, first=first, splits=splits,
                              capacity=capacity, shards=shards), patch.object(
                                  suffix, '_ENABLED', enabled), patch.object(suffix, '_kernel') as kernel:
                gather = self.fail
                self.assertFalse(suffix.try_scan(gather, range(m), pos, first, common, last,
                                                 np.empty((2, capacity)), np.empty((0, splits)), None, shards))
                kernel.assert_not_called()


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealSuffixGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_bitwise_eager(self):
        cases = ((288, 1, False),  # TP1's first band needs gqa_prefill.
                 (289, 1, True),   # First band is one row below the prefill threshold.
                 (257, 2, True),   # TP2 can fuse a 127-row first band.
                 (384, 1, True),   # Eight exact 16-row bands.
                 (8463, 2, True))  # Nine bands, 8K prefix plus tail, wrapped raw ring.
        rng = np.random.default_rng(38128)
        for pos, shards, fused in cases:
            with self.subTest(pos=pos, shards=shards), cp.cuda.Stream(non_blocking=True):
                kv = 4 // shards
                qg, k, v = [cp.asarray(rng.standard_normal((128, kv * width), dtype=np.float32))
                            for width in (3072, 256, 256)]
                norm = cp.ones(256, cp.float32)
                eager, actual = [q38_seal.SealGQA(pos + 128, shards) for _ in range(2)]
                raw = cp.asarray(rng.standard_normal(eager._raw.shape, dtype=np.float32).astype(np.float16))
                for layer in (eager, actual):
                    for arr in (layer._codes, layer._scales, layer._means):
                        arr.fill(0)
                    layer._means[1, 128 // 16 * kv:, 64:] = np.float16(.125)
                    layer._raw[...] = raw
                    layer.pos = pos

                def run(layer, enabled):
                    with patch.object(q38_seal, '_SUFFIX_FUSED', enabled), patch.object(suffix, '_ENABLED', enabled), patch.object(
                            layer, '_gather', wraps=layer._gather) as gather, patch.object(
                            q38_attn, 'gqa_scan', wraps=q38_attn.gqa_scan) as scan, patch.object(
                            q38_attn, 'gqa_finish', wraps=q38_attn.gqa_finish) as finish, patch.object(
                            suffix, '_kernel', wraps=suffix._kernel) as kernel:
                        got = layer.forward(qg, k, v, norm, norm).get()
                    finish.assert_called_once()
                    partial, stats, _ = finish.call_args.args
                    windows = [c.args[:3] for c in gather.call_args_list]
                    return (got, partial.get(), stats.get()), windows, scan.call_count, kernel.call_count

                with patch.object(q38_seal, '_BULK', False), patch.object(q38_seal, '_SUFFIX_REUSE', False):
                    want, eager_windows, eager_scans, eager_launches = run(eager, False)
                    got, got_windows, got_scans, got_launches = run(actual, True)
                for a, b in zip(got, want):
                    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
                for attr, dtype in (('_raw', np.uint16), ('_codes', np.uint8), ('_scales', np.uint16),
                                    ('_means', np.uint16)):
                    np.testing.assert_array_equal(getattr(actual, attr).get().view(dtype),
                                                  getattr(eager, attr).get().view(dtype))
                self.assertEqual(actual.pos, pos + 128)
                self.assertEqual(eager_launches, 0)
                self.assertEqual(got_launches, int(fused))
                if fused:
                    common, last = [q38_seal._boundary(p) for p in (pos, pos + 127)]
                    prefix_scans = (common + q38_seal._WINDOW - 1) // q38_seal._WINDOW
                    self.assertGreater(eager_scans, prefix_scans)
                    self.assertEqual(got_scans, prefix_scans)
                    self.assertEqual(got_windows, eager_windows[:prefix_scans] +
                                     [(common, pos + 128, common), (common, last, last)])
                else:
                    self.assertEqual(got_scans, eager_scans)
                    self.assertEqual(got_windows, eager_windows)


if __name__ == '__main__':
    unittest.main()
