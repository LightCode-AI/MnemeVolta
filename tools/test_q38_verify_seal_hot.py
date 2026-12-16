# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA replay checks for the Seal4 committed decoded gather prefix."""

import os
from pathlib import Path
import sys
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'
sys.path.insert(0, str(SCRIPTS))


@unittest.skipUnless(os.environ.get('Q38_TEST_CUDA') == '1', 'CUDA replay is opt-in')
class SealVerifyHotCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np
        try:
            import cupy as cp
            import numpy as np
            available = cp.cuda.runtime.getDeviceCount()
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(str(e)) from e
        except cp.cuda.runtime.CUDARuntimeError as e:
            raise unittest.SkipTest(str(e)) from e
        if not available:
            raise unittest.SkipTest('No CUDA GPU')

    def test_cold_warm_rejected_crossing_and_window_edges(self):
        from q38_dyn_seal import _module
        from q38_seal import SealGQA, _WINDOW, _boundary

        depth, shards, kv, count = _WINDOW + 512, 2, 2, 2048
        poison = 0x7E55  # Inspect all writes by bits, including NaN payloads.
        rng = np.random.default_rng(38)
        with cp.cuda.Stream(non_blocking=True) as stream:
            cache = SealGQA(depth, shards)
            raw = rng.integers(0, 65536, cache._raw.shape, np.uint16).view(np.float16)
            codes = rng.integers(0, 256, cache._codes.shape, np.uint8)
            cache._raw.set(raw)
            cache._codes.set(codes)
            cache._scales.fill(.125)
            cache._means.fill(0)
            cache._means[:, :, 64:] = np.float16(.25)
            pool = cache._pool()
            step = cp.full((3, 4), -1, cp.int32)
            reference, actual = [cp.empty((2, _WINDOW, kv, 256), cp.float16) for _ in range(2)]
            hot = cp.full((2, count, kv, 256), poison, cp.uint16).view(cp.float16)
            seen = cp.zeros((2, count, kv), cp.uint8)
            gather = _module(shards).get_function('dyn_seal_gather_three')
            gather_hot = _module(shards, hot=True).get_function('dyn_seal_gather_three_hot')
            grid, block = (512, 2), (32 * kv,)
            cache_args = hot, seen, np.int32(count)

            def launch_hot(window, row, suffix=cache_args):
                gather_hot(grid, block, (*pool, cache._raw, actual[0], actual[1], step,
                                         np.int32(depth), np.int32(window), np.int32(row), *suffix))

            def launch(window, row):
                gather(grid, block, (*pool, cache._raw, reference[0], reference[1], step,
                                     np.int32(depth), np.int32(window), np.int32(row)))
                launch_hot(window, row)

            def bits(a, b):
                cp.testing.assert_array_equal(a.view(cp.uint16), b.view(cp.uint16))

            def untouched(a):
                self.assertFalse(bool(cp.any(a.view(cp.uint16) != poison)))

            def verify(p, window, row, size, graph=None):
                reference.view(cp.uint16).fill(poison)
                actual.view(cp.uint16).fill(poison)
                step[0, 0] = p
                if graph is None:
                    launch(window, row)
                else:
                    graph.launch(stream)
                if size:
                    bits(actual[:, :size], reference[:, :size])
                untouched(actual[:, size:])
                untouched(reference[:, size:])

            # Warm the NVRTC functions before capture. Reuse these device
            # addresses for invalid positions and two rejected crossing replays.
            launch(-1, 2)
            stream.synchronize()
            stream.begin_capture()
            launch(-1, 2)
            graph = stream.end_capture()
            for bad in (-1, -(2**31), depth - 2, 2**31 - 1):
                verify(bad, -1, 2, 0, graph)
            verify(382, -1, 2, 385, graph)  # Position 384 sees the just-encoded block.
            verify(383, -1, 2, 386, graph)  # The same block is still not committed.
            verify(384, -1, 0, 387)  # Even a crossing at p is not in boundary(p-1).
            self.assertFalse(bool(cp.any(seen)))
            untouched(hot)

            actual.view(cp.uint16).fill(poison)
            step[0, 0] = 385  # Would populate some entries without the guard.
            null = np.uint64(0)
            for suffix in ((hot, seen, np.int32(0)), (null, seen, np.int32(count)),
                           (hot, null, np.int32(count))):
                launch_hot(-1, 0, suffix)
            launch_hot(-1, -1)
            launch_hot(-1, 3)
            untouched(actual)
            untouched(hot)
            self.assertFalse(bool(cp.any(seen)))

            # The first committed block fills exactly 16 vectors per side/head.
            verify(385, -1, 0, 388)
            self.assertTrue(bool(cp.all(seen[:, :16] == 1)))
            self.assertFalse(bool(cp.any(seen[:, 16:])))
            bits(hot[:, :16], reference[:, 128:144])
            untouched(hot[:, 16:])
            verify(385, -1, 2, 0, graph)  # Shared tail: later rows do no gather.

            # Distinguish a real hit from an always-decode implementation by
            # changing one seen entry without changing the encoded source.
            entry = hot[1, 0, 1]
            saved = entry.copy()
            entry.view(cp.uint16)[...] = cp.arange(256, dtype=cp.uint16) | np.uint16(0xFC00)
            launch(-1, 0)
            bits(actual[1, 128, 1], entry)
            self.assertFalse(bool(cp.array_equal(actual[1, 128, 1].view(cp.uint16),
                                                reference[1, 128, 1].view(cp.uint16))))
            entry[...] = saved

            # At the window seam the prefix can be shared but the tail starts
            # at different absolute positions for different query rows.
            seam = _WINDOW - 2
            verify(seam - 1, 0, 0, 0)
            start = _boundary(_WINDOW)
            verify(seam, 0, 0, start)
            bits(hot, reference[:, 128:128 + count])
            self.assertTrue(bool(cp.all(seen == 1)))
            for row in range(3):
                p = seam + row
                verify(seam, -1, row, p + 1 - (start if p >= _WINDOW else 0))
            verify(seam, 0, 0, start)  # Warm prefix, plus decode beyond the hot cap.


if __name__ == '__main__':
    unittest.main()
