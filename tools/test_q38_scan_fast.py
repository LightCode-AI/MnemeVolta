# SPDX-License-Identifier: Apache-2.0
"""Bitwise GPU tests, or --bench for one TP2 rank's captured 8K/32K decode.

python tools/test_q38_scan_fast.py -v
python tools/test_q38_scan_fast.py --bench [--device 1]
"""

import argparse
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    import q38_dyn
    import q38_scan_fast


class _Pair:
    """Hold every allocation referenced by the original and fast graphs."""

    def __init__(self, shards):
        self.stream = cp.cuda.get_current_stream()
        self.shards = shards
        self.base = q38_attn.GQA(32768, shards)
        rng = np.random.default_rng(38)
        for cache in (self.base.k_cache, self.base.v_cache):
            for chunk in cp.split(cache, 8):
                chunk.set(rng.standard_normal(chunk.shape, dtype=np.float32).astype(np.float16))

        def rand(*shape):
            return cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)

        kv = 4 // shards
        heads = kv * 6
        qg, k, v = rand(1, heads * 512), rand(1, kv * 256), rand(1, kv * 256)
        self.inputs = (qg, k, v, 1 + .2 * rand(256), 1 + .2 * rand(256))
        self.step = cp.full(4, -1, cp.int32)
        self.work, self.graphs = [], []
        prepare, old, finish = q38_dyn._kernels(shards)
        self.scans = (old, q38_scan_fast.kernel(shards))
        for scan, grid, block in ((old, heads * 128 // 4, 128), (self.scans[1], kv * 128, 192)):
            q = cp.empty((1, heads * 256), cp.float32)
            partial = cp.empty((heads * 128, 256), cp.float32)
            stats = cp.empty((heads * 128, 2), cp.float32)
            out = cp.empty_like(q)
            self.work.append((q, partial, stats, out))
            cache = (self.base.k_cache, self.base.v_cache)
            step = (self.step, np.int32(self.base.context))
            ops = ((prepare, (heads + kv,), (128,), (*self.inputs, q, *cache, *step)),
                   (scan, (grid,), (block,), (q, *cache, partial, stats, *step)),
                   (finish, (heads,), (128,), (partial, stats, qg, out, *step)))
            # Resolve kernels before capture. The -1 sentinel inhibits KV writes.
            for op, g, b, args in ops:
                op(g, b, args)
            self.stream.synchronize()
            graphs = {}
            for name, nodes in (('scan', ops[1:2]), ('gqa', ops)):
                self.stream.begin_capture()
                for op, g, b, args in nodes:
                    op(g, b, args)
                graphs[name] = self.stream.end_capture()
            self.graphs.append(graphs)

    def check(self, pos):
        # Identical prepare nodes write the same current row on the same
        # stream. A sentinel in the unused rows catches stale/padded writes.
        self.step.fill(pos)
        for graphs, (_, partial, stats, _) in zip(self.graphs, self.work):
            partial.fill(cp.nan)
            stats.fill(cp.nan)
            graphs['gqa'].launch(self.stream)
        for name, ref, got in zip(('partial', 'stats', 'out'), self.work[0][1:], self.work[1][1:]):
            msg = f'{name}, TP={self.shards}, pos={pos}'
            np.testing.assert_array_equal(got.get().view(np.uint32), ref.get().view(np.uint32),
                                          err_msg=msg)
        y = self.work[1][-1].get()
        if 0 <= pos < self.base.context:
            if not np.isfinite(y).all():
                raise AssertionError(f'non-finite output at {pos}')
        elif not np.isnan(y).all():
            raise AssertionError(f'invalid position {pos} should yield NaNs')

    def measure(self, name, rounds, iters):
        # Time replays only, alternate order to reduce clock/temperature bias.
        graphs = [pair[name] for pair in self.graphs]
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        samples = np.empty((rounds, 2))
        for _ in range(8):
            for graph in graphs:
                graph.launch(self.stream)
        for r in range(rounds):
            for i in (r % 2, 1 - r % 2):
                graph = graphs[i]
                start.record(self.stream)
                for _ in range(iters):
                    graph.launch(self.stream)
                stop.record(self.stream)
                stop.synchronize()
                samples[r, i] = cp.cuda.get_elapsed_time(start, stop) * 1000 / iters
        return np.median(samples, axis=0)


@unittest.skipIf(SKIP is not None, SKIP or '')
class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_graph_bits(self):
        # Dynamic split count, ragged tiles of 1/2/3, full cache, invalid
        # positions, then reset to the first row with a different query.
        for shards in (1, 2):
            with cp.cuda.Stream(non_blocking=True):
                pair = _Pair(shards)
                for pos in (0, 1, 2, 3, 7, 8, 15, 16, 255, 256, 511, 512, 1015, 1016,
                            1023, 1024, 8191, 8192, 32766, 32767, 32768, -1, -2**31, 2**31-1):
                    with self.subTest(shards=shards, pos=pos):
                        pair.check(pos)
                pair.inputs[0].reshape(-1, 2, 256)[:, 0].fill(0)  # keep gates nonzero
                for pos in (0, 1, 8191):  # ties in the online maximum
                    with self.subTest(shards=shards, reset=pos):
                        pair.check(pos)

    def test_three_row_tile_keeps_each_causal_prefix(self):
        # Exercise the actual shipped B3 schedule even if the test runner
        # did not opt in. Check the entire scratch space, not just argmax.
        with (patch.dict(os.environ, Q38_VERIFY_SCAN='4W-64-4'),
              cp.cuda.Stream(non_blocking=True) as stream):
            op, block = q38_scan_fast.verify_kernel(2, 3)
            self.assertEqual(block, (128,))
            for shards, rows in ((1, 3), (2, 1), (2, 4)):
                self.assertEqual(q38_scan_fast.verify_kernel(shards, rows)[1], (192,))
            rng = np.random.default_rng(3823)
            capacity = 36864
            cache = q38_attn.GQA(capacity, 2)
            for a in (cache.k_cache, cache.v_cache):
                for chunk in cp.split(a, 9):
                    chunk.set(rng.standard_normal(chunk.shape, dtype=np.float32).astype(np.float16))
            q = cp.asarray(rng.standard_normal((3, 12, 256), dtype=np.float32), blocking=True)
            step = cp.full(4, -1, cp.int32)
            work = cp.empty(3 * 12 * 128 * (256 + 2), cp.float32)
            args = (q, cache.k_cache, cache.v_cache, work, work[3*12*128*256:], step, np.int32(capacity))
            graphs = []
            for fn, threads in ((q38_scan_fast.kernel(2), (192,)), (op, block)):
                fn((256, 3), threads, args)
                stream.synchronize()
                stream.begin_capture()
                try:
                    fn((256, 3), threads, args)
                finally:
                    graphs.append(stream.end_capture())

            def check(axes):
                step.set(np.asarray(axes, dtype=np.int32))
                for i, graph in enumerate(graphs):
                    work.view(cp.uint32).fill(0x7fc0beef)
                    graph.launch(stream)
                    if not i:
                        baseline = work.view(cp.uint32).copy()
                cp.testing.assert_array_equal(work.view(cp.uint32), baseline, err_msg=str(axes))

            for pos in (6, 1014, 1016, 8190, 8191, 8192, 32766, 32768, capacity-3,
                        capacity-2, -1, 0):
                check([pos]*4)
            for axes in ([8192, 5, 6, 5], [32768, -1, -1, -1], [32768] + [2**31-2]*3):
                check(axes)
            q.fill(0)
            check([32768]*4)  # all scores equal, four full 64-key tiles plus a tail


def _bench():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--iters', type=int, default=50)
    args = parser.parse_args()
    if SKIP is not None:
        parser.error(SKIP)
    if min(args.rounds, args.iters) <= 0:
        parser.error('rounds and iters must be positive')
    with cp.cuda.Device(args.device), cp.cuda.Stream(non_blocking=True):
        props = cp.cuda.runtime.getDeviceProperties(args.device)
        print(f"device={args.device} {props['name']} TP=2 one rank, "
              f"{args.rounds}x{args.iters} CUDA graph replays, median us per layer")
        pair = _Pair(2)
        for name, scan in zip(('old', 'fast'), pair.scans):
            print(f'{name}: registers={scan.num_regs} local_bytes={scan.local_size_bytes} '
                  f'shared_bytes={scan.shared_size_bytes}')
        for length in (8192, 32768):
            pair.check(length - 1)  # also initializes both Q arrays for scan-only replays
            for name in ('scan', 'gqa'):
                old, fast = pair.measure(name, args.rounds, args.iters)
                print(f'tokens={length:5} {name:4} bits=PASS old_us={old:.2f} '
                      f'fast_us={fast:.2f} speedup={old / fast:.3f}x', flush=True)


if __name__ == '__main__':
    if '--bench' in sys.argv:
        _bench()
    else:
        unittest.main()
