# SPDX-License-Identifier: Apache-2.0
"""No checkpoint needed. Run `python tools/test_q38_exchange.py -v` for tests.

On two idle GPUs: `python tools/test_q38_exchange.py --bench`. Times 128
two-rank reductions (64 layers, two per layer), not projections or embedding.
"""

from pathlib import Path
import sys
from time import perf_counter
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    try:
        COUNT = cp.cuda.runtime.getDeviceCount()
        SKIP = '' if COUNT else 'no CUDA device'
    except (cp.cuda.runtime.CUDARuntimeError, OSError) as exc:
        SKIP = str(exc)
    if not SKIP:
        from q38_exchange import Link
        from q38_model import HIDDEN
        from q38_tp import _Link


class _Pair:
    def __init__(self, link, m, *, default_stream=False):
        self.devices = [cp.cuda.Device(0), cp.cuda.Device(1 % COUNT)]
        self.streams, self.links, self.xs, self.local = [], [], [], []
        for d in self.devices:
            with d:
                self.streams.append(cp.cuda.Stream.null if default_stream
                                    else cp.cuda.Stream(non_blocking=True))
                with self.streams[-1]:
                    self.links.append(link(m))
                    self.xs.append(cp.empty((m, HIDDEN), cp.float32))
                    self.local.append(cp.empty_like(self.xs[-1]))

    def broadcast(self):
        with self.devices[0], self.streams[0]:
            self.links[0].send(self.xs[0], self.links[1])
        with self.devices[1], self.streams[1]:
            self.links[1].receive(self.links[0], self.xs[1])

    def reduce(self, m=None, step=None):
        xs, local = self.xs, self.local
        if m is not None:
            xs, local = [x[:m] for x in xs], [x[:m] for x in local]
        for r in range(2):
            with self.devices[r], self.streams[r]:
                if step is not None:
                    local[r].fill(step + 3*r)
                self.links[r].send(local[r], self.links[1-r])
        for r in range(2):
            with self.devices[r], self.streams[r]:
                self.links[r].residual(self.links[1-r], xs[r], local[r], r)

    def check(self, ref):
        for r in range(2):
            with self.devices[r], self.streams[r]:
                got = self.xs[r].get()
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    def sync(self):
        for d in self.devices:
            d.synchronize()


def _verify(pair, half):
    rng = np.random.default_rng(380)
    shape = pair.xs[0].shape
    ref = rng.standard_normal(shape, dtype=np.float32)
    ref[0, :5] = 0  # Keep the subnormal and midpoint probes visible after addition.
    with pair.devices[0], pair.streams[0]:
        pair.xs[0].set(ref)
    pair.broadcast()
    pair.check(ref)  # Do not quantize image embeddings or just one copy of x.
    for _ in range(2):
        partials = [rng.standard_normal(shape, dtype=np.float32) for _ in range(2)]
        # Rounding ties, subnormals, cancellation, and a sum too large for FP16.
        partials[0][0, :5] = [1 + 2**-11, 1 + 3*2**-11, 2**-24, -1, 65504]
        partials[1][0, :5] = [-1, -1, 2**-25, 1, 65504]
        for r in range(2):
            with pair.devices[r], pair.streams[r]:
                pair.local[r].set(partials[r])
        pair.reduce()
        if half:
            partials = [p.astype(np.float16).astype(np.float32) for p in partials]
        ref += partials[0] + partials[1]
        pair.check(ref)


@unittest.skipIf(bool(SKIP), SKIP)
class ExchangeTests(unittest.TestCase):
    def test_two_rounds_and_lossless_broadcast(self):
        _verify(_Pair(Link, 257), True)

    def test_dma_only(self):
        pair = _Pair(Link, 129)
        for link in pair.links:
            link._mapped = np.uint64(0)
        _verify(pair, True)

    def test_reuse_and_tails_without_host_sync(self):
        pair = _Pair(Link, 2048)
        with pair.devices[0], pair.streams[0]:
            pair.xs[0].fill(7)
        pair.broadcast()
        sizes = [2048, 1, 127, 128, 129, 513, 1024, 2047, 17, 512, 1025] * 3
        for i, m in enumerate(sizes):
            pair.reduce(m, i)
            if i % 11 == 7:
                pair.broadcast()
        ref = np.full((2048, HIDDEN), 7, np.float32)
        for i, m in enumerate(sizes):
            ref[:m] += 2*i + 3
        pair.check(ref)  # Also checks that a tail did not modify later rows.


def benchmark():
    if SKIP or COUNT != 2:
        raise SystemExit(SKIP or 'Expose exactly two idle GPUs')
    rounds = 128
    for m in (512, 1024, 2048):
        for kind in (_Link, Link):
            pair = _Pair(kind, m, default_stream=True)
            _verify(pair, kind is Link)  # Two nonzero rounds, also warm up NVRTC.
            # The baseline overwrites local with the sum. Use fixed-point zero
            # inputs so 128 reuses cannot overflow or require extra fill kernels.
            for r, d in enumerate(pair.devices):
                with d:
                    pair.local[r].fill(0)
            pair.sync()
            start = perf_counter()
            for _ in range(rounds):
                pair.reduce()
            pair.sync()
            seconds = perf_counter() - start
            mode = 'fp32' if kind is _Link else ('fp16-mapped' if all(
                link._mapped for link in pair.links) else 'fp16-dma')
            print(f'm={m} {mode} bitwise=PASS rounds={rounds} wall_ms={seconds*1e3:.3f} '
                  f'us_per_reduce={seconds*1e6/rounds:.2f}', flush=True)
            del pair


if __name__ == '__main__':
    if sys.argv[1:] == ['--bench']:
        benchmark()
    else:
        unittest.main()
