# SPDX-License-Identifier: Apache-2.0
"""python tools/test_q38_pp.py -v
python tools/test_q38_pp.py --bench --m 512 1024 2048 --iters 5 --rounds 5

The benchmark uses synthetic packed weights and TP2 projection dimensions on
one device. Timings include input conversion, unpack, and FP32-output GEMM.
"""

import argparse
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
        import q38_pp as pp


def _packed(q, n, k, offset=0):
    rng = np.random.default_rng(q)
    if q == 1:
        return cp.asarray(rng.standard_normal((n, k), dtype=np.float32).astype(np.float16))
    values, size = quant._FORMATS[q]
    raw = rng.integers(0, 256, (n, k // values, size), dtype=np.uint8)
    start, count = (208 if q == 14 else 0), (2 if q in (12, 13) else 1)
    scales = rng.uniform(1e-5, 5e-4, (*raw.shape[:2], count)).astype(np.float16)
    raw[:, :, start:start + count * 2] = scales.view(np.uint8)
    p = cp.empty(raw.size + offset, dtype=cp.uint8)[offset:].reshape(n, -1)
    p.set(raw.reshape(n, -1))
    return p


def _x(m, k):
    return cp.asarray(np.random.default_rng(38).standard_normal((m, k), dtype=np.float32))


def _rel_error(a, ref):
    return float(cp.linalg.norm(a - ref) / cp.linalg.norm(ref))


@unittest.skipIf(bool(_skip), _skip)
class PrefillTests(unittest.TestCase):
    def test_unpack_bitwise(self):
        with cp.cuda.Stream(non_blocking=True) as stream:
            for q, (values, _) in quant._FORMATS.items():
                for offset in (0, 1):
                    with self.subTest(q=q, offset=offset):
                        p = _packed(q, 7, values * 3, offset)
                        ref = quant.dequantize(p, q)
                        got = cp.empty_like(ref)
                        pp._unpack(p, q, got, 21, stream)
                        np.testing.assert_array_equal(got.get().view(np.uint16),
                                                      ref.get().view(np.uint16))

    def test_prefill_all_types(self):
        with cp.cuda.Stream(non_blocking=True), patch.object(quant, 'FAST_PP', False):
            for q in (1, *quant._FORMATS):
                with self.subTest(q=q):
                    x, p = _x(512, 768), _packed(q, 256, 768)
                    ref = quant.linear(x, p, q)
                    got = pp.linear(x, p, q)
                    self.assertEqual(got.dtype, cp.float32)
                    self.assertEqual(got.shape, (512, 256))
                    self.assertLess(_rel_error(got, ref), 2e-5)
                    # An independent FP32 dot-product check on rounded operands.
                    w = quant.dequantize(p[:13], q).get().astype(np.float32)
                    a = x[:9].get().astype(np.float16).astype(np.float32)
                    np.testing.assert_allclose(got[:9, :13].get(), a @ w.T, rtol=1e-4, atol=2e-4)

    def test_pipeline_reuse_and_tail(self):
        # Force five tiles including a tail, repeat on both ranks without a
        # host barrier between calls, and compare to a full-width reference.
        pending = []
        with (patch.object(quant, 'FAST_PP', False), patch.object(pp, '_OVERLAP_BYTES', 0),
              patch.object(pp, '_SCRATCH_BYTES', 2 * 128 * 512 * 2)):
            for device in range(min(cp.cuda.runtime.getDeviceCount(), 2)):
                with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True) as stream:
                    p = _packed(13, 535, 512)
                    for m in (512, 1024, 2048):
                        x = _x(m, 512)
                        ref = quant.linear(x, p, 13)
                        for overlap in (False, True):
                            with patch.object(pp, 'OVERLAP', overlap):
                                pending.append((device, stream, pp.linear(x, p, 13), ref))
            for device, stream, got, ref in pending:
                with cp.cuda.Device(device), stream:
                    self.assertLess(_rel_error(got, ref), 2e-5)

    def test_fp32_output_and_edge_cases(self):
        x = cp.full((513, 67), 512, dtype=cp.float32)
        w = cp.full((5, 67), 256, dtype=cp.float16)
        for m in (0, 1, 513):
            got = pp.linear(x[:m], w, 1)
            self.assertEqual(got.dtype, cp.float32)
            np.testing.assert_array_equal(got.get(), np.full((m, 5), 67 * 512 * 256))
        with self.assertRaises(ValueError):
            pp.linear(x, w, 999)
        with self.assertRaises(ValueError):
            pp.linear(x, _packed(12, 2, 256), 12)
        with self.assertRaises(TypeError):
            pp.linear(x.astype(cp.float16), w, 1)

    def test_reuse_is_per_weight_and_per_compute_stream(self):
        with (cp.cuda.Stream(non_blocking=True), patch.object(quant, 'FAST_PP', True),
              patch.object(pp, 'OVERLAP', False)):
            q = 13
            a = _packed(q, 512, 512)
            b = a[::-1].copy()
            inputs = [_x(512, 512) * i for i in (1, 2, 3)]
            ref = [pp.linear(x, w, q) for x, w in zip(inputs, (a, b, a))]
            project = pp.TileProjections()
            with patch.object(pp, '_unpack', wraps=pp._unpack) as unpack:
                for x, w, expected in zip(inputs, (a, b, a), ref):
                    out = project(x, (w, q))
                    cp.testing.assert_array_equal(out.view(cp.uint32), expected.view(cp.uint32))
                self.assertEqual(unpack.call_count, 2)
            with cp.cuda.Stream(non_blocking=True), self.assertRaises(ValueError):
                project(inputs[0], (a, q))


def _measure(x, p, q, iters, rounds):
    with patch.object(quant, 'FAST_PP', False):
        ref = quant.linear(x, p, q)
        errors = []
        for overlap in (False, True):
            with patch.object(pp, 'OVERLAP', overlap):
                errors.append(_rel_error(pp.linear(x, p, q), ref))
        if not all(e < 2e-5 for e in errors):
            raise AssertionError(f'prefill relative errors: {errors}')
        del ref
        start, end = cp.cuda.Event(), cp.cuda.Event()
        times = np.empty((rounds, 3))
        for r in range(rounds):
            for j in range(3):
                i = (r + j) % 3
                fn = quant.linear if i == 0 else pp.linear
                with patch.object(pp, 'OVERLAP', i == 2):
                    fn(x, p, q)
                    start.record()
                    for _ in range(iters):
                        fn(x, p, q)
                    end.record()
                    end.synchronize()
                    times[r, i] = cp.cuda.get_elapsed_time(start, end) * 1000 / iters
        return *np.median(times, axis=0), max(errors)


def _bench():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--m', nargs='+', type=int, default=[512, 1024, 2048])
    parser.add_argument('--iters', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=5)
    args = parser.parse_args()
    if _skip:
        parser.error(_skip)
    if min(args.m) < 2 or min(args.iters, args.rounds) < 1:
        parser.error('need M >= 2 and positive iters/rounds')
    print(f'CUDA:{cp.cuda.runtime.getDevice()} algo={pp.ALGO} scratch={pp._SCRATCH_BYTES >> 20} MiB')
    print(' Q     M     N     K    old_us    new_us   pipe_us   new_x  pipe_x   max_rel_L2')
    for q, n, k in ((12, 8704, 5120), (13, 8704, 5120), (23, 5120, 8704),
                    (14, 5120, 3072), (20, 3072, 5120), (8, 512, 5120), (1, 8704, 5120)):
        p = _packed(q, n, k)
        for m in args.m:
            old, new, pipe, error = _measure(_x(m, k), p, q, args.iters, args.rounds)
            print(f'{q:2} {m:5} {n:5} {k:5} {old:9.2f} {new:9.2f} {pipe:9.2f}'
                  f' {old/new:7.2f} {old/pipe:7.2f} {error:12.3g}', flush=True)
        del p


if __name__ == '__main__':
    if '--bench' in sys.argv:
        _bench()
    else:
        unittest.main()
