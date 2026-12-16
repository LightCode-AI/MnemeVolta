# SPDX-License-Identifier: Apache-2.0
"""Model-free checks of live Seal4 singleton graph replay against eager."""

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
    import q38_graph
    from q38_dyn_seal import DynamicSealGQA
    from q38_seal import SealGQA, _WINDOW


_FIELDS = ('_raw', '_codes', '_scales', '_means')


class SealScheduleTests(unittest.TestCase):
    def test_singleton_window_schedule_at_all_positions(self):
        # CPU transcription of the CUDA singleton and Python eager schedules.
        width = 8192
        for pos in range(262144):
            boundary = max(128, (pos - 240) // 16 * 16)
            first, eager = 0, []
            while first < boundary and pos + 1 - first > width:
                until = min(first + width, boundary)
                eager.append((first, until))
                first = until
            eager.append((first, pos + 1))
            # Fixed masked graph nodes at this depth bucket followed by a
            # sentinel node for the suffix. Skip the same empty nodes as CUDA.
            depth = width << (pos // width).bit_length()
            tail = min(pos // width * width, boundary)
            actual = [(f, min(f + width, tail)) for f in range(0, depth - width, width)
                      if f < tail] + [(tail, pos + 1)]
            if eager != actual or not all(0 < e - s <= width for s, e in actual):
                self.fail(f'position {pos}: {actual} != {eager}')


@unittest.skipIf(SKIP is not None, SKIP or '')
class DynamicSealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def _assert_bits(self, a, b, msg=''):
        # Compare bytes, including packed nibbles stored in half arrays.
        self.assertTrue(bool(cp.array_equal(a.view(cp.uint8), b.view(cp.uint8))), msg)

    def _check_caches(self, actual, ref):
        for name in _FIELDS:
            self._assert_bits(getattr(actual, name), getattr(ref, name), name)

    def _inputs(self, shards, rows, seed=38):
        rng = np.random.default_rng(seed)
        rand = lambda *shape: cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)
        return (rand(rows, 12288 // shards), rand(rows, 1024 // shards),
                rand(rows, 1024 // shards), 1 + .1*rand(256), 1 + .1*rand(256))

    def test_live_capture_reset_eager_handoff_and_shared_scratch(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            context, shards = 657, 2
            actual = [SealGQA(context, shards) for _ in range(2)]
            refs = [SealGQA(context, shards) for _ in range(2)]
            for layer in actual + refs:
                for name in _FIELDS:
                    getattr(layer, name).fill(0)
            step = cp.full(4, -1, cp.int32)
            first, second = (self._inputs(shards, 128, seed) for seed in (38, 53))

            def run(a, b, rows, axes=None):
                qg, k, v, qn, kn = first
                hidden = a.forward(qg[:rows], k[:rows], v[:rows], qn, kn, positions=axes)
                y, _, values, normq, normk = second
                # Consume the shared workspace on stream before the next layer
                # writes it, using the gated output as a downstream key.
                keys = hidden[:, :512]
                if rows > 1:
                    keys = cp.ascontiguousarray(keys)
                return b.forward(y[:rows], keys, values[:rows], normq, normk, positions=axes)

            for layers in (actual, refs):
                for n in (128, 128, 126):
                    run(*layers, n)
            first_view = DynamicSealGQA(actual[0], step)
            second_view = DynamicSealGQA(actual[1], step, shared=first_view)
            self.assertIs(first_view._work, second_view._work)
            out = run(first_view, second_view, 1)
            self.assertTrue(np.isnan(out.get()).all())
            stream.begin_capture()
            out = run(first_view, second_view, 1)
            graph = stream.end_capture()
            for a, b in zip(actual, refs, strict=True):
                self.assertEqual((a.pos, b.pos), (382, 382))
                self._check_caches(a, b)

            def replay(p, coords):
                step.set(np.asarray([p, *coords], np.int32))
                expected = run(*refs, 1, step[1:].reshape(1, 3))
                graph.launch(stream)
                self._assert_bits(out, expected, f'position {p}')
                for a, b in zip(actual, refs, strict=True):
                    self.assertEqual(a.pos, p)
                    a.pos += 1  # DecodeGraph, not the view, publishes it.
                    self._check_caches(a, b)

            for p in (382, 383, 384):
                replay(p, (79, 81 + p % 5, 85))
            for layers in (actual, refs):
                run(*layers, 126)
            for p in (511, 512, 513):  # FP16 ring wraps at 128 + 384
                replay(p, (p - 240,) * 3)
            for layers in (actual, refs):
                run(*layers, 125)
            for p in (639, 640, 641):
                replay(p, (p - 240,) * 3)
            for layers in (actual, refs):
                for layer in layers:
                    layer.reset()
            for array in first_view._work[1:3]:
                array.fill(cp.nan)
            for p in (0, 1, 2):
                replay(p, (p,) * 3)

    def test_window_edges_and_maximum_position(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            context, shards = 262144, 2
            actual, ref = [SealGQA(context, shards) for _ in range(2)]
            for layer in (actual, ref):
                layer._codes.fill(0)
                layer._scales.fill(np.float16(.25))
                # Distinct signed means per block, with zero-encoded nibbles:
                # scan order and omitted/unvisited windows must be observable.
                layer._means.fill(0)
                block_means = cp.arange(layer._codes.shape[1], dtype=cp.int32) % 19
                layer._means[1, :, 64:] = (block_means.astype(cp.float16) / 64)[:, None]
                layer._raw.fill(np.float16(.5))
            step = cp.full(4, -1, cp.int32)
            args = self._inputs(shards, 1)
            view = DynamicSealGQA(actual, step)
            self.assertEqual(view._work[-1].shape[1], _WINDOW)
            out = view.forward(*args)
            self.assertTrue(np.isnan(out.get()).all())
            stream.begin_capture()
            view.forward(*args)
            graph = stream.end_capture()
            # Window-local split indexing changes as the first/second prefix
            # block is split off, then again as the boundary crosses the edge.
            for p in (8191, 8192, 8193, 8431, 8432, 16383, 16384, 16624, context - 1):
                actual.pos = ref.pos = p
                step.fill(p)
                expected = ref.forward(*args)
                graph.launch(stream)
                self._assert_bits(out, expected, f'position {p}')
                self.assertEqual(actual.pos, p)
            for p in (-1, -(2**31), context, 2**31 - 1):
                step.fill(p)
                graph.launch(stream)
                self.assertTrue(np.isnan(out.get()).all())
            self._check_caches(actual, ref)

    def test_unsharded_tiny_sentinel_and_live_row(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            step = cp.full(4, -1, cp.int32)
            actual, ref = [SealGQA(1) for _ in range(2)]
            for layer in (actual, ref):
                for name in _FIELDS:
                    getattr(layer, name).fill(0)
            view = DynamicSealGQA(actual, step)
            args = self._inputs(1, 1)
            view.forward(*args)
            stream.synchronize()
            stream.begin_capture()
            out = view.forward(*args)
            graph = stream.end_capture()
            graph.launch(stream)
            self.assertTrue(np.isnan(out.get()).all())
            self._check_caches(actual, ref)
            step.fill(0)
            graph.launch(stream)
            self._assert_bits(out, ref.forward(*args))
            self._check_caches(actual, ref)

    def test_tp2_bucket_changes_preserve_live_state(self):
        if cp.cuda.runtime.getDeviceCount() != 2:
            self.skipTest('TP2 needs exactly two visible CUDA devices')
        from q38_attn import GDN

        # A minimally projected TP target using a real recurrent state and
        # all four real Seal4 buffers. A small bucket width allows us to cross
        # multiple capture boundaries without running long model prefill.
        class Layer:
            def __init__(self, attention, full):
                self.attention, self.full = attention, full

            def attn(self, x, positions):
                if self.full:
                    return self.attention.forward(*self.args, positions=positions)[:, :256]
                self.attention.history[0, :256] += x[0]
                self.attention.pos += 1
                return self.attention.history[:1, :256]

            def ffn(self, x):
                return x * np.float32(.25)

        def project(x, head):
            return x[:, :len(head[0])].copy()

        class Target:
            pass

        def target():
            devices = [cp.cuda.Device(i) for i in range(2)]
            obj = Target()
            obj.devices, obj.context, obj.active_vocab = devices, 24, 8
            obj.position, obj.heads, obj.norms, obj.groups = 0, [], [], []
            for rank, dev in enumerate(devices):
                with dev:
                    obj.heads.append((cp.empty(4, cp.float32), 0))
                    obj.norms.append(cp.ones(256, cp.float32))
                    gqa = Layer(SealGQA(obj.context, 2), True)
                    gqa.args = self._inputs(2, 1, 38 + rank)
                    for name in _FIELDS:
                        getattr(gqa.attention, name).fill(0)
                    obj.groups.append([Layer(GDN(2), False), gqa])
            return obj

        # Patch only bucket selection, never the 8192-row CUDA window.
        with patch.object(q38_graph, '_SEAL_WINDOW', 4), \
                patch.object(q38_graph, 'HIDDEN', 256), \
                patch.object(q38_graph, '_project', project), \
                patch.object(q38_graph, 'COMPACT', False):
            obj = target()
            graph = q38_graph.DecodeGraph(obj)
            pointers = [[layer.attention.history.data.ptr if not layer.full else
                         layer.attention._raw.data.ptr for layer in group] for group in obj.groups]
            # Follow the graph owner's real position-commit contract.
            with obj.devices[0]:
                embedding = cp.ones((1, 256), cp.float32)
                for pos in range(9):
                    token = graph.step(embedding, pos)
                    self.assertIsInstance(token, int)
                    obj.position += 1
                    self.assertEqual(graph._depth, 4 if pos < 4 else 8 if pos < 8 else 16)
                    for rank, dev in enumerate(obj.devices):
                        with dev:
                            rec, full = [layer.attention for layer in obj.groups[rank]]
                            self.assertEqual((rec.pos, full.pos), (pos + 1, pos + 1))
                            self.assertEqual((rec.history.data.ptr, full._raw.data.ptr),
                                             tuple(pointers[rank]))
                            # Warmup must not add a second running-state update.
                            np.testing.assert_array_equal(rec.history[0, :256].get(), pos + 1.)
                for rank, dev in enumerate(obj.devices):
                    with dev:
                        for layer in obj.groups[rank]:
                            layer.attention.reset()
                obj.position = 0
                graph.step(embedding, 0)
                self.assertEqual(graph._depth, 4)


if __name__ == '__main__':
    unittest.main()
