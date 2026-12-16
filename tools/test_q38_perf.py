# SPDX-License-Identifier: Apache-2.0
"""Model-free numerical and stream ordering checks for the accelerated TP2 path."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))


class LookupTests(unittest.TestCase):
    def test_only_confirmed_predictions_escape(self):
        from q38_perf import verified_prefix
        inputs = [1, 2, 3, 4]
        for mismatch in range(4):
            guesses = [2, 3, 4, 5]
            guesses[mismatch] = 6
            self.assertEqual(verified_prefix(inputs, guesses, ()), guesses[:mismatch + 1])
        self.assertEqual(verified_prefix(inputs, [2, 3, 4, 5], (3,)), [2, 3])

    def test_suffix_is_local_and_has_three_successors(self):
        from q38_perf import SuffixDraft
        draft = SuffixDraft()
        prefix = [20, 21, 22, 23, 4, 38]
        draft.extend(prefix + [7, 12, 16, 101] + prefix[:-1])
        self.assertIsNone(draft.propose(38))
        draft.extend([38, 7, 12, 16, 102] + prefix[:-1])
        self.assertEqual(draft.propose(38), [7, 12, 16])
        draft.feedback(3)
        draft.extend([38, 70, 73, 76, 103] + prefix[:-1])
        self.assertIsNone(draft.propose(38))
        self.assertIsNone(draft.propose(39))
        self.assertIsNone(SuffixDraft().propose(38))

    def test_copy_cursor_resolves_an_ambiguous_suffix(self):
        from q38_perf import SuffixDraft
        source = list(range(1, 49))
        # The second occurrence is a closer match to the *next* 24-token
        # window but diverges immediately after it.
        alternate = source[4:28] + [81, 82, 83]
        for accepted in (4, 1):
            draft = SuffixDraft()
            draft.extend(source + alternate + source[:23])
            self.assertEqual(draft.propose(24), [25, 26, 27])
            draft.feedback(accepted)
            draft.extend(source[23:23 + accepted])
            if accepted == 4:
                self.assertEqual(draft.propose(28), [29, 30, 31])
            else:
                self.assertIsNone(draft.propose(28))
                self.assertIsNone(draft._next)

    def test_scheduler_counts_verified_tokens_and_stops(self):
        from queue import Queue
        from unittest.mock import Mock
        from mneme_api import Request, schedule
        req = Request('text', 6)
        target = Mock(lookahead=True, slots=(0,), active_vocab=100, context=32, chunk=16)
        target.greedy.return_value = 25
        target.decode_many.return_value = [4, 5, 6, 7]
        tok = Mock()
        tok.encode.return_value.ids = [1]
        pending = Queue()
        pending.put(req)
        pending.put(None)
        schedule(target, tok, {7}, pending)
        out = req.events.get_nowait()
        self.assertEqual(out['finish_reason'], 'stop')
        self.assertEqual(out['token_ids'], [25, 4, 5, 6, 7])
        self.assertEqual(out['completion_tokens'], 5)
        target.decode_many.assert_called_once_with(25, 5, {7})
        target.reset.assert_called_once_with(0)

    def test_verified_stream_stops_on_backpressure_or_length(self):
        from queue import Queue
        from unittest.mock import Mock
        from mneme_api import Request, schedule
        for capacity in (2, 16):
            req = Request('text', 5, stream=True, events=Queue(capacity))
            target = Mock(lookahead=True, slots=(0,), active_vocab=100, context=32, chunk=16)
            target.greedy.return_value = 25
            target.decode_many.return_value = [4, 5, 6, 7]
            tok = Mock()
            tok.encode.return_value.ids = [1]
            tok.get_added_tokens_decoder.return_value = {}
            pending = Queue()
            pending.put(req)
            pending.put(None)
            schedule(target, tok, {99}, pending)
            target.decode_many.assert_called_once_with(25, 4, {99})
            target.reset.assert_called_once_with(0)
            self.assertEqual(req.overflow, capacity == 2)
            if capacity == 2:
                self.assertTrue(req.cancelled.is_set())
                self.assertEqual(list(req.events.queue), [25, 4])
                self.assertNotIn(6, req.generated)
            else:
                self.assertEqual(list(req.events.queue)[:-1], [25, 4, 5, 6, 7])
                self.assertEqual(req.events.queue[-1]['finish_reason'], 'length')
                self.assertEqual(req.events.queue[-1]['completion_tokens'], 5)

    def test_invalid_batch_is_fatal_before_publication(self):
        from queue import Queue
        from unittest.mock import Mock
        from mneme_api import Request, schedule
        for batch in ([], [4, 7, 6], [4, 5, 6, 7], [100], [-1]):
            req = Request('text', 4)
            target = Mock(lookahead=True, slots=(0,), active_vocab=100, context=32, chunk=16)
            target.greedy.return_value = 25
            target.decode_many.return_value = batch
            tok = Mock()
            tok.encode.return_value.ids = [1]
            pending = Queue()
            pending.put(req)
            pending.put(None)
            with self.assertRaisesRegex(RuntimeError, 'committed prediction'):
                schedule(target, tok, {7}, pending)
            self.assertEqual(req.generated, [25])
            self.assertIsInstance(req.events.get_nowait(), RuntimeError)


class PerfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np, fuse
        try:
            import cupy as cp
            import numpy as np
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(str(e)) from e
        try:
            cls.devices = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as e:
            raise unittest.SkipTest(str(e)) from e
        if not cls.devices:
            raise unittest.SkipTest('No CUDA device')
        import q38_fuse as fuse

    def test_norm_activation_and_rates(self):
        from q38_model import _norm, _project
        rng = np.random.default_rng(381)
        def array(*shape):
            return cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)
        for m in (1, 13, 1024):
            x, w = array(m, 5120), array(5120)
            cp.testing.assert_allclose(fuse.norm(x, w), _norm(x, w), rtol=3e-6, atol=2e-6)
            a, b = array(m, 8704), array(m, 8704)
            ref = b * (a / (1 + cp.exp(-a)))
            cp.testing.assert_allclose(fuse.swiglu(a, b), ref, rtol=2e-6, atol=2e-6)
        x = array(1, 5120)
        weights = []
        for _ in range(2):
            raw = rng.integers(0, 256, (24, 160, 34), dtype=np.uint8)
            raw[:, :, :2] = rng.uniform(.0001, .0005, (24, 160, 1)).astype(np.float16).view(np.uint8)
            weights.append((cp.asarray(raw.reshape(24, -1), blocking=True), 8))
        got = fuse.rates(x, *weights)
        for y, w in zip(got, weights):
            cp.testing.assert_allclose(y, _project(x, w), rtol=2e-5, atol=2e-5)

    def test_pipe_against_synchronous_residuals(self):
        if self.devices != 2:
            self.skipTest('Requires both V100s')
        import q38_pipe
        class Layer:
            def __init__(self, rank):
                self.rank, self.pos = rank, 0

            def attn(self, x, axes):
                # Include the absolute tile position so a stale or reordered
                # slice cannot pass a constant-fill test.
                self.pos += len(x)
                return x * cp.float32((self.rank + 1) / 256) + axes[:, :1].astype(cp.float32) / 1024

            def ffn(self, x):
                return x * cp.float32((self.rank - 2) / 128)

        t = SimpleNamespace(devices=[cp.cuda.Device(i) for i in (0, 1)], tile=512,
                            buffers=[], groups=[])
        for r, dev in enumerate(t.devices):
            with dev:
                t.buffers.append(q38_pipe.Buffers(2048, t.tile))
                t.groups.append([Layer(r) for _ in range(4)])
        rng = np.random.default_rng(222)
        for rows in (1025, 512, 2048, 707):
            x = rng.standard_normal((rows, 5120), dtype=np.float32)
            coords = np.repeat(np.arange(rows, dtype=np.int32)[:, None], 3, axis=1)
            xs, axes = [], []
            for dev in t.devices:
                with dev:
                    xs.append(cp.asarray(x, blocking=True))
                    axes.append(cp.asarray(coords, blocking=True))
            q38_pipe.prefill(t, xs, axes)
            with t.devices[0]:
                ref = cp.asarray(x, blocking=True)
                for _ in range(4):
                    for phase in ('attn', 'ffn'):
                        parts = []
                        for r in (0, 1):
                            layer = Layer(r)
                            part = layer.attn(ref, axes[0]) if phase == 'attn' else layer.ffn(ref)
                            parts.append(part.astype(cp.float16).astype(cp.float32))
                        ref += parts[0] + parts[1]
                expected = ref.get()
            for dev, y in zip(t.devices, xs):
                with dev:
                    np.testing.assert_array_equal(y.get(), expected)


if __name__ == '__main__':
    unittest.main()
