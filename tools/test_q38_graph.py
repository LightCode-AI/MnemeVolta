# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free TP2 graph tests. Run with two visible CUDA devices."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    import q38_graph as graph
    import q38_model as model
    import q38_tp as tp


@unittest.skipIf(SKIP is not None, SKIP or '')
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not cls.count:
            raise unittest.SkipTest('no CUDA device')

    def test_missing_peer_and_wrap_are_sticky(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                self._missing_peer(compact)

    def _missing_peer(self, compact):
        mail = graph._mailbox(compact)
        for epoch in (0, 0xffffffff):
            link = graph._Exchange(0, mail, compact)
            link.state[:, 0].fill(np.uint32(epoch))
            x = cp.ones((1, model.HIDDEN), cp.float32)
            local = x.copy()
            link.residual(x, local, 1024)  # no peer: must not hang
            self.assertTrue(np.isnan(x.get()).all())
            state = link.state.get()
            self.assertTrue(state[:, 1].all())
            x.fill(0)
            link.residual(x, local, 1024)
            np.testing.assert_array_equal(link.state.get(), state)
            self.assertTrue(np.isnan(x.get()).all())

    def test_compact_probe_never_certifies_other_packets(self):
        # Simulate a peer that has published lane 0 but not the rest of
        # every warp. No packet except the tagged FP16 pair is usable.
        mail = graph._mailbox(True)
        link = graph._Exchange(0, mail, True)
        peer = mail.reshape(2, 2, -1)[1, 1]
        peer[::32] = (1 << 32) | 0x40003c00  # epoch 1; (1., 2.)
        x = cp.ones((1, model.HIDDEN), cp.float32)
        local = cp.full_like(x, 1.0001)  # rounds to exactly one
        link.residual(x, local, 1024)
        result = x.get().reshape(-1, 64)
        self.assertTrue((result[:, :2] == [3., 4.]).all())
        self.assertTrue(np.isnan(result[:, 2:]).all())
        self.assertTrue(link.state.get()[:, 1].all())

    def test_winner_checks_finiteness_ties_and_padding(self):
        _, best, finish = graph._kernels()
        rows, offset, n = 124160, 124160, model.ACTIVE_VOCAB - 124160
        scores = cp.full(rows, -2, cp.float32)
        scores[n:] = cp.nan
        scores[65537] = scores[406] = -1
        partial = cp.empty((256, 2), cp.uint32)
        state = cp.zeros((20, 2), cp.uint32)
        result = cp.zeros(3, cp.uint32)
        for bad in (None, np.nan, np.inf, -np.inf):
            if bad is not None:
                scores[n-1] = bad
            best((256,), (256,), (scores, np.int32(n), np.int32(offset), partial))
            finish((1,), (256,), (partial, state, np.int32(len(state)), result))
            host = result.get()
            self.assertEqual(host[2], 0)
            if bad is None:
                self.assertEqual(host.view(np.float32)[0], -1)
                self.assertEqual(host[1], offset + 406)
            else:
                self.assertFalse(np.isfinite(host.view(np.float32)[0]))

    def test_5120_residual_graphs(self):
        if self.count < 2:
            self.skipTest('requires two GPUs')
        for compact in (False, True):
            with self.subTest(compact=compact):
                self._residual_graphs(compact)

    def _residual_graphs(self, compact):
        rng = np.random.default_rng(42)
        devices = [cp.cuda.Device(i) for i in range(2)]
        rounds = 128
        mail = graph._mailbox(compact)
        self.assertEqual(mail.nbytes, (80 if compact else 160) * 1024)
        values = rng.standard_normal((2, rounds, model.HIDDEN), dtype=np.float32)
        # Rounding ties, small values and a sum that would overflow if added in half.
        values[0, :, :4] = [1 + 2**-11, -1 - 3 * 2**-11, 2**-24, 65504.]
        values[1, :, :4] = [2**-12, 2**-23, -2**-25, 1.e4]
        wire = values.astype(np.float16).astype(np.float32) if compact else values
        expected = rng.standard_normal((1, model.HIDDEN), dtype=np.float32)
        streams, links, xs, local, graphs = [], [], [], [], []
        for r, device in enumerate(devices):
            with device:
                stream = cp.cuda.Stream(non_blocking=True)
                streams.append(stream)
                with stream:
                    links.append(graph._Exchange(r, mail, compact))
                    xs.append(cp.asarray(expected, blocking=True))
                    local.append(cp.asarray(values[r], blocking=True))
                    links[r].residual(xs[r], local[r][:1], 0)
                    stream.synchronize()
                    stream.begin_capture()
                    for i in range(rounds):
                        links[r].residual(xs[r], local[r][i:i+1])
                    graphs.append(stream.end_capture())
                    graphs[r].upload(stream)
                    stream.synchronize()
        for replay in range(4):
            for r in ((0, 1) if replay % 2 else (1, 0)):
                with devices[r]:
                    graphs[r].launch(streams[r])
            for v in wire[0] + wire[1]:
                expected += v
            for r, device in enumerate(devices):
                with device:
                    streams[r].synchronize()
                    np.testing.assert_array_equal(xs[r].get().view(np.uint32), expected.view(np.uint32))
                    state = links[r].state.get()
                    self.assertTrue((state[:, 0] == rounds * (replay + 1)).all())
                    self.assertFalse(state[:, 1].any())

    def _check_states(self, actual, ref):
        self.assertEqual(actual.position, ref.position)
        for r, device in enumerate(actual.devices):
            with device:
                for layer, other in zip(actual.groups[r], ref.groups[r], strict=True):
                    a, b = layer.attention, other.attention
                    self.assertEqual(a.pos, ref.position)
                    for field in (('k_cache', 'v_cache') if layer.full else ('state', 'history')):
                        x, y = getattr(a, field), getattr(b, field)
                        if layer.full:
                            x, y = x[:a.pos], y[:a.pos]
                        np.testing.assert_array_equal(x.get(), y.get(), err_msg=f'rank {r} {field}')

    def test_live_tp_layers_prefill_capture_reset_and_reuse(self):
        if self.count != 2:
            self.skipTest('TPTarget needs exactly two visible GPUs')
        for compact in (False, True):
            with self.subTest(compact=compact):
                self._live_tp(compact)

    def _live_tp(self, compact):
        # Reuse the synthetic GGUF generator from the ordinary TP2 tests.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_q38_tp import SKIP as gguf_skip, tensor
        if gguf_skip:
            self.skipTest(gguf_skip)
        rng = np.random.default_rng(38)
        import q38_exchange
        with patch.object(model, 'HIDDEN', 256), patch.object(model, 'FFN', 512), \
                patch.object(q38_exchange, 'HIDDEN', 256), \
                patch.object(tp, 'HIDDEN', 256), patch.object(graph, 'HIDDEN', 256), \
                patch.object(tp, 'CONTEXTS', (64,)), patch.object(tp, 'TRUNK', 4):
            tensors = {}
            for i in range(4):
                for name, shape in model.layer_shapes(i).items():
                    t = tensor(shape, 0 if len(shape) == 1 or shape[0] == 4 else 8, rng)
                    if name == 'ssm_a':
                        t.data[:] = -np.abs(t.data)
                    tensors[f'blk.{i}.{name}'] = t
            tensors['output_norm.weight'] = tensor((256,), 0, rng)
            for name in ('token_embd.weight', 'output.weight'):
                tensors[name] = tensor((256, 16), 8, rng)
            ref = tp.TPTarget(tensors, context=64, graph=False, half_link=compact)
            target = tp.TPTarget(tensors, context=64, graph=True, half_link=compact)
            target.active_vocab = ref.active_vocab = 11
            for obj in (target, ref):
                obj.greedy(0, [0, 1, 2], 'prefill')
            # Construct after prefill and prove that capture/JIT didn't advance
            # GDN or scribble over the prefix. Then use the normal greedy API.
            with patch.object(graph, 'COMPACT', compact):
                target.decode_graph = g = graph.DecodeGraph(target)
            self.assertIs(g.compact, compact)  # no global option read on replay
            self._check_states(target, ref)
            with target.devices[0]:
                x0, _ = target._embed([1])
                with self.assertRaises(ValueError):
                    g.step(x0, 0)
                with self.assertRaises(ValueError):
                    g.step(x0, 3, np.zeros(3, np.int32))
            for device in target.devices:
                with device:
                    cp.get_default_memory_pool().free_all_blocks()
            for i in range(16):
                if i == 10:
                    target.reset(0)
                    ref.reset(0)
                ids = [i % 11] if i != 5 else [1, 2, 3]
                mode = 'prefill' if len(ids) > 1 else 'decode'
                results = []
                for obj in (target, ref):
                    if i == 4:
                        with obj.devices[0]:
                            x, _ = obj._embed(ids)
                        axes = np.array([[1, 2, 6]], dtype=np.int32)
                        with patch.object(obj, '_embed', return_value=(x, axes)):
                            results.append(obj.greedy(0, ids, mode))
                    else:
                        results.append(obj.greedy(0, ids, mode))
                self.assertIs(type(results[0]), int)
                self.assertEqual(results[0], results[1])
                self.assertIs(target.decode_graph, g)
                self._check_states(target, ref)

            # All active rows tie across both GPUs. Non-finite active logits
            # must fail closed and must not commit a new position.
            for r, device in enumerate(target.devices):
                with device:
                    target.heads[r][0].fill(0)
            self.assertEqual(target.greedy(0, [0], 'decode'), 0)
            before = target.position
            with target.devices[1]:
                target.norms[1].fill(cp.nan)
            with self.assertRaises(FloatingPointError):
                target.greedy(0, [1], 'decode')
            self.assertEqual(target.position, before)
            with self.assertRaises(RuntimeError):
                target.greedy(0, [1], 'decode')


if __name__ == '__main__':
    unittest.main()
