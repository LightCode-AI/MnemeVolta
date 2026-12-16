# SPDX-License-Identifier: Apache-2.0
"""Compare TP verification to independent live singleton graphs, including partial commits."""

from contextlib import contextmanager
from copy import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


class VerifyGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np, tensor
        try:
            import cupy as cp
            import numpy as np
            from test_q38_tp import SKIP, tensor
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(str(e)) from e
        try:
            if SKIP or cp.cuda.runtime.getDeviceCount() != 2:
                raise unittest.SkipTest(SKIP or 'Requires two GPUs')
        except cp.cuda.runtime.CUDARuntimeError as e:
            raise unittest.SkipTest(str(e)) from e

    @contextmanager
    def _targets(self):
        import q38_model as model
        import q38_tp as tp
        import q38_quant
        import q38_vector
        import q38_graph
        rng = np.random.default_rng(3819)
        with (patch.object(tp, 'TRUNK', 4), patch.object(model, 'FFN', 512),
              patch.object(tp, 'CONTEXTS', (32,)), patch.object(q38_quant, 'VECTOR', True),
              patch.object(q38_vector, 'DP4A', False), patch.object(q38_graph, 'COMPACT', True)):
            tensors = {}
            for i in range(4):
                for name, shape in model.layer_shapes(i).items():
                    raw = len(shape) == 1 or shape[0] == 4
                    t = tensor(shape, 0 if raw else 8, rng)
                    if name == 'ssm_a':
                        t.data[:] = -np.abs(t.data)
                    if not raw:
                        # Keep the toy model's three successive GDN outputs finite.
                        t.data.reshape(-1, 34)[:, :2] = np.array([.00005], np.float16).view(np.uint8)
                    tensors[f'blk.{i}.{name}'] = t
            tensors['output_norm.weight'] = tensor((5120,), 0, rng)
            for name in ('token_embd.weight', 'output.weight'):
                tensors[name] = tensor((5120, 64), 8, rng)
            ref, candidate = [tp.TPTarget(tensors, context=32, graph=True, fused=True, half_link=True)
                              for _ in range(2)]
            del tensors
            for obj in (ref, candidate):
                obj.active_vocab = 61
            yield rng, ref, candidate

    @staticmethod
    def _slot(target):
        """Share weights only; each sequence gets independent attention and graph."""
        from q38_attn import GDN, GQA

        slot = copy(target)
        slot.groups = []
        slot.decode_graph = None
        for device, group in zip(slot.devices, target.groups, strict=True):
            with device:
                layers = [copy(layer) for layer in group]
                for layer in layers:
                    layer.attention = GQA(slot.context, 2) if layer.full else GDN(2)
                slot.groups.append(layers)
        return slot

    def _check_state(self, candidate, ref):
        self.assertEqual(candidate.position, ref.position)
        for r, device in enumerate(ref.devices):
            with device:
                for a, b in zip(candidate.groups[r], ref.groups[r], strict=True):
                    self.assertEqual(a.attention.pos, ref.position)
                    for field in (('k_cache', 'v_cache') if a.full else ('state', 'history')):
                        x, y = getattr(a.attention, field), getattr(b.attention, field)
                        if a.full:
                            x, y = x[:ref.position], y[:ref.position]
                        cp.testing.assert_array_equal(x, y)

    def test_replay_and_partial_commits(self):
        from q38_verify_graph import VerifyGraph

        with self._targets() as (rng, ref, candidate):
            for obj in (ref, candidate):
                obj.greedy(0, [2, 3, 4], 'prefill')
            graph = VerifyGraph(candidate)
            self._check_state(candidate, ref)
            for count in (1, 2, 4, 3, 0, 4, 1):
                if count == 0:
                    ref.reset(0)
                    candidate.reset(0)
                    continue
                ids = rng.integers(0, 61, 4).tolist()
                with candidate.devices[0]:
                    x, _ = candidate._embed(ids)
                pred = graph.step(x, candidate.position)
                with self.assertRaises(RuntimeError):
                    graph.step(x, candidate.position)
                with self.assertRaises(ValueError):
                    graph.commit(0)
                graph.commit(count)
                candidate.position += count
                expected = [ref.greedy(0, [i], 'decode') for i in ids[:count]]
                self.assertEqual(expected, pred[:count])
                self._check_state(candidate, ref)
                # The next input must be able to overwrite a rejected suffix.
                self.assertEqual(candidate.greedy(0, [0], 'decode'), ref.greedy(0, [0], 'decode'))
                self._check_state(candidate, ref)

    def test_two_slots_independent_cursors_hidden_and_rollback(self):
        from q38_verify_graph import VerifyGraph

        with self._targets() as (rng, ref, candidate):
            refs = (ref, self._slot(ref))
            live = (candidate, self._slot(candidate))
            for slot, prefix in enumerate(([1, 2, 3, 4, 5, 6, 7], [11, 13])):
                for obj in (live[slot], refs[slot]):
                    obj.greedy(0, prefix, 'prefill')
            with self.assertRaises(ValueError):
                VerifyGraph(candidate, copy(candidate))  # aliases live caches
            graph = VerifyGraph(*live)
            views = [graph.hidden(r) for r in (0, 1)]
            for r, view in enumerate(views):
                self.assertEqual((view.shape, view.device.id), ((6, 5120), r))
                self.assertEqual(graph._ranks[r]._link.tiles, 60)

            for counts in ((1, 3), (3, 2), (2, 1), (3, 3)):
                if counts == (2, 1):
                    live[0].reset(0)  # reset just one slot, reuse the captured graph
                    refs[0].reset(0)
                pos = tuple(t.position for t in live)
                ids = rng.integers(0, 61, 6).tolist()
                with candidate.devices[0]:
                    x, _ = candidate._embed(ids)
                with self.assertRaises(ValueError):
                    graph.step(x, (pos[0], pos[1] + 1))
                pred = graph.step(x, pos)
                self.assertEqual(len(pred), 6)
                with self.assertRaises(RuntimeError):
                    graph.step(x, pos)
                for invalid in ((1, 0), (4, 1), (1, 1, 1)):
                    with self.assertRaises(ValueError):
                        graph.commit(invalid)
                for a, b in zip(live, refs):
                    self._check_state(a, b)  # no state published by replay or bad commits
                graph.commit(counts)
                self.assertEqual(tuple(t.position for t in live), pos)
                with self.assertRaises(RuntimeError):
                    graph.commit(counts)
                for slot, (a, b, count) in enumerate(zip(live, refs, counts)):
                    a.position += count
                    for j in range(count):
                        i = slot * 3 + j
                        self.assertEqual(b.greedy(0, [ids[i]], 'decode'), pred[i])
                        for r, device in enumerate(b.devices):
                            with device:
                                self.assertEqual(graph.hidden(r).data.ptr, views[r].data.ptr)
                                raw = b.decode_graph._ranks[r].x
                                cp.testing.assert_array_equal(views[r][i:i+1].view(cp.uint32),
                                                              raw.view(cp.uint32))
                    self._check_state(a, b)

            # Both smaller graph shapes must be able to take over live caches
            # without changing the other slot or inheriting a stale cursor.
            pair = VerifyGraph(*live, rows=1)
            with candidate.devices[0]:
                x, _ = candidate._embed([17, 19])
            pred = pair.step(x, tuple(t.position for t in live))
            pair.commit((1, 1))
            for i, (a, b) in enumerate(zip(live, refs)):
                a.position += 1
                self.assertEqual(pred[i], b.greedy(0, [[17, 19][i]], 'decode'))
                self._check_state(a, b)

            single = VerifyGraph(candidate, rows=3)
            with candidate.devices[0]:
                x, _ = candidate._embed([47, 48, 49])
            pred = single.step(x, candidate.position)
            single.commit(2)
            candidate.position += 2
            self.assertEqual(pred[:2], [ref.greedy(0, [i], 'decode') for i in (47, 48)])
            self._check_state(candidate, ref)
            self._check_state(live[1], refs[1])

            # A fault confined to the final speculative row poisons the entire
            # paired graph, even if both slots would have declined that row.
            with candidate.devices[0]:
                x, _ = candidate._embed([10, 11, 12, 13, 14, 15])
                x[-1].fill(cp.nan)
            pos = tuple(t.position for t in live)
            with self.assertRaises(FloatingPointError):
                graph.step(x, pos)
            with self.assertRaises(RuntimeError):
                graph.commit((1, 1))
            with self.assertRaises(RuntimeError):
                graph.step(x, pos)
            for a, b in zip(live, refs):
                self._check_state(a, b)


if __name__ == '__main__':
    unittest.main()
