# SPDX-License-Identifier: Apache-2.0
"""NextN layout and checkpoint-free GPU0 and TP2 proposal differentials."""

import os
from pathlib import Path
import sys
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_model as model
import q38_nextn as nextn
import q38_tp as tp


def block_shapes():
    return model.layer_shapes(3) | {
        'nextn.eh_proj.weight': (10240, 5120),
        'nextn.enorm.weight': (5120,), 'nextn.hnorm.weight': (5120,),
        'nextn.shared_head_norm.weight': (5120,),
    }


class LayoutTests(unittest.TestCase):
    def test_only_pinned_shared_head_block(self):
        tensors = []
        for name, shape in block_shapes().items():
            kind = 'F32' if name.endswith('norm.weight') else 'Q6_K'
            if name in ('attn_k.weight', 'attn_v.weight'):
                kind = 'Q8_0'
            tensors.append(SimpleNamespace(name='blk.64.' + name, shape=shape,
                                           tensor_type=SimpleNamespace(name=kind)))
        reader = SimpleNamespace(tensors=tensors)
        weights = nextn._layout(reader)
        self.assertEqual(len(weights), 15)
        with self.assertRaises(ValueError):
            nextn._layout(SimpleNamespace(tensors=tensors[:-1]))
        for name in ('nextn.embed_tokens.weight', 'nextn.shared_head_head.weight', 'attn_q.weight'):
            with self.assertRaises(ValueError):
                nextn._layout(SimpleNamespace(tensors=tensors + [SimpleNamespace(name='blk.64.' + name)]))
        with patch.object(weights['attn_v.weight'].tensor_type, 'name', 'Q6_K'), self.assertRaises(ValueError):
            nextn._layout(reader)
        with patch.object(weights['nextn.eh_proj.weight'], 'shape', (5120, 10240)), self.assertRaises(ValueError):
            nextn._layout(reader)


class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np, tensor
        try:
            import cupy as cp
            import numpy as np
            from test_q38_tp import SKIP, tensor
        except (ImportError, OSError) as exc:
            raise unittest.SkipTest(str(exc)) from exc
        try:
            if SKIP or cp.cuda.runtime.getDeviceCount() < 1:
                raise unittest.SkipTest(SKIP or 'Requires a CUDA GPU')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def _target(self, rng, *, dual=False, repair=False):
        def make(name, shape, kind):
            t = tensor(shape, kind, rng)
            t.name = name
            if kind == 14:
                t.data.reshape(-1, 210)[:, -2:] = np.array([8e-6], np.float16).view(np.uint8)
            if kind == 12:
                t.data.reshape(-1, 144)[:, :4] = np.array([.001, .001], np.float16).view(np.uint8)
            return t

        tensors = []
        for name, shape in block_shapes().items():
            kind = 0 if len(shape) == 1 else 8 if name in ('attn_k.weight', 'attn_v.weight') else 14
            tensors.append(make('blk.64.' + name, shape, kind))
        output = make('output.weight', (5120, 64), 14)
        # A failure to mask padded rows will now raise, not just lose a tie.
        output.data[61:].reshape(-1, 210)[:, -2:] = np.array([np.nan], np.float16).view(np.uint8)
        embedding = make('token_embd.weight', (5120, 64), 12)
        target = SimpleNamespace(context=544, active_vocab=61, image=None, use_graph=True,
                                 norms=[cp.asarray(rng.standard_normal(5120, dtype=np.float32))],
                                 embedding=model._weights(embedding, stage=True),
                                 heads=[model._weights(tp._shard(output, output.name, 0))])
        reader = SimpleNamespace(tensors=tensors + [output, embedding])
        with patch.dict(os.environ, Q38_NEXTN_TP_HEAD='0', Q38_NEXTN_REPAIR='0'):
            draft = nextn.NextN(target, reader)
            if repair:
                # Independent KV and carry; the reference never proposes.
                with patch.dict(os.environ, Q38_NEXTN_REPAIR='1'):
                    candidate = nextn.NextN(target, reader)
                self.assertFalse(draft.repair_enabled)
                self.assertTrue(candidate.repair_enabled)
                return target, draft, candidate
        self.assertIs(draft._heads[0], target.heads[0])
        self.assertIs(draft.embedding, target.embedding)
        if dual:
            with patch.dict(os.environ, Q38_NEXTN_TP_HEAD='1'):
                with self.assertRaisesRegex(ValueError, 'GPU1'):
                    nextn.NextN(target, reader)
                target.heads.append(draft._heads[1])  # right shape, wrong device
                with self.assertRaisesRegex(ValueError, 'GPU1'):
                    nextn.NextN(target, reader)
                with cp.cuda.Device(1):
                    target.heads[1] = model._weights(tp._shard(output, output.name, 1))
                with patch.object(nextn, '_shard', side_effect=AssertionError('duplicated head')):
                    split = nextn.NextN(target, reader)
                for rank in (0, 1):
                    self.assertIs(split._heads[rank], target.heads[rank])
                return target, draft, split
        return target, draft

    def test_verified_suffix_graph_and_fallback(self):
        import q38_dyn
        import q38_quant
        import q38_vector

        rng = np.random.default_rng(1538)
        with (cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True), patch.object(model, 'FFN', 512),
              patch.object(q38_quant, 'VECTOR', True), patch.object(q38_vector, 'DP4A', False),
              patch.object(q38_dyn, 'SHARE_KV', True)):
            target, ref, draft = self._target(rng, repair=True)

            def hidden(n):
                return cp.asarray(rng.standard_normal((n, 5120), dtype=np.float32), blocking=True)

            def check():
                self.assertEqual(draft.pos, ref.pos)
                cp.testing.assert_array_equal(draft._pending.view(cp.uint32), ref._pending.view(cp.uint32))
                for s, end in enumerate(ref.pos):
                    for name in ('k_cache', 'v_cache'):
                        actual = getattr(draft._kv[s], name)[:end]
                        expected = getattr(ref._kv[s], name)[:end]
                        cp.testing.assert_array_equal(actual.view(cp.uint16), expected.view(cp.uint16))

            def propose(slots):
                anchors = rng.integers(0, target.active_vocab, len(slots)).tolist()
                for s in slots:
                    for cache in (draft._kv[s].k_cache, draft._kv[s].v_cache):
                        cache[draft.pos[s]:draft.pos[s]+3].fill(cp.nan)
                guesses = (draft.propose_pair(anchors) if len(slots) == 2 else
                           [draft.propose(slots[0], anchors[0])])
                check()  # even the first lazy capture must not publish
                return [[a, *pair] for a, pair in zip(anchors, guesses, strict=True)]

            def verify(slots, rows, counts, raw, *, repair):
                for i, (s, n) in enumerate(zip(slots, counts, strict=True)):
                    raw[3*i+n:3*i+3].fill(cp.nan)  # rejected verifier scratch
                    for cache in (draft._kv[s].k_cache, draft._kv[s].v_cache):
                        cache[draft.pos[s]+1:draft.pos[s]+3].fill(-123)  # never trust d1 KV
                    ref.commit(s, rows[i][:n], raw[3*i:3*i+n])
                self.assertEqual(draft.try_repair(slots, rows, counts, raw), repair)
                if not repair:
                    for i, (s, n) in enumerate(zip(slots, counts, strict=True)):
                        draft.commit(s, rows[i][:n], raw[3*i:3*i+n])
                raw.fill(cp.nan)  # target storage can now be reused
                check()
                for s, n in zip(slots, counts, strict=True):
                    if n == 3:
                        continue
                    for cache in (draft._kv[s].k_cache, draft._kv[s].v_cache):
                        self.assertTrue(bool((cache[draft.pos[s]:draft.pos[s]+3-n] == -123).all()))

            for s, ids in enumerate(([7, 8, 9], [5])):
                raw = hidden(len(ids))
                for d in (ref, draft):
                    d.prefill(s, ids, raw)
            for slots in ((0,), (1,), (0, 1)):
                for counts in product((1, 2, 3), repeat=len(slots)):
                    with self.subTest(slots=slots, counts=counts):
                        verify(slots, propose(slots), counts, hidden(3 * len(slots)), repair=True)

            # Even changing only a rejected id invalidates the entire pair.
            rows = propose((0, 1))
            changed = [row[:] for row in rows]
            changed[1][2] = (changed[1][2] + 1) % target.active_vocab
            raw = hidden(6)
            self.assertFalse(draft.try_repair((0, 1), changed, (3, 1), raw))
            verify((0, 1), rows, (3, 1), raw, repair=False)  # cannot retry a miss
            rows = propose((1,))
            rows[0][0] = (rows[0][0] + 1) % target.active_vocab
            verify((1,), rows, (2,), hidden(3), repair=False)
            padded = hidden(4).reshape(-1)[1:3*5120+1].reshape(3, 5120)
            for raw in (padded, hidden(6)[::2]):
                verify((0,), propose((0,)), (3,), raw, repair=False)
            for mod, name, value in ((q38_quant, 'VECTOR', False), (q38_vector, 'DP4A', True)):
                rows = propose((1,))
                with patch.object(mod, name, value):
                    verify((1,), rows, (1,), hidden(3), repair=False)
            # The lazy proposal graph itself may have captured the wrong
            # singleton reduction. Restoring VECTOR does not fix that graph.
            with patch.dict(draft._steps, clear=True):
                with patch.object(q38_quant, 'VECTOR', False):
                    propose((0,))
                verify((0,), propose((0,)), (2,), hidden(3), repair=False)

            # A failed intervening operation must consume the fast path even
            # though neither cursor changed and the original ids still match.
            for op in (lambda: draft.commit(1, [], hidden(1)), lambda: draft.propose(2, 0),
                       lambda: draft.prefill(0, [0], hidden(2))):
                rows = propose((0,))
                with self.assertRaises(ValueError):
                    op()
                verify((0,), rows, (2,), hidden(3), repair=False)
            rows = propose((1,))
            propose((0,))
            verify((1,), rows, (3,), hidden(3), repair=False)
            rows = propose((0, 1))
            self.assertFalse(draft.try_repair((0, 1), rows, (3, 0), hidden(6)))
            check()
            verify((0, 1), rows, (1, 3), hidden(6), repair=False)
            rows = propose((1,))
            for d in (ref, draft):
                d.reset(0)
            verify((1,), rows, (1,), hidden(3), repair=False)

    def test_tp_head_two_steps_stream_switch_and_commit(self):
        if cp.cuda.runtime.getDeviceCount() < 2:
            self.skipTest('Requires two CUDA GPUs')
        import q38_quant
        import q38_vector

        rng = np.random.default_rng(238)
        with (cp.cuda.Device(0), patch.object(model, 'FFN', 512),
              patch.object(q38_quant, 'VECTOR', True), patch.object(q38_vector, 'DP4A', False)):
            target, serial, split = self._target(rng, dual=True)
            for slot, ids in enumerate(([3, 5, 7], [17])):
                raw = cp.asarray(rng.standard_normal((len(ids), 5120), dtype=np.float32))
                for draft in (serial, split):
                    draft.prefill(slot, ids, raw)
            # The first call captures at nonempty, unequal positions. Swap
            # caller streams on both ranks and replay at different cursors.
            for n, anchors in enumerate(([4, 9], [11, 55], [8, 2]), 1):
                expected = serial.propose_pair(anchors)
                cp.cuda.get_current_stream().synchronize()
                with (cp.cuda.Device(1), cp.cuda.Stream(non_blocking=True) as remote,
                      cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True) as local):
                    self.assertEqual(split.propose_pair(anchors), expected)
                    self.assertEqual(cp.cuda.runtime.getDevice(), 0)
                    self.assertEqual(cp.cuda.get_current_stream().ptr, local.ptr)
                    step = split._steps[0, 1]
                    h = step._h.get()
                    np.testing.assert_array_equal(h, serial._steps[0, 1]._h.get())
                    with cp.cuda.Device(1):
                        self.assertEqual(cp.cuda.get_current_stream().ptr, remote.ptr)
                        np.testing.assert_array_equal(step._head._right.h.get(), h)
                self.assertEqual(split.pos, serial.pos)
                cp.testing.assert_array_equal(split._pending, serial._pending)
                for slot, count in enumerate((n, 4 - n)):
                    self.assertEqual(split.propose(slot, anchors[slot]), expected[slot])
                    ids = [anchors[slot], *expected[slot]][:count]
                    raw = cp.asarray(rng.standard_normal((count, 5120), dtype=np.float32))
                    for draft in (serial, split):
                        draft.commit(slot, ids, raw)
                    end = serial.pos[slot]
                    for key in ('k_cache', 'v_cache'):
                        cp.testing.assert_array_equal(getattr(split._kv[slot], key)[:end],
                                                      getattr(serial._kv[slot], key)[:end])

            # Exercise the eager path too. All zero scores must choose id 0
            # even though the right shard also has a valid winner and NaN padding.
            h = cp.zeros((2, 5120), cp.float32)
            with patch.object(split, '_graph', False):
                eager = nextn._TPHead(split, h)
            for head in (eager, step._head):
                head._left.h.fill(0)
                self.assertEqual(head.predict(), [0, 0])
                head._left.h[1].fill(np.nan)
                with self.assertRaisesRegex(FloatingPointError, 'Non-finite NextN'):
                    head.predict()
                self.assertEqual(cp.cuda.runtime.getDevice(), 0)

    def test_chunking_shift_two_steps_and_verified_replay(self):
        import q38_attn
        import q38_dyn
        import q38_quant
        import q38_vector
        from q38_fuse import norm

        rng = np.random.default_rng(6438)
        with (cp.cuda.Device(0), patch.object(model, 'FFN', 512),
              patch.object(q38_quant, 'VECTOR', True), patch.object(q38_vector, 'DP4A', False),
              patch.object(q38_dyn, 'SHARE_KV', True)):
            target, draft = self._target(rng)
            w = draft._w
            caches = [q38_attn.GQA(target.context) for _ in range(2)]
            carry = [cp.zeros((1, 5120), cp.float32) for _ in caches]

            def step(slot, token, previous):
                # Independent singleton oracle. Use an ordinary full dense
                # layer even for prompt/committed rows (no KV-only shortcut).
                emb, kind = target.embedding
                e = q38_quant.dequantize(cp.asarray(emb[[token]]), kind).astype(cp.float32)
                eh = cp.hstack((norm(e, w['nextn.enorm.weight']), norm(previous, w['nextn.hnorm.weight'])))
                x = model._project(eh, w['nextn.eh_proj.weight'])
                layer = tp._Layer.__new__(tp._Layer)
                layer.full = layer.fused = True
                layer.attention, layer.params = caches[slot], w
                x += layer.attn(x, None)
                x += layer.ffn(x)
                return norm(x, w['nextn.shared_head_norm.weight'])

            def predict(slot, anchor):
                start = caches[slot].pos
                token, previous = anchor, carry[slot]
                predicted = []
                for _ in range(2):
                    previous = step(slot, token, previous)
                    logits = cp.hstack([model._project(previous, head) for head in draft._heads])
                    token = int(logits[0, :target.active_vocab].argmax())
                    predicted.append(token)
                caches[slot].pos = start
                return tuple(predicted)

            def check():
                self.assertEqual(draft.pos, [c.pos for c in caches])
                for slot, cache in enumerate(caches):
                    n = cache.pos
                    cp.testing.assert_array_equal(draft._pending[slot], carry[slot][0])
                    cp.testing.assert_array_equal(draft._kv[slot].k_cache[:n], cache.k_cache[:n])
                    cp.testing.assert_array_equal(draft._kv[slot].v_cache[:n], cache.v_cache[:n])

            def append(slot, ids, *, commit=False):
                raw = cp.asarray(rng.standard_normal((len(ids), 5120), dtype=np.float32))
                for i, token in enumerate(ids):
                    step(slot, token, carry[slot])
                    carry[slot] = norm(raw[i:i+1], target.norms[0])
                with patch.object(nextn, '_linear', wraps=nextn._linear) as project:
                    (draft.commit if commit else draft.prefill)(slot, ids, raw)
                    self.assertEqual([id(c.args[1]) for c in project.call_args_list],
                                     [id(w[name + '.weight']) for name in ('nextn.eh_proj', 'attn_k', 'attn_v')])
                raw.fill(np.nan)  # the worker can now reuse the target's scratch
                check()

            append(0, [6, 11, 3, 2])
            append(1, [17])
            append(0, [23, 16])
            append(1, [14], commit=True)  # bypass without a preceding proposal
            for count in (1, 2, 3):
                anchors = rng.integers(0, target.active_vocab, 2).tolist()
                expected = [predict(s, anchor) for s, anchor in enumerate(anchors)]
                self.assertEqual(draft.propose_pair(anchors), expected)
                self.assertEqual([draft.propose(s, t) for s, t in enumerate(anchors)], expected)
                check()
                append(0, [anchors[0], *expected[0]][:count], commit=True)
                append(1, [anchors[1], *expected[1]][:4-count], commit=True)
            draft.reset(0)
            caches[0].reset()
            carry[0].fill(0)
            check()
            with self.assertRaises(ValueError):
                draft.propose_pair([4, 8])
            append(0, [1, 2, 3])
            self.assertEqual(draft.propose_pair([5, 6]), [predict(0, 5), predict(1, 6)])
            for slot, ids, raw in ((-1, [2], carry[0]), (0, [], carry[0]), (0, [61], carry[0]),
                                   (0, [1, 2], carry[0]), (1, [2], carry[1].astype(cp.float16)),
                                   (1, [0] * 4, cp.zeros((4, 5120), cp.float32))):
                with self.assertRaises(ValueError):
                    draft.commit(slot, ids, raw)
            check()

            # Cross the internal 512-row work boundary, ending exactly at
            # capacity. The final singleton must use main h[511], not zero.
            start = target.context - 513
            draft.reset(0)
            draft.prefill(0, [2] * start, cp.ones((start, 5120), cp.float32))
            raw = cp.asarray(rng.standard_normal((513, 5120), dtype=np.float32))
            draft.prefill(0, [7] * 513, raw)
            self.assertEqual(draft.pos[0], target.context)
            cp.testing.assert_array_equal(draft._pending[0:1], norm(raw[-1:], target.norms[0]))
            # Only the final KV write is relevant; make earlier oracle rows finite.
            caches[0].k_cache.fill(0)
            caches[0].v_cache.fill(0)
            caches[0].pos = target.context - 1
            step(0, 7, norm(raw[-2:-1], target.norms[0]))
            cp.testing.assert_array_equal(draft._kv[0].k_cache[-1], caches[0].k_cache[-1])
            cp.testing.assert_array_equal(draft._kv[0].v_cache[-1], caches[0].v_cache[-1])
            with self.assertRaises(ValueError):
                draft.propose(0, 3)
            with self.assertRaises(ValueError):
                draft.commit(0, [3], raw[:1])


if __name__ == '__main__':
    unittest.main()
