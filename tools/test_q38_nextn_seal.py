# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free tests for Seal4 draft proposals and cache publication."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))

try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    import q38_nextn as nextn
    import q38_nextn_seal as sealed
    from q38_nextn import HIDDEN, _Step
    from q38_nextn_seal import SealNextN, _SealKV, _SealRepair, _SealStep
    from q38_seal import SealGQA, _boundary
    SKIP = None


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealDraftOfflineTests(unittest.TestCase):
    def test_256k_storage_shapes_without_cuda_allocation(self):
        def record(shape, dtype):
            return SimpleNamespace(shape=shape, nbytes=np.prod(shape).item() * np.dtype(dtype).itemsize)

        model = SealNextN.__new__(SealNextN)
        model.context = 262144
        with patch.object(cp, 'empty', side_effect=record) as empty:
            left, right = model._make_kv()
        self.assertEqual(empty.call_count, 8)
        for cache in (left, right):
            self.assertIsInstance(cache, SealGQA)
            self.assertEqual(cache._raw.shape, (2, 512, 4, 256))
            self.assertEqual(cache._codes.shape, (2, 65536, 2048))
            self.assertEqual(cache.cache_bytes, 296222720)
            self.assertFalse(hasattr(cache, 'k_cache'))
        self.assertIsNot(left._raw, right._raw)
        with patch.dict('os.environ', Q38_SEAL_NEXTN_GRAPH='0'):
            self.assertFalse(model._use_graph(SimpleNamespace(use_graph=True)))
        with patch.dict('os.environ', Q38_SEAL_NEXTN_GRAPH='1'):
            self.assertTrue(model._use_graph(SimpleNamespace(use_graph=True)))
            self.assertFalse(model._use_graph(SimpleNamespace(use_graph=False)))

    def test_rebuild_before_second_proposal_row_exceeds_warmup_bucket(self):
        from q38_nextn_seal import _proposal_depth

        model = SealNextN.__new__(SealNextN)
        model.context, model.pos, model._steps, model._graph = 262144, [2048, 2048], {}, True
        model._make_step = lambda slots: SimpleNamespace(depth=_proposal_depth(model, slots))
        warm = model._get_step((0, 1))
        self.assertEqual(warm.depth, 8192)
        model.pos[0] = 8190
        self.assertIs(model._get_step((0, 1)), warm)
        model.pos[1] = 8191
        self.assertEqual(model._get_step((0, 1)).depth, 16384)
        self.assertEqual(model._get_step((0,)).depth, 8192)
        model.pos[0] = 8192
        self.assertEqual(model._get_step((0,)).depth, 16384)
        model.pos[:] = [262142, 1]
        self.assertEqual(model._get_step((0, 1)).depth, 262144)
        model.pos[:] = [7, 20]
        self.assertEqual(model._get_step((0, 1)).depth, 8192)
        self.assertEqual(len(model._steps), 2)

    def test_proposal_restores_live_cache_cursors_even_on_error(self):
        model = SimpleNamespace(pos=[383, 511], _kv=[SimpleNamespace(pos=383), SimpleNamespace(pos=511)])
        step = _SealStep.__new__(_SealStep)
        step.slots = (0, 1)
        step._views = step._make_views(model, step.slots)

        def run(*_):
            step._views[0].pos += 2
            step._views[1].pos += 1
            return [(1, 2), (3, 4)]

        with patch.object(_Step, 'propose', side_effect=run):
            self.assertEqual(step.propose(model, [6, 7]), [(1, 2), (3, 4)])
        self.assertEqual([kv.pos for kv in model._kv], [383, 511])

        def fail(*args):
            run(*args)
            raise FloatingPointError('non-finite')

        with patch.object(_Step, 'propose', side_effect=fail), self.assertRaises(FloatingPointError):
            step.propose(model, [6, 7])
        self.assertEqual([kv.pos for kv in model._kv], model.pos)

    def test_two_temporary_positions_cannot_evict_visible_raw_rows(self):
        for cursor in range(1, 262143):
            committed = _boundary(cursor - 1)
            for p in (cursor, cursor + 1):
                # A sink never overwrites anything. In the ring its only
                # possible committed victim is the most recent older alias.
                old = p - 384
                if old >= 128 and not old < committed:
                    self.fail(f'write at {p} would replace committed raw position {old}')

    def test_crossing_blocks_come_from_committed_raw_even_after_repair_writes(self):
        for p in range(1, 262142):
            prior = _boundary(p - 1)
            accepted = _boundary(p + 2)
            if accepted == prior:
                continue
            # A 1..3 row commit crosses at most once. The crossing depends
            # on old committed raw only, regardless of speculative d1 KV.
            self.assertEqual(accepted - prior, 16)
            self.assertLess(accepted, p)
            for t in (p, p + 1, p + 2):
                self.assertLess(t - 384, prior)

    def test_switch_and_capture_eligibility(self):
        m = SealNextN.__new__(SealNextN)
        m._graph, m._pending, m._output_norm = True, object(), object()
        m._w = {name: object() for name in ('nextn.enorm.weight', 'nextn.hnorm.weight',
                                          'attn_norm.weight')}
        with (patch.dict('os.environ', Q38_SEAL_NEXTN_REUSE_ANCHOR='0'),
              patch.object(sealed, '_fp32_vector', return_value=True) as mode,
              patch.object(sealed, '_aligned_fp32', return_value=True) as aligned):
            self.assertFalse(m._can_reuse_anchor())
            with patch.dict('os.environ', Q38_SEAL_NEXTN_REUSE_ANCHOR='1'):
                self.assertTrue(m._can_reuse_anchor())
                with patch.object(m, '_graph', False):
                    self.assertFalse(m._can_reuse_anchor())
                mode.return_value = False
                self.assertFalse(m._can_reuse_anchor())
                mode.return_value, aligned.return_value = True, False
                self.assertFalse(m._can_reuse_anchor())

        # Exercise the actual base-step capture gate without a CUDA device.
        m._graph = m.repair_enabled = True
        m._tp_head, m.active_vocab, m._heads = False, 20, None
        m.embedding = (np.empty((20, 4), np.uint8), 12)
        with (patch.object(cp, 'zeros', side_effect=np.zeros), patch.object(cp, 'full', side_effect=np.full),
              patch.object(_SealStep, '_make_views', return_value=[]), patch.object(nextn, '_Head'),
              patch.object(nextn, '_capture', return_value=(object(), object())),
              patch.object(nextn, '_fp32_vector', return_value=False) as mode):
            self.assertIsNone(_SealStep(m, (0,)).repair)
            mode.return_value = True
            self.assertIsInstance(_SealStep(m, (0,)).repair, _SealRepair)

    def test_identity_and_request_validation_are_one_shot(self):
        m = SealNextN.__new__(SealNextN)
        m.context, m.active_vocab, m.pos = 660, 20, [384, 511]
        m.repair_enabled = m._graph = True
        m._kv = [SimpleNamespace(pos=p) for p in m.pos]
        rows = ((1, 2, 3), (4, 5, 6))
        slots, counts, raw = (0, 1), (3, 1), object()
        step = Mock()
        step.propose.side_effect = lambda _, anchors: [row[1:] for row in rows[:len(anchors)]]
        m._steps = {slots: step, (0,): step}
        eligibility = SimpleNamespace(fp32=True, aligned=True)
        with (patch.object(m, '_slot', side_effect=int),
              patch.object(m, '_get_step', return_value=step),
              patch.object(nextn, '_fp32_vector', side_effect=lambda: eligibility.fp32),
              patch.object(nextn, '_aligned_fp32', side_effect=lambda *_: eligibility.aligned),
              patch.object(cp.cuda.runtime, 'getDevice', return_value=0)):
            def propose():
                m.propose_pair([1, 4])
                self.assertEqual(m._proposal, (slots, tuple(m.pos), rows))

            for wrong in (((1, 0), rows, counts), (slots, ((1, 2, 3), (4, 5, 7)), counts),
                          (slots, rows, (3, 0)), (slots, rows, (1,)), (slots, rows, (1.2, 1)),
                          (slots, (rows[0], None), counts)):
                propose()
                self.assertFalse(m.try_repair(*wrong, raw))
                self.assertFalse(m.try_repair(slots, rows, counts, raw))

            for owner, name, value in ((m, 'pos', [384, 512]), (m._kv[1], 'pos', 512),
                                       (m, '_graph', False), (m, 'repair_enabled', False),
                                       (eligibility, 'fp32', False), (eligibility, 'aligned', False)):
                propose()
                with patch.object(owner, name, value):
                    self.assertFalse(m.try_repair(slots, rows, counts, raw))
                self.assertFalse(m.try_repair(slots, rows, counts, raw))

            for intervening in (lambda: m.propose(0, 1), lambda: m.commit(0, [], raw),
                                lambda: m.prefill(1, [], raw), lambda: m.reset('bad')):
                propose()
                try:
                    intervening()
                except (ValueError, TypeError):
                    pass
                self.assertFalse(m.try_repair(slots, rows, counts, raw))
            step.repair.launch.assert_not_called()
            self.assertEqual(m.pos, [384, 511])

            propose()
            step.repair.launch.side_effect = RuntimeError('partial KV write')
            with self.assertRaisesRegex(RuntimeError, 'partial KV write'):
                m.try_repair(slots, rows, counts, raw)
            self.assertIsNone(m._proposal)
            self.assertEqual(m.pos, [384, 511])
            step.repair.launch.side_effect = None
            propose()
            self.assertTrue(m.try_repair(slots, rows, counts, raw))
            self.assertEqual(m.pos, [387, 512])

    def test_eager_repair_adopts_anchor_and_projects_only_accepted_successors(self):
        import q38_fuse

        m = SealNextN.__new__(SealNextN)
        m.context, m.pos, m._output_norm = 661, [384, 511], object()
        m._w = {'attn_k_norm.weight': object()}
        m.embedding = (np.arange(20).reshape(-1, 2), 12)
        m._pending = np.zeros((2, 3))
        m._kv = [_SealKV.__new__(_SealKV) for _ in m.pos]
        for kv, p in zip(m._kv, m.pos, strict=True):
            kv.context, kv.pos, kv._kv, kv._raw = m.context, p, 4, object()
            kv._seal = Mock()
        k, v = np.ones((1, 2)), -np.ones((1, 2))
        m._prefix = Mock(return_value=(None, None, k, v))
        raw = np.arange(18).reshape(6, 3)
        prepare, append = Mock(), Mock()
        with (patch.object(q38_fuse, 'norm', side_effect=lambda x, _: -x),
              patch.object(cp, 'asarray', side_effect=lambda a, blocking: a),
              patch.object(cp, 'empty', side_effect=np.empty),
              patch.object(sealed, '_prepare_kv', return_value=prepare),
              patch.object(sealed, '_kernels', return_value={'append_raw': append})):
            _SealRepair((0, 1)).launch(m, ((0, 1, 2), (3, 4, 5)), (1, 2), raw)

        packed, prev = m._prefix.call_args.args
        np.testing.assert_array_equal(packed, m.embedding[0][[4]])
        np.testing.assert_array_equal(prev, -raw[3:4])
        np.testing.assert_array_equal(m._pending, -raw[[0, 4]])
        self.assertEqual([kv.pos for kv in m._kv], [385, 513])
        self.assertEqual(m.pos, [384, 511])  # published by NextN only after launch
        m._kv[0]._seal.assert_called_once_with(128, 144)  # anchor crossing
        m._kv[1]._seal.assert_called_once_with(256, 272)  # d1 crossing
        prepare.assert_called_once()
        append.assert_called_once()
        self.assertEqual(append.call_args.args[2][2], 512)


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealDraftCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_kv_only_append_matches_forward_across_seal_and_ring_crossings(self):
        n = 659
        rng = np.random.default_rng(438)

        def rand(*shape):
            return cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)

        with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True):
            qg, k, v, kn, qn = rand(n, 12288), rand(n, 1024), rand(n, 1024), rand(256), rand(256)
            actual, ref = _SealKV(n), SealGQA(n)

            def check():
                self.assertEqual(actual.pos, ref.pos)
                end = actual.pos
                bound = _boundary(end - 1)
                scratch = cp.empty((2, end, 4, 256), cp.float16)
                expected = cp.empty_like(scratch)
                actual._gather(0, end, bound, scratch)
                ref._gather(0, end, bound, expected)
                cp.testing.assert_array_equal(scratch.view(cp.uint16), expected.view(cp.uint16))
                if bound > 128:
                    slots = slice(128 // 16 * 4, bound // 16 * 4)
                    for field in ('_codes', '_scales', '_means'):
                        a, b = (getattr(obj, field)[:, slots] for obj in (actual, ref))
                        cp.testing.assert_array_equal(a.view(cp.uint8), b.view(cp.uint8))

            for pos, count in ((383, 1), (511, 2), (639, 3)):
                prefix = slice(actual.pos, pos)
                actual.append_kv(k[prefix], v[prefix], kn, actual.pos)
                ref.forward(qg[prefix], k[prefix], v[prefix], qn, kn)
                check()
                # Override only model math/head: the temporary steps use
                # real inherited SealGQA.forward over the live Seal4 cache.
                step = _SealStep.__new__(_SealStep)
                step.slots, step._views = (0,), [actual]
                model = SimpleNamespace(pos=[pos])

                def propose(*_):
                    outputs = []
                    for p in (pos, pos + 1):
                        row = slice(p, p + 1)
                        outputs.append(actual.forward(qg[row], -k[row], -v[row], qn, kn))
                    return outputs

                with patch.object(_Step, 'propose', side_effect=propose):
                    first = step.propose(model, [1])
                    check()
                    second = step.propose(model, [1])
                    check()
                for a, b in zip(first, second, strict=True):
                    cp.testing.assert_array_equal(a.view(cp.uint32), b.view(cp.uint32))

                committed = slice(pos, pos + count)
                actual.append_kv(k[committed], v[committed], kn, pos)
                ref.forward(qg[committed], k[committed], v[committed], qn, kn)
                check()

            # Old speculative and committed ring/code writes don't survive
            # logically after resetting the cursor and building a new prefix.
            actual.reset()
            ref.reset()
            actual.append_kv(-k, -v, kn, 0)
            ref.forward(qg, -k, -v, qn, kn)
            check()

    def test_graphed_anchor_repair_matches_eager_commit_storage_and_carry(self):
        import q38_model
        import q38_quant
        import q38_vector

        rng, context = np.random.default_rng(2538), 661

        def rand(*shape):
            return cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)

        def packed(q, width, channels):
            block, size = q38_quant._FORMATS[q]
            data = rng.integers(0, 256, (channels, width // block, size), dtype=np.uint8)
            half = np.array([8e-6 if q == 14 else .001], np.float16).view(np.uint8)
            if q == 14:
                data[:, :, -2:] = half
            elif q == 8:
                data[:, :, :2] = half
            else:
                data[:, :, :4] = np.tile(half, 2)
            return data.reshape(channels, -1)

        def visible_cache(actual, ref):
            end = actual.pos
            self.assertEqual(end, ref.pos)
            bound = _boundary(end - 1)
            actual_kv = cp.empty((2, end, 4, 256), cp.float16)
            ref_kv = cp.empty_like(actual_kv)
            actual._gather(0, end, bound, actual_kv)
            ref._gather(0, end, bound, ref_kv)
            cp.testing.assert_array_equal(actual_kv.view(cp.uint16), ref_kv.view(cp.uint16))
            if bound > 128:
                blocks = slice(128 // 16 * 4, bound // 16 * 4)
                for field in ('_codes', '_scales', '_means'):
                    a, b = (getattr(kv, field)[:, blocks] for kv in (actual, ref))
                    cp.testing.assert_array_equal(a.view(cp.uint8), b.view(cp.uint8))

        with (cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True),
              patch.object(q38_model, 'FFN', 256), patch.object(q38_quant, 'VECTOR', True),
              patch.object(q38_vector, 'DP4A', False),
              patch.dict('os.environ', Q38_SEAL_NEXTN_REUSE_ANCHOR='1')):
            shapes = q38_model.layer_shapes(3) | {
                'nextn.eh_proj.weight': (2 * HIDDEN, HIDDEN),
                'nextn.enorm.weight': (HIDDEN,), 'nextn.hnorm.weight': (HIDDEN,),
                'nextn.shared_head_norm.weight': (HIDDEN,),
            }
            weights = {}
            for name, shape in shapes.items():
                if len(shape) == 1:
                    weights[name] = rand(*shape)
                else:
                    q = 8 if name in ('attn_k.weight', 'attn_v.weight') else 14
                    weights[name] = cp.asarray(packed(q, *shape), blocking=True), q
            output_norm = rand(HIDDEN)
            embedding = (packed(12, HIDDEN, 32), 12)
            head = cp.asarray(packed(14, HIDDEN, 32), blocking=True)
            prefix_k, prefix_v, carry = rand(context, 1024), rand(context, 1024), rand(2, HIDDEN)

            def draft(graphed):
                # Real predictor and repair math with synthetic packed weights.
                m = SealNextN.__new__(SealNextN)
                m.context, m.active_vocab = context, 32
                m._graph, m._tp_head = graphed, False
                m._w, m._output_norm, m.embedding = weights, output_norm, embedding
                m._heads = ((head[:16], 14), (head[16:], 14))
                m._kv, m._pending = m._make_kv(), cp.empty_like(carry)
                m._steps, m._scratch, m._proposal, m.pos = {}, [None, None], None, [0, 0]
                m.repair_enabled = m._can_reuse_anchor()
                self.assertEqual(m.repair_enabled, graphed)
                return m

            candidate, ref = draft(True), draft(False)
            cases = [((384, 511), (0, 1), (1, 1)), ((511, 638), (0, 1), (2, 3)),
                     ((383, 513), (0, 1), (3, 1)), ((383, 638), (0, 1), (2, 2)),
                     ((638, 640), (0, 1), (3, 3)), ((384, 640), (0,), (1,)),
                     ((384, 511), (1,), (2,)), ((638, 640), (0,), (3,))]
            for positions, slots, counts in cases:
                with self.subTest(positions=positions, slots=slots, counts=counts):
                    for m in (candidate, ref):
                        for s, p in enumerate(positions):
                            m.reset(s)
                            m._append_prefill(m._kv[s], prefix_k[:p], prefix_v[:p], 0)
                            m.pos[s] = p
                        m._pending[:] = carry  # same true predecessor in both drafts

                    anchors = [3, 17][:len(slots)]
                    guesses = (candidate.propose_pair(anchors) if len(slots) == 2 else
                               [candidate.propose(slots[0], anchors[0])])
                    rows = [(t, *pair) for t, pair in zip(anchors, guesses, strict=True)]
                    cp.testing.assert_array_equal(candidate._pending.view(cp.uint32), carry.view(cp.uint32))
                    raw = rand(3 * len(slots), HIDDEN)
                    for i, (s, n) in enumerate(zip(slots, counts, strict=True)):
                        visible_cache(candidate._kv[s], ref._kv[s])
                        p, kv = positions[s], candidate._kv[s]
                        # Poison temporary d1/d2; accepted successors must be
                        # overwritten, rejected verifier scratch ignored.
                        for t in (p + 1, p + 2):
                            kv._raw[:, 128 + (t - 128) % 384].fill(-123)
                        raw[3*i+n:3*i+3].fill(cp.nan)
                        ref.commit(s, rows[i][:n], raw[3*i:3*i+n])
                    with patch.object(candidate, '_prefix', wraps=candidate._prefix) as project:
                        self.assertTrue(candidate.try_repair(slots, rows, counts, raw))
                        suffix = sum(n - 1 for n in counts)
                        self.assertEqual(project.call_count, int(suffix != 0))
                        if suffix:
                            self.assertEqual(len(project.call_args.args[0]), suffix)
                    raw.fill(cp.nan)  # target may overwrite borrowed verifier storage
                    self.assertEqual(candidate.pos, ref.pos)
                    cp.testing.assert_array_equal(candidate._pending.view(cp.uint32),
                                                  ref._pending.view(cp.uint32))
                    for a, b in zip(candidate._kv, ref._kv, strict=True):
                        visible_cache(a, b)
                    for s, n in zip(slots, counts, strict=True):
                        for t in range(positions[s] + n, positions[s] + 3):
                            a = candidate._kv[s]._raw[:, 128 + (t - 128) % 384]
                            self.assertTrue(bool((a == -123).all()))


if __name__ == '__main__':
    unittest.main()
