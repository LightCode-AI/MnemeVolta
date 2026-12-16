# SPDX-License-Identifier: Apache-2.0
"""Transactional Seal4 verification: CPU ring proof and opt-in CUDA replay checks."""

from copy import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'
sys.path.insert(0, str(SCRIPTS))
_FIELDS = ('_raw', '_codes', '_scales', '_means')


def _boundary(p):
    return max(128, (p - 240) // 16 * 16)


def _slot(p):
    return p if p < 128 else 128 + (p - 128) % 384


class SealRingProofTests(unittest.TestCase):
    def test_three_row_prefix_window_is_a_superset(self):
        # Non-tail windows begin at the same absolute address. The last
        # query includes every earlier encoded key; tail reuse additionally
        # requires identical representation and identical start.
        def tail(p):
            return min(p // 8192 * 8192, _boundary(p))

        for p in range(262144 - 2):
            ends = [tail(p+i) for i in range(3)]
            if not ends[0] <= ends[1] <= ends[2] <= _boundary(p+2):
                self.fail(f'non-monotone prefix at {p}')
            if ends[0] == ends[2] and _boundary(p) == _boundary(p+2):
                if ends[1] != ends[0] or _boundary(p+1) != _boundary(p):
                    self.fail(f'inconsistent tail at {p}')

    def test_every_position_and_accepted_prefix_preserves_authoritative_raw(self):
        # Include every wrap and crossing up to maximum context. Writes to an
        # earlier ring index are safe only if every earlier alias is already
        # sealed; sink writes never alias. At a future rejected crossing its
        # code's absolute block must be committed, and invisible at the
        # accepted boundary. Also check the raw tile read by the encoder.
        for p in range(262144 - 2):
            tail = p + 2
            for c in (0, 1, 2, 3):
                accepted = p + c - 1
                for t in range(p + c, tail + 1):
                    alias = t - 384
                    if alias >= 128 and alias >= _boundary(accepted):
                        self.fail(f'write {t} aliases visible raw {alias} after commit {c} at {p}')
                    if t >= 384 and t % 16 == 0:
                        first = _boundary(t) - 16
                        if not (first + 16 <= p and _boundary(accepted) <= first):
                            self.fail(f'rejected crossing {t} changes visible codes')
                        if tail - first >= 384:
                            self.fail(f'crossing {t} lost the earliest raw tile row')
        self.assertEqual([_slot(t) for t in (127, 128, 511, 512, 896)],
                         [127, 128, 511, 128, 128])


@unittest.skipUnless(os.environ.get('Q38_TEST_CUDA') == '1', 'CUDA replay is opt-in')
class SealVerifyCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np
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
            raise unittest.SkipTest('No CUDA GPU')

    def _assert_bits(self, a, b):
        cp.testing.assert_array_equal(a.view(cp.uint8), b.view(cp.uint8))

    def _init(self, cache):
        for field in _FIELDS:
            getattr(cache, field).fill(0)
        return cache

    def _args(self, rows, seed):
        rng = np.random.default_rng(seed)
        rand = lambda *shape: cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)
        return rand(rows, 6144), rand(rows, 512), rand(rows, 512), 1 + .1*rand(256), 1 + .1*rand(256)

    def _visible(self, candidate, ref):
        p = candidate.pos
        self.assertEqual(ref.pos, p)
        for s in (slice(0, min(128, p)), [
                _slot(t) for t in range(_boundary(p-1), p)]):
            if isinstance(s, slice) or s:
                self._assert_bits(candidate._raw[:, s], ref._raw[:, s])
        # TP2 has two KV heads. Only blocks below this boundary are visible.
        span = slice(128 // 16 * 2, _boundary(p-1) // 16 * 2)
        for field in _FIELDS[1:]:
            self._assert_bits(getattr(candidate, field)[:, span], getattr(ref, field)[:, span])

    def test_rejected_crossing_wrap_sentinel_and_replay_against_singleton(self):
        from q38_dyn_seal import DynamicSealGQA
        from q38_seal import SealGQA
        from q38_verify_seal import SealVerifyPositions, VerifySealGQA

        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            a, b, all_rows = [self._init(SealGQA(640, 2)) for _ in range(3)]
            step = cp.full(4, -1, cp.int32)
            singleton_pos = cp.empty(4, cp.int32)
            pos = SealVerifyPositions(step, 3, 520)
            view = VerifySealGQA(a, pos)
            singleton = DynamicSealGQA(b, singleton_pos)
            tail = DynamicSealGQA(all_rows, singleton_pos, shared=singleton)
            args = self._args(3, 39)
            out = cp.empty((3, 3072), cp.float32)

            def run():
                pos.prepare()
                self.assertIs(view.forward(*args, out=out), out)

            def single(layer, p, i):
                singleton_pos.fill(p)
                return layer.forward(*(x[i:i+1] for x in args[:3]), *args[3:])

            def prefill(*sections):
                for n in sections:
                    pre = self._args(n, n + a.pos)
                    for cache in (a, b, all_rows):
                        cache.forward(*pre)

            prefill(128, 128, 126)
            run()
            stream.synchronize()
            stream.begin_capture()
            run()
            graph = stream.end_capture()
            for bad in (-1, -(2**31), 518, 2**31-1):
                step.fill(bad)
                graph.launch(stream)
                self.assertTrue(np.isnan(out.get()).all())
                for field in _FIELDS:
                    self._assert_bits(getattr(a, field), getattr(b, field))

            def verify(p, accept, seed):
                self.assertEqual((a.pos, b.pos, all_rows.pos), (p, p, p))
                # New proposals overwrite the same addresses, not captured pointers.
                for dst, src in zip(args, self._args(3, seed), strict=True):
                    dst[...] = src
                step.fill(-73)  # Text must be derived from step[0], not the other axes.
                step[0] = p
                graph.launch(stream)
                for i in range(3):
                    self._assert_bits(out[i:i+1], single(tail, p+i, i))
                    if i < accept:
                        self._assert_bits(out[i:i+1], single(singleton, p+i, i))
                self.assertEqual(a.pos, p)
                a.pos = b.pos = p + accept
                self._visible(a, b)
                # Refresh only the branch oracle, which intentionally assumed
                # all rows committed. The candidate's rejected bytes remain.
                for field in _FIELDS:
                    getattr(all_rows, field)[...] = getattr(b, field)
                all_rows.pos = b.pos

            verify(382, 1, 31)  # Speculatively encodes [128,144); ref does not.
            slide = slice(16, 18)
            self.assertFalse(bool(cp.array_equal(a._codes[:, slide], b._codes[:, slide])))
            verify(383, 3, 49)  # Reads raw first, then re-encodes the same committed tile.
            self._assert_bits(a._codes[:, slide], b._codes[:, slide])
            prefill(125)
            verify(511, 1, 53)  # Ring wrap and Seal crossing are both rejected.
            verify(512, 2, 59)  # Rewrites tentative raw using different inputs.

    def _assert_shared_gather_at_window_edges(self, batched_io=False):
        from q38_dyn_seal import DynamicSealGQA
        from q38_seal import SealGQA
        from q38_verify_seal import SealVerifyPositions, VerifySealGQA

        with (cp.cuda.Stream(non_blocking=True) as stream,
              patch.dict(os.environ, Q38_VERIFY_SEAL_BATCH='1', Q38_VERIFY_SEAL_HOT='0',
                         Q38_VERIFY_SEAL_IO=str(int(batched_io)))):
            capacity = 32768
            actual, ref = [self._init(SealGQA(capacity, 2)) for _ in range(2)]
            step = cp.full(4, -1, cp.int32)
            positions = SealVerifyPositions(step, 3, capacity)
            view = VerifySealGQA(actual, positions)
            self.assertTrue(view._batch)
            self.assertIs(view._batch_io, batched_io)
            single_step = cp.empty(4, cp.int32)
            oracle = DynamicSealGQA(ref, single_step)
            args = self._args(3, 5801)
            raw = np.random.default_rng(2).standard_normal(actual._raw.shape).astype(np.float16)
            out = cp.empty((3, 3072), cp.float32)
            def launch():
                positions.prepare()
                view.forward(*args, out=out)
            launch()
            stream.synchronize()
            stream.begin_capture()
            launch()
            graph = stream.end_capture()
            for p in (0, 381, 382, 383, 384, 8189, 8190, 8191, 8192, 8206, 8207,
                      8307, 8431, 8432, 16383, 24575, capacity-3):
                for cache in (actual, ref):
                    cache._raw.set(raw)
                    cache._means[:, :, 64:] = np.float16(.125)
                step.fill(p)
                graph.launch(stream)
                for i in range(3):
                    single_step.fill(p+i)
                    expected = oracle.forward(*(x[i:i+1] for x in args[:3]), *args[3:])
                    self._assert_bits(out[i:i+1], expected)
                for field in _FIELDS:
                    self._assert_bits(getattr(actual, field), getattr(ref, field))

    def test_shared_gather_matches_three_singletons_at_window_edges(self):
        self._assert_shared_gather_at_window_edges()

    @unittest.skipUnless(os.environ.get('Q38_VERIFY_SEAL_IO') == '1', 'batched I/O experiment only')
    def test_batched_io_matches_three_singletons_at_window_edges(self):
        self._assert_shared_gather_at_window_edges(batched_io=True)

    @unittest.skipUnless(os.environ.get('Q38_VERIFY_SEAL_HOT', '0') != '0', 'hot-cache experiment only')
    def test_hot_cache_is_shared_by_graphs_but_not_by_sessions(self):
        from q38_seal import SealGQA
        from q38_verify_seal import SealVerifyPositions, VerifySealGQA

        with (cp.cuda.Stream(non_blocking=True),
              patch.dict(os.environ, Q38_VERIFY_SEAL_BATCH='1', Q38_VERIFY_SEAL_HOT='2048')):
            caches = [self._init(SealGQA(8704, 2)) for _ in range(2)]
            slots = [cp.zeros(4, cp.int32) for _ in range(2)]
            step = SealVerifyPositions(slots[0], 3, 8704)
            first = VerifySealGQA(caches[0], step)
            other = VerifySealGQA(caches[1], SealVerifyPositions(slots[1], 3, 8704))
            again = VerifySealGQA(caches[0], step, shared=first)
            self.assertIs(again._hot, first._hot)
            self.assertIsNot(other._hot[0], first._hot[0])
            self.assertEqual(first._hot[0].nbytes, 4 * 1024 * 1024)
            args = self._args(3, 619)
            slots[0].fill(8192)
            step.prepare()
            cold = first.forward(*args)
            self.assertTrue(bool(cp.all(first._hot[1])))
            self.assertFalse(bool(cp.any(other._hot[1])))
            self._assert_bits(cold, again.forward(*args))
            other._hot[1].fill(1)
            caches[0].reset()
            self.assertFalse(bool(cp.any(again._hot[1])))
            self.assertTrue(bool(cp.all(other._hot[1])))
            caches[0]._means[:, :, 64:] = np.float16(.25)
            with patch.dict(os.environ, Q38_VERIFY_SEAL_HOT='0'):
                ref = VerifySealGQA(caches[0], step)
            expected = ref.forward(*args)
            second = first.forward(*args)
            self._assert_bits(second, expected)
            self.assertFalse(bool(cp.array_equal(cold, second)))

    def test_b3_b6_paired_one_row_and_buckets_keep_hidden_bound(self):
        import q38_graph as decode
        import q38_verify_graph as verify
        from q38_seal import SealGQA

        if self.devices != 2:
            self.skipTest('Requires exactly two CUDA GPUs')
        devices = [cp.cuda.Device(i) for i in range(2)]

        class Layer:
            full = fused = True

            def __init__(self, attention, params):
                self.attention, self.params = attention, params

            def attn(self, x, positions):
                return attended(x, self, [self.attention], text_positions=positions)

            def ffn(self, x):
                return x * np.float32(.25)

        def attended(x, layer, views, text_positions=None):
            qn, kn = layer.params['norms']
            rows = len(x) // len(views)
            out = cp.empty_like(x)
            for i, view in enumerate(views):
                s = slice(rows * i, rows * (i+1))
                qg = cp.tile(x[s, :256], (1, 24))
                k, v = (cp.ascontiguousarray(x[s, n:n+512]) for n in (256, 768))
                out[s, :3072] = view.forward(qg, k, v, qn, kn, positions=text_positions)
                out[s, 3072:] = x[s, 3072:] * np.float32(.125)
            return out

        def projected(x, head, _qtype):
            return cp.ascontiguousarray(x[:, :len(head)])

        # _project's singleton signature receives a (weight, qtype) pair.
        def singleton_project(x, head):
            return projected(x, head[0], head[1])

        class Target(SimpleNamespace):
            pass

        def target(weights=None):
            obj = Target(devices=devices, context=24, active_vocab=8, position=0,
                         image=None, heads=[], norms=[], groups=[])
            for rank, dev in enumerate(devices):
                with dev:
                    obj.heads.append((cp.empty(4, cp.float32), 0) if weights is None else weights.heads[rank])
                    norm = cp.ones(5120, cp.float32) if weights is None else weights.norms[rank]
                    obj.norms.append(norm)
                    params = ({'norms': (norm[:256], norm[:256])} if weights is None else
                              weights.groups[rank][0].params)
                    obj.groups.append([Layer(self._init(SealGQA(24, 2)), params)])
            return obj

        rng = np.random.default_rng(38)
        with (patch.object(decode, '_SEAL_WINDOW', 4), patch.object(decode, 'COMPACT', True),
              patch.object(decode, '_project', singleton_project),
              patch.object(verify, '_project', projected), patch.object(verify, '_attn', attended),
              patch.object(verify, '_ffn', lambda x, _: x * np.float32(.25))):
            a = target()
            live = a, target(a)
            refs = target(a), target(a)
            decode_graphs = [decode.DecodeGraph(t) for t in refs]
            with self.assertRaises(ValueError):
                verify.VerifyGraph(a)
            with self.assertRaises(ValueError):
                verify.VerifyGraph(a, copy(a))

            def check(graph, slots, rows, counts, depths):
                pointers = [graph.hidden(r).data.ptr for r in (0, 1)]
                data = rng.standard_normal((len(slots)*rows, 5120), dtype=np.float32) * .125
                starts = tuple(live[slot].position for slot in slots)
                singleton = len(slots) == 1
                with devices[0]:
                    emb = cp.asarray(data, blocking=True)
                    prediction = graph.step(emb, starts[0] if singleton else starts)
                self.assertEqual(graph._depths, depths)
                self.assertEqual(tuple(live[slot].position for slot in slots), starts)
                graph.commit(counts[0] if singleton else counts)
                for i, slot in enumerate(slots):
                    live[slot].position += counts[i]
                    for j in range(counts[i]):
                        ix = i * rows + j
                        with devices[0]:
                            result = decode_graphs[slot].step(emb[ix:ix+1], refs[slot].position)
                        refs[slot].position += 1
                        self.assertEqual(prediction[ix], result)
                        for r, dev in enumerate(devices):
                            with dev:
                                self.assertEqual(graph.hidden(r).data.ptr, pointers[r])
                                self._assert_bits(graph.hidden(r)[ix:ix+1], decode_graphs[slot].hidden(r))
                    for r, dev in enumerate(devices):
                        with dev:
                            self._visible(live[slot].groups[r][0].attention, refs[slot].groups[r][0].attention)

            with patch.dict(os.environ, Q38_VERIFY_TRIPLE='1'):
                solo = verify.VerifyGraph(a, rows=3)
                check(solo, (0,), 3, (2,), (4,))
                # Last proposed row is 4: recapture before the whole band.
                check(solo, (0,), 3, (1,), (8,))
                pair = verify.VerifyGraph(*live)
                check(pair, (0, 1), 3, (3, 1), (8, 4))
                check(pair, (0, 1), 3, (1, 3), (16, 4))
                one = verify.VerifyGraph(*live, rows=1)
                check(one, (0, 1), 1, (1, 1), (8, 8))


if __name__ == '__main__':
    unittest.main()
