# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free verification graph tests against independent decode calls."""

from pathlib import Path
import sys
import unittest

try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    from q38_dyn import DynamicGQA
    from q38_verify_kv import GDNBank, VerifyGQA


def _rand(rng, *shape):
    return cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)


def _gqa(rng, shards, rows=4):
    return (_rand(rng, rows, 12288 // shards), _rand(rng, rows, 1024 // shards),
            _rand(rng, rows, 1024 // shards), 1 + .2*_rand(rng, 256), 1 + .2*_rand(rng, 256))


def _gdn(rng, shards, rows=4):
    c, heads = 10240 // shards, 48 // shards
    qkv, z = _rand(rng, rows, c), _rand(rng, rows, heads * 128)
    alpha, beta = _rand(rng, rows, heads), _rand(rng, rows, heads)
    qkv[:, :128] *= 1.e-4
    alpha[0, 1], alpha[1, 2] = -100., 100.
    a = -cp.abs(_rand(rng, heads))
    a[0] = 0.
    return (qkv, z, alpha, beta, .4*_rand(rng, c, 4), a, _rand(rng, heads),
            1 + .2*_rand(rng, 128))


def _row(args, n, row):
    return tuple(x[row:row+1] for x in args[:n]) + args[n:]


def _capture(stream, views, inputs):
    # Copy each result before shared scratch is reused. Keep even the output
    # pointers stable across warmup, capture and all subsequent replays.
    outputs = [cp.empty((len(args[0]), 6144 // 2), cp.float32) for args in inputs]

    def run():
        for view, args, out in zip(views, inputs, outputs, strict=True):
            cp.copyto(out, view.forward(*args))

    run()
    stream.synchronize()
    stream.begin_capture()
    try:
        run()
    finally:
        graph = stream.end_capture()
    return graph, outputs


@unittest.skipIf(SKIP is not None, SKIP or '')
class VerifyKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def _bits(self, actual, wanted, msg=''):
        self.assertEqual(actual.shape, wanted.shape)
        self.assertEqual(actual.dtype, wanted.dtype)
        dtype = cp.uint16 if actual.itemsize == 2 else cp.uint32
        self.assertTrue(bool(cp.array_equal(actual.view(dtype), wanted.view(dtype))), msg)

    def test_gqa_causal_splits_overlap_and_bounds(self):
        for rows in (3, 4):
            with self.subTest(rows=rows):
                self._gqa_splits(rows)

    def _gqa_splits(self, rows):
        rng = np.random.default_rng(3838)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            size = 8192
            live = [q38_attn.GQA(size, 2) for _ in range(2)]
            refs = [q38_attn.GQA(size, 2) for _ in live]
            for a, b in zip(live, refs):
                for name in ('k_cache', 'v_cache'):
                    cache = getattr(a, name)
                    cache[:] = _rand(rng, *cache.shape).astype(cp.float16)
                    cp.copyto(getattr(b, name), cache)
                a.pos = b.pos = 6
            step, single = cp.full(4, -1, cp.int32), cp.empty(4, cp.int32)
            first = VerifyGQA(live[0], step, rows=rows)
            views = [first, VerifyGQA(live[1], step, rows=rows, shared=first)]
            self.assertIs(views[0]._work, views[1]._work)
            baseline = [DynamicGQA(a, single) for a in refs]
            inputs = [_gqa(rng, 2, rows) for _ in live]
            graph, outputs = _capture(stream, views, inputs)

            def check_caches():
                for a, b in zip(live, refs):
                    self.assertEqual(a.pos, b.pos)
                    self._bits(a.k_cache, b.k_cache, 'K')
                    self._bits(a.v_cache, b.v_cache, 'V')

            check_caches()
            for out in outputs:
                self.assertTrue(np.isnan(out.get()).all())
            for invalid in (-1, -(2**31), size-rows+1, size, 2**31-1):
                step.fill(invalid)
                graph.launch(stream)
                for out in outputs:
                    self.assertTrue(np.isnan(out.get()).all())
                check_caches()

            # Consecutive proposals overlap rejected rows. Span 1->2, 32->33,
            # 64->65, 127->128 splits, the last valid append and a reset.
            for pos in (6, 7, 9, 12, 16, 254, 510, 1014, size-rows, 0):
                rope = pos - 240 if pos >= 272 else pos
                if not pos:
                    for layer in live + refs:
                        layer.reset()
                    for buf in first._work[1:3]:
                        buf.fill(cp.nan)
                for layer in live + refs:
                    layer.pos = pos
                for args in inputs:
                    for x in args[:3]:
                        cp.copyto(x, _rand(rng, *x.shape))
                step.set(np.array([pos, rope, rope, rope], np.int32))
                graph.launch(stream)
                for row in range(rows):
                    single.set(np.array([pos + row] + [rope + row]*3, np.int32))
                    for i, ref in enumerate(baseline):
                        want = ref.forward(*_row(inputs[i], 3, row))
                        self._bits(outputs[i][row:row+1], want, f'GQA layer={i} pos={pos} row={row}')
                check_caches()

    def test_gdn_readonly_replay_all_commits_and_decode_handoff(self):
        rng = np.random.default_rng(3848)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            live = [q38_attn.GDN(2) for _ in range(3)]
            refs = [q38_attn.GDN(2) for _ in live]
            inputs = [_gdn(rng, 2) for _ in live]
            for a, b, args in zip(live, refs, inputs):
                a.forward(*args)  # warm the new graph with a nonzero prefix
                b.forward(*args)
            ptrs = [(a.state.data.ptr, a.history.data.ptr) for a in live]
            bank = GDNBank(live)
            graph, outputs = _capture(stream, [bank.view(a) for a in live], inputs)

            def check_live():
                for i, (a, b) in enumerate(zip(live, refs)):
                    self.assertEqual((a.state.data.ptr, a.history.data.ptr), ptrs[i])
                    self.assertEqual(a.pos, b.pos)
                    self._bits(a.state, b.state, f'GDN state layer={i} pos={a.pos}')
                    self._bits(a.history, b.history, f'GDN history layer={i} pos={a.pos}')

            check_live()
            graph.launch(stream)  # discard an entire proposal
            check_live()
            for n in (1, 2, 3, 4, 1):
                if n == 4:
                    for layer in live + refs:
                        layer.reset()
                for args in inputs:
                    for x in args[:4]:
                        cp.copyto(x, _rand(rng, *x.shape))
                graph.launch(stream)
                check_live()
                bank.commit(n)
                for i, (a, b, args) in enumerate(zip(live, refs, inputs)):
                    self.assertEqual(a.pos, b.pos)
                    a.pos += n  # the graph owner, not bank.commit, advances cursors
                    for row in range(4):
                        want = b.forward(*_row(args, 4, row))
                        self._bits(outputs[i][row:row+1], want, f'GDN layer={i} n={n} row={row}')
                        if row + 1 == n:
                            self._bits(a.state, b.state, f'GDN commit state layer={i} n={n}')
                            self._bits(a.history, b.history, f'GDN commit history layer={i} n={n}')
                            # Continue the reference past the chosen prefix on
                            # a throwaway layer, not the committed reference.
                            if n < 4:
                                tmp = q38_attn.GDN(2)
                                cp.copyto(tmp.state, b.state)
                                cp.copyto(tmp.history, b.history)
                                b = tmp
                check_live()
                for a, b, args in zip(live, refs, inputs):
                    token = _row(args, 4, 0)
                    self._bits(a.forward(*token), b.forward(*token), 'single-row handoff')
                check_live()

    def test_two_slot_gdn_bank_selects_each_prefix(self):
        rng = np.random.default_rng(3858)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            live = [[q38_attn.GDN(2) for _ in range(2)] for _ in range(2)]
            refs = [[q38_attn.GDN(2) for _ in range(2)] for _ in range(2)]
            inputs = [_gdn(rng, 2, 6) for _ in live[0]]
            bank = GDNBank(*live, rows=3)
            views = [bank.view(layer) for layer in live[0]]
            self.assertIs(views[0]._work, views[1]._work)
            self.assertEqual(bank._snapshots.nbytes, 2 * 6 * live[0][0].cache_bytes)
            graph, outputs = _capture(stream, views, inputs)

            def check_live():
                for slot in range(2):
                    for a, b in zip(live[slot], refs[slot]):
                        self._bits(a.state, b.state)
                        self._bits(a.history, b.history)

            for counts in ((1, 3), (3, 2), (2, 1), (3, 3)):
                if counts == (2, 1):
                    for layer in live[1] + refs[1]:
                        layer.reset()
                for args in inputs:
                    for x in args[:4]:
                        cp.copyto(x, _rand(rng, *x.shape))
                graph.launch(stream)
                with self.assertRaises(ValueError):
                    bank.commit((2, 4))
                check_live()
                bank.commit(counts)
                for slot, n in enumerate(counts):
                    for ref, args, out in zip(refs[slot], inputs, outputs):
                        for j in range(3):
                            if j == n:  # finish rejected suffix on a private copy
                                tmp = q38_attn.GDN(2)
                                cp.copyto(tmp.state, ref.state)
                                cp.copyto(tmp.history, ref.history)
                                ref = tmp
                            row = 3 * slot + j
                            self._bits(out[row:row+1], ref.forward(*_row(args, 4, row)))
                check_live()

    def test_shared_snapshot_arena_alternates_b3_and_b6_commits(self):
        with cp.cuda.Stream(non_blocking=True):
            slots = [[q38_attn.GDN(2) for _ in range(2)] for _ in range(2)]
            arena = {}
            pair = GDNBank(*slots, rows=3, arena=arena)
            solo = [GDNBank(s, rows=3, arena=arena) for s in slots]
            for bank in solo:
                self.assertEqual(bank._snapshots.data.ptr, pair._snapshots.data.ptr)
                self.assertTrue(bank._snapshots.flags.c_contiguous)
            for bank, selected, counts in ((pair, (0, 1), (1, 3)), (solo[1], (1,), (2,)),
                                          (solo[0], (0,), (3,)), (pair, (0, 1), (3, 2))):
                for layer in range(2):
                    for row in range(3 * len(selected)):
                        bank._snapshots[layer, row].fill(10 * layer + row + 1)
                bank.commit(counts if len(counts) == 2 else counts[0])
                for i, slot in enumerate(selected):
                    for layer, gdn in enumerate(slots[slot]):
                        want = 10 * layer + 3 * i + counts[i]
                        self.assertTrue(bool(cp.all(gdn.state == want)))
                        self.assertTrue(bool(cp.all(gdn.history == want)))

    def test_validation(self):
        rng = np.random.default_rng(38)
        step = cp.zeros(4, cp.int32)
        base = q38_attn.GQA(8, 2)
        with self.assertRaises(TypeError):
            VerifyGQA(base, step.astype(cp.int64))
        with self.assertRaises(ValueError):
            VerifyGQA(base, step[:1])
        view = VerifyGQA(base, step)
        with self.assertRaises(ValueError):
            VerifyGQA(q38_attn.GQA(8), step, shared=view)
        with self.assertRaises(ValueError):
            VerifyGQA(base, step, shared=view, rows=3)
        with self.assertRaises(ValueError):
            view.forward(*_row(_gqa(rng, 2), 3, 0))
        with self.assertRaises(ValueError):
            view.forward(*_gqa(rng, 2), positions=step)
        a = q38_attn.GDN(2)
        with self.assertRaises(ValueError):
            GDNBank([a, a])
        with self.assertRaises(ValueError):
            GDNBank([a], [a], rows=3)
        with self.assertRaises(ValueError):
            GDNBank([a, q38_attn.GDN(1)])
        bank = GDNBank([a])
        with self.assertRaises(ValueError):
            bank.view(a).forward(*_row(_gdn(rng, 2), 4, 0))
        for n in (0, -1, 5):
            with self.assertRaises(ValueError):
                bank.commit(n)
        GDNBank([]).commit(2)


if __name__ == '__main__':
    unittest.main()
