"""CPU coverage of real row scheduling, worker counters and the controller ABI."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlay/mlc-qwen4-exp/scripts"))
from adapter58 import FlexSession, LongTargetAdapter, PREFIX, TP2
from flex58 import Flex58Error, FlexController, MemoryBudget, SlotState, choose_compile_width, plan_groups


class Reply:
    def __init__(self, values): self.values = values
    def debug_get_from_remote(self, rank): return self
    def numpy(self): return self
    def tolist(self): return self.values
    def __int__(self): return int(self.values)


class ScalarReply:
    def __init__(self, values): self.values = values
    def debug_get_from_remote(self, rank): return self.values[rank]


class Slot:
    def __init__(self, index):
        self.index = index
        self.length = 100 + index
        self.verify_rows = 0


class Session:
    def empty(self, shape, dtype): return ('buffer', shape, dtype)
    def _sync_worker(self, rank): assert rank in (0, 1)


class Target:
    def __init__(self):
        self.slots = [Slot(i) for i in range(128)]
        self.context = 20000
        self.chunk = 512
        self.active_vocab = 248077
        self.cache, self.rnn, self.mlc, self.params = 'cache', 'rnn', 'vm', 'params'
        self.h = 2048
        self._greedy_embed = 'embed'
        self.session = Session()
        self.calls = []
        self.epochs = [0]*128
        self.runs = 0

    def _greedy_input(self, ids): return list(ids), None

    def call(self, name):
        if name == 'ffi.ModuleGetFunction':
            return lambda module, symbol, allow: symbol
        if name == PREFIX+'forward_batch_subset':
            def batch(cache, rnn, embed, fn, params, stage, work, out, h, vocab, logical):
                slots = tuple(logical)
                width = int(fn.split('_b')[-1])
                assert len(slots) == len(stage) == width
                assert len(set(slots)) == width
                self.calls.append(('batch', slots, tuple(stage), fn))
                for lane in range(width): self.epochs[lane] += 80
                self.runs += 1
                return Reply([v+1000+s for s,v in zip(slots,stage)])
            return batch
        if name == PREFIX+'forward_pair_slots':
            def pair(cache, rnn, embed, fn, params, stage, work, out, h, vocab, first):
                self.calls.append(('pair', (first, first+1), tuple(stage), fn))
                return Reply([v+2000+s for s,v in zip((first,first+1),stage)])
            return pair
        if name == PREFIX+'batch56_runs': return lambda cache: ScalarReply((self.runs,self.runs))
        if name == TP2+'wide_lane_epochs': return lambda lane: ScalarReply((self.epochs[lane],)*2)
        if name == PREFIX+'free_bytes': return lambda: ScalarReply((300000000,200000000))
        if name == PREFIX+'length': return lambda cache,i: ScalarReply((self.slots[i].length,)*2)
        if name == PREFIX+'resident_bytes': return lambda cache,i: ScalarReply((4096,)*2)
        if name == PREFIX+'slot_count': return lambda cache: ScalarReply((len(self.slots),)*2)
        raise AssertionError(name)

    def greedy(self, slot, ids, mode):
        self.calls.append(('single', (slot.index,), tuple(ids), mode))
        slot.length += len(ids)
        return ids[0]+3000+slot.index

    def reset(self, slot):
        self.calls.append(('reset', slot.index))
        slot.length = 0


@patch.dict(os.environ, MLC_DECODE8_LOCAL="0")
class Adapter58(unittest.TestCase):
    def test_arbitrary_slot_order_and_per_lane_epochs(self):
        target = Target()
        adapter = LongTargetAdapter(target, widths=(4,8), shape_factory=tuple)
        first = (7,33,2,19,64,91,4,8)
        values = adapter.forward_batch_subset(first, [1]*8, 8)
        self.assertEqual(values, [1001+s for s in first])
        self.assertEqual(target.calls[-1][1], first)
        before = [s.length for s in target.slots]
        adapter.forward_batch_subset((91,7,64,2), [2]*4, 4)
        after = [s.length for s in target.slots]
        self.assertEqual([i for i,(a,b) in enumerate(zip(before,after)) if b != a], [2,7,64,91])
        c = adapter.counters()
        self.assertEqual(c.batch_calls, (2,2))
        self.assertEqual(c.lane_epochs[:4], ((160,160),)*4)
        self.assertEqual(c.lane_epochs[4:8], ((80,80),)*4)
        # B8 -> B4 -> B8 remains valid; no aggregate all-lane equality check.
        adapter.forward_batch_subset(first, [3]*8, 8)
        self.assertEqual(adapter.counters().lane_epochs[0], (240,240))
        self.assertEqual(adapter.counters().lane_epochs[7], (160,160))

    def test_pair_single_and_exact_width_rejection(self):
        target = Target()
        adapter = LongTargetAdapter(target, widths=(4,8), shape_factory=tuple)
        adapter.forward_pair_slots((6,7), (1,2))
        self.assertEqual(target.calls[-1][0], 'pair')
        adapter.forward_pair_slots((91,2), (1,2))
        self.assertEqual([c[0] for c in target.calls[-2:]], ['single','single'])
        with self.assertRaises(Flex58Error):
            adapter.forward_batch_subset((1,2,3,4,5), [1]*5, 8)
        with self.assertRaises(Flex58Error):
            adapter.forward_batch_subset((1,2,3,3), [1]*4, 4)

    def test_residency_budget_is_not_reduced_by_chunking(self):
        budget = LongTargetAdapter.resident_budget(
            free_before_arena=10000, resident_slots=64, kv_per_slot=100,
            rnn_per_slot=100, workspace_per_active_slot=1)
        self.assertEqual(budget.fixed_bytes, 12800)
        self.assertEqual(budget.max_active_slots(), 0)
        target = Target()
        adapter = LongTargetAdapter(target, widths=(4,8), shape_factory=tuple)
        live = adapter.budget_from_live_state(safety_bytes=100000000,
                                              active_workspace_bytes_per_slot=1000000)
        self.assertEqual(live.max_active_slots(), 100)

    def test_session_churn_and_stale_counter_rejection(self):
        t = Target()
        for slot in t.slots:
            slot.length = 0
        session = FlexSession(t, widths=(4,8), shape_factory=tuple,
                              workspace_per_active_slot=20000000, safety_bytes=30000000).start()
        order = (127,4,19,0,7,2,16,5)
        for i in order:
            session.enter(i, [12]*(512+i))
        before = [s.length for s in t.slots]
        self.assertEqual(list(session.step(order)), list(order))
        self.assertEqual(session.controller.history[-1][0].workset, 8)
        session.exit(127)
        self.assertEqual(t.slots[127].length, 0)
        self.assertEqual(list(session.step(order[:5])), [4,19,0,7])
        session.enter(127, [23]*61)
        self.assertEqual(t.slots[127].length, 61)
        self.assertEqual(session.controller.slots[127].generation, 1)
        session.step(order[::-1])
        self.assertEqual(t.slots[127].length, 62)
        self.assertEqual(t.slots[2].length, before[2]+2)
        self.assertEqual(t.slots[4].length, before[4]+3)
        self.assertEqual(t.slots[126].length, before[126])
        counts = session.audit()
        self.assertEqual(counts.lane_epochs[0], (240,240))
        self.assertEqual(counts.lane_epochs[7], (160,160))
        self.assertEqual(counts.lane_epochs[127], (0,0))
        t.epochs[-1] += 1
        with self.assertRaises(Flex58Error):
            session.audit()
        with self.assertRaises(Flex58Error):
            session.step()


class FakeTarget:
    def __init__(self):
        self.calls = []

    def forward_batch_subset(self, slot_ids, ids, compile_width):
        self.calls.append(("batch", tuple(slot_ids), tuple(ids), compile_width))
        return [x + 1000 + logical for logical, x in zip(slot_ids, ids)]

    def forward_pair_slots(self, slot_ids, ids):
        self.calls.append(("pair", tuple(slot_ids), tuple(ids), 2))
        return [x + 2000 + logical for logical, x in zip(slot_ids, ids)]

    def forward_single_slot(self, slot_id, token):
        self.calls.append(("single", (slot_id,), (token,), 1))
        return token + 3000 + slot_id


class Flex58(unittest.TestCase):
    def test_compile_width_and_active_real_rows(self):
        self.assertIsNone(choose_compile_width(3, (8, 64, 128)))
        self.assertEqual(choose_compile_width(4, (4, 8, 64, 128)), 4)
        self.assertEqual(choose_compile_width(64, (8, 64, 128)), 64)
        self.assertIsNone(choose_compile_width(65, (8, 64)))
        states = tuple(SlotState(i, 100 + i, i + 10) for i in (7, 2, 19, 4, 31))
        groups = plan_groups(states, (4, 8, 64, 128))
        self.assertEqual(sum(g.workset for g in groups), 5)
        self.assertEqual([g.slot_ids for g in groups], [(7, 2, 19, 4), (31,)])
        self.assertEqual(groups[0].compile_width, 4)
        self.assertEqual(set(x for g in groups for x in g.slot_ids), {2, 4, 7, 19, 31})
        groups = plan_groups(states, (8, 64, 128))
        self.assertEqual([g.workset for g in groups], [1]*5)
        contiguous = tuple(SlotState(i, 50+i, i) for i in range(5))
        self.assertEqual([g.workset for g in plan_groups(contiguous, (8,))], [2, 2, 1])

    def test_small_remainder_uses_pair_and_single_without_padding(self):
        states = tuple(SlotState(i, 100, i + 10) for i in range(10))
        groups = plan_groups(states, (8, 64))
        self.assertEqual([(g.mode, g.workset, g.compile_width) for g in groups], [
            ("batch", 8, 8), ("pair", 2, 2)])
        states = tuple(SlotState(i, 100, i + 10) for i in range(9))
        groups = plan_groups(states, (8, 64))
        self.assertEqual([(g.mode, g.workset, g.compile_width) for g in groups], [("batch", 8, 8), ("single", 1, 1)])

    def test_budget_caps_workset_and_rejects_no_capacity(self):
        states = tuple(SlotState(i, 100, i + 10) for i in range(10))
        budget = MemoryBudget(free_bytes=10, fixed_bytes=0, active_workspace_bytes_per_slot=1)
        groups = plan_groups(states, (8, 64), budget)
        self.assertEqual([g.workset for g in groups], [8, 2])
        self.assertEqual(groups[0].compile_width, 8)
        with self.assertRaises(Flex58Error):
            plan_groups(states[:1], (8,), MemoryBudget(free_bytes=0, active_workspace_bytes_per_slot=1))
        for cap in (1, 2, 3, 4, 5, 8, 10):
            budget = MemoryBudget(free_bytes=cap, active_workspace_bytes_per_slot=1)
            groups = plan_groups(states, (3,4,8), budget)
            self.assertTrue(all(g.workset == g.compile_width <= cap for g in groups))
            self.assertEqual([x for g in groups for x in g.slot_ids], list(range(10)))

    def test_exit_reenter_different_order_and_lengths(self):
        target = FakeTarget()
        c = FlexController(target, compile_widths=(4, 8, 64), vocab_size=100000)
        for logical, length in ((17, 900), (2, 20), (91, 400), (4, 700), (33, 11)):
            c.enter(logical, length=length, token=logical + 1)
        out = c.step(order=(91, 2, 33, 17, 4))
        self.assertEqual(set(out), {2, 4, 17, 33, 91})
        self.assertEqual(target.calls[0][0], "batch")
        self.assertEqual(target.calls[0][1], (91, 2, 33, 17))
        self.assertEqual(target.calls[1][1], (4,))
        c.exit(2)
        c.exit(33)
        c.reenter(55, length=3, token=8)
        out = c.step(order=(55, 4, 91, 17))
        self.assertEqual(set(out), {4, 17, 55, 91})
        self.assertNotIn(2, out)
        self.assertNotIn(33, out)
        self.assertEqual(c.slots[55].generation, 0)
        c.reenter(2, length=5, token=9)
        self.assertEqual(c.slots[2].generation, 1)

    def test_fallback_pair_and_single_and_reject_duplicate(self):
        target = FakeTarget()
        c = FlexController(target, compile_widths=(8,))
        c.enter(8, length=1, token=1)
        c.enter(3, length=2, token=2)
        c.step(order=(3, 8))
        self.assertEqual([x[0] for x in target.calls], ["single", "single"])
        c.exit(3)
        c.step(order=(8,))
        self.assertEqual(target.calls[-1][0], "single")
        with self.assertRaises(Flex58Error):
            plan_groups((SlotState(1, 1, 1), SlotState(1, 2, 2)), (8,))
        with self.assertRaises(Flex58Error):
            c.enter(8, length=3, token=3)

    def test_no_retry_after_partial_dispatch(self):
        target = FakeTarget()
        c = FlexController(target, compile_widths=(4,))
        for i in range(5):
            c.enter(i, length=10, token=3)
        target.forward_single_slot = lambda *args: -1
        with self.assertRaises(Flex58Error):
            c.step()
        with self.assertRaisesRegex(Flex58Error, 'previously failed'):
            c.step()
        self.assertEqual(len(target.calls), 1)


if __name__ == "__main__":
    unittest.main()
