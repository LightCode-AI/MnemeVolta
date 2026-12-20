"""Actual LongTarget adapter for the generated flex58 active-slot ABI.

There is no model-loading or service logic here.  The caller supplies an
already configured LongTarget, with whichever weight preparation policy its
model uses.  The same adapter is exercised by a CPU fake in tools/test_active_slots.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Sequence

from flex58 import Flex58Error, FlexController, MemoryBudget, normalize_widths


PREFIX = 'mlc.qwen4_long_cache.'
TP2 = 'mlc.qwen4.tp2_exchange.'


def _rank_values(ref) -> list[int]:
    return [int(ref.debug_get_from_remote(r)) for r in (0, 1)]


@dataclass(frozen=True)
class DispatchCounters:
    batch_calls: tuple[int, int]
    lane_epochs: tuple[tuple[int, int], ...]


class LongTargetAdapter:
    """Bind flex58 logical groups to one already-loaded LongTarget.

    `widths` must list exactly the static graph entry points in the loaded VM.
    Slot IDs are logical sequence IDs; BeginForward resolves their physical
    storage rows.  The adapter preserves input order and never pads a batch.
    """

    def __init__(self, target, *, widths: Sequence[int] = (4, 8),
                 shape_factory: Callable[[Sequence[int]], object] | None = None,
                 audit_lanes: bool = True):
        self.target = target
        if getattr(target, 'host_ple', False) or getattr(target, 'rank_top1', False):
            raise Flex58Error('host PLE and rank-local top1 use incompatible singleton-only ABIs')
        self.widths = normalize_widths(widths)
        self.audit_lanes = audit_lanes
        self._shape = shape_factory or self._tvm_shape
        self._wide = {}
        # Opt in only for graphs that explicitly advertise local logits.
        self._local8 = os.getenv('MLC_DECODE8_LOCAL') == '1'
        self._pair = None
        self._seen_widths: set[int] = set()
        self._batch_calls = 0
        self.pair_calls = self.single_calls = 0
        self.closed = False
        self._submitted = [0]*128  # physical wide mailbox lanes, not logical slots

    @staticmethod
    def _tvm_shape(ids: Sequence[int]):
        # Defer imports until called, so CPU-only tests remain dependency-free.
        from tvm.runtime import ShapeTuple
        return ShapeTuple(list(ids))

    def _validate(self, slots: Sequence[int], ids: Sequence[int]) -> None:
        t = self.target
        if self.closed:
            raise Flex58Error('adapter released')
        if len(slots) != len(ids) or not slots or len(set(slots)) != len(slots):
            raise Flex58Error('invalid logical-slot vector')
        if any(type(x) is not int or not 0 <= x < len(t.slots) for x in slots):
            raise Flex58Error('slot outside the resident cache arena')
        if any(type(x) is not int or not 0 <= x < t.active_vocab for x in ids):
            raise Flex58Error('token outside the active vocabulary')
        for logical in slots:
            s = t.slots[logical]
            if s.index != logical or s.verify_rows or not 0 < s.length < t.context:
                raise Flex58Error(f'invalid committed slot {logical}')

    def _results(self, reply, slots: Sequence[int]) -> list[int]:
        values = reply.debug_get_from_remote(0).numpy().tolist()
        if len(values) != len(slots) or any(type(v) is not int or not 0 <= v < self.target.active_vocab for v in values):
            raise Flex58Error('invalid top1 returned by target')
        # Advance only after the worker has returned all real rows.  No other
        # logical slot is ever modified, including an exited/re-entered slot.
        for logical in slots:
            self.target.slots[logical].length += 1
        return values

    def forward_batch_subset(self, slot_ids: Sequence[int], ids: Sequence[int],
                             compile_width: int) -> list[int]:
        self._validate(slot_ids, ids)
        t = self.target
        n = len(slot_ids)
        if n != compile_width or n not in self.widths or n < 3:
            raise Flex58Error('static batch width must equal the real active row count')
        stage, _ = t._greedy_input(list(ids))
        use_local = self._local8 and n == 8
        if n not in self._wide:
            symbol = 'batch_decode_b8_local' if use_local else f'batch_decode_b{n}'
            fn = t.call('ffi.ModuleGetFunction')(t.mlc, symbol, False)
            self._wide[n] = (fn, t.session.empty((n, 256), 'int32'),
                             t.session.empty((n,), 'int32'))
        fn, work, out = self._wide[n]
        entry = 'forward_batch_local8' if use_local else 'forward_batch_subset'
        reply = t.call(PREFIX+entry)(
            t.cache, t.rnn, t._greedy_embed, fn, t.params, stage, work, out,
            t.h, t.active_vocab, self._shape(slot_ids))
        values = self._results(reply, slot_ids)
        self._seen_widths.add(n)
        self._batch_calls += 1
        for lane in range(n):
            self._submitted[lane] += 80
        return values

    def forward_pair_slots(self, slot_ids: Sequence[int], ids: Sequence[int]) -> list[int]:
        self._validate(slot_ids, ids)
        t = self.target
        if len(slot_ids) != 2:
            raise Flex58Error('pair ABI needs exactly two slots')
        # The old paired ABI only accepts an even/adjacent logical pair.  A
        # non-adjacent or reversed pair is safely decomposed into singleton
        # calls rather than reordering the rows or pretending they are adjacent.
        if slot_ids[0] & 1 or slot_ids[1] != slot_ids[0]+1:
            return [self.forward_single_slot(s, x) for s, x in zip(slot_ids, ids)]
        if self._pair is None:
            fn = t.call('ffi.ModuleGetFunction')(t.mlc, 'batch_decode_pair', False)
            self._pair = (fn, t.session.empty((2,256), 'int32'), t.session.empty((2,), 'int32'))
        fn, work, out = self._pair
        stage, _ = t._greedy_input(list(ids))
        reply = t.call(PREFIX+'forward_pair_slots')(
            t.cache, t.rnn, t._greedy_embed, fn, t.params, stage, work, out,
            t.h, t.active_vocab, slot_ids[0])
        values = self._results(reply, slot_ids)
        self.pair_calls += 1
        return values

    def forward_single_slot(self, slot_id: int, token: int) -> int:
        self._validate([slot_id], [token])
        # LongTarget.greedy performs its own authoritative worker+controller
        # length update.  Do not apply the batch path's increment a second time.
        result = int(self.target.greedy(self.target.slots[slot_id], [token], 'decode'))
        if not 0 <= result < self.target.active_vocab:
            raise Flex58Error('invalid singleton top1')
        self.single_calls += 1
        return result

    def counters(self) -> DispatchCounters:
        """Audit physical TP2 lanes independently across interleaved widths.

        This intentionally does not call batch56's ``wide_epochs(b)``: after
        B=8 -> B=4 -> B=8, lanes 0..3 have advanced 240 epochs and 4..7 only
        160.  Cumulative equality would reject a completely legal schedule.
        """
        t = self.target
        calls = tuple(_rank_values(t.call(PREFIX+'batch56_runs')(t.cache)))
        if calls != (self._batch_calls,)*2:
            raise Flex58Error(f'rank batch count mismatch: {calls} expected {self._batch_calls}')
        lanes = []
        if self.audit_lanes and self._batch_calls:
            # Include unused lanes to detect an accidental wider launch. Keep
            # this explicit audit outside timed per-token decode loops.
            for lane in range(128):
                got = tuple(_rank_values(t.call(TP2+'wide_lane_epochs')(lane)))
                if got != (self._submitted[lane],)*2:
                    raise Flex58Error(f'wide lane {lane}: {got}, expected {self._submitted[lane]}')
                lanes.append(got)
        return DispatchCounters(calls, tuple(lanes))

    def budget_from_live_state(self, *, safety_bytes: int = 0,
                               active_workspace_bytes_per_slot: int = 0) -> MemoryBudget:
        """Read actual current *free* bytes, never double-count resident state.

        KV/RNN are already allocated for the resident arena. Shrinking a batch
        does not free them, so this budget only charges additional workspace.
        A caller provisioning a new arena must instead use ``resident_budget``.
        """
        free = min(_rank_values(self.target.call(PREFIX+'free_bytes')()))
        return MemoryBudget(free_bytes=free, safety_bytes=safety_bytes,
                            active_workspace_bytes_per_slot=active_workspace_bytes_per_slot)

    @staticmethod
    def resident_budget(*, free_before_arena: int, resident_slots: int,
                        kv_per_slot: int, rnn_per_slot: int, shared_bytes: int = 0,
                        safety_bytes: int = 0, workspace_per_active_slot: int = 0) -> MemoryBudget:
        """Budget a new arena before allocating it; all resident slots count.

        Reducing workset does not reduce KV/RNN already required by resident
        slots, so all such bytes are charged to the fixed portion up front.
        """
        if not 1 <= resident_slots <= 128:
            raise Flex58Error('invalid resident slot count')
        if min(free_before_arena, kv_per_slot, rnn_per_slot, shared_bytes,
               safety_bytes, workspace_per_active_slot) < 0:
            raise Flex58Error('negative memory quantity')
        fixed = resident_slots * (kv_per_slot + rnn_per_slot) + shared_bytes
        return MemoryBudget(free_bytes=free_before_arena, fixed_bytes=fixed,
                            safety_bytes=safety_bytes,
                            active_workspace_bytes_per_slot=workspace_per_active_slot)

    def release(self) -> None:
        # Release graph closures before LongTarget.release tears down the VM.
        self.closed = True
        self._wide.clear()
        self._pair = None
        self._seen_widths.clear()


class FlexSession:
    """Serial orchestration of real prefill/reset, ordered subset steps and audit.

    Use one session for the lifetime of a fresh cache + TP2 mailbox. Logical
    generation numbers are not worker rows. Only enter() consumes a prompt;
    exit() removes the old KV/RNN generation before the same slot is reused.
    """

    def __init__(self, target, *, widths, workspace_per_active_slot: int,
                 safety_bytes: int, shape_factory=None):
        if type(workspace_per_active_slot) is not int or workspace_per_active_slot <= 0:
            raise Flex58Error('supply a positive transient workspace estimate')
        if type(safety_bytes) is not int or safety_bytes < 0:
            raise Flex58Error('invalid GPU headroom')
        if not 1 <= len(target.slots) <= 128:
            raise Flex58Error('invalid resident slot count')
        self.target = target
        self.adapter = LongTargetAdapter(target, widths=widths, shape_factory=shape_factory)
        self.controller = FlexController(self.adapter, self.adapter.widths, vocab_size=target.active_vocab)
        self.workspace_per_active_slot = workspace_per_active_slot
        self.safety_bytes = safety_bytes
        self._ready = False

    def _check(self):
        if self.controller.failed or self.adapter.closed:
            raise Flex58Error('discard the closed or failed session; do not replay a partial step')

    def _slot(self, index):
        self._check()
        if type(index) is not int or not 0 <= index < len(self.target.slots):
            raise Flex58Error('slot outside resident arena')
        return self.target.slots[index]

    def _sync(self):
        for rank in (0, 1):
            self.target.session._sync_worker(rank)

    def _budget(self):
        return self.adapter.budget_from_live_state(safety_bytes=self.safety_bytes,
                                                  active_workspace_bytes_per_slot=self.workspace_per_active_slot)

    def _verify_lengths(self):
        for i, slot in enumerate(self.target.slots):
            state = self.controller.slots.get(i)
            expected = state.length if state and state.active else 0
            actual = _rank_values(self.target.call(PREFIX+'length')(self.target.cache, i))
            if slot.index != i or slot.length != expected or actual != [expected, expected]:
                raise Flex58Error(f'slot {i} length divergence: {slot.length}, {actual}, expected {expected}')

    def start(self):
        """Check the caller's fresh, fully reserved arena before accepting work."""
        self._check()
        if self._ready:
            raise Flex58Error('already started')
        self._sync()
        self._verify_lengths()
        t = self.target
        if _rank_values(t.call(PREFIX+'slot_count')(t.cache)) != [len(t.slots)]*2:
            raise Flex58Error('resident arena size mismatch')
        for i in range(len(t.slots)):
            if min(_rank_values(t.call(PREFIX+'resident_bytes')(t.cache, i))) <= 0:
                raise Flex58Error('reserve every slot before sampling live GPU free memory')
        self.adapter.counters()
        if not self._budget().fits(1):
            raise Flex58Error('no per-step GPU headroom after reservation')
        self._ready = True
        return self

    def enter(self, index: int, prompt: Sequence[int]) -> int:
        slot = self._slot(index)
        t = self.target
        if not self._ready or slot.length or slot.verify_rows or not 0 < len(prompt) < t.context:
            raise Flex58Error('admission requires a free slot and room for at least one decode step')
        if any(type(token) is not int or not 0 <= token < t.active_vocab for token in prompt):
            raise Flex58Error('invalid prompt token')
        self.controller.failed = True
        for offset in range(0, len(prompt), t.chunk):
            anchor = int(t.greedy(slot, list(prompt[offset:offset+t.chunk]), 'prefill'))
        self._sync()
        if slot.length != len(prompt):
            raise Flex58Error('incomplete prefill')
        self.controller.enter(index, length=slot.length, token=anchor)
        self.controller.failed = False
        return anchor

    def exit(self, index: int) -> None:
        slot = self._slot(index)
        if not self._ready or not self.controller.active([index]):
            raise Flex58Error('not active')
        self.controller.failed = True
        self.target.reset(slot)  # LongTarget clears KV and removes/re-adds the RNN sequence.
        self._sync()
        if slot.length != 0:
            raise Flex58Error('reset did not clear length')
        self.controller.exit(index)
        self.controller.failed = False

    def step(self, order: Sequence[int] | None = None) -> dict[int, int]:
        self._check()
        if not self._ready:
            raise Flex58Error('call start() before dispatch')
        states = self.controller.active(order)
        if not states:
            return {}
        self.adapter._validate([s.logical_slot for s in states], [s.token for s in states])
        for s in states:
            if self.target.slots[s.logical_slot].length != s.length:
                raise Flex58Error('controller length changed outside this session')
        self.controller.budget = self._budget()
        result = self.controller.step(order=[s.logical_slot for s in states])
        self.controller.failed = True
        self._sync()
        self.controller.failed = False
        return result

    def audit(self) -> DispatchCounters:
        self._check()
        self.controller.failed = True
        self._sync()
        self._verify_lengths()
        counts = self.adapter.counters()
        self.controller.failed = False
        return counts
