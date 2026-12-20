"""CPU-side scheduler for exact-width active-slot decode.

This module deliberately does not import TVM or touch a GPU.  It is the
controller for the compiled graph: a runtime can provide three methods on a
target (``forward_batch_subset``, ``forward_pair_slots`` and
``forward_single_slot``), while this module owns logical-slot validation,
static graph-width selection, memory budgeting, exit/re-entry and ordering.

The resident arena, the ordered list of active slots, and a single static
graph launch are different sizes. Each launch uses exactly its real width.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Protocol, Sequence


MAX_LOGICAL_SLOTS = 128


class Flex58Error(ValueError):
    """Invalid active-slot state or an unsafe scheduling request."""


class FlexTarget(Protocol):
    def forward_batch_subset(self, slot_ids: Sequence[int], ids: Sequence[int],
                             compile_width: int) -> Sequence[int]: ...

    def forward_pair_slots(self, slot_ids: Sequence[int], ids: Sequence[int]) -> Sequence[int]: ...

    def forward_single_slot(self, slot_id: int, token: int) -> int: ...


@dataclass(frozen=True)
class SlotState:
    logical_slot: int
    length: int
    token: int
    generation: int = 0
    active: bool = True


@dataclass(frozen=True)
class MemoryBudget:
    """Conservative per-rank budget for active rows.

    Charge all not-yet-allocated resident state to fixed_bytes, NEVER to the
    active row count. If sampling live free memory after allocation, do not
    count resident bytes twice. Only transient storage scales with the group.
    """

    free_bytes: int
    fixed_bytes: int = 0
    active_workspace_bytes_per_slot: int = 0
    safety_bytes: int = 0

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.free_bytes, self.fixed_bytes,
                                                   self.active_workspace_bytes_per_slot, self.safety_bytes)):
            raise Flex58Error('memory sizes must be non-negative integer bytes')

    def max_active_slots(self, *, hard_limit: int = MAX_LOGICAL_SLOTS) -> int:
        if type(hard_limit) is not int or not 0 <= hard_limit <= MAX_LOGICAL_SLOTS:
            raise Flex58Error('invalid batch size cap')
        per = self.active_workspace_bytes_per_slot
        remaining = self.free_bytes - self.fixed_bytes - self.safety_bytes
        if remaining <= 0:
            return 0
        if not per:
            return hard_limit
        return min(hard_limit, remaining // per)

    def fits(self, rows: int) -> bool:
        return rows >= 0 and rows <= self.max_active_slots()


@dataclass(frozen=True)
class BatchGroup:
    slot_ids: tuple[int, ...]
    lengths: tuple[int, ...]
    workset: int
    compile_width: int
    mode: str  # "batch", "pair", or "single"

    def __post_init__(self) -> None:
        if len(self.slot_ids) != self.workset or len(self.lengths) != self.workset:
            raise Flex58Error("group metadata does not match workset")
        if len(set(self.slot_ids)) != self.workset:
            raise Flex58Error("a group contains a duplicate logical slot")
        if self.mode not in ('single', 'pair', 'batch') or self.workset != self.compile_width:
            raise Flex58Error('every launch requires an exact static width')
        if self.mode == "batch" and not (3 <= self.workset <= MAX_LOGICAL_SLOTS):
            raise Flex58Error("invalid batch workset/compile width")
        if self.mode == "pair" and self.workset != 2:
            raise Flex58Error("pair group must contain exactly two real rows")
        if self.mode == "single" and self.workset != 1:
            raise Flex58Error("single group must contain exactly one real row")


def normalize_widths(widths: Iterable[int]) -> tuple[int, ...]:
    widths = tuple(widths)
    if any(type(x) is not int or x < 3 or x > MAX_LOGICAL_SLOTS for x in widths) or len(set(widths)) != len(widths):
        raise Flex58Error("compile widths must be distinct integers in [3, 128]")
    return tuple(sorted(widths))


def choose_compile_width(workset: int, compile_widths: Sequence[int]) -> int | None:
    """Return the generated width with an exact tensor shape for ``workset``.

    Static Relax/CUDA graphs are shape-specialized.  A width-8 graph cannot be
    called with five rows without padding, and flex58 explicitly forbids such
    padding.  Therefore the workset itself must be one of the compiled widths.
    """
    if workset < 3:
        return None
    widths = normalize_widths(compile_widths)
    return workset if workset in widths else None


def plan_groups(slots: Sequence[SlotState], compile_widths: Sequence[int],
                budget: MemoryBudget | None = None) -> tuple[BatchGroup, ...]:
    """Minimize real graph calls for the ordered request list, with no padding."""
    widths = normalize_widths(compile_widths)
    active = tuple(slots)
    if len({slot.logical_slot for slot in active}) != len(active):
        raise Flex58Error("active logical slots must be unique")
    if any(type(slot.logical_slot) is not int or not 0 <= slot.logical_slot < MAX_LOGICAL_SLOTS for slot in active):
        raise Flex58Error("logical slot is outside [0, 128)")
    if any(not slot.active or slot.length <= 0 for slot in active):
        raise Flex58Error("inactive or empty slots cannot be submitted")
    if not active:
        return ()
    max_rows = min(MAX_LOGICAL_SLOTS, budget.max_active_slots() if budget else MAX_LOGICAL_SLOTS)
    if max_rows < 1:
        raise Flex58Error("memory budget cannot admit one active slot")

    # A legacy pair must be the even/odd adjacent logical IDs in that order.
    # Solve over the whole queue (not arbitrary max_rows-sized partitions).
    count = len(active)
    best = [()] * (count + 1)
    for i in reversed(range(count)):
        choices = [1] + [w for w in widths if w <= min(max_rows, count-i)]
        first = active[i].logical_slot
        if (max_rows >= 2 and i+1 < count and not (first & 1)
                and active[i+1].logical_slot == first+1):
            choices.append(2)
        w = min(choices, key=lambda w: (len(best[i+w]), -w))
        best[i] = (w,) + best[i+w]
    cursor, groups = 0, []
    for w in best[0]:
        rows = active[cursor:cursor+w]
        mode = 'single' if w == 1 else 'pair' if w == 2 else 'batch'
        groups.append(BatchGroup(tuple(x.logical_slot for x in rows),
                                 tuple(x.length for x in rows), w, w, mode))
        cursor += w
    return tuple(groups)


@dataclass
class _MutableSlot:
    logical_slot: int
    length: int
    token: int
    generation: int = 0
    active: bool = True

    def snapshot(self) -> SlotState:
        return SlotState(self.logical_slot, self.length, self.token, self.generation, self.active)


@dataclass
class FlexController:
    """Logical-slot controller; target calls are injected for GPU integration."""

    target: FlexTarget
    compile_widths: tuple[int, ...] = (4, 8)
    budget: MemoryBudget | None = None
    vocab_size: int = 248077
    slots: dict[int, _MutableSlot] = field(default_factory=dict)
    history: list[tuple[BatchGroup, ...]] = field(default_factory=list)
    failed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.compile_widths = normalize_widths(self.compile_widths)
        if hasattr(self.target, 'widths') and not set(self.compile_widths).issubset(self.target.widths):
            raise Flex58Error('controller requested an uncompiled width')

    def enter(self, logical_slot: int, *, length: int, token: int, generation: int = 0) -> None:
        self._validate_slot(logical_slot)
        if type(length) is not int or type(token) is not int or length <= 0 or not 0 <= token < self.vocab_size:
            raise Flex58Error("entry needs a positive length and valid token")
        if logical_slot in self.slots and self.slots[logical_slot].active:
            raise Flex58Error("logical slot is already active")
        old = self.slots.get(logical_slot)
        self.slots[logical_slot] = _MutableSlot(logical_slot, length, token, old.generation+1 if old else generation, True)

    def exit(self, logical_slot: int) -> None:
        slot = self._get(logical_slot)
        slot.active = False

    def reenter(self, logical_slot: int, *, length: int, token: int) -> None:
        self.enter(logical_slot, length=length, token=token)

    def active(self, order: Sequence[int] | None = None) -> tuple[SlotState, ...]:
        if order is None:
            ids = sorted(self.slots)
        else:
            ids = list(order)
        if len(set(ids)) != len(ids):
            raise Flex58Error("active order contains duplicate logical slot")
        result = []
        for logical in ids:
            slot = self._get(logical)
            if slot.active:
                result.append(slot.snapshot())
        return tuple(result)

    def step(self, *, order: Sequence[int] | None = None,
             on_exit: Iterable[int] = ()) -> dict[int, int]:
        """Advance exactly the currently active rows once.

        ``on_exit`` is applied before grouping, so an exited row is not
        accidentally advanced as padding.  Returned tokens are keyed by real
        logical slot IDs only.  A target may return a mapping or a sequence
        matching the submitted slot order.
        """
        if self.failed:
            raise Flex58Error('dispatch previously failed; discard this controller and worker session')
        for logical in on_exit:
            self.exit(logical)
        states = self.active(order)
        groups = plan_groups(states, self.compile_widths, self.budget)
        if not groups:
            return {}
        # A late error cannot atomically roll back a prior group's in-place
        # RNN write. Poison before the first submission; never retry a prefix.
        self.failed = True
        outputs: dict[int, int] = {}
        for group in groups:
            ids = [self._get(logical).token for logical in group.slot_ids]
            if group.mode == "batch":
                raw = self.target.forward_batch_subset(group.slot_ids, ids, group.compile_width)
            elif group.mode == "pair":
                raw = self.target.forward_pair_slots(group.slot_ids, ids)
            else:
                raw = [self.target.forward_single_slot(group.slot_ids[0], ids[0])]
            if isinstance(raw, Mapping):
                if set(raw) != set(group.slot_ids):
                    raise Flex58Error('target returned unexpected logical slots')
                got = [raw.get(logical) for logical in group.slot_ids]
            else:
                got = list(raw)
            if len(got) != group.workset or any(x is None for x in got):
                raise Flex58Error("target returned the wrong number of real rows")
            for logical, token in zip(group.slot_ids, got):
                if not isinstance(token, int) or not 0 <= token < self.vocab_size:
                    raise Flex58Error(f"invalid top1 for logical slot {logical}")
                outputs[logical] = token
        if set(outputs) != {state.logical_slot for state in states}:
            raise Flex58Error("step did not return exactly the active logical slots")
        for logical, token in outputs.items():
            slot = self._get(logical)
            if not slot.active:
                raise Flex58Error("target advanced a slot that exited this step")
            slot.token = token
            slot.length += 1
        self.history.append(groups)
        self.failed = False
        return outputs

    def _get(self, logical_slot: int) -> _MutableSlot:
        self._validate_slot(logical_slot)
        try:
            return self.slots[logical_slot]
        except KeyError as exc:
            raise Flex58Error(f"unknown logical slot {logical_slot}") from exc

    @staticmethod
    def _validate_slot(logical_slot: int) -> None:
        if type(logical_slot) is not int or not 0 <= logical_slot < MAX_LOGICAL_SLOTS:
            raise Flex58Error("logical slot must be an integer in [0, 128)")
