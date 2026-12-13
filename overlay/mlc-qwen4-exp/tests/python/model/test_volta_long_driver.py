"""CPU tests for one-shot publication and fixed-width speculation (no TVM required)."""

import ast
import ctypes
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


def load_driver_functions():
    # The inference entry point imports the native MLC runtime. Exercise the
    # pure control flow in isolation with stub cache/drafter implementations.
    path = Path(__file__).resolve().parents[3] / "scripts/v100_qwen4_long.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"Slot", "generate_step", "ple_rows_for_decode"}
    nodes = [n for n in module.body if getattr(n, "name", None) in wanted]
    ns = dict(dataclass=dataclass, field=field, np=np, trace=lambda *_a, **_kw: None)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), ns)
    return ns["Slot"], ns["generate_step"], ns["ple_rows_for_decode"]


Slot, generate_step, ple_rows_for_decode = load_driver_functions()


class FakeTarget:
    def __init__(self, predictions):
        self.predictions = predictions
        self.forwards = []
        self.committed = []

    def forward(self, slot, rows, mode, want_taps=False):
        self.forwards.append((list(rows), mode, want_taps))
        logits = np.full((len(rows), 32), -5.0)
        logits[np.arange(len(rows)), self.predictions[:len(rows)]] = 1.0
        return SimpleNamespace(logits=logits, taps={20: np.arange(len(rows))})

    def accept(self, _slot, keep):
        self.committed.append(keep)


class FakeDraft:
    def propose(self, *_args):
        return tuple(range(10, 17))

    def ingest(self, prefix, taps):
        return (*prefix, *taps[20].tolist())


class LongDriverTest(unittest.TestCase):
    def test_host_ple_row_hash_respects_int64_wrap_and_segment_boundary(self):
        layout = {
            "eos": 248044,
            # Deliberately exceed the production multiplier bound to exercise
            # the signed wrap case as well as the real segment-boundary logic.
            "multipliers": [(1 << 46) + 1, 14803456863087, 25823309130431],
            "sizes": [10_000_019 + 2 * i for i in range(16)],
            "offsets": [10_000_101 * i for i in range(16)],
        }
        mixed_overflow = False
        for old, new, current in [(1, 2, 3), (248300, 248312, 248319), (93211, 248044, 22222),
                                  (24991, 248043, 248044), (248044, 248044, 0), (248044, 2, 42)]:
            expected = []
            for i in range(16):
                positions = (current, new, layout["eos"] if new == layout["eos"] else old)
                mixed = 0
                for j in range(2 + i // 8):
                    operand = ctypes.c_int64(positions[j] * layout["multipliers"][j]).value
                    mixed = ctypes.c_int64(mixed ^ operand).value
                mixed_overflow |= mixed < 0
                expected.append(mixed % layout["sizes"][i] + layout["offsets"][i])
            self.assertEqual(ple_rows_for_decode((old, new), current, layout), expected)
        self.assertTrue(mixed_overflow)

    def test_partial_accept_only_commits_verified_taps(self):
        s = Slot(0, last=4, draft_prefix=())
        target = FakeTarget([10, 11, 25, 0, 0, 0, 0, 0])
        target.embed = target.logits = None
        generate_step(target, s, FakeDraft(), 16, set(), False, strict=False)
        self.assertEqual(s.tokens, [4, 10, 11])
        self.assertEqual(s.last, 25)
        self.assertEqual(s.draft_prefix, (0, 1, 2))
        self.assertEqual(target.committed, [3])

    def test_eos_remains_unprocessed_in_both_paths(self):
        target = FakeTarget([10, 11, 0, 0, 0, 0, 0, 0])
        target.embed = target.logits = None
        s = Slot(0, last=4, draft_prefix=())
        generate_step(target, s, FakeDraft(), 16, {11}, False, strict=False)
        self.assertEqual(s.tokens, [4, 10, 11])
        self.assertEqual(s.draft_prefix, (0, 1))
        self.assertEqual(target.committed, [2])
        eos_anchor = Slot(1, last=11)
        generate_step(target, eos_anchor, None, 16, {11}, False)
        self.assertEqual(eos_anchor.tokens, [11])
        self.assertEqual(len(target.forwards), 1)

    def test_draft_tail_does_not_launch_oversized_verifier(self):
        s = Slot(0, last=4, draft_prefix=())
        target = FakeTarget([25])
        generate_step(target, s, FakeDraft(), 8, set(), False)
        self.assertEqual(target.forwards, [([4], "decode", False)])
        self.assertEqual(s.tokens, [4])
        self.assertEqual(s.last, 25)

    def test_strict_verify_resolves_batch_delta_with_bounded_replay(self):
        class DifferentBatchTarget(FakeTarget):
            def forward(self, slot, rows, mode, want_taps=False):
                if mode == "decode":
                    self.predictions = [25]
                return super().forward(slot, rows, mode, want_taps)

        s = Slot(0, length=524270, last=4, draft_prefix=())
        target = DifferentBatchTarget([10, 11, 12, 13, 14, 15, 16, 17])
        target.embed = target.logits = None
        generate_step(target, s, FakeDraft(), 16, set(), False, strict=True)
        self.assertEqual(target.committed, [0])
        self.assertEqual(len(target.forwards), 2)
        self.assertEqual(target.forwards[-1], ([4], "decode", True))
        self.assertEqual(s.tokens, [4])
        self.assertEqual(s.last, 25)
        self.assertEqual(s.draft_prefix, (0,))
        self.assertTrue(s.rounds[0]["batch_prediction_delta"])


if __name__ == "__main__":
    unittest.main()
