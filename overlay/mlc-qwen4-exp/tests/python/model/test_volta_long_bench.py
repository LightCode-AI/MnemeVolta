"""Test single- and dual-stream timing without importing the GPU runtime."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from v100_qwen4_long_bench import decode_metrics, dual_prefill, percentile


class BenchTimingTest(unittest.TestCase):
    def test_prefill_rotates_chunks_and_preserves_shorter_anchor(self):
        calls = []

        def greedy(slot, ids, mode):
            calls.append((slot.index, len(ids), mode))
            slot.length += len(ids)
            return ids[-1]

        slots = [SimpleNamespace(index=i, length=0) for i in range(2)]
        target = SimpleNamespace(slots=slots, greedy=greedy)
        inputs = [range(3), range(10, 17)]
        self.assertEqual(dual_prefill(target, inputs, 2, True), [2, 16])
        self.assertEqual(calls, [(i, n, 'prefill') for i, n in
                                 [(0, 2), (1, 2), (0, 1), (1, 2), (1, 2), (1, 1)]])
        with self.assertRaisesRegex(ValueError, 'empty slots'):
            dual_prefill(target, inputs, 2, True)

    def test_paired_completion_uses_one_wall_clock(self):
        out = decode_metrics([[1.0, 2.0], [1.0, 2.0]], [0.0, 0.0], 2.0)
        self.assertEqual(out['aggregate_tokens_per_s'], 2)
        self.assertEqual([s['effective_tokens_per_s'] for s in out['streams']], [1, 1])

    def test_dual_tpot_counts_waiting_between_turns(self):
        out = decode_metrics([[1.0, 3.0], [2.0, 4.0]], [0.0, 0.0], 4.0)
        self.assertEqual(out["decode_steps"], 4)
        self.assertEqual(out["aggregate_tokens_per_s"], 1)
        self.assertEqual(out["streams"][0]["tpot_p50_ms"], 1500)
        self.assertEqual(out["streams"][1]["effective_tokens_per_s"], .5)
        self.assertEqual(out["streams"][1]["tpot_p95_ms"], 2000)

    def test_single_decode_and_percentile(self):
        out = decode_metrics([[2.0, 3.0, 4.0]], [1.0], 3.0)
        self.assertEqual(out["aggregate_tokens_per_s"], 1)
        self.assertEqual(out["streams"][0]["tpot_p50_ms"], 1000)
        self.assertEqual(percentile(list(range(1, 101)), .95), 95)

    def test_nonmonotonic_timestamps_fail(self):
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            decode_metrics([[2.0, 1.0]], [0.0], 3.0)


if __name__ == "__main__":
    unittest.main()
