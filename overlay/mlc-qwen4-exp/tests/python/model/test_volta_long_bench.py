"""Test single- and dual-stream timing without importing the GPU runtime."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from v100_qwen4_long_bench import decode_metrics, percentile


class BenchTimingTest(unittest.TestCase):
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
