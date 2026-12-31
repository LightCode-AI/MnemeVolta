"""Guard against accidentally labelling cache hits as uncached throughput."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
import http_compare as bench


class TimingTests(unittest.TestCase):
    def test_reject_warm_protocol_comparison(self):
        with patch.object(bench, 'cache_stats', return_value={'budget_bytes': 1}):
            with self.assertRaisesRegex(ValueError, 'QV_CONTEXT_CACHE_MIB=0'):
                bench.compare(1, None, [], 1, 1)

    def replay(self, counters, outputs):
        stats = [dict(hits=h, misses=m, reused_tokens=n, budget_bytes=100) for h, m, n in counters]
        replies = [((text, 'length', 5, 1), 5 - i, 4 - i) for i, text in enumerate(outputs)]
        with patch.object(bench, 'cache_stats', side_effect=stats), \
                patch.object(bench, 'encode_chat', return_value=range(5)), \
                patch.object(bench, 'run', side_effect=replies) as run:
            result = bench.repeat_sse(1, None, [], 1, len(outputs) - 1)
            for call in run.call_args_list:
                self.assertEqual(call.args[2]['reasoning_effort'], 'off')
            return result

    def test_first_write_not_in_hit_median(self):
        result = self.replay([(0, 0, 0), (0, 1, 0), (1, 1, 5), (2, 1, 10)], 'aaa')
        self.assertEqual(result['first_write']['cached_tokens'], 0)
        self.assertEqual(result['median_hit_s'], 3.5)
        self.assertEqual(result['median_hit_first_content_s'], 2.5)

    def test_partial_hit_concurrent_request_or_changed_text_invalidates_run(self):
        for last in ((1, 1, 4), (2, 1, 10), (0, 2, 0)):
            with self.assertRaises(ValueError):
                self.replay([(0, 0, 0), (0, 1, 0), last], 'aa')
        with self.assertRaisesRegex(ValueError, 'response'):
            self.replay([(0, 0, 0), (0, 1, 0), (1, 1, 5)], 'ab')


if __name__ == '__main__':
    unittest.main()
