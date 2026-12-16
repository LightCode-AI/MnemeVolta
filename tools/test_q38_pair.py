# SPDX-License-Identifier: Apache-2.0
"""CPU-only dual-stream transaction and scheduler tests. No checkpoint needed."""

from contextlib import nullcontext
from pathlib import Path
from queue import Queue
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_api import Request, schedule
from q38_pair import PairedTP, verified_three


def engine():
    p = PairedTP.__new__(PairedTP)
    p.context = 128
    p.devices = [nullcontext()]
    p._failed = False
    p.targets = [SimpleNamespace(position=pos, image=None, _embed=lambda ids: (ids, None))
                 for pos in (13, 19)]
    p.hist = [[0] * 4 for _ in range(2)]
    p.single_steps = [0, 0]
    p.single_mtp = True
    p._solo = [Mock(), Mock()]
    p.solo_hist = [[0] * 4 for _ in range(2)]
    p.verifier = Mock()
    p.verifier.hidden.return_value = list('abcdef')
    p.draft = Mock(pos=[13, 19], repair_enabled=False)
    p.draft.propose_pair.return_value = [(2, 3), (5, 6)]
    return p


class PairTests(unittest.TestCase):
    def test_single_slot_replay_uses_only_its_own_verified_history(self):
        for guesses, expected in (([9, 3, 4], [9]), ([2, 7, 4], [2, 7]),
                                  ([2, 3, 4], [2, 3, 4])):
            p = engine()
            p.draft.propose.return_value = (2, 3)
            p._solo[1].step.return_value = guesses
            p._solo[1].hidden.return_value = list('xyz')
            self.assertEqual(p.decode_one(1, 1, 3, {7}), expected)
            n = len(expected)
            p._solo[1].step.assert_called_once_with([1, 2, 3], 19)
            p._solo[1].commit.assert_called_once_with(n)
            p.draft.commit.assert_called_once_with(1, [1, 2, 3][:n], list('xyz')[:n])
            p.draft.try_repair.assert_not_called()
            p._solo[0].step.assert_not_called()
            p.verifier.step.assert_not_called()
            self.assertEqual([t.position for t in p.targets], [13, 19 + n])
            self.assertEqual(p.solo_hist[1][n], 1)

    def test_solo_bounds_and_short_tail(self):
        p = engine()
        p.greedy = Mock(return_value=8)
        for anchor, remaining in ((-1, 7), (7, 6), (1, 0), (1, 110)):
            with self.assertRaises(ValueError):
                p.decode_one(1, anchor, remaining, {7})
        self.assertEqual(p.decode_one(1, 3, 2, {7}), [8])
        p.draft.propose.assert_not_called()
        p.greedy.assert_called_once_with(1, [3], 'decode')

    def test_solo_failure_poison(self):
        p = engine()
        p.draft.propose.return_value = (2, 3)
        p._solo[0].step.side_effect = TimeoutError('fault')
        with self.assertRaises(TimeoutError):
            p.decode_one(0, 1, 8, ())
        p.draft.commit.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'Discard'):
            p.decode_one(1, 1, 8, ())

    def test_acceptance_and_eos(self):
        for row in range(3):
            guesses = [2, 3, 4]
            guesses[row] = 42
            self.assertEqual(verified_three([1, 2, 3], guesses, ()), guesses[:row+1])
            self.assertEqual(verified_three([1, 2, 3], [2, 3, 4], {row+2}), [2, 3, 4][:row+1])
        with self.assertRaises(ValueError):
            verified_three([1], [2, 3, 4], ())

    def test_rebuild_only_the_committed_inputs_for_each_slot(self):
        p = engine()
        p.verifier.step.return_value = [12, 99, 98, 5, 6, 9]
        self.assertEqual(p.decode_pair([1, 4], [3, 7], {9}), [[12], [5, 6, 9]])
        p.verifier.step.assert_called_once_with([1, 2, 3, 4, 5, 6], (13, 19))
        p.verifier.commit.assert_called_once_with((1, 3))
        self.assertEqual([c.args for c in p.draft.commit.call_args_list],
                         [(0, [1], ['a']), (1, [4, 5, 6], ['d', 'e', 'f'])])
        p.draft.try_repair.assert_not_called()
        self.assertEqual([t.position for t in p.targets], [14, 22])
        self.assertEqual(p.hist, [[0, 1, 0, 0], [0, 0, 0, 1]])

    def test_repair_after_verification_and_prefix_only_fallback(self):
        for repaired in (True, False):
            p = engine()
            p.draft.repair_enabled = True
            p.draft.try_repair.return_value = repaired
            p.verifier.step.return_value = [2, 7, 9, 5, 6, 8]
            self.assertEqual(p.decode_pair([1, 4], [3, 3], {5}), [[2, 7], [5]])
            p.verifier.commit.assert_called_once_with((2, 1))
            p.draft.try_repair.assert_called_once_with(
                (0, 1), [[1, 2, 3], [4, 5, 6]], (2, 1), list('abcdef'))
            self.assertEqual([t.position for t in p.targets], [15, 20])
            self.assertEqual([c.args for c in p.draft.commit.call_args_list], [] if repaired else
                             [(0, [1, 2], ['a', 'b']), (1, [4], ['d'])])

            p = engine()
            p.draft.repair_enabled = True
            p.draft.try_repair.return_value = repaired
            p.draft.propose.return_value = (2, 3)
            p._solo[1].step.return_value = [2, 3, 4]
            p._solo[1].hidden.return_value = list('xyz')
            self.assertEqual(p.decode_one(1, 1, 3, {3}), [2, 3])
            p._solo[1].commit.assert_called_once_with(2)
            p.draft.try_repair.assert_called_once_with((1,), [[1, 2, 3]], (2,), list('xyz'))
            self.assertEqual([t.position for t in p.targets], [13, 21])
            self.assertEqual([c.args for c in p.draft.commit.call_args_list], [] if repaired else
                             [(1, [1, 2], ['x', 'y'])])

    def test_no_repair_before_commit_or_retry_after_launch_failure(self):
        for fail_commit in (True, False):
            p = engine()
            p.draft.repair_enabled = True
            p.verifier.step.return_value = [2, 3, 4, 5, 6, 7]
            op = p.verifier.commit if fail_commit else p.draft.try_repair
            op.side_effect = RuntimeError('failed')
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                p.decode_pair([1, 4], [3, 3], ())
            self.assertEqual(p.draft.try_repair.call_count, int(not fail_commit))
            p.draft.commit.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'Discard'):
                p.decode_pair([1, 4], [3, 3], ())

    def test_empty_or_exhausted_budget_never_enters_graph(self):
        p = engine()
        for limits in ([0, 5], [4, 110], [1]):
            with self.assertRaises(ValueError):
                p.decode_pair([1, 4], limits, {9})
        p.greedy = Mock(side_effect=[8, 7])
        self.assertEqual(p.decode_pair([1, 4], [1, 3], {9}), [[8], [7]])
        p.draft.propose_pair.assert_not_called()
        p.verifier.step.assert_not_called()

    def test_poison_after_draft_commit_failure(self):
        p = engine()
        p.verifier.step.return_value = [2, 3, 4, 5, 6, 7]
        p.draft.commit.side_effect = [None, RuntimeError('commit failed')]
        with self.assertRaisesRegex(RuntimeError, 'commit failed'):
            p.decode_pair([1, 4], [5, 5], ())
        with self.assertRaisesRegex(RuntimeError, 'Discard'):
            p.greedy(1, [5], 'decode')


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.target = Mock(slots=(0, 1), mtp_width=2, chunk=2, context=256, active_vocab=128,
                           optimized=False)
        self.tok = Mock()
        self.tok.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=list(map(ord, text)))
        self.tok.get_added_tokens_decoder.return_value = {}
        self.tok.decode.side_effect = lambda ids: ''.join(map(chr, ids))

    def run_requests(self, *requests):
        pending = Queue()
        for req in (*requests, None):
            pending.put(req)
        schedule(self.target, self.tok, {99}, pending)

    def test_paired_prefill_independent_eos_and_surviving_tail(self):
        a, b = Request('abcd', 8, stream=True), Request('efg', 5)
        self.target.prefill_pair.side_effect = [(77, 78), (11, 21)]
        self.target.decode_pair.return_value = [[12, 99], [22, 23, 24]]
        self.target.greedy.return_value = 25
        self.run_requests(a, b)
        self.assertEqual([c.args[0] for c in self.target.prefill_pair.call_args_list],
                         [[[97, 98], [101, 102]], [[99, 100], [103]]])
        self.target.decode_pair.assert_called_once_with([11, 21], [7, 4], {99})
        self.target.greedy.assert_called_once_with(1, [24], 'decode')
        self.assertEqual(list(a.events.queue)[:-1], [11, 12, 99])
        self.assertEqual(a.events.queue[-1]['finish_reason'], 'stop')
        self.assertEqual(a.events.queue[-1]['completion_tokens'], 3)
        self.assertEqual(b.events.get_nowait()['token_ids'], [21, 22, 23, 24, 25])
        self.assertEqual([c.args[0] for c in self.target.reset.call_args_list], [0, 1])

    def test_cancel_while_verifying_does_not_cancel_peer(self):
        a, b = Request('a', 5), Request('b', 4)
        self.target.prefill_pair.return_value = (10, 20)
        def advance(*args):
            a.cancelled.set()
            return [[11, 12], [21, 22, 23]]
        self.target.decode_pair.side_effect = advance
        self.run_requests(a, b)
        self.assertTrue(a.events.empty())
        self.assertEqual(b.events.get_nowait()['token_ids'], [20, 21, 22, 23])
        self.assertEqual(self.target.reset.call_count, 2)

    def test_lone_short_request_never_needs_a_second_client(self):
        a = Request('a', 3)
        self.target.greedy.side_effect = [1, 2, 3]
        self.run_requests(a)
        self.assertEqual(a.events.get_nowait()['token_ids'], [1, 2, 3])
        self.target.decode_pair.assert_not_called()

    def test_lone_request_uses_native_mtp_without_a_peer(self):
        a = Request('a', 6, stream=True)
        self.target.single_mtp = True
        self.target.greedy.return_value = 11
        self.target.decode_one.side_effect = [[12, 13, 14], [99]]
        self.run_requests(a)
        self.assertEqual([c.args for c in self.target.decode_one.call_args_list],
                         [(0, 11, 5, {99}), (0, 14, 2, {99})])
        self.assertEqual(list(a.events.queue)[:-1], [11, 12, 13, 14, 99])
        self.target.decode_pair.assert_not_called()
        self.target.prefill_pair.assert_not_called()

    def test_peer_finishes_then_slot_one_verifies_its_own_continuation(self):
        a, b = Request('a', 6), Request('b', 7)
        self.target.single_mtp = True
        self.target.prefill_pair.return_value = (11, 21)
        self.target.decode_pair.return_value = [[12, 99], [22, 23]]
        self.target.decode_one.side_effect = [[24, 25, 26], [27]]
        self.run_requests(a, b)
        self.assertEqual(a.events.get_nowait()['token_ids'], [11, 12, 99])
        self.assertEqual(b.events.get_nowait()['token_ids'], list(range(21, 28)))
        self.assertEqual([c.args for c in self.target.decode_one.call_args_list],
                         [(1, 23, 4, {99}), (1, 26, 1, {99})])
        self.assertEqual([c.args for c in self.target.reset.call_args_list], [(0,), (1,)])
        self.target.greedy.assert_not_called()

    def test_solo_malformed_batch_fails_before_first_unverified_publication(self):
        a = Request('a', 5)
        self.target.single_mtp = True
        self.target.greedy.return_value = 11
        self.target.decode_one.return_value = [12, 99, 13]
        with self.assertRaisesRegex(RuntimeError, 'committed prediction'):
            self.run_requests(a)
        self.assertEqual(a.generated, [11])
        self.assertIsInstance(a.events.get_nowait(), RuntimeError)

    def test_malformed_committed_batch_is_fatal(self):
        a, b = Request('a', 4), Request('b', 4)
        self.target.prefill_pair.return_value = (1, 2)
        self.target.decode_pair.return_value = [[3, 99, 4], [4]]
        with self.assertRaisesRegex(RuntimeError, 'committed prediction'):
            self.run_requests(a, b)
        self.assertIsInstance(a.events.get_nowait(), RuntimeError)
        self.assertIsInstance(b.events.get_nowait(), RuntimeError)


if __name__ == '__main__':
    unittest.main()
