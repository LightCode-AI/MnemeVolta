#!/usr/bin/env python3
"""Exercise the context cache and real scheduler without weights, GPUs or sockets."""

from pathlib import Path
from queue import Queue
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlay/mlc-qwen4-exp/scripts"))
from mneme_api import Request, schedule
from mneme_cache import ContextCache, cache_budget


MIB = 1 << 20
EOS = 0


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != EOS)

    def get_added_tokens_decoder(self):
        return {}


def predict(history):
    # ABCD -> E, ABCDE -> F. An exact hit must supply the first token itself.
    return EOS if history.endswith("!") else ord(history[0]) + len(history)


class Target:
    """Each rank has independent live and saved state; sizes are simulated."""

    chunk, context, active_vocab = 4, 64, 65536

    def __init__(self):
        self.slots = [SimpleNamespace(index=i, length=0, ranks=["", ""]) for i in range(2)]
        self.saved = [{}, {}]
        self.cost = [MIB, MIB]
        self.fail_save = self.fail_restore = None
        self.calls, self.resets = [], []

    def greedy(self, slot, ids, mode):
        history, other = slot.ranks
        if history != other or len(history) != slot.length:
            raise AssertionError("inconsistent rank state or slot length")
        text = "".join(map(chr, ids))
        if mode == "decode" and list(ids) != [predict(history)]:
            raise AssertionError("decode did not start from the restored anchor")
        self.calls.append((slot.index, mode, text))
        slot.ranks[:] = [history + text] * 2
        slot.length += len(ids)
        return predict(slot.ranks[0])

    def sizes(self, slot, n):
        return list(self.cost)

    def save(self, slot, handle, n):
        sizes = self.sizes(slot, n)
        for rank, snapshots in enumerate(self.saved):
            if rank == self.fail_save:
                sizes[rank] = -1
            else:
                if len(slot.ranks[rank]) != n or slot.length != n:
                    raise AssertionError("snapshot is not the current prompt state")
                snapshots[handle] = slot.ranks[rank]
        return sizes

    def restore(self, slot, handle, n):
        lengths = [-1, -1]
        for rank, snapshots in enumerate(self.saved):
            if rank != self.fail_restore:
                slot.ranks[rank] = snapshots[handle]
                lengths[rank] = len(slot.ranks[rank])
        # ContextCache, not the rank backend, owns the Python slot's length.
        return lengths

    def drop(self, handle):
        for snapshots in self.saved:
            snapshots.pop(handle, None)

    def reset(self, slot):
        self.resets.append(slot.index)
        slot.length = 0
        slot.ranks[:] = ["", ""]


class PairedSchedulerTests(unittest.TestCase):
    def exercise(self, prompts, limits, *, cancel=False, optimized=True):
        target = Target()
        target.optimized = optimized
        requests = [Request(p, n) for p, n in zip(prompts, limits)]
        pending = Queue()
        for req in requests:
            pending.put(req)
        pending.put(None)
        pairs = []

        def pair(ids):
            pairs.append(tuple(slot.length for slot in target.slots))
            values = [target.greedy(slot, [v], 'decode') for slot, v in zip(target.slots, ids)]
            if cancel:
                requests[0].cancelled.set()
            return values

        target.greedy_pair = pair
        schedule(target, Tokenizer(), {EOS}, pending)
        self.assertEqual([s.length for s in target.slots], [0, 0])
        for i, req in enumerate(requests):
            if not (i == 0 and cancel):
                result = req.events.get_nowait()
                self.assertEqual(result['slot'], i)
                self.assertEqual(result['token_ids'], req.generated)
                self.assertEqual(len(req.generated), 1 if prompts[i].endswith('!') else limits[i])
        return pairs

    def test_asymmetric_prefill_then_pair_then_single(self):
        self.assertEqual(self.exercise(['A', 'BCDEF'], [5, 3]), [(2, 5), (3, 6)])

    def test_first_token_eos_is_never_fed_back(self):
        self.assertEqual(self.exercise(['A!', 'BC'], [3, 4]), [])

    def test_cancel_during_pair_keeps_survivor(self):
        self.assertEqual(self.exercise(['A', 'BC'], [7, 6], cancel=True), [(1, 2)])

    def test_baseline_keeps_round_robin(self):
        self.assertEqual(self.exercise(['A', 'BC'], [4, 4], optimized=False), [])



class CacheTests(unittest.TestCase):
    def setUp(self):
        self.target = Target()
        self.cache = ContextCache(self.target, 5 * MIB)

    def store(self, text):
        slot = self.target.slots[0]
        slot.ranks[:] = [text] * 2
        slot.length = len(text)
        ok = self.cache.save(slot, list(map(ord, text)), len(text), predict(text))
        self.target.reset(slot)
        return ok

    def check_lookup(self, text, prefix=""):
        slot = self.target.slots[1]
        result = self.cache.restore(slot, list(map(ord, text)))
        self.assertEqual(result, (len(prefix), predict(prefix) if prefix == text else None))
        self.assertEqual(slot.length, len(prefix))
        self.assertEqual(slot.ranks, [prefix, prefix])
        self.target.reset(slot)

    def check_stats(self, **expected):
        stats = self.cache.stats()
        self.assertEqual({k: stats[k] for k in expected}, expected)
        self.assertLessEqual(stats["used_bytes"], stats["budget_bytes"])
        for snapshots in self.target.saved:
            self.assertEqual(len(snapshots), stats["entries"])

    def test_global_lru_and_clear(self):
        self.assertTrue(self.store("A"))
        self.assertTrue(self.store("B"))
        self.check_lookup("A", "A")  # Cross-slot hit must promote A ahead of B.
        self.assertTrue(self.store("C"))
        self.check_lookup("B")
        self.check_lookup("A", "A")
        self.check_lookup("C", "C")
        self.check_stats(policy="lru", budget_bytes=5 * MIB, entries=2, hits=3,
                         misses=1, evictions=1, skipped=0, reused_tokens=3)
        self.assertGreater(self.cache.stats()["used_bytes"], 4 * MIB)  # Also charge keys.
        self.cache.clear()
        self.check_stats(entries=0, used_bytes=0)
        self.check_lookup("C")

    def test_eviction_counts_bytes_on_both_ranks_not_entries(self):
        self.target.cost = [MIB // 2, MIB // 2]
        for key in "ABC":
            self.assertTrue(self.store(key))
        self.check_stats(entries=3, evictions=0)
        # Two 1 MiB entries plus D would leave no room for index storage.
        self.target.cost = [MIB, 2 * MIB]
        self.assertTrue(self.store("D"))
        self.check_stats(entries=2, evictions=2)
        self.check_lookup("A")
        self.check_lookup("B")
        self.check_lookup("C", "C")
        self.check_lookup("D", "D")

    def test_oversized_snapshot_preserves_existing_entries(self):
        self.assertTrue(self.store("A"))
        self.assertTrue(self.store("B"))
        before = self.cache.stats()["used_bytes"]
        self.target.cost = [3 * MIB, 3 * MIB]
        self.assertFalse(self.store("C"))
        self.check_stats(entries=2, used_bytes=before, skipped=1, evictions=0)
        self.check_lookup("A", "A")
        self.check_lookup("B", "B")
        self.check_lookup("C")

    def test_only_aligned_chunks_can_extend_a_prompt(self):
        self.assertTrue(self.store("AB"))
        self.check_lookup("AB", "AB")
        self.check_lookup("ABC")
        self.assertTrue(self.store("ABCD"))
        self.assertTrue(self.store("ABCDEF"))
        self.check_lookup("ABCDEF", "ABCDEF")
        self.check_lookup("ABCDEFG", "ABCD")
        self.check_lookup("ABCXEF")
        self.check_stats(hits=3, misses=2, reused_tokens=12)

    def test_longest_aligned_prefix_wins_even_if_less_recent(self):
        self.assertTrue(self.store("ABCDEFGH"))
        self.assertTrue(self.store("ABCD"))
        self.check_lookup("ABCDEFGHI", "ABCDEFGH")
        self.check_stats(hits=1, misses=0, reused_tokens=8)

    def test_partial_save_releases_the_successful_rank(self):
        self.target.fail_save = 1
        self.assertFalse(self.store("ABCD"))
        self.check_stats(entries=0, used_bytes=0, skipped=1)
        self.check_lookup("ABCD")

    def test_partial_restore_resets_both_ranks_before_fallback(self):
        self.assertTrue(self.store("ABCD"))
        self.target.fail_restore = 0
        slot = self.target.slots[1]
        self.assertEqual(self.cache.restore(slot, list(map(ord, "ABCD"))), (0, None))
        self.assertEqual(self.target.resets, [0, 1])
        self.assertEqual((slot.length, slot.ranks), (0, ["", ""]))
        self.check_stats(hits=0, misses=1, reused_tokens=0, entries=0, used_bytes=0)

    def test_budget_is_mib_and_zero_disables_storage(self):
        self.assertEqual(cache_budget(), 16 << 30)
        self.assertEqual(cache_budget("5"), 5 * MIB)
        for value in ("", "-1", " 1", "1.5", "1048577"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cache_budget(value)
        self.cache = ContextCache(self.target, cache_budget("0"))
        self.assertFalse(self.store("A"))
        self.check_lookup("A")
        self.check_stats(budget_bytes=0, used_bytes=0, entries=0, hits=0, misses=0)

    def dispatch(self, *requests, enabled=True):
        pending = Queue()
        for request in requests:
            pending.put(request)
        pending.put(None)  # Deterministic shutdown; no worker thread or timing assumptions.
        schedule(self.target, Tokenizer(), {EOS}, pending, runtime_greedy=True,
                 cache=self.cache if enabled else None)
        return [request.events.get_nowait() for request in requests]

    def test_exact_hit_reuses_context_not_a_previous_answer(self):
        short, long = self.dispatch(Request("ABCD", 1), Request("ABCD", 3))
        self.assertEqual((short["slot"], short["text"]), (0, "E"))
        self.assertEqual((long["slot"], long["text"]), (1, "EFG"))
        self.assertEqual((long["prompt_tokens"], long["completion_tokens"]), (4, 3))
        self.assertEqual(self.target.calls, [(0, "prefill", "ABCD"), (1, "decode", "E"),
                                             (1, "decode", "F")])
        self.check_stats(hits=1, misses=1, reused_tokens=4)

    def test_long_prompt_exact_hit_and_chunk_aligned_extension(self):
        self.target.slots = self.target.slots[:1]  # Complete each request before the next.
        prompt = "ABCDEFGHIJ"
        replies = self.dispatch(Request(prompt, 1), Request(prompt, 1), Request(prompt + "X", 2))
        self.assertEqual([r["text"] for r in replies], ["K", "K", "LM"])
        self.assertEqual(self.target.calls, [(0, "prefill", "ABCD"), (0, "prefill", "EFGH"),
                                             (0, "prefill", "IJ"), (0, "prefill", "IJX"),
                                             (0, "decode", "L")])
        self.check_stats(hits=2, misses=1, reused_tokens=18)

    def test_partial_restore_falls_back_to_full_prefill(self):
        self.assertTrue(self.store("ABCD"))
        self.target.fail_restore = 1
        reply, = self.dispatch(Request("ABCD", 2))
        self.assertEqual(reply["text"], "EF")
        self.assertEqual(self.target.calls, [(0, "prefill", "ABCD"), (0, "decode", "E")])
        self.check_stats(hits=0, misses=1, reused_tokens=0)

    def test_cached_eos_is_published_once_on_stream(self):
        self.assertTrue(self.store("!"))
        req = Request("!", 3, stream=True)
        self.assertEqual(self.dispatch(req), [EOS])
        result = req.events.get_nowait()
        self.assertEqual((result["finish_reason"], result["completion_tokens"]), ("stop", 1))
        self.assertTrue(req.events.empty())
        self.assertEqual(self.target.calls, [])

    def test_context_limit_still_applies_on_exact_hit(self):
        self.assertTrue(self.store("ABCD"))
        self.target.context = 4
        error, = self.dispatch(Request("ABCD", 2))
        self.assertIsInstance(error, ValueError)
        self.assertEqual(self.target.calls, [])

    def test_disabled_cache_prefills_every_request(self):
        replies = self.dispatch(Request("ABCD", 1), Request("ABCD", 2), enabled=False)
        self.assertEqual([r["text"] for r in replies], ["E", "EF"])
        self.assertEqual(self.target.calls, [(0, "prefill", "ABCD"), (1, "prefill", "ABCD"),
                                             (1, "decode", "E")])


if __name__ == "__main__":
    unittest.main()
