"""Unit tests for the Gemma adapter and the shared scheduler, without CUDA."""

import json
import os
import sys
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1] / "overlay/mlc-qwen4-exp/scripts"
sys.path.insert(0, str(SCRIPTS))
from gemma4_chat import (  # noqa: E402
    CHANNEL,
    CLOSE,
    Decoder,
    GemmaBudget,
    GemmaPrompt,
    GemmaTokenizer,
)
from gemma4_native_serve import accept_alias  # noqa: E402
from gemma4_tools import GemmaCalls, parse  # noqa: E402
from mneme_api import Request, schedule  # noqa: E402
from mneme_gemma4 import GemmaTarget, Slot  # noqa: E402


class TestGemmaInterface(unittest.TestCase):
    def test_alias_validation(self):
        import argparse

        self.assertEqual(accept_alias("earlier-model-v1"), "earlier-model-v1")
        for value in ["", "a" * 161, "a\nsecret", "a b"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                accept_alias(value)

    def test_config_guard(self):
        for cap, n, rope in (
            (1024, 1, "native"),
            (8193, 2, "native"),
            (524288, 1, "native"),
            (1048576, 2, "yarn"),
            (8192, 9, "native"),
            (32768, 2, "unknown"),
        ):
            with self.assertRaises(ValueError):
                GemmaTarget("no.so", "no.model", "no.index", cap, n, rope)
        with self.assertRaises(ValueError):
            GemmaTarget("no.so", "no.model", "no.index", 131072, 3, draft=("draft", "index"))

    def test_device_slots(self):
        target = GemmaTarget.__new__(GemmaTarget)
        target.context = 4096
        a, b = Slot(0), Slot(1, 4095)
        target.slots = [a, b]
        target._slots([b, a], 1)
        for group, n in [([a, a], 1), ([b], 2), ([Slot(0)], 1), ([Slot(2)], 1), ([Slot(-1)], 1)]:
            with self.assertRaises(ValueError):
                target._slots(group, n)

    def test_decoder_byte_fallback(self):
        tok = SimpleNamespace(vocab={590: "▁hello"})
        d = Decoder(tok)
        self.assertEqual(d.push(2), "")
        self.assertEqual(d.push(590), " hello")
        self.assertEqual("".join(d.push(238 + i) for i in "你🙂".encode()), "你🙂")
        self.assertEqual(d.push(238 + 252) + d.finish(), "\ufffd")

    def test_channel_is_request_local(self):
        tok = SimpleNamespace(vocab={107: "\n", 1101: "thought", 1102: "first", 1103: "second"})
        budget = GemmaBudget(tok, 3, 262144, {1, 106})
        got = [budget.accept(x, 20) for x in (CHANNEL, 1101, 107, 1102, 1103, 1103)]
        self.assertEqual([t for t, _ in got], [CHANNEL, 1101, 107, 1102, CLOSE, 1103])
        self.assertEqual("".join(s or "" for _, s in got), "first")
        self.assertEqual(budget.used, 3)
        self.assertEqual(got[-1], (1103, None))
        other = GemmaBudget(tok, 0, 262144, {1})
        self.assertEqual(other.accept(1103, 2), (1103, None))

    def test_effort_defaults(self):
        d = {}
        GemmaPrompt.configure(d)
        self.assertEqual(d, {"reasoning_effort": "off"})
        d = {"chat_template_kwargs": {"preserve_thinking": True}}
        GemmaPrompt.configure(d)
        self.assertEqual(d["reasoning_effort"], "off")
        for x in (
            {"reasoning_effort": "high"},
            {"reasoning_budget_tokens": 128},
            {"enable_thinking": True},
            {"chat_template_kwargs": {"enable_thinking": True}},
        ):
            original = x.copy()
            GemmaPrompt.configure(x)
            self.assertEqual(x, original)

    def test_function_parser(self):
        data = 'call:edit{path:<|"|>a,b:c<|"|>,edits:[{line:5,after:<|"|>text<|"|>}],overwrite:false}'
        call = parse(data, {"edit": {"required": ["path", "edits"]}})
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"path": "a,b:c", "edits": [{"line": 5, "after": "text"}], "overwrite": False},
        )
        for bad in (
            "call:other{x:1}",
            "call:edit{}",
            "call:edit{path:1,path:2}",
            "call:edit{path:NaN}",
            "call:edit{path:[1,2}",
            "call:edit{path:3} garbage",
        ):
            with self.assertRaises(ValueError):
                parse(bad, {"edit": {"required": ["path"]}})

    def test_tool_control_ids(self):
        defs = [dict(function=dict(name="read"))]

        def make():
            x = GemmaCalls(None, defs, False)
            for k, s in [
                (48, ""),
                (600, "call:read{path:"),
                (52, ""),
                (601, "test.txt"),
                (52, ""),
                (602, "}"),
                (49, ""),
            ]:
                self.assertEqual(x.push(k, s), "")
            return x

        text, calls = make().finish("", "stop")
        self.assertEqual(text, "")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "test.txt"})
        self.assertEqual(make().finish("", "length")[1], [])
        x = GemmaCalls(None, defs, False)
        literal = "<|tool_call>call:read{}<tool_call|>"
        self.assertEqual(x.push(573, literal), literal)
        self.assertEqual(x.finish("", "stop")[1], [])

    def test_bad_history(self):
        img = dict(type="image_url", image_url=dict(url="data:image/png;base64,AA=="))
        for data in [
            [dict(role="tool", content="orphan")],
            [dict(role="user", content=[img, img])],
            [dict(role="system", content=[img])],
            [dict(role="assistant", tool_calls=[{}])],
        ]:
            with self.assertRaises(ValueError):
                GemmaPrompt(data, allow_image=True)
        with self.assertRaises(ValueError):
            GemmaPrompt([dict(role="user", content=[img])])
        call = dict(id="call-1", type="function", function=dict(name="read", arguments="{}"))
        with self.assertRaises(ValueError):
            GemmaPrompt(
                [
                    dict(role="assistant", tool_calls=[call]),
                    dict(role="tool", tool_call_id="call-1", name="other", content="data"),
                ]
            )

    def test_correct_slot_depth_in_two_document_retrieval(self):
        from gemma4_retrieval import ROWS, prompt

        tok = SimpleNamespace(text=lambda text: list(text.encode("utf-8")))
        for i, records in enumerate(ROWS):
            ids, locations = prompt(tok, [7 + i] * 9000, 8192, records)
            self.assertEqual(len(ids), 8192)
            self.assertEqual(len(locations), 3)
            for j, (_, code, _) in enumerate(records):
                after = locations[j + 1] if j < 2 else len(ids)
                self.assertIn(code.encode(), bytes(ids[locations[j] : after]))
            for _, code, _ in ROWS[1 - i]:
                self.assertNotIn(code.encode(), bytes(ids))
        with self.assertRaises(ValueError):
            prompt(tok, [1, 2], 8192)

    @unittest.skipUnless(os.getenv("MNEME_GEMMA_META"), "local Gemma GGUF tokenizer")
    def test_tokenizer_image(self):
        tok = GemmaTokenizer(os.environ["MNEME_GEMMA_META"])
        items = [dict(type="image_url", image_url={"url": "test"}), dict(type="text", text="Hello")]
        p = GemmaPrompt([dict(role="user", content=items)], allow_image=True)
        ids, first = p.encode(tok)
        self.assertEqual(ids[first - 1 : first + 257], [255999] + [258880] * 256 + [258882])
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids[-1], 101)
        self.assertEqual(tok.decode(tok.text("A 中文  9\n\n🙂")), "A 中文  9\n\n🙂")
        with self.assertRaises(ValueError):
            GemmaPrompt([dict(role="user", content="<|turn>")]).encode(tok)


class SchedulerTest(unittest.TestCase):
    class Target:
        optimized = True
        chunk = 16
        active_vocab = 262144
        context = 1024

        def __init__(self, n):
            self.slots = [Slot(i) for i in range(n)]
            self.seen = []

        def reset(self, s):
            s.length = 0

        def greedy(self, s, ids, mode):
            s.length += len(ids)
            return 100 + s.index if mode == "prefill" else ids[0] + 1

        def greedy_batch(self, slots, ids):
            self.seen.append([s.index for s in slots])
            return [self.greedy(s, [v], "decode") for s, v in zip(slots, ids)]

        def speculate(self, slots, ids, count):
            self.seen.append([s.index for s in slots])
            out = []
            for i, (s, v) in enumerate(zip(slots, ids)):
                row = [v + 1] if i else [v + 1, v + 2]
                out.append(row)
                s.length += len(row)
            return out

    def run_batch(self, t, limits, eos=()):
        reqs = [Request("x", n) for n in limits]
        pending = Queue()
        for r in reqs:
            pending.put(r)
        pending.put(None)
        tok = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[1]), decode=lambda x: "ok")
        schedule(t, tok, eos, pending)
        self.assertTrue(all(s.length == 0 for s in t.slots))
        return [r.events.get_nowait()["token_ids"] for r in reqs]

    def test_live_subset_and_refill(self):
        t = self.Target(4)
        out = self.run_batch(t, [4, 2, 1, 4, 2])
        self.assertIn([0, 1, 3], t.seen)
        self.assertIn([0, 2, 3], t.seen)
        self.assertEqual(out[4], [102, 103])

    def test_mtp_final_step_and_stop(self):
        t = self.Target(2)
        t.proposal_count = 1
        self.assertEqual(self.run_batch(t, [5, 4]), [list(range(100, 105)), list(range(101, 105))])
        self.assertEqual(self.run_batch(t, [8, 8], {102}), [[100, 101, 102], [101, 102]])
        self.assertTrue(t.seen)

    def test_mtp_depth_fallback(self):
        t = self.Target(1)
        t.proposal_count = 1
        t.draft_limit = 3
        got = self.run_batch(t, [9])
        self.assertEqual(got, [list(range(100, 109))])
        self.assertEqual(t.seen, [[0]])  # Only the first two predictions fit the draft scratch.

    def test_spontaneous_channel_cannot_commit_past_a_forced_close(self):
        class Target(self.Target):
            proposal_count = 1

            def greedy(self, s, ids, mode):
                s.length += len(ids)
                return CHANNEL if mode == "prefill" else 601

            def speculate(self, slots, ids, count):
                self.seen.append(ids)
                slots[0].length += 1
                return [[106]]

        class Prompt:
            budget_class = GemmaBudget

            def encode(self, tok):
                return [2, 107], None

        t = Target(1)
        req = Request(Prompt(), 16, chat=True)
        q = Queue()
        q.put(req)
        q.put(None)
        tok = SimpleNamespace(vocab={601: "thought"}, decode=lambda ids: "")
        schedule(t, tok, {106}, q, prompt_type=Prompt)
        self.assertEqual(req.generated, [CHANNEL, CLOSE, 106])
        self.assertEqual(t.seen, [[CLOSE]])

    def test_prefill_keeps_bidirectional_image_together(self):
        class Target(self.Target):
            chunk = 512
            image_block = 256

            def bind_image(self, slot, start, features):
                self.first = start

            def greedy(self, s, ids, mode):
                self.seen.append((s.length, len(ids)))
                s.length += len(ids)
                return 106

        class Prompt:
            budget_class = GemmaBudget

            def encode(self, tok):
                return [2] * 900, 384

        t = Target(1)
        req = Request(Prompt(), 8, chat=True, rgb=b"placeholder")
        q = Queue()
        q.put(req)
        q.put(None)
        tok = SimpleNamespace(decode=lambda ids: "")
        schedule(t, tok, {106}, q, vision=SimpleNamespace(encode=lambda rgb: rgb), prompt_type=Prompt)
        self.assertEqual(t.first, 384)
        self.assertEqual(t.seen, [(0, 384), (384, 512), (896, 4)])
        self.assertIsNone(req.rgb)


if __name__ == "__main__":
    unittest.main()
