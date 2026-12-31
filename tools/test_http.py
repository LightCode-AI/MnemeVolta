#!/usr/bin/env python3
"""Exercise the real scheduler and loopback HTTP API without weights or GPUs."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlay/mlc-qwen4-exp/scripts"))
import mneme_api


MODEL = "Qwen4-35B-A3B"
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
MESSAGES = [{"role": "user", "content": "问候"}]
EOS = 0
TIMEOUT = 5  # Deadlock guard, not a performance assertion.
RED = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAA"
       "DElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


def image_body(url=RED):
    content = [{"type": "text", "text": "前"}, {"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": "后"}]
    return {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 8}


class Tokenizer:
    """One Unicode character per token, plus a non-printing EOS."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != EOS)

    def id_to_token(self, token_id):
        return chr(token_id) if token_id != EOS else None

    def get_added_tokens_decoder(self):
        return {i: SimpleNamespace(special=True, content=tag)
                for i, tag in ((3, '<think>'), (4, '</think>'))}


class ToolTokenizer(Tokenizer):
    def get_added_tokens_decoder(self):
        controls = super().get_added_tokens_decoder()
        controls.update({i: SimpleNamespace(special=True, content=tag)
                         for i, tag in ((1, '<tool_call>'), (2, '</tool_call>'))})
        return controls


class Target:
    context, chunk, active_vocab = 512, 16, 65536

    def __init__(self):
        self.slots = [SimpleNamespace(index=i, prompt="", steps=0) for i in range(2)]
        self.calls = []
        self.resets = Queue()
        self.pause = self.fail = None
        self.paused, self.resume = Event(), Event()

    def greedy(self, slot, ids, mode):
        self.calls.append((slot.index, mode))
        if mode == self.pause:
            self.paused.set()
            if not self.resume.wait(2 * TIMEOUT):
                raise AssertionError("test did not release the inference step")
        if mode == self.fail:
            raise RuntimeError("private backend detail")
        if mode == "prefill":
            slot.prompt += "".join(map(chr, ids))
        else:
            if mode != "decode" or list(ids) != [slot.anchor]:
                raise AssertionError("wrong decode mode or cross-slot token")
            slot.steps += 1
        output = getattr(self, 'reply', {"A": "abc", "B": "XYZ"}.get(slot.prompt, "你好"))
        slot.anchor = ord(output[slot.steps]) if slot.steps < len(output) else EOS
        return slot.anchor

    def reset(self, slot):
        self.resets.put((slot.index, slot.prompt, slot.steps))
        slot.prompt, slot.steps = "", 0


class Pending(Queue):
    """Observe admissions without racing the worker for the request."""

    def __init__(self):
        super().__init__(2)
        self.admitted = Queue()

    def put(self, item, *args, **kwargs):
        super().put(item, *args, **kwargs)
        if item is not None:
            self.admitted.put(item)


class ImageSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.target = Target()
        self.target.active_vocab, self.target.chunk = 248077, 512
        self.target.bind_image = Mock()
        self.vision = Mock()
        self.image = mneme_api.parse_request(CHAT, image_body(), MODEL)

    def dispatch(self, *requests, **options):
        pending = Queue()
        for req in requests:
            pending.put(req)
        pending.put(None)
        mneme_api.schedule(self.target, Tokenizer(), {EOS}, pending, **options)

    def test_direct_image_requires_greedy_and_vision(self):
        with patch.object(mneme_api, 'decode_image') as decode:
            for options in ({}, {'runtime_greedy': False, 'vision': self.vision}):
                self.dispatch(self.image, **options)
                self.assertIsInstance(self.image.events.get_nowait(), ValueError)
            decode.assert_not_called()
        self.assertFalse(self.target.calls)

    def test_cancel_during_encode_does_not_bind(self):
        self.vision.encode.side_effect = lambda rgb: self.image.cancelled.set()
        with patch.object(mneme_api, 'decode_image', return_value=b'rgb'):
            self.dispatch(self.image, vision=self.vision)
        self.vision.encode.assert_called_once_with(b'rgb')
        self.target.bind_image.assert_not_called()
        self.assertFalse(self.target.calls)
        self.assertEqual(self.target.resets.get_nowait(), (0, '', 0))

    def test_mixed_pair_cancel_resets_image_and_keeps_survivor(self):
        def pair(ids):
            self.image.cancelled.set()
            return [self.target.greedy(slot, [token], 'decode')
                    for slot, token in zip(self.target.slots, ids)]

        self.target.optimized = True
        self.target.greedy_pair = Mock(side_effect=pair)
        other = mneme_api.Request('A', 3)
        with patch.object(mneme_api, 'decode_image', return_value=b'rgb'):
            self.dispatch(self.image, other, vision=self.vision)
        self.target.greedy_pair.assert_called_once_with([ord('你'), ord('a')])
        self.assertEqual(other.events.get_nowait()['text'], 'abc')
        self.assertTrue(self.image.events.empty())
        self.assertEqual(self.target.resets.get_nowait()[0], 0)
        self.assertEqual(self.target.resets.get_nowait(), (1, 'A', 2))


class HttpTests(unittest.TestCase):
    def start(self, key=None, ready=True, *, vision=None, cache=None, tokenizer=Tokenizer):
        self.target, self.pending, self.ready = Target(), Pending(), Future()
        self.details = {"model": MODEL, "slots": 2, "tp": 2, "context_per_slot": self.target.context}
        if vision is not None:
            self.details.update(vision=True, runtime_greedy=True)
            self.target.active_vocab = 248077
            self.target.bind_image = Mock()
        if ready:
            self.ready.set_result(self.details)

        def run():
            try:
                mneme_api.schedule(self.target, tokenizer(), {EOS}, self.pending,
                                   runtime_greedy=True, cache=cache, vision=vision)
            except BaseException as exc:
                self.worker_error = exc

        self.worker_error = None
        self.worker = Thread(target=run, daemon=True)
        handler = mneme_api.make_handler(self.pending, self.ready, self.worker, api_key=key)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.listener = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.worker.start()
        self.listener.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.target.resume.set()
        self.server.shutdown()
        self.server.server_close()
        self.listener.join(TIMEOUT)
        if self.worker.is_alive():
            self.pending.put(None, timeout=TIMEOUT)
        self.worker.join(TIMEOUT)
        self.assertFalse(self.worker.is_alive() or self.listener.is_alive())
        if self.worker_error is not None:
            if not self.target.fail or str(self.worker_error) != "private backend detail":
                raise self.worker_error

    @contextmanager
    def request(self, path, payload=None, auth=None):
        conn = HTTPConnection(*self.server.server_address, timeout=TIMEOUT)
        headers = {"Content-Type": "application/json"}
        if auth is not None:
            headers["Authorization"] = auth
        body = payload
        if payload is not None and not isinstance(payload, bytes):
            body = json.dumps(payload).encode()
        try:
            conn.request("GET" if body is None else "POST", path, body, headers)
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def check_error(self, data):
        self.assertNotIn("private backend detail", json.dumps(data))
        self.assertTrue(data["error"]["message"])
        self.assertTrue(data["error"]["type"])

    def fetch(self, path, payload=None, status=200, auth=None):
        with self.request(path, payload, auth) as response:
            self.assertEqual(response.headers.get_content_type(), "application/json")
            data = json.load(response)
            self.assertEqual(response.status, status, data)
            if status == 401:
                self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
            if status >= 400:
                if path.startswith("/v1/"):
                    self.check_error(data)
                else:
                    self.assertIsInstance(data["error"], str)
            return data

    def events(self, response):
        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers.get_content_type(), "text/event-stream")
        while True:
            line = response.readline()
            self.assertTrue(line.startswith(b"data:"), line)
            self.assertIn(response.readline(), (b"\n", b"\r\n"))
            payload = line[5:].strip()
            if payload == b"[DONE]":
                self.assertEqual(response.read(), b"")
                return
            yield json.loads(payload)

    def check_usage(self, usage, prompt, completion):
        self.assertEqual(usage["prompt_tokens"], len(prompt))
        self.assertEqual(usage["completion_tokens"], completion)
        self.assertEqual(usage["total_tokens"], len(prompt) + completion)

    def test_readiness_and_models(self):
        self.start(ready=False)
        self.fetch("/health", status=503)
        self.fetch(TEXT, b"", 503)
        self.ready.set_result(self.details)
        self.assertEqual(self.fetch("/health"), self.details)
        models = self.fetch("/v1/models")
        self.assertEqual(models["object"], "list")
        self.assertEqual([(m["object"], m["id"]) for m in models["data"]], [("model", MODEL)])

    def test_native_and_string_completion(self):
        self.start()
        native = self.fetch("/completion", {"prompt": "A", "max_tokens": 2})
        self.assertIn(native["slot"], (0, 1))
        self.assertEqual(native["text"], "ab")
        self.assertEqual(native["token_ids"], [ord("a"), ord("b")])
        self.assertEqual(native["finish_reason"], "length")
        self.assertEqual((native["prompt_tokens"], native["completion_tokens"]), (1, 2))
        text = self.fetch(TEXT, {"model": MODEL, "prompt": "B", "max_tokens": 8, "temperature": 0})
        self.assertEqual((text["object"], text["model"]), ("text_completion", MODEL))
        choice, = text["choices"]
        self.assertEqual((choice["index"], choice["text"], choice["finish_reason"]), (0, "XYZ", "stop"))
        self.check_usage(text["usage"], "B", 4)  # EOS counts, but is not text.

    def test_model_alias_requires_opt_in_and_reports_canonical_id(self):
        self.start()
        req = {"model": "legacy-id", "prompt": "B", "max_tokens": 8}
        self.fetch(TEXT, req, status=404)
        self.details["model_aliases"] = ["legacy-id"]
        self.assertEqual(self.fetch(TEXT, req)["model"], MODEL)
        chat = {"model": "legacy-id", "messages": MESSAGES, "max_tokens": 8}
        self.assertEqual(self.fetch(CHAT, chat)["model"], MODEL)
        self.assertEqual(self.fetch("/v1/models")["data"][0]["id"], MODEL)
        self.fetch(CHAT, {**chat, "model": "another-id"}, status=404)

    def test_chat(self):
        self.start()
        result = self.fetch(CHAT, {"model": MODEL, "messages": MESSAGES, "n": 1,
                                   "max_completion_tokens": 8, "reasoning_effort": "off"})
        self.assertEqual((result["object"], result["model"]), ("chat.completion", MODEL))
        self.assertTrue(result["id"])
        self.assertIsInstance(result["created"], int)
        choice, = result["choices"]
        self.assertEqual((choice["index"], choice["finish_reason"]), (0, "stop"))
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], "你好")
        _, prompt, _ = self.target.resets.get(timeout=TIMEOUT)
        self.assertIn("问候", prompt)
        self.assertIn("<|im_start|>assistant", prompt)
        self.check_usage(result["usage"], prompt, 3)

    def test_images_disabled_text_still_available(self):
        self.start()
        with patch.object(mneme_api, "decode_image") as decode:
            self.fetch(CHAT, image_body(), 400)
            self.fetch(TEXT, {"model": MODEL, "prompt": image_body()["messages"]}, 400)
            decode.assert_not_called()
        self.assertFalse(self.target.calls)
        self.fetch(CHAT, {"model": MODEL, "messages": MESSAGES})

    def test_invalid_image_never_runs_inference(self):
        vision = Mock()
        self.start(vision=vision)
        for url in ("file:///not-an-image", "https://example.com/secret", "data:image/png;base64,aQ=="):
            error = self.fetch(CHAT, {**image_body(url), "stream": True}, 400)
            self.assertNotIn(url, json.dumps(error))
        vision.encode.assert_not_called()
        self.assertFalse(self.target.calls)
        self.fetch(CHAT, {"model": MODEL, "messages": MESSAGES})

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'optional Pillow not installed')
    def test_image_rgb_binding_usage_stream_and_cache_isolation(self):
        vision, cache = Mock(), Mock()
        cache.restore.return_value = (0, None)
        self.start(vision=vision, cache=cache)
        for stream in (False, True):
            body = image_body()
            if stream:
                body.update(stream=True, stream_options={"include_usage": True})
                with self.request(CHAT, body) as response:
                    chunks = list(self.events(response))
                usage = chunks[-1]["usage"]
                self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
            else:
                usage = self.fetch(CHAT, body)["usage"]
            slot, prompt, _ = self.target.resets.get(timeout=TIMEOUT)
            first = prompt.index("前") + 2
            self.assertEqual(list(map(ord, prompt[first - 1:first + 257])),
                             [248053] + [248056] * 256 + [248054])
            self.assertEqual(prompt[first + 257], "后")
            vision.encode.assert_called_with(b'\xff\x00\x00' * (512 * 512))
            self.target.bind_image.assert_called_with(self.target.slots[slot], first, vision.encode.return_value)
            self.check_usage(usage, prompt, 3)
        self.assertEqual(vision.encode.call_count, 2)
        cache.restore.assert_not_called()
        cache.save.assert_not_called()
        self.fetch(CHAT, {**image_body(), "max_tokens": 200}, 400)  # includes the 258 image IDs
        self.assertEqual(vision.encode.call_count, 2)
        self.fetch(CHAT, {"model": MODEL, "messages": MESSAGES})
        cache.restore.assert_called_once()
        self.assertTrue(cache.save.called)

    def test_image_decode_is_bounded_and_does_not_hold_text_slot(self):
        started, release = Queue(), Event()

        def decode(url):
            started.put(current_thread())
            if not release.wait(2 * TIMEOUT):
                raise AssertionError("test did not release decoder")
            return bytes(512 * 512 * 3)

        vision = Mock()
        vision.encode.side_effect = lambda rgb: current_thread()
        self.start(vision=vision)
        with patch.object(mneme_api, 'decode_image', decode), ThreadPoolExecutor(max_workers=2) as clients:
            try:
                jobs = [clients.submit(self.fetch, CHAT, image_body()) for _ in range(2)]
                for _ in jobs:
                    self.assertIsNot(started.get(timeout=TIMEOUT), self.worker)
                self.fetch(CHAT, image_body(), 429)
                self.fetch(CHAT, {"model": MODEL, "messages": MESSAGES})
            finally:
                release.set()
            for job in jobs:
                job.result(timeout=TIMEOUT)
        self.assertEqual(self.target.bind_image.call_count, 2)
        for call in self.target.bind_image.call_args_list:
            self.assertIs(call.args[2], self.worker)

    def test_image_failures_reset_and_keep_worker_alive(self):
        vision = Mock()
        self.start(vision=vision)
        with patch.object(mneme_api, 'decode_image', return_value=bytes(512 * 512 * 3)):
            vision.encode.side_effect = ValueError('private backend detail')
            self.fetch(CHAT, image_body(), 400)
            self.target.bind_image.assert_not_called()
            vision.encode.side_effect = None
            self.target.bind_image.side_effect = RuntimeError('private backend detail')
            self.fetch(CHAT, image_body(), 503)
            self.assertEqual(self.target.resets.qsize(), 2)
            self.assertFalse(self.target.calls)
            self.target.bind_image.side_effect = None
            self.fetch(CHAT, image_body())

    def test_chat_stream_flushes_before_next_token_and_reports_usage(self):
        self.start()
        self.target.pause = "decode"
        body = {"model": MODEL, "messages": MESSAGES, "max_tokens": 8, "stream": True, "reasoning_effort": "off",
                "stream_options": {"include_usage": True}}
        with self.request(CHAT, body) as response:
            events = self.events(response)
            role, first = next(events), next(events)
            self.assertEqual(role["choices"][0]["delta"]["role"], "assistant")
            self.assertEqual(first["choices"][0]["delta"]["content"], "你")
            # The client has read actual content while the next token is still blocked.
            self.assertTrue(self.target.paused.wait(TIMEOUT))
            self.target.resume.set()
            chunks = [role, first, *events]
        for chunk in chunks:
            self.assertEqual(chunk["object"], "chat.completion.chunk")
            self.assertEqual((chunk["id"], chunk["model"]), (role["id"], MODEL))
        choices = [chunk["choices"][0] for chunk in chunks[:-1]]
        self.assertEqual("".join(c["delta"].get("content") or "" for c in choices), "你好")
        self.assertTrue(all(c["finish_reason"] is None for c in choices[:-1]))
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertTrue(all(chunk.get("usage") is None for chunk in chunks[:-1]))
        self.assertEqual(chunks[-1]["choices"], [])
        _, prompt, _ = self.target.resets.get(timeout=TIMEOUT)
        self.check_usage(chunks[-1]["usage"], prompt, 3)

    def test_text_stream_without_usage(self):
        self.start()
        with self.request(TEXT, {"model": MODEL, "prompt": "A", "max_tokens": 2, "stream": True}) as response:
            chunks = list(self.events(response))
        self.assertTrue(all(c["object"] == "text_completion" and c.get("usage") is None for c in chunks))
        choices = [c["choices"][0] for c in chunks]
        self.assertEqual("".join(c["text"] for c in choices), "ab")
        self.assertEqual(choices[-1]["finish_reason"], "length")

    def test_pi_tool_round_trip(self):
        self.start(tokenizer=ToolTokenizer)
        self.target.context = 8192
        decl = {"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "required": ["path"], "properties": {
                "path": {"type": "string"}, "offset": {"type": "number"}}}}}
        base = dict(model=MODEL, messages=MESSAGES, store=False, tools=[decl],
                    max_completion_tokens=256)
        self.target.reply = ("\x01\n<function=read>\n<parameter=path>\n012\n</parameter>\n"
                             "<parameter=offset>\n5\n</parameter>\n</function>\n\x02")
        answer = self.fetch(CHAT, base)["choices"][0]
        self.assertEqual(answer["finish_reason"], "tool_calls")
        msg = answer["message"]
        self.assertIsNone(msg["content"])
        call, = msg["tool_calls"]
        self.assertEqual(call["function"]["name"], "read")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "012", "offset": 5})
        with self.request(CHAT, dict(base, stream=True, stream_options={"include_usage": True})) as resp:
            chunks = list(self.events(resp))
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertGreater(chunks[-1]["usage"]["completion_tokens"], 1)
        delta = chunks[1]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual((delta["index"], delta["function"]), (0, call["function"]))
        self.target.reply = '\x04OK'
        result = {"role": "tool", "tool_call_id": call["id"], "content": "abc"}
        follow = dict(base, messages=[*MESSAGES, msg, result])
        self.assertEqual(self.fetch(CHAT, follow)["choices"][0]["message"]["content"], "OK")
        result["tool_call_id"] = 'wrong'
        self.fetch(CHAT, follow, 400)
        self.fetch(CHAT, dict(base, store=True), 400)
        self.fetch(CHAT, dict(base, tools=[decl, decl]), 400)

    def test_reasoning_effort_and_large_limit(self):
        self.start()
        for level in ('off', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'):
            request = {'model': MODEL, 'messages': MESSAGES, 'reasoning_effort': level,
                       'max_completion_tokens': 64000}
            parsed = mneme_api.parse_request(CHAT, request, MODEL)
            self.assertEqual(parsed.effort, level)
        self.assertEqual(mneme_api.parse_request(CHAT, {'model': MODEL, 'messages': MESSAGES,
                         'enable_thinking': False}, MODEL).effort, 'off')
        self.fetch(CHAT, {'model': MODEL, 'messages': MESSAGES, 'max_tokens': 64001}, 400)
        self.fetch(CHAT, {'model': MODEL, 'messages': MESSAGES, 'reasoning_effort': 'bogus'}, 400)

    def test_reasoning_channels_match_and_replay(self):
        self.start()
        self.target.context = 8192
        self.target.reply = 'abc\x04OK'
        body = dict(model=MODEL, messages=MESSAGES, reasoning_effort='medium',
                    thinking_budget_tokens=8, max_completion_tokens=64)
        result = self.fetch(CHAT, body)
        answer = result['choices'][0]['message']
        self.assertEqual(answer, {'role': 'assistant', 'reasoning_content': 'abc', 'content': 'OK'})
        totals = result['usage']
        self.assertEqual(totals['completion_tokens'], 7)
        self.assertEqual(totals['completion_tokens_details'], {'reasoning_tokens': 3})
        with self.request(CHAT, dict(body, stream=True, stream_options={'include_usage': True})) as response:
            chunks = list(self.events(response))
        self.assertEqual(chunks[-1]['usage'], totals)
        deltas = [c['choices'][0]['delta'] for c in chunks[:-1]]
        self.assertEqual([d for d in deltas if d.get('reasoning_content')],
                         [{'reasoning_content': s} for s in 'abc'])
        self.assertEqual(''.join(d.get('content', '') for d in deltas), 'OK')
        self.fetch(CHAT, dict(body, messages=[*MESSAGES, answer, *MESSAGES]))
        self.target.resets.get_nowait()
        self.target.resets.get_nowait()
        _, prompt, _ = self.target.resets.get_nowait()
        self.assertIn('<think>abc</think>OK<|im_end|>', prompt)

    def test_reasoning_to_tool_control(self):
        self.start(tokenizer=ToolTokenizer)
        self.target.context = 8192
        self.target.reply = 'abc\x01\n<function=read>\n</function>\n\x02'
        body = dict(model=MODEL, messages=MESSAGES, reasoning_effort='low',
                    tools=[{'type': 'function', 'function': {'name': 'read'}}])
        with self.request(CHAT, dict(body, stream=True)) as response:
            chunks = list(self.events(response))
        choices = [c['choices'][0] for c in chunks]
        self.assertEqual(choices[-1]['finish_reason'], 'tool_calls')
        self.assertEqual(choices[-2]['delta']['tool_calls'][0]['function']['name'], 'read')
        self.assertEqual(''.join(c['delta'].get('reasoning_content', '') for c in choices), 'abc')
        self.assertTrue(all('content' not in c['delta'] for c in choices))
        answer = self.fetch(CHAT, body)['choices'][0]['message']
        self.assertEqual(answer['reasoning_content'], 'abc')
        self.assertIsNone(answer['content'])
        self.assertEqual(answer['tool_calls'][0]['function']['name'], 'read')

    def test_forced_close_changes_model_input_for_both_response_formats(self):
        self.start()
        fed = []

        def greedy(slot, ids, mode):
            if mode == 'prefill':
                return ord('r')
            token, = ids
            fed.append(token)
            return {ord('r'): ord('r'), 4: ord('a'), ord('a'): EOS}[token]

        self.target.greedy = greedy
        body = dict(model=MODEL, messages=MESSAGES, reasoning_effort='xhigh',
                    reasoning_budget_tokens=2, max_tokens=20)
        reply = self.fetch(CHAT, body)
        msg = reply['choices'][0]['message']
        self.assertEqual(msg, {'role': 'assistant', 'reasoning_content': 'rr', 'content': 'a'})
        self.assertEqual(reply['usage']['completion_tokens'], 5)
        self.assertEqual(reply['usage']['completion_tokens_details']['reasoning_tokens'], 2)
        with self.request(CHAT, dict(body, stream=True, stream_options={'include_usage': True})) as response:
            chunks = list(self.events(response))
        pieces = [c['choices'][0]['delta'] for c in chunks[:-1]]
        self.assertEqual(''.join(p.get('reasoning_content', '') for p in pieces), 'rr')
        self.assertEqual(''.join(p.get('content', '') for p in pieces), 'a')
        self.assertEqual(chunks[-1]['usage'], reply['usage'])
        self.assertEqual(fed, [ord('r'), ord('r'), 4, ord('a')] * 2)

    def test_invalid_budget_before_queue(self):
        self.start()
        for key in ('reasoning_budget_tokens', 'thinking_budget_tokens'):
            self.fetch(CHAT, dict(model=MODEL, messages=MESSAGES, **{key: True}), 400)
        self.assertFalse(self.target.calls)

    def test_pi_invalid_tool_output_is_text(self):
        self.start(tokenizer=ToolTokenizer)
        self.target.context = 8192
        base = dict(model=MODEL, messages=MESSAGES, store=False, max_tokens=160,
                    tools=[{"type": "function", "function": {"name": "read"}}])
        valid = "\x01\n<function=read>\n</function>\n\x02"
        for output in (valid.replace("read", "other"), valid[:-1],
                       valid.replace("\x01", "<tool_call>").replace("\x02", "</tool_call>"),
                       valid + valid):
            self.target.reply = output
            choice = self.fetch(CHAT, dict(base, parallel_tool_calls=False))["choices"][0]
            self.assertNotIn("tool_calls", choice["message"])
            self.assertEqual(choice["finish_reason"], "stop")
        self.target.reply = valid
        limited = self.fetch(CHAT, dict(base, max_tokens=len(valid)))["choices"][0]
        self.assertEqual(limited["finish_reason"], "length")
        self.assertNotIn("tool_calls", limited["message"])

    def test_invalid_requests_never_run_inference(self):
        self.start()
        base = {"model": MODEL, "messages": MESSAGES}
        for bad in ({"unknown": 0}, {"temperature": 0.1}, {"n": 2}, {"tools": [{}]},
                    {"n": True}, {"temperature": False}, {"top_p": 0.9},
                    {"logprobs": True}, {"stop": "x"}, {"max_tokens": True}, {"max_tokens": 0},
                    {"max_tokens": 1, "max_completion_tokens": 1}, {"stream_options": {"include_usage": True}},
                    {"max_tokens": 64001}, {"messages": []}, {"stream": "true"},
                    {"stream": True, "stream_options": {"include_usage": 1}},
                    {"messages": [{"role": "user", "content": [{}]}]}):
            with self.subTest(bad=bad):
                self.fetch(CHAT, {**base, **bad}, 400)
        self.fetch(CHAT, {**base, "model": "other"}, 404)
        self.fetch(CHAT, {"messages": MESSAGES}, 400)
        self.fetch(CHAT, b"{", 400)
        self.fetch(CHAT, b"\xff", 400)
        self.fetch(CHAT, [], 400)
        self.fetch(TEXT, {"model": MODEL, "prompt": ["A"]}, 400)
        self.fetch(TEXT, {"model": MODEL, "prompt": "a" * 512, "max_tokens": 2, "stream": True}, 400)
        self.fetch("/completion", {"prompt": "", "max_tokens": 1}, 400)
        self.assertEqual(self.target.calls, [])
        self.fetch(TEXT, {"model": MODEL, "prompt": "a" * 512, "max_tokens": 1})

    def test_optional_bearer_auth_except_health(self):
        key = "local-test-token"
        self.start(key)
        self.fetch("/health")
        for path, body in (("/v1/models", None), ("/completion", {"prompt": "A"}),
                           (TEXT, {"model": MODEL, "prompt": "A"}), (CHAT, {"model": MODEL, "messages": MESSAGES})):
            with self.subTest(path=path):
                for auth in (None, "Bearer wrong", "Basic " + key):
                    # Authorization precedes reading a POST body. Avoid racing the
                    # server's early close with a second TCP send for that body.
                    error = self.fetch(path, None if body is None else b"", 401, auth)
                    self.assertNotIn(key, json.dumps(error))
                self.fetch(path, body, auth="Bearer " + key)

    def test_two_slots_isolated_and_pending_queue_bounded(self):
        self.start()
        self.target.pause = "prefill"
        with ThreadPoolExecutor(max_workers=3) as clients:
            jobs = []
            try:
                for prompt in ("A", "B", "C"):
                    jobs.append(clients.submit(self.fetch, "/completion", {"prompt": prompt, "max_tokens": 3}))
                    self.pending.admitted.get(timeout=TIMEOUT)
                    self.assertTrue(self.target.paused.wait(TIMEOUT))
                # First prefill is blocked; the next two requests occupy both queue entries.
                self.fetch(TEXT, {"model": MODEL, "prompt": "D"}, 429)
            finally:
                self.target.resume.set()
            a, b, c = [job.result(timeout=TIMEOUT) for job in jobs]
        self.assertEqual({a["slot"], b["slot"]}, {0, 1})
        self.assertEqual(self.target.calls[:2], [(a["slot"], "prefill"), (b["slot"], "prefill")])
        self.assertEqual([a["text"], b["text"], c["text"]], ["abc", "XYZ", "你好"])

    def test_disconnect_cancels_generation_and_resets_slot(self):
        self.start()
        self.target.pause = "decode"
        with self.request(TEXT, {"model": MODEL, "prompt": "A", "stream": True}) as response:
            self.assertEqual(next(self.events(response))["choices"][0]["text"], "a")
            self.assertTrue(self.target.paused.wait(TIMEOUT))
            request = self.pending.admitted.get(timeout=TIMEOUT)
        # No writes are possible until resume: the handler must notice the closed socket.
        self.assertTrue(request.cancelled.wait(TIMEOUT))
        self.target.resume.set()
        _, prompt, steps = self.target.resets.get(timeout=TIMEOUT)
        self.assertEqual((prompt, steps), ("A", 1))
        self.assertEqual(self.fetch("/completion", {"prompt": "B"})["text"], "XYZ")

    def test_stalled_stream_cannot_block_other_slot(self):
        self.start()
        stalled = mneme_api.Request("A", 8, stream=True, events=Queue(1))
        self.target.pause = "prefill"
        self.pending.put_nowait(stalled)
        self.assertTrue(self.target.paused.wait(TIMEOUT))
        # Leave the first queue unread. The second token fills it past capacity.
        other = mneme_api.Request("B", 8)
        self.pending.put_nowait(other)
        self.target.resume.set()
        self.assertTrue(stalled.cancelled.wait(TIMEOUT))
        self.assertTrue(stalled.overflow)
        self.assertEqual(other.events.get(timeout=TIMEOUT)["text"], "XYZ")
        self.assertEqual(self.target.resets.get(timeout=TIMEOUT), (0, "A", 1))
        self.assertEqual(self.target.resets.get(timeout=TIMEOUT), (1, "B", 3))
        self.assertTrue(self.worker.is_alive())

    def test_backend_failure_before_first_token(self):
        self.start()
        self.target.pause = self.target.fail = "prefill"
        with ThreadPoolExecutor(max_workers=2) as clients:
            try:
                body = {"model": MODEL, "messages": MESSAGES, "stream": True}
                active = clients.submit(self.fetch, CHAT, body, 503)
                self.pending.admitted.get(timeout=TIMEOUT)
                self.assertTrue(self.target.paused.wait(TIMEOUT))
                queued = clients.submit(self.fetch, TEXT, {"model": MODEL, "prompt": "A"}, 503)
                self.pending.admitted.get(timeout=TIMEOUT)
            finally:
                self.target.resume.set()
            active.result(timeout=TIMEOUT)
            queued.result(timeout=TIMEOUT)
        self.worker.join(TIMEOUT)
        self.assertFalse(self.worker.is_alive())
        self.fetch("/health", status=503)
        self.fetch(TEXT, b"", 503)

    def test_backend_failure_after_stream_started(self):
        self.start()
        self.target.pause = self.target.fail = "decode"
        with self.request(TEXT, {"model": MODEL, "prompt": "A", "stream": True}) as response:
            events = self.events(response)
            self.assertEqual(next(events)["choices"][0]["text"], "a")
            self.target.resume.set()
            self.check_error(next(events))


if __name__ == "__main__":
    unittest.main()
