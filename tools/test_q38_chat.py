#!/usr/bin/env python3
"""CPU-only template, tokenizer, scheduler and loopback HTTP checks for Qwen3.8-27B."""

from concurrent.futures import Future
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'work/qwen38'
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
import mneme_api as api
from mneme_chat import ChatPrompt, IncrementalDecoder, encode_chat, render_chat


MODEL, LEGACY = 'Qwen3.8-27B', 'Qwen4-35B-A3B'
EOS = {248044, 248046}
ASSISTANT = '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def parts(*texts):
    return [{'type': 'text', 'text': t} for t in texts]


USER = {'role': 'user', 'content': parts('\nhel', 'lo ')}
SINGLE = '<|im_start|>user\nhello<|im_end|>\n' + ASSISTANT
HISTORY = [{'role': 'system', 'content': parts('  ', '简洁回答\t')}, USER,
           {'role': 'assistant', 'content': parts('\n你 ', ' 好！\n')},
           {'role': 'user', 'content': '  继续😀\r\n'}]
IMAGE = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
IMAGE_USER = {'role': 'user', 'content': [IMAGE]}
PLACEHOLDER = '<|vision_start|><|image_pad|><|vision_end|>'


def image_histories():
    yield [IMAGE_USER]
    for i in range(6):
        content = parts(' \n', ' hel', 'lo ', '\t你好😀', ' \n')
        content.insert(i, IMAGE)
        yield [HISTORY[0], {'role': 'user', 'content': content}, *HISTORY[2:]]


class TemplateTests(unittest.TestCase):
    def test_system_multiturn_and_parts(self):
        expected = ('<|im_start|>system\n简洁回答<|im_end|>\n' + SINGLE + '你  好！<|im_end|>\n'
                    '<|im_start|>user\n继续😀<|im_end|>\n' + ASSISTANT)
        self.assertEqual(render_chat(HISTORY, model=MODEL), expected)
        self.assertEqual(render_chat([USER], model=MODEL), SINGLE)
        self.assertEqual(render_chat([{'role': 'system', 'content': ' \n'}, USER], model=MODEL), SINGLE)
        tok = Mock()
        tok.encode.return_value.ids = [7]
        self.assertEqual(ChatPrompt(HISTORY, model=MODEL).encode(tok), ([7], None))
        tok.encode.assert_called_once_with(expected, add_special_tokens=False)

    def test_invalid_text_conversations(self):
        system, _, assistant, _ = HISTORY
        bad = [[], [assistant], [system], [USER, system], [system, system, USER],
               [USER, {'role': 'tool', 'content': 'x'}]]
        for field in ('tool_calls', 'function_call', 'reasoning', 'reasoning_content', 'audio', 'video'):
            bad.append([USER, {**assistant, field: 'not supported'}])
        for content in ('\x00', 'a\x1bb', '\ud800', '<think>', '</think>', '<|image_pad|>',
                        parts('<|im', '_end|>'), parts('<tool_', 'response>'),
                        [{'type': 'text', 'text': 'x', 'image_url': IMAGE['image_url']}],
                        [{'type': 'video', 'video': 'x'}], [{'type': 'input_audio', 'input_audio': {}}]):
            bad.append([{'role': 'user', 'content': content}])
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                ChatPrompt(messages, model=MODEL, allow_image=True)

    def test_image_opt_in_and_validation(self):
        with self.assertRaises(ValueError):
            ChatPrompt([IMAGE_USER], model=MODEL)
        with self.assertRaises(ValueError):
            render_chat([IMAGE_USER], model=MODEL)
        bad = [[IMAGE_USER, IMAGE_USER], [{**IMAGE_USER, 'role': 'system'}, USER],
               [USER, {**IMAGE_USER, 'role': 'assistant'}]]
        for content in ([IMAGE, IMAGE], [IMAGE, *parts('\x00')], [IMAGE, *parts('\ud800')],
                        [*parts('<|vision'), IMAGE, *parts('_start|>')],
                        [*parts('<|image_pad|>'), IMAGE], [{**IMAGE, 'text': 'x'}],
                        [{'type': 'image', 'image': 'x'}], [{'image_url': IMAGE['image_url']}],
                        *[[{**IMAGE, 'image_url': v}] for v in ('url', {}, {'url': 3},
                           {'url': 'x', 'detail': 'high'}, {'url': 'x', 'path': 'y'})]):
            bad.append([{'role': 'user', 'content': content}])
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                ChatPrompt(messages, model=MODEL, allow_image=True)

    @unittest.skipUnless((ASSETS / 'chat_template.jinja').is_file(), 'local official template missing')
    def test_official_jinja(self):
        try:
            from jinja2.ext import Extension
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            self.skipTest('optional jinja2 not installed')

        class Generation(Extension):
            # Transformers tracks assistant spans here; the markers emit no text.
            tags = {'generation'}

            def parse(self, parser):
                next(parser.stream)
                return parser.parse_statements(('name:endgeneration',), drop_needle=True)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
        template = env.from_string((ASSETS / 'chat_template.jinja').read_text(encoding='utf-8'))
        for messages in ([USER], HISTORY, HISTORY[:-1], HISTORY[1:],
                         [{'role': 'system', 'content': ' \t'}, USER],
                         [{'role': 'user', 'content': [{'text': ' Un'}, {'text': 'typed '}]}],
                         [{'role': 'user', 'content': ' \n'}], *image_histories()):
            with self.subTest(messages=messages):
                expected = template.render(messages=messages, enable_thinking=False, add_generation_prompt=True)
                prompt = ChatPrompt(messages, model=MODEL, allow_image=True)
                rendered = ''.join(PLACEHOLDER if part is None else part for part in prompt.segments)
                self.assertEqual(rendered, expected)

    @unittest.skipUnless((ASSETS / 'tokenizer.json').is_file(), 'local official tokenizer missing')
    def test_real_tokenizer(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest('optional tokenizers not installed')
        tok = Tokenizer.from_file(str(ASSETS / 'tokenizer.json'))
        self.assertEqual(encode_chat(tok, [USER], model=MODEL),
                         [248045, 846, 198, 14556, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271])
        ids = encode_chat(tok, HISTORY, model=MODEL)
        self.assertEqual(ids, tok.encode(render_chat(HISTORY, model=MODEL), add_special_tokens=False).ids)
        for messages in image_histories():
            with self.subTest(messages=messages):
                prompt = ChatPrompt(messages, model=MODEL, allow_image=True)
                self.assertEqual(prompt.image_url, IMAGE['image_url']['url'])
                before, marker, after = prompt.segments
                self.assertIsNone(marker)
                expanded = before + PLACEHOLDER.replace('<|image_pad|>', '<|image_pad|>' * 256) + after
                ids, first = prompt.encode(tok)
                self.assertEqual(ids, tok.encode(expanded, add_special_tokens=False).ids)
                self.assertEqual(first, ids.index(248056))
                self.assertEqual(ids[first - 1:first + 257], [248053] + [248056] * 256 + [248054])
        for token in tok.get_added_tokens_decoder().values():
            with self.subTest(token=token.content), self.assertRaises(ValueError):
                render_chat([{'role': 'user', 'content': parts(token.content[:3], token.content[3:])}],
                            model=MODEL)
        self.assertEqual({tok.token_to_id(t) for t in ('<|endoftext|>', '<|im_end|>')}, EOS)
        for end in EOS:
            dec = IncrementalDecoder(tok)
            output = tok.encode('你好😀', add_special_tokens=False).ids + [end]
            self.assertEqual(''.join(map(dec.push, output)) + dec.finish(), '你好😀')
            self.assertEqual(tok.decode(output), '你好😀')


class CharTokenizer:
    def __init__(self, eos=EOS):
        self.eos = eos

    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids):
        return ''.join(chr(i) for i in ids if i not in self.eos)

    def get_added_tokens_decoder(self):
        return {i: SimpleNamespace(special=True) for i in self.eos}

    def id_to_token(self, i):
        return chr(i)


def target(end):
    # One complete prefill, then a decode producing the configured stop token.
    greedy = Mock(side_effect=lambda slot, ids, mode: ord('A') if mode == 'prefill' else end)
    return SimpleNamespace(slots=[0], context=1024, chunk=1024, active_vocab=248077,
                           greedy=greedy, reset=Mock(), bind_image=Mock())


@contextmanager
def server(model, end, *, vision=None):
    pending, ready, backend = Queue(), Future(), target(end)
    ready.set_result({'model': model, 'vision': vision is not None, 'runtime_greedy': True})
    eos = EOS if model == MODEL else {0}  # Distinct test sentinel for the legacy service.
    worker = Thread(target=api.schedule, args=(backend, CharTokenizer(eos), eos, pending),
                    kwargs={'vision': vision}, daemon=True)
    handler = api.make_handler(pending, ready, worker)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as http:
        listener = Thread(target=http.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        listener.start()
        try:
            yield http.server_address, backend
        finally:
            http.shutdown()
            listener.join(5)
            pending.put(None)
            worker.join(5)


class RequestTests(unittest.TestCase):
    def test_direct_scheduler(self):
        for end in EOS:
            backend, pending = target(end), Queue()
            req = api.parse_request(api.CHAT, {'model': MODEL, 'messages': [USER]}, MODEL)
            pending.put(req)
            pending.put(None)
            api.schedule(backend, CharTokenizer(), EOS, pending)
            result = req.events.get_nowait()
            self.assertEqual(req.ids, list(map(ord, SINGLE)))
            self.assertEqual(result['token_ids'], [ord('A'), end])
            self.assertEqual((result['finish_reason'], result['text']), ('stop', 'A'))

    def test_image_scheduler_skips_cache_across_chunks(self):
        backend, pending, vision, cache = target(248046), Queue(), Mock(), Mock()
        backend.chunk = 64
        req = api.parse_request(api.CHAT, {'model': MODEL, 'messages': [IMAGE_USER]}, MODEL)
        pending.put(req)
        pending.put(None)
        with patch.object(api, 'decode_image', return_value=b'rgb') as decode:
            api.schedule(backend, CharTokenizer(), EOS, pending, cache=cache, vision=vision)
        decode.assert_called_once_with(IMAGE['image_url']['url'])
        vision.encode.assert_called_once_with(b'rgb')
        self.assertIsNone(req.prompt.image_url)
        self.assertIsNone(req.rgb)
        self.assertEqual(req.first_patch, len('<|im_start|>user\n') + 1)
        backend.bind_image.assert_called_once_with(0, req.first_patch, vision.encode.return_value)
        cache.restore.assert_not_called()
        cache.save.assert_not_called()
        self.assertEqual(req.events.get_nowait()['text'], 'A')

    def post(self, address, body, status=200, path=api.CHAT):
        with closing(HTTPConnection(*address, timeout=5)) as conn:
            conn.request('POST', path, json.dumps(body).encode())
            with conn.getresponse() as resp:
                self.assertEqual(resp.status, status)
                if status == 200 and body.get('stream'):
                    lines = [line for line in resp.read().splitlines() if line]
                    self.assertEqual(lines.pop(), b'data: [DONE]')
                    return [json.loads(line[6:]) for line in lines]
                return json.load(resp)

    def test_http_template_isolation_and_stream_stop(self):
        body = {'model': MODEL, 'messages': [USER], 'reasoning_effort': 'off', 'max_tokens': 4}
        with server(MODEL, 248044) as (addr, q38), server(LEGACY, 0) as (old, q4):
            self.post(old, body, 404)
            self.post(addr, {**body, 'model': LEGACY}, 404)
            for address, backend, model, prompt in ((addr, q38, MODEL, SINGLE),
                                                     (old, q4, LEGACY, render_chat([USER]))):
                result = self.post(address, {**body, 'model': model})
                choice, = result['choices']
                self.assertEqual((result['model'], choice['message']['content'], choice['finish_reason']),
                                 (model, 'A', 'stop'))
                self.assertEqual(result['usage']['prompt_tokens'], len(prompt))
                self.assertEqual(backend.greedy.call_args_list[0].args[1], list(map(ord, prompt)))
            chunks = self.post(addr, {**body, 'stream': True, 'stream_options': {'include_usage': True}})
            self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks[:-1]), 'A')
            self.assertEqual(chunks[-2]['choices'][0]['finish_reason'], 'stop')
            self.assertEqual(chunks[-1]['usage']['completion_tokens'], 2)
            self.assertEqual(q38.greedy.call_args_list[-2].args[1], list(map(ord, SINGLE)))
            self.post(addr, {'model': MODEL, 'prompt': 'raw'}, path=api.TEXT)
            self.assertEqual(q38.greedy.call_args_list[-2].args[1], list(map(ord, 'raw')))

    def test_http_rejects_unsupported_input_before_admission(self):
        body = {'model': MODEL, 'messages': [USER]}
        with server(MODEL, 248046) as (addr, backend), patch.object(api, 'decode_image') as decode:
            for bad in ({'tools': [{}]}, {'reasoning_effort': 'high'}, {'enable_thinking': True},
                        {'messages': [{'role': 'user', 'content': [IMAGE]}]},
                        {'messages': [USER, {**HISTORY[2], 'reasoning_content': 'x'}]},
                        {'messages': [{'role': 'user', 'content': '<|im_end|>'}]}):
                self.post(addr, {**body, **bad}, 400)
            decode.assert_not_called()
            backend.greedy.assert_not_called()

    def test_http_image_opt_in(self):
        vision = Mock()
        content = [*parts('  看 ', '这张图\n'), IMAGE, *parts('  说说？ ')]
        body = {'model': MODEL, 'messages': [{'role': 'user', 'content': content}]}
        with server(MODEL, 248046, vision=vision) as (addr, backend):
            # A remote URL is never fetched, even on a vision-enabled server.
            remote = {**IMAGE, 'image_url': {'url': 'https://example.invalid/image.png'}}
            self.post(addr, {**body, 'messages': [{'role': 'user', 'content': [remote]}]}, 400)
            backend.greedy.assert_not_called()
            with patch.object(api, 'decode_image', return_value=b'rgb') as decode:
                result = self.post(addr, body)
            decode.assert_called_once_with(IMAGE['image_url']['url'])
            vision.encode.assert_called_once_with(b'rgb')
            before = '<|im_start|>user\n看 这张图\n'
            after = '  说说？<|im_end|>\n' + ASSISTANT
            ids = list(map(ord, before)) + [248053] + [248056] * 256 + [248054] + list(map(ord, after))
            backend.bind_image.assert_called_once_with(0, len(before) + 1, vision.encode.return_value)
            self.assertEqual(backend.greedy.call_args_list[0].args[1], ids)
            self.assertEqual(result['usage']['prompt_tokens'], len(ids))


if __name__ == '__main__':
    unittest.main()
