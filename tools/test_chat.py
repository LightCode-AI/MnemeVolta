#!/usr/bin/env python3
"""Offline tests. Set MNEME_TOKENIZER_JSON to also check a real Qwen4 tokenizer."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_chat import ChatPrompt, IncrementalDecoder, encode_chat, render_chat


def parts(*texts):
    return [{'type': 'text', 'text': t} for t in texts]


class FakeTokenizer:
    # (ByteLevel vocabulary entry, independently specified decoded bytes).
    tokens = {
        0: ('ĠAĊ', b' A\n'), 1: ('ä½', b'\xe4\xbd'), 2: ('ł', b'\xa0'),
        3: ('ð', b'\xf0'), 4: ('Łĺ', b'\x9f\x98'), 5: ('Ģ', b'\x80'),
        6: ('ï¿½', b'\xef\xbf\xbd'), 7: ('ÿ', b'\xff'), 8: ('Ġ你', 'Ġ你'.encode()),
        9: ('<think>', b''), 10: ('</think>', b''), 11: ('<|im_end|>', b''),
        12: ('<|fim_prefix|>', b'<|fim_prefix|>'),
    }

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError('unexpected post-processor tokens')
        return SimpleNamespace(ids=[text])  # Make the segment boundaries visible.

    def get_added_tokens_decoder(self):
        return {i: SimpleNamespace(special=i != 12) for i in (9, 10, 11, 12)}

    def id_to_token(self, i):
        return self.tokens[i][0] if i in self.tokens else None

    def decode(self, ids):
        return b''.join(self.tokens[i][1] for i in ids if i in self.tokens).decode('utf-8', 'replace')


class ChatTests(unittest.TestCase):
    def test_multiturn(self):
        messages = [
            {'role': 'system', 'content': ' 辅助回答\n'},
            {'role': 'user', 'content': parts('\nhel', 'lo ')},
            {'role': 'assistant', 'content': parts(' ', '\n你 ', ' 好\t', '\n')},
            {'role': 'user', 'content': '再见😀'},
        ]
        expected = (
            '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>system\n 辅助回答\n<|im_end|>\n'
            '<|im_start|>user\n\nhello <|im_end|>\n'
            '<|im_start|>assistant\n<think></think>你  好<|im_end|>\n'
            '<|im_start|>user\n再见😀<|im_end|>\n'
            '<|im_start|>assistant\n<think></think>'
        )
        self.assertEqual(render_chat(messages), expected)
        segments = encode_chat(FakeTokenizer(), messages)
        self.assertEqual(''.join(segments), expected)
        for segment in ('\nhel', 'lo ', '你 ', ' 好'):
            self.assertIn(segment, segments)
        self.assertEqual(messages[2]['content'], parts(' ', '\n你 ', ' 好\t', '\n'))

    def test_invalid_messages(self):
        bad = [None, {}, [], 'x', ['x'], [{}], [{'role': 'user'}],
               [{'role': [], 'content': 'x'}], [{'role': 'tool', 'content': 'x'}],
               [{'role': 'assistant', 'content': 'x', 'tool_calls': [{}]}],
               [{'role': 'assistant', 'content': 'x', 'reasoning_content': {}}],
               [{'role': 'user', 'content': 'x', 'reasoning_content': 'y'}]]
        bad.extend([{'role': 'user', 'content': c}] for c in (
            None, 1, '\ud800', {}, [], [None], ['text'], [{'type': 'image_url'}],
            [{'type': 'text'}], [{'type': 'text', 'text': 1}]))
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                render_chat(messages)

    def test_image_position_in_user_history_preserves_bpe(self):
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA==', 'detail': 'auto'}}
        for i in range(4):
            content = parts('\n', 'hel', 'lo')
            content.insert(i, image)
            messages = [{'role': 'system', 'content': 'role'}, {'role': 'user', 'content': content},
                        {'role': 'assistant', 'content': ' reply '}, {'role': 'user', 'content': 'more'}]
            prompt = ChatPrompt(messages, allow_image=True)
            ids, first = prompt.encode(FakeTokenizer())
            before = ['<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n',
                      '<|im_start|>system\n', 'role', '<|im_end|>\n', '<|im_start|>user\n']
            texts = ['\n', 'hel', 'lo']
            assistant = '<|im_start|>assistant\n<think></think>'
            after = ['<|im_end|>\n', assistant, 'reply', '<|im_end|>\n',
                     '<|im_start|>user\n', 'more', '<|im_end|>\n', assistant]
            self.assertEqual(first, len(before) + i + 1)
            self.assertEqual(ids, before + texts[:i] + [248053] + [248056] * 256 +
                             [248054] + texts[i:] + after)
            self.assertEqual(prompt.image_url, image['image_url']['url'])
            with self.assertRaises(ValueError):
                encode_chat(FakeTokenizer(), messages)

    def test_image_roles_count_structure_and_reserved_tokens(self):
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
        bad = [[{'role': role, 'content': [image]}] for role in ('assistant', 'system')]
        bad.append([{'role': 'user', 'content': [image]}] * 2)
        bad.extend([{'role': 'user', 'content': content}] for content in (
            [image, image], parts('<|vision') + [image] + parts('_start|>'),
            [image, *parts('<|image_pad|>')], [{**image, 'text': 'bad'}],
            *[[{**image, 'image_url': value}] for value in
              ('url', None, {}, {'url': 3}, {'url': 'x', 'detail': 'high'}, {'url': 'x', 'path': 'y'})]))
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                ChatPrompt(messages, allow_image=True)

    def test_reserved_tokens_even_across_parts(self):
        for role in ('system', 'user', 'assistant'):
            for token in ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<|reserved_token_248100|>',
                          '<think>', '</think>', '<tool_call>', '</tool_response>', '<tts_text_bos>',
                          '<|image_pad|>', '<|fim_prefix|>'):
                messages = [{'role': role, 'content': parts('a' + token[:3], token[3:] + 'b')}]
                with self.subTest(role=role, token=token):
                    with self.assertRaises(ValueError):
                        render_chat(messages)
                    with self.assertRaises(ValueError):
                        encode_chat(FakeTokenizer(), messages)

    def test_split_utf8_specials_and_eos(self):
        tok = FakeTokenizer()
        dec = IncrementalDecoder(tok)
        ids = [0, 1, 9, 10, 2, 3, 4, 5, 11]
        chunks = [dec.push(i) for i in ids] + [dec.finish()]
        self.assertEqual(chunks, [' A\n', '', '', '', '你', '', '', '😀', '', ''])
        self.assertEqual(''.join(chunks), tok.decode(ids))

    def test_invalid_and_incomplete_bytes_and_added_tokens(self):
        tok = FakeTokenizer()
        for ids in ([], [3, 4, 11], [1, 0, 7, 5], [6, 8, 12, 999], [11, 9, 10]):
            with self.subTest(ids=ids):
                dec = IncrementalDecoder(tok)
                self.assertEqual(''.join(map(dec.push, ids)) + dec.finish(), tok.decode(ids))
                self.assertEqual(dec.finish(), '')

    @unittest.skipUnless(os.getenv('MNEME_TOKENIZER_JSON'), 'optional Qwen4 tokenizer not provided')
    def test_qwen4_tokenizer(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(os.environ['MNEME_TOKENIZER_JSON'])
        messages = [{'role': 'user', 'content': parts('\n', 'hel', 'lo')}]
        ids = encode_chat(tok, messages)
        self.assertEqual(len(ids), 26)
        self.assertNotEqual(ids, tok.encode(render_chat(messages), add_special_tokens=False).ids)
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), render_chat(messages))
        for token in tok.get_added_tokens_decoder().values():
            with self.assertRaises(ValueError):
                render_chat([{'role': 'user', 'content': token.content}])
        specials = [i for i, token in tok.get_added_tokens_decoder().items() if token.special]
        for sequence in (list(range(248077)), specials, [tok.token_to_id('ð'), *specials]):
            dec = IncrementalDecoder(tok)
            self.assertEqual(''.join(map(dec.push, sequence)) + dec.finish(), tok.decode(sequence))


if __name__ == '__main__':
    unittest.main()
