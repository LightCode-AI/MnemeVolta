"""Exercise the real request parser and two-slot scheduler with deterministic predictions."""
import os
from pathlib import Path
from queue import Queue
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_api import CHAT, TEXT, parse_request, schedule, usage
from mneme_chat import ChatPrompt, ReasoningBudget


EOS, OPEN, CLOSE, TOOL = 0, 1, 2, 3
BODY, ANSWER = ord('r'), ord('a')
MODEL = 'Qwen4-35B-A3B'
MESSAGES = [{'role': 'user', 'content': 'x'}]


class Tokens:
    def get_added_tokens_decoder(self):
        return {i: SimpleNamespace(special=True, content=t) for i, t in enumerate(
            ('<|im_end|>', '<think>', '</think>', '<tool_call>'))}

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)))

    def id_to_token(self, token):
        return chr(token)

    def decode(self, ids):
        return ''.join(chr(i) for i in ids if i > TOOL)


def request(**params):
    return parse_request(CHAT, dict(model=MODEL, messages=MESSAGES, max_completion_tokens=64000)
                         | params, MODEL)


class Target:
    """Answer only when the *next model input* actually contains the forced close."""
    active_vocab, context, chunk, optimized = 248077, 524288, 512, True

    def __init__(self):
        self.slots = [SimpleNamespace(index=i) for i in range(2)]
        self.inputs = [[], []]
        self.pairs = 0

    def greedy(self, slot, ids, mode):
        if mode == 'prefill':
            return BODY
        token, = ids
        self.inputs[slot.index].append(token)
        return {BODY: BODY, CLOSE: ANSWER, ANSWER: EOS}[token]

    def greedy_pair(self, ids):
        self.pairs += 1
        return [self.greedy(slot, [token], 'decode') for slot, token in zip(self.slots, ids)]

    def reset(self, slot):
        pass


def run(target, *requests, cache=None):
    pending = Queue()
    for req in requests:
        pending.put(req)
    pending.put(None)
    schedule(target, Tokens(), {EOS}, pending, cache=cache)
    return [req.events.get_nowait() for req in requests]


class BudgetTests(unittest.TestCase):
    def test_actual_limits_and_native_tiers(self):
        for level, native, n in [('low', 'low', 2048), ('medium', 'high', 8192),
                                 ('high', 'high', 16384), ('xhigh', 'xhigh', 32768)]:
            with self.subTest(level=level):
                target = Target()
                req = request(reasoning_effort=level)
                result, = run(target, req)
                self.assertIn(f'effort is set to {native}.', ''.join(req.prompt.segments))
                self.assertEqual(target.inputs[0], [BODY] * n + [CLOSE, ANSWER])
                self.assertEqual(result['text'], 'a')
                self.assertEqual(result['reasoning_content'], 'r' * n)
                self.assertEqual(usage(result)['completion_tokens_details']['reasoning_tokens'], n)
                self.assertEqual(result['completion_tokens'], n + 3)
                self.assertEqual(result['finish_reason'], 'stop')

    def test_aliases_override_and_priority(self):
        for options, level, n in [
                ({}, 'high', 16384), ({'reasoning_effort': ' MiNIMal '}, 'low', 2048),
                ({'reasoning_effort': 'max'}, 'xhigh', 32768),
                ({'reasoning_effort': 'none', 'reasoning_budget_tokens': 1}, 'off', 0),
                ({'enable_thinking': False, 'reasoning_effort': 'high'}, 'off', 0),
                ({'reasoning_budget_tokens': 0}, 'off', 0),
                ({'reasoning_effort': 'low', 'reasoning_budget_tokens': -1}, 'low', 2048),
                ({'reasoning_effort': 'low', 'thinking_budget_tokens': 3000}, 'low', 3000),
                ({'thinking_budget_tokens': 73, 'reasoning_budget_tokens': 5}, 'high', 5),
                ({'chat_template_kwargs': {'reasoning_effort': 'low'}}, 'low', 2048),
                ({'chat_template_kwargs': {'enable_thinking': False}}, 'off', 0),
                ({'chat_template_kwargs': {'reasoning_effort': 'low'}, 'reasoning_effort': 'xhigh'},
                 'xhigh', 32768)]:
            with self.subTest(options=options):
                req = request(**options)
                req.prepare_chat(False)
                self.assertEqual(req.reasoning_budget, n)
                prompt = ''.join(req.prompt.segments)
                self.assertIn(f'effort is set to {level}.', prompt)
                self.assertTrue(prompt.endswith('<think>' if n else '<think></think>'))

    def test_invalid_controls(self):
        for key in ('reasoning_budget_tokens', 'thinking_budget_tokens'):
            for value in (-2, 64001, 0.5, False, True, '10', None, {}, []):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    request(**{key: value})
        for options in [{'reasoning_effort': 1}, {'enable_thinking': 'false'},
                        {'chat_template_kwargs': {'enable_thinking': 1}},
                        {'chat_template_kwargs': {'preserve_thinking': None}},
                        {'chat_template_kwargs': {'unknown': True}}, {'chat_template_kwargs': 'off'}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                request(**options)
        with self.assertRaises(ValueError):
            parse_request(TEXT, dict(model=MODEL, prompt='x', reasoning_budget_tokens=12), MODEL)

    def test_total_limit_reserves_close_and_answer(self):
        for limit in (1, 2, 3, 17, 64000):
            with self.subTest(limit=limit):
                req = request(reasoning_budget_tokens=64000, max_completion_tokens=limit)
                self.assertEqual(req.reasoning_budget, max(0, limit - 2))
                result, = run(Target(), req)
                self.assertEqual(result['completion_tokens'], limit)
                self.assertEqual(result['finish_reason'], 'length')
                self.assertEqual(result['text'], 'a' if limit > 2 else 'r' * limit)
                self.assertEqual(result['reasoning_tokens'], max(0, limit - 2))
                self.assertEqual(len(req.generated), limit)

    def test_pair_and_cache_hit_use_independent_limits(self):
        for hit in (False, True):
            target = Target()
            cache = Mock()
            cache.restore.side_effect = lambda slot, ids: (len(ids), BODY) if hit else (0, None)
            a = request(reasoning_effort='medium', reasoning_budget_tokens=2)
            b = request(reasoning_effort='high', reasoning_budget_tokens=9)
            results = run(target, a, b, cache=cache)
            self.assertEqual(a.ids, b.ids)
            self.assertEqual(target.pairs, 4)
            self.assertEqual([r['reasoning_tokens'] for r in results], [2, 9])
            self.assertEqual([r['text'] for r in results], ['a', 'a'])
            self.assertEqual(target.inputs, [[BODY] * n + [CLOSE, ANSWER] for n in (2, 9)])
            self.assertEqual(cache.save.call_count, 0 if hit else 2)
            for call in cache.save.call_args_list:
                self.assertEqual(call.args[-1], BODY)

    def test_natural_end_and_new_block_do_not_refill(self):
        state = ReasoningBudget(Tokens(), 2, 248077, {EOS})
        got = [state.accept(t, 100) for t in (BODY, CLOSE, ANSWER, OPEN, BODY, BODY, ANSWER)]
        self.assertEqual([t for t, _ in got], [BODY, CLOSE, ANSWER, OPEN, BODY, CLOSE, ANSWER])
        self.assertEqual(''.join(s for _, s in got if s), 'rr')
        self.assertEqual(state.used, 2)
        for boundary in (EOS, CLOSE, TOOL):
            state = ReasoningBudget(Tokens(), 10, 248077, {EOS})
            self.assertEqual(state.accept(boundary, 20)[0], boundary)
            self.assertFalse(state.active)
            self.assertEqual(state.used, 0)

    def test_history_replay_and_assistant_closure(self):
        history = [*MESSAGES, dict(role='assistant', reasoning_content='prior', content='one'),
                   *MESSAGES, dict(role='assistant', content='two'), *MESSAGES]
        for preserve in (True, False):
            prompt = ''.join(ChatPrompt(history, effort='medium', preserve_thinking=preserve).segments)
            self.assertIn('<think>' + ('prior' if preserve else '') + '</think>one', prompt)
            self.assertIn('<think></think>two', prompt)
            self.assertTrue(prompt.endswith('<think>'))
        with self.assertRaises(ValueError):
            ChatPrompt([dict(role='assistant', reasoning_content='</think>', content='a')])

    def test_split_byte_not_carried_into_next_block(self):
        tok = Tokens()
        # Bytes E4 BD A0 normally form one Chinese character.
        tok.id_to_token = {11: 'ä½', 12: 'ł', BODY: 'r'}.__getitem__
        st = ReasoningBudget(tok, 1, 248077, {EOS})
        self.assertEqual(st.accept(11, 9), (11, ''))
        self.assertEqual(st.accept(12, 8), (CLOSE, ''))
        self.assertEqual(st.accept(ANSWER, 7), (ANSWER, None))
        self.assertEqual(st.used, 1)
        st = ReasoningBudget(tok, 2, 248077, {EOS})
        self.assertEqual(st.accept(11, 9), (11, ''))
        self.assertEqual(st.accept(12, 8), (12, '你'))

    @unittest.skipUnless(os.getenv('MNEME_TOKENIZER_JSON'), 'optional Qwen4 tokenizer not provided')
    def test_real_qwen4_controls(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.environ['MNEME_TOKENIZER_JSON'])
        for level in ('off', 'low', 'medium', 'high', 'xhigh'):
            req = request(reasoning_effort=level, reasoning_budget_tokens=1)
            req.prepare_chat(False)
            ids, _ = req.prompt.encode(tok)
            self.assertEqual(ids[-1], 248069 if level == 'off' else 248068)
            st = ReasoningBudget(tok, req.reasoning_budget, 248077, {248044, 248046})
            r, = tok.encode('R', add_special_tokens=False).ids
            self.assertEqual(st.accept(r, 9), (r, None if level == 'off' else 'R'))
            self.assertEqual(st.accept(r, 8)[0], r if level == 'off' else 248069)


if __name__ == '__main__':
    unittest.main()
