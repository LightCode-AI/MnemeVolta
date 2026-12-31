"""Qwen4 chat framing, per-request reasoning limits and ByteLevel streaming.

Protocol: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py
Encode each segment separately: joining text before BPE can merge tokens
across the role newline or adjacent text parts. No remote code is needed.
"""

import codecs
import json
import re
from mneme_tools import history_call, tool_prompt


# The compat tokenizer recognizes added tokens even with add_special_tokens=False.
# Unlike the reference tiktoken encoder we cannot switch that off per segment;
# reject control spellings in data, including ones assembled across part boundaries.
_RESERVED = re.compile(r'<\|[A-Za-z0-9_]+\|>|</?(?:think|tool_call|tool_response)>|<tts_[a-z_]+>')
_ASSISTANT_OFF = '<|im_start|>assistant\n<think></think>'
_ASSISTANT_THINK = '<|im_start|>assistant\n<think>'
# Public effort names -> (native Qwen4 template tier, per-completion token cap).
# The model has no 'medium' template. Keep that client's budget distinct.
EFFORTS = {
    'off': ('off', 0), 'none': ('off', 0),
    'minimal': ('low', 2048), 'low': ('low', 2048),
    'medium': ('high', 8192), 'high': ('high', 16384),
    'xhigh': ('xhigh', 32768), 'max': ('xhigh', 32768),
}
MAX_OUTPUT_TOKENS = 64000
_IMAGE = [248053] + [248056] * 256 + [248054]


def reasoning_options(body, limit):
    """Resolve OpenAI and llama.cpp controls without changing the model defaults."""
    kwargs = body.get('chat_template_kwargs', {})
    if not isinstance(kwargs, dict) or kwargs.keys() - {
            'enable_thinking', 'reasoning_effort', 'preserve_thinking'}:
        raise ValueError('unsupported chat_template_kwargs')
    enabled = kwargs.get('enable_thinking', body.get('enable_thinking', True))
    preserve = kwargs.get('preserve_thinking', True)
    if type(enabled) is not bool or type(preserve) is not bool:
        raise ValueError('enable_thinking and preserve_thinking must be booleans')
    level = body.get('reasoning_effort', kwargs.get('reasoning_effort'))
    if level is None:
        level = 'high'
    if not isinstance(level, str) or level.strip().lower() not in EFFORTS:
        raise ValueError('invalid reasoning_effort, expected one of ' + ', '.join(EFFORTS))
    level = level.strip().lower() if enabled else 'off'
    _, default = EFFORTS[level]
    for key in ('reasoning_budget_tokens', 'thinking_budget_tokens'):
        if key in body and (type(body[key]) is not int or not -1 <= body[key] <= MAX_OUTPUT_TOKENS):
            raise ValueError(f'{key} must be an integer from -1 to {MAX_OUTPUT_TOKENS}')
    requested = body.get('reasoning_budget_tokens', body.get('thinking_budget_tokens', -1))
    budget = default if requested == -1 else requested
    # Always leave room for the generated close marker and one answer token.
    # A zero budget closes the block in the prompt, even for a one-token answer.
    return level, min(budget, max(0, limit - 2)) if default else 0, preserve


def _content_parts(role, content):
    if isinstance(content, str):
        parts = [content]
    elif isinstance(content, list) and content:
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError('content parts must be objects')
            if part.get('type') == 'text' and isinstance(part.get('text'), str):
                parts.append(part['text'])
            elif part.get('type') == 'image_url' and role == 'user':
                image = part.get('image_url')
                if (part.keys() - {'type', 'image_url'} or not isinstance(image, dict) or
                        image.keys() - {'url', 'detail'} or not isinstance(image.get('url'), str) or
                        image.get('detail', 'auto') != 'auto'):
                    raise ValueError('image_url requires a string url and optional detail=auto')
                parts.append(image)
            else:
                raise ValueError('expected a text part or a user image_url')
    else:
        raise ValueError('message content must be a string or a non-empty list of parts')

    text = ''.join(p for p in parts if isinstance(p, str))
    if role == 'tool':
        # Tool output may contain source code quoting chat control tokens.
        parts = [_RESERVED.sub(lambda m: '&lt;' + m[0][1:], text)]
    elif _RESERVED.search(text):
        raise ValueError('message content contains a reserved Qwen4 token')
    if re.search(r'[\ud800-\udfff]', text):
        raise ValueError('message content must be valid UTF-8')
    return parts


def _segments(messages, tools, effort, preserve_thinking):
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages must be a non-empty list')
    last_user = max((i for i, m in enumerate(messages)
                     if isinstance(m, dict) and m.get('role') == 'user'), default=-1)
    if tools:
        yield '<|im_start|>system\nReasoning effort is set to ' + effort + '.'
        yield '\n\n'
        yield from tool_prompt(tools)
        yield '<|im_end|>\n'
    else:
        yield '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n'
    pending = {}
    results = {}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError('each message must be an object')
        role = message.get('role')
        if role == 'developer':
            role = 'system'
        if role not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError('unknown message role')
        if any(message.get(k) for k in ('function_call', 'audio', 'refusal')):
            raise ValueError('legacy functions, audio and refusals are not supported')
        reasoning = message.get('reasoning_content')
        if reasoning is None:
            reasoning = message.get('reasoning')
        if reasoning is not None:
            if role != 'assistant' or not isinstance(reasoning, str):
                raise ValueError('reasoning_content must be assistant text')
            _content_parts(role, reasoning)
            if not preserve_thinking and index < last_user:
                reasoning = None
        calls = message.get('tool_calls') or []
        if not isinstance(calls, list) or (calls and role != 'assistant'):
            raise ValueError('tool_calls must be an array on an assistant message')
        content = message.get('content')
        parts = _content_parts(role, '' if calls and content is None else content)
        if role == 'tool':
            key = message.get('tool_call_id')
            if (not isinstance(key, str) or key not in pending or key in results
                    or message.get('name', pending[key]) != pending[key]):
                raise ValueError('tool result does not match an outstanding call')
            results[key] = parts
            if len(results) == len(pending):
                for call_id in pending:
                    yield '<|im_start|>tool\n'
                    yield from results[call_id]
                    yield '\n<|im_end|>\n'
                pending.clear()
                results.clear()
            continue
        if pending:
            raise ValueError('missing tool result')
        if role == 'assistant':
            # Strip only the outside of the entire reply, preserving BPE boundaries.
            for i in range(len(parts)):
                parts[i] = parts[i].lstrip()
                if parts[i]:
                    break
            for i in reversed(range(len(parts))):
                parts[i] = parts[i].rstrip()
                if parts[i]:
                    break
            # Previous assistant turns are always complete, even when the
            # caller omitted their reasoning or switched levels mid-chat.
            if reasoning:
                yield _ASSISTANT_THINK
                yield reasoning
                yield '</think>'
            else:
                yield _ASSISTANT_OFF
        else:
            yield f'<|im_start|>{role}\n'
        yield from parts
        for call in calls:
            key, name, body = history_call(call)
            if key in pending:
                raise ValueError('duplicate tool call id')
            pending[key] = name
            yield '<tool_call>\n'
            yield from _content_parts('assistant', body)
            yield '</tool_call>'
        yield '<|im_end|>\n'
    if pending:
        raise ValueError('missing tool result')
    yield _ASSISTANT_THINK if effort != 'off' else _ASSISTANT_OFF


class ChatPrompt:
    """Validated BPE segments. Only the server may opt into a visual placeholder."""

    def __init__(self, messages, *, allow_image=False, tools=(), effort='off', preserve_thinking=True):
        self.segments = []
        self.image_url = None
        for tool in tools:
            _content_parts('system', json.dumps(tool, ensure_ascii=False, allow_nan=False))
        if not isinstance(effort, str) or effort not in EFFORTS:
            raise ValueError('invalid reasoning_effort')
        for segment in _segments(messages, tools, EFFORTS[effort][0], preserve_thinking):
            if isinstance(segment, dict):
                if not allow_image:
                    raise ValueError('image input is disabled')
                if self.image_url is not None:
                    raise ValueError('only one image is supported per conversation')
                self.image_url = segment['url']
                segment = None  # Not representable by a user-supplied string.
            self.segments.append(segment)

    def encode(self, tok):
        ids, first_patch = [], None
        for segment in self.segments:
            if segment is None:
                first_patch = len(ids) + 1  # zero-based, just after vision_start
                ids.extend(_IMAGE)  # PLE still consumes the original placeholder IDs.
            elif segment:
                ids.extend(tok.encode(segment, add_special_tokens=False).ids)
        return ids, first_patch


def render_chat(messages) -> str:
    """Return the text-only non-thinking prompt, including the generation prefix."""
    return ''.join(ChatPrompt(messages).segments)


def encode_chat(tok, messages) -> list[int]:
    """Text-only compatibility wrapper, preserving data boundaries."""
    return ChatPrompt(messages).encode(tok)[0]


# Inverse GPT-2 ByteLevel alphabet. Non-printable bytes and soft hyphen
# are represented consecutively starting at U+0100, rather than literally.
_BYTE = {chr(b): b for b in range(256)}
for _i, _b in enumerate((*range(33), *range(127, 161), 173)):
    _BYTE[chr(256 + _i)] = _BYTE.pop(chr(_b))


class IncrementalDecoder:
    """Stream tok.decode(ids) without repeatedly decoding the growing prefix."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._special = {i for i, t in tokenizer.get_added_tokens_decoder().items() if t.special}
        self._utf8 = codecs.getincrementaldecoder('utf-8')(errors='replace')

    def push(self, token_id: int) -> str:
        if token_id in self._special:
            return ''
        token = self._tokenizer.id_to_token(token_id)
        if token is None:
            return ''
        try:
            raw = bytes(_BYTE[c] for c in token)
        except KeyError:
            # ByteLevel falls back to literal UTF-8 for the *whole* added token.
            raw = token.encode('utf-8')
        return self._utf8.decode(raw)

    def finish(self) -> str:
        """Flush a truncated trailing UTF-8 sequence just like batch decode."""
        return self._utf8.decode(b'', final=True)

    def discard_partial(self):
        """Do not carry an incomplete code point across a channel boundary."""
        self._utf8.reset()


class ReasoningBudget:
    """One cumulative budget per chat request. Only the scheduler advances it.

    The backend returns one uncommitted greedy prediction. Replacing that
    prediction before it becomes the next input matches a forced-token
    sampler without changing the KV or RNN state already committed.
    """

    def __init__(self, tok, budget, vocab, eos):
        controls = {item.content: i for i, item in tok.get_added_tokens_decoder().items()
                    if item.special}
        self.open = controls.get('<think>')
        self.close = controls.get('</think>')
        self.tool = controls.get('<tool_call>')
        if any(i is None or not 0 <= i < vocab or i in eos for i in (self.open, self.close)):
            raise ValueError('Qwen4 requires dedicated thinking markers')
        self.eos = eos
        self.budget = budget
        self.used = 0
        self.active = budget > 0  # <think> is already in the prompt
        self.decoder = IncrementalDecoder(tok)

    def accept(self, token, remaining):
        """Return the committed choice and either reasoning text or None for the normal path."""
        if not self.active:
            if token == self.open:
                # Never refill a request's budget on a subsequent block.
                self.active = True
                return token, ''
            return token, None

        if token == self.tool or token == self.close:
            # Qwen4 can go directly from thinking to a tool call.
            self.active = False
        elif self.used >= self.budget or remaining <= 2:
            token = self.close
            self.active = False
        elif token in self.eos:
            self.active = False
        else:
            self.used += 1
            return token, self.decoder.push(token)

        # A hard budget can cut a ByteLevel character in half. Keep the
        # completed characters and never move the remaining bytes into content.
        self.decoder.discard_partial()
        return token, '' if token == self.close else None
