"""Qwen4 chat (reasoning_effort='off') and ByteLevel streaming.

Protocol: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py
Encode each segment separately: joining text before BPE can merge tokens
across the role newline or adjacent text parts. No remote code is needed.
"""

import codecs
import re


# The compat tokenizer recognizes added tokens even with add_special_tokens=False.
# Unlike the reference tiktoken encoder we cannot switch that off per segment;
# reject control spellings in data, including ones assembled across part boundaries.
_RESERVED = re.compile(r'<\|[A-Za-z0-9_]+\|>|</?(?:think|tool_call|tool_response)>|<tts_[a-z_]+>')
_ASSISTANT = '<|im_start|>assistant\n<think></think>'
_IMAGE = [248053] + [248056] * 256 + [248054]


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
    if _RESERVED.search(text):
        raise ValueError('message content contains a reserved Qwen4 token')
    if re.search(r'[\ud800-\udfff]', text):
        raise ValueError('message content must be valid UTF-8')
    return parts


def _segments(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages must be a non-empty list')
    yield '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError('each message must be an object')
        role = message.get('role')
        if role not in ('system', 'user', 'assistant'):
            raise ValueError('message role must be system, user or assistant')
        if any(message.get(k) for k in ('tool_calls', 'function_call', 'reasoning',
                                        'reasoning_content', 'audio', 'refusal')):
            raise ValueError('tools, audio and reasoning are not supported')
        parts = _content_parts(role, message.get('content'))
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
            yield _ASSISTANT
        else:
            yield f'<|im_start|>{role}\n'
        yield from parts
        yield '<|im_end|>\n'
    yield _ASSISTANT


class ChatPrompt:
    """Validated BPE segments. Only the server may opt into a visual placeholder."""

    def __init__(self, messages, *, allow_image=False):
        self.segments = []
        self.image_url = None
        for segment in _segments(messages):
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
