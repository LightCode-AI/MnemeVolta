"""Gemma 4 BPE, control tokens and text conversation framing from the checked GGUF."""

import codecs
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from gemma4_tools import KEY, GemmaCalls

BOS, EOS, TURN, END, CHANNEL, CLOSE = 2, 1, 105, 106, 100, 101
SPECIAL = {
    0,
    1,
    2,
    3,
    4,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    98,
    100,
    101,
    105,
    106,
    255999,
    256000,
    258880,
    258881,
    258882,
    258883,
    258884,
}


class Decoder:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.codec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, idx):
        if idx in SPECIAL:
            return ""
        if 238 <= idx < 494:
            return self.codec.decode(bytes([idx - 238]))
        return self.codec.decode(self.tok.vocab[idx].replace("▁", " ").encode())

    def finish(self):
        return self.codec.decode(b"", final=True)


class GemmaTokenizer:
    def __init__(self, path):
        from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

        meta = json.loads(Path(path).read_bytes())
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        template = meta["tokenizer.chat_template"]
        if (
            hashlib.sha256(template.encode()).hexdigest()
            != "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"
        ):
            raise ValueError("unexpected Gemma chat template")
        self.template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        ).from_string(template)
        self.vocab = meta["tokenizer.ggml.tokens"]
        self.control = {self.vocab[i]: i for i in SPECIAL}
        self.boundaries = re.compile("(" + "|".join(map(re.escape, self.control)) + ")")
        vocab = {s: n for n, s in enumerate(self.vocab)}
        if (
            meta["tokenizer.ggml.model"] != "gemma4"
            or len(vocab) != 262144
            or any(
                vocab.get(s) != i
                for i, s in [
                    (BOS, "<bos>"),
                    (EOS, "<eos>"),
                    (TURN, "<|turn>"),
                    (END, "<turn|>"),
                    (CHANNEL, "<|channel>"),
                    (CLOSE, "<channel|>"),
                ]
            )
        ):
            raise ValueError("incompatible Gemma 4 vocabulary")
        merges = [tuple(v.split(" ", 1)) for v in meta["tokenizer.ggml.merges"]]
        bpe = models.BPE(vocab, merges, byte_fallback=True, unk_token="<unk>", fuse_unk=True)
        self.bpe = Tokenizer(bpe)
        self.bpe.normalizer = normalizers.Replace(" ", "▁")
        self.bpe.pre_tokenizer = pre_tokenizers.Split(Regex(r"\n+"), behavior="isolated")

    def text(self, s):
        if not isinstance(s, str):
            raise ValueError("expected text")
        s.encode("utf-8")
        ids = self.bpe.encode(s, add_special_tokens=False).ids
        if any(i in SPECIAL for i in ids):
            raise ValueError("reserved Gemma token in data")
        return ids

    def encode(self, s, add_special_tokens=False):
        return SimpleNamespace(ids=[BOS] + self.text(s))

    def decode(self, ids):
        decoder = Decoder(self)
        return "".join(decoder.push(i) for i in ids) + decoder.finish()

    def stream_decoder(self):
        return Decoder(self)


class GemmaBudget:
    def __init__(self, tok, budget, active_vocab, eos):
        self.tok, self.budget, self.used = tok, budget, 0
        self.active = False
        self.header = False
        self.eos = eos
        self.decoder = Decoder(tok)

    def accept(self, token, remaining):
        if not self.active:
            if token == CHANNEL:
                self.active = self.header = True
                return token, ""
            return token, None
        if token in self.eos or token in (CLOSE, 48):
            self.active = self.header = False
            self.decoder = Decoder(self.tok)
            return token, None if token == 48 else ""
        if self.used >= self.budget or remaining <= 2:
            self.active = self.header = False
            return CLOSE, ""
        self.used += 1
        piece = self.decoder.push(token)
        if self.header:
            if "\n" not in piece:
                return token, ""
            self.header = False
            piece = piece.split("\n", 1)[1]
        return token, piece


class GemmaPrompt:
    budget_class = GemmaBudget
    tool_class = GemmaCalls
    image_url = None
    image_side = 768

    @staticmethod
    def configure(body):
        kwargs = body.get("chat_template_kwargs", {})
        if not isinstance(kwargs, dict):
            return  # The shared request parser reports the invalid option.
        if (
            "enable_thinking" not in body
            and "enable_thinking" not in kwargs
            and body.get("reasoning_effort") is None
            and kwargs.get("reasoning_effort") is None
            and not any(
                type(body.get(k)) is int and body[k] > 0
                for k in ("reasoning_budget_tokens", "thinking_budget_tokens")
            )
        ):
            body["reasoning_effort"] = "off"

    def __init__(self, messages, *, tools=(), effort="off", allow_image=False, preserve_thinking=True):
        self.tools = tools
        self.thinking = effort not in ("off", "none", None)
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected nonempty messages")
        self.turns = []
        pending = {}
        for m in messages:
            if not isinstance(m, dict) or m.get("function_call"):
                raise ValueError("expected a Gemma turn")
            role = m.get("role")
            if role not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError("unsupported Gemma role")
            turn = dict(role=role)
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if reasoning is not None:
                if role != "assistant" or not isinstance(reasoning, str):
                    raise ValueError("invalid reasoning history")
                if preserve_thinking:
                    turn["reasoning_content"] = reasoning
            if role == "tool":
                key = m.get("tool_call_id")
                if (
                    not isinstance(key, str)
                    or key not in pending
                    or m.get("name", pending[key]) != pending[key]
                ):
                    raise ValueError("unmatched tool response")
                turn.update(name=pending.pop(key), tool_call_id=key)
            elif pending:
                raise ValueError("missing tool result")
            calls = m.get("tool_calls") or []
            if not isinstance(calls, list) or (calls and role != "assistant"):
                raise ValueError("expected assistant calls")
            for item in calls:
                if (
                    not isinstance(item, dict)
                    or item.get("type", "function") != "function"
                    or not isinstance(item.get("function"), dict)
                ):
                    raise ValueError("bad call")
                fn = item["function"]
                name, cid = fn.get("name"), item.get("id")
                if (
                    not isinstance(name, str)
                    or not KEY.fullmatch(name)
                    or not isinstance(cid, str)
                    or not cid
                    or cid in pending
                ):
                    raise ValueError("invalid function identity")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("expected object arguments")
                turn.setdefault("tool_calls", []).append(
                    dict(id=cid, type="function", function=dict(name=name, arguments=args))
                )
                pending[cid] = name
            content = m.get("content")
            if content is None and calls:
                content = ""
            if isinstance(content, str):
                content = [dict(type="text", text=content)]
            if not isinstance(content, list) or not content:
                raise ValueError("empty Gemma message")
            segments = [""]
            for item in content:
                if not isinstance(item, dict):
                    raise ValueError("expected typed content")
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    segments[-1] += item["text"]
                    continue
                image = item.get("image_url")
                if (
                    not allow_image
                    or role != "user"
                    or self.image_url is not None
                    or item.get("type") != "image_url"
                    or not isinstance(image, dict)
                    or not isinstance(image.get("url"), str)
                    or image.get("detail", "auto") != "auto"
                ):
                    raise ValueError("only one user image is supported when vision is enabled")
                self.image_url = image["url"]
                segments.extend([None, ""])
            turn["content"] = (
                segments[0]
                if len(segments) == 1
                else [dict(type="image") if x is None else dict(type="text", text=x) for x in segments]
            )
            self.turns.append(turn)
        if pending:
            raise ValueError("missing tool result")

    def encode(self, tok):
        # Never evaluate an unverified external template or treat data as protocol.
        data = json.dumps([self.turns, self.tools], ensure_ascii=False, allow_nan=False)
        if tok.boundaries.search(data.replace('\\"', '"')):
            raise ValueError("reserved control token in Gemma input")
        try:
            rendered = tok.template.render(
                messages=self.turns,
                tools=self.tools or None,
                bos_token="<bos>",
                enable_thinking=self.thinking,
                add_generation_prompt=True,
            )
        except Exception as exc:
            raise ValueError("invalid Gemma message or function declaration") from exc
        ids = []
        first = None
        for text in tok.boundaries.split(rendered):
            if text == "<|image|>":
                ids.append(255999)
                first = len(ids)
                ids.extend([258880] * 256)
                ids.append(258882)
            elif text in tok.control:
                ids.append(tok.control[text])
            elif text:
                ids.extend(tok.text(text))
        return ids, first
