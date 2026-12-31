"""Parse only complete Gemma function calls between actual control token IDs."""

import json
import re
import uuid

KEY = re.compile(r"[\w.:-]{1,128}")
FIELD = re.compile(r"[\w.-]{1,128}")
QUOTE = '<|"|>'


class Arguments:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def skip(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def eat(self, literal):
        self.skip()
        if self.text.startswith(literal, self.pos):
            self.pos += len(literal)
            return True
        return False

    def value(self, level=0):
        if level > 32:
            raise ValueError("too deeply nested")
        if self.eat(QUOTE):
            end = self.text.index(QUOTE, self.pos)
            s = self.text[self.pos : end]
            self.pos = end + len(QUOTE)
            return s
        if self.eat("{"):
            obj = {}
            if self.eat("}"):
                return obj
            while True:
                self.skip()
                name = FIELD.match(self.text, self.pos)
                if not name:
                    raise ValueError("expected key")
                self.pos = name.end()
                if name[0] in obj or not self.eat(":"):
                    raise ValueError("invalid field")
                obj[name[0]] = self.value(level + 1)
                if self.eat("}"):
                    return obj
                if not self.eat(","):
                    raise ValueError("expected separator")
        if self.eat("["):
            seq = []
            if self.eat("]"):
                return seq
            while True:
                seq.append(self.value(level + 1))
                if self.eat("]"):
                    return seq
                if not self.eat(","):
                    raise ValueError("expected separator")
        value, self.pos = json.JSONDecoder().raw_decode(self.text, self.pos)
        return value


def parse(text, tools):
    header = re.match(r"\s*call:([\w.:-]{1,128})\s*(?=\{)", text)
    if not header or header[1] not in tools:
        raise ValueError("unknown function")
    name = header[1]
    parser = Arguments(text[header.end() :])
    args = parser.value()
    parser.skip()
    if parser.pos != len(parser.text) or not isinstance(args, dict):
        raise ValueError("trailing data")
    schema = tools[name]
    if not set(schema.get("required", [])).issubset(args):
        raise ValueError("missing parameters")
    if schema.get("additionalProperties") is False and args.keys() - schema.get("properties", {}).keys():
        raise ValueError("unexpected parameters")
    data = json.dumps(args, ensure_ascii=False, allow_nan=False)
    data.encode("utf-8")
    return dict(id="call_" + uuid.uuid4().hex, type="function", function=dict(name=name, arguments=data))


class GemmaCalls:
    def __init__(self, tok, tools, parallel):
        self.defs = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
        self.parallel = parallel
        self.waiting = []

    def push(self, token, text):
        if token == 48 or self.waiting:
            self.waiting.append((token, text))
            return ""
        return text

    def finish(self, tail, reason):
        if not self.waiting:
            return tail, []
        calls = []
        buf = None
        try:
            if reason != "stop" or tail.strip():
                raise ValueError("truncated")
            for token, text in self.waiting:
                if token == 48 and buf is None:
                    buf = []
                elif token == 49 and buf is not None:
                    calls.append(parse("".join(buf), self.defs))
                    buf = None
                elif token in (48, 49) or (buf is None and text.strip()):
                    raise ValueError("invalid boundary")
                elif buf is not None:
                    buf.append(QUOTE if token == 52 else text)
            if buf is not None or not calls or (not self.parallel and len(calls) > 1):
                raise ValueError("bad call count")
            return "", calls
        except (ValueError, OverflowError, RecursionError):
            return "".join(
                {48: "<|tool_call>", 49: "<tool_call|>", 52: QUOTE}.get(t, s) for t, s in self.waiting
            ) + tail, []
