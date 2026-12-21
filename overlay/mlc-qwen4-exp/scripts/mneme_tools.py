"""OpenAI function declarations, Qwen4 tool syntax and client-side call results.

No call is executed by the inference service. Only real tokenizer control IDs
can start a tool call. Wait for a complete, well-formed turn before emitting it.
"""
import json
import re
import uuid

_NAME = re.compile(r'[\w.:-]{1,128}')
_FUNCTION = re.compile(r'\s*<function=([\w.:-]{1,128})>\r?\n')
_PARAM = re.compile(r'<parameter=([\w.:-]{1,128})>\r?\n')
_END = re.compile(r'\r?\n</parameter>\r?\n')


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError('invalid function or argument name')
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def declarations(body):
    tools = body.get('tools', [])
    if not isinstance(tools, list) or len(tools) > 256:
        raise ValueError('tools must be an array of up to 256 functions')
    seen = set()
    for item in tools:
        if (not isinstance(item, dict) or item.get('type') != 'function'
                or not isinstance(item.get('function'), dict)):
            raise ValueError('expected a function tool')
        fn = item['function']
        name = _name(fn.get('name'))
        params = fn.get('parameters', {})
        if (name in seen or not isinstance(params, dict) or params.get('type', 'object') != 'object'
                or not isinstance(params.get('properties', {}), dict)
                or not isinstance(params.get('required', []), list)
                or not all(isinstance(k, str) for k in params.get('required', []))
                or not isinstance(fn.get('description', ''), str)
                or fn.get('strict', False) is not False):
            raise ValueError('expected distinct function names and non-strict object schemas')
        seen.add(name)
    choice = body.get('tool_choice', 'auto')
    if choice not in ('auto', 'none'):
        raise ValueError('tool_choice must be auto or none')
    if not isinstance(body.get('parallel_tool_calls', True), bool):
        raise ValueError('parallel_tool_calls must be a boolean')
    return tools if choice == 'auto' else []


def tool_prompt(tools):
    yield ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
           'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
    for tool in tools:
        yield _json(tool)
        yield '\n'
    yield '</tools>\n\nIf you choose to call a function, use exactly this format:\n'
    yield '<tool_call>\n'
    yield ('<function={function-name}>\n<parameter={parameter-name}>\n'
           '{parameter-value}\n</parameter>\n</function>\n')
    yield '</tool_call>'


def history_call(call):
    if (not isinstance(call, dict) or call.get('type') != 'function'
            or not isinstance(call.get('function'), dict)
            or not isinstance(call.get('id'), str) or not call['id']):
        raise ValueError('invalid assistant tool call')
    fn = call['function']
    name = _name(fn.get('name'))
    args = fn.get('arguments', {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError('tool arguments must be a JSON object')
    parts = [f'<function={name}>\n']
    for key, value in args.items():
        text = value if isinstance(value, str) else _json(value)
        parts.append(f'<parameter={_name(key)}>\n{text}\n</parameter>\n')
    return call['id'], name, ''.join(parts) + '</function>\n'


def _argument(text, schema):
    kind = schema.get('type') if isinstance(schema, dict) else None
    if kind not in ('number', 'integer', 'boolean', 'array', 'object', 'null'):
        return text
    value = json.loads(text)
    types = {'number': (int, float), 'integer': (int,), 'boolean': (bool,),
             'array': (list,), 'object': (dict,), 'null': (type(None),)}
    if type(value) not in types[kind]:
        raise ValueError('wrong argument type')
    return value


def parse_call(body, definitions):
    match = _FUNCTION.match(body)
    if not match or match[1] not in definitions:
        raise ValueError('unknown tool')
    name, pos = match[1], match.end()
    schema = definitions[name]
    props = schema.get('properties', {})
    args = {}
    while param := _PARAM.match(body, pos):
        key = param[1]
        end = _END.search(body, param.end())
        if (not end or key in args or
                (schema.get('additionalProperties') is False and key not in props)):
            raise ValueError('invalid parameter')
        args[key] = _argument(body[param.end():end.start()], props.get(key))
        pos = end.end()
    if body[pos:].strip() != '</function>' or not set(schema.get('required', [])).issubset(args):
        raise ValueError('incomplete function')
    return {'id': 'call_' + uuid.uuid4().hex, 'type': 'function',
            'function': {'name': name, 'arguments': _json(args)}}


class ToolOutput:
    def __init__(self, tok, tools, parallel):
        self.definitions = {t['function']['name']: t['function'].get('parameters', {}) for t in tools}
        self.parallel = parallel
        self.markers = {i: t.content for i, t in tok.get_added_tokens_decoder().items()
                        if t.special and t.content in ('<tool_call>', '</tool_call>')}
        self.pending = []

    def push(self, token, text):
        if token in self.markers or self.pending:
            self.pending.append((self.markers.get(token), text))
            return ''
        return text

    def finish(self, tail, reason):
        if not self.pending:
            return tail, []
        calls, body = [], None
        try:
            if reason != 'stop' or tail.strip():
                raise ValueError('incomplete turn')
            for tag, text in self.pending:
                if tag == '<tool_call>' and body is None:
                    body = []
                elif tag == '</tool_call>' and body is not None:
                    calls.append(parse_call(''.join(body), self.definitions))
                    body = None
                elif tag or (body is None and text.strip()):
                    raise ValueError('malformed call boundary')
                elif body is not None:
                    body.append(text)
            if body is not None or not calls or (not self.parallel and len(calls) > 1):
                raise ValueError('unexpected calls')
            return '', calls
        except (ValueError, RecursionError, OverflowError):
            # Malformed or truncated output is text, never an executable partial call.
            return ''.join(tag or text for tag, text in self.pending) + tail, []
