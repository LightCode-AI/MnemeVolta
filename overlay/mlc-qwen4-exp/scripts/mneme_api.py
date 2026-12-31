"""OpenAI compatibility with optional single-image chat, chunked prefill and paired decode."""

from dataclasses import dataclass, field
import hmac
from http.server import BaseHTTPRequestHandler
import json
from queue import Empty, Full, Queue
import select
import socket
from threading import BoundedSemaphore, Event
import time
import uuid

from mneme_chat import (ChatPrompt, IncrementalDecoder, MAX_OUTPUT_TOKENS,
                        ReasoningBudget, reasoning_options)
from mneme_tools import ToolOutput, declarations
from mneme_image import decode_image


CHAT = '/v1/chat/completions'
TEXT = '/v1/completions'
NATIVE = '/completion'
MAX_BODY = 16 * 2**20


def validate_key(key):
    if key is not None and not (1 <= len(key) <= 512 and all('!' <= c <= '~' for c in key)):
        raise ValueError('QV_API_KEY must contain 1-512 visible ASCII characters without spaces')
    return key


@dataclass
class Request:
    prompt: object = field(repr=False)  # Chat messages or a raw string.
    limit: int
    chat: bool = False
    stream: bool = False
    include_usage: bool = False
    events: Queue = field(default_factory=lambda: Queue(128), repr=False)
    cancelled: Event = field(default_factory=Event, repr=False)
    ids: list = field(default_factory=list, repr=False)
    generated: list = field(default_factory=list, repr=False)
    offset: int = 0
    decoder: object = field(default=None, repr=False)
    anchor: int = None
    overflow: bool = False
    rgb: bytes = field(default=None, repr=False)
    first_patch: int = None
    tools: list = field(default_factory=list, repr=False)
    parallel: bool = True
    effort: str = 'off'
    reasoning_budget: int = 0
    preserve_thinking: bool = True
    reasoning: object = field(default=None, repr=False)
    reasoning_text: list = field(default_factory=list, repr=False)
    answer_ids: list = field(default_factory=list, repr=False)
    tool_output: object = field(default=None, repr=False)

    def accept(self, token):
        """Select the next input before either slot can enter the next decode."""
        thought = None
        if self.reasoning is not None:
            token, thought = self.reasoning.accept(token, self.limit - len(self.generated))
        self.generated.append(token)
        if self.stream:
            # Integer events are answer/tool tokens, strings are decoded reasoning.
            if thought is None:
                self.publish(token)
            elif thought:
                self.publish(thought)
        elif self.chat:
            if thought is None:
                self.answer_ids.append(token)
            elif thought:
                self.reasoning_text.append(thought)
        return token

    def decode_piece(self, token):
        text = self.decoder.push(token)
        return self.tool_output.push(token, text) if self.tool_output else text

    def finish_output(self, reason):
        tail = self.decoder.finish()
        return self.tool_output.finish(tail, reason) if self.tool_output else (tail, [])

    def prepare_chat(self, allow_image, decoders=None, prompt_type=ChatPrompt):
        prompt = prompt_type(self.prompt, allow_image=allow_image, tools=self.tools,
                            effort=self.effort if self.reasoning_budget else 'off',
                            preserve_thinking=self.preserve_thinking)
        if prompt.image_url is not None:
            # HTTP threads do CPU work before admission, never on a TP worker.
            # Direct scheduler callers are already serialized.
            if decoders is not None and not decoders.acquire(blocking=False):
                raise Full
            try:
                side = getattr(prompt, 'image_side', None)
                self.rgb = (decode_image(prompt.image_url, side=side) if side is not None
                            else decode_image(prompt.image_url))
            finally:
                if decoders is not None:
                    decoders.release()
            prompt.image_url = None  # Do not retain the large data URL while queued.
        self.prompt = prompt

    def publish(self, event):
        # An unresponsive socket must not hold either GPU or the other slot.
        try:
            self.events.put_nowait(event)
        except Full:
            self.overflow = True
            self.cancelled.set()


def parse_request(path, body, model):
    if not isinstance(body, dict):
        raise ValueError('request must be a JSON object')
    chat = path == CHAT
    if path != NATIVE:
        if not isinstance(body.get('model'), str):
            raise ValueError('model is required')
        if body['model'] != model:
            raise LookupError('model not found')
        allowed = {'model', 'max_tokens', 'stream', 'stream_options', 'user', 'n', 'temperature',
                   'top_p', 'frequency_penalty', 'presence_penalty'}
        allowed.update({'messages', 'max_completion_tokens', 'reasoning_effort', 'enable_thinking',
                        'reasoning_budget_tokens', 'thinking_budget_tokens', 'chat_template_kwargs', 'store',
                        'tools', 'tool_choice', 'parallel_tool_calls'} if chat else {'prompt'})
        if body.keys() - allowed:
            unknown = sorted(body.keys() - allowed)
            raise ValueError('unsupported field: ' + ', '.join(unknown)[:128])
        if body.get('store', False) is not False:
            raise ValueError('only store=false is supported')
        if 'user' in body and not isinstance(body['user'], str):
            raise ValueError('user must be a string')
        if 'max_tokens' in body and 'max_completion_tokens' in body:
            raise ValueError('choose one token limit')
        if type(body.get('n', 1)) is not int or body.get('n', 1) != 1:
            raise ValueError('only n=1 is supported')
        for key, expected in (('temperature', 0), ('top_p', 1), ('frequency_penalty', 0),
                              ('presence_penalty', 0)):
            value = body.get(key, expected)
            if type(value) not in (int, float) or value != expected:
                raise ValueError(f'greedy decoding requires {key}={expected}')
    limit = body.get('max_tokens', body.get('max_completion_tokens', 128) if chat else 128)
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT_TOKENS:
        raise ValueError(f'token limit must be an integer from 1 to {MAX_OUTPUT_TOKENS}')
    stream = body.get('stream', False) if path != NATIVE else False
    if type(stream) is not bool:
        raise ValueError('stream must be a boolean')
    options = body.get('stream_options', {}) if path != NATIVE else {}
    if (not isinstance(options, dict) or options.keys() - {'include_usage'} or
            type(options.get('include_usage', False)) is not bool or
            (path != NATIVE and 'stream_options' in body and not stream)):
        raise ValueError('stream_options.include_usage requires stream=true and a boolean')
    prompt = body.get('messages' if chat else 'prompt')
    if chat:
        if not isinstance(prompt, list) or not prompt:
            raise ValueError('messages must be a nonempty array')
    elif not isinstance(prompt, str) or not prompt:
        raise ValueError('prompt must be a nonempty string')
    effort, budget, preserve = reasoning_options(body, limit) if chat else ('off', 0, True)
    return Request(prompt, limit, chat, stream, options.get('include_usage', False),
                   tools=declarations(body) if chat else [],
                   parallel=body.get('parallel_tool_calls', True), effort=effort,
                   reasoning_budget=budget, preserve_thinking=preserve)


def schedule(target, tok, eos, pending, runtime_greedy=True, cache=None, vision=None,
             prompt_type=ChatPrompt):
    """This thread owns all slots. Advance one chunk or token per turn."""
    active = [None] * len(target.slots)
    stopping = False
    try:
        while not stopping or any(active):
            # Never wait to fill a batch. Restore and final prefill publish
            # their anchors before the next decode. A forced token must be
            # applied before the engine can commit any further draft rows.
            batch_tokens = {}
            if runtime_greedy and getattr(target, 'optimized', False):
                ready = [i for i, req in enumerate(active)
                         if req is not None and not req.cancelled.is_set() and req.generated
                         and req.anchor is None and req.offset == len(req.ids) and len(req.generated)<req.limit]
                draft = getattr(target, 'proposal_count', 0)
                if (draft and ready and all(active[i].limit-len(active[i].generated)>draft
                                            and not active[i].reasoning_budget
                                            and not getattr(active[i].reasoning, 'active', False)
                                            and target.slots[i].length + draft + 1 <=
                                            getattr(target, 'draft_limit', target.context)
                                            for i in ready)):
                    verified = target.speculate([target.slots[i] for i in ready],
                                                [active[i].generated[-1] for i in ready], draft)
                    batch_tokens = dict(zip(ready, verified, strict=True))
                elif len(ready) == len(active) == 2 and hasattr(target, 'greedy_pair'):
                    batch_tokens = dict(enumerate(target.greedy_pair([req.generated[-1] for req in active])))
                elif len(ready) >= 2 and hasattr(target, 'greedy_batch'):
                    tokens = target.greedy_batch([target.slots[i] for i in ready],
                                                 [active[i].generated[-1] for i in ready])
                    batch_tokens = dict(zip(ready, tokens, strict=True))
            for i, slot in enumerate(target.slots):
                req = active[i]
                if req is None:
                    if stopping:
                        continue
                    try:
                        req = pending.get(block=i == 0 and not any(active))
                    except Empty:
                        continue
                    if req is None:
                        stopping = True
                        continue
                    if req.cancelled.is_set():
                        continue
                    active[i] = req
                    try:
                        if req.chat:
                            enabled = runtime_greedy and vision is not None
                            if not isinstance(req.prompt, prompt_type):
                                req.prepare_chat(enabled, prompt_type=prompt_type)
                            req.ids, req.first_patch = req.prompt.encode(tok)
                            budget_type = getattr(prompt_type, 'budget_class', ReasoningBudget)
                            req.reasoning = budget_type(tok, req.reasoning_budget, target.active_vocab, eos)
                            if req.first_patch is not None and (not enabled or req.rgb is None):
                                raise ValueError('image input is disabled')
                        else:
                            req.ids = tok.encode(req.prompt, add_special_tokens=False).ids
                        if (not req.ids or len(req.ids) + req.limit - 1 > target.context or
                                any(t < 0 or t >= target.active_vocab for t in req.ids)):
                            raise ValueError('invalid context length')
                    except (ValueError, TypeError, OverflowError):
                        req.publish(ValueError('invalid conversation, image or context length'))
                        active[i] = None
                        continue
                    if req.stream or req.tools:
                        req.decoder = tok.stream_decoder() if hasattr(tok, 'stream_decoder') else IncrementalDecoder(tok)
                    if req.tools:
                        req.tool_output = getattr(prompt_type, 'tool_class', ToolOutput)(tok, req.tools, req.parallel)
                    # Token-only keys cannot identify an image. Bypass both
                    # prefix restore and every checkpoint, even for text chunks.
                    if req.first_patch is not None and not req.cancelled.is_set():
                        try:
                            features = vision.encode(req.rgb)
                            if not req.cancelled.is_set():
                                target.bind_image(slot, req.first_patch, features)
                            del features
                        except Exception as exc:
                            target.reset(slot)
                            if isinstance(exc, (ValueError, TypeError, OverflowError)):
                                req.publish(ValueError('invalid image input'))
                            else:
                                req.publish(RuntimeError('image backend unavailable'))
                            active[i] = None
                            continue
                        finally:
                            req.rgb = None
                    elif cache is not None and not req.cancelled.is_set():
                        req.offset, req.anchor = cache.restore(slot, req.ids)
                if req.cancelled.is_set():
                    target.reset(slot)
                    active[i] = None
                    continue
                if i in batch_tokens:
                    token = batch_tokens[i]
                elif req.anchor is not None:
                    # A complete prompt hit already includes the first prediction.
                    # Feed it back only on the next decode step, exactly as on a miss.
                    token, req.anchor = req.anchor, None
                else:
                    prefill = req.offset < len(req.ids)
                    end = req.offset + target.chunk
                    if (prefill and req.first_patch is not None and req.offset < req.first_patch < end
                            and req.first_patch + getattr(target, 'image_block', 0) > end):
                        end = req.first_patch
                    ids = (req.ids[req.offset:end] if prefill else
                           [req.generated[-1]])
                    mode = 'prefill' if prefill else 'decode'
                    if runtime_greedy:
                        token = target.greedy(slot, ids, mode)
                    else:
                        token = int(target.forward(slot, ids, mode).logits[-1].argmax())
                    if prefill:
                        req.offset += len(ids)
                        remaining = len(req.ids) - req.offset
                        # Keep at most two checkpoints per prompt: its last full
                        # chunk for extensions, plus its exact final state.
                        if (cache is not None and req.first_patch is None and
                                remaining < target.chunk and not req.cancelled.is_set()):
                            cache.save(slot, req.ids, req.offset, token)
                        if remaining:
                            continue
                # Save the original prompt anchor above. A later cache hit
                # may use a different budget with the same native template.
                predictions = token if isinstance(token, list) else (token,)
                for prediction in predictions:
                    token = req.accept(prediction)
                    if token in eos or len(req.generated) >= req.limit:
                        break
                if token not in eos and len(req.generated) < req.limit:
                    continue
                finish = 'stop' if token in eos else 'length'
                result = {'slot': i, 'finish_reason': finish, 'prompt_tokens': len(req.ids),
                          'completion_tokens': len(req.generated)}
                if req.chat:
                    result['reasoning_tokens'] = req.reasoning.used
                if not req.stream:
                    visible = req.answer_ids if req.chat else req.generated
                    result.update(text=tok.decode(visible), token_ids=visible)
                    if req.reasoning_text:
                        result['reasoning_content'] = ''.join(req.reasoning_text)
                target.reset(slot)
                active[i] = None
                req.publish(result)
    finally:
        # A failed append is not recoverable. Wake readers; let the owner tear down TP.
        for req in active:
            if req is not None:
                req.publish(RuntimeError('backend stopped'))
        while True:
            try:
                req = pending.get_nowait()
            except Empty:
                break
            if req is not None:
                req.publish(RuntimeError('backend stopped'))


def usage(result):
    p, c = result['prompt_tokens'], result['completion_tokens']
    totals = {'prompt_tokens': p, 'completion_tokens': c, 'total_tokens': p + c}
    if 'reasoning_tokens' in result:
        totals['completion_tokens_details'] = {'reasoning_tokens': result['reasoning_tokens']}
    return totals


def envelope(req, model):
    kind = ('chat.completion.chunk' if req.stream else 'chat.completion') if req.chat else 'text_completion'
    return {'id': ('chatcmpl-' if req.chat else 'cmpl-') + uuid.uuid4().hex,
            'object': kind, 'created': int(time.time()), 'model': model}


def choice(req, text=None, finish=None, role=False, calls=None, reasoning=None):
    value = {'index': 0, 'finish_reason': finish, 'logprobs': None}
    if req.chat:
        message = {'role': 'assistant'} if role or not req.stream else {}
        if text is not None:
            message['content'] = text
        if reasoning:
            message['reasoning_content'] = reasoning
        if calls:
            message['tool_calls'] = calls
            if not req.stream and not text:
                message['content'] = None
        value['delta' if req.stream else 'message'] = message
    else:
        value['text'] = text or ''
    return value


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def make_handler(pending, ready, worker, api_key=None, cache_stats=None, prompt_type=ChatPrompt):
    key = validate_key(api_key)
    created = int(time.time())
    decoders = BoundedSemaphore(2)

    class Handler(BaseHTTPRequestHandler):
        # One response per connection. HTTP/1.0 close framing works for SSE too.
        timeout = 30
        disable_nagle_algorithm = True
        streaming = False

        def log_request(self, *args, **kwargs):
            pass  # Never log query strings, content or credentials.

        def reply(self, status, data):
            body = encode(data)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            if status == 401:
                self.send_header('WWW-Authenticate', 'Bearer')
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, msg):
            category = {401: 'authentication_error', 429: 'rate_limit_error', 503: 'server_error'}
            error = {'message': msg, 'type': category.get(status, 'invalid_request_error'),
                     'param': None, 'code': 'model_not_found' if msg == 'model not found' else None}
            if self.streaming:
                self.event({'error': error})
            else:
                self.reply(status, {'error': error if self.path.startswith('/v1/') else msg})

        def authorized(self):
            if key is None:
                return True
            values = self.headers.get_all('Authorization', [])
            if len(values) == 1:
                scheme, _, token = values[0].partition(' ')
                if scheme.lower() == 'bearer' and token.isascii() and hmac.compare_digest(key, token):
                    return True
            self.error(401, 'invalid API key')
            return False

        def available(self):
            if ready.done() and ready.exception() is None and worker.is_alive():
                return True
            self.error(503, 'model not ready')
            return False

        def do_GET(self):
            try:
                if self.path == '/health':
                    if self.available():
                        info = ready.result().copy()
                        if cache_stats is not None:
                            info['context_cache'] = cache_stats()
                        self.reply(200, info)
                elif self.authorized():
                    if self.path != '/v1/models':
                        self.error(404, 'not found')
                    elif self.available():
                        self.reply(200, {'object': 'list', 'data': [{'id': ready.result()['model'],
                                    'object': 'model', 'created': created, 'owned_by': 'mnemevolta'}]})
            except OSError:
                pass

        def event(self, data):
            self.wfile.write(b'data: ' + encode(data) + b'\n\n')

        def next_event(self, req):
            while not req.overflow:
                try:
                    event = req.events.get(timeout=0.15)
                except Empty:
                    if not worker.is_alive():
                        raise RuntimeError('backend stopped')
                    if select.select([self.connection], [], [], 0)[0]:
                        if not self.connection.recv(1, socket.MSG_PEEK):
                            raise ConnectionAbortedError()
                    continue
                if isinstance(event, Exception):
                    raise event
                return event
            raise RuntimeError('stream consumer too slow')

        def stream_result(self, req, meta, event):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache, no-transform')
            self.send_header('X-Accel-Buffering', 'no')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.streaming = True
            if req.include_usage:
                meta['usage'] = None

            def emit(**kwargs):
                self.event({**meta, 'choices': [choice(req, **kwargs)]})

            if req.chat:
                emit(role=True)
            while isinstance(event, (int, str)):
                if isinstance(event, str):
                    emit(reasoning=event)
                else:
                    text = req.decode_piece(event)
                    if text:
                        emit(text=text)
                event = self.next_event(req)
            tail, calls = req.finish_output(event['finish_reason'])
            if tail:
                emit(text=tail)
            for i, call in enumerate(calls):
                emit(calls=[{'index': i, **call}])
            emit(finish='tool_calls' if calls else event['finish_reason'])
            if req.include_usage:
                self.event({**meta, 'choices': [], 'usage': usage(event)})
            self.wfile.write(b'data: [DONE]\n\n')

        def do_POST(self):
            req = None
            try:
                if not self.authorized():
                    return
                if self.path not in (NATIVE, CHAT, TEXT):
                    return self.error(404, 'not found')
                if not self.available():
                    return
                lengths = self.headers.get_all('Content-Length', [])
                if 'Transfer-Encoding' in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
                    return self.error(400, 'expected one Content-Length')
                size = int(lengths[0])
                if not 0 < size <= MAX_BODY:
                    return self.error(400, 'invalid request size')
                raw = self.rfile.read(size)
                if len(raw) != size:
                    return self.error(400, 'incomplete request')
                info = ready.result()
                model = info['model']
                body = json.loads(raw.decode('utf-8'))
                if (self.path in (CHAT, TEXT) and isinstance(body, dict)
                        and isinstance(body.get('model'), str)
                        and body['model'] in info.get('model_aliases', ())):
                    body['model'] = model
                if self.path == CHAT and isinstance(body, dict) and hasattr(prompt_type, 'configure'):
                    prompt_type.configure(body)
                req = parse_request(self.path, body, model)
                del body
                del raw
                if req.chat:
                    req.prepare_chat(info.get('vision', False) and info.get('runtime_greedy', False),
                                     decoders, prompt_type)
                pending.put_nowait(req)
                first = self.next_event(req)
                if self.path == NATIVE:
                    return self.reply(200, first)
                meta = envelope(req, model)
                if req.stream:
                    return self.stream_result(req, meta, first)
                text, reason, calls = first['text'], first['finish_reason'], []
                if req.tools:
                    text = ''.join(req.decode_piece(t) for t in first['token_ids'])
                    tail, calls = req.finish_output(reason)
                    text += tail
                item = choice(req, text, 'tool_calls' if calls else reason, calls=calls,
                              reasoning=first.get('reasoning_content'))
                self.reply(200, {**meta, 'choices': [item], 'usage': usage(first)})
            except Full:
                self.error(429, 'queue is full')
            except (UnicodeError, json.JSONDecodeError, RecursionError):
                self.error(400, 'invalid UTF-8 JSON')
            except ValueError as exc:
                self.error(400, str(exc))
            except LookupError:
                self.error(404, 'model not found')
            except RuntimeError as exc:
                self.error(503, str(exc))
            except OSError:
                pass
            finally:
                if req is not None:
                    req.cancelled.set()

    return Handler
