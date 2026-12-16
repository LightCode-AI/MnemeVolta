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

from mneme_chat import ChatPrompt, IncrementalDecoder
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
    model: str = None  # Carry the server's template choice through either admission path.

    def prepare_chat(self, allow_image, decoders=None):
        prompt = ChatPrompt(self.prompt, allow_image=allow_image, model=self.model)
        if prompt.image_url is not None:
            # HTTP threads do CPU work before admission, never on a TP worker.
            # Direct scheduler callers are already serialized.
            if decoders is not None and not decoders.acquire(blocking=False):
                raise Full
            try:
                self.rgb = decode_image(prompt.image_url)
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
        allowed.update({'messages', 'max_completion_tokens', 'reasoning_effort'} if chat else {'prompt'})
        if body.keys() - allowed:
            raise ValueError('unsupported field; only greedy decoding is supported')
        if 'user' in body and not isinstance(body['user'], str):
            raise ValueError('user must be a string')
        if 'max_tokens' in body and 'max_completion_tokens' in body:
            raise ValueError('choose one token limit')
        if body.get('reasoning_effort', 'off') != 'off':
            raise ValueError('only reasoning_effort=off is supported')
        if type(body.get('n', 1)) is not int or body.get('n', 1) != 1:
            raise ValueError('only n=1 is supported')
        for key, expected in (('temperature', 0), ('top_p', 1), ('frequency_penalty', 0),
                              ('presence_penalty', 0)):
            value = body.get(key, expected)
            if type(value) not in (int, float) or value != expected:
                raise ValueError(f'greedy decoding requires {key}={expected}')
    limit = body.get('max_tokens', body.get('max_completion_tokens', 128) if chat else 128)
    if type(limit) is not int or not 1 <= limit <= 4096:
        raise ValueError('token limit must be an integer from 1 to 4096')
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
    return Request(prompt, limit, chat, stream, options.get('include_usage', False), model=model)


def schedule(target, tok, eos, pending, runtime_greedy=True, cache=None, vision=None):
    """One worker owns all slots. MTP batches have a separate commit per text slot."""
    active = [None] * len(target.slots)
    mtp = getattr(target, 'mtp_width', None) == 2
    if mtp and (not runtime_greedy or len(active) != 2 or cache is not None or vision is not None):
        raise ValueError('Dual MTP requires two uncached, text-only greedy slots')
    stopping = False
    try:
        while not stopping or any(active):
            # Never wait for another request. Only pair two committed rows;
            # prefix restore and final prefill must publish their anchors first.
            pair_tokens = None
            pair_chunks = pair_predictions = None
            if mtp and all(req is not None and not req.cancelled.is_set() for req in active):
                if all(req.offset < len(req.ids) for req in active):
                    pair_chunks = [req.ids[req.offset:req.offset + target.chunk] for req in active]
                    pair_tokens = target.prefill_pair(pair_chunks)
                elif all(req.generated and req.offset == len(req.ids) for req in active):
                    pair_predictions = target.decode_pair([req.generated[-1] for req in active],
                                                          [req.limit - len(req.generated) for req in active], eos)
            elif (runtime_greedy and len(active)==2 and getattr(target, 'optimized', False) and hasattr(target, 'greedy_pair') and
                    all(req is not None and not req.cancelled.is_set() and req.generated and
                        req.anchor is None and req.offset == len(req.ids) and len(req.generated)<req.limit
                        for req in active)):
                pair_tokens = target.greedy_pair([req.generated[-1] for req in active])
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
                            if not isinstance(req.prompt, ChatPrompt):
                                req.prepare_chat(enabled)
                            req.ids, req.first_patch = req.prompt.encode(tok)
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
                    if req.stream:
                        req.decoder = IncrementalDecoder(tok)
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
                    if mtp:
                        # Admit both queued prompts before starting their first
                        # chunk. A lone prompt gets the next turn without waiting.
                        continue
                if req.cancelled.is_set():
                    target.reset(slot)
                    active[i] = None
                    continue
                if pair_tokens is not None:
                    if pair_chunks is not None:
                        req.offset += len(pair_chunks[i])
                        if req.offset < len(req.ids):
                            continue
                    token = pair_tokens[i]
                elif req.anchor is not None:
                    # A complete prompt hit already includes the first prediction.
                    # Feed it back only on the next decode step, exactly as on a miss.
                    token, req.anchor = req.anchor, None
                else:
                    prefill = req.offset < len(req.ids)
                    ids = (req.ids[req.offset:req.offset + target.chunk] if prefill else
                           [req.generated[-1]])
                    mode = 'prefill' if prefill else 'decode'
                    solo_mtp = (mtp and not prefill and pair_predictions is None and
                                getattr(target, 'single_mtp', False) is True and
                                not any(peer is not None and not peer.cancelled.is_set()
                                        for j, peer in enumerate(active) if j != i))
                    if pair_predictions is not None or solo_mtp or (
                            runtime_greedy and not prefill and len(active) == 1 and cache is None and
                            getattr(target, 'lookahead', False) and req.first_patch is None):
                        budget = req.limit - len(req.generated)
                        if pair_predictions is not None:
                            predictions = pair_predictions[i]
                        elif solo_mtp:
                            predictions = target.decode_one(slot, ids[0], budget, eos)
                        else:
                            predictions = target.decode_many(ids[0], budget, eos)
                        # The backend has committed exactly this prefix. An invalid
                        # batch is fatal: never trim a committed suffix on the CPU.
                        if (not 1 <= len(predictions) <= min(budget, 3 if mtp else 4) or
                                any(t in eos for t in predictions[:-1]) or
                                any(type(t) is not int or not 0 <= t < target.active_vocab for t in predictions)):
                            raise RuntimeError('Invalid committed prediction batch')
                        for verified in predictions[:-1]:
                            if req.cancelled.is_set():
                                break
                            req.generated.append(verified)
                            if req.stream:
                                req.publish(verified)
                        if req.cancelled.is_set():
                            target.reset(slot)
                            active[i] = None
                            continue
                        token = predictions[-1]
                    elif runtime_greedy:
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
                req.generated.append(token)
                if req.stream:
                    req.publish(token)
                if token not in eos and len(req.generated) < req.limit:
                    continue
                finish = 'stop' if token in eos else 'length'
                result = {'slot': i, 'finish_reason': finish, 'prompt_tokens': len(req.ids),
                          'completion_tokens': len(req.generated)}
                if not req.stream:
                    result.update(text=tok.decode(req.generated), token_ids=req.generated)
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
    return {'prompt_tokens': p, 'completion_tokens': c, 'total_tokens': p + c}


def envelope(req, model):
    kind = ('chat.completion.chunk' if req.stream else 'chat.completion') if req.chat else 'text_completion'
    return {'id': ('chatcmpl-' if req.chat else 'cmpl-') + uuid.uuid4().hex,
            'object': kind, 'created': int(time.time()), 'model': model}


def choice(req, text=None, finish=None, role=False):
    value = {'index': 0, 'finish_reason': finish, 'logprobs': None}
    if req.chat:
        message = {'role': 'assistant'} if role or not req.stream else {}
        if text is not None:
            message['content'] = text
        value['delta' if req.stream else 'message'] = message
    else:
        value['text'] = text or ''
    return value


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def make_handler(pending, ready, worker, api_key=None, cache_stats=None):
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
            while isinstance(event, int):
                text = req.decoder.push(event)
                if text:
                    emit(text=text)
                event = self.next_event(req)
            tail = req.decoder.finish()
            if tail:
                emit(text=tail)
            emit(finish=event['finish_reason'])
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
                req = parse_request(self.path, json.loads(raw.decode('utf-8')), model)
                del raw
                if req.chat:
                    req.prepare_chat(info.get('vision', False) and info.get('runtime_greedy', False), decoders)
                pending.put_nowait(req)
                first = self.next_event(req)
                if self.path == NATIVE:
                    return self.reply(200, first)
                meta = envelope(req, model)
                if req.stream:
                    return self.stream_result(req, meta, first)
                item = choice(req, first['text'], first['finish_reason'])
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
