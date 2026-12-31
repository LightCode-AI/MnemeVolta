#!/usr/bin/env python3
"""Check a local service. No model or CUDA imports are needed."""
import argparse
import base64
import json
import os
import struct
import time
import zlib
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    """The configured loopback listener must answer directly."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def image_probe(model):
    # Generate a constant RGB PNG in memory; no local data or image library needed.
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))

    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', 64, 64, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress((b'\0' + b'\xff\0\0' * 64) * 64)) + chunk(b'IEND', b''))
    url = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    content = [{'type': 'image_url', 'image_url': {'url': url}},
               {'type': 'text', 'text': 'What color is the image?'}]
    return {'model': model, 'messages': [{'role': 'user', 'content': content}],
            'reasoning_effort': 'off', 'max_tokens': 16}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', type=int, default=0, help='readiness deadline in seconds')
    p.add_argument('--smoke', action='store_true',
                   help='also test POST /completion, using QV_API_KEY if set')
    p.add_argument('--image', action='store_true',
                   help='require F16 vision and send an inline PNG to Chat')
    args = p.parse_args()
    try:
        port = int(os.environ.get('QV_PORT') or '8092')
        if not 1024 <= port <= 65535:
            raise ValueError
    except ValueError:
        p.error('QV_PORT must be an integer between 1024 and 65535')
    token = os.environ.get('QV_API_KEY')
    if token is not None and not (1 <= len(token) <= 512 and all('!' <= c <= '~' for c in token)):
        p.error('QV_API_KEY must contain 1-512 visible ASCII characters without spaces')
    url = f'http://127.0.0.1:{port}'
    client = build_opener(ProxyHandler({}), NoRedirect())
    end = time.monotonic() + args.wait
    while True:
        try:
            with client.open(url + '/health', timeout=5) as response:
                h = json.load(response)
            break
        except OSError as exc:
            if (isinstance(exc, HTTPError) and exc.code != 503) or time.monotonic() >= end:
                raise
            time.sleep(2)
    expected = dict(profile='ram64-512k', tp=2, slots=2, context_per_slot=524288, kv='seal4',
                    model='Qwen4-35B-A3B', draft=False, mapped_ple=True, prefill_chunk=512,
                    runtime_greedy=True, slot_bytes_by_rank=[[1813176320] * 2] * 2)
    for key, value in expected.items():
        if h.get(key) != value:
            raise SystemExit(f'Unexpected {key}: {h.get(key)!r}')
    print(json.dumps(h, indent=2))
    def post(path, body):
        request = Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        if token is not None:
            request.add_unredirected_header('Authorization', 'Bearer ' + token)
        try:
            with client.open(request, timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            exc.close()
            hint = '; check QV_API_KEY' if exc.code == 401 else ''
            raise SystemExit(f'Completion failed: HTTP {exc.code}{hint}') from None
    if args.smoke:
        result = post('/completion', {'prompt': 'The ocean is', 'max_tokens': 16})
        slot, count = result['slot'], result['completion_tokens']
        if type(slot) is not int or slot not in (0, 1):
            raise SystemExit('Unexpected completion slot')
        if type(count) is not int or not 0 < count == len(result['token_ids']) <= 16:
            raise SystemExit('Unexpected completion length')
        print('Completion OK, slot', slot, 'tokens', count)
    if args.image:
        config = h.get('image_input') or {}
        if h.get('vision') is not True or config.get('precision') != 'F16' or config.get('tokens') != 256:
            raise SystemExit('F16 vision is not enabled')
        result = post('/v1/chat/completions', image_probe(h['model']))
        usage = result['usage']
        if (result['object'] != 'chat.completion' or not 0 < usage['completion_tokens'] <= 16
                or usage['prompt_tokens'] < 258 or not result['choices'][0]['message']['content'].strip()):
            raise SystemExit('Unexpected image response')
        print('Image Chat OK, input tokens', usage['prompt_tokens'], 'output tokens', usage['completion_tokens'])


if __name__ == '__main__':
    main()
