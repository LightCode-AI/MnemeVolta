#!/usr/bin/env python3
"""Compare native, Chat JSON and Chat SSE on token-identical loopback requests."""
import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_chat import encode_chat, render_chat


def check(ok, what):
    if not ok:
        raise ValueError(what)


def run(port, mode, payload):
    conn = HTTPConnection('127.0.0.1', port, timeout=300)
    headers = {'Content-Type': 'application/json'}
    if 'QV_API_KEY' in os.environ:
        headers['Authorization'] = 'Bearer ' + os.environ['QV_API_KEY']
    path = '/completion' if mode == 'native' else '/v1/chat/completions'
    data = json.dumps(payload, ensure_ascii=False).encode()
    first = None
    start = perf_counter()
    try:
        conn.request('POST', path, data, headers)
        with conn.getresponse() as r:
            check(r.status == 200, f'{mode}: HTTP {r.status}')
            if mode == 'sse':
                check(r.headers.get_content_type() == 'text/event-stream', 'expected SSE')
                text, finish, usage, ident = [], None, None, None
                while True:
                    line = r.readline()
                    check(line.startswith(b'data: ') and r.readline() == b'\n', 'invalid SSE framing')
                    if line.strip() == b'data: [DONE]':
                        break
                    obj = json.loads(line[6:])
                    check(obj.get('object') == 'chat.completion.chunk', 'invalid stream chunk')
                    if ident is None:
                        ident = obj['id']
                        check(obj['choices'][0]['delta']['role'] == 'assistant', 'missing role')
                    check(ident == obj['id'] and usage is None, 'stream identity or order changed')
                    if not obj['choices']:
                        check(finish is not None, 'usage before finish')
                        usage = obj['usage']
                        continue
                    check(finish is None, 'additional choice after finish')
                    item = obj['choices'][0]
                    if item['delta'].get('content'):
                        if first is None:
                            first = perf_counter() - start
                        text.append(item['delta']['content'])
                    finish = item['finish_reason']
                check(first is not None and usage is not None, 'missing text or usage')
                output = ''.join(text)
            else:
                obj = json.load(r)
                if mode == 'native':
                    usage, finish, output = obj, obj['finish_reason'], obj['text']
                    check(len(obj['token_ids']) == obj['completion_tokens'], 'ID count mismatch')
                else:
                    item = obj['choices'][0]
                    usage, finish, output = obj['usage'], item['finish_reason'], item['message']['content']
            elapsed = perf_counter() - start
    finally:
        conn.close()
    n, m = usage['prompt_tokens'], usage['completion_tokens']
    if mode != 'native':
        check(usage['total_tokens'] == n + m, 'wrong token total')
    return (output, finish, n, m), elapsed, first


def cache_stats(port):
    conn = HTTPConnection('127.0.0.1', port, timeout=15)
    try:
        conn.request('GET', '/health')
        with conn.getresponse() as r:
            check(r.status == 200, f'health: HTTP {r.status}')
            stats = json.load(r).get('context_cache')
    finally:
        conn.close()
    check(isinstance(stats, dict) and stats.get('policy') == 'lru',
          'expected a server with context_cache statistics')
    return stats


def repeat_sse(port, tok, messages, limit, rounds):
    """Separate one new snapshot from verified full hits. Requires exclusive use."""
    n = len(encode_chat(tok, messages))
    payload = dict(model='Qwen4-35B-A3B', messages=messages, temperature=0, max_tokens=limit, reasoning_effort='off',
                   stream=True, stream_options={'include_usage': True})
    before = cache_stats(port)
    check(before['budget_bytes'] > 0, 'start the server with a nonzero cache budget')
    samples = []
    ref = None
    for i in range(rounds + 1):
        got, elapsed, first = run(port, 'sse', payload)
        after = cache_stats(port)
        reused = after['reused_tokens'] - before['reused_tokens']
        check((after['hits'] - before['hits'], after['misses'] - before['misses'], reused) ==
              ((1, 0, n) if i else (0, 1, 0)),
              'expected a miss followed by exact hits; use a fresh, idle server with enough RAM')
        if not i:
            ref = got
        check(got == ref and got[2] == n, 'response, finish or usage differs')
        samples.append(dict(seconds=elapsed, first_content_s=first, cached_tokens=reused))
        before = after
    return dict(match=True, prompt_tokens=n, completion_tokens=ref[3], finish=ref[1],
                first_write=samples[0], hits=samples[1:],
                median_hit_s=median(x['seconds'] for x in samples[1:]),
                median_hit_first_content_s=median(x['first_content_s'] for x in samples[1:]))


def compare(port, tok, messages, limit, rounds, expected_depth=None):
    check(cache_stats(port)['budget_bytes'] == 0,
          'set QV_CONTEXT_CACHE_MIB=0 before server startup or use --cache-replay')
    prompt = render_chat(messages)
    ids = encode_chat(tok, messages)
    check(ids == tok.encode(prompt, add_special_tokens=False).ids,
          'BPE boundaries differ: use a different input, e.g. without leading newlines')
    if expected_depth is not None:
        check(len(ids) == expected_depth, 'unexpected prompt depth')
    chat = dict(model='Qwen4-35B-A3B', messages=messages, temperature=0, max_tokens=limit, reasoning_effort='off')
    cases = {'native': dict(prompt=prompt, max_tokens=limit), 'chat': chat,
             'sse': dict(**chat, stream=True, stream_options={'include_usage': True})}
    times = {key: [] for key in cases}
    first_content = []
    ref = None
    for i in range(rounds):
        order = list(cases)
        for mode in order[i % 3:] + order[:i % 3]:
            got, elapsed, first = run(port, mode, cases[mode])
            if ref is None:
                ref = got
            check(got == ref and got[2] == len(ids), 'response, finish or usage differs')
            times[mode].append(elapsed)
            if first is not None:
                first_content.append(first)
    return dict(rounds=rounds, prompt_tokens=len(ids), completion_tokens=ref[3], finish=ref[1],
                match=True, seconds=times, median_s={k: median(v) for k, v in times.items()},
                sse_first_content_s=first_content, median_first_content_s=median(first_content))


if __name__ == '__main__':
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('text', type=Path, help='private UTF-8 user message')
    p.add_argument('--tokenizer', type=Path, default=Path('work/model/tokenizer.json'))
    p.add_argument('--port', type=int, default=int(os.environ.get('QV_PORT') or 8092))
    p.add_argument('--rounds', type=int, choices=range(1, 31), default=6)
    p.add_argument('--limit', type=int, default=129)
    p.add_argument('--cache-replay', action='store_true', help='one SSE miss then --rounds full hits')
    a = p.parse_args()
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    messages = [{'role': 'user', 'content': a.text.read_text(encoding='utf-8')}]
    benchmark = repeat_sse if a.cache_replay else compare
    print(json.dumps(benchmark(a.port, tokenizer, messages, a.limit, a.rounds), indent=2))
