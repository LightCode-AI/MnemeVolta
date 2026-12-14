#!/usr/bin/env python3
"""Check a local service. No model or CUDA imports are needed."""
import argparse
import json
import os
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    """The configured loopback listener must answer directly."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', type=int, default=0, help='readiness deadline in seconds')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    try:
        port = int(os.environ.get('QV_PORT') or '8092')
        if not 1024 <= port <= 65535:
            raise ValueError
    except ValueError:
        p.error('QV_PORT must be an integer between 1024 and 65535')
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
    if args.smoke:
        data = json.dumps({'prompt': 'The ocean is', 'max_tokens': 16}).encode()
        with client.open(Request(url + '/completion', data, {'Content-Type': 'application/json'}),
                         timeout=90) as response:
            result = json.load(response)
        if not 0 < result['completion_tokens'] == len(result['token_ids']) <= 16:
            raise SystemExit('Unexpected completion length')
        print('Completion OK, slot', result['slot'], 'tokens', result['completion_tokens'])


if __name__ == '__main__':
    main()
