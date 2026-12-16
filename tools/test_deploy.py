#!/usr/bin/env python3
"""Offline checks for the deployment CLI against a disposable loopback listener."""
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import sys
from threading import Thread
import unittest
from unittest.mock import patch


CHECK = Path(__file__).resolve().parents[1] / 'deploy/check.py'
HEALTH = dict(profile='ram64-512k', tp=2, slots=2, context_per_slot=524288, kv='seal4',
              model='Qwen4-35B-A3B', draft=False, mapped_ple=True, prefill_chunk=512,
              runtime_greedy=True, slot_bytes_by_rank=[[1813176320] * 2] * 2)
HEALTH38 = dict(profile='qwen38', tp=1, gpus=2, placement='layers-32+32', slots=1,
                context_per_slot=8192, kv='fp16', model='Qwen3.8-27B', draft=False,
                mapped_ple=False, prefill_chunk=128, runtime_greedy=True, vision=False,
                quantization='UD-Q4_K_M', kv_bytes_by_gpu=[268435456] * 2)


class Listener(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        auth = self.headers.get('Authorization')
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.seen.append((self.command, self.path, auth, json.loads(data) if data else None))
        status = self.server.status if self.path == '/completion' else 200
        self.send_response(status, auth if status != 200 else None)
        if status == 302:
            self.send_header('Location', '/redirect')
        self.end_headers()
        if self.path == '/health':
            body = self.server.health
        elif self.path == '/v1/chat/completions':
            body = dict(object='chat.completion', model=self.server.health['model'],
                        choices=[{'message': {'content': '4'}}], usage={'completion_tokens': 1})
        else:
            body = dict(slot=self.server.slot, completion_tokens=1, token_ids=[1])
        self.wfile.write(json.dumps(body).encode())

    do_POST = do_GET


class TestDeploy(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(('127.0.0.1', 0), Listener)
        self.server.seen = []
        self.server.health = HEALTH
        self.server.status = 200
        self.server.slot = 0
        worker = Thread(target=self.server.serve_forever, args=(0.01,))
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def invoke(self, token, *args):
        self.server.seen.clear()
        self.output = StringIO()
        with patch.dict(os.environ, QV_PORT=str(self.server.server_port)), \
                patch.object(sys, 'argv', [str(CHECK), *args]), \
                redirect_stderr(self.output), redirect_stdout(self.output):
            if token is None:
                os.environ.pop('QV_API_KEY', None)
            else:
                os.environ['QV_API_KEY'] = token
            runpy.run_path(str(CHECK), run_name='__main__')

    def test_readiness_never_sends_credentials(self):
        self.invoke('!' * 12, '--wait', '1')
        self.assertEqual(self.server.seen, [('GET', '/health', None, None)])

    def test_smoke_keeps_legacy_request(self):
        for token in (None, '!', '!' + 'x' * 510 + '~'):
            self.invoke(token, '--smoke')
            header = None if token is None else 'Bearer ' + token
            self.assertEqual(self.server.seen, [
                ('GET', '/health', None, None),
                ('POST', '/completion', header, {'prompt': 'The ocean is', 'max_tokens': 16}),
            ])
            self.assertIn('Completion OK', self.output.getvalue())
            if token:
                self.assertNotIn(token, self.output.getvalue())

    def test_invalid_credentials_fail_before_network_io(self):
        for token in ('', 'bad key', 'bad\r\nkey', 'bad\tkey', 'bad\x7fkey', 'badékey', 'x' * 513):
            with self.assertRaises(SystemExit) as error:
                self.invoke(token, '--smoke')
            self.assertEqual(error.exception.code, 2)
            self.assertIn('QV_API_KEY', self.output.getvalue())
            if token:
                self.assertNotIn(token, self.output.getvalue())
            self.assertFalse(self.server.seen)

    def test_image_requires_advertised_vision(self):
        with self.assertRaisesRegex(SystemExit, 'F16 vision'):
            self.invoke(None, '--image')
        self.assertEqual(self.server.seen, [('GET', '/health', None, None)])

    def test_q38_profiles_require_matching_health_before_sending_key(self):
        for health in (HEALTH38, dict(HEALTH38, profile='qwen38-tp', tp=2, placement='tensor'),
                       dict(HEALTH38, profile='qwen38-single', gpus=1, placement='host-staged',
                            kv_bytes_by_gpu=[536870912])):
            self.server.health = health
            with self.assertRaisesRegex(SystemExit, 'Unexpected profile'):
                self.invoke('!', '--smoke')
            self.assertEqual(self.server.seen, [('GET', '/health', None, None)])
            self.invoke('!', '--profile', health['profile'], '--smoke')
            self.assertEqual([r[1] for r in self.server.seen], ['/health', '/completion', '/v1/chat/completions'])
            self.assertEqual([r[2] for r in self.server.seen], [None, 'Bearer !', 'Bearer !'])
            self.assertEqual(self.server.seen[-1][3]['model'], health['model'])
        self.server.health = dict(HEALTH38, placement='host-staged')
        with self.assertRaisesRegex(SystemExit, 'Unexpected placement'):
            self.invoke('!', '--profile', 'qwen38', '--smoke')
        self.assertEqual(self.server.seen, [('GET', '/health', None, None)])

    def test_q38_rejects_second_slot_and_disabled_image(self):
        self.server.health = HEALTH38
        self.server.slot = 1
        with self.assertRaisesRegex(SystemExit, 'Unexpected completion slot'):
            self.invoke(None, '--profile', 'qwen38', '--smoke')
        with self.assertRaisesRegex(SystemExit, 'F16 vision'):
            self.invoke(None, '--profile', 'qwen38', '--image')
        self.assertEqual(self.server.seen, [('GET', '/health', None, None)])

    def test_q38_long_context_checks(self):
        args = ('--profile', 'qwen38-tp', '--context', '262144', '--kv', 'seal4')
        self.server.health = dict(HEALTH38, profile='qwen38-tp', tp=2, kv='seal4',
                                  placement='tensor', context_per_slot=262144, kv_bytes_by_gpu=[0, 0])
        with self.assertRaisesRegex(SystemExit, 'KV allocation'):
            self.invoke(None, *args)
        self.server.health['kv_bytes_by_gpu'] = [148111360 * 16] * 2
        self.invoke(None, *args)
        with self.assertRaises(SystemExit):
            self.invoke(None, '--profile', 'qwen38-single', '--context', '131072', '--kv', 'seal4')
        self.assertFalse(self.server.seen)

    def test_q38_execution_must_be_explicit_and_match(self):
        args = ('--profile', 'qwen38-tp', '--context', '65536')
        self.server.health = dict(HEALTH38, profile='qwen38-tp', tp=2, placement='tensor',
                                  context_per_slot=65536, kv_bytes_by_gpu=[1 << 31] * 2,
                                  execution='fast', decode_graph=True, prompt_lookup=False, prefill_chunk=2048)
        self.invoke(None, *args, '--execution', 'fast')
        with self.assertRaisesRegex(SystemExit, 'Unexpected execution'):
            self.invoke('!', *args, '--execution', 'lookup', '--smoke')
        self.assertEqual(self.server.seen, [('GET', '/health', None, None)])
        self.server.health.update(execution='lookup', prompt_lookup=True)
        self.invoke(None, *args, '--execution', 'lookup')
        for profile in ('qwen4', 'qwen38', 'qwen38-single'):
            with self.assertRaises(SystemExit):
                self.invoke(None, '--profile', profile, '--execution', 'fast')
            self.assertFalse(self.server.seen)

    def test_mtp2_requires_two_text_slots_and_both_kv_allocations(self):
        args = ('--profile', 'qwen38-tp', '--execution', 'mtp2', '--context', '36864')
        self.server.health = dict(HEALTH38, profile='qwen38-tp', tp=2, placement='tensor',
                                  context_per_slot=36864, kv_bytes_by_gpu=[36864 * 65536] * 2,
                                  execution='mtp2', decode_graph=True, prompt_lookup=False, prefill_chunk=2048,
                                  slots=2, draft=True, mtp_width=2)
        self.invoke(None, *args, '--smoke')
        for invalid in ({'slots': 1}, {'draft': False}, {'mtp_width': 1}, {'vision': True},
                        {'kv_bytes_by_gpu': [36864 * 32768] * 2}):
            with self.subTest(invalid=invalid), patch.dict(self.server.health, invalid):
                with self.assertRaises(SystemExit):
                    self.invoke('!', *args, '--smoke')
                self.assertEqual(self.server.seen, [('GET', '/health', None, None)])
        for invalid in (('--image',), ('--kv', 'seal4'), ('--context', '65536'), ('--execution', 'fast')):
            with self.assertRaises(SystemExit):
                self.invoke(None, *args, *invalid)
            self.assertFalse(self.server.seen)

    def test_http_errors_do_not_follow_redirects_or_echo_reason(self):
        token = '~' * 16
        for status in (302, 401):
            self.server.status = status
            with self.assertRaisesRegex(SystemExit, f'HTTP {status}') as error:
                self.invoke(token, '--smoke')
            self.assertEqual(len(self.server.seen), 2)
            self.assertNotIn(token, str(error.exception) + self.output.getvalue())

    def test_smoke_does_not_print_arbitrary_slot_text(self):
        token = '~' * 16
        self.server.slot = token
        with self.assertRaisesRegex(SystemExit, 'completion slot') as error:
            self.invoke(token, '--smoke')
        self.assertNotIn(token, str(error.exception) + self.output.getvalue())


if __name__ == '__main__':
    unittest.main()
