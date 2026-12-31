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
        body = HEALTH if self.path == '/health' else dict(slot=self.server.slot, completion_tokens=1, token_ids=[1])
        self.wfile.write(json.dumps(body).encode())

    do_POST = do_GET


class TestDeploy(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(('127.0.0.1', 0), Listener)
        self.server.seen = []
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

    def test_short_image_probe_leaves_all_tokens_for_the_answer(self):
        request = runpy.run_path(str(CHECK))['image_probe'](HEALTH['model'])
        self.assertEqual(request['reasoning_effort'], 'off')
        self.assertEqual(request['max_tokens'], 16)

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
