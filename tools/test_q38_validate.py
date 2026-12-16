# SPDX-License-Identifier: Apache-2.0
"""Reject invalid workload, accounting, timing and cross-version evidence."""

from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
import q38_validate as v


def fixture():
    data = [dict(event='ready', tp=2, slots=2, mtp=2, context=36864, kv='fp16', task='review',
                 steps=128, rounds=3, serial_prefill=False, ablate=False, breakdown=False,
                 kv_bytes=[2415919104]*2, solo_mtp=True)]
    for depth in v.DEPTHS:
        data.append(dict(event='input', depth=depth, input_sha256=['a'*64, 'b'*64]))
        for slot in (0, 1):
            data.append(dict(event='reference', slot=slot, depth=depth, decoded=128, committed=depth+128,
                             first_eos=None, verify_calls=0, verified_outputs=0, chain_sha256='cd'[slot]*64))
        for number, ratio in enumerate((1, 0.95, 1.08), 1):
            for streams, name in ((1, 'single_trial'), (2, 'trial')):
                pp, tg = v.TARGETS[streams]
                result = dict(event=name, trial=number, mtp=2, depth=depth, prefill_s=depth*streams/(pp*ratio),
                              decode_s=128*streams/(tg*ratio), prefill_tps=pp*ratio, decode_tps=tg*ratio)
                if streams == 1:
                    result.update(checked=129, decoded=128, chain_sha256='c'*64, first_mismatch=None,
                                  accepted_hist=[9, 8, 34], single_steps=1, eos=False)
                else:
                    result.update(checked=[129,129], decoded=[128,128], chain_sha256=['c'*64,'d'*64],
                                  first_mismatch=[None,None], accepted_hist=[[9,8,34], [11,9,31]],
                                  joint_steps=51, solo_hist=[[0,0,0], [0,0,1]], single_steps=[1,3], eos=[False]*2)
                data.append(result)
        for streams, name in ((1, 'single_median'), (2, 'median')):
            pp, tg = v.TARGETS[streams]
            data.append(dict(event=name, mtp=2, depth=depth, prefill_tps=pp, decode_tps=tg))
    return data


class ValidateTests(unittest.TestCase):
    def test_exit_status_distinguishes_a_miss_from_invalid_evidence(self):
        def save(path, rows):
            path.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            base = Path(folder) / 'baseline.jsonl'
            trial = Path(folder) / 'trial.jsonl'
            rows = fixture()
            save(base, rows)
            args = ['q38_validate.py', str(trial), '--baseline', str(base)]
            for r in rows:
                if r['event'] in ('single_trial', 'single_median'):
                    r['decode_tps'] /= 2
                    if 'decode_s' in r:
                        r['decode_s'] *= 2
            save(trial, rows)
            with patch.object(sys, 'argv', args):
                self.assertEqual(v.main(), 0)
            with patch.object(sys, 'argv', args + ['--require-targets']):
                self.assertEqual(v.main(), 1)
            save(trial, rows[:-1])
            for candidate in (base, trial):
                with (patch.object(sys, 'argv', [args[0], str(candidate), *args[2:]]),
                      self.assertRaises(SystemExit) as error):
                    v.main()
                self.assertEqual(error.exception.code, 2)

    def test_equal_thresholds_and_one_miss(self):
        rows = fixture()
        old = [deepcopy(r) for r in rows if not r['event'].startswith('single_')]
        del old[0]['ablate']
        result = v.validate(rows, old)
        self.assertEqual(result['checked'], 2322)
        self.assertTrue(result['targets_met'])
        for r in rows:
            if r.get('depth') == 32768 and r['event'] in ('trial', 'median'):
                r['decode_tps'] /= 2
                if 'decode_s' in r:
                    r['decode_s'] *= 2
        self.assertFalse(v.validate(rows, old)['targets_met'])

    def test_bad_records(self):
        old = fixture()
        for event, field, value in [('ready', 'ablate', True), ('ready', 'task', 'extract'),
                                    ('reference', 'verify_calls', 1), ('reference', 'committed', 8192),
                                    ('input', 'input_sha256', ['f'*64, 'b'*64]),
                                    ('trial', 'chain_sha256', ['d'*64, 'c'*64]),
                                    ('trial', 'solo_hist', [[0,0,0], [0,0,0]]),
                                    ('trial', 'accepted_hist', [[9,8,34], [8,9,32]]),
                                    ('trial', 'joint_steps', 50), ('trial', 'first_mismatch', [None, 0]),
                                    ('trial', 'decode_tps', 60), ('trial', 'trial', 3),
                                    ('single_trial', 'checked', 128), ('single_trial', 'eos', True),
                                    ('single_trial', 'prefill_s', float('nan')), ('median', 'prefill_tps', 2222)]:
            rows = deepcopy(old)
            next(r for r in rows if r['event'] == event)[field] = value
            with self.subTest(event=event, field=field), self.assertRaises(ValueError):
                v.validate(rows, old)


if __name__ == '__main__':
    unittest.main()
