# SPDX-License-Identifier: Apache-2.0
"""Offline tests: no CUDA, llama.cpp, tokenizer or model required."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))
import q38_compare as bench


def rows(engine='llama', kv='fp16', multiplier=1):
    data = [bench.profile(engine, kv, bench.workload(4, 2, 3, 3), 'a'*64)]
    for trial, duration in enumerate((1000, 3, 1, 2)):
        seconds = duration / multiplier
        data.append(dict(event='result', trial=trial, end_per_slot=6, chain=[9, 10, 11],
                         prefill_s=seconds, decode_s=seconds, prefill_tps=4/seconds, decode_tps=2/seconds))
    return data + [dict(event='done', stable=True)]


def logfile(data):
    return Mock(read_text=Mock(return_value='\n'.join(map(json.dumps, data))))


class CompareTests(unittest.TestCase):
    def test_raw_tokenization_and_prefix(self):
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [4, 8, 9]
        text = Mock(read_bytes=Mock(return_value='书\r\n'.encode()))
        self.assertEqual(bench.encode_ids(bench.prompt(tokenizer, 2, text)), b'4 8\n')
        tokenizer.encode.assert_called_once_with('书\r\n', add_special_tokens=False)
        with self.assertRaises(ValueError):
            bench.prompt(tokenizer, 4, text)
        tokenizer.encode.return_value.ids = [bench.model.ACTIVE_VOCAB]
        with self.assertRaises(ValueError):
            bench.prompt(tokenizer, 1)

    def test_sizes_and_kv(self):
        for args in ((8192, 1, 128, 3), (4, 0, 2, 3), (4, 2, 0, 3), (4, 2, 2, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bench.workload(*args)
        with self.assertRaises(ValueError):
            rows('llama', 'seal4')

    def test_reset_and_decode_feedback_even_at_eos(self):
        target = Mock(position=99)
        events = []
        def reset(slot):
            events.append(('reset', slot))
            target.position = 0

        def greedy(slot, ids, mode):
            events.append((slot, ids, mode))
            target.position += len(ids)
            return {3: 5, 4: 248046, 5: 7, 6: 8}[target.position]

        target.reset.side_effect, target.greedy.side_effect = reset, greedy
        with patch.object(bench, 'perf_counter', side_effect=[10, 12, 21, 25]):
            r = bench.measure(target, lambda: events.append('sync'), [1, 2, 3, 4], 2, 3, 1)
        self.assertEqual(events, [('reset', 0), 'sync', (0, [1, 2, 3], 'prefill'),
                                  (0, [4], 'prefill'), 'sync', (0, [248046], 'decode'),
                                  (0, [7], 'decode'), 'sync'])
        self.assertEqual((r['prefill_tps'], r['decode_tps'], r['chain']), (2, .5, [248046, 7, 8]))

    def test_native_interface_and_status(self):
        ready, *results, _ = rows()
        header = {k: ready[k] for k in ('event', 'llama_rev', 'context', 'slots', 'kv',
                                         'depth', 'steps', 'chunk', 'repeats')}
        for status in (0, 2):
            proc = Mock(stdout=BytesIO(('\n'.join(map(json.dumps, [header, *results]))+'\n').encode()))
            proc.wait.return_value = status
            with patch.object(bench.subprocess, 'Popen') as popen, redirect_stdout(StringIO()):
                popen.return_value.__enter__.return_value = proc
                events = bench.native(Path('driver'), Path('model'), [4, 7, 9, 1], ready)
                if status:
                    with self.assertRaisesRegex(ValueError, 'driver failed'):
                        list(events)
                else:
                    self.assertEqual(list(events), results)
                proc.stdin.write.assert_called_once_with(b'4 7 9 1\n')
                proc.stdin.close.assert_called_once()
                self.assertEqual(popen.call_args.args[0][1:],
                                 [Path('model') / bench.model.GGUF, '4', '2', '3', '3'])

    def test_mneme_dispatch(self):
        for engine, kv in [('layer', 'fp16'), ('tp', 'seal4')]:
            cp, tp = Mock(), Mock()
            cp.cuda.runtime.getDeviceCount.return_value = 2
            cp.cuda.runtime.getDeviceProperties.return_value = {'name': b'Tesla V100'}
            cp.cuda.Device.return_value.compute_capability = '70'
            with patch.dict(sys.modules, cupy=cp, q38_tp=tp), patch.object(bench.model, 'Target') as layer, \
                    patch.object(bench, 'measure') as measure, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                factory = layer if engine == 'layer' else tp.TPTarget
                factory.return_value = Mock(context=8192, slots=(0,), chunk=128, active_vocab=248077)
                ready = rows(engine, kv)[0]
                list(bench.mneme('tensors', [3, 2, 1, 0], ready))
                factory.assert_called_once_with('tensors', context=8192, kv=kv)
                self.assertEqual([c.args[-1] for c in measure.call_args_list], [0, 1, 2, 3])
                self.assertEqual(cp.cuda.Device.call_args_list, [call(0), call(1)])

    def test_medians_without_warmup_and_chain_diff(self):
        tp = rows('tp', 'seal4', 2)
        tp[2]['chain'] = [8, 10, 14]
        tp[-1]['stable'] = False
        summary = bench.compare(logfile(rows()), logfile(tp))
        self.assertFalse(summary['same_kv'])
        self.assertFalse(summary['candidate']['stable'])
        self.assertEqual(summary['llama']['prefill_tps'], 2)
        self.assertEqual(summary['candidate']['decode_tps'], 2)
        self.assertEqual(summary['throughput_gain_pct'], dict(prefill_tps=100, decode_tps=100))
        self.assertEqual(summary['chains'][0], dict(trial=1, matched=1, total=3,
                                                   first_mismatch=0, mismatches=[0, 2]))
        self.assertIsNone(summary['chains'][1]['first_mismatch'])

    def test_reject_mixed_or_corrupt_records(self):
        for i, key, value in [(0, 'input_sha256', 'b'*64), (0, 'context', 32768),
                              (0, 'gguf_sha256', '0'*64), (0, 'chunk', 2), (0, 'tokenizer_sha256', '1'*64),
                              (1, 'trial', 1), (1, 'end_per_slot', 5), (2, 'prefill_s', float('nan')),
                              (3, 'decode_tps', 999), (4, 'chain', [1, 2]), (4, 'chain', [1, 2, 248077]),
                              (-1, 'stable', False)]:
            candidate = rows('layer')
            candidate[i][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.compare(logfile(rows()), logfile(candidate))
        wrong = rows()
        wrong[0]['llama_rev'] = 'not-pinned'
        with self.assertRaises(ValueError):
            bench.load(logfile(wrong))
        with self.assertRaises(ValueError):
            bench.load(logfile(rows()[:-2] + rows()[-1:]))


if __name__ == '__main__':
    unittest.main()
