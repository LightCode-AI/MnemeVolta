"""Prepare identical inputs and compare two 2 x 256K native-engine benchmarks."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    require(tokenizer.get_vocab_size() == 248077, 'use the Qwen4 compatibility tokenizer')
    ids = [tokenizer.encode(p.read_bytes().decode('utf-8'), add_special_tokens=False).ids[:8192]
           for p in args.text]
    require(all(len(seq) == 8192 and min(seq) >= 0 and max(seq) < 248077 for seq in ids),
            'provide two texts of at least 8192 tokens each')
    require(ids[0] != ids[1], 'the two prompts must have different prefixes')
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for slot, seq in enumerate(ids):
        with (args.output / f'8192-{slot}.ids').open('x', encoding='ascii') as out:
            out.write(' '.join(map(str, seq)) + '\n')


def summarize(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    expected = dict(event='ready', total=524288, per_slot=262144, slots=2, kv='q4_0',
                    split='layer', ngl=99, ubatch=128, schedule='batch', cache='gpu')
    require(len(rows) == 9 and rows[0] == expected, 'incomplete run or wrong profile')
    for trial in range(4):
        pp, result = rows[1+trial*2:3+trial*2]
        depth, steps = (8192, 128) if trial else (512, 8)
        require(pp == dict(event='prefill', depth=depth, trial=trial, seconds=result['prefill_s']),
                'prefill mismatch')
        require(result['event'] == 'result' and result['slots'] == 2 and result['trial'] == trial
                and result['depth'] == depth and result['steps'] == steps
                and result['end_per_slot'] == depth + steps, 'wrong sample size or cache length')
        for phase, tokens in [('prefill', depth*2), ('decode', steps*2)]:
            seconds, rate = result[phase+'_s'], result[phase+'_tps']
            require(math.isfinite(seconds) and seconds > 0 and math.isfinite(rate)
                    and math.isclose(rate, tokens/seconds, rel_tol=1e-6, abs_tol=1e-6), 'bad timing')
    trials = rows[4::2]  # exclude warm-up and all intermediate events
    return {phase+'_tps': median(r[phase+'_tps'] for r in trials) for phase in ('prefill', 'decode')}


def compare(llama_path, mneme_path):
    baseline = summarize(llama_path)
    rows = [json.loads(line) for line in mneme_path.read_text(encoding='utf-8').splitlines() if line]
    slot_bytes = 10 * (262144 // 16 * 2 * 2244 + 262144 // 4 * 128 * 2 + 700416)
    require(len(rows) == 6 and rows[0] == dict(event='ready', slots=2, per_slot=262144,
            kv='seal4', bytes_per_rank_per_slot=slot_bytes), 'wrong MnemeVolta profile')
    require(rows[-1]['event'] == 'done' and rows[-1]['stable'] is True and
            rows[-1]['exchange_calls'] == [62720, 62720], 'incomplete or unstable TP2 run')
    for i, row in enumerate(rows[1:-1]):
        depth, steps = (8192, 128) if i else (512, 8)
        require(row['event'] == 'result' and row['trial'] == i and row['slots'] == 2
                and row['depth'] == depth and row['steps'] == steps
                and row['end_per_slot'] == depth + steps, 'wrong MnemeVolta workload')
        for phase, tokens in [('prefill', depth*2), ('decode', steps*2)]:
            seconds = row[phase+'_s']
            require(math.isfinite(seconds) and seconds > 0 and
                    math.isclose(row[phase+'_tps'], tokens/seconds, rel_tol=1e-6), 'bad timing')
    current = {k: median(row[k] for row in rows[2:-1]) for k in baseline}
    return {'llama.cpp': baseline, 'MnemeVolta': current,
            'throughput_gain_pct': {k: 100*(current[k]/baseline[k]-1) for k in baseline},
            'prefill_seconds_saved': 16384/baseline['prefill_tps'] - 16384/current['prefill_tps']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('tokenizer', type=Path)
    prep.add_argument('output', type=Path)
    prep.add_argument('text', type=Path, nargs=2)
    sub.add_parser('summary').add_argument('path', type=Path)
    paired = sub.add_parser('compare')
    paired.add_argument('llama', type=Path)
    paired.add_argument('mneme', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'compare':
        print(json.dumps(compare(args.llama, args.mneme), indent=2))
    else:
        print(json.dumps(summarize(args.path), indent=2))
