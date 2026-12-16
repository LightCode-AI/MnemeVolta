# SPDX-License-Identifier: Apache-2.0
"""Check a Qwen3.8 dual review JSONL file offline, without loading CUDA.

The baseline must contain the two independent reference chains at each
depth. The candidate must also include the three native single-slot trials.
Only the rates and validation counts are printed; no prompts, tokens or
chain digests are copied into the summary. A miss is distinct from bad data.
"""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median


DEPTHS = (8192, 32768)
STEPS, ROUNDS = 128, 3
TARGETS = {1: (1400, 75), 2: (2200, 120)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    require(all(isinstance(r, dict) and isinstance(r.get('event'), str) for r in rows),
            'expected one benchmark event per line')
    return rows


def one(rows, event):
    found = [r for r in rows if r['event'] == event]
    require(len(found) == 1, f'expected exactly one {event}')
    return found[0]


def profile(rows, *, baseline=False):
    ready = one(rows, 'ready')
    expected = dict(tp=2, slots=2, mtp=2, context=36864, kv='fp16', task='review',
                    steps=STEPS, rounds=ROUNDS, serial_prefill=False, ablate=False, breakdown=False)
    for field, value in expected.items():
        # Early reference logs predate --ablate. Never default this field
        # for the candidate, or accept an explicitly ablated baseline.
        actual = ready.get(field, False if baseline and field == 'ablate' else None)
        require(type(actual) is type(value) and actual == value, f'unexpected {field}')
    require(ready['kv_bytes'] == [2415919104] * 2, 'unexpected FP16 KV allocation')
    require([r['depth'] for r in rows if r['event'] == 'input'] == list(DEPTHS), 'wrong input depths')
    return ready


def references(rows, depth):
    prompts = one(rows, 'input')['input_sha256']
    refs = [r for r in rows if r['event'] == 'reference']
    require([r['slot'] for r in refs] == [0, 1], 'expected two ordered references')
    chains = [r['chain_sha256'] for r in refs]
    for values in (prompts, chains):
        require(isinstance(values, list) and len(values) == 2 and values[0] != values[1] and
                all(re.fullmatch(r'[0-9a-f]{64}', h) for h in values), 'invalid or repeated digests')
    for r in refs:
        require(r['decoded'] == STEPS and r['committed'] == depth + STEPS and r['first_eos'] is None
                and r['verify_calls'] == r['verified_outputs'] == 0, 'incomplete or speculative reference')
    return prompts, chains


def count(hist):
    require(isinstance(hist, list) and len(hist) == 3 and
            all(type(n) is int and n >= 0 for n in hist), 'malformed acceptance histogram')
    return sum(k * n for k, n in enumerate(hist, 1))


def check_trial(row, streams, depth, refs):
    require(row['mtp'] == 2, 'not native MTP=2')

    def slots(field):
        values = [row[field]] if streams == 1 else row[field]
        require(isinstance(values, list) and len(values) == streams, f'invalid width of {field}')
        return values

    require(slots('chain_sha256') == refs[:streams], 'independent reference mismatch')
    require(all(v is None for v in slots('first_mismatch')), 'first mismatch reported')
    require(all(v is False for v in slots('eos')), 'early EOS')
    require(slots('checked') == [STEPS+1]*streams and slots('decoded') == [STEPS]*streams,
            'truncated or overlong measurement')
    tail = slots('solo_hist') if streams == 2 else [[0, 0, 0]]
    for single, hist, extra in zip(slots('single_steps'), slots('accepted_hist'), tail, strict=True):
        require(type(single) is int and single >= 0 and count(hist) + count(extra) + single == STEPS,
                'confirmed-token accounting failed')
        require(sum(hist) > 0 and (streams == 1 or sum(hist) == row['joint_steps']),
                'verification round count mismatch')
    rates = []
    for phase, tokens in (('prefill', depth), ('decode', STEPS)):
        seconds = row[phase + '_s']
        require(type(seconds) in (float, int) and isfinite(seconds) and seconds > 0, 'invalid duration')
        rate = tokens * streams / seconds
        require(isfinite(rate) and isclose(rate, row[phase + '_tps'], rel_tol=1e-12), 'incorrect trial rate')
        rates.append(rate)
    return rates


def validate(candidate, baseline):
    profile(baseline, baseline=True)
    require(profile(candidate).get('solo_mtp') is True, 'enable native MTP on one live slot')
    require(len(candidate) == 1 + len(DEPTHS) * (5 + 2 * ROUNDS), 'extra or missing events')
    results = []
    for depth in DEPTHS:
        rows = [r for r in candidate if r.get('depth') == depth]
        inputs, refs = references(rows, depth)
        before = [r for r in baseline if r.get('depth') == depth]
        require((inputs, refs) == references(before, depth), f'{depth}: input or reference drift')
        for streams, prefix in ((1, 'single_'), (2, '')):
            trials = [r for r in rows if r['event'] == prefix + 'trial']
            require([t['trial'] for t in trials] == list(range(1, ROUNDS+1)), 'wrong trial sequence')
            reported = one(rows, prefix + 'median')
            require(reported['mtp'] == 2, 'wrong median mode')
            samples = [check_trial(r, streams, depth, refs) for r in trials]
            pp, tg = map(median, zip(*samples))
            require(isclose(pp, reported['prefill_tps'], rel_tol=1e-12) and
                    isclose(tg, reported['decode_tps'], rel_tol=1e-12), 'incorrect median')
            goal_pp, goal_tg = TARGETS[streams]
            results.append(dict(depth=depth, streams=streams, prefill_tps=pp, decode_tps=tg,
                                checked=streams*ROUNDS*(STEPS+1), prefill_pass=pp >= goal_pp,
                                decode_pass=tg >= goal_tg))
    return dict(cases=results, checked=sum(r['checked'] for r in results),
                targets_met=all(r['prefill_pass'] and r['decode_pass'] for r in results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate', type=Path)
    p.add_argument('--baseline', type=Path, required=True, help='previous trusted q38_dual.py JSONL')
    p.add_argument('--require-targets', action='store_true', help='exit 1 on a valid measurement below target')
    args = p.parse_args()
    try:
        require(not args.candidate.samefile(args.baseline), 'use a separate, trusted baseline run')
        summary = validate(read(args.candidate), read(args.baseline))
    except (KeyError, ValueError, TypeError, OSError, OverflowError) as exc:
        p.error(str(exc))
    print(json.dumps(summary, allow_nan=False, indent=2))
    return int(args.require_targets and not summary['targets_met'])


if __name__ == '__main__':
    raise SystemExit(main())
