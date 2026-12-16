# SPDX-License-Identifier: Apache-2.0
"""Single-slot Qwen3.8 benchmark: one engine per process, compare saved JSONL offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
import q38_model as model

LLAMA_REV = 'c0bdc415ba4e845d6d26dc952148a2be50bd4201'
CONTEXT = 8192
ENGINES = ('llama', 'layer', 'tp')
PHASES = ('prefill', 'decode')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def workload(depth, steps, chunk, repeats):
    require(all(type(n) is int and n > 0 for n in (depth, steps, chunk, repeats))
            and depth + steps <= CONTEXT and chunk <= CONTEXT and repeats <= 100,
            'need positive sizes, depth + steps <= 8192, chunk <= 8192 and repeats <= 100')
    return dict(depth=depth, steps=steps, chunk=chunk, repeats=repeats)


def valid_ids(ids, count):
    return (isinstance(ids, list) and len(ids) == count and
            all(type(i) is int and 0 <= i < model.ACTIVE_VOCAB for i in ids))


def prompt(tokenizer, depth, path=None):
    # A deterministic public text, not random IDs or a string of padding tokens.
    if path is None:
        text = ''.join(
            f'Day {day}: The library received {7 * day % 53 + 10} books and lent '
            f'{3 * day % 19 + 1} to readers. The staff checked the shelves at noon.\n'
            for day in range(1, 401))
    else:
        text = path.read_bytes().decode('utf-8')
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:depth]
    require(valid_ids(ids, depth), 'insufficient text or token outside active vocabulary')
    return ids


def encode_ids(ids):
    return (' '.join(map(str, ids)) + '\n').encode('ascii')


def profile(engine, kv, sizes, digest):
    require(engine in ENGINES and kv in ('fp16', 'seal4') and (engine != 'llama' or kv == 'fp16'),
            'invalid engine or KV type (llama requires fp16)')
    require(isinstance(digest, str) and len(digest) == 64 and
            all(c in '0123456789abcdef' for c in digest), 'bad prompt digest')
    return dict(event='ready', engine=engine, kv=kv, slots=1, context=CONTEXT, gpus=2,
                gpu='V100', gguf_sha256=model.FILES[model.GGUF][1],
                tokenizer_sha256=model.FILES['tokenizer.json'][1], input_sha256=digest,
                llama_rev=LLAMA_REV if engine == 'llama' else None, **sizes)


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def measure(target, sync, ids, steps, chunk, trial):
    target.reset(0)
    sync()
    depth = len(ids)
    chain = [None] * (steps + 1)
    start = perf_counter()
    for pos in range(0, depth, chunk):
        chain[0] = target.greedy(0, ids[pos:pos+chunk], 'prefill')
    sync()
    pp = perf_counter() - start
    require(target.position == depth, 'wrong prefill length')
    start = perf_counter()
    for i in range(steps):
        chain[i+1] = target.greedy(0, [chain[i]], 'decode')
    sync()
    tg = perf_counter() - start
    require(target.position == depth + steps, 'wrong decode length')
    return dict(event='result', trial=trial, chain=chain, end_per_slot=target.position,
                prefill_s=pp, decode_s=tg, prefill_tps=depth/pp, decode_tps=steps/tg)


def native(binary, folder, ids, ready):
    require(binary is not None, 'run llama needs --llama-bin')
    fields = ('depth', 'steps', 'chunk', 'repeats')
    cmd = [binary.resolve(), folder / model.GGUF, *(str(ready[k]) for k in fields)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(encode_ids(ids))
        proc.stdin.close()
        header = proc.stdout.readline()
        require(header, 'llama driver did not become ready; check stderr')
        require(json.loads(header) == {k: ready[k] for k in (
            'event', 'llama_rev', 'context', 'slots', 'kv', *fields)}, 'llama profile mismatch')
        emit(ready)
        for line in proc.stdout:
            yield json.loads(line)
        require(proc.wait() == 0, 'llama driver failed')


def mneme(tensors, ids, ready):
    import cupy as cp
    require(cp.cuda.runtime.getDeviceCount() == 2, 'expected exactly two visible GPUs')
    devices = [cp.cuda.Device(i) for i in range(2)]
    for device in devices:
        name = cp.cuda.runtime.getDeviceProperties(device.id)['name']
        require('V100' in str(name) and device.compute_capability == '70', 'expected V100')
        print(f'GPU {device.id}: {name}', file=sys.stderr)

    def sync():
        for device in devices:
            device.synchronize()

    factory = model.Target
    if ready['engine'] == 'tp':
        from q38_tp import TPTarget
        factory = TPTarget
    target = factory(tensors, context=CONTEXT, kv=ready['kv'])
    require(tuple(target.slots) == (0,) and target.context == CONTEXT and
            target.active_vocab == model.ACTIVE_VOCAB and target.chunk >= ready['chunk'],
            'wrong target profile or chunk too large')
    emit(ready)
    for trial in range(ready['repeats'] + 1):
        yield measure(target, sync, ids, ready['steps'], ready['chunk'], trial)


def validate(row, ready, trial):
    require(row['event'] == 'result' and type(row['trial']) is int and row['trial'] == trial
            and row['end_per_slot'] == ready['depth'] + ready['steps'], 'wrong trial or cache length')
    require(valid_ids(row['chain'], ready['steps'] + 1), 'invalid greedy chain')
    for phase, count in zip(PHASES, ('depth', 'steps')):
        seconds, rate = row[phase+'_s'], row[phase+'_tps']
        require(all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (seconds, rate))
                and math.isclose(rate, ready[count]/seconds, rel_tol=1e-9), 'bad timing')


def stable(chains):
    return all(chain == chains[0] for chain in chains[1:])


def run(args):
    sizes = workload(args.depth, args.steps, args.chunk, args.repeats)
    require((args.engine == 'llama') == (args.llama_bin is not None),
            '--llama-bin is required only for llama')
    require(args.engine != 'llama' or args.kv == 'fp16', 'llama requires fp16')
    tokenizer, tensors = model.inputs(args.model)
    ids = prompt(tokenizer, args.depth, args.text)
    ready = profile(args.engine, args.kv, sizes, hashlib.sha256(encode_ids(ids)).hexdigest())
    rows = (native(args.llama_bin, args.model, ids, ready) if args.engine == 'llama'
            else mneme(tensors, ids, ready))
    chains = []
    for trial, row in enumerate(rows):
        validate(row, ready, trial)
        emit(row)
        chains.append(row['chain'])
    require(len(chains) == args.repeats + 1, 'incomplete or extra trials')
    emit(dict(event='done', stable=stable(chains)))


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    require(len(rows) >= 4, 'missing warmup, trials or completion')
    ready, *results, done = rows
    sizes = workload(*(ready[k] for k in ('depth', 'steps', 'chunk', 'repeats')))
    require(ready == profile(ready['engine'], ready['kv'], sizes, ready['input_sha256'])
            and len(results) == ready['repeats'] + 1, 'wrong profile or incomplete run')
    for trial, row in enumerate(results):
        validate(row, ready, trial)
    chains = [row['chain'] for row in results]
    require(done['event'] == 'done' and done['stable'] is stable(chains), 'wrong stability marker')
    rates = {k: median(row[k] for row in results[1:]) for k in ('prefill_tps', 'decode_tps')}
    return ready, rates, chains


def compare(llama, candidate):
    a, baseline, ref = load(llama)
    b, current, out = load(candidate)
    require(a['engine'] == 'llama' and b['engine'] in ('layer', 'tp'), 'expected llama then layer or tp')
    require(all(a[k] == b[k] for k in a if k not in ('engine', 'kv', 'llama_rev')),
            'different inputs or workloads')
    chains = []
    for trial in range(1, len(ref)):
        mismatches = [i for i, (x, y) in enumerate(zip(ref[trial], out[trial], strict=True)) if x != y]
        total = len(ref[trial])
        chains.append(dict(trial=trial, total=total, matched=total-len(mismatches),
                           first_mismatch=mismatches[0] if mismatches else None, mismatches=mismatches))
    return dict(llama=dict(a, stable=stable(ref), **baseline),
                candidate=dict(b, stable=stable(out), **current), same_kv=a['kv'] == b['kv'],
                throughput_gain_pct={k: 100 * (current[k]/baseline[k] - 1) for k in baseline},
                chains=chains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    bench = commands.add_parser('run')
    bench.add_argument('engine', choices=ENGINES)
    bench.add_argument('model', type=Path, help='directory with pinned GGUF and tokenizer.json')
    bench.add_argument('--llama-bin', type=Path, help='compiled q38_llama.cpp (llama only)')
    bench.add_argument('--kv', choices=('fp16', 'seal4'), default='fp16')
    bench.add_argument('--text', type=Path, help='optional raw UTF-8 file instead of built-in public input')
    bench.add_argument('--depth', type=int, default=512)
    bench.add_argument('--steps', type=int, default=32)
    bench.add_argument('--chunk', type=int, default=128)
    bench.add_argument('--repeats', type=int, default=3)
    pair = commands.add_parser('compare')
    pair.add_argument('llama', type=Path)
    pair.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if args.cmd == 'compare':
        print(json.dumps(compare(args.llama, args.candidate), indent=2, allow_nan=False))
    else:
        run(args)


if __name__ == '__main__':
    main()
