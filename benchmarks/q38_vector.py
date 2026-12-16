# SPDX-License-Identifier: Apache-2.0
"""Time one rank's singleton graphs, including on-device activation packing.

python benchmarks/q38_vector.py
python benchmarks/q38_vector.py work/qwen38/Qwen3.8-27B-UD-Q4_K_M.gguf

Without a model: random valid blocks at TP2 FFN shapes. With a GGUF: time
one representative matrix of each (format, local N, local K) and report a
count-weighted estimate. Not a full TP run: excludes other types, transfers,
residuals, attention, synchronization and Python scheduling between layers.
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import q38_quant as quant
import q38_vector as vector


def _synthetic(tp):
    rng = np.random.default_rng(38)
    for qtype in vector._ALIGN:
        size = quant._FORMATS[qtype][1]
        for n, k in ((17408 // tp, 5120), (5120, 17408 // tp)):
            a = rng.integers(0, 256, (n, k // 256, size), dtype=np.uint8)
            off = 208 if qtype == 14 else 0
            cols = 2 if qtype in (12, 13) else 1
            d = rng.uniform(0.0001, 0.0005, (*a.shape[:2], cols)).astype(np.float16)
            a[:, :, off:off + 2 * cols] = d.view(np.uint8)
            yield qtype, a.reshape(n, -1), 1


def _weights(path, tp, rank):
    import gguf
    from q38_tp import _COLUMN_TILES, _shard

    examples, counts = {}, Counter()
    for t in gguf.GGUFReader(path).tensors:
        qtype = int(t.tensor_type)
        if qtype not in vector._ALIGN or t.name.startswith('blk.64.') or t.name == 'token_embd.weight':
            continue
        name = t.name.split('.', 2)[2] if t.name.startswith('blk.') else t.name
        key = qtype, tuple(t.shape), name in _COLUMN_TILES
        examples.setdefault(key, (name, t))
        counts[key] += 1
    for key, (name, t) in examples.items():
        yield key[0], t.data if tp == 1 else _shard(t, name, rank).data, counts[key]


def measure(raw, qtype, args):
    p = cp.asarray(raw, blocking=True)
    n, k, _ = quant._layout(p, qtype)
    x = cp.asarray(np.random.default_rng(38).standard_normal((1, k), dtype=np.float32))
    stream = cp.cuda.get_current_stream()
    graphs, errors = [], []
    for mode in ('old', 'f32', 'dp4a'):
        vector.DP4A = mode == 'dp4a'
        fn = quant.linear if mode == 'old' else vector.linear
        # Warm compilation and the pool. Kernels (including Q8 packing) are
        # captured together; no unrelated allocations race the graph scratch.
        fn(x, p, qtype)
        stream.synchronize()
        stream.begin_capture()
        y = fn(x, p, qtype)
        graph = stream.end_capture()
        for _ in range(4):
            graph.launch(stream)
        got = y.get().astype(np.float64)
        if not np.isfinite(got).all():
            raise FloatingPointError(f'{mode}: nonfinite output')
        if mode == 'old':
            ref = got
        else:
            errors.append(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
        graphs.append((graph, y))
    start, end = cp.cuda.Event(), cp.cuda.Event()
    samples = np.empty((args.rounds, len(graphs)))
    for r in range(args.rounds):
        for i in range(len(graphs)):
            j = (r + i) % len(graphs)
            graph = graphs[j][0]
            start.record(stream)
            for _ in range(args.iters):
                graph.launch(stream)
            end.record(stream)
            end.synchronize()
            samples[r, j] = 1000 * cp.cuda.get_elapsed_time(start, end) / args.iters
    return n, k, np.median(samples, axis=0), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', nargs='?', type=Path)
    parser.add_argument('--tp', type=int, choices=(1, 2), default=2)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()
    if not (0 <= args.rank < args.tp and args.rounds > 0 and args.iters > 0):
        parser.error('need 0 <= rank < tp and positive rounds/iters')
    cases = _weights(args.gguf, args.tp, args.rank) if args.gguf else _synthetic(args.tp)
    names = {12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 23: 'IQ4_XS'}
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    print(f"{device['name']} TP={args.tp} rank={args.rank} {args.rounds}x{args.iters} graph replays")
    print('format      N x K     count    old_us    f32_us   dp4a_us   GB/s f32 dp4a   relL2 f32 dp4a')
    total_bytes, total_us = 0, np.zeros(3)
    with cp.cuda.Stream(non_blocking=True):
        for qtype, raw, count in cases:
            n, k, us, errors = measure(raw, qtype, args)
            gbps = raw.nbytes / (us * 1000)
            print(f'{names[qtype]:6} {n:6}x{k:<6} {count:4} {us[0]:9.2f} {us[1]:9.2f} {us[2]:9.2f}'
                  f'   {gbps[1]:6.1f} {gbps[2]:6.1f}   {errors[0]:.2e} {errors[1]:.2e}', flush=True)
            total_us += count * us
            total_bytes += count * raw.nbytes
    if args.gguf:
        print(f'Four-format estimate ({total_bytes / 1e9:.3f} GB of weights, not end-to-end):'
              f' old {total_us[0]/1000:.3f} ms, f32 {total_us[1]/1000:.3f} ms,'
              f' dp4a {total_us[2]/1000:.3f} ms')


if __name__ == '__main__':
    main()
