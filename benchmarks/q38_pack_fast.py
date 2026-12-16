# SPDX-License-Identifier: Apache-2.0
"""Compare singleton FP32 CUDA graphs; original GGML bytes / time for GB/s.

python benchmarks/q38_pack_fast.py
python benchmarks/q38_pack_fast.py work/qwen38/Qwen3.8-27B-UD-Q4_K_M.gguf

Without GGUF use random finite blocks and the pinned TP2 projection counts.
Times exclude offline packing. S: FP32 sidecar; P: paired payload+factors;
1/2: rows per warp. One rank, three formats only, not end-to-end throughput.
"""

import argparse
from pathlib import Path
import sys

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import q38_pack_fast as fast
import q38_quant as quant
import q38_vector as vector


def _synthetic():
    shapes = ((8704, 5120), (5120, 8704), (5120, 5120), (3072, 5120),
              (5120, 3072), (6144, 5120), (512, 5120))
    counts = {23: (72, 27, 11, 15, 7, 10, 0), 13: (31, 22, 16, 15, 44, 2, 12),
              12: (17, 9, 20, 18, 4, 4, 1)}
    rng = np.random.default_rng(38)
    for q, freqs in counts.items():
        for (n, k), count in zip(shapes, freqs):
            if not count:
                continue
            a = rng.integers(0, 256, (n, k // 256, quant._FORMATS[q][1]), dtype=np.uint8)
            d = rng.uniform(-0.0005, 0.0005, (*a.shape[:2], 1 if q == 23 else 2))
            a[:, :, :2*d.shape[2]] = d.astype(np.float16).view(np.uint8)
            yield q, a.reshape(n, -1), count


def _weights(path, rank):
    import gguf
    from q38_tp import _shard

    examples, counts = {}, {}
    for tensor in gguf.GGUFReader(path).tensors:
        q = int(tensor.tensor_type)
        if q not in fast._TYPES or not tensor.name.startswith('blk.'):
            continue
        _, index, name = tensor.name.split('.', 2)
        if int(index) >= 64:
            continue
        key = q, name, tuple(tensor.shape)
        examples.setdefault(key, tensor)
        counts[key] = counts.get(key, 0) + 1
    grouped = {}
    for key, tensor in examples.items():
        q, name, _ = key
        raw = _shard(tensor, name, rank).data
        shape = q, raw.shape
        grouped[shape] = raw, counts[key] + grouped.get(shape, (None, 0))[1]
    for (q, _), (raw, count) in grouped.items():
        yield q, raw, count


def measure(raw, q, args):
    p = cp.asarray(raw, blocking=True)
    n, k, _ = quant._layout(p, q)
    x = cp.asarray(np.random.default_rng(38).standard_normal((1, k), dtype=np.float32))
    stream = cp.cuda.get_current_stream()
    graphs = []
    for mode in ('ref', *fast._MODES):
        cache = fast._Cache()
        if mode == 'ref':
            fn = vector.linear
        else:
            cache._add(p, q, mode)
            fn = cache.linear
        fn(x, p, q)
        stream.synchronize()
        stream.begin_capture()
        y = fn(x, p, q)
        graph = stream.end_capture()
        for _ in range(5):
            graph.launch(stream)
        got = y.get()
        if not np.isfinite(got).all():
            raise FloatingPointError(f'{mode}: nonfinite output')
        if mode == 'ref':
            ref = got
        else:
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32),
                                          err_msg=f'{mode}: {q=} {n=} {k=}')
        graphs.append((graph, cache, y))  # retain graph inputs and outputs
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
    return n, k, dict(zip(('ref', *fast._MODES), np.median(samples, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', nargs='?', type=Path)
    parser.add_argument('--rank', type=int, choices=(0, 1), default=0)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--budget-mib', type=int, default=2048)
    args = parser.parse_args()
    if min(args.rounds, args.iters) <= 0 or args.budget_mib < 0:
        parser.error('need positive rounds/iters and nonnegative budget')
    if vector.DP4A:
        raise RuntimeError('benchmark needs FP32 vector.linear')
    cases = _weights(args.gguf, args.rank) if args.gguf else _synthetic()
    names = {12: 'Q4_K', 13: 'Q5_K', 23: 'IQ4_XS'}
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    print(f"{device['name']} TP=2 rank={args.rank} {args.rounds}x{args.iters} graph replays")
    print('format      N x K     count', ''.join(f'{m:>9}_us' for m in ('ref', *fast._MODES)),
          ' best    GB/s ref best  bitwise')
    base, options = 0.0, []
    with cp.cuda.Stream(non_blocking=True):
        for q, raw, count in cases:
            n, k, us = measure(raw, q, args)
            best = min(us, key=us.get)
            gbps = raw.nbytes / 1000
            print(f'{names[q]:6} {n:6}x{k:<6} {count:4}', ''.join(f'{t:12.2f}' for t in us.values()),
                  f'{best:>4}  {gbps/us["ref"]:7.1f} {gbps/us[best]:6.1f}   PASS', flush=True)
            base += count * us['ref']
            mode, score = fast._policy(q, n, k)
            if mode is not None:
                options.append((score, fast._cost(q, n, k, mode), count, us['ref'] - us[mode]))
    used, saved = 0, 0.0
    for _, size, count, delta in sorted(options, key=lambda c: -c[0]):
        selected = min(count, ((args.budget_mib << 20) - used) // size)
        used += selected * size
        saved += selected * delta
    print(f'FP32 three-format TP2 estimate, fixed policy, {used / 2**20:.2f} MiB extra:'
          f' {base / 1000:.3f} -> {(base-saved) / 1000:.3f} ms; saved {saved / 1000:.3f} ms')


if __name__ == '__main__':
    main()
