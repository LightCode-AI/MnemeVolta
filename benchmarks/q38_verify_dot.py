# SPDX-License-Identifier: Apache-2.0
"""One-rank projection graphs: one decode, B decodes, shared verification.

python benchmarks/q38_verify_dot.py
python benchmarks/q38_verify_dot.py work/qwen38/Qwen3.8-27B-UD-Q4_K_M.gguf --rows 6

Default: synthetic FFNs. With GGUF: one representative per projection layout,
including the output head and the resident FP16 expansions. The weighted sum
is not end-to-end: excludes GDN rates, attention, links and all non-dot work.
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
import q38_verify_dot as verify


_NAMES = {12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 23: 'IQ4_XS', 1: 'FP16', 8: 'Q8_0', 20: 'IQ4_NL'}


def _synthetic(tp):
    rng = np.random.default_rng(38)
    for qtype in _NAMES:
        for n, k in ((17408 // tp, 5120), (5120, 17408 // tp)):
            if qtype == 1:
                a = rng.standard_normal((n, k), dtype=np.float32).astype(np.float16)
            else:
                values, size = quant._FORMATS[qtype]
                a = rng.integers(0, 256, (n, k // values, size), dtype=np.uint8)
                off = 208 if qtype == 14 else 0
                cols = 2 if qtype in (12, 13) else 1
                d = rng.uniform(0.0001, 0.0005, (*a.shape[:2], cols)).astype(np.float16)
                a[:, :, off:off + 2 * cols] = d.view(np.uint8)
            yield cp.asarray(a.reshape(n, -1), blocking=True), qtype, 1


def _weights(path, tp, rank):
    import gguf
    from q38_model import _weights as upload
    from q38_tp import _COLUMN_TILES, _shard

    examples, counts = {}, Counter()
    for t in gguf.GGUFReader(path).tensors:
        if t.name.startswith('blk.64.') or t.tensor_type.name == 'F32':
            continue
        name = t.name.split('.', 2)[2] if t.name.startswith('blk.') else t.name
        if name in ('token_embd.weight', 'ssm_alpha.weight', 'ssm_beta.weight'):
            continue
        key = int(t.tensor_type), tuple(t.shape), name in _COLUMN_TILES
        examples.setdefault(key, (name, t))
        counts[key] += 1
    for key, (name, t) in examples.items():
        p, qtype = upload(t if tp == 1 else _shard(t, name, rank))
        yield p, qtype, counts[key]


def measure(p, qtype, args):
    n, k, _ = quant._layout(p, qtype)
    batch = getattr(args, 'rows', 4)
    x = cp.asarray(np.random.default_rng(38).standard_normal((batch, k), dtype=np.float32))
    stream = cp.cuda.get_current_stream()

    def run(rows):
        if rows == 0:
            if getattr(args, 'single_channel', False):
                return [verify._linear(x, p, qtype, single_channel=True)]
            return [verify.linear_rows(x, p, qtype)]
        return [quant.linear(x[t:t + 1], p, qtype) for t in range(rows)]

    # Keep all graph outputs alive; don't charge a concatenation to B decodes.
    graphs, results = [], []
    for rows in (1, batch, 0):
        # Some verification plans stage the input before the dot. Retain
        # this graph's private workspace just like the TP2 replay engine.
        pool = cp.cuda.MemoryPool()
        with cp.cuda.using_allocator(pool.malloc):
            run(rows)
            stream.synchronize()
            stream.begin_capture()
            try:
                outputs = run(rows)
            finally:
                graph = stream.end_capture()
        for _ in range(4):
            graph.launch(stream)
        results.append(np.concatenate([y.get() for y in outputs]))
        graphs.append((graph, outputs, pool))
    if not np.isfinite(results[1]).all():
        raise FloatingPointError(f'nonfinite reference: {_NAMES[qtype]} {n}x{k}')
    np.testing.assert_array_equal(results[2].view(np.uint32), results[1].view(np.uint32),
                                  err_msg=f'{_NAMES[qtype]} {n}x{k}: not bitwise equal')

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
    return n, k, np.median(samples, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', nargs='?', type=Path)
    parser.add_argument('--tp', type=int, choices=(1, 2), default=2)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--rows', type=int, choices=(2, 3, 4, 6), default=4)
    parser.add_argument('--single-channel', action='store_true',
                        help='disable output-channel pairing in the verification kernel')
    parser.add_argument('--resources', action='store_true',
                        help='print verification registers and local memory per thread')
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()
    if not (0 <= args.rank < args.tp and args.rounds > 0 and args.iters > 0):
        parser.error('need 0 <= rank < tp and positive rounds/iters')
    quant.VECTOR, vector.DP4A = True, False
    cases = _weights(args.gguf, args.tp, args.rank) if args.gguf else _synthetic(args.tp)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    print(f"{device['name']} TP={args.tp} rank={args.rank} {args.rounds}x{args.iters} graph replays")
    if args.single_channel:
        print('Single output channel per warp')
    if args.resources:
        short = verify._USE_SHORT and args.rows in (2, 3) and not args.single_channel
        kernels = dict(verify._kernels(args.rows, short))
        if args.rows == 6 and verify._USE_SIX and not args.single_channel:
            kernels.update(verify._six_kernels())
        for key, kernel in kernels.items():
            print(f'B{args.rows} {key}: regs={kernel.num_regs} local_bytes={kernel.local_size_bytes}')
    print(f'format      N x K     count     1x_us     {args.rows}x_us  verify_us  speedup  verify/1x  GB/s')
    total_bytes, total_us = 0, np.zeros(3)
    with cp.cuda.Stream(non_blocking=True):
        for p, qtype, count in cases:
            n, k, us = measure(p, qtype, args)
            one, serial, shared = us
            print(f'{_NAMES[qtype]:6} {n:6}x{k:<6} {count:4} {one:9.2f} {serial:9.2f} {shared:10.2f}'
                  f' {serial/shared:7.2f}x {shared/one:8.2f}x {p.nbytes/(shared*1000):6.1f}', flush=True)
            total_us += count * us
            total_bytes += count * p.nbytes
    if args.gguf:
        one, serial, shared = total_us / 1000
        print(f'Projection-only estimate ({total_bytes / 1e9:.3f} GB, not end-to-end):'
              f' 1x {one:.3f} ms, {args.rows}x {serial:.3f} ms, verify {shared:.3f} ms,'
              f' {serial/shared:.2f}x speedup, verify/1x {shared/one:.2f}x')


if __name__ == '__main__':
    main()
