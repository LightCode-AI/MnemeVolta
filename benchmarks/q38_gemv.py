# SPDX-License-Identifier: Apache-2.0
"""Compare FP32 singleton kernels on selected Qwen3.8-27B UD-Q4_K_M tensors.

Run: python benchmarks/q38_gemv.py path/to/Qwen3.8-27B-UD-Q4_K_M.gguf
Default: one TP2 rank on the current device, not an end-to-end TP benchmark.
"""

import argparse
from pathlib import Path
import sys

import cupy as cp
import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import q38_quant as quant


# Split the up/gate rows or the down/out columns (always whole GGML blocks).
CASES = ('blk.0.ffn_gate.weight', 'blk.0.ffn_down.weight', 'blk.3.ffn_gate.weight',
         'blk.0.attn_gate.weight', 'blk.0.ssm_out.weight', 'blk.1.ssm_out.weight')


def measure(packed, qtype, iters, rounds):
    n, k, blocks = quant._layout(packed, qtype)
    x = cp.asarray(np.random.default_rng(38).standard_normal((1, k), dtype=np.float32))
    calls = []
    for fast in (False, True):
        fn, grid, block = quant._gemv_kernel(packed, qtype, fast)
        out = cp.empty((1, n), dtype=cp.float32)
        args = (x, packed, out, np.int32(n), np.int32(blocks))
        for _ in range(4):
            fn(grid, block, args)
        if not fast:
            ref = out.get()
            np.testing.assert_array_equal(np.isfinite(ref), True)
        else:
            if fn is calls[0][0]:
                raise RuntimeError('fast GEMV dispatch fell back to the reference kernel')
            np.testing.assert_array_equal(out.get().view(np.uint32), ref.view(np.uint32))
        calls.append((fn, grid, block, args))

    # Exclude transfers, allocations and compilation. Interleave A/B and B/A.
    start, end = cp.cuda.Event(), cp.cuda.Event()
    samples = np.empty((rounds, 2))
    for r in range(rounds):
        for i in (r % 2, 1 - r % 2):
            fn, grid, block, args = calls[i]
            start.record()
            for _ in range(iters):
                fn(grid, block, args)
            end.record()
            end.synchronize()
            samples[r, i] = cp.cuda.get_elapsed_time(start, end) * 1000 / iters
    return n, k, *np.median(samples, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', type=Path)
    parser.add_argument('--tp', type=int, choices=(1, 2), default=2)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()
    if not (0 <= args.rank < args.tp and args.rounds > 0 and args.iters > 0):
        parser.error('need 0 <= rank < tp and positive rounds/iters')

    reader = gguf.GGUFReader(args.gguf)
    tensors = {t.name: t for t in reader.tensors}
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    print(f"{device['name']} TP={args.tp} rank={args.rank} {args.rounds}x{args.iters} launches")
    print('tensor                     format       N x K      ref_us   fast_us   ratio    FP32')
    for name in CASES:
        t = tensors[name]
        axis = 1 if name.endswith(('down.weight', 'out.weight')) else 0
        raw = np.split(t.data, args.tp, axis=axis)[args.rank]
        packed = cp.asarray(np.ascontiguousarray(raw))
        n, k, ref, fast = measure(packed, int(t.tensor_type), args.iters, args.rounds)
        print(f'{name:26} {t.tensor_type.name:8} {n:5} x {k:<5} {ref:8.2f} {fast:8.2f}'
              f'  {ref/fast:5.2f}x   identical')
        del packed


if __name__ == '__main__':
    main()
