# SPDX-License-Identifier: Apache-2.0
"""Singleton projections over unmodified GGML weights (CuPy, SM70).

Default: FP32 activations and accumulation, reordered reductions. DP4A is
opt-in before warmup / graph capture; it additionally quantizes activations
to symmetric int8 in groups of 32, with FP32 scales (not bitwise GGML Q8_1).
"""

from pathlib import Path

import cupy as cp
import numpy as np

import q38_quant as quant


DP4A = False
_ALIGN = {12: 16, 13: 16, 14: 2, 23: 8}
_WARPS = 4


@cp.memoize(for_each_device=True)
def _kernels(integer):
    path = Path(__file__).resolve().parents[1] / 'cpp/qwen38/vector.cu'
    names = {q: f'vector_gemv<{q},{quant._FORMATS[q][1]},{str(integer).lower()}>'
             for q in _ALIGN}
    if integer:
        names['quantize'] = 'quantize_x'
    module = cp.RawModule(code=path.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',), name_expressions=tuple(names.values()))
    return {q: module.get_function(name) for q, name in names.items()}


def linear(x, packed, qtype):
    """Compute FP32 [1,N] from FP32 [1,K] and packed uint8 [N,rowbytes]."""
    if qtype not in _ALIGN:
        raise ValueError(f'unsupported vector GGML type: {qtype}')
    n, k, blocks = quant._layout(packed, qtype)
    quant._matrix(x, cp.float32, 'x')
    if x.shape != (1, k):
        raise ValueError(f'expected x of shape (1, {k}), got {x.shape}')
    if not (n and k):
        return cp.zeros((1, n), dtype=cp.float32)

    # Ordinary allocations and full rows already satisfy these alignments.
    # Support arbitrary contiguous byte offsets without unsafe vector loads.
    if packed.data.ptr % _ALIGN[qtype]:
        packed = packed.copy()
    if x.data.ptr % 16:
        x = x.copy()
    integer = bool(DP4A)
    kernels = _kernels(integer)
    if integer:
        groups = k // 32
        qx = cp.empty(groups * 9, dtype=cp.int32)
        kernels['quantize'](((groups + _WARPS - 1) // _WARPS,), (32, _WARPS),
                            (x, qx, np.int32(groups)))
        x = qx
    out = cp.empty((1, n), dtype=cp.float32)
    kernels[qtype](((n + _WARPS - 1) // _WARPS,), (32, _WARPS),
                   (x, packed, out, np.int32(n), np.int32(blocks)))
    return out
