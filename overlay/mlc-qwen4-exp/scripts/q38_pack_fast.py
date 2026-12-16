# SPDX-License-Identifier: Apache-2.0
"""Offline SM70 FP32 projection layouts. One cache per device, not global.

S1/S2 cache only exact scale and minimum products; P1/P2 also interleave
two blocks' payloads. The suffix is rows/warp. Weights must stay immutable.
Call prepare before graph capture and keep the cache alive through replay.
"""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

import q38_quant as quant


_TYPES = (12, 13, 23)
_MODES = ('S1', 'S2', 'P1', 'P2')
_WARPS = 4


@cp.memoize(for_each_device=True)
def _kernels():
    root = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    code = '\n'.join((root / name).read_text(encoding='utf-8')
                     for name in ('vector.cu', 'pack_fast.cu'))
    names = {}
    for q in _TYPES:
        for mode in _MODES:
            layout, rows = mode
            pair = 'true' if layout == 'P' else 'false'
            names[q, layout] = f'pack_factors<{q},{pair}>'
            names[q, mode] = f'packed_gemv<{q},{pair},{rows}>'
    module = cp.RawModule(code=code, backend='nvrtc', options=('--std=c++17',),
                          name_expressions=tuple(names.values()))
    return {key: module.get_function(name) for key, name in names.items()}


def _cost(qtype, n, k, mode):
    stride = 32 if qtype == 23 else 64
    if mode[0] == 'P':
        stride += 160 if qtype == 13 else 128
    return n * (k // 256) * stride


def _policy(qtype, n, k):
    # V100 TP2 projection trials. Do not extrapolate to unmeasured shapes.
    # Rank by marginal microseconds saved per byte, not matrix size.
    mode, saving = {
        (23, 5120, 8704): ('P2', 16.49), (23, 8704, 5120): ('P2', 8.29),
        (23, 5120, 5120): ('S2', 5.63), (23, 6144, 5120): ('S2', 4.40),
        (23, 5120, 3072): ('S2', 3.58), (13, 5120, 3072): ('S2', 2.66),
        (13, 512, 5120): ('P1', 2.97), (13, 3072, 5120): ('P1', 4.91),
        (12, 5120, 5120): ('P2', 7.68), (12, 3072, 5120): ('P1', 5.01),
        (12, 5120, 3072): ('S1', 2.25),
    }.get((qtype, n, k), (None, 0))
    return (mode, saving / _cost(qtype, n, k, mode)) if mode else (None, 0)


def _key(packed, qtype):
    return packed.data.ptr, packed.shape, qtype


class _Cache:
    def __init__(self):
        self.nbytes = 0
        self._entries = {}

    def _add(self, packed, qtype, mode):
        n, k, blocks = quant._layout(packed, qtype)
        layout, rows = mode[0], int(mode[1])
        if n % rows or (layout == 'P' and blocks % 2):
            raise ValueError('incomplete row or K tile')
        kernels = _kernels()
        data = cp.empty(_cost(qtype, n, k, mode), dtype=cp.uint8)
        count = n * blocks
        kernels[qtype, layout](((count + _WARPS - 1) // _WARPS,), (32, _WARPS),
                               (packed, data, np.int32(count)))
        tile = rows * _WARPS
        grid = ((n + tile - 1) // tile,)
        # Hold the original allocation too: the pool must not recycle a key.
        self._entries[_key(packed, qtype)] = (packed, data, kernels[qtype, mode], grid,
                                               np.int32(n), np.int32(blocks))
        self.nbytes += data.nbytes

    def linear(self, x, packed, qtype):
        """Return FP32 [1,N] or None on a cache miss (including prefill)."""
        if qtype not in _TYPES or not isinstance(packed, cp.ndarray):
            return None
        hit = self._entries.get(_key(packed, qtype))
        if hit is None or packed.dtype != cp.uint8 or not packed.flags.c_contiguous:
            return None
        src, data, kernel, grid, n, blocks = hit
        if src.device.id != cp.cuda.runtime.getDevice() or packed.device.id != src.device.id:
            return None
        quant._matrix(x, cp.float32, 'x')
        if x.shape != (1, int(blocks) * 256) or x.data.ptr % 16:
            return None
        out = cp.empty((1, int(n)), dtype=cp.float32)
        kernel(grid, (32, _WARPS), (x, src, data, out, n, blocks))
        return out


def prepare(matrices, budget_bytes):
    """Pack immutable (uint8 [N,rowbytes], qtype) pairs on the current GPU.

    No host weight copy, activation quantization, or GPU staging buffer. Count
    persistent extra tensor bytes only; the caller still owns its GGML inputs.
    Finish packing before returning so captures can use other streams.
    """
    budget = operator.index(budget_bytes)
    if budget < 0:
        raise ValueError('budget_bytes must be nonnegative')
    cache = _Cache()
    if not budget:
        return cache
    candidates = {}
    for packed, qtype in matrices:
        if qtype not in _TYPES or not isinstance(packed, cp.ndarray):
            continue
        n, k, blocks = quant._layout(packed, qtype)
        if not n or not k or packed.data.ptr % (8 if qtype == 23 else 16):
            continue
        mode, score = _policy(qtype, n, k)
        if mode is None:
            continue
        size = _cost(qtype, n, k, mode)
        if n * blocks <= 0x7fffffff and size <= budget:
            candidates[_key(packed, qtype)] = (score, size, packed, qtype, mode)
    for _, size, packed, qtype, mode in sorted(candidates.values(), key=lambda c: -c[0]):
        if cache.nbytes + size <= budget:
            cache._add(packed, qtype, mode)
    if cache.nbytes:
        cp.cuda.get_current_stream().synchronize()
    return cache
