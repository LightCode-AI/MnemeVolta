# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 packed prefill, on the current CuPy device and stream.

Q38_PP_MIB=96 fits a whole TP2 FFN (85 MiB). Q38_PP_OVERLAP=1 splits this
same budget between two tiles to pipeline unpack with GEMM. Q38_PP_ALGO=-1
uses the CUDA 11+ cuBLAS heuristic, which already considers Tensor Cores;
99 or 100..115 can be benchmarked explicitly on Volta. Set before import.
"""

import os
from pathlib import Path
import threading

import cupy as cp
import numpy as np

import q38_quant as quant


_SCRATCH_BYTES = int(os.environ.get('Q38_PP_MIB', '96')) << 20
_OVERLAP_BYTES = 16 << 20
OVERLAP = os.environ.get('Q38_PP_OVERLAP', '0') == '1'
ALGO = int(os.environ.get('Q38_PP_ALGO', '-1'))
if _SCRATCH_BYTES <= 0 or (ALGO != -1 and not 99 <= ALGO <= 115):
    raise ValueError('Expected Q38_PP_MIB > 0 and Q38_PP_ALGO = -1 or 99..115')

_ALIGN = {8: 2, 12: 16, 13: 16, 14: 2, 20: 2, 23: 8}
_ONE = np.array(1, dtype=np.float32)
_ZERO = np.array(0, dtype=np.float32)


@cp.memoize(for_each_device=True)
def _kernels():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/pp.cu'
    names = {q: f'unpack_pp<{q},{quant._FORMATS[q][1]}>' for q in _ALIGN}
    names['cast'] = 'cast_pp'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',), name_expressions=tuple(names.values()))
    return {key: module.get_function(name) for key, name in names.items()}


def _cast(x):
    if x.data.ptr % 16 or x.size % 4:
        return x.astype(cp.float16)
    out = cp.empty(x.shape, dtype=cp.float16)
    count = x.size // 4
    _kernels()['cast'](((count + 255) // 256,), (256,), (x, out, np.uint64(count)))
    return out


def _unpack(packed, qtype, tile, count, stream):
    if packed.data.ptr % _ALIGN[qtype]:
        # Byte-offset GGML views are valid. Use the scalar decoder, including
        # on a producer stream if a large unaligned view was passed in.
        with stream:
            quant._unpack(packed, qtype, tile, count)
        return
    per_cta = 16 if qtype in (8, 20) else 4
    _kernels()[qtype](((count + per_cta - 1) // per_cta,), (128,),
                      (packed, tile, np.uint64(count)), stream=stream)


def _scratch(n, k, overlap):
    # Balance partial matrices over whole 128-row tiles, instead of breaking
    # alignment at floor(budget / rowbytes), e.g. 6553 for the old 64 MiB.
    budget = _SCRATCH_BYTES
    while True:
        limit = max(1, budget // (2 * k))
        slots = 2 if overlap and min(limit, n) >= 256 else 1
        limit //= slots
        if slots == 1 and n <= limit:
            rows = n
        elif limit < 128:
            rows = limit
        else:
            limit -= limit % 128
            parts = max(slots, (n + limit - 1) // limit)
            rows = ((n + parts * 128 - 1) // (parts * 128)) * 128
        try:
            buf = cp.empty((slots, rows, k), dtype=cp.float16)
            return tuple(buf[i] for i in range(slots))
        except cp.cuda.memory.OutOfMemoryError:
            if rows == 1:
                raise
            budget //= 2


@cp.memoize(for_each_device=True)
def _pipeline(worker):
    # Separate events per CPU worker and GPU. No persistent device scratch.
    producer = cp.cuda.Stream(non_blocking=True)
    start, ready, used0, used1 = (cp.cuda.Event(disable_timing=True) for _ in range(4))
    return producer, start, ready, (used0, used1)


def _gemm(handle, x16, tile, out, first, rows):
    m, k = x16.shape
    n = out.shape[1]
    blas, rt = cp.cuda.cublas, cp.cuda.runtime
    algo = ALGO
    if algo != -1 and ((m | n | k | rows) % 8 or tile.data.ptr % 16):
        algo = blas.CUBLAS_GEMM_DEFAULT
    # Column-major C^T = W X^T. Keep the full ldc across tiles so no
    # concatenation, transpose, or FP16 output buffer is needed.
    blas.gemmEx(handle, blas.CUBLAS_OP_T, blas.CUBLAS_OP_N, rows, m, k,
                _ONE.ctypes.data, tile.data.ptr, rt.CUDA_R_16F, k,
                x16.data.ptr, rt.CUDA_R_16F, k,
                _ZERO.ctypes.data, out.data.ptr + first * 4, rt.CUDA_R_32F, n,
                blas.CUBLAS_COMPUTE_32F, algo)


class TileProjections:
    """Keep one sublayer's unpacked TP weights on one ordered compute stream.

    All tiles use the same FP16 matrix and the same cuBLAS call as linear().
    A new instance is required at each rank and each attention/FFN boundary.
    Never retain an arena across requests or share it across streams.
    """

    def __init__(self):
        self._tiles = {}
        self._device = cp.cuda.runtime.getDevice()
        self._stream = cp.cuda.get_current_stream()

    def __call__(self, x, matrix):
        packed, qtype = matrix
        if self._device != cp.cuda.runtime.getDevice() or self._stream.ptr != cp.cuda.get_current_stream().ptr:
            raise ValueError('Weight reuse needs the original compute stream and GPU')
        if not quant.FAST_PP or len(x) < 512:
            return quant.linear(x, packed, qtype)
        return linear(x, packed, qtype, _reuse=self._tiles)


def linear(x, packed, qtype, *, _reuse=None):
    """As q38_quant.linear: FP32 [M,K] @ GGML [N,K].T -> FP32 [M,N]."""
    n, k, blocks = quant._layout(packed, qtype)
    quant._matrix(x, cp.float32, 'x')
    m, width = x.shape
    if width != k:
        raise ValueError(f'x has {width} columns but packed weights have {k}')
    if not (m and n and k):
        return cp.zeros((m, n), dtype=cp.float32)
    out = cp.empty((m, n), dtype=cp.float32)
    if m == 1:
        kernel, grid, block = quant._gemv_kernel(packed, qtype, quant.FAST_GEMV)
        kernel(grid, block, (x, packed, out, np.int32(n), np.int32(blocks)))
        return out

    stream = cp.cuda.get_current_stream()
    handle = cp.cuda.device.get_cublas_handle()
    cp.cuda.cublas.setStream(handle, stream.ptr)
    x16 = _cast(x)
    if qtype == 1:
        _gemm(handle, x16, packed, out, 0, n)
        return out

    if (_reuse is not None and not OVERLAP and not stream.is_capturing()
            and 2 * n * k <= _SCRATCH_BYTES):
        key = (id(packed), qtype)
        if key not in _reuse:
            try:
                tile = cp.empty((n, k), dtype=cp.float16)
            except cp.cuda.memory.OutOfMemoryError:
                # Reclaim earlier projections on this stream and use the
                # ordinary bounded tiled path, which can halve its allocation.
                _reuse.clear()
            else:
                _unpack(packed, qtype, tile, n * blocks, stream)
                _reuse[key] = packed, tile  # retain identity for the cache key
        if key in _reuse:
            _gemm(handle, x16, _reuse[key][1], out, 0, n)
            return out

    overlap = OVERLAP and n * k * 2 >= _OVERLAP_BYTES and not stream.is_capturing()
    tiles = _scratch(n, k, overlap)
    rows = tiles[0].shape[0]
    producer = stream
    if len(tiles) == 2:
        producer, start, ready, used = _pipeline(threading.get_ident())
        # Packed data and all pooled allocations originate on the caller's
        # stream. Every producer launch is joined back onto that stream before
        # the corresponding GEMM, including the last launch before returning.
        start.record(stream)
        producer.wait_event(start)
    for i, first in enumerate(range(0, n, rows)):
        nr = min(n - first, rows)
        slot = i % len(tiles)
        if len(tiles) == 2 and i >= 2:
            producer.wait_event(used[slot])
        _unpack(packed[first:first + nr], qtype, tiles[slot], nr * blocks, producer)
        if len(tiles) == 2:
            # A CUDA wait snapshots the latest event record at submission.
            ready.record(producer)
            stream.wait_event(ready)
        _gemm(handle, x16, tiles[slot], out, first, nr)
        if len(tiles) == 2 and first + 2 * rows < n:
            used[slot].record(stream)
    return out
