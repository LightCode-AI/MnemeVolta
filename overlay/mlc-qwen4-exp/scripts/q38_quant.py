# SPDX-License-Identifier: Apache-2.0
"""Native GGML projection and embedding lookup for Qwen3.8, on the current CuPy device."""

from pathlib import Path

import cupy as cp
import numpy as np


# GGML id: (values per block, packed bytes per block). No GGUF runtime dependency.
_FORMATS = {
    8: (32, 34),     # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (32, 18),    # IQ4_NL
    23: (256, 136),  # IQ4_XS
}
_WARPS = 4
# Set False before graph capture to use the original one-warp-per-row GEMV.
FAST_GEMV = True
FAST_PP = False
VECTOR = False
# GGML id: (rows per warp, required packed header alignment). Block strides
# are multiples of the alignment, including when a TP rank holds fewer blocks.
_FAST = {12: (4, 16), 13: (2, 16), 14: (2, 2), 23: (4, 8)}
_SCRATCH_BYTES = 64 << 20
_ONE = np.array(1, dtype=np.float32)
_ZERO = np.array(0, dtype=np.float32)


@cp.memoize(for_each_device=True)
def _kernels():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/quant.cu'
    names = {
        (op, q): f'{op}<{q},{values // 32},{size}>'
        for q, (values, size) in _FORMATS.items()
        for op in ('gemv', 'unpack')
    }
    names['gemv', 1] = 'gemv_fp16'
    for q, (rows, _) in _FAST.items():
        names['fast', q] = (f'gemv_iq<{rows}>' if q == 23 else
                            f'gemv_fast<{q},{_FORMATS[q][1]},{rows}>')
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',), name_expressions=tuple(names.values()))
    return {key: module.get_function(name) for key, name in names.items()}


def _matrix(a, dtype, name):
    if not isinstance(a, cp.ndarray) or a.dtype != dtype:
        raise TypeError(f'{name} must be a CuPy {dtype.__name__} array')
    if a.ndim != 2 or not a.flags.c_contiguous:
        raise ValueError(f'{name} must be a C-contiguous matrix')
    if a.device.id != cp.cuda.runtime.getDevice():
        raise ValueError(f'{name} is not on the current CUDA device')


def _layout(packed, qtype):
    if qtype == 1:
        _matrix(packed, cp.float16, 'packed')
        n, k = packed.shape
        return n, k, k
    if qtype not in _FORMATS:
        raise ValueError(f'unsupported GGML type: {qtype}')
    _matrix(packed, cp.uint8, 'packed')
    values, size = _FORMATS[qtype]
    n, rowbytes = packed.shape
    blocks, tail = divmod(rowbytes, size)
    if tail:
        raise ValueError(f'packed rows must contain whole {size}-byte blocks')
    return n, blocks * values, blocks


def _unpack(packed, qtype, out, count):
    if count:
        _kernels()['unpack', qtype](((count + _WARPS - 1) // _WARPS,), (32, _WARPS),
                                   (packed, out, np.uint64(count)))


def dequantize(packed, qtype):
    """Decode uint8 [N,rowbytes] to float16 [N,K]; type 1 returns its FP16 input as-is."""
    n, k, blocks = _layout(packed, qtype)
    if qtype == 1:
        return packed
    out = cp.empty((n, k), dtype=cp.float16)
    _unpack(packed, qtype, out, n * blocks)
    return out


def _gemv_kernel(packed, qtype, fast):
    n = packed.shape[0]
    op, rows = 'gemv', 1
    if fast and qtype in _FAST:
        tile, alignment = _FAST[qtype]
        if n % tile == 0 and packed.data.ptr % alignment == 0:
            op, rows = 'fast', tile
    count = rows * _WARPS
    return _kernels()[op, qtype], ((n + count - 1) // count,), (32, _WARPS)


def linear(x, packed, qtype):
    """Return float32 x @ W.T for float32 [M,K] x and GGML W.

    W is uint8 [N,rowbytes] or float16 [N,K] for GGML type 1.
    M=1 decodes directly into an FP32 dot product. Otherwise cuBLAS multiplies
    FP16 operands with FP32 accumulation and output, one weight tile at a time.
    """
    n, k, blocks = _layout(packed, qtype)
    _matrix(x, cp.float32, 'x')
    m, width = x.shape
    if width != k:
        raise ValueError(f'x has {width} columns but packed weights have {k}')
    if not (m and n and k):
        return cp.zeros((m, n), dtype=cp.float32)
    if FAST_PP and m >= 512:
        import q38_pp
        return q38_pp.linear(x, packed, qtype)
    if VECTOR and m == 1 and qtype in _FAST:
        import q38_vector
        return q38_vector.linear(x, packed, qtype)
    out = cp.empty((m, n), dtype=cp.float32)
    if m == 1:
        kernel, grid, block = _gemv_kernel(packed, qtype, FAST_GEMV)
        kernel(grid, block, (x, packed, out, np.int32(n), np.int32(blocks)))
        return out

    x16 = x.astype(cp.float16)
    if qtype == 1:
        rows, tile = n, packed
    else:
        rows = min(n, max(1, _SCRATCH_BYTES // (2 * k)))
        tile = cp.empty((rows, k), dtype=cp.float16)
    blas, runtime = cp.cuda.cublas, cp.cuda.runtime
    handle = cp.cuda.device.get_cublas_handle()
    blas.setStream(handle, cp.cuda.get_current_stream().ptr)
    for first in range(0, n, rows):
        nr = min(rows, n - first)
        if qtype != 1:
            _unpack(packed[first:first + nr], qtype, tile, nr * blocks)
        # Row-major C = X W^T is column-major C^T = (W^T)^T X^T.
        # ldc stays N so each tile writes directly into its final columns.
        blas.gemmEx(handle, blas.CUBLAS_OP_T, blas.CUBLAS_OP_N, nr, m, k,
                    _ONE.ctypes.data, tile.data.ptr, runtime.CUDA_R_16F, k,
                    x16.data.ptr, runtime.CUDA_R_16F, k,
                    _ZERO.ctypes.data, out.data.ptr + first * out.itemsize, runtime.CUDA_R_32F, n,
                    blas.CUBLAS_COMPUTE_32F, blas.CUBLAS_GEMM_DEFAULT)
    return out
