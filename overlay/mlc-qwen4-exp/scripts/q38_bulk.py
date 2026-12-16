# SPDX-License-Identifier: Apache-2.0
"""Opt-in Tensor Core prefill over the dense Qwen3.8 FP16 KV cache.

Use the current device and ordered stream, as in q38_attn. This is not a
bitwise replacement for gqa_scan: Q and the unnormalized weights are rounded
to FP16 for GEMM. Both GEMMs accumulate to FP32, as do softmax and the gate.
"""

import operator
import os
from pathlib import Path

import cupy as cp
import numpy as np

import q38_attn


FULL_SOFTMAX = os.environ.get('Q38_FULL_SOFTMAX') == '1'
_ROWS = 6144  # query heads, i.e. 256 tokens on one GPU or 512 with TP2
_KEYS = 4096
_SCALE = np.array(1 / 16, np.float32)
_UNSCALE = np.array(1 / 16384, np.float32)  # inverse of bulk.cu's weight scale
_ZERO = np.array(0, np.float32)


@cp.memoize(for_each_device=True)
def _kernels():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/bulk.cu'
    names = {threads * vectors * 4: f'bulk_softmax<{threads},{vectors}>'
             for threads, vectors in ((128, 1), (128, 2), (128, 4), (256, 4))}
    names.update(pack='bulk_pack', merge='bulk_merge',
                 full_first='bulk_softmax_full<true>', full_next='bulk_softmax_full<false>')
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',), name_expressions=tuple(names.values()))
    return {key: module.get_function(name) for key, name in names.items()}


def attention(q, k, v, pos, qg):
    """Return gated, contiguous FP32 [M, heads*256] for 1..2048 new queries.

    Pass the FP32 result of gqa_prepare, the written cache slices k[:pos+M]
    and v[:pos+M], and the original interleaved FP32 Q/gate projection. pos is
    a physical token offset, not a RoPE coordinate. No cache writes here.

    Scratch is bounded independently of prefix length: at most 144 MiB for
    scores and weights together, 9 MiB for packed queries and partials and
    96 KiB for statistics, excluding the result and cuBLAS internal storage.
    """
    device = cp.cuda.runtime.getDevice()
    kv = q38_attn._cache_heads(device, k, v)
    heads = 6 * kv
    if not isinstance(q, cp.ndarray) or q.ndim != 2 or not 1 <= len(q) <= 2048:
        raise ValueError('expected a Q matrix with 1..2048 rows')
    m = len(q)
    q38_attn._array(device, 'q', q, (m, heads * 256))
    q38_attn._array(device, 'qg', qg, (m, heads * 512))
    pos = operator.index(pos)
    if pos < 0 or pos + m != len(k):
        raise ValueError('pass only the written KV prefix of length pos + M')

    kernels = _kernels()
    queries = min(_ROWS // heads, m)
    rows = queries * heads
    # Bucket short prefixes so successive appends reuse CuPy pool allocations.
    capacity = min(_KEYS, 1 << (max(128, len(k)) - 1).bit_length())
    packed = cp.empty((rows, 256), cp.float16)
    scores = cp.empty((rows, capacity), cp.float32)
    weights = cp.empty((rows, capacity), cp.float16)
    partial = cp.empty((rows, 256), cp.float32)
    stats = cp.empty((rows, 4), cp.float32)
    out = cp.empty_like(q)

    blas, rt = cp.cuda.cublas, cp.cuda.runtime
    handle = cp.cuda.device.get_cublas_handle()
    blas.setStream(handle, cp.cuda.get_current_stream().ptr)
    op_n, op_t = blas.CUBLAS_OP_N, blas.CUBLAS_OP_T
    f16, f32 = rt.CUDA_R_16F, rt.CUDA_R_32F
    # CUDA 12 selects Tensor Core kernels for these FP16 x FP16 -> FP32
    # GEMMs in default math mode, without mutating the shared handle's mode.
    compute, algo = blas.CUBLAS_COMPUTE_32F, blas.CUBLAS_GEMM_DEFAULT
    for begin in range(0, m, queries):
        count = min(queries, m - begin)
        grid = (6, count, kv)
        group = count * 6
        kernels['pack'](grid, (128,), (q[begin:], packed))
        visible = pos + begin + count
        for first in range(0, visible, _KEYS):
            width = min(_KEYS, visible - first)
            pitch = (width + 7) // 8 * 8
            offset = first * kv * 256 * k.itemsize
            # Column-major S^T = K Q^T / sqrt(256). One batch per KV head,
            # with all six query heads folded into its free dimension. Cache
            # tokens are kv*256 elements apart, adjacent KV heads only 256.
            blas.gemmStridedBatchedEx(
                handle, op_t, op_n, width, group, 256, _SCALE.ctypes.data,
                k.data.ptr + offset, f16, kv * 256, 256,
                packed.data.ptr, f16, 256, group * 256, _ZERO.ctypes.data,
                scores.data.ptr, f32, pitch, group * pitch, kv, compute, algo)
            # Even a full-width tile can contain future keys. The earliest
            # query in this group must see the last key, inclusive.
            relative = pos + begin - first
            if FULL_SOFTMAX and kv == 2 and width == _KEYS and relative + 1 >= width:
                softmax = kernels['full_first' if first == 0 else 'full_next']
                softmax((count * heads,), (256,), (scores, weights, stats))
            else:
                size = 1 << (max(512, width) - 1).bit_length()
                kernels[size](grid, (256 if size == 4096 else 128,),
                              (scores, weights, stats, np.int32(pitch), np.int32(width),
                               np.int32(relative), np.int32(first == 0)))
            # Partial^T = V^T P^T. Never round the weighted sum or the running
            # accumulator to half. The last merge also normalizes and gates.
            blas.gemmStridedBatchedEx(
                handle, op_n, op_n, 256, group, width, _UNSCALE.ctypes.data,
                v.data.ptr + offset, f16, kv * 256, 256,
                weights.data.ptr, f16, pitch, group * pitch, _ZERO.ctypes.data,
                partial.data.ptr, f32, 256, group * 256, kv, compute, algo)
            kernels['merge'](grid, (128,), (partial, stats, qg[begin:], out[begin:],
                                           np.int32(first == 0), np.int32(first + width == visible)))
    return out
