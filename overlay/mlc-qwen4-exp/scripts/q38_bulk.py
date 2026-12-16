# SPDX-License-Identifier: Apache-2.0
"""Opt-in Tensor Core prefill over Qwen3.8 FP16 KV tiles.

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
    names.update(pack='bulk_pack', merge='bulk_merge', merge_prefix='bulk_merge_prefix',
                 full_first='bulk_softmax_full<true>', full_next='bulk_softmax_full<false>')
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',), name_expressions=tuple(names.values()))
    return {key: module.get_function(name) for key, name in names.items()}


class _Tiles:
    def __init__(self, rows, keys):
        # Bucket short prefixes so successive appends reuse CuPy pool allocations.
        capacity = min(_KEYS, 1 << (max(128, keys) - 1).bit_length())
        self.kernels = _kernels()
        self.packed = cp.empty((rows, 256), cp.float16)
        self.scores = cp.empty((rows, capacity), cp.float32)
        self.weights = cp.empty((rows, capacity), cp.float16)
        self.partial = cp.empty((rows, 256), cp.float32)
        self.stats = cp.empty((rows, 4), cp.float32)
        self.handle = cp.cuda.device.get_cublas_handle()
        cp.cuda.cublas.setStream(self.handle, cp.cuda.get_current_stream().ptr)

    def pack(self, grid, q):
        self.kernels['pack'](grid, (128,), (q, self.packed))

    def tile(self, grid, k, v, offset, width, relative, first):
        _, count, kv = grid
        group = count * 6
        pitch = (width + 7) // 8 * 8
        blas, rt = cp.cuda.cublas, cp.cuda.runtime
        op_n, op_t = blas.CUBLAS_OP_N, blas.CUBLAS_OP_T
        f16, f32 = rt.CUDA_R_16F, rt.CUDA_R_32F
        # CUDA 12 selects Tensor Core kernels for these FP16 x FP16 -> FP32
        # GEMMs in default math mode, without mutating the shared handle's mode.
        compute, algo = blas.CUBLAS_COMPUTE_32F, blas.CUBLAS_GEMM_DEFAULT
        # Column-major S^T = K Q^T / sqrt(256). One batch per KV head, with
        # all six query heads folded into its free dimension.
        blas.gemmStridedBatchedEx(
            self.handle, op_t, op_n, width, group, 256, _SCALE.ctypes.data,
            k.data.ptr + offset, f16, kv * 256, 256,
            self.packed.data.ptr, f16, 256, group * 256, _ZERO.ctypes.data,
            self.scores.data.ptr, f32, pitch, group * pitch, kv, compute, algo)
        if FULL_SOFTMAX and kv == 2 and width == _KEYS and relative + 1 >= width:
            softmax = self.kernels['full_first' if first else 'full_next']
            softmax((group * kv,), (256,), (self.scores, self.weights, self.stats))
        else:
            size = 1 << (max(512, width) - 1).bit_length()
            self.kernels[size](grid, (256 if size == 4096 else 128,),
                               (self.scores, self.weights, self.stats, np.int32(pitch),
                                np.int32(width), np.int32(relative), np.int32(first)))
        # Partial^T = V^T P^T. Never round the weighted sum to half.
        blas.gemmStridedBatchedEx(
            self.handle, op_n, op_n, 256, group, width, _UNSCALE.ctypes.data,
            v.data.ptr + offset, f16, kv * 256, 256,
            self.weights.data.ptr, f16, pitch, group * pitch, _ZERO.ctypes.data,
            self.partial.data.ptr, f32, 256, group * 256, kv, compute, algo)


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

    queries = min(_ROWS // heads, m)
    tiles = _Tiles(queries * heads, len(k))
    out = cp.empty_like(q)

    for begin in range(0, m, queries):
        count = min(queries, m - begin)
        grid = (6, count, kv)
        tiles.pack(grid, q[begin:])
        visible = pos + begin + count
        for first in range(0, visible, _KEYS):
            width = min(_KEYS, visible - first)
            offset = first * kv * 256 * k.itemsize
            # Even a full-width tile can contain future keys. The earliest
            # query in this group must see the last key, inclusive.
            tiles.tile(grid, k, v, offset, width, pos + begin - first, first == 0)
            # The last merge also normalizes and gates.
            tiles.kernels['merge'](grid, (128,), (tiles.partial, tiles.stats, qg[begin:], out[begin:],
                                                 np.int32(first == 0), np.int32(first + width == visible)))
    return out


def _prefix(q, length, gather, partial, stats):
    """Seed the Seal4 suffix scan; caller supplies 128 Q rows with splits=1.

    `gather(first, until)` produces contiguous FP16 K/V views of only those
    keys, each visible to every query. A single tile buffer may be reused on
    the current stream. Output is unnormalized, including FP32 peak and mass.
    """
    m, channels = q.shape
    heads = channels // 256
    grid = (6, m, heads // 6)
    tiles = _Tiles(m * heads, length)
    tiles.pack(grid, q)
    for first in range(0, length, _KEYS):
        until = min(first + _KEYS, length)
        width = until - first
        k, v = gather(first, until)
        tiles.tile(grid, k, v, 0, width, width - 1, first == 0)
        tiles.kernels['merge_prefix'](grid, (128,), (tiles.partial, tiles.stats, partial, stats,
                                                    np.int32(first == 0), np.int32(until == length)))
