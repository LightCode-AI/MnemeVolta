# SPDX-License-Identifier: Apache-2.0
"""Short projections with the FP32 singleton decode reduction order.

Warm on each device and stream before capture, using the graph's private
memory pool. No activation quantization, cuBLAS, host readback or mode changes.
"""

import os
from pathlib import Path

import cupy as cp
import numpy as np

import q38_quant as quant
import q38_vector as vector


_WARPS = 4
_ROWS = (2, 3, 4, 6)
# SM70 B6: (outputs per warp, K-loop unroll). Sharing activation loads
# across four IQ4_XS outputs pays for its shuffles. Q5/Q6 benefit more from
# pipelining the next block within a pair; all keep the same two FMA chains.
_SIX = {12: (2, 1), 13: (2, 2), 14: (2, 2), 23: (4, 1)}

# SM70 B3 verifier and B2 draft head. Exact TP2 shapes, not approximate
# width thresholds: the draft layer also uses unsharded projections.
# (rows, type, output width, input width) -> (channels, K unroll, warps).
_USE_SHORT = os.environ.get('Q38_VERIFY_SHORT') == '1'
_SHORT = {
    (2, 14, 124160, 5120): (4, 2, 1),
    (3, 14, 124160, 5120): (2, 2, 1),
    (3, 14, 5120, 3072): (2, 2, 1),
    (3, 14, 512, 5120): (2, 2, 4),
    (3, 14, 5120, 8704): (2, 2, 2),
    (3, 14, 8704, 5120): (2, 2, 4),
    (3, 13, 3072, 5120): (4, 1, 2),
    (3, 13, 5120, 5120): (4, 1, 4),
    (3, 13, 5120, 3072): (4, 1, 2),
    (3, 13, 6144, 5120): (2, 2, 4),
    (3, 13, 512, 5120): (2, 2, 4),
    (3, 13, 8704, 5120): (4, 1, 1),
    (3, 13, 5120, 8704): (4, 1, 2),
    (3, 12, 3072, 5120): (2, 2, 4),
    (3, 12, 5120, 5120): (4, 2, 8),
    (3, 12, 8704, 5120): (2, 1, 4),
    (3, 12, 5120, 8704): (4, 2, 8),
    (3, 12, 6144, 5120): (2, 1, 4),
    (3, 12, 5120, 3072): (4, 2, 8),
    (3, 23, 5120, 8704): (4, 1, 4),
    (3, 23, 8704, 5120): (4, 1, 4),
    (3, 23, 3072, 5120): (2, 4, 4),
    (3, 23, 6144, 5120): (4, 1, 4),
    (3, 23, 5120, 5120): (4, 1, 4),
    (3, 23, 5120, 3072): (4, 1, 4),
}

# (type, output width, input width) -> (channels, K unroll, tokens, warps).
# The FP16 entries cover the resident expansions of the 3-bit FFNs. IQ4_NL
# assigns a separate output channel to each half warp. Other shapes retain
# verify_scalar, including narrow, unaligned and non-integral tiles.
_SCALAR6 = {
    (1, 8704, 5120): (4, 2, 6, 4),
    (1, 5120, 8704): (4, 2, 3, 1),
    (8, 512, 5120): (1, 4, 3, 8),
    (20, 5120, 8704): (4, 2, 3, 8),
    (20, 8704, 5120): (4, 2, 6, 4),
    (20, 5120, 5120): (4, 2, 3, 2),
}

# The generic one-row and short-graph paths remain the oracle. Only use
# static-K kernels on their measured TP2 shapes, never on the other rank's
# final vocabulary fragment or the unsharded proposal layer.
_USE_SIX = os.environ.get('Q38_VERIFY_SIX') == '1'
_IQ6 = {(5120, 8704): 8, (8704, 5120): 4, (3072, 5120): 2,
        (5120, 5120): 8, (5120, 3072): 8}
# (Q, N, K) -> (blocks per iteration, static K/256 or 0, pack X, PRMT, warps).
_QK6 = {
    (12, 3072, 5120): (1, 20, True, False, 4),
    (12, 5120, 5120): (2, 20, True, False, 4),
    (12, 6144, 5120): (1, 20, True, False, 4),
    (12, 8704, 5120): (1, 20, True, False, 4),
    (12, 5120, 8704): (1, 0, False, False, 1),
    (12, 5120, 3072): (2, 0, False, False, 2),
    (13, 3072, 5120): (1, 20, False, False, 4),
    (13, 5120, 5120): (2, 20, False, True, 4),
    (13, 8704, 5120): (2, 20, False, True, 1),
}


@cp.memoize(for_each_device=True)
def _six_kernels():
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    code = '\n'.join((cpp / name).read_text(encoding='utf-8') for name in
                     ('vector.cu', 'quant.cu', 'verify_dot.cu', 'verify_six.cu'))
    names = {'pack': 'verify_pack_six'}
    for _, k in _IQ6:
        names[23, k] = f'verify_iq_six<{k//256}>'
    for (q, _, _), (u, nb, staged, permute, _) in _QK6.items():
        names[q, u, nb, staged, permute] = (
            f'verify_qk_six<{q},{u},{nb},{str(staged).lower()},{str(permute).lower()}>')
    mod = cp.RawModule(code=code, backend='nvrtc', options=('--std=c++17',),
                       name_expressions=tuple(names.values()))
    return {key: mod.get_function(symbol) for key, symbol in names.items()}


def _launch_six(x, packed, qtype, out, n, k, blocks):
    if qtype == 23 and (n, k) in _IQ6 and n % 4 == 0:
        warps = _IQ6[n, k]
        tile = warps * 4
        _six_kernels()[23, k](((n + tile - 1) // tile,), (32, warps),
                              (x, packed, out, np.int32(n)))
        return True
    plan = _QK6.get((qtype, n, k))
    if plan is None:
        return False
    unroll, nb, staged, permute, warps = plan
    if n % 2 or blocks % unroll or (nb and blocks != nb) or (staged and blocks != 20):
        return False
    ops = _six_kernels()
    aux = np.uint64(0)
    if staged:
        # 150 KiB, allocated in the owning graph's private pool. No live
        # references to these scratch entries survive the consuming kernel.
        aux = cp.empty((blocks * 96 * 5, 4), cp.float32)
        ops['pack']((blocks, 3), (32,), (x, aux))
    tile = 2 * warps
    ops[qtype, unroll, nb, staged, permute](((n + tile - 1) // tile,), (32, warps),
                                            (x, packed, out, np.int32(n), np.int32(blocks), aux))
    return True


@cp.memoize(for_each_device=True)
def _kernels(rows=4, short=False):
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    # Include the original F32.dot/sum, weight and finish_row in the NVRTC
    # cache key as well as the new kernels. Keep vector's default FMA options.
    code = '\n'.join((cpp / name).read_text(encoding='utf-8')
                     for name in ('vector.cu', 'quant.cu', 'verify_dot.cu'))
    names = {q: f'verify_vector<{q},{quant._FORMATS[q][1]},1,{rows}>' for q in vector._ALIGN}
    if rows == 6:
        names.update({(q, 'wide'): f'verify_vector<{q},{quant._FORMATS[q][1]},{unroll},6,{channels}>'
                      for q, (channels, unroll) in _SIX.items()})
        code += '\n' + (cpp / 'verify_scalar.cu').read_text(encoding='utf-8')
        for (q, _, _), (c, u, t, _) in _SCALAR6.items():
            names[q, t] = f'scalar6<{q},{c},{u},{t},{str(q == 20).lower()}>'
    else:
        names.update({(q, 4): f'verify_vector<{q},{quant._FORMATS[q][1]},4,{rows}>'
                      for q in (12, 23)})
        if short:
            for (batch, q, _, _), (channels, unroll, _) in _SHORT.items():
                if rows == batch:
                    names[q, channels, unroll] = (
                        f'verify_vector<{q},{quant._FORMATS[q][1]},{unroll},{rows},{channels}>')
    names.update({q: f'verify_scalar<{q},{quant._FORMATS[q][1]},{rows}>' for q in (8, 20)})
    names[1] = f'verify_scalar<1,2,{rows}>'
    module = cp.RawModule(code=code, backend='nvrtc', options=('--std=c++17',),
                          name_expressions=tuple(names.values()))
    return {q: module.get_function(name) for q, name in names.items()}


def linear(x, packed, qtype):
    """Original strict four-row verification API, with the same math as linear_rows."""
    return _linear(x, packed, qtype, four_only=True)


def linear_rows(x, packed, qtype):
    """Contiguous FP32 [B,K] and q38_quant weights -> FP32 [B,N], B=2,3,4,6.

    Matches B q38_quant.linear calls with VECTOR=True and DP4A=False,
    independently of their current settings. The fused GDN rates projection
    has its own summation order and must still use q38_fuse.rates per row.
    """
    return _linear(x, packed, qtype)


def _linear(x, packed, qtype, *, four_only=False, single_channel=False):
    n, k, blocks = quant._layout(packed, qtype)
    quant._matrix(x, cp.float32, 'x')
    rows, width = x.shape
    if four_only and x.shape != (4, k):
        raise ValueError(f'expected x of shape (4, {k}), got {x.shape}')
    if rows not in _ROWS or width != k:
        raise ValueError(f'expected x of shape (B, {k}) with B in {_ROWS}, got {x.shape}')
    if not (n and k):
        return cp.zeros((rows, n), dtype=cp.float32)

    if packed.data.ptr % vector._ALIGN.get(qtype, packed.itemsize):
        packed = packed.copy()
    if x.data.ptr % (16 if qtype in vector._ALIGN else 4):
        x = x.copy()
    out = cp.empty((rows, n), dtype=cp.float32)
    short = _USE_SHORT and rows in (2, 3) and not single_channel
    if short:
        schedule = _SHORT.get((rows, qtype, n, k))
        if schedule is not None:
            channels, unroll, warps = schedule
            if not (n % channels or blocks % unroll):
                tile = channels * warps
                op = _kernels(rows, True)[qtype, channels, unroll]
                op(((n + tile - 1) // tile,), (32, warps),
                   (x, packed, out, np.int32(n), np.int32(blocks)))
                return out
    if _USE_SIX and rows == 6 and not single_channel and _launch_six(x, packed, qtype, out, n, k, blocks):
        return out
    plan = _SCALAR6.get((qtype, n, k)) if rows == 6 and not single_channel else None
    if plan is not None:
        channels, unroll, tokens, warps = plan
        if not (n % channels or k % (32 * unroll) or packed.data.ptr % 2):
            tile = channels * warps
            _kernels(rows)[qtype, tokens](((n + tile - 1) // tile, rows // tokens), (32, warps),
                                          (x, packed, out, np.int32(n), np.int32(blocks)))
            return out
    unroll = rows <= 4 and ((qtype == 12 and k == 5120 and n != 5120)
                            or (qtype == 23 and k == 8704))
    key = (qtype, 4) if unroll else qtype
    warps = 8 if qtype == 12 and n <= 3072 else 2 if qtype == 14 and n >= 65536 else _WARPS
    channels = 1
    if rows == 6 and not single_channel and qtype in _SIX:
        width = _SIX[qtype][0]
        if n >= (3072 if qtype in (12, 23) else 512) and n % width == 0:
            key, channels, warps = (qtype, 'wide'), width, _WARPS
            if qtype == 23 and n == 5120:
                warps = 2 if k == 3072 else 8
            elif (qtype == 13 and n == 3072) or (qtype == 14 and n >= 3072):
                warps = 2 if k == 8704 else 1
    tile = channels * warps
    kernels = _kernels(rows, True) if short else _kernels(rows)
    kernels[key](((n + tile - 1) // tile,), (32, warps),
                 (x, packed, out, np.int32(n), np.int32(blocks)))
    return out
