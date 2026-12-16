# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager helpers for 512-row Seal4 prefill on the layer's ordered stream."""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

import q38_attn
import q38_seal


_BAND = 128
_ROWS = 4 * _BAND


@cp.memoize(for_each_device=True)
def _kernels():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/seal_batch_codec.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',))
    return tuple(module.get_function(name) for name in ('pack_batch_tiles', 'append_batch_band'))


def _check(base, new512):
    device = cp.cuda.runtime.getDevice()
    if base._raw.device.id != device:
        raise ValueError('Seal4 cache is not on the current CUDA device')
    q38_attn._array(device, 'new512', new512, (2, _ROWS, base._kv, 256), cp.float16)


def preencode(base, new512, first, until):
    """Encode aligned absolute rows before appending; do not mutate raw KV or the cursor.

    ``base.pos`` is the chunk's start. A query must still choose raw or coded
    KV using its own boundary, not this (possibly later) physical frontier.
    """
    _check(base, new512)
    pos = base.pos
    if not 0 <= pos <= base.context - _ROWS:
        raise ValueError('512-row Seal4 chunk exceeds the cache capacity')
    first, until = operator.index(first), operator.index(until)
    before, after = q38_seal._boundary(pos - 1), q38_seal._boundary(pos + _ROWS - 1)
    if first % 16 or until % 16 or not before <= first <= until <= after:
        raise ValueError('expected an aligned interval in the new Seal4 frontier')
    count = until - first
    if not count:
        return

    kv = base._kv
    tiles = cp.empty((2, count, kv, 256), cp.float16)
    pack, _ = _kernels()
    pack((count, 2), (32 * kv,), (base._raw, new512, tiles, np.int32(pos), np.int32(first)))
    q38_seal._kernels()['seal_blocks']((count // 16 * kv, 2, 8), (128,),
                                      (*base._pool(), tiles[0], tiles[1], np.int32(first // 16 * kv)))


def append_band(base, new512, offset):
    """Write one prepared 128-row band to the raw ring at ``base.pos`` only."""
    _check(base, new512)
    offset, pos = operator.index(offset), base.pos
    if offset not in range(0, _ROWS, _BAND):
        raise ValueError('offset must identify a 128-row Seal4 band')
    if not 0 <= pos - offset <= base.context - _ROWS:
        raise ValueError('512-row Seal4 chunk exceeds the cache capacity')
    _, append = _kernels()
    append((_BAND, 2), (32 * base._kv,), (new512, base._raw, np.int32(pos), np.int32(offset)))
