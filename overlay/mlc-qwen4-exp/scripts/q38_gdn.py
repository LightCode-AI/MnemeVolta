# SPDX-License-Identifier: Apache-2.0
"""Long-prefill backend for q38_attn.GDN; one ordered CuPy stream per layer."""

from pathlib import Path

import cupy as cp
import numpy as np


_TILE = 4


@cp.memoize(for_each_device=True)
def _kernels(shards):
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/gdn.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}', f'-DTILE={_TILE}'))
    return tuple(module.get_function(f'gdn_{op}_long') for op in ('prepare', 'scan', 'finish'))


def forward(layer, qkv, z, alpha, beta, conv, a, dt, norm):
    """Consume projections validated by GDN.forward; the caller advances pos."""
    m, c = qkv.shape
    if not 128 <= m <= 2048:
        raise ValueError('GDN long prefill requires 128..2048 rows')
    heads = layer.state.shape[0]
    prepare, scan, finish = _kernels(layer.shards)
    x = cp.empty_like(qkv)
    rates = cp.empty((m, heads, 2), dtype=cp.float32)
    out = cp.empty_like(z)
    tiles = (m + _TILE - 1) // _TILE
    blocks = tiles * (c // 128) + (m * heads + 127) // 128
    prepare((blocks,), (128,), (qkv, conv, layer.history, alpha, beta, a, dt,
                               x, rates, np.int32(m)))
    scan((heads * 16,), (128,), (x, rates, layer.state, out, np.int32(m)))
    finish((m * heads // 4,), (128,), (out, z, norm))
    return out
