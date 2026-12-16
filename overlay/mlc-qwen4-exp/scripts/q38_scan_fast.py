# SPDX-License-Identifier: Apache-2.0
"""Single-token FP16-KV scan for q38_dyn; shared by the six GQA heads."""

import os
from pathlib import Path

import cupy as cp

import q38_attn


@cp.memoize(for_each_device=True)
def kernel(shards):
    """Resolve before capture; same arguments and dense outputs as dyn_scan.

    Launch with grid=(128 * (4 // shards),), block=(192,), no dynamic smem.
    """
    shards = q38_attn._shards(shards)
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/scan_fast.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}'))
    return module.get_function('scan_fast')


@cp.memoize(for_each_device=True)
def _tiled(shards, warps, tile, unroll):
    root = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    code = '\n'.join((root / name).read_text(encoding='utf-8')
                     for name in ('scan_fast.cu', 'scan_tile.cu'))
    symbol = f'scan_tile<{warps},{tile},{unroll}>'
    module = cp.RawModule(code=code, backend='nvrtc', options=('--std=c++17', f'-DQ38_SHARDS={shards}'),
                          name_expressions=(symbol,))
    return module.get_function(symbol)


def verify_kernel(shards, rows):
    """Resolve once before capture. Preserve the independent one-step oracle."""
    mode = os.environ.get('Q38_VERIFY_SCAN', '')
    if not mode or rows != 3 or shards != 2:
        return kernel(shards), (192,)
    for warps in (4, 8):
        for tile in (32, 64, 128):
            for unroll in (2, 4):
                if mode == f'{warps}W-{tile}-{unroll}':
                    return _tiled(shards, warps, tile, unroll), (warps*32,)
    raise ValueError('Unsupported Q38_VERIFY_SCAN schedule')
