# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP32 Seal4 suffix scan after an already-scanned common prefix."""

import os
from pathlib import Path

import cupy as cp
import numpy as np


_ENABLED = os.environ.get('Q38_SEAL_SUFFIX_FUSED') == '1'


@cp.memoize(for_each_device=True)
def _kernel(shards):
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/seal_suffix.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}'))
    return module.get_function('seal_suffix_scan')


def _uses_prefill(pos, first, common, heads):
    # Mirror q38_attn.gqa_scan's dispatch for splits=1. After the first band
    # all bands have <=16 queries, below either prefill warp threshold. Only
    # the sink's common=128 can have a first band large enough for prefill.
    m = min(128, common + 256 - pos)
    warps = m * heads
    batch = 3 if heads == 24 else 2
    return (m >= 16 and warps >= batch * 768 and warps % (4 * batch) == 0
            and pos + m - first >= 256)


def try_scan(gather, q, pos, first, common, last, scratch, partial, stats, shards):
    """Finish a 128-query tile in place; return False to use the original scans.

    The caller has already appended/encoded and scanned [0, common), and
    passes its regular gather and scratch on the same ordered CUDA stream.
    """
    if (not _ENABLED or len(q) != 128 or first != common or last <= common
            or partial.shape[1] != 1):
        return False
    end = pos + 128
    width, decoded = end - first, last - common
    heads = 24 // shards
    if width + decoded > scratch.shape[1] or _uses_prefill(pos, first, common, heads):
        return False

    # Raw view as of the first query, plus decoded copies of just the rows
    # switching representation. The K and V planes of each view are separate
    # contiguous arrays; both gathers may reuse the existing scratch buffer.
    raw_k, raw_v = gather(first, end, common, scratch)
    dec_k, dec_v = gather(common, last, last, scratch[:, width:width + decoded])
    _kernel(shards)((128 * heads // 4,), (128,),
                    (q, raw_k, raw_v, dec_k, dec_v, partial, stats, np.int32(pos), np.int32(first)))
    return True
