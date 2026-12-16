# SPDX-License-Identifier: Apache-2.0
"""Single-sequence Qwen3.8-27B attention, between native GGUF projections.

Each layer owns one instance. Use the same CUDA device and ordered stream
for construction, forward and reset. No host readback or per-token launches.
"""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

FAST_GDN = False
BULK_GQA = False


@cp.memoize(for_each_device=True)
def _kernels(shards):
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/attn.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}'))
    return {name: module.get_function(name) for name in (
        'gdn_prepare', 'gdn_scan', 'gdn_finish', 'gqa_prepare', 'gqa_scan',
        'gqa_prefill', 'gqa_finish')}


def _shards(shards):
    shards = operator.index(shards)
    if shards not in (1, 2):
        raise ValueError('shards must be 1 or 2')
    return shards


def _array(device, name, x, shape, dtype=cp.float32):
    if not isinstance(x, cp.ndarray) or x.dtype != dtype:
        raise TypeError(f'{name} must be a CuPy {dtype.__name__} array')
    if x.shape != shape or not x.flags.c_contiguous or x.device.id != device:
        raise ValueError(f'{name} must be C-contiguous {shape} on device {device}')


def _check(device, projections, weights=()):
    if cp.cuda.runtime.getDevice() != device:
        raise ValueError('attention state is not on the current CUDA device')
    first, x, _ = projections[0]
    if not isinstance(x, cp.ndarray):
        raise TypeError(f'{first} must be a CuPy array')
    if x.ndim != 2 or not 1 <= x.shape[0] <= 2048:
        raise ValueError(f'{first} must have 1..2048 rows')
    m = x.shape[0]
    for name, x, shape in (*projections, *weights):
        expected = (m, shape) if isinstance(shape, int) else shape
        _array(device, name, x, expected)
    return m


class GDN:
    """GGUF tiled V heads; recurrent state [V head, V channel, K channel]."""

    def __init__(self, shards=1):
        self.shards = _shards(shards)
        self._device = cp.cuda.runtime.getDevice()
        self.state = cp.zeros((48 // self.shards, 128, 128), dtype=cp.float32)
        self.history = cp.zeros((3, 10240 // self.shards), dtype=cp.float32)
        self.cache_bytes = self.state.nbytes + self.history.nbytes
        self.pos = 0

    def reset(self):
        self.state.fill(0)
        self.history.fill(0)
        self.pos = 0

    def forward(self, qkv, z, alpha, beta, conv, a, dt, norm):
        """Return [M,6144/shards] for ssm_out, preserving tiled V order."""
        c, heads = self.history.shape[1], self.state.shape[0]
        m = _check(self._device, (('qkv', qkv, c), ('z', z, heads * 128),
                                  ('alpha', alpha, heads), ('beta', beta, heads)),
                   (('conv', conv, (c, 4)), ('a', a, (heads,)),
                    ('dt', dt, (heads,)), ('norm', norm, (128,))))
        if FAST_GDN and m >= 128:
            import q38_gdn
            out = q38_gdn.forward(self, qkv, z, alpha, beta, conv, a, dt, norm)
            self.pos += m
            return out
        kernels = _kernels(self.shards)
        x = cp.empty_like(qkv)
        rates = cp.empty((m, heads, 2), dtype=cp.float32)
        out = cp.empty_like(z)
        kernels['gdn_prepare']((c // 128 + (m * heads + 127) // 128,), (128,),
                               (qkv, conv, self.history, alpha, beta, a, dt, x, rates, np.int32(m)))
        kernels['gdn_scan']((heads * 16,), (128,), (x, rates, self.state, out, np.int32(m)))
        kernels['gdn_finish']((m * heads,), (128,), (out, z, norm))
        self.pos += m
        return out


def _cache_heads(device, k_cache, v_cache):
    if not isinstance(k_cache, cp.ndarray) or k_cache.ndim != 3 or k_cache.shape[1] not in (2, 4):
        raise ValueError('expected K cache [tokens, 2 or 4, 256]')
    n, heads, _ = k_cache.shape
    if not 1 <= n <= 262144:
        raise ValueError('cache window must have 1..262144 tokens')
    _array(device, 'k_cache', k_cache, (n, heads, 256), cp.float16)
    _array(device, 'v_cache', v_cache, (n, heads, 256), cp.float16)
    return heads


def gqa_prepare(qg, k, v, q_norm, k_norm, k_cache, v_cache, pos, positions=None, *, cache_pos=None):
    """Normalize/rotate QK, return FP32 Q and append FP16 KV to a caller-owned window.

    ``pos`` indexes text, not necessarily the physical write offset ``cache_pos``.
    Explicit [M,3] int32 (time, height, width) RoPE coordinates replace text positions.
    """
    device = cp.cuda.runtime.getDevice()
    kv = _cache_heads(device, k_cache, v_cache)
    heads = kv * 6
    m = _check(device, (('qg', qg, heads * 512), ('k', k, kv * 256), ('v', v, kv * 256)),
               (('q_norm', q_norm, (256,)), ('k_norm', k_norm, (256,))))
    if positions is not None:
        _array(device, 'positions', positions, (m, 3), cp.int32)
    else:
        positions = np.uint64(0)  # null device pointer
    pos = operator.index(pos)
    cache_pos = pos if cache_pos is None else operator.index(cache_pos)
    if not 0 <= cache_pos <= len(k_cache) - m:
        raise ValueError('KV cache capacity exceeded')
    q = cp.empty((m, heads * 256), dtype=cp.float32)
    _kernels(4 // kv)['gqa_prepare']((heads + kv, m), (128,),
        (qg, k, v, q_norm, k_norm, q, k_cache, v_cache, np.int32(pos), positions, np.int32(cache_pos)))
    return q


def _splits(device, partial, stats, rows):
    if not isinstance(partial, cp.ndarray) or partial.ndim != 3 or not 1 <= partial.shape[1] <= 128:
        raise ValueError('expected partial [M*heads, 1..128, 256]')
    splits = partial.shape[1]
    _array(device, 'partial', partial, (rows, splits, 256))
    _array(device, 'stats', stats, (rows, splits, 2))
    return splits


def gqa_scan(q, k_cache, v_cache, pos, partial, stats, *, resume=False):
    """Scan a KV window, optionally continuing online softmax from earlier windows.

    ``pos`` is the first query's causal index relative to this window. For a
    fully visible window, use len(k_cache)-1. No prefix-sized workspace is used.
    """
    device = cp.cuda.runtime.getDevice()
    kv = _cache_heads(device, k_cache, v_cache)
    heads = kv * 6
    m = _check(device, (('q', q, heads * 256),))
    splits = _splits(device, partial, stats, m * heads)
    # Reuse KV between adjacent heads for long prefill. Keep at least 768
    # warps, and fall back if the batch would need a partial thread block.
    warps = m * heads * splits
    batch = 3 if kv == 4 else 2
    bulk = (m >= 16 and warps >= batch * 768 and warps % (4 * batch) == 0
            and min(len(k_cache), pos + m) >= splits * 256)
    kernel = _kernels(4 // kv)['gqa_prefill' if bulk else 'gqa_scan']
    kernel((warps // (4 * batch if bulk else 4),), (128,),
        (q, k_cache, v_cache, partial, stats, np.int32(pos), np.int32(splits),
         np.int32(len(k_cache)), np.int32(resume)))


def gqa_finish(partial, stats, qg):
    """Merge FP32 [M*heads,splits,256] with [M*heads,splits,2] (peak,mass) and gate."""
    device = cp.cuda.runtime.getDevice()
    if not isinstance(qg, cp.ndarray) or qg.ndim != 2 or qg.shape[1] not in (6144, 12288):
        raise ValueError('expected qg [M, 6144 or 12288]')
    heads = qg.shape[1] // 512
    m = _check(device, (('qg', qg, heads * 512),))
    splits = _splits(device, partial, stats, m * heads)
    out = cp.empty((m, heads * 256), dtype=cp.float32)
    _kernels(24 // heads)['gqa_finish']((m * heads,), (128,),
        (partial, stats, qg, out, np.int32(splits)))
    return out


class GQA:
    """Six query heads per KV head, FP16 cache, partial interleaved MRoPE."""

    def __init__(self, context, shards=1):
        self.shards = _shards(shards)
        self.context = operator.index(context)
        if not 1 <= self.context <= 262144:
            raise ValueError('context must be in [1, 262144]')
        self.k_cache = cp.empty((self.context, 4 // self.shards, 256), dtype=cp.float16)
        self.v_cache = cp.empty_like(self.k_cache)
        self.cache_bytes = self.k_cache.nbytes + self.v_cache.nbytes
        self.pos = 0

    def reset(self):
        # The next append overwrites every visible entry before it is read.
        self.pos = 0

    def forward(self, qg, k, v, q_norm, k_norm, positions=None):
        """Append M tokens and return gated [M,6144/shards] for attn_output."""
        q = gqa_prepare(qg, k, v, q_norm, k_norm, self.k_cache, self.v_cache, self.pos, positions)
        m = len(q)
        end = self.pos + m
        if BULK_GQA and m >= 128:
            import q38_bulk
            out = q38_bulk.attention(q, self.k_cache[:end], self.v_cache[:end], self.pos, qg)
            self.pos = end
            return out
        # Parallelize single-query scans; long prefill uses one partition per row.
        splits = min(self.pos + 1, (end + 7) // 8, max(1, 128 // m))
        rows = m * (24 // self.shards)
        partial = cp.empty((rows, splits, 256), dtype=cp.float32)
        stats = cp.empty((rows, splits, 2), dtype=cp.float32)
        gqa_scan(q, self.k_cache, self.v_cache, self.pos, partial, stats)
        out = gqa_finish(partial, stats, qg)
        self.pos = end
        return out
