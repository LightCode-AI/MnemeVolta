# SPDX-License-Identifier: Apache-2.0
"""Dense Qwen3.8 GQA over Seal4 history, FP16 sink and FP16 recent ring.

Use one instance per attention layer and one ordered CUDA stream per device.
No QSA or truncation: every causal key participates in the same softmax.
"""

import math
import operator
from pathlib import Path
from statistics import NormalDist

import cupy as cp
import numpy as np

import q38_attn


_WINDOW = 8192


def _codec_source():
    # NVRTC cannot parse the host-only includes or launchers. Keep the actual
    # Viterbi encoder and inverse RHT decoder single-sourced in cpp/sealkv.
    cpp = Path(__file__).resolve().parents[1] / 'cpp'
    header = (cpp / 'sealkv/volta_seal_codec.h').read_text(encoding='utf-8')
    codec = (cpp / 'sealkv/volta_seal_codec.cu').read_text(encoding='utf-8')
    wrapper = (cpp / 'qwen38/seal.cu').read_text(encoding='utf-8')
    parts = [header[header.index('#define VSC_BLOCK_TOKENS'):header.index('} vsc_pool;')+11],
             codec[codec.index('constexpr int kTokens'):codec.index('bool EnableSplitSeal')],
             codec[codec.index('template <int Bits>\n__device__ float RotatedValue'):
                   codec.index('template <int Bits>\n__global__ void DecodePositions')]]
    # Convert the split encoder to a device function so the caller can pass
    # device arrays directly rather than constructing a host ABI vsc_pool.
    parts[1] = parts[1].replace('__global__ void EncodeBlocksSplit4',
                                '__device__ void EncodeBlocksSplit4')
    return wrapper.replace('// @VSC_DEVICE_CODE@', '\n'.join(parts))


@cp.memoize(for_each_device=True)
def _kernels():
    module = cp.RawModule(code=_codec_source(), backend='nvrtc', options=('--std=c++17',))
    return {name: module.get_function(name) for name in (
        'append_raw', 'pack_tiles', 'seal_blocks', 'gather')}


@cp.memoize(for_each_device=True)
def _tables():
    """cpp/sealkv/cptc_table.h: symmetric conditional means rounded to E2M5."""
    words = np.arange(1024)
    h = ((words * 0x39c0 & 65535) >> 10) + ((words * 0x4e00 & 65535) >> 10)
    cdf = np.r_[0., np.cumsum(np.bincount(h, minlength=127)) / 1024]
    edges = (cdf + 1. - cdf[::-1]) / 2.
    normal = NormalDist()
    pdf = [normal.pdf(normal.inv_cdf(p)) if 0 < p < 1 else 0. for p in edges]
    levels = np.array([j / 32 if e == 0 else math.ldexp(1 + j / 32, e-1)
                       for e in range(4) for j in range(32)])
    decoded = np.zeros(127, np.float16)
    for i in range(63):
        width = edges[i+1] - edges[i]
        if width:
            mean = 2 * (pdf[i+1] - pdf[i]) / width
            decoded[i] = levels[np.abs(levels - mean).argmin()]
            decoded[126-i] = -decoded[i]
    # Like MakeCPTCSigns: balanced halves, MT19937 seed 0. Use one defined
    # shuffle on all platforms instead of relying on the host C++ library.
    rng = np.random.RandomState(0)
    signs = np.tile(np.repeat(np.array([1, -1], np.int8), 64), (2, 1))
    for row in signs:
        rng.shuffle(row)
    return cp.asarray(decoded[h]), cp.asarray(signs)


def _boundary(p):
    return max(128, (p - 240) // 16 * 16)


class SealGQA:
    """Local 24/4 or 12/2 Q/KV heads, 256 channels, append 1..128 rows."""

    def __init__(self, context, shards=1):
        self.context = operator.index(context)
        self.shards = q38_attn._shards(shards)
        if not 1 <= self.context <= 262144:
            raise ValueError('context must be in [1, 262144]')
        self._kv = 4 // self.shards
        slots = (self.context + 15) // 16 * self._kv
        self._codes = cp.empty((2, slots, 2048), cp.uint8)
        self._scales = cp.empty((2, slots, 32), cp.float16)
        self._means = cp.empty((2, slots, 66), cp.float16)
        self._raw = cp.empty((2, 128 + 384, self._kv, 256), cp.float16)
        self.cache_bytes = sum(x.nbytes for x in (self._codes, self._scales, self._means, self._raw))
        self.pos = 0

    def reset(self):
        # A block is always re-encoded before its first read in a new sequence.
        self.pos = 0

    def _pool(self):
        return (self._codes, self._scales, self._means, *_tables(), np.int32(self._codes.shape[1]))

    def _seal(self, first, until):
        count = until - first
        tiles = cp.empty((2, count, self._kv, 256), cp.float16)
        _kernels()['pack_tiles']((count, 2), (32 * self._kv,),
                                 (self._raw, tiles, np.int32(first), np.int32(self._kv)))
        _kernels()['seal_blocks']((count // 16 * self._kv, 2, 8), (128,),
                                  (*self._pool(), tiles[0], tiles[1], np.int32(first // 16 * self._kv)))

    def _gather(self, first, until, boundary, scratch):
        n = until - first
        k, v = scratch[0, :n], scratch[1, :n]
        _kernels()['gather']((n, 2), (32 * self._kv,),
                             (*self._pool(), self._raw, k, v, np.int32(first), np.int32(boundary)))
        return k, v

    def forward(self, qg, k, v, q_norm, k_norm, positions=None):
        """Append KV and return sigmoid-gated FP32 [M, 6144/shards]."""
        m = q38_attn._check(self._raw.device.id, (('qg', qg, self._kv * 6 * 512),))
        end = self.pos + m
        if end > self.context:
            raise ValueError(f'KV cache capacity exceeded: {end} > {self.context}')
        if m > 128:
            # Large projections can be shared by several 128-row attention calls.
            # The FP16 ring and its exact per-query sealing boundaries stay unchanged.
            for name, a, width in (('k', k, self._kv * 256), ('v', v, self._kv * 256)):
                q38_attn._array(self._raw.device.id, name, a, (m, width))
            if positions is not None:
                q38_attn._array(self._raw.device.id, 'positions', positions, (m, 3), cp.int32)
            result = cp.empty((m, self._kv * 6 * 256), dtype=cp.float32)
            for start in range(0, m, 128):
                block = slice(start, start + 128)
                axes = None if positions is None else positions[block]
                result[block] = self.forward(qg[block], k[block], v[block], q_norm, k_norm, axes)
            return result
        new = cp.empty((2, m, self._kv, 256), cp.float16)
        q = q38_attn.gqa_prepare(qg, k, v, q_norm, k_norm, new[0], new[1],
                                 self.pos, positions, cache_pos=0)
        _kernels()['append_raw']((m, 2), (32 * self._kv,), (new, self._raw, np.int32(self.pos)))
        prev, last = _boundary(self.pos-1), _boundary(end-1)
        if last > prev:
            self._seal(prev, last)

        heads = self._kv * 6
        splits = min(self.pos + 1, (end + 7) // 8, 128 // m)
        partial = cp.empty((m * heads, splits, 256), cp.float32)
        stats = cp.empty((m * heads, splits, 2), cp.float32)
        scratch = cp.empty((2, min(end, _WINDOW), self._kv, 256), cp.float16)

        # Share the common prefix across all queries. Stop before the first
        # boundary-dependent row; at most 383 positions then need special care.
        first = 0
        common = _boundary(self.pos)
        while first < common and (common != last or end - first > _WINDOW):
            until = min(first + _WINDOW, common)
            kc, vc = self._gather(first, until, common, scratch)
            q38_attn.gqa_scan(q, kc, vc, until-first-1, partial, stats, resume=first != 0)
            first = until

        # Each 16-query band may read a different representation of the same
        # token. Re-gather only this short suffix, never the whole history.
        start = 0
        while start < m:
            boundary = _boundary(self.pos + start)
            stop = min(m, boundary + 256 - self.pos)
            kc, vc = self._gather(first, self.pos + stop, boundary, scratch)
            rows = slice(start * heads, stop * heads)
            q38_attn.gqa_scan(q[start:stop], kc, vc, self.pos + start - first,
                              partial[rows], stats[rows], resume=first != 0)
            start = stop
        out = q38_attn.gqa_finish(partial, stats, qg)
        self.pos = end
        return out
