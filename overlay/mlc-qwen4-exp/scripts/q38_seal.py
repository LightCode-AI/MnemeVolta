# SPDX-License-Identifier: Apache-2.0
"""Dense Qwen3.8 GQA over Seal4 history, FP16 sink and FP16 recent ring.

Use one instance per attention layer and one ordered CUDA stream per device.
No QSA or truncation: every causal key participates in the same softmax.
Set Q38_SEAL_SUFFIX_REUSE=1 before import to reuse a gathered suffix across
query bands, without changing the seal boundary or online softmax per query.
Set Q38_SEAL_BULK=1 before import to use Tensor Cores in the common prefix
of 128-query prefill tiles. This rounds Q and prefix weights to FP16.
With bulk enabled, Q38_SEAL_BATCH_PREFIX=1 shares full historical KV tiles
across the four 128-query bands of a 512-row call.
"""

import math
import operator
import os
from pathlib import Path
from statistics import NormalDist

import cupy as cp
import numpy as np

import q38_attn


_WINDOW = 8192
_SUFFIX_REUSE = os.environ.get('Q38_SEAL_SUFFIX_REUSE') == '1'
_BULK = os.environ.get('Q38_SEAL_BULK') == '1'
_SUFFIX_FUSED = os.environ.get('Q38_SEAL_SUFFIX_FUSED') == '1'
_EARLY_CODEC = os.environ.get('Q38_SEAL_EARLY_CODEC') == '1'
_BATCH_PREFIX = os.environ.get('Q38_SEAL_BATCH_PREFIX') == '1'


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
    """Local 24/4 or 12/2 Q/KV heads, 256 channels, raw appends of at most 128 rows."""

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
        self._hot_verify = None
        self.pos = 0

    def reset(self):
        # A block is always re-encoded before its first read in a new sequence.
        hot = getattr(self, '_hot_verify', None)
        if hot is not None:
            hot[1].fill(0)
        self.pos = 0

    def _hot_prefix(self, count):
        # Fixed, bounded decoded prefix from absolute row 128. Store on the
        # live slot, not in a depth-specific graph that can be rebuilt.
        if count not in (2048, 4096):
            raise ValueError('Expected a 2048 or 4096 row verifier cache')
        count = max(0, min(count, self.context - 128))
        if self._hot_verify is None:
            self._hot_verify = (cp.empty((2, count, self._kv, 256), cp.float16),
                                cp.zeros((2, count, self._kv), cp.uint8), np.int32(count))
        elif self._hot_verify[2] != count:
            raise ValueError('Cannot resize a live verifier cache')
        return self._hot_verify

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

    def _prepare(self, qg, k, v, q_norm, k_norm, pos, positions):
        new = cp.empty((2, len(qg), self._kv, 256), cp.float16)
        q = q38_attn.gqa_prepare(qg, k, v, q_norm, k_norm, new[0], new[1],
                                 pos, positions, cache_pos=0)
        return q, new

    def _append(self, new):
        m = new.shape[1]
        _kernels()['append_raw']((m, 2), (32 * self._kv,), (new, self._raw, np.int32(self.pos)))
        prev, last = _boundary(self.pos-1), _boundary(self.pos + m - 1)
        if last > prev:
            self._seal(prev, last)
        return last

    def _forward_512(self, bulk, shared, sealed, qg, k, v, q_norm, k_norm, positions):
        pos, m, heads = self.pos, 128, self._kv * 6
        blocks = [slice(start, start + m) for start in range(0, 512, m)]
        if _EARLY_CODEC and pos >= 512:
            return self._forward_512_early(bulk, sealed, qg, k, v, q_norm, k_norm, positions, blocks)
        prepared = [self._prepare(qg[b], k[b], v[b], q_norm, k_norm, pos + b.start,
                                  None if positions is None else positions[b]) for b in blocks]
        scratch = cp.empty((2, bulk._KEYS, self._kv, 256), cp.float16)
        partial = cp.empty((4, m * heads, 1, 256), cp.float32)
        stats = cp.empty((4, m * heads, 1, 2), cp.float32)
        out = cp.empty((512, heads * 256), cp.float32)

        # Keep the existing 128-row GEMM shapes and per-band online softmax.
        # Only packed Q and running stats are private: scores, weights and the
        # temporary per-tile numerator can be overwritten on the same stream.
        grid = (6, m, self._kv)
        tiles = bulk._Tiles(m * heads, shared)
        states = [(tiles.packed, tiles.stats)] + [(cp.empty_like(tiles.packed),
                                                 cp.empty_like(tiles.stats)) for _ in range(3)]
        for (q, _), state in zip(prepared, states):
            tiles.packed, tiles.stats = state
            tiles.pack(grid, q)
        commons = [_boundary(pos + b.start) for b in blocks]

        def step(band, k_tile, v_tile, first, until):
            tiles.packed, tiles.stats = states[band]
            width = until - first
            tiles.tile(grid, k_tile, v_tile, 0, width, width - 1, first == 0)
            tiles.kernels['merge_prefix'](grid, (128,), (tiles.partial, tiles.stats,
                partial[band], stats[band], np.int32(first == 0), np.int32(until == commons[band])))

        # Only use blocks sealed before this call (plus the immutable sink).
        # In particular, _boundary(pos) may require a block not yet sealed.
        # Stop at a tile boundary so each band's private GEMM tail is unchanged.
        for first in range(0, shared, bulk._KEYS):
            until = first + bulk._KEYS
            kc, vc = self._gather(first, until, sealed, scratch)
            for band in range(4):
                step(band, kc, vc, first, until)

        for band, (b, (q, new)) in enumerate(zip(blocks, prepared)):
            last = self._append(new)
            common = commons[band]
            for first in range(shared, common, bulk._KEYS):
                until = min(first + bulk._KEYS, common)
                kc, vc = self._gather(first, until, common, scratch)
                step(band, kc, vc, first, until)
            out[b] = self._finish_band(q, qg[b], common, common, last, scratch, partial[band], stats[band])
        return out

    def _forward_512_early(self, bulk, sealed, qg, k, v, q_norm, k_norm, positions, blocks):
        # Encoding early changes only when bytes are written, not which rows
        # each query decodes. Until each chronological append finishes, all
        # recent reads still use that band's own boundary and absolute cursor.
        from q38_seal_batch_codec import append_band, preencode

        pos, heads = self.pos, self._kv * 6
        commons = [_boundary(pos + b.start) for b in blocks]
        latest = _boundary(pos + 511)
        q, new = self._prepare(qg, k, v, q_norm, k_norm, pos, positions)
        preencode(self, new, sealed, latest)
        scratch = cp.empty((2, bulk._KEYS, self._kv, 256), cp.float16)
        partial = cp.empty((4, 128 * heads, 1, 256), cp.float32)
        stats = cp.empty((4, 128 * heads, 1, 2), cp.float32)
        out = cp.empty_like(q)
        grid = (6, 128, self._kv)
        tiles = bulk._Tiles(128 * heads, commons[-1])
        states = [(tiles.packed, tiles.stats)] + [(cp.empty_like(tiles.packed),
                                                 cp.empty_like(tiles.stats)) for _ in range(3)]
        for b, state in zip(blocks, states, strict=True):
            tiles.packed, tiles.stats = state
            tiles.pack(grid, q[b])
        for first in range(0, commons[-1], bulk._KEYS):
            until = min(first + bulk._KEYS, commons[-1])
            kc, vc = self._gather(first, until, commons[-1], scratch)
            for band, common in enumerate(commons):
                width = min(until, common) - first
                if width <= 0:
                    continue
                tiles.packed, tiles.stats = states[band]
                tiles.tile(grid, kc, vc, 0, width, width - 1, first == 0)
                tiles.kernels['merge_prefix'](grid, (128,), (tiles.partial, tiles.stats, partial[band], stats[band],
                    np.int32(first == 0), np.int32(first + width == common)))
        for band, (b, common) in enumerate(zip(blocks, commons, strict=True)):
            append_band(self, new, b.start)
            last = _boundary(pos + b.stop - 1)
            out[b] = self._finish_band(q[b], qg[b], common, common, last, scratch, partial[band], stats[band])
        return out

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
            if _BULK and _BATCH_PREFIX and m == 512:
                import q38_bulk
                sealed = _boundary(self.pos - 1)
                shared = sealed // q38_bulk._KEYS * q38_bulk._KEYS
                if shared or (_EARLY_CODEC and self.pos >= 512):
                    return self._forward_512(q38_bulk, shared, sealed, qg, k, v, q_norm, k_norm, positions)
            result = cp.empty((m, self._kv * 6 * 256), dtype=cp.float32)
            for start in range(0, m, 128):
                block = slice(start, start + 128)
                axes = None if positions is None else positions[block]
                result[block] = self.forward(qg[block], k[block], v[block], q_norm, k_norm, axes)
            return result
        q, new = self._prepare(qg, k, v, q_norm, k_norm, self.pos, positions)
        last = self._append(new)

        heads = self._kv * 6
        splits = min(self.pos + 1, (end + 7) // 8, 128 // m)
        partial = cp.empty((m * heads, splits, 256), cp.float32)
        stats = cp.empty((m * heads, splits, 2), cp.float32)

        # Share the common prefix across all queries. Stop before the first
        # boundary-dependent row; at most 383 positions then need special care.
        first = 0
        common = _boundary(self.pos)
        bulk = (_BULK and m == 128 and common <= self.pos + 1
                and (common != last or end > _WINDOW))
        if bulk:
            import q38_bulk
            # Reuse the bounded tile buffer for the much shorter suffix.
            capacity = min(end, q38_bulk._KEYS)
        else:
            capacity = min(end, _WINDOW)
        scratch = cp.empty((2, capacity, self._kv, 256), cp.float16)
        if bulk:
            q38_bulk._prefix(q, common, lambda a, b: self._gather(a, b, common, scratch), partial, stats)
            first = common
        while first < common and (common != last or end - first > _WINDOW):
            until = min(first + _WINDOW, common)
            kc, vc = self._gather(first, until, common, scratch)
            q38_attn.gqa_scan(q, kc, vc, until-first-1, partial, stats, resume=first != 0)
            first = until

        return self._finish_band(q, qg, first, common, last, scratch, partial, stats)

    def _finish_band(self, q, qg, first, common, last, scratch, partial, stats):
        m, heads = len(q), self._kv * 6
        end = self.pos + m
        if _SUFFIX_FUSED:
            from q38_seal_suffix import try_scan

            if try_scan(self._gather, q, self.pos, first, common, last, scratch, partial, stats, self.shards):
                out = q38_attn.gqa_finish(partial, stats, qg)
                self.pos = end
                return out
        # Each 16-query band may read a different representation of the same
        # token. When reusing the suffix, decode only the blocks whose
        # representation changes for the next band. The raw ring still holds
        # every raw row needed by the first query, even after appending m rows.
        reuse = _SUFFIX_REUSE and common != last
        if reuse:
            # Since the boundary changes, the loop advanced first to common.
            suffix_k, suffix_v = self._gather(first, end, common, scratch)
            previous = common
        start = 0
        while start < m:
            boundary = _boundary(self.pos + start)
            stop = min(m, boundary + 256 - self.pos)
            until = self.pos + stop
            if reuse:
                if boundary > previous:
                    # Each selected K/V plane is contiguous; _gather passes
                    # the planes separately, not the strided combined view.
                    self._gather(previous, boundary, boundary,
                                 scratch[:, previous-first:boundary-first])
                    previous = boundary
                kc, vc = suffix_k[:until-first], suffix_v[:until-first]
            else:
                kc, vc = self._gather(first, until, boundary, scratch)
            rows = slice(start * heads, stop * heads)
            q38_attn.gqa_scan(q[start:stop], kc, vc, self.pos + start - first,
                              partial[rows], stats[rows], resume=first != 0)
            start = stop
        out = q38_attn.gqa_finish(partial, stats, qg)
        self.pos = end
        return out
