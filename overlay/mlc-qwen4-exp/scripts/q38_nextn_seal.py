# SPDX-License-Identifier: Apache-2.0
"""Seal4 KV for the native two-position NextN predictor, optionally graphed.

Use the same ordered GPU0 caller stream as NextN. The predictor reuses the
standard weights, target carry and heads, with one unsharded SealGQA per slot.
Proposals never publish a cursor or carry. With Q38_SEAL_NEXTN_GRAPH=1 in
FP32 vector mode, Q38_SEAL_NEXTN_REUSE_ANCHOR=1 can reuse the matching
proposal's anchor after target verification. The default rebuilds all
accepted rows with commit.
"""

import operator
import os
from pathlib import Path

import cupy as cp
import numpy as np

from q38_nextn import HIDDEN, NextN, _Step, _aligned_fp32, _fp32_vector
from q38_seal import SealGQA, _boundary, _kernels


@cp.memoize(for_each_device=True)
def _prepare_kv():
    # Use exactly the GQA K normalization, text RoPE and FP16 conversion,
    # without projecting or preparing Q. Text and staging offsets differ.
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/attn.cu'
    code = source.read_text(encoding='utf-8').replace(
        'extern "C" __global__ void gqa_prepare(', '__device__ __forceinline__ void gqa_prepare(')
    code += '\n' + r'''
extern "C" __global__ void nextn_seal_prepare(const float *k, const float *v, const float *kn,
                                              half *kc, half *vc, int pos) {
    static_assert(NQ == 24 && NKV == 4);
    if (blockIdx.x < NQ) return;
    gqa_prepare(nullptr, k, v, nullptr, kn, nullptr, kc, vc, pos, nullptr, 0);
}
'''
    mod = cp.RawModule(code=code, options=('--std=c++17', '-DQ38_SHARDS=1'))
    return mod.get_function('nextn_seal_prepare')


class _SealKV(SealGQA):
    def adopt_anchor(self, pos):
        """Publish the raw row already written by the matching proposal."""
        if pos != self.pos or not 0 <= pos < self.context:
            raise ValueError('Seal4 NextN anchor must follow the current prefix')
        prev, last = _boundary(pos - 1), _boundary(pos)
        if last > prev:
            # Use the ordinary eager encoder, even if the proposal already
            # encoded a copy. This whole block predates the anchor by >=240
            # positions and has not been touched by the speculative writes.
            self._seal(prev, last)
        self.pos = pos + 1

    def append_kv(self, k, v, k_norm, pos):
        """Append prefill/verified KV without running attention or creating Q."""
        if pos != self.pos or not 1 <= len(k) <= self.context - pos:
            raise ValueError('Seal4 NextN write must append within the current prefix')
        prepare, append = _prepare_kv(), _kernels()['append_raw']
        for offset in range(0, len(k), 128):
            m = min(len(k) - offset, 128)
            start, end = pos + offset, pos + offset + m
            new = cp.empty((2, m, self._kv, 256), cp.float16)
            prepare((28, m), (128,), (k[offset:], v[offset:], k_norm, new[0], new[1], np.int32(start)))
            append((m, 2), (32 * self._kv,), (new, self._raw, np.int32(start)))
            prev, last = _boundary(start - 1), _boundary(end - 1)
            if last > prev:
                self._seal(prev, last)
            self.pos = end


def _proposal_depth(model, slots):
    from q38_graph import _seal_depth

    # A proposal writes p and p+1, not p+2. The bucket limit is exclusive.
    return _seal_depth(max(model.pos[s] for s in slots) + 1, model.context)


class _SealRepair:
    """Eager repair behind NextN's graphed-proposal identity checks."""

    def __init__(self, slots):
        self.slots = slots

    def launch(self, model, rows, counts, raw_hidden):
        from q38_fuse import norm

        # The proposal's anchor used the committed target carry. Its second
        # row used predictor hidden instead, and must never be adopted.
        ids = [t for row, n in zip(rows, counts, strict=True) for t in row[1:n]]
        packed = cp.asarray(model.embedding[0][ids], blocking=True) if ids else None
        # RMSNorm is row-local; rejected verifier rows are never used below.
        main = norm(raw_hidden, model._output_norm)
        if ids:
            prev = [main[3*i:3*i+n-1] for i, n in enumerate(counts) if n > 1]
            _, _, k, v = model._prefix(packed, prev[0] if len(prev) == 1 else cp.concatenate(prev))

        # Enqueue projection before touching any KV on the same stream. A
        # subsequent error is fatal, not a reason to retry with a partial cache.
        first = 0
        for slot, n in zip(self.slots, counts, strict=True):
            kv, pos = model._kv[slot], model.pos[slot]
            kv.adopt_anchor(pos)
            if n > 1:
                end = first + n - 1
                model._append_prefill(kv, k[first:end], v[first:end], pos + 1)
                first = end
        for i, (slot, n) in enumerate(zip(self.slots, counts, strict=True)):
            model._pending[slot] = main[3*i+n-1]


class _SealStep(_Step):
    def _make_repair(self, model):
        # The base step calls this only for a graph captured in FP32 dot mode.
        return _SealRepair(self.slots)

    def _make_views(self, model, slots):
        # The graph-safe view reads the same live Seal4 pools without advancing
        # Python cursors. It is opt-in because its capture depth is fixed.
        if getattr(model, '_graph', False):
            from q38_dyn_seal import DynamicSealGQA
            self.depth = _proposal_depth(model, slots)
            views = []
            for i, slot in enumerate(slots):
                # A slot's solo and paired steps are serialized by the same
                # worker. The *two* slots must retain distinct output buffers
                # until _Step has concatenated their results.
                view = DynamicSealGQA(model._kv[slot], self._pos[i], depth=self.depth,
                                      shared=model._scratch[slot])
                if model._scratch[slot] is None:
                    model._scratch[slot] = view
                views.append(view)
            return views
        return [model._kv[s] for s in slots]

    def _set_positions(self, model, step):
        if model._graph:
            super()._set_positions(model, step)

    def propose(self, model, tokens):
        # With p the published cursor, appending p and p+1 can only evict
        # ring rows p-384 and p-383, older than the committed raw boundary
        # (>= p-256). Sink writes, if any, are likewise beyond the prefix.
        # A speculative seal only writes blocks beyond the committed code
        # boundary. Replay recomputes them from raw when it crosses again.
        # Thus there is no KV copy or rollback kernel, just a cursor rewind.
        try:
            return super().propose(model, tokens)
        finally:
            for slot, view in zip(self.slots, self._views, strict=True):
                if hasattr(view, 'pos'):
                    view.pos = model.pos[slot]


class SealNextN(NextN):
    """Construct in place of NextN to use compressed KV."""

    def _make_kv(self):
        return [_SealKV(self.context) for _ in range(2)]

    def __init__(self, target, reader):
        super().__init__(target, reader)
        self._scratch = [None, None]
        self.repair_enabled = self._can_reuse_anchor()

    def _can_reuse_anchor(self):
        # Match dense repair's singleton-vs-short-batch dot and norm order.
        return (os.environ.get('Q38_SEAL_NEXTN_REUSE_ANCHOR') == '1'
                and self._graph and _fp32_vector() and HIDDEN == 5120
                and _aligned_fp32(self._pending, (2, HIDDEN))
                and all(_aligned_fp32(w, (HIDDEN,)) for w in (
                    self._output_norm, self._w['nextn.enorm.weight'],
                    self._w['nextn.hnorm.weight'], self._w['attn_norm.weight'])))

    def _use_graph(self, target):
        return target.use_graph and os.environ.get('Q38_SEAL_NEXTN_GRAPH') == '1'

    def _get_step(self, slots):
        # Warmup typically captures at 2048, but a real review starts at 8192.
        # Old graphs return NaNs past their depth. Drop them before allocating
        # the replacement; both prediction heads drain before proposal returns.
        if self._graph and slots in self._steps and self._steps[slots].depth != _proposal_depth(self, slots):
            del self._steps[slots]
        return super()._get_step(slots)

    def _make_step(self, slots):
        return _SealStep(self, slots)

    def _append_prefill(self, kv, k, v, pos):
        kv.append_kv(k, v, self._w['attn_k_norm.weight'], pos)

    def try_repair(self, slots, ids, counts, raw_hidden):
        proposal = self._proposal
        if (proposal is None or not self.repair_enabled or not self._graph
                or any(not 1 <= self.pos[s] <= self.context - 3 or self._kv[s].pos != self.pos[s]
                       for s in proposal[0])):
            self._proposal = None
            return False
        try:
            slots = tuple(map(operator.index, slots))
            rows = tuple(tuple(map(operator.index, row)) for row in ids)
            counts = tuple(map(operator.index, counts))
        except (TypeError, ValueError):
            self._proposal = None
            return False
        if any(not 0 <= t < self.active_vocab for row in rows for t in row):
            self._proposal = None
            return False
        # Inherited checks consume the identity, verify slots, positions and
        # all three ids, and publish model cursors only after repair launches.
        # Deliberately do not catch launch errors for fallback.
        return super().try_repair(slots, rows, counts, raw_hidden)

    def reset(self, slot):
        super().reset(slot)
        self._kv[slot].reset()
