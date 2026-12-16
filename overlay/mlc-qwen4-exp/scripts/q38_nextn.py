# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 text MTP=2: one unsharded blk.64, two independent prefixes on GPU 0.

Use one worker and one ordered caller stream. At position p the predictor
consumes (token[p], h[p-1]); the first h is zero. The target supplies raw
residuals, not h. Only prefill/commit/try_repair publish positions and target h.
Draft steps may overwrite the invisible suffix, never the committed prefix.
Q38_NEXTN_TP_HEAD=1 shares both target vocabulary shards in place. Only the
normalized predictor rows cross to GPU 1; the predictor and its KV stay on 0.
Q38_NEXTN_REPAIR=1 reuses a matching proposal's anchor after verification.
Keep weights, caches and projection settings fixed for the life of the graphs.
"""

import operator
import os
from pathlib import Path

from q38_model import HIDDEN, TRUNK, _weights, layer_shapes
from q38_tp import _shard


def _layout(reader):
    # Unlike trunk layer 64 % 4, NextN is always a full attention block.
    specs = layer_shapes(TRUNK - 1) | {
        'nextn.eh_proj.weight': (2 * HIDDEN, HIDDEN),
        'nextn.enorm.weight': (HIDDEN,), 'nextn.hnorm.weight': (HIDDEN,),
        'nextn.shared_head_norm.weight': (HIDDEN,),
    }
    prefix = f'blk.{TRUNK}.'
    block = [t for t in reader.tensors if t.name.startswith(prefix)]
    weights = {t.name[len(prefix):]: t for t in block}
    if len(block) != len(specs) or weights.keys() != specs.keys():
        raise ValueError('Expected exactly 15 blk.64 tensors with shared embedding and head')
    for name, shape in specs.items():
        kind = 'F32' if len(shape) == 1 else (
            'Q8_0' if name in ('attn_k.weight', 'attn_v.weight') else 'Q6_K')
        t = weights[name]
        if tuple(t.shape) != shape or t.tensor_type.name != kind:
            raise ValueError(f'Unexpected NextN shape or dtype: {t.name}')
    return weights


def _append_kernels():
    import cupy as cp

    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    code = (cpp / 'attn.cu').read_text(encoding='utf-8').replace(
        'extern "C" __global__ void gqa_prepare(', '__device__ __forceinline__ void gqa_prepare(')
    code += '\n' + (cpp / 'nextn.cu').read_text(encoding='utf-8')
    mod = cp.RawModule(code=code, options=('--std=c++17', '-DQ38_SHARDS=1'))
    return mod.get_function('nextn_append'), mod.get_function('nextn_repair')


def _fp32_vector():
    # Only this singleton mode has the dot order used by linear_rows.
    import q38_quant
    import q38_vector

    return q38_quant.VECTOR and not q38_vector.DP4A


def _aligned_fp32(a, shape):
    import cupy as cp

    return (isinstance(a, cp.ndarray) and a.device.id == 0 and a.shape == shape
            and a.dtype == cp.float32 and a.flags.c_contiguous and a.data.ptr % 16 == 0)


def _linear(x, matrix):
    # Small replay batches and paired proposals use the singleton's FP32 dot
    # order. Larger prompt chunks use the target's bounded FP16 prefill GEMM.
    if len(x) in (2, 3, 4, 6):
        from q38_verify_dot import linear_rows
        return linear_rows(x, *matrix)
    from q38_quant import linear
    return linear(x, *matrix)


class NextN:
    """Bind a loaded TP target and the same verified GGUFReader on device 0."""

    def __init__(self, target, reader):
        import cupy as cp

        block = _layout(reader)
        self.context = operator.index(target.context)
        self.active_vocab = target.active_vocab
        self.embedding = target.embedding  # host-mapped GGUF; upload selected rows only
        self._output_norm = target.norms[0]
        left = target.heads[0]
        output = next(t for t in reader.tensors if t.name == 'output.weight')
        rows = len(left[0])
        if (cp.cuda.runtime.getDevice() != 0 or left[0].device.id != 0 or self._output_norm.device.id != 0
                or target.image is not None or not rows < self.active_vocab <= 2 * rows
                or tuple(output.shape) != (HIDDEN, 2 * rows) or output.tensor_type.name != 'Q6_K'
                or int(output.tensor_type) != left[1] or len(self.embedding[0]) != 2 * rows):
            raise ValueError('Expected GPU0 text target with equal Q6_K vocabulary shards')
        self._tp_head = os.environ.get('Q38_NEXTN_TP_HEAD') == '1'
        if self._tp_head:
            if (len(target.heads) != 2 or target.heads[1][1] != left[1]
                    or not isinstance(target.heads[1][0], cp.ndarray)
                    or target.heads[1][0].device.id != 1
                    or target.heads[1][0].shape != left[0].shape):
                raise ValueError('NextN TP head requires the matching Q6_K shard on GPU1')
            self._heads = left, target.heads[1]
        else:
            self._heads = left, _weights(_shard(output, 'output.weight', 1))
        self._w = {name: _weights(t)[0] if t.tensor_type.name == 'F32' else _weights(t)
                   for name, t in block.items()}
        self._kv = self._make_kv()
        self._pending = cp.zeros((2, HIDDEN), cp.float32)
        self.pos = [0, 0]
        self._append_kv, self._repair_kv = _append_kernels()
        self._graph = self._use_graph(target)
        self._steps = {}
        self._proposal = None
        # Repacking an unaligned row could switch q38_fuse.norm's reduction.
        self.repair_enabled = (
            os.environ.get('Q38_NEXTN_REPAIR') == '1' and self._graph and _fp32_vector()
            and HIDDEN == 5120 and _aligned_fp32(self._pending, (2, HIDDEN))
            and all(_aligned_fp32(w, (HIDDEN,)) for w in (
                self._output_norm, self._w['nextn.enorm.weight'], self._w['nextn.hnorm.weight'],
                 self._w['attn_norm.weight'])))

    def _make_kv(self):
        from q38_attn import GQA

        return [GQA(self.context) for _ in range(2)]

    def _use_graph(self, target):
        return target.use_graph

    def _append_prefill(self, kv, k, v, pos):
        import numpy as np

        self._append_kv((28, len(k)), (128,),
                        (k, v, self._w['attn_k_norm.weight'], kv.k_cache, kv.v_cache, np.int32(pos)))

    def _make_step(self, slots):
        return _Step(self, slots)

    def _get_step(self, slots):
        if slots not in self._steps:
            self._steps[slots] = self._make_step(slots)
        return self._steps[slots]

    def _slot(self, slot):
        import cupy as cp

        slot = operator.index(slot)
        if slot not in (0, 1) or cp.cuda.runtime.getDevice() != 0:
            raise ValueError('Expected NextN slot 0 or 1 on GPU0')
        return slot

    def _ids(self, ids):
        ids = [operator.index(i) for i in ids]
        if not ids or any(not 0 <= i < self.active_vocab for i in ids):
            raise ValueError('Expected nonempty active token ids')
        return ids

    def reset(self, slot):
        self._proposal = None
        slot = self._slot(slot)
        self._pending[slot].fill(0)
        self.pos[slot] = 0  # stale KV will be overwritten before any causal read

    def _prefix(self, packed, previous):
        import cupy as cp
        from q38_fuse import norm
        from q38_quant import dequantize

        w = self._w
        e = dequantize(packed, self.embedding[1]).astype(cp.float32)
        eh = cp.concatenate((norm(e, w['nextn.enorm.weight']),
                             norm(previous, w['nextn.hnorm.weight'])), axis=1)
        x = _linear(eh, w['nextn.eh_proj.weight'])
        h = norm(x, w['attn_norm.weight'])
        return x, h, _linear(h, w['attn_k.weight']), _linear(h, w['attn_v.weight'])

    def prefill(self, slot, ids, raw_hidden):
        """Append prompt rows; h is output-normalized *before* shifting by one."""
        self._proposal = None
        import cupy as cp
        from q38_fuse import norm

        slot, ids = self._slot(slot), self._ids(ids)
        pos = self.pos[slot]
        if not 0 <= pos <= self.context - len(ids):
            raise ValueError('NextN context exceeded')
        if (not isinstance(raw_hidden, cp.ndarray) or raw_hidden.device.id != 0
                or raw_hidden.shape != (len(ids), HIDDEN) or raw_hidden.dtype != cp.float32):
            raise ValueError('Expected one raw GPU0 FP32 hidden row per input token')
        kv, carry = self._kv[slot], self._pending[slot:slot + 1]
        # Bound prompt scratch regardless of the trunk's prefill chunk size.
        for first in range(0, len(ids), 512):
            part = ids[first:first + 512]
            raw = cp.ascontiguousarray(raw_hidden[first:first + len(part)])
            main = norm(raw, self._output_norm)
            prev = carry if len(part) == 1 else cp.concatenate((carry, main[:-1]))
            packed = cp.asarray(self.embedding[0][part], blocking=True)
            _, _, k, v = self._prefix(packed, prev)
            self._append_prefill(kv, k, v, pos + first)
            carry = main[-1:]
        self._pending[slot] = carry[0]  # own the row even if target storage is reused
        self.pos[slot] = pos + len(ids)

    def commit(self, slot, ids, raw_hidden):
        """Rebuild anchor + 0..2 accepted rows with real h, even without propose."""
        self._proposal = None
        if not 1 <= len(ids) <= 3:
            raise ValueError('NextN commit requires 1..3 rows')
        self.prefill(slot, ids, raw_hidden)

    def _propose(self, slots, tokens):
        self._proposal = None
        slots = tuple(map(self._slot, slots))
        tokens = self._ids(tokens)
        if len(tokens) != len(slots) or any(not 1 <= self.pos[s] <= self.context - 2 for s in slots):
            raise ValueError('Need one anchor, a committed prefix and two free KV rows per slot')
        step = self._get_step(slots)
        proposals = step.propose(self, tokens)
        if (step.repair is not None and _fp32_vector()
                and all(self.pos[s] <= self.context - 3 for s in slots)):
            rows = tuple((t, *pair) for t, pair in zip(tokens, proposals, strict=True))
            self._proposal = slots, tuple(self.pos), rows
        return proposals

    def propose(self, slot, token):
        """Return two greedy proposals, retaining the committed cursor and h."""
        return self._propose((slot,), [token])[0]

    def propose_pair(self, tokens):
        """Predict [(d1, d2), (d1, d2)] in slot order, even at unequal positions."""
        return self._propose((0, 1), tokens)

    def try_repair(self, slots, ids, counts, raw_hidden):
        """After verifier commit only: consume the immediately preceding proposal.

        Supply all three input ids and raw target rows per slot, in slot order.
        False means nothing published; rebuild the accepted prefixes with commit.
        A launch error is fatal, not a reason to retry a possibly partial write.
        """
        proposal, self._proposal = self._proposal, None
        if proposal is None:
            return False
        import cupy as cp

        slots = tuple(map(operator.index, slots))
        rows = tuple(tuple(map(operator.index, row)) for row in ids)
        counts = tuple(map(operator.index, counts))
        if (proposal != (slots, tuple(self.pos), rows) or len(counts) != len(slots)
                or any(not 1 <= n <= 3 for n in counts) or not _fp32_vector()
                or cp.cuda.runtime.getDevice() != 0
                or not _aligned_fp32(raw_hidden, (3 * len(slots), HIDDEN))):
            return False
        self._steps[slots].repair.launch(self, rows, counts, raw_hidden)
        for slot, n in zip(slots, counts, strict=True):
            self.pos[slot] += n
        return True


def _capture(run):
    # Graph nodes contain raw pointers. Warm and capture on the same stream,
    # keeping a private pool alive and unused for the lifetime of this graph.
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.Stream(non_blocking=True) as stream, cp.cuda.using_allocator(pool.malloc):
        run()
        stream.synchronize()
        stream.begin_capture()
        try:
            run()
        finally:
            graph = stream.end_capture()
        graph.upload(stream)
        stream.synchronize()
    return graph, pool


class _Repair:
    """One fixed slot tuple; the suffix is private until the final masked stores."""

    def __init__(self, model, slots):
        import cupy as cp

        self.slots = slots
        n = len(slots)
        self._packed = cp.zeros((2 * n, model.embedding[0].shape[1]), cp.uint8)
        self._hidden = cp.zeros((3 * n, HIDDEN), cp.float32)
        # Lazy capture can occur with live prefixes. Zero count disables both
        # the KV stores and the carry copy during _capture's warmup run.
        self._info = cp.zeros((n, 2), cp.int32)
        self._graph, self._pool = _capture(lambda: self._body(model))

    def _body(self, model):
        import cupy as cp
        import numpy as np
        from q38_fuse import norm

        main = norm(self._hidden, model._output_norm)
        # Suffix inputs d1 and d2 take h(anchor) and h(d1), respectively.
        previous = main[:2] if len(self.slots) == 1 else cp.concatenate((main[:2], main[3:5]))
        _, _, k, v = model._prefix(self._packed, previous)
        for i, slot in enumerate(self.slots):
            cache = model._kv[slot]
            model._repair_kv((28, 2), (128,),
                (k[2*i:], v[2*i:], model._w['attn_k_norm.weight'], cache.k_cache, cache.v_cache,
                 self._info[i], main[3*i:], model._pending[slot], np.int32(model.context)))

    def launch(self, model, rows, counts, raw_hidden):
        import cupy as cp
        import numpy as np

        info = [(model.pos[s], n) for s, n in zip(self.slots, counts, strict=True)]
        self._info.set(np.asarray(info, dtype=np.int32))
        self._packed.set(model.embedding[0][[t for row in rows for t in row[1:]]])
        cp.copyto(self._hidden, raw_hidden)
        self._graph.launch(cp.cuda.get_current_stream())


class _Head:
    """Reduce one or both local shards, keeping ids in global token space."""

    def __init__(self, h, heads, active_vocab, first_rank=0):
        import cupy as cp
        import q38_graph

        self.h = h
        self._heads = heads
        self._first = first_rank
        self._active = active_vocab
        self._partial = cp.empty((len(h), 256, 2), cp.uint32)
        self.result = cp.empty((len(h), 3), cp.uint32)
        _, self._best, self._finish = q38_graph._kernels(q38_graph.COMPACT)

    def run(self):
        import numpy as np

        blocks = 256 // len(self._heads)
        for j, head in enumerate(self._heads):
            logits = _linear(self.h, head)
            stride = logits.shape[1]
            offset = (self._first + j) * stride
            active = min(stride, self._active - offset)
            for i in range(len(self.h)):
                self._best((blocks,), (256,), (logits[i], np.int32(active), np.int32(offset),
                                                self._partial[i, j*blocks:]))
        for i in range(len(self.h)):
            self._finish((1,), (256,), (self._partial[i], np.uint64(0), np.int32(0), self.result[i]))


class _HeadRank(_Head):
    """One independent head graph. Never use the target's KV, links or streams."""

    def __init__(self, model, rank, h, incoming=None):
        import numpy as np
        from q38_graph import _pinned

        super().__init__(h, (model._heads[rank],), model.active_vocab, rank)
        self._incoming = incoming
        self.host = _pinned(self.result.size, np.uint32).reshape(self.result.shape)
        self._graph = None
        if model._graph:
            self._graph, self._pool = _capture(self.run)

    def run(self):
        import cupy as cp

        rt, stream = cp.cuda.runtime, cp.cuda.get_current_stream()
        if self._incoming is not None:
            rt.memcpyAsync(self.h.data.ptr, self._incoming.ptr, self.h.nbytes, rt.memcpyHostToDevice, stream.ptr)
        super().run()
        rt.memcpyAsync(self.host.ctypes.data, self.result.data.ptr, self.result.nbytes,
                       rt.memcpyDeviceToHost, stream.ptr)

    def launch(self, stream):
        if self._graph is None:
            self.run()
        else:
            self._graph.launch(stream)


class _TPHead:
    def __init__(self, model, h):
        import cupy as cp

        self._host = cp.cuda.alloc_pinned_memory(h.nbytes)
        self._ready = cp.cuda.Event(disable_timing=True)
        self._left = _HeadRank(model, 0, h)
        self._device = cp.cuda.Device(1)
        with self._device:
            self._right = _HeadRank(model, 1, cp.empty(h.shape, h.dtype), self._host)

    def predict(self):
        import cupy as cp
        import numpy as np

        left, right = self._left, self._right
        rt, local = cp.cuda.runtime, cp.cuda.get_current_stream()
        # Record after the D2H but BEFORE the local projection: the remote
        # projection waits for h, not for the local logits. Use the current
        # stream on each rank even when the caller switches between replays.
        # Drain both before reading results or reusing pinned storage, including
        # on a launch failure. No peer access or cross-rank polling required.
        try:
            rt.memcpyAsync(self._host.ptr, left.h.data.ptr, left.h.nbytes, rt.memcpyDeviceToHost, local.ptr)
            self._ready.record(local)
            left.launch(local)
            with self._device:
                remote = cp.cuda.get_current_stream()
                try:
                    remote.wait_event(self._ready)
                    right.launch(remote)
                finally:
                    remote.synchronize()
        finally:
            local.synchronize()
        a, b = (rank.host.view(np.float32)[:, 0] for rank in (left, right))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise FloatingPointError('Non-finite NextN logits')
        # Both shards already chose their lowest id. On a tie rank 0 wins.
        return [int((right if b[i] > a[i] else left).host[i, 1]) for i in range(len(a))]


class _Step:
    """One predictor invocation. Reuse the same graph and feed back its h_nextn."""

    def __init__(self, model, slots):
        import cupy as cp

        self.slots = slots
        n = len(slots)
        self._packed = cp.zeros((n, model.embedding[0].shape[1]), cp.uint8)
        self._h = cp.zeros((n, HIDDEN), cp.float32)
        self._pos = cp.full((n, 4), -1, cp.int32)
        self._views = self._make_views(model, slots)
        self._head = (_TPHead(model, self._h) if model._tp_head
                      else _Head(self._h, model._heads, model.active_vocab))
        self._graph = None
        self.repair = None
        if model._graph:
            # At pos=-1 the warmup cannot touch either live KV prefix.
            self._graph, self._pool = _capture(lambda: self._body(model))
            # Never reuse an anchor captured under a different dot mode, even
            # if a caller later restores the singleton projection settings.
            if model.repair_enabled and _fp32_vector():
                self.repair = self._make_repair(model)

    def _make_repair(self, model):
        return _Repair(model, self.slots)

    def _make_views(self, model, slots):
        from q38_dyn import DynamicGQA

        return [DynamicGQA(model._kv[s], self._pos[i]) for i, s in enumerate(slots)]

    def _body(self, model):
        import cupy as cp
        from q38_fuse import norm, swiglu

        w = model._w
        x, h, k, v = model._prefix(self._packed, self._h)
        qg = _linear(h, w['attn_q.weight'])
        # Matrices are shared, but each row scans only its own causal window.
        outputs = [view.forward(qg[i:i+1], k[i:i+1], v[i:i+1],
                                w['attn_q_norm.weight'], w['attn_k_norm.weight'])
                   for i, view in enumerate(self._views)]
        y = outputs[0] if len(outputs) == 1 else cp.concatenate(outputs)
        x += _linear(y, w['attn_output.weight'])
        h = norm(x, w['post_attention_norm.weight'])
        mid = swiglu(_linear(h, w['ffn_gate.weight']), _linear(h, w['ffn_up.weight']))
        x += _linear(mid, w['ffn_down.weight'])
        # The *normalized* draft state, not x or a target output_norm(x),
        # is both the shared head input and the next predictor's h input.
        self._h[:] = norm(x, w['nextn.shared_head_norm.weight'])
        if not model._tp_head:
            self._head.run()  # keep the serial fallback in the predictor graph

    def _set_positions(self, model, step):
        for i, slot in enumerate(self.slots):
            self._pos[i].fill(model.pos[slot] + step)

    def propose(self, model, tokens):
        import cupy as cp
        import numpy as np

        for i, slot in enumerate(self.slots):
            self._h[i] = model._pending[slot]
        predictions = []
        for step in range(2):
            self._packed.set(model.embedding[0][tokens])
            self._set_positions(model, step)
            if self._graph is None:
                self._body(model)
            else:
                self._graph.launch(cp.cuda.get_current_stream())
            if model._tp_head:
                tokens = self._head.predict()
            else:
                result = self._head.result.get()
                if not np.isfinite(result[:, 0].view(np.float32)).all():
                    raise FloatingPointError('Non-finite NextN logits')
                tokens = result[:, 1].tolist()
            predictions.append(tokens)
        return list(zip(*predictions, strict=True))
