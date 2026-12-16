# SPDX-License-Identifier: Apache-2.0
"""One speculative TP2 replay and explicit prefix commits for one or two slots.

Matches compact, fused, FP32-vector singleton decode on the original GGUF
weights. Keep the target's allocations stable and use a single owning worker.
"""

import operator
import os
from pathlib import Path
from weakref import ref

import cupy as cp
import numpy as np

import q38_fuse
from q38_graph import _pinned, _seal_depth, _THREADS, _TIMEOUT
from q38_model import HIDDEN, _norm
from q38_seal import SealGQA, _WINDOW
from q38_verify_dot import linear, linear_rows
from q38_verify_kv import GDNBank, VerifyGQA
from q38_verify_seal import SealVerifyPositions, VerifySealGQA


@cp.memoize(for_each_device=True)
def _kernels():
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    code = '\n'.join((cpp / name).read_text(encoding='utf-8')
                     for name in ('graph.cu', 'fuse.cu', 'verify_graph.cu'))
    for name in ('q38_best', 'q38_finish', 'rates_q8'):
        code = code.replace('extern "C" __global__ void ' + name,
                            '__device__ __forceinline__ void ' + name)
    module = cp.RawModule(code=code, backend='nvrtc',
                          options=('--std=c++17', '-DQ38_COMPACT=1'))
    return {name: module.get_function(name) for name in (
        'q38_exchange_compact', 'verify_rates', 'verify_best', 'verify_finish')}


@cp.memoize(for_each_device=True)
def _triple_kernel():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/verify_triple.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',))
    return module.get_function('verify_triple')


def _layout(rows, triple):
    # The head's 256-thread finish CTA must check every exchange tile.
    threads, values, words = (64, 6, 2) if triple else (_THREADS, 2, 1)
    tiles, tail = divmod(rows * HIDDEN, threads * values)
    if tail or not 1 <= tiles <= _THREADS or (triple and rows not in (3, 6)):
        raise ValueError('Invalid TP2 verification exchange size')
    return tiles, threads, 4 * tiles * threads * words


def _mailbox(rows=4, triple=False):
    # Two alternating pages, two rank-owned stripes per page. Never reset
    # either the mail or the generation counters on a target reset.
    mail = _pinned(_layout(rows, triple)[2], np.uint64)
    mail.fill(0)
    return mail


class _Exchange:
    """One compact exchange over all contiguous rows, across both slots."""

    def __init__(self, rank, mail, rows=4, triple=False):
        self._rows = rows
        self.tiles, self._threads, size = _layout(rows, triple)
        if (rank not in (0, 1) or rank != cp.cuda.runtime.getDevice()
                or mail.dtype != np.uint64 or not mail.flags.c_contiguous or mail.size != size):
            raise ValueError('Invalid TP2 verification mailbox')
        ptr = cp.cuda.runtime.pointerGetAttributes(mail.ctypes.data).devicePointer
        if not ptr or ptr % 8:
            raise RuntimeError('TP2 graphs require mapped, aligned pinned host memory')
        self._mail = mail
        self._address = np.uint64(ptr)
        self._rank = np.int32(rank)
        self._exchange = _triple_kernel() if triple else _kernels()['q38_exchange_compact']
        self.state = cp.zeros((self.tiles, 2), cp.uint32)

    def residual(self, x, partial, timeout=_TIMEOUT):
        if cp.cuda.runtime.getDevice() != self._rank or any(
                not isinstance(a, cp.ndarray) or a.device.id != self._rank or
                a.shape != (self._rows, HIDDEN) or a.dtype != cp.float32 or
                not a.flags.c_contiguous or a.data.ptr % 8 for a in (x, partial)):
            raise ValueError('Expected local aligned contiguous FP32 verification residuals')
        self._exchange((self.tiles,), (self._threads,), (self._address, self._rank, partial, x,
                                                         self.state, np.uint64(timeout)))


def _project(x, packed, qtype):
    return (linear if len(x) == 4 else linear_rows)(x, packed, qtype)


def _rates(x, a, b):
    # Unlike a regular Q8_0 projection, q38_fuse.rates reduces a whole CTA
    # per head. Batch the original 48 CTAs in grid.y, not the dot products.
    m = len(x)
    if (x.shape != (m, 5120) or x.dtype != cp.float32 or not x.flags.c_contiguous or
            any(q != 8 or p.shape != (24, 5440) or p.dtype != cp.uint8 or p.data.ptr % 2
                or not p.flags.c_contiguous for p, q in (a, b))):
        return _project(x, *a), _project(x, *b)
    alpha = cp.empty((m, 24), cp.float32)
    beta = cp.empty_like(alpha)
    _kernels()['verify_rates']((48, m), (256,), (x, a[0], b[0], alpha, beta))
    return alpha, beta


def _attn(x, layer, views):
    w = layer.params
    h = q38_fuse.norm(x, w['attn_norm.weight'])
    if layer.full:
        qg = _project(h, *w['attn_q.weight'])
        k = _project(h, *w['attn_k.weight'])
        v = _project(h, *w['attn_v.weight'])
        # Only the causal scans split. Both independent views reuse the same
        # scratch; finish writes slot-major slices directly for one output dot.
        rows = len(x) // len(views)
        y = cp.empty((len(x), qg.shape[1] // 2), cp.float32)
        for slot, view in enumerate(views):
            s = slice(slot * rows, (slot + 1) * rows)
            view.forward(qg[s], k[s], v[s], w['attn_q_norm.weight'],
                         w['attn_k_norm.weight'], out=y[s])
        return _project(y, *w['attn_output.weight'])
    alpha, beta = _rates(h, w['ssm_alpha.weight'], w['ssm_beta.weight'])
    y = views.forward(_project(h, *w['attn_qkv.weight']), _project(h, *w['attn_gate.weight']),
                      alpha, beta, w['ssm_conv1d.weight'], w['ssm_a'], w['ssm_dt.bias'],
                      w['ssm_norm.weight'])
    return _project(y, *w['ssm_out.weight'])


def _ffn(x, w):
    h = q38_fuse.norm(x, w['post_attention_norm.weight'])
    gate = _project(h, *w['ffn_gate.weight'])
    up = _project(h, *w['ffn_up.weight'])
    return _project(q38_fuse.swiglu(gate, up), *w['ffn_down.weight'])


class _Rank:
    def __init__(self, targets, rank, mail, inputs, io, rows, triple, depths, arena):
        target = targets[0]
        slots = len(targets)
        m = slots * rows
        self.device = target.devices[rank]
        self.ready = cp.cuda.Event(disable_timing=True)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self._inputs = inputs
        self.result = _pinned(m * 3, np.uint32).reshape(m, 3)
        self._head = target.heads[rank]
        self._norm = target.norms[rank]
        self._stride = len(self._head[0])
        self._offset = rank * self._stride
        self._active = min(self._stride, target.active_vocab - self._offset)
        if not 0 < self._active <= self._stride:
            raise ValueError('Both vocabulary shards must contain active rows')

        # The graph retains addresses, not Python references. Warm on the
        # capture stream and keep this pool private for the entire graph life.
        self._pool = cp.cuda.MemoryPool()
        with self.stream:
            self._link = _Exchange(rank, mail, m, triple)
            self._ops = _kernels()
            self._io = io
            self._pos = self._io[:4 * slots].view(cp.int32).reshape(slots, 4)
            self.x = self._io[4 * slots:].reshape(m, HIDDEN)
            self._result = cp.zeros((m, 3), cp.uint32)
            self._partial = cp.empty((m, _THREADS, 2), cp.uint32)
            groups = [t.groups[rank] for t in targets]
            recurrent = [[l.attention for l in group if not l.full] for group in groups]
            self.bank = GDNBank(*recurrent, rows=rows, arena=arena)
            self._layers = []
            shared = None
            shared_seal = {}
            self._seal_positions = tuple(None if depth is None else
                                         SealVerifyPositions(self._pos[slot], rows, depth)
                                         for slot, depth in enumerate(depths))
            for layers in zip(*groups, strict=True):
                layer = layers[0]
                if layer.full:
                    view = []
                    for slot, original in enumerate(layers):
                        if isinstance(original.attention, SealGQA):
                            pos = self._seal_positions[slot]
                            size = min(pos.depth, _WINDOW)
                            # Share fixed-window scratch across serial layers
                            # and slots even if their depth buckets differ.
                            seal = VerifySealGQA(original.attention, pos,
                                                 shared=shared_seal.get(size))
                            shared_seal[size] = seal
                            view.append(seal)
                        else:
                            shared = VerifyGQA(original.attention, self._pos[slot],
                                               shared=shared, rows=rows)
                            view.append(shared)
                else:
                    view = self.bank.view(layer.attention)
                self._layers.append((layer, view))
            self._capture()

    def _capture(self):
        # Host position is -1: GQA skips all cache access. GDN writes private
        # snapshots only. Zero timeout disables the unpaired warmup exchange.
        with cp.cuda.using_allocator(self._pool.malloc):
            self._body(0)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self._body(_TIMEOUT)
            finally:
                self.graph = self.stream.end_capture()
        self.graph.upload(self.stream)
        self.stream.synchronize()

    def _body(self, timeout):
        rt = cp.cuda.runtime
        rt.memcpyAsync(self._io.data.ptr, self._inputs.ctypes.data, self._io.nbytes,
                       rt.memcpyHostToDevice, self.stream.ptr)
        for pos in self._seal_positions:
            if pos is not None:
                pos.prepare()
        for layer, view in self._layers:
            self._link.residual(self.x, _attn(self.x, layer, view), timeout)
            self._link.residual(self.x, _ffn(self.x, layer.params), timeout)
        # DecodeGraph's *head* uses _norm, not fused RMS. Preserve the
        # singleton reduction shape even when CuPy selects CUB reductions.
        m = len(self.x)
        h = cp.concatenate([_norm(self.x[i:i+1], self._norm) for i in range(m)])
        logits = _project(h, *self._head)
        self._ops['verify_best']((_THREADS, m), (_THREADS,),
            (logits, np.int32(self._stride), np.int32(self._active),
             np.int32(self._offset), self._partial))
        self._ops['verify_finish']((m,), (_THREADS,),
            (self._partial, self._link.state, np.int32(self._link.tiles), self._result))
        rt.memcpyAsync(self.result.ctypes.data, self._result.data.ptr, self.result.nbytes,
                       rt.memcpyDeviceToHost, self.stream.ptr)


def _validate(target):
    if ([d.id for d in target.devices] != [0, 1] or len(target.groups) != 2
            or not target.groups[0] or len(target.groups[0]) != len(target.groups[1])
            or len(target.heads[0][0]) != len(target.heads[1][0])
            or target.active_vocab > 2 * len(target.heads[0][0]) or target.image is not None):
        raise ValueError('Expected a text-only TP2 target with equal vocabulary shards')
    if any(not layer.fused or layer.attention.shards != 2 or
           (layer.full and layer.attention.context != target.context)
           for group in target.groups for layer in group):
        raise ValueError('Expected fused TP2 layers with matching context')


def _validate_pair(first, second):
    # Only the first set of projections is captured. Reject accidentally
    # pairing two different models or two shallow copies of the same caches.
    if first is second or first.active_vocab != second.active_vocab:
        raise ValueError('Expected separate slots with the same active vocabulary')
    for r in (0, 1):
        if (first.heads[r][0] is not second.heads[r][0] or first.heads[r][1] != second.heads[r][1]
                or first.norms[r] is not second.norms[r]):
            raise ValueError('Paired targets must share output weights')
        kv = set()
        for a, b in zip(first.groups[r], second.groups[r], strict=True):
            if a.full != b.full or (a.params is not b.params and (
                    a.params.keys() != b.params.keys() or
                    any(v is not b.params[k] for k, v in a.params.items()))):
                raise ValueError('Paired targets must share layer weights')
            if a.full:
                for layer in (a, b):
                    attn = layer.attention
                    caches = ((attn._raw, attn._codes, attn._scales, attn._means)
                              if isinstance(attn, SealGQA) else (attn.k_cache, attn.v_cache))
                    for cache in caches:
                        if cache.data.ptr in kv:
                            raise ValueError('Paired targets require independent KV caches')
                        kv.add(cache.data.ptr)
        # GDNBank checks state and history addresses across both slots.


class VerifyGraph:
    """Replay, then commit a nonempty prefix per slot; caller advances target.position.

    One slot takes 4 rows (or rows=3), integer position and count. Two slots
    take 3 rows each (or rows=1), slot-major embeddings and predictions, and
    separate (first, second) positions and counts. Keep both targets alive.
    Set Q38_VERIFY_TRIPLE=1 before capture for three-half packets on B3/B6.
    Seal4 supports 3 rows per slot, plus paired single-row decode. Seal4
    captures only the depth buckets needed for the last row in each slot.

    Never reset or otherwise mutate the target between these calls. A failed
    replay/commit poisons this graph: discard it and reset the target instead.
    """

    def __init__(self, target, second=None, *, rows=None, _arena=None):
        targets = (target,) if second is None else (target, second)
        self._arena = _arena
        slots = len(targets)
        if rows is None:
            rows = 4 if slots == 1 else 3
        self._rows = rows = operator.index(rows)
        if rows not in ((3, 4) if slots == 1 else (1, 3)):
            raise ValueError('Expected 3/4 rows for one slot or 1/3 rows per paired slot')
        self._batch = rows * slots
        for t in targets:
            _validate(t)
        if second is not None:
            _validate_pair(target, second)
        if os.environ.get('CUDA_LAUNCH_BLOCKING') == '1':
            raise RuntimeError('TP2 graphs require asynchronous CUDA launches')
        # Targets may themselves own this graph. Keep live arrays but no
        # strong back-reference to either owner.
        self._targets = tuple(ref(t) for t in targets)
        self._contexts = tuple(t.context for t in targets)
        self._states = tuple(tuple(layer.attention for group in t.groups for layer in group)
                             for t in targets)
        self._seal = tuple(any(isinstance(state, SealGQA) for state in states)
                           for states in self._states)
        if any(self._seal) and rows not in (1, 3):
            raise ValueError('Seal4 verification requires rows=3 (or paired rows=1)')
        self._failed = False
        self._pending = None
        # Freeze the wire format once for the allocation and both captures.
        self.triple = self._batch in (3, 6) and os.environ.get('Q38_VERIFY_TRIPLE') == '1'
        with target.devices[0]:
            self._inputs = _pinned(4 * slots + self._batch * HIDDEN, np.float32)
            self._inputs.fill(0)
            self._pos = self._inputs[:4 * slots].view(np.int32).reshape(slots, 4)
        # Owned outside rank captures: hidden() keeps its documented address
        # across bucket changes, including callers that bind it before step.
        self._io = []
        for device in target.devices:
            with device:
                self._io.append(cp.empty(self._inputs.shape, cp.float32))
        self._ranks = []
        depths = self._depths_for(tuple(t.position for t in targets))
        self._capture(targets, depths)

    def _depths_for(self, positions):
        return tuple(_seal_depth(p + self._rows - 1, context) if seal else None
                     for p, context, seal in zip(positions, self._contexts, self._seal, strict=True))

    def _capture(self, targets, depths):
        # Captures are replaced only between transactions, after draining
        # the last replay/commit. Fresh mail pairs with the fresh counters.
        while self._ranks:
            with self._ranks[-1].device:
                self._ranks.pop()
        self._pos.fill(-1)
        with targets[0].devices[0]:
            mail = _mailbox(self._batch, self.triple)
        for r, device in enumerate(targets[0].devices):
            with device:
                cp.cuda.get_current_stream().synchronize()
                self._ranks.append(_Rank(targets, r, mail, self._inputs, self._io[r],
                                         self._rows, self.triple, depths, self._arena))
        self._depths = depths

    def _per_slot(self, values):
        if len(self._targets) == 1:
            return (operator.index(values),)
        first, second = values
        return operator.index(first), operator.index(second)

    def _check(self, positions):
        for i, pos in enumerate(positions):
            target = self._targets[i]()
            if (target is None or target.image is not None or target.position != pos
                    or not 0 <= pos <= self._contexts[i] - self._rows
                    or any(a.pos != pos for a in self._states[i])):
                raise ValueError(f'Invalid or inconsistent TP2 text verification position in slot {i}')

    def hidden(self, rank):
        """Stable raw post-FFN residual view, valid from step until the next replay.

        The output norm is out of place. Consumers may bind this address
        before the first replay; do not consume it until step succeeds.
        """
        rank = operator.index(rank)
        if rank not in (0, 1):
            raise ValueError('Expected TP2 rank 0 or 1')
        if self._failed:
            raise RuntimeError('Discard failed TP2 verification graph')
        return self._ranks[rank].x

    def _drain(self):
        left, right = self._ranks
        try:
            with left.device:
                left.stream.synchronize()
        finally:
            with right.device:
                right.stream.synchronize()

    def step(self, x0, pos) -> list[int]:
        """Return flat slot-major greedy predictions without advancing any cursor."""
        if self._failed or self._pending is not None:
            raise RuntimeError('TP2 verification graph failed or awaiting commit')
        pos = self._per_slot(pos)
        self._check(pos)
        if (not isinstance(x0, cp.ndarray) or x0.device.id != 0 or x0.shape != (self._batch, HIDDEN)
                or x0.dtype != cp.float32 or not x0.flags.c_contiguous):
            raise ValueError(f'Expected {self._batch} contiguous FP32 embeddings on device 0')
        if any(self._seal):
            depths = self._depths_for(pos)
            if depths != self._depths:
                targets = tuple(t() for t in self._targets)
                if any(t is None for t in targets):
                    raise RuntimeError('Seal4 verification target was released')
                self._failed = True
                self._capture(targets, depths)
                self._failed = False
            if any(depth is not None and p + self._rows > depth
                   for p, depth in zip(pos, self._depths, strict=True)):
                raise ValueError('Seal4 verification exceeds captured replay depth')
        for step, p in zip(self._pos, pos):
            step.fill(p)
        left, right = self._ranks
        rt = cp.cuda.runtime
        self._failed = True
        try:
            # Both ranks wait for the same embedding and pending caller work
            # (e.g. a reset on either device) before either can start polling.
            with left.device:
                stream = cp.cuda.get_current_stream()
                rt.memcpyAsync(self._inputs.ctypes.data + self._pos.nbytes, x0.data.ptr,
                               x0.nbytes, rt.memcpyDeviceToHost, stream.ptr)
                left.ready.record(stream)
            with right.device:
                right.ready.record(cp.cuda.get_current_stream())
            for rank in self._ranks:
                with rank.device:
                    rank.stream.wait_event(left.ready)
                    rank.stream.wait_event(right.ready)
            # No blocking calls, allocations or JIT between the submissions.
            for rank in self._ranks:
                with rank.device:
                    rank.graph.launch(rank.stream)
        finally:
            self._drain()

        for r, rank in enumerate(self._ranks):
            epoch = rank.result[:, 2].max()
            if epoch:
                raise TimeoutError(f'TP2 verification exchange failed on rank {r} at epoch {epoch}')
        a, b = (rank.result.view(np.float32)[:, 0] for rank in self._ranks)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise FloatingPointError('Non-finite Qwen3.8 verification logits')
        tokens = [int((right if b[i] > a[i] else left).result[i, 1]) for i in range(self._batch)]
        self._pending = pos
        self._failed = False
        return tokens

    def commit(self, count):
        """Publish a prefix, not the rejected KV suffix. Caller advances target.position."""
        if self._failed or self._pending is None:
            raise RuntimeError('No successful TP2 verification awaiting commit')
        counts = self._per_slot(count)
        if any(not 1 <= n <= self._rows for n in counts):
            raise ValueError(f'Expected a verified prefix of 1..{self._rows} rows per slot')
        self._check(self._pending)
        self._failed = True
        try:
            for rank in self._ranks:
                with rank.device, rank.stream:
                    rank.bank.commit(counts[0] if len(counts) == 1 else counts)
        finally:
            self._drain()
        for states, pos, n in zip(self._states, self._pending, counts, strict=True):
            for state in states:
                state.pos = pos + n
        self._pending = None
        self._failed = False
