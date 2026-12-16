# SPDX-License-Identifier: Apache-2.0
"""One-token TP2 replay. Keep the target's layers and their allocations stable.

Two distinct GPUs, one owning worker, no peer access. Only the embedding,
position and two tiny candidate records cross the host API on each replay.
Set COMPACT before constructing DecodeGraph to use FP16 partials, like
q38_exchange's half link. The running residual and both adds stay FP32.
"""

from copy import copy
import operator
import os
from pathlib import Path
from weakref import ref

import cupy as cp
import numpy as np

from q38_dyn import DynamicGQA
from q38_dyn_seal import DynamicSealGQA, SealGQA
from q38_model import HIDDEN, _norm, _project
from q38_seal import _WINDOW as _SEAL_WINDOW


COMPACT = False
_THREADS = 256
_TIMEOUT = 1_000_000_000  # GPU clock cycles, checked only while waiting


@cp.memoize(for_each_device=True)
def _kernels(compact=False):
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/graph.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_COMPACT={int(compact)}'))
    exchange = 'exchange_compact' if compact else 'exchange'
    return tuple(module.get_function('q38_' + name) for name in (exchange, 'best', 'finish'))


def _pinned(count, dtype):
    buf = cp.cuda.alloc_pinned_memory(count * np.dtype(dtype).itemsize)
    return np.frombuffer(buf, dtype=dtype, count=count)


def _mailbox(compact):
    mail = _pinned(4 * (HIDDEN // 2 if compact else HIDDEN), np.uint64)
    mail.fill(0)
    return mail


class _Exchange:
    """Two pages each way. Each device owns only its own epoch/fault counters."""

    def __init__(self, rank, mail, compact=False):
        # CuPy's pinned host allocations are mapped on these UVA devices.
        # Check the mapping (and use the actual device alias) on BOTH ranks.
        if rank not in (0, 1) or mail.dtype != np.uint64 or not mail.flags.c_contiguous:
            raise ValueError('Expected TP2 rank and contiguous uint64 mailbox')
        ptr = cp.cuda.runtime.pointerGetAttributes(mail.ctypes.data).devicePointer
        if not ptr or ptr % 8:
            raise RuntimeError('TP2 graphs require mapped, aligned pinned host memory')
        self._mail = mail
        self._address = np.uint64(ptr)
        self._rank = np.int32(rank)
        self._exchange = _kernels(compact)[0]
        packets = HIDDEN // 2 if compact else HIDDEN
        self._threads = min(_THREADS, packets)
        self.tiles, tail = divmod(packets, self._threads)
        if (tail or self._threads % 32 or HIDDEN % 2 or not 1 <= self.tiles <= _THREADS
                or mail.nbytes != 4 * packets * 8):
            raise ValueError('Invalid TP2 exchange size')
        self.state = cp.zeros((self.tiles, 2), cp.uint32)

    def residual(self, x, partial, timeout=_TIMEOUT):
        if (partial.shape != x.shape or x.shape != (1, HIDDEN)
                or partial.dtype != cp.float32 or x.dtype != cp.float32
                or not partial.flags.c_contiguous or not x.flags.c_contiguous
                or (partial.data.ptr | x.data.ptr) % 8):
            raise ValueError('Expected aligned contiguous FP32 TP residual')
        self._exchange((self.tiles,), (self._threads,), (self._address, self._rank, partial, x,
                                                        self.state, np.uint64(timeout)))


class _Rank:
    def __init__(self, target, rank, mail, inputs, compact, seal_depth=None):
        self.device = target.devices[rank]
        self.ready = cp.cuda.Event(disable_timing=True)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self._inputs = inputs
        self.result = _pinned(3, np.uint32)
        # A graph contains raw pointers, not Python references to temporaries.
        # Warm and capture on the SAME stream in a pool private to this graph;
        # never allocate from or trim that pool once the graph has been built.
        self._pool = cp.cuda.MemoryPool()
        with self.stream:
            self._link = _Exchange(rank, mail, compact)
            _, self._best, self._finish = _kernels(compact)
            self._io = cp.empty(HIDDEN + 4, cp.float32)
            self._pos = self._io[:4].view(cp.int32)
            self.x = self._io[4:].reshape(1, HIDDEN)
            self._result = cp.zeros(3, cp.uint32)
            self._partial = cp.empty((_THREADS, 2), cp.uint32)
            self._head = target.heads[rank]
            self._norm = target.norms[rank]
            self._offset = rank * len(self._head[0])
            self._active = min(len(self._head[0]), target.active_vocab - self._offset)
            if self._active <= 0:
                raise ValueError('Both vocabulary shards must contain active rows')
            self._layers = []
            shared = None
            for original in target.groups[rank]:
                layer = copy(original)
                if layer.full:
                    if isinstance(original.attention, SealGQA):
                        shared = DynamicSealGQA(original.attention, self._pos,
                                                shared=shared, depth=seal_depth)
                    else:
                        shared = DynamicGQA(original.attention, self._pos, shared=shared)
                    layer.attention = shared
                else:
                    # Keep live GDN state pointers for capture but not its Python
                    # counter: forward increments that even during capture.
                    layer.attention = copy(original.attention)
                self._layers.append(layer)
            self._capture()

    def _capture(self):
        # Warmup can run in the middle of a sequence. The position sentinel
        # disables dynamic attention cache reads/writes. One throwaway GDN
        # stands in for all recurrent layers. Neither rank waits for a peer here.
        warm = []
        dummy = None
        for layer in self._layers:
            view = copy(layer)
            if not layer.full:
                if dummy is None:
                    dummy = copy(layer.attention)
                    dummy.state = cp.zeros_like(dummy.state)
                    dummy.history = cp.zeros_like(dummy.history)
                view.attention = dummy
            warm.append(view)

        with cp.cuda.using_allocator(self._pool.malloc):
            self._body(warm, 0)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self._body(self._layers, _TIMEOUT)
            finally:
                self.graph = self.stream.end_capture()
        self.graph.upload(self.stream)
        self.stream.synchronize()

    def _body(self, layers, timeout):
        rt = cp.cuda.runtime
        rt.memcpyAsync(self._io.data.ptr, self._inputs.ctypes.data, self._io.nbytes,
                       rt.memcpyHostToDevice, self.stream.ptr)
        for layer in layers:
            self._link.residual(self.x, layer.attn(self.x, None), timeout)
            self._link.residual(self.x, layer.ffn(self.x), timeout)
        logits = _project(_norm(self.x, self._norm), self._head)
        self._best((_THREADS,), (_THREADS,), (logits, np.int32(self._active),
                                             np.int32(self._offset), self._partial))
        self._finish((1,), (_THREADS,), (self._partial, self._link.state,
                                         np.int32(self._link.tiles), self._result))
        rt.memcpyAsync(self.result.ctypes.data, self._result.data.ptr, self.result.nbytes,
                       rt.memcpyDeviceToHost, self.stream.ptr)


def _seal_depth(pos, context):
    """Exclusive replay depth: grow 8K, 16K, ... up to actual capacity."""
    windows = pos // _SEAL_WINDOW
    return min(context, _SEAL_WINDOW << windows.bit_length())


class DecodeGraph:
    """Capture even after prefill. Reset the target normally, not the mail.

    step updates the original layers' .pos fields; the caller advances the
    target's position only after a successful return. A failed replay must not
    fall back to eager execution: the recurrent state may already have changed.
    Seal4 keeps only one depth bucket's graphs alive; changing buckets on a
    synchronized step boundary replaces both graphs, not the live KV or GDN.
    """

    def __init__(self, target):
        if ([d.id for d in target.devices] != [0, 1] or len(target.groups) != 2
                or not target.groups[0] or len(target.groups[0]) != len(target.groups[1])):
            raise ValueError('Expected a TP2 target on two distinct devices')
        if os.environ.get('CUDA_LAUNCH_BLOCKING') == '1':
            raise RuntimeError('TP2 graphs require asynchronous CUDA launches')
        self._context = target.context
        self._states = tuple(layer.attention for group in target.groups for layer in group)
        self._seal = any(isinstance(state, SealGQA) for state in self._states)
        self._target = ref(target) if self._seal else None
        self._failed = False
        self.compact = bool(COMPACT)  # both ranks must capture the same wire format
        with target.devices[0]:
            self._inputs = _pinned(HIDDEN + 4, np.float32)
            self._inputs.fill(0)
            self._pos = self._inputs[:4].view(np.int32)
        self._ranks = []
        self._depth = None
        self._capture(target, _seal_depth(target.position, self._context) if self._seal else None)

    def _capture(self, target, depth):
        # Previous replays drain both streams before returning. Drop their
        # graph/pool owners first, and use a fresh mailbox for fresh epochs.
        while self._ranks:
            with self._ranks[-1].device:
                self._ranks.pop()
        self._pos.fill(-1)
        with target.devices[0]:
            mail = _mailbox(self.compact)
        for r, device in enumerate(target.devices):
            with device:
                cp.cuda.get_current_stream().synchronize()  # pending weight uploads, reset, etc.
                self._ranks.append(_Rank(target, r, mail, self._inputs, self.compact, depth))
        self._depth = depth

    def hidden(self, rank):
        """Live post-FFN residual before output normalization, until the next replay."""
        if self._failed:
            raise RuntimeError('Discard failed TP2 graph and reset the target')
        return self._ranks[rank].x

    def step(self, x0, pos, positions=None):
        if self._failed:
            raise RuntimeError('Discard failed TP2 graph and reset the target')
        pos = operator.index(pos)
        if not 0 <= pos < self._context or any(a.pos != pos for a in self._states):
            raise ValueError('Invalid or inconsistent TP2 cache position')
        if (not isinstance(x0, cp.ndarray) or x0.device.id != 0 or x0.shape != (1, HIDDEN)
                or x0.dtype != cp.float32 or not x0.flags.c_contiguous):
            raise ValueError('Expected one contiguous FP32 embedding on device 0')
        if positions is not None:
            if (not isinstance(positions, np.ndarray) or positions.shape != (1, 3)
                    or positions.dtype != np.int32):
                raise ValueError('Expected one host int32 RoPE triple')
        if self._seal:
            depth = _seal_depth(pos, self._context)
            if depth != self._depth:
                target = self._target()
                if target is None:
                    raise RuntimeError('Seal4 graph owner was released')
                self._failed = True
                self._capture(target, depth)
                self._failed = False
        self._pos.fill(pos)
        if positions is not None:
            self._pos[1:] = positions[0]

        left, right = self._ranks
        rt = cp.cuda.runtime
        # Fan out the embedding through fixed pinned storage, without a CPU
        # fence. Wait for pending caller-stream work on *both* devices, e.g.
        # the asynchronous fills in a reset immediately before this token.
        with left.device:
            stream = cp.cuda.get_current_stream()
            rt.memcpyAsync(self._inputs.ctypes.data + self._pos.nbytes, x0.data.ptr,
                           x0.nbytes, rt.memcpyDeviceToHost, stream.ptr)
            left.ready.record(stream)
            left.stream.wait_event(left.ready)
        with right.device:
            right.ready.record(cp.cuda.get_current_stream())
            right.stream.wait_event(right.ready)
            right.stream.wait_event(left.ready)

        self._failed = True
        try:
            # No allocations, JIT, default-stream work or blocking readback
            # between submissions. Drain both streams even on launch failure.
            for rank in self._ranks:
                with rank.device:
                    rank.graph.launch(rank.stream)
        finally:
            try:
                with left.device:
                    left.stream.synchronize()
            finally:
                with right.device:
                    right.stream.synchronize()

        for r, rank in enumerate(self._ranks):
            if rank.result[2]:
                raise TimeoutError(f'TP2 exchange failed on rank {r} at epoch {rank.result[2]}')
        scores = [rank.result.view(np.float32)[0] for rank in self._ranks]
        if not all(np.isfinite(score) for score in scores):
            raise FloatingPointError('Non-finite Qwen3.8 logits')
        self._failed = False
        for state in self._states:
            state.pos = pos + 1
        return int((right if scores[1] > scores[0] else left).result[1])
