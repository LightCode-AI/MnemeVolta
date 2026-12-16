# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager TP2 link: FP32 embedding broadcast, FP16 residual exchange.

Single worker, one ordered compute stream per rank. As in TPTarget, keep the
send input unchanged until its matching receive or residual. Neither a peer
mapping nor a device-side rendezvous is used. Not part of the decode graph.
"""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

from q38_model import HIDDEN


_ROWS = 128  # 1.25 MiB per full staging stripe on each rank
_THREADS = 256


@cp.memoize(for_each_device=True)
def _kernels():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/exchange.cu'
    module = cp.RawModule(code=source.read_text(encoding='utf-8'), backend='nvrtc',
                          options=('--std=c++17',))
    return module.get_function('pack_stripe'), module.get_function('add_residual')


class Link:
    """Rank-local persistent buffers. Submit both sends before either residual."""

    def __init__(self, chunk):
        self.chunk = operator.index(chunk)
        if not 1 <= self.chunk <= 2048:
            raise ValueError('Expected a chunk of 1..2048 rows')
        self._device = cp.cuda.Device(cp.cuda.runtime.getDevice())
        self._pack, self._add = _kernels()
        self._tx = cp.empty((self.chunk, HIDDEN), dtype=cp.float16)
        self._rx = cp.empty_like(self._tx)
        # Reuse the first half for residuals; a one-way embedding (possibly
        # including image features) must preserve *all* its FP32 bits.
        self._host = cp.cuda.alloc_pinned_memory(2 * self._tx.nbytes)
        attrs = cp.cuda.runtime.pointerGetAttributes(self._host.ptr)
        self._mapped = np.uint64(getattr(attrs, 'devicePointer', 0) or 0)
        self._incoming = cp.cuda.Stream(non_blocking=True)
        self._ready = [cp.cuda.Event(disable_timing=True) for _ in range(0, self.chunk, _ROWS)]
        self._consumed = cp.cuda.Event(disable_timing=True)  # peer's host storage is free
        self._used = cp.cuda.Event(disable_timing=True)      # our device RX is free
        self._pending = None
        self._published = None

    def _check(self, x):
        if (not isinstance(x, cp.ndarray) or x.dtype != cp.float32 or not x.flags.c_contiguous
                or x.ndim != 2 or not 1 <= len(x) <= self.chunk or x.shape[1] != HIDDEN
                or x.device.id != self._device.id or cp.cuda.runtime.getDevice() != self._device.id):
            raise ValueError('Expected contiguous FP32 TP residual on the current device')

    def send(self, x, peer):
        self._check(x)
        if (self._pending is not None or self._published is not None or peer._published is not None
                or peer is self or peer.chunk != self.chunk):
            raise ValueError('Expected a free mailbox and matching peer')
        if peer._pending is not None and peer._pending[0].shape != x.shape:
            raise ValueError('Mismatched TP residual shapes')
        # The first send may still be a lossless one-way broadcast. Defer it
        # until receive() or the other send() disambiguates the operation.
        self._pending = (x, cp.cuda.get_current_stream())
        if peer._pending is not None:
            with peer._device:
                peer._publish(self)
            self._publish(peer)

    def _publish(self, peer):
        x, stream = self._pending
        self._pending = None
        self._published = (x.data.ptr, x.shape, stream.ptr)
        # Waits snapshot the latest record at submission (unrecorded = done).
        # This is the *previous* round; never wait for a future peer action.
        stream.wait_event(peer._consumed)
        rt = cp.cuda.runtime
        for i, start in enumerate(range(0, len(x), _ROWS)):
            pairs = min(_ROWS, len(x) - start) * HIDDEN // 2
            first = start * HIDDEN // 2
            self._pack(((pairs + _THREADS - 1) // _THREADS,), (_THREADS,),
                       (x, self._tx, self._mapped, np.int32(first), np.int32(pairs)), stream=stream)
            if not self._mapped:  # Pinned, but no device mapping: post D2H instead.
                rt.memcpyAsync(self._host.ptr + 4 * first, self._tx.data.ptr + 4 * first,
                               4 * pairs, rt.memcpyDeviceToHost, stream.ptr)
            self._ready[i].record(stream)

    def receive(self, peer, out):
        """Exact one-way copy, including embeddings that are not FP16-valued."""
        self._check(out)
        if peer._pending is None or peer._pending[0].shape != out.shape:
            raise ValueError('Expected matching TP broadcast')
        src, sender = peer._pending
        peer._pending = None
        rt = cp.cuda.runtime
        with peer._device:
            sender.wait_event(self._consumed)
            rt.memcpyAsync(peer._host.ptr, src.data.ptr, out.nbytes, rt.memcpyDeviceToHost, sender.ptr)
            peer._ready[0].record(sender)
        stream = cp.cuda.get_current_stream()
        stream.wait_event(peer._ready[0])
        rt.memcpyAsync(out.data.ptr, peer._host.ptr, out.nbytes, rt.memcpyHostToDevice, stream.ptr)
        self._consumed.record(stream)

    def residual(self, peer, x, local, rank):
        self._check(x)
        self._check(local)
        stream = cp.cuda.get_current_stream()
        if (rank not in (0, 1) or local.shape != x.shape
                or self._published != (local.data.ptr, x.shape, stream.ptr)):
            raise ValueError('Expected two sends followed by matching residuals')
        # H2D of stripe i may overlap both outgoing stripe i+1 writes. No
        # current-round compute-stream wait is submitted until every ready
        # event on *both* GPUs has been recorded, including a short last row.
        rx, rt = self._incoming, cp.cuda.runtime
        rx.wait_event(self._used)
        for i, start in enumerate(range(0, len(x), _ROWS)):
            offset = 2 * start * HIDDEN
            size = 2 * min(_ROWS, len(x) - start) * HIDDEN
            rx.wait_event(peer._ready[i])
            rt.memcpyAsync(self._rx.data.ptr + offset, peer._host.ptr + offset,
                           size, rt.memcpyHostToDevice, rx.ptr)
        self._consumed.record(rx)
        stream.wait_event(self._consumed)
        a, b = (self._tx, self._rx) if rank == 0 else (self._rx, self._tx)
        pairs = x.size // 2
        self._add(((pairs + _THREADS - 1) // _THREADS,), (_THREADS,), (x, a, b, np.int32(pairs)))
        self._used.record(stream)
        self._published = None
