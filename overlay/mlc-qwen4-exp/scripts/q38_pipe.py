# SPDX-License-Identifier: Apache-2.0
"""Pipeline eager TP2 reductions behind work on subsequent causal tiles."""

import cupy as cp
import numpy as np

from q38_exchange import _kernels
from q38_model import HIDDEN


class Buffers:
    """Created and used on one device. One disjoint mailbox per tile."""

    def __init__(self, capacity, tile, *, queues=None):
        self.pack, self.add = _kernels()
        self.tx = cp.empty((capacity, HIDDEN), cp.float16)
        self.rx = cp.empty_like(self.tx)
        self.host = cp.cuda.alloc_pinned_memory(self.tx.nbytes)
        if queues is None:
            self.write = cp.cuda.Stream(non_blocking=True)
            self.read = cp.cuda.Stream(non_blocking=True)
        else:
            # Order the two slots' DMA on one queue per direction, retaining
            # independent buffers, pinned pages and completion events.
            if queues.tx.device.id != self.tx.device.id:
                raise ValueError('DMA queues must belong to this GPU')
            self.write, self.read = queues.write, queues.read
        count = (capacity + tile - 1) // tile
        self.packed, self.ready, self.received = ([cp.cuda.Event(disable_timing=True)
                                                  for _ in range(count)] for _ in range(3))

    def send(self, peer, partial, start, i):
        # _project's output is a compute-stream temporary. Cast into a stable
        # buffer there before handing ownership to a non-blocking DMA stream.
        a = self.tx[start:start + len(partial)]
        pairs = partial.size // 2
        self.pack(((pairs + 255) // 256,), (256,), (partial, a, np.uint64(0), np.int32(0), np.int32(pairs)))
        self.packed[i].record(cp.cuda.get_current_stream())
        self.write.wait_event(self.packed[i])
        self.write.wait_event(peer.received[i])  # previous transfer consumed by the other GPU
        rt = cp.cuda.runtime
        rt.memcpyAsync(self.host.ptr + start * HIDDEN * 2, a.data.ptr, a.nbytes,
                       rt.memcpyDeviceToHost, self.write.ptr)
        self.ready[i].record(self.write)

    def receive(self, peer, start, m, i):
        b = self.rx[start:start+m]
        self.read.wait_event(peer.ready[i])
        self.read.wait_event(self.packed[i])  # previous reduction on this tile has consumed RX
        rt = cp.cuda.runtime
        rt.memcpyAsync(b.data.ptr, peer.host.ptr + start * HIDDEN * 2, b.nbytes,
                       rt.memcpyHostToDevice, self.read.ptr)
        self.received[i].record(self.read)

    def finish(self, x, start, i, rank):
        stream = cp.cuda.get_current_stream()
        stream.wait_event(self.received[i])
        stream.wait_event(self.ready[i])  # TX can only be recycled after D2H
        a, b = (self.tx, self.rx) if rank == 0 else (self.rx, self.tx)
        pairs = x.size // 2
        self.add(((pairs + 255) // 256,), (256,), (x, a[start:], b[start:], np.int32(pairs)))


def prefill(target, xs, positions):
    """All recurrent/KV appends stay ordered on the original compute stream."""
    m, tile = len(xs[0]), target.tile
    groups = [slice(start, min(start + tile, m)) for start in range(0, m, tile)]
    buffers = target.buffers
    reuse = getattr(target, 'prefill_reuse', False) and m >= 2 * tile
    if reuse:
        from q38_pp import TileProjections
    # Work on tile 1 can start before tile 0 has completed the exchange. Wait
    # for a tile's previous reduction immediately before its next consumer.
    first = True
    for layers in zip(*target.groups, strict=True):
        for attention in (True, False):
            # Only the current sublayer survives across tiles, never the full
            # decoder. On TP2 the largest sublayer is three 85 MiB FFN weights.
            extra = [(), ()]
            for i, s in enumerate(groups):
                for r, device in enumerate(target.devices):
                    with device:
                        if reuse and i == 0:
                            extra[r] = (TileProjections(),)
                        x = xs[r][s]
                        if not first:
                            buffers[r].finish(x, s.start, i, r)
                        if attention:
                            pos = None if positions[r] is None else positions[r][s]
                            part = layers[r].attn(x, pos, *extra[r])
                        else:
                            part = layers[r].ffn(x, *extra[r])
                        buffers[r].send(buffers[1-r], part, s.start, i)
                for r, device in enumerate(target.devices):
                    with device:
                        buffers[r].receive(buffers[1-r], s.start, s.stop - s.start, i)
            first = False
    for r, device in enumerate(target.devices):
        with device:
            for i, s in enumerate(groups):
                buffers[r].finish(xs[r][s], s.start, i, r)
