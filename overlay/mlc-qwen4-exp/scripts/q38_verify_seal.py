# SPDX-License-Identifier: Apache-2.0
"""Speculative text attention on a live Seal4 cache, with singleton decode math.

For a replay at p, raw storage needed by the committed prefix has positions
below p: the permanent sink [0, 128) and [boundary(p-1), p) when nonempty.
For any ring write t in [p, p+rows), the possible earlier alias t-384 is
strictly before this interval: boundary(p-1) >= p-256 and rows <= 3.
Even the 16-row tile packed at a crossing r remains intact (it starts at
r-256). Each scan stops at its own position even when all rows are prepared
first. No scan reads a future query's KV.

The encode at a crossing r >= 384 only writes the absolute block
[r-256, r-240), entirely behind p for the supported widths. A rejected
crossing can leave that code written: earlier queries still read its raw
rows and the next replay of the crossing re-encodes the same committed KV.
Thus commit needs only to advance the live cursor; no KV copy or rollback.
"""

import operator
import os

import cupy as cp
import numpy as np

import q38_attn
from q38_dyn_seal import DynamicSealGQA
from q38_seal import SealGQA


@cp.memoize(for_each_device=True)
def _positions_kernel():
    return cp.RawKernel(r'''
    extern "C" __global__ void seal_verify_positions(
            const int* step, int* positions, int rows, int depth) {
        const int p = step[0];
        // Reject the entire band before adding, including INT_MAX/INT_MIN.
        const int i = threadIdx.x;
        positions[i] = p >= 0 && p <= depth - rows ? p + i / 4 : -1;
    }
    ''', 'seal_verify_positions')


class SealVerifyPositions:
    """A per-slot device text band, expanded once per ordered graph replay."""

    def __init__(self, step, rows, depth):
        self.rows = operator.index(rows)
        self.depth = operator.index(depth)
        if self.rows not in (1, 3) or not 1 <= self.depth <= 262144:
            raise ValueError('Expected 1 or 3 Seal4 rows and a legal capture depth')
        self.device = cp.cuda.runtime.getDevice()
        q38_attn._array(self.device, 'step', step, (4,), cp.int32)
        self._step = step
        self._positions = cp.empty((self.rows, 4), cp.int32)
        self._args = step, self._positions, np.int32(self.rows), np.int32(self.depth)
        self._expand = _positions_kernel()

    def prepare(self):
        self._expand((1,), (4 * self.rows,), self._args)


class VerifySealGQA:
    """Verify one or three rows without advancing the base cursor.

    The batched path is local to one cache. Across speculative rows it can
    share gathered K/V, never the independent scan state or causal bounds.
    """

    def __init__(self, base, positions, *, shared=None):
        if not isinstance(base, SealGQA) or not isinstance(positions, SealVerifyPositions):
            raise TypeError('Expected SealGQA and SealVerifyPositions')
        self._device, self._rows = positions.device, positions.rows
        self.shards = base.shards
        if shared is not None and not isinstance(shared, VerifySealGQA):
            raise TypeError('Expected VerifySealGQA scratch owner')
        self._positions = positions
        self._views = []
        scratch = None if shared is None else shared._views[0]
        for i in range(self._rows):
            scratch = DynamicSealGQA(base, positions._positions[i], shared=scratch,
                                     depth=positions.depth)
            self._views.append(scratch)
        self._batch = self._rows == 3 and os.environ.get('Q38_VERIFY_SEAL_BATCH') == '1'
        self._batch_io = self._batch and os.environ.get('Q38_VERIFY_SEAL_IO') == '1'
        self._hot = ()
        if self._batch:
            from q38_dyn_seal import _module
            count = int(os.environ.get('Q38_VERIFY_SEAL_HOT', '0'))
            if count:
                self._hot = base._hot_prefix(count)
                if not self._hot[2]:
                    self._hot = ()  # Context entirely inside the raw sink.
            if self._hot:
                self._gather_three = _module(self.shards, hot=True).get_function('dyn_seal_gather_three_hot')
            else:
                self._gather_three = _module(self.shards).get_function('dyn_seal_gather_three')
            if self._batch_io:
                mod = _module(self.shards, batched_io=True)
                self._io_ops = tuple(mod.get_function('dyn_seal_' + name + '_three') for name in
                                     ('prepare', 'pack', 'encode', 'finish'))
                if shared is not None and shared._batch_io:
                    self._storage = shared._storage
                else:
                    self._storage = tuple(cp.empty((3,) + a.shape, a.dtype) for a in scratch._work[:3])
                self._private = list(zip(*self._storage, strict=True))
            elif shared is not None and shared._batch:
                self._private = shared._private
            else:
                # One decoded window for the entire rank, but independent query
                # vectors and online reductions for each of the three rows.
                first = scratch._work[:3]
                self._private = [first] + [tuple(cp.empty_like(a) for a in first) for _ in range(2)]

    def _three(self, qg, k, v, q_norm, k_norm, out):
        base = self._views[0]
        heads, kv = 24 // self.shards, 4 // self.shards
        prepare, pack, encode, _, scan, finish = base._ops
        scan_blocks = heads * 128 // 4
        if self._batch_io:
            prep3, pack3, encode3, finish3 = self._io_ops
            q3, part3, stats3 = self._storage
            args = self._positions._positions, base._depth
            prep3((heads + kv, 3), (128,), (qg, k, v, q_norm, k_norm, q3, base._raw, *args))
            if base._depth > 384:
                pack3((16, 2), (32 * kv,), (base._raw, base._work[4], *args))
                encode3((kv, 2, 8), (128,), (*base._pool, base._kt, base._vt, *args))
        else:
            for i, view in enumerate(self._views):
                s = slice(i, i+1)
                args = view._step, view._depth
                prepare((heads + kv,), (128,), (qg[s], k[s], v[s], q_norm, k_norm,
                                                 self._private[i][0], base._raw, *args))
                if base._depth > 384:
                    pack((16, 2), (32 * kv,), (base._raw, base._work[4], *args))
                    encode((kv, 2, 8), (128,), (*base._pool, base._kt, base._vt, *args))
        for window in base._windows:
            for i, view in enumerate(self._views):
                if i == 0 or window < 0:
                    self._gather_three((min(base._size, 512), 2), (32 * kv,),
                        (*base._pool, base._raw, base._ks, base._vs, self._positions._positions,
                         base._depth, window, np.int32(i), *self._hot))
                query, partial, stats = self._private[i]
                scan((scan_blocks,), (128,), (query, base._ks, base._vs, partial, stats,
                                               view._step, view._depth, window))
        if self._batch_io:
            finish3((heads, 3), (128,), (part3, stats3, qg, out, *args))
        else:
            for i, view in enumerate(self._views):
                s = slice(i, i+1)
                _, partial, stats = self._private[i]
                finish((heads,), (128,), (partial, stats, qg[s], out[s], view._step, view._depth))
        return out

    def forward(self, qg, k, v, q_norm, k_norm, positions=None, *, out=None):
        if positions is not None:
            raise ValueError('publish the text position in the bound device array')
        kv, heads = 4 // self.shards, 24 // self.shards
        m = q38_attn._check(self._device, (('qg', qg, heads * 512), ('k', k, kv * 256),
                                           ('v', v, kv * 256)),
                            (('q_norm', q_norm, (256,)), ('k_norm', k_norm, (256,))))
        if m != self._rows:
            raise ValueError(f'VerifySealGQA expects {self._rows} text rows')
        shape = (m, heads * 256)
        if out is None:
            out = cp.empty(shape, cp.float32)
        else:
            q38_attn._array(self._device, 'out', out, shape)
        if self._batch:
            return self._three(qg, k, v, q_norm, k_norm, out)
        for i, view in enumerate(self._views):
            s = slice(i, i + 1)
            view.forward(qg[s], k[s], v[s], q_norm, k_norm, out=out[s])
        return out
