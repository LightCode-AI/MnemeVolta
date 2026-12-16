# SPDX-License-Identifier: Apache-2.0
"""Speculative text blocks on one rank of a q38 TP graph.

Construct before capture. Use one ordered stream and keep the bank, views and
the original cache allocations alive. Warm with pos.fill(-1); do not commit
warmup. The graph owner checks capacity and advances all Python cursors only
after the selected GDN copies have succeeded on both ranks.
"""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

import q38_attn


@cp.memoize(for_each_device=True)
def _kernels(shards):
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    # Same device bodies as DynamicGQA, including its active_splits rule.
    code = (cpp / 'attn.cu').read_text(encoding='utf-8').replace(
        'extern "C" __global__ void gqa_', '__device__ __forceinline__ void gqa_')
    for name in ('dyn.cu', 'verify_kv.cu'):
        code += '\n' + (cpp / name).read_text(encoding='utf-8')
    module = cp.RawModule(code=code, backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}'))
    return {name: module.get_function(name) for name in (
        'verify_gqa_prepare', 'verify_gqa_scan', 'verify_gqa_finish',
        'verify_gdn_prepare', 'verify_gdn_scan', 'gdn_finish', 'verify_gdn_commit')}


class VerifyGQA:
    """Append rows at pos[0], with text RoPE starting at pos[1:4].

    Bind an int32[4] as for DynamicGQA; the three text axes must agree.
    A bad or incomplete window returns NaNs without reading or writing KV.
    Unaccepted KV is invisible to the next causal append and is overwritten
    in place. Consume the output before reusing the shared workspace.
    """

    def __init__(self, base, pos, *, shared=None, rows=4):
        if not isinstance(base, q38_attn.GQA):
            raise TypeError('VerifyGQA requires a q38_attn.GQA with FP16 KV')
        self._rows = rows = operator.index(rows)
        if rows not in (1, 3, 4):
            raise ValueError('VerifyGQA expects 1, 3 or 4 rows per sequence')
        self._device = cp.cuda.runtime.getDevice()
        q38_attn._array(self._device, 'pos', pos, (4,), cp.int32)
        self.shards = q38_attn._shards(base.shards)
        self._kc, self._vc = base.k_cache, base.v_cache
        kv = q38_attn._cache_heads(self._device, self._kc, self._vc)
        if kv != 4 // self.shards or len(self._kc) != base.context:
            raise ValueError('GQA cache does not match its context or sharding')
        self._step = pos
        self._capacity = np.int32(len(self._kc))
        if shared is not None:
            if (not isinstance(shared, VerifyGQA) or shared._device != self._device
                    or shared.shards != self.shards or shared._rows != rows):
                raise ValueError('expected a VerifyGQA with matching device, shards and rows')
            self._work = shared._work
        else:
            heads = kv * 6
            self._work = (cp.empty((rows, heads * 256), cp.float32),
                          cp.empty((rows, heads * 128, 256), cp.float32),
                          cp.empty((rows, heads * 128, 2), cp.float32),
                          cp.empty((rows, heads * 256), cp.float32))
        self._ops = _kernels(self.shards)
        from q38_scan_fast import verify_kernel
        self._scan, self._block = verify_kernel(self.shards, rows)

    def forward(self, qg, k, v, q_norm, k_norm, positions=None, *, out=None):
        if positions is not None:
            raise ValueError('publish the text position in the bound device array')
        kv = 4 // self.shards
        heads = kv * 6
        m = q38_attn._check(self._device, (('qg', qg, heads * 512), ('k', k, kv * 256),
                                           ('v', v, kv * 256)),
                            (('q_norm', q_norm, (256,)), ('k_norm', k_norm, (256,))))
        if m != self._rows:
            raise ValueError(f'VerifyGQA expects {self._rows} text rows')
        q, partial, stats, scratch = self._work
        if out is None:
            out = scratch
        else:
            q38_attn._array(self._device, 'out', out, scratch.shape)
        self._ops['verify_gqa_prepare']((heads + kv, m), (128,),
            (qg, k, v, q_norm, k_norm, q, self._kc, self._vc, self._step, self._capacity))
        self._scan((kv * 128, m), self._block,
            (q, self._kc, self._vc, partial, stats, self._step, self._capacity))
        self._ops['verify_gqa_finish']((heads, m), (128,),
            (partial, stats, qg, out, self._step, self._capacity))
        return out


class _VerifyGDN:
    def __init__(self, bases, snapshots, work, ops):
        self._device = bases[0]._device
        self._slots = len(bases)
        self._rows = len(snapshots) // self._slots
        # Single-slot launches never select the second pointer.
        self._states = bases[0].state, bases[-1].state
        self._histories = bases[0].history, bases[-1].history
        self._snapshots, self._work, self._ops = snapshots, work, ops

    def forward(self, qkv, z, alpha, beta, conv, a, dt, norm):
        c, heads = self._histories[0].shape[1], self._states[0].shape[0]
        m = q38_attn._check(self._device, (('qkv', qkv, c), ('z', z, heads * 128),
                                           ('alpha', alpha, heads), ('beta', beta, heads)),
                            (('conv', conv, (c, 4)), ('a', a, (heads,)),
                             ('dt', dt, (heads,)), ('norm', norm, (128,))))
        if m != self._rows * self._slots:
            raise ValueError(f'GDN verification expects {self._rows * self._slots} rows')
        x, rates, out = self._work
        blocks = c // 128 + (self._rows * heads + 127) // 128
        self._ops['verify_gdn_prepare']((blocks, self._slots), (128,),
            (qkv, conv, *self._histories, alpha, beta, a, dt, x, rates,
             np.int32(self._rows), self._snapshots))
        self._ops['verify_gdn_scan']((heads * 16, self._slots), (128,),
            (x, rates, *self._states, out, np.int32(self._rows), self._snapshots))
        self._ops['gdn_finish']((m * heads,), (128,), (out, z, norm))
        return out


class GDNBank:
    """Private [layer, slot*step, state | history] snapshots and one D2D scatter.

    Forward is read-only on *live* GDN, even in warmup. All views share the
    same temporary output, so execute layers serially. Commit only after a
    successful replay of all the views, before launching any other forward.
    Discarding a replay requires no GDN copy. No live pointer is rebound.
    If second is given, corresponding layers share one launch over two
    independent banks. Use view(first_layer) for the combined projection.
    """

    def __init__(self, layers, second=None, *, rows=4, arena=None):
        self._device = cp.cuda.runtime.getDevice()
        self._views = {}
        self._rows = rows = operator.index(rows)
        self._slots = 1 if second is None else 2
        if rows not in (1, 3, 4):
            raise ValueError('GDNBank expects 1, 3 or 4 rows per sequence')
        groups = (layers,) if second is None else (layers, second)
        pairs = tuple(zip(*groups, strict=True))
        layers = tuple(layer for pair in pairs for layer in pair)
        if not layers:
            return
        if not all(isinstance(layer, q38_attn.GDN) for layer in layers):
            raise TypeError('GDNBank expects q38_attn.GDN layers')
        shards = q38_attn._shards(layers[0].shards)
        c, heads = 10240 // shards, 48 // shards
        addresses = []
        for layer in layers:
            if layer._device != self._device or layer.shards != shards:
                raise ValueError('GDN layers must match device and sharding')
            q38_attn._array(self._device, 'state', layer.state, (heads, 128, 128))
            q38_attn._array(self._device, 'history', layer.history, (3, c))
            addresses.extend((layer.state.data.ptr, layer.history.data.ptr))
        if len(set(addresses)) != len(addresses) or any(p % 16 for p in addresses):
            raise ValueError('GDN commit requires distinct, 16-byte aligned cache arrays')
        self._dest = cp.asarray(np.asarray(addresses, dtype=np.uint64), blocking=True)
        m = rows * self._slots
        shape = (len(pairs), m, heads * 128 * 128 + 3 * c)
        if arena is None:
            self._snapshots = cp.empty(shape, cp.float32)
        else:
            # Private to one serial PairedTP worker. B3 and B6 never have a
            # live transaction at the same time. Use a flat prefix, not a
            # strided slice of B6: commit reads consecutive layer snapshots.
            if rows != 3:
                raise ValueError('Shared snapshot arena requires a three-row verifier')
            if self._device not in arena:
                arena[self._device] = cp.empty((shape[0], 6, shape[2]), cp.float32)
            slab = arena[self._device]
            q38_attn._array(self._device, 'snapshot arena', slab, (shape[0], 6, shape[2]))
            self._snapshots = slab.reshape(-1)[:shape[0] * m * shape[2]].reshape(shape)
        work = (cp.empty((m, c), cp.float32), cp.empty((m, heads, 2), cp.float32),
                cp.empty((m, heads * 128), cp.float32))
        ops = _kernels(shards)
        self._commit = ops['verify_gdn_commit']
        for i, pair in enumerate(pairs):
            self._views[pair[0]] = _VerifyGDN(pair, self._snapshots[i], work, ops)

    def view(self, base):
        """Use as the replacement for a registered layer's attention."""
        return self._views[base]

    def commit(self, n):
        """Asynchronously publish one prefix per slot, for all layers at once."""
        counts = (operator.index(n),) if self._slots == 1 else tuple(map(operator.index, n))
        if (len(counts) != self._slots or any(not 1 <= k <= self._rows for k in counts)
                or cp.cuda.runtime.getDevice() != self._device):
            raise ValueError(f'commit 1..{self._rows} rows per slot on the GDN bank device')
        if self._views:
            grid = (self._snapshots.shape[2] // (256 * 4), len(self._views), self._slots)
            self._commit(grid, (256,), (self._snapshots, self._dest, np.int32(self._rows),
                                        np.int32(counts[0] - 1), np.int32(counts[-1] - 1)))
