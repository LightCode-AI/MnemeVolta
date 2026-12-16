# SPDX-License-Identifier: Apache-2.0
"""One-token, CUDA-graph-safe view of an existing FP16 q38_attn.GQA."""

from pathlib import Path

import cupy as cp
import numpy as np

import q38_attn

SHARE_KV = False


@cp.memoize(for_each_device=True)
def _kernels(shards):
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    # Reuse the eager kernel bodies, including their block/warp indexing and
    # FP32 reduction order. The new entry points only supply device-side args.
    attn = (cpp / 'attn.cu').read_text(encoding='utf-8')
    code = attn.replace('extern "C" __global__ void gqa_', '__device__ __forceinline__ void gqa_')
    code += '\n' + (cpp / 'dyn.cu').read_text(encoding='utf-8')
    module = cp.RawModule(code=code, backend='nvrtc',
                          options=('--std=c++17', f'-DQ38_SHARDS={shards}'))
    return tuple(module.get_function('dyn_' + name) for name in ('prepare', 'scan', 'finish'))


class DynamicGQA:
    """Bind a layer's live KV arrays and a caller-owned device int32[4].

    Before each replay publish (KV write index, time, height, width) on the
    ordered stream. For ordinary text all four entries are the same. The
    caller checks the index, maintains base.pos and resets the original GQA;
    this view never advances a Python counter, even during warmup/capture.
    An out-of-range device index leaves KV untouched and returns NaNs.

    Construct before capture. Keep this object, the input buffers and the
    original cache allocations alive for the graph's lifetime. Layers executed
    serially on one GPU can pass shared=first_view to reuse all scratch space.
    Consume the returned output before the next use of the same workspace.
    """

    def __init__(self, base, pos, *, shared=None):
        if not isinstance(base, q38_attn.GQA):
            raise TypeError('DynamicGQA requires a q38_attn.GQA with FP16 KV')
        self._device = cp.cuda.runtime.getDevice()
        q38_attn._array(self._device, 'pos', pos, (4,), cp.int32)
        self.shards = q38_attn._shards(base.shards)
        self._kc, self._vc = base.k_cache, base.v_cache
        kv = q38_attn._cache_heads(self._device, self._kc, self._vc)
        if kv != 4 // self.shards or len(self._kc) != base.context:
            raise ValueError('GQA cache does not match its context or sharding')
        self._step = pos
        self._capacity = np.int32(len(self._kc))
        heads = kv * 6
        if shared is not None:
            if (not isinstance(shared, DynamicGQA) or shared._device != self._device
                    or shared.shards != self.shards):
                raise ValueError('shared must be a DynamicGQA on the same device with matching shards')
            self._work = shared._work
        else:
            # Only the first heads * active_splits rows of partial/stats are
            # visible. Their logical row stride changes on every replay.
            self._work = (cp.empty((1, heads * 256), cp.float32),
                          cp.empty((heads * 128, 256), cp.float32),
                          cp.empty((heads * 128, 2), cp.float32),
                          cp.empty((1, heads * 256), cp.float32))
        self._ops = _kernels(self.shards)
        self._grid = ((heads * 128 // 4,), (128,))
        if SHARE_KV:
            from q38_scan_fast import kernel
            self._ops = self._ops[0], kernel(self.shards), self._ops[2]
            self._grid = ((128 * kv,), (192,))

    def forward(self, qg, k, v, q_norm, k_norm, positions=None):
        """Use as _Layer.attention with _Layer.attn(x, positions=None)."""
        if positions is not None:
            raise ValueError('publish RoPE coordinates in the bound device position instead')
        kv = 4 // self.shards
        heads = kv * 6
        m = q38_attn._check(self._device, (('qg', qg, heads * 512), ('k', k, kv * 256),
                                           ('v', v, kv * 256)),
                            (('q_norm', q_norm, (256,)), ('k_norm', k_norm, (256,))))
        if m != 1:
            raise ValueError('DynamicGQA only supports a single decode row')
        q, partial, stats, out = self._work
        prepare, scan, finish = self._ops
        prepare((heads + kv,), (128,), (qg, k, v, q_norm, k_norm, q, self._kc, self._vc,
                                        self._step, self._capacity))
        scan(*self._grid, (q, self._kc, self._vc, partial, stats, self._step, self._capacity))
        finish((heads,), (128,), (partial, stats, qg, out, self._step, self._capacity))
        return out
