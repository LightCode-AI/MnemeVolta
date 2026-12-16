# SPDX-License-Identifier: Apache-2.0
"""One-token CUDA graph view of a live SealGQA; no FP16 history mirror."""

import operator
from pathlib import Path

import cupy as cp
import numpy as np

import q38_attn
from q38_seal import SealGQA, _WINDOW, _codec_source


@cp.memoize(for_each_device=True)
def _module(shards, batched_io=False, hot=False):
    cpp = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    codec = _codec_source()
    for name in ('pack_tiles', 'seal_blocks'):
        codec = codec.replace('extern "C" __global__ void ' + name,
                              '__device__ void ' + name)
    attn = (cpp / 'attn.cu').read_text(encoding='utf-8').replace(
        'extern "C" __global__ void gqa_', '__device__ __forceinline__ void gqa_')
    code = codec + '\n' + attn + '\n' + (cpp / 'dyn_seal.cu').read_text(encoding='utf-8')
    if batched_io:
        code += '\n' + (cpp / 'seal_verify_io.cu').read_text(encoding='utf-8')
    if hot:
        code += '\n' + (cpp / 'seal_verify_hot.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, backend='nvrtc', options=(
        '--std=c++17', f'-DQ38_SHARDS={shards}', f'-DQ38_SEAL_WINDOW={_WINDOW}'))


@cp.memoize(for_each_device=True)
def _kernels(shards):
    module = _module(shards)
    return tuple(module.get_function('dyn_seal_' + name) for name in (
        'prepare', 'pack', 'encode', 'gather', 'scan', 'finish'))


class DynamicSealGQA:
    """Capture fixed addresses; read (cache index, RoPE t/h/w) from device.

    As with DynamicGQA, the graph owner alone updates the base cursor. A
    sentinel or out-of-range index writes NaNs to output without touching KV.
    A rank can share one workspace across its serially executed Seal4 layers.
    """

    def __init__(self, base, pos, *, shared=None, depth=None):
        if not isinstance(base, SealGQA):
            raise TypeError('DynamicSealGQA requires SealGQA')
        device = cp.cuda.runtime.getDevice()
        if base._raw.device.id != device:
            raise ValueError('Seal4 cache must be on the current device')
        q38_attn._array(device, 'pos', pos, (4,), cp.int32)
        self._device, self.shards = device, base.shards
        depth = base.context if depth is None else operator.index(depth)
        if not 1 <= depth <= base.context:
            raise ValueError('Seal4 replay depth must be within the allocated cache')
        self._depth = np.int32(depth)
        self._size = min(depth, _WINDOW)
        self._step, self._pool, self._raw = pos, base._pool(), base._raw
        kv, heads = 4 // self.shards, 24 // self.shards
        # Each launch covers one bounded window, irrespective of cache size.
        # Position determines which prefixes exist and where the final scan starts.
        self._windows = tuple(np.int32(i) for i in range((depth - 1) // _WINDOW))
        self._windows += (np.int32(-1),)  # final suffix, at every valid position
        if shared is not None:
            if (not isinstance(shared, DynamicSealGQA) or shared._device != device
                    or shared.shards != self.shards or shared._size != self._size):
                raise ValueError('expected matching same-device Seal4 scratch')
            self._work = shared._work
        else:
            self._work = (cp.empty((1, heads * 256), cp.float32),
                          cp.empty((heads * 128, 256), cp.float32),
                          cp.empty((heads * 128, 2), cp.float32),
                          cp.empty((1, heads * 256), cp.float32),
                          cp.empty((2, 16, kv, 256), cp.float16),
                          cp.empty((2, self._size, kv, 256), cp.float16))
        tile, scratch = self._work[-2:]
        self._kt, self._vt = tile[0], tile[1]
        self._ks, self._vs = scratch[0], scratch[1]
        self._ops = _kernels(self.shards)

    def forward(self, qg, k, v, q_norm, k_norm, positions=None, *, out=None):
        if positions is not None:
            raise ValueError('publish RoPE coordinates in the bound device position')
        kv, heads = 4 // self.shards, 24 // self.shards
        m = q38_attn._check(self._device, (('qg', qg, heads * 512), ('k', k, kv * 256),
                                           ('v', v, kv * 256)),
                            (('q_norm', q_norm, (256,)), ('k_norm', k_norm, (256,))))
        if m != 1:
            raise ValueError('DynamicSealGQA only supports a single decode row')
        q, partial, stats, scratch, tile, _ = self._work
        if out is None:
            out = scratch
        else:
            q38_attn._array(self._device, 'out', out, scratch.shape)
        step = self._step, self._depth
        prepare, pack, encode, gather, scan, finish = self._ops
        prepare((heads + kv,), (128,), (qg, k, v, q_norm, k_norm, q, self._raw, *step))
        if self._depth > 384:
            pack((16, 2), (32 * kv,), (self._raw, tile, *step))
            encode((kv, 2, 8), (128,), (*self._pool, self._kt, self._vt, *step))
        for window in self._windows:
            gather((min(self._size, 512), 2), (32 * kv,),
                   (*self._pool, self._raw, self._ks, self._vs, *step, window))
            scan((heads * 128 // 4,), (128,),
                 (q, self._ks, self._vs, partial, stats, *step, window))
        finish((heads,), (128,), (partial, stats, qg, out, *step))
        return out
