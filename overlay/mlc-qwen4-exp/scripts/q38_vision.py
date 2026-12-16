# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B's pinned F16 ViT and merger, for a single 512x512 RGB raster.

GGUF matrices stay mmap-backed on the host. Stage one projection at a time,
using FP32 for the CUDA matmuls, activations, attention and residuals.
"""

import hashlib
from pathlib import Path

import numpy as np


WEIGHTS_BYTES = 927_607_488
WEIGHTS_SHA256 = 'cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e'
RGB_BYTES = 512 * 512 * 3
N, H, F, OUT = 1024, 1152, 4304, 5120
LAYERS, HEADS, HD = 27, 16, 72


def _tensors(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != WEIGHTS_BYTES:
        raise ValueError('Missing or incomplete Qwen3.8-27B mmproj-F16.gguf')
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('SHA-256 mismatch: Qwen3.8-27B mmproj-F16.gguf')

    from gguf import GGUFReader
    reader = GGUFReader(path, mode='r')
    fields = {
        'general.name': 'Qwen3.8-27B', 'general.type': 'mmproj',
        'clip.projector_type': 'qwen3vl_merger', 'clip.vision.block_count': LAYERS,
        'clip.vision.attention.head_count': HEADS, 'clip.vision.projection_dim': OUT,
        'clip.vision.patch_size': 16, 'clip.vision.spatial_merge_size': 2,
        'clip.vision.is_deepstack_layers': [False] * LAYERS,
        'clip.vision.image_mean': [0.5] * 3, 'clip.vision.image_std': [0.5] * 3,
    }
    for key, expected in fields.items():
        field = reader.get_field(key)
        if field is None or field.contents() != expected:
            raise ValueError(f'Unexpected mmproj field: {key}')

    shapes = {'v.patch_embd.weight': (H, 3, 16, 16), 'v.patch_embd.weight.1': (H, 3, 16, 16),
              'v.patch_embd.bias': (H,), 'v.position_embd.weight': (2304, H)}
    modules = {'v.post_ln': (H,), 'mm.0': (4 * H, 4 * H), 'mm.2': (OUT, 4 * H)}
    for i in range(LAYERS):
        for name, dims in [('ln1', (H,)), ('ln2', (H,)), ('attn_qkv', (3 * H, H)),
                           ('attn_out', (H, H)), ('ffn_up', (F, H)), ('ffn_down', (H, F))]:
            modules[f'v.blk.{i}.{name}'] = dims
    for name, dims in modules.items():
        shapes[name + '.weight'] = dims
        shapes[name + '.bias'] = dims[:1]
    tensors = {t.name: t.data for t in reader.tensors}
    if tensors.keys() != shapes.keys() or len(reader.tensors) != len(shapes):
        raise ValueError('Expected all 334 Qwen3.8-27B vision tensors')
    for name, shape in shapes.items():
        dtype = np.float32 if len(shape) == 1 or name == 'v.position_embd.weight' else np.float16
        if tensors[name].shape != shape or tensors[name].dtype != dtype:
            raise ValueError(f'Unexpected mmproj tensor: {name}')
    return tensors


def _patches(rgb):
    if not isinstance(rgb, bytes) or len(rgb) != RGB_BYTES:
        raise ValueError('Expected exactly 512x512 raw RGB bytes')
    # [cell_y,cell_x,dy,dx,channel,py,px]: four adjacent rows per merger cell.
    x = np.frombuffer(rgb, np.uint8).reshape(16, 2, 16, 16, 2, 16, 3)
    return x.transpose(0, 3, 1, 4, 6, 2, 5).reshape(N, 768).astype(np.float32) / 127.5 - 1


def _positions(table):
    y, x = np.mgrid[:32, :32].reshape(2, 16, 2, 16, 2).transpose(0, 1, 3, 2, 4).reshape(2, N)
    # Align the corners of the learned 48x48 grid with those of the 32x32 input.
    r, c = y * (47 / 31), x * (47 / 31)
    i, j = r.astype(int), c.astype(int)
    pos = np.zeros((N, H), np.float32)
    for u, wy in enumerate((1 - (r - i), r - i)):
        for v, wx in enumerate((1 - (c - j), c - j)):
            index = 48 * np.minimum(i + u, 47) + np.minimum(j + v, 47)
            pos += table[index] * (wy * wx).astype(np.float32)[:, None]
    inv = 10000. ** (-np.arange(HD // 4) / (HD // 4))
    phase = (np.stack([y, x], axis=1)[..., None] * inv).reshape(N, HD // 2)
    return pos, np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def _attention(qkv, cos, sin):
    import cupy as cp

    def rotate(a):
        left, right = a[..., :HD // 2], a[..., HD // 2:]
        return cp.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)

    q, k, v = qkv.reshape(N, 3, HEADS, HD).transpose(1, 2, 0, 3)
    scores = rotate(q) @ rotate(k).swapaxes(1, 2)
    scores *= cp.float32(HD ** -0.5)
    scores -= scores.max(axis=2, keepdims=True)
    cp.exp(scores, out=scores)
    scores /= scores.sum(axis=2, keepdims=True)
    return (scores @ v).transpose(1, 0, 2).reshape(N, H)


class Vision:
    def __init__(self, path):
        self._host = _tensors(path)
        self._positions = _positions(self._host['v.position_embd.weight'])

    def encode(self, rgb):
        """Return contiguous float32 [256,5120] on GPU 0, restoring the caller's device."""
        import cupy as cp

        patches = _patches(rgb)
        with cp.cuda.Device(0):
            # Keep only the result in the caller's allocator. Do not strand vision
            # allocations in the text model's pool on the single-card profile.
            output = cp.empty((N // 4, OUT), dtype=cp.float32)
            scratch = cp.cuda.MemoryPool()
            scratch.set_limit(size=384 << 20)
            with cp.cuda.using_allocator(scratch.malloc):
                self._forward(patches, output)
                if not cp.isfinite(output).all() or not output.any():
                    raise FloatingPointError('Invalid Qwen3.8 vision embedding')
            scratch.free_all_blocks()
            return output

    def _forward(self, patches, output):
        import cupy as cp

        def load(key):
            return cp.asarray(self._host[key], blocking=True).astype(cp.float32, copy=False)

        def norm(x, name):
            z = x - x.mean(axis=1, keepdims=True)
            z /= cp.sqrt((z * z).mean(axis=1, keepdims=True) + cp.float32(1e-6))
            return z * load(name + '.weight') + load(name + '.bias')

        def linear(x, name, out=None):
            y = cp.matmul(x, load(name + '.weight').T, out=out)
            y += load(name + '.bias')
            return y

        fast_gelu = cp.ElementwiseKernel('float32 x', 'float32 y',
            'y = 0.5f*x*(1.f + tanhf(0.7978845608f*x*(1.f + 0.044715f*x*x)));', 'q38_fast_gelu')
        gelu = cp.ElementwiseKernel('float32 x', 'float32 y',
            'y = 0.5f*x*(1.f + erff(0.7071067812f*x));', 'q38_gelu')
        pos, cos, sin = (cp.asarray(a, blocking=True) for a in self._positions)
        # Still images repeat the same RGB pixels in both temporal planes.
        patch = load('v.patch_embd.weight') + load('v.patch_embd.weight.1')
        x = cp.asarray(patches, blocking=True) @ patch.reshape(H, 768).T
        x += load('v.patch_embd.bias')
        x += pos
        for i in range(LAYERS):
            prefix = f'v.blk.{i}.'
            qkv = linear(norm(x, prefix + 'ln1'), prefix + 'attn_qkv')
            x += linear(_attention(qkv, cos, sin), prefix + 'attn_out')
            up = linear(norm(x, prefix + 'ln2'), prefix + 'ffn_up')
            fast_gelu(up, up)
            x += linear(up, prefix + 'ffn_down')
        merged = norm(x, 'v.post_ln').reshape(N // 4, 4 * H)
        hidden = linear(merged, 'mm.0')
        gelu(hidden, hidden)
        linear(hidden, 'mm.2', out=output)
