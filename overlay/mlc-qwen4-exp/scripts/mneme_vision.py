# SPDX-License-Identifier: Apache-2.0
"""Local-only Qwen4 FP16 vision encoder for one 512x512 RGB raster."""
import ctypes as ct
import hashlib
import io
import math
from pathlib import Path
import struct
from threading import Lock

import numpy as np


WEIGHTS_BYTES = 899283200
WEIGHTS_SHA256 = '3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6'
RGB_BYTES = 512 * 512 * 3
H, F = 1152, 4304


def _tensors(path):
    """Only parse the verified original mmproj-F16 GGUF; no converted cache."""
    path = Path(path)
    if path.stat().st_size != WEIGHTS_BYTES:
        raise ValueError('unexpected mmproj-F16.gguf size')
    data = path.read_bytes()
    if len(data) != WEIGHTS_BYTES or hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
        raise ValueError('mmproj-F16.gguf SHA256 mismatch')
    header = io.BytesIO(data[:131072])

    def read(fmt):
        return struct.unpack('<' + fmt, header.read(struct.calcsize('<' + fmt)))[0]

    def string():
        return header.read(read('Q')).decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            elem = read('I')
            return [value(elem) for _ in range(read('Q'))]
        return read({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?',
                     10: 'Q', 11: 'q', 12: 'd'}[kind])

    if header.read(4) != b'GGUF' or read('I') != 3:
        raise ValueError('expected GGUF v3')
    nt, nm = read('Q'), read('Q')
    meta = {string(): value(read('I')) for _ in range(nm)}
    if nt != 334 or meta['clip.vision.block_count'] != 27 or meta['clip.vision.projection_dim'] != 2048:
        raise ValueError('incompatible Qwen4 vision encoder')
    specs = {}
    for _ in range(nt):
        key = string()
        shape = tuple(read('Q') for _ in range(read('I')))[::-1]
        specs[key] = (shape, read('I'), read('Q'))
    base = (header.tell() + 31) // 32 * 32
    return {key: np.frombuffer(data, {0: '<f4', 1: '<f2'}[kind], math.prod(shape), base + off).reshape(shape)
            for key, (shape, kind, off) in specs.items()}


def _positions(table):
    # Patches in each 2x2 merger cell are contiguous, in row-major order.
    yy, xx = np.mgrid[:32, :32].reshape(2, 16, 2, 16, 2).transpose(0, 1, 3, 2, 4).reshape(2, -1)
    r, c = yy * (47 / 31), xx * (47 / 31)
    i, j = r.astype(int), c.astype(int)
    pos = np.zeros((1024, H), np.float32)
    for u, w1 in [(0, 1 - r + i), (1, r - i)]:
        for v, w2 in [(0, 1 - c + j), (1, c - j)]:
            pos += table[48 * np.minimum(i + u, 47) + np.minimum(j + v, 47)] * (w1 * w2)[:, None]
    inv = 1.0 / (10000 ** (np.arange(18, dtype=np.float32) / 18))
    phase = (np.stack([yy, xx], axis=1)[:, :, None] * inv).reshape(-1, 36)
    rope = np.stack([np.cos(phase), np.sin(phase)], axis=2)
    return pos.astype(np.float16), np.ascontiguousarray(rope, dtype=np.float32)


def _prepare(path):
    tensors = _tensors(path)
    # Concatenate rows in the order consumed by the two GPU staging buffers.
    patch = np.concatenate([tensors['v.patch_embd.weight'], tensors['v.patch_embd.weight.1']], axis=1)
    matrices = [patch.reshape(H, 1536)]
    keys = ['v.patch_embd.bias']
    for layer in range(27):
        prefix = f'v.blk.{layer}.'
        for name, shape in [('attn_qkv', (3 * H, H)), ('attn_out', (H, H)),
                            ('ffn_up', (F, H)), ('ffn_down', (H, F))]:
            matrix = tensors[prefix + name + '.weight']
            if matrix.shape != shape:
                raise ValueError('unexpected vision block shape')
            matrices.append(matrix)
        keys.extend(prefix + name for name in ('ln1.weight', 'ln1.bias', 'attn_qkv.bias', 'attn_out.bias',
                                               'ln2.weight', 'ln2.bias', 'ffn_up.bias', 'ffn_down.bias'))
    matrices.extend([tensors['mm.0.weight'], tensors['mm.2.weight']])
    keys.extend(['v.post_ln.weight', 'v.post_ln.bias', 'mm.0.bias', 'mm.2.bias'])
    weights = np.concatenate([a.ravel() for a in matrices])
    aux = np.concatenate([tensors[k] for k in keys])
    if (weights.dtype != np.float16 or weights.nbytes != 887021568 or
            aux.dtype != np.float32 or aux.shape != (406256,)):
        raise ValueError('invalid vision weight layout')
    pos, rope = _positions(tensors['v.position_embd.weight'])
    return weights, aux, pos, rope


def _patches(rgb_bytes):
    if not isinstance(rgb_bytes, bytes) or len(rgb_bytes) != RGB_BYTES:
        raise ValueError('expected exactly 512x512 raw RGB bytes')
    x = np.frombuffer(rgb_bytes, np.uint8).astype(np.float32) / 127.5 - 1
    p = x.reshape(16, 2, 16, 16, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5).reshape(1024, 768)
    # Both temporal planes receive the same still image.
    return np.ascontiguousarray(np.concatenate([p, p], axis=1), dtype=np.float16)


class Vision:
    """Owns pinned host matrices and a single GPU 0 arena. Call close() after use."""

    def __init__(self, weights_path, library_path):
        self._lock = Lock()
        self._runner = None
        self._weights, aux, self._pos, rope = _prepare(weights_path)
        self._lib = lib = ct.CDLL(str(Path(library_path).resolve(strict=True)))
        p, z = ct.c_void_p, ct.c_size_t
        lib.mneme_vision_open.argtypes = [p, z, p, z, p, ct.POINTER(z), p]
        lib.mneme_vision_open.restype = p
        lib.mneme_vision_encode.argtypes = [p, p, p, p, p]
        lib.mneme_vision_encode.restype = ct.c_int
        lib.mneme_vision_close.argtypes = [p]
        lib.mneme_vision_close.restype = None
        error = ct.create_string_buffer(512)
        arena = z()
        self._runner = lib.mneme_vision_open(self._weights.ctypes.data, self._weights.nbytes,
                                             aux.ctypes.data, aux.size, rope.ctypes.data,
                                             ct.byref(arena), error)
        if not self._runner:
            raise RuntimeError('vision initialization failed: ' + error.value.decode(errors='replace'))
        self.arena_bytes = arena.value
        if not 0 < self.arena_bytes <= 32 << 20:
            self.close()
            raise RuntimeError('unexpected vision GPU arena size')

    def encode(self, rgb_bytes: bytes) -> np.ndarray:
        with self._lock:
            if not self._runner:
                raise RuntimeError('vision encoder is closed')
            pixels = _patches(rgb_bytes)
            output = np.empty((256, 2048), np.float16)
            error = ct.create_string_buffer(512)
            if self._lib.mneme_vision_encode(self._runner, pixels.ctypes.data, self._pos.ctypes.data,
                                             output.ctypes.data, error):
                raise RuntimeError('vision encoding failed: ' + error.value.decode(errors='replace'))
            if not np.isfinite(output).all() or not np.any(output):
                raise RuntimeError('invalid vision embedding')
            return output

    def close(self):
        with self._lock:
            if self._runner:
                self._lib.mneme_vision_close(self._runner)
                self._runner = self._weights = self._pos = None

    def __del__(self):
        if getattr(self, '_runner', None):
            self.close()
