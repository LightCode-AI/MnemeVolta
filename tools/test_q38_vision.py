# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 vision tests. MNEME_Q38_VISION_TEST=1 also runs the actual F16 ViT."""

import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
try:
    import numpy as np
    import q38_vision as vision
except ImportError as exc:
    SKIP = str(exc)
else:
    SKIP = None


def reference(tensors, rgb):
    """Independent CPU path: raster-order ViT, complex RoPE, merge only at the end."""
    def linear(z, key):
        return z @ tensors[key + '.weight'].astype(np.float32).T + tensors[key + '.bias']

    def norm(z, key):
        y = (z - z.mean(-1, keepdims=True)) / np.sqrt(z.var(-1, keepdims=True) + 1e-6)
        return y * tensors[key + '.weight'] + tensors[key + '.bias']

    pixels = np.frombuffer(rgb, np.uint8).reshape(512, 512, 3).astype(np.float32) / 127.5 - 1
    patches = pixels.reshape(32, 16, 32, 16, 3).transpose(0, 2, 4, 1, 3).reshape(1024, -1)
    x = sum(patches @ tensors['v.patch_embd.weight' + suffix].reshape(1152, -1).astype(np.float32).T
            for suffix in ('', '.1')) + tensors['v.patch_embd.bias']
    interp = np.maximum(0, 1 - abs(np.linspace(0, 47, 32)[:, None] - np.arange(48))).astype(np.float32)
    table = tensors['v.position_embd.weight'].reshape(48, 48, 1152)
    x += np.einsum('ia,jb,abd->ijd', interp, interp, table, optimize=True).reshape(1024, -1)

    coords = np.indices((32, 32)).reshape(2, -1).T
    angles = coords[:, :, None] / np.power(10000., np.arange(0, 36, 2) / 36.)
    rope = np.exp(1j * angles.reshape(1024, 1, 36)).astype(np.complex64)

    def rotate(z):
        p = (z[..., :36] + 1j * z[..., 36:]) * rope
        return np.concatenate([p.real, p.imag], axis=-1).transpose(1, 0, 2)

    for i in range(27):
        base = f'v.blk.{i}.'
        qkv = linear(norm(x, base + 'ln1'), base + 'attn_qkv').reshape(1024, 3, 16, 72)
        q, k, v = qkv.transpose(1, 0, 2, 3)
        p = rotate(q) @ rotate(k).transpose(0, 2, 1) / math.sqrt(72.)
        p = np.exp(p - p.max(-1, keepdims=True))
        y = (p / p.sum(-1, keepdims=True)) @ v.transpose(1, 0, 2)
        x += linear(y.transpose(1, 0, 2).reshape(1024, 1152), base + 'attn_out')
        z = linear(norm(x, base + 'ln2'), base + 'ffn_up')
        z = z * 0.5 * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z * z * z)))
        x += linear(z, base + 'ffn_down')
    cells = norm(x, 'v.post_ln').reshape(16, 2, 16, 2, 1152).transpose(0, 2, 1, 3, 4)
    z = linear(cells.reshape(256, 4608), 'mm.0')
    erf = np.fromiter(map(math.erf, (z / math.sqrt(2.)).flat), np.float32).reshape(z.shape)
    return linear(z * 0.5 * (1 + erf), 'mm.2')


@unittest.skipIf(SKIP, SKIP or '')
class VisionTests(unittest.TestCase):
    def test_strict_file_and_pixel_checks(self):
        path = Path(__file__)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            vision.Vision(path)
        with patch.object(vision, 'WEIGHTS_BYTES', path.stat().st_size):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                vision.Vision(path)
        for image in [b'', bytearray(vision.RGB_BYTES), bytes(vision.RGB_BYTES + 1)]:
            with self.assertRaises(ValueError):
                vision._patches(image)

    def test_rgb_patch_order_and_coordinates(self):
        image = np.random.default_rng(38).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        patches = vision._patches(image.tobytes())
        table = np.broadcast_to(np.arange(2304, dtype=np.float32)[:, None], (2304, 1152))
        pos, cos, sin = vision._positions(table)
        for index in (0, 1, 2, 3, 4, 67, 957, 1023):
            y = 2 * (index // 64) + (index // 2) % 2
            x = 2 * ((index // 4) % 16) + index % 2
            patch = image[16*y:16*y+16, 16*x:16*x+16].transpose(2, 0, 1)
            np.testing.assert_allclose(patches[index], patch.flatten() / 127.5 - 1, atol=1e-7)
            np.testing.assert_allclose(pos[index], (48*y + x) * 47 / 31, rtol=2e-7)
            angles = np.repeat([y, x], 18) / (10000. ** ((np.arange(36) % 18) / 18))
            np.testing.assert_allclose(cos[index] + 1j*sin[index], np.exp(1j*angles), atol=1e-6)

    @unittest.skipUnless(os.environ.get('MNEME_Q38_VISION_TEST') == '1', 'requires CUDA and mmproj')
    def test_full_encoder(self):
        import cupy as cp

        encoder = vision.Vision(ROOT / 'work/qwen38/mmproj-F16.gguf')
        self.assertEqual(len(encoder._host), 334)
        self.assertTrue(all(isinstance(t, np.memmap) and not t.flags.writeable
                            for t in encoder._host.values()))

        def encode(rgb):
            result = encoder.encode(rgb)
            self.assertEqual((result.shape, result.dtype, result.device.id), ((256, 5120), cp.float32, 0))
            self.assertTrue(result.flags.c_contiguous)
            data = result.get()
            self.assertTrue(np.isfinite(data).all())
            self.assertTrue((np.linalg.norm(data, axis=1) > 0).all())
            return data

        red, green, blue = [encode(bytes(color) * 512**2) for color in
                            [(255, 0, 0), (0, 255, 0), (0, 0, 255)]]
        for a, b in [(red, green), (green, blue), (blue, red)]:
            self.assertGreater(np.linalg.norm(a - b), 0.05 * np.linalg.norm(a))
        np.testing.assert_array_equal(red, encode(b'\xff\x00\x00' * 512**2))

        # Asymmetric image: a patch-order, XY or RoPE bug must not pass as it
        # might on a uniform raster. Compare all 1,310,720 output elements.
        y, x = np.indices((512, 512))
        rgb = np.stack([x // 2, y // 2, (x + 3*y) % 256], axis=-1).astype(np.uint8).tobytes()
        actual = encode(rgb)
        expected = reference(encoder._host, rgb)
        error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        print(f'Qwen3.8 image: relative L2={error:.6g}, max abs={np.max(abs(actual - expected)):.6g}')
        self.assertLess(error, 2e-4)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-3)


if __name__ == '__main__':
    unittest.main()
