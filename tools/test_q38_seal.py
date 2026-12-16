# SPDX-License-Identifier: Apache-2.0
"""Small model-free GPU tests: Seal4 wire format, dense GQA and long-prefix scans."""

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
    import cupy as cp
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    import q38_seal


def decode(layer, first, end):
    """Independent NumPy decoder for complete Seal4 blocks, both K and V."""
    heads = layer._kv
    slots = slice(first // 16 * heads, end // 16 * heads)
    table, signs = [x.get() for x in q38_seal._tables()]
    packed = layer._codes[:, slots].get().reshape(2, -1, 2, 16, 64).astype(np.uint16)
    words = packed | (np.roll(packed, -1, axis=-1) << 8)
    index = np.stack([words, words >> 4], axis=-1).reshape(2, -1, 2, 16, 128) & 1023
    scales = layer._scales[:, slots].get().astype(np.float32).reshape(2, -1, 2, 16, 1)
    meta = layer._means[:, slots].get()
    nibbles = meta[..., :64].copy().view(np.uint8)
    means = np.stack([nibbles & 15, nibbles >> 4], axis=-1).astype(np.float32) - 8
    means = means.reshape(2, -1, 2, 1, 128) * meta[..., 64:, None, None]
    x = table[index] * scales + means
    for step in (1, 2, 4, 8, 16, 32, 64):
        pair = x.reshape(-1, 2, step)
        a, b = pair[:, 0], pair[:, 1]
        pair[:, 0], pair[:, 1] = a + b, a - b
    x *= np.float32(128 ** -.5) * signs[:, None, :]
    blocks = x.reshape(2, -1, heads, 2, 16, 128)
    return blocks.transpose(0, 1, 4, 2, 3, 5).reshape(2, end-first, heads, 256).astype(np.float16)


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_history_numerics_and_reset(self):
        # Chunk 4 straddles the first read of compressed KV (384). The last
        # chunks overwrite part of the ring and include a single-token append.
        chunks = [128, 128, 127, 128, 128, 1, 43]
        n = sum(chunks)
        for shards in (1, 2):
            kv = 4 // shards
            layer = q38_seal.SealGQA(n, shards)
            rng = np.random.default_rng(38)
            rand = lambda *shape: cp.asarray(rng.normal(size=shape).astype(np.float32))
            qg, k, v = rand(n, kv*3072), rand(n, kv*256), rand(n, kv*256)
            norms = (1 + rand(256)*.1, 1 + rand(256)*.1)
            coords = cp.asarray(rng.integers(0, 900, (n, 3), dtype=np.int32)) if shards == 2 else None
            # Check the shared MRoPE path separately from cache and attention.
            raw = cp.empty((2, n, kv, 256), cp.float16)
            ys, qs = [], []
            for size in chunks:
                pos = layer.pos
                rows = slice(pos, pos + size)
                args = (qg[rows], k[rows], v[rows], *norms)
                positions = None if coords is None else coords[rows]
                qs.append(q38_attn.gqa_prepare(*args, raw[0], raw[1], pos, positions).get())
                ys.append(layer.forward(*args, positions=positions).get())
            self.assertEqual(layer.pos, n)
            y = np.concatenate(ys).reshape(n, kv, 6, 256)
            q = np.concatenate(qs).astype(np.float64).reshape(n, kv, 6, 256)
            gate = qg.get().reshape(n, kv, 6, 512)[..., 256:]
            raw = raw.get()
            end = (n-1-240) // 16 * 16
            decoded = decode(layer, 128, end)
            src = raw[:, 128:end].astype(np.float32)
            err = np.linalg.norm(decoded - src) / np.linalg.norm(src)
            self.assertTrue(.06 < err < .09, err)
            for p in [0, 127, 128, 383, 384, 399, 400, 510, 511, 512, 639, 640, n-1]:
                cutoff = max(128, (p-240) // 16 * 16)
                keys, vals = raw[:, :p+1].astype(np.float64)
                if cutoff > 128:
                    keys[128:cutoff], vals[128:cutoff] = decoded[:, :cutoff-128]
                score = np.einsum('hqd,thd->hqt', q[p], keys) / 16
                weights = np.exp(score - score.max(axis=-1, keepdims=True))
                weights /= weights.sum(axis=-1, keepdims=True)
                want = np.einsum('hqt,thd->hqd', weights, vals) / (1 + np.exp(-gate[p]))
                np.testing.assert_allclose(y[p], want, atol=3e-6, rtol=1e-5, err_msg=f'p={p}')
            with self.assertRaises(ValueError):
                layer.forward(qg[:1], k[:1], v[:1], *norms)
            self.assertEqual(layer.pos, n)
            layer.reset()
            self.assertEqual(layer.pos, 0)
            for _ in range(4):
                got = layer.forward(qg[:128], k[:128], cp.zeros_like(v[:128]), *norms)
                np.testing.assert_array_equal(got.get(), 0.)

    def test_last_position(self):
        # Seed a valid zero history in linear time. Give a full compressed
        # block in each 8K window a distinct nonzero V mean; use uniform QK.
        for context, shards in [(8192, 1), (32768, 2), (131072, 1), (262144, 2)]:
            kv = 4 // shards
            layer = q38_seal.SealGQA(context, shards)
            self.assertEqual(layer.cache_bytes, kv * (context // 16 * 4488 + 512*1024))
            self.assertIsInstance(layer.cache_bytes, int)
            for array in (layer._scales, layer._codes, layer._means, layer._raw):
                array.fill(0)
            layer.pos = context - 1
            blocks = np.arange(23, context//16, 512)
            indices = (blocks[:, None] * kv + np.arange(kv)).ravel()
            # Nibbles of zero represent -8; a constant rotated mean becomes
            # a single nonzero value in each output half after inverse RHT.
            scales = np.arange(1, len(indices)+1, dtype=np.float16).reshape(-1, kv)
            layer._means[1, cp.asarray(indices), 64:] = cp.asarray(scales.reshape(-1, 1))
            layer._raw[1, 127] = 3  # sink
            layer._raw[1, 128+(context-2-128)%384] = 7  # recent
            qg = cp.zeros((1, kv*3072), cp.float32)
            zeros = cp.zeros((1, kv*256), cp.float32)
            norm = cp.ones(256, cp.float32)
            got = layer.forward(qg, zeros, zeros, norm, norm).get().reshape(kv, 6, 256)
            signs = q38_seal._tables()[1].get()[:, 0]
            dc = (-8 * np.sqrt(128.) * scales.astype(np.float64)).astype(np.float16)
            expected = np.full((kv, 6, 256), 10., np.float64)
            expected[..., ::128] += 16 * dc.sum(axis=0, dtype=np.float64)[:, None, None] * signs
            np.testing.assert_allclose(got, expected / (2*context), atol=1e-7, rtol=1e-6)
            self.assertEqual(layer.pos, context)

    def test_input_validation(self):
        for kwargs in [dict(context=0), dict(context=262145), dict(context=128, shards=3)]:
            with self.assertRaises(ValueError):
                q38_seal.SealGQA(**kwargs)
        layer = q38_seal.SealGQA(256, 2)
        qg = cp.zeros((2, 6144), cp.float32)
        kv = cp.zeros((2, 512), cp.float32)
        norm = cp.ones(256, cp.float32)
        for coords in [cp.zeros((2, 3)), cp.zeros((2, 2), cp.int32), cp.zeros((2, 6), cp.int32)[:, ::2]]:
            with self.assertRaises((TypeError, ValueError)):
                layer.forward(qg, kv, kv, norm, norm, coords)
        self.assertEqual(layer.pos, 0)


if __name__ == '__main__':
    unittest.main()
