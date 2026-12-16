# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the eager Seal4 batch codec's dispatch and buffer layout."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


_SCRIPTS = Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'


def _load(name):
    spec = spec_from_file_location(name, _SCRIPTS / f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Array(np.ndarray):
    device = SimpleNamespace(id=0)


def _empty(shape, dtype):
    return np.empty(shape, dtype).view(_Array)


def _slot(token):
    return token if token < 128 else 128 + (token - 128) % 384


def _rows(first, count, kv):
    side, time, head, channel = np.ogrid[:2, first:first + count, :kv, :256]
    return ((side * 31131 + time * 8761 + head * 461 + channel * 29) & 65535).astype(
        np.uint16).view(np.float16).view(_Array)


class SealBatchCodecTests(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(getDevice=lambda: 0)
        cp = SimpleNamespace(ndarray=_Array, empty=_empty, float16=np.float16,
                             float32=np.float32, memoize=lambda **_: lambda fn: fn,
                             cuda=SimpleNamespace(runtime=self.runtime))
        with patch.dict(sys.modules, cupy=cp):
            attn = _load('q38_attn')
            with patch.dict(sys.modules, q38_attn=attn):
                self.seal = _load('q38_seal')
                with patch.dict(sys.modules, q38_seal=self.seal):
                    self.batch = _load('q38_seal_batch_codec')

        self.old_launches, self.batch_launches = [], []

        def original_append(grid, block, args):
            src, raw, pos = args
            m, sides = grid
            self.assertEqual((m, sides, block), (128, 2, (32 * src.shape[2],)))
            self.assertTrue(src.flags.c_contiguous)
            for t in range(m):
                raw[:, _slot(pos + t)] = src[:, t]

        def original_pack(grid, block, args):
            raw, dst, first, kv = args
            count, sides = grid
            self.assertEqual((sides, block), (2, (32 * kv,)))
            # Original seal.cu gathers from the live ring, after each append.
            chronological = raw[:, [_slot(first + t) for t in range(count)]]
            dst[:] = chronological.reshape(2, count // 16, 16, kv, 256).transpose(
                0, 1, 3, 2, 4).reshape(dst.shape)

        def encode(grid, block, args):
            base, k, v, first = args
            n, sides, splits = grid
            self.assertEqual((sides, splits, block), (2, 8, (128,)))
            self.assertEqual(first % base._kv, 0)
            self.assertEqual(k.size, n * 16 * 256)
            self.assertEqual(v.shape, k.shape)
            self.assertTrue(k.flags.c_contiguous and v.flags.c_contiguous)
            (self.batch_launches if base.is_batch else self.old_launches).append(
                ('encode', first, n))
            # The codec is shared; retain the exact input bytes given to each slot.
            for side, data in enumerate((k, v)):
                for i, tile in enumerate(data.reshape(n, 16, 256)):
                    self.assertNotIn((side, first + i), base.received)
                    base.received[side, first + i] = tile.tobytes()

        def batch_pack(grid, block, args):
            raw, prepared, dst, pos, first = args
            count, sides = grid
            kv = prepared.shape[2]
            self.assertEqual((sides, block), (2, (32 * kv,)))
            self.assertEqual(dst.shape, (2, count, kv, 256))
            self.batch_launches.append(('pack', pos, first, count))
            dst = dst.reshape(2, count // 16, kv, 16, 256)
            for t in range(count):
                absolute = first + t
                source = raw[:, _slot(absolute)] if absolute < pos else prepared[:, absolute - pos]
                dst[:, t // 16, :, t % 16] = source

        def batch_append(grid, block, args):
            src, raw, pos, offset = args
            self.assertEqual(grid, (128, 2))
            self.assertEqual(block, (32 * raw.shape[2],))
            self.assertEqual(src.strides[0], 512 * raw.shape[2] * 256 * 2)
            self.batch_launches.append(('append', pos, offset))
            # Index the flat source with its 512-row side stride.
            row = raw.shape[2] * 256
            flat = src.reshape(-1)
            for side in (0, 1):
                for t in range(128):
                    start = (side * 512 + offset + t) * row
                    raw[side, _slot(pos + t)] = flat[start:start + row].reshape(raw.shape[2:])

        self.seal._kernels = lambda: {'append_raw': original_append, 'pack_tiles': original_pack,
                                     'seal_blocks': encode}
        self.batch._kernels = lambda: (batch_pack, batch_append)

    def _layer(self, pos, kv, is_batch, context=None):
        base = object.__new__(self.seal.SealGQA)
        base._kv, base.pos, base.context = kv, pos, context if context is not None else pos + 512
        base.received, base.is_batch = {}, is_batch
        base._pool = lambda: (base,)
        base._raw = _empty((2, 512, kv, 256), np.float16)
        base._raw.view(np.uint16).fill(0xDEAD)
        if pos:
            base._raw[:, :min(pos, 128)] = _rows(0, min(pos, 128), kv)
        if pos > 128:
            first = max(128, pos - 384)
            base._raw[:, [_slot(t) for t in range(first, pos)]] = _rows(first, pos - first, kv)
        return base

    def test_batch_feeds_original_encoder_and_preserves_ring(self):
        for pos, kv in ((0, 2), (127, 4), (383, 2), (384, 4), (511, 2), (512, 4),
                        (560, 2), (4336, 4), (4337, 2), (7921, 4), (261632, 2)):
            with self.subTest(pos=pos, kv=kv):
                self.batch_launches.clear()
                self.old_launches.clear()
                base, candidate = [self._layer(pos, kv, batch) for batch in (False, True)]
                prepared = _rows(pos, 512, kv)
                first, until = self.seal._boundary(pos - 1), self.seal._boundary(pos + 511)
                raw_before = candidate._raw.tobytes()
                self.batch.preencode(candidate, prepared, np.int32(first), np.int32(until))
                self.assertEqual(candidate.pos, pos)
                self.assertEqual(candidate._raw.tobytes(), raw_before)
                self.assertEqual(self.batch_launches, [('pack', pos, first, until - first),
                    ('encode', first // 16 * kv, (until - first) // 16 * kv)])

                for offset in (0, 128, 256, 384):
                    band = np.ascontiguousarray(prepared[:, offset:offset + 128])
                    self.assertEqual(base._append(band), self.seal._boundary(pos + offset + 127))
                    self.batch.append_band(candidate, prepared, np.int32(offset))
                    self.assertEqual(candidate.pos, pos + offset)
                    self.assertEqual(candidate._raw.tobytes(), base._raw.tobytes())
                    base.pos += 128
                    candidate.pos += 128

                self.assertEqual(candidate.pos, pos + 512)
                self.assertEqual(candidate.received, base.received)
                self.assertEqual(self.batch_launches[2:],
                                 [('append', pos + i, i) for i in (0, 128, 256, 384)])

    def test_rejects_invalid_inputs_before_dispatch(self):
        pos, kv = 511, 2
        base = self._layer(pos, kv, True)
        prepared = _rows(pos, 512, kv)
        first, until = self.seal._boundary(pos - 1), self.seal._boundary(pos + 511)
        self.batch.preencode(base, prepared, first, first)
        for bounds in ((first - 16, until), (first + 1, until), (until, first), (first, until + 16)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.batch.preencode(base, prepared, *bounds)
        for bad in (prepared[:, :-1], prepared[:, :, :, ::-1]):
            with self.assertRaises(ValueError):
                self.batch.preencode(base, bad, first, until)
        with self.assertRaises(TypeError):
            self.batch.preencode(base, prepared.astype(np.float32), first, until)
        for bad in (-128, 1, 512):
            with self.assertRaises(ValueError):
                self.batch.append_band(base, prepared, bad)
        base.context -= 1
        with self.assertRaises(ValueError):
            self.batch.preencode(base, prepared, first, until)
        with self.assertRaises(ValueError):
            self.batch.append_band(base, prepared, 0)
        self.runtime.getDevice = lambda: 1
        with self.assertRaises(ValueError):
            self.batch.preencode(base, prepared, first, until)
        self.assertEqual(self.batch_launches, [])


if __name__ == '__main__':
    unittest.main()
