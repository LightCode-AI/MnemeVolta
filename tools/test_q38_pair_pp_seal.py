# SPDX-License-Identifier: Apache-2.0
"""CPU-only check of joint TP2 projection routing into Seal4's 128-row path."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'


def _load(name):
    spec = spec_from_file_location(name, SCRIPTS / f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_shape(_device, _name, array, shape):
    if array.shape != shape or not array.flags.c_contiguous:
        raise ValueError('Expected a contiguous projection of the configured shape')


class SealPairRoutingTests(unittest.TestCase):
    def test_projected_slots_split_independently(self):
        # Run the actual Python dispatch and SealGQA's large-call splitter.
        # Mock the <=128-row leaf, not the splitter; no kernel is loaded.
        cp = SimpleNamespace(memoize=lambda **_: lambda fn: fn, empty=np.empty,
                             copyto=np.copyto, float32=np.float32, float16=np.float16)

        def check(device, args):
            for name, array, width in args:
                _check_shape(device, name, array, (len(array), width))
            return len(array)

        with patch.dict(sys.modules, cupy=cp, q38_attn=SimpleNamespace(_check=check, _array=_check_shape),
                        q38_model=SimpleNamespace(HIDDEN=5120), q38_pp=SimpleNamespace(),
                        q38_quant=SimpleNamespace()):
            with patch.dict('os.environ', Q38_PAIR_ROWS='512', Q38_SEAL_BULK='0', Q38_SEAL_BATCH_PREFIX='0'):
                pair, seal = _load('q38_pair_pp'), _load('q38_seal')

        class Probe(seal.SealGQA):
            def __init__(self, start):
                self._raw = SimpleNamespace(device=SimpleNamespace(id=0))
                self._kv, self.context, self.pos = 2, 8192, start
                self.blocks = []

            def forward(self, q, k, v, q_norm, k_norm, positions=None):
                if len(q) > 128:
                    return super().forward(q, k, v, q_norm, k_norm, positions)
                self.blocks.append((self.pos, len(q)))
                np.testing.assert_array_equal(k[:, 0], q[:, 0] + 1)
                np.testing.assert_array_equal(v[:, 0], q[:, 0] + 2)
                self.pos += len(q)
                return np.broadcast_to(q[:, :1], (len(q), 3072))

        for rows in (512, 1024):
            with self.subTest(rows=rows):
                data = np.arange(2 * rows, dtype=np.float32)
                starts = 15, 8192 - rows
                params = {'attn_q.weight': (6144, 0), 'attn_k.weight': (512, 1),
                          'attn_v.weight': (512, 2), 'attn_output.weight': object(),
                          'attn_q_norm.weight': object(), 'attn_k_norm.weight': object()}
                layers = tuple(SimpleNamespace(full=True, params=params, attention=Probe(pos))
                               for pos in starts)
                calls = []

                def project(h, matrix):
                    calls.append(matrix)
                    width, offset = matrix
                    out = np.empty((len(h), width), np.float32)
                    out[:, 0] = h + offset
                    return out

                operand, weight = pair._output_input(data, layers, True, project, ())
                self.assertEqual(calls, [(6144, 0), (512, 1), (512, 2)])
                self.assertIs(weight, params['attn_output.weight'])
                self.assertEqual(operand.shape, (2 * rows, 3072))
                self.assertEqual(operand.dtype, np.dtype('float16'))
                np.testing.assert_array_equal(operand[:, 0], data)
                for layer, pos in zip(layers, starts, strict=True):
                    self.assertEqual(layer.attention.blocks,
                                     [(pos + i, 128) for i in range(0, rows, 128)])
                    self.assertEqual(layer.attention.pos, pos + rows)


class SealSuffixReuseTests(unittest.TestCase):
    def test_unchanged_scan_windows_and_less_gather_work(self):
        # Run the real append, seal and gather scheduling on the CPU. Mark
        # raw and decoded data differently so stale/future block boundaries
        # or an incorrect subview offset change the observed scan inputs.
        cp = SimpleNamespace(memoize=lambda **_: lambda fn: fn, empty=np.empty,
                             float32=np.float32, float16=np.float16)
        attn = SimpleNamespace(_check=lambda _device, args: len(args[0][1]),
                               gqa_prepare=lambda qg, *_args, **_kwargs: qg)
        with patch.dict(sys.modules, cupy=cp, q38_attn=attn):
            seal = _load('q38_seal')
        seal._kernels = lambda: {'append_raw': lambda *_: None}
        test = self

        class Probe(seal.SealGQA):
            def __init__(self, start, end):
                self._raw = SimpleNamespace(device=SimpleNamespace(id=0))
                self._kv, self.context, self.pos = 2, end, start
                self.sealed, self.gathers = [], []

            def _seal(self, first, until):
                self.sealed.append((first, until))

            def _gather(self, first, until, boundary, scratch):
                self.gathers.append((first, until, boundary))
                positions = np.arange(first, until)
                ring_end = self.context - 1
                raw = (positions >= boundary) & (positions >= 128)
                test.assertTrue(np.all(ring_end - positions[raw] < 384))
                values = positions % 1024 + np.where(raw, 1024, 0)
                k, v = scratch[0, :len(positions)], scratch[1, :len(positions)]
                test.assertTrue(k.flags.c_contiguous and v.flags.c_contiguous)
                test.assertEqual(len(k), len(positions))
                k[:] = values[:, None, None]
                v[:] = -values[:, None, None]
                return k, v

        def run(start, rows, reuse):
            layer = Probe(start, start + rows)
            scans = []

            def scan(q, k, v, pos, partial, stats, *, resume):
                # Reading representatives suffices here because the stand-in
                # gather broadcasts each token's marker to all its channels.
                self.assertTrue(k.flags.c_contiguous and v.flags.c_contiguous)
                scans.append((tuple(q), tuple(k[:, 0, 0]), tuple(v[:, 1, -1]), pos,
                              partial.shape, stats.shape, resume))

            attn.gqa_scan = scan
            attn.gqa_finish = lambda *_: scans
            with patch.object(seal, '_SUFFIX_REUSE', reuse), patch.object(seal, '_BULK', False), patch.object(
                    seal, '_SUFFIX_FUSED', False):
                result = layer.forward(np.arange(start, start + rows), None, None, None, None)
            self.assertEqual(layer.pos, start + rows)
            return result, layer.sealed, layer.gathers

        # First compression, nonaligned ring wrap, seam across two scratch
        # windows, full capacity, and a single-row append at a transition.
        for start, rows in ((0, 128), (383, 33), (383, 128), (384, 1), (511, 128),
                            (8190, 128), (8448, 128), (262144 - 128, 128)):
            with self.subTest(start=start, rows=rows):
                original, sealed, old_gathers = run(start, rows, False)
                candidate, new_sealed, new_gathers = run(start, rows, True)
                self.assertEqual(candidate, original)
                self.assertEqual(new_sealed, sealed)
                if seal._boundary(start) != seal._boundary(start + rows - 1):
                    volume = lambda calls: sum(end - begin for begin, end, _ in calls)
                    self.assertLess(volume(new_gathers), volume(old_gathers))
                else:
                    self.assertEqual(new_gathers, old_gathers)


if __name__ == '__main__':
    unittest.main()
