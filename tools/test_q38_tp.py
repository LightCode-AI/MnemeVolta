# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free TP2 layout tests and CUDA differentials (one or two GPUs)."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import q38_model as model
import q38_tp as tp

try:
    import gguf
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = ''


def tensor(shape, kind, rng):
    qt = gguf.GGMLQuantizationType(kind)
    if kind == 0:
        data = rng.standard_normal(shape[::-1], dtype=np.float32)
    else:
        count, size = gguf.GGML_QUANT_SIZES[qt]
        rows, blocks = shape[1], shape[0] // count
        data = rng.integers(0, 256, (rows, blocks, size), dtype=np.uint8)
        if kind == 8:
            data[:, :, :2] = np.array([.0004], np.float16).view(np.uint8)
        data = data.reshape(rows, -1)
    return SimpleNamespace(data=data, tensor_type=qt, shape=np.asarray(shape))


@unittest.skipIf(bool(SKIP), SKIP)
class LayoutTests(unittest.TestCase):
    def test_row_heads_and_norms(self):
        rng = np.random.default_rng(17)
        shapes = model.layer_shapes(0) | model.layer_shapes(3) | {'output.weight': (5120, 248320)}
        for name, shape in shapes.items():
            if name in ('ffn_down.weight', 'ssm_out.weight', 'attn_output.weight'):
                continue
            with self.subTest(name=name):
                # Keep actual head counts / rows, but just one packed block per row.
                t = (tensor(shape, 0, rng) if len(shape) == 1 or shape[0] == 4
                     else tensor((32, shape[1]), 8, rng))
                halves = [tp._shard(t, name, r) for r in range(2)]
                if name.endswith('norm.weight'):
                    self.assertTrue(all(h is t for h in halves))
                    continue
                for r, h in enumerate(halves):
                    self.assertEqual(tuple(h.shape), (*t.shape[:-1], shape[-1] // 2))
                    self.assertTrue(h.data.flags.c_contiguous)
                    self.assertEqual(h.tensor_type, t.tensor_type)
                    # An independent head oracle: retain K heads 0..7 or 8..15
                    # and exactly the V heads sharing those K heads.
                    idx = np.arange(shape[-1])
                    if shape[-1] in (48, 6144, 10240):
                        selected = (idx // (1 if shape[-1] == 48 else 128)) % 16 // 8
                    else:
                        selected = idx // (len(idx) // 2)
                    np.testing.assert_array_equal(h.data, t.data[selected == r])

    def test_original_packed_columns_round_trip(self):
        rng = np.random.default_rng(38)
        for name, width, tiles in [('ssm_out.weight', 6144, 3), ('attn_output.weight', 6144, 1),
                                   ('ffn_down.weight', 17408, 1)]:
            for kind in (8, 11, 12, 13, 14, 20, 21, 23):
                with self.subTest(name=name, kind=kind):
                    t = tensor((width, 7), kind, rng)
                    halves = [tp._shard(t, name, r) for r in range(2)]
                    for h in halves:
                        self.assertTrue(h.data.flags.c_contiguous)
                        self.assertEqual(h.data.dtype, np.uint8)
                        self.assertEqual(h.tensor_type, t.tensor_type)
                        self.assertEqual(tuple(h.shape), (width // 2, 7))
                    restored = np.stack([h.data.reshape(7, tiles, -1) for h in halves], axis=2)
                    np.testing.assert_array_equal(restored.reshape(7, -1), t.data)
        with self.assertRaisesRegex(ValueError, 'whole GGML blocks'):
            tp._shard(tensor((768, 7), 12, rng), 'ffn_down.weight', 1)


@unittest.skipIf(bool(SKIP), SKIP)
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
        except (ImportError, OSError) as exc:
            raise unittest.SkipTest(str(exc)) from exc
        try:
            cls.count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not cls.count:
            raise unittest.SkipTest('no CUDA device')

    def test_repeated_bidirectional_mailboxes(self):
        import cupy as cp

        # On a single GPU use two independent non-blocking streams. On a
        # two-device host this also checks CUDA's cross-device event waits.
        devices = [cp.cuda.Device(0), cp.cuda.Device(1 % self.count)]
        streams, links, xs, local = [], [], [], []
        shape = (128, model.HIDDEN)
        for dev in devices:
            with dev:
                streams.append(cp.cuda.Stream(non_blocking=True))
                with streams[-1]:
                    links.append(tp._Link(128))
                    xs.append(cp.full(shape, 7 if not xs else -1, cp.float32))
                    local.append(cp.empty_like(xs[-1]))
        with devices[0], streams[0]:
            links[0].send(xs[0], links[1])
        with devices[1], streams[1]:
            links[1].receive(links[0], xs[1])
        expected = np.full(shape, 7, np.float32)
        for i, m in enumerate([1, 128, 13, 1] * 12):
            for r in range(2):
                with devices[r], streams[r]:
                    local[r][:m].fill(i + r)
                    links[r].send(local[r][:m], links[1-r])
            for r in range(2):
                with devices[r], streams[r]:
                    links[r].residual(links[1-r], xs[r][:m], local[r][:m], r)
            expected[:m] += 2 * i + 1
        for r in range(2):
            with devices[r], streams[r]:
                np.testing.assert_array_equal(xs[r].get(), expected)

    def test_native_layer_differential(self):
        import cupy as cp
        from q38_attn import GQA

        # Actual Q/K/V dimensions and kernels, small residual and FFN widths.
        # Both logical ranks run on one device for the unsharded comparison.
        rng = np.random.default_rng(42)
        with patch.object(model, 'HIDDEN', 256), patch.object(model, 'FFN', 512):
            for i in (0, 3):
                tensors = {}
                for name, shape in model.layer_shapes(i).items():
                    scalar = len(shape) == 1 or shape[0] == 4
                    t = tensor(shape, 0 if scalar else 8, rng)
                    if name == 'ssm_a':
                        t.data[:] = -np.abs(t.data)
                    tensors[f'blk.{i}.{name}'] = t
                ref = model.Layer(i, tensors, False, 16, 'fp16')
                halves = [tp._Layer(i, tensors, r, 16, GQA) for r in range(2)]
                for m in (5, 1):
                    x = cp.asarray(rng.standard_normal((m, 256), dtype=np.float32))
                    pos = cp.asarray(rng.integers(0, 12, (m, 3), dtype=np.int32))
                    expected = ref(x.copy(), pos).get()
                    y = x + (halves[0].attn(x, pos) + halves[1].attn(x, pos))
                    y += halves[0].ffn(y) + halves[1].ffn(y)
                    np.testing.assert_allclose(y.get(), expected, atol=3e-4, rtol=2e-4)

    def test_adapter_reset_and_padded_vocab(self):
        import cupy as cp

        # Small, synthetic 3 GDN + 1 GQA trunk, with zero residual branches.
        # Exercise the same two logical ranks even on a one-device test host.
        rng = np.random.default_rng(27)
        dev = cp.cuda.Device
        with patch.object(model, 'HIDDEN', 256), patch.object(model, 'FFN', 512), \
                patch.object(tp, 'HIDDEN', 256), patch.object(tp, 'TRUNK', 4):
            tensors = {}
            for i in range(4):
                for name, shape in model.layer_shapes(i).items():
                    scalar = len(shape) == 1 or shape[0] == 4
                    t = tensor(shape, 0 if scalar else 8, rng)
                    if scalar:
                        t.data.fill(0)
                    tensors[f'blk.{i}.{name}'] = t
            tensors['output_norm.weight'] = tensor((256,), 0, rng)
            tensors['output_norm.weight'].data.fill(1)
            for name in ('token_embd.weight', 'output.weight'):
                tensors[name] = tensor((256, 16), 8, rng)
                tensors[name].data.reshape(16, 8, 34)[:, :, 2:] = 1
            output = tensors['output.weight'].data.reshape(16, 8, 34)
            output[9, :, 2:] = 2
            output[10:, :, 2:] = 100  # padding must not participate in the argmax
            with patch.object(cp.cuda.runtime, 'getDeviceCount', return_value=2), \
                    patch.object(cp.cuda, 'Device', side_effect=lambda i: dev(i % self.count)):
                target = tp.TPTarget(tensors)
            target.active_vocab = 10
            self.assertEqual(target.cache_bytes_by_gpu, [8192 * 2 * 256 * 4] * 2)
            self.assertEqual(target.greedy(0, [0, 1, 2], 'prefill'), 9)
            with target.devices[0]:
                target.heads[0][0][1] = cp.asarray(output[9].reshape(-1))
            self.assertEqual(target.greedy(0, [9], 'decode'), 1)  # tie across ranks
            self.assertEqual(target.position, 4)
            with self.assertRaises(ValueError):
                target.greedy(0, [10], 'decode')
            target.reset(0)
            self.assertEqual(target.position, 0)
            self.assertIsNone(target.image)
            self.assertTrue(all(layer.attention.pos == 0 for g in target.groups for layer in g))


if __name__ == '__main__':
    unittest.main()
