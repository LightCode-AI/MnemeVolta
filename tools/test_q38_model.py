# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Qwen3.8 setup and an explicit, opt-in full-checkpoint run."""

from concurrent.futures import Future
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
import q38_model as model
import q38_serve as serve
from mneme_chat import encode_chat


class ModelTests(unittest.TestCase):
    def test_trunk_not_mtp(self):
        layers = [model.layer_shapes(i) for i in range(model.TRUNK)]
        self.assertEqual([i for i, w in enumerate(layers) if 'attn_q.weight' in w], list(range(3, 64, 4)))
        self.assertEqual(sum('ssm_a' in w for w in layers), 48)
        self.assertEqual(sum(map(len, layers)) + 3, 851)
        self.assertEqual(layers[0]['attn_qkv.weight'], (5120, (16 + 16 + 48) * 128))
        self.assertEqual(layers[3]['attn_q.weight'], (5120, 24 * 2 * 256))
        self.assertEqual(layers[63]['ffn_down.weight'], (17408, 5120))

    def test_digest_check_rejects_wrong_size_and_same_size_corruption(self):
        with TemporaryDirectory() as root, patch.object(model, 'FILES', {
                'test': (3, hashlib.sha256(b'abc').hexdigest())}):
            path = Path(root) / 'test'
            for content, reason in ((b'ab', 'incomplete'), (b'abd', 'SHA-256')):
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, reason):
                    model.verify_files(path.parent)
            path.write_bytes(b'abc')
            model.verify_files(path.parent)

    def test_reject_other_architecture_before_tensor_load(self):
        reader = Mock()
        reader.get_field.return_value.contents.return_value = 'qwen4_moe'
        with self.assertRaisesRegex(ValueError, 'general.architecture'):
            model.validate_layout(reader)

    def test_device_count_and_layer_placement(self):
        # Check which device owns each layer without allocating any CUDA memory.
        current = []

        class Device:
            compute_capability = '70'

            def __init__(self, index):
                self.id = index

            def __enter__(self):
                current.append(self.id)

            def __exit__(self, *args):
                current.pop()

        cp = Mock()
        cp.cuda.Device = Device
        tensors = {'token_embd.weight': 1, 'output_norm.weight': 2, 'output.weight': 3}
        with patch.dict(sys.modules, cupy=cp), patch.object(model, '_weights', return_value=(None, 0)), \
                patch.object(model, 'Layer', side_effect=lambda i, ts, stage, ctx, kv: (i, current[-1], stage)):
            cp.cuda.runtime.getDeviceCount.return_value = 2
            dual = model.Target(tensors)
            self.assertEqual(dual.groups, [[(i, i // 32, False) for i in r]
                                           for r in (range(32), range(32, 64))])
            cp.cuda.runtime.getDeviceCount.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'exactly 2'):
                model.Target(tensors)
            single = model.Target(tensors, single_gpu=True)
            self.assertEqual(single.groups, [[(i, 0, i >= 48) for i in range(64)]])

    def test_worker_warms_up_then_resets(self):
        for single in (True, False):
            ready, pending = Future(), Queue()
            args = SimpleNamespace(model=None, single_gpu=single, tp=False, vision=False, context=8192, kv='fp16')
            target = Mock(spec=model.Target, devices=[0] if single else [0, 1])
            target.greedy.side_effect = [9, 10]
            with patch.object(serve, 'inputs', return_value=('tok', {})), \
                    patch.object(serve, 'Target', return_value=target), \
                    patch.object(serve, 'schedule') as schedule, redirect_stdout(StringIO()):
                serve.run_engine(args, pending, ready)
            self.assertEqual(target.method_calls, [call.greedy(0, [1] * 128, 'prefill'),
                                                   call.greedy(0, [9], 'decode'), call.reset(0)])
            self.assertEqual(ready.result()['profile'], 'qwen38-single' if single else 'qwen38')
            schedule.assert_called_once_with(target, 'tok', {248044, 248046}, pending, vision=None)

    def test_image_positions_across_chunks(self):
        import numpy as np
        first = 127
        grid = model.image_positions(0, 512, first)
        self.assertEqual(grid.dtype, np.int32)
        self.assertTrue(grid.flags.c_contiguous)
        self.assertEqual(grid[first - 1].tolist(), [126] * 3)
        self.assertEqual(grid[first].tolist(), [127] * 3)
        self.assertEqual(grid[first + 1].tolist(), [127, 127, 128])
        self.assertEqual(grid[first + 16].tolist(), [127, 128, 127])
        self.assertEqual(grid[first + 255].tolist(), [127, 142, 142])
        self.assertEqual(grid[first + 256].tolist(), [143] * 3)
        np.testing.assert_array_equal(grid, np.concatenate([model.image_positions(i, 128, first)
                                                            for i in range(0, 512, 128)]))

    def test_warmup_failure_does_not_publish_readiness(self):
        ready = Future()
        with patch.object(serve, 'inputs', return_value=('tok', {})), \
                patch.object(serve, 'Target') as factory, patch.object(serve, 'schedule') as schedule:
            factory.return_value.greedy.side_effect = [1, FloatingPointError()]
            with self.assertRaises(FloatingPointError):
                serve.run_engine(SimpleNamespace(model=None, single_gpu=False, tp=False, vision=False,
                                                 context=8192, kv='fp16'), Queue(), ready)
            self.assertIsInstance(ready.exception(), FloatingPointError)
            schedule.assert_not_called()

    @unittest.skipUnless(os.environ.get('MNEME_Q38_TEST') in ('qwen38', 'qwen38-single', 'qwen38-tp'),
                         'full model requires explicit profile and exclusive GPUs')
    def test_full_checkpoint(self):
        tok, tensors = model.inputs(ROOT / 'work/qwen38')
        if os.environ['MNEME_Q38_TEST'] == 'qwen38-tp':
            from q38_tp import TPTarget
            target = TPTarget(tensors)
        else:
            target = model.Target(tensors, single_gpu=os.environ['MNEME_Q38_TEST'] == 'qwen38-single')
        ids = encode_chat(tok, [{'role': 'user', 'content': 'Compute 17 + 25. Give only the final number.'}],
                          model=model.MODEL)
        chains = []
        for _ in range(2):
            chain = [target.greedy(0, ids, 'prefill')]
            while chain[-1] not in model.EOS and len(chain) < 8:
                chain.append(target.greedy(0, chain[-1:], 'decode'))
            self.assertIn(chain[-1], model.EOS)
            self.assertEqual(tok.decode(chain).strip(), '42')
            target.reset(0)
            chains.append(chain)
        self.assertEqual(chains[0], chains[1])


if __name__ == '__main__':
    unittest.main()
