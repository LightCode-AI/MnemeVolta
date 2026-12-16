# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free joint TP2 prefill versus independent eager TP2 pipelines."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))


def _packed(rng, n, k, scale=.0001):
    data = rng.integers(0, 256, (n, k // 32, 34), dtype=np.uint8)
    data[:, :, :2] = np.array([scale], np.float16).view(np.uint8)
    return data.reshape(n, -1)


def _target(rng):
    # Full TP2 Q/K/V and residual dimensions, but just one recurrent and one
    # full-attention layer, small FFNs, and tied embeddings with a known margin.
    from q38_tp import TPTarget, _Layer
    from q38_exchange import Link
    from q38_pipe import Buffers

    t = TPTarget.__new__(TPTarget)
    t.chunk, t.tile, t.context, t.position = 2048, 512, 8192, 0
    t.retain_hidden = t.prefill_reuse = t.use_graph = True
    t.lookahead, t.image, t.decode_graph = False, None, None
    t.groups, t.buffers, t.links, t.norms, t.heads = [], [], [], [], []
    t.devices = [cp.cuda.Device(i) for i in range(2)]
    t.active_vocab = 62
    table = _packed(rng, 64, 5120, .01)
    t.embedding = table, 8

    def matrix(n, k):
        return cp.asarray(_packed(rng, n, k), blocking=True), 8

    for r, device in enumerate(t.devices):
        with device:
            t.links.append(Link(t.chunk))
            t.buffers.append(Buffers(t.chunk, t.tile))
            t.norms.append(cp.ones(5120, cp.float32))
            t.heads.append((cp.asarray(table[r*32:(r+1)*32], blocking=True), 8))
            layers = []
            for full in (False, True):
                layer = _Layer.__new__(_Layer)
                layer.full, layer.fused = full, True
                w = layer.params = {
                    'attn_norm.weight': cp.ones(5120, cp.float32),
                    'post_attention_norm.weight': cp.ones(5120, cp.float32),
                    'ffn_gate.weight': matrix(512, 5120), 'ffn_up.weight': matrix(512, 5120),
                    'ffn_down.weight': matrix(5120, 512),
                }
                if full:
                    layer.attention = attn.GQA(t.context, shards=2)
                    w.update({
                        'attn_q.weight': matrix(6144, 5120), 'attn_k.weight': matrix(512, 5120),
                        'attn_v.weight': matrix(512, 5120), 'attn_output.weight': matrix(5120, 3072),
                        'attn_q_norm.weight': cp.ones(256, cp.float32),
                        'attn_k_norm.weight': cp.ones(256, cp.float32),
                    })
                else:
                    layer.attention = attn.GDN(shards=2)
                    w.update({
                        'attn_qkv.weight': matrix(5120, 5120), 'attn_gate.weight': matrix(3072, 5120),
                        'ssm_alpha.weight': matrix(24, 5120), 'ssm_beta.weight': matrix(24, 5120),
                        'ssm_out.weight': matrix(5120, 3072),
                        'ssm_conv1d.weight': cp.asarray(.4 * rng.standard_normal((5120, 4), dtype=np.float32)),
                        'ssm_a': cp.full(24, -.1, cp.float32), 'ssm_dt.bias': cp.zeros(24, cp.float32),
                        'ssm_norm.weight': cp.ones(128, cp.float32),
                    })
                layers.append(layer)
            t.groups.append(layers)
    return t


class PairPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, np, attn, pair, quant
        try:
            import cupy as cp
            import numpy as np
        except (ImportError, OSError) as exc:
            raise unittest.SkipTest(str(exc)) from exc
        try:
            if cp.cuda.runtime.getDeviceCount() != 2:
                raise unittest.SkipTest('Requires two visible GPUs')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        import q38_attn as attn
        import q38_pair_pp as pair
        import q38_quant as quant

    def _close(self, got, ref):
        a, b = got.astype(cp.float32), ref.astype(cp.float32)
        self.assertLess(float(cp.linalg.norm(a - b) / cp.linalg.norm(b)), 2.e-3)

    def test_bounded_workspace_preserves_independent_gemm_shape(self):
        rng = np.random.default_rng(387)
        x = cp.asarray(rng.standard_normal((1024, 512), dtype=np.float32).astype(np.float16))
        w = cp.asarray(_packed(rng, 1024, 512))
        with (patch.object(pair.pp, '_SCRATCH_BYTES', 128 * 512 * 2),
              patch.object(pair.pp, 'OVERLAP', False)):
            expected = cp.concatenate([pair.pp.linear(a.astype(cp.float32), w, 8)
                                       for a in (x[:512], x[512:])])
            with patch.object(pair.pp, 'linear', wraps=pair.pp.linear) as linear:
                actual = pair._Project()(x, (w, 8))
                self.assertEqual([len(c.args[0]) for c in linear.call_args_list], [512, 512])
            cp.testing.assert_array_equal(actual.view(cp.uint32), expected.view(cp.uint32))

    def test_independent_states_and_hidden_chunks(self):
        from q38_pair import _new_slot
        rng = np.random.default_rng(3812)
        first = _target(rng)
        slots = first, _new_slot(first)
        refs = _new_slot(first), _new_slot(first)
        for a, b in zip(first.buffers, slots[1].buffers, strict=True):
            self.assertIs(a.read, b.read)
            self.assertIs(a.write, b.write)
            self.assertNotEqual(a.host.ptr, b.host.ptr)
            for field in ('tx', 'rx'):
                self.assertNotEqual(getattr(a, field).data.ptr, getattr(b, field).data.ptr)
            for field in ('packed', 'ready', 'received'):
                self.assertIsNot(getattr(a, field)[0], getattr(b, field)[0])
        for bad in ([], [-1], [62], [1] * 2049):
            with self.assertRaises(ValueError):
                pair.prefill_pair(*slots, [3], bad)
        with self.assertRaises(ValueError):
            pair.prefill_pair(first, first, [0], [2])
        self.assertEqual([t.position for t in slots], [0, 0])

        with (patch.object(quant, 'FAST_PP', True), patch.object(attn, 'FAST_GDN', True),
              patch.object(attn, 'BULK_GQA', True)):
            # Both DMA schedules, ragged and grouped tiles and a one-token tail.
            for m0, m1, rows, early in ((1, 9, 512, False), (2048, 2048, 512, True),
                                        (513, 513, 512, True), (2048, 2048, 1024, True),
                                        (512, 512, 512, False), (1, 1, 512, False)):
                with (self.subTest(m0=m0, m1=m1, rows=rows, early=early),
                      patch.object(pair, '_ROWS', rows), patch.object(pair, '_EARLY_SEND', early)):
                    ids = (rng.integers(0, 31, m0).tolist(), rng.integers(31, 62, m1).tolist())
                    want = tuple(t.greedy(0, x, 'prefill') for t, x in zip(refs, ids))
                    got = pair.prefill_pair(*slots, *ids)
                    self.assertEqual(got, want)
                    self.assertTrue(all(type(i) is int for i in got))
                    for t, ref, x in zip(slots, refs, ids):
                        self.assertEqual(t.position, ref.position)
                        self.assertEqual(t.last_hidden.device.id, 0)
                        self.assertEqual(t.last_hidden.dtype, cp.float32)
                        self.assertEqual(t.last_hidden.shape, (len(x), 5120))
                        self.assertTrue(t.last_hidden.flags.c_contiguous)
                        with t.devices[0]:
                            self._close(t.last_hidden, ref.last_hidden)
                        for device, group, expected in zip(t.devices, t.groups, ref.groups):
                            with device:
                                for layer, baseline in zip(group, expected):
                                    a, b = layer.attention, baseline.attention
                                    self.assertEqual(a.pos, t.position)
                                    if layer.full:
                                        self._close(a.k_cache[:a.pos], b.k_cache[:b.pos])
                                        self._close(a.v_cache[:a.pos], b.v_cache[:b.pos])
                                    else:
                                        self._close(a.state, b.state)
                                        self._close(a.history, b.history)


if __name__ == '__main__':
    unittest.main()
