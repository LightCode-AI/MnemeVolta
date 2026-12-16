# SPDX-License-Identifier: Apache-2.0
"""Model-free checks for the opt-in Seal4 bulk-prefix/scan handoff."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import cupy as cp
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    import q38_bulk
    import q38_seal


@unittest.skipIf(SKIP is not None, SKIP or '')
class SealBulkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_boundary_random_and_short_fallback(self):
        # The 128-row append starts just before position 384 (first query with
        # sealed KV) and ends just before another 16-row band boundary.
        rng = np.random.default_rng(381)
        rand = lambda shape: cp.asarray(rng.standard_normal(shape, dtype=np.float32))
        chunks = (128, 128, 127, 128, 1, 17)
        n, kv = sum(chunks), 4
        with cp.cuda.Stream(non_blocking=True):
            qg, k, v = (rand((n, kv * width)) for width in (3072, 256, 256))
            norms = (1 + rand((256,))*.1, 1 + rand((256,))*.1)
            layers = [q38_seal.SealGQA(n, 1) for _ in range(2)]
            with patch.object(q38_seal, '_SUFFIX_REUSE', True):
                for size in chunks:
                    pos = layers[0].pos
                    rows = slice(pos, pos + size)
                    args = (qg[rows], k[rows], v[rows], *norms)
                    with patch.object(q38_seal, '_BULK', False):
                        want = layers[0].forward(*args).get()
                    with patch.object(q38_seal, '_BULK', True), patch.object(
                            q38_bulk, '_prefix', wraps=q38_bulk._prefix) as prefix:
                        got = layers[1].forward(*args).get()
                    self.assertEqual(prefix.call_count, int(pos == 383))
                    if pos == 383:
                        self.assertEqual(prefix.call_args.args[1], 128)
                        np.testing.assert_allclose(got, want, atol=3e-4, rtol=2e-3)
                        self.assertLess(np.linalg.norm(got - want) / np.linalg.norm(want), 8e-4)
                    else:
                        np.testing.assert_array_equal(got, want)

    def test_ancient_keys_and_exact_suffix_dispatch(self):
        pos, m, kv = 8499, 128, 2  # 2 full prefix tiles + ragged tail
        context = pos + m
        common = q38_seal._boundary(pos)
        with cp.cuda.Stream(non_blocking=True):
            layer = q38_seal.SealGQA(context, 2)
            qg = cp.zeros((m, kv * 3072), cp.float32)
            k = cp.zeros((m, kv * 256), cp.float32)
            norm = cp.ones(256, cp.float32)
            increments = np.arange(1, m+1, dtype=np.float32) / 16
            v = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(increments)[:, None], k.shape))
            # Give each prefix tile a nonzero decoded V block, including
            # keys many ring lengths old. Zero K and Q make scores uniform.
            blocks = (144, 4112, 8192)
            scales = np.array([[1, 2], [3, 4], [5, 6]], np.float16)
            signs = q38_seal._tables()[1].get()[:, 0]
            dc = (-8 * np.sqrt(128.) * scales.astype(np.float64)).astype(np.float16)
            total = np.broadcast_to((7 + np.cumsum(increments))[:, None, None, None],
                                    (m, kv, 6, 256)).copy().astype(np.float64)
            total[..., ::128] += 16 * dc.sum(axis=0, dtype=np.float64)[None, :, None, None] * signs
            analytic = total / (2 * (pos + np.arange(1, m+1))[:, None, None, None])

            def run(bulk, reuse):
                for a in (layer._codes, layer._scales, layer._means, layer._raw):
                    a.fill(0)
                for block, scale in zip(blocks, scales):
                    i = block // 16 * kv
                    layer._means[1, i:i+kv, 64:] = cp.asarray(scale[:, None])
                layer._raw[1, 128+(pos-1-128) % 384] = 7
                layer.pos = pos
                with patch.object(q38_seal, '_BULK', bulk), patch.object(q38_seal, '_SUFFIX_FUSED', False), patch.object(
                        q38_seal, '_SUFFIX_REUSE', reuse), patch.object(
                        layer, '_gather', wraps=layer._gather) as gather, patch.object(
                        q38_attn, 'gqa_scan', wraps=q38_attn.gqa_scan) as scan:
                    got = layer.forward(qg, k, v, norm, norm).get().reshape(m, kv, 6, 256)
                windows = [(a, b, c, len(buf[0])) for a, b, c, buf in
                           [call.args for call in gather.call_args_list]]
                scans = [(len(q), len(keys), p, call.kwargs['resume'])
                         for call in scan.call_args_list for q, keys, _, p, *_ in [call.args]]
                self.assertEqual(layer.pos, context)
                return got, windows, scans

            for reuse in (False, True):
                with self.subTest(suffix_reuse=reuse), patch.object(q38_bulk, 'FULL_SOFTMAX', True):
                    want, base_windows, base_scans = run(False, reuse)
                    got, windows, scans = run(True, reuse)
                    self.assertEqual([(a, b, c) for a, b, c, _ in windows[:3]],
                                     [(0, 4096, common), (4096, 8192, common), (8192, common, common)])
                    self.assertTrue(all(capacity <= 4096 for *_, capacity in windows))
                    self.assertEqual([(a, b, c) for a, b, c, _ in windows[3:]],
                                     [(a, b, c) for a, b, c, _ in base_windows[2:]])
                    self.assertEqual(scans, base_scans[2:])
                    self.assertTrue(all(resume for _, _, _, resume in scans))
                    np.testing.assert_allclose(want, analytic, atol=1e-6, rtol=3e-6)
                    np.testing.assert_allclose(got, want, atol=1e-6, rtol=3e-6)

    def test_prefix_running_peak_then_suffix(self):
        # New maximum in tile two, then a later maximum in the causal scan.
        # The first tile is still relevant despite extreme absolute logits.
        m, kv, length = 128, 2, 4097
        with cp.cuda.Stream(non_blocking=True):
            q = cp.zeros((m, kv * 1536), cp.float32)
            q[:, ::256] = 16
            qg = cp.zeros((m, kv * 3072), cp.float32)
            k = cp.zeros((length + m, kv, 256), cp.float16)
            v = cp.zeros_like(k)
            loc = np.array([3, 4096, length + 7, length + 61])
            scores, values = np.array([92., 94., 96., 97.]), np.array([-3., 2., -1., 4.])
            for i, score, value in zip(loc, scores, values):
                k[int(i), :, 0] = score
                v[int(i)] = value
            partial = cp.empty((m * kv * 6, 1, 256), cp.float32)
            stats = cp.empty((m * kv * 6, 1, 2), cp.float32)
            q38_bulk._prefix(q, length, lambda a, b: (k[a:b], v[a:b]), partial, stats)
            q38_attn.gqa_scan(q, k[length:], v[length:], 0, partial, stats, resume=True)
            got = q38_attn.gqa_finish(partial, stats, qg).get()
            p = np.exp(scores - scores.max()) * (loc <= length + np.arange(m)[:, None])
            expected = .5 * (p @ values) / p.sum(axis=1)
            np.testing.assert_allclose(got, np.broadcast_to(expected[:, None], got.shape), atol=5e-4)


if __name__ == '__main__':
    unittest.main()
