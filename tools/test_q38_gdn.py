# SPDX-License-Identifier: Apache-2.0
"""Compare long GDN prefill to the original FP32 CuPy kernels on CUDA."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import cupy as cp
    import numpy as np
except (ImportError, OSError) as exc:
    SKIP = str(exc)
else:
    SKIP = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
    import q38_attn
    import q38_gdn


@unittest.skipIf(SKIP is not None, SKIP or '')
class LongGDNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_prefill_and_continuation(self):
        for shards in (1, 2):
            rng = np.random.default_rng(3800 + shards)

            def rand(*shape):
                return cp.asarray(rng.standard_normal(shape, dtype=np.float32))

            fast, ref = q38_attn.GDN(shards), q38_attn.GDN(shards)
            c, heads = 10240 // shards, 48 // shards
            conv, a, dt, norm = .4*rand(c, 4), -cp.abs(rand(heads)), rand(heads), 1 + .2*rand(128)
            a[0] = 0.  # A long-lived state exposes drift from reordered updates.
            for m in (7, 128, 129, 258, 511, 2048, 1):
                with self.subTest(shards=shards, m=m):
                    qkv, z = rand(m, c), rand(m, heads*128)
                    qkv[:, :128] *= 1.e-4  # exercise the additive L2 epsilon
                    alpha, beta = rand(m, heads), rand(m, heads)
                    alpha[0, 1], alpha[0, 2] = -100., 100.
                    args = qkv, z, alpha, beta, conv, a, dt, norm
                    with patch.object(q38_attn, 'FAST_GDN', False):
                        want = ref.forward(*args)
                    pos = fast.pos
                    if m == 128:
                        got = q38_gdn.forward(fast, *args)
                        self.assertEqual(fast.pos, pos)
                        fast.pos += m
                    else:
                        with patch.object(q38_attn, 'FAST_GDN', True):
                            got = fast.forward(*args)
                    self.assertEqual(fast.pos, ref.pos)
                    self.assertEqual(got.shape, (m, 6144 // shards))
                    self.assertEqual(got.dtype, cp.float32)
                    self.assertTrue(got.flags.c_contiguous)
                    cp.testing.assert_array_equal(fast.history, ref.history)
                    cp.testing.assert_allclose(fast.state, ref.state, atol=2e-6, rtol=2e-5)
                    cp.testing.assert_allclose(got, want, atol=3e-5, rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
