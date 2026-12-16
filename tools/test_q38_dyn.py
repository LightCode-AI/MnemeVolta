# SPDX-License-Identifier: Apache-2.0
"""Model-free GPU tests: one captured GQA graph vs eager FP16 KV attention."""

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
    from q38_dyn import DynamicGQA


def inputs(shards, rows=1):
    rng = np.random.default_rng(38)
    rand = lambda *shape: cp.asarray(rng.standard_normal(shape, dtype=np.float32), blocking=True)
    return (rand(rows, 12288 // shards), rand(rows, 1024 // shards), rand(rows, 1024 // shards),
            1 + .2 * rand(256), 1 + .2 * rand(256))


@unittest.skipIf(SKIP is not None, SKIP or '')
class DynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_capture_and_replay(self):
        # Hit the 1->2, 32->33, 64->65, 127->128 split transitions, then
        # recycle the same graph for a new sequence. Seed skipped KV in O(n).
        indices = [0, 1, 7, 8, 9, 15, 16, 30, 87, 255, 256, 257, 511, 512,
                   1015, 1016, 1023, 1024, 8191, 8192, -1, -(2**31), 2**31-1, 0, 1, 2]
        for shards in (1, 2):
            stream = cp.cuda.Stream(non_blocking=True)
            with self.subTest(shards=shards), stream:
                ref = q38_attn.GQA(8192, shards)
                base = q38_attn.GQA(8192, shards)
                rng = np.random.default_rng(27)
                for name in ('k_cache', 'v_cache'):
                    cache = getattr(base, name)
                    cache.set(rng.standard_normal(cache.shape, dtype=np.float32).astype(np.float16))
                    cp.copyto(getattr(ref, name), cache)
                step = cp.full(4, -1, cp.int32)
                dyn = DynamicGQA(base, step)
                qg, k, v, qn, kn = inputs(shards, len(indices))
                args = (qg[:1], k[:1], v[:1], qn, kn)
                warm = dyn.forward(*args)
                self.assertTrue(np.isnan(warm.get()).all())
                self.assertEqual(base.pos, 0)
                stream.begin_capture()
                out = dyn.forward(*args, positions=None)
                graph = stream.end_capture()
                self.assertEqual(out.shape, (1, 6144 // shards))
                self.assertEqual(out.dtype, cp.float32)
                self.assertEqual(out.data.ptr, warm.data.ptr)

                for i, p in enumerate(indices):
                    if i and p == 0:
                        base.reset()
                        ref.reset()
                        # Detect an erroneous merge of padded or stale splits.
                        for scratch in dyn._work[1:3]:
                            scratch.fill(cp.nan)
                    if i:
                        for x in (qg, k, v):
                            cp.copyto(x[:1], x[i:i+1])
                    # Text, distinct axes inside an image, and text after it
                    # (all axes resume 240 places behind the cache offset).
                    coords = (p, p, p)
                    if 16 <= p < 272:
                        coords = (16, 16 + (p-16)//16, 16 + (p-16)%16)
                    elif 272 <= p < base.context:
                        coords = (p-240,) * 3
                    step.set(np.array([p, *coords], np.int32))
                    if not 0 <= p < base.context:
                        graph.launch(stream)
                        self.assertTrue(np.isnan(out.get()).all())
                        for name in ('k_cache', 'v_cache'):
                            actual, wanted = getattr(base, name), getattr(ref, name)
                            self.assertTrue(bool(cp.array_equal(actual.view(cp.uint16), wanted.view(cp.uint16))))
                        continue
                    ref.pos = base.pos = p
                    axes = step[1:].reshape(1, 3) if p >= 16 else None
                    expected = ref.forward(*args, positions=axes)
                    graph.launch(stream)
                    self.assertEqual(base.pos, p)
                    np.testing.assert_array_equal(out.get().view(np.uint32), expected.get().view(np.uint32),
                                                  err_msg=f'shards={shards}, pos={p}')
                    base.pos = p + 1  # Graph owner commits cursor outside capture.
                for name in ('k_cache', 'v_cache'):
                    actual, expected = getattr(base, name), getattr(ref, name)
                    self.assertTrue(bool(cp.array_equal(actual.view(cp.uint16), expected.view(cp.uint16))))

    def test_shared_scratch_and_eager_handoff(self):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            layers = [q38_attn.GQA(32, 2) for _ in range(2)]
            refs = [q38_attn.GQA(32, 2) for _ in range(2)]
            step = cp.full(4, -1, cp.int32)
            first = DynamicGQA(layers[0], step)
            second = DynamicGQA(layers[1], step, shared=first)
            qg, k, v, qn, kn = inputs(2, 16)

            def run(a, b, rows):
                hidden = a.forward(qg[:rows], k[:rows], v[:rows], qn, kn)
                key = hidden[:, :512].copy() if rows > 1 else hidden.ravel()[:512].reshape(1, 512)
                return b.forward(qg[:rows], key, v[:rows], qn, kn)

            run(first, second, 1)
            stream.synchronize()
            stream.begin_capture()
            out = run(first, second, 1)
            graph = stream.end_capture()
            for prefix in (16, 4):
                for layer in layers + refs:
                    layer.reset()
                run(*layers, prefix)
                run(*refs, prefix)
                for p in range(prefix, 32):
                    step.fill(p)
                    graph.launch(stream)
                    expected = run(*refs, 1)
                    np.testing.assert_array_equal(out.get(), expected.get())
                    for layer in layers:
                        self.assertEqual(layer.pos, p)
                        layer.pos += 1

    def test_input_checks(self):
        base = q38_attn.GQA(8, 2)
        step = cp.zeros(4, cp.int32)
        for invalid in (np.zeros(4, np.int32), step.astype(cp.int64), step[:3], step[::-1]):
            with self.assertRaises((ValueError, TypeError)):
                DynamicGQA(base, invalid)
        with self.assertRaises(TypeError):
            DynamicGQA(object(), step)
        dyn = DynamicGQA(base, step)
        with self.assertRaises(ValueError):
            DynamicGQA(q38_attn.GQA(8), step, shared=dyn)
        with self.assertRaises(ValueError):
            dyn.forward(*inputs(2, 2))
        with self.assertRaises(ValueError):
            dyn.forward(*inputs(2), positions=step[1:].reshape(1, 3))
        self.assertEqual(base.pos, 0)


if __name__ == '__main__':
    unittest.main()
