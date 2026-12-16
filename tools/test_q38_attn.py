# SPDX-License-Identifier: Apache-2.0
"""Compare the Qwen3.8 CuPy attention kernels with independent NumPy equations."""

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


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def rms(x, norm):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6) * norm


def gdn_reference(qkv, z, alpha, beta, conv, a, dt, norm):
    """Full causal convolution, followed by a [K,V] matrix per value head."""
    m = len(qkv)
    padded = np.pad(qkv, ((3, 0), (0, 0))).astype(np.float64)
    x = sum(padded[i:i+m] * conv[:, i] for i in range(4))
    x *= sigmoid(x)
    qk = x[:, :4096].reshape(m, 2, 16, 128)
    qk /= np.sqrt(np.sum(qk**2, axis=-1, keepdims=True) + 1e-6)
    # The GGUF converter tiled the heads: K0..15, K0..15, K0..15.
    q, k = np.tile(qk.transpose(1, 0, 2, 3), (1, 1, 3, 1))
    v = x[:, 4096:].reshape(m, 48, 128)
    decay = np.exp(a * np.logaddexp(0., alpha.astype(np.float64) + dt))
    update = sigmoid(beta.astype(np.float64))
    state = np.zeros((48, 128, 128), dtype=np.float64)
    y = np.empty_like(v)
    for t in range(m):
        state *= decay[t, :, None, None]
        prediction = np.einsum('hk,hkv->hv', k[t], state)
        delta = update[t, :, None] * (v[t] - prediction)
        state += k[t, :, :, None] * delta[:, None, :]
        y[t] = np.einsum('hk,hkv->hv', q[t], state) / np.sqrt(128.)
    out = rms(y, norm).reshape(m, -1) * z * sigmoid(z.astype(np.float64))
    return out, state


def gqa_reference(qg, k, v, q_norm, k_norm, positions=None):
    """Explicit lower-triangular score matrix with only K and V rounded to FP16."""
    m = len(qg)
    coords = np.arange(m)[:, None] if positions is None else np.tile(positions, (1, 11))[:, :32]
    theta = coords[:, None, :] * (1e7 ** (-np.arange(32) / 32.))

    def rope(x):
        pairs = (x[..., :32] + 1j * x[..., 32:64]) * np.exp(1j * theta)
        return np.concatenate((pairs.real, pairs.imag, x[..., 64:]), axis=-1)

    q, gate = np.split(qg.astype(np.float64).reshape(m, 24, 512), 2, axis=-1)
    q = rope(rms(q, q_norm))
    k = rope(rms(k.astype(np.float64).reshape(m, 4, 256), k_norm))
    k = np.repeat(k.astype(np.float16).astype(np.float64), 6, axis=1)
    v = np.repeat(v.reshape(m, 4, 256).astype(np.float16).astype(np.float64), 6, axis=1)
    scores = np.einsum('thd,shd->hts', q, k) / 16.
    scores[:, np.triu_indices(m, 1)[0], np.triu_indices(m, 1)[1]] = -np.inf
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return (np.einsum('hts,shd->thd', weights, v) * sigmoid(gate)).reshape(m, 6144)


@unittest.skipIf(SKIP is not None, SKIP or '')
class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                raise unittest.SkipTest('no CUDA device')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def run_chunks(self, layer, arrays, n_proj, chunks):
        start = 0
        outputs = []
        for m in chunks:
            x = [a[start:start+m] for a in arrays[:n_proj]]
            y = layer.forward(*x, *arrays[n_proj:])
            self.assertEqual(y.shape, (m, 6144 // layer.shards))
            self.assertEqual(y.dtype, cp.float32)
            self.assertTrue(y.flags.c_contiguous)
            outputs.append(y.get())
            start += m
        return np.concatenate(outputs)

    def test_gdn_recurrence_history_and_reset(self):
        rng = np.random.default_rng(38)
        rand = lambda *shape: rng.standard_normal(shape).astype(np.float32)
        m = 9
        args = [rand(m, 10240), rand(m, 6144), rand(m, 48), rand(m, 48),
                rand(10240, 4) * .4, -np.abs(rand(48)), rand(48), 1 + .2*rand(128)]
        args[0][:, :128] *= 1e-4  # Make the additive L2 epsilon observable.
        args[2][1, :2] = [-100., 100.]
        expected, state = gdn_reference(*args)
        gpu = [cp.asarray(a) for a in args]
        layer = q38_attn.GDN()
        for chunks in ([m], [1, 2, 5, 1]):
            got = self.run_chunks(layer, gpu, 4, chunks)
            np.testing.assert_allclose(got, expected, atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(layer.state.get(), state.transpose(0, 2, 1),
                                       atol=2e-6, rtol=2e-5)
            np.testing.assert_array_equal(layer.history.get(), args[0][-3:])
            layer.reset()

        for rank in range(2):
            # Split every [16] tile independently: Q, K, V0, V1, V2.
            start = 8 * rank
            tiled = np.arange(48).reshape(3, 16)[:, start:start+8].ravel()
            qkv = np.arange(10240).reshape(5, 16, 128)[:, start:start+8].ravel()
            v = np.arange(6144).reshape(48, 128)[tiled].ravel()
            local = [cp.ascontiguousarray(x) for x in
                     (gpu[0][:, qkv], gpu[1][:, v], gpu[2][:, tiled], gpu[3][:, tiled],
                      gpu[4][qkv], gpu[5][tiled], gpu[6][tiled], gpu[7])]
            layer = q38_attn.GDN(shards=2)
            got = self.run_chunks(layer, local, 4, [2, 6, 1])
            np.testing.assert_allclose(got, expected[:, v], atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(layer.state.get(), state[tiled].transpose(0, 2, 1),
                                       atol=2e-6, rtol=2e-5)
            np.testing.assert_array_equal(layer.history.get(), args[0][-3:, qkv])
            self.assertEqual(layer.pos, m)
            self.assertEqual(layer.cache_bytes, (24*128*128 + 3*5120)*4)
            layer.reset()
            self.assertEqual(layer.pos, 0)

    def test_gqa_rope_cache_and_reset(self):
        rng = np.random.default_rng(27)
        rand = lambda *shape: rng.standard_normal(shape).astype(np.float32)
        m = 25
        args = [rand(m, 12288), rand(m, 1024), rand(m, 1024),
                1 + .2*rand(256), 1 + .2*rand(256)]
        expected = gqa_reference(*args)
        gpu = [cp.asarray(a) for a in args]
        layer = q38_attn.GQA(m)
        for chunks in ([m], [1, 2, 8, 13, 1]):
            got = self.run_chunks(layer, gpu, 3, chunks)
            # FP32 vs FP64 normalization may straddle an FP16 rounding boundary.
            np.testing.assert_allclose(got, expected, atol=2e-4, rtol=1e-4)
            self.assertEqual(layer.pos, m)
            self.assertEqual(layer.k_cache.dtype, cp.float16)
            self.assertEqual(layer.v_cache.dtype, cp.float16)
            with self.assertRaises(ValueError):
                layer.forward(*gpu)
            self.assertEqual(layer.pos, m)
            layer.reset()

    def test_gqa_mrope_shards_and_windows(self):
        rng = np.random.default_rng(123)
        m = 37
        rand = lambda *shape: rng.standard_normal(shape).astype(np.float32)
        args = [rand(m, 12288), rand(m, 1024), rand(m, 1024),
                1 + .2*rand(256), 1 + .2*rand(256)]
        coords = rng.integers(0, 200, size=(m, 3), dtype=np.int32)
        coords[:4] = np.arange(4)[:, None]
        coords[-1] = 91  # generated token after image axes have diverged
        expected = gqa_reference(*args, coords)
        for shards, rank in ((1, 0), (2, 0), (2, 1)):
            qg, k, v = [cp.asarray(np.ascontiguousarray(np.split(x, shards, axis=1)[rank]))
                        for x in args[:3]]
            norms = tuple(cp.asarray(x) for x in args[3:])
            pos = cp.asarray(coords)
            layer = q38_attn.GQA(m, shards=shards)
            self.assertIsInstance(layer.cache_bytes, int)
            self.assertEqual(layer.cache_bytes, m * 4096 // shards)
            results = []
            for a, b in ((0, 4), (4, m-1), (m-1, m)):
                results.append(layer.forward(qg[a:b], k[a:b], v[a:b], *norms,
                                             positions=pos[a:b] if a else None))
            self.assertEqual(layer.pos, m)
            want = np.split(expected, shards, axis=1)[rank]
            np.testing.assert_allclose(cp.concatenate(results).get(), want, atol=2e-4, rtol=1e-4)

            # Reuse only short windows with distinct text and physical offsets.
            kc = cp.empty_like(layer.k_cache)
            vc = cp.empty_like(kc)
            q38_attn.gqa_prepare(qg[:4], k[:4], v[:4], *norms, kc, vc, 0)
            q = q38_attn.gqa_prepare(qg[4:], k[4:], v[4:], *norms, kc, vc, 4, pos[4:], cache_pos=0)
            np.testing.assert_array_equal(kc[:-4].get(), layer.k_cache[4:].get())
            for splits in (1, 7, 128):
                rows = (m-4) * (24 // shards)
                partial = cp.empty((rows, splits, 256), dtype=cp.float32)
                stats = cp.empty((rows, splits, 2), dtype=cp.float32)
                q38_attn.gqa_scan(q, layer.k_cache[:4], layer.v_cache[:4], 3, partial, stats)
                q38_attn.gqa_scan(q, kc[:-4], vc[:-4], 0, partial, stats, resume=True)
                got = q38_attn.gqa_finish(partial, stats, qg[4:]).get()
                np.testing.assert_allclose(got, want[4:], atol=2e-4, rtol=1e-4)
            layer.reset()
            self.assertEqual(layer.pos, 0)
            for bad, exc in ((coords, TypeError), (pos.astype(cp.int64), TypeError),
                             (pos.T, ValueError), (pos[:, ::-1], ValueError)):
                with self.assertRaises(exc):
                    layer.forward(qg, k, v, *norms, positions=bad)
                self.assertEqual(layer.pos, 0)

    def test_gqa_prefill_matches_short_query_scans(self):
        # Compare per-partition FP32 results, before gate/normalization. Both
        # windows exercise multi-head reuse; only the second is causal.
        rng = np.random.default_rng(84)
        m, n = 128, 1024
        for shards in (1, 2):
            heads = 24 // shards
            q = cp.asarray(rng.standard_normal((m, heads * 256), dtype=np.float32))
            k, v = (cp.asarray(rng.standard_normal((n, heads // 6, 256)).astype(np.float16))
                    for _ in range(2))
            for splits in (1, 2):
                partial = cp.empty((m*heads, splits, 256), dtype=cp.float32)
                stats = cp.empty((m*heads, splits, 2), dtype=cp.float32)
                ref, ref_stats = cp.empty_like(partial), cp.empty_like(stats)
                for a, b in ((0, n//2), (n//2, n)):
                    pos = n - m - a
                    q38_attn.gqa_scan(q, k[a:b], v[a:b], pos, partial, stats, resume=a != 0)
                    for i in range(0, m, 8):
                        rows = slice(i*heads, (i+8)*heads)
                        q38_attn.gqa_scan(q[i:i+8], k[a:b], v[a:b], pos+i, ref[rows],
                                          ref_stats[rows], resume=a != 0)
                    np.testing.assert_array_equal(partial.get(), ref.get())
                    np.testing.assert_array_equal(stats.get(), ref_stats.get())

    def test_gqa_8192_last_position(self):
        # Seed a known prefix so testing 128-way split/merge is linear, not quadratic.
        layer = q38_attn.GQA(8192)
        layer.k_cache.fill(0)
        layer.v_cache.fill(0)
        layer.pos = 8191
        # Put a dominant score in the last warp of partitions, outside RoPE.
        layer.k_cache[127, :, 128] = 12
        layer.v_cache[127] = 1
        qg = cp.zeros((1, 12288), dtype=cp.float32)
        qg[:, 128::512] = 16
        kv = cp.zeros((1, 1024), dtype=cp.float32)
        norm = cp.ones(256, dtype=cp.float32)
        got = layer.forward(qg, kv, kv, norm, norm).get()
        expected = .5 / (1 + 8191 * np.exp(-12 / np.sqrt(1 + 1e-6)))
        np.testing.assert_allclose(got, expected, atol=2e-6)
        self.assertEqual(layer.pos, 8192)

    def test_max_chunk_and_input_checks(self):
        def ones(*shape):
            return cp.ones(shape, dtype=cp.float32)

        m = 128
        for shards in (0, 3):
            with self.assertRaises(ValueError):
                q38_attn.GQA(m, shards=shards)
            with self.assertRaises(ValueError):
                q38_attn.GDN(shards=shards)
        layer = q38_attn.GQA(m)
        qg, kv, norm = ones(m, 12288), ones(m, 1024), ones(256)
        with self.assertRaises(TypeError):
            layer.forward(qg, kv.astype(cp.float16), kv, norm, norm)
        with self.assertRaises(ValueError):
            layer.forward(qg, kv[:, ::-1], kv, norm, norm)
        got = layer.forward(qg, kv, kv, norm, norm).get()
        np.testing.assert_allclose(got, sigmoid(1.), atol=2e-6)
        gdn = q38_attn.GDN()
        args = [ones(m, 10240), ones(m, 6144), ones(m, 48), ones(m, 48),
                ones(10240, 4), -ones(48), ones(48), ones(128)]
        with self.assertRaises(ValueError):
            gdn.forward(*args[:4], ones(4, 10240), *args[5:])
        whole = self.run_chunks(gdn, args, 4, [m])
        gdn.reset()
        split = self.run_chunks(gdn, args, 4, [1, 127])
        np.testing.assert_allclose(whole, split, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
