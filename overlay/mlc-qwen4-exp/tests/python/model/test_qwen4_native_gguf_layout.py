"""CPU tests for block preservation, TP2 row/column ordering and rank caches."""

import hashlib
import importlib.util
import io
import json
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "qwen4_native_pack_test", ROOT / "scripts/qwen4_native_gguf_pack.py"
)
pack = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pack)
adapter = pack._load(pack._MODEL_DIR / "qwen4_gguf.py")
native = pack._load(pack._MODEL_DIR / "qwen4_native_gguf_layout.py")


def tensor(name, shape, kind, seed=0):
    width, nbytes = native.BLOCKS[kind]
    data = np.random.default_rng(seed).integers(
        0, 256, size=(*shape[:-1], shape[-1] // width, nbytes), dtype=np.uint8
    )
    return SimpleNamespace(name=name, shape=shape[::-1], tensor_type=kind, data=data)


class MemoryPath:
    """The raw-cache and hash helpers need only small binary in-memory files."""

    def __init__(self, name, files):
        self.name = name
        self.files = files

    def __truediv__(self, name):
        return MemoryPath(self.name + "/" + name, self.files)

    def mkdir(self):
        pass

    def read_bytes(self):
        return self.files[self.name]

    def read_text(self, *, encoding):
        return self.read_bytes().decode(encoding)

    def open(self, mode, *, encoding=None, newline=None):
        if mode == "rb":
            return io.BytesIO(self.read_bytes())
        if mode not in ("x", "xb") or self.name in self.files:
            raise ValueError(f"Test path already exists or invalid mode: {self.name}, {mode}")
        path = self

        class BinaryWriter(io.BytesIO):
            def close(self):
                if not self.closed:
                    path.files[path.name] = self.getvalue()
                    super().close()

        stream = BinaryWriter()
        return io.TextIOWrapper(stream, encoding=encoding, newline=newline) if mode == "x" else stream


class NativeLayoutTest(unittest.TestCase):
    def test_mixed_gate_up_rows_are_bit_exact_for_both_ranks(self):
        cfg = {"moe_intermediate_size": 4}
        tensors = {"gate": tensor("gate", (2, 4, 512), 12), "up": tensor("up", (2, 4, 512), 13, 1)}
        entry = adapter.Parameter("model.layers.0.mlp.moe_gate_up_proj.weight", (2, 8, 512),
                                  ("gate", "up"), lambda g, u: np.concatenate((g, u), axis=1))
        for rank in range(2):
            with self.subTest(rank=rank):
                start = 2 * rank
                expect = [(kind, t.data[e, i].ravel())
                          for e in range(2) for t, kind in zip(tensors.values(), (12, 13))
                          for i in range(start, start + 2)]
                recipe = native.rank_packing(adapter, entry, tensors, cfg, rank, 2)
                self.assertEqual(recipe.shape, (2, 4, 512))
                size = recipe.bytes_used + 16
                data, rows, cols = native.pack_parameter(adapter, entry, tensors, cfg, rank, 2, size, slab_rows=1)
                self.assertEqual(rows.dtype, np.int32)
                self.assertEqual(data.dtype, np.uint8)
                self.assertEqual(cols.dtype, np.int32)
                self.assertTrue(np.all(data[-16:] == 0))
                np.testing.assert_array_equal(cols, np.arange(512))
                for (offset, tp), (kind, original) in zip(rows, expect, strict=True):
                    self.assertEqual(tp, kind)
                    np.testing.assert_array_equal(data[offset:offset + original.size], original)

    def test_gdn_out_gather_and_columns_keep_original_blocks(self):
        # Eight K heads and three interleaved V heads/K. Each 256-value Q4_K
        # block spans two 128-wide V heads, but both heads stay on one TP rank.
        cfg = {"linear_num_key_heads": 8, "linear_num_value_heads": 24, "linear_value_head_dim": 128}
        source = tensor("out", (2, 3072), 12)
        entry = adapter.Parameter("model.layers.0.linear_attn.out_proj.weight", (2, 3072), ("out",),
                                  lambda x: adapter._ungroup_v(x, 8, 24, 128, axis=1))
        for rank in range(2):
            with self.subTest(rank=rank):
                recipe = native.rank_packing(adapter, entry, {"out": source}, cfg, rank, 2)
                packed, rows, cols = native.pack_parameter(
                    adapter, entry, {"out": source}, cfg, rank, 2, recipe.bytes_used, slab_rows=1
                )
                local = 4 * rank
                block_ids = [i + 2 * rank for i in (0, 1, 4, 5, 8, 9)]
                semantic = np.array([128 * (v * 8 + k) + i
                                     for k in range(local, local + 4) for v in range(3) for i in range(128)])
                physical = np.array([256 * b + i for b in block_ids for i in range(256)])
                self.assertFalse(np.array_equal(cols, np.arange(1536)))
                np.testing.assert_array_equal(semantic[cols], physical)
                for r, (offset, tp) in enumerate(rows):
                    self.assertEqual(tp, 12)
                    np.testing.assert_array_equal(packed[offset:offset + 864], source.data[r, block_ids].ravel())

    def test_moe_down_selects_whole_input_blocks_per_expert(self):
        source = tensor("down", (2, 3, 512), 14)
        entry = adapter.Parameter("model.layers.0.mlp.moe_down_proj.weight", (2, 3, 512), ("down",), lambda x: x)
        for rank in range(2):
            packed, rows, cols = native.pack_parameter(adapter, entry, {"down": source}, {}, rank, 2, 6 * 210)
            np.testing.assert_array_equal(packed, source.data[:, :, rank, :].ravel())
            np.testing.assert_array_equal(rows[:, 0], np.arange(6) * 210)
            np.testing.assert_array_equal(cols, np.arange(256))
        with self.assertRaisesRegex(ValueError, "crosses a GGML block"):
            native._physical_blocks("test", np.arange(128, 384), 512, 256)

    def test_gdn_mixed_projection_rows_preserve_fused_tp_segments(self):
        cfg = {"linear_num_key_heads": 2, "linear_key_head_dim": 2,
               "linear_num_value_heads": 4, "linear_value_head_dim": 2}
        qkv_z = tensor("qkv_z", (24, 256), 8)
        beta_alpha = tensor("beta_alpha", (8, 256), 30, 1)
        tensors = {t.name: t for t in (qkv_z, beta_alpha)}

        def gdn(a, b):
            v_order = [0, 1, 4, 5, 2, 3, 6, 7]
            return np.concatenate((a[:8], a[8:16][v_order], a[16:][v_order],
                                   b[[4, 6, 5, 7]], b[[0, 2, 1, 3]]))

        entry = adapter.Parameter("model.layers.0.linear_attn.in_proj_qkvzab.weight", (32, 256),
                                  ("qkv_z", "beta_alpha"), gdn)
        sources = [
            [(qkv_z, [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21]), (beta_alpha, [4, 6, 0, 2])],
            [(qkv_z, [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23]), (beta_alpha, [5, 7, 1, 3])],
        ]
        for rank in range(2):
            recipe = native.rank_packing(adapter, entry, tensors, cfg, rank, 2)
            packed, rows, _ = native.pack_parameter(adapter, entry, tensors, cfg, rank, 2, recipe.bytes_used)
            expected = [(t, i) for t, indices in sources[rank] for i in indices]
            for (off, tp), (t, i) in zip(rows, expected, strict=True):
                self.assertEqual(tp, t.tensor_type)
                original = t.data[i].ravel()
                np.testing.assert_array_equal(packed[off:off + original.size], original)

    def test_rejects_wrong_file_type_and_ple_table_format(self):
        class File:
            def __init__(self, idx):
                self.idx = idx

            def resolve(self):
                return self.idx

        p0, p1 = File(0), File(1)
        fields = {"split.count": 2, "split.tensors.count": 2}
        primary = {**fields, "split.no": 0, "general.architecture": adapter.ARCH, "general.file_type": 15}
        first = adapter.Header(primary, [adapter.HeaderTensor("w", (256, 2), 12)])
        last = adapter.Header({**fields, "split.no": 1}, [adapter.HeaderTensor(adapter.PLE_TENSOR, (32, 2), 20)])
        with patch.object(adapter, "read_header", side_effect=lambda p: (first, last)[p.idx]):
            self.assertEqual(native.open_q4_k_m(adapter, [p1, p0], header_only=True),
                             (first, {"w": first.tensors[0]}, (p1, last.tensors[0])))
            first.fields["general.file_type"] = 30
            with self.assertRaisesRegex(ValueError, "file type 15"):
                native.open_q4_k_m(adapter, [p0, p1], header_only=True)
            first.fields["general.file_type"] = 15
            last.tensors[:] = [adapter.HeaderTensor(adapter.PLE_TENSOR, (32, 2), 8)]
            with self.assertRaisesRegex(ValueError, "IQ4_NL"):
                native.open_q4_k_m(adapter, [p0, p1], header_only=True)


class PackCacheTest(unittest.TestCase):
    def test_native_tp2_vocabulary_and_gdn_dtype(self):
        parameters = [adapter.Parameter(n, (8, 256), (n,), lambda x: x) for n in native.VOCAB_WEIGHTS]
        tensors = {p.name: tensor(p.name, p.shape, kind) for p, kind in zip(parameters, (13, 8))}
        with patch.object(adapter, 'build_plan', return_value=parameters):
            plan, layout = native.build_layout(adapter, {}, tensors, 2)
        for rank in (0, 1):
            state = dict(native.iter_tensors(adapter, plan, layout, {}, tensors, rank))
            for p in plan:
                name = p.name.removesuffix('.weight')
                self.assertTrue(layout['modules'][name]['vocab_sharded'])
                self.assertEqual(layout['modules'][name]['shape'], [4, 256])
                src = tensors[p.name].data[rank*4:rank*4+4]
                np.testing.assert_array_equal(state[name+'.packed'], src.ravel())
            self.assertEqual(state['model.embed_tokens.vocab_start'].tolist(), [rank*4])
            totals = native.rank_totals(plan, layout, {}, rank)
            self.assertEqual((totals['ParamSize'], totals['ParamBytes']),
                             (7, sum(v.nbytes for v in state.values())))
        fp = np.array([1.000001, -20.000003], dtype=native.dense_dtype('model.layers.0.linear_attn.A_log'))
        target = MemoryPath('fp32', {})
        pack._write_cache(target, [('A_log', fp)], {'ParamSize': 1, 'ParamBytes': 8})
        self.assertEqual((target / 'params_shard_0.bin').read_bytes(), fp.tobytes())

    def test_rank_cache_round_trip_and_shard_boundaries(self):
        root = MemoryPath("shard-0", {})
        params = [("m.packed", np.arange(6, dtype=np.uint8)),
                  ("m.rows", np.array([[0, 30], [3, 12]], dtype=np.int32)),
                  ("m.columns", np.array([1, 0], dtype=np.int32)),
                  ("norm.weight", np.array([3.5], dtype=np.float16))]
        totals = {"ParamSize": 4, "ParamBytes": 32}
        pack._write_cache(root, iter(params), totals, shard_bytes=14)
        cache = json.loads((root / "tensor-cache.json").read_text(encoding="utf-8"))
        self.assertEqual(cache["metadata"], totals)
        self.assertEqual([f["nbytes"] for f in cache["records"]], [6, 16, 10])
        observed = []
        for group in cache["records"]:
            data = (root / group["dataPath"]).read_bytes()
            self.assertEqual(group["md5sum"], hashlib.md5(data, usedforsecurity=False).hexdigest())
            self.assertEqual(len(data), group["nbytes"])
            for record in group["records"]:
                view = np.frombuffer(data, dtype=record["dtype"], offset=record["byteOffset"],
                                     count=record["nbytes"] // np.dtype(record["dtype"]).itemsize)
                observed.append((record["name"], view.reshape(record["shape"])))
        for (want, expected), (name, got) in zip(params, observed, strict=True):
            self.assertEqual(want, name)
            np.testing.assert_array_equal(got, expected)
        self.assertEqual((root / "params_shard_1.bin").read_bytes(), struct.pack("<iiii", 0, 30, 3, 12))

    def test_rank_totals_include_packed_auxiliary_records_and_dense_fp16(self):
        expert = adapter.Parameter("model.layers.0.mlp.moe_down_proj.weight", (2, 3, 512), ("down",), lambda x: x)
        dense = adapter.Parameter("dense.weight", (4,), ("dense",), lambda x: x)
        layout = {"tensor_parallel_shards": 2, "modules": {expert.name.removesuffix(".weight"): {
            "shape": [2, 3, 256], "packed_bytes": 6 * 210,
        }}}
        for rank in range(2):
            total = native.rank_totals([expert, dense], layout, {}, rank)
            self.assertEqual(total["ParamSize"], 4)
            self.assertEqual(total["ParamBytes"], 6 * 210 + 6 * 8 + 256 * 4 + 4 * 2)

    def test_hash_check_rejects_wrong_or_incomplete_provenance(self):
        digest = hashlib.sha256(b"GGUF").hexdigest()
        files = {"main.gguf": b"GGUF", "SHA256SUMS": f"{digest} *main.gguf\n".encode()}
        path, sums = MemoryPath("main.gguf", files), MemoryPath("SHA256SUMS", files)
        self.assertEqual(pack._source_hashes(sums, [path.name]), {path.name: digest})
        pack._verify_hash(path, digest)
        with self.assertRaisesRegex(ValueError, "exactly the two"):
            pack._source_hashes(sums, [path.name, "ple.gguf"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            pack._verify_hash(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
