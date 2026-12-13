"""CPU-only tests for the Qwen4Exp GGUF adapter; TVM is not needed."""

import importlib.util
import io
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

_PATH = Path(__file__).resolve().parents[3] / "python/mlc_llm/model/qwen4_moe/qwen4_gguf.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_gguf_fixture", _PATH)
gguf = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gguf
_SPEC.loader.exec_module(gguf)


def fixture(split_weights=False):
    config = {
        "hidden_size": 4, "vocab_size": 5, "hc_count": 2, "hc_lowrank": 2,
        "num_experts": 2, "moe_intermediate_size": 3, "shared_expert_intermediate_size": 2,
        "linear_num_key_heads": 2, "linear_num_value_heads": 6,
        "linear_key_head_dim": 2, "linear_value_head_dim": 2, "linear_conv_kernel_dim": 4,
        "num_hidden_layers": 2, "full_attention_interval": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 2,
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 2,
        "ple_layer_ids": [1], "ple_embed_dim": 4, "ple_conv_kernel_size": 4,
    }
    shapes = {"token_embd.weight": (5, 4), "output.weight": (5, 4), "output_hc_norm.weight": (2, 4),
              "output_hc_down.weight": (2, 8), "output_hc_up.weight": (8, 2)}
    for i in range(2):
        p = f"blk.{i}."
        for hc in ("hc_attn", "hc_ffn"):
            shapes.update({p + hc + "_norm.weight": (8,), p + hc + "_up.weight": (8, 2)})
            if split_weights:
                shapes.update({p + hc + "_down.weight": (2, 8), p + hc + "_inject.weight": (2, 8)})
            else:
                shapes[p + hc + "_down_inject.weight"] = (4, 8)
        layer = {
            "ffn_gate_inp.weight": (2, 4), "ffn_gate_inp_shexp.weight": (4,),
            "ffn_gate_shexp.weight": (2, 4), "ffn_up_shexp.weight": (2, 4),
            "ffn_down_shexp.weight": (4, 2), "ffn_down_exps.weight": (2, 4, 3),
        }
        if split_weights:
            layer.update({"ffn_gate_exps.weight": (2, 3, 4), "ffn_up_exps.weight": (2, 3, 4)})
        else:
            layer["ffn_gate_up_exps.weight"] = (2, 6, 4)
        if i == 0:
            layer.update({
                "ssm_a": (6,), "ssm_dt.bias": (6,), "ssm_conv1d.weight": (20, 4),
                "ssm_out.weight": (4, 12), "ssm_norm.weight": (2,), "ple_key.weight": (8, 4),
                "ple_value.weight": (4, 4), "ple_norm_key.weight": (8,),
                "ple_norm_query.weight": (2, 4), "ple_norm_conv.weight": (8,),
                "ple_conv1d.weight": (8, 4),
            })
            if split_weights:
                layer.update({"attn_qkv.weight": (20, 4), "attn_gate.weight": (12, 4),
                              "ssm_beta.weight": (6, 4), "ssm_alpha.weight": (6, 4)})
            else:
                layer.update({"attn_qkv_gate.weight": (32, 4), "ssm_beta_alpha.weight": (12, 4)})
        else:
            layer.update({
                "attn_output.weight": (4, 4), "attn_q_norm.weight": (2,), "attn_k_norm.weight": (2,),
                "indexer.q_proj.weight": (4, 4), "indexer.k_proj.weight": (2, 4),
                "indexer.q_norm.weight": (2,), "indexer.k_norm.weight": (2,),
            })
            if split_weights:
                layer.update({"attn_q.weight": (8, 4), "attn_k.weight": (2, 4), "attn_v.weight": (2, 4)})
            else:
                layer["attn_qkv.weight"] = (12, 4)
        shapes.update({p + k: v for k, v in layer.items()})
    values = {k: np.arange(np.prod(v), dtype=np.float32).reshape(v) + 1000 * i
              for i, (k, v) in enumerate(shapes.items())}
    values["blk.0.ssm_a"] = -np.exp(np.arange(6, dtype=np.float32))
    return config, shapes, values


class MemoryPath:
    """Small binary file fixture, with no dependency on sandbox temp dirs."""

    def __init__(self, name):
        self.name = name
        self.data = b""

    def stat(self):
        return SimpleNamespace(st_size=len(self.data))

    def open(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.data)

    def resolve(self):
        return self.name

    def __str__(self):
        return self.name


def _write_header(path, index, tensor_name, type_id):
    out = io.BytesIO()

    def put(fmt, *values):
        out.write(struct.pack("<" + fmt, *values))

    def text(value):
        encoded = value.encode()
        put("Q", len(encoded))
        out.write(encoded)

    out.write(b"GGUF")
    put("IQQ", 3, 1, 6 if index == 0 else 3)
    for key, field_type, fmt, value in (
        ("split.no", 2, "H", index), ("split.count", 2, "H", 2),
        ("split.tensors.count", 5, "i", 2),
    ):
        text(key)
        put("I" + fmt, field_type, value)
    if index == 0:
        text("general.architecture")
        put("I", 8)
        text("qwen4exp")
        text("general.file_type")
        put("II", 4, 30)
        text("tokenizer.ggml.tokens")
        put("IIQ", 9, 8, 2)
        text("one")
        text("two")
    text(tensor_name)
    put("IQQIQ", 2, 256, 128, type_id, 0)
    path.data = out.getvalue()


class Qwen4GGUFTest(unittest.TestCase):
    def test_gdn_layout_and_gate_order(self):
        # Deliberately use two K heads and three V heads per K so the permutation
        # is not self-inverse. Permute chunks of two rows, not scalar channels.
        reordered = np.array([0, 2, 4, 1, 3, 5])
        rows = np.array([0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11])
        for split in (True, False):
            with self.subTest(split=split):
                config, shapes, values = fixture(split)
                plan = {entry.name: entry for entry in gguf.build_plan(config, shapes)}

                def mapped(leaf):
                    entry = plan["model.layers.0.linear_attn." + leaf]
                    return entry.transform(*(values[k] for k in entry.sources))

                if split:
                    qkv, z = values["blk.0.attn_qkv.weight"], values["blk.0.attn_gate.weight"]
                    beta, alpha = values["blk.0.ssm_beta.weight"], values["blk.0.ssm_alpha.weight"]
                else:
                    qkv, z = np.split(values["blk.0.attn_qkv_gate.weight"], [20])
                    beta, alpha = np.split(values["blk.0.ssm_beta_alpha.weight"], 2)
                np.testing.assert_array_equal(mapped("in_proj_qkvzab.weight"), np.concatenate(
                    [qkv[:8], qkv[8:][rows], z[rows], alpha[reordered], beta[reordered]], axis=0
                ))
                conv = values["blk.0.ssm_conv1d.weight"]
                np.testing.assert_array_equal(mapped("conv1d_weight")[:, 0], np.concatenate([conv[:8], conv[8:][rows]]))
                np.testing.assert_array_equal(mapped("out_proj.weight"), values["blk.0.ssm_out.weight"][:, rows])
                np.testing.assert_array_equal(mapped("dt_bias"), values["blk.0.ssm_dt.bias"][reordered])
                np.testing.assert_allclose(mapped("A_log"), reordered, atol=1e-6)
                values["blk.0.ssm_a"][0] = 0
                with self.assertRaisesRegex(ValueError, "strictly negative"):
                    mapped("A_log")

    def test_hc_attention_moe_and_ple_layout(self):
        config, shapes, values = fixture(split_weights=True)
        plan = {entry.name: entry for entry in gguf.build_plan(config, shapes)}
        self.assertTrue(all("ngram_embedding_shards" not in name for name in plan))

        def check(name, expected):
            entry = plan[name]
            self.assertEqual(entry.shape, expected.shape)
            np.testing.assert_array_equal(entry.transform(*(values[k] for k in entry.sources)), expected)

        check("model.hyper_connection_mixer.hc_norm.weight", values["output_hc_norm.weight"].ravel())
        check("model.layers.0.attn_hyper_connection.input_mix_down_inject.weight", np.concatenate([
            values["blk.0.hc_attn_down.weight"], values["blk.0.hc_attn_inject.weight"],
        ]))
        check("model.layers.0.ple.norm_query.weight", values["blk.0.ple_norm_query.weight"].ravel())
        check("model.layers.0.ple.conv1d_weight", values["blk.0.ple_conv1d.weight"][:, None, :])
        check("model.layers.1.mlp.moe_gate_up_proj.weight", np.concatenate([
            values["blk.1.ffn_gate_exps.weight"], values["blk.1.ffn_up_exps.weight"],
        ], axis=1))
        check("model.layers.1.self_attn.c_attn.weight", np.concatenate([
            values["blk.1.attn_q.weight"], values["blk.1.attn_k.weight"], values["blk.1.attn_v.weight"],
        ]))
        check("model.layers.1.self_attn.indexer.index_qk_proj.weight", np.concatenate([
            values["blk.1.indexer.q_proj.weight"], values["blk.1.indexer.k_proj.weight"],
        ]))

    def test_missing_and_mismatched_tensors_fail(self):
        config, shapes, _ = fixture()
        shapes["blk.1.ffn_down_exps.weight"] = (2, 3, 4)
        with self.assertRaisesRegex(ValueError, "ffn_down_exps.weight: GGUF shape"):
            gguf.build_plan(config, shapes)
        del shapes["blk.1.ffn_down_exps.weight"]
        with self.assertRaisesRegex(ValueError, "Missing GGUF input"):
            gguf.build_plan(config, shapes)

    def test_split_metadata_headers_need_no_tensor_payloads(self):
        first, last = MemoryPath("trunk.bin"), MemoryPath("ple.bin")
        _write_header(first, 0, "blk.0.ffn_up_exps.weight", 23)
        _write_header(last, 1, gguf.PLE_TENSOR, 20)
        header, tensors, (path, table) = gguf.open_main_shards([last, first], header_only=True)
        self.assertEqual(header.fields["split.no"], 0)
        self.assertNotIn("tokenizer.ggml.tokens", header.fields)
        self.assertEqual(path, last)
        self.assertEqual(gguf.shape_of(table), (128, 256))
        self.assertEqual(gguf.tensor_type(tensors["blk.0.ffn_up_exps.weight"]), "IQ4_XS")
        with self.assertRaisesRegex(ValueError, "distinct"):
            gguf.open_main_shards([first, first], header_only=True)
        _write_header(last, 1, gguf.PLE_TENSOR, 8)
        with self.assertRaisesRegex(ValueError, "IQ4_NL"):
            gguf.open_main_shards([first, last], header_only=True)
        last.data = last.data[:-1]
        with self.assertRaisesRegex(ValueError, "incomplete GGUF header"):
            gguf.open_main_shards([first, last], header_only=True)

    def test_decoder_retains_expert_order_and_bounds_scratch(self):
        shape = (2, 3, 4)
        packed = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
        tensor = SimpleNamespace(name="expert", shape=shape[::-1], data=packed, tensor_type="demo")
        calls = []

        def expand(part, kind):
            self.assertEqual(kind, tensor.tensor_type)
            calls.append(len(part))
            return np.repeat(part.astype("float32"), 4, axis=1)

        with patch.object(gguf, "gguf_api", return_value=SimpleNamespace(dequantize=expand)):
            actual = gguf.decode_tensor(tensor, "float16", slab_rows=2)
            self.assertEqual(calls, [2, 2, 2])
            self.assertEqual(actual.dtype, np.float16)
            np.testing.assert_array_equal(actual, np.broadcast_to(packed, shape))
            sample = gguf.decode_tensor(tensor, "float32", max_rows=1)
            self.assertEqual(sample.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
