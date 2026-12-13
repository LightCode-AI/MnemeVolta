"""Qwen4 TP layout and collectives; no checkpoint or GPU is needed for these tests."""

import ast
import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_MODEL_SOURCE = (
    Path(__file__).resolve().parents[3] / "python/mlc_llm/model/qwen4_moe/qwen4_moe_model.py"
)


def _unbound_method(class_name, method_name, **env):
    """Isolate a Python orchestration method without importing TVM."""
    tree = ast.parse(_MODEL_SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    # The TVM annotation types are not needed for these standalone contract tests.
    env.setdefault("Tensor", object)
    env["os"] = os
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_reduce_layer_output"]
    exec(compile(ast.Module(body=[*helpers, fn], type_ignores=[]), str(_MODEL_SOURCE), "exec"), env)
    return env[method_name]


class TestQwen4ResidualContract(unittest.TestCase):
    @patch.dict(os.environ, {"QWEN4_VOLTA_LONG_CACHE": "0"})
    def test_dense_qsa_limit_is_tp2_only(self):
        validate = _unbound_method("Qwen4MoEConfig", "validate_tensor_parallel")
        config = SimpleNamespace(
            tensor_parallel_shards=2,
            context_window_size=2048,
            indexer_budget=2048,
            attention_bias=False,
            ple_layer_ids=[1],
            ngram_table_on_disk=True,
            num_attention_heads=16,
            num_key_value_heads=2,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
        )
        validate(config)
        config.indexer_budget = 4096
        config.context_window_size = 2049
        with self.assertRaisesRegex(ValueError, r"dense QSA.*\[1, 2048\]"):
            validate(config)
        config.indexer_budget = 512
        config.context_window_size = 513
        with self.assertRaisesRegex(ValueError, r"dense QSA.*\[1, 512\]"):
            validate(config)
        with patch.dict(os.environ, {"QWEN4_VOLTA_LONG_CACHE": "1"}):
            config.context_window_size = 524288
            validate(config)
            config.context_window_size += 1
            with self.assertRaisesRegex(ValueError, r"Volta cache.*\[1, 524288\]"):
                validate(config)
        config.tensor_parallel_shards = 1
        config.context_window_size = 4096
        validate(config)

    @patch.dict(os.environ, {"QWEN4_TP2_EXCHANGE": "0"})
    def test_reduce_partial_outputs_before_residual_injection(self):
        # Run the actual Python layer orchestration even without TVM. The numeric
        # stand-ins make reduction of a replicated input or state observable.
        reductions = []

        def allreduce(value, kind):
            self.assertEqual(kind, "sum")
            reductions.append(value)
            return value + 100  # stand-in for the other rank's partial

        forward = _unbound_method(
            "Qwen4DecoderLayer", "forward", op=SimpleNamespace(ccl_allreduce=allreduce)
        )
        for shards in (1, 2):
            for layer_type in ("full_attention", "linear_attention"):
                for with_history in (False, True):
                    with self.subTest(shards=shards, layer=layer_type, history=with_history):
                        reductions.clear()

                        def hyper_connection(streams):
                            return streams, 2

                        hyper_connection.write_back = lambda streams, y, inject: streams + y * inject
                        layer = SimpleNamespace(
                            tensor_parallel_shards=shards,
                            layer_type=layer_type,
                            category_id=0,
                            ple=lambda streams, ids, state, history: (3, state + 1),
                            self_attn=lambda x, cache, idx, positions: x + 4,
                            linear_attn=SimpleNamespace(
                                forward=lambda x, state, io: (x + 4, state + 2),
                                forward_with_history=lambda x, state, io: (x + 4, state + 3),
                            ),
                            mlp=lambda x: x + 7,
                            attn_hyper_connection=hyper_connection,
                            mlp_hyper_connection=hyper_connection,
                        )
                        trace = []
                        out, state = forward(layer, 10, [8], None, 0, None, with_history, trace)
                        if shards == 1:
                            self.assertEqual((out, trace, reductions), (155, [13, 17, 47, 54], []))
                        else:
                            self.assertEqual(
                                (out, trace, reductions), (955, [13, 117, 247, 354], [17, 254])
                            )
                        self.assertEqual(
                            state, 1 if layer_type == "full_attention" else 3 + with_history
                        )

    @patch.dict(os.environ, {"QWEN4_TP2_EXCHANGE": "1", "QWEN4_VOLTA_LONG_CACHE": "1"})
    def test_exchange_dispatch_only_for_singleton_fp16(self):
        op = SimpleNamespace(ccl_allreduce=lambda y, kind: ("nccl", kind),
                             extern=lambda name, args, out: (name, out))
        tensor = SimpleNamespace(placeholder=lambda shape, dtype: (shape, dtype))
        forward = _unbound_method("Qwen4DecoderLayer", "forward", op=op, Tensor=tensor)
        reduce = forward.__globals__["_reduce_layer_output"]
        x = SimpleNamespace(shape=(1, 1, 2048), dtype="float16")
        self.assertEqual(reduce(x), ("vm.builtin.mlc_gguf_native_tp2_sum", (x.shape, x.dtype)))
        for shape, dtype in [((1, 8192, 2048), "float16"), ((1, 8, 2048), "float16"),
                             ((1, 1, 2048), "float32"), ((1, 1, 1024), "float16")]:
            self.assertEqual(reduce(SimpleNamespace(shape=shape, dtype=dtype)), ("nccl", "sum"))
        with patch.dict(os.environ, {"QWEN4_VOLTA_LONG_CACHE": "0"}):
            self.assertEqual(reduce(x), ("nccl", "sum"))

    def test_worker0_inputs_broadcast_to_correct_consumer(self):
        requests = []

        def broadcast(staging):
            requests.append(staging)
            return f"broadcast({staging})"

        op = SimpleNamespace(
            ccl_broadcast_from_worker0=broadcast,
            concat=lambda values, dim: values,
            take=lambda hidden, positions, axis: (hidden, positions, axis),
        )
        embed = _unbound_method("Qwen4MoEForCausalLM", "embed", op=op)
        forward = _unbound_method("Qwen4MoEModel", "forward", op=op)
        run = _unbound_method(
            "Qwen4MoEForCausalLM", "_run", op=op, op_ext=SimpleNamespace(configure=lambda: None)
        )

        def layer_forward(
            streams, input_ids, cache, state, state_io, with_history, trace, *, dflash_taps=None
        ):
            self.assertEqual(len(streams), 4)
            self.assertIsNone(dflash_taps)
            return (input_ids, with_history), state

        for shards in (1, 2):
            for with_history in (False, True):
                with self.subTest(shards=shards, history=with_history):
                    requests.clear()
                    model = SimpleNamespace(
                        config=SimpleNamespace(ple_layer_ids=[1]),
                        tensor_parallel_shards=shards,
                        hc=4,
                        _state_io=lambda state, b: None,
                        layers=[SimpleNamespace(forward=layer_forward)],
                        hyper_connection_mixer=lambda streams: (streams, None),
                        embed_tokens=lambda ids: ids,
                    )
                    model.forward = lambda *args: forward(model, *args)
                    lm = SimpleNamespace(model=model, tensor_parallel_shards=shards, _logits=lambda h: h)

                    def replicated(name):
                        return name if shards == 1 else f"broadcast({name})"

                    self.assertEqual(embed(lm, "embed_ids"), replicated("embed_ids"))
                    logits, _, _ = run(
                        lm, SimpleNamespace(shape=(1, 2, 8)), "raw_ids", None, None,
                        "logit_positions", with_history,
                    )
                    self.assertEqual(
                        logits, ((replicated("raw_ids"), with_history), replicated("logit_positions"), 1)
                    )
                    self.assertEqual(
                        requests, ["embed_ids", "raw_ids", "logit_positions"] if shards == 2 else []
                    )


@unittest.skipUnless(importlib.util.find_spec("tvm"), "requires the pinned TVM/MLC build")
class TestQwen4TPExport(unittest.TestCase):
    @staticmethod
    def _model(shards, **overrides):
        from mlc_llm.model.qwen4_moe.qwen4_moe_model import Qwen4MoEConfig, Qwen4MoEForCausalLM

        opts = dict(
            hidden_size=128,
            vocab_size=512,
            num_hidden_layers=2,
            full_attention_interval=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=128,
            hc_lowrank=32,
            ple_layer_ids=[1],
            ngram_vocab_size_base=17,
            eos_token_id=9,
            ngram_table_on_disk=True,
            context_window_size=64,
            tensor_parallel_shards=shards,
        )
        return Qwen4MoEForCausalLM(Qwen4MoEConfig(**(opts | overrides)))

    @patch.dict(os.environ, {"QWEN4_VOLTA_LONG_CACHE": "0"})
    def test_invalid_tp2_config_and_legacy_tp1_table(self):
        for overrides, err in [
            ({"context_window_size": 2049}, "dense QSA"),
            ({"ngram_table_on_disk": False}, "ngram_table_on_disk"),
            ({"attention_bias": True}, "attention_bias"),
            ({"num_key_value_heads": 1}, "num_key_value_heads"),
            ({"linear_num_key_heads": 4, "linear_num_value_heads": 6}, "head groups"),
            ({"moe_intermediate_size": 63}, "moe_intermediate_size"),
        ]:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, err):
                self._model(2, **overrides)
        with self.assertRaisesRegex(ValueError, "1 or 2"):
            self._model(3)
        model = self._model(1, ngram_table_on_disk=False, context_window_size=4096)
        self.assertTrue(model.model.layers[0].ple.ple_embedding.ngram_embedding_shards)

    def test_rank_local_shapes_and_state(self):
        from mlc_llm.model.qwen4_moe.qwen4_moe_model import PagedKVCache, RNNState

        for shards in (1, 2):
            model = self._model(shards)
            with patch.object(RNNState, "create") as create:
                model.create_rnn_state(1, 8)
            kwargs = create.call_args.kwargs
            self.assertEqual(kwargs["num_hidden_layers"], 1)
            states = [v.data.numpy() for v in kwargs["init_values"]]
            self.assertEqual(
                [s.shape for s in states], [(4 // shards, 32, 32), (3, 256 // shards), (2,), (9, 512)]
            )
            self.assertEqual(
                [str(s.dtype) for s in states], ["float32", "float32", "int32", "float32"]
            )
            self.assertEqual(states[2].tolist(), [9, 9])
            gdn = model.model.layers[0].linear_attn
            self.assertEqual((gdn.num_key_heads, gdn.num_value_heads), (2 // shards, 4 // shards))
            self.assertEqual(tuple(gdn.conv1d_weight.shape), (states[1].shape[-1], 1, 4))
            with patch.object(PagedKVCache, "create_generic") as create:
                model.create_paged_kv_cache(1, 64, 64, 16, 0)
            heads = create.call_args.kwargs
            self.assertEqual(
                (heads["num_attention_heads"], heads["num_key_value_heads"]), (4 // shards, 2 // shards)
            )

    def test_exported_collectives_and_weight_preprocs(self):
        from tvm import ir, relax

        expected_shards = {
            "0.linear_attn.in_proj_qkvzab.weight": (0, [32, 32, 64, 64, 2, 2]),
            "0.linear_attn.conv1d_weight": (0, [32, 32, 64]),
            "0.linear_attn.A_log": (0, None),
            "0.linear_attn.dt_bias": (0, None),
            "0.linear_attn.out_proj.weight": (1, None),
            "1.self_attn.c_attn.weight": (0, [256, 64, 64]),
            "1.self_attn.o_proj.weight": (1, None),
        }
        for layer in (0, 1):
            expected_shards.update(
                {
                    f"{layer}.mlp.moe_gate_up_proj.weight": (1, [32, 32]),
                    f"{layer}.mlp.moe_down_proj.weight": (2, None),
                    f"{layer}.mlp.shared_expert.gate_up_proj.weight": (0, [64, 64]),
                    f"{layer}.mlp.shared_expert.down_proj.weight": (1, None),
                }
            )
        expected_shards = {
            f"model.layers.{name}": strategy for name, strategy in expected_shards.items()
        }

        params = {}
        for shards in (1, 2):
            model = self._model(shards)
            with patch.dict(os.environ, {"QWEN4_BATCH_VERIFY": "1", "QWEN4_DEBUG": "1"}):
                mod, named, _ = model.export_tvm(spec=model.get_default_spec(), allow_extern=True)
            params[shards] = dict(named)
            for name, broadcasts in {
                "embed": 1,
                "batch_prefill": 2,
                "batch_prefill_with_history": 2,
                "batch_decode": 1,
                "batch_verify": 1,
                "debug_prefill": 1,
                "debug_prefill_with_history": 1,
            }.items():
                calls = []
                relax.analysis.post_order_visit(
                    mod[name].body, lambda e: calls.append(e) if isinstance(e, relax.Call) else None
                )
                ccl = [
                    c for c in calls if isinstance(c.op, ir.Op) and c.op.name.startswith("relax.ccl.")
                ]
                if shards == 1:
                    self.assertEqual(ccl, [])
                else:
                    bcasts = [c for c in ccl if c.op.name == "relax.ccl.broadcast_from_worker0"]
                    reduces = [c for c in ccl if c.op.name == "relax.ccl.allreduce"]
                    self.assertEqual(len(bcasts), broadcasts, name)
                    self.assertEqual(len(reduces), 0 if name == "embed" else 4, name)
                    self.assertTrue(all(c.attrs.op_type == "sum" and c.attrs.in_group for c in reduces))
                disk_gathers = [
                    c
                    for c in calls
                    if isinstance(c.op, ir.Op) and c.op.name == "relax.call_dps_packed"
                    and isinstance(c.args[0], relax.ExternFunc)
                    and c.args[0].global_symbol == "vm.builtin.mlc_disk_table_gather"
                ]
                self.assertEqual(len(disk_gathers), 0 if name == "embed" else 1, name)
            self.assertFalse(any("ngram_embedding_shards" in name for name in params[shards]))

        self.assertEqual(params[1].keys(), params[2].keys())
        self.assertEqual(
            {name for name, param in params[2].items() if "shard_strategy" in param.attrs},
            expected_shards.keys(),
        )
        for name, param in params[2].items():
            self.assertIsNone(params[1][name].attrs.get("shard_strategy"), name)
            strategy = param.attrs.get("shard_strategy")
            if name in expected_shards:
                self.assertEqual((strategy.dim, strategy.segs), expected_shards[name], name)
                info = strategy.gen_shard_info(2, param)
                self.assertEqual(tuple(info["in_shape"]), tuple(params[1][name].shape), name)
            else:
                self.assertIsNone(strategy, name)
                self.assertEqual(param.shape, params[1][name].shape, name)

    def test_nk_group_quantize_preserves_shard_metadata(self):
        from dataclasses import replace

        from mlc_llm.loader import QuantizeMapping
        from mlc_llm.quantization import QUANTIZATION

        params = {}
        for shards in (1, 2):
            model = self._model(shards)
            quant = replace(QUANTIZATION["q4f16_1"], tensor_parallel_shards=shards)
            model = quant.quantize_model(model, QuantizeMapping({}, {}), "")
            params[shards] = dict(model.named_parameters())

        self.assertEqual(params[1].keys(), params[2].keys())
        for name, param in params[2].items():
            strategy = param.attrs.get("shard_strategy")
            if strategy is None:
                self.assertEqual(param.shape, params[1][name].shape, name)
            else:
                info = strategy.gen_shard_info(2, param)
                self.assertEqual(tuple(info["in_shape"]), tuple(params[1][name].shape), name)
        for name in (
            "0.linear_attn.in_proj_qkvzab",
            "0.linear_attn.out_proj",
            "0.mlp.moe_gate_up_proj",
            "0.mlp.moe_down_proj",
            "0.mlp.shared_expert.gate_up_proj",
            "0.mlp.shared_expert.down_proj",
            "1.self_attn.c_attn",
            "1.self_attn.o_proj",
        ):
            for suffix in ("q_weight", "q_scale"):
                self.assertIn(
                    "shard_strategy", params[2][f"model.layers.{name}.{suffix}"].attrs, name
                )


if __name__ == "__main__":
    unittest.main()
