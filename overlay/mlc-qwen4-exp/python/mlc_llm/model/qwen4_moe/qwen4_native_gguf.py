"""Relax modules that consume the original mixed GGML block payloads, without requantization."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from tvm import relax as R
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import op

from mlc_llm.loader import QuantizeMapping
from mlc_llm.nn.expert import MixtralExperts

NATIVE_FORMAT = "gguf_q4_k_m"
LAYOUT_FILE = "gguf-native-layout.json"


def _decode_weight_symbol(name, singleton):
    # TVM treats vm.builtin calls as graph boundaries. Only these operators
    # have a capture-safe singleton binding: no allocation, no host input or
    # PLE, no RNN/Seal position, no dynamic scratch or cuBLAS initialization.
    if singleton and os.environ.get("QWEN4_NATIVE_CAPTURE_WEIGHTS") == "1":
        return "mlc.gguf_native.capture." + name
    return "vm.builtin.mlc_gguf_native_" + name


class _PackedWeight(nn.Module):
    def __init__(self, shape, packed_bytes):
        self.shape = tuple(shape)
        self.k = self.shape[-1]
        self.n = self.shape[-2]
        self.packed = nn.Parameter((packed_bytes,), dtype="uint8")
        self.rows = nn.Parameter((math.prod(shape[:-1]), 2), dtype="int32")
        self.columns = nn.Parameter((self.k,), dtype="int32")


class NativeGGUFLinear(_PackedWeight):
    def forward(self, x):
        leading = x.shape[:-1]
        m = math.prod(leading)
        y = op.extern(_decode_weight_symbol("linear", isinstance(m, int) and 1 <= m <= 128),
                      [x.reshape(m, self.k), self.packed, self.rows, self.columns],
                      out=nn.Tensor.placeholder((m, self.n), "float16"))
        return y.reshape(*leading, self.n)

    def mhc_down_silu(self, x, inject=False):
        b = x.shape[0]
        src = x.reshape(b, self.k)
        inputs = [src, self.packed, self.rows, self.columns]
        prefix = _decode_weight_symbol("mhc_down", os.environ.get("QWEN4_CAPTURE_FUSED") == "1")
        if inject:
            result = R.BlockBuilder.current().emit(
                R.call_dps_packed(prefix + "_inject_silu", [a._expr for a in inputs],
                                  out_sinfo=[R.TensorStructInfo((b, 256), "float16"),
                                             R.TensorStructInfo((b, 4), "float16")]),
            )
            act, raw = (nn.Tensor(_expr=R.TupleGetItem(result, i)) for i in range(2))
            return act.reshape(b, 1, 256), raw.reshape(b, 1, 4)
        act = op.extern(prefix + "_silu", inputs, out=nn.Tensor.placeholder((b, 256), "float16"))
        return act.reshape(b, 1, 256), None

    def mhc_up_mix(self, act, normed):
        b = act.shape[0]
        symbol = _decode_weight_symbol("mhc_up_mix", os.environ.get("QWEN4_CAPTURE_FUSED") == "1")
        mixed = op.extern(symbol,
                           [act.reshape(b, 256), normed.reshape(b, 8192), self.packed,
                            self.rows, self.columns],
                           out=nn.Tensor.placeholder((b, 2048), "float16"))
        return mixed.reshape(b, 1, 2048)


class NativeGGUFEmbedding(_PackedWeight):
    def forward(self, ids):
        m = math.prod(ids.shape)
        y = op.extern("vm.builtin.mlc_gguf_native_embedding",
                      [ids.reshape(m), self.packed, self.rows, self.columns],
                      out=nn.Tensor.placeholder((m, self.k), "float16"))
        return y.reshape(*ids.shape, self.k)


class NativeGGUFVocabEmbedding(NativeGGUFEmbedding):
    def __init__(self, shape, packed_bytes):
        super().__init__(shape, packed_bytes)
        self.vocab_start = nn.Parameter((1,), dtype="int32")

    def forward(self, ids):
        local_ids = ids - self.vocab_start
        zero = nn.Tensor.from_const(np.array(0, dtype="int32"))
        end = nn.Tensor.from_const(np.array(self.n, dtype="int32"))
        false = nn.Tensor.from_const(np.array(False, dtype="bool"))
        owned = op.where(op.greater_equal(local_ids, zero), op.less(local_ids, end), false)
        safe = op.where(owned, local_ids, zero)
        emb = super().forward(safe)
        masked = op.where(owned.reshape(*ids.shape, 1), emb,
                          nn.Tensor.from_const(np.array(0, dtype="float16")))
        return op.ccl_allreduce(masked, "sum")


class NativeGGUFVocabHead(NativeGGUFLinear):
    def local_logits(self, x):
        return super().forward(x)

    def greedy(self, x, active_vocab):
        local = super().forward(x)
        return op.extern("vm.builtin.mlc_gguf_native_vocab_top1", [local, active_vocab],
                         out=nn.Tensor.placeholder((1,), "int32"))

    def forward(self, x):
        local = super().forward(x)
        leading = x.shape[:-1]
        # AllGather concatenates the first dimension. Add an explicit rank
        # dimension, then move it next to the local vocabulary dimension.
        rank_major = op.ccl_allgather(local.reshape(1, *leading, self.n), 2)
        perm = [*range(1, len(leading) + 1), 0, len(leading) + 1]
        return op.permute_dims(rank_major, axes=perm).reshape(*leading, 2 * self.n)


class NativeGGUFExperts(_PackedWeight):
    def routed_swiglu(self, x, routing):
        if self.shape != (256, 512, 2048) or x.dtype != "float16":
            raise ValueError("singleton routed SwiGLU requires the Qwen4 TP2 gate/up layout")
        symbol = _decode_weight_symbol("routed_swiglu", os.environ.get("QWEN4_CAPTURE_FUSED") == "1")
        return op.extern(symbol,
                         [x, routing, self.packed, self.rows, self.columns],
                         out=nn.Tensor.placeholder((x.shape[0] * 8, 256), "float16"))

    def forward(self, x, routing):
        e = self.shape[0]
        if routing.ndim == 2:
            m = routing.shape[0] * routing.shape[1]
            symbol = _decode_weight_symbol("moe_gemv", isinstance(m, int))
        else:
            m = x.shape[0]
            symbol = "vm.builtin.mlc_gguf_native_moe_group"
        return op.extern(symbol, [x, routing, e, self.packed, self.rows, self.columns],
                         out=nn.Tensor.placeholder((m, self.n), "float16"))


def read_layout(path):
    raw = Path(path).read_bytes()
    layout = json.loads(raw)
    if (layout.get("format") != NATIVE_FORMAT or layout.get("schema_version") not in (1, 2) or
            layout.get("source_file_type") != 15 or not isinstance(layout.get("modules"), dict)):
        raise ValueError("Expected a Qwen4 GGUF Q4_K_M packed layout (schema v1 or v2)")
    if layout['schema_version'] == 2 and (layout['compatibility']['profile'] != 'qwen4-tp2-sm70-text'
            or len(layout.get('rank_index_sha256', [])) != 2):
        raise ValueError('not a finalized Qwen4 TP2 text layout; pack the complete weights before compiling')
    return layout, hashlib.sha256(raw).hexdigest()


def packed_qwen4(model_config, quantization):
    # Local import keeps the model/quantization registry free of an import cycle.
    from .qwen4_moe_model import Qwen4MoEForCausalLM

    if quantization.name != NATIVE_FORMAT or model_config.tensor_parallel_shards != 2:
        raise ValueError("Native Q4_K_M requires its explicit format and two TP ranks")
    if os.environ.get("QWEN4_VOLTA_LONG_CACHE") != "1":
        raise ValueError("Native Q4_K_M is opt-in to the Volta long cache backend")
    path = os.environ.get("QWEN4_NATIVE_GGUF_LAYOUT")
    if not path:
        raise ValueError("Set QWEN4_NATIVE_GGUF_LAYOUT to the finalized offline layout JSON")
    layout, digest = read_layout(path)
    model = Qwen4MoEForCausalLM(model_config)
    model.to(quantization.model_dtype)
    modules = layout["modules"]
    seen = set()

    class Mutator(nn.Mutator):
        def visit_module(self, name, node):
            if name not in modules:
                return self.visit(name, node)
            desc = modules[name]
            try:
                shape = tuple(desc["shape"])
                size = desc["packed_bytes"]
            except (TypeError, KeyError) as exc:
                raise ValueError(f"Malformed native module entry: {name}") from exc
            if type(size) is not int or not 0 < size <= 2**31 - 1:
                raise ValueError(f"Invalid native packed bytes for {name}")
            if isinstance(node, MixtralExperts):
                cls = NativeGGUFExperts
            elif isinstance(node, nn.Embedding):
                cls = NativeGGUFEmbedding
            elif isinstance(node, nn.Linear) and node.bias is None:
                cls = NativeGGUFLinear
            else:
                raise ValueError(f"{name}: packed GGUF needs embedding, bias-free Linear, or experts")
            expected = tuple(int(x) for x in node.weight.shape)
            if desc.get("vocab_sharded", False):
                if name == "model.embed_tokens" and cls is NativeGGUFEmbedding:
                    cls = NativeGGUFVocabEmbedding
                elif name == "lm_head" and cls is NativeGGUFLinear:
                    cls = NativeGGUFVocabHead
                else:
                    raise ValueError(f"{name}: invalid vocabulary sharding marker")
                if expected[0] % 2:
                    raise ValueError("unaligned vocabulary size")
                expected = (expected[0] // 2, *expected[1:])
            if expected != shape:
                raise ValueError(f"{name}: native local shape {shape} differs from {node.weight.shape}")
            seen.add(name)
            return cls(shape, size)

    model = Mutator().visit("", model)
    if set(modules) != seen:
        raise ValueError(f"Unmatched native modules: {sorted(set(modules) - seen)}")
    if not {"model.embed_tokens", "lm_head"} <= seen or not all(
        {f"model.layers.{i}.mlp.moe_gate_up_proj", f"model.layers.{i}.mlp.moe_down_proj"} <= seen
        for i in range(model_config.num_hidden_layers)
    ):
        raise ValueError("The native layout must include embeddings, head and both routed expert weights")
    # Rank-local caches are already stored in their correct shapes. Suppress
    # runtime TP preprocessing on packed and ordinary (e.g. GDN convolution) parameters.
    for _, param in model.named_parameters():
        param.attrs.pop("shard_strategy", None)
    model.native_gguf_layout_sha256 = digest
    return model, QuantizeMapping({}, {})
