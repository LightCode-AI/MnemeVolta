"""Load unsharded BF16 GQA DFlash2 exports without importing remote model code."""

import io
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Tuple

import numpy as np


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name}")
        result[name] = value
    return result


def _int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


@dataclass(frozen=True)
class DFlash2Config:
    """Dimensions and operators for the RadixArk-style causal GQA checkpoint."""

    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    sliding_window: int
    rms_norm_eps: float
    rope_theta: float
    block_size: int
    target_layer_ids: Tuple[int, ...]
    num_target_layers: Optional[int]
    mask_token_id: int
    mask_token: str
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    output_multiplier: float
    final_logit_softcapping: Optional[float]

    @classmethod
    def from_json(cls, raw: Mapping):  # pylint: disable=too-many-locals,too-many-branches
        """Reject architecture or operator variants not implemented by the oracle."""
        if not isinstance(raw, Mapping):
            raise ValueError("DFlash2 config must be a JSON object")
        if raw.get("architectures") != ["DFlash2DraftModel"] or raw.get("model_type") != "qwen3":
            raise ValueError("Expected DFlash2DraftModel with the qwen3 draft backbone")
        for name, expected in {
            "is_causal": True,
            "use_sliding_window": True,
            "has_embed_tokens": False,
        }.items():
            if raw.get(name) is not expected:
                raise ValueError(f"Unsupported DFlash2 config: {name} must be {expected}")
        for name in (
            "attention_bias",
            "attention_sink_bias",
            "use_gemma_norm",
            "has_lm_head",
            "tie_word_embeddings",
        ):
            if raw.get(name, False) is not False:
                raise ValueError(f"Unsupported DFlash2 config: {name}")
        if (
            raw.get("hidden_act") != "silu"
            or raw.get("attention_dropout", 0) != 0
            or raw.get("quantization_config") is not None
        ):
            raise ValueError("Expected unquantized SiLU draft with no attention dropout")
        if not any(name in raw for name in ("dtype", "torch_dtype")) or any(
            raw.get(name, "bfloat16") != "bfloat16" for name in ("dtype", "torch_dtype")
        ):
            raise ValueError("Expected BF16 checkpoint config")

        fields = {
            name: _int(raw.get(name), name)
            for name in (
                "hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "head_dim",
                "max_position_embeddings", "sliding_window",
            )
        }
        hidden, layers = fields["hidden_size"], fields["num_hidden_layers"]
        q_heads, kv_heads, dim = (
            fields["num_attention_heads"], fields["num_key_value_heads"], fields["head_dim"]
        )
        if q_heads % kv_heads or dim % 2:
            raise ValueError("GQA requires integral head groups and an even rotary head_dim")
        layer_types = raw.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != layers or any(
            layer != "sliding_attention" for layer in layer_types
        ):
            raise ValueError("Expected sliding_attention for all draft layers")
        if raw.get("max_window_layers", layers) != layers:
            raise ValueError("max_window_layers must include all draft layers")
        vocab = fields["vocab_size"]
        if raw.get("draft_vocab_size", vocab) != vocab:
            raise ValueError("Reduced draft vocabulary is unsupported")

        theta = _positive(raw.get("rope_theta"), "rope_theta")
        if (
            raw.get("rope_is_neox_style", True) is not True
            or raw.get("is_neox_style", True) is not True
            or raw.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("Expected full-width NeoX RoPE")
        for name in ("rope_scaling", "rope_parameters"):
            rope = raw.get(name)
            if rope is not None and (
                not isinstance(rope, Mapping)
                or set(rope) - {"rope_theta", "partial_rotary_factor", "rope_type", "use_fope"}
                or rope.get("rope_theta", theta) != theta
                or rope.get("partial_rotary_factor", 1.0) != 1.0
                or rope.get("rope_type", "default") != "default"
                or rope.get("use_fope", False) is not False
            ):
                raise ValueError(f"Expected consistent, unscaled NeoX RoPE in {name}")

        draft = raw.get("dflash_config")
        if not isinstance(draft, Mapping):
            raise ValueError("Missing dflash_config object")
        if (
            draft.get("attention_mode") != "gqa"
            or "attention_modes" in draft
            or draft.get("attention_sink_bias", False) is not False
            or draft.get("sample_from_anchor", True) is not True
            or raw.get("sample_from_anchor", True) is not True
        ):
            raise ValueError("Expected bias-free, anchor-first GQA draft")
        for name in ("projector_type", "attention_value_scale", "input_embedding_scale"):
            if draft.get(name) is not None or raw.get(name) is not None:
                raise ValueError(f"Unsupported DFlash2 variant: {name}")
        block = _int(draft.get("block_size"), "dflash_config.block_size", 2)
        if "block_size" in raw and _int(raw["block_size"], "block_size", 2) != block:
            raise ValueError("Conflicting block_size values")
        if block > fields["max_position_embeddings"]:
            raise ValueError("Block is larger than max_position_embeddings")
        taps = draft.get("target_layer_ids")
        if not isinstance(taps, list) or not taps:
            raise ValueError("target_layer_ids must be a nonempty ordered list")
        taps = tuple(_int(x, "target_layer_ids entry", 0) for x in taps)
        if tuple(sorted(set(taps))) != taps:
            raise ValueError("target_layer_ids must be strictly increasing")
        counts = {
            _int(n, "num_target_layers")
            for n in (raw.get("num_target_layers"), draft.get("num_target_layers"))
            if n is not None
        }
        if len(counts) > 1 or (counts and taps[-1] + 1 >= next(iter(counts))):
            raise ValueError("num_target_layers conflicts with capture layer indices")

        kernel = _int(draft.get("conv_kernel_size"), "conv_kernel_size")
        group = _int(draft.get("conv_group_size"), "conv_group_size")
        top_k = _int(draft.get("selector_top_k"), "selector_top_k")
        mask_id = _int(draft.get("mask_token_id"), "mask_token_id", 0)
        mask = draft.get("mask_token")
        if hidden % group or kernel > block:
            raise ValueError("Invalid grouped convolution dimensions")
        if top_k > vocab or mask_id >= vocab or not isinstance(mask, str) or not mask:
            raise ValueError("Invalid selector_top_k or mask token")
        softcap = draft.get("final_logit_softcapping")
        return cls(
            **fields,
            rms_norm_eps=_positive(raw.get("rms_norm_eps"), "rms_norm_eps"),
            rope_theta=theta,
            block_size=block,
            target_layer_ids=taps,
            num_target_layers=next(iter(counts), None),
            mask_token_id=mask_id,
            mask_token=mask,
            conv_kernel_size=kernel,
            conv_group_size=group,
            selector_rank=_int(draft.get("selector_rank"), "selector_rank"),
            selector_top_k=top_k,
            output_multiplier=_positive(draft.get("output_multiplier", 1.0), "output_multiplier"),
            final_logit_softcapping=None if softcap is None else _positive(softcap, "softcapping"),
        )

    @property
    def capture_layers(self) -> Tuple[int, ...]:
        """Zero-based target layer whose attention input (learned HC mix) is read."""
        return tuple(layer + 1 for layer in self.target_layer_ids)

    def validate_qwen4_target(
        self,
        text_config: Mapping,
        *,
        capture_layers: Tuple[int, ...],
        feature_kind: str,
        tokenizer_mask_id: Optional[int],
    ) -> None:
        """Check adapter's declared ABI; the caller still checks tokenizer provenance.

        The target tokenizer may not spell the reserved padding slot ``<|MASK|>``.
        A missing alias is acceptable for the explicit checkpoint id; a conflict is not.
        """
        text = text_config.get("text_config", text_config)
        if text.get("model_type") != "qwen4_moe_text":
            raise ValueError("Expected Qwen4 MoE text target config")
        if text.get("vocab_size") != self.vocab_size or text.get("hidden_size") != self.hidden_size:
            raise ValueError("Target embedding/lm_head vocabulary or hidden width mismatch")
        count = _int(text.get("num_hidden_layers"), "target num_hidden_layers")
        if (self.num_target_layers is not None and self.num_target_layers != count) or (
            self.capture_layers[-1] >= count
        ):
            raise ValueError("Target layer count is incompatible with draft taps")
        if tuple(capture_layers) != self.capture_layers or feature_kind != "hc_mixed":
            raise ValueError("Expected ordered target hc_mixed attention input captures")
        if tokenizer_mask_id is not None and tokenizer_mask_id != self.mask_token_id:
            raise ValueError("Target tokenizer mask token id conflicts with the checkpoint")


def tensor_shapes(config: DFlash2Config) -> Dict[str, Tuple[int, ...]]:
    """Exact official tensor keys and row-major shapes; no target embeddings/head."""
    hidden, vocab, rank = config.hidden_size, config.vocab_size, config.selector_rank
    q_width = config.num_attention_heads * config.head_dim
    kv_width = config.num_key_value_heads * config.head_dim
    expansion = config.intermediate_size
    result = {
        "fc.weight": (hidden, hidden * len(config.target_layer_ids)),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
        "candidate_selector.hidden_projection.weight": (rank, hidden),
    }
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}."
        for name, shape in {
            "input_layernorm.weight": (hidden,),
            "post_attention_layernorm.weight": (hidden,),
            "self_attn.q_proj.weight": (q_width, hidden),
            "self_attn.k_proj.weight": (kv_width, hidden),
            "self_attn.v_proj.weight": (kv_width, hidden),
            "self_attn.o_proj.weight": (hidden, q_width),
            "self_attn.q_norm.weight": (config.head_dim,),
            "self_attn.k_norm.weight": (config.head_dim,),
            "mlp.gate_proj.weight": (expansion, hidden),
            "mlp.up_proj.weight": (expansion, hidden),
            "mlp.down_proj.weight": (hidden, expansion),
        }.items():
            result[prefix + name] = shape
        for conv in ("attention_conv", "mlp_conv"):
            kernel = config.conv_kernel_size
            result[prefix + conv + ".base_kernel"] = (2, kernel, hidden)
            result[prefix + conv + ".kernel_projection.weight"] = (
                2 * kernel * (hidden // config.conv_group_size), hidden
            )
    return result


class DFlash2Checkpoint:
    """Validated single-file checkpoint; map BF16 tensor payloads lazily on demand."""

    def __init__(self, directory: Path):
        directory = Path(directory)
        with (directory / "config.json").open(encoding="utf-8") as f:
            self.config = DFlash2Config.from_json(json.load(f, object_pairs_hook=_unique_object))
        self.path = directory / "model.safetensors"
        self._buffer = None
        with self.path.open("rb") as f:
            self._validate_file(f, os.fstat(f.fileno()).st_size)

    @classmethod
    def from_bytes(cls, config: Mapping, weights: bytes):
        """Validate immutable in-memory Safetensors, useful for small fixtures."""
        instance = cls.__new__(cls)
        instance.path = None
        instance.config = DFlash2Config.from_json(config)
        instance._buffer = bytes(weights)
        with io.BytesIO(instance._buffer) as stream:
            instance._validate_file(stream, len(instance._buffer))
        return instance

    def _validate_file(self, stream, size):
        self.shapes = MappingProxyType(tensor_shapes(self.config))
        length = stream.read(8)
        if len(length) != 8:
            raise ValueError("Truncated Safetensors length prefix")
        header_size = struct.unpack("<Q", length)[0]
        # Official header is small; bound the allocation for this single-file layout.
        if not 2 <= header_size <= min(size - 8, 1024 * 1024):
            raise ValueError("Invalid Safetensors header length")
        raw = stream.read(header_size)
        if not raw.startswith(b"{") or len(raw) != header_size:
            raise ValueError("Invalid Safetensors JSON header")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
            raise ValueError("Invalid Safetensors __metadata__")
        missing, unexpected = self.shapes.keys() - header.keys(), header.keys() - self.shapes.keys()
        if missing or unexpected:
            raise ValueError(f"DFlash2 tensor mismatch: missing {sorted(missing)}, extra {sorted(unexpected)}")
        data_start = 8 + header_size
        spans = []
        for name, shape in self.shapes.items():
            info = header[name]
            if not isinstance(info, dict) or info.get("dtype") != "BF16":
                raise ValueError(f"{name}: expected BF16 tensor")
            actual = info.get("shape")
            if not isinstance(actual, list) or any(type(d) is not int for d in actual) or tuple(actual) != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {actual}")
            offsets = info.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"{name}: invalid data_offsets")
            begin, end = (_int(o, "data_offset", 0) for o in offsets)
            if end - begin != math.prod(shape) * 2:
                raise ValueError(f"{name}: invalid BF16 byte span")
            spans.append((begin, end, name))
        self._offsets = {}
        cursor = 0
        for begin, end, name in sorted(spans):
            if begin != cursor:
                raise ValueError(f"{name}: gap or overlap in Safetensors byte spans")
            self._offsets[name] = data_start + begin
            cursor = end
        if data_start + cursor != size:
            raise ValueError("Safetensors payload is truncated or contains trailing bytes")
        self.parameter_count = cursor // 2

    def bf16_bits(self, name: str) -> np.ndarray:
        """Read-only, little-endian uint16 view; the source file must stay unchanged."""
        shape, offset = self.shapes[name], self._offsets[name]
        if self._buffer is not None:
            return np.frombuffer(self._buffer, dtype="<u2", count=math.prod(shape), offset=offset).reshape(shape)
        return np.memmap(
            self.path, mode="r", dtype="<u2", offset=offset, shape=shape
        )

    def float32(self, name: str, rows=None) -> np.ndarray:
        """Decode one tensor (or select only the requested codebook rows first)."""
        bits = self.bf16_bits(name)
        if rows is not None:
            bits = bits[rows]
        return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
