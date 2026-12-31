"""Offline Qwen4Exp GGUF -> unquantized MLC parameter layout.

Source layout: llama.cpp d3178706c44c, conversion/qwen4exp.py, conversion/qwen.py
(_LinearAttentionVReorderBase), and src/models/qwen4exp.cpp. The PLE table is
not a parameter here; its original IQ4_NL file is consumed by the host gather.
"""

import hashlib
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ARCH = "qwen4exp"
PLE_TENSOR = "per_layer_token_embd.weight"


def gguf_api():
    """Import only for on-disk GGUF I/O; mapping tests need just NumPy."""
    try:
        import gguf  # pylint: disable=import-outside-toplevel
    except ImportError as err:
        raise ImportError("The GGUF adapter requires llama.cpp's gguf Python package") from err
    return gguf


def metadata(reader, key, default=None):
    if isinstance(reader, Header):
        return reader.fields.get(key, default)
    field = reader.get_field(key)
    return default if field is None else field.contents()


def shape_of(tensor):
    """GGUF dimensions are fastest-first; the mmap's NumPy view already reverses them."""
    return tuple(int(dim) for dim in reversed(tensor.shape))


@dataclass(frozen=True)
class HeaderTensor:
    name: str
    shape: tuple[int, ...]  # GGML convention, fastest axis first.
    type_id: int
    offset: int = 0  # Relative to the aligned GGUF data section, not the file.


@dataclass(frozen=True)
class Header:
    fields: dict
    tensors: list[HeaderTensor]
    data_start: int = 0


def read_header(path: Path, *, include_tokenizer=False) -> Header:
    """Read only GGUF metadata/descriptors from a full file or a header prefix.

    Tensor payloads are intentionally not validated here; conversion uses the
    separate mmap reader for that. Omit tokenizer fields, which are unnecessary
    for a shape check and may contain hundreds of thousands of entries.
    """
    scalar_formats = {
        0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
    }
    size = min(path.stat().st_size, 64 << 20)  # Header parsing must not read weights.
    with path.open("rb") as stream:
        def take(n, keep=True):
            if n > size - stream.tell():
                raise ValueError(f"{path}: incomplete GGUF header")
            if keep:
                result = stream.read(n)
                if len(result) != n:
                    raise ValueError(f"{path}: incomplete GGUF header")
                return result
            stream.seek(n, 1)
            return b""

        def unpack(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))

        def text(keep=True):
            (n,) = unpack("Q")
            if n > (4 << 20):
                raise ValueError(f"{path}: oversized GGUF string")
            return take(n, keep).decode("utf-8") if keep else take(n, False)

        def value(type_id, keep=True):
            if type_id == 8:
                return text(keep)
            if type_id == 9:
                item_type, n = unpack("IQ")
                if n > (1 << 20) or (keep and not include_tokenizer and n > 65536):
                    raise ValueError(f"{path}: oversized GGUF metadata array")
                if item_type in scalar_formats:
                    fmt = scalar_formats[item_type]
                    raw = take(n * struct.calcsize("<" + fmt), keep)
                    if keep:
                        return list(struct.unpack(f"<{n}{fmt}", raw))
                elif item_type == 8:
                    if keep:
                        return [text() for _ in range(n)]
                    for _ in range(n):
                        text(False)
                else:
                    raise ValueError(f"{path}: unsupported GGUF array item type {item_type}")
                return None
            if type_id not in scalar_formats:
                raise ValueError(f"{path}: unexpected GGUF field type {type_id}")
            (result,) = unpack(scalar_formats[type_id])
            return result if keep else None

        if take(4) != b"GGUF" or unpack("I")[0] != 3:
            raise ValueError(f"{path}: expected little-endian GGUF v3")
        ntensors, nfields = unpack("QQ")
        if ntensors > 32768 or nfields > 4096:
            raise ValueError(f"{path}: oversized GGUF directory")
        fields, tensors, seen = {}, [], set()
        for _ in range(nfields):
            key = text()
            if key in seen or key.startswith('_header.'):
                raise ValueError(f"{path}: duplicate or reserved GGUF metadata field {key}")
            seen.add(key)
            (type_id,) = unpack("I")
            keep = include_tokenizer or not key.startswith("tokenizer.") or key in (
                'tokenizer.ggml.eos_token_id', 'tokenizer.ggml.padding_token_id')
            pos = stream.tell()
            field = value(type_id, keep)
            if keep:
                fields[key] = field
            elif key in ('tokenizer.ggml.tokens', 'tokenizer.ggml.merges', 'tokenizer.chat_template'):
                length = stream.tell() - pos
                stream.seek(pos)
                raw = take(length)
                fields['_header.' + key] = hashlib.sha256(raw).hexdigest()
                if key == 'tokenizer.ggml.tokens':
                    if type_id != 9 or struct.unpack_from('<I', raw)[0] != 8:
                        raise ValueError('expected string token array')
                    fields['_header.vocab_rows'] = struct.unpack_from('<Q', raw, 4)[0]
        for _ in range(ntensors):
            name = text()
            (ndim,) = unpack("I")
            if not 1 <= ndim <= 4:
                raise ValueError(f"{path}: invalid GGUF tensor rank {ndim}")
            dims = unpack(f"{ndim}Q")
            if 0 in dims:
                raise ValueError(f"{path}: invalid GGUF tensor dim in {name!r}")
            type_id, offset = unpack("IQ")
            tensors.append(HeaderTensor(name, dims, type_id, offset))
        alignment = fields.get('general.alignment', 32)
        if type(alignment) is not int or not 8 <= alignment <= 65536 or alignment & (alignment-1):
            raise ValueError(f"{path}: invalid GGUF alignment")
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
    return Header(fields, tensors, data_start)


def open_main_shards(paths: Sequence[Path], *, header_only=False):
    """Open two little-endian Qwen4Exp shards (possibly header-only), indexed by name."""
    if len(paths) != 2 or len({path.resolve() for path in paths}) != 2:
        raise ValueError("Pass two distinct main GGUF shards (not the PLE file)")
    gguf = None if header_only else gguf_api()
    readers = [read_header(path) if header_only else gguf.GGUFReader(path) for path in paths]
    by_split = {}
    split_paths = {}
    for path, reader in zip(paths, readers):
        if not header_only and reader.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError(f"{path}: only little-endian GGUF is supported")
        idx = metadata(reader, "split.no")
        if idx not in (0, 1) or idx in by_split or metadata(reader, "split.count") != 2:
            raise ValueError(f"{path}: invalid two-shard metadata (split.no={idx})")
        by_split[idx] = reader
        split_paths[idx] = path
    first = by_split[0]
    if metadata(first, "general.architecture") != ARCH or metadata(first, "general.file_type") != 30:
        raise ValueError(f"Expected GGUF architecture {ARCH!r} and IQ4_XS file type 30")
    if metadata(by_split[1], "general.architecture", ARCH) != ARCH:
        raise ValueError("Conflicting architecture metadata in second GGUF shard")
    tensors = {}
    for reader in by_split.values():
        for tensor in reader.tensors:
            if tensor.name in tensors:
                raise ValueError(f"Duplicate GGUF tensor: {tensor.name}")
            tensors[tensor.name] = tensor
    for reader in by_split.values():
        if metadata(reader, "split.tensors.count", len(tensors)) != len(tensors):
            raise ValueError("The two GGUF shards do not match split.tensors.count")
    if metadata(first, "split.tensors.count") is None:
        raise ValueError("First GGUF shard is missing split.tensors.count")
    ple = by_split[1].tensors
    if len(ple) != 1 or ple[0].name != PLE_TENSOR or tensor_type(ple[0]) != "IQ4_NL":
        raise ValueError("Expected a PLE-only second shard containing per_layer_token_embd.weight in IQ4_NL")
    del tensors[PLE_TENSOR]
    if not any(tensor_type(t) == "IQ4_XS" for t in tensors.values()):
        raise ValueError("No IQ4_XS tensors found in main GGUF shards")
    return first, tensors, (split_paths[1], ple[0])


def tensor_type(tensor):
    """Format known GGML type IDs for preflight without importing gguf."""
    if isinstance(tensor, HeaderTensor):
        return {
            0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
            10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL",
            23: "IQ4_XS", 30: "BF16",
        }.get(tensor.type_id, str(tensor.type_id))
    return tensor.tensor_type.name


@dataclass(frozen=True)
class Parameter:
    """One MLC parameter (before re-quantization) and its required GGUF inputs."""

    name: str
    shape: tuple[int, ...]
    sources: tuple[str, ...]
    transform: Callable[..., np.ndarray]


def _identity(value):
    return value


def _concat(*values, axis=0):
    return np.concatenate(values, axis=axis)


def _ungroup_v(value, nk, nv, width, axis=0):
    """GGUF tiled [v_per_k, k_head, dim] -> MLC/HF grouped [k_head, v_per_k, dim]."""
    if nk == nv:
        return value
    order = np.arange(nv * width).reshape(nv // nk, nk, width).swapaxes(0, 1).ravel()
    return np.take(value, order, axis=axis)


def build_plan(cfg: Mapping[str, Any], shapes: Mapping[str, tuple[int, ...]]) -> list[Parameter]:
    """Validate input shapes and resolve the mapping before decoding any payload bytes.

    ``cfg`` is the populated MLC Qwen4MoEConfig (field names), not a GGUF KV dict.
    ``shapes`` contains logical row-major shapes, not GGUF descriptor order or byte shapes.
    Only the text trunk is mapped. A possible nextn/MTP block is intentionally excluded.
    """
    parameters = []

    def choose(output, shape, *variants):
        for inputs, transform in variants:
            if all(name in shapes for name, _ in inputs):
                for name, expected in inputs:
                    if shapes[name] != expected:
                        raise ValueError(f"{name}: GGUF shape {shapes[name]}, expected {expected}")
                parameters.append(Parameter(output, shape, tuple(n for n, _ in inputs), transform))
                return
        candidates = " or ".join(" + ".join(n for n, _ in inputs) for inputs, _ in variants)
        raise ValueError(f"Missing GGUF input for {output}: {candidates}")

    def direct(output, name, shape, transform=_identity, source_shape=None):
        choose(output, shape, ([(name, shape if source_shape is None else source_shape)], transform))

    def reshape_or_direct(output, name, shape, source_shape):
        choose(
            output, shape,
            ([(name, source_shape)], lambda x: x.reshape(shape))
            if shapes.get(name) == source_shape else ([(name, shape)], _identity),
        )

    hidden, vocab = cfg["hidden_size"], cfg["vocab_size"]
    hc, lr = cfg["hc_count"], cfg["hc_lowrank"]
    streams = hidden * hc
    n_experts, inter = cfg["num_experts"], cfg["moe_intermediate_size"]
    shared = cfg["shared_expert_intermediate_size"]
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    if nk < 1 or nv < 1 or nv % nk or kd < 1 or kd != vd:
        raise ValueError("Unsupported Qwen4Exp GDN head dimensions")
    if cfg.get("tensor_parallel_shards", 1) != 1 or cfg.get("attention_bias", False):
        raise ValueError("Only single-shard MLC tensor parallelism and bias-free attention are supported")
    if cfg.get("tie_word_embeddings", False):
        raise ValueError("This Qwen4 adapter requires untied output.weight")
    qk_rows, v_rows = 2 * nk * kd, nv * vd
    qkv_rows = qk_rows + v_rows
    q_rows = 2 * cfg["num_attention_heads"] * cfg["head_dim"]
    kv_rows = cfg["num_key_value_heads"] * cfg["head_dim"]
    idx_q = cfg["indexer_n_heads"] * cfg["indexer_head_dim"]
    idx_k = cfg["indexer_kv_heads"] * cfg["indexer_head_dim"]
    ple_ids = cfg.get("ple_layer_ids") or []

    def v_order(x, width=vd, axis=0):
        return _ungroup_v(x, nk, nv, width, axis)

    def qkv_order(x):
        return _concat(x[:qk_rows], v_order(x[qk_rows:]))

    def gdn_inputs(qkv_z, beta_alpha):
        # GGUF uses QKV,Z and Beta,Alpha; the MLC projection uses QKV,Z,Alpha,Beta.
        return _concat(
            qkv_order(qkv_z[:qkv_rows]), v_order(qkv_z[qkv_rows:]),
            v_order(beta_alpha[nv:], 1), v_order(beta_alpha[:nv], 1),
        )

    def a_log(x):
        if not np.all(np.isfinite(x) & (x < 0)):
            raise ValueError("ssm_a must contain finite, strictly negative -exp(A_log) values")
        return np.log(-v_order(x.astype(np.float32, copy=False), 1))

    def hc_layer(output, prefix, with_inject):
        # GGUF has folded the RMS weight +1 already (including when stored flat).
        reshape_or_direct(output + ".hc_norm.weight", prefix + "_norm.weight", (streams,), (hc, hidden))
        direct(output + ".input_mix_weight_up.weight", prefix + "_up.weight", (streams, lr))
        if not with_inject:
            direct(output + ".input_mix_weight_down.weight", prefix + "_down.weight", (lr, streams))
            return
        shape = (lr + hc, streams)
        choose(
            output + ".input_mix_down_inject.weight", shape,
            ([(prefix + "_down_inject.weight", shape)], _identity),
            ([(prefix + "_down.weight", (lr, streams)), (prefix + "_inject.weight", (hc, streams))], _concat),
        )

    direct("model.embed_tokens.weight", "token_embd.weight", (vocab, hidden))
    direct("lm_head.weight", "output.weight", (vocab, hidden))
    hc_layer("model.hyper_connection_mixer", "output_hc", False)

    for i in range(cfg["num_hidden_layers"]):
        gg, ml = f"blk.{i}.", f"model.layers.{i}."
        hc_layer(ml + "attn_hyper_connection", gg + "hc_attn", True)
        hc_layer(ml + "mlp_hyper_connection", gg + "hc_ffn", True)
        if (i + 1) % cfg["full_attention_interval"] == 0:
            out = ml + "self_attn."
            shape = (q_rows + 2 * kv_rows, hidden)
            choose(
                out + "c_attn.weight", shape,
                ([(gg + "attn_qkv.weight", shape)], _identity),
                ([(gg + "attn_q.weight", (q_rows, hidden)), (gg + "attn_k.weight", (kv_rows, hidden)),
                  (gg + "attn_v.weight", (kv_rows, hidden))], _concat),
            )
            direct(out + "o_proj.weight", gg + "attn_output.weight", (hidden, q_rows // 2))
            for head in ("q", "k"):
                direct(out + f"{head}_norm.weight", gg + f"attn_{head}_norm.weight", (cfg["head_dim"],))
                direct(out + f"indexer.{head}_layernorm.weight", gg + f"indexer.{head}_norm.weight",
                       (cfg["indexer_head_dim"],))
            choose(
                out + "indexer.index_qk_proj.weight", (idx_q + idx_k, hidden),
                ([(gg + "indexer.q_proj.weight", (idx_q, hidden)), (gg + "indexer.k_proj.weight", (idx_k, hidden))], _concat),
            )
        else:
            out = ml + "linear_attn."
            qkv_z_forms = (
                [(gg + "attn_qkv_gate.weight", (qkv_rows + v_rows, hidden))],
                [(gg + "attn_qkv.weight", (qkv_rows, hidden)), (gg + "attn_gate.weight", (v_rows, hidden))],
            )
            ba_forms = (
                [(gg + "ssm_beta_alpha.weight", (2 * nv, hidden))],
                [(gg + "ssm_beta.weight", (nv, hidden)), (gg + "ssm_alpha.weight", (nv, hidden))],
            )

            def join_gdn(n_qkv_z):
                return lambda *parts: gdn_inputs(_concat(*parts[:n_qkv_z]), _concat(*parts[n_qkv_z:]))

            choose(out + "in_proj_qkvzab.weight", (qkv_rows + v_rows + 2 * nv, hidden),
                   *((qkv_z + ba, join_gdn(len(qkv_z))) for qkv_z in qkv_z_forms for ba in ba_forms))
            conv_kernel = cfg["linear_conv_kernel_dim"]
            direct(out + "conv1d_weight", gg + "ssm_conv1d.weight", (qkv_rows, 1, conv_kernel),
                   lambda x: qkv_order(x)[:, None, :], (qkv_rows, conv_kernel))
            direct(out + "A_log", gg + "ssm_a", (nv,), a_log)
            direct(out + "dt_bias", gg + "ssm_dt.bias", (nv,), lambda x: v_order(x, 1))
            direct(out + "norm.weight", gg + "ssm_norm.weight", (vd,))
            direct(out + "out_proj.weight", gg + "ssm_out.weight", (hidden, v_rows), lambda x: v_order(x, axis=1))

        if i + 1 in ple_ids:
            out = ml + "ple."
            pe = cfg["ple_embed_dim"]
            direct(out + "key_proj.weight", gg + "ple_key.weight", (streams, pe))
            direct(out + "value_proj.weight", gg + "ple_value.weight", (hidden, pe))
            for kind in ("key", "query", "conv"):
                reshape_or_direct(out + f"norm_{kind}.weight", gg + f"ple_norm_{kind}.weight", (streams,), (hc, hidden))
            kernel = cfg["ple_conv_kernel_size"]
            reshape_or_direct(out + "conv1d_weight", gg + "ple_conv1d.weight", (streams, 1, kernel), (streams, kernel))

        out = ml + "mlp."
        direct(out + "gate.weight", gg + "ffn_gate_inp.weight", (n_experts, hidden))
        shape = (n_experts, 2 * inter, hidden)
        half = (n_experts, inter, hidden)
        choose(out + "moe_gate_up_proj.weight", shape,
               ([(gg + "ffn_gate_up_exps.weight", shape)], _identity),
               ([(gg + "ffn_gate_exps.weight", half), (gg + "ffn_up_exps.weight", half)],
                lambda gate, up: _concat(gate, up, axis=1)))
        direct(out + "moe_down_proj.weight", gg + "ffn_down_exps.weight", (n_experts, hidden, inter))
        shared_shape = (shared, hidden)
        choose(out + "shared_expert.gate_up_proj.weight", (2 * shared, hidden),
               ([(gg + "ffn_gate_shexp.weight", shared_shape), (gg + "ffn_up_shexp.weight", shared_shape)], _concat))
        direct(out + "shared_expert.down_proj.weight", gg + "ffn_down_shexp.weight", (hidden, shared))
        reshape_or_direct(out + "shared_expert_gate.weight", gg + "ffn_gate_inp_shexp.weight", (1, hidden), (hidden,))

    return parameters


def decode_tensor(tensor, dtype, slab_rows=2048, max_rows=None):
    """Decode in slabs, optionally returning just the first ``max_rows`` logical rows."""
    gguf = gguf_api()
    shape = shape_of(tensor)
    raw = tensor.data.reshape(-1, tensor.data.shape[-1])
    if len(raw) != int(np.prod(shape[:-1], dtype=np.int64)) or slab_rows <= 0:
        raise ValueError(f"{tensor.name}: incompatible GGUF byte shape or slab size")
    if max_rows is not None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        raw = raw[:max_rows]
        shape = (len(raw), shape[-1])
    out = np.empty(shape, dtype=dtype)
    rows = out.reshape(-1, shape[-1])
    for i in range(0, len(rows), slab_rows):
        try:
            rows[i:i + slab_rows] = gguf.dequantize(raw[i:i + slab_rows], tensor.tensor_type)
        except NotImplementedError as err:
            raise ValueError(f"{tensor.name}: gguf cannot decode {tensor.tensor_type.name}") from err
    return out
