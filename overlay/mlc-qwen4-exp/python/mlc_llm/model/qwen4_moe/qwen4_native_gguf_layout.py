"""NumPy-only, block-preserving Qwen4Exp GGUF layout for MLC TP1/TP2.

The dense GGUF adapter is the authority for fused row order. This packer runs
its transforms on row IDs rather than float weights. Column sharding copies
entire GGML blocks, using an activation gather only when block order alone
cannot reproduce the semantic order. PLE stays in its original GGUF shard.
"""

from dataclasses import dataclass
from math import prod

import numpy as np

FORMAT = "gguf_q4_k_m"
SOURCE_FILE_TYPE = 15
SCHEMA_VERSION = 1
# GGML type ID -> (logical values, bytes) per original block.
BLOCKS = {
    0: (1, 4),    # F32
    1: (1, 2),    # F16
    8: (32, 34),  # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    23: (256, 136),  # IQ4_XS
    30: (1, 2),  # BF16
}
FLOAT_TYPES = {0, 1, 30}
_ROW_MASK = (1 << 32) - 1


def dense_dtype(name):
    # TVM keeps these GDN controls in FP32 even when matrix activations are FP16.
    return np.float32 if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")) else np.float16


def type_id(tensor):
    """Accept both header-only descriptors and mmap GGUF tensor records."""
    return int(tensor.type_id if hasattr(tensor, "type_id") else tensor.tensor_type)


def open_q4_k_m(adapter, paths, *, header_only, ple_types=(20,), headers=None):
    """The legacy entry point accepts only IQ4_NL. Other codecs require a verified plan."""
    if len(paths) != 2 or len({p.resolve() for p in paths}) != 2:
        raise ValueError("Need distinct Q4_K_M main and PLE GGUF shards")
    if headers is not None and (not header_only or len(headers) != len(paths)):
        raise ValueError("Cached GGUF headers are only valid for a complete preflight pair")
    gguf = None if header_only else adapter.gguf_api()
    by_split = {}
    for index, path in enumerate(paths):
        if header_only:
            reader = adapter.read_header(path) if headers is None else headers[index]
        else:
            reader = gguf.GGUFReader(path)
        if not header_only and reader.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError(f"{path}: only little-endian GGUF is supported")
        split = adapter.metadata(reader, "split.no")
        if split not in (0, 1) or split in by_split or adapter.metadata(reader, "split.count") != 2:
            raise ValueError(f"{path}: invalid two-shard metadata (split.no={split})")
        by_split[split] = path, reader
    first, (ple_path, last) = by_split[0][1], by_split[1]
    if adapter.metadata(first, "general.architecture") != adapter.ARCH or adapter.metadata(
        first, "general.file_type"
    ) != SOURCE_FILE_TYPE:
        raise ValueError(f"Expected {adapter.ARCH} Q4_K_M (GGUF file type {SOURCE_FILE_TYPE})")
    if adapter.metadata(last, "general.architecture", adapter.ARCH) != adapter.ARCH:
        raise ValueError("Conflicting architecture in second GGUF shard")
    if (len(last.tensors) != 1 or last.tensors[0].name != adapter.PLE_TENSOR or
            type_id(last.tensors[0]) not in ple_types or type_id(last.tensors[0]) not in (20, 6)):
        raise ValueError(f"Expected IQ4_NL or enabled Q5_0 PLE-only second shard; allowed IDs: {ple_types}")
    tensors = {t.name: t for t in first.tensors}
    if len(tensors) != len(first.tensors) or adapter.PLE_TENSOR in tensors:
        raise ValueError("Duplicate GGUF tensor name")
    count = len(tensors) + 1
    if adapter.metadata(first, "split.tensors.count") != count or adapter.metadata(
        last, "split.tensors.count", count
    ) != count:
        raise ValueError("The two GGUF shards do not match split.tensors.count")
    if not any(type_id(t) == 12 for t in tensors.values()):
        raise ValueError("No Q4_K tensors found in main GGUF shard")
    return first, tensors, (ple_path, last.tensors[0])


VOCAB_WEIGHTS = ("model.embed_tokens.weight", "lm_head.weight")


def _shard_spec(name, cfg):
    """MLC TP axis and full (not rank-local) segment lengths, if any."""
    if name in VOCAB_WEIGHTS:
        return 0, None
    if name.endswith(".self_attn.c_attn.weight"):
        d = cfg["head_dim"]
        q, kv = 2 * cfg["num_attention_heads"] * d, cfg["num_key_value_heads"] * d
        return 0, (q, kv, kv)
    if name.endswith((".self_attn.o_proj.weight", ".linear_attn.out_proj.weight")):
        return 1, None
    if name.endswith((".linear_attn.in_proj_qkvzab.weight", ".linear_attn.conv1d_weight")):
        qk = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
        nv = cfg["linear_num_value_heads"]
        v = nv * cfg["linear_value_head_dim"]
        return 0, (qk, qk, v, v, nv, nv) if name.endswith(".in_proj_qkvzab.weight") else (qk, qk, v)
    if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
        return 0, None
    if name.endswith(".mlp.moe_gate_up_proj.weight"):
        return 1, (cfg["moe_intermediate_size"],) * 2
    if name.endswith(".mlp.moe_down_proj.weight"):
        return 2, None
    if name.endswith(".mlp.shared_expert.gate_up_proj.weight"):
        return 0, (cfg["shared_expert_intermediate_size"],) * 2
    if name.endswith(".mlp.shared_expert.down_proj.weight"):
        return 1, None
    return None, None


def _rank_slice(width, segments, rank, ranks):
    segments = segments or (width,)
    if sum(segments) != width or any(s <= 0 or s % ranks for s in segments):
        raise ValueError(f"Cannot split {width} channels ({segments}) across {ranks} ranks")
    starts = np.cumsum((0, *segments[:-1]), dtype=np.int64)
    parts = [np.arange(i + (n // ranks) * rank, i + (n // ranks) * (rank + 1), dtype=np.int64)
             for i, n in zip(starts, segments, strict=True)]
    return np.concatenate(parts)


def _shard_indices(item, cfg, rank, ranks):
    shape = item.shape
    axis, segments = _shard_spec(item.name, cfg)
    if ranks == 1 or axis is None:
        return tuple(shape), None, None
    local = list(shape)
    indices = _rank_slice(shape[axis], segments, rank, ranks)
    local[axis] = indices.size
    return tuple(local), axis, indices


def _v_out(item):
    return item.name.endswith(".linear_attn.out_proj.weight")


def _semantic_columns(adapter, item, cfg, rank, ranks):
    """For local semantic columns, return their original GGUF columns."""
    k = item.shape[-1]
    columns = np.arange(k, dtype=np.int64)
    if _v_out(item):
        columns = adapter._ungroup_v(  # pylint: disable=protected-access
            columns, cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
        )
    _, axis, indices = _shard_indices(item, cfg, rank, ranks)
    return columns[indices] if axis == len(item.shape) - 1 else columns


def _physical_blocks(name, columns, width, block):
    """Return source block IDs, then stored column -> local semantic column.

    When each requested block is already contiguous and in-block ordered, choose
    arbitrary whole-block order to make the runtime gather identity. Otherwise
    select whole source blocks in original order and gather the activations.
    Even gather cannot repair a block whose values are split across ranks.
    """
    k = len(columns)
    if width % block or k % block:
        raise ValueError(f"{name}: widths {width}/{k} do not align with GGML block width {block}")
    all_cols = columns.reshape(-1, block)
    block_ids = all_cols[:, 0] // block
    intra = np.arange(block, dtype=np.int64)
    if np.array_equal(all_cols, block_ids[:, None] * block + intra):
        return block_ids, np.arange(k, dtype=np.int32)
    block_ids = np.unique(columns // block)
    if block_ids.size * block != k:
        raise ValueError(f"{name}: TP partition crosses a GGML block of {block} values; cannot preserve bytes")
    semantic = np.empty(width, dtype=np.int32)
    semantic[columns] = np.arange(k, dtype=np.int32)
    return block_ids, semantic[(block_ids[:, None] * block + intra).ravel()]


def _rank_rows(adapter, item, tensors, cfg, rank, ranks):
    # Encode a flattened source index and a row index in one value. Reuse
    # build_plan's row transforms on one-column arrays, never on full weights.
    synthetic = []
    for over, name in enumerate(item.sources):
        shape = adapter.shape_of(tensors[name])
        nrows = prod(shape[:-1])
        if nrows > 1 << 32 or shape[-1] != item.shape[-1]:
            raise ValueError(f"{name}: incompatible native parameter shape {shape}")
        idx = np.arange(nrows, dtype=np.int64) + (over << 32)
        synthetic.append(idx.reshape(*shape[:-1], 1))
    # ssm_out's only nontrivial transform affects columns and is handled
    # separately, with physical blocks rather than projected float values.
    if _v_out(item) or (len(synthetic) == 1 and synthetic[0].shape != (*item.shape[:-1], 1)
                       and synthetic[0].size == prod(item.shape[:-1])):
        rows = synthetic[0].reshape(*item.shape[:-1], 1)
    else:
        rows = item.transform(*synthetic)
    if rows.shape != (*item.shape[:-1], 1):
        raise ValueError(f"{item.name}: unexpected transformed row shape {rows.shape}")
    _, axis, indices = _shard_indices(item, cfg, rank, ranks)
    if axis is not None and axis < len(item.shape) - 1:
        rows = rows.take(indices, axis=axis)
    return rows.ravel()


@dataclass(frozen=True)
class RankPacking:
    """Temporary recipe for one parameter and rank; no source payloads."""

    shape: tuple
    bytes_used: int
    row_ids: np.ndarray
    columns: np.ndarray
    # In source order: (source block indices, width in bytes per block).
    blocks: tuple


def rank_packing(adapter, item, tensors, cfg, rank, ranks):
    shape, _, _ = _shard_indices(item, cfg, rank, ranks)
    semantic = _semantic_columns(adapter, item, cfg, rank, ranks)
    row_ids = _rank_rows(adapter, item, tensors, cfg, rank, ranks)
    src_counts = np.bincount(row_ids >> 32, minlength=len(item.sources))
    columns, bytes_used, blocks = None, 0, []
    for name, count in zip(item.sources, src_counts, strict=True):
        t = type_id(tensors[name])
        if t not in BLOCKS:
            raise ValueError(f"{name}: unsupported GGML type ID {t}")
        block, nbytes = BLOCKS[t]
        ids, gather = _physical_blocks(name, semantic, item.shape[-1], block)
        if count:
            if columns is not None and not np.array_equal(columns, gather):
                raise ValueError(f"{item.name}: mixed row formats require different column gathers")
            columns = gather
            bytes_used += int(count) * len(ids) * nbytes
        blocks.append((ids, nbytes))
    if not 0 < bytes_used <= np.iinfo(np.int32).max or columns is None:
        raise ValueError(f"{item.name}: pack cannot be addressed by signed int32 byte offsets")
    return RankPacking(shape, bytes_used, row_ids, columns, tuple(blocks))


def _native(item, tensors):
    types = {type_id(tensors[name]) for name in item.sources}
    # The model wrappers implement linear/embedding/experts, not norms, GDN
    # decay/conv, etc. The only F16/BF16 matrices here have a linear wrapper.
    if item.name.endswith(".weight") and len(item.shape) in (2, 3) and types != {0}:
        return True
    if not types <= FLOAT_TYPES:
        raise ValueError(f"{item.name}: refusing to materialize quantized weights as a dense parameter")
    return False


def build_layout(adapter, cfg, tensors, ranks=2):
    """Return dense-plan entries and the rank-independent compile ABI manifest."""
    if ranks not in (1, 2):
        raise ValueError("Qwen4 native layout supports TP1 or TP2")
    plan = adapter.build_plan(
        {**cfg, "tensor_parallel_shards": 1}, {n: adapter.shape_of(t) for n, t in tensors.items()}
    )
    modules = {}
    for item in plan:
        if not _native(item, tensors):
            _shard_indices(item, cfg, 0, ranks)
            continue
        shape, packed_bytes = None, 0
        for r in range(ranks):
            recipe = rank_packing(adapter, item, tensors, cfg, r, ranks)
            shape = recipe.shape
            packed_bytes = max(packed_bytes, recipe.bytes_used)
            del recipe
        spec = {"shape": list(shape), "packed_bytes": packed_bytes}
        if ranks == 2 and item.name in VOCAB_WEIGHTS:
            spec["vocab_sharded"] = True
        modules[item.name.removesuffix(".weight")] = spec
    return plan, {
        "schema_version": SCHEMA_VERSION,
        "format": FORMAT,
        "source_file_type": SOURCE_FILE_TYPE,
        "tensor_parallel_shards": ranks,
        "modules": modules,
        **({"vocab_shard_policy": "contiguous-rows-TP2"} if ranks == 2 else {}),
    }


def rank_totals(plan, layout, cfg, rank):
    """Get cache record count and precise bytes, including replicated parameters."""
    ranks = layout["tensor_parallel_shards"]
    if not 0 <= rank < ranks:
        raise ValueError(f"Invalid layout rank {rank}")
    num_records, byte_count, logical_values = 0, 0, 0
    for item in plan:
        shape, _, _ = _shard_indices(item, cfg, rank, ranks)
        logical_values += prod(shape)
        spec = layout["modules"].get(item.name.removesuffix(".weight"))
        if spec is None:
            num_records += 1
            byte_count += np.dtype(dense_dtype(item.name)).itemsize * prod(shape)
        else:
            num_records += 3
            byte_count += spec["packed_bytes"] + 8 * prod(shape[:-1]) + 4 * shape[-1]
            if spec.get("vocab_sharded") and item.name == "model.embed_tokens.weight":
                num_records += 1
                byte_count += np.dtype(np.int32).itemsize
    return {"ParamSize": num_records, "ParamBytes": byte_count, "BitsPerParam": 8 * byte_count / logical_values}


def _packed_rows(adapter, tensor):
    block, nbytes = BLOCKS[type_id(tensor)]
    shape = adapter.shape_of(tensor)
    raw = tensor.data
    cols = shape[-1] // block * nbytes
    if not raw.flags.c_contiguous or raw.nbytes != prod(shape[:-1]) * cols:
        raise ValueError(f"{tensor.name}: invalid GGUF row byte shape")
    return raw.view(np.uint8).reshape(-1, cols)


def pack_parameter(adapter, item, tensors, cfg, rank, ranks, packed_bytes, *, slab_rows=2048):
    """Copy original block bytes; peak scratch is a slab plus one logical pack."""
    if slab_rows < 1:
        raise ValueError("slab_rows must be positive")
    recipe = rank_packing(adapter, item, tensors, cfg, rank, ranks)
    if not recipe.bytes_used <= packed_bytes <= np.iinfo(np.int32).max:
        raise ValueError(f"{item.name}: pack size disagrees with layout")
    packed = np.empty(packed_bytes, dtype=np.uint8)
    metadata = np.empty((len(recipe.row_ids), 2), dtype=np.int32)
    offset = 0
    for source, (name, (block_ids, nbytes)) in enumerate(zip(item.sources, recipe.blocks, strict=True)):
        positions = np.flatnonzero((recipe.row_ids >> 32) == source)
        if not positions.size:
            continue
        raw = _packed_rows(adapter, tensors[name]).reshape(-1, adapter.shape_of(tensors[name])[-1]
                                                           // BLOCKS[type_id(tensors[name])][0], nbytes)
        row_bytes = len(block_ids) * nbytes
        consecutive = np.array_equal(block_ids, np.arange(block_ids[0], block_ids[0] + len(block_ids)))
        for start in range(0, positions.size, slab_rows):
            dst = positions[start:start + slab_rows]
            src = recipe.row_ids[dst] & _ROW_MASK
            end = offset + len(dst) * row_bytes
            output = packed[offset:end].reshape(len(dst), len(block_ids), nbytes)
            if consecutive:
                output[:] = raw[src, block_ids[0]:block_ids[0] + len(block_ids)]
            else:
                output[:] = raw[src[:, None], block_ids]
            metadata[dst, 0] = np.arange(offset, end, row_bytes, dtype=np.int32)
            metadata[dst, 1] = type_id(tensors[name])
            offset = end
    if offset != recipe.bytes_used:
        raise ValueError(f"{item.name}: pack did not write its planned byte count")
    # Byte offsets may be non-monotonic in logical output order. Shards with
    # different mixed-row sizes share an ABI length, padding only the tail.
    packed[offset:] = 0
    return packed, metadata, recipe.columns


def iter_tensors(adapter, plan, layout, cfg, tensors, rank, *, slab_rows=2048):
    """Yield one rank's params lazily; no full float main-weight tensor exists."""
    ranks = layout["tensor_parallel_shards"]
    if not 0 <= rank < ranks:
        raise ValueError(f"Invalid layout rank {rank}")
    for item in plan:
        module = item.name.removesuffix(".weight")
        spec = layout["modules"].get(module)
        if spec is not None:
            packed, rows, columns = pack_parameter(
                adapter, item, tensors, cfg, rank, ranks, spec["packed_bytes"], slab_rows=slab_rows
            )
            yield module + ".packed", packed
            del packed
            yield module + ".rows", rows
            yield module + ".columns", columns
            if spec.get("vocab_sharded") and item.name == "model.embed_tokens.weight":
                yield module + ".vocab_start", np.asarray([rank * spec["shape"][0]], dtype=np.int32)
            continue
        inputs = [adapter.decode_tensor(tensors[n], np.float32, slab_rows) for n in item.sources]
        value = item.transform(*inputs)
        if value.shape != item.shape:
            raise ValueError(f"{item.name}: raw shape {value.shape} differs from {item.shape}")
        _, axis, indices = _shard_indices(item, cfg, rank, ranks)
        if axis is not None:
            value = value.take(indices, axis=axis)
        yield item.name, np.ascontiguousarray(value, dtype=dense_dtype(item.name))


def _self_test_block_constants(gguf):
    """Catch a mismatch with the little-endian writer's installed gguf library."""
    for t, size in BLOCKS.items():
        if gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(t)] != size:
            raise ValueError(f"GGUF library has a conflicting GGML block size for type {t}")
