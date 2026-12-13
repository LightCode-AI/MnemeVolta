#!/usr/bin/env python3
"""Create a TP2 cache with sharded vocabulary rows without changing any GGML block."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

MODULES = ("model.embed_tokens", "lm_head")
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
          14: (256, 210), 23: (256, 136), 30: (1, 2)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_array(rank_dir, owner, record):
    with (rank_dir / owner["dataPath"]).open("rb") as f:
        f.seek(record["byteOffset"])
        data = f.read(record["nbytes"])
    if len(data) != record["nbytes"] or record["format"] != "raw":
        raise ValueError(f"invalid raw tensor: {record['name']}")
    return np.frombuffer(data, dtype=np.dtype(record["dtype"]).newbyteorder("<")).reshape(record["shape"])


def slice_packed(data, rows, begin, end, width):
    """Copy exact original rows, including mixed-type layouts (no rounding)."""
    old = rows[begin:end]
    sizes = np.empty(len(old), dtype=np.int64)
    supported = np.zeros(len(old), dtype=bool)
    for kind, (block, b) in BLOCKS.items():
        match = old[:, 1] == kind
        if match.any():
            if width % block:
                raise ValueError(f"column width does not align with {kind}")
            sizes[match] = width // block * b
            supported |= match
    if not supported.all() or np.any(old[:, 0] < 0) or np.any(old[:, 0] + sizes > len(data)):
        raise ValueError("row descriptors exceed packed data")
    count = int(sizes.sum())
    out = np.empty(count, dtype="uint8")
    meta = np.empty_like(old)
    meta[:, 0] = np.cumsum(sizes) - sizes
    meta[:, 1] = old[:, 1]
    if np.all(old[1:, 0] == old[:-1, 0] + sizes[:-1]):
        out[:] = data[int(old[0, 0]):int(old[0, 0]) + count]
    else:
        for i, (src, dst, n) in enumerate(zip(old[:, 0], meta[:, 0], sizes, strict=True)):
            out[dst:dst + n] = data[src:src + n]
    return out, meta


def create_shard(source, output, rank, layout):
    cache = read_json(source / "tensor-cache.json")
    old_records = {r["name"]: (f, r) for f in cache["records"] for r in f["records"]}
    replacements = {}
    new_vocab_shapes = {}
    for module in MODULES:
        original = layout["modules"][module]
        h, w = original["shape"]
        half = h // 2
        if original.get("vocab_sharded") or half * 2 != h:
            raise ValueError("invalid global vocabulary shape")
        raw = load_array(source, *old_records[module + ".packed"])
        rows = load_array(source, *old_records[module + ".rows"])
        out, desc = slice_packed(raw, rows, rank * half, (rank + 1) * half, w)
        replacements.update({module + ".packed": out, module + ".rows": desc})
        if module == "model.embed_tokens":
            replacements[module + ".vocab_start"] = np.asarray([rank * half], dtype="<i4")
        new_vocab_shapes[module] = {"shape": [half, w], "packed_bytes": out.size, "vocab_sharded": True}

    output.mkdir()
    records = []
    for f in cache["records"]:
        keep = [r for r in f["records"] if r["name"] not in replacements]
        if keep:
            records.append({**f, "records": keep})
            os.link(source / f["dataPath"], output / f["dataPath"])
    for i, (name, array) in enumerate(replacements.items()):
        path = f"vocab-rank-{i}.bin"
        array.tofile(output / path)
        records.append({"dataPath": path, "format": "raw-shard", "nbytes": array.nbytes,
                        "md5sum": hashlib.md5(memoryview(array)).hexdigest(), "records": [
                            {"name": name, "shape": list(array.shape), "dtype": str(array.dtype),
                             "format": "raw", "nbytes": array.nbytes, "byteOffset": 0}
                        ]})
    cache["records"] = records
    cache["metadata"]["ParamSize"] = sum(len(f["records"]) for f in records)
    nbytes = sum(r["nbytes"] for f in records for r in f["records"])
    cache["metadata"]["ParamBytes"] = nbytes
    cache["metadata"].pop("BitsPerParam", None)
    write_json(output / "tensor-cache.json", cache)
    print(f"rank {rank}: {nbytes} parameter bytes; GGML vocabulary rows split without requantization")
    return new_vocab_shapes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    source = args.source.resolve()
    dest = args.output.resolve()
    layout = read_json(source / "gguf-native-layout.json")
    if dest.exists() or layout.get("format") != "gguf_q4_k_m" or layout.get("tensor_parallel_shards") != 2:
        p.error("requires a native TP2 source and new output directory")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}.") as temp:
        root = Path(temp) / "model"
        root.mkdir()
        new_layout = copy.deepcopy(layout)
        shapes = [create_shard(source / f"shard-{i}", root / f"shard-{i}", i, layout) for i in range(2)]
        if shapes[0] != shapes[1]:
            raise ValueError("rank vocabulary byte counts differ")
        new_layout["modules"].update(shapes[0])
        new_layout["vocab_shard_policy"] = "contiguous-rows-TP2"
        write_json(root / "gguf-native-layout.json", new_layout)
        for f in source.iterdir():
            if f.is_file() and f.name != "gguf-native-layout.json":
                os.link(f, root / f.name)
        root.rename(dest)


if __name__ == "__main__":
    main()
