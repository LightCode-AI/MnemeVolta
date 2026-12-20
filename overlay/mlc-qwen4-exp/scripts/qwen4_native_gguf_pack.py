#!/usr/bin/env python3
"""Pack a Qwen4Exp Q4_K_M GGUF as two MLC rank caches.

The CPU packer never requantizes GGML blocks. It writes rank-local uint8 block
streams, int32 row descriptors and int32 activation gathers. Ordinary floating
parameters use FP16, except the GDN controls kept in FP32. The original PLE shard
and tokenizer files are hard-linked; all inputs must be on the output volume.

Without --output this checks headers only; --layout-output also writes the
compile ABI manifest. After packing, only the layout inside --output is final.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path


LAYOUT_FILE = "gguf-native-layout.json"
_MODEL_DIR = Path(__file__).resolve().parents[1] / "python/mlc_llm/model/qwen4_moe"
_CACHE_SHARD_BYTES = 256 << 20


def _load(path):
    # Do not import mlc_llm: that package initializes TVM/native libraries.
    name = "_qwen4_native_pack_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _write_cache(directory, tensors, totals, *, shard_bytes=_CACHE_SHARD_BYTES):
    """Emit TVM TensorCacheMetadata's raw format, without a TVM dependency."""
    if shard_bytes < 1:
        raise ValueError("Cache shard size must be positive")
    directory.mkdir()
    files, names = [], set()
    out = None
    try:
        for name, value in tensors:
            if name in names:
                raise ValueError(f"Duplicate rank tensor {name}")
            names.add(name)
            if not value.flags.c_contiguous or value.dtype.name not in ("uint8", "int32", "float16", "float32"):
                raise ValueError(f"{name}: expected a contiguous raw uint8/int32/float16/float32 tensor")
            if out is None or rec["nbytes"] + value.nbytes > shard_bytes:
                if out is not None:
                    out.close()
                    rec["md5sum"] = digest.hexdigest()
                rec = {"dataPath": f"params_shard_{len(files)}.bin", "format": "raw-shard",
                       "nbytes": 0, "records": []}
                out = (directory / rec["dataPath"]).open("xb")
                digest = hashlib.md5(usedforsecurity=False)  # TVM cache file metadata
                files.append(rec)
            rec["records"].append({"name": name, "shape": list(value.shape), "dtype": value.dtype.name,
                                   "format": "raw", "nbytes": value.nbytes, "byteOffset": rec["nbytes"]})
            raw = memoryview(value).cast("B")
            if out.write(raw) != value.nbytes:
                raise OSError(f"Short write of {name}")
            digest.update(raw)
            rec["nbytes"] += value.nbytes
            del raw, value
        if out is not None:
            out.close()
            rec["md5sum"] = digest.hexdigest()
    finally:
        if out is not None:
            out.close()
    byte_count = sum(rec["nbytes"] for rec in files)
    if (len(names), byte_count) != (totals["ParamSize"], totals["ParamBytes"]):
        raise ValueError(f"{directory.name}: cache counts differ from layout estimate")
    _write_json(directory / "tensor-cache.json", {"metadata": totals, "records": files})


def _source_hashes(path, filenames):
    expected = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?([^/\\]+)", line)
        if match is None or match[2] in expected:
            raise ValueError(f"Invalid or duplicate SHA256SUMS entry: {line!r}")
        expected[match[2]] = match[1].lower()
    if set(expected) != set(filenames):
        raise ValueError("SHA256SUMS must describe exactly the two supplied GGUF filenames")
    return expected


def _verify_hash(path, expected):
    print(f"Verifying SHA-256 of {path.name}", file=sys.stderr, flush=True)
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def _plain_filename(name):
    return isinstance(name, str) and name not in ("", ".", "..") and not re.search(r"[/\\:]", name)


def _chat_config(path):
    chat = json.loads(path.read_text(encoding="utf-8"))
    if (chat.get("model_type"), chat.get("quantization"), chat.get("pipeline_parallel_stages", 1)) != (
        "qwen4_moe", "q4f16_1", 1
    ):
        raise ValueError("Use a prepared qwen4_moe q4f16_1 chat config with one pipeline stage")
    cfg = chat["model_config"]
    if chat.get("tensor_parallel_shards") != 2 or cfg.get("tensor_parallel_shards") != 2:
        raise ValueError("The prepared chat config must use two TP ranks")
    if cfg.get("ngram_table_on_disk") is not True:
        raise ValueError("The prepared chat config must use on-disk PLE")
    names = chat["tokenizer_files"]
    if (not isinstance(names, list) or not all(_plain_filename(n) for n in names)
            or len(set(names)) != len(names) or "tokenizer.json" not in names):
        raise ValueError("Expected unique plain tokenizer filenames, including tokenizer.json")
    chat["quantization"] = "gguf_q4_k_m"
    return chat


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf_shards", nargs=2, type=Path, help="Q4_K_M main and PLE shards")
    parser.add_argument("--weights", type=Path, help="versioned source manifest (main, PLE in that order)")
    parser.add_argument("--chat-config", type=Path, required=True, help="prepared TP2 q4f16_1 mlc-chat-config.json")
    parser.add_argument("--source-sha256", type=Path, help="sha256sum file; verified before publishing an output")
    parser.add_argument("--source-selection", default="user-selected", help="GGUF provenance selection label")
    parser.add_argument("--source-repository", help="optional original GGUF repository")
    parser.add_argument("--source-revision", help="optional original GGUF repository revision")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="pack and publish a new checkpoint directory")
    mode.add_argument("--layout-output", type=Path, help="write only a provisional compile layout JSON")
    parser.add_argument("--slab-rows", type=int, default=2048, help="rows per CPU packing slab")
    args = parser.parse_args(argv)
    if args.slab_rows < 1:
        parser.error("--slab-rows must be positive")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error(f"refusing to overwrite {args.output}")
    if sys.byteorder != "little":
        parser.error("the MLC raw rank caches require a little-endian host")

    adapter = _load(_MODEL_DIR / "qwen4_gguf.py")
    native = _load(_MODEL_DIR / "qwen4_native_gguf_layout.py")
    legacy = _load(Path(__file__).with_name("qwen4_gguf_to_mlc.py"))
    chat = _chat_config(args.chat_config)
    cfg = chat["model_config"]
    if args.weights:
        if args.source_sha256 or args.source_repository or args.source_revision or args.source_selection!='user-selected':
            parser.error('do not mix the weights manifest and legacy provenance flags')
        checker = _load(Path(__file__).with_name('qwen4_weight_plan.py'))
        source = checker.manifest(args.weights)
        inputs = [checker.local_file(path.absolute().parent, path) for path in args.gguf_shards]
        if inputs[0].samefile(inputs[1]):
            raise ValueError('main and PLE refer to the same file')
        if checker.digest(args.chat_config.parent/'tokenizer.json') != source['tokenizer_sha256']:
            raise ValueError('tokenizer-compat digest does not match source manifest')
        plan, layout, tensors, ple_path, ple, totals = checker.prepare_pair(
            sys.modules[__name__], adapter, native, legacy, source, inputs, chat,
            header_only=args.output is None)
        sources = {name for item in plan for name in item.sources}
        chat['native_weight_id'] = source['id']
        hashes = {}  # prepare_pair verifies both complete shards before mapping
    else:
        reader, tensors, (ple_path, ple_tensor) = native.open_q4_k_m(
            adapter, args.gguf_shards, header_only=args.output is None, ple_types=(20,)
        )
        if args.output:
            native._self_test_block_constants(adapter.gguf_api())
        legacy._check_metadata(reader, cfg, adapter.metadata)
        ple = legacy._check_ple(ple_path, ple_tensor, reader, cfg, adapter)
        plan, layout = native.build_layout(adapter, cfg, tensors, ranks=2)
        sources = {name for item in plan for name in item.sources}
        skipped = sorted(tensors.keys() - sources)
        layers = adapter.metadata(reader, "qwen4exp.block_count")
        mtp = tuple(f"blk.{i}." for i in range(cfg["num_hidden_layers"], layers))
        unmapped = [name for name in skipped if not name.startswith(mtp)]
        if unmapped:
            raise ValueError(f"Refusing to omit unmapped non-MTP tensors: {unmapped}")

        # Canonical order is always main, PLE, regardless of CLI argument order.
        inputs = sorted(args.gguf_shards, key=lambda p: p == ple_path)
        if len({p.name for p in inputs}) != 2:
            raise ValueError("The main and PLE GGUF must have distinct filenames")
        hashes = _source_hashes(args.source_sha256, [p.name for p in inputs]) if args.source_sha256 else {}
        layout["provenance"] = {
            "selection": args.source_selection,
            "source_flavor": "UD-Q4_K_M",
            "excluded_mtp_tensors": len(skipped),
            "shards": [
                {"role": role, "file": p.name, "nbytes": p.stat().st_size,
                 **({"sha256": hashes[p.name]} if p.name in hashes else {})}
                for p, role in zip(inputs, ("main", "ple"), strict=True)
            ],
        }
        for field, value in (("repository", args.source_repository), ("revision", args.source_revision)):
            if value:
                layout["provenance"][field] = value
        totals = [native.rank_totals(plan, layout, cfg, rank) for rank in range(2)]
    print(json.dumps({
        "modules": len(layout["modules"]), "source_tensor_types": Counter(adapter.tensor_type(tensors[n])
                                                                          for n in sorted(sources)),
        "rank_totals": totals, "ple": ple, "provenance": layout["provenance"],
    }, indent=2), flush=True)
    if args.layout_output:
        _write_json(args.layout_output, layout)
    if args.output is None:
        return

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    required = sum(t['ParamBytes'] for t in totals) + (1 << 30)
    if shutil.disk_usage(output.parent).free < required:
        raise OSError(f'insufficient free disk space: {required} bytes required')
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        for name in chat["tokenizer_files"]:
            os.link((args.chat_config.parent / name).resolve(strict=True), stage / name)
        os.link(ple_path.resolve(strict=True), stage / ple["file"])
        _write_json(stage / "mlc-chat-config.json", chat)
        _write_json(stage / "mlc-disk-tables.json", {"tables": [ple]})
        for p in inputs:
            if p.name in hashes:
                _verify_hash(p, hashes[p.name])
        for rank, total in enumerate(totals):
            print(f"Packing rank {rank}: {total['ParamBytes']:,} bytes", file=sys.stderr, flush=True)
            _write_cache(stage / f"shard-{rank}", native.iter_tensors(
                adapter, plan, layout, cfg, tensors, rank, slab_rows=args.slab_rows
            ), total)
        if args.weights:
            layout['rank_index_sha256'] = [checker.digest(stage/f'shard-{r}/tensor-cache.json') for r in range(2)]
        _write_json(stage / LAYOUT_FILE, layout)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {output}")
        stage.rename(output)
    print(f"Published original GGML blocks and unchanged PLE at {output}", flush=True)


if __name__ == "__main__":
    main()
