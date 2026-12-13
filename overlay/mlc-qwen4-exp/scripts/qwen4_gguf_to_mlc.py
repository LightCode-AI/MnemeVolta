#!/usr/bin/env python3
"""Experimental offline import; not native GGUF execution.

Use the original pair of Unsloth UD-IQ4_XS shards (shard 2 is the IQ4_NL PLE):

    python scripts/qwen4_gguf_to_mlc.py main-00001-of-00002.gguf main-00002-of-00002.gguf \
        --config hf-snapshot/config.json \
        --output new-model-dir --device cuda:0

With --config, tokenizer assets default to hf-snapshot/tokenizer-compat/. Or
use --chat-config for existing MLC config/tokenizer assets. By default the CLI
only checks GGUF header metadata and shapes (even from short prefix dumps);
this requires NumPy but not TVM or gguf. Use --sample for a read-only CPU
mmap and decode of the first row per tensor type (requires gguf).

The --output path decodes the main checkpoint and re-quantizes it using MLC;
it does NOT preserve main IQ4_XS codes. PLE retains its original IQ4_NL GGUF
via a hardlink or symlink. Use an MLC runtime with GGUF-backed PLE gather
support. This run is text-only, dense-regime QSA, with no MTP head.
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path


def _check_sizes(model, plan):
    params = dict(model.export_tvm(spec=model.get_default_spec(), allow_extern=True)[1])
    names = {item.name for item in plan}
    if set(params) != names:
        missing = sorted(params.keys() - names)
        extra = sorted(names - params.keys())
        raise ValueError(f"GGUF mapping and MLC parameter set differ: missing={missing}, extra={extra}")
    for item in plan:
        if tuple(params[item.name].shape) != item.shape:
            raise ValueError(f"{item.name}: MLC expected {params[item.name].shape}, GGUF plan has {item.shape}")
    return params


def _check_metadata(reader, cfg, metadata):
    # The file's block count includes the MTP block; the MLC POC is trunk only.
    blocks = metadata(reader, "qwen4exp.block_count")
    mtp = metadata(reader, "qwen4exp.nextn_predict_layers", 0)
    if blocks != cfg["num_hidden_layers"] + mtp:
        raise ValueError(
            f"GGUF has {blocks} blocks ({mtp} MTP); MLC needs {cfg['num_hidden_layers']} trunk blocks"
        )
    recurrent = metadata(reader, "qwen4exp.attention.recurrent_layers")
    if recurrent is not None:
        expected = [(i + 1) % cfg["full_attention_interval"] != 0 for i in range(cfg["num_hidden_layers"])]
        if recurrent != expected + [False] * mtp:
            raise ValueError("GGUF and MLC recurrent layer schedules differ")
    checks = {
        "embedding_length": cfg["hidden_size"],
        "expert_count": cfg["num_experts"],
        "expert_used_count": cfg["num_experts_per_tok"],
        "attention.head_count": cfg["num_attention_heads"],
        "attention.head_count_kv": cfg["num_key_value_heads"],
        "attention.key_length": cfg["head_dim"],
        "attention.value_length": cfg["head_dim"],
        "hyper_connection.count": cfg["hc_count"],
        "hyper_connection.low_rank": cfg["hc_lowrank"],
        "ssm.group_count": cfg["linear_num_key_heads"],
        "ssm.time_step_rank": cfg["linear_num_value_heads"],
        "ssm.state_size": cfg["linear_key_head_dim"],
        "ssm.inner_size": cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"],
        "ssm.conv_kernel": cfg["linear_conv_kernel_dim"],
        "rope.dimension_count": int(cfg["partial_rotary_factor"] * cfg["head_dim"]),
        "ple.layers": [i - 1 for i in cfg["ple_layer_ids"]],
        "ple.ngram_size": cfg["ngram_size"],
        "ple.heads_per_ngram": cfg["heads_per_ngram"],
        "ple.conv_kernel": cfg["ple_conv_kernel_size"],
        "ple.eos_token_id": (
            cfg["ngram_eos_token_id"] if cfg.get("ngram_eos_token_id") is not None else cfg["eos_token_id"]
        ),
    }
    if recurrent is None:
        checks["full_attention_interval"] = cfg["full_attention_interval"]
    for suffix, expected in checks.items():
        key = f"qwen4exp.{suffix}"
        actual = metadata(reader, key)
        if actual is not None and actual != expected:
            raise ValueError(f"{key}: GGUF has {actual!r}, MLC expected {expected!r}")


def _check_ple(path, table, reader, cfg, adapter):
    if len(cfg["ple_layer_ids"]) != 1:
        raise ValueError("This PLE adapter supports exactly one n-gram table")
    rows, dim = adapter.shape_of(table)
    offsets = adapter.metadata(reader, "qwen4exp.ple.head_offsets", [])
    sizes = adapter.metadata(reader, "qwen4exp.ple.head_vocab_sizes", [])
    heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    if heads != len(offsets) or heads != len(sizes) or heads * dim != cfg["ple_embed_dim"]:
        raise ValueError("Unexpected PLE shape or n-gram metadata")
    if any(off < 0 or n <= 0 or off + n > rows for off, n in zip(offsets, sizes, strict=True)):
        raise ValueError("Invalid PLE head offsets or vocabulary sizes")
    return {
        "key": "qwen4_ngram_table_0",
        "source_format": "gguf",
        "file": path.name,
        "rows": rows,
        "dim": dim,
        "dtype": "float16",
    }


def _validate_hash_constants(reader, entry, config, adapter, model_module):
    sizes, offsets, rows = model_module.ngram_head_tables(config, 0)
    multipliers = model_module.ngram_layer_multipliers(config.vocab_size, config.ngram_size, 0, config.seed)
    expected = (offsets, sizes, multipliers, entry["dim"])
    keys = (
        "ple.head_offsets", "ple.head_vocab_sizes", "ple.layer_multipliers", "embedding_length_per_layer_input",
    )
    actual = tuple(adapter.metadata(reader, f"qwen4exp.{key}") for key in keys)
    if expected != actual or rows != entry["rows"]:
        raise ValueError("Qwen4 MLC's derived PLE hash constants or padded rows disagree with GGUF")


def _write_cache(output, config, params, plan, tensors, adapter, spec, quant, device_hint):
    import numpy as np
    from tvm import runtime
    from tvm.contrib import tvmjs
    from tvm.target import Target

    from mlc_llm.support.auto_device import detect_device

    device = detect_device(device_hint)
    if device is None:
        raise ValueError(f"Cannot use TVM conversion device {device_hint!r}")
    model, quantize = spec.quantize[quant.kind](config, quant)
    expected = dict(model.export_tvm(spec=model.get_default_spec(), allow_extern=True)[1])
    totals = {"ParamSize": 0, "ParamBytes": 0}

    def param_stream():
        with Target.from_device(device):
            for idx, item in enumerate(plan, 1):
                print(f"[{idx}/{len(plan)}] {item.name}", file=sys.stderr)
                dtype = params[item.name].dtype
                # Invert the folded decay in FP32 so a small negative GGUF
                # coefficient cannot round to zero before log(-x).
                decode_dtype = "float32" if item.name.endswith(".A_log") else dtype
                values = [adapter.decode_tensor(tensors[name], decode_dtype) for name in item.sources]
                decoded = item.transform(*values).astype(dtype, copy=False)
                del values
                if decoded.shape != item.shape:
                    raise ValueError(f"{item.name}: mapped shape {decoded.shape}, expected {item.shape}")
                src = runtime.tensor(np.ascontiguousarray(decoded), device=device)
                del decoded
                if item.name in quantize.param_map:
                    names = quantize.param_map[item.name]
                    converted = quantize.map_func[item.name](src)
                else:
                    names, converted = (item.name,), (src,)
                device.sync()
                del src
                for name, value in zip(names, converted, strict=True):
                    dst = expected.pop(name)
                    if tuple(dst.shape) != tuple(value.shape) or dst.dtype != str(value.dtype):
                        raise ValueError(f"{name}: q4f16_1 shape/dtype differs from exported MLC model")
                    cpu_data = value.copyto(runtime.cpu())
                    totals["ParamSize"] += 1
                    totals["ParamBytes"] += math.prod(value.shape) * runtime.DataType(value.dtype).itemsize
                    yield name, cpu_data
                del converted, value, cpu_data
        if expected:
            raise ValueError(f"Missing converted MLC parameters: {sorted(expected)}")

    count = sum(math.prod(item.shape) for item in plan)

    def cache_meta():
        return {**totals, "BitsPerParam": 8 * totals["ParamBytes"] / count}

    tvmjs.dump_tensor_cache(param_stream(), str(output), meta_data=cache_meta, encode_format="raw")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("main_shards", nargs=2, type=Path)
    config_args = parser.add_mutually_exclusive_group(required=True)
    config_args.add_argument("--config", type=Path, help="official Hugging Face config.json")
    config_args.add_argument("--chat-config", type=Path, help="prepared qwen4_moe q4f16_1 mlc-chat-config.json")
    parser.add_argument("--tokenizer-dir", type=Path, help="override HF tokenizer-compat path for --config")
    parser.add_argument("--device", default="cuda:0", help="TVM device used for MLC offline re-quantization")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="write a new directory; omitted = read-only preflight")
    mode.add_argument("--sample", action="store_true", help="read one payload row for each type, no TVM")
    args = parser.parse_args()

    if args.chat_config:
        chat = json.loads(args.chat_config.read_text(encoding="utf-8"))
        if chat.get("model_type") != "qwen4_moe" or chat.get("quantization") != "q4f16_1":
            raise ValueError("Use a prepared qwen4_moe q4f16_1 mlc-chat-config.json")
        text = chat["model_config"]
    else:
        chat = None
        config_json = json.loads(args.config.read_text(encoding="utf-8"))
        text = dict(config_json.get("text_config", config_json))
    text["ngram_table_on_disk"] = True
    if args.output:
        from mlc_llm.model.qwen4_moe import qwen4_gguf as adapter
    else:
        path = Path(__file__).resolve().parents[1] / "python/mlc_llm/model/qwen4_moe/qwen4_gguf.py"
        adapter_spec = importlib.util.spec_from_file_location("qwen4_gguf", path)
        adapter = importlib.util.module_from_spec(adapter_spec)
        sys.modules[adapter_spec.name] = adapter
        adapter_spec.loader.exec_module(adapter)

    reader, tensors, (ple_path, ple_tensor) = adapter.open_main_shards(
        args.main_shards, header_only=not (args.output or args.sample)
    )
    _check_metadata(reader, text, adapter.metadata)
    plan = adapter.build_plan(text, {name: adapter.shape_of(t) for name, t in tensors.items()})
    manifest_entry = _check_ple(ple_path, ple_tensor, reader, text, adapter)
    mapped = {source for item in plan for source in item.sources}
    skipped = sorted(tensors.keys() - mapped)
    blocks = adapter.metadata(reader, "qwen4exp.block_count")
    mtp_prefixes = tuple(f"blk.{i}." for i in range(text["num_hidden_layers"], blocks))
    not_mtp = [name for name in skipped if not name.startswith(mtp_prefixes)]
    if not_mtp:
        raise ValueError(f"Unrecognized non-MTP GGUF tensors: {not_mtp}")
    mode_name = "payload-sample" if args.sample else "preflight-only"
    type_counts = Counter(adapter.tensor_type(tensors[name]) for name in mapped)
    report = {
        "mode": "lossy-main-requantization" if args.output else mode_name,
        "main_source_tensor_types": dict(sorted(type_counts.items())),
        "main_source_tensors": len(mapped),
        "mapped_parameters_before_quantization": len(plan),
        "skipped_mtp_tensors": len(skipped),
        "ple": manifest_entry,
    }
    if args.sample:
        import numpy as np

        sample = {}
        for tensor in [*(tensors[name] for name in sorted(mapped)), ple_tensor]:
            dtype = adapter.tensor_type(tensor)
            if dtype in sample:
                continue
            row = adapter.decode_tensor(tensor, "float32", max_rows=1)
            if not np.all(np.isfinite(row)):
                raise ValueError(f"{tensor.name}: non-finite values in sampled row")
            sample[dtype] = {"name": tensor.name, "width": row.shape[-1], "abs_max": float(np.max(np.abs(row)))}
        report["decoded_rows_by_type"] = sample
    print(json.dumps(report, indent=2))
    if args.output is None:
        return

    from mlc_llm.model import MODELS
    from mlc_llm.model.qwen4_moe import qwen4_moe_model
    from mlc_llm.quantization import QUANTIZATION

    spec = MODELS["qwen4_moe"]
    quant = QUANTIZATION["q4f16_1"]

    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite existing output directory {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        # Rename a child, leaving the TemporaryDirectory root for its normal cleanup.
        staged = Path(temporary) / "model"
        staged.mkdir()
        if chat is None:
            from mlc_llm.interface.gen_config import TOKENIZER_FILES, gen_config

            tokenizer_dir = args.tokenizer_dir or args.config.parent / "tokenizer-compat"
            if not (tokenizer_dir / "tokenizer.json").is_file():
                raise ValueError(f"Missing tokenizer.json in {tokenizer_dir}")
            inputs = Path(temporary) / "inputs"
            inputs.mkdir()
            for name in TOKENIZER_FILES:
                if (tokenizer_dir / name).is_file():
                    shutil.copy2(tokenizer_dir / name, inputs / name)
            generation = args.config.parent / "generation_config.json"
            if generation.is_file():
                shutil.copy2(generation, inputs / generation.name)
            config_json["text_config"] = text
            (inputs / "config.json").write_text(json.dumps(config_json), encoding="utf-8")
            gen_config(
                inputs / "config.json", spec, quant, "qwen4_nothink", 2048, None, None, None,
                1, None, None, 1, staged,
            )
            chat = json.loads((staged / "mlc-chat-config.json").read_text(encoding="utf-8"))
        else:
            for name in chat["tokenizer_files"]:
                if Path(name).name != name:
                    raise ValueError(f"Expected a plain tokenizer filename, found {name!r}")
                shutil.copy2(args.chat_config.parent / name, staged / name)

        config = spec.config.from_dict(chat["model_config"])
        if not 0 < config.context_window_size <= min(2048, config.indexer_budget):
            raise ValueError("Prepare the MLC chat config for dense-regime QSA (context at most 2048)")
        _validate_hash_constants(reader, manifest_entry, config, adapter, qwen4_moe_model)
        model = spec.model(config)
        model.to(quant.model_dtype)
        params = _check_sizes(model, plan)
        link = staged / manifest_entry["file"]
        try:
            os.link(ple_path.resolve(strict=True), link)
        except OSError:
            link.symlink_to(ple_path.resolve(strict=True))
        (staged / "mlc-chat-config.json").write_text(json.dumps(chat, indent=2), encoding="utf-8")
        (staged / "mlc-disk-tables.json").write_text(
            json.dumps({"tables": [manifest_entry]}, indent=2), encoding="utf-8"
        )
        _write_cache(staged, config, params, plan, tensors, adapter, spec, quant, args.device)
        staged.rename(output)
    print(f"Wrote MLC q4f16_1 weights and unchanged PLE link to {output}; this is not an inference validation.")


if __name__ == "__main__":
    main()
