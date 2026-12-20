#!/usr/bin/env python3
"""为原生 GGUF 打包器生成临时 TP2 配置；不运行浮点转换或再量化。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
MODEL = WORK / "model"
SUMS = ROOT / "build/gguf.sha256"
RANK_BYTES = 11_969_606_916
OPTIONS = dict(tensor_parallel_shards=2, context_window_size=524288,
               prefill_chunk_size=512, max_batch_size=1)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_layout(layout):
    if (layout["format"], layout["tensor_parallel_shards"], layout["source_file_type"]) != (
        "gguf_q4_k_m", 2, 15
    ):
        raise ValueError("不是原生 TP2 Q4_K_M 布局")
    for key in ("model.embed_tokens", "lm_head"):
        item = layout["modules"][key]
        if item.get("vocab_sharded") is not True or item["shape"] != [124160, 2048]:
            raise ValueError(f"{key} 必须按词表行切分，请核对 overlay")


def check_model():
    chat = read(MODEL / "mlc-chat-config.json")
    if (chat["model_type"], chat["quantization"]) != ("qwen4_moe", "gguf_q4_k_m"):
        raise ValueError("模型或量化不匹配")
    for part in (chat, chat["model_config"]):
        if any(part.get(k) != v for k, v in OPTIONS.items()):
            raise ValueError("模型配置与 c512-step 不匹配")
    layout = read(MODEL / "gguf-native-layout.json")
    validate_layout(layout)
    v2 = layout['schema_version'] == 2
    if not v2 and layout['schema_version'] != 1:
        raise ValueError('unknown native layout version')
    if v2:
        info = layout['compatibility']
        source = layout['provenance']
        if (info['profile'] != 'qwen4-tp2-sm70-text' or info['id'] != chat.get('native_weight_id') or
                source['id'] != info['id'] or len(layout.get('rank_index_sha256',[])) != 2 or
                hashlib.sha256((MODEL/'tokenizer.json').read_bytes()).hexdigest() != source['tokenizer_sha256']):
            raise ValueError('incomplete v2 layout, tokenizer or model identity mismatch')
    table, = read(MODEL / "mlc-disk-tables.json")["tables"]
    if v2 and (table['file'] != source['shards'][1]['file'] or table['ggml_type'] != info['ple_type_id'] or
               table['row_bytes'] != info['ple_row_bytes'] or table['rows']!=160003584 or table['dim']!=128):
        raise ValueError('PLE layout does not match source')
    if (not chat["model_config"]["ngram_table_on_disk"] or table["source_format"] != "gguf"
            or Path(table['file']).name != table['file'] or (MODEL / table["file"]).stat().st_size !=
            (info['ple_file_bytes'] if v2 else 11_520_258_240)):
        raise ValueError("缺少完整的 PLE 分片")
    for rank in range(2):
        folder = MODEL / f"shard-{rank}"
        if v2 and hashlib.sha256((folder/'tensor-cache.json').read_bytes()).hexdigest() != layout['rank_index_sha256'][rank]:
            raise ValueError(f'rank {rank}: cache index digest mismatch')
        cache = read(folder / "tensor-cache.json")
        total = 0
        for record in cache["records"]:
            path = folder / record["dataPath"]
            if path.parent != folder or path.stat().st_size != record["nbytes"]:
                raise ValueError(f"无效的 rank 文件：{path}")
            total += record["nbytes"]
        expected = info['rank_bytes'][rank] if v2 else RANK_BYTES
        if total != cache["metadata"]["ParamBytes"] or total != expected:
            raise ValueError(f"rank {rank}: 预期 {expected} 字节，实际 {total}")
        print(f"rank {rank}: {total} bytes")


def make_config(hf, stage):
    from mlc_llm.interface.gen_config import gen_config
    from mlc_llm.model import MODELS
    from mlc_llm.quantization import QUANTIZATION
    from tokenizers import Tokenizer

    src, out = stage / "inputs", stage / "config"
    src.mkdir()
    out.mkdir()
    config = read(hf / "config.json")
    if config.get("model_type") != "qwen4_moe" or config["text_config"]["num_hidden_layers"] != 40:
        raise ValueError("需要 Qwen/Qwen4-35B-A3B 的官方 config.json")
    config["text_config"]["ngram_table_on_disk"] = True
    (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shutil.copyfile(hf / "generation_config.json", src / "generation_config.json")
    shutil.copyfile(hf / "tokenizer-compat/tokenizer.json", src / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(src / "tokenizer.json"))
    if (tokenizer.get_vocab_size() != 248077 or tokenizer.token_to_id("<|im_end|>") != 248046
            or tokenizer.token_to_id("<|endoftext|>") != 248044):
        raise ValueError("请核对 Qwen4 的 tokenizer-compat/tokenizer.json")
    gen_config(src / "config.json", MODELS["qwen4_moe"], QUANTIZATION["q4f16_1"],
               "qwen4_nothink", sliding_window_size=None, attention_sink_size=None,
               pipeline_parallel_stages=None, disaggregation=None, output=out, **OPTIONS)
    path = out / "mlc-chat-config.json"
    chat = read(path)
    chat["active_vocab_size"] = tokenizer.get_vocab_size()
    for part in (chat, chat["model_config"]):
        part.update(OPTIONS)
    path.write_text(json.dumps(chat, indent=2), encoding="utf-8")
    return path


def pack(check_only, weights=None):
    if not check_only and (MODEL.exists() or MODEL.is_symlink()):
        raise FileExistsError(f"拒绝覆盖 {MODEL}")
    gguf = WORK / "input/gguf"
    if weights:
        import qwen4_weight_plan as plan
        source, files = plan.source_paths(ROOT, weights)
        sizes = [p['nbytes'] for p in source['shards']]
    else:
        files = [gguf / line.split()[1] for line in SUMS.read_text().splitlines() if line.strip()]
        sizes = (23_664_328_800, 11_520_258_240)
    for path, size in zip(files, sizes, strict=True):
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"缺少完整分片：{path}")
    if files[1].stat().st_dev != WORK.stat().st_dev:
        raise ValueError("PLE 与 work 必须位于同一文件系统以建立硬链接")
    import numpy as np
    import qwen4_native_gguf_pack as packer

    with tempfile.TemporaryDirectory(dir=WORK, prefix=".pack-") as tmp:
        stage = Path(tmp)
        packer._write_cache(stage / "probe", [("A_log", np.zeros(1, dtype=np.float32))],
                            {"ParamSize": 1, "ParamBytes": 4})
        chat = make_config(WORK / "input/hf", stage)
        args = [*map(str, files), "--chat-config", str(chat)]
        args += ["--weights", str(weights)] if weights else ["--source-sha256", str(SUMS),
                "--source-repository", "unsloth/Qwen4-35B-A3B-GGUF",
                "--source-revision", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"]
        provisional = stage / "layout.json"
        packer.main([*args, "--layout-output", str(provisional)])
        validate_layout(read(provisional))
        if check_only:
            print("仅预检配置、文件大小和 GGUF 头，未验证分片 SHA-256，也未打包。")
            return
        packer.main([*args, "--output", str(MODEL)])
    check_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='固定版本双分片清单；省略时仍使用原发行版摘要')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查输入和预估布局")
    mode.add_argument("--verify-model", action="store_true", help="只检查已打包的模型")
    args = parser.parse_args()
    if WORK.is_symlink() or not WORK.is_dir():
        parser.error("请先在仓库内准备 work 目录，不接受符号链接")
    if args.verify_model:
        if args.weights:
            parser.error('--verify-model uses the finalized model, not an input manifest')
        check_model()
    else:
        if not os.environ.get("QV_MLC"):
            parser.error("请使用 bash build/pack.sh")
        pack(args.check, args.weights)
