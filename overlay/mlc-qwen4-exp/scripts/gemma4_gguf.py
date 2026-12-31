"""MnemeVolta Gemma 4 GGUF preflight and directory. No external conversion or model code."""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from math import prod
from pathlib import Path

from qwen4_weight_plan import digest

ROOT = Path(__file__).resolve().parents[1]
_READER = ROOT / "python/mlc_llm/model/qwen4_moe/qwen4_gguf.py"
_spec = importlib.util.spec_from_file_location("_mneme_gguf_header", _READER)
_header = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _header
_spec.loader.exec_module(_header)
read_header = _header.read_header

REPO = "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP"
REV = "f9093662a2e7ae0503f637088bc96f77a1a70c83"
FILES = {
    "main": (
        "Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
        16796015520,
        "3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c",
    ),
    "mtp": (
        "mtp-gemma-4-26B-A4B-it.gguf",
        251937728,
        "62bd3af7f66c9308de9a5454233852f8c7324c93767e8dfb824ed45b9179864a",
    ),
    "vision": (
        "mmproj-Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
        1194827776,
        "b5346e5bfd906f5e16878c2d0b8243e948ca7410fa28ea35be9b0c54a0ac10b7",
    ),
}
BLOCKS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    6: (32, 22),
    8: (32, 34),
    12: (256, 144),
    14: (256, 210),
    30: (1, 2),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate_header(h, role):
    f = h.fields
    arch = {"main": "gemma4", "mtp": "gemma4-assistant", "vision": "clip"}[role]
    require(f["general.architecture"] == arch, "GGUF architecture mismatch")
    if role == "main":
        for key, expected in {
            "embedding_length": 2816,
            "block_count": 30,
            "expert_count": 128,
            "expert_used_count": 8,
            "expert_feed_forward_length": 704,
            "context_length": 262144,
            "attention.sliding_window": 1024,
            "feed_forward_length": 2112,
            "attention.head_count": 16,
            "attention.head_count_kv": [8, 8, 8, 8, 8, 2] * 5,
            "attention.sliding_window_pattern": ([True] * 5 + [False]) * 5,
            "attention.key_length": 512,
            "attention.key_length_swa": 256,
            "rope.freq_base": 1000000,
            "rope.freq_base_swa": 10000,
            "attention.shared_kv_layers": 0,
            "embedding_length_per_layer_input": 0,
        }.items():
            require(f.get(arch + "." + key) == expected, "wrong " + key)
    if role == "vision":
        require(
            f.get("clip.vision.projector_type") == "gemma4v"
            and f.get("clip.vision.projection_dim") == 2816
            and f.get("clip.vision.patch_size") == 16
            and f.get("clip.vision.block_count") == 27
            and f.get("clip.vision.embedding_length") == 1152,
            "vision mismatch",
        )
    if role == "mtp":
        require(
            f.get(arch + ".embedding_length_out") == 2816 and f.get(arch + ".nextn_predict_layers") == 4,
            "MTP mismatch",
        )
    spans = []
    rows = []
    for t in h.tensors:
        require(
            t.type_id in BLOCKS and len(t.shape) <= 4 and t.name.isascii() and t.name.split() == [t.name],
            "unexpected tensor descriptor",
        )
        block, size = BLOCKS[t.type_id]
        require(t.shape[0] % block == 0 and t.offset % 32 == 0, "unaligned block")
        length = prod(t.shape) // block * size
        start = h.data_start + t.offset
        spans.append((start, start + length))
        rows.append((t.name, t.type_id, start, length, *t.shape, *([1] * (4 - len(t.shape)))))
    spans.sort()
    require(
        spans
        and len({t.name for t in h.tensors}) == len(spans)
        and all(b <= c for (_, b), (c, _) in zip(spans, spans[1:]))
        and spans[-1][1] <= FILES[role][1],
        "invalid tensor spans",
    )
    return rows


def prepare(folder, dest, role):
    name, size, expected = FILES[role]
    path = folder / name
    st = path.stat()
    require(st.st_size == size and digest(path) == expected, f"wrong {role} payload")
    h = read_header(path, include_tokenizer=role == "main")
    rows = validate_header(h, role)
    after = path.stat()
    require(
        os.path.samestat(st, after)
        and st.st_size == after.st_size
        and after.st_mtime_ns == st.st_mtime_ns,
        "model changed",
    )
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        _save_index(stage / (role + ".index"), st, expected, rows)
        if role == "main":
            fields = {k: v for k, v in h.fields.items() if k.startswith("tokenizer.")}
            require(len(fields["tokenizer.ggml.tokens"]) == 262144, "bad Gemma vocabulary")
            with (stage / "tokenizer-meta.json").open("x", encoding="utf-8") as out:
                json.dump(fields, out, ensure_ascii=False)
            os.replace(stage / "tokenizer-meta.json", dest / "tokenizer-meta.json")
        os.replace(stage / (role + ".index"), dest / (role + ".index"))
    print("verified", role, size, len(rows), flush=True)


def _save_index(file, st, expected, rows):
    with file.open("x", encoding="ascii", newline="\n") as out:
        print("MVG4", 1, st.st_size, st.st_mtime_ns, expected, len(rows), file=out)
        for row in rows:
            print(*row, file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--roles", nargs="+", default=["main"], choices=list(FILES))
    args = p.parse_args()
    os.umask(0o077)
    for role in args.roles:
        prepare(args.gguf, args.out, role)
