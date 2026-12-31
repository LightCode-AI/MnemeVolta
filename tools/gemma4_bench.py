"""End-to-end Gemma prefill and synchronous greedy decode on private token streams."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from gemma4_chat import GemmaTokenizer
from mneme_gemma4 import GemmaTarget, GemmaVision


def benchmark(target, sequences, steps, proposals, reverse=False, progress=False):
    width = len(sequences)
    depth = len(sequences[0])
    slots = target.slots[:width]
    for s in target.slots:
        target.reset(s)
    answers = [[] for s in slots]
    start = perf_counter()
    for at in range(0, depth, target.chunk):
        for i, s in enumerate(slots):
            value = target.greedy(s, sequences[i][at : at + target.chunk], "prefill")
            if at + target.chunk >= depth:
                answers[i].append(value)
        if progress and (at + target.chunk) % 32768 == 0:
            print(
                json.dumps(
                    dict(
                        event="progress",
                        depth=min(at + target.chunk, depth),
                        elapsed_s=perf_counter() - start,
                    )
                ),
                flush=True,
            )
    pp = perf_counter() - start
    if target.audit() != [depth] * width + [0] * (len(target.slots) - width):
        raise RuntimeError("incorrect prefill length")
    attempted = accepted = passes = 0
    start = perf_counter()
    while True:
        active = [i for i in range(width) if len(answers[i]) <= steps]
        if not active:
            break
        if reverse and passes % 2 == 0:
            active.reverse()
        rows = [slots[i] for i in active]
        ids = [answers[i][-1] for i in active]
        if proposals and all(
            len(answers[i]) + proposals <= steps and slots[i].length + proposals + 1 <= target.draft_limit
            for i in active
        ):
            out = target.speculate(rows, ids, proposals)
            attempted += len(active) * proposals
            accepted += sum(len(z) - 1 for z in out)
        else:
            out = [[v] for v in target.greedy_batch(rows, ids)]
        for i, values in zip(active, out, strict=True):
            answers[i].extend(values)
        passes += 1
    tg = perf_counter() - start
    if target.audit() != [depth + steps] * width + [0] * (len(target.slots) - width):
        raise RuntimeError("incorrect decode length")
    return answers, dict(
        width=width,
        depth=depth,
        steps=steps,
        pp_s=pp,
        tg_s=tg,
        pp_tps=width * depth / pp,
        tg_tps=width * steps / tg,
        proposals=proposals,
        attempted=attempted,
        accepted=accepted,
        passes=passes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("lib", "model", "weights", "draft", "vision"):
        p.add_argument("--" + flag, type=Path, required=flag in ("lib", "model", "weights"))
    files = p.add_mutually_exclusive_group(required=True)
    files.add_argument("--input", type=Path, nargs="+", help="one token ID file per active slot")
    files.add_argument(
        "--text", type=Path, nargs="+", help="UTF-8 sources, include BOS and take the requested depth"
    )
    p.add_argument("--slots", type=int, choices=range(1, 9), default=2)
    p.add_argument("--widths", type=int, nargs="+", help="Active requests, e.g. 1 2")
    p.add_argument("--depth", type=int, default=8192)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--proposals", type=int, choices=(1, 3), default=1)
    p.add_argument("--rope", choices=["native", "yarn", "retuned"], default="native")
    p.add_argument(
        "--verify", action="store_true", help="Compare against every independent non-draft row"
    )
    p.add_argument("--progress", action="store_true")
    args = p.parse_args()
    sources = args.text or args.input
    widths = args.widths or [len(sources)]
    if not (
        1 <= min(widths) <= max(widths) == len(sources) <= args.slots
        and 1 <= args.rounds <= 30
        and args.depth > 0
        and args.steps >= 0
        and args.depth + args.steps <= args.context
    ):
        p.error("invalid width, rounds or context")
    if args.text:
        tok = GemmaTokenizer(args.weights / "tokenizer-meta.json")
        rows = [tok.encode(f.read_text(encoding="utf-8")).ids[: args.depth] for f in sources]
    else:
        rows = [list(map(int, f.read_bytes().split()[: args.depth])) for f in sources]
    if any(len(z) != args.depth or min(z) < 0 or max(z) >= 262144 for z in rows) or len(
        set(map(tuple, rows))
    ) != len(rows):
        p.error("provide one distinct Gemma token sequence per active slot")
    draft = (args.draft, args.weights / "mtp.index") if args.draft else None
    with GemmaTarget(
        args.lib, args.model, args.weights / "main.index", args.context, args.slots, args.rope, draft
    ) as target:
        if args.vision:
            # Load all vision buffers before timing text in the serving configuration.
            GemmaVision(target, args.vision, args.weights / "vision.index")
        for width in widths:
            refs = None
            sample = rows[:width]
            if args.verify:
                refs = [benchmark(target, [z], args.steps, 0)[0][0] for z in sample]
            for spec in [0, args.proposals] if draft else [0]:
                trials = []
                for j in range(args.rounds + 1):
                    # The warm run materializes all needed graph shapes at the measured depth.
                    warm = j == 0
                    got, trial = benchmark(
                        target, sample, args.steps, spec, reverse=warm, progress=args.progress
                    )
                    if refs is not None and got != refs:
                        raise RuntimeError("different greedy output")
                    refs = got
                    if not warm:
                        trials.append(trial)
                    print(
                        json.dumps(dict(event="warmup" if warm else "trial", iteration=j, **trial)),
                        flush=True,
                    )
                print(
                    json.dumps(
                        dict(
                            event="median",
                            width=width,
                            depth=args.depth,
                            steps=args.steps,
                            rounds=args.rounds,
                            context=args.context,
                            slots=args.slots,
                            vision_loaded=bool(args.vision),
                            draft_loaded=bool(draft),
                            draft_limit=target.draft_limit if draft else 0,
                            rope=args.rope,
                            proposals=spec,
                            pp_tps=median(v["pp_tps"] for v in trials),
                            tg_tps=median(v["tg_tps"] for v in trials),
                            checked_positions=(args.steps + 1) * width,
                            independent=args.verify,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
