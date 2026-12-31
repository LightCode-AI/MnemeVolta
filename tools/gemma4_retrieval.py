"""Test recall after continuous prefill. Uses local UTF-8 filler and never logs it."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from gemma4_chat import END, EOS, GemmaTokenizer
from mneme_gemma4 import GemmaTarget, GemmaVision

RECORDS = (("CAPELLA", "PINE-7394", 1), ("RHEA", "OPAL-1568", 48), ("ALTAIR", "JADE-0853", 90))


ROWS = (RECORDS, (("CAPELLA", "SAND-1537", 1), ("RHEA", "BIRD-8091", 48), ("ALTAIR", "PARK-6115", 90)))


def prompt(tok, filler, n, records=RECORDS):
    intro = [2, 105] + tok.text(
        "user\nFind the exact three access codes for the projects CAPELLA, RHEA and ALTAIR in the archive. Ignore unrelated passages.\n"
    )
    question = "\nEnd of the archive. What are the project access codes for CAPELLA, RHEA and ALTAIR in that order? Answer only with the three exact codes separated by commas."
    end = (
        tok.text(question) + [106, 107, 105] + tok.text("model\n") + [100] + tok.text("thought\n") + [101]
    )
    inserts = [
        tok.text(
            f"\nArchive entry. The project access code for {name} is {key}. Record this access code for the final question.\n"
        )
        for name, key, _ in records
    ]
    needed = n - len(intro) - len(end) - sum(map(len, inserts))
    if needed <= 0 or len(filler) < needed:
        raise ValueError(f"need {needed} filler tokens, got {len(filler)}")
    ids, offsets = intro, []
    previous = 0
    for part, (_, _, percent) in zip(inserts, records, strict=True):
        pos = needed * percent // 100
        ids.extend(filler[previous:pos])
        offsets.append(len(ids))
        ids.extend(part)
        previous = pos
    ids.extend(filler[previous:needed])
    ids.extend(end)
    if len(ids) != n:
        raise RuntimeError("incorrect depth")
    return ids, offsets


def check(target, tok, fillers, depth):
    width = len(fillers)
    for s in target.slots:
        target.reset(s)
    prompts = [prompt(tok, filler, depth, ROWS[i]) for i, filler in enumerate(fillers)]
    start = perf_counter()
    reply = [[] for _ in fillers]
    for pos in range(0, depth, target.chunk):
        for i, slot in enumerate(target.slots):
            ids, _ = prompts[i]
            reply[i] = [target.greedy(slot, ids[pos : pos + target.chunk], "prefill")]
        if (pos + target.chunk) % 65536 == 0:
            print(
                json.dumps(
                    dict(
                        event="progress",
                        depth=target.slots[0].length,
                        slots=width,
                        elapsed=perf_counter() - start,
                    )
                ),
                flush=True,
            )
    pp = perf_counter() - start
    if target.audit() != [depth] * width:
        raise RuntimeError("incorrect prefill length")
    start = perf_counter()
    for _ in range(96):
        live = [i for i, r in enumerate(reply) if r[-1] not in (END, EOS)]
        if not live:
            break
        out = target.greedy_batch([target.slots[i] for i in live], [reply[i][-1] for i in live])
        for i, token in zip(live, out, strict=True):
            reply[i].append(token)
    tg = perf_counter() - start
    steps = [len(row) - 1 for row in reply]
    if target.audit() != [depth + count for count in steps]:
        raise RuntimeError("committed length mismatch")
    checks = []
    for i, row in enumerate(reply):
        answer = tok.decode(row).strip()
        intended = [key for _, key, _ in ROWS[i]]
        matched = [key in answer for key in intended]
        crossed = any(key in answer for _, key, _ in ROWS[1 - i])
        exact = answer.replace(" ", "") == ",".join(intended)
        checks.append(
            dict(positions=prompts[i][1], matched=matched, crossed=crossed, exact=exact, steps=steps[i])
        )
    print(
        json.dumps(
            dict(
                event="retrieval",
                depth=depth,
                slots=width,
                prefill_s=pp,
                prefill_tps=width * depth / pp,
                decode_s=tg,
                results=checks,
            )
        ),
        flush=True,
    )
    return all(row["exact"] and not row["crossed"] for row in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lib", "model", "weights"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--vision", type=Path, help="reserve the same vision buffers as the server")
    parser.add_argument("--text", type=Path, nargs="+", required=True, help="private UTF-8 files")
    parser.add_argument("--depth", type=int, nargs="+", default=[8192, 32768])
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--rope", choices=["native", "yarn", "retuned"], default="native")
    parser.add_argument(
        "--slots",
        type=int,
        choices=[1, 2],
        default=1,
        help="use exactly two separate files to test two independent slots",
    )
    args = parser.parse_args()
    if min(args.depth) < 1024 or max(args.depth) + 96 > args.context:
        parser.error("leave at least 96 positions for the answer")
    if args.slots == 2 and len(args.text) != 2:
        parser.error("provide two separate text files")
    tok = GemmaTokenizer(args.weights / "tokenizer-meta.json")
    fillers = [[] for _ in range(args.slots)]
    for i, file in enumerate(args.text):
        text = file.read_text(encoding="utf-8")
        if any(key in text for group in ROWS for _, key, _ in group):
            parser.error("filler contains an answer")
        fillers[i % args.slots].extend(tok.text(text))
        if min(map(len, fillers)) >= max(args.depth):
            break
    if args.slots == 2 and fillers[0][: min(args.depth)] == fillers[1][: min(args.depth)]:
        parser.error("use unrelated filler for each slot")
    for i, filler in enumerate(fillers):
        prompt(tok, filler, max(args.depth), ROWS[i])
    ok = True
    with GemmaTarget(
        args.lib, args.model, args.weights / "main.index", args.context, args.slots, args.rope
    ) as target:
        if args.vision:
            GemmaVision(target, args.vision, args.weights / "vision.index")
        for depth in args.depth:
            ok &= check(target, tok, fillers, depth)
    if not ok:
        raise SystemExit("one or more replies did not match the exact expected sequence")


if __name__ == "__main__":
    main()
