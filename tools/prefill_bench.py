"""TP2 prefill with independent histories, per-rank counters and no prefix reuse."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile
from time import perf_counter

CHUNK = 512
CONTEXT = 524288
START = 65536
PREFIX = "mlc.qwen4_long_cache."
TP = "mlc.qwen4.tp2_exchange."
BASE_BYTES = 65536 + 8 * 1024**2 + 4096 + 65536 + 128 * 32768


def require(condition, message):
    if not condition:
        raise ValueError(message)


def both(reply):
    return [int(reply.debug_get_from_remote(rank)) for rank in (0, 1)]


def plan(mode, depth, streams):
    require(mode in ("0", "mapped", "mapped-witness"), "bad prefill mode")
    require(0 < depth <= CONTEXT and depth % CHUNK == 0, "use multiples of 512 up to 524288")
    require(streams in (1, 2), "use one or two histories")
    # Ten attention layers and three tiles (224, 224, 64) per append.
    calls = 30 * streams * (max(0, depth - START) // CHUNK) if mode != "0" else 0
    return (BASE_BYTES + (512 * 1024 if mode != "0" else 0),
            calls, calls if mode == "mapped-witness" else 0)


def read_histories(paths, depth, vocab):
    rows, digests = [], []
    for path in paths:
        raw = path.read_bytes()
        seq = list(map(int, raw.split()))[:depth]
        require(len(seq) == depth and min(seq) >= 0 and max(seq) < vocab, "bad token history")
        rows.append(seq)
        digests.append(sha256(raw).hexdigest())
    require(len(rows) == 1 or rows[0] != rows[1], "use distinct streams")
    return rows, digests


def sync(target):
    for rank in (0, 1):
        target.session._sync_worker(rank)


def run(target, rows, report, expected):
    cache = target.cache
    slots = target.slots
    depth = len(rows[0])

    def lengths():
        return [both(target.call(PREFIX + "length")(cache, i)) for i in range(2)]

    def counters():
        return [both(target.call(PREFIX + "qsa_tp2_calls")(cache, flag)) for flag in (False, True)]

    def free():
        return [x / 2**20 for x in both(target.call(PREFIX + "free_bytes")())]

    for slot in slots:
        target.call(PREFIX + "begin")(cache, slot.index, 1, False)
        target.call(PREFIX + "abort")(cache)
    sync(target)
    kv = [both(target.call(PREFIX + "resident_bytes")(cache, i)) for i in range(2)]
    require(kv == [[1813176320] * 2] * 2, "both 512K slots must be reserved")
    report.update(kv_bytes=kv, free_before=free())
    planes = target.prepare_decode()
    report.update(plane_bytes=planes, selected=target.q8_status["selected"],
                  head=target.q8_status["head"], free_ready=free())
    for i, seq in enumerate(rows):
        for j in range(0, min(4 * CHUNK, depth), CHUNK):
            target.greedy(slots[i], seq[j:j+CHUNK], "prefill")
        target.reset(slots[i])
    sync(target)
    require(lengths() == [[0, 0], [0, 0]], "warmup did not clear both slots")
    require(counters() == [[0, 0], [0, 0]], "sharding before threshold")
    report["free_warm"] = free()
    print(json.dumps(dict(event="ready", planes=planes, free=report["free_warm"])), flush=True)

    results = [[] for _ in rows]
    times, finish = [], []
    start = perf_counter()
    for offset in range(0, depth, CHUNK):
        for i, seq in enumerate(rows):
            prediction = int(target.greedy(slots[i], seq[offset:offset+CHUNK], "prefill"))
            require(0 <= prediction < target.active_vocab, "invalid prediction")
            results[i].append(prediction)
            if offset + CHUNK == depth:
                finish.append(perf_counter() - start)
        if (offset + CHUNK) % 32768 == 0:
            times.append(perf_counter() - start)
            print(json.dumps(dict(event="progress", tokens_each=offset+CHUNK, elapsed=times[-1],
                                  tok_s=len(rows)*(offset+CHUNK)/times[-1])), flush=True)
    sync(target)
    seconds = perf_counter() - start
    actual = lengths()
    required = [depth] * len(rows) + [0] * (2 - len(rows))
    require(actual == [[n, n] for n in required] and [s.length for s in slots] == required,
            "committed lengths disagree")
    counts = counters()
    require(counts == [[expected[1]] * 2, [expected[2]] * 2], "incorrect sharding coverage")
    scores = both(target.call("mlc.qwen4.score50_calls")())
    if report["mode"] != "0" and depth > START:
        require(min(scores) > 0 and scores[0] == scores[1], "score dispatch mismatch")
    report.update(seconds=seconds, tok_s=len(rows)*depth/seconds, lengths=actual,
                  qsa_calls=counts[0], checked_tiles=counts[1], score_rows=scores,
                  finish_s=finish, elapsed_32k=times, free_after=free(),
                  prediction_sha256=[sha256(json.dumps(v).encode()).hexdigest() for v in results])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True,
                        help="one or two space-separated integer token ID files")
    parser.add_argument("--depth", type=int, default=CONTEXT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path, help="previous JSON from the same inputs")
    parser.add_argument("--check", action="store_true", help="validate files without loading the model")
    args = parser.parse_args()
    mode = os.environ["MLC_QSA_PREFILL_TP2"]
    expected = plan(mode, args.depth, len(args.input))
    model = Path(os.environ["QV_MODEL"]).resolve()
    graph = Path(os.environ["QV_GRAPH"]).resolve()
    layout = sha256((model / "gguf-native-layout.json").read_bytes()).hexdigest()
    blob = graph.read_bytes()
    require(layout.encode() in blob and layout == (graph.parent / "native-v2").read_text().split()[0],
            "incorrect graph and weight pairing")
    require((graph.parent / "kernels").read_text().strip() == "optimized", "optimized graph required")
    vocab = json.loads((model / "mlc-chat-config.json").read_bytes())["active_vocab_size"]
    rows, digests = read_histories(args.input, args.depth, vocab)
    report = dict(source_sha256=digests, depth=args.depth, active=len(rows), resident=2, capacity=CONTEXT,
                  chunk=CHUNK, total_tokens=len(rows)*args.depth, layout_sha256=layout,
                  graph_sha256=sha256(blob).hexdigest(), mode=mode, mailbox_bytes=expected[0],
                  timing=mode != "mapped-witness")
    ref = json.loads(args.reference.read_bytes()) if args.reference else None
    if ref is not None:
        for k in ("source_sha256", "depth", "active", "layout_sha256", "graph_sha256"):
            require(ref[k] == report[k], "reference mismatch for " + k)
        require(len(ref["prediction_sha256"]) == len(rows), "invalid reference")
    if args.out:
        require(not args.out.exists() and args.out.parent.is_dir(), "choose an unused report path")
    print(json.dumps(dict(event="preflight", **report)), flush=True)
    if args.check:
        return

    from v100_qwen4_long import LongTarget, RawProcessSession
    import mlc_llm.base
    report["library"] = sha256(Path(mlc_llm.base._LIB_PATH).read_bytes()).hexdigest()
    workers = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    try:
        workers.init_ccl("nccl", 0, 1)
        target = LongTarget(workers, model, graph, CONTEXT, 2, CHUNK, "seal4", max_history=1)
        require(target.active_vocab == vocab and target.exchange_bytes == expected[0], "wrong TP2 layout")
        with tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="mlc-qwen4-prefill-") as f:
            os.fchmod(f.fileno(), 0o600)
            os.ftruncate(f.fileno(), expected[0])
            st = os.stat(f.name, follow_symlinks=False)
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.geteuid()
                    and stat.S_IMODE(st.st_mode) == 0o600 and st.st_size == expected[0]
                    and os.path.samestat(st, os.fstat(f.fileno())), "unsafe mailbox")
            require(both(target.call(TP + "open")(f.name)) == [0, 1], "TP2 rank mismatch")
        run(target, rows, report, expected)
        target.release()
        status = both(workers.get_global_func(TP + "close")())
        require(status[0] == status[1], "TP2 status mismatch")
    finally:
        workers.shutdown()
    if ref is not None:
        require(report["prediction_sha256"] == ref["prediction_sha256"], "prediction chain changed")
        report["checked_blocks"] = report["total_tokens"] // CHUNK
    if args.out:
        with args.out.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
    print(json.dumps(dict(event="complete", **report), allow_nan=False))


if __name__ == "__main__":
    main()
