#!/usr/bin/env python3
"""Loopback-only Qwen4 Volta server with two interleaved request slots."""

import argparse
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Full, Queue
import signal
import tempfile
from threading import Thread
import time
import os


@dataclass
class Request:
    prompt: str
    limit: int
    result: Future = field(default_factory=Future)
    ids: list = field(default_factory=list)
    generated: list = field(default_factory=list)
    offset: int = 0
    anchor: int = 0


def run_engine(args, pending, ready):
    from tokenizers import Tokenizer
    from v100_distributed_ple_runtime import RawProcessSession
    from v100_qwen4_long import LongTarget

    target = None
    active = [None, None]
    session = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    try:
        session.init_ccl("nccl", 0, 1)
        target = LongTarget(session, args.model.resolve(), args.lib.resolve(), args.capacity, 2,
                            args.chunk, "seal4", max_history=1)
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        eos = target.config.get("eos_token_id", [])
        eos = {eos} if isinstance(eos, int) else set(eos)
        mailbox = None
        if os.environ.get("MLC_TP2_EXCHANGE") == "1":
            # Mirror the benchmark: a private 0600 mapping in /dev/shm that
            # both workers pin; the name is unlinked once both have opened it.
            mailbox = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="mlc-qwen4-")
            os.fchmod(mailbox.fileno(), 0o600)
            os.ftruncate(mailbox.fileno(), 32768)
            opened = target.call("mlc.qwen4.tp2_exchange.open")(mailbox.name)
            if [opened.debug_get_from_remote(rank) for rank in range(2)] != [0, 1]:
                raise RuntimeError("TP2 mailbox rank mismatch")
            del opened
        for slot in target.slots:
            target.call("mlc.qwen4_long_cache.begin")(target.cache, slot.index, 1, False)
            target.call("mlc.qwen4_long_cache.abort")(target.cache)
        # Reserve BOTH slots before any optional weight caching, as in the
        # benchmark. Otherwise the first decode can consume slot 1's budget.
        if args.runtime_greedy:
            for slot in target.slots:
                # Prime the graph and optional byte-preserving weight caches
                # before readiness, never from a user's prompt.
                anchor = target.greedy(slot, [1] * (args.chunk if args.fast_512k else 32), "prefill")
                target.greedy(slot, [anchor], "decode")
                target.reset(slot)
        for rank in range(2):
            session._sync_worker(rank)
        details = {}
        if args.fast_512k:
            sizes = []
            for slot in target.slots:
                resident = target.call("mlc.qwen4_long_cache.resident_bytes")(target.cache, slot.index)
                sizes.append([int(resident.debug_get_from_remote(rank)) for rank in range(2)])
            if sizes != [[1813176320, 1813176320]] * 2:
                raise RuntimeError(f"unexpected dual Seal4 allocation: {sizes}")
            details = {"slot_bytes_by_rank": sizes, "profile": os.environ["MLC_NATIVE_SERVICE_PROFILE"]}
            if details["profile"] == "ram64-512k":
                data = target.call("mlc.disk_table.stats")("qwen4_ngram_table_0")
                reads = [json.loads(str(data.debug_get_from_remote(r))) for r in range(2)]
                details["mapped_ple"] = all(s.get("mapped_rows", 0) == s["rows_read"] > 0 for s in reads)
                details["ple_resident_bytes"] = [s["resident_bytes"] for s in reads]
            if details["profile"] in ("merge-512k", "step-512k", "pages-512k", "ram64-512k"):
                # Compare the running engine's choices with the benchmark without
                # publishing machine paths or arbitrary environment values.
                import hashlib
                keys = [k for k in os.environ if k.startswith(("MLC_NATIVE_", "MLC_SEAL_", "MLC_QSA_",
                                                               "MLC_VOLTA_", "MLC_TP2_"))
                        and k != "MLC_NATIVE_SERVICE_PROFILE"]
                keys += ["NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"]
                config = {k: os.environ[k] for k in keys}
                config.update(MLC_BENCH_MODEL=str(args.model.resolve()),
                              MLC_QWEN4_LONG_LIB=str(args.lib.resolve()),
                              MLC_BENCH_RUNTIME=os.environ["MLC_LIBRARY_PATH"],
                              MLC_BENCH_QUANTIZATION="gguf_q4_k_m", MLC_BENCH_CAPACITY=str(args.capacity))
                switches = ''.join(f'{key}={config[key]}\n' for key in sorted(config))
                details["switches_sha256"] = hashlib.sha256(switches.encode()).hexdigest()
        ready.set_result({"model": "Qwen4-35B-A3B", "quantization": "Q4_K_M (native GGUF blocks)",
                          "tp": 2, "slots": 2, "context_per_slot": args.capacity, "kv": "seal4",
                          "runtime_greedy": args.runtime_greedy, "prefill_chunk": args.chunk, **details,
                          "scheduler": "round-robin slot interleave", "draft": False})

        queued = deque()
        stopping = False
        while not stopping or any(active) or queued:
            if not stopping and len(queued) < pending.maxsize:
                try:
                    item = (pending.get(timeout=0.1) if not any(active) and not queued
                            else pending.get_nowait())
                    if item is None:
                        stopping = True
                    else:
                        queued.append(item)
                except Empty:
                    pass

            for i, slot in enumerate(target.slots):
                if active[i] is None and queued:
                    request = queued.popleft()
                    request.ids = tok.encode(request.prompt, add_special_tokens=False).ids
                    if (not request.ids or len(request.ids) + request.limit - 1 > target.context or
                            any(t < 0 or t >= target.active_vocab for t in request.ids)):
                        request.result.set_exception(ValueError("empty, oversized, or invalid token sequence"))
                        continue
                    active[i] = request
                request = active[i]
                if request is None:
                    continue
                if request.offset < len(request.ids):
                    end = request.offset + target.chunk
                    ids = request.ids[request.offset:end]
                    if args.runtime_greedy:
                        request.anchor = target.greedy(slot, ids, "prefill")
                    else:
                        request.anchor = int(target.forward(slot, ids, "prefill").logits[-1].argmax())
                    request.offset += len(ids)
                    continue

                request.generated.append(request.anchor)
                if request.anchor not in eos and len(request.generated) < request.limit:
                    if args.runtime_greedy:
                        request.anchor = target.greedy(slot, [request.anchor], "decode")
                    else:
                        request.anchor = int(target.forward(slot, [request.anchor], "decode").logits[-1].argmax())
                    continue
                finish = "stop" if request.anchor in eos else "length"
                request.result.set_result({"slot": i, "text": tok.decode(request.generated),
                                           "token_ids": request.generated, "finish_reason": finish,
                                           "prompt_tokens": len(request.ids),
                                           "completion_tokens": len(request.generated)})
                target.reset(slot)
                active[i] = None
        if args.runtime_greedy:
            target.release()
        if mailbox is not None:
            closed = session.get_global_func("mlc.qwen4.tp2_exchange.close")()
            # ExchangeClose raises on a wait timeout; surface the call count.
            print("TP2 exchanges: " + str([closed.debug_get_from_remote(r) for r in range(2)]), flush=True)
            del closed
            mailbox.close()
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)
        for request in locals().get("queued", ()):
            if not request.result.done():
                request.result.set_exception(RuntimeError("backend stopped"))
        for request in active:
            if request is not None and not request.result.done():
                request.result.set_exception(RuntimeError("backend stopped"))
        raise
    finally:
        session.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--chunk", type=int)
    graph = p.add_mutually_exclusive_group()
    graph.add_argument("--fast-8k", action="store_true",
                       help="use the isolated 8320-capacity native TP2 graph build and worker argmax")
    graph.add_argument("--fast-512k", action="store_true",
                       help="use the isolated dual-512K graph with 512-row workspace")
    args = p.parse_args()
    args.runtime_greedy = args.fast_8k or args.fast_512k
    args.capacity = 8320 if args.fast_8k else 524288
    if args.chunk is None:
        args.chunk = 8192 if args.fast_8k else 512 if args.fast_512k else 128
    if args.fast_512k and (args.chunk != 512 or os.environ.get("MLC_TP2_EXCHANGE") != "1"
                           or os.environ.get("MLC_NATIVE_SHARE_MAPS") != "1"
                           or os.environ.get("MLC_NATIVE_SERVICE_PROFILE") not in (
                               "exact-512k", "hybrid-512k", "merge-512k", "step-512k", "pages-512k", "ram64-512k")):
        p.error("use the isolated dual 512K service launcher with its matching graph and runtime")
    if not 8 <= args.chunk <= (8192 if args.runtime_greedy else 224) or not 1024 <= args.port <= 65535:
        p.error("invalid chunk size or port")
    config = json.loads((args.model / "mlc-chat-config.json").read_text())
    if config.get("quantization") != "gguf_q4_k_m" or config.get("tensor_parallel_shards") != 2:
        p.error("requires the offline native Q4_K_M rank cache and TP2")
    pending = Queue(2)
    ready = Future()
    worker = Thread(target=run_engine, args=(args, pending, ready), name="Qwen4-TP2")
    if args.runtime_greedy:
        ready.add_done_callback(lambda result: print(
            "QWEN4_SERVER_READY" if result.exception() is None else "QWEN4_SERVER_FAILED", flush=True))

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            try:
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/health":
                if ready.done() and ready.exception() is None and worker.is_alive():
                    self.reply(200, ready.result())
                else:
                    self.reply(503, {"error": "model not ready"})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/completion":
                return self.reply(404, {"error": "not found"})
            if not ready.done() or ready.exception() is not None or not worker.is_alive():
                return self.reply(503, {"error": "model not ready"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16 * 2**20:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("request must be a JSON object")
                prompt, limit = payload["prompt"], payload.get("max_tokens", 128)
                if not isinstance(prompt, str) or type(limit) is not int or not 1 <= limit <= 4096:
                    raise ValueError("provide a prompt and max_tokens between 1 and 4096")
                request = Request(prompt, limit)
                pending.put_nowait(request)
                while not request.result.done() and worker.is_alive():
                    try:
                        request.result.result(timeout=1.0)
                    except TimeoutError:
                        pass
                if not request.result.done():
                    return self.reply(503, {"error": "backend stopped"})
                self.reply(200, request.result.result())
            except Full:
                self.reply(429, {"error": "queue is full"})
            except (KeyError, TypeError, ValueError) as exc:
                self.reply(400, {"error": str(exc)})
            except RuntimeError:
                self.reply(503, {"error": "backend stopped"})

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        # handle_request has a bounded accept wait, so the main thread can respond to signals.
        server.timeout = 0.5
        stop = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_args: stop.append(True))
        worker.start()
        print(f"Listening on 127.0.0.1:{args.port}; /health reports model readiness", flush=True)
        try:
            while worker.is_alive() and not stop:
                server.handle_request()
            if not stop and ready.done() and ready.exception() is not None:
                ready.result()
            if not stop:
                raise RuntimeError("MLC worker exited unexpectedly")
        finally:
            if worker.is_alive():
                try:
                    pending.put_nowait(None)
                except Full:
                    queued = pending.get_nowait()
                    queued.result.set_exception(RuntimeError("server is shutting down"))
                    pending.put_nowait(None)
            worker.join()


if __name__ == "__main__":
    main()
