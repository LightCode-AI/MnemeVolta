#!/usr/bin/env python3
"""Loopback-only Qwen4 Volta server with two independent request slots."""

import argparse
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from queue import Full, Queue
import signal
import tempfile
from threading import Thread
import os

from mneme_api import make_handler, schedule, validate_key
from mneme_cache import ContextCache, RankBackend, cache_budget


def run_engine(args, pending, ready):
    from tokenizers import Tokenizer
    from v100_distributed_ple_runtime import RawProcessSession
    from v100_qwen4_long import LongTarget

    target = vision = None
    session = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    try:
        session.init_ccl("nccl", 0, 1)
        target = LongTarget(session, args.model.resolve(), args.lib.resolve(), args.capacity, 2,
                            args.chunk, "seal4", max_history=1)
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        eos = target.config.get("eos_token_id", [])
        eos = {eos} if isinstance(eos, int) else set(eos)
        exchange_open = False
        if os.environ.get("MLC_TP2_EXCHANGE") == "1":
            # Mirror the benchmark: a private 0600 mapping in /dev/shm that
            # both workers pin; the name is unlinked once both have opened it.
            with tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="mlc-qwen4-") as mailbox:
                os.fchmod(mailbox.fileno(), 0o600)
                os.ftruncate(mailbox.fileno(), target.exchange_bytes)
                opened = target.call("mlc.qwen4.tp2_exchange.open")(mailbox.name)
                if [opened.debug_get_from_remote(rank) for rank in range(2)] != [0, 1]:
                    raise RuntimeError("TP2 mailbox rank mismatch")
                del opened
                exchange_open = True
        for slot in target.slots:
            target.call("mlc.qwen4_long_cache.begin")(target.cache, slot.index, 1, False)
            target.call("mlc.qwen4_long_cache.abort")(target.cache)
        # Reserve BOTH slots before any optional weight caching, as in the
        # benchmark. Otherwise the first decode can consume slot 1's budget.
        if args.runtime_greedy:
            target.prepare_decode()
            if args.vision is not None:
                from mneme_image import check_pillow
                from mneme_vision import Vision
                check_pillow()
                markers = ('<|vision_start|>', '<|vision_end|>', '<|image_pad|>')
                if [tok.token_to_id(s) for s in markers] != [248053, 248054, 248056]:
                    raise RuntimeError('incompatible Qwen4 image tokens')
                vision = Vision(args.vision, Path(os.environ['MLC_LIBRARY_PATH']) / 'libmneme_vision.so')
                # Exercise the encoder and BOTH slots before publishing readiness.
                grid = vision.encode(bytes(512 * 512 * 3))
            anchors = []
            for slot in target.slots:
                # Prime the graph and optional byte-preserving weight caches
                # before readiness, never from a user's prompt.
                ids = [1] * (args.chunk if args.fast_512k else 32)
                if vision is not None:
                    ids[:258] = [248053] + [248056] * 256 + [248054]
                    target.bind_image(slot, 1, grid)
                anchor = target.greedy(slot, ids, "prefill")
                if vision is not None:
                    written = target.call('mlc.qwen4_long_cache.written')(target.cache, slot.index)
                    if [int(written.debug_get_from_remote(r)) for r in (0, 1)] != [256, 256]:
                        raise RuntimeError('incomplete image insertion')
                anchors.append(target.greedy(slot, [anchor], 'decode'))
            if vision is not None:
                del grid
            if target.optimized:
                target.greedy_pair(anchors)
            for slot in target.slots:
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
            details['vision'] = vision is not None
            if vision is not None:
                details['image_input'] = {'precision': 'F16', 'side': 512, 'tokens': 256,
                                          'max_images': 1, 'arena_bytes': vision.arena_bytes}
            details['kernels'] = 'optimized' if target.optimized else 'baseline'
            details['q8_plane_bytes_per_rank'] = target.plane_bytes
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
                                                               "MLC_VOLTA_", "MLC_TP2_", "MLC_NEXT_", "MV_SINGLE_",
                                                               "MV_PAIR_", "MV_WRITE_", "MV_MOE_", "MV_BOOST_", "MV_GATE_",
                                                               "MV_TWIN_", "MLC_GDN_PIPE_", "MV_DIRECT_"))
                        and k != "MLC_NATIVE_SERVICE_PROFILE"]
                keys += ["NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"]
                if "NCCL_BUFFSIZE" in os.environ:
                    keys.append("NCCL_BUFFSIZE")
                config = {k: os.environ[k] for k in keys}
                config.update(MLC_BENCH_MODEL=str(args.model.resolve()),
                              MLC_QWEN4_LONG_LIB=str(args.lib.resolve()),
                              MLC_BENCH_RUNTIME=os.environ["MLC_LIBRARY_PATH"],
                              MLC_BENCH_QUANTIZATION="gguf_q4_k_m", MLC_BENCH_CAPACITY=str(args.capacity))
                switches = ''.join(f'{key}={config[key]}\n' for key in sorted(config))
                details["switches_sha256"] = hashlib.sha256(switches.encode()).hexdigest()
        cache = args.context_cache
        if cache.budget:
            if target.host_ple:
                raise ValueError('host PLE decode requires QV_CONTEXT_CACHE_MIB=0')
            cache.backend = RankBackend(target)
        ready.set_result({"model": "Qwen4-35B-A3B", "quantization": "Q4_K_M (native GGUF blocks)",
                          "tp": 2, "slots": 2, "context_per_slot": args.capacity, "kv": "seal4",
                          "runtime_greedy": args.runtime_greedy, "prefill_chunk": args.chunk, **details,
                          "scheduler": "paired decode / chunk prefill" if target.optimized else "round-robin slot interleave", "draft": False})

        try:
            schedule(target, tok, eos, pending, args.runtime_greedy,
                     cache=cache if cache.budget else None, vision=vision)
            cache.clear()
        finally:
            cache.backend = None
        if args.runtime_greedy:
            if target.optimized:
                print('paired_request_steps', target.pair_calls - 1, flush=True)
            target.release()
        if exchange_open:
            closed = session.get_global_func("mlc.qwen4.tp2_exchange.close")()
            # ExchangeClose raises on a wait timeout; surface the call count.
            counts=[int(closed.debug_get_from_remote(r)) for r in (0,1)]
            if counts[0]!=counts[1] or counts[0] >> 32 != getattr(target, 'pair_calls', 0) * 80:
                raise RuntimeError('TP2 paired epochs mismatch')
            print('paired_epochs_verified',counts[0]>>32,flush=True)
            del closed
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)
        raise
    finally:
        try:
            if vision is not None:
                vision.close()
        finally:
            session.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--vision", type=Path, help="enable single-image Chat using the pinned F16 projector")
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--chunk", type=int)
    graph = p.add_mutually_exclusive_group()
    graph.add_argument("--fast-8k", action="store_true",
                       help="use the isolated 8320-capacity native TP2 graph build and worker argmax")
    graph.add_argument("--fast-512k", action="store_true",
                       help="use the isolated dual-512K graph with 512-row workspace")
    args = p.parse_args()
    # Validate before creating the worker; never pass the key to TP subprocesses.
    try:
        api_key = validate_key(os.environ.pop('QV_API_KEY', None))
        args.cache_bytes = cache_budget(os.environ.get('QV_CONTEXT_CACHE_MIB'))
    except ValueError as exc:
        p.error(str(exc))
    args.runtime_greedy = args.fast_8k or args.fast_512k
    if args.vision is not None and not args.fast_512k:
        p.error('--vision requires --fast-512k')
    if not args.fast_512k:
        args.cache_bytes = 0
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
    if 'native_weight_id' in config:
        p.error('manifest-based weights are text-benchmark only until HTTP acceptance')
    if config.get("quantization") != "gguf_q4_k_m" or config.get("tensor_parallel_shards") != 2:
        p.error("requires the offline native Q4_K_M rank cache and TP2")
    args.context_cache = ContextCache(None, args.cache_bytes)
    pending = Queue(2)
    ready = Future()
    worker = Thread(target=run_engine, args=(args, pending, ready), name="Qwen4-TP2")
    if args.runtime_greedy:
        ready.add_done_callback(lambda result: print(
            "QWEN4_SERVER_READY" if result.exception() is None else "QWEN4_SERVER_FAILED", flush=True))

    Handler = make_handler(pending, ready, worker, api_key, args.context_cache.stats)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        # handle_request has a bounded accept wait, so the main thread can respond to signals.
        server.timeout = 0.5
        stop = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_args: stop.append(True))
        worker.start()
        print(f"Listening on 127.0.0.1:{args.port}; /health reports model readiness; "
              f"authentication={'on' if api_key else 'off'}", flush=True)
        try:
            while worker.is_alive() and not stop:
                server.handle_request()
            if not stop and ready.done() and ready.exception() is not None:
                ready.result()
            if not stop:
                raise RuntimeError("MLC worker exited unexpectedly")
        finally:
            while worker.is_alive():
                try:
                    pending.put(None, timeout=0.2)
                    break
                except Full:
                    continue
            worker.join()


if __name__ == "__main__":
    main()
