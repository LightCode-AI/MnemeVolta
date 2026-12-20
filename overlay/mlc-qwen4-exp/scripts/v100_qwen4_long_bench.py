#!/usr/bin/env python3
"""Measure separate prefill and decode phases on an already compiled Volta backend."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
import time


def percentile(samples, fraction):
    values = sorted(samples)
    return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def decode_metrics(ended, began, wall_s):
    if wall_s <= 0 or len(ended) != len(began):
        raise ValueError("invalid decode measurements")
    streams = []
    for times, start in zip(ended, began):
        gaps = [b - a for a, b in zip([start, *times[:-1]], times)] if times else []
        duration = times[-1] - start if times else 0.0
        if any(x <= 0 for x in gaps):
            raise ValueError("nonmonotonic token completion times")
        streams.append({"steps": len(gaps), "effective_tokens_per_s": len(gaps) / duration if duration else 0.0,
                        "tpot_p50_ms": median(gaps) * 1000 if gaps else None,
                        "tpot_p95_ms": percentile(gaps, .95) * 1000 if gaps else None})
    return {"seconds": wall_s, "decode_steps": sum(x["steps"] for x in streams),
            "aggregate_tokens_per_s": sum(x["steps"] for x in streams) / wall_s,
            "streams": streams}


def dual_prefill(target, prompts, chunk, greedy):
    """Interleave chunks, keeping both prompt states and last predictions distinct."""
    if len(prompts) != 2 or len(target.slots) != 2 or any(slot.length for slot in target.slots):
        raise ValueError("dual prefill requires two empty slots and two prompts")
    anchors = [None, None]
    for offset in range(0, max(map(len, prompts)), chunk):
        for i, (slot, prompt) in enumerate(zip(target.slots, prompts)):
            ids = prompt[offset:offset + chunk]
            if len(ids):
                anchors[i] = (target.greedy(slot, ids, "prefill") if greedy else
                              int(target.forward(slot, ids, "prefill").logits[-1].argmax()))
    if any(a is None or slot.length != len(ids) for a, slot, ids in zip(anchors, target.slots, prompts)):
        raise RuntimeError("incomplete dual prefill")
    return anchors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--model-lib", required=True, type=Path)
    p.add_argument("--vision", type=Path, help="load and warm the verified F16 projector outside text timing")
    p.add_argument("--prompt-file", required=True, action="append", type=Path)
    p.add_argument("--expect-quantization", required=True)
    p.add_argument("--ctx", type=int, default=524288)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--decode-context", type=int, default=8192)
    p.add_argument("--decode-steps", type=int, default=128)
    p.add_argument("--prefill-tokens", type=int, default=8192)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--runtime-greedy", action="store_true",
                   help="use the worker-local transaction and device-side argmax")
    p.add_argument("--release-target-before-shutdown", action="store_true",
                   help="experimental CUDA Graph teardown: drop VM closures before NCCL shutdown")
    p.add_argument("--audit-dual512", action="store_true",
                   help="check the isolated graph and count physical slot storage on both workers")
    p.add_argument("--paired-decode", action="store_true",
                   help="batch both active sequences in one VM invocation per decode step")
    p.add_argument("--worker-decode-block", type=int, default=0,
                   help="fixed-length single-stream timing with one worker call per block; no per-token TPOT")
    p.add_argument("--profile-case", choices=["single_prefill", "single_decode", "dual_decode"],
                   help="start/stop CUDA profiler on both ranks at the chosen case")
    p.add_argument("--check-greedy-steps", type=int, default=0,
                   help="compare every GPU greedy token to the legacy full-logit argmax for this many steps")
    p.add_argument("--reuse-prefix-for-deep-run", action="store_true",
                   help="for one expensive trial, reuse the timed single prefill for single decode; "
                        "prefill slot 1 to the resulting depth for equal-depth dual decode")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.vision is not None and not (args.audit_dual512 and args.runtime_greedy and args.chunk == 512):
        p.error('--vision requires --audit-dual512 --runtime-greedy --chunk 512')
    if args.audit_dual512 and args.reuse_prefix_for_deep_run:
        p.error('--audit-dual512 measures independent empty-cache trials, not prefix reuse')
    if len(args.prompt_file) != 2:
        p.error("pass two --prompt-file arguments")
    if not (16 <= args.ctx <= 524288 and 8 <= args.chunk <= min(args.ctx, 8192)
            and 1 <= args.prefill_tokens <= args.ctx and args.runs >= 1
            and args.decode_context >= 1 and args.decode_steps >= 1
            and 0 <= args.check_greedy_steps <= args.decode_steps
            and args.decode_context + args.decode_steps <= args.ctx):
        p.error("invalid context, chunk, prefill length, decode length or trial count")
    if args.reuse_prefix_for_deep_run and not (
            args.runs == 1 and args.prefill_tokens == args.decode_context and
            args.decode_context + 2 * args.decode_steps <= args.ctx):
        p.error("deep prefix reuse needs one trial and room for two decode phases")
    host_ple = os.environ.get("MLC_HOST_PLE_DECODE") == "1"
    rank_top1 = os.environ.get("MLC_NATIVE_LOCAL_TOP1") == "1"
    if args.paired_decode and (not args.audit_dual512 or args.chunk != 512 or not args.runtime_greedy or host_ple or
                               rank_top1):
        p.error('--paired-decode requires optimized dual512 greedy profile and --chunk 512')
    if args.worker_decode_block and not (1 <= args.worker_decode_block <= 128 and args.runtime_greedy):
        p.error("worker decode blocks need --runtime-greedy and a width between 1 and 128")
    exchange = os.environ.get("MLC_TP2_EXCHANGE") == "1"
    # The mailbox exchanges two fixed 4 KiB decode partials per layer; it does
    # not depend on the slot capacity, the prefill length or the decode depth.
    # A smaller workspace is allowed only with the matching compiled graph.
    if args.audit_dual512:
        if (args.ctx != 524288 or not exchange or args.chunk not in (256, 512, 768, 1024, 1536, 2048)
                or args.decode_context != args.prefill_tokens or args.decode_context not in (8192, 32768)):
            p.error("expected the dual 512K graph and matched prompt/decode depths")
        graph = json.loads(args.model_lib.with_name("mlc-chat-config.json").read_text())
        for cfg in (graph, graph["model_config"]):
            if (cfg["prefill_chunk_size"], cfg["context_window_size"], cfg["tensor_parallel_shards"]) != (
                    args.chunk, args.ctx, 2):
                p.error("compiled chunk, capacity or TP mismatch")
    if rank_top1 and exchange and not (args.audit_dual512 and args.model_lib.parent.name.endswith('-pick')):
        p.error("TP2 exchange with local argmax needs the dual512 pick graph")
    if exchange and (not args.runtime_greedy or not args.release_target_before_shutdown
                     or (args.chunk != 8192 and not args.audit_dual512) or host_ple):
        p.error("experimental TP2 exchange requires the matched greedy graph and explicit release")
    exact_tiled = os.environ.get("MLC_NATIVE_EXACT_TILED", "0")
    if exact_tiled not in ("0", "1", "dense", "group"):
        p.error("unknown MLC_NATIVE_EXACT_TILED")
    try:
        tc_min_rows = int(os.environ.get("MLC_NATIVE_TC_MIN_ROWS", "0") or 0)
    except ValueError:
        p.error("MLC_NATIVE_TC_MIN_ROWS must be an integer")
    if tc_min_rows != 0 and not 16 <= tc_min_rows <= 65536:
        p.error("MLC_NATIVE_TC_MIN_ROWS must be 0 or between 16 and 65536")
    # The row-split hybrid is the one intentional combination of the two
    # dispatcher families: exact below the threshold, Tensor Core above it.
    if exact_tiled != "0" and not tc_min_rows and any(os.environ.get(k, "0") != "0" for k in (
            "MLC_NATIVE_PRECISE_PREFILL", "MLC_NATIVE_WMMA_PREFILL", "MLC_NATIVE_BLAS_GROUP",
            "MLC_NATIVE_BLAS_PREFILL")):
        p.error("benchmark same-order tiling separately from Tensor Core modes")
    if tc_min_rows and not all(os.environ.get(k, "0") == "1" for k in (
            "MLC_NATIVE_WMMA_PREFILL", "MLC_NATIVE_BLAS_PREFILL")):
        p.error("the row-split hybrid needs both Tensor Core prefill dispatchers enabled")
    if (host_ple or rank_top1) and (not args.runtime_greedy or args.worker_decode_block or (host_ple and rank_top1)):
        p.error("host PLE and rank-local top-1 require separate singleton --runtime-greedy experiments")
    config = json.loads((args.model / "mlc-chat-config.json").read_text(encoding="utf-8"))
    if config.get("quantization") != args.expect_quantization:
        p.error(f"requested {args.expect_quantization!r}, actual cache is {config.get('quantization')!r}")
    if config.get("model_type") != "qwen4_moe" or config.get("tensor_parallel_shards") != 2:
        p.error("select a Qwen4 model prepared for TP2")
    if args.out.exists():
        p.error(f"refusing to overwrite {args.out}")

    import numpy as np
    from tokenizers import Tokenizer
    from v100_distributed_ple_runtime import RawProcessSession
    from v100_qwen4_long import LongTarget

    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompt_bytes = [p.read_bytes() for p in args.prompt_file]
    corpus = [tok.encode(raw.decode("utf-8"), add_special_tokens=False).ids for raw in prompt_bytes]
    if not all(corpus):
        p.error("a prompt file has no tokens")
    second_depth = args.decode_context + (args.decode_steps if args.reuse_prefix_for_deep_run else 0)
    repeats_prompt = (len(corpus[0]) < max(args.prefill_tokens, args.decode_context) or
                      len(corpus[1]) < second_depth)
    if args.audit_dual512 and repeats_prompt:
        p.error("dual 512K speed trials must not repeat the prompt")
    prompt = [np.resize(np.asarray(x, dtype=np.int32), args.decode_context) for x in corpus]
    if args.audit_dual512 and np.array_equal(prompt[0], prompt[1]):
        p.error("dual 512K speed trials need distinct token sequences at the requested depth")
    prefill_ids = np.resize(np.asarray(corpus[0], dtype=np.int32), args.prefill_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    session = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    report = {"model": str(args.model.resolve()), "quantization": config["quantization"], "tp": 2,
              "slots": 2, "max_context_per_slot": args.ctx, "kv_format": "seal4", "draft": False,
              "chunk": args.chunk, "rnn_history": 1, "runs": args.runs, "repeats_prompt": repeats_prompt,
              "prompt_sources": [str(f) for f in args.prompt_file],
              "prompt_sha256": [hashlib.sha256(raw).hexdigest() for raw in prompt_bytes],
              "deep_prefix_reuse": args.reuse_prefix_for_deep_run,
              "native_column_fast_path_requested": os.environ.get("MLC_NATIVE_IDENTITY_COLUMNS") == "1",
              "native_wmma_prefill_requested": os.environ.get("MLC_NATIVE_WMMA_PREFILL") == "1",
              "native_blas_prefill_requested": os.environ.get("MLC_NATIVE_BLAS_PREFILL") == "1",
              "native_blas_moe_tile_requested": os.environ.get("MLC_NATIVE_BLAS_GROUP", "off"),
              "native_precise_prefill_requested": os.environ.get("MLC_NATIVE_PRECISE_PREFILL") == "1",
              "native_wide_dot_requested": os.environ.get("MLC_NATIVE_WIDE_DOT", "off"),
              "native_decode_mode_requested": os.environ.get("MLC_NATIVE_DECODE_FAST", "off"),
              "qsa_short_sort_requested": os.environ.get("MLC_QSA_SHORT_SORT") == "1",
              "seal_decode_mirror": (os.environ.get("MLC_SEAL_DECODE_MIRROR") == "1" and args.ctx <= 16384),
              "seal_direct_attention_requested": os.environ.get("MLC_SEAL_DIRECT_ATTENTION") == "1",
              "seal_split_encode_requested": os.environ.get("MLC_SEAL_SPLIT_ENCODE") == "1",
              "volta_rope_table_requested": os.environ.get("MLC_VOLTA_ROPE_TABLE") == "1",
              "worker_decode_block": args.worker_decode_block,
              "nccl_env": {k: os.environ[k] for k in ("NCCL_PROTO", "NCCL_MIN_NCHANNELS",
                                                        "NCCL_MAX_NCHANNELS", "NCCL_P2P_DISABLE", "NCCL_BUFFSIZE")
                           if k in os.environ},
              "runtime_greedy": args.runtime_greedy, "profile_case": args.profile_case, "trials": []}
    report['paired_decode'] = args.paired_decode
    report['paired_kernel_options'] = {k: os.environ[k] for k in (
        'MLC_NEXT_PP', 'MLC_NEXT_TG', 'MLC_NEXT_EXPAND', 'MV_WRITE_FMA', 'MV_MOE_FMA',
        'MV_BOOST_PP', 'MV_BOOST_MHC', 'MV_BOOST_ATTN', 'MV_BOOST_IO', 'MV_BOOST_TG', 'MV_GATE_FMA',
        'MLC_GDN_PIPE_STAGES', 'MLC_GDN_PIPE_COLUMNS', 'MLC_VOLTA_SCAN_FAST',
        'MLC_VOLTA_BULK_PAIR', 'MLC_SEAL_SPLIT_FAST', 'MV_TWIN_DENSE',
        'MV_WRITE_FAST', 'MLC_TP2_BULK', 'MLC_VOLTA_SCAN_V2', 'MLC_NATIVE_PLE_PARALLEL', 'MV_TWIN_PLE',
        'MV_DIRECT_EMBED', 'MLC_QSA_TOP_V2', 'MLC_NEXT_DEQUANT',
        'MV_PAIR_MHC', 'MV_SINGLE_2048', 'MV_SINGLE_6176', 'MV_SINGLE_HEAD',
        'MV_PAIR_2048', 'MV_PAIR_6176', 'MV_PAIR_HEAD') if k in os.environ}
    report["host_ple"] = host_ple
    report["rank_local_top1"] = rank_top1
    report["qsa_compact_sort_requested"] = os.environ.get("MLC_QSA_COMPACT_SORT") == "1"
    report["decode_head_tile_requested"] = os.environ.get("MLC_VOLTA_DECODE_HEAD_TILE", "8")
    report["native_exact_tiled_requested"] = exact_tiled
    report["native_tc_min_rows_requested"] = tc_min_rows
    report["decode_scan_requested"] = os.environ.get("MLC_VOLTA_DECODE_SCAN") == "1"
    report["native_q8_head_soa_requested"] = os.environ.get("MLC_NATIVE_Q8_HEAD_SOA") == "1"
    report["native_q8_mhc_soa_requested"] = os.environ.get("MLC_NATIVE_Q8_MHC_SOA") == "1"
    report["mhc_pipeline_requested"] = os.environ.get("MLC_NATIVE_MHC_PIPELINE", "0")
    report["bulk_split_requested"] = os.environ.get("MLC_SEAL_BULK_SPLIT") == "1"
    report["native_exact_q8_requested"] = os.environ.get("MLC_NATIVE_EXACT_Q8", "off")
    report["native_exact_group_requested"] = os.environ.get("MLC_NATIVE_EXACT_GROUP") == "1"
    report["native_dense_fast_requested"] = os.environ.get("MLC_NATIVE_DENSE_FAST") == "1"
    report["tp2_exchange_requested"] = exchange
    report["packed_attention_reuse_requested"] = os.environ.get("MLC_SEAL_REUSE_GATHER") == "1"
    report["gathered_scan_requested"] = os.environ.get("MLC_VOLTA_GATHER_SCAN") == "1"
    report["seal_pair_gather_requested"] = os.environ.get("MLC_SEAL_PAIR_GATHER") == "1"
    report["native_group_wmma_v2_requested"] = os.environ.get("MLC_NATIVE_GROUP_WMMA_V2") == "1"
    report["native_q8_direct_requested"] = os.environ.get("MLC_NATIVE_Q8_DIRECT") == "1"
    report["router_mode"] = os.environ.get("MLC_NATIVE_WARP_ROUTER", "0")
    report["gdn_step_mode"] = os.environ.get("MLC_NATIVE_GDN_STEP", "0")
    report["ple_readahead"] = os.environ.get("MLC_NATIVE_PLE_READAHEAD") == "1"
    report["bulk_attention_mode"] = os.environ.get("MLC_VOLTA_BULK_FAST", "0")
    report["batch_attention_requested"] = os.environ.get("MLC_VOLTA_BATCH_ATTENTION") == "1"
    report["decode_kernels_requested"] = {
        name: os.environ.get("MLC_NATIVE_" + name) == "1"
        for name in ("MIX_VECTOR", "DOWN_PAIR", "WARP_ROUTER", "ROUTE_PAIR")
    }

    def sync():
        for rank in range(2):
            session._sync_worker(rank)

    def process_prompt(target, slot, ids, profile_last=0):
        assert slot.length == 0
        output = None
        capturing = False
        for offset in range(0, len(ids), args.chunk):
            if profile_last and not capturing and offset >= len(ids) - profile_last:
                profile(target, "single_prefill", True)
                capturing = True
            chunk = ids[offset:offset + args.chunk]
            output = (target.greedy(slot, chunk, "prefill") if args.runtime_greedy
                      else int(target.forward(slot, chunk, "prefill").logits[-1].argmax()))
            if len(ids) > 65536 and (offset + args.chunk) // 16384 != offset // 16384:
                print(json.dumps({"prefill_progress": slot.length, "target_tokens": len(ids),
                                  "slot": slot.index}), flush=True)
        assert slot.length == len(ids)
        if capturing:
            profile(target, "single_prefill", False)
        return output

    def legacy_prompt(target, slot, ids):
        for offset in range(0, len(ids), args.chunk):
            last = target.forward(slot, ids[offset:offset + args.chunk], "prefill").logits[-1]
        return int(last.argmax())

    def decode(target, slot, anchor):
        if args.runtime_greedy:
            return target.greedy(slot, [anchor], "decode")
        return int(target.forward(slot, [anchor], "decode").logits[-1].argmax())

    def profile(target, case, started):
        if args.profile_case == case:
            target.call("mlc.qwen4_long_cache.cuda_profiler")(started)
            sync()

    def sample_ple(stage):
        # These are cumulative per-worker counters. Do not call mincore,
        # perform any RPCs, or touch the table inside the throughput timer.
        if not args.audit_dual512 or args.profile_case:
            return
        counters = target.call("mlc.disk_table.stats")("qwen4_ngram_table_0")
        both = [json.loads(str(counters.debug_get_from_remote(r))) for r in range(2)]
        report.setdefault("ple_samples", []).append({"stage": stage, "ranks": both})

    def timed_decodes(target, anchors, trial):
        active = target.slots[:len(anchors)]
        case = "single_decode" if len(active) == 1 else "dual_decode"
        starts = [s.length for s in active]
        sample_ple(f"{case}.{trial}.begin")
        sync()
        profile(target, case, True)
        begin = time.monotonic()
        ended = [[] for _ in active]
        chains = [[anchor] for anchor in anchors]
        if args.worker_decode_block and len(active) == 1:
            for offset in range(0, args.decode_steps, args.worker_decode_block):
                n = min(args.decode_steps - offset, args.worker_decode_block)
                chains[0].extend(target.greedy_block(active[0], chains[0][-1], n))
            sync()
            elapsed = time.monotonic() - begin
            profile(target, case, False)
            end = active[0].length
            if end != starts[0] + args.decode_steps:
                raise RuntimeError("decode block did not commit all steps")
            return {"case": case, "trial": trial, "seconds": elapsed, "decode_steps": args.decode_steps,
                    "aggregate_tokens_per_s": args.decode_steps / elapsed, "start_context": starts,
                    "end_context": [end], "next_token_ids": [chains[0][-1]], "greedy_chains": chains,
                    "streams": [{"steps": args.decode_steps, "effective_tokens_per_s": args.decode_steps / elapsed,
                                 "tpot_p50_ms": None, "tpot_p95_ms": None}]}
        paired = args.paired_decode and len(active) == 2
        for _ in range(args.decode_steps):
            if paired:
                anchors[:] = target.greedy_pair(anchors)
                completed = time.monotonic()
            for i, slot in enumerate(active):
                if not paired:
                    anchors[i] = decode(target, slot, anchors[i])
                    completed = time.monotonic()
                ended[i].append(completed)
                chains[i].append(anchors[i])
        sync()
        result = decode_metrics(ended, [begin] * len(anchors), time.monotonic() - begin)
        profile(target, case, False)
        result.update(case=case, trial=trial,
                      start_context=starts, end_context=[s.length for s in active],
                      next_token_ids=anchors, greedy_chains=chains)
        if args.audit_dual512 and not args.profile_case and not paired:
            # Derive per-request execution time from already collected stamps.
            # Unlike TPOT this excludes the other slot's turn.
            previous = begin
            spans = [[] for _ in active]
            for completions in zip(*ended, strict=True):
                for i, end in enumerate(completions):
                    spans[i].append((end - previous) * 1000)
                    previous = end
            result["turn_ms"] = [dict(p50=median(t), p95=percentile(t, .95), peak=max(t)) for t in spans]
        sample_ple(f"{case}.{trial}.end")
        assert result["end_context"] == [n + args.decode_steps for n in starts]
        return result

    def record(result):
        report["trials"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    def audit_memory(stage):
        if not args.audit_dual512:
            return
        sync()
        def both(method, *params):
            value = target.call("mlc.qwen4_long_cache." + method)(*params)
            return [int(value.debug_get_from_remote(rank)) for rank in range(2)]
        slots = [both("resident_bytes", target.cache, i) for i in range(2)]
        # 10 local attention layers, 524288 positions, Seal4 K and V +
        # scales, packed means and pooled index keys. Exclude sink/tail here.
        minimum = 10 * 524288 * (256 + 8 + 64) + 10 * 32768 * 264
        if any(v < minimum for slot in slots for v in slot):
            raise RuntimeError(f"missing physical Seal4 reservation: {slots}")
        sample = {"slot_bytes_by_rank": slots, "free_bytes_by_rank": both("free_bytes")}
        report.setdefault("dual512_memory", {})[stage] = sample
        print(json.dumps({stage: sample}), flush=True)

    vision = None
    try:
        begin = time.monotonic()
        session.init_ccl("nccl", 0, 1)
        target = LongTarget(session, args.model.resolve(), args.model_lib.resolve(),
                            args.ctx, 2, args.chunk, "seal4", max_history=1)
        if exchange:
            # Each worker holds its own pin on this run's private mapping.
            # Drop the filesystem name once both workers have mapped the file.
            with tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="mlc-qwen4-") as mailbox:
                os.fchmod(mailbox.fileno(), 0o600)
                os.ftruncate(mailbox.fileno(), target.exchange_bytes)
                opened = target.call("mlc.qwen4.tp2_exchange.open")(mailbox.name)
                ranks = [opened.debug_get_from_remote(rank) for rank in range(2)]
                if ranks != [0, 1]:
                    raise RuntimeError("TP2 mailbox rank mismatch")
                del opened
        # Begin allocates first-use capacity for a slot. Abort before RNN or a
        # forward so both slots are fully allocated even in a single-stream case.
        for slot in target.slots:
            target.call("mlc.qwen4_long_cache.begin")(target.cache, slot.index, 1, False)
            target.call("mlc.qwen4_long_cache.abort")(target.cache)
        report['q8_plane_bytes_per_rank'] = target.prepare_decode()
        report['kernels'] = 'optimized' if target.optimized else 'baseline'
        report['q8_status'] = target.q8_status
        report['native_weight_id'] = target.config.get('native_weight_id', 'legacy')
        if args.paired_decode and not target.optimized:
            raise RuntimeError('paired benchmarks require a paired graph')
        if target.native_layout.get('schema_version') == 2 and args.vision is not None:
            raise RuntimeError('new weight layouts are text-only until independent vision acceptance')
        if args.vision is not None:
            from mneme_vision import Vision
            markers = ('<|vision_start|>', '<|vision_end|>', '<|image_pad|>')
            if [tok.token_to_id(s) for s in markers] != [248053, 248054, 248056]:
                raise RuntimeError('incompatible Qwen4 image tokens')
            vision = Vision(args.vision, Path(os.environ['MLC_LIBRARY_PATH']) / 'libmneme_vision.so')
            features = vision.encode(bytes(512 * 512 * 3))
            for slot in target.slots:
                target.bind_image(slot, 1, features)
                target.greedy(slot, [248053] + [248056] * 256 + [248054] + [1] * 254, 'prefill')
                written = target.call('mlc.qwen4_long_cache.written')(target.cache, slot.index)
                if [int(written.debug_get_from_remote(r)) for r in range(2)] != [256, 256]:
                    raise RuntimeError('incomplete image insertion during warmup')
                target.reset(slot)
            report['vision_encoder'] = {'precision': 'F16', 'arena_bytes': vision.arena_bytes}
        sync()
        report["load_and_reserve_s"] = time.monotonic() - begin
        audit_memory("reserved")
        sample_ple("reserved")
        for slot, ids in zip(target.slots, prompt):
            anchor = process_prompt(target, slot, ids[:min(32, len(ids))])
            if slot.length < args.ctx:
                decode(target, slot, anchor)
            target.reset(slot)

        if args.paired_decode:
            warm = [target.greedy(slot, ids[:args.chunk], 'prefill') for slot, ids in zip(target.slots, prompt)]
            target.greedy_pair(warm)
            for slot in target.slots:
                target.reset(slot)
        if args.check_greedy_steps:
            slot = target.slots[0]
            first = legacy_prompt(target, slot, prompt[0])
            reference = [first]
            for _ in range(args.check_greedy_steps):
                reference.append(int(target.forward(slot, [reference[-1]], "decode").logits[-1].argmax()))
            target.reset(slot)
            # Compare the full greedy chain (including first token), not just
            # the final token, without timing this validation as throughput.
            for offset in range(0, len(prompt[0]), args.chunk):
                first = target.greedy(slot, prompt[0][offset:offset + args.chunk], "prefill")
            actual = [first]
            for _ in range(args.check_greedy_steps):
                actual.append(target.greedy(slot, [actual[-1]], "decode"))
            if actual != reference:
                first_mismatch = next(i for i, (a, b) in enumerate(zip(actual, reference)) if a != b)
                raise RuntimeError(f"GPU greedy parity failed at step {first_mismatch}")
            report["greedy_parity"] = {"prefill_tokens": int(len(prompt[0])), "verified_ids": actual}
            target.reset(slot)
            if args.audit_dual512:
                other = target.slots[1]
                reference = [legacy_prompt(target, other, prompt[1])]
                for _ in range(args.check_greedy_steps):
                    reference.append(int(target.forward(other, [reference[-1]], 'decode').logits[-1].argmax()))
                target.reset(other)
                report['greedy_parity']['slot1_reference'] = reference
            audit_memory("after_check")
            sample_ple("after_check")

        for i in range(1, args.runs + 1):
            target.reset(target.slots[0])
            target.reset(target.slots[1])
            sync()
            start = time.monotonic()
            first = process_prompt(target, target.slots[0], prefill_ids,
                                   max(512, args.chunk) if args.profile_case == "single_prefill" else 0)
            sync()
            elapsed = time.monotonic() - start
            record({"case": "single_prefill", "trial": i, "seconds": elapsed,
                    "input_tokens": len(prefill_ids), "tokens_per_s": len(prefill_ids) / elapsed,
                    "next_token_id": first})

            if not args.reuse_prefix_for_deep_run and not args.audit_dual512:
                target.reset(target.slots[0])
                first = process_prompt(target, target.slots[0], prompt[0])
            first_decode = timed_decodes(target, [first], i)
            if args.audit_dual512 and args.check_greedy_steps:
                verified = report['greedy_parity']['verified_ids']
                if first_decode['greedy_chains'][0][:len(verified)] != verified:
                    raise RuntimeError('timed single-stream trajectory differs from parity check')
            record(first_decode)

            if args.reuse_prefix_for_deep_run:
                second_ids = np.resize(np.asarray(corpus[1], dtype=np.int32), second_depth)
                second = process_prompt(target, target.slots[1], second_ids)
                record(timed_decodes(target, [first_decode["next_token_ids"][0], second], i))
                continue

            for slot in target.slots:
                target.reset(slot)
            if args.audit_dual512:
                sync()
                start = time.monotonic()
                anchors = dual_prefill(target, prompt, args.chunk, args.runtime_greedy)
                sync()
                elapsed = time.monotonic() - start
                total = sum(map(len, prompt))
                record({"case": "dual_prefill", "trial": i, "seconds": elapsed,
                        "input_tokens": total, "tokens_per_s": total / elapsed})
            else:
                anchors = [process_prompt(target, slot, ids) for slot, ids in zip(target.slots, prompt)]
            dual_decode = timed_decodes(target, anchors, i)
            if args.audit_dual512:
                if first_decode['greedy_chains'][0] != dual_decode['greedy_chains'][0]:
                    raise RuntimeError('slot zero differs between single and dual decode')
                if args.check_greedy_steps:
                    other = report['greedy_parity']['slot1_reference']
                    if dual_decode['greedy_chains'][1][:len(other)] != other:
                        raise RuntimeError('slot one differs from its independent full-logit trajectory')
                if i == 1:
                    dual_reference = dual_decode['greedy_chains']
                elif dual_decode['greedy_chains'] != dual_reference:
                    raise RuntimeError('dual decode differs between trials')
            record(dual_decode)
        audit_memory("after_trials")
        sample_ple("after_trials")
        if args.release_target_before_shutdown:
            print("Releasing worker VM and captured CUDA graphs", flush=True)
            target.release()
            print("Worker VM released", flush=True)
        if exchange:
            closed = session.get_global_func("mlc.qwen4.tp2_exchange.close")()
            epochs = [int(closed.debug_get_from_remote(rank)) for rank in range(2)]
            # In audit mode also validate the second prompt via full logits.
            checks = (2 + int(args.audit_dual512)) * args.check_greedy_steps
            expected = 80 * (2 + checks + 3 * args.runs * args.decode_steps)
            if args.paired_decode:
                pair_updates = args.runs * args.decode_steps
                expected += 80 * (1 - pair_updates)
                second = [n >> 32 for n in epochs]
                if second != [80 * (1 + pair_updates)] * 2:
                    raise RuntimeError('paired TP2 epoch mismatch')
                report['tp2_paired_calls'] = second
                epochs = [n & 0xffffffff for n in epochs]
            if epochs != [expected, expected]:
                raise RuntimeError(f"TP2 mailbox expected {expected} calls per rank, observed {epochs}")
            report["tp2_exchange_calls"] = epochs
            del closed
    finally:
        try:
            if vision is not None:
                vision.close()
        finally:
            session.shutdown()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        print(file=f)


if __name__ == "__main__":
    main()
