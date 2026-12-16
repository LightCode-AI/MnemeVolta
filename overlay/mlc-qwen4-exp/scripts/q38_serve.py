#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the pinned Qwen3.8 files or run the loopback service."""

import argparse
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
from queue import Full, Queue
import signal
from threading import Event, Thread

from mneme_api import make_handler, schedule, validate_key
from q38_model import CHUNK, CONTEXT, CONTEXTS, EOS, MODEL, PAIR_CONTEXTS, Target, inputs


def run_engine(args, pending, ready):
    target = None
    try:
        execution = getattr(args, 'execution', 'original')
        paired = execution == 'mtp2'
        if paired:
            from q38_pair import PairedTP
            tokenizer, tensors, reader = inputs(args.model, with_reader=True)
            target = PairedTP(tensors, reader, context=args.context)
            del reader
        else:
            tokenizer, tensors = inputs(args.model)
        if execution in ('fast', 'lookup'):
            from q38_perf import AcceleratedTP
            target = AcceleratedTP(tensors, context=args.context, lookahead=execution == 'lookup')
        elif not paired and args.tp:
            from q38_tp import TPTarget
            target = TPTarget(tensors, context=args.context, kv=args.kv)
        elif not paired:
            target = Target(tensors, args.single_gpu, context=args.context, kv=args.kv)
        del tensors
        vision = None
        if args.vision:
            from mneme_image import check_pillow
            from q38_vision import Vision
            check_pillow()
            vision = Vision(args.model / 'mmproj-F16.gguf')
            target.bind_image(0, 1, vision.encode(bytes(512 * 512 * 3)))
        # Exercise both cuBLAS prefill and native GEMV before publishing readiness.
        chunk = CHUNK if execution == 'original' else target.chunk
        if paired:
            target.warmup()
        else:
            ids = [1] * chunk if vision is None else [248053] + [248056] * 256 + [248054]
            if len(ids) < chunk:
                ids.extend([1] * (chunk - len(ids)))
            for start in range(0, len(ids), chunk):
                first = target.greedy(0, ids[start:start + chunk], 'prefill')
            target.greedy(0, [first], 'decode')
            target.reset(0)
        if execution == 'lookup':
            target.prepare_verifier()
        ready.set_result({
            'model': MODEL, 'quantization': 'UD-Q4_K_M',
            'profile': 'qwen38-tp' if args.tp else 'qwen38-single' if args.single_gpu else 'qwen38',
            'gpus': len(target.devices), 'tp': 2 if args.tp else 1, 'slots': 2 if paired else 1,
            'context_per_slot': args.context, 'kv': args.kv, 'kv_bytes_by_gpu': target.cache_bytes_by_gpu,
            'prefill_chunk': chunk, 'runtime_greedy': True, 'draft': paired, 'mapped_ple': False,
            'mtp_width': 2 if paired else 0,
            'execution': execution, 'prompt_lookup': execution == 'lookup',
            'decode_graph': (target.verifier is not None if paired else
                             execution != 'original' and target.decode_graph is not None),
            'vision': args.vision, 'image_input': {'precision': 'F16', 'side': 512, 'tokens': 256,
                                                 'max_images': 1} if vision is not None else None,
            'placement': 'tensor' if args.tp else 'host-staged' if args.single_gpu else 'layers-32+32',
        })
        print('QWEN38_SERVER_READY', flush=True)
        schedule(target, tokenizer, EOS, pending, vision=vision)
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)
        raise
    finally:
        if target is not None and hasattr(target, 'close'):
            target.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('work/qwen38'))
    p.add_argument('--check', action='store_true', help='verify hashes, tokenizer and GGUF on CPU and exit')
    p.add_argument('--port', type=int, default=8092)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--single-gpu', action='store_true', help='stage the last 16 layers from host memory')
    mode.add_argument('--tp', action='store_true', help='shard each decoder layer across two GPUs')
    p.add_argument('--context', type=int, choices=sorted(set(CONTEXTS + PAIR_CONTEXTS)), default=CONTEXT)
    p.add_argument('--kv', choices=('fp16', 'seal4'), default='fp16')
    p.add_argument('--execution', choices=('original', 'fast', 'lookup', 'mtp2'), default='original',
                   help='TP2 FP16: fast, verified lookup or dual-stream native MTP=2')
    p.add_argument('--vision', action='store_true', help='enable the Qwen3.8 F16 image projector')
    args = p.parse_args()
    key = os.environ.pop('QV_API_KEY', None)
    if args.check:
        tok, tensors = inputs(args.model)
        print(f'{MODEL} UD-Q4_K_M OK: {len(tensors)} main tensors, {tok.get_vocab_size()} active tokens')
        return
    try:
        validate_key(key)
    except ValueError as exc:
        p.error(str(exc))
    if not 1024 <= args.port <= 65535:
        p.error('port must be between 1024 and 65535')
    if os.environ.get('QV_VISION', '0') not in ('0', '1'):
        p.error('QV_VISION must be 0 or 1')
    args.vision = args.vision or os.environ.get('QV_VISION') == '1'
    if os.environ.get('QV_CONTEXT_CACHE_MIB', '0') != '0' or 'QV_KERNELS' in os.environ:
        p.error('Qwen3.8 does not use Qwen4 context snapshots or graph profiles; unset these options')
    if args.execution == 'mtp2':
        if not args.tp or args.kv != 'fp16' or args.context not in PAIR_CONTEXTS or args.vision:
            p.error('mtp2 requires text-only --tp, FP16 KV and 8192/32768/36864 positions per slot')
    elif args.context not in CONTEXTS:
        p.error('36864 positions per slot is reserved for mtp2')
    elif args.execution != 'original':
        if not args.tp or args.kv != 'fp16' or args.context > 65536:
            p.error('fast/lookup require --tp, --kv fp16 and at most 65536 positions')
    elif args.context > CONTEXT and (args.kv != 'seal4' or args.single_gpu):
        p.error('long contexts in original mode require two GPUs and --kv seal4')
    ready, pending, stop = Future(), Queue(2), Event()
    worker = Thread(target=run_engine, args=(args, pending, ready), name='Qwen3.8')
    handler = make_handler(pending, ready, worker, key)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        server.timeout = 0.5
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        worker.start()
        print(f'Listening on 127.0.0.1:{args.port}; authentication={"on" if key else "off"}', flush=True)
        try:
            while worker.is_alive() and not stop.is_set():
                server.handle_request()
            if not stop.is_set():
                raise SystemExit('Qwen3.8 worker stopped unexpectedly')
        finally:
            while worker.is_alive():
                try:
                    pending.put(None, timeout=0.2)
                    break
                except Full:
                    continue
            worker.join()


if __name__ == '__main__':
    main()
