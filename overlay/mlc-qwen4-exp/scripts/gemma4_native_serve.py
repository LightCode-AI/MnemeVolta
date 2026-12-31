"""Serve Gemma 4 with MnemeVolta's GGUF/SM70 engine and OpenAI request scheduler."""

import argparse
import os
import signal
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

from gemma4_chat import END, EOS, GemmaPrompt, GemmaTokenizer
from mneme_api import make_handler, schedule, validate_key
from mneme_gemma4 import GemmaTarget, GemmaVision

MODEL = "Gemma4-26B-A4B-QAT-HauhauCS-Balanced"


def accept_alias(value):
    if len(value) > 160 or not value or any(not "!" <= ch <= "~" for ch in value):
        raise argparse.ArgumentTypeError("expected a visible ASCII model ID")
    return value


def run(args, pending, ready):
    try:
        tok = GemmaTokenizer(args.weights / "tokenizer-meta.json")
        draft = (args.draft, args.weights / "mtp.index") if args.draft else None
        with GemmaTarget(
            args.lib, args.model, args.weights / "main.index", args.context, args.slots, args.rope, draft
        ) as target:
            target.proposal_count = args.proposals if draft else 0
            vision = (
                GemmaVision(target, args.vision, args.weights / "vision.index") if args.vision else None
            )
            for slot in target.slots:
                target.greedy(slot, [2, 105, 107], "prefill")
                target.reset(slot)
            ready.set_result(
                dict(
                    model=MODEL,
                    tp=2,
                    slots=args.slots,
                    context_per_slot=args.context,
                    quantization="Q4_K_M",
                    runtime_greedy=True,
                    backend="mneme-gemma4",
                    model_aliases=args.accept_model_id,
                    prefill_chunk=target.chunk,
                    vision=bool(vision),
                    rope=args.rope,
                    draft=bool(draft),
                    draft_limit=target.draft_limit if draft else 0,
                    proposals=target.proposal_count,
                )
            )
            schedule(target, tok, {EOS, END, 50}, pending, prompt_type=GemmaPrompt, vision=vision)
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--context", type=int)
    p.add_argument("--draft", type=Path)
    p.add_argument("--vision", type=Path)
    p.add_argument("--proposals", type=int, choices=(1, 3), default=1)
    p.add_argument("--slots", type=int, choices=range(1, 9), default=2)
    p.add_argument("--rope", choices=["native", "yarn", "retuned"], default="native")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--accept-model-id",
        type=accept_alias,
        action="append",
        default=[],
        help="Accept this previous model ID on requests. Responses always identify Gemma.",
    )
    p.add_argument("--port", type=int, default=8094)
    args = p.parse_args()
    if args.context is None:
        args.context = (65536 if args.draft else 262144) if args.slots <= 2 else 32768
    key = validate_key(os.environ.pop("QV_API_KEY", None))
    if args.host not in ("127.0.0.1", "localhost") and (not key or len(key) < 32):
        p.error("set a dedicated long QV_API_KEY for a non-loopback listener")
    pending, ready = Queue(args.slots), Future()
    stop = Event()
    worker = Thread(target=run, args=(args, pending, ready), name="Mneme-Gemma4")
    base = make_handler(pending, ready, worker, key, prompt_type=GemmaPrompt)

    class Handler(base):
        def do_GET(self):
            if self.path == "/health" and self.client_address[0] != "127.0.0.1" and not self.authorized():
                return
            super().do_GET()

    with ThreadingHTTPServer((args.host, args.port), Handler) as http:
        http.timeout = 0.3
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        worker.start()
        try:
            while worker.is_alive() and not stop.is_set():
                http.handle_request()
            if not stop.is_set():
                ready.result()
                raise RuntimeError("Gemma engine stopped")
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
