# SPDX-License-Identifier: Apache-2.0
"""Single-stream V100 long prefill, fixed-step decode or EOS-aware code chat."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_chat import encode_chat
from q38_model import EOS, MODEL, inputs
from q38_perf import AcceleratedTP


def prompt(tok, depth, path):
    if path:
        text = path.read_text(encoding='utf-8')
    else:
        text = ''.join(f'Day {day}: The library received {7 * day % 53 + 10} books and lent '
                       f'{3 * day % 19 + 1} to readers. The staff checked the shelves at noon.\n'
                       for day in range(1, 1801))
    ids = tok.encode(text, add_special_tokens=False).ids[:depth]
    if len(ids) != depth:
        raise ValueError('Need a longer input; no automatic padding')
    return ids


def code_prompt(tok, depth, task, *, variant=0):
    """Use public CUDA sources, no prompt padding, truncation only at the end of the source."""
    folder = ROOT / 'overlay/mlc-qwen4-exp/cpp'
    files = (
        'qwen38/attn.cu', 'qwen38/quant.cu', 'qwen38/graph.cu', 'qwen38/gdn.cu',
        'gguf_native/gguf_kernels.cu', 'gguf_native/gguf_decode_fast.cu',
        'gguf_native/gguf_blas_prefill.cu', 'sealkv/volta_seal_codec.cu')
    if variant == 1:
        files = files[1::2] + files[::2]
    elif variant != 0:
        raise ValueError('Expected prompt variant 0 or 1')
    source = '\n'.join((folder / name).read_text(encoding='utf-8') for name in files)
    question = {
        'review': 'Explain how the CUDA kernels in this code use warp reductions and shared memory. '
                  'Discuss at least three specific examples, the synchronization requirements, '
                  'and the tradeoffs. Write a detailed technical review in your own words.',
        'extract': 'Quote the complete definition of the CUDA kernel gdn_prepare, starting at '
                   'extern "C" and ending at its closing brace. Preserve all whitespace and '
                   'comments verbatim. Do not add an explanation.',
    }[task]
    if variant == 1:
        question = {
            'review': 'Review the CUDA implementation above for memory bandwidth bottlenecks. '
                      'Explain the weight layouts, coalescing and register use to a new engineer. '
                      'Give at least five concrete observations with their implications.',
            'extract': 'Quote the complete definition of the CUDA function weight, starting at '
                       'template<int Q> and ending at its closing brace. Preserve the exact code, '
                       'including comments, with no explanation.',
        }[task]
    prefix = tok.encode(source, add_special_tokens=False).ids
    # A newline at the code boundary can merge with the preceding token.
    # Try a labelled question when neighbouring prefix lengths skip the target.
    for separator in ('\n\n', '\n\nQuestion: ', '\n\nTask:\n'):
        size = min(len(prefix), depth - 64)
        tried = set()
        while 0 < size <= len(prefix) and size not in tried and len(tried) < 8:
            tried.add(size)
            body = tok.decode(prefix[:size]) + separator + question
            ids = encode_chat(tok, [{'role': 'user', 'content': body}], model=MODEL)
            if len(ids) == depth:
                return ids
            size += depth - len(ids)
    raise ValueError('Unable to form the requested code chat depth without padding')


def sync(target):
    for dev in target.devices:
        dev.synchronize()


def measure(target, ids, steps, lookup, *, stop_at_eos=False):
    target.lookahead = lookup
    target.reset(0)
    sync(target)
    start = perf_counter()
    for first in range(0, len(ids), target.chunk):
        token = target.greedy(0, ids[first:first + target.chunk], 'prefill')
    sync(target)
    prefill_s = perf_counter() - start
    if target.position != len(ids):
        raise RuntimeError('Unexpected prefill position')
    chain = [token]
    start = perf_counter()
    while len(chain) <= steps and not (stop_at_eos and chain[-1] in EOS):
        if lookup:
            predictions = target.decode_many(chain[-1], steps + 1 - len(chain), EOS if stop_at_eos else ())
        else:
            predictions = [target.greedy(0, [chain[-1]], 'decode')]
        chain.extend(predictions)
    sync(target)
    decode_s = perf_counter() - start
    actual = len(chain) - 1
    first_eos = next((i for i, token in enumerate(chain) if token in EOS), None)
    if (not 0 <= actual <= steps or (actual != steps and not (stop_at_eos and first_eos == actual))
            or (stop_at_eos and first_eos not in (None, actual)) or target.position != len(ids) + actual or
            any(layer.attention.pos != target.position for group in target.groups for layer in group)):
        raise RuntimeError('Unexpected committed length or cache position')
    if any(type(i) is not int or not 0 <= i < target.active_vocab for i in chain):
        raise RuntimeError('Prediction outside active vocabulary')
    return chain, dict(prefill_s=prefill_s, decode_s=decode_s, prefill_tps=len(ids) / prefill_s,
                       decode_tps=actual / decode_s if actual else None, decoded=actual,
                       first_eos=first_eos, committed=target.position,
                       verify_calls=target.verify_calls, verified_outputs=target.verified_tokens)


def emit(**kwargs):
    print(json.dumps(kwargs, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'work/qwen38')
    p.add_argument('--depth', type=int, nargs='+', default=[8192, 32768])
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--lookup', action='store_true', help='also run verifier and compare to single-step')
    p.add_argument('--no-reuse', action='store_true', help='unpack weights again for each prefill tile')
    p.add_argument('--task', choices=('fixed', 'review', 'extract'), nargs='+', default=['fixed'],
                   help='fixed-step synthetic benchmark or EOS-aware CUDA source chat')
    p.add_argument('--text', type=Path, help='use your own UTF-8 text instead of patterned input')
    args = p.parse_args()
    if args.text and args.task != ['fixed']:
        p.error('--text is only valid for --task fixed')
    context = 65536
    if not (1 <= args.rounds <= 30 and 1 <= args.steps <= 4096 and
            all(1 <= d <= context - args.steps for d in args.depth)):
        p.error('Invalid rounds, steps or context')
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() != 2 or not all(
            'V100' in str(cp.cuda.runtime.getDeviceProperties(i)['name']) for i in (0, 1)):
        p.error('Expected two dedicated V100 GPUs')
    tok, tensors = inputs(args.model)
    target = AcceleratedTP(tensors, context=context, lookahead=args.lookup)
    target.prefill_reuse = not args.no_reuse
    del tensors
    modes = [False, True] if args.lookup else [False]
    warm = prompt(tok, target.chunk, None)
    measure(target, warm, 4, False)
    if args.lookup:
        target.lookahead = True
        target.prepare_verifier()
        measure(target, warm, 32, True)
    emit(event='ready', context=context, kv='fp16', tp=2, chunk=target.chunk, tile=target.tile,
         steps=args.steps, rounds=args.rounds, tasks=args.task, kv_bytes=target.cache_bytes_by_gpu,
         prefill_reuse=target.prefill_reuse)
    for task in args.task:
        run_task(target, tok, modes, args, task)


def run_task(target, tok, modes, args, task):
    for depth in args.depth:
        ids = prompt(tok, depth, args.text) if task == 'fixed' else code_prompt(tok, depth, task)
        raw = (' '.join(map(str, ids)) + '\n').encode('ascii')
        emit(event='input', depth=depth, task=task, stop_at_eos=task != 'fixed',
             input='custom' if args.text else 'patterned' if task == 'fixed' else 'source',
             input_sha256=hashlib.sha256(raw).hexdigest())
        reference = None
        series = {m: [] for m in modes}
        for trial in range(args.rounds):
            for lookup in (modes if trial % 2 == 0 else modes[::-1]):
                chain, result = measure(target, ids, args.steps, lookup, stop_at_eos=task != 'fixed')
                if reference is None:
                    reference = chain
                mismatch = next((i for i, (x, y) in enumerate(zip(reference, chain)) if x != y),
                                None if len(chain) == len(reference) else min(len(chain), len(reference)))
                emit(event='trial', depth=depth, task=task, trial=trial + 1, lookup=lookup,
                     first_mismatch=mismatch, checked=len(chain),
                     chain_sha256=hashlib.sha256((' '.join(map(str, chain)) + '\n').encode('ascii')).hexdigest(),
                     **result)
                if mismatch is not None:
                    raise RuntimeError('Divergent greedy chain')
                series[lookup].append(result)
        for lookup, rows in series.items():
            emit(event='median', depth=depth, task=task, lookup=lookup,
                 prefill_tps=median(r['prefill_tps'] for r in rows),
                 decode_tps=median(r['decode_tps'] for r in rows) if rows[0]['decoded'] else None)


if __name__ == '__main__':
    main()
