# SPDX-License-Identifier: Apache-2.0
"""Two independent Qwen3.8 chats, TP2, MTP=2, one wall clock per phase.

Run only with exclusive access to both V100s. The serial reference uses
the same resident parameters, single-slot prefill and the one-row graph.
"""

import argparse
import hashlib
import os
from functools import wraps
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/mlc-qwen4-exp/scripts'))
from q38_model import EOS, PAIR_CONTEXTS, inputs
from q38_pair import PairedTP
from q38_long import code_prompt, emit, measure, sync


def instrumentation(target):
    """Optional synchronized breakdown; never compare this to normal timings."""
    counters = {}
    def trace(obj, name, label):
        op = getattr(obj, name)
        @wraps(op)
        def invoke(*a, **kw):
            sync(target)
            start = perf_counter()
            result = op(*a, **kw)
            sync(target)
            count, seconds = counters.get(label, (0, 0))
            counters[label] = count + 1, seconds + perf_counter() - start
            return result
        setattr(obj, name, invoke)
    trace(target.draft, 'propose_pair', 'proposal')
    trace(target.draft, 'commit', 'repair')
    if getattr(target.draft, 'repair_enabled', False):
        trace(target.draft, 'try_repair', 'verified_repair')
    trace(target.verifier, 'step', 'verify')
    trace(target.verifier, 'commit', 'publish')
    return counters


def digest(ids):
    return hashlib.sha256((' '.join(map(str, ids)) + '\n').encode('ascii')).hexdigest()


def compare(chains, refs):
    result = []
    for got, ref in zip(chains, refs, strict=True):
        first = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
        if first is None and len(got) != len(ref):
            first = min(len(got), len(ref))
        result.append(first)
    return result


def check(target, chains, prompts, steps):
    for i, (t, chain, ids) in enumerate(zip(target.targets, chains, prompts, strict=True)):
        if not 1 <= len(chain) <= steps + 1 or len(chain) <= steps and chain[-1] not in EOS:
            raise RuntimeError('Truncated or overlong chain')
        if any(v in EOS for v in chain[:-1]) or any(type(v) is not int or not 0 <= v < t.active_vocab for v in chain):
            raise RuntimeError('Invalid emitted token')
        pos = len(ids) + len(chain) - 1
        if pos != t.position or (target.mtp_width and target.draft.pos[i] != pos) or any(
                layer.attention.pos != pos for group in t.groups for layer in group):
            raise RuntimeError(f'Incorrect committed cursor for slot {i}')
        solo = target.solo_hist[i] if getattr(target, 'single_mtp', False) else ()
        verified = sum(n * count for hist in (target.hist[i], solo) for n, count in enumerate(hist))
        if target.single_steps[i] + verified != len(chain) - 1:
            raise RuntimeError('Confirmed-token accounting failed')


class DirectPair:
    """Ablation: same resident weights and paired prefill, no draft execution.

    Use only between resets. The two graphs share the main model's live states;
    discard all old cursors before returning control to the speculative worker.
    """

    mtp_width = 0
    slots = (0, 1)

    def __init__(self, target):
        from q38_verify_graph import VerifyGraph
        self.targets, self.devices, self.chunk = target.targets, target.devices, target.chunk
        self.verifier = VerifyGraph(*self.targets, rows=1)
        self.hist = [[0] * 4 for _ in self.slots]
        self.single_steps = [0, 0]

    def reset(self, i):
        self.targets[i].reset(0)
        self.targets[i].last_hidden = None
        self.hist[i] = [0] * 4
        self.single_steps[i] = 0

    def greedy(self, i, ids, mode):
        result = self.targets[i].greedy(0, ids, mode)
        self.targets[i].last_hidden = None
        self.single_steps[i] += mode == 'decode'
        return result

    def prefill_pair(self, chunks):
        from q38_pair_pp import prefill_pair
        result = prefill_pair(*self.targets, *chunks)
        for seq in self.targets:
            seq.last_hidden = None
        return result

    def decode_pair(self, anchors, remaining, eos):
        with self.devices[0]:
            x, _ = self.targets[0]._embed(anchors)
            result = self.verifier.step(x, tuple(t.position for t in self.targets))
            self.verifier.commit((1, 1))
        for i, seq in enumerate(self.targets):
            seq.position += 1
            self.hist[i][1] += 1
        return [[token] for token in result]


def independent(target, prompts, steps):
    import q38_bulk

    refs = []
    for i, (seq, ids) in enumerate(zip(target.targets, prompts, strict=True)):
        target.reset(i)
        # Only main model rows, no candidates and no shared prompt state.
        seq.retain_hidden = False
        try:
            # The one-step reference always uses the original masked softmax,
            # including on fully visible prefixes. Do not tune the oracle.
            with patch.object(q38_bulk, 'FULL_SOFTMAX', False):
                chain, stat = measure(seq, ids, steps, False, stop_at_eos=True)
        finally:
            seq.retain_hidden = True
            seq.reset(0)
        emit(event='reference', slot=i, depth=len(ids), chain_sha256=digest(chain), **stat)
        refs.append(chain)
    return refs


def single(target, prompt, steps):
    """One live request in the two-slot worker. Count only confirmed rows."""
    if not target.single_mtp:
        raise ValueError('A native single-request run requires Q38_MTP_SINGLE=1')
    for slot in target.slots:
        target.reset(slot)
    sync(target)
    start = perf_counter()
    for off in range(0, len(prompt), target.chunk):
        anchor = target.greedy(0, prompt[off:off + target.chunk], 'prefill')
    sync(target)
    pp = perf_counter() - start
    chain = [anchor]
    start = perf_counter()
    while len(chain) <= steps and chain[-1] not in EOS:
        chain.extend(target.decode_one(0, chain[-1], steps + 1 - len(chain), EOS))
    sync(target)
    tg = perf_counter() - start
    decoded = len(chain) - 1
    seq, idle = target.targets
    committed = len(prompt) + decoded
    if (decoded > steps or (decoded < steps and chain[-1] not in EOS)
            or any(t in EOS for t in chain[:-1])
            or any(type(t) is not int or not 0 <= t < seq.active_vocab for t in chain)
            or target.draft.pos != [committed, 0] or seq.position != committed or idle.position
            or any(a.attention.pos != t.position for t in target.targets for g in t.groups for a in g)
            or sum(target.hist[0]) or sum(target.hist[1]) or sum(target.solo_hist[1])
            or target.single_steps[1] or target.single_steps[0] + sum(
                i * n for i, n in enumerate(target.solo_hist[0])) != decoded):
        raise RuntimeError('Invalid solo MTP output, accounting or slot position')
    return chain, dict(prefill_s=pp, decode_s=tg, decoded=decoded, prefill_tps=len(prompt)/pp,
                       decode_tps=decoded/tg if decoded else None, single_steps=target.single_steps[0],
                       accepted_hist=target.solo_hist[0][1:], eos=chain[-1] in EOS,
                       chain_sha256=digest(chain))


def paired(target, prompts, steps, *, serial_prefill=False):
    for i in target.slots:
        target.reset(i)
    sync(target)
    start = perf_counter()
    anchors = [None, None]
    for offset in range(0, max(map(len, prompts)), target.chunk):
        chunks = [ids[offset:offset + target.chunk] for ids in prompts]
        if not serial_prefill and all(chunks):
            anchors = list(target.prefill_pair(chunks))
        else:
            for i, ids in enumerate(chunks):
                if ids:
                    anchors[i] = target.greedy(i, ids, 'prefill')
    sync(target)
    prefill_s = perf_counter() - start
    chains = [[v] for v in anchors]
    joint_steps = 0
    start = perf_counter()
    while True:
        remaining = [steps + 1 - len(c) if c[-1] not in EOS else 0 for c in chains]
        if not any(remaining):
            break
        if min(remaining) > 0:
            out = target.decode_pair([c[-1] for c in chains], remaining, EOS)
            joint_steps += min(remaining) > target.mtp_width
            for chain, predictions in zip(chains, out, strict=True):
                chain.extend(predictions)
        else:
            i = 0 if remaining[0] else 1
            if getattr(target, 'single_mtp', False):
                chains[i].extend(target.decode_one(i, chains[i][-1], remaining[i], EOS))
            else:
                chains[i].append(target.greedy(i, chains[i][-1:], 'decode'))
    sync(target)
    decode_s = perf_counter() - start
    check(target, chains, prompts, steps)
    decoded = [len(c) - 1 for c in chains]
    return chains, dict(prefill_s=prefill_s, decode_s=decode_s, decoded=decoded,
                        prefill_tps=sum(map(len, prompts)) / prefill_s,
                        decode_tps=sum(decoded) / decode_s if sum(decoded) else None,
                        joint_steps=joint_steps, single_steps=list(target.single_steps),
                        # Index 0/1/2: number of the two drafts consumed as inputs.
                        accepted_hist=[h[1:] for h in target.hist] if target.mtp_width else None,
                        solo_hist=[h[1:] for h in target.solo_hist] if getattr(target, 'single_mtp', False) else None,
                        eos=[chain[-1] in EOS for chain in chains], chain_sha256=list(map(digest, chains)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'work/qwen38')
    parser.add_argument('--context', type=int, choices=(*PAIR_CONTEXTS, 262144), default=36864)
    parser.add_argument('--seal4', action='store_true', help='experimental two-slot 256K Seal4 target and draft')
    parser.add_argument('--depth', type=int, nargs='+', default=[8192, 32768])
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--task', choices=('review', 'extract'), default='review')
    parser.add_argument('--serial-prefill', action='store_true', help='isolate decode vs joint prefill')
    parser.add_argument('--breakdown', action='store_true', help='synchronize components for diagnostics only')
    parser.add_argument('--ablate', action='store_true', help='alternate native MTP and two-row no-draft runs')
    parser.add_argument('--include-single', action='store_true',
                        help='also measure native MTP=2 with just the first slot active')
    args = parser.parse_args()
    if args.seal4 != (args.context == 262144) or (args.seal4 and args.ablate):
        parser.error('256K requires --seal4; Seal4 does not support ablation here')
    if args.include_single and (os.environ.get('Q38_MTP_SINGLE') != '1' or args.ablate or args.breakdown):
        parser.error('--include-single requires Q38_MTP_SINGLE=1 without ablation or instrumentation')
    if args.ablate and args.breakdown:
        parser.error('compare normal timings only; do not combine --ablate and --breakdown')
    if not (1 <= args.steps <= 4096 and 1 <= args.rounds <= 30 and
            all(1024 <= d <= args.context - args.steps for d in args.depth)):
        parser.error('Invalid depth, steps or rounds')
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() != 2 or not all(
            'V100' in str(cp.cuda.runtime.getDeviceProperties(i)['name']) for i in (0, 1)):
        parser.error('Requires two dedicated V100s')
    tok, tensors, reader = inputs(args.model, with_reader=True)
    if args.seal4:
        from q38_seal_pair import PairedSealTP
        target = PairedSealTP(tensors, reader, context=args.context)
    else:
        target = PairedTP(tensors, reader, context=args.context)
    del reader, tensors
    target.warmup()
    engines = [target]
    if args.ablate:
        control = DirectPair(target)
        # Capture and exercise B2 before timing; both drafts are already reset.
        control.decode_pair([1, 2], [1, 1], ())
        for i in control.slots:
            control.reset(i)
        engines.append(control)
    counters = instrumentation(target) if args.breakdown else {}
    emit(event='ready', context=args.context, kv='seal4' if args.seal4 else 'fp16', slots=2, tp=2, mtp=2,
         chunk=target.chunk, tile=int(os.environ.get('Q38_PAIR_ROWS', '512')),
         solo_mtp=target.single_mtp, tp_head=target.draft._tp_head,
         verify_scan=os.environ.get('Q38_VERIFY_SCAN') or 'default',
         verify_six=os.environ.get('Q38_VERIFY_SIX') == '1',
         verify_short=os.environ.get('Q38_VERIFY_SHORT') == '1',
         early_send=os.environ.get('Q38_PAIR_EARLY_SEND') == '1',
         striped=os.environ.get('Q38_PAIR_STRIPED') == '1',
         joined_ffn=os.environ.get('Q38_PAIR_JOIN_FFN') == '1',
         full_softmax=os.environ.get('Q38_FULL_SOFTMAX') == '1',
         triple=target.verifier.triple,
          nextn_repair=target.draft.repair_enabled,
          nextn_graph=target.draft._graph,
          seal_verify_batch=args.seal4 and os.environ.get('Q38_VERIFY_SEAL_BATCH') == '1',
          seal_verify_io=args.seal4 and all(os.environ.get(key) == '1' for key in
                                           ('Q38_VERIFY_SEAL_BATCH', 'Q38_VERIFY_SEAL_IO')),
          seal_verify_hot=int(os.environ.get('Q38_VERIFY_SEAL_HOT', '0'))
          if args.seal4 and os.environ.get('Q38_VERIFY_SEAL_BATCH') == '1' else 0,
          seal_shared_snapshots=target._snapshot_arena is not None,
          seal_prefill={name: os.environ.get('Q38_SEAL_' + name) == '1' for name in
                        ('BULK', 'BATCH_PREFIX', 'EARLY_CODEC', 'SUFFIX_FUSED', 'SUFFIX_REUSE')} if args.seal4 else None,
         kv_bytes=target.cache_bytes_by_gpu, task=args.task, steps=args.steps,
         rounds=args.rounds, serial_prefill=args.serial_prefill, breakdown=args.breakdown, ablate=args.ablate)
    failed = False
    for depth in args.depth:
        prompts = [code_prompt(tok, depth, args.task, variant=i) for i in target.slots]
        if prompts[0] == prompts[1]:
            raise RuntimeError('The two prompts must be different')
        emit(event='input', depth=depth, input_sha256=list(map(digest, prompts)))
        refs = independent(target, prompts, args.steps)
        if args.seal4:
            # Prime depth-dependent captures outside timing. Three steps are
            # enough to invoke the graph once even if both proposals match.
            if args.include_single:
                single(target, prompts[0], 3)
            paired(target, prompts, 3, serial_prefill=args.serial_prefill)
        results = {e.mtp_width: [] for e in engines}
        solo_results = []
        for trial in range(args.rounds):
            if args.include_single:
                chain, stat = single(target, prompts[0], args.steps)
                first = compare([chain], refs[:1])[0]
                failed |= first is not None
                emit(event='single_trial', depth=depth, mtp=target.mtp_width, trial=trial + 1,
                     first_mismatch=first, checked=len(chain), **stat)
                solo_results.append(stat)
            for engine in (engines if trial % 2 == 0 else engines[::-1]):
                counters.clear()
                chains, stat = paired(engine, prompts, args.steps, serial_prefill=args.serial_prefill)
                if args.breakdown:
                    emit(event='breakdown', depth=depth, calls_and_seconds=counters)
                first = compare(chains, refs)
                failed |= first != [None, None]
                emit(event='trial', depth=depth, mtp=engine.mtp_width, trial=trial + 1,
                     first_mismatch=first, checked=list(map(len, chains)), **stat)
                results[engine.mtp_width].append(stat)
                for slot in engine.slots:
                    engine.reset(slot)
        if solo_results:
            emit(event='single_median', depth=depth, mtp=target.mtp_width,
                 prefill_tps=median(r['prefill_tps'] for r in solo_results),
                 decode_tps=median(r['decode_tps'] for r in solo_results)
                 if all(r['decode_tps'] for r in solo_results) else None)
        for width, samples in results.items():
            emit(event='median', depth=depth, mtp=width,
                 prefill_tps=median(s['prefill_tps'] for s in samples),
                 decode_tps=(median(s['decode_tps'] for s in samples)
                             if all(s['decode_tps'] for s in samples) else None))
    if failed:
        raise RuntimeError('Paired output diverged from independent greedy reference')


if __name__ == '__main__':
    main()
