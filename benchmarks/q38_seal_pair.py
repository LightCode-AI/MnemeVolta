# SPDX-License-Identifier: Apache-2.0
"""Two 256K-capacity MnemeVolta Qwen3.8 slots; TP2 + Seal4, no MTP.

Run from the benchmark root containing work/qwen38. The input file is two
nonempty lines of whitespace-separated decimal token IDs, slot 0 then slot 1.
Single mode runs slot 0. Both caches stay resident in either mode. Dual mode
alternates eager calls at each step by default. --pipelined enables joint
prefill for aligned chunks. --decode-graph enables singleton graph replay;
--joint-graph additionally batches the two decode rows without speculation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter


CONTEXT = 262144
CHUNKS = (128, 256, 512, 1024, 2048)
MODEL_DIR = Path('work/qwen38')
SLOTS = (0, 1)


def backend_path():
    scripts = Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'
    sys.path.insert(0, str(scripts))


def load_ids(path, steps):
    lines = path.read_text(encoding='ascii').splitlines()
    if len(lines) != 2:
        raise ValueError('expected exactly two prompt lines, one per slot')
    prompts = []
    for i, line in enumerate(lines):
        words = line.split()
        if not words or any(re.fullmatch(r'[0-9]+', word) is None for word in words):
            raise ValueError(f'slot {i}: expected nonempty whitespace-separated decimal token IDs')
        if len(words) + steps > CONTEXT:
            raise ValueError(f'slot {i}: prompt length plus decode steps exceeds {CONTEXT}')
        prompts.append(list(map(int, words)))
    return prompts


def digest(ids):
    return hashlib.sha256((' '.join(map(str, ids)) + '\n').encode('ascii')).hexdigest()


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def check_allocations(targets):
    """Verify actual device array sizes and that no mutable storage overlaps."""
    from q38_attn import GDN
    from q38_seal import SealGQA

    per_layer_kv = 2 * (CONTEXT // 16) * 2 * (2048 + 2 * 32 + 2 * 66) + 2 * 512 * 2 * 256 * 2
    per_layer_gdn = (24 * 128 * 128 + 3 * 5120) * 4
    expected_kv = 16 * per_layer_kv
    expected_gdn = 48 * per_layer_gdn
    seen = [[], []]
    kv_rows, gdn_rows = [], []

    def storage(array, rank):
        addr = array.data.ptr
        if not addr or array.device.id != rank or not array.flags.c_contiguous:
            raise RuntimeError('invalid mutable buffer allocation')
        seen[rank].append((addr, addr + array.nbytes))
        return array.nbytes

    first = targets[0]
    for target in targets:
        kv_row, gdn_row = [], []
        if (target.context != CONTEXT or target.embedding is not first.embedding
                or len(target.devices) != 2 or len(target.groups) != 2 or len(target.links) != 2):
            raise RuntimeError('invalid eager TP2 slot layout or embedding')
        for rank, group in enumerate(target.groups):
            if (len(group) != 64 or target.heads[rank] is not first.heads[rank]
                    or target.norms[rank] is not first.norms[rank]):
                raise RuntimeError('invalid eager TP2 layer count or output weights')
            link = target.links[rank]
            if target.tile:
                for a in (link._tx, link._rx, target.buffers[rank].tx, target.buffers[rank].rx):
                    storage(a, rank)
            else:
                storage(link.rx, rank)
            kv = gdn = 0
            for layer, source in zip(group, first.groups[rank], strict=True):
                if (layer.params.keys() != source.params.keys()
                        or any(weight is not source.params[k] for k, weight in layer.params.items())):
                    raise RuntimeError('slot does not share the original layer weights')
                attn = layer.attention
                if layer.full:
                    if not isinstance(attn, SealGQA) or attn.context != CONTEXT or attn.shards != 2:
                        raise RuntimeError('invalid Seal4 configuration')
                    size = sum(storage(a, rank) for a in (attn._codes, attn._scales, attn._means, attn._raw))
                    if size != per_layer_kv or size != attn.cache_bytes:
                        raise RuntimeError('invalid physical Seal4 layer cache size')
                    kv += size
                else:
                    if not isinstance(attn, GDN) or attn.shards != 2:
                        raise RuntimeError('invalid GDN configuration')
                    size = sum(storage(a, rank) for a in (attn.state, attn.history))
                    if size != per_layer_gdn or size != attn.cache_bytes:
                        raise RuntimeError('invalid physical recurrent layer state size')
                    gdn += size
            kv_row.append(kv)
            gdn_row.append(gdn)
        if (kv_row != [expected_kv] * 2 or target.cache_bytes_by_gpu != kv_row
                or gdn_row != [expected_gdn] * 2):
            raise RuntimeError('incorrect per-slot allocation totals')
        kv_rows.append(kv_row)
        gdn_rows.append(gdn_row)
    for ranges in seen:
        ranges.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:])):
            raise RuntimeError('mutable device allocations overlap')
    return kv_rows, gdn_rows


def sync(targets):
    for device in targets[0].devices:
        with device:
            device.synchronize()


def check_positions(targets, expected):
    for slot, (target, length) in enumerate(zip(targets, expected, strict=True)):
        if (target.position != length or any(layer.attention.pos != length
                for group in target.groups for layer in group)):
            raise RuntimeError(f'slot {slot}: target and layer cursors must all be {length}')


def reset(targets):
    for target in targets:
        target.reset(0)
    sync(targets)
    check_positions(targets, [0, 0])


def warmup(targets, prompts):
    # Include a short sequence with sealed history, without timing this work.
    lengths = [0, 0]
    chunk = targets[0].chunk
    n = max(chunk, 400)
    for slot, target in enumerate(targets):
        sample = (prompts[slot] * ((n + len(prompts[slot]) - 1) // len(prompts[slot])))[:n]
        for offset in range(0, n, chunk):
            anchor = target.greedy(0, sample[offset:offset + chunk], 'prefill')
        target.greedy(0, [anchor], 'decode')
        lengths[slot] = n + 1
        check_positions(targets, lengths)
    reset(targets)
    return n


def trial(targets, prompts, steps, mode, *, pair=None, eager_decode=False, joint_graph=None):
    active = {'single': (0,), 'slot1': (1,), 'dual': SLOTS}[mode]
    chunk = targets[0].chunk
    pp_counts = [len(prompts[i]) if i in active else 0 for i in SLOTS]
    tg_counts = [steps if i in active else 0 for i in SLOTS]
    pp_calls = [0, 0]
    anchors = [None, None]
    reset(targets)

    start = perf_counter()
    for offset in range(0, max(pp_counts), chunk):
        if pair is not None and mode == 'dual':
            chunks = [ids[offset:offset + chunk] for ids in prompts]
            if len(chunks[0]) == len(chunks[1]) and len(chunks[0]) % targets[0].tile == 0:
                anchors[:] = pair(*targets, *chunks)
                for i, target in enumerate(targets):
                    target.last_hidden = None
                    pp_calls[i] += 1
                continue
        for i in active:
            ids = prompts[i][offset:offset + chunk]
            if ids:
                anchors[i] = targets[i].greedy(0, ids, 'prefill')
                pp_calls[i] += 1
    sync(targets)
    prefill_s = perf_counter() - start
    check_positions(targets, pp_counts)

    chains = [[anchors[i]] if i in active else [] for i in SLOTS]
    decode_s = 0.0
    if steps:
        graphs = [targets[i].use_graph for i in active]
        if eager_decode:
            for i in active:
                targets[i].use_graph = False
        try:
            start = perf_counter()
            for _ in range(steps):
                if joint_graph is not None and mode == 'dual':
                    with targets[0].devices[0]:
                        x, _ = targets[0]._embed([c[-1] for c in chains])
                    tokens = joint_graph.step(x, tuple(t.position for t in targets))
                    joint_graph.commit((1, 1))
                    for i, target in enumerate(targets):
                        target.position += 1
                        chains[i].append(tokens[i])
                else:
                    for i in active:
                        chains[i].append(targets[i].greedy(0, [chains[i][-1]], 'decode'))
            sync(targets)
            decode_s = perf_counter() - start
        finally:
            if eager_decode:
                for i, enabled in zip(active, graphs, strict=True):
                    targets[i].use_graph = enabled
    positions = [p + d for p, d in zip(pp_counts, tg_counts, strict=True)]
    check_positions(targets, positions)
    for i in active:
        if len(chains[i]) != steps + 1 or any(type(t) is not int or not 0 <= t < targets[i].active_vocab
                                               for t in chains[i]):
            raise RuntimeError(f'slot {i}: invalid greedy chain')
    pp_total, tg_total = sum(pp_counts), sum(tg_counts)
    return dict(mode=mode, active_slots=active, prefill_tokens=pp_counts, decode_tokens=tg_counts,
                prefill_calls=pp_calls, prefill_tokens_total=pp_total, decode_tokens_total=tg_total,
                prefill_s=prefill_s, decode_s=decode_s, prefill_tps=pp_total / prefill_s,
                decode_tps=tg_total / decode_s if steps else None, positions=positions,
                chain_lengths=list(map(len, chains)), chain_sha256=[digest(c) if c else None for c in chains])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', type=Path)
    parser.add_argument('steps', type=int, help='number of decode forward passes per active slot')
    parser.add_argument('repeats', type=int)
    parser.add_argument('mode', choices=('single', 'dual', 'both'))
    parser.add_argument('chunk', type=int, choices=CHUNKS)
    parser.add_argument('--pipelined', action='store_true')
    parser.add_argument('--decode-graph', action='store_true')
    parser.add_argument('--joint-graph', action='store_true',
                        help='use a two-row graph for dual decode without speculative candidates')
    args = parser.parse_args()
    if args.steps < 0 or args.repeats < 1:
        parser.error('steps must be nonnegative and repeats must be positive')
    if args.pipelined and args.chunk < 512:
        parser.error('--pipelined requires a chunk of at least 512')
    if args.decode_graph and not args.pipelined:
        parser.error('--decode-graph requires --pipelined')
    if args.joint_graph and not args.decode_graph:
        parser.error('--joint-graph requires --decode-graph')
    try:
        prompts = load_ids(args.ids, args.steps)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    backend_path()
    from q38_model import ACTIVE_VOCAB, MODEL, inputs
    from q38_seal_pair import clone_seal_slot, seal_pair
    from q38_tp import TPTarget

    for i, ids in enumerate(prompts):
        if max(ids) >= ACTIVE_VOCAB:
            parser.error(f'slot {i}: token IDs must be in [0, {ACTIVE_VOCAB})')
    emit('input', path=str(args.ids), prompt_lengths=list(map(len, prompts)), input_sha256=list(map(digest, prompts)))
    _, tensors = inputs(MODEL_DIR)
    pair = None
    if args.pipelined:
        from q38_pair_pp import prefill_pair as pair
        targets = seal_pair(tensors, context=CONTEXT, chunk=args.chunk, decode_graph=args.decode_graph)
    else:
        first = TPTarget(tensors, context=CONTEXT, kv='seal4', chunk=args.chunk)
        targets = (first, clone_seal_slot(first))
    del tensors
    kv, gdn = check_allocations(targets)
    warmup_rows = warmup(targets, prompts)
    joint_graph = None
    if args.joint_graph:
        from q38_verify_graph import VerifyGraph
        joint_graph = VerifyGraph(*targets, rows=1)
    if pair is not None:
        # Prime the replay bucket at the actual timed decode depth, not just the
        # short prefill warmup cursor. Graph construction is not engine throughput.
        prime = prompts if args.decode_graph else [p[:512] for p in prompts]
        trial(targets, prime, 1, 'dual', pair=pair)
        if joint_graph is not None:
            trial(targets, prime, 1, 'dual', pair=pair, joint_graph=joint_graph)
    emit('config', model=MODEL, model_dir=str(MODEL_DIR), mode=args.mode, repeats=args.repeats,
         context_per_slot=CONTEXT, resident_slots=2, tp=2, kv='seal4', mtp=0, graph=args.decode_graph,
         schedule=('paired_prefill_joint_graph_decode' if args.joint_graph else
                   'paired_prefill_graph_decode' if args.decode_graph else 'paired_prefill_eager_decode')
         if pair else 'eager_round_robin',
         suffix_reuse=os.environ.get('Q38_SEAL_SUFFIX_REUSE') == '1',
         tensor_core_prefix=os.environ.get('Q38_SEAL_BULK') == '1',
         eos_stopping=False, chunk=args.chunk, steps=args.steps,
         prefill_warmup_tokens_per_slot=warmup_rows, decode_warmup_tokens_per_slot=1,
         kv_bytes_by_slot_gpu=kv, kv_bytes_by_gpu=[sum(row) for row in zip(*kv, strict=True)],
         gdn_bytes_by_slot_gpu=gdn, chain_digest_format='sha256(ascii(decimal IDs joined by spaces + LF))',
         chain_includes_prefill_anchor=True)

    modes = ('single', 'dual') if args.mode == 'both' else (args.mode,)
    samples = {mode: [] for mode in modes}
    refs = {}
    if pair is not None:
        for i, mode in enumerate(('single', 'slot1')):
            result = trial(targets, prompts, args.steps, mode, eager_decode=args.decode_graph)
            refs[i] = result['chain_sha256'][i]
            emit('reference', **result)
    for repeat in range(1, args.repeats + 1):
        for mode in (modes if repeat % 2 else modes[::-1]):
            result = trial(targets, prompts, args.steps, mode, pair=pair, joint_graph=joint_graph)
            mismatches = []
            for i in result['active_slots']:
                actual = result['chain_sha256'][i]
                if actual != refs.setdefault(i, actual):
                    mismatches.append(i)
            emit('trial', repeat=repeat, digest_mismatch_slots=mismatches, **result)
            if mismatches:
                raise RuntimeError(f'greedy chain changed across modes/repeats on slots {mismatches}')
            samples[mode].append(result)
    for mode, runs in samples.items():
        emit('summary', mode=mode, repeats=len(runs), **{
            f'median_{key}': median(r[key] for r in runs) if runs[0][key] is not None else None
            for key in ('prefill_s', 'decode_s', 'prefill_tps', 'decode_tps')})


if __name__ == '__main__':
    main()
