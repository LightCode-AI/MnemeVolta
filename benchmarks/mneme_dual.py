"""MnemeVolta arm of the 2 x 256K Qwen4 comparison. Run under the normal TP2 profile."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from v100_qwen4_long import LongTarget, RawProcessSession

CAPACITY = 262144
SLOT_BYTES = 10 * (CAPACITY // 16 * 2 * 2244 + CAPACITY // 4 * 128 * 2 +
                   (224 + 16) * 128 * 2 + (128 + 496) * 2 * 256 * 2)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sync(session):
    for rank in (0, 1):
        session._sync_worker(rank)


def both(target, name, slot):
    result = target.call('mlc.qwen4_long_cache.' + name)(target.cache, slot.index)
    return [int(result.debug_get_from_remote(rank)) for rank in (0, 1)]


def measure(target, inputs, trial):
    depth, steps = (8192, 128) if trial else (512, 8)
    for s in target.slots:
        target.reset(s)
    sync(target.session)
    t0 = perf_counter()
    for pos in range(0, depth, 512):
        for s in target.slots:
            s.last = target.greedy(s, inputs[s.index][pos:pos+512], 'prefill')
    sync(target.session)
    pp = perf_counter() - t0
    for s in target.slots:
        require(both(target, 'length', s) == [depth]*2, 'wrong prefill length')
    chains = [[s.last] for s in target.slots]
    t0 = perf_counter()
    for _ in range(steps):
        for s in target.slots:
            s.last = target.greedy(s, [s.last], 'decode')
            chains[s.index].append(s.last)
    sync(target.session)
    tg = perf_counter() - t0
    for s in target.slots:
        require(both(target, 'length', s) == [depth+steps]*2, 'wrong decode length')
        require(both(target, 'resident_bytes', s) == [SLOT_BYTES]*2, 'cache size changed')
    print(json.dumps(dict(event='result', trial=trial, depth=depth, steps=steps, slots=2,
                          end_per_slot=depth+steps, prefill_s=pp, decode_s=tg,
                          prefill_tps=2*depth/pp, decode_tps=2*steps/tg)), flush=True)
    return chains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('graph', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('--reference', type=Path, help='optional private 8K dual-decode benchmark JSON')
    a = p.parse_args()
    require(os.environ.get('MLC_TP2_EXCHANGE') == '1', 'source deploy/profile.sh first')
    inputs = [[int(t) for t in (a.inputs / f'8192-{i}.ids').read_text().split()] for i in range(2)]
    require(inputs[0] != inputs[1] and all(len(x) == 8192 and min(x) >= 0 and max(x) < 248077
                                          for x in inputs), 'need distinct valid 8K inputs')
    reference = None
    if a.reference:
        reference = next(t['greedy_chains'] for t in json.loads(a.reference.read_text())['trials']
                         if t['case'] == 'dual_decode')
    session = RawProcessSession(2, entrypoint='mlc_llm.cli.worker')
    try:
        session.init_ccl('nccl', 0, 1)
        target = LongTarget(session, a.model.resolve(), a.graph.resolve(), CAPACITY,
                            2, 512, 'seal4', max_history=1)
        require(target.config['quantization'] == 'gguf_q4_k_m' and target.active_vocab == 248077,
                'wrong target model')
        # ExchangeOpen validates this ABI prefix as well as mode, owner and size.
        with tempfile.NamedTemporaryFile(dir='/dev/shm', prefix='mlc-qwen4-') as box:
            os.fchmod(box.fileno(), 0o600)
            os.ftruncate(box.fileno(), target.exchange_bytes)
            opened = target.call('mlc.qwen4.tp2_exchange.open')(box.name)
            require([opened.debug_get_from_remote(i) for i in range(2)] == [0, 1], 'bad mailbox')
            del opened
        for slot in target.slots:
            target.call('mlc.qwen4_long_cache.begin')(target.cache, slot.index, 1, False)
            target.call('mlc.qwen4_long_cache.abort')(target.cache)
            require(both(target, 'resident_bytes', slot) == [SLOT_BYTES]*2, 'wrong slot size')
        target.prepare_decode()
        require(not target.optimized or target.plane_bytes == 581427200, 'Q8 fast path unavailable')
        print(json.dumps(dict(event='ready', slots=2, per_slot=CAPACITY, kv='seal4',
                              bytes_per_rank_per_slot=SLOT_BYTES)), flush=True)
        stable = True
        for i in range(4):
            chains = measure(target, inputs, i)
            if i:
                if reference is None:
                    reference = chains
                stable &= chains == reference
        target.release()
        closed = session.get_global_func('mlc.qwen4.tp2_exchange.close')()
        epochs = [int(closed.debug_get_from_remote(i)) for i in range(2)]
        del closed
        require(epochs == [80*2*(8+3*128)]*2, 'unexpected TP2 exchange count')
        require(stable, 'greedy chains differ across trials or from supplied reference')
        print(json.dumps(dict(event='done', stable=stable, reference_checked=bool(a.reference),
                              exchange_calls=epochs)), flush=True)
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
