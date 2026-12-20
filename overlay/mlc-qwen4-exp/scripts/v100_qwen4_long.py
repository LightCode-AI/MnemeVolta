#!/usr/bin/env python3
"""Exercise the experimental Qwen4 TP2 long cache on Linux/V100.

Each slot owns its KV and RNN state. Calls interleave slots at chunk boundaries;
this is not a continuous-batching or HTTP endpoint. Prefix reuse is disabled.
"""

import argparse
import gc
import hashlib
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import time

import numpy as np
import tvm
from tvm.runtime import ShapeTuple
from v100_distributed_ple_runtime import RawProcessSession
from mneme_kernels import close_planes, prepare_planes

import mlc_llm  # noqa: F401
from mlc_llm.model.dflash2.verify import VerificationRows
from mlc_llm.model.dflash2.checkpoint import DFlash2Checkpoint
from mlc_llm.model.dflash2.reference import DFlash2Reference


TAPS = (20, 24, 28, 32, 36)


def trace(stage, **values):
    if os.environ.get("MLC_LONG_TRACE") == "1":
        print(json.dumps({"trace": stage, **values}), flush=True)


def ple_rows_for_decode(history, current, layout):
    old, new = history
    eos = layout["eos"]
    mask = (1 << 64) - 1
    m = layout["multipliers"]
    pair = ((current * m[0]) ^ (new * m[1])) & mask
    triple = (pair ^ ((eos if new == eos else old) * m[2])) & mask
    signed = lambda v: v if v < 1 << 63 else v - (1 << 64)
    values = (signed(pair), signed(triple))
    return [values[i // 8] % size + offset
            for i, (size, offset) in enumerate(zip(layout["sizes"], layout["offsets"], strict=True))]


@dataclass
class Slot:
    index: int
    length: int = 0
    last: int = 0
    tokens: list = field(default_factory=list)
    verify_rows: int = 0
    draft_prefix: object = None
    rounds: list = field(default_factory=list)
    ple_history: tuple = ()


class LongTarget:
    def __init__(self, session, model, lib, context, slots, chunk, kv_format, max_history=10):
        self.session = session
        self.context, self.chunk = context, chunk
        self.slots = [Slot(i) for i in range(slots)]
        self.config = json.loads((model / "mlc-chat-config.json").read_text(encoding="utf-8"))
        cfg = self.config["model_config"]
        self.vocab = cfg["vocab_size"]
        self.active_vocab = self.config.get("active_vocab_size", self.vocab)
        self.h = cfg["hidden_size"]
        self.mlc = session.load_vm_module(str(lib))
        self.functions = {}
        self.globals = {}
        self.plane_bytes = 0
        self._prepared = False
        # batch_decode_pair belongs to the compiled graph, not the optional slab.
        marker = Path(lib).with_name('kernels')
        profile = marker.read_text().strip() if marker.is_file() else os.getenv('QV_COMPILED_KERNELS')
        if profile not in (None, 'optimized', 'baseline'):
            raise ValueError('unknown compiled kernel profile')
        self.optimized = profile == 'optimized' if profile else os.getenv('MLC_NATIVE_Q8_PLANES') == '1'
        bulk = os.environ.get('MLC_TP2_BULK') == '3'
        self.exchange_bytes = 65536 + (8 * 1024**2 + 4096 if bulk else 0)
        self.direct_embed = os.environ.get('MV_DIRECT_EMBED') == '1'
        if self.direct_embed:
            self.exchange_bytes += 65536
        self.exchange_bytes += 128 * 32768
        if os.getenv("MLC_QSA_PREFILL_TP2") in ("mapped", "mapped-witness"):
            if slots != 2:
                raise ValueError("mapped QSA requires exactly two reserved slots")
            self.exchange_bytes += 512 * 1024
        self.bulk_exchange = bulk
        self.host_ple = os.environ.get("MLC_HOST_PLE_DECODE") == "1"
        self.rank_top1 = os.environ.get("MLC_NATIVE_LOCAL_TOP1") == "1"
        if self.host_ple and self.rank_top1:
            raise ValueError("test host PLE and rank-local top-1 separately")
        self.native_layout = {}
        if self.config['quantization'] == 'gguf_q4_k_m':
            layout = (model/'gguf-native-layout.json').read_bytes()
            self.native_layout = json.loads(layout)
            if self.native_layout['schema_version'] == 2:
                if not self.optimized or not profile:
                    raise RuntimeError('v2 requires an explicitly identified optimized graph')
                if any(os.getenv(k)!='1' for k in ('MLC_NATIVE_MAP_EMBED','MLC_NATIVE_PARAM_ARENA',
                                                  'MLC_NATIVE_IDENTITY_COLUMNS','MLC_NATIVE_SHARE_MAPS')):
                    raise RuntimeError('v2 requires mapped embeddings, native arena and identity/shared maps')
                for rank in range(2):
                    index = (model/f'shard-{rank}/tensor-cache.json').read_bytes()
                    if hashlib.sha256(index).hexdigest() != self.native_layout['rank_index_sha256'][rank]:
                        raise ValueError(f'cache index does not match rank {rank} of the compiled layout')
        opened = self.call("mlc.disk_table.open_for_model")(str(model))
        for rank in range(2):
            if opened.debug_get_from_remote(rank) != 1:
                raise RuntimeError("Each rank must open the original PLE table")
        cfg_layers = cfg["num_hidden_layers"] // cfg["full_attention_interval"]
        self.cache_args = (
            cfg_layers, slots, context, chunk, float(cfg["rope_theta"]),
            int(cfg["head_dim"] * cfg["partial_rotary_factor"]),
            cfg["indexer_budget"], float(cfg["rms_norm_eps"]),
        )
        self.cache = self.create_cache(kv_format)
        self.rnn = self.vm("create_rnn_state")(ShapeTuple([slots]), ShapeTuple([max_history]))
        for i in range(slots):
            self.call("vm.builtin.kv_state_add_sequence")(self.rnn, i)
        if self.config["quantization"] == "gguf_q4_k_m":
            if self.native_layout['schema_version'] == 2:
                info = self.native_layout['compatibility']
                stats = self.call('mlc.disk_table.stats')('qwen4_ngram_table_0')
                for rank in (0,1):
                    table = json.loads(str(stats.debug_get_from_remote(rank)))
                    if (table.get('ggml_type'),table.get('row_bytes'),table.get('file_bytes')) != (
                            info['ple_type_id'],info['ple_row_bytes'],info['ple_file_bytes']):
                        raise ValueError('wrong PLE sidecar or incompatible runtime; rebuild the candidate')
            self.params = self.call("mlc.multi_gpu.LoadNativeGGUFRank")(
                str(model), self.mlc, json.dumps(self.config), hashlib.sha256(layout).hexdigest()
            )
        else:
            self.params = self.call("mlc.multi_gpu.LoadMultiGPU")(
                str(model), self.mlc, json.dumps(self.config)
            )
        for rank in range(2):
            session._sync_worker(rank)
        if self.rank_top1:
            if max_history != 1 or self.config["quantization"] != "gguf_q4_k_m":
                raise ValueError("rank-local top-1 requires native TP2 and no rollback history")
            self._rank_greedy_fn = self.call("ffi.ModuleGetFunction")(
                self.mlc, "batch_decode_rank_greedy", False,
            )
        if self.host_ple:
            meta = self.vm("_metadata")().debug_get_from_remote(0)
            self.ple_layout = json.loads(str(meta)).get("decode_ple_layout")
            l = self.ple_layout or {}
            if (max_history != 1 or l.get("vocab_size") != self.vocab or
                    l.get("eos") != cfg.get("ngram_eos_token_id") or l.get("ngram_size") != 3 or
                    l.get("heads_per_ngram") != 8 or len(l.get("multipliers", [])) != 3 or
                    len(l.get("sizes", [])) != 16 or len(l.get("offsets", [])) != 16 or
                    cfg.get("ple_embed_dim") != 2048 or not cfg.get("ngram_table_on_disk")):
                raise ValueError("host PLE decode requires the matched compiled TP2 PLE layout and no history")
            manifest = json.loads((model / "mlc-disk-tables.json").read_text(encoding="utf-8"))
            self.ple_key = "qwen4_ngram_table_0"
            if not any(t.get("key") == self.ple_key and t.get("source_format") == "gguf" and
                       t.get("rows") == l.get("rows") and t.get("dim") == 128 for t in manifest["tables"]):
                raise ValueError("host PLE layout does not match the GGUF manifest")
            if tvm.get_global_func("mlc.disk_table.open_for_model")(str(model)) != 1:
                raise RuntimeError("could not open the PLE GGUF on the controller")
            self._ple_host_out = tvm.runtime.empty((16, 128), "float16", tvm.cpu())
            self._ple_gather = tvm.get_global_func("vm.builtin.mlc_disk_table_gather")
            self._ple_device_out = self.session.empty((1, 1, 2048), "float16")
            self._ple_fn = self.call("ffi.ModuleGetFunction")(self.mlc, "batch_decode_with_ple", False)
            for slot in self.slots:
                slot.ple_history = (l["eos"], l["eos"])

    def _commit_ple_ids(self, slot, ids):
        if self.host_ple:
            tail = tuple(map(int, ids[-2:]))
            slot.ple_history = (slot.ple_history + tail)[-2:]

    def call(self, name):
        if name not in self.globals:
            self.globals[name] = self.session.get_global_func(name)
        return self.globals[name]

    def vm(self, name):
        if name not in self.functions:
            self.functions[name] = self.session.vm_function(self.mlc, name)
        return self.functions[name]

    def create_cache(self, kv_format):
        return self.call("vm.builtin.mlc_qwen4_long_cache_create")(*self.cache_args, kv_format)

    def prepare_decode(self):
        """Prepare optional immutable weight layouts before any warmup or capture."""
        if not self._prepared:
            self.plane_bytes = prepare_planes(self)
            if self.direct_embed:
                metadata = json.loads(str(self.vm('_metadata')().debug_get_from_remote(0)))
                names = {p['name']: i for i, p in enumerate(metadata['params'])}
                parts = [names['model.embed_tokens.' + p] for p in ('packed', 'rows', 'columns', 'vocab_start')]
                get = self.call('vm.builtin.tuple_getitem')
                tensors = [get(self.params, i) for i in parts]
                offsets = self.call('mlc.qwen4.tp2_exchange.prepare_embed')(*tensors, parts[0])
                if [int(offsets.debug_get_from_remote(r)) for r in (0, 1)] != [0, 124160]:
                    raise RuntimeError('wrong scalar embedding shards')
            self._prepared = True
        return self.plane_bytes

    def change_format(self, kv_format):
        for slot in self.slots:
            self.reset(slot)
        self.call("mlc.qwen4_long_cache.release")(self.cache)
        self.cache = None
        gc.collect()
        for rank in range(2):
            self.session._sync_worker(rank)
        self.cache = self.create_cache(kv_format)

    def put(self, values):
        values = np.ascontiguousarray(values)
        ref = self.session.empty(values.shape, str(values.dtype))
        self.session.copy_to_worker_0(tvm.runtime.tensor(values, device=tvm.cpu()), ref)
        return ref

    def bind_image(self, slot, first_patch, image):
        """Bind one 16x16 grid to an empty slot. The worker broadcasts it to both ranks."""
        if (slot.length or slot.verify_rows or not 0 < first_patch < self.context - 256
                or image.shape != (256, self.h) or image.dtype != np.float16):
            raise ValueError('invalid image binding')
        self.call('mlc.qwen4_long_cache.image')(self.cache, slot.index, first_patch, self.put(image))

    def mask(self, logit):
        if self.active_vocab != self.vocab:
            logit[..., self.active_vocab:] = -np.inf
        return logit

    def embed_remote(self, ids):
        return self.vm("embed")(self.put(np.asarray(ids, dtype=np.int32)), self.params)

    def embed(self, ids):
        trace("draft_embed", rows=len(ids))
        return self.embed_remote(ids).debug_get_from_remote(0).numpy()

    def logits(self, hidden):
        trace("draft_unembed", rows=len(hidden))
        values = []
        for row in hidden:
            x = self.put(np.asarray(row, dtype=np.float16).reshape(1, 1, -1))
            values.append(self.vm("dflash2_target_unembed")(x, self.params)
                          .debug_get_from_remote(0).numpy().reshape(-1))
        return self.mask(np.stack(values))

    def _greedy_buffers(self, count):
        # Scalar and tensor entry points must reuse the same graph input addresses.
        if not hasattr(self, "_greedy_staging"):
            self._greedy_staging = {}
            self._greedy_trajectory = {}
            self._greedy_work = self.session.empty((256,), "int32")
            self._greedy_answer = self.session.empty((1,), "int32")
            self._greedy_embed = self.call("ffi.ModuleGetFunction")(self.mlc, "embed", False)
            self._greedy_fns = {
                kind: self.call("ffi.ModuleGetFunction")(self.mlc, "batch_" + kind, False)
                for kind in ("prefill", "decode")
            }
        if count not in self._greedy_staging:
            self._greedy_staging[count] = (self.session.empty((count,), "int32"),
                                           self.put(np.asarray([count - 1], dtype=np.int32)))
        return self._greedy_staging[count]

    def _greedy_input(self, ids):
        staging, pos = self._greedy_buffers(len(ids))
        host = tvm.runtime.tensor(np.ascontiguousarray(ids, dtype=np.int32), device=tvm.cpu())
        self.session.copy_to_worker_0(host, staging)
        return staging, pos

    def _check_bulk(self, count):
        # A missing stripe in a non-final row need not affect the last
        # prediction. Reject the entire request before it can seed a prefix.
        if self.bulk_exchange and count == 512:
            status = self.call('mlc.qwen4.tp2_exchange.status')()
            epochs = [int(status.debug_get_from_remote(r)) for r in (0, 1)]
            if epochs[0] <= 0 or epochs[0] != epochs[1]:
                raise RuntimeError(f'failed TP2 prefill exchange: {epochs}')

    def greedy(self, slot, ids, mode):
        """Committed no-draft step with a device-side greedy reduction."""
        count = len(ids)
        prefill = mode == "prefill"
        if (mode not in ("prefill", "decode") or not 0 < count <= self.chunk
                or (not prefill and count != 1) or slot.length + count > self.context
                or slot.verify_rows):
            raise ValueError("invalid committed greedy step")
        # Pass a single token directly through Disco. Keep the tensor path for
        # prefill and experimental PLE/top-1 modes.
        if (not prefill and not self.host_ple and not self.rank_top1 and
                os.environ.get('MV_BOOST_IO') == '1' and 0 <= ids[0] < self.active_vocab):
            staging, pos = self._greedy_buffers(1)
            answer = self.call('mlc.qwen4_long_cache.decode_token')(
                self.cache, self.rnn, self._greedy_embed, self._greedy_fns['decode'], self.params,
                staging, pos, self._greedy_work, self._greedy_answer, slot.index, self.h,
                self.active_vocab, int(ids[0]),
            )
            token = int(answer.debug_get_from_remote(0))
            if not 0 <= token < self.active_vocab:
                raise ValueError(f'nonfinite decode logits in slot {slot.index}')
            slot.length += 1
            return token
        staging, pos = self._greedy_input(ids)
        if self.host_ple and not prefill:
            rows = np.asarray(ple_rows_for_decode(slot.ple_history, int(ids[0]), self.ple_layout), dtype=np.int32)
            self._ple_gather(tvm.runtime.tensor(rows, device=tvm.cpu()), self.ple_key, self._ple_host_out)
            encoded = self._ple_host_out.numpy().tobytes().hex()
            answer = self.call("mlc.qwen4_long_cache.forward_greedy_with_ple")(
                self.cache, self.rnn, self._greedy_embed, self._ple_fn, self.params,
                staging, pos, self._greedy_work, self._greedy_answer, self._ple_device_out, encoded,
                slot.index, self.h, self.active_vocab,
            )
        elif self.rank_top1 and not prefill:
            answer = self.call("mlc.qwen4_long_cache.forward_rank_greedy")(
                self.cache, self.rnn, self._greedy_embed, self._rank_greedy_fn, self.params,
                staging, pos, self._greedy_work, self._greedy_answer, slot.index, self.h, self.active_vocab,
            )
        else:
            answer = self.call("mlc.qwen4_long_cache.forward_greedy")(
                self.cache, self.rnn, self._greedy_embed, self._greedy_fns[mode], self.params,
                staging, pos, self._greedy_work, self._greedy_answer, slot.index, self.h,
                self.active_vocab, prefill,
            )
        token = int(answer.debug_get_from_remote(0).numpy()[0])
        if prefill:
            self._check_bulk(count)
        if not 0 <= token < self.active_vocab:
            raise ValueError(f"nonfinite {mode} logits in slot {slot.index}")
        slot.length += count
        self._commit_ple_ids(slot, ids)
        return token

    def greedy_pair(self, ids):
        if (not self.optimized or self.host_ple or self.rank_top1 or len(self.slots)!=2 or len(ids)!=2 or
                any(not 0<=v<self.active_vocab for v in ids) or
                any(slot.verify_rows or not 0<slot.length<self.context for slot in self.slots)):
            raise ValueError('invalid decode pair')
        scalar = os.environ.get('MV_BOOST_IO') == '1'
        staging, _ = self._greedy_buffers(2) if scalar else self._greedy_input(ids)
        if not hasattr(self, '_pair_vm'):
            self._pair_vm = self.call('ffi.ModuleGetFunction')(self.mlc, 'batch_decode_pair', False)
            self._pair_work = self.session.empty((2,256),'int32')
            self._pair_out = self.session.empty((2,),'int32')
            self.pair_calls = 0
        args = (self.cache, self.rnn, self._greedy_embed, self._pair_vm, self.params, staging,
                self._pair_work, self._pair_out, self.h, self.active_vocab)
        if scalar:
            reply = self.call('mlc.qwen4_long_cache.decode_pair_tokens')(*args, int(ids[0]), int(ids[1]))
            packed = int(reply.debug_get_from_remote(0))
            tokens = [packed & 0xFFFFFFFF, packed >> 32]
        else:
            reply = self.call('mlc.qwen4_long_cache.forward_pair')(*args)
            tokens = reply.debug_get_from_remote(0).numpy().tolist()
        if len(tokens)!=2 or any(not 0<=v<self.active_vocab for v in tokens):
            raise RuntimeError('invalid result from paired decode')
        self.pair_calls+=1
        for slot in self.slots: slot.length+=1
        return tokens

    def greedy_block(self, slot, anchor, steps):
        """Measure fixed-length single-stream decode without per-token controller trips."""
        if self.host_ple or self.rank_top1:
            raise ValueError("this greedy block does not support the experimental singleton ABIs")
        if not (1 <= steps <= 128 and slot.length + steps <= self.context
                and not slot.verify_rows and 0 <= anchor < self.active_vocab):
            raise ValueError("invalid committed decode block")
        staging, pos = self._greedy_input([anchor])
        if steps not in self._greedy_trajectory:
            self._greedy_trajectory[steps] = self.session.empty((steps,), "int32")
        result = self.call("mlc.qwen4_long_cache.decode_greedy_block")(
            self.cache, self.rnn, self._greedy_embed, self._greedy_fns["decode"], self.params,
            staging, pos, self._greedy_work, self._greedy_trajectory[steps], slot.index,
            self.h, self.active_vocab, steps,
        ).debug_get_from_remote(0).numpy()
        if (result < 0).any() or (result >= self.active_vocab).any():
            raise ValueError(f"invalid greedy token in slot {slot.index}")
        slot.length += steps
        return result.tolist()

    def forward(self, slot, ids, mode, want_taps=False):
        count = len(ids)
        if not 0 < count <= self.chunk or slot.length + count > self.context:
            raise ValueError("forward would exceed the provisioned context or chunk")
        provisional = mode == "verify"
        if provisional and self.host_ple:
            raise ValueError("host PLE decode cannot be mixed with speculative verification")
        if mode != "prefill":
            trace("target_forward", mode=mode, slot=slot.index, start=slot.length, rows=count)
        self.call("mlc.qwen4_long_cache.begin")(self.cache, slot.index, count, provisional)
        self.call("vm.builtin.rnn_state_set_use_history_mode")(self.rnn, provisional)
        self.call("vm.builtin.kv_state_begin_forward")(
            self.rnn, ShapeTuple([slot.index]), ShapeTuple([count])
        )
        emb = self.call("vm.builtin.reshape")(
            self.embed_remote(ids), ShapeTuple([1, count, self.h])
        )
        raw = self.put(np.asarray(ids, dtype=np.int32).reshape(1, count))
        args = [emb, raw]
        if mode == "prefill":
            args.append(self.put(np.array([count - 1], dtype=np.int32)))
        # The optimized graph intentionally has no speculative tap exports.
        # Full-logit parity still uses the same prefill/decode ABI as the worker.
        plain = self.optimized and not want_taps and not provisional
        name = f"batch_{mode}" if plain else f"dflash2_target_{mode}"
        result = self.vm(name)(*args, self.cache, self.rnn, self.params)
        self.call("vm.builtin.kv_state_end_forward")(self.rnn)
        self.call("mlc.qwen4_long_cache.end")(self.cache)
        if mode == 'prefill':
            self._check_bulk(count)
        if not provisional:
            slot.length += count
        else:
            slot.verify_rows = count
        get = self.call("vm.builtin.tuple_getitem")
        logits = self.mask(get(result, 0).debug_get_from_remote(0).numpy().reshape(-1, self.vocab))
        if not np.all(np.isfinite(logits[:, :self.active_vocab])):
            # Fail closed: the reverse path is only defined for a successfully
            # materialized verify block, not for an invalid CUDA result.
            raise ValueError(f"nonfinite {mode} logits in slot {slot.index}")
        taps = {}
        if want_taps:
            arrays = get(result, 1)
            taps = {layer: get(arrays, i).debug_get_from_remote(0).numpy().reshape(count, self.h)
                    for i, layer in enumerate(TAPS)}
        if not provisional:
            self._commit_ple_ids(slot, ids)
        return VerificationRows(logits, taps)

    def accept(self, slot, count):
        if not slot.verify_rows or not 0 <= count <= slot.verify_rows:
            raise ValueError("keep count must be within the pending verification block")
        rejected = slot.verify_rows - count
        if rejected:
            r = self.call("vm.builtin.rnn_state_get_available_history")(self.rnn, slot.index)
            for rank in range(2):
                if r.debug_get_from_remote(rank) < rejected:
                    raise RuntimeError("RNN rollback history insufficient; sequence cannot continue")
            self.call("vm.builtin.kv_state_popn")(self.rnn, slot.index, rejected)
        self.call("mlc.qwen4_long_cache.accept")(self.cache, count)
        slot.length += count
        slot.verify_rows = 0

    def reset(self, slot):
        if slot.verify_rows:
            raise RuntimeError("cannot reset an unresolved verification")
        self.call("mlc.qwen4_long_cache.reset")(self.cache, slot.index)
        self.call("vm.builtin.kv_state_remove_sequence")(self.rnn, slot.index)
        self.call("vm.builtin.kv_state_add_sequence")(self.rnn, slot.index)
        slot.length = slot.last = 0
        slot.tokens.clear()
        slot.rounds.clear()
        slot.draft_prefix = None
        if self.host_ple:
            slot.ple_history = (self.ple_layout["eos"], self.ple_layout["eos"])

    def release(self):
        """Drop VM and its graph closures while all collective ranks still exist.

        Only call after a successful, synchronized run. Failed appends are not
        recoverable by this helper and must be torn down by the supervisor.
        """
        for rank in range(2):
            self.session._sync_worker(rank)
        self.functions.clear()
        for name in ("_pair_vm", "_pair_work", "_pair_out", "_greedy_embed", "_greedy_fns", "_greedy_staging", "_greedy_trajectory",
                     "_greedy_work", "_greedy_answer", "_ple_fn", "_ple_device_out", "_rank_greedy_fn", "mlc"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        for rank in range(2):
            self.session._sync_worker(rank)
        self.call("mlc.qwen4_long_cache.release")(self.cache)
        if self.plane_bytes:
            close_planes(self)
            self.plane_bytes = 0
        self.cache = self.rnn = self.params = None
        self.globals.clear()
        gc.collect()
        for rank in range(2):
            self.session._sync_worker(rank)


def generate_step(target, slot, draft, maximum, eos, force_reject, strict=True):
    """Emit an anchor, then validate seven proposals and commit only accepted input rows."""
    remaining = maximum - len(slot.tokens)
    if remaining < 1 or (slot.tokens and slot.tokens[-1] in eos):
        return
    anchor = slot.last
    if anchor in eos or remaining == 1:
        slot.tokens.append(anchor)
        return
    if draft is None or remaining < 9:
        # Within one request remaining only decreases; no later speculative block
        # reads this slot's draft state after switching to the short tail.
        logits = target.forward(slot, [anchor], "decode").logits[-1]
        slot.last = int(logits.argmax())
        slot.tokens.append(anchor)
        return
    proposed = draft.propose(slot.draft_prefix, anchor, target.embed, target.logits)
    trace("proposed", slot=slot.index, anchor=anchor, ids=list(proposed))
    if len(proposed) != 7:
        raise RuntimeError("the compiled verify block expects seven proposals")
    injected = force_reject and not slot.rounds
    if injected:
        proposed = (0, *proposed[1:])
    result = target.forward(slot, [anchor, *proposed], "verify", want_taps=True)
    predictions = result.logits.argmax(axis=1)
    if strict:
        # An 8-wide FP16 graph can rank a near tie differently than singleton
        # decoding. Rewind that *one block*, then commit singleton results as
        # the exact reference. This never re-prefills the prompt or an older block.
        batch_predictions = predictions
        target.accept(slot, 0)
        replay_taps = {}
        accepted_ids = []
        current = anchor
        replay_disagreed = False
        for i in range(8):
            row = target.forward(slot, [current], "decode", want_taps=True)
            prediction = int(row.logits[-1].argmax())
            replay_disagreed |= prediction != int(batch_predictions[i])
            for layer, x in row.taps.items():
                replay_taps.setdefault(layer, []).append(x)
            if i == len(proposed) or int(proposed[i]) != prediction:
                break
            accepted_ids.append(prediction)
            if prediction in eos:
                break
            current = prediction
        if injected and accepted_ids:
            raise RuntimeError("test requested a fully rejected block; choose another prompt")
        slot.draft_prefix = draft.ingest(slot.draft_prefix, {i: np.concatenate(xs) for i, xs in replay_taps.items()})
        slot.tokens.extend([anchor, *accepted_ids])
        slot.last = prediction
        slot.rounds.append({"proposed": 7, "accepted": len(accepted_ids), "injected": injected,
                            "replayed_rows": i + 1,
                            "batch_prediction_delta": replay_disagreed})
        return
    accepted = 0
    for proposal, prediction in zip(proposed, predictions):
        if proposal != prediction:
            break
        accepted += 1
        if proposal in eos:
            break
    if injected and accepted != 0:
        raise RuntimeError("test requested a fully rejected block; choose another prompt")
    # For this one-shot interface, the final emitted token remains unprocessed
    # in ordinary decode. Keep that invariant when a proposal itself is EOS.
    ends_on_eos = accepted > 0 and proposed[accepted - 1] in eos
    keep = accepted if ends_on_eos else accepted + 1
    prefix = draft.ingest(slot.draft_prefix, {i: t[:keep] for i, t in result.taps.items()})
    target.accept(slot, keep)
    slot.draft_prefix = prefix
    slot.tokens.append(anchor)
    slot.tokens.extend(proposed[:accepted])
    slot.last = int(predictions[accepted])
    slot.rounds.append({"proposed": 7, "accepted": accepted, "injected": injected})


def tokens_for(tokenizer, prompt, length):
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError("empty prompt")
    if length is None:
        return np.asarray(ids, dtype=np.int32)
    return np.resize(np.asarray(ids, dtype=np.int32), length)


def compare_prefill_logits(reference, current, active_vocab):
    p, q = (np.asarray(x[:active_vocab], dtype=np.float64) for x in (reference, current))
    p = p - p.max()
    q = q - q.max()
    p -= np.log(np.exp(p).sum())
    q -= np.log(np.exp(q).sum())
    return {"kl_from_first_format": max(0.0, float(np.sum(np.exp(p) * (p - q)))),
            "top1_equal": int(p.argmax()) == int(q.argmax())}


def seed_draft_window(draft, skipped):
    """Start ingesting a suffix, preserving absolute RoPE positions.

    The skipped rows are already outside the draft's window at generation time.
    Placeholder rows here satisfy the backend's prefix shape contract; callers
    must append at least a full window before invoking the drafter.
    """
    prefix = draft.empty_prefix()
    if skipped == 0:
        return prefix
    count = min(skipped, draft.config.sliding_window)
    empty = prefix.key[0]
    shape = (count, *empty.shape[1:])
    placeholder = empty.new_zeros(shape) if hasattr(empty, "new_zeros") else np.zeros(shape, empty.dtype)
    rows = (placeholder,) * len(prefix.key)
    return replace(prefix, length=skipped, key=rows, value=rows)


def run_requests(target, draft, requests, maximum, force_reject, strict=True, show_progress=True):
    eos = target.config.get("eos_token_id", [])
    eos = {eos} if isinstance(eos, int) else set(eos)
    skips = [0] * len(requests)
    if draft:
        for slot, ids in zip(target.slots, requests):
            skip = max(0, len(ids) - draft.config.sliding_window)
            skip = skip // target.chunk * target.chunk
            skips[slot.index] = skip
            slot.draft_prefix = seed_draft_window(draft, skip)
    start = time.monotonic()
    logits = [None] * len(requests)
    for i in range(0, max(map(len, requests)), target.chunk):
        for slot, ids in zip(target.slots, requests):
            if i < len(ids):
                need_taps = draft is not None and i >= skips[slot.index]
                out = target.forward(slot, ids[i:i + target.chunk], "prefill", want_taps=need_taps)
                logits[slot.index] = out.logits[-1]
                if need_taps:
                    slot.draft_prefix = draft.ingest(slot.draft_prefix, out.taps)
        if show_progress and (i + target.chunk) // 8192 != i // 8192:
            print(json.dumps({"prefilled": [s.length for s in target.slots],
                              "seconds": time.monotonic() - start}), flush=True)
    prefill_s = time.monotonic() - start
    for slot, logit in zip(target.slots, logits):
        if not np.all(np.isfinite(logit[:target.active_vocab])):
            raise ValueError(f"nonfinite prefill logits in slot {slot.index}")
        if draft and slot.draft_prefix.length != slot.length:
            raise RuntimeError("draft suffix not committed through the target prefill length")
        slot.last = int(logit.argmax())
    start = time.monotonic()
    while any(len(s.tokens) < maximum and not (s.tokens and s.tokens[-1] in eos)
              for s in target.slots):
        for slot in target.slots:
            generate_step(target, slot, draft, maximum, eos, force_reject, strict)
    return prefill_s, time.monotonic() - start, logits


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--format", default="float16", choices=["float16", "seal4", "seal42", "seal2"])
    p.add_argument("--also-format", action="append", default=[],
                   choices=["float16", "seal4", "seal42", "seal2"],
                   help="test another target cache with the same resident model weights")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--slots", type=int, default=1, choices=[1, 2])
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--prompt", action="append", default=[])
    p.add_argument("--prompt-file", type=Path, action="append", default=[],
                   help="one UTF-8 text file per slot; avoids shell limits for 512K prompts")
    p.add_argument("--repeat-to", type=int, help="synthetic repeated token depth for capacity tests")
    p.add_argument("--drafter", type=Path, help="official Qwen4 DFlash2 checkpoint directory")
    p.add_argument("--draft-device", default="cpu", choices=("cpu", "cuda:0", "cuda:1"))
    p.add_argument("--force-first-rejection", action="store_true", help="test-only: inject one rejected block per slot")
    p.add_argument("--verify-parity", action="store_true", help="repeat without draft at the same KV format")
    p.add_argument("--fast-verify", action="store_true",
                   help="experimental: commit batch predictions directly; FP16 ties may diverge")
    args = p.parse_args()
    if args.prompt and args.prompt_file:
        p.error("use either --prompt or --prompt-file")
    if (len(args.prompt or args.prompt_file) not in (0, args.slots) or
            not 16 <= args.ctx <= 524288 or not 8 <= args.chunk <= min(512, args.ctx) or
            args.tokens < 0):
        p.error("give one prompt per slot, context 16–524288, a supported chunk, and tokens >= 0")
    formats = [args.format, *args.also_format]
    if any(fmt != "float16" for fmt in formats) and args.chunk > 224:
        p.error("sealed caches require --chunk <= 224")
    max_input = args.ctx - max(args.tokens - 1, 0)
    if args.repeat_to is not None and not 1 <= args.repeat_to <= max_input:
        p.error("invalid repeated prompt depth")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts = args.prompt or [p.read_text(encoding="utf-8") for p in args.prompt_file]
    prompts = prompts or ["The capital of France is", "def fibonacci(n):"][:args.slots]
    requests = [tokens_for(tok, prompt, args.repeat_to) for prompt in prompts]
    if any(len(ids) > max_input for ids in requests):
        p.error("prompt plus forwarded completion tokens exceeds its slot context")
    if args.force_first_rejection and (args.drafter is None or args.tokens < 9):
        p.error("forced-rejection testing requires a drafter and at least 9 output tokens")
    if args.verify_parity and args.drafter is None:
        p.error("--verify-parity requires a drafter")
    draft = None
    if args.drafter:
        weights = DFlash2Checkpoint(args.drafter)
        if weights.config.capture_layers != TAPS or weights.config.block_size != 8:
            p.error("wrong target taps or block size in drafter")
        if args.ctx > weights.config.max_position_embeddings:
            p.error("target context exceeds draft max_position_embeddings")
        if args.draft_device == "cpu":
            draft = DFlash2Reference(weights)
        else:
            from mlc_llm.model.dflash2.torch_backend import DFlash2Torch

            draft = DFlash2Torch(weights, device=args.draft_device)

    session = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    try:
        session.init_ccl("nccl", 0, 1)
        start = time.monotonic()
        target = LongTarget(session, args.model.resolve(), args.lib.resolve(), args.ctx,
                            args.slots, args.chunk, args.format)
        print(json.dumps({"load_s": time.monotonic() - start, "cache": args.format}), flush=True)
        first_logits = None
        for i, fmt in enumerate(formats):
            if i:
                target.change_format(fmt)
            prefill_s, decode_s, logits = run_requests(target, draft, requests, args.tokens,
                                                       args.force_first_rejection, not args.fast_verify)
            if first_logits is None:
                first_logits = logits
            else:
                print(json.dumps({"reference_format": args.format, "format": fmt,
                                  "prefill_logits": [compare_prefill_logits(ref, got, target.active_vocab)
                                                     for ref, got in zip(first_logits, logits)]}), flush=True)
            output = [list(slot.tokens) for slot in target.slots]
            for slot in target.slots:
                if args.force_first_rejection and not any(r["injected"] for r in slot.rounds):
                    raise RuntimeError(f"slot {slot.index} did not execute the requested forced rejection")
                print(json.dumps({"format": fmt, "slot": slot.index, "context": slot.length,
                                  "prefill_s": prefill_s, "decode_s": decode_s,
                                  "strict_verify": not args.fast_verify,
                                  "token_ids": slot.tokens, "rounds": slot.rounds,
                                  "text": tok.decode(slot.tokens)}, ensure_ascii=False), flush=True)
            if args.verify_parity:
                for slot in target.slots:
                    target.reset(slot)
                plain_prefill, plain_decode, _ = run_requests(target, None, requests, args.tokens, False)
                plain = [list(slot.tokens) for slot in target.slots]
                print(json.dumps({"format": fmt, "greedy_equal": [a == b for a, b in zip(output, plain)],
                                  "plain_token_ids": plain, "plain_prefill_s": plain_prefill,
                                  "plain_decode_s": plain_decode}), flush=True)
                if output != plain:
                    raise RuntimeError("plain greedy and speculative outputs differ")
    finally:
        session.shutdown()


if __name__ == "__main__":
    main()
