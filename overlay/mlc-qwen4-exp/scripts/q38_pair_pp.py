# SPDX-License-Identifier: Apache-2.0
"""Two text requests, one TP2 trunk. No KV, recurrent or mailbox sharing.

Each rank runs on its ordinary ordered compute stream. Q38_PAIR_ROWS=512
(default) or 1024 selects rows *per slot* in each joint group. Share
unpacking but retain the 512-row cuBLAS geometry of single-slot prefill.
"""

import operator
import os
from pathlib import Path

import cupy as cp
import numpy as np

import q38_pp as pp
import q38_quant as quant
from q38_model import HIDDEN


_ROWS = int(os.environ.get('Q38_PAIR_ROWS', '512'))
if _ROWS not in (512, 1024):
    raise ValueError('Expected Q38_PAIR_ROWS = 512 or 1024')
_TILE = 512
_EARLY_SEND = os.environ.get('Q38_PAIR_EARLY_SEND') == '1'


@cp.memoize(for_each_device=True)
def _kernels():
    root = Path(__file__).resolve().parents[1] / 'cpp/qwen38'
    source = '\n'.join((root / f).read_text(encoding='utf-8') for f in ('gdn.cu', 'pair_pp.cu'))
    mod = cp.RawModule(code=source, backend='nvrtc',
                       options=('--std=c++17', '-DQ38_SHARDS=2', '-DTILE=4'))
    return tuple(mod.get_function(f) for f in ('pair_norm', 'pair_swiglu', 'gdn_prepare_long',
                                              'pair_scan', 'pair_finish'))


class _Project:
    """Like TileProjections but accept the already rounded input of a GEMM."""

    def __init__(self):
        self.weights = {}
        self.stream = cp.cuda.get_current_stream()
        self.handle = cp.cuda.device.get_cublas_handle()
        cp.cuda.cublas.setStream(self.handle, self.stream.ptr)

    @staticmethod
    def _bounded(x, packed, kind):
        # A smaller user scratch limit or memory pressure must not silently
        # recombine both slots into a GEMM with a different reduction shape.
        return cp.concatenate([pp.linear(x[start:start+_TILE].astype(cp.float32), packed, kind)
                               for start in range(0, len(x), _TILE)])

    def __call__(self, x, matrix):
        packed, kind = matrix
        key = id(packed), kind
        w = self.weights.get(key)
        if w is None:
            n, k, blocks = quant._layout(packed, kind)
            if x.shape[1] != k:
                raise ValueError('Invalid paired projection width')
            if kind == 1:
                w = packed
            else:
                # As in TileProjections, do not exceed the per-matrix budget.
                # The default 96 MiB fits even a full TP2 FFN projection.
                if 2*n*k > pp._SCRATCH_BYTES or pp.OVERLAP:
                    return self._bounded(x, packed, kind)
                try:
                    w = cp.empty((n, k), cp.float16)
                except cp.cuda.memory.OutOfMemoryError:
                    self.weights.clear()
                    return self._bounded(x, packed, kind)
                pp._unpack(packed, kind, w, n*blocks, self.stream)
            self.weights[key] = w
        out = cp.empty((len(x), len(w)), cp.float32)
        # A larger GEMM changed cuBLAS's reduction order on SM70, including
        # a real 8K greedy divergence. Preserve the independent launch shape.
        for start in range(0, len(x), _TILE):
            sl = slice(start, start + _TILE)
            pp._gemm(self.handle, x[sl], w, out[sl], 0, len(w))
        return out


def _gdn(h, layers, w, project, kernels):
    _, _, prepare, scan, finish = kernels
    m = len(h) // 2
    a = project(h, w['ssm_alpha.weight'])
    b = project(h, w['ssm_beta.weight'])
    qkv = project(h, w['attn_qkv.weight'])
    z = project(h, w['attn_gate.weight'])
    x = cp.empty_like(qkv)
    rates = cp.empty((2*m, 24, 2), cp.float32)
    raw = cp.empty_like(z)
    y = cp.empty(z.shape, cp.float16)
    blocks = m // 4 * 40 + m * 24 // 128
    left, right = (layer.attention for layer in layers)
    for start, state in ((0, left), (m, right)):
        s = slice(start, start + m)
        prepare((blocks,), (128,), (qkv[s], w['ssm_conv1d.weight'], state.history,
                                    a[s], b[s], w['ssm_a'], w['ssm_dt.bias'], x[s],
                                    rates[s], np.int32(m)))
    scan((24 * 16, 2), (128,), (x, rates, left.state, right.state, raw, np.int32(m)))
    finish((2*m*24 // 4,), (128,), (raw, z, w['ssm_norm.weight'], y))
    left.pos += m
    right.pos += m
    return y


def _gqa(h, layers, w, project):
    q = project(h, w['attn_q.weight'])
    k = project(h, w['attn_k.weight'])
    v = project(h, w['attn_v.weight'])
    m = len(h) // 2
    y = cp.empty((2*m, 3072), cp.float16)
    for i, layer in enumerate(layers):
        s = slice(i*m, (i+1)*m)
        # Ordinary GQA.forward reads its own .pos and updates only its own KV.
        part = layer.attention.forward(q[s], k[s], v[s], w['attn_q_norm.weight'],
                                       w['attn_k_norm.weight'])
        cp.copyto(y[s], part, casting='unsafe')
    return y


def _output_input(h, layers, attention, project, kernels):
    """Return the last projection's operand and weight, without rounding its output."""
    w = layers[0].params
    if attention:
        if layers[0].full:
            return _gqa(h, layers, w, project), w['attn_output.weight']
        return _gdn(h, layers, w, project, kernels), w['ssm_out.weight']
    gate = project(h, w['ffn_gate.weight'])
    up = project(h, w['ffn_up.weight'])
    mid = cp.empty(gate.shape, cp.float16)
    kernels[1]((gate.size // 512,), (256,), (gate, up, mid))
    return mid, w['ffn_down.weight']


def _inputs(target, ids):
    with target.devices[0]:
        x, _ = target._embed(ids)
        target.links[0].send(x, target.links[1])
    with target.devices[1]:
        other = cp.empty(x.shape, cp.float32)
        target.links[1].receive(target.links[0], other)
    return x, other


def _pipe(targets, xs):
    devices = targets[0].devices
    m = len(xs[0][0])
    rows = _ROWS if m % _ROWS == 0 else _TILE
    init = True
    for depth in range(len(targets[0].groups[0])):
        for attention in (True, False):
            projects = [None, None]  # release the preceding sublayer's weights
            norm = 'attn_norm.weight' if attention else 'post_attention_norm.weight'
            for start in range(0, m, rows):
                offsets = range(start, start + rows, _TILE)
                for r, device in enumerate(devices):
                    with device:
                        if not start:
                            projects[r] = _Project()
                        layers = tuple(t.groups[r][depth] for t in targets)
                        kernels = _kernels()
                        h = cp.empty((2*rows, HIDDEN), cp.float16)
                        for slot, t in enumerate(targets):
                            buf = t.buffers[r]
                            if not init:
                                # Same waits as Buffers.finish. The next send's
                                # packed event fences these reads before RX reuse.
                                stream = cp.cuda.get_current_stream()
                                for p in offsets:
                                    stream.wait_event(buf.received[p // _TILE])
                                    stream.wait_event(buf.ready[p // _TILE])
                            a, b = (buf.tx, buf.rx) if not r else (buf.rx, buf.tx)
                            kernels[0]((rows,), (256,), (xs[slot][r][start:], a[start:], b[start:],
                                       layers[0].params[norm], h[slot*rows:], np.int32(not init)))
                        operand, weight = _output_input(h, layers, attention, projects[r], kernels)
                        # There is no dependence between slots in the final GEMM.
                        # Post the first tile's DMA while computing the second.
                        # Keep all GEMMs at 512 rows and the old TX/RX fences.
                        part = None if _EARLY_SEND else projects[r](operand, weight)
                        for p in offsets:
                            for slot, t in enumerate(targets):
                                j = slot*rows + p - start
                                block = (projects[r](operand[j:j+_TILE], weight) if part is None
                                         else part[j:j+_TILE])
                                t.buffers[r].send(t.buffers[1-r], block, p, p // _TILE)
                                del block
                        del h, part, operand
                # Submit both ranks' sends before either waits on a peer event.
                for r, device in enumerate(devices):
                    with device:
                        for p in offsets:
                            for t in targets:
                                t.buffers[r].receive(t.buffers[1-r], p, _TILE, p // _TILE)
            init = False
    for r, device in enumerate(devices):
        with device:
            for slot, t in enumerate(targets):
                for p in range(0, m, _TILE):
                    t.buffers[r].finish(xs[slot][r][p:p+_TILE], p, p // _TILE, r)


def prefill_pair(first, second, ids0, ids1):
    """Append two independent text chunks; return their Python-int greedy IDs.

    Both targets must own disjoint state and share immutable layer weights.
    On success .last_hidden retains all pre-output-norm FP32 rows on GPU 0.
    As for TPTarget.greedy, reset on execution failure; never replay a chunk
    over partially advanced state.
    """
    targets = first, second
    for t, ids in zip(targets, (ids0, ids1)):
        if (t.image is not None or not 1 <= len(ids) <= t.chunk or t.position < 0
                or t.position + len(ids) > t.context
                or any(not 0 <= operator.index(i) < t.active_vocab for i in ids)):
            raise ValueError('Invalid text chunk, token or context')
        if (t.tile != _TILE or [d.id for d in t.devices] != [0, 1]
                or len(t.buffers) != 2 or len(t.groups) != 2):
            raise ValueError('Expected TP2 with 512-row pipeline buffers')
    for r in (0, 1):
        if first.buffers[r] is second.buffers[r]:
            raise ValueError('Each slot needs its own pipeline buffers')
        for a, b in zip(first.groups[r], second.groups[r], strict=True):
            if (a.attention is b.attention or a.attention.pos != first.position
                    or b.attention.pos != second.position):
                raise ValueError('Aliased or inconsistent attention state')
            if a.params is not b.params or a.full != b.full:
                raise ValueError('Expected shared TP2 parameters')
    m = len(ids0)
    if len(ids1) != m or m % _TILE:
        # Do not pad a causal scan, or turn a one-token GEMV into a GEMM.
        first.retain_hidden = second.retain_hidden = True
        return first.greedy(0, ids0, 'prefill'), second.greedy(0, ids1, 'prefill')
    xs = _inputs(first, ids0), _inputs(second, ids1)
    _pipe(targets, xs)
    tokens = first._greedy_head(xs[0]), second._greedy_head(xs[1])
    for t, x in zip(targets, xs):
        t.last_hidden = x[0]
        t.position += m
    return tokens
