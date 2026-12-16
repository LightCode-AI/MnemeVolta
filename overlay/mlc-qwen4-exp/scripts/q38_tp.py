# SPDX-License-Identifier: Apache-2.0
"""Single-sequence, single-worker TP2 for the pinned Qwen3.8-27B GGUF.

Both ranks own all decoder layers, but only half of each projection, the
corresponding local recurrent heads and local KV heads. No peer access or
NCCL is needed: two stream-ordered D2H/H2D exchanges per layer carry FP32
partial outputs. The host never has to sum or poll those buffers.
"""

import operator
from types import SimpleNamespace

from q38_model import (CONTEXT, CONTEXTS, HIDDEN, PAIR_CONTEXTS, TRUNK, Target, _norm, _project, _weights,
                       layer_shapes)


# GGUF Q/K have 16 heads each. V and its gates/coefficients consist of three
# *tiles* of those 16 heads, not 16 adjacent triples. Split each tile in half
# to preserve the local V head -> local Q/K head mapping (v % 8).
_ROW_TILES = {
    'attn_qkv.weight': 5, 'ssm_conv1d.weight': 5,  # Q,K,V0,V1,V2
    'attn_gate.weight': 3, 'ssm_alpha.weight': 3, 'ssm_beta.weight': 3,
    'ssm_a': 3, 'ssm_dt.bias': 3,
    # Full attention stores [query,gate] together within each query head.
    'attn_q.weight': 1, 'attn_k.weight': 1, 'attn_v.weight': 1,
    'ffn_gate.weight': 1, 'ffn_up.weight': 1, 'output.weight': 1,
}
_COLUMN_TILES = {'ssm_out.weight': 3, 'attn_output.weight': 1, 'ffn_down.weight': 1}


def _shard(tensor, name, rank):
    """Return the rank-local input to _weights, slicing packed bytes before expansion."""
    import gguf
    import numpy as np

    if rank not in (0, 1):
        raise ValueError('Expected TP rank 0 or 1')
    if name.endswith('norm.weight'):
        return tensor
    shape = list(map(int, tensor.shape))  # GGUF: innermost dimension first
    data = tensor.data
    if name in _COLUMN_TILES:
        tiles = _COLUMN_TILES[name]
        values, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        blocks, tail = divmod(shape[0], values * 2 * tiles)
        if tail or data.shape != (shape[1], blocks * size * 2 * tiles):
            raise ValueError(f'{name}: TP columns must contain whole GGML blocks')
        axis, width = 1, blocks * size
        shape[0] //= 2
    else:
        tiles = _ROW_TILES[name]
        width, tail = divmod(shape[-1], 2 * tiles)
        if tail or data.shape[0] != shape[-1]:
            raise ValueError(f'{name}: expected complete head tiles')
        axis = 0
        shape[-1] //= 2

    # Keeping the other axis intact also preserves the four convolution taps.
    parts = [slice(i * width, (i + 1) * width) for i in range(rank, 2 * tiles, 2)]
    views = [data[:, s] if axis else data[s] for s in parts]
    packed = np.ascontiguousarray(views[0]) if tiles == 1 else np.concatenate(views, axis=axis)
    return SimpleNamespace(data=packed, tensor_type=tensor.tensor_type, shape=np.asarray(shape))


class _Layer:
    fused = False

    def __init__(self, index, tensors, rank, context, gqa):
        from q38_attn import GDN

        self.full = index % 4 == 3
        self.attention = gqa(context, shards=2) if self.full else GDN(shards=2)
        self.params = {}
        for name in layer_shapes(index):
            tensor = tensors[f'blk.{index}.{name}']
            matrix = _weights(_shard(tensor, name, rank))
            self.params[name] = matrix[0] if tensor.tensor_type.name == 'F32' else matrix

    def attn(self, x, positions, project=_project):
        w = self.params
        if self.fused:
            import q38_fuse
            h = q38_fuse.norm(x, w['attn_norm.weight'])
        else:
            h = _norm(x, w['attn_norm.weight'])
        if self.full:
            y = self.attention.forward(
                project(h, w['attn_q.weight']), project(h, w['attn_k.weight']),
                project(h, w['attn_v.weight']), w['attn_q_norm.weight'], w['attn_k_norm.weight'],
                positions=positions)
            return project(y, w['attn_output.weight'])
        if self.fused:
            a, b = q38_fuse.rates(h, w['ssm_alpha.weight'], w['ssm_beta.weight'])
        else:
            a, b = project(h, w['ssm_alpha.weight']), project(h, w['ssm_beta.weight'])
        y = self.attention.forward(
            project(h, w['attn_qkv.weight']), project(h, w['attn_gate.weight']),
            a, b,
            w['ssm_conv1d.weight'], w['ssm_a'], w['ssm_dt.bias'], w['ssm_norm.weight'])
        return project(y, w['ssm_out.weight'])

    def ffn(self, x, project=_project):
        import cupy as cp

        w = self.params
        if self.fused:
            import q38_fuse
            h = q38_fuse.norm(x, w['post_attention_norm.weight'])
        else:
            h = _norm(x, w['post_attention_norm.weight'])
        gate = project(h, w['ffn_gate.weight'])
        up = project(h, w['ffn_up.weight'])
        mid = q38_fuse.swiglu(gate, up) if self.fused else up * (gate / (1 + cp.exp(-gate)))
        return project(mid, w['ffn_down.weight'])


class _Link:
    """One rank's persistent mailbox. Calls run on its device and ordered stream."""

    def __init__(self, chunk):
        import cupy as cp

        self.rx = cp.empty((chunk, HIDDEN), dtype=cp.float32)
        self.host = cp.cuda.alloc_pinned_memory(self.rx.nbytes)
        self.ready = cp.cuda.Event(disable_timing=True)
        self.consumed = cp.cuda.Event(disable_timing=True)

    def send(self, x, peer):
        import cupy as cp

        if (x.dtype != cp.float32 or x.shape != (len(x), HIDDEN) or not x.flags.c_contiguous
                or x.nbytes > self.rx.nbytes):
            raise ValueError('Expected contiguous FP32 TP residual')
        stream = cp.cuda.get_current_stream()
        rt = cp.cuda.runtime
        # CUDA waits capture the latest record at submission time (a never
        # recorded event is already complete). Do not overwrite pinned storage
        # before the previous H2D read finished on the *other* GPU.
        stream.wait_event(peer.consumed)
        rt.memcpyAsync(self.host.ptr, x.data.ptr, x.nbytes, rt.memcpyDeviceToHost, stream.ptr)
        self.ready.record(stream)

    def receive(self, peer, out):
        import cupy as cp

        stream = cp.cuda.get_current_stream()
        rt = cp.cuda.runtime
        stream.wait_event(peer.ready)
        rt.memcpyAsync(out.data.ptr, peer.host.ptr, out.nbytes, rt.memcpyHostToDevice, stream.ptr)
        self.consumed.record(stream)

    def residual(self, peer, x, local, rank):
        import cupy as cp

        remote = self.rx[:len(x)]
        self.receive(peer, remote)
        # Same FP32 order on both devices: x + (rank0 + rank1).
        first, second = (local, remote) if rank == 0 else (remote, local)
        cp.add(first, second, out=local)
        x += local


class TPTarget(Target):
    """Target API. cache_bytes_by_gpu counts only GQA/SealGQA KV, not GDN state."""

    retain_hidden = False

    def __init__(self, tensors, *, context=CONTEXT, kv='fp16', chunk=128, graph=False, half_link=False,
                 tile=0, fused=False):
        import cupy as cp

        self.context = operator.index(context)
        self.chunk = operator.index(chunk)
        if self.chunk not in (128, 256, 512, 1024, 2048) or (graph and kv != 'fp16'):
            raise ValueError('Invalid prefill chunk or unsupported decode graph cache')
        self.use_graph = graph
        self.decode_graph = None
        self.tile = operator.index(tile)
        if self.tile not in (0, 512, 1024, 2048) or self.tile > self.chunk:
            raise ValueError('Invalid TP2 pipeline tile')
        self.buffers = []
        link = _Link
        if half_link:
            from q38_exchange import Link as link
        if ((self.context not in CONTEXTS and not (graph and self.context in PAIR_CONTEXTS))
                or kv not in ('fp16', 'seal4')):
            raise ValueError('Invalid TP context or KV format')
        if cp.cuda.runtime.getDeviceCount() != 2:
            raise RuntimeError('Expected exactly 2 visible GPUs; check CUDA_VISIBLE_DEVICES')
        if kv == 'fp16':
            from q38_attn import GQA
        else:
            from q38_seal import SealGQA as GQA

        self.position = 0
        self.image = None
        self.devices = [cp.cuda.Device(i) for i in range(2)]
        self.embedding = _weights(tensors['token_embd.weight'], stage=True)
        self.groups, self.links, self.heads, self.norms = [], [], [], []
        for rank, device in enumerate(self.devices):
            with device:
                if int(device.compute_capability) < 60:
                    raise RuntimeError('Requires at least SM60')
                layers = [_Layer(i, tensors, rank, self.context, GQA) for i in range(TRUNK)]
                for layer in layers:
                    layer.fused = fused
                self.groups.append(layers)
                self.links.append(link(self.chunk))
                if self.tile:
                    from q38_pipe import Buffers
                    self.buffers.append(Buffers(self.chunk, self.tile))
                self.norms.append(_weights(tensors['output_norm.weight'])[0])
                self.heads.append(_weights(_shard(tensors['output.weight'], 'output.weight', rank)))

    def greedy(self, slot, ids, mode):
        import cupy as cp

        m = len(ids)
        if (slot != 0 or not 1 <= m <= self.chunk or self.position + m > self.context
                or any(not 0 <= i < self.active_vocab for i in ids)):
            raise ValueError('Invalid slot, token or context')

        with self.devices[0]:
            x0, positions = self._embed(ids)
            if self.use_graph and m == 1 and mode == 'decode':
                if self.decode_graph is None:
                    from q38_graph import DecodeGraph
                    self.decode_graph = DecodeGraph(self)
                token = self.decode_graph.step(x0, self.position, positions)
                if self.retain_hidden:
                    self.last_hidden = self.decode_graph.hidden(0)
                self.position += 1
                return token
            self.links[0].send(x0, self.links[1])
        with self.devices[1]:
            x1 = cp.empty((m, HIDDEN), dtype=cp.float32)
            self.links[1].receive(self.links[0], x1)
        xs = (x0, x1)
        pos = [None, None]
        if positions is not None:
            for rank, device in enumerate(self.devices):
                with device:
                    pos[rank] = cp.asarray(positions, dtype=cp.int32, order='C')

        if self.tile and mode == 'prefill' and m >= self.tile:
            from q38_pipe import prefill
            prefill(self, xs, pos)
        else:
            self._eager(xs, pos)
        token = self._greedy_head(xs)
        if self.retain_hidden:
            self.last_hidden = xs[0]
        self.position += m
        return token

    def _eager(self, xs, pos):
        partials = [None, None]
        for layers in zip(*self.groups, strict=True):
            for attention in (True, False):
                # Enqueue both independent projections and both D2H copies
                # before issuing either wait on this round's ready events.
                for r, device in enumerate(self.devices):
                    with device:
                        partials[r] = layers[r].attn(xs[r], pos[r]) if attention else layers[r].ffn(xs[r])
                        self.links[r].send(partials[r], self.links[1-r])
                for r, device in enumerate(self.devices):
                    with device:
                        self.links[r].residual(self.links[1-r], xs[r], partials[r], r)

    def _greedy_head(self, xs):
        import cupy as cp
        # Shard by stored vocabulary rows but ignore the padded tail. A tie
        # goes to the smaller global id, as in a single contiguous argmax.
        candidates = []
        for r, device in enumerate(self.devices):
            with device:
                logits = _project(_norm(xs[r][-1:], self.norms[r]), self.heads[r])[0]
                offset = r * len(logits)
                logits = logits[:self.active_vocab - offset]
                candidates.append((cp.isfinite(logits).all(), logits.max(), logits.argmax(), offset))
        winners = []
        for device, (finite, score, token, offset) in zip(self.devices, candidates, strict=True):
            with device:
                if not bool(finite):
                    raise FloatingPointError('Non-finite Qwen3.8 logits')
                winners.append((float(score), offset + int(token)))
        return max(winners, key=lambda item: item[0])[1]
