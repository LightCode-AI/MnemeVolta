# SPDX-License-Identifier: Apache-2.0
"""Experimental dual Seal4 TP2 trunk using the accelerated prefill schedule."""

from copy import copy

from q38_pair import PairedTP


def clone_seal_slot(first):
    """Share only immutable weights and ordered DMA queues; allocate a fresh slot."""
    from q38_attn import GDN
    from q38_pipe import Buffers
    from q38_seal import SealGQA

    if (first.position or first.image is not None or first.decode_graph is not None
            or first.tile not in (0, 512) or len(first.buffers) != (2 if first.tile else 0)):
        raise ValueError('Clone a fresh TP2 Seal4 target before its first forward pass')
    if any(not isinstance(layer.attention, SealGQA if layer.full else GDN) for group in first.groups
           for layer in group):
        raise TypeError('Seal4 cloning requires a Seal4/GDN trunk')
    other = copy(first)
    other.groups, other.links, other.buffers = [], [], []
    for rank, (device, group) in enumerate(zip(first.devices, first.groups, strict=True)):
        with device:
            layers = []
            for source in group:
                layer = copy(source)
                layer.attention = SealGQA(first.context, shards=2) if layer.full else GDN(shards=2)
                layers.append(layer)
            other.groups.append(layers)
            other.links.append(type(first.links[rank])(first.chunk))
            if first.tile:
                other.buffers.append(Buffers(first.chunk, first.tile, queues=first.buffers[rank]))
    return other


def seal_pair(tensors, *, context=262144, chunk=2048, decode_graph=False):
    """Build two text targets with 512-row projection tiles and independent caches.

    Each worker owns the CuPy process and both ranks, as with AcceleratedTP.
    Call q38_pair_pp.prefill_pair on aligned, equal chunks; for a lone request
    or uneven tails call each target's greedy method. No speculative state.
    """
    import cupy as cp
    import q38_attn
    import q38_quant
    from q38_tp import TPTarget

    if chunk not in (512, 1024, 2048):
        raise ValueError('Seal4 pipelined prefill requires 512, 1024 or 2048 rows')
    if cp.cuda.runtime.getDeviceCount() != 2 or any(cp.cuda.Device(i).compute_capability != '70'
                                                   for i in range(2)):
        raise RuntimeError('Pipelined Seal4 requires two visible SM70 GPUs')
    q38_quant.FAST_PP = q38_quant.VECTOR = True
    q38_attn.FAST_GDN = True
    if decode_graph:
        import q38_graph
        q38_graph.COMPACT = True
    first = TPTarget(tensors, context=context, kv='seal4', chunk=chunk, graph=decode_graph,
                     tile=512, fused=True, half_link=True)
    first.prefill_reuse = True
    first.verify_calls = first.verified_tokens = 0  # singleton harness does not speculate
    return first, clone_seal_slot(first)


class PairedSealTP(PairedTP):
    """Explicit experimental Seal4 target and draft; not a service profile."""

    def __init__(self, tensors, reader, *, context=262144, chunk=2048):
        import os
        from q38_nextn_seal import SealNextN

        targets = seal_pair(tensors, context=context, chunk=chunk, decode_graph=True)
        # PairedTP serializes prepare -> step -> commit, drains rank streams
        # before returning and discards the worker after any failed transaction.
        if os.environ.get('Q38_SEAL_SHARE_GDN') == '1':
            self._snapshot_arena = {}
        self._bind(targets, reader, SealNextN)
