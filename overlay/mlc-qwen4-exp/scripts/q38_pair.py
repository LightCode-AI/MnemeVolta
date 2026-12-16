# SPDX-License-Identifier: Apache-2.0
"""Two independent TP2 text sequences, each with two native NextN candidates.

One worker owns both ranks. We share only immutable parameters. A failed
append/verification is fatal: do not continue with one partially updated slot.
"""

from copy import copy
import os

from q38_model import ACTIVE_VOCAB, PAIR_CONTEXTS
from q38_perf import AcceleratedTP


def _new_slot(first):
    """Share weights and device DMA queues, never caches, buffers or graphs."""
    from q38_attn import GDN, GQA
    from q38_exchange import Link
    from q38_pipe import Buffers

    if first.position or first.image is not None or first.decode_graph is not None or first.lookahead:
        raise ValueError('Allocate both slots before any forward pass')
    other = copy(first)
    other.groups, other.links, other.buffers = [], [], []
    for dev, group in zip(first.devices, first.groups, strict=True):
        with dev:
            layers = []
            for source in group:
                layer = copy(source)
                layer.attention = GQA(first.context, shards=2) if layer.full else GDN(shards=2)
                layers.append(layer)
            other.groups.append(layers)
            other.links.append(Link(first.chunk))
            other.buffers.append(Buffers(first.chunk, first.tile, queues=first.buffers[dev.id]))
    return other


def verified_three(ids, predictions, eos):
    """Each accepted input row commits one real main-model prediction.

    On mismatch the mismatching prediction is the authoritative new anchor;
    its *input* is valid, whereas the next candidate input is not.
    """
    if len(ids) != 3 or len(predictions) != 3:
        raise ValueError('MTP=2 requires three causal rows per slot')
    for j, token in enumerate(predictions):
        if token in eos or j == 2 or token != ids[j + 1]:
            return predictions[:j + 1]


class PairedTP:
    """Opt-in two-slot backend. No image, context snapshots or prompt lookup."""

    slots = (0, 1)
    active_vocab = ACTIVE_VOCAB
    mtp_width = 2
    _snapshot_arena = None

    def __init__(self, tensors, reader, *, context):
        from q38_nextn import NextN

        if context not in PAIR_CONTEXTS:
            raise ValueError('Unsupported two-slot context')
        first = AcceleratedTP(tensors, context=context)
        self._bind((first, _new_slot(first)), reader, NextN)

    def _bind(self, targets, reader, draft_factory):
        self.targets = targets
        for target in targets:
            target.retain_hidden = True
            target.last_hidden = None
        first = targets[0]
        self.context, self.chunk = first.context, first.chunk
        self.devices = first.devices
        self.verifier = None
        # A three-row verification graph must bind the correct slot's live
        # GDN and KV addresses. Never use a dummy second request to fill B6.
        self.single_mtp = os.environ.get('Q38_MTP_SINGLE') == '1'
        self._solo = [None, None]
        self.solo_hist = [[0] * 4 for _ in self.slots]
        self._failed = False
        self.hist = [[0] * 4 for _ in self.slots]
        self.single_steps = [0, 0]
        with self.devices[0]:
            self.draft = draft_factory(first, reader)

    @property
    def cache_bytes_by_gpu(self):
        """Sum of the main model's two independent caches on each rank."""
        return [a + b for a, b in zip(*(t.cache_bytes_by_gpu for t in self.targets), strict=True)]

    def _check(self, slot):
        if self._failed:
            raise RuntimeError('Discard the failed dual-stream worker')
        if slot not in self.slots:
            raise ValueError('Invalid slot')
        target = self.targets[slot]
        if self.draft.pos[slot] != target.position or target.image is not None:
            raise RuntimeError('Inconsistent draft position or image in text-only slot')
        return target

    def reset(self, slot):
        t = self._check(slot)
        self._failed = True
        t.reset(0)
        t.last_hidden = None
        with self.devices[0]:
            self.draft.reset(slot)
        self.hist[slot] = [0] * 4
        self.solo_hist[slot] = [0] * 4
        self.single_steps[slot] = 0
        self._failed = False

    def greedy(self, slot, ids, mode):
        """A lone request or short tail never waits for its peer."""
        t = self._check(slot)
        if mode not in ('prefill', 'decode') or (mode == 'decode' and len(ids) != 1):
            raise ValueError('Invalid fallback call')
        self._failed = True
        token = t.greedy(0, ids, mode)
        with self.devices[0]:
            if mode == 'prefill':
                self.draft.prefill(slot, ids, t.last_hidden)
            else:
                self.draft.commit(slot, ids, t.last_hidden)
                self.single_steps[slot] += 1
        t.last_hidden = None
        self._failed = False
        return token

    def prefill_pair(self, chunks):
        from q38_pair_pp import prefill_pair

        for slot, ids in zip(self.slots, chunks, strict=True):
            t = self._check(slot)
            if not 1 <= len(ids) <= min(self.chunk, self.context - t.position):
                raise ValueError('Invalid prompt chunk')
        self._failed = True
        anchors = prefill_pair(*self.targets, *chunks)
        with self.devices[0]:
            for slot, t in enumerate(self.targets):
                self.draft.prefill(slot, chunks[slot], t.last_hidden)
                t.last_hidden = None
        self._failed = False
        return anchors

    def prepare(self):
        if self.verifier is None:
            from q38_verify_graph import VerifyGraph
            self.verifier = VerifyGraph(*self.targets, _arena=self._snapshot_arena)

    def decode_one(self, slot, anchor, remaining, eos):
        """Run native MTP for a lone slot, including an uneven pair's tail."""
        t = self._check(slot)
        if (not 0 <= anchor < self.active_vocab or anchor in eos or not t.position
                or not 1 <= remaining <= self.context - t.position):
            raise ValueError('Invalid single-slot anchor, budget or position')
        if not self.single_mtp or remaining < 3:
            return [self.greedy(slot, [anchor], 'decode')]
        self._failed = True
        with self.devices[0]:
            if self._solo[slot] is None:
                from q38_verify_graph import VerifyGraph
                self._solo[slot] = VerifyGraph(t, rows=3, _arena=self._snapshot_arena)
            graph = self._solo[slot]
            ids = [anchor, *self.draft.propose(slot, anchor)]
            if len(ids) != 3 or any(not 0 <= token < self.active_vocab for token in ids):
                raise ValueError('Invalid single-slot MTP proposal')
            x, _ = t._embed(ids)
            accepted = verified_three(ids, graph.step(x, t.position), eos)
            count = len(accepted)
            graph.commit(count)
            hidden = graph.hidden(0)
            if not (self.draft.repair_enabled and self.draft.try_repair((slot,), [ids], (count,), hidden)):
                self.draft.commit(slot, ids[:count], hidden[:count])
            t.position += count
            self.solo_hist[slot][count] += 1
        self._failed = False
        return accepted

    def decode_pair(self, anchors, remaining, eos):
        """Advance each cursor separately. Return confirmed predictions only."""
        for slot, token, budget in zip(self.slots, anchors, remaining, strict=True):
            t = self._check(slot)
            if (not 0 <= token < self.active_vocab or token in eos or not t.position
                    or not 1 <= budget <= self.context - t.position):
                raise ValueError('Invalid active anchor, budget or position')
        if min(remaining) < 3:
            return [[self.greedy(i, [anchors[i]], 'decode')] for i in self.slots]
        self.prepare()
        self._failed = True
        with self.devices[0]:
            candidates = self.draft.propose_pair(anchors)
            ids = [[token, *proposal] for token, proposal in zip(anchors, candidates, strict=True)]
            if any(len(row) != 3 or any(not 0 <= t < self.active_vocab for t in row) for row in ids):
                raise ValueError('Invalid MTP proposal')
            x, _ = self.targets[0]._embed(ids[0] + ids[1])
            pos = tuple(t.position for t in self.targets)
            predictions = self.verifier.step(x, pos)
            accepted = [verified_three(ids[i], predictions[3*i:3*i+3], eos) for i in self.slots]
            counts = tuple(map(len, accepted))
            self.verifier.commit(counts)
            hidden = self.verifier.hidden(0)
            repaired = self.draft.repair_enabled and self.draft.try_repair(self.slots, ids, counts, hidden)
            for i, count in enumerate(counts):
                if not repaired:
                    self.draft.commit(i, ids[i][:count], hidden[3*i:3*i+count])
                self.targets[i].position += count
                self.hist[i][count] += 1
        self._failed = False
        return accepted

    def warmup(self):
        """Exercise joint and independent paths before publishing readiness."""
        for i in self.slots:
            self.reset(i)
        anchors = self.prefill_pair([[i + 1] * self.chunk for i in self.slots])
        outputs = self.decode_pair(anchors, [3, 3], ())
        for i in self.slots:
            token = self.greedy(i, outputs[i][-1:], 'decode')
            if self.single_mtp:
                self.decode_one(i, token, 3, ())
            self.reset(i)
        for dev in self.devices:
            dev.synchronize()
