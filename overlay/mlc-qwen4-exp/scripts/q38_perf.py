# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM70 TP2 execution profile. One model per worker process."""

from array import array
import struct

from q38_tp import TPTarget
from q38_model import PAIR_CONTEXTS


class SuffixDraft:
    """Request-local prompt lookup. Never consult future or unverified output."""

    def __init__(self):
        self.data = bytearray()
        self.cooldown = 0
        self.misses = 0
        self._next = None

    def extend(self, ids):
        self.data.extend(array('I', ids).tobytes())

    def propose(self, token):
        n = len(self.data)
        anchor = struct.pack('=I', token)
        # After four confirmed rows, prefer continuing the same source over
        # jumping to a later, locally identical fragment (e.g. a repeated loop).
        at, self._next = self._next, None
        if at is not None and at + 16 <= n and self.data[at:at + 4] == anchor:
            self._next = at + 16
            return list(struct.unpack_from('=3I', self.data, at + 4))
        cooling = self.cooldown > 0
        if cooling:
            self.cooldown -= 1
        # Look up including the current (not yet consumed) anchor. Require all
        # three proposed successors to exist in the committed prefix.
        for size in ((24, 16) if cooling else (24, 16, 12, 8, 6)):
            if n < (size + 3) * 4:
                continue
            tail = self.data[-4 * (size - 1):] + anchor
            at = self.data.rfind(tail, 0, n - 12)
            while at >= 0 and at % 4:
                at = self.data.rfind(tail, 0, at + len(tail) - 1)
            if at >= 0:
                successors = self.data[at + len(tail):at + len(tail) + 12]
                # A short recurring suffix with inconsistent successors is
                # particularly expensive to verify. Avoid guessing at a fork.
                if size < 8:
                    other = self.data.rfind(tail, 0, at + len(tail) - 1)
                    if other < 0 or other % 4 or self.data[other + len(tail):other + len(tail) + 12] != successors:
                        return None
                self._next = at + len(tail) + 12
                return list(struct.unpack('=3I', successors))
        return None

    def feedback(self, count):
        if count != 4:
            self._next = None
        if count <= 2:
            self.misses = min(4, self.misses + 1)
            self.cooldown = 4 << self.misses
        elif count == 4:
            self.misses = self.cooldown = 0


def verified_prefix(inputs, guesses, eos):
    """Keep model predictions through the first mismatch, or through EOS."""
    if len(inputs) != 4 or len(guesses) != 4:
        raise ValueError('A verifier batch must have exactly four rows')
    for i in range(4):
        if guesses[i] in eos or i == 3 or guesses[i] != inputs[i + 1]:
            return guesses[:i + 1]


class AcceleratedTP(TPTarget):
    """Pipelined prefill plus one-row graph. Optional four-row text verifier."""

    prefill_reuse = True

    def __init__(self, tensors, *, context, lookahead=False):
        import cupy as cp
        import q38_attn
        import q38_dyn
        import q38_graph
        import q38_quant
        import q38_vector

        if context not in (*PAIR_CONTEXTS, 65536):
            raise ValueError('Unsupported accelerated FP16 context')
        if cp.cuda.runtime.getDeviceCount() != 2 or any(cp.cuda.Device(i).compute_capability != '70'
                                                       for i in range(2)):
            raise RuntimeError('The accelerated profile requires two visible SM70 GPUs')
        q38_quant.FAST_PP = q38_quant.VECTOR = True
        q38_attn.FAST_GDN = q38_attn.BULK_GQA = True
        q38_dyn.SHARE_KV = True
        q38_graph.COMPACT = True
        q38_vector.DP4A = False
        super().__init__(tensors, context=context, kv='fp16', chunk=2048, graph=True,
                         tile=512, fused=True, half_link=True)
        self.lookahead = lookahead
        self._draft = SuffixDraft() if lookahead else None
        self.verifier = None
        self.verify_calls = self.verified_tokens = 0

    def reset(self, slot):
        super().reset(slot)
        if self.lookahead:
            self._draft = SuffixDraft()
        self.verify_calls = self.verified_tokens = 0

    def greedy(self, slot, ids, mode):
        token = super().greedy(slot, ids, mode)
        if self.lookahead and self.image is None:
            self._draft.extend(ids)
        return token

    def prepare_verifier(self):
        if self.lookahead and self.verifier is None:
            from q38_verify_graph import VerifyGraph
            self.verifier = VerifyGraph(self)

    def decode_many(self, token, remaining, eos):
        if remaining < 1 or not 0 <= token < self.active_vocab:
            raise ValueError('Expected an active token and positive decode budget')
        if not self.lookahead or self.image is not None or remaining < 4 or self.position + 4 > self.context:
            return [self.greedy(0, [token], 'decode')]
        proposal = self._draft.propose(token)
        if proposal is None:
            return [self.greedy(0, [token], 'decode')]
        ids = [token, *proposal]
        self.prepare_verifier()
        with self.devices[0]:
            x, _ = self._embed(ids)
            outputs = self.verifier.step(x, self.position)
        accepted = verified_prefix(ids, outputs, eos)
        count = len(accepted)
        self.verifier.commit(count)
        self.position += count
        self._draft.extend(ids[:count])
        self.verify_calls += 1
        self.verified_tokens += count
        self._draft.feedback(count)
        return accepted
