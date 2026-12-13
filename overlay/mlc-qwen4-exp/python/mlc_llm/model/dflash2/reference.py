"""Single-sequence NumPy oracle for a causal GQA DFlash2 draft.

Use this to compare a future Relax implementation, not as a serving backend.
The oracle uses float32 accumulation/activations and does not emulate BF16
rounding after every operator. The target supplies its embedding and LM head.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

from .checkpoint import DFlash2Checkpoint
from .verify import ReplayTarget, VerificationResult, verify_greedy

_ArrayOp = Callable[[np.ndarray], np.ndarray]


def _rows(values, shape, name):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite with shape {shape}, got {values.shape}")
    return values


def _rms(values, weight, eps):
    return values * (1 / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + eps)) * weight


def _rotary(values, pos, theta):
    dim = values.shape[-1]
    phase = np.outer(pos, theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim))
    cosine = np.cos(phase).astype(np.float32)[:, None, :]
    sine = np.sin(phase).astype(np.float32)[:, None, :]
    a, b = np.split(values, 2, axis=-1)
    return np.concatenate((a * cosine - b * sine, b * cosine + a * sine), axis=-1)


def _causal_window(query_pos, key_pos, window):
    delta = query_pos[:, None] - key_pos[None, :]
    return (delta >= 0) & (delta < window)


def _check_anchor(anchor, vocab_size):
    if isinstance(anchor, (bool, np.bool_)) or not isinstance(anchor, Integral) or not 0 <= anchor < vocab_size:
        raise ValueError("Anchor is outside the target vocabulary or not an integer")


def _convolve(values, group_deltas, base, group_size):
    # At absolute block slot t, tap k reads t-k; no history crosses a block boundary.
    result = np.zeros_like(values)
    for k in range(min(base.shape[0], len(values))):
        coeff = base[k] + np.repeat(group_deltas[k:, k], group_size, axis=-1)
        result[k:] += coeff * values[: len(values) - k]
    return result


@dataclass(frozen=True)
class DraftPrefix:
    """Committed draft K/V suffix (never K/V computed from the noisy block)."""

    length: int  # Absolute number of processed target tokens, not cache row count.
    key: Tuple[np.ndarray, ...]
    value: Tuple[np.ndarray, ...]


class DFlash2Reference:
    """Compose separate context ingestion, block forward, and selector stages."""

    def __init__(self, weights: DFlash2Checkpoint):
        self.weights = weights
        self.config = weights.config

    def empty_prefix(self) -> DraftPrefix:
        """Start text-only draft context at position zero."""
        c = self.config
        empty = np.zeros((0, c.num_key_value_heads, c.head_dim), dtype=np.float32)
        empty.flags.writeable = False
        layers = (empty,) * c.num_hidden_layers
        return DraftPrefix(0, layers, layers)

    def _norm(self, values, name):
        return _rms(values, self.weights.float32(name), self.config.rms_norm_eps)

    def _project(self, values, name):
        return values @ self.weights.float32(name + ".weight").T

    def _keys_values(self, values, name, pos):
        c = self.config
        shape = (len(values), c.num_key_value_heads, c.head_dim)
        key = self._project(values, name + "k_proj").reshape(shape)
        key = self._norm(key, name + "k_norm.weight")
        value = self._project(values, name + "v_proj").reshape(shape)
        return _rotary(key, pos, c.rope_theta), value

    def ingest(self, prefix: DraftPrefix, taps: Mapping[int, np.ndarray]) -> DraftPrefix:
        """Append contiguous *committed* target feature rows, including during prefill.

        The mapping is keyed by actual capture layer index. Each tensor is [N,H]
        (HC-mixed target attention input), with the same N and absolute ordering.
        """
        c = self.config
        if set(taps) != set(c.capture_layers):
            raise ValueError("Tap ids do not match the DFlash2 capture layers")
        first = np.asarray(taps[c.capture_layers[0]])
        if first.ndim != 2:
            raise ValueError("Expected [N,H] hc_mixed tap tensors")
        count = len(first)
        end = prefix.length + count
        if end > c.max_position_embeddings:
            raise ValueError("Target taps exceed draft max_position_embeddings")
        shape = (count, c.hidden_size)
        ordered = [_rows(taps[layer], shape, f"target tap {layer}") for layer in c.capture_layers]
        if count == 0:
            return prefix
        # Rows older than the window cannot be used again; skip projecting them.
        first_new = max(0, count - c.sliding_window)
        features = np.concatenate([row[first_new:] for row in ordered], axis=-1)
        context = self._norm(self._project(features, "fc"), "hidden_norm.weight")
        pos = np.arange(prefix.length + first_new, end, dtype=np.int64)
        keys, values = [], []
        for layer in range(c.num_hidden_layers):
            key, value = self._keys_values(context, f"layers.{layer}.self_attn.", pos)
            old_rows = max(0, c.sliding_window - len(pos))
            # With old_rows=0, [-0:] would select the entire tensor.
            if old_rows:
                key = np.concatenate((prefix.key[layer][-old_rows:], key), axis=0)
                value = np.concatenate((prefix.value[layer][-old_rows:], value), axis=0)
            key.flags.writeable = value.flags.writeable = False
            keys.append(key)
            values.append(value)
        return DraftPrefix(end, tuple(keys), tuple(values))

    def _conv_prepare(self, values, name):
        c = self.config
        groups = c.hidden_size // c.conv_group_size
        shape = (len(values), 2, c.conv_kernel_size, groups)
        deltas = self._project(values, name + ".kernel_projection").reshape(shape)
        base = self.weights.float32(name + ".base_kernel")
        return _convolve(values, deltas[:, 0], base[0], c.conv_group_size), deltas[:, 1], base[1]

    def _attention(self, values, layer, prefix, pos, mask):
        c = self.config
        name = f"layers.{layer}.self_attn."
        query = self._project(values, name + "q_proj")
        query = query.reshape(len(pos), c.num_attention_heads, c.head_dim)
        query = _rotary(self._norm(query, name + "q_norm.weight"), pos, c.rope_theta)
        key, value = self._keys_values(values, name, pos)
        # Group query heads on the KV-head axis without materializing repeated K/V.
        group = c.num_attention_heads // c.num_key_value_heads
        query = query.reshape(len(pos), c.num_key_value_heads, group, c.head_dim)
        keys = np.concatenate((prefix.key[layer], key), axis=0)
        values = np.concatenate((prefix.value[layer], value), axis=0)
        scores = np.einsum("qhgd,khd->hgqk", query, keys) / np.float32(np.sqrt(c.head_dim))
        scores = np.where(mask[None, None], scores, -np.inf)
        probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out = np.einsum("hgqk,khd->qhgd", probs, values).reshape(len(pos), -1)
        return self._project(out, name + "o_proj")

    def noise_hidden(self, prefix: DraftPrefix, input_embeddings: np.ndarray) -> np.ndarray:
        """Forward H-wide target embeddings [anchor, MASK, ..., MASK] for one block."""
        c = self.config
        embeddings = np.asarray(input_embeddings)
        if embeddings.ndim != 2 or not 2 <= len(embeddings) <= c.block_size:
            raise ValueError("Draft block must contain an anchor and at least one proposal slot")
        width = len(embeddings)
        hidden = _rows(embeddings, (width, c.hidden_size), "target input embeddings")
        end = prefix.length + width
        if end > c.max_position_embeddings:
            raise ValueError("Draft block exceeds max_position_embeddings")
        pos = np.arange(prefix.length, end, dtype=np.int64)
        key_pos = np.arange(max(0, prefix.length - c.sliding_window), end, dtype=np.int64)
        mask = _causal_window(pos, key_pos, c.sliding_window)
        for layer in range(c.num_hidden_layers):
            name = f"layers.{layer}."
            values = self._norm(hidden, name + "input_layernorm.weight")
            values, delta, base = self._conv_prepare(values, name + "attention_conv")
            values = self._attention(values, layer, prefix, pos, mask)
            hidden = hidden + _convolve(values, delta, base, c.conv_group_size)
            values = self._norm(hidden, name + "post_attention_layernorm.weight")
            values, delta, base = self._conv_prepare(values, name + "mlp_conv")
            gate = self._project(values, name + "mlp.gate_proj")
            # Stable SiLU = x * sigmoid(x).
            gate = gate * np.exp(-np.logaddexp(0, -gate))
            values = self._project(gate * self._project(values, name + "mlp.up_proj"), name + "mlp.down_proj")
            hidden = hidden + _convolve(values, delta, base, c.conv_group_size)
        return self._norm(hidden, "norm.weight")

    def select(
        self, anchor: int, hidden: np.ndarray, target_logits: _ArrayOp
    ) -> Tuple[int, ...]:
        """Greedy walk of proposal slots 1: using the borrowed LM head's global top-k."""
        c = self.config
        hidden = np.asarray(hidden, dtype=np.float32)
        if (
            hidden.ndim != 2
            or not 2 <= hidden.shape[0] <= c.block_size
            or hidden.shape[1] != c.hidden_size
            or not np.all(np.isfinite(hidden))
        ):
            raise ValueError("Expected finite [anchor + proposal slots,H] draft hidden rows")
        _check_anchor(anchor, c.vocab_size)
        proposal_hidden = hidden[1:]
        logits = np.asarray(target_logits(proposal_hidden), dtype=np.float32)
        if logits.shape != (len(proposal_hidden), c.vocab_size) or np.any(np.isnan(logits) | np.isposinf(logits)):
            raise ValueError("Expected target logits [proposal slots,vocab] with no NaN or +inf")
        candidates = np.argsort(-logits, axis=-1, kind="stable")[:, : c.selector_top_k]
        unary = np.take_along_axis(logits, candidates, axis=-1)
        if not np.all(np.isfinite(unary)):
            raise ValueError("Target head must provide at least top_k finite logits per proposal")
        unary *= c.output_multiplier
        if c.final_logit_softcapping is not None:
            cap = c.final_logit_softcapping
            unary = cap * np.tanh(unary / cap)
        gate = self._project(proposal_hidden, "candidate_selector.hidden_projection")
        successor = self.weights.float32("candidate_selector.successor_codebook", candidates)
        pred = anchor
        path = []
        for i, ids in enumerate(candidates):
            # In greedy mode only the edge from the actual previous token is needed.
            pc = self.weights.float32("candidate_selector.predecessor_codebook", pred)
            scores = unary[i] + successor[i] @ (pc * gate[i])
            if not np.all(np.isfinite(scores)):
                raise ValueError("Non-finite DFlash2 selector scores")
            pred = int(ids[scores.argmax()])
            path.append(pred)
        return tuple(path)

    def propose(
        self,
        prefix: DraftPrefix,
        anchor: int,
        target_embed: _ArrayOp,
        target_logits: _ArrayOp,
        *,
        num_proposals: Optional[int] = None,
    ) -> Tuple[int, ...]:
        """One noise block forward and greedy proposal selection; no target mutation."""
        c = self.config
        count = c.block_size - 1 if num_proposals is None else num_proposals
        if type(count) is not int or not 1 <= count < c.block_size:
            raise ValueError("num_proposals must be in [1, block_size)")
        _check_anchor(anchor, c.vocab_size)
        ids = np.full(count + 1, c.mask_token_id, dtype=np.int32)
        ids[0] = anchor
        return self.select(anchor, self.noise_hidden(prefix, target_embed(ids)), target_logits)

    def greedy_round(  # pylint: disable=too-many-arguments
        self,
        prefix: DraftPrefix,
        target: ReplayTarget,
        anchor: int,
        target_embed: Optional[_ArrayOp],
        target_logits: Optional[_ArrayOp],
        *,
        num_proposals: Optional[int] = None,
        eos_ids: Sequence[int] = (),
    ) -> Tuple[DraftPrefix, VerificationResult]:
        """Compose one transaction; emit only after receiving the returned prefix.

        Caller's target and draft must start at the same processed position.
        ``num_proposals=0`` performs a one-token target decode (no drafter).
        Cap proposals by the remaining generation/context budget before calling.
        """
        c = self.config
        eos = tuple(eos_ids)
        _check_anchor(anchor, c.vocab_size)
        if anchor in eos:
            raise ValueError("An already emitted EOS cannot be a new verify anchor")
        if prefix.length >= c.max_position_embeddings:
            raise ValueError("No position left to verify the anchor")
        if type(num_proposals) is int and num_proposals == 0:
            proposals = ()
        else:
            if target_embed is None or target_logits is None:
                raise ValueError("Drafting requires the target embedding and LM head")
            proposals = self.propose(prefix, anchor, target_embed, target_logits, num_proposals=num_proposals)
        next_prefix = prefix

        def prepare_publish(result):
            nonlocal next_prefix
            next_prefix = self.ingest(prefix, result.taps)

        result = verify_greedy(
            target, anchor, proposals, vocab_size=c.vocab_size, block_size=c.block_size,
            capture_layers=c.capture_layers, hidden_size=c.hidden_size, eos_ids=eos,
            prepare_publish=prepare_publish,
        )
        return next_prefix, result
