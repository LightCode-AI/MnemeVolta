"""Greedy single-sequence DFlash2 verification and full-state replay contract."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class VerificationRows:
    """Target logits [B,V] and B-row draft taps, both aligned to the appended block."""

    logits: np.ndarray
    taps: Mapping[int, np.ndarray]


class ReplayTarget(Protocol):
    """The *whole* mutable target state is in scope, not merely KV tensor lengths.

    Includes KV contents/page mappings, every GDN and PLE state, QSA keys/index
    metadata, absolute position and optional host-side logic. An immutable
    checkpoint must be restorable even if append overwrote/evicted old state.
    Only plain greedy decoding is modeled; no sampling, grammar or penalties.
    """

    def snapshot(self) -> Any:
        """Take a stable checkpoint of the current committed prefix."""

    def restore(self, checkpoint: Any) -> None:
        """Restore the checkpoint for this sequence, repeatedly if needed."""

    def append(self, tokens: Tuple[int, ...]) -> VerificationRows:
        """Causally process exactly these tokens and return post-token output rows."""


@dataclass(frozen=True)
class VerificationResult:
    """Separate target state commitment, emitted tokens, and next pending anchor."""

    accepted_proposals: int
    target_tokens: Tuple[int, ...]  # old anchor + accepted proposals, now processed
    emitted_tokens: Tuple[int, ...]  # accepted proposals + bonus (old anchor already emitted)
    next_anchor: Optional[int]  # bonus, not yet processed; None on EOS
    stopped: bool
    taps: Mapping[int, np.ndarray]  # target_tokens only; safe to ingest into draft KV


def _validate_rows(rows, count, vocab_size, capture_layers, hidden_size):
    logits = np.asarray(rows.logits)
    if logits.shape != (count, vocab_size) or not np.issubdtype(logits.dtype, np.floating):
        raise ValueError(f"Target returned invalid logits; expected [{count},{vocab_size}]")
    if np.any(np.isnan(logits) | np.isposinf(logits)) or not np.all(np.isfinite(logits).any(axis=1)):
        raise ValueError("Target logits contain NaN, +inf, or a row without a finite token")
    if set(rows.taps) != set(capture_layers):
        raise ValueError("Target returned unexpected tap layer ids")
    for layer in capture_layers:
        tap = np.asarray(rows.taps[layer])
        if tap.shape != (count, hidden_size) or not np.all(np.isfinite(tap)):
            raise ValueError(f"Target tap {layer} must be finite and have shape [{count},{hidden_size}]")
    return logits.argmax(axis=1)


def verify_greedy(  # pylint: disable=too-many-arguments,too-many-locals
    target: ReplayTarget,
    anchor: int,
    proposals: Sequence[int],
    *,
    vocab_size: int,
    block_size: int,
    capture_layers: Tuple[int, ...],
    hidden_size: int,
    eos_ids: Sequence[int] = (),
    prepare_publish: Optional[Callable[[VerificationResult], None]] = None,
) -> VerificationResult:
    """Verify ``(pending anchor, *proposals)`` and retain only its accepted input prefix.

    Logits row j predicts the token *after* input slot j. At first mismatch j,
    process anchor + j accepted proposals, emit them (except old anchor), then
    emit the mismatch replacement as the next unprocessed anchor. For full
    accept, the last logits row supplies the bonus. EOS terminates without
    processing any later tokens. An already emitted EOS cannot be an anchor.

    Partial accept uses full restore and single-token replay (a correctness
    oracle, not a speed path). Greedy choices must agree with batch verification;
    actual state/tap parity must also be tested on each real target backend.
    A caller may prepare immutable draft state via ``prepare_publish`` before
    publishing tokens; if it raises, the target is also restored.
    """
    proposals = tuple(proposals)
    block = (anchor, *proposals)
    if not 1 <= len(block) <= block_size:
        raise ValueError("Verify block exceeds configured block size")
    eos = frozenset(eos_ids)
    for token in (*block, *eos):
        if isinstance(token, (bool, np.bool_)) or not isinstance(token, Integral) or not 0 <= token < vocab_size:
            raise ValueError(f"Invalid target token id: {token!r}")
    if anchor in eos:
        raise ValueError("An already emitted EOS cannot be a new verify anchor")

    checkpoint = target.snapshot()
    try:
        full_rows = target.append(block)
        full_predictions = _validate_rows(full_rows, len(block), vocab_size, capture_layers, hidden_size)
        accepted = 0
        for token, prediction in zip(proposals, full_predictions):
            if token != prediction:
                break
            accepted += 1
            if token in eos:
                break
        keep = accepted + 1
        accepted_eos = block[keep - 1] in eos
        bonus = None if accepted_eos else int(full_predictions[accepted])
        target_tokens = block[:keep]
        if keep < len(block):
            target.restore(checkpoint)
            replay_taps = {layer: [] for layer in capture_layers}
            for i, token in enumerate(target_tokens):
                row = target.append((token,))
                prediction = _validate_rows(row, 1, vocab_size, capture_layers, hidden_size)
                if prediction[0] != full_predictions[i]:
                    raise ValueError(f"Block vs serial target greedy mismatch at verification row {i}")
                for layer in capture_layers:
                    replay_taps[layer].append(np.array(row.taps[layer], copy=True))
            taps = {layer: np.concatenate(chunks, axis=0) for layer, chunks in replay_taps.items()}
        else:
            taps = {layer: np.array(full_rows.taps[layer], copy=True) for layer in capture_layers}
        stopped = accepted_eos or bonus in eos
        emitted = proposals[:accepted] + (() if bonus is None else (bonus,))
        result = VerificationResult(
            accepted, target_tokens, emitted, None if stopped else bonus, stopped, taps
        )
        if prepare_publish is not None:
            prepare_publish(result)
        return result
    except BaseException:
        target.restore(checkpoint)
        raise
