"""Single-device Torch draft for the experimental MLC DFlash2 harness.

Use FP16 projection operands and K/V on Volta, but FP32 normalization,
residuals, attention scores, and selector scores. This does not compile an
MLC model or provide a serving engine mode. The inherited ``propose`` and
``greedy_round`` accept the same NumPy target embedding/head callbacks as the
oracle; taps and callbacks cross the host boundary in the current MLC adapter.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import DFlash2Checkpoint
from .reference import DFlash2Reference, _check_anchor


def _convolve(values, group_deltas, base, group_size):
    """Per-position dynamic grouped convolution, with no cross-block history."""
    out = torch.zeros_like(values)
    for tap in range(min(len(values), len(base))):
        delta = group_deltas[tap:, tap, :, None].expand(-1, -1, group_size)
        coeff = base[tap] + delta.reshape(len(delta), values.shape[-1])
        out[tap:] += coeff * values[: len(values) - tap]
    return out


def _stable_topk(logits, k):
    """Descending score, then ascending token id, without a full stable sort.

    Map float32 bits to an increasing signed integer, and append the reverse
    vocabulary index as a tie-breaker. Canonicalize ±0 to the same bit pattern.
    Caller rejects NaN/+inf and insufficient finite candidates.
    """
    vocab = logits.shape[-1]
    bits = torch.where(logits == 0, 0.0, logits).contiguous().view(torch.int32)
    score_key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    ids = torch.arange(vocab, dtype=torch.int64, device=logits.device)
    key = score_key.to(torch.int64) * vocab + (vocab - 1 - ids)
    selected = torch.topk(key, k, dim=-1, sorted=True).indices
    return selected, torch.gather(logits, -1, selected)


@dataclass(frozen=True)
class TorchDraftPrefix:
    """Device-resident committed K/V suffix; treat its tensors as read-only."""

    length: int
    key: Tuple[torch.Tensor, ...]
    value: Tuple[torch.Tensor, ...]


class DFlash2Torch(DFlash2Reference):
    """Load the BF16 export once and run the draft on one CUDA device.

    CPU/float32 mode is available for lightweight fixtures. CUDA/float16 uses
    ``torch.mm(out_dtype=torch.float32)`` (verified with Torch 2.8/cu128/sm70),
    avoiding BF16 instructions and avoiding FP16 truncation of GEMM results.
    No global Torch flags or device configuration are changed.
    """

    @torch.inference_mode()
    def __init__(self, weights: DFlash2Checkpoint, device="cuda:0", dtype=torch.float16):
        super().__init__(weights)
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("DFlash2 Torch backend supports CPU or CUDA only")
        if dtype not in (torch.float16, torch.float32):
            raise ValueError("DFlash2 Torch backend supports FP16 or FP32 only")
        if self.device.type == "cpu":
            if dtype != torch.float32:
                raise ValueError("CPU DFlash2 Torch backend requires FP32")
            self.device = torch.device("cpu")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        self._weights = {}
        for name in weights.shapes:
            # Use direct BF16 -> storage conversion for the large weights; each
            # tensor is copied from the read-only map before Torch wraps its bits.
            use_fp32 = name.endswith(("norm.weight", ".base_kernel"))
            storage = torch.float32 if use_fp32 else self.dtype
            raw = torch.from_numpy(np.array(weights.bf16_bits(name), dtype=np.uint16, copy=True))
            self._weights[name] = raw.view(torch.bfloat16).to(device=self.device, dtype=storage)
        dim = self.config.head_dim
        fractions = torch.arange(0, dim, 2, device=self.device, dtype=torch.float64) / dim
        self._inv_freq = self.config.rope_theta ** (-fractions)

    @torch.inference_mode()
    def empty_prefix(self) -> TorchDraftPrefix:
        c = self.config
        empty = torch.empty((0, c.num_key_value_heads, c.head_dim), device=self.device, dtype=self.dtype)
        layers = (empty,) * c.num_hidden_layers
        return TorchDraftPrefix(0, layers, layers)

    def _validate_prefix(self, prefix):
        c = self.config
        if not isinstance(prefix, TorchDraftPrefix) or not 0 <= prefix.length <= c.max_position_embeddings:
            raise ValueError("Invalid DFlash2 Torch prefix")
        shape = (min(prefix.length, c.sliding_window), c.num_key_value_heads, c.head_dim)
        if (
            len(prefix.key) != c.num_hidden_layers
            or len(prefix.value) != c.num_hidden_layers
            or any(t.shape != shape or t.dtype != self.dtype or t.device != self.device for t in (*prefix.key, *prefix.value))
        ):
            raise ValueError("Draft prefix K/V does not match configured shape, device, or dtype")

    def _float_tensor(self, value):
        if not isinstance(value, torch.Tensor):
            value = torch.from_numpy(np.array(value, copy=True, order="C"))
        return value.to(device=self.device, dtype=torch.float32)

    def _norm(self, values, name):
        rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return values * rms * self._weights[name]

    def _project(self, values, name):
        weight = self._weights[name + ".weight"]
        if self.dtype == torch.float32:
            return F.linear(values, weight)
        return torch.mm(values.to(self.dtype), weight.t(), out_dtype=torch.float32)

    def _rope(self, values, angle):
        cosine, sine = angle
        a, b = values.chunk(2, dim=-1)
        return torch.cat((a * cosine - b * sine, b * cosine + a * sine), dim=-1)

    def _angles(self, positions):
        phase = positions.to(torch.float64)[:, None] * self._inv_freq[None, :]
        return phase.cos().float()[:, None], phase.sin().float()[:, None]

    def _keys_values(self, values, name, angle):
        c = self.config
        shape = (len(values), c.num_key_value_heads, c.head_dim)
        key = self._project(values, name + "k_proj").reshape(shape)
        key = self._rope(self._norm(key, name + "k_norm.weight"), angle)
        value = self._project(values, name + "v_proj").reshape(shape)
        return key.to(self.dtype), value.to(self.dtype)

    @torch.inference_mode()
    def ingest(self, prefix: TorchDraftPrefix, taps):
        """Append HC-mixed target taps and retain a bounded K/V window on device."""
        self._validate_prefix(prefix)
        c = self.config
        if set(taps) != set(c.capture_layers):
            raise ValueError("Tap ids do not match the DFlash2 capture layers")
        shapes = tuple(tuple(taps[layer].shape) for layer in c.capture_layers)
        if len(shapes[0]) != 2 or shapes[0][1] != c.hidden_size or any(s != shapes[0] for s in shapes):
            raise ValueError("Target taps must have consistent [N,H] shapes")
        count = shapes[0][0]
        end = prefix.length + count
        if end > c.max_position_embeddings:
            raise ValueError("Target taps exceed draft max_position_embeddings")
        if not count:
            return prefix
        # Validate all input rows, then only transfer the rows that can be used.
        ordered = []
        first_new = max(0, count - c.sliding_window)
        for layer in c.capture_layers:
            tap = taps[layer]
            finite = torch.isfinite(tap).all() if torch.is_tensor(tap) else np.isfinite(tap).all()
            if not finite:
                raise ValueError(f"Target tap {layer} contains non-finite values")
            ordered.append(self._float_tensor(tap[first_new:]))
        context = self._norm(self._project(torch.cat(ordered, dim=-1), "fc"), "hidden_norm.weight")
        pos = torch.arange(prefix.length + first_new, end, device=self.device)
        angle = self._angles(pos)
        old_rows = c.sliding_window - len(pos)
        keys, values, finite = [], [], []
        for layer in range(c.num_hidden_layers):
            key, value = self._keys_values(context, f"layers.{layer}.self_attn.", angle)
            finite.extend((torch.isfinite(key).all(), torch.isfinite(value).all()))
            if old_rows:
                key = torch.cat((prefix.key[layer][-old_rows:], key), dim=0)
                value = torch.cat((prefix.value[layer][-old_rows:], value), dim=0)
            keys.append(key)
            values.append(value)
        if not torch.stack(finite).all().item():
            raise ValueError("Non-finite draft context K/V projection")
        return TorchDraftPrefix(end, tuple(keys), tuple(values))

    def _conv_prepare(self, values, name):
        c = self.config
        groups = c.hidden_size // c.conv_group_size
        delta = self._project(values, name + ".kernel_projection")
        delta = delta.reshape(len(values), 2, c.conv_kernel_size, groups)
        base = self._weights[name + ".base_kernel"]
        return _convolve(values, delta[:, 0], base[0], c.conv_group_size), delta[:, 1], base[1]

    def _attention(self, values, layer, prefix, angle, mask):
        c = self.config
        name = f"layers.{layer}.self_attn."
        count = len(values)
        q = self._project(values, name + "q_proj").reshape(count, c.num_attention_heads, c.head_dim)
        q = self._rope(self._norm(q, name + "q_norm.weight"), angle)
        k, v = self._keys_values(values, name, angle)
        # Batch one GEMM per K/V head; flatten its GQA query heads and positions.
        q = q.transpose(0, 1).reshape(c.num_key_value_heads, -1, c.head_dim)
        keys = torch.cat((prefix.key[layer], k)).transpose(0, 1).float()
        vals = torch.cat((prefix.value[layer], v)).transpose(0, 1).float()
        scores = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(c.head_dim)
        scores = scores.reshape(c.num_key_value_heads, -1, count, keys.shape[1])
        probs = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        out = torch.bmm(probs.flatten(1, 2), vals)
        out = out.reshape(c.num_attention_heads, count, c.head_dim).transpose(0, 1)
        return self._project(out.reshape(count, -1), name + "o_proj")

    @torch.inference_mode()
    def noise_hidden(self, prefix: TorchDraftPrefix, input_embeddings):
        """Return float32 hidden activations on the draft device, without mutating K/V."""
        self._validate_prefix(prefix)
        c = self.config
        hidden = self._float_tensor(input_embeddings)
        if hidden.ndim != 2 or hidden.shape[1] != c.hidden_size or not 2 <= len(hidden) <= c.block_size:
            raise ValueError("Expected [anchor + proposal slots,H] target embeddings")
        end = prefix.length + len(hidden)
        if end > c.max_position_embeddings:
            raise ValueError("Draft block exceeds max_position_embeddings")
        pos = torch.arange(prefix.length, end, device=self.device)
        all_pos = torch.arange(max(0, prefix.length - c.sliding_window), end, device=self.device)
        delta = pos[:, None] - all_pos[None, :]
        mask = (delta >= 0) & (delta < c.sliding_window)
        angle = self._angles(pos)
        for layer in range(c.num_hidden_layers):
            name = f"layers.{layer}."
            values = self._norm(hidden, name + "input_layernorm.weight")
            values, coeff, base = self._conv_prepare(values, name + "attention_conv")
            out = self._attention(values, layer, prefix, angle, mask)
            hidden = hidden + _convolve(out, coeff, base, c.conv_group_size)
            values = self._norm(hidden, name + "post_attention_layernorm.weight")
            values, coeff, base = self._conv_prepare(values, name + "mlp_conv")
            gate = F.silu(self._project(values, name + "mlp.gate_proj"))
            up = self._project(values, name + "mlp.up_proj")
            out = self._project(gate * up, name + "mlp.down_proj")
            hidden = hidden + _convolve(out, coeff, base, c.conv_group_size)
        return self._norm(hidden, "norm.weight")

    @torch.inference_mode()
    def select(self, anchor, hidden, target_logits):
        """Greedy selector on device; call the reference-compatible CPU LM head adapter."""
        c = self.config
        _check_anchor(anchor, c.vocab_size)
        hidden = self._float_tensor(hidden)
        if hidden.ndim != 2 or hidden.shape[1] != c.hidden_size or not 2 <= len(hidden) <= c.block_size:
            raise ValueError("Expected [anchor + proposal slots,H] draft hidden rows")
        proposal = hidden[1:]
        host = proposal.cpu().numpy()
        if not np.isfinite(host).all():
            raise ValueError("Non-finite DFlash2 hidden activations")
        logits = self._float_tensor(target_logits(host))
        if logits.shape != (len(proposal), c.vocab_size):
            raise ValueError("Expected target logits [proposal slots,vocab]")
        candidates, unary = _stable_topk(logits, c.selector_top_k)
        valid_logits = ~(torch.isnan(logits) | torch.isposinf(logits)).any() & torch.isfinite(unary).all()
        unary = unary * c.output_multiplier
        if c.final_logit_softcapping is not None:
            cap = c.final_logit_softcapping
            unary = cap * torch.tanh(unary / cap)
        gate = self._project(proposal, "candidate_selector.hidden_projection")
        lhs = self._weights["candidate_selector.predecessor_codebook"]
        rhs = self._weights["candidate_selector.successor_codebook"][candidates].float()
        first = unary[0] + rhs[0] @ (lhs[anchor].float() * gate[0])
        rest = torch.bmm(lhs[candidates[:-1]].float() * gate[1:, None], rhs[1:].transpose(1, 2))
        scores = unary[1:, None, :] + rest
        # Scores at each proposal position: [previous candidate, current candidate].
        # Construct index maps in parallel, then walk indices with no host sync per slot.
        path = [first.argmax().reshape(1)]
        for edges in scores.argmax(dim=-1).unbind():
            path.append(edges.gather(0, path[-1]))
        chosen = candidates.gather(1, torch.stack(path)).flatten()
        valid = valid_logits & torch.isfinite(first).all() & torch.isfinite(scores).all()
        output = torch.cat((chosen, valid.to(chosen.dtype).reshape(1))).cpu().tolist()
        if not output[-1]:
            raise ValueError("Non-finite DFlash2 selector scores or invalid LM head logits")
        return tuple(output[:-1])
