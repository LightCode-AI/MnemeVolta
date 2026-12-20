# Modified for Qwen4 Volta: native GGUF and SM70 TP2 integration. See NOTICE.
"""
Qwen4-MoE (Qwen/Qwen4-35B-A3B) text backbone.

Same skeleton as Qwen3.6-35B-A3B — 40 layers, 3:1 GatedDeltaNet : attention, 256 routed
experts top-8 + 1 shared — so the validated pieces are reused from `qwen35` / `qwen3_5_moe`:
GDN (with its tuned kernels), gated GQA attention, the MoE block. What Qwen4 adds:

* **Hyper-connections ("gated residual").** The residual stream is `hc_count`=4 parallel
  copies of `hidden_size` — shape `(b, s, 4*H)`, stream-major. Every block reads a learned
  mix of the four (`Qwen4GatedResidual`) and writes back into each with a learned per-stream
  injection weight. No per-layer RMSNorm; the final norm is a mixer of the same kind.
* **PLE with n-gram embeddings** at one layer (`ple_layer_ids`, 1-based: layer index 1 on the
  35B). Bigram/trigram ids are hashed into a ~160M x 128 table (20B params) and gated into
  every stream, followed by a dilated depthwise conv. It needs the *raw token ids* inside the
  forward — the reason every entry point here takes `input_ids` as well as embeddings — and
  two new recurrent states: the previous `ngram_size - 1` token ids, and the conv history.
  A token reads 16 rows of the table, so with `ngram_table_on_disk` it is not a parameter at
  all: it stays in a file and the rows are fetched on the host (`qwen4_ngram_table.py`).
* **QSA (sparse attention).** The Volta long-cache path passes the indexer's projections to
  the native attention operator. It selects up to 512 complete groups of four positions plus
  the incomplete tail. The short-context fallback uses dense causal attention instead.
* The GDN output gate is `sigmoid(z)` (`output_gate_type`), not SiLU.

PLE's states live in the RNNState of the linear layer that hosts it, as state ids 2 and 3.
RNNState allocates every state id on every layer, so the other GDN layers carry unused PLE
slots (~7% extra RNN-state memory on the 35B); a per-layer RNNState would remove that.

TP2 shards attention and GDN by whole heads and experts by intermediate channels. The native
vocabulary-sharded build also splits the token embedding and LM head by rows. PLE fetches
only the requested rows from the same host table on each worker; it is not a GPU parameter.
"""

import dataclasses
import math
import os
from typing import Any, Dict, List, Optional, Tuple  # noqa: UP035

import numpy as np
from tvm import relax as R
from tvm import te, tirx
from tvm import s_tir as tvm_s_tir
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import Tensor, op
from tvm.relax.frontend.nn.core import Object

from mlc_llm import op as op_ext
from mlc_llm.model.qwen3_5_moe.qwen3_5_moe_model import (
    Qwen35MoEConfig,
    Qwen35MoESparseMoeBlock,
)
from mlc_llm.model.qwen35.qwen35_model import (
    Qwen35Attention,
    Qwen35Embedding,
    Qwen35GatedDeltaNet,
    _hoist_gdn_state_io,
)
from mlc_llm.nn import PagedKVCache, RopeMode
from mlc_llm.nn.rnn_state import RNNState
from mlc_llm.support import logging
from mlc_llm.support import tensor_parallel as tp

logger = logging.getLogger(__name__)

# RNNState ids. 0/1 are the GDN recurrent and conv states (qwen35); PLE appends two.
PLE_CTX_STATE_ID = 2
PLE_CONV_STATE_ID = 3


@dataclasses.dataclass
class Qwen4MoEConfig(Qwen35MoEConfig):
    """Configuration for Qwen4-MoE (Qwen4-35B-A3B)."""

    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: Optional[List[int]] = None  # noqa: UP006,UP007  (1-based, as in HF)
    ple_embed_dim: int = 0
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: Any = 248044
    # The token the n-gram PLE treats as a segment boundary and seeds its context with: HF's
    # text-config `eos_token_id` (<|endoftext|>). Kept separately because `mlc_llm compile`
    # merges the chat config's top level into `model_config`, and there `eos_token_id` is the
    # generation stop list [<|im_end|>, <|endoftext|>]; taking its first entry silently made
    # <|im_end|> the boundary (reset at every chat turn, wrong context at sequence start).
    ngram_eos_token_id: Optional[int] = None
    # True: the n-gram table is not a model parameter. It stays in a file next to the weights
    # (`qwen4_ngram_table.py` writes it) and the forward fetches the 16 rows a token needs
    # through `vm.builtin.mlc_disk_table_gather`. None: take QWEN4_NGRAM_ON_DISK, default off.
    # gen_config records the resolved value, so compile follows the weights it is given.
    ngram_table_on_disk: Optional[bool] = None
    output_gate_type: str = "sigmoid"
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.ple_layer_ids is None:
            self.ple_layer_ids = []
        if not self.ple_embed_dim:
            self.ple_embed_dim = self.hidden_size
        if self.ngram_eos_token_id is None:
            if isinstance(self.eos_token_id, (list, tuple)):
                raise ValueError(
                    f"eos_token_id is a list ({self.eos_token_id}), so the n-gram boundary token is "
                    "ambiguous: regenerate mlc-chat-config.json with `mlc_llm gen_config` so that "
                    "model_config carries ngram_eos_token_id"
                )
            self.ngram_eos_token_id = int(self.eos_token_id)
        if self.ngram_table_on_disk is None:
            self.ngram_table_on_disk = os.environ.get("QWEN4_NGRAM_ON_DISK", "0") == "1"
        # HF validates layer_types against full_attention_interval; we derive them from the
        # interval (Qwen35Config.layer_types), so cross-check against the checkpoint's list.
        hf_types = self.kwargs.get("layer_types")
        if hf_types is not None:
            derived = self.layer_types()
            norm = ["full_attention" if t in ("full_attention", "indexed_attention") else t for t in hf_types]
            if norm != derived:
                raise ValueError(f"layer_types {hf_types} do not match full_attention_interval")

    def validate_tensor_parallel(self) -> None:
        # Called at model construction, after compile-time overrides have been applied.
        shards = self.tensor_parallel_shards
        if shards == 1:
            return
        if shards != 2:
            raise ValueError("Qwen4-MoE supports tensor_parallel_shards=1 or 2.")
        # TP2 is experimental and only claims the dense QSA parity regime. Keep the
        # original TP1 POC's behavior; it also serves as the long-context QSA-gap probe.
        dense_limit = min(2048, self.indexer_budget)
        limit = 524288 if os.environ.get("QWEN4_VOLTA_LONG_CACHE", "0") == "1" else dense_limit
        if not 0 < self.context_window_size <= limit:
            raise ValueError(
                ("Qwen4-MoE TP2 only supports dense QSA: " if limit == dense_limit else
                 "Qwen4-MoE Volta cache: ") + f"context_window_size must be in [1, {limit}]."
            )
        if self.attention_bias:
            raise ValueError("Qwen4-MoE TP2 requires attention_bias=False.")
        if self.ple_layer_ids and not self.ngram_table_on_disk:
            raise ValueError("Qwen4-MoE TP2 PLE requires ngram_table_on_disk=True (host table).")
        for name in (
            "num_attention_heads",
            "num_key_value_heads",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ):
            size = getattr(self, name)
            if size <= 0 or size % shards:
                raise ValueError(f"Qwen4-MoE TP2 requires positive even {name}, got {size}.")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Qwen4-MoE TP2 requires whole GQA head groups on each worker.")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("Qwen4-MoE TP2 requires whole GDN head groups on each worker.")

    @property
    def eos_id(self) -> int:
        return int(self.ngram_eos_token_id)


# ----------------------------------------------------------------------------------------
# N-gram hashing constants (bit-for-bit the HF construction)
# ----------------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def ngram_layer_multipliers(vocab_size: int, ngram_size: int, ple_index: int, seed: int) -> List[int]:  # noqa: UP006
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_index
    out = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return out


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def ngram_head_tables(config: Qwen4MoEConfig, ple_index: int) -> Tuple[List[int], List[int], int]:  # noqa: UP006
    """(per-head vocab sizes, per-head row offsets, padded total rows)."""
    n_heads = (config.ngram_size - 1) * config.heads_per_ngram
    sizes, offsets, total = [], [], 0
    # Primes are found sequentially: head h of PLE layer p is the (p*n_heads + h + 1)-th prime
    # after base-1. Walk once instead of restarting per head.
    prime = config.ngram_vocab_size_base - 1
    for _ in range(ple_index * n_heads):
        prime = _find_nth_prime_after(prime, 1)
    for _ in range(n_heads):
        prime = _find_nth_prime_after(prime, 1)
        sizes.append(prime)
        offsets.append(total)
        total += prime
    div = config.make_ngram_vocab_size_divisible_by
    padded = math.ceil(total / div) * div
    return sizes, offsets, padded


# ----------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------


def _group_rms_norm(x: Tensor, weight: Tensor, groups: int, eps: float, name: str) -> Tensor:
    """HF Qwen4MoeTextRMSNorm with group_size: fp32 norm per group, `* weight` in fp32, cast.

    `weight` already holds (1 + w): the loader folds the +1 in, as for every Qwen RMSNorm.

    Computed on a `(..., groups, gsize)` view reducing over the last axis: that is the plain
    rms-norm shape dlight's reduction rules schedule. Indexing the flat `(..., width)` axis with
    `c // gsize` instead is the same arithmetic but falls back to a naive schedule — 366 us per
    call at decode, 30 ms per 35B token (84 calls).
    """
    *lead, width = x.shape
    gsize = width // groups
    if len(lead) == 2 and not all(isinstance(d, int) for d in lead) and gsize % 32 == 0:
        return _group_rms_norm_chunk(x, weight, groups, eps, name)
    xg = op.reshape(x, (*lead, groups, gsize))
    wg = op.reshape(weight, (groups, gsize))

    def compute(x: te.Tensor, w: te.Tensor):
        *outer, _, _ = x.shape
        r = te.reduce_axis((0, gsize), name="r")
        ssum = te.compute(
            (*outer, groups),
            lambda *i: te.sum(
                x[(*i, r)].astype("float32") * x[(*i, r)].astype("float32"), axis=r
            ),
            name="ssum",
        )

        def out(*idx):
            *o, g, j = idx
            ms = ssum[(*o, g)] / tirx.const(gsize, "float32")
            inv = tirx.const(1.0, "float32") / tirx.sqrt(ms + tirx.const(eps, "float32"))
            return (x[idx].astype("float32") * inv * w[g, j].astype("float32")).astype(x.dtype)

        return te.compute(x.shape, out, name="group_rms_norm")

    y = op.tensor_expr_op(compute, name, [xg, wg])
    return op.reshape(y, (*lead, width))


def _group_ssq_func(dtype: str, groups: int, gsize: int):
    """Scheduled TIR: ssq[b, t, g] = sum_r x[b, t, g, r]^2 in fp32, for a symbolic (b, t).

    One CTA per token, one warp per group, each lane summing `gsize / 32` elements 32 apart
    (so a warp reads 64 contiguous bytes per step), lanes combined by cross-thread reduction.
    """
    b = te.var("b", "int64")
    t = te.var("t", "int64")
    x = te.placeholder((b, t, groups, gsize), dtype, name="x")
    r = te.reduce_axis((0, gsize), name="r")
    ssq = te.compute(
        (b, t, groups),
        lambda i, j, g: te.sum(x[i, j, g, r].astype("float32") * x[i, j, g, r].astype("float32"), axis=r),
        name="group_ssq",
    )
    func = te.create_prim_func([x, ssq]).without_attr("global_symbol")
    sch = tvm_s_tir.Schedule(func)
    blk = sch.get_sblock("group_ssq")
    i, j, g, r_l = sch.get_loops(blk)
    ro, ri = sch.split(r_l, [None, 32])
    sch.reorder(i, j, g, ri, ro)
    sch.bind(sch.fuse(i, j), "blockIdx.x")
    sch.bind(g, "threadIdx.y")
    sch.bind(ri, "threadIdx.x")
    return sch.mod["main"].with_attrs({"tirx.is_scheduled": 1, "tirx.noalias": True})


def _group_rms_norm_chunk(x: Tensor, weight: Tensor, groups: int, eps: float, name: str) -> Tensor:
    """`_group_rms_norm` for a prefill chunk (b, s, width), as three kernels: sum of squares
    per group (`_group_ssq_func`), 1/rms per group, then one elementwise scaling pass.

    dlight's reduction rule gives each group its own 1024-thread CTA and a 10-level
    cross-thread reduction: 247 us per call on a 512-token chunk, 84 calls. Same arithmetic.
    """
    b, s, width = x.shape
    gsize = width // groups
    ssq = op.tensor_ir_op(
        _group_ssq_func(x.dtype, groups, gsize),
        "group_ssq",
        [op.reshape(x, (b, s, groups, gsize))],
        Tensor.placeholder([b, s, groups], "float32"),
    )

    def inv_rms(q: te.Tensor):
        return te.compute(
            q.shape,
            lambda *i: tirx.const(1.0, "float32")
            / tirx.sqrt(q[i] / tirx.const(gsize, "float32") + tirx.const(eps, "float32")),
            name="group_inv_rms",
        )

    # opaque: fused into the scaling pass the sqrt and divide would run once per element
    inv = op.tensor_expr_op(inv_rms, "group_inv_rms", [ssq], attrs={"op_pattern": 8})

    def scale(x: te.Tensor, inv: te.Tensor, w: te.Tensor):
        def out(i, t, k):
            v = x[i, t, k].astype("float32") * inv[i, t, tirx.floordiv(k, gsize)]
            return (v * w[k].astype("float32")).astype(x.dtype)

        return te.compute(x.shape, out, name="group_rms_scale")

    return op.tensor_expr_op(scale, name, [x, inv, weight])


def _proj_epilogue(proj: Tensor, lo: int, n: int, scale: float, kind: str, opaque: bool) -> Tensor:
    """Columns [lo, lo + n) of the fused down|inject projection, `* scale`, then silu
    (`kind="silu"`) or `2 * sigmoid` (`kind="inject"`): one kernel, no split copies.

    `opaque` keeps it out of FuseOps: the inject weights feed `_write_back`, and fused into it
    on a prefill chunk the sigmoid would run once per stream element instead of once per stream.
    """
    b, s, _ = proj.shape

    def compute(p: te.Tensor):
        def f(i, t, r):
            v = p[i, t, lo + r] * tirx.const(scale, p.dtype)
            if kind == "silu":
                return v * tirx.sigmoid(v)
            return tirx.sigmoid(v) * tirx.const(2.0, p.dtype)

        return te.compute((b, s, n), f, name=f"hc_{kind}")

    return op.tensor_expr_op(
        compute, f"hc_{kind}", [proj], attrs={"op_pattern": 8} if opaque else None
    )


def _write_back(streams: Tensor, block_out: Tensor, inject: Tensor, hidden: int) -> Tensor:
    """streams[.., c*H + h] + block_out[.., h] * inject[.., c], one elementwise kernel.

    As `reshape * reshape -> reshape -> add` the prefill graph kept the product and the sum as
    two passes over the 4-stream tensor (263 + 315 us per call on a 512-token chunk, 160 calls).
    """

    def compute(st: te.Tensor, y: te.Tensor, inj: te.Tensor):
        def f(i, t, k):
            return st[i, t, k] + y[i, t, tirx.floormod(k, hidden)] * inj[i, t, tirx.floordiv(k, hidden)]

        return te.compute(st.shape, f, name="hc_write_back")

    return op.tensor_expr_op(compute, "hc_write_back", [streams, block_out, inject])


class Qwen4GroupRMSNorm(nn.Module):
    def __init__(self, width: int, groups: int, eps: float):
        self.weight = nn.Parameter((width,))
        self.groups = groups
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return _group_rms_norm(x, self.weight, self.groups, self.eps, "group_rms_norm")


def _mix_streams(w: Tensor, normed: Tensor, hc: int, hidden: int) -> Tensor:
    """mean over the hc streams of w * normed: (b, s, hc*H) x2 -> (b, s, H).

    Written as an explicit hc-term sum (elementwise, fuses with its producers) rather than
    `op.sum` over axis 2 of a (b, s, hc, H) view, which lowered to a strided reduction at
    945 us per call on a 512-token prefill chunk (76 ms per chunk over 81 calls).
    """
    b, s, _ = w.shape

    def compute(wt: te.Tensor, nt: te.Tensor):
        def f(i, t, h):
            acc = wt[i, t, h] * nt[i, t, h]
            for c in range(1, hc):
                acc = acc + wt[i, t, c * hidden + h] * nt[i, t, c * hidden + h]
            return acc * tirx.const(1.0 / hc, w.dtype)

        return te.compute((b, s, hidden), f, name="mix_streams")

    return op.tensor_expr_op(compute, "mix_streams", [w, normed])


class Qwen4GatedResidual(nn.Module):
    """HF Qwen4MoeTextGatedResidual: read a mix of the streams, return the injection weights.

    `input_mix_weight_down` (lowrank rows) and `block_inject_weight` (hc rows) both read
    `normed`, so with combine they are one (lowrank + hc)-row linear `input_mix_down_inject`
    (rows concatenated by the loader): at prefill the N=4 inject GEMM alone cost 55 ms per
    512-token chunk on the matmul rule's tiles, and at decode it saves a launch. At decode
    this 8192 -> 260 GEMV depends on dlight's small-N tile for sm_87 (gemv.py, `sm87_small_n`):
    under the default tile it gets 5 CTAs and takes 38 us instead of 12.
    """

    def __init__(self, config: Qwen4MoEConfig, use_combine: bool = True):
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.lowrank = config.hc_lowrank
        self.use_combine = use_combine
        width = self.hc * self.hidden
        self.hc_norm = Qwen4GroupRMSNorm(width, self.hc, config.rms_norm_eps)
        if use_combine:
            self.input_mix_down_inject = nn.Linear(width, self.lowrank + self.hc, bias=False)
        else:
            self.input_mix_weight_down = nn.Linear(width, self.lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(self.lowrank, width, bias=False)

    def forward(self, streams: Tensor):
        b, s, _ = streams.shape
        normed = self.hc_norm(streams)
        inv_hc = 1.0 / self.hc
        decode = isinstance(b, int) and isinstance(s, int)
        down = self.input_mix_down_inject if self.use_combine else self.input_mix_weight_down
        fused_mhc = (decode and 1 <= b <= 128 and s == 1 and self.hc == 4 and self.hidden == 2048
                     and self.lowrank == 256 and hasattr(down, "mhc_down_silu")
                     and os.environ.get("QWEN4_MHC_FUSED_SILU") == "1")
        if fused_mhc:
            act, raw = down.mhc_down_silu(normed, inject=self.use_combine)
            if os.environ.get("QWEN4_PUSH_RESIDUAL") == "1":
                inject = raw  # consumed at the end of the block, not before the TP2 sum
            else:
                inject = None if raw is None else _proj_epilogue(raw, 0, self.hc, inv_hc, "inject", opaque=False)
            if hasattr(self.input_mix_weight_up, "mhc_up_mix") and os.environ.get("QWEN4_MHC_FUSED_UP") == "1":
                return self.input_mix_weight_up.mhc_up_mix(act, normed), inject
            w = op.sigmoid(self.input_mix_weight_up(act))
            return _mix_streams(w, normed, self.hc, self.hidden), inject
        if self.use_combine:
            proj = self.input_mix_down_inject(normed)
            inject = _proj_epilogue(proj, self.lowrank, self.hc, inv_hc, "inject", opaque=not decode)
        else:
            proj, inject = self.input_mix_weight_down(normed), None
        act = _proj_epilogue(proj, 0, self.lowrank, inv_hc, "silu", opaque=False)
        w = op.sigmoid(self.input_mix_weight_up(act))
        mixed = _mix_streams(w, normed, self.hc, self.hidden)
        return mixed, inject

    def write_back(self, streams: Tensor, block_out: Tensor, inject: Tensor) -> Tensor:
        """streams + block_out injected into each stream with its own weight."""
        return _write_back(streams, block_out, inject, self.hidden)


def _ngram_ids_te(config: Qwen4MoEConfig, ple_index: int):
    """TE builder: (input_ids (b,s), ctx (b,n-1)) -> table rows (b, s, n_heads) int32.

    Mirrors Qwen4MoeTextNGramEmbedding: shifted token k of position t is `tok[t-k]` unless an
    EOS occurs in tok[t-k .. t-1], in which case it is EOS. `ctx` holds the previous
    `ngram_size-1` raw token ids of the sequence (EOS before the first token).
    """
    n = config.ngram_size
    ctx_len = n - 1
    hpn = config.heads_per_ngram
    eos = config.eos_id
    mults = ngram_layer_multipliers(config.vocab_size, n, ple_index, config.seed)
    sizes, offsets, _ = ngram_head_tables(config, ple_index)
    n_heads = len(sizes)

    def compute(ids: te.Tensor, ctx: te.Tensor):
        b, s = ids.shape

        def hist(i, p):  # token at history position p (0..ctx_len-1 = ctx, then ids)
            return tirx.if_then_else(p < ctx_len, ctx[i, tirx.min(p, ctx_len - 1)], ids[i, tirx.max(p - ctx_len, 0)])

        def shifted(i, t, k):
            p = t + ctx_len
            if k == 0:
                return hist(i, p)
            blocked = None
            for j in range(1, k):  # tok[t-1..t-k+1] — tok[t-k] itself being EOS gives EOS anyway
                c = hist(i, p - j) == eos
                blocked = c if blocked is None else tirx.Or(blocked, c)
            v = hist(i, p - k)
            if blocked is None:
                return v
            return tirx.if_then_else(blocked, tirx.const(eos, "int32"), v)

        def rows(i, t, h):
            # Unrolled over heads: each head is a different (ngram, prime) pair.
            out = tirx.const(0, "int32")
            for head in range(n_heads - 1, -1, -1):
                ngram = 2 + head // hpn
                mixed = shifted(i, t, 0).astype("int64") * tirx.const(mults[0], "int64")
                for k in range(1, ngram):
                    mixed = tirx.bitwise_xor(
                        mixed, shifted(i, t, k).astype("int64") * tirx.const(mults[k], "int64")
                    )
                row = tirx.floormod(mixed, tirx.const(sizes[head], "int64")) + tirx.const(
                    offsets[head], "int64"
                )
                out = tirx.if_then_else(h == head, row.astype("int32"), out)
            return out

        return te.compute((b, s, n_heads), rows, name="ngram_rows")

    return compute, n_heads


def ngram_mlc_shards(config: Qwen4MoEConfig, padded_rows: int, head_dim: int) -> int:
    """How many MLC params the n-gram table is split into.

    The 35B table is 160M x 128 = 20.5G elements. As one param it cannot be converted (the
    loader would materialise ~82 GB of fp32) and its flat indices overflow int32 in the take
    kernels. Split it into runs of the checkpoint's own `split_ngram_parts` row shards, each
    under 2^30 elements: the smallest divisor of the part count that gets there (32 on the
    35B). `QWEN4_NGRAM_SHARDS` forces a count, so the tiny test model exercises the
    multi-shard lookup too.
    """
    parts = config.split_ngram_parts
    forced = os.environ.get("QWEN4_NGRAM_SHARDS")
    if forced:
        n = int(forced)
        if parts % n:
            raise ValueError(f"QWEN4_NGRAM_SHARDS={n} must divide split_ngram_parts={parts}")
        return n
    for n in range(1, parts + 1):
        if parts % n == 0 and (padded_rows // n) * head_dim <= (1 << 30):
            return n
    return parts


def ngram_disk_table_key(ple_index: int) -> str:
    """Name the runtime knows PLE layer `ple_index`'s on-disk table by (mlc-disk-tables.json)."""
    return f"qwen4_ngram_table_{ple_index}"


class Qwen4NGramEmbedding(nn.Module):
    def __init__(self, config: Qwen4MoEConfig, ple_index: int):
        self.config = config
        self.ple_index = ple_index
        _, _, padded = ngram_head_tables(config, ple_index)
        self.n_heads = (config.ngram_size - 1) * config.heads_per_ngram
        self.head_dim = config.ple_embed_dim // self.n_heads
        self.total_rows = padded
        self.on_disk = bool(config.ngram_table_on_disk)
        if self.on_disk:
            # No parameters: a token reads 16 of the table's 160M rows, so the rows are
            # gathered on the host from a file mapping (cpp/support/disk_table.cc).
            self.num_shards = 0
            return
        if padded % config.split_ngram_parts:
            raise ValueError("n-gram rows must split evenly into split_ngram_parts")
        self.num_shards = ngram_mlc_shards(config, padded, self.head_dim)
        self.shard_rows = padded // self.num_shards
        # Param names `ngram_embedding_shards.{k}.weight`; the loader maps shard k to HF row
        # shards [k*P/n, (k+1)*P/n).
        self.ngram_embedding_shards = nn.ModuleList(
            [nn.Embedding(self.shard_rows, self.head_dim) for _ in range(self.num_shards)]
        )

    def forward(self, input_ids: Tensor, ctx: Tensor, dtype: str) -> Tensor:
        b, s = input_ids.shape
        compute, n_heads = _ngram_ids_te(self.config, self.ple_index)
        rows = op.reshape(op.tensor_expr_op(compute, "ngram_rows", [input_ids, ctx]), (b * s * n_heads,))
        if self.on_disk:
            # The `vm.builtin.` prefix is load-bearing: RewriteCUDAGraph captures any other
            # extern call with static arguments as a kernel launch, and a captured host-side
            # read would replay the rows of the token it was captured on.
            emb = op.extern(
                "vm.builtin.mlc_disk_table_gather",
                [rows, ngram_disk_table_key(self.ple_index)],
                out=Tensor.placeholder((b * s * n_heads, self.head_dim), dtype),
            )
        elif self.num_shards == 1:
            emb = self.ngram_embedding_shards[0](rows)
        else:
            # Masked take per shard: each shard gathers at the clamped local row and only the
            # owning shard's rows survive the mask. 16 rows per token, so the redundant
            # gathers cost nothing measurable.
            emb = None
            for k, table in enumerate(self.ngram_embedding_shards):
                lo = k * self.shard_rows
                part = table(_shard_local_rows(rows, lo, self.shard_rows))
                mask = _shard_mask(rows, lo, lo + self.shard_rows, part.dtype)
                part = part * op.reshape(mask, (b * s * n_heads, 1))
                emb = part if emb is None else emb + part
        return op.reshape(emb, (b, s, n_heads * self.head_dim))


def _shard_local_rows(rows: Tensor, lo: int, n: int) -> Tensor:
    def compute(r: te.Tensor):
        return te.compute(
            r.shape, lambda i: tirx.max(tirx.min(r[i] - lo, n - 1), 0), name="ngram_local_rows"
        )

    return op.tensor_expr_op(compute, "ngram_local_rows", [rows])


def _shard_mask(rows: Tensor, lo: int, hi: int, dtype: str) -> Tensor:
    def compute(r: te.Tensor):
        return te.compute(
            r.shape,
            lambda i: tirx.if_then_else(
                tirx.And(r[i] >= lo, r[i] < hi), tirx.const(1, dtype), tirx.const(0, dtype)
            ),
            name="ngram_shard_mask",
        )

    return op.tensor_expr_op(compute, "ngram_shard_mask", [rows])


def _ctx_after(ids: Tensor, ctx: Tensor, ctx_len: int, per_position: bool) -> Tensor:
    """New n-gram context: the last `ctx_len` ids of concat(ctx, ids).

    per_position=False -> (b, ctx_len); True -> (b, s, ctx_len), the context after each token.
    """

    def compute(ids: te.Tensor, ctx: te.Tensor):
        b, s = ids.shape

        def hist(i, p):
            return tirx.if_then_else(p < ctx_len, ctx[i, tirx.min(p, ctx_len - 1)], ids[i, tirx.max(p - ctx_len, 0)])

        if per_position:
            return te.compute((b, s, ctx_len), lambda i, t, j: hist(i, t + 1 + j), name="ple_ctx_hist")
        return te.compute((b, ctx_len), lambda i, j: hist(i, s + j), name="ple_ctx")

    return op.tensor_expr_op(compute, "ple_ctx_hist" if per_position else "ple_ctx", [ids, ctx])


def _dilated_conv(x: Tensor, state: Tensor, weight: Tensor, kernel: int, dilation: int):
    """Causal depthwise conv with silu, history `state` (b, L, C), L = (kernel-1)*dilation.

    out[t, c] = silu(sum_k w[c, 0, k] * X[t + k*dilation, c]),  X = concat(state, x).
    """
    L = (kernel - 1) * dilation

    def compute(x: te.Tensor, st: te.Tensor, w: te.Tensor):
        b, s, c = x.shape

        def X(i, p, ch):
            return tirx.if_then_else(p < L, st[i, tirx.min(p, L - 1), ch], x[i, tirx.max(p - L, 0), ch])

        def out(i, t, ch):
            # explicit `kernel`-term sum: as a te.sum this became a cross-thread reduction
            # with a CTA per 16 outputs, 7.4 ms on a 512-token chunk
            acc = None
            for k in range(kernel):
                term = X(i, t + k * dilation, ch).astype("float32") * w[ch, 0, k].astype("float32")
                acc = term if acc is None else acc + term
            return (acc / (tirx.const(1.0, "float32") + tirx.exp(-acc))).astype(x.dtype)

        return te.compute((b, s, c), out, name="ple_conv")

    return op.tensor_expr_op(compute, "ple_conv", [x, state, weight])


def _conv_state_after(x: Tensor, state: Tensor, L: int, per_position: bool) -> Tensor:
    def compute(x: te.Tensor, st: te.Tensor):
        b, s, c = x.shape

        def X(i, p, ch):
            return tirx.if_then_else(p < L, st[i, tirx.min(p, L - 1), ch], x[i, tirx.max(p - L, 0), ch])

        if per_position:
            return te.compute((b, s, L, c), lambda i, t, j, ch: X(i, t + 1 + j, ch), name="ple_conv_hist")
        return te.compute((b, L, c), lambda i, j, ch: X(i, s + j, ch), name="ple_conv_state")

    return op.tensor_expr_op(compute, "ple_conv_hist" if per_position else "ple_conv_state", [x, state])


def _ple_gate(key: Tensor, query: Tensor, value: Tensor, hc: int, hidden: int) -> Tensor:
    """gate_c = signed-sqrt(<key_c, query_c> / sqrt(H)); return sigmoid(gate_c) * value per stream.

    Laid out as `(b, s, hc, hidden)` with the dot product over the last axis, for the same
    reason as `_group_rms_norm`: the flat `c * hidden + r` form ran unscheduled (75 ms/prefill).
    """
    b, s, _ = key.shape
    kg = op.reshape(key, (b, s, hc, hidden))
    qg = op.reshape(query, (b, s, hc, hidden))
    vg = op.reshape(value, (b, s, 1, hidden))

    def compute(k: te.Tensor, q: te.Tensor, v: te.Tensor):
        r = te.reduce_axis((0, hidden), name="r")
        dot = te.compute(
            k.shape[:3],
            lambda i, t, c: te.sum(k[i, t, c, r].astype("float32") * q[i, t, c, r].astype("float32"), axis=r),
            name="ple_dot",
        )
        scale = tirx.const(1.0 / math.sqrt(hidden), "float32")

        def out(i, t, c, j):
            g = dot[i, t, c] * scale
            mag = tirx.sqrt(tirx.max(tirx.if_then_else(g < 0, -g, g), tirx.const(1e-6, "float32")))
            sg = tirx.if_then_else(g > 0, mag, tirx.if_then_else(g < 0, -mag, tirx.const(0.0, "float32")))
            sig = tirx.const(1.0, "float32") / (tirx.const(1.0, "float32") + tirx.exp(-sg))
            return (sig * v[i, t, 0, j].astype("float32")).astype(v.dtype)

        return te.compute(k.shape, out, name="ple_gated_value")

    y = op.tensor_expr_op(compute, "ple_gate", [kg, qg, vg])
    return op.reshape(y, (b, s, hc * hidden))


class Qwen4PLELayer(nn.Module):
    def __init__(self, config: Qwen4MoEConfig, ple_index: int, state_layer: int):
        self.config = config
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.state_layer = state_layer  # RNNState layer slot (the host GDN layer's index)
        width = self.hc * self.hidden
        self.ple_embedding = Qwen4NGramEmbedding(config, ple_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, width, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden, bias=False)
        self.norm_key = Qwen4GroupRMSNorm(width, self.hc, config.rms_norm_eps)
        self.norm_query = Qwen4GroupRMSNorm(width, self.hc, config.rms_norm_eps)
        self.norm_conv = Qwen4GroupRMSNorm(width, self.hc, config.rms_norm_eps)
        self.kernel = config.ple_conv_kernel_size
        self.dilation = config.ngram_size
        self.conv_state_len = (self.kernel - 1) * self.dilation
        self.ctx_len = config.ngram_size - 1
        self.conv1d_weight = nn.Parameter((width, 1, self.kernel))
        self.dtype = config.dtype

    def forward(self, streams: Tensor, input_ids: Tensor, state: RNNState, with_history: bool,
                prefetched: Optional[Tensor] = None):
        b, s, width = streams.shape
        ctx = state.get(self.state_layer, PLE_CTX_STATE_ID, (b, self.ctx_len), "int32")
        conv_state = state.get(
            self.state_layer, PLE_CONV_STATE_ID, (b, self.conv_state_len, width), self.dtype
        )

        emb = self.ple_embedding(input_ids, ctx, streams.dtype) if prefetched is None else prefetched
        key = self.norm_key(self.key_proj(emb))
        value = self.value_proj(emb)
        query = self.norm_query(streams)
        gated = _ple_gate(key, query, value, self.hc, self.hidden)
        gated_normed = self.norm_conv(gated)
        conv = _dilated_conv(gated_normed, conv_state, self.conv1d_weight, self.kernel, self.dilation)

        if with_history:
            state = state.set_with_history(
                self.state_layer, PLE_CTX_STATE_ID, _ctx_after(input_ids, ctx, self.ctx_len, True)
            )
            state = state.set_with_history(
                self.state_layer,
                PLE_CONV_STATE_ID,
                _conv_state_after(gated_normed, conv_state, self.conv_state_len, True),
            )
        else:
            state = state.set(self.state_layer, PLE_CTX_STATE_ID, _ctx_after(input_ids, ctx, self.ctx_len, False))
            state = state.set(
                self.state_layer,
                PLE_CONV_STATE_ID,
                _conv_state_after(gated_normed, conv_state, self.conv_state_len, False),
            )
        return gated + conv, state


class Qwen4QSAIndexer(nn.Module):
    """Project query heads and the raw key that is pooled before normalization."""

    def __init__(self, config: Qwen4MoEConfig):
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim,
            bias=False,
        )
        self.q_layernorm = nn.RMSNorm(config.indexer_head_dim, -1, config.rms_norm_eps, bias=False)
        self.k_layernorm = nn.RMSNorm(config.indexer_head_dim, -1, config.rms_norm_eps, bias=False)
        self.d = config.indexer_head_dim
        self.q_heads = config.indexer_n_heads
        self.k_heads = config.indexer_kv_heads

    def forward(self, x):
        b, s, _ = x.shape
        q, k = op.split(self.index_qk_proj(x), [self.q_heads * self.d], axis=-1)
        return self.q_layernorm(q.reshape(b, s, self.q_heads, self.d)), k.reshape(
            b, s, self.k_heads, self.d
        )


class Qwen4LongCache(Object):
    """Object supplied by the Volta runtime driver, with per-slot causal state."""

    def attend(self, layer_id, q, k, v, index_q, index_k, k_norm_weight):
        expr = R.call_dps_packed(
            "vm.builtin.mlc_qwen4_long_attention",
            (self._expr, R.PrimValue(layer_id), q._expr, k._expr, v._expr,
             index_q._expr, index_k._expr, k_norm_weight._expr),
            out_sinfo=R.TensorStructInfo(q.shape, q.dtype),
        )
        return op.wrap_nested(expr, "qwen4_long_attention")


class Qwen4Attention(Qwen35Attention):
    def __init__(self, config: Qwen4MoEConfig):
        super().__init__(config)
        self.indexer = Qwen4QSAIndexer(config)
        if config.tensor_parallel_shards > 1:
            # Q and gate are interleaved *within* each head, followed by all K, then all V.
            q_gate = 2 * self.num_attention_heads * self.head_dim
            kv = self.num_key_value_heads * self.head_dim
            self.c_attn.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_gqa_qkv", dim=0, segs=[q_gate, kv, kv]
            )
            self.o_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_gqa_out", dim=1
            )

    def forward(self, x, cache, layer_id, position_embeddings=None):
        if not isinstance(cache, Qwen4LongCache):
            return super().forward(x, cache, layer_id, position_embeddings)
        d, hq, hk = self.head_dim, self.num_attention_heads, self.num_key_value_heads
        b, s, _ = x.shape
        projected = self.c_attn(x).reshape(b, s, 2 * hq + 2 * hk, d)
        q_gate, k, v = op.split(projected, [2 * hq, 2 * hq + hk], axis=2)
        q, gate = op.split(q_gate.reshape(b, s, hq, 2 * d), [d], axis=3)
        index_q, index_k = self.indexer(x)
        hidden = cache.attend(layer_id, self.q_norm(q), self.k_norm(k), v,
                              index_q, index_k, self.indexer.k_layernorm.weight)
        return self.o_proj((hidden * op.sigmoid(gate)).reshape(b, s, hq * d))


class Qwen4GatedDeltaNet(Qwen35GatedDeltaNet):
    def __init__(self, config: Qwen4MoEConfig, category_id: int):
        shards = config.tensor_parallel_shards
        local_config = config
        if shards > 1:
            # Qwen35GatedDeltaNet derives the projection, kernel and state shapes from
            # its config directly. Give it a local view without modifying global metadata.
            local_config = dataclasses.replace(
                config,
                linear_num_key_heads=config.linear_num_key_heads // shards,
                linear_num_value_heads=config.linear_num_value_heads // shards,
                tensor_parallel_shards=1,
            )
        super().__init__(local_config, category_id)
        if shards > 1:
            qk = self.num_key_heads * self.key_head_dim
            heads = self.num_value_heads
            vz = heads * self.value_head_dim
            # The loader concatenates [Q|K|V|Z|A|B]. Sharding the fused tensor as a
            # single block would mix the projections and break GVA's head pairing.
            self.in_proj_qkvzab.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_gdn_qkvzab", dim=0, segs=[qk, qk, vz, vz, heads, heads]
            )
            self.conv1d_weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_gdn_conv", dim=0, segs=[qk, qk, vz]
            )
            self.A_log.attrs["shard_strategy"] = tp.ShardSingleDim("_qwen4_shard_gdn_a_log", dim=0)
            self.dt_bias.attrs["shard_strategy"] = tp.ShardSingleDim("_qwen4_shard_gdn_dt", dim=0)
            self.out_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_gdn_out", dim=1
            )


class Qwen4SparseMoeBlock(Qwen35MoESparseMoeBlock):
    def __init__(self, config: Qwen4MoEConfig):
        super().__init__(config)
        if os.environ.get("QWEN4_VOLTA_LONG_CACHE", "0") == "1":
            # The hand-lowered router/scatter path can fault on an eight-token
            # speculative MoE launch. Use Relax top-k and singleton expert GEMV
            # for static verification; leave the stock short graph unchanged.
            self._use_relax_router = True
            self._use_volta_router_topk = os.environ.get("QWEN4_VOLTA_ROUTER_TOPK", "0") == "1"
            self._use_native_routed_swiglu = (
                config.hidden_act == "silu" and config.tensor_parallel_shards == 2
                and os.environ.get("QWEN4_NATIVE_ROUTED_SWIGLU") == "1"
            )
            self._verify_gemv_width = 8
        if config.tensor_parallel_shards > 1:
            m = self.moe_intermediate_size
            s = self.shared_expert.intermediate_size
            # All ranks use the same routing and shared-expert gate. Each rank holds
            # every expert, but only a slice of its gated intermediate channels.
            self.moe_gate_up_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_routed_up", dim=1, segs=[m, m]
            )
            self.moe_down_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_routed_down", dim=2
            )
            self.shared_expert.gate_up_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_shared_up", dim=0, segs=[s, s]
            )
            self.shared_expert.down_proj.weight.attrs["shard_strategy"] = tp.ShardSingleDim(
                "_qwen4_shard_shared_down", dim=1
            )


def _reduce_layer_output(y: Tensor) -> Tensor:
    # Only a symbolic prefill sequence may use the bulk TP2 path. Verification,
    # embedding and vocabulary collectives remain on NCCL.
    if (os.environ.get("QWEN4_TP2_BULK") == "1" and os.environ.get("QWEN4_VOLTA_LONG_CACHE") == "1"
            and y.dtype == "float16" and len(y.shape) == 3 and y.shape[0] == 1
            and not isinstance(y.shape[1], int) and y.shape[2] == 2048):
        return op.extern("vm.builtin.mlc_qwen4_tp2_bulk", [y],
                         out=Tensor.placeholder(tuple(y.shape), "float16"))
    if (os.environ.get("QWEN4_TP2_EXCHANGE") == "1"
            and os.environ.get("QWEN4_VOLTA_LONG_CACHE") == "1"
            and y.dtype == "float16" and all(isinstance(i, int) for i in y.shape)
            and tuple(y.shape) in ((1, 1, 2048), (2, 1, 2048))):
        symbol = ("mlc.gguf_native.capture.tp2_sum" if os.environ.get("QWEN4_CAPTURE_TP2") == "1"
                  else "vm.builtin.mlc_gguf_native_tp2_sum")
        return op.extern(symbol, [y], out=Tensor.placeholder(tuple(y.shape), "float16"))
    return op.ccl_allreduce(y, "sum")


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config: Qwen4MoEConfig, layer_id: int, category_id: int):
        self.layer_type = config.layer_types()[layer_id]
        self.category_id = category_id
        self.tensor_parallel_shards = config.tensor_parallel_shards
        if self.layer_type == "full_attention":
            self.self_attn = Qwen4Attention(config)
        else:
            self.linear_attn = Qwen4GatedDeltaNet(config, category_id)
        self.mlp = Qwen4SparseMoeBlock(config)
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)
        ple_ids = config.ple_layer_ids or []
        if layer_id + 1 in ple_ids:
            if self.layer_type != "linear_attention":
                raise ValueError("PLE states ride in a GDN layer's RNNState slot; layer must be linear.")
            self.ple = Qwen4PLELayer(config, ple_ids.index(layer_id + 1), state_layer=category_id)
        else:
            self.ple = None

    def forward(
        self, streams, input_ids, paged_kv_cache, state, state_io, with_history: bool,
        trace=None, dflash_taps=None, prefetched_ple=None,
    ):
        if self.ple is not None:
            if prefetched_ple is None:
                ple_out, state = self.ple(streams, input_ids, state, with_history)
            else:
                ple_out, state = self.ple(streams, input_ids, state, with_history, prefetched_ple)
            streams = streams + ple_out
        fused_write = (os.environ.get("QWEN4_PUSH_RESIDUAL") == "1" and self.tensor_parallel_shards == 2
                       and all(isinstance(i,int) for i in streams.shape)
                       and 1 <= streams.shape[0] <= 128 and tuple(streams.shape[1:]) == (1,8192))
        x, inject = self.attn_hyper_connection(streams)
        if dflash_taps is not None:
            dflash_taps.append(x)
        if self.layer_type == "full_attention":
            y = self.self_attn(x, paged_kv_cache, self.category_id, None)
        elif with_history:
            y, state = self.linear_attn.forward_with_history(x, state, state_io)
        else:
            y, state = self.linear_attn.forward(x, state, state_io)
        # The row-parallel output is a partial sum, but the streams/injection and
        # the local GDN state are not. Reduce only the block output before write-back.
        if fused_write:
            if trace is not None:
                raise ValueError("capture-only writeback has no trace output")
            streams = op.extern("mlc.gguf_native.capture.tp2_write", [y, streams, inject],
                                out=Tensor.placeholder(tuple(streams.shape), "float16"))
        else:
            if self.tensor_parallel_shards > 1:
                y = _reduce_layer_output(y) if self.tensor_parallel_shards == 2 else op.ccl_allreduce(y, "sum")
            if trace is not None:
                trace += [x, y]
            streams = self.attn_hyper_connection.write_back(streams, y, inject)
        x, inject = self.mlp_hyper_connection(streams)
        y = self.mlp(x)
        if fused_write:
            if trace is not None:
                raise ValueError("capture-only writeback has no trace output")
            streams = op.extern("mlc.gguf_native.capture.tp2_write", [y, streams, inject],
                                out=Tensor.placeholder(tuple(streams.shape), "float16"))
        else:
            if self.tensor_parallel_shards > 1:
                y = _reduce_layer_output(y) if self.tensor_parallel_shards == 2 else op.ccl_allreduce(y, "sum")
            if trace is not None:
                trace += [x, y]
            streams = self.mlp_hyper_connection.write_back(streams, y, inject)
        return streams, state


class Qwen4MoEModel(nn.Module):
    def __init__(self, config: Qwen4MoEConfig):
        self.config = config
        self.tensor_parallel_shards = config.tensor_parallel_shards
        self.embed_tokens = Qwen35Embedding(config.vocab_size, config.hidden_size)
        layers, lin, attn = [], 0, 0
        for i, t in enumerate(config.layer_types()):
            if t == "linear_attention":
                layers.append(Qwen4DecoderLayer(config, i, lin))
                lin += 1
            else:
                layers.append(Qwen4DecoderLayer(config, i, attn))
                attn += 1
        self.layers = nn.ModuleList(layers)
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.hc = config.hc_count

    def _state_io(self, state: RNNState, batch_size):
        gdn_layers = [l for l in self.layers if l.layer_type != "full_attention"]
        if not gdn_layers or os.environ.get("MLC_QWEN35_INPLACE_STATE", "1") == "0":
            return None
        gdn = gdn_layers[0].linear_attn
        return _hoist_gdn_state_io(
            state,
            [l.linear_attn.linear_layer_idx for l in gdn_layers],
            batch_size,
            (gdn.num_value_heads, gdn.key_head_dim, gdn.value_head_dim),
            (gdn.config.linear_conv_kernel_dim - 1, gdn.conv1d_weight.shape[0]),
            gdn.dtype,
        )

    def forward(
        self, inputs, input_ids, paged_kv_cache, state, with_history=False, collect=False,
        tap_layers=(), prefetched_ple=None,
    ):
        if collect and tap_layers:
            raise ValueError("Cannot collect debug traces and DFlash2 taps in one pass.")
        if self.tensor_parallel_shards > 1 and self.config.ple_layer_ids:
            # PrepareInputIds stages the raw ids on worker 0 only, independently of embed().
            # All workers hash the same ids and update their replicated PLE context locally.
            input_ids = op.ccl_broadcast_from_worker0(input_ids)
        b, s, h = inputs.shape
        streams = op.concat([inputs] * self.hc, dim=-1)
        state_io = self._state_io(state, b)
        per_layer = []
        for layer_id, layer in enumerate(self.layers):
            trace = [] if collect else None
            ple_extra = {}
            if prefetched_ple is not None and layer_id + 1 in self.config.ple_layer_ids:
                ple_extra["prefetched_ple"] = prefetched_ple
            streams, state = layer.forward(
                streams, input_ids, paged_kv_cache, state, state_io, with_history, trace,
                dflash_taps=per_layer if layer_id in tap_layers else None,
                **ple_extra,
            )
            if collect:
                per_layer += [streams] + trace
        hidden, _ = self.hyper_connection_mixer(streams)
        return hidden, state, per_layer


class Qwen4MoEForCausalLM(nn.Module):
    # Read by compile.py into the lib metadata; the engine then passes token ids after the
    # embeddings to every forward (cpp/serve/model.cc `PrepareInputIds`).
    FORWARD_TAKES_INPUT_IDS = True
    # RadixArk [19, 23, 27, 31, 35] means the next layer reads, not the four-stream
    # residual after those layers. Each read is already replicated across TP ranks.
    DFLASH2_TAP_LAYERS = (20, 24, 28, 32, 36)

    def __init__(self, config: Qwen4MoEConfig):
        config.validate_tensor_parallel()
        self.config = config
        self.model = Qwen4MoEModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.dtype = config.dtype
        self.kv_cache_dtype = getattr(config, "kv_cache_dtype", None) or None
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.vocab_size = config.vocab_size
        self.tensor_parallel_shards = config.tensor_parallel_shards
        self.partial_rotary_factor = config.partial_rotary_factor
        self.num_linear_layers = config.num_linear_layers
        self.num_attention_layers = config.num_attention_layers
        self.volta_long_cache = os.environ.get("QWEN4_VOLTA_LONG_CACHE", "0") == "1"
        if self.volta_long_cache and (
            self.tensor_parallel_shards != 2 or self.head_dim != 256 or
            self.num_key_value_heads != 2 or self.num_attention_heads != 16 or
            config.indexer_head_dim != 128 or config.indexer_compress_ratio != 4 or
            config.indexer_n_heads != 4 or config.indexer_kv_heads != 1
        ):
            raise ValueError("Volta long cache requires Qwen4-35B-A3B TP2 attention geometry.")
        if config.tie_word_embeddings:
            raise ValueError("Qwen4-MoE checkpoints have an untied lm_head.")

    def to(self, dtype: Optional[str] = None):
        super().to(dtype=dtype)
        if dtype is not None:
            self.dtype = dtype

    def embed(self, input_ids: Tensor):
        if self.tensor_parallel_shards > 1:
            input_ids = op.ccl_broadcast_from_worker0(input_ids)
        return self.model.embed_tokens(input_ids)

    def _logits(self, hidden: Tensor) -> Tensor:
        logits = self.lm_head(hidden)
        if logits.dtype != "float32":
            logits = logits.astype("float32")
        return logits

    def _run(self, input_embeds, input_ids, paged_kv_cache, rnn_state, logit_positions=None, with_history=False):
        op_ext.configure()
        hidden, rnn_state, _ = self.model.forward(input_embeds, input_ids, paged_kv_cache, rnn_state, with_history)
        if logit_positions is not None:
            if self.tensor_parallel_shards > 1:
                logit_positions = op.ccl_broadcast_from_worker0(logit_positions)
            hidden = op.take(hidden, logit_positions, axis=1)
        return self._logits(hidden), paged_kv_cache, rnn_state

    def batch_prefill(self, input_embeds, input_ids, logit_positions, paged_kv_cache, rnn_state):
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state, logit_positions)

    def batch_prefill_with_history(self, input_embeds, input_ids, logit_positions, paged_kv_cache, rnn_state):
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state, logit_positions, with_history=True)

    def batch_decode(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state)

    def batch_decode_b4(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state)

    def batch_decode_b8(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state)

    def batch_decode_b8_local(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        op_ext.configure()
        hidden, rnn_state, _ = self.model.forward(input_embeds, input_ids, paged_kv_cache, rnn_state, False)
        return self.lm_head.local_logits(hidden), paged_kv_cache, rnn_state

    def batch_decode_pair(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        # Keep B separate through PLE, slot_ids(B), GDN and causal attention.
        # Flattening here to [1, 2, H] would advance a single sequence twice.
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state)

    def batch_decode_with_ple(self, input_embeds, input_ids, ple_embedding, paged_kv_cache, rnn_state):
        op_ext.configure()
        hidden, rnn_state, _ = self.model.forward(
            input_embeds, input_ids, paged_kv_cache, rnn_state, prefetched_ple=ple_embedding,
        )
        return self._logits(hidden), paged_kv_cache, rnn_state

    def batch_decode_rank_greedy(self, input_embeds, input_ids, paged_kv_cache, rnn_state, active_vocab):
        op_ext.configure()
        hidden, rnn_state, _ = self.model.forward(input_embeds, input_ids, paged_kv_cache, rnn_state)
        return self.lm_head.greedy(hidden, active_vocab), paged_kv_cache, rnn_state

    def batch_verify(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        # Verify scatters per-position state so a partial accept can PopN back (as qwen3_5_moe).
        return self._run(input_embeds, input_ids, paged_kv_cache, rnn_state, with_history=True)

    def _dflash2_target(
        self, input_embeds, input_ids, paged_kv_cache, rnn_state, logit_positions=None,
        with_history=False,
    ):
        op_ext.configure()
        hidden, rnn_state, taps = self.model.forward(
            input_embeds, input_ids, paged_kv_cache, rnn_state, with_history,
            tap_layers=self.DFLASH2_TAP_LAYERS,
        )
        if logit_positions is not None:
            if self.tensor_parallel_shards > 1:
                logit_positions = op.ccl_broadcast_from_worker0(logit_positions)
            hidden = op.take(hidden, logit_positions, axis=1)
        return self._logits(hidden), tuple(taps), paged_kv_cache, rnn_state

    def dflash2_target_prefill(self, input_embeds, input_ids, logit_positions, paged_kv_cache, rnn_state):
        """Return the prompt's conditioned taps and logits at the requested positions."""
        return self._dflash2_target(input_embeds, input_ids, paged_kv_cache, rnn_state, logit_positions)

    def dflash2_target_verify(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        """Verify an 8-token linear block; caller must enter RNN history mode first."""
        return self._dflash2_target(input_embeds, input_ids, paged_kv_cache, rnn_state, with_history=True)

    def dflash2_target_decode(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        """One-token target forward, for committed replay and a short generation tail."""
        return self._dflash2_target(input_embeds, input_ids, paged_kv_cache, rnn_state)

    def dflash2_target_unembed(self, hidden):
        """Expose the same target language-model head for the draft reference."""
        op_ext.configure()
        if self.tensor_parallel_shards > 1:
            hidden = op.ccl_broadcast_from_worker0(hidden)
        return self._logits(hidden)

    def debug_prefill(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        """Per-layer residual streams + logits, for layer-by-layer parity (QWEN4_DEBUG=1 builds)."""
        op_ext.configure()
        hidden, rnn_state, per_layer = self.model.forward(
            input_embeds, input_ids, paged_kv_cache, rnn_state, False, collect=True
        )
        # Per layer: streams_out, attn_in, attn_out, mlp_in, mlp_out.
        return (*per_layer, self._logits(hidden)), paged_kv_cache, rnn_state

    def debug_prefill_with_history(self, input_embeds, input_ids, paged_kv_cache, rnn_state):
        """debug_prefill through the history-writing (radix) path, to diff the two paths."""
        op_ext.configure()
        hidden, rnn_state, per_layer = self.model.forward(
            input_embeds, input_ids, paged_kv_cache, rnn_state, True, collect=True
        )
        return (*per_layer, self._logits(hidden)), paged_kv_cache, rnn_state

    def create_rnn_state(self, max_batch_size: tirx.Var, max_history: tirx.Var) -> RNNState:
        c = self.config
        K, V = c.linear_key_head_dim, c.linear_value_head_dim
        n_vh = c.linear_num_value_heads // self.tensor_parallel_shards
        n_kh = c.linear_num_key_heads // self.tensor_parallel_shards
        qkv_dim = n_kh * K * 2 + n_vh * V
        init_values = [
            R.const(np.zeros((n_vh, K, V), "float32")),
            R.const(np.zeros((c.linear_conv_kernel_dim - 1, qkv_dim), self.dtype)),
        ]
        if c.ple_layer_ids:
            ctx_len = c.ngram_size - 1
            conv_len = (c.ple_conv_kernel_size - 1) * c.ngram_size
            init_values += [
                R.const(np.full((ctx_len,), c.eos_id, "int32")),
                R.const(np.zeros((conv_len, c.hc_count * c.hidden_size), self.dtype)),
            ]
        return RNNState.create(
            max_batch_size=max_batch_size,
            num_hidden_layers=self.num_linear_layers,
            max_history=max_history,
            init_values=init_values,
        )

    def create_paged_kv_cache(
        self,
        max_batch_size: tirx.Var,
        max_total_seq_len: tirx.Var,
        prefill_chunk_size: tirx.Var,
        page_size: tirx.Var,
        support_sliding_window: tirx.Var,
    ) -> PagedKVCache:
        return PagedKVCache.create_generic(
            attn_kind="mha",
            max_batch_size=max_batch_size,
            max_total_seq_len=max_total_seq_len,
            prefill_chunk_size=prefill_chunk_size,
            page_size=page_size,
            support_sliding_window=support_sliding_window,
            num_hidden_layers=self.num_attention_layers,
            num_attention_heads=self.num_attention_heads // self.tensor_parallel_shards,
            num_key_value_heads=self.num_key_value_heads // self.tensor_parallel_shards,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            rope_mode=RopeMode.NORMAL,
            rope_scale=1,
            rope_theta=self.rope_theta,
            rotary_dim=int(self.head_dim * self.partial_rotary_factor),
            dtype=self.dtype,
            dtype_kv=self.kv_cache_dtype or self.dtype,
        )

    def get_default_spec(self):
        H = self.hidden_size
        packed = {"$": {"param_mode": "packed", "effect_mode": "none"}}
        kv = nn.spec.Object(object_type=Qwen4LongCache if self.volta_long_cache else PagedKVCache)
        st = nn.spec.Object(object_type=RNNState)
        mod_spec = {
            "embed": {"input_ids": nn.spec.Tensor(["seq_len"], "int32"), **packed},
            "batch_prefill": {
                "input_embeds": nn.spec.Tensor([1, "seq_len", H], self.dtype),
                "input_ids": nn.spec.Tensor([1, "seq_len"], "int32"),
                "logit_positions": nn.spec.Tensor(["batch_size"], "int32"),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            },
            "batch_prefill_with_history": {
                "input_embeds": nn.spec.Tensor([1, "seq_len", H], self.dtype),
                "input_ids": nn.spec.Tensor([1, "seq_len"], "int32"),
                "logit_positions": nn.spec.Tensor(["batch_size"], "int32"),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            },
            # batch pinned to 1, as qwen3_5_moe: the MoE gemv fast path needs num_tokens == 1.
            "batch_decode": {
                "input_embeds": nn.spec.Tensor([1, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([1, 1], "int32"),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            },
            "create_paged_kv_cache": {
                "max_batch_size": int,
                "max_total_seq_len": int,
                "prefill_chunk_size": int,
                "page_size": int,
                "support_sliding_window": int,
                "$": {"param_mode": "none", "effect_mode": "none"},
            },
            "create_rnn_state": {
                "max_batch_size": int,
                "max_history": int,
                "$": {"param_mode": "none", "effect_mode": "none"},
            },
        }
        if (self.volta_long_cache and self.config.ngram_table_on_disk and
                len(self.config.ple_layer_ids) == 1 and os.environ.get("QWEN4_HOST_PLE_DECODE") == "1"):
            mod_spec["batch_decode_with_ple"] = {
                "input_embeds": nn.spec.Tensor([1, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([1, 1], "int32"),
                "ple_embedding": nn.spec.Tensor([1, 1, self.config.ple_embed_dim], self.dtype),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            }
        extra = []
        if self.volta_long_cache and hasattr(self.lm_head, "greedy") and os.environ.get("QWEN4_LOCAL_TOP1") == "1":
            mod_spec["batch_decode_rank_greedy"] = {**mod_spec["batch_decode"], "active_vocab": int}
        # batch_verify exists only for speculative decoding, which loses on this model's
        # target hardware and has no converted draft head. Left in, its full-vocab logits for
        # a whole chunk (2048 x 248k fp32, 2.8 GB) set the engine's temporary-buffer
        # reservation for everyone: 5.65 GB against 1.8 GB without. QWEN4_BATCH_VERIFY=1
        # builds it; the engine refuses speculative mode on a lib that lacks it.
        if os.environ.get("QWEN4_BATCH_VERIFY", "0") == "1":
            extra.append("batch_verify")
        if os.environ.get("QWEN4_DEBUG", "0") == "1":
            extra += ["debug_prefill", "debug_prefill_with_history"]
        for name in extra:
            mod_spec[name] = {
                "input_embeds": nn.spec.Tensor([1, "seq_len", H], self.dtype),
                "input_ids": nn.spec.Tensor([1, "seq_len"], "int32"),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            }
        if os.environ.get("QWEN4_DFLASH2_TARGET", "0") == "1":
            if self.config.num_hidden_layers <= self.DFLASH2_TAP_LAYERS[-1] or H != 2048:
                raise ValueError("DFlash2 target ABI requires the Qwen4 35B target layer layout.")
            mod_spec["dflash2_target_prefill"] = dict(mod_spec["batch_prefill"])
            mod_spec["dflash2_target_verify"] = {
                "input_embeds": nn.spec.Tensor([1, 8, H], self.dtype),
                "input_ids": nn.spec.Tensor([1, 8], "int32"),
                "paged_kv_cache": kv,
                "rnn_state": st,
                **packed,
            }
            mod_spec["dflash2_target_decode"] = dict(mod_spec["dflash2_target_verify"])
            mod_spec["dflash2_target_decode"].update({
                "input_embeds": nn.spec.Tensor([1, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([1, 1], "int32"),
            })
            mod_spec["dflash2_target_unembed"] = {
                "hidden": nn.spec.Tensor([1, 1, H], self.dtype),
                **packed,
            }
        if (self.volta_long_cache and hasattr(self, "native_gguf_layout_sha256")
                and os.environ.get("QWEN4_PAIRED_DECODE") == "1"):
            required = ("QWEN4_NATIVE_CAPTURE_WEIGHTS", "QWEN4_VOLTA_ROUTER_TOPK",
                        "QWEN4_NATIVE_ROUTED_SWIGLU", "QWEN4_SM70_GDN_FRONT",
                        "QWEN4_MHC_FUSED_SILU", "QWEN4_MHC_FUSED_UP", "QWEN4_CAPTURE_FUSED")
            missing = [k for k in required if os.environ.get(k) != "1"]
            if missing or os.environ.get("MLC_QWEN35_INPLACE_STATE", "1") == "0":
                raise ValueError(f"Paired decode requires optimized in-place kernels; missing {missing}")
            if H != 2048 or self.dtype != "float16":
                raise ValueError("Paired decode requires Qwen4 TP2 FP16, H=2048")
            mod_spec = {k: v for k, v in mod_spec.items()
                        if not k.startswith("dflash2_") and k != "batch_decode_rank_greedy"}
            mod_spec["batch_decode_b4"] = {
                **mod_spec["batch_decode"],
                "input_embeds": nn.spec.Tensor([4, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([4, 1], "int32"),
            }
            mod_spec["batch_decode_b8"] = {
                **mod_spec["batch_decode"],
                "input_embeds": nn.spec.Tensor([8, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([8, 1], "int32"),
            }
            if hasattr(self.lm_head, "local_logits"):
                mod_spec["batch_decode_b8_local"] = dict(mod_spec["batch_decode_b8"])
            mod_spec["batch_decode_pair"] = {
                **mod_spec["batch_decode"],
                "input_embeds": nn.spec.Tensor([2, 1, H], self.dtype),
                "input_ids": nn.spec.Tensor([2, 1], "int32"),
            }
        return nn.spec.ModuleSpec.from_raw(mod_spec, self)
