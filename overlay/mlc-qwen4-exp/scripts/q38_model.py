# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B text path. One sequence, two contiguous groups of decoder layers.

The input contract is the pinned Unsloth UD-Q4_K_M, NOT an arbitrary qwen35
checkpoint. No llama.cpp runtime, Qwen4 graph, PLE table or model conversion.
"""

from collections import Counter
import hashlib
from pathlib import Path

from mneme_chat import QWEN38_MODEL as MODEL

GGUF = MODEL + '-UD-Q4_K_M.gguf'
FILES = {
    GGUF: (16_564_259_744, '1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529'),
    'tokenizer.json': (12_809_320, '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3'),
}
EOS = {248044, 248046}
ACTIVE_VOCAB = 248077  # 248320 stored rows include padding with no tokenizer entries.
CONTEXT, CHUNK = 8192, 128
CONTEXTS = (8192, 32768, 65536, 131072, 262144)
PAIR_CONTEXTS = (8192, 32768, 36864)  # two 32K prompts plus up to 4K generated each
PATCHES, GRID = 256, 16
HIDDEN, FFN, ATTN_WIDTH = 5120, 17408, 6144
TRUNK = 64
SPLIT = 32
# On the optional single-card path only: stage late packed matrices one at a
# time. All four exceptional 3-bit matrices are in the resident early layers.
RESIDENT = 48
EXPAND = {'IQ3_S', 'Q3_K'}


def verify_files(folder):
    for name, (size, digest) in FILES.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'Missing or incomplete {name}; see docs/BUILD.md')
        with path.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                raise ValueError(f'SHA-256 mismatch: {name}')


def layer_shapes(i):
    # GGUF dimensions are inner-first, unlike the NumPy views from gguf-py.
    specs = {
        'attn_norm.weight': (HIDDEN,), 'post_attention_norm.weight': (HIDDEN,),
        'ffn_up.weight': (HIDDEN, FFN), 'ffn_gate.weight': (HIDDEN, FFN),
        'ffn_down.weight': (FFN, HIDDEN),
    }
    if i % 4 == 3:
        specs.update({
            'attn_q.weight': (HIDDEN, 2 * ATTN_WIDTH), 'attn_q_norm.weight': (256,),
            'attn_k.weight': (HIDDEN, 1024), 'attn_k_norm.weight': (256,),
            'attn_v.weight': (HIDDEN, 1024), 'attn_output.weight': (ATTN_WIDTH, HIDDEN),
        })
    else:
        specs.update({
            'attn_qkv.weight': (HIDDEN, 10240), 'attn_gate.weight': (HIDDEN, ATTN_WIDTH),
            'ssm_alpha.weight': (HIDDEN, 48), 'ssm_beta.weight': (HIDDEN, 48),
            'ssm_a': (48,), 'ssm_dt.bias': (48,), 'ssm_conv1d.weight': (4, 10240),
            'ssm_norm.weight': (128,), 'ssm_out.weight': (ATTN_WIDTH, HIDDEN),
        })
    return specs


def validate_layout(reader):
    fields = {
        'general.architecture': 'qwen35', 'general.name': MODEL, 'general.file_type': 15,
        'qwen35.block_count': 65, 'qwen35.nextn_predict_layers': 1,
        'qwen35.full_attention_interval': 4, 'qwen35.attention.head_count': 24,
        'qwen35.attention.head_count_kv': 4, 'qwen35.ssm.group_count': 16,
        'qwen35.ssm.time_step_rank': 48, 'qwen35.rope.dimension_count': 64,
        'qwen35.rope.freq_base': 10_000_000, 'tokenizer.ggml.eos_token_id': 248046,
    }
    for key, expected in fields.items():
        field = reader.get_field(key)
        if field is None or field.contents() != expected:
            raise ValueError(f'Unexpected GGUF field: {key}')
    # The 65th block is a NextN/MTP predictor, not a 17th attention layer.
    tensors = {t.name: t for t in reader.tensors if not t.name.startswith('blk.64.')}
    specs = {'token_embd.weight': (HIDDEN, 248320), 'output.weight': (HIDDEN, 248320),
             'output_norm.weight': (HIDDEN,)}
    for i in range(TRUNK):
        specs.update({f'blk.{i}.{k}': v for k, v in layer_shapes(i).items()})
    if len(reader.tensors) != 866 or tensors.keys() != specs.keys():
        raise ValueError('Expected 851 main tensors and 15 NextN tensors')
    for name, shape in specs.items():
        t = tensors[name]
        scalar = len(shape) == 1 or name.endswith('ssm_conv1d.weight')
        if tuple(t.shape) != shape or (t.tensor_type.name == 'F32') != scalar:
            raise ValueError(f'Unexpected shape or dtype: {name}')
    types = Counter(t.tensor_type.name for t in tensors.values())
    if types != dict(F32=353, Q5_K=142, IQ4_XS=142, Q8_0=105, Q4_K=74,
                     Q6_K=22, IQ4_NL=9, Q3_K=2, IQ3_S=2):
        raise ValueError('Expected the pinned UD-Q4_K_M tensor mixture')
    return tensors


def inputs(folder: Path, *, with_reader=False):
    """CPU-only preflight, also used before opening the CUDA devices."""
    from gguf import GGUFReader
    from tokenizers import Tokenizer

    verify_files(folder)
    tok = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    if tok.get_vocab_size() != ACTIVE_VOCAB or [tok.token_to_id(s) for s in
            ('<|endoftext|>', '<|im_start|>', '<|im_end|>')] != [248044, 248045, 248046]:
        raise ValueError('Unexpected Qwen3.8 tokenizer')
    reader = GGUFReader(folder / GGUF)
    trunk = validate_layout(reader)
    return (tok, trunk, reader) if with_reader else (tok, trunk)


def _weights(tensor, stage=False):
    """Return a (storage, GGML type) pair. Only the four 3-bit FFNs expand."""
    import cupy as cp
    import gguf
    import numpy as np

    kind = tensor.tensor_type
    if kind.name in EXPAND:
        # Avoid a full-size host FP32 intermediate. No intermediate weight files.
        rows, width = reversed(tensor.shape.tolist())
        matrix = cp.empty((rows, width), dtype=cp.float16)
        for start in range(0, rows, 256):
            section = slice(start, start + 256)
            fp = gguf.dequantize(tensor.data[section], kind).astype(np.float16)
            matrix[section].set(fp)
        return matrix, 1
    data = tensor.data if stage else cp.asarray(tensor.data, blocking=True)
    return data, int(kind)


def _project(x, matrix):
    import cupy as cp
    import q38_quant

    packed, kind = matrix
    if not isinstance(packed, cp.ndarray):
        packed = cp.asarray(packed, blocking=True)
    return q38_quant.linear(x, packed, kind)


def _norm(x, scale):
    import cupy as cp

    return x * (scale / cp.sqrt((x * x).mean(axis=-1, keepdims=True) + cp.float32(1e-6)))


def image_positions(start, count, first_patch):
    """Text positions resume one past the maximum coordinate of the image grid."""
    import numpy as np

    pos = np.arange(start, start + count, dtype=np.int32)
    rel = pos - first_patch
    pos[rel >= PATCHES] -= PATCHES - GRID
    coords = np.repeat(pos[:, None], 3, axis=1)
    inside = (rel >= 0) & (rel < PATCHES)
    coords[inside, 0] = first_patch
    coords[inside, 1] = first_patch + rel[inside] // GRID
    coords[inside, 2] = first_patch + rel[inside] % GRID
    return coords


class Layer:
    def __init__(self, index, tensors, stage, context, kv):
        from q38_attn import GDN, GQA

        self.full = index % 4 == 3
        if not self.full:
            self.attention = GDN()
        elif kv == 'seal4':
            from q38_seal import SealGQA
            self.attention = SealGQA(context)
        else:
            self.attention = GQA(context)
        self.params = {}
        for name in layer_shapes(index):
            t = tensors[f'blk.{index}.{name}']
            # Norms, convolutions and the recurrence coefficients are always
            # device-resident FP32. GGUF has already applied the RMS offsets
            # and converted A_log to -exp(A_log).
            if t.tensor_type.name == 'F32':
                self.params[name] = _weights(t)[0]
            else:
                self.params[name] = _weights(t, stage)

    def __call__(self, x, positions):
        import cupy as cp

        w = self.params
        h = _norm(x, w['attn_norm.weight'])
        if self.full:
            y = self.attention.forward(
                _project(h, w['attn_q.weight']), _project(h, w['attn_k.weight']),
                _project(h, w['attn_v.weight']), w['attn_q_norm.weight'], w['attn_k_norm.weight'],
                positions=positions)
            x += _project(y, w['attn_output.weight'])
        else:
            y = self.attention.forward(
                _project(h, w['attn_qkv.weight']), _project(h, w['attn_gate.weight']),
                _project(h, w['ssm_alpha.weight']), _project(h, w['ssm_beta.weight']),
                w['ssm_conv1d.weight'], w['ssm_a'], w['ssm_dt.bias'], w['ssm_norm.weight'])
            x += _project(y, w['ssm_out.weight'])
        h = _norm(x, w['post_attention_norm.weight'])
        gate = _project(h, w['ffn_gate.weight'])
        up = _project(h, w['ffn_up.weight'])
        x += _project(up * (gate / (1 + cp.exp(-gate))), w['ffn_down.weight'])
        return x


class Target:
    """mneme_api single-slot adapter. Always call on the owning worker thread."""
    slots = (0,)
    active_vocab = ACTIVE_VOCAB
    context = CONTEXT
    chunk = CHUNK

    def __init__(self, tensors, single_gpu=False, *, context=CONTEXT, kv='fp16'):
        import cupy as cp

        if kv not in ('fp16', 'seal4') or context not in CONTEXTS:
            raise ValueError('Invalid context or KV format')
        self.context, self.image = context, None
        count = 1 if single_gpu else 2
        if cp.cuda.runtime.getDeviceCount() != count:
            raise RuntimeError(f'Expected exactly {count} visible GPU(s); check CUDA_VISIBLE_DEVICES')
        self.devices = [cp.cuda.Device(i) for i in range(count)]
        self.groups = []
        self.position = 0
        # Keep the input table memory mapped; only selected rows travel to GPU 0.
        self.embedding = _weights(tensors['token_embd.weight'], stage=True)
        for index, device in enumerate(self.devices):
            with device:
                if int(device.compute_capability) < 60:
                    raise RuntimeError('Requires at least SM60')
                layer_range = range(TRUNK) if single_gpu else range(index * SPLIT, (index + 1) * SPLIT)
                self.groups.append([Layer(i, tensors, single_gpu and i >= RESIDENT, context, kv)
                                    for i in layer_range])
        with self.devices[-1]:
            self.final_norm = _weights(tensors['output_norm.weight'])[0]
            self.head = _weights(tensors['output.weight'])

    @property
    def cache_bytes_by_gpu(self):
        return [sum(layer.attention.cache_bytes for layer in group if layer.full) for group in self.groups]

    def bind_image(self, slot, first_patch, features):
        import cupy as cp

        if (slot != 0 or self.position or self.image is not None or first_patch < 1
                or first_patch + PATCHES >= self.context or not isinstance(features, cp.ndarray)
                or features.device.id != 0 or features.shape != (PATCHES, HIDDEN)
                or features.dtype != cp.float32 or not features.flags.c_contiguous):
            raise ValueError('Invalid image insertion')
        self.image = (first_patch, features)

    def _embed(self, ids):
        import cupy as cp
        import q38_quant

        table, kind = self.embedding
        rows = cp.asarray(table[ids], blocking=True)
        x = q38_quant.dequantize(rows, kind).astype(cp.float32)
        if self.image is None:
            return x, None
        first, features = self.image
        start = self.position
        left, right = max(start, first), min(start + len(ids), first + PATCHES)
        if left < right:
            if any(t != 248056 for t in ids[left - start:right - start]):
                raise ValueError('Image embedding does not match placeholders')
            x[left - start:right - start] = features[left - first:right - first]
        return x, image_positions(start, len(ids), first)

    def greedy(self, slot, ids, mode):
        import cupy as cp

        if (slot != 0 or not 1 <= len(ids) <= self.chunk or self.position + len(ids) > self.context
                or any(not 0 <= i < self.active_vocab for i in ids)):
            raise ValueError('Invalid slot, token or context')
        with self.devices[0]:
            x, positions = self._embed(ids)
        for device, group in zip(self.devices, self.groups, strict=True):
            # One synchronized transfer at the boundary, not an all-reduce at
            # every layer. Works even without CUDA peer access or NCCL.
            if x.device.id != device.id:
                with x.device:
                    host = x.get()
                with device:
                    x = cp.asarray(host, blocking=True)
            with device:
                axes = None if positions is None else cp.asarray(positions, blocking=True)
                for layer in group:
                    x = layer(x, axes)
        with self.devices[-1]:
            logits = _project(_norm(x[-1:], self.final_norm), self.head)[0, :self.active_vocab]
            if not bool(cp.isfinite(logits).all()):
                raise FloatingPointError('Non-finite Qwen3.8 logits')
            token = int(logits.argmax())
        self.position += len(ids)
        return token

    def reset(self, slot):
        if slot != 0:
            raise ValueError('Invalid Qwen3.8 slot')
        for device, group in zip(self.devices, self.groups, strict=True):
            with device:
                for layer in group:
                    layer.attention.reset()
        self.image = None
        self.position = 0
