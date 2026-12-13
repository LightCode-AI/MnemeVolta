# Modified for Qwen4 Volta: native GGUF and SM70 TP2 integration. See NOTICE.
"""A centralized registry of all existing quantization methods and their configurations."""

from dataclasses import dataclass
from typing import Any, Dict  # noqa: UP035

from .awq_quantization import AWQQuantize
from .block_scale_quantization import BlockScaleQuantize
from .ft_quantization import FTQuantize
from .group_quantization import GroupQuantize
from .no_quantization import NoQuantize
from .per_tensor_quantization import PerTensorQuantize

Quantization = Any
"""Quantization is an object that represents an quantization algorithm. It is required to
have the following fields:

    name : str
        The name of the quantization algorithm, for example, "q4f16_1".

    kind : str
        The kind of quantization algorithm, for example, "group-quant", "faster-transformer".

It is also required to have the following method:

    def quantize_model(self, module: nn.Module) -> nn.Module:
        ...

    def quantize_weight(self, weight: tvm.runtime.Tensor) -> List[tvm.runtime.Tensor]:
        ...
"""

@dataclass(frozen=True)
class NativeGGUF:
    name: str = "gguf_q4_k_m"
    kind: str = "gguf-native"
    model_dtype: str = "float16"


QUANTIZATION: Dict[str, Quantization] = {  # noqa: UP006
    "gguf_q4_k_m": NativeGGUF(),
    "q0f16": NoQuantize(
        name="q0f16",
        kind="no-quant",
        model_dtype="float16",
    ),
    "q0bf16": NoQuantize(
        name="q0bf16",
        kind="no-quant",
        model_dtype="bfloat16",
    ),
    "q0f32": NoQuantize(
        name="q0f32",
        kind="no-quant",
        model_dtype="float32",
    ),
    "q3f16_0": GroupQuantize(
        name="q3f16_0",
        kind="group-quant",
        group_size=40,
        quantize_dtype="int3",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="KN",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q3f16_1": GroupQuantize(
        name="q3f16_1",
        kind="group-quant",
        group_size=40,
        quantize_dtype="int3",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4f16_0": GroupQuantize(
        name="q4f16_0",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="KN",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4f16_1": GroupQuantize(
        name="q4f16_1",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4bf16_0": GroupQuantize(
        name="q4bf16_0",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="bfloat16",
        linear_weight_layout="KN",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4bf16_1": GroupQuantize(
        name="q4bf16_1",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="bfloat16",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4f32_1": GroupQuantize(
        name="q4f32_1",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float32",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    "q4f16_2": GroupQuantize(
        name="q4f16_2",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=False,
        quantize_final_fc=False,
    ),
    # Smaller group_size variants for models with tight numerical tolerance.
    "q4f16_g16": GroupQuantize(
        name="q4f16_g16",
        kind="group-quant",
        group_size=16,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=False,
        quantize_final_fc=False,
    ),
    "q4f16_g16e": GroupQuantize(
        name="q4f16_g16e",
        kind="group-quant",
        group_size=16,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
    ),
    # Asymmetric int4 at g=32: stores per-group (scale, offset) in fp16; uses full
    # [0, 15] range with dequant = q*scale + offset. Better fidelity than symmetric
    # at coarser groups — needed because GDN recurrent state amplifies per-group bias.
    # Storage is identical to q4f16_g16e (5 bits/elem) but halves scale-load count
    # in the dequant kernel.
    "q4f16_g32_asym": GroupQuantize(
        name="q4f16_g32_asym",
        kind="group-quant",
        group_size=32,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
        linear_weight_layout="NK",
        quantize_embedding=True,
        quantize_final_fc=True,
        symmetric=False,
    ),
    "q4f16_autoawq": AWQQuantize(
        name="q4f16_autoawq",
        kind="awq",
        group_size=128,
        quantize_dtype="int4",
        storage_dtype="uint32",
        model_dtype="float16",
    ),
    "q4f16_ft": FTQuantize(
        name="q4f16_ft",
        kind="ft-quant",
        quantize_dtype="int4",
        storage_dtype="int8",
        model_dtype="float16",
    ),
    # FT (CUTLASS fused dequant+matmul) at group_size=64 — finest groups CUTLASS supports.
    # Fallback for tiny / non-/64-aligned Linears uses GroupQuantize at g=32 (hardcoded
    # in FTQuantize.fallback_group_quantize). For Qwen3.5/Next those tiny Linears
    # (in_proj_a/b, out=16) hit the fallback but the bisect showed they're not load-bearing.
    # Since the in_proj_qkvzab fusion those two no longer exist as standalone Linears. The
    # fused width is /64-aligned on the 35B-A3B (12352 = 193*64) so nothing there takes the
    # fallback; on the 0.8B it is not (8224 = 128.5*64), so that one still does — just once
    # per layer for a wide tensor instead of twice for two 16-row ones.
    "q4f16_ft_g64": FTQuantize(
        name="q4f16_ft_g64",
        kind="ft-quant",
        quantize_dtype="int4",
        storage_dtype="int8",
        model_dtype="float16",
        group_size=64,
    ),
    "e5m2_e5m2_f16": PerTensorQuantize(
        name="e5m2_e5m2_f16",
        kind="per-tensor-quant",
        activation_dtype="float8_e5m2",
        weight_dtype="float8_e5m2",
        storage_dtype="float8_e5m2",
        model_dtype="float16",
        quantize_final_fc=False,
        quantize_embedding=False,
        quantize_linear=True,
        use_scale=False,
    ),
    "e4m3_e4m3_f16": PerTensorQuantize(
        name="e4m3_e4m3_f16",
        kind="per-tensor-quant",
        activation_dtype="float8_e4m3fn",
        weight_dtype="float8_e4m3fn",
        storage_dtype="float8_e4m3fn",
        model_dtype="float16",
        quantize_final_fc=False,
        quantize_embedding=False,
        quantize_linear=True,
        use_scale=True,
        calibration_mode="inference",
    ),
    "e4m3_e4m3_f16_max_calibrate": PerTensorQuantize(
        name="e4m3_e4m3_f16_max_calibrate",
        kind="per-tensor-quant",
        activation_dtype="float8_e4m3fn",
        weight_dtype="float8_e4m3fn",
        storage_dtype="float8_e4m3fn",
        model_dtype="float16",
        quantize_final_fc=False,
        quantize_embedding=False,
        quantize_linear=True,
        use_scale=True,
        calibration_mode="max",
    ),
    "fp8_e4m3fn_bf16_block_scale": BlockScaleQuantize(
        name="fp8_e4m3fn_bf16_block_scale",
        kind="block-scale-quant",
        weight_dtype="float8_e4m3fn",
        model_dtype="bfloat16",
    ),
    "fp8_e4m3fn_bf16_block_scale_static_activation": BlockScaleQuantize(
        name="fp8_e4m3fn_bf16_block_scale_static_activation",
        kind="block-scale-quant",
        weight_dtype="float8_e4m3fn",
        model_dtype="bfloat16",
        use_activation_scale=True,
    ),
}
