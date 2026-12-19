# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module-path quantized training (QT/QAT) wiring onto :mod:`spectrax.quantization`."""

from __future__ import annotations

import dataclasses
import typing as tp

import spectrax as spx
from eformer.loggings import get_logger
from eformer.paths import ePath

from ._configs import DEFAULT_QUANTIZATION_PATTERN, QuantizationConfig, QuantizationType, resolve_ejkernel_quant_params

if tp.TYPE_CHECKING:
    from easydel.infra.base_module import EasyDeLBaseModule

logger = get_logger("easydel.quantization.quantized_training")

__all__ = [
    "DEFAULT_QUANTIZED_MODULE_PATH",
    "apply_quantization_rules",
    "build_quantization_provider",
    "quantization_config_to_rule",
    "weight_gradient_tile_size",
]

DEFAULT_QUANTIZED_MODULE_PATH = DEFAULT_QUANTIZATION_PATTERN
_QUANTIZED_OP_NAMES: tuple[str, ...] = ("dot_general", "ragged_dot")


def quantization_config_to_rule(
    config: QuantizationConfig,
    *,
    module_path: str = DEFAULT_QUANTIZED_MODULE_PATH,
    op_names: tp.Sequence[str] = _QUANTIZED_OP_NAMES,
) -> spx.quantization.QuantRule:
    """Translate a :class:`QuantizationConfig` into a :class:`spectrax.quantization.QuantRule`."""
    dtype = config.dtype
    if dtype not in (QuantizationType.INT8, QuantizationType.CHANNELWISE, QuantizationType.AFFINE, QuantizationType.NF4):
        raise ValueError(
            f"{dtype} has no quantized-training equivalent in the rule schema. "
            f"Supported for training: int8, channelwise, affine, nf4. "
            f"Microscaling and TurboQuant formats remain post-training only."
        )
    _, group_size, bits, _ = resolve_ejkernel_quant_params(config)
    weight_qtype = "nf4" if dtype is QuantizationType.NF4 else spx.quantization.resolve_qtype(bits)
    tile_size = None if dtype is QuantizationType.CHANNELWISE else group_size
    act_qtype = (
        spx.quantization.resolve_qtype(config.activation_bits)
        if config.activation_policy == "explicit" and config.activation_bits in (4, 8)
        else None
    )
    return spx.quantization.QuantRule(
        module_path=module_path,
        op_names=tuple(op_names),
        weight_qtype=weight_qtype,
        act_qtype=act_qtype,
        tile_size=tile_size,
        weight_calibration_method="affine" if dtype in (QuantizationType.AFFINE, QuantizationType.INT8) else "absmax",
    )


def weight_gradient_tile_size(shard_count: int | None) -> float | None:
    """Convert a contraction shard count into a reciprocal backward weight-gradient tile size."""
    return None if shard_count is None or shard_count <= 1 else 1.0 / shard_count


def build_quantization_provider(
    quantization: str | QuantizationConfig | spx.quantization.QuantProvider,
    *,
    quant_cfg_path: str | None = None,
    module_path: str = DEFAULT_QUANTIZED_MODULE_PATH,
    tile_size: int | float | None = None,
    quantize_backward: bool = True,
    weight_gradient_shard_count: int | None = None,
    op_names: tp.Sequence[str] = _QUANTIZED_OP_NAMES,
) -> spx.quantization.QuantProvider:
    """Build a :class:`spectrax.quantization.QuantProvider` from a preset, config, provider, or ``intmp`` JSON."""
    if isinstance(quantization, spx.quantization.QuantProvider):
        return quantization
    if isinstance(quantization, QuantizationConfig):
        return spx.quantization.QuantProvider(
            [quantization_config_to_rule(quantization, module_path=module_path, op_names=op_names)]
        )
    if quantization == "intmp":
        if quant_cfg_path is None:
            raise ValueError(
                "quantization='intmp' selects a per-module mixed-precision config but no quant_cfg_path was given. "
                "Point it at a JSON file mapping module-path patterns to {w_bits, a_bits, w_scale, a_scale, "
                "tile_size} entries."
            )
        import json

        return spx.quantization.QuantProvider.from_intmp(
            json.loads(ePath(quant_cfg_path).read_text()), op_names=op_names
        )

    provider = spx.quantization.QuantProvider.from_preset(
        quantization,
        module_path=module_path,
        tile_size=tile_size,
        quantize_backward=quantize_backward,
        op_names=op_names,
    )
    bwd_tile_size = weight_gradient_tile_size(weight_gradient_shard_count)
    if bwd_tile_size is None:
        return provider
    return spx.quantization.QuantProvider(
        [dataclasses.replace(rule, bwd_weight_grad_tile_size=bwd_tile_size) for rule in provider.rules]
    )


def apply_quantization_rules(
    model: EasyDeLBaseModule,
    quantization: str | QuantizationConfig | spx.quantization.QuantProvider,
    *,
    quant_cfg_path: str | None = None,
    module_path: str = DEFAULT_QUANTIZED_MODULE_PATH,
    tile_size: int | float | None = None,
    quantize_backward: bool = True,
    weight_gradient_shard_count: int | None = None,
    op_names: tp.Sequence[str] = _QUANTIZED_OP_NAMES,
    strict: bool = True,
) -> EasyDeLBaseModule:
    """Stamp quantization rules onto ``model`` in place (must be called before ``to_state()``)."""
    provider = build_quantization_provider(
        quantization,
        quant_cfg_path=quant_cfg_path,
        module_path=module_path,
        tile_size=tile_size,
        quantize_backward=quantize_backward,
        weight_gradient_shard_count=weight_gradient_shard_count,
        op_names=op_names,
    )
    spx.quantization.quantize_model(model, provider, op_names=op_names, strict=strict)

    quantized_paths = [
        path
        for path, module in spx.iter_modules(model)
        if getattr(module, spx.quantization.PLAN_ATTRIBUTE, None) is not None
    ]
    narrow = any(rule.trains_in_narrow_precision for rule in provider.rules)
    logger.info(
        f"{'Quantized training' if narrow else 'Quantization-aware training'} enabled on "
        f"{len(quantized_paths)} module(s) via {provider!r}: "
        f"{'the matmul runs in the narrow type' if narrow else 'operands are discretized, the matmul stays wide'}. "
        f"Master weights stay full precision either way, so this does not reduce parameter memory."
    )
    return model
