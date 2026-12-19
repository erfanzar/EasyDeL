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

"""Registered adapters for pre-quantized Hub checkpoint formats."""

from __future__ import annotations

import re
import typing as tp

import jax
import jax.numpy as jnp
from eformer.loggings import get_logger

from .._configs import QuantizationType
from ._adapter import (
    CheckpointQuantAdapter,
    ConfigParse,
    DeclarativeCheckpointAdapter,
    build_affine_spec,
    parse_activation_policy,
    parse_ignore_rules,
    register_adapter,
)
from ._canonical import ActivationPolicy, CanonicalQuantizedWeight, QuantSpec, SourceFormat
from ._codecs import (
    decode_awq_int4,
    decode_compressed_int4,
    decode_gptq_int4,
    decode_mxfp4,
    decode_nvfp4,
    decode_scaled_elements,
)

logger = get_logger(__name__)

# Backward-compatible private helper aliases.
_ignore_rules = parse_ignore_rules
_activation_policy = parse_activation_policy
_affine_spec = build_affine_spec


@register_adapter("fp8", "deepseek_v4_mixed", overwrite=True)
class ScaledElementsAdapter(CheckpointQuantAdapter):
    """FP8 (per-tensor, per-channel, 2-D block) and DeepSeek-V4 mixed fp8/MXFP4-expert checkpoints."""

    float8_target: tp.ClassVar[QuantizationType] = QuantizationType.AFFINE
    float8_group_size: tp.ClassVar[int] = 128
    expert_pattern: tp.ClassVar[str] = r"(?:^|\.)experts\.\d+\."

    @classmethod
    def parse_config(cls, quant_config):
        block_size = quant_config.get("weight_block_size")
        dense = ConfigParse(
            default=SourceFormat(
                quant_method="fp8",
                weight_dtype="float8_e4m3fn",
                block_shape=tuple(int(dim) for dim in block_size) if block_size else None,
                activation=parse_activation_policy(quant_config.get("activation_scheme")),
                raw=dict(quant_config),
            ),
            ignored=parse_ignore_rules(quant_config),
        )
        if str(quant_config.get("expert_dtype", "") or "").lower() not in ("fp4", "float4", "mxfp4"):
            return dense
        expert_source = SourceFormat(
            quant_method="mxfp4", weight_dtype="float4_e2m1fn", group_size=32, raw=dict(quant_config)
        )
        return ConfigParse(
            default=dense.default,
            overrides=((cls.expert_pattern, expert_source), *dense.overrides),
            ignored=dense.ignored,
        )

    @staticmethod
    def _is_mixed_experts(source: SourceFormat) -> bool:
        return bool(source.raw.get("expert_dtype"))

    @classmethod
    def target_spec(cls, source, *, expert_dim=False):
        if source.quant_method == "mxfp4":
            return Mxfp4Adapter.target_spec(source, expert_dim=expert_dim)
        target = cls.float8_target
        if target is QuantizationType.AFFINE:
            return build_affine_spec(
                bits=8, group_size=cls.float8_group_size, expert_dim=expert_dim, activation=source.activation
            )
        return QuantSpec(
            dtype=target,
            group_size=32 if target is QuantizationType.MXFP8 else 16,
            bits=8,
            expert_dim=expert_dim,
            activation=source.activation,
        )

    @classmethod
    def source_suffixes(cls, source):
        if source.quant_method == "mxfp4":
            suffixes: tuple[str, ...] = Mxfp4Adapter.source_suffixes(source)
        else:
            scale_name = "weight_scale_inv" if source.is_block_scaled else "weight_scale"
            suffixes = ("weight", scale_name)
            if source.activation.kind.value == "static":
                suffixes = (*suffixes, "input_scale")
        if not cls._is_mixed_experts(source):
            return tuple(suffixes)
        return tuple("scale" if suffix.startswith("weight_scale") else suffix for suffix in suffixes)

    @classmethod
    def to_canonical(cls, tensors, *, source, target):
        if source.quant_method == "mxfp4" or "scale" in tensors:
            tensors = dict(tensors)
            scale = tensors.pop("scale", None)
            delegate_suffixes = (
                Mxfp4Adapter.source_suffixes(source)
                if source.quant_method == "mxfp4"
                else ("weight", "weight_scale_inv" if source.is_block_scaled else "weight_scale")
            )
            if scale is not None:
                tensors[delegate_suffixes[1]] = scale
            if source.quant_method == "mxfp4":
                weight = tensors.get("weight")
                if weight is not None and jnp.dtype(weight.dtype) == jnp.int8:
                    tensors["weight"] = jax.lax.bitcast_convert_type(weight, jnp.uint8)
                return Mxfp4Adapter.to_canonical(tensors, source=source, target=target)
        scale_name = "weight_scale_inv" if source.is_block_scaled else "weight_scale"
        dense = decode_scaled_elements(
            tensors["weight"],
            tensors[scale_name],
            block_shape=source.block_shape,
            scale_fmt=source.raw.get("scale_fmt"),
        )
        return CanonicalQuantizedWeight.from_dense(dense, spec=target, activation_scale=tensors.get("input_scale"))


@register_adapter("awq", "auto_awq", overwrite=True)
class AwqAdapter(DeclarativeCheckpointAdapter):
    """AWQ ``uint4`` checkpoints with per-group scales and optional packed zero-points."""

    source_method = "awq"
    source_weight_dtype = "uint4"
    default_group_size = 128
    target_dtype = QuantizationType.AFFINE
    target_bits = 4

    @classmethod
    def _build_source_format(cls, quant_config):
        has_zp = bool(quant_config.get("zero_point", True))
        return SourceFormat(
            quant_method="awq",
            weight_dtype="uint4",
            group_size=int(quant_config.get("group_size", 128)),
            symmetric=not has_zp,
            has_zero_point=has_zp,
            raw=dict(quant_config),
        )

    @classmethod
    def source_suffixes(cls, source):
        return ("qweight", "scales", "qzeros") if source.has_zero_point else ("qweight", "scales")

    @classmethod
    def _decode_dense(cls, tensors, source):
        del source
        return decode_awq_int4(tensors["qweight"], tensors["scales"], tensors.get("qzeros"))


@register_adapter("gptq", overwrite=True)
class GptqAdapter(DeclarativeCheckpointAdapter):
    """GPTQ 2/3/4/8-bit checkpoints, including act-order (``desc_act``)."""

    source_method = "gptq"
    default_group_size = 128
    target_dtype = QuantizationType.AFFINE
    target_bits = 4

    @classmethod
    def _build_source_format(cls, quant_config):
        bits = int(quant_config.get("bits", 4))
        if bits not in (2, 3, 4, 8):
            raise ValueError(f"GPTQ checkpoints support source bits in {{2, 3, 4, 8}}, got {bits}.")
        return SourceFormat(
            quant_method="gptq",
            weight_dtype=f"uint{bits}",
            group_size=int(quant_config.get("group_size", 128)),
            symmetric=bool(quant_config.get("sym", True)),
            has_zero_point=True,
            raw=dict(quant_config),
        )

    @classmethod
    def source_suffixes(cls, source):
        return (
            ("qweight", "scales", "qzeros", "g_idx")
            if source.raw.get("desc_act", False)
            else ("qweight", "scales", "qzeros")
        )

    @classmethod
    def _decode_dense(cls, tensors, source):
        return decode_gptq_int4(
            tensors["qweight"],
            tensors["scales"],
            tensors.get("qzeros"),
            g_idx=tensors.get("g_idx"),
            bits=int(source.raw.get("bits", 4)),
        )


@register_adapter("mxfp4", "gpt_oss_mxfp4", overwrite=True)
class Mxfp4Adapter(DeclarativeCheckpointAdapter):
    """MXFP4 checkpoints: E2M1 elements with E8M0 shared exponents."""

    source_method = "mxfp4"
    source_weight_dtype = "float4_e2m1fn"
    default_group_size = 32
    target_dtype = QuantizationType.MXFP4
    target_group_size = 32
    target_bits = 4
    base_suffixes = ("weight", "weight_scale")

    @classmethod
    def _decode_dense(cls, tensors, source):
        del source
        return decode_mxfp4(tensors["weight"], tensors["weight_scale"])


@register_adapter("modelopt_fp4", "nvfp4", overwrite=True)
class Nvfp4Adapter(DeclarativeCheckpointAdapter):
    """NVFP4 checkpoints: E2M1 elements, E4M3 block scales, and FP32 global ``output_scale``."""

    source_method = "modelopt_fp4"
    source_weight_dtype = "float4_e2m1fn"
    default_group_size = 16
    has_global_scale = True
    read_activation_scheme = True
    target_dtype = QuantizationType.NVFP4
    target_group_size = 16
    target_bits = 4
    base_suffixes = ("weight", "weight_scale", "weight_scale_2")
    static_activation_suffix = "input_scale"

    @classmethod
    def _decode_dense(cls, tensors, source):
        del source
        return decode_nvfp4(tensors["weight"], tensors["weight_scale"])

    @classmethod
    def _extract_output_scale(cls, tensors, source):
        del source
        return jnp.asarray(tensors["weight_scale_2"]).astype(jnp.float32).reshape(-1)[0]


@register_adapter("compressed-tensors", "compressed_tensors", overwrite=True)
class CompressedTensorsAdapter(CheckpointQuantAdapter):
    """compressed-tensors checkpoints with per-group heterogeneous weight/activation schemes."""

    @classmethod
    def parse_config(cls, quant_config):
        ignored = parse_ignore_rules(quant_config)
        default: SourceFormat | None = None
        overrides: list[tuple[str, SourceFormat]] = []
        for group_name, group in (quant_config.get("config_groups") or {}).items():
            source = cls._source_from_group(group.get("weights") or {}, group.get("input_activations"), quant_config)
            targets = [str(target) for target in (group.get("targets") or ())]
            if any(_is_class_name(target) for target in targets):
                if default is not None:
                    logger.warning(
                        "compressed-tensors declares multiple catch-all config groups; %s overrides the earlier one.",
                        group_name,
                    )
                default = source
            for target in targets:
                if not _is_class_name(target):
                    overrides.append((target[3:] if target.startswith("re:") else re_escape_path(target), source))
        return ConfigParse(default=default, overrides=tuple(overrides), ignored=ignored)

    @classmethod
    def _source_from_group(cls, weights, activations, quant_config) -> SourceFormat:
        num_bits = int(weights.get("num_bits", 8))
        weight_type = str(weights.get("type", "int")).lower()
        block = weights.get("block_structure")
        group_size = weights.get("group_size")
        symmetric = bool(weights.get("symmetric", True))
        if not symmetric:
            raise NotImplementedError(
                f"compressed-tensors group declares symmetric=false (type={weight_type!r}, "
                f"num_bits={num_bits}), which ships a weight_zero_point tensor. This adapter reads only "
                f"weight_packed/weight and weight_scale, so the zero-point would be silently dropped. "
                f"Load a symmetric checkpoint, or add zero-point decoding to CompressedTensorsAdapter."
            )
        if activations is None:
            activation = ActivationPolicy.none()
        else:
            act_dtype = "int8" if str(activations.get("type", "int")).lower() == "int" else "fp8_e4m3"
            activation = parse_activation_policy(
                "dynamic" if activations.get("dynamic", True) else "static", dtype=act_dtype
            )
        return SourceFormat(
            quant_method="compressed-tensors",
            weight_dtype=f"{weight_type}{num_bits}",
            block_shape=tuple(int(dim) for dim in block) if block else None,
            group_size=int(group_size) if group_size else None,
            symmetric=symmetric,
            has_zero_point=not symmetric,
            has_global_scale=weight_type == "float" and num_bits == 4,
            activation=activation,
            raw={"weights": dict(weights), "quantization_config": dict(quant_config)},
        )

    @classmethod
    def _encoding(cls, source: SourceFormat) -> str:
        weights = source.raw.get("weights", {})
        num_bits = int(weights.get("num_bits", 8))
        weight_type = str(weights.get("type", "int")).lower()
        if weight_type == "float" and num_bits in (4, 8):
            return "nvfp4" if num_bits == 4 else "fp8"
        if num_bits in (4, 8):
            return f"int{num_bits}"
        raise NotImplementedError(f"compressed-tensors scheme type={weight_type!r} num_bits={num_bits} has no decoder.")

    @classmethod
    def target_spec(cls, source, *, expert_dim=False):
        encoding = cls._encoding(source)
        if encoding == "nvfp4":
            return QuantSpec(
                dtype=QuantizationType.NVFP4, group_size=16, bits=4, expert_dim=expert_dim, activation=source.activation
            )
        if encoding == "fp8":
            return ScaledElementsAdapter.target_spec(source, expert_dim=expert_dim)
        return build_affine_spec(
            bits=8 if encoding == "int8" else 4,
            group_size=source.group_size,
            expert_dim=expert_dim,
            activation=source.activation,
        )

    @classmethod
    def source_suffixes(cls, source):
        encoding = cls._encoding(source)
        if encoding == "nvfp4":
            return ("weight_packed", "weight_scale", "weight_global_scale")
        if encoding == "int4":
            return ("weight_packed", "weight_scale")
        return ("weight", "weight_scale")

    @classmethod
    def to_canonical(cls, tensors, *, source, target):
        encoding = cls._encoding(source)
        if encoding == "nvfp4":
            dense = decode_nvfp4(tensors["weight_packed"], tensors["weight_scale"])
            global_scale = jnp.asarray(tensors["weight_global_scale"]).astype(jnp.float32).reshape(-1)[0]
            return CanonicalQuantizedWeight.from_dense(dense, spec=target, output_scale=1.0 / global_scale)
        if encoding == "int4":
            dense = decode_compressed_int4(tensors["weight_packed"], tensors["weight_scale"])
            return CanonicalQuantizedWeight.from_dense(dense, spec=target)
        dense = decode_scaled_elements(tensors["weight"], tensors["weight_scale"], block_shape=source.block_shape)
        return CanonicalQuantizedWeight.from_dense(dense, spec=target)


def _is_class_name(target: str) -> bool:
    return bool(target) and not target.startswith("re:") and "." not in target and target[0].isupper()


def re_escape_path(target: str) -> str:
    """Turn a literal module target into a regex matching it as a path suffix."""
    return rf"(^|\.){re.escape(target)}$"


DeepseekV4MixedAdapter = ScaledElementsAdapter
