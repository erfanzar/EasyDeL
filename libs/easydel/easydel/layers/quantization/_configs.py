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

"""Quantization configuration types, matmul presets, and ejkernel parameter resolution."""

from __future__ import annotations

import dataclasses
import enum
import typing as tp
from dataclasses import dataclass, field

from eformer.loggings import get_logger

from easydel.utils.compiling_utils import hash_fn

logger = get_logger(__name__)

_DEFAULT_EXCLUDED_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "codec_head",
    "value_head",
    "classifier",
    "norm",
    "hyper_connection",
)

_DEFAULT_EXCLUDED_SEGMENTS: tuple[str, ...] = (
    "router",
    "gate",
    "shared_expert_gate",
    "output_gate",
    "indexer",
    "compressor",
    "compressor_adapter",
    "ple",
    "per_layer_input_gate",
    "per_layer_model_projection",
    "per_layer_projection",
    "engram",
    "attn_hc",
    "ffn_hc",
    "hc_head",
    "attention_residual_gate",
    "feedforward_residual_gate",
    "forget_gate_proj",
    "message_gate_proj",
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
    "kv_b_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
    "f_a_proj",
    "f_b_proj",
    "b_proj",
    "g_a_proj",
    "g_b_proj",
    "conv1d",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "weight_proj",
    "sink_proj",
    "dt_proj",
    "x_proj",
    "mtp",
    "visual",
    "vision",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "vision_adapter",
    "vision_projection",
    "visual_projection",
    "audio",
    "audio_tower",
    "audio_model",
    "audio_encoder",
    "multi_modal_projector",
    "mm_projector",
    "merger",
    "patch_merger",
    "aligner",
)

_DEFAULT_SUBSTRING_RE = "|".join(_DEFAULT_EXCLUDED_SUBSTRINGS)
_DEFAULT_SEGMENT_RE = "|".join(_DEFAULT_EXCLUDED_SEGMENTS)

DEFAULT_QUANTIZATION_PATTERN = (
    rf"^(?!.*(?:{_DEFAULT_SUBSTRING_RE}))"
    rf"(?!.*(?:^|[./])(?:{_DEFAULT_SEGMENT_RE})(?:[./]|$)).*$"
)
"""Safe default regex pattern selecting quantizable backbone projections."""


class QuantizationType(enum.StrEnum):
    """Supported quantization data types."""

    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    NVFP8 = "nvfp8"
    NVFP4 = "nvfp4"
    NF4 = "nf4"
    AFFINE = "affine"
    INT8 = "int8"
    CHANNELWISE = "channelwise"
    TERNARY = "ternary"
    BINARY = "binary"
    TURBOQUANT = "turboquant"


MATMUL_PRESETS: dict[str, tuple[int, int]] = {
    "w4a16": (4, 16),
    "w8a16": (8, 16),
    "w4a8": (4, 8),
    "w4a4": (4, 4),
    "w8a8": (8, 8),
}
"""Integer matmul presets ``name -> (weight_bits, activation_bits)`` expanding to explicit channelwise configs."""

_VALID_GROUP_SIZES = frozenset({16, 32, 64, 128, 256, 512, 1024})
_FIXED_EJKERNEL_SPECS: dict[QuantizationType, tuple[str, int, int]] = {
    QuantizationType.MXFP4: ("mxfp4", 32, 4),
    QuantizationType.NVFP4: ("nvfp4", 16, 4),
    QuantizationType.MXFP8: ("mxfp8", 32, 8),
    QuantizationType.NVFP8: ("nvfp8", 16, 8),
}
_JAX_NATIVE_DTYPE_NAMES: dict[QuantizationType, str] = {
    QuantizationType.MXFP4: "float4_e2m1fn",
    QuantizationType.MXFP8: "float8_e5m2",
    QuantizationType.NVFP8: "float8_e4m3",
}


def explicit_activation_kwargs(config: tp.Any) -> dict[str, bool | int]:
    """Return kernel overrides for an explicit activation contract; ``auto`` returns ``{}``."""
    if getattr(config, "activation_policy", "auto") != "explicit":
        return {}
    bits = config.activation_bits
    return {
        "quantize_activations": bits != 16,
        "activation_bits": 8 if bits == 16 else int(bits),
        "prefill_threshold": 0,
    }


@dataclass
class QuantizationConfig:
    """Configuration for model weight quantization behavior."""

    dtype: QuantizationType | str = QuantizationType.NF4
    runtime_dtype: QuantizationType | str | None = None
    group_size: int | None = None
    bits: int | None = None
    activation_bits: int | None = None
    simulate: bool = False
    jax_native: bool = False
    pattern: str = field(default=DEFAULT_QUANTIZATION_PATTERN)
    activation_policy: tp.Literal["auto", "explicit"] = "auto"

    def __post_init__(self):
        """Normalize string dtypes/presets, cast optional integer knobs, and validate contracts."""
        if isinstance(self.dtype, str) and self.dtype.lower() in MATMUL_PRESETS:
            preset = self.dtype.lower()
            weight_bits, act_bits = MATMUL_PRESETS[preset]
            if self.bits is not None and int(self.bits) != weight_bits:
                raise ValueError(f"dtype={preset!r} implies bits={weight_bits}, got bits={self.bits}.")
            if self.activation_bits is not None and int(self.activation_bits) != act_bits:
                raise ValueError(
                    f"dtype={preset!r} implies activation_bits={act_bits}, got activation_bits={self.activation_bits}."
                )
            if self.activation_policy not in ("auto", "explicit"):
                raise ValueError("activation_policy must be 'auto' or 'explicit'.")
            self.dtype = QuantizationType.CHANNELWISE
            self.bits = weight_bits
            self.activation_bits = act_bits
            self.activation_policy = "explicit"
        if isinstance(self.dtype, str):
            self.dtype = QuantizationType(self.dtype)
        if isinstance(self.runtime_dtype, str):
            self.runtime_dtype = QuantizationType(self.runtime_dtype)
        if self.group_size is not None:
            self.group_size = int(self.group_size)
        if self.bits is not None:
            self.bits = int(self.bits)
        self.jax_native = bool(self.jax_native)
        if self.pattern is None or (isinstance(self.pattern, str) and self.pattern.strip().lower() in {"", "auto"}):
            self.pattern = DEFAULT_QUANTIZATION_PATTERN
        if self.activation_bits not in (None, 4, 8, 16):
            raise ValueError("activation_bits must be None, 4, 8, or 16.")
        if self.activation_policy not in ("auto", "explicit"):
            raise ValueError("activation_policy must be 'auto' or 'explicit'.")
        if self.activation_policy == "explicit":
            if self.activation_bits is None:
                raise ValueError("explicit activation_policy requires activation_bits.")
            if self.dtype != QuantizationType.CHANNELWISE or self.runtime_dtype not in (
                None,
                QuantizationType.CHANNELWISE,
            ):
                raise ValueError("explicit activation_policy requires channelwise storage and runtime dispatch.")
            if self.simulate or self.jax_native:
                raise ValueError("explicit activation_policy does not support simulate or jax_native dispatch.")
            weight_bits = 8 if self.bits is None else self.bits
            if weight_bits not in (4, 8):
                raise ValueError("explicit channelwise weight bits must be 4 or 8.")
            if self.activation_bits == 4 and weight_bits != 4:
                raise ValueError("activation_bits=4 requires channelwise weight bits=4.")

    @classmethod
    def coerce(
        cls,
        data: QuantizationConfig | tp.Mapping[str, tp.Any] | None,
        *,
        strict: bool = True,
    ) -> QuantizationConfig | None:
        """Coerce a mapping into a :class:`QuantizationConfig`, rejecting/dropping HF checkpoint descriptors."""
        if data is None or isinstance(data, cls) or not isinstance(data, tp.Mapping):
            return data
        data = dict(data)
        fields = {f.name for f in dataclasses.fields(cls)}
        known = {key: value for key, value in data.items() if key in fields}
        unknown = sorted(set(data) - fields)
        if not unknown:
            return cls(**known)
        if "quant_method" in data:
            if strict:
                raise ValueError(
                    "quantization_config looks like a Hugging Face checkpoint-format descriptor "
                    f"(keys {unknown}); it cannot be used as an EasyDeL load-time quantization request. "
                    f"Pass a dict with QuantizationConfig fields ({sorted(fields)}) instead."
                )
            logger.info(
                "Dropping quantization_config keys %s: a Hugging Face checkpoint-format descriptor "
                "(quant_method=%r) describing how the source checkpoint stored its weights, not an "
                "EasyDeL load-time quantization request. Pass quantization_config=QuantizationConfig(...) "
                "with apply_quantization=True to quantize on load.",
                unknown,
                data["quant_method"],
            )
            return None
        if strict:
            raise ValueError(f"Unknown quantization_config keys {unknown}; expected a subset of {sorted(fields)}.")
        logger.warning("Dropping unknown quantization_config keys %s; keeping %s.", unknown, sorted(known))
        return cls(**known)

    @classmethod
    def for_matmul(cls, mode: str) -> QuantizationConfig:
        """Build an explicit channelwise integer matmul preset (``w4a16``, ``w8a16``, ``w4a8``, ``w4a4``, ``w8a8``)."""
        if mode not in MATMUL_PRESETS:
            raise ValueError(f"Unsupported integer matmul mode: {mode!r}. Expected one of {tuple(MATMUL_PRESETS)}.")
        weight_bits, activation_bits = MATMUL_PRESETS[mode]
        return cls(
            dtype=QuantizationType.CHANNELWISE,
            bits=weight_bits,
            activation_bits=activation_bits,
            activation_policy="explicit",
        )

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize to a JSON-safe mapping."""
        return {
            "dtype": self.dtype.value if isinstance(self.dtype, QuantizationType) else self.dtype,
            "runtime_dtype": (
                self.runtime_dtype.value if isinstance(self.runtime_dtype, QuantizationType) else self.runtime_dtype
            ),
            "group_size": self.group_size,
            "bits": self.bits,
            "activation_bits": self.activation_bits,
            "activation_policy": self.activation_policy,
            "simulate": self.simulate,
            "jax_native": self.jax_native,
            "pattern": self.pattern,
        }

    @classmethod
    def from_dict(cls, data: tp.Mapping[str, tp.Any]) -> QuantizationConfig:
        """Rebuild from a mapping produced by :meth:`to_dict`, ignoring unknown keys."""
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in fields})

    __hash__ = hash_fn


def _is_auto_quantization_pattern(pattern: str | None) -> bool:
    if pattern is None:
        return True
    if not isinstance(pattern, str):
        return False
    stripped = pattern.strip()
    return stripped == "" or stripped.lower() == "auto" or pattern == DEFAULT_QUANTIZATION_PATTERN


def _quantization_dtype_label(config: QuantizationConfig | None) -> str:
    if config is None:
        return QuantizationType.INT8.value
    if (
        config.dtype == QuantizationType.CHANNELWISE
        and config.activation_policy == "explicit"
        and config.activation_bits in (4, 8, 16)
    ):
        weight_bits = 8 if config.bits is None else int(config.bits)
        preset = f"w{weight_bits}a{int(config.activation_bits)}"
        if preset in MATMUL_PRESETS:
            return preset
    return config.dtype.value if isinstance(config.dtype, QuantizationType) else str(config.dtype)


def resolve_quantization_pattern(
    config: QuantizationConfig | tp.Mapping[str, tp.Any] | None = None,
    target: tp.Any = None,
    *,
    pattern: str | None = None,
) -> str:
    """Resolve the effective layer-selection regex for a model or config."""
    if isinstance(config, tp.Mapping):
        config = QuantizationConfig.coerce(config, strict=True)
    if pattern is not None and not _is_auto_quantization_pattern(pattern):
        return pattern
    if pattern is None and config is not None and not _is_auto_quantization_pattern(config.pattern):
        return config.pattern

    if target is not None:
        model_config = getattr(target, "config", target)
        candidates: list[tp.Any] = []
        get_text = getattr(model_config, "get_text_config", None)
        if callable(get_text):
            try:
                text_config = get_text()
            except Exception:
                text_config = None
            if text_config is not None:
                candidates.append(text_config)
        if model_config is not None and model_config not in candidates:
            candidates.append(model_config)

        dtype_label = _quantization_dtype_label(config)
        for candidate in candidates:
            hook = getattr(candidate, "default_quantization_pattern", None)
            if callable(hook):
                resolved = hook(dtype_label)
                if isinstance(resolved, str) and resolved.strip() and resolved.strip().lower() != "auto":
                    return resolved

    return DEFAULT_QUANTIZATION_PATTERN


def resolve_ejkernel_quant_params(config: QuantizationConfig) -> tuple[str, int, int, bool]:
    """Map an EasyDeL :class:`QuantizationConfig` onto ``(mode, group_size, bits, needs_biases)``."""
    dtype = QuantizationType(config.dtype) if isinstance(config.dtype, str) else config.dtype

    if dtype == QuantizationType.CHANNELWISE:
        bits = 8 if config.bits is None else int(config.bits)
        if bits not in {4, 8}:
            raise ValueError(f"channelwise quantization supports bits in {{4, 8}}, got {bits}.")
        return "channelwise", 0, bits, False

    if dtype in {QuantizationType.AFFINE, QuantizationType.INT8}:
        bits = (8 if dtype == QuantizationType.INT8 else 4) if config.bits is None else int(config.bits)
        group_size = 64 if config.group_size is None else int(config.group_size)
        if group_size not in _VALID_GROUP_SIZES:
            raise ValueError("affine mode supports group_size in {16, 32, 64, 128, 256, 512, 1024}.")
        if bits not in {2, 3, 4, 5, 6, 7, 8}:
            raise ValueError("affine mode supports bits in {2, 3, 4, 5, 6, 7, 8}.")
        return "affine", group_size, bits, True

    if dtype == QuantizationType.NF4:
        bits = 4 if config.bits is None else int(config.bits)
        if bits != 4:
            raise ValueError("nf4 requires bits=4.")
        group_size = 64 if config.group_size is None else int(config.group_size)
        if group_size not in _VALID_GROUP_SIZES:
            raise ValueError("nf4 mode supports group_size in {16, 32, 64, 128, 256, 512, 1024}.")
        return "nf4", group_size, 4, False

    if fixed := _FIXED_EJKERNEL_SPECS.get(dtype):
        mode, req_gs, req_bits = fixed
        group_size = req_gs if config.group_size is None else int(config.group_size)
        bits = req_bits if config.bits is None else int(config.bits)
        if group_size != req_gs or bits != req_bits:
            raise ValueError(f"{mode} requires group_size={req_gs} and bits={req_bits}.")
        return mode, req_gs, req_bits, False

    raise ValueError(f"Unsupported quantization type for ejkernel: {dtype}")


def resolve_jax_native_dtype(dtype: QuantizationType | str | None):
    """Map an EasyDeL quantization type onto its native ``jax.numpy`` dtype, or ``None``."""
    if dtype is None:
        return None
    dtype = QuantizationType(dtype) if isinstance(dtype, str) else dtype
    dtype_name = _JAX_NATIVE_DTYPE_NAMES.get(dtype)
    if dtype_name is None:
        return None
    try:
        import jax.numpy as jnp
    except Exception:
        return None
    return getattr(jnp, dtype_name, None)
