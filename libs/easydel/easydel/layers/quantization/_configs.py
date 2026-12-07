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

"""Quantization configuration types and settings for EasyDeL.

This module defines the configuration classes and enumerations used to control
weight quantization behavior in EasyDeL models. It provides a flexible system
for specifying quantization types, block sizes, and layer selection patterns.

The module supports multiple quantization formats including:
    - NF4 (4-bit NormalFloat): QLoRA-style quantization with normal distribution
    - AFFINE: Scale+bias quantization with configurable bit-width (ejkernel)
    - INT8: 8-bit integer quantization
    - MXFP4/MXFP8: Microscaling floating-point formats
    - NVFP8: NVIDIA's FP8 format (E4M3)
    - Binary/Ternary: Extreme quantization for efficiency

Module-level constants:
    DEFAULT_QUANTIZATION_PATTERN: Safe default regex pattern for selecting
        layers to quantize. Quantizes heavy backbone projections while
        excluding sensitive or structurally non-quantizable layers (embeddings,
        norms, LM/output heads, MoE routers and scalar gates, sparse attention
        indexers and compressors, hyper-connection / residual mixing gates,
        PLE/Engram lookups, MLA ``kv_b_proj``, tiny linear-attention/SSM gate
        projections, MTP draft heads, and vision/audio multimodal towers).

Example:
    >>> from easydel.layers.quantization import QuantizationConfig, QuantizationType
    >>>
    >>> # Configure NF4 quantization (4-bit)
    >>> config = QuantizationConfig(
    ...     dtype=QuantizationType.NF4,
    ...     group_size=64,
    ...     simulate=False
    ... )
    >>>
    >>> # Configure INT8 quantization
    >>> config = QuantizationConfig(dtype=QuantizationType.INT8)

See Also:
    - easydel.layers.components.quants._quants: Quantization implementations
    - easydel.layers.components.quants._straight_through: STE functions
"""

from __future__ import annotations

import dataclasses
import enum
import typing as tp
from dataclasses import dataclass, field

from eformer.loggings import get_logger

from easydel.utils.compiling_utils import hash_fn

logger = get_logger(__name__)

# Substrings that always mark sensitive or non-quantizable modules regardless of
# surrounding tokens in the dotted/slashed module path.
_DEFAULT_EXCLUDED_SUBSTRINGS: tuple[str, ...] = (
    # Embeddings & vocabulary / classification heads
    "embed",
    "lm_head",
    "codec_head",
    "value_head",
    "classifier",
    # Normalization layers (1-D gains, no contraction)
    "norm",
    # Hyper-connection / residual-stream mixing modules
    "hyper_connection",
)

# Exact path segments (bounded by start/end or ``.`` / ``/``) excluded by the
# safe default pattern. Segment-bounding prevents accidental exclusions of heavy
# projections like ``gate_proj``, ``gate_up_proj``, ``q_b_proj``, or ``down_proj``.
_DEFAULT_EXCLUDED_SEGMENTS: tuple[str, ...] = (
    # MoE routers & scalar/output gates
    "router",
    "gate",
    "shared_expert_gate",
    "output_gate",
    # Sparse attention indexers & compressed-window compressors
    "indexer",
    "compressor",
    "compressor_adapter",
    # Per-layer embeddings & Engram memory lookup
    "ple",
    "per_layer_input_gate",
    "per_layer_model_projection",
    "per_layer_projection",
    "engram",
    # Manifold / attention residual mixing gates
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
    # MLA absorbed projection (weight is read directly, structurally unquantizable)
    "kv_b_proj",
    # Linear-attention / SSM tiny decay, beta, low-rank gate, and conv projections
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
    # Multi-token prediction (speculative draft) heads
    "mtp",
    # Vision, audio, and multimodal encoders / connectors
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
"""Safe default regex pattern selecting quantizable backbone projections.

Matches heavy dense, attention, linear-attention, and MoE projections while
excluding precision-sensitive or structurally non-quantizable layers across the
model zoo (embeddings, norms, LM/output heads, MoE routers and scalar gates,
sparse indexers/compressors, hyper-connection and residual mixing gates,
PLE/Engram lookups, MLA ``kv_b_proj``, tiny recurrent decay/beta/low-rank gate
projections, MTP draft heads, and multimodal vision/audio towers). Anchored with
``^...$`` so ``re.match``, ``re.search``, and ``re.fullmatch`` all agree on both
dot-joined and slash-joined module paths.
"""


class QuantizationType(enum.StrEnum):
    """Enumeration of supported quantization data types.

    This enum defines all quantization formats available in EasyDeL. Each format
    represents a different precision-memory tradeoff and may have different
    hardware support characteristics.

    Attributes:
        MXFP8: Microscaling FP8 format with shared exponent (E8M0 + E4M3 codes).
        MXFP4: Microscaling FP4 format (E2M1). Aggressive 4-bit float compression.
        NVFP8: NVIDIA FP8 format (E4M3). Optimized for NVIDIA hardware inference.
        NF4: 4-bit NormalFloat. QLoRA-style quantization with block-wise scaling.
            Best balance of quality and compression for LLM weights.
        AFFINE: Linear scale+bias quantization with configurable bit-width (2-8).
            This maps to ejkernel's affine mode and supports group_size + bits.
        INT8: 8-bit integer quantization. Widely supported, good inference speed.
            Alias for affine with bits=8 by default.
        TERNARY: 3-level quantization {-1, 0, 1}. Extreme compression with
            threshold-based discretization.
        BINARY: 2-level quantization {-1, 1}. Maximum compression using sign only.

    Example:
        >>> from easydel.layers.quantization import QuantizationType
        >>>
        >>> # Use NF4 for memory-efficient fine-tuning
        >>> quant_type = QuantizationType.NF4
        >>>
        >>> # Use INT8 for inference
        >>> quant_type = QuantizationType.INT8
        >>>
        >>> # Convert from string
        >>> quant_type = QuantizationType("nf4")

    Note:
        - NF4 and INT8 are the most commonly used formats for LLM deployment
        - Binary and Ternary provide extreme compression but with quality loss
        - MXFP formats are designed for hardware with microscaling support
    """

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
"""Integer matmul presets ``name -> (weight_bits, activation_bits)``; each expands to channelwise storage with an
explicit activation policy. Accepted by :meth:`QuantizationConfig.for_matmul` and as ``QuantizationConfig.dtype``."""


def explicit_activation_kwargs(config: tp.Any) -> dict[str, bool | int]:
    """Kernel overrides for an explicit activation contract; auto returns {}.

    A16 means no activation quantization (not a float dtype cast). A4/A8
    engage at every token count, including decode. The unused A16 kernel
    bit-width is 8 because integer backends accept only 4 or 8. Callers
    retain their own legacy defaults for auto and must suppress packed
    A4-only routes when explicit activation_bits is not 4.
    """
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
    """Configuration for model weight quantization behavior.

    This dataclass controls how weights are quantized during training and inference.
    It provides fine-grained control over quantization type, precision, and which
    layers are affected through regex pattern matching.

    Attributes:
        dtype: The quantization type to use. Can be a QuantizationType enum value
            or its string representation (e.g., "nf4", "int8"). Defaults to NF4.
        runtime_dtype: Optional alternative dtype for runtime computation. If set,
            weights are stored in `dtype` but computed in `runtime_dtype`. Useful
            for mixed-precision inference. Defaults to None (use dtype).
        group_size: Group size for quantization schemes. Used for NF4 and
            ejkernel modes (affine, mxfp, nvfp). Larger groups improve throughput
            but may reduce accuracy. Defaults depend on dtype (nf4/affine=64,
            mxfp4/mxfp8=32, nvfp8=16).
        bits: Bit-width for ejkernel affine quantization (2-8). If not provided,
            defaults are chosen per mode (affine: 4, int8: 8).
        activation_bits: Optional activation precision: 4, 8, or 16 bits.
            Defaults to None, leaving precision selection to the caller.
        activation_policy: ``"auto"`` preserves legacy activation selection,
            even when activation_bits is set. ``"explicit"`` requires
            activation_bits and records the requested precision (16 means
            unquantized activations). This is configuration metadata only;
            callers must honor the policy when selecting kernel dispatch.
        simulate: If True, uses straight-through estimation without actual bit
            packing. The quantization error is simulated but weights remain in
            original dtype. Useful for quantization-aware training (QAT) where
            gradients need to flow through. Defaults to False.
        jax_native: If True and the quantization type has a native JAX dtype
            (e.g., MXFP4/MXFP8/NVFP8), quantization uses `jnp.astype` instead
            of ejkernel. This applies even in simulation/QAT paths.
        pattern: Regex pattern for selecting which layers to quantize. Layers
            with names matching this pattern will be quantized. Omitting it or
            passing ``"auto"`` / ``None`` uses the safe automatic selection
            (preferring a model's ``default_quantization_pattern(dtype)`` hook
            when available and otherwise :data:`DEFAULT_QUANTIZATION_PATTERN`).

    Example:
        >>> from easydel.layers.quantization import QuantizationConfig, QuantizationType
        >>>
        >>> # NF4 quantization with 64-element groups (recommended for LLMs)
        >>> config = QuantizationConfig(
        ...     dtype=QuantizationType.NF4,
        ...     group_size=64
        ... )
        >>>
        >>> # INT8 quantization for inference
        >>> config = QuantizationConfig(dtype=QuantizationType.INT8)
        >>>
        >>> # Affine quantization with explicit group_size and bits (ejkernel)
        >>> config = QuantizationConfig(
        ...     dtype=QuantizationType.AFFINE,
        ...     group_size=64,
        ...     bits=4
        ... )
        >>>
        >>> # Binary quantization (extreme compression)
        >>> config = QuantizationConfig(dtype=QuantizationType.BINARY)
        >>>
        >>> # Simulation mode for QAT (no actual bit packing)
        >>> config = QuantizationConfig(
        ...     dtype=QuantizationType.NF4,
        ...     simulate=True
        ... )
        >>>
        >>> # Custom layer pattern (only quantize attention layers)
        >>> config = QuantizationConfig(
        ...     dtype=QuantizationType.INT8,
        ...     pattern=r".*attention.*"
        ... )

    Note:
        The config is hashable and can be used as a dictionary key or in sets.
        String dtype values are automatically converted to QuantizationType
        in __post_init__.

    See Also:
        - EasyQuantizer: High-level API for applying quantization to models
        - quantize: Function to quantize individual arrays
        - straight_through: STE wrapper for training with quantization
    """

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
        """Coerce string ``dtype`` values and integer-cast optional knobs.

        Normalizes ``dtype`` and ``runtime_dtype`` from their HuggingFace-style
        string form into :class:`QuantizationType`, and ensures
        ``group_size`` / ``bits`` are ``int`` when present.
        """
        if isinstance(self.dtype, str) and self.dtype.lower() in MATMUL_PRESETS:
            # ``dtype="w8a8"`` etc. is shorthand for the channelwise explicit-activation preset. Explicitly passed
            # bits / activation_bits / activation_policy must agree with it rather than be silently overridden.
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
        """Coerce a mapping into a :class:`QuantizationConfig` without guessing.

        Checkpoints converted from Hugging Face inherit the source repo's
        ``quantization_config`` block into their ``config.json``. That block
        (keys like ``quant_method``, ``activation_scheme``,
        ``weight_block_size``) describes how the SOURCE checkpoint stored its
        weights; it is consumed by the checkpoint-decoding path, and it is
        NOT an EasyDeL load-time quantization request. ``coerce`` therefore
        never turns a descriptor into a quantization instruction: lenient
        mode drops it (returns ``None``), strict mode rejects it with an
        explanation.

        Args:
            data: ``None``, an existing :class:`QuantizationConfig`, or a
                dict of field overrides.
            strict: If True, unknown keys raise ``ValueError`` (right for
                explicitly user-supplied overrides). If False, Hugging Face
                descriptors return ``None`` and other unknown keys are
                dropped with a warning (right for dicts inherited from a
                checkpoint's ``config.json``).

        Returns:
            QuantizationConfig | None: The coerced config. ``None`` only when
            *data* is ``None`` or, in lenient mode, a Hugging Face
            checkpoint-format descriptor.

        Raises:
            ValueError: In strict mode, when *data* is a dict carrying keys
                that are not :class:`QuantizationConfig` fields.
        """
        if data is None or isinstance(data, cls):
            return data
        if not isinstance(data, tp.Mapping):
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
    def for_matmul(cls, mode: str) -> "QuantizationConfig":
        """Record an explicit channelwise integer matmul precision preset.

        Supports W4A16, W8A16, W4A8, W4A4, and W8A8 via lowercase mode names
        (the same names are accepted as ``QuantizationConfig(dtype=...)``).
        A16 requests unquantized activations rather than legacy auto-selection.
        The dense channelwise and grouped (MoE) kernels honor every preset.
        """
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
        """Serialize to a JSON-safe mapping.

        Required for ``save_pretrained`` on a quantized model: applying
        quantization stores this object on ``config.quantization_config``, and
        the config is written out as JSON. The encoder used for EasyDeL
        configs delegates to ``to_dict`` when present, so defining it here is
        all that is needed — without it, saving any quantized model fails with
        ``Object of type QuantizationConfig is not JSON serializable``.

        Enum members are written as their string values so the result
        round-trips through :meth:`from_dict` and stays readable in
        ``config.json``.

        Returns:
            A mapping of field name to JSON-safe value.
        """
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
    def from_dict(cls, data: tp.Mapping[str, tp.Any]) -> "QuantizationConfig":
        """Rebuild from a mapping produced by :meth:`to_dict`.

        Unknown keys are ignored so a config written by a newer version stays
        loadable.

        Args:
            data: Mapping of field name to value.

        Returns:
            The reconstructed :class:`QuantizationConfig`.
        """
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in fields})

    __hash__ = hash_fn


def _is_auto_quantization_pattern(pattern: str | None) -> bool:
    """Return True when ``pattern`` requests automatic/default layer selection."""
    if pattern is None:
        return True
    if not isinstance(pattern, str):
        return False
    stripped = pattern.strip()
    return stripped == "" or stripped.lower() == "auto" or pattern == DEFAULT_QUANTIZATION_PATTERN


def _quantization_dtype_label(config: QuantizationConfig | None) -> str:
    """Return the canonical dtype label passed to ``default_quantization_pattern(dtype)``."""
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
    """Resolve the effective layer-selection regex for a model or config.

    Explicit user-supplied regexes (via *pattern* or ``config.pattern``) are
    always respected verbatim, including patterns persisted in existing
    quantized checkpoints. When automatic selection is requested (omitted,
    ``None``, ``""``, ``"auto"``, or :data:`DEFAULT_QUANTIZATION_PATTERN`), this
    consults the model's ``default_quantization_pattern(dtype)`` hook (checking
    ``config.get_text_config()`` first for multimodal wrappers) and falls back
    to :data:`DEFAULT_QUANTIZATION_PATTERN`.

    Args:
        config: Optional :class:`QuantizationConfig` supplying a configured
            pattern and dtype label.
        target: Optional model (with a ``.config`` attribute) or model config
            whose ``default_quantization_pattern(dtype)`` hook should be
            consulted when automatic selection is active.
        pattern: Optional explicit call-site regex override.

    Returns:
        Compiled-ready regex string selecting quantizable module paths.
    """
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
    """Map an EasyDeL :class:`QuantizationConfig` onto the ejkernel quantizer.

    The ejkernel quantization API expects four positional knobs: a mode string
    (``"affine" | "nf4" | "mxfp4" | "nvfp4" | "mxfp8" | "nvfp8" |
    "channelwise"``), a
    ``group_size`` (number of contiguous weights that share one scale), a
    ``bits`` count, and a ``needs_biases`` flag indicating whether the scheme
    stores per-group zero-points in addition to scales. This function
    resolves the EasyDeL-side enum + optional overrides into that 4-tuple
    while validating the combinatorics each scheme imposes:

    * ``AFFINE`` / ``INT8`` — group_size must be a power-of-two in
      ``{16, 32, 64, 128, 256, 512, 1024}``, bits must be in ``[2, 8]``;
      stores per-group ``(scale, bias)`` so ``needs_biases=True``. INT8 is
      treated as affine with bits defaulting to 8.
    * ``NF4`` — fixed bits=4 (NormalFloat lookup), group_size in the same
      power-of-two set; no biases (zero-mean lookup table).
    * ``MXFP4`` / ``NVFP4`` — group_size pinned to 32 / 16, bits=4; no biases.
    * ``MXFP8`` / ``NVFP8`` — group_size pinned to 32 / 16, bits=8; no biases.
    * ``CHANNELWISE`` — per-output-channel symmetric integer codes with bits
      in ``{4, 8}``; group_size reported as 0 (full-K sentinel); no biases.

    Args:
        config: Resolved :class:`QuantizationConfig` whose ``dtype`` selects
            the scheme and whose optional ``group_size`` / ``bits`` override
            the per-scheme defaults.

    Returns:
        Tuple ``(mode, group_size, bits, needs_biases)`` ready to be unpacked
        into ejkernel's quantization entry points.

    Raises:
        ValueError: If the (mode, group_size, bits) combination violates the
            scheme's constraints, or if ``config.dtype`` is not one of the
            ejkernel-supported quantization types (e.g. ``BINARY``, ``TERNARY``,
            and ``TURBOQUANT`` are handled by their own paths).
    """
    dtype = config.dtype
    if isinstance(dtype, str):
        dtype = QuantizationType(dtype)

    if dtype == QuantizationType.CHANNELWISE:
        # Per-output-channel symmetric integer codes: one scale per output
        # channel over the FULL contraction axis, no zero-points. This is
        # the storage format the fused-MLP/channelwise TPU kernels consume
        # directly (W8A16/W8A8/W4A16/W4A4 execution). group_size is reported
        # as 0 (sentinel: full-K; the layer records the concrete extent).
        bits = 8 if config.bits is None else int(config.bits)
        if bits not in {4, 8}:
            raise ValueError(f"channelwise quantization supports bits in {{4, 8}}, got {bits}.")
        return "channelwise", 0, bits, False

    if dtype in {QuantizationType.AFFINE, QuantizationType.INT8}:
        # Map INT8 to ejkernel affine quantization (8-bit by default).
        bits = 8 if dtype == QuantizationType.INT8 else 4
        if config.bits is not None:
            bits = int(config.bits)
        group_size = 64 if config.group_size is None else int(config.group_size)
        if group_size not in {16, 32, 64, 128, 256, 512, 1024}:
            if dtype == QuantizationType.INT8 and config.group_size is None:
                group_size = 64
            else:
                raise ValueError("affine mode supports group_size in {16, 32, 64, 128, 256, 512, 1024}.")
        if bits not in {2, 3, 4, 5, 6, 7, 8}:
            raise ValueError("affine mode supports bits in {2, 3, 4, 5, 6, 7, 8}.")
        return "affine", group_size, bits, True
    if dtype == QuantizationType.NF4:
        bits = 4 if config.bits is None else int(config.bits)
        if bits != 4:
            raise ValueError("nf4 requires bits=4.")
        group_size = 64 if config.group_size is None else int(config.group_size)
        if group_size not in {16, 32, 64, 128, 256, 512, 1024}:
            raise ValueError("nf4 mode supports group_size in {16, 32, 64, 128, 256, 512, 1024}.")
        return "nf4", group_size, 4, False
    if dtype == QuantizationType.MXFP4:
        group_size = 32 if config.group_size is None else int(config.group_size)
        bits = 4 if config.bits is None else int(config.bits)
        if group_size != 32 or bits != 4:
            raise ValueError("mxfp4 requires group_size=32 and bits=4.")
        return "mxfp4", 32, 4, False
    if dtype == QuantizationType.NVFP4:
        group_size = 16 if config.group_size is None else int(config.group_size)
        bits = 4 if config.bits is None else int(config.bits)
        if group_size != 16 or bits != 4:
            raise ValueError("nvfp4 requires group_size=16 and bits=4.")
        return "nvfp4", 16, 4, False
    if dtype == QuantizationType.MXFP8:
        group_size = 32 if config.group_size is None else int(config.group_size)
        bits = 8 if config.bits is None else int(config.bits)
        if group_size != 32 or bits != 8:
            raise ValueError("mxfp8 requires group_size=32 and bits=8.")
        return "mxfp8", 32, 8, False
    if dtype == QuantizationType.NVFP8:
        group_size = 16 if config.group_size is None else int(config.group_size)
        bits = 8 if config.bits is None else int(config.bits)
        if group_size != 16 or bits != 8:
            raise ValueError("nvfp8 requires group_size=16 and bits=8.")
        return "nvfp8", 16, 8, False

    raise ValueError(f"Unsupported quantization type for ejkernel: {dtype}")


def resolve_jax_native_dtype(dtype: QuantizationType | str | None):
    """Map an EasyDeL quantization type onto its native ``jax.numpy`` dtype.

    Used by the ``jax_native=True`` path in :class:`QuantizationConfig`: when
    the requested scheme is one that JAX/ml_dtypes can store directly
    (microscaling FP4/FP8 variants), quantization can be done with a simple
    ``jnp.astype`` rather than going through ejkernel's pack/unpack kernels.
    Schemes without a backing JAX dtype (NF4, AFFINE, INT8, BINARY, …) return
    ``None`` so the caller falls back to the regular path.

    The mapping currently handles:

    * ``MXFP4`` -> ``jnp.float4_e2m1fn``
    * ``MXFP8`` -> ``jnp.float8_e5m2``
    * ``NVFP8`` -> ``jnp.float8_e4m3``

    Args:
        dtype: Quantization type to resolve. May be a :class:`QuantizationType`,
            its string code, or ``None``.

    Returns:
        The matching ``jnp`` dtype, or ``None`` when the type has no native
        JAX representation, when the running JAX / ml_dtypes build doesn't
        expose the dtype, or when ``dtype`` itself is ``None``. The function
        is therefore safe to call defensively on any config.
    """
    if dtype is None:
        return None
    if isinstance(dtype, str):
        dtype = QuantizationType(dtype)
    dtype_name = {
        QuantizationType.MXFP4: "float4_e2m1fn",
        QuantizationType.MXFP8: "float8_e5m2",
        QuantizationType.NVFP8: "float8_e4m3",
    }.get(dtype)
    if dtype_name is None:
        return None
    try:
        import jax.numpy as jnp
    except Exception:
        return None
    return getattr(jnp, dtype_name, None)
