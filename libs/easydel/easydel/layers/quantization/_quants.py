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

"""Array-level :func:`quantize` and model-level :class:`EasyQuantizer` APIs."""

from __future__ import annotations

import dataclasses
import inspect
import re
import typing

import jax
import spectrax as spx
from ejkernel.quantization import dequantize as ej_dequantize  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.quantization import quantize as ej_quantize  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp

from easydel.utils.traversals import iter_module_search, set_module_from_path

from ._configs import (
    QuantizationConfig,
    QuantizationType,
    resolve_ejkernel_quant_params,
    resolve_jax_native_dtype,
    resolve_quantization_pattern,
)

_QMM_KWARG_ALIASES: dict[str, str] = {
    "qmm_use_best_config": "qmm_use_best_config",
    "use_qmm_best_config": "qmm_use_best_config",
    "qmm_platform": "qmm_platform",
    "qmm_platform_override": "qmm_platform",
    "qmm_tpu_path": "qmm_tpu_path",
    "qmm_tpu_path_override": "qmm_tpu_path",
    "qmm_fuse": "qmm_fuse",
    "qmm_strict_fuse": "qmm_strict_fuse",
    "qmm_allow_dense_fallback": "qmm_allow_dense_fallback",
    "qmm_tpu_auto_xla_max_m": "qmm_tpu_auto_xla_max_m",
    "qmm_policy_table": "qmm_policy_table",
    "qmm_allow_input_all_gather": "qmm_allow_input_all_gather",
}

_MODEL_QMM_CONFIG_ATTRS: tuple[tuple[str, tuple[str, ...], typing.Callable[[typing.Any], typing.Any] | None], ...] = (
    ("qmm_use_best_config", ("use_qmm_best_config", "qmm_use_best_config"), bool),
    ("qmm_platform", ("qmm_platform_override", "qmm_platform"), None),
    ("qmm_tpu_path", ("qmm_tpu_path_override", "qmm_tpu_path"), None),
)


def _extract_explicit_qmm_kwargs(kwargs: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Normalize externally supplied ``qmm_*`` kwargs (including legacy aliases)."""
    return {_QMM_KWARG_ALIASES[k]: v for k, v in kwargs.items() if k in _QMM_KWARG_ALIASES}


def _extract_model_qmm_defaults(model: spx.Module) -> dict[str, typing.Any]:
    """Read default QMM controls from ``model.config``."""
    config = getattr(model, "config", None)
    if config is None:
        return {}
    defaults: dict[str, typing.Any] = {}
    for target_key, attr_names, coerce in _MODEL_QMM_CONFIG_ATTRS:
        for attr in attr_names:
            val = getattr(config, attr, None)
            if val is not None:
                defaults[target_key] = coerce(val) if coerce is not None else val
                break
    return defaults


def _filter_supported_to_quantized_kwargs(
    to_quantized: typing.Callable[..., typing.Any],
    overrides: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    """Filter ``overrides`` to keys accepted by ``to_quantized``."""
    if not overrides:
        return {}
    try:
        signature = inspect.signature(to_quantized)
    except (TypeError, ValueError):
        return dict(overrides)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return dict(overrides)
    accepted = {
        name
        for name, p in signature.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in overrides.items() if k in accepted}


def quantize(
    array: jax.Array,
    config: QuantizationConfig | None = None,
    dtype: QuantizationType | str | None = None,
    group_size: int | None = None,
    simulate: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array | None]:
    """Quantize ``array`` into packed ejkernel tensors (or simulated float values)."""
    if config is not None:
        dtype, group_size, simulate = config.dtype, config.group_size, config.simulate
    elif dtype is None:
        dtype = QuantizationType.NF4
    if isinstance(dtype, str):
        dtype = QuantizationType(dtype)

    if dtype == QuantizationType.BINARY:
        binary = jnp.sign(array)
        binary = jnp.where(binary == 0, 1, binary)
        return binary.astype(array.dtype) if simulate else binary.astype(jnp.int8)
    if dtype == QuantizationType.TERNARY:
        threshold = 0.5 * jnp.std(array)
        ternary = jnp.where(array > threshold, 1, jnp.where(array < -threshold, -1, 0))
        return ternary.astype(array.dtype) if simulate else ternary.astype(jnp.int8)

    if config is not None and config.jax_native:
        jax_dtype = resolve_jax_native_dtype(dtype)
        if jax_dtype is not None:
            return array.astype(jax_dtype)

    cfg = config if config is not None else QuantizationConfig(dtype=dtype, group_size=group_size, simulate=simulate)
    mode, group_size, bits, needs_biases = resolve_ejkernel_quant_params(cfg)
    if mode == "channelwise":
        from easydel.layers.linears._linear_quantized import channelwise_quantize_array

        codes, scales, _ = channelwise_quantize_array(array, bits)
        return (codes.astype(jnp.float32) * scales).astype(array.dtype) if simulate else (codes, scales, None)

    packed = ej_quantize(array, group_size=group_size, bits=bits, mode=mode)
    if not simulate:
        return packed
    wq, scales, biases = packed if needs_biases else (*packed, None)
    dequantized = ej_dequantize(wq, scales, biases, group_size=group_size, bits=bits, mode=mode)
    return jnp.swapaxes(dequantized, -2, -1).astype(array.dtype)


class EasyQuantizer:
    """High-level quantization interface for EasyDeL models and arrays."""

    def __init__(self, quantization_config: QuantizationConfig | typing.Mapping[str, typing.Any] | None = None) -> None:
        super().__init__()
        if isinstance(quantization_config, typing.Mapping):
            quantization_config = QuantizationConfig.coerce(quantization_config, strict=True)
        self._config = quantization_config

    @property
    def config(self) -> QuantizationConfig | None:
        """Return the underlying :class:`QuantizationConfig`, or ``None`` when disabled."""
        return self._config

    @property
    def pattern(self) -> str:
        """Return the regex selecting quantizable layer paths."""
        return resolve_quantization_pattern(self._config)

    def resolve_pattern(self, model: typing.Any = None, *, quantization_pattern: str | None = None) -> str:
        """Resolve the layer-selection regex for ``model`` or an explicit override."""
        return resolve_quantization_pattern(self._config, model, pattern=quantization_pattern)

    @jax.named_scope("easydel-easyquantize-call")
    def __call__(
        self,
        array: jax.Array,
        path: str | tuple[str] | None = None,
    ) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array | None]:
        """Quantize ``array`` with optional path-based regex filtering."""
        if self._config is None:
            return array
        if path is not None:
            if isinstance(path, (list, tuple)):
                path = ".".join(map(str, path))
            if self.pattern is not None and not re.match(self.pattern, path):
                return array
        return quantize(array, self._config)

    def quantize_array(
        self,
        array: jax.Array,
        simulate: bool | None = None,
    ) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array | None]:
        """Quantize a single array using the bound config (no path filtering)."""
        if self._config is None:
            return array
        cfg = self._config
        if simulate is not None and bool(simulate) != cfg.simulate:
            cfg = dataclasses.replace(cfg, simulate=bool(simulate))
        return quantize(array, config=cfg)

    def apply_quantization(
        self,
        model: spx.Module,
        /,
        *,
        quantization_pattern: str | None = None,
        **kwargs,
    ) -> spx.Module:
        """Walk ``model`` and replace matching quantizable submodules via ``to_quantized``."""
        if self._config is None:
            return model
        resolved_pattern = self.resolve_pattern(model, quantization_pattern=quantization_pattern)
        resolved_config = (
            dataclasses.replace(self._config, pattern=resolved_pattern)
            if resolved_pattern != self._config.pattern
            else self._config
        )
        if hasattr(model, "config"):
            model.config.quantization_config = resolved_config

        qmm_overrides = _extract_model_qmm_defaults(model)
        qmm_overrides.update(_extract_explicit_qmm_kwargs(kwargs))
        pattern = re.compile(resolved_pattern)

        for path, block_instance in iter_module_search(model, spx.Module):
            if not pattern.search(".".join(str(p) for p in path)):
                continue
            to_quantized = getattr(block_instance, "to_quantized", None)
            if not callable(to_quantized):
                continue
            supported = getattr(block_instance, "quantization_supported", None)
            if callable(supported) and not supported(resolved_config):
                continue
            quantized_kwargs = _filter_supported_to_quantized_kwargs(to_quantized, qmm_overrides)
            new_value = to_quantized(config=resolved_config, **quantized_kwargs)
            set_module_from_path(model=model, path=path, new_value=new_value)

        return model

    def dequantize_modules(self, model: spx.Module) -> spx.Module:
        """Walk ``model`` and restore quantized submodules via ``from_quantized``."""
        if self._config is None:
            return model
        for path, block_instance in iter_module_search(model, spx.Module):
            from_quantized = getattr(block_instance, "from_quantized", None)
            if callable(from_quantized):
                set_module_from_path(model=model, path=path, new_value=from_quantized())
        if hasattr(model, "config"):
            model.config.quantization_config = None
        return model

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(\n\tconfig = {self.config}\n)"

    __repr__ = __str__
