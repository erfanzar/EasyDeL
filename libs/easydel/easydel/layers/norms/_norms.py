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

"""Normalization layers (RMSNorm, RMSNormGated, LayerNorm, BatchNorm, ExpertRMSNorm) and helpers."""

from __future__ import annotations

import collections.abc
import types
import typing as tp

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array, DTypeLike, Float
from spectrax import common_types
from spectrax.common_types import Replicated

from easydel.infra.sharding import TensorLayout, moe_fsdp_shard_expert_weights_enabled, sharding_for_layout
from easydel.layers._gpu_dispatch import dispatch_gpu_row_op, has_gpu_ffi_support, is_gpu_float

Axes = int | tp.Sequence[int]
Initializer = jax.nn.initializers.Initializer
PromoteDtypeFn = tp.Callable[..., tuple]

lowfloats = [
    jnp.float4_e2m1fn,
    jnp.float8_e4m3b11fnuz,
    jnp.float8_e4m3fn,
    jnp.float8_e4m3fnuz,
    jnp.float8_e5m2fnuz,
    jnp.float8_e5m2,
    jnp.float8_e3m4,
    jnp.float8_e4m3,
    jnp.float8_e8m0fnu,
]


def _try_gpu_norm(mod: spx.Module, x: Array, gate: Array | None = None) -> Array | None:
    if not has_gpu_ffi_support() or isinstance(mod.eps, jax.Array) or x.ndim < 1 or not x.size:
        return None
    dim = int(x.shape[-1])
    w = mod.weight.value if (getattr(mod, "with_scale", True) and mod.weight is not None) else None
    if not (1 <= dim <= 16384) or not is_gpu_float(x, w) or (w is not None and (w.ndim != 1 or int(w.shape[0]) != dim)):
        return None
    if isinstance(mod, RMSNorm):
        tgt = x.dtype if mod.output_dtype is None else mod.output_dtype
        cdt = jnp.dtype(jnp.float32 if mod.fp32_scale else mod.dtype)
        odt = jnp.dtype((jnp.bfloat16 if tgt in lowfloats else tgt) if mod.fp32_scale else x.dtype)
        gs = mod.group_size
        if isinstance(mod.scale_offset, jax.Array) or (gs is not None and (int(gs) <= 0 or dim % int(gs))):
            return None
        if not is_gpu_float(cdt, odt):
            return None
        op, ops = "rms_norm", (x,)
        extra = dict(pass_none_weight=True, scale_offset=float(mod.scale_offset), group_size=gs)
        extra.update(fp32_scale=mod.fp32_scale, compute_dtype=cdt, output_dtype=odt)
    else:
        if gate is not None and (gate.shape != x.shape or not is_gpu_float(gate)):
            return None
        if mod.activation not in ("silu", "sigmoid") or mod.n_groups <= 0 or dim % mod.n_groups:
            return None
        op, ops = "rms_norm_gated", ((x, gate) if gate is not None else (x,))
        extra = dict(args_override=(x, gate, w), activation=mod.activation, n_groups=mod.n_groups)
        extra.update(norm_before_gate=mod.norm_before_gate, rms_norm=mod.rms_norm)
    return dispatch_gpu_row_op(op, ops, weight=w, min_rows=4096, eps=float(mod.eps), **extra)


def promote_dtype(values, *, dtype=None, inexact=None):
    """Cast a tuple of arrays to ``dtype``, preserving ``None`` entries."""
    del inexact
    if dtype is None:
        return values
    return tuple(jnp.asarray(v, dtype=dtype) if v is not None else None for v in values)


def first_from(*args, default=None):
    """Return the first non-``None`` argument, or ``default``."""
    for arg in args:
        if arg is not None:
            return arg
    return default


def _with_default_sharding(
    parameter_kwargs: collections.abc.Mapping[str, tp.Any],
    default_sharding: spx.Sharding | None,
) -> dict[str, tp.Any]:
    kwargs = dict(parameter_kwargs)
    metadata = dict(kwargs.get("metadata", {}))
    has_explicit = (
        kwargs.get("sharding") is not None
        or kwargs.get("axis_names") is not None
        or "sharding" in metadata
        or "axis_names" in metadata
    )
    if default_sharding is not None and not has_explicit:
        kwargs["sharding"] = default_sharding
    if metadata or "metadata" in kwargs:
        kwargs["metadata"] = metadata
    return kwargs


def _init_affine_params(
    num_features: int,
    param_dtype: DTypeLike,
    rngs: spx.Rngs,
    *,
    use_scale: bool,
    use_bias: bool,
    scale_init: Initializer,
    bias_init: Initializer,
    scale_metadata: collections.abc.Mapping[str, tp.Any],
    bias_metadata: collections.abc.Mapping[str, tp.Any],
    replicated_sharding: spx.Sharding | None,
) -> tuple[spx.Parameter | None, spx.Parameter | None]:
    shape = (num_features,)
    weight = (
        spx.Parameter(
            scale_init(rngs.parameters, shape, param_dtype),
            **_with_default_sharding(scale_metadata, replicated_sharding),
        )
        if use_scale
        else None
    )
    bias = (
        spx.Parameter(
            bias_init(rngs.parameters, shape, param_dtype),
            **_with_default_sharding(bias_metadata, replicated_sharding),
        )
        if use_bias
        else None
    )
    return weight, bias


def _canonicalize_axes(ndim: int, axes: Axes) -> tuple[int, ...]:
    if isinstance(axes, int):
        axes = (axes,)
    return tuple(a if a >= 0 else ndim + a for a in axes)


def _compute_stats(x, axes, dtype, axis_name, axis_index_groups, use_fast_variance=True, mask=None):
    """Compute count-weighted (optionally masked and cross-replica) mean and variance."""
    axes = _canonicalize_axes(x.ndim, axes)
    stats_dtype = dtype if dtype is not None else jnp.promote_types(x.dtype, jnp.float32)
    values = x.astype(stats_dtype)
    valid = jnp.ones(x.shape, dtype=jnp.bool_) if mask is None else jnp.broadcast_to(mask, x.shape)

    def aggregate(value):
        total = jnp.sum(value, axis=axes, keepdims=True, dtype=stats_dtype)
        return jax.lax.psum(total, axis_name, axis_index_groups=axis_index_groups) if axis_name is not None else total

    denom = jnp.maximum(aggregate(valid.astype(stats_dtype)), 1.0)
    mean = aggregate(jnp.where(valid, values, 0)) / denom
    if use_fast_variance:
        var = aggregate(jnp.where(valid, jnp.square(values), 0)) / denom - jnp.square(mean)
    else:
        var = aggregate(jnp.where(valid, jnp.square(values - mean), 0)) / denom
    return mean, jnp.maximum(var, 0)


def _apply_affine(y, scale, bias, feature_axes, cast_dtype=None):
    axes = _canonicalize_axes(y.ndim, feature_axes)
    param_shape = tuple(y.shape[i] if i in axes else 1 for i in range(y.ndim))
    if scale is not None:
        s = jnp.asarray(scale, dtype=cast_dtype) if cast_dtype is not None else scale
        y = y * s.reshape(param_shape)
    if bias is not None:
        b = jnp.asarray(bias, dtype=cast_dtype) if cast_dtype is not None else bias
        y = y + b.reshape(param_shape)
    return y


def _normalize(x, mean, var, scale, bias, reduction_axes, feature_axes, dtype, epsilon):
    del reduction_axes
    x = jnp.asarray(x, dtype=dtype) if dtype is not None else x
    y = (x - mean) * lax.rsqrt(var + epsilon)
    return _apply_affine(y, scale, bias, feature_axes)


class RMSNorm(spx.Module):
    """Root Mean Square normalization (with optional scale offset, grouping, and fp32 scaling)."""

    if tp.TYPE_CHECKING:

        def __call__(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]: ...

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        scale_offset: float = 0.0,
        with_scale: bool = True,
        group_size: int | None = None,
        fp32_scale: bool = False,
        output_dtype: jnp.dtype | None = None,
        kernel_init: tp.Callable | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        if rngs is None:
            rngs = spx.Rngs(0)
        if group_size is not None and dim % group_size != 0:
            raise ValueError(f"RMSNorm dim ({dim}) must be divisible by group_size ({group_size}).")
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.scale_offset = scale_offset
        self.with_scale = with_scale
        self.group_size = group_size
        self.fp32_scale = fp32_scale
        self.output_dtype = output_dtype
        if kernel_init is not None:
            self.kernel_init = kernel_init
        init = kernel_init if kernel_init is not None else type(self).kernel_init
        self.weight = (
            spx.Parameter(init(rngs.parameters, (self.dim,), self.param_dtype), sharding=sharding_for_layout(Replicated))
            if with_scale
            else None
        )

    def _norm(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
        if self.group_size is not None:
            grouped = x.reshape(*x.shape[:-1], -1, self.group_size)
            return (grouped * lax.rsqrt(jnp.square(grouped).mean(-1, keepdims=True) + self.eps)).reshape(x.shape)
        return x * lax.rsqrt(jnp.square(x).mean(-1, keepdims=True) + self.eps)

    @jax.named_scope("easydel-rmsnorm")
    def forward(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
        """Apply RMS normalization and optional learned scale to ``x``."""
        org_dtype = x.dtype
        if (gpu_out := _try_gpu_norm(self, x)) is not None:
            return gpu_out
        if self.fp32_scale:
            output = self._norm(x.astype(jnp.float32))
            if self.with_scale:
                weight = self.weight.astype(jnp.float32)
                if self.scale_offset:
                    weight = weight + jnp.asarray(self.scale_offset, jnp.float32)
                output = weight * output
            target = org_dtype if self.output_dtype is None else self.output_dtype
            return output.astype(jnp.bfloat16 if target in lowfloats else target)
        x = (
            x.astype(jnp.float32)
            if (self.param_dtype in lowfloats or self.dtype in lowfloats)
            else x.astype(jnp.promote_types(self.dtype, x.dtype))
        )
        output = self._norm(x).astype(self.dtype)
        if not self.with_scale:
            return output.astype(org_dtype)
        weight = self.weight.astype(self.dtype)
        if self.scale_offset:
            weight = weight + jnp.asarray(self.scale_offset, weight.dtype)
        return (weight * output).astype(org_dtype)


class RMSNormGated(spx.Module):
    """Gated RMSNorm / LayerNorm in float32 for linear-attention and SSM output heads."""

    if tp.TYPE_CHECKING:

        def __call__(
            self,
            x: Float[Array, "... dim"],
            gate: Float[Array, "... dim"] | None = None,
        ) -> Float[Array, "... dim"]: ...

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        activation: str = "silu",
        n_groups: int = 1,
        norm_before_gate: bool = True,
        rms_norm: bool = True,
        rngs: spx.Rngs | None = None,
    ):
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"RMSNormGated activation must be 'silu' or 'sigmoid', got {activation!r}")
        hidden_size, n_groups = int(hidden_size), int(n_groups)
        if n_groups <= 0 or hidden_size % n_groups != 0:
            raise ValueError(f"RMSNormGated hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups}).")
        if rngs is None:
            rngs = spx.Rngs(0)
        self.activation = activation
        self.hidden_size = hidden_size
        self.eps = float(eps)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.n_groups = n_groups
        self.group_size = hidden_size // n_groups
        self.norm_before_gate = bool(norm_before_gate)
        self.rms_norm = bool(rms_norm)
        self.weight = spx.Parameter(
            type(self).kernel_init(rngs.parameters, (hidden_size,), param_dtype),
            sharding=sharding_for_layout(Replicated),
        )

    @jax.named_scope("easydel-rmsnorm-gated")
    def forward(
        self,
        hidden_states: Float[Array, "... hidden_size"],
        gate: Float[Array, "... hidden_size"] | None = None,
    ) -> Float[Array, "... hidden_size"]:
        """Apply (optionally grouped and gated) RMSNorm / LayerNorm in float32."""
        if (gpu_out := _try_gpu_norm(self, hidden_states, gate)) is not None:
            return gpu_out
        input_dtype = hidden_states.dtype
        hs = hidden_states.astype(jnp.float32)
        gate_fn = jax.nn.silu if self.activation == "silu" else jax.nn.sigmoid
        activated_gate = None if gate is None else gate_fn(gate.astype(jnp.float32))
        if activated_gate is not None and not self.norm_before_gate:
            hs = hs * activated_gate

        orig_shape = hs.shape
        if self.n_groups > 1:
            hs = hs.reshape(*orig_shape[:-1], self.n_groups, self.group_size)
        if not self.rms_norm:
            hs = hs - jnp.mean(hs, axis=-1, keepdims=True)
        hs = hs * lax.rsqrt(jnp.mean(jnp.square(hs), axis=-1, keepdims=True) + self.eps)
        if self.n_groups > 1:
            hs = hs.reshape(orig_shape)

        hs = self.weight.value.astype(jnp.float32) * hs
        if activated_gate is not None and self.norm_before_gate:
            hs = hs * activated_gate
        return hs.astype(input_dtype)


class BatchNorm(spx.Module):
    """Batch Normalization with running mean/variance statistics."""

    def __init__(
        self,
        num_features: int,
        *,
        use_running_average: bool = False,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-5,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: Initializer = jax.nn.initializers.zeros,  # pyright: ignore[reportCallInDefaultInitializer]
        scale_init: Initializer = jax.nn.initializers.ones,  # pyright: ignore[reportCallInDefaultInitializer]
        axis_name: str | None = None,
        axis_index_groups: tp.Any = None,
        use_fast_variance: bool = True,
        promote_dtype: PromoteDtypeFn = promote_dtype,
        rngs: spx.Rngs,
        bias_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
        scale_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
    ):
        replicated = sharding_for_layout(Replicated)
        self.mean = spx.Buffer(jnp.zeros((num_features,), jnp.float32), sharding=replicated)
        self.var = spx.Buffer(jnp.ones((num_features,), jnp.float32), sharding=replicated)
        self.weight, self.bias = _init_affine_params(
            num_features,
            param_dtype,
            rngs,
            use_scale=use_scale,
            use_bias=use_bias,
            scale_init=scale_init,
            bias_init=bias_init,
            scale_metadata=scale_metadata,
            bias_metadata=bias_metadata,
            replicated_sharding=replicated,
        )
        self.num_features = num_features
        self.use_running_average = use_running_average
        self.axis = axis
        self.momentum = momentum
        self.epsilon = epsilon
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = use_bias
        self.use_scale = use_scale
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = use_fast_variance
        self.promote_dtype = promote_dtype

    def forward(self, x, use_running_average: bool | None = None, *, mask: jax.Array | None = None):
        """Apply batch normalization, updating running stats when ``use_running_average=False``."""
        use_running_average = first_from(use_running_average, self.use_running_average)
        if use_running_average is None:
            raise ValueError(
                "No `use_running_average` argument was provided to BatchNorm as either a forward argument "
                "or a class attribute."
            )
        feature_axes = _canonicalize_axes(x.ndim, self.axis)
        reduction_axes = tuple(i for i in range(x.ndim) if i not in feature_axes)
        scale = self.weight[...] if self.weight is not None else None
        bias = self.bias[...] if self.bias is not None else None
        x, mean, var, scale, bias = self.promote_dtype((x, self.mean[...], self.var[...], scale, bias), dtype=self.dtype)
        if len(feature_axes) == 1:
            param_shape = tuple(x.shape[i] if i in feature_axes else 1 for i in range(x.ndim))
            mean, var, scale, bias = (None if a is None else a.reshape(param_shape) for a in (mean, var, scale, bias))
        if not use_running_average:
            mean, var = _compute_stats(
                x,
                reduction_axes,
                dtype=self.dtype,
                axis_name=self.axis_name,
                axis_index_groups=self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
                mask=mask,
            )
            new_mean = self.momentum * self.mean[...] + (1 - self.momentum) * mean.reshape(-1)
            new_var = self.momentum * self.var[...] + (1 - self.momentum) * var.reshape(-1)
            self.mean.value = lax.stop_gradient(new_mean).astype(self.mean[...].dtype)
            self.var.value = lax.stop_gradient(new_var).astype(self.var[...].dtype)
        return _normalize(x, mean, var, scale, bias, reduction_axes, feature_axes, self.dtype, self.epsilon)

    def set_mode(self, use_running_average: bool | None = None, **kwargs) -> dict:
        """Update ``use_running_average`` via ``spx.set_mode`` and return unconsumed kwargs."""
        if use_running_average is not None:
            self.use_running_average = use_running_average
        return kwargs


class LayerNorm(spx.Module):
    """Per-sample Layer Normalization with optional ``fp32_stats`` promotion."""

    if tp.TYPE_CHECKING:

        def __call__(self, x: Array, *, mask: jax.Array | None = None) -> Array: ...

    def __init__(
        self,
        num_features: int,
        *,
        epsilon: float = 1e-6,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: Initializer = jax.nn.initializers.zeros,  # pyright: ignore[reportCallInDefaultInitializer]
        scale_init: Initializer = jax.nn.initializers.ones,  # pyright: ignore[reportCallInDefaultInitializer]
        reduction_axes: Axes = -1,
        feature_axes: Axes = -1,
        axis_name: str | None = None,
        axis_index_groups: tp.Any = None,
        use_fast_variance: bool = True,
        fp32_stats: bool = False,
        promote_dtype: PromoteDtypeFn = promote_dtype,
        rngs: spx.Rngs | None = None,
        bias_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
        scale_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
    ):
        if rngs is None:
            rngs = spx.Rngs(0)
        self.weight, self.bias = _init_affine_params(
            num_features,
            param_dtype,
            rngs,
            use_scale=use_scale,
            use_bias=use_bias,
            scale_init=scale_init,
            bias_init=bias_init,
            scale_metadata=scale_metadata,
            bias_metadata=bias_metadata,
            replicated_sharding=sharding_for_layout(Replicated),
        )
        self.num_features = num_features
        self.epsilon = epsilon
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = use_bias
        self.use_scale = use_scale
        self.reduction_axes = reduction_axes
        self.feature_axes = feature_axes
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = use_fast_variance
        self.fp32_stats = bool(fp32_stats)
        self.promote_dtype = promote_dtype

    def forward(self, x, *, mask: jax.Array | None = None):
        """Apply layer normalization across ``reduction_axes``."""
        scale = self.weight[...] if self.weight is not None else None
        bias = self.bias[...] if self.bias is not None else None
        if self.fp32_stats:
            stats_dtype = (
                jnp.float32
                if (self.dtype is None or self.dtype in lowfloats)
                else jnp.promote_types(self.dtype, jnp.float32)
            )
            target_dtype = self.dtype if self.dtype is not None else x.dtype
            x_stats = x.astype(stats_dtype)
            mean, var = _compute_stats(
                x_stats,
                self.reduction_axes,
                stats_dtype,
                self.axis_name,
                self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
                mask=mask,
            )
            y = ((x_stats - mean) * lax.rsqrt(var + self.epsilon)).astype(target_dtype)
            return _apply_affine(y, scale, bias, self.feature_axes, cast_dtype=target_dtype)

        x, scale, bias = self.promote_dtype((x, scale, bias), dtype=self.dtype)
        mean, var = _compute_stats(
            x,
            self.reduction_axes,
            self.dtype,
            self.axis_name,
            self.axis_index_groups,
            use_fast_variance=self.use_fast_variance,
            mask=mask,
        )
        return _normalize(x, mean, var, scale, bias, self.reduction_axes, self.feature_axes, self.dtype, self.epsilon)


def rms_norm(x: Float[Array, "... dim"], eps: float = 1e-6, *, upcast: bool = False) -> Float[Array, "... dim"]:
    """Scale-free RMS normalization over the trailing axis."""
    if upcast:
        return rms_norm(x.astype(jnp.float32), eps=eps).astype(x.dtype)
    scale = lax.rsqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
    return x * scale.astype(x.dtype)


def l2_norm(x: Float[Array, "... dim"], eps: float = 1e-6) -> Float[Array, "... dim"]:
    """L2 normalization over the trailing axis."""
    scale = lax.rsqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
    return x * scale.astype(x.dtype)


def apply_expert_rms_norm(
    hidden_states: Float[Array, "... dim"],
    weight: Float[Array, "num_experts dim"],
    expert_ids: Array,
    eps: float = 1e-6,
) -> Float[Array, "... dim"]:
    """Apply per-expert RMSNorm in float32, preserving ``hidden_states.dtype``."""
    hs_f32 = hidden_states.astype(jnp.float32)
    normed = hs_f32 * lax.rsqrt(jnp.mean(jnp.square(hs_f32), axis=-1, keepdims=True) + eps)
    scale = weight[jnp.clip(expert_ids, 0, weight.shape[0] - 1)].astype(jnp.float32)
    return (normed * scale).astype(hidden_states.dtype)


class ExpertRMSNorm(spx.Module):
    """Per-expert RMSNorm scale bank partitioned along the expert axis."""

    def __init__(
        self,
        num_experts: int,
        dim: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        use_expert_tensor_mode: bool = False,
        sharding_layout: TensorLayout | tp.Any | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        from easydel.infra.utils import ArrayParam

        if rngs is None:
            rngs = spx.Rngs(0)
        self.num_experts = int(num_experts)
        self.dim = int(dim)
        self.eps = float(eps)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_expert_tensor_mode = bool(use_expert_tensor_mode)

        if sharding_layout is not None:
            weight_layout = TensorLayout.from_any(sharding_layout)
        elif self.use_expert_tensor_mode:
            weight_layout = TensorLayout((common_types.TP, None))
        else:
            expert_entry = (
                (common_types.EP, common_types.FSDP) if moe_fsdp_shard_expert_weights_enabled() else common_types.EP
            )
            weight_layout = TensorLayout((expert_entry, None))

        self.weight = ArrayParam.bound(
            shape=(self.num_experts, self.dim),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.parameters,
            sharding=sharding_for_layout(weight_layout),
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Preserve 2-D ``(num_experts, dim)`` layout on HF import/export."""
        identity = lambda t: t  # noqa: E731
        return {"weight$": {"splits": [{"name": "weight", "spliter": identity}], "inverse_spliter": identity}}

    @jax.named_scope("easydel-expert-rmsnorm")
    def forward(self, hidden_states: Float[Array, "... dim"], expert_ids: Array) -> Float[Array, "... dim"]:
        """Apply per-expert RMSNorm indexed by ``expert_ids``."""
        return apply_expert_rms_norm(hidden_states, self.weight.value, expert_ids, eps=self.eps)
