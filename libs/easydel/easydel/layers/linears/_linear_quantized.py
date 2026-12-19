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

"""Quantized parallel linear layers delegating QMM policy and shard_map to :mod:`easydel.operations.kernels.quantized_matmul`."""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import spectrax as spx
from ejkernel.loggings import get_logger
from ejkernel.quantization import dequantize as ej_dequantize  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.quantization import prepack_quantized_weights  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax import shard_map
from spectrax.common_types import ColumnWise, Replicated, RowWise

from easydel.infra.sharding import (
    MeshLike,
    TensorLayout,
    partition_spec_for_mesh,
    pick_array_mesh,
    sharding_for_layout,
)
from easydel.layers.quantization._configs import QuantizationConfig, QuantizationType, resolve_ejkernel_quant_params
from easydel.layers.quantization._quants import quantize

from ._linear import ColumnParallelLinear, Dtype, Initializer, PrecisionLike, RowParallelLinear

logger = get_logger(__name__)

Array = jax.Array
Axis = int
Size = int

default_kernel_init = jax.nn.initializers.lecun_normal()
default_bias_init = jax.nn.initializers.zeros

_EJKERNEL_GROUP_SIZES = (1024, 512, 256, 128, 64, 32, 16)
W4A4_FUSED_PAIR_MIN_PACKED_BYTES = 48 * 1024 * 1024

# Optional test-injection hook; None delegates to resolve_operation("quantized_matmul", ...).
ej_quantized_matmul: tp.Callable[..., Array] | None = None


def _axis_names(axis_spec: tp.Any) -> tuple[str, ...]:
    if axis_spec is None:
        return ()
    if isinstance(axis_spec, str):
        return (axis_spec,)
    if isinstance(axis_spec, (list, tuple)):
        return tuple(a for a in axis_spec if isinstance(a, str))
    return ()


def _extract_tp_axis_name(
    kernel_spec: jax.sharding.PartitionSpec,
    direction: tp.Literal["row", "column"] | None,
    mesh: MeshLike,
) -> str | None:
    if direction not in {"row", "column"}:
        return None
    dim = 0 if direction == "row" else 1
    if len(kernel_spec) <= dim or kernel_spec[dim] is None:
        return None
    candidates = _axis_names(kernel_spec[dim])
    for candidate in candidates:
        if candidate == "tp" and candidate in mesh.axis_names and mesh.shape[candidate] > 1:
            return candidate
    for candidate in candidates:
        if candidate in mesh.axis_names and mesh.shape[candidate] > 1:
            return candidate
    return None


def should_pack_int4_companion(in_features: int, out_features: int) -> bool:
    """Return ``True`` when a channelwise-int4 linear is large enough for a packed W4A4 companion."""
    return ((int(in_features) * int(out_features)) // 2) >= W4A4_FUSED_PAIR_MIN_PACKED_BYTES // 3


@partial(jax.jit, static_argnames=("group_size", "bits", "mode"))
def prepack_quantized_weights_jit(array: jax.Array, *, group_size: int, bits: int, mode: str):
    """Jitted wrapper around ``ejkernel.quantization.prepack_quantized_weights``."""
    return prepack_quantized_weights(array, group_size=group_size, bits=bits, mode=mode, transpose=False)


def channelwise_quantize_array(
    array: jax.Array, bits: int, expert_chunk: int | None = None
) -> tuple[jax.Array, jax.Array, None]:
    """Per-output-channel symmetric quantization over axis ``-2`` returning ``(codes, scales, None)``."""
    if expert_chunk is not None and array.ndim == 3 and 0 < int(expert_chunk) < array.shape[0]:
        step = int(expert_chunk)
        parts = [channelwise_quantize_array(array[i : i + step], bits) for i in range(0, array.shape[0], step)]
        codes = jnp.concatenate([p[0] for p in parts], axis=0)
        scales = jnp.concatenate([p[1] for p in parts], axis=0)
        sharding = getattr(array, "sharding", None)
        if isinstance(sharding, jax.sharding.NamedSharding):
            spec = list(sharding.spec) + [None] * (array.ndim - len(sharding.spec))
            spec[-2] = None
            codes = jax.device_put(codes, sharding)
            scales = jax.device_put(scales, jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(*spec)))
        return codes, scales, None
    qmax = 127.0 if bits == 8 else 7.0
    qdtype = jnp.int8 if bits == 8 else jnp.int4
    w32 = array.astype(jnp.float32)
    scales = jnp.max(jnp.abs(w32), axis=-2, keepdims=True) / qmax
    scales = jnp.where(scales == 0, 1.0, scales)
    codes = jnp.clip(jnp.round(w32 / scales), -qmax, qmax).astype(qdtype)
    return codes, scales.astype(jnp.float32), None


def _effective_ejkernel_group_size(mode: str, requested_group_size: int, array_shape: tuple[int, ...]) -> int:
    """Clamp ``group_size`` to the largest supported divisor of ``array_shape[-1]`` for affine/nf4."""
    if requested_group_size <= 0:
        raise ValueError(f"`group_size` must be > 0, got {requested_group_size}.")
    if len(array_shape) == 0:
        return requested_group_size
    group_dim = int(array_shape[-1])
    if requested_group_size <= group_dim and group_dim % requested_group_size == 0:
        return requested_group_size
    if mode in {"affine", "nf4"}:
        for candidate in _EJKERNEL_GROUP_SIZES:
            if candidate <= requested_group_size and candidate <= group_dim and group_dim % candidate == 0:
                logger.warning(
                    "Adjusted ejkernel group_size from %d to %d for mode=%r "
                    "(group_dim=%d is not divisible by requested size).",
                    requested_group_size,
                    candidate,
                    mode,
                    group_dim,
                )
                return candidate
        raise ValueError(
            "No supported ejkernel group_size divides the local grouping axis. "
            f"got mode={mode!r}, requested_group_size={requested_group_size}, group_dim={group_dim}, "
            f"supported_group_sizes={_EJKERNEL_GROUP_SIZES}."
        )
    return requested_group_size


def _quantized_linear_sharding_fn(
    *,
    direction: tp.Literal["row", "column"] | None,
    param_name: str,
    mode: str,
    group_size: int,
    needs_biases: bool,
) -> tp.Any | None:
    if direction is None or mode not in {"affine", "nf4", "mxfp4", "mxfp8", "nvfp4", "nvfp8", "channelwise"}:
        return None
    if group_size <= 0 and mode != "channelwise":
        raise ValueError(f"`group_size` must be > 0, got {group_size}.")
    if param_name == "bias":
        return Replicated
    if param_name == "quant_biases" and not needs_biases:
        return None
    base = RowWise if direction == "row" else ColumnWise
    if mode == "channelwise" and param_name == "quant_scales":
        return TensorLayout((None, base.axes[1]), mode=base.mode)
    return base if param_name in {"quant_kernel", "quant_scales", "quant_biases"} else None


def _quantized_linear_layout_spec(
    *,
    direction: tp.Literal["row", "column"] | None,
    use_bias: bool,
    mode: str,
    group_size: int,
    needs_biases: bool,
) -> dict[str, tp.Any]:
    names = ("quant_kernel", "quant_scales", "quant_biases", *(("bias",) if use_bias else ()))
    specs: dict[str, tp.Any] = {}
    for name in names:
        spec = _quantized_linear_sharding_fn(
            direction=direction, param_name=name, mode=mode, group_size=group_size, needs_biases=needs_biases
        )
        if spec is not None:
            specs[name] = spec
    return specs


def _rebuild_param_preserving_meta(template: spx.Parameter | None, value: Array) -> spx.Parameter:
    meta = dict(getattr(template, "metadata", {})) if template is not None else {}
    sharding = meta.pop("sharding", getattr(template, "sharding", None))
    axis_names = meta.pop("axis_names", None)
    return spx.Parameter(value, sharding=sharding, axis_names=axis_names, metadata=meta)


class ParallelLinearQuantized(spx.Module):
    """Quantized parallel linear layer with on-the-fly dequantization / fused QMM execution."""

    _direction: tp.Literal["row", "column"] | None = None

    if tp.TYPE_CHECKING:

        def __call__(self, inputs: Array, w: Array | None = None) -> Array: ...

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        dtype: Dtype | None = None,
        param_dtype: Dtype = jnp.float32,
        precision: PrecisionLike = None,
        kernel_init: Initializer = default_kernel_init,
        bias_init: Initializer = default_bias_init,
        config: QuantizationConfig,
        qmm_platform: tp.Literal["triton", "pallas", "cuda", "cute", "tilelang", "xla", "auto"] | None = None,
        qmm_use_best_config: bool | None = None,
        qmm_fuse: bool | None = None,
        qmm_strict_fuse: bool | None = None,
        qmm_allow_dense_fallback: bool | None = None,
        qmm_tpu_path: tp.Literal["hybrid", "packed", "predecode"] | None = None,
        qmm_tpu_auto_xla_max_m: int | None = 1024,
        qmm_policy_table: dict[str, tp.Any] | None = None,
        qmm_allow_input_all_gather: bool = False,
        layout: tp.Any | None = None,
        scale: float | tp.Literal["fan_in", "fan_out"] = 1.0,
        sharding_layout: tp.Any | None = None,
        bias_sharding_layout: tp.Any | None = None,
        output_dtype: Dtype | None = None,
        input_cast_mode: tp.Literal["promote", "to_weight", "weight_to_input"] = "promote",
        rngs: spx.Rngs,
    ):
        self.in_features = in_features
        self.out_features = out_features
        out_features_sum = sum(out_features) if isinstance(out_features, (tuple, list)) else out_features
        self.out_features_sum = int(out_features_sum)
        self.use_bias = use_bias
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.output_dtype = output_dtype
        self.input_cast_mode = input_cast_mode
        self.precision = precision
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.config = config
        self.qmm_platform = qmm_platform
        self.qmm_use_best_config = qmm_use_best_config
        self.qmm_fuse = qmm_fuse
        self.qmm_strict_fuse = qmm_strict_fuse
        self.qmm_allow_dense_fallback = qmm_allow_dense_fallback
        self.qmm_tpu_path = qmm_tpu_path
        self.qmm_tpu_auto_xla_max_m = qmm_tpu_auto_xla_max_m
        self.qmm_policy_table = qmm_policy_table
        self.qmm_allow_input_all_gather = bool(qmm_allow_input_all_gather)
        self.layout = layout
        self.output_scale: float = (
            float(in_features) ** -0.5
            if scale == "fan_in"
            else (float(self.out_features_sum) ** -0.5 if scale == "fan_out" else float(scale))
        )
        self.sharding_layout = TensorLayout.from_any(sharding_layout)
        self.bias_sharding_layout = TensorLayout.from_any(bias_sharding_layout)
        self._ej_group_size: int | None = None

        kernel = kernel_init(rngs.parameters, (in_features, out_features_sum), param_dtype)
        quant_kernel, quant_scales, quant_biases = self._quantize_array(kernel)
        mode, group_size, _bits, needs_biases = self._resolve_ejkernel_params()
        layout_specs = _quantized_linear_layout_spec(
            direction=self._direction,
            use_bias=use_bias,
            mode=mode,
            group_size=group_size,
            needs_biases=needs_biases,
        )
        if self.sharding_layout is not None:
            aux_layout = (
                TensorLayout((None, self.sharding_layout.axes[1]), mode=self.sharding_layout.mode)
                if mode == "channelwise" and len(self.sharding_layout.axes) >= 2
                else self.sharding_layout
            )
            layout_specs["quant_kernel"] = self.sharding_layout
            layout_specs["quant_scales"] = aux_layout
            if needs_biases:
                layout_specs["quant_biases"] = aux_layout
        if self.bias_sharding_layout is not None and use_bias:
            layout_specs["bias"] = self.bias_sharding_layout

        runtime_config = self._runtime_config()
        if runtime_config is not None and runtime_config.dtype not in {
            QuantizationType.BINARY,
            QuantizationType.TERNARY,
        }:
            resolve_ejkernel_quant_params(runtime_config)

        self.quant_kernel = spx.Parameter(quant_kernel, sharding=sharding_for_layout(layout_specs.get("quant_kernel")))
        self.quant_scales = spx.Parameter(quant_scales, sharding=sharding_for_layout(layout_specs.get("quant_scales")))
        self.quant_biases = spx.Parameter(quant_biases, sharding=sharding_for_layout(layout_specs.get("quant_biases")))
        if (
            mode == "channelwise"
            and quant_kernel.dtype == jnp.int4
            and should_pack_int4_companion(in_features, out_features_sum)
        ):
            from ejkernel.modules import pack_int4_adjacent as _pack_int4_adjacent

            self.quant_kernel_packed = spx.Parameter(
                _pack_int4_adjacent(quant_kernel), sharding=sharding_for_layout(layout_specs.get("quant_kernel"))
            )
        else:
            self.quant_kernel_packed = None

        self.bias = (
            spx.Parameter(
                bias_init(rngs.parameters, (out_features_sum,), param_dtype),
                sharding=sharding_for_layout(layout_specs.get("bias")),
            )
            if use_bias
            else None
        )

    def split(self, outputs: Array, *, config: tp.Any | None = None) -> tuple[Array, ...]:
        """Split outputs with the projection's fused layout."""
        if self.layout is None:
            raise ValueError("This quantized linear layer does not carry a fused projection layout.")
        return self.layout.split(outputs, config=config)

    def build_reform_param(
        self, target_prefix: str, *, config: tp.Any | None = None, include_bias: bool | None = None
    ) -> dict:
        """Build checkpoint reform rules from the projection's fused layout."""
        if self.layout is None:
            raise ValueError("This quantized linear layer does not carry a fused projection layout.")
        return self.layout.reform_param(
            target_prefix, config=config, include_bias=self.use_bias if include_bias is None else include_bias
        )

    def _qmm_runtime_kwargs(
        self,
        backend: str,
        *,
        m_tokens: int | None = None,
        quant_mode: str | None = None,
    ) -> dict[str, tp.Any]:
        from easydel.operations.kernels.quantized_matmul import resolve_qmm_runtime_kwargs

        return resolve_qmm_runtime_kwargs(
            self,
            backend,
            m_tokens=m_tokens,
            quant_mode=quant_mode,
            tpu_small_threshold=self.qmm_tpu_auto_xla_max_m,
        )

    def _resolve_ejkernel_params(self) -> tuple[str, int, int, bool]:
        mode, group_size, bits, needs_biases = resolve_ejkernel_quant_params(self.config)
        if self._ej_group_size is not None:
            group_size = int(self._ej_group_size)
        return mode, group_size, bits, needs_biases

    def _quantize_array(self, array: jax.Array):
        mode, group_size, bits, needs_biases = self._resolve_ejkernel_params()
        if mode == "channelwise":
            self._ej_group_size = int(array.shape[0])
            return channelwise_quantize_array(array, bits)
        group_size = _effective_ejkernel_group_size(mode, group_size, tuple(array.shape))
        self._ej_group_size = int(group_size)
        packed = prepack_quantized_weights_jit(array, group_size=group_size, bits=bits, mode=mode)
        return packed if needs_biases else (*packed, None)

    def _runtime_config(self) -> QuantizationConfig | None:
        runtime = self.config.runtime_dtype
        if runtime is None:
            return None
        runtime = QuantizationType(runtime)
        return None if runtime == QuantizationType(self.config.dtype) else QuantizationConfig(dtype=runtime)

    def _runtime_weights(self, kernel_value, scale_value, bias_value, mode, group_size, bits, needs_biases):
        runtime_cfg = self._runtime_config()
        if runtime_cfg is None:
            return kernel_value, scale_value, bias_value, mode, group_size, bits, needs_biases
        dense = self._dequantize_array(kernel_value, scale_value, bias_value)
        r_mode, r_group, r_bits, r_needs = resolve_ejkernel_quant_params(runtime_cfg)
        if r_mode == "channelwise":
            codes, scales, _ = channelwise_quantize_array(dense, r_bits)
            return codes, scales, None, r_mode, r_group, r_bits, r_needs
        r_group = _effective_ejkernel_group_size(r_mode, r_group, tuple(dense.shape))
        packed = prepack_quantized_weights_jit(dense, group_size=r_group, bits=r_bits, mode=r_mode)
        wq, scales, biases = packed if r_needs else (*packed, None)
        return wq, scales, biases, r_mode, r_group, r_bits, r_needs

    def _dequantize_array(self, wq: jax.Array, scale: jax.Array, bias: jax.Array | None):
        mode, group_size, bits, _ = self._resolve_ejkernel_params()
        if mode == "channelwise":
            return (wq.astype(jnp.float32) * scale.astype(jnp.float32)).astype(self.param_dtype)
        return ej_dequantize(wq, scale, bias, group_size=group_size, bits=bits, mode=mode).astype(self.param_dtype)

    def from_quantized(self, rngs: spx.Rngs | None = None) -> RowParallelLinear | ColumnParallelLinear:
        """Convert this quantized linear back into its dense :class:`ParallelLinear` twin."""
        if rngs is None:
            rngs = spx.Rngs(0)
        if self._direction == "row":
            linear_class = RowParallelLinear
        elif self._direction == "column":
            linear_class = ColumnParallelLinear
        else:
            raise ValueError(f"Unknown direction '{self._direction}'. Use 'row' or 'column'.")
        linear = jax.eval_shape(
            lambda r: linear_class(
                in_features=self.in_features,
                out_features=self.out_features,
                use_bias=self.use_bias,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                precision=self.precision,
                kernel_init=self.kernel_init,
                bias_init=self.bias_init,
                layout=getattr(self, "layout", None),
                scale=getattr(self, "output_scale", 1.0),
                sharding_layout=getattr(self, "sharding_layout", None),
                bias_sharding_layout=getattr(self, "bias_sharding_layout", None),
                output_dtype=getattr(self, "output_dtype", None),
                input_cast_mode=getattr(self, "input_cast_mode", "promote"),
                rngs=r,
            ),
            rngs,
        )
        dequantized = self._dequantize_array(
            getattr(self.quant_kernel, "value", self.quant_kernel),
            getattr(self.quant_scales, "value", self.quant_scales),
            getattr(self.quant_biases, "value", self.quant_biases),
        )
        linear.weight = _rebuild_param_preserving_meta(linear.weight, dequantized)
        if self.use_bias:
            linear.bias = _rebuild_param_preserving_meta(linear.bias, self.bias.value)
        return linear

    def restage(self, kernel: jax.Array, bias: jax.Array | None):
        """Quantize and store new dense ``kernel`` (and optional ``bias``) in place."""
        wq, scale, quant_bias = self._quantize_array(getattr(kernel, "value", kernel))
        self.quant_kernel.value = wq
        self.quant_scales.value = scale
        self.quant_biases.value = quant_bias
        if self.quant_kernel_packed is not None and wq.dtype == jnp.int4:
            from ejkernel.modules import pack_int4_adjacent as _pack_int4_adjacent

            self.quant_kernel_packed.value = _pack_int4_adjacent(wq)
        bias_value = getattr(bias, "value", bias)
        if bias_value is not None and self.use_bias:
            self.bias.value = bias_value
        return self

    def _resolve_shard_specs(
        self,
        mesh: MeshLike,
        inputs_2d: Array,
        kernel_value: Array,
        scale_value: Array,
        bias_value: Array | None,
        is_tpu: bool,
    ) -> tuple | None:
        from easydel.operations.kernels.quantized_matmul import resolve_qmm_shard_specs

        return resolve_qmm_shard_specs(
            mesh,
            self._direction,
            inputs_2d,
            kernel_value,
            scale_value,
            bias_value,
            is_tpu,
            partition_spec_fn=partition_spec_for_mesh,
            extract_tp_fn=_extract_tp_axis_name,
        )

    def _distributed_quantized_matmul(
        self,
        inputs_2d: Array,
        kernel_value: Array,
        scale_value: Array,
        bias_value: Array | None,
        *,
        group_size: int,
        bits: int,
        mode: str,
    ) -> Array:
        from easydel.operations.kernels.quantized_matmul import run_distributed_quantized_matmul

        backend = jax.default_backend()
        qmm_kwargs = self._qmm_runtime_kwargs(backend, m_tokens=int(inputs_2d.shape[0]), quant_mode=mode)
        return run_distributed_quantized_matmul(
            inputs_2d,
            kernel_value,
            scale_value,
            bias_value,
            group_size=group_size,
            bits=bits,
            mode=mode,
            direction=self._direction,
            qmm_kwargs=qmm_kwargs,
            backend=backend,
            allow_input_all_gather=self.qmm_allow_input_all_gather,
            qmm_fn=ej_quantized_matmul,
            shard_map_fn=shard_map,
            pick_mesh_fn=pick_array_mesh,
            resolve_specs_fn=self._resolve_shard_specs,
        )

    @jax.named_scope("easydel-linear-quantized-call")
    def forward(self, inputs: Array, w: Array | None = None) -> Array:
        """Apply the quantized linear transformation to ``inputs``."""
        if self.dtype is not None:
            inputs = inputs.astype(self.dtype)

        runtime_config = self._runtime_config() if w is None else None
        if runtime_config is not None and runtime_config.dtype in {QuantizationType.BINARY, QuantizationType.TERNARY}:
            dense_kernel = self._dequantize_array(
                self.quant_kernel.value, self.quant_scales.value, self.quant_biases.value
            )
            w = quantize(dense_kernel, config=runtime_config).astype(self.dtype or dense_kernel.dtype)

        out_dtype = self.output_dtype if self.output_dtype is not None else self.dtype
        if w is not None:
            kernel = w.astype(self.dtype) if self.dtype is not None else w
            subscript = "...ik,...kj->...ij" if inputs.ndim > 1 else "...k,...kj->...j"
            einsum_kw: dict[str, tp.Any] = {"precision": self.precision, "optimize": True}
            if self.output_dtype is not None:
                einsum_kw["preferred_element_type"] = self.output_dtype
            out = jnp.einsum(subscript, inputs, kernel, **einsum_kw)
        else:
            kernel_value = getattr(self.quant_kernel, "value", self.quant_kernel)
            scale_value = getattr(self.quant_scales, "value", self.quant_scales)
            bias_value = getattr(self.quant_biases, "value", self.quant_biases)
            mode, group_size, bits, needs_biases = self._resolve_ejkernel_params()
            if needs_biases and bias_value is None:
                raise ValueError("Affine quantization requires quant_biases; re-quantize the module weights.")
            kernel_value, scale_value, bias_value, mode, group_size, bits, needs_biases = self._runtime_weights(
                kernel_value, scale_value, bias_value, mode, group_size, bits, needs_biases
            )
            flat_in = inputs.reshape((-1, inputs.shape[-1]))
            if mode == "channelwise":
                from easydel.layers.quantization._configs import explicit_activation_kwargs
                from easydel.operations import resolve_operation

                act_bits = getattr(self.config, "activation_bits", None)
                act_kw = explicit_activation_kwargs(self.config) or {
                    "quantize_activations": act_bits is not None,
                    "activation_bits": int(act_bits) if act_bits is not None else 8,
                }
                cw_qmm_op = resolve_operation("channelwise_quantized_matmul", runtime_dtype=inputs.dtype)
                out = cw_qmm_op(flat_in, kernel_value, scale_value, **act_kw)
            else:
                out = self._distributed_quantized_matmul(
                    flat_in, kernel_value, scale_value, bias_value, group_size=group_size, bits=bits, mode=mode
                )
            out = out.reshape((*inputs.shape[:-1], self.out_features_sum))
            if out_dtype is not None:
                out = out.astype(out_dtype)

        if self.output_scale != 1.0:
            out = out * self.output_scale
        if self.use_bias and self.bias is not None and (b := self.bias.value) is not None:
            if out_dtype is not None:
                b = b.astype(out_dtype)
            out = out + jnp.reshape(b, (1,) * (out.ndim - 1) + (-1,))
        return out.astype(self.output_dtype) if self.output_dtype is not None else out

    def native_forward(self, inputs: Array, *, w: Array | None = None) -> Array:
        """Trace-safe alias to :meth:`forward` for chunked LM-head helpers."""
        return self(inputs=inputs, w=w)

    @property
    def wqdtype(self) -> QuantizationType:
        return QuantizationType(self.config.dtype)

    def __repr__(self):
        return f"{self.__class__.__name__}(in_features={self.in_features}, out_features={self.out_features}, wqdtype={self.wqdtype})"

    __str__ = __repr__


class RowParallelLinearQuantized(ParallelLinearQuantized):
    """Row-parallel quantized linear layer (input dimension partitioned)."""

    _direction: tp.Literal["row"] = "row"


class ColumnParallelLinearQuantized(ParallelLinearQuantized):
    """Column-parallel quantized linear layer (output dimension partitioned)."""

    _direction: tp.Literal["column"] = "column"
