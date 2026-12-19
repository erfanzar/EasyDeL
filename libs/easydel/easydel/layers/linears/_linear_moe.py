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

"""Per-expert dense and channelwise-quantized MoE linear layers."""

from __future__ import annotations

import typing

import jax
import spectrax as spx
from ejkernel.modules import GroupedMatmulConfig, grouped_matmul  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import common_types

from easydel.infra.sharding import (
    RuntimeShardingResolver,
    TensorLayout,
    moe_expert_param_layout_scope,
    moe_fsdp_shard_expert_weights_enabled,
    sharding_for_layout,
)

from ._linear import promote_dtype

BATCH = common_types.BATCH
EMPTY = common_types.EMPTY
EMBED = common_types.EMBED
EXPERT = common_types.EXPERT
MODE_TRAIN = common_types.MODE_TRAIN
EP = common_types.EP
DP = common_types.DP
FSDP = common_types.FSDP
TP = common_types.TP
SP = common_types.SP

default_kernel_init = jax.nn.initializers.lecun_normal()
default_bias_init = jax.nn.initializers.zeros
Initializer = jax.nn.initializers.Initializer

_FLOAT8_DTYPES = (
    jnp.float8_e4m3b11fnuz,
    jnp.float8_e4m3fn,
    jnp.float8_e4m3fnuz,
    jnp.float8_e5m2,
    jnp.float8_e5m2fnuz,
)


def _moe_parameter_layout(
    *,
    direction: typing.Literal["row", "column"] | None,
    use_expert_tensor_mode: bool,
    is_bias: bool = False,
    fsdp_shard_expert_weights: bool | None = None,
) -> TensorLayout | None:
    """Build the per-expert :class:`TensorLayout` for an MoE weight or bias."""
    if direction is None:
        return None
    if fsdp_shard_expert_weights is None:
        fsdp_shard_expert_weights = moe_fsdp_shard_expert_weights_enabled()
    if use_expert_tensor_mode:
        if is_bias:
            return TensorLayout((TP, None))
        return TensorLayout((TP, FSDP, None) if fsdp_shard_expert_weights else (TP, None, None))
    expert_entry = (EP, FSDP) if fsdp_shard_expert_weights else EP
    if is_bias:
        return TensorLayout((expert_entry, TP))
    return TensorLayout((expert_entry, None, TP) if direction == "column" else (expert_entry, TP, None))


class ParallelMoELinear(spx.Module):
    """Per-expert batched linear layer consuming tokens sorted/grouped by expert."""

    _direction: typing.Literal["row", "column"] | None = None

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        out_first: bool = False,
        kernel_init: Initializer = default_kernel_init,
        bias_init: Initializer = default_bias_init,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        partition_manager: RuntimeShardingResolver | None = None,
        direction: typing.Literal["row", "column"] | None = None,
        use_expert_tensor_mode: bool = False,
        weight_modif_fn: typing.Callable[[Array], Array] | None = None,
        rngs: spx.Rngs,
    ):
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.out_first = out_first
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.runtime_sharding_resolver = (
            runtime_sharding_resolver if runtime_sharding_resolver is not None else partition_manager
        )
        self.use_expert_tensor_mode = use_expert_tensor_mode
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.weight_modif_fn = weight_modif_fn
        if direction is not None:
            if direction not in ("row", "column"):
                raise ValueError(f"direction must be 'row' or 'column', got '{direction}'")
            self._direction = direction
        kshape = (num_experts, out_features, in_features) if out_first else (num_experts, in_features, out_features)
        weight_layout = _moe_parameter_layout(
            direction=self._direction, use_expert_tensor_mode=use_expert_tensor_mode, is_bias=False
        )
        self.weight = spx.Parameter(
            kernel_init(rngs.param, kshape, param_dtype), sharding=sharding_for_layout(weight_layout)
        )
        if use_bias:
            bias_layout = _moe_parameter_layout(
                direction=self._direction, use_expert_tensor_mode=use_expert_tensor_mode, is_bias=True
            )
            self.bias = spx.Parameter(
                bias_init(rngs.param, (num_experts, out_features), self.param_dtype),
                sharding=sharding_for_layout(bias_layout),
            )
        else:
            self.bias = None

    @property
    def direction(self) -> typing.Literal["row", "column"] | None:
        return self._direction

    @property
    def can_use_shard_map(self) -> bool:
        return self.runtime_sharding_resolver is not None and self._direction is not None

    @property
    def alt_sharding(self) -> PartitionSpec | None:
        from easydel.layers.moe._communication_utils import get_moe_partition_spec

        if self.direction is None:
            return None
        if self.use_expert_tensor_mode:
            return get_moe_partition_spec(self.runtime_sharding_resolver, "column", self.use_expert_tensor_mode, False)
        if self.direction in ("row", "column"):
            return get_moe_partition_spec(
                self.runtime_sharding_resolver, self.direction, self.use_expert_tensor_mode, False
            )
        raise NotImplementedError(f"ALT-Sharding Rule for direction={self.direction!r} is not implemented!.")

    @property
    def alt_sharding_axis(self) -> list[str] | None:
        spec = self.alt_sharding
        return None if spec is None else list(spec)

    @property
    def expert_axis(self) -> str:
        return TP if self.use_expert_tensor_mode else EP

    def forward(
        self,
        inputs: Float[Array, "tokens_ragged hidden_dim"],
        group_sizes: Int[Array, "num_groups"],  # noqa
        sorted_experts: Int[Array, "tokens_ragged"] | None = None,  # noqa
    ) -> Float[Array, "tokens_ragged out_dim"]:
        """Apply per-expert grouped matmul and optional bias to expert-sorted tokens."""
        weight = self.weight.value
        if self.weight_modif_fn is not None:
            weight = self.weight_modif_fn(weight)
        if weight.dtype in _FLOAT8_DTYPES:
            weight = weight.astype("f4")
        inputs, weight = promote_dtype((inputs, weight), dtype=self.dtype)

        quant_rule = spx.quantization.rule_for(self, "ragged_dot")
        if quant_rule is not None and quant_rule.act_qtype is not None and not self.out_first:
            out = spx.quantization.qragged_dot(
                inputs, weight, group_sizes, rule=quant_rule, preferred_element_type=jnp.bfloat16
            )
            return out + (
                self._expand_bias_ragged(group_sizes, sorted_experts=sorted_experts, total_rows=inputs.shape[0])
                if self.bias is not None
                else 0
            )
        if quant_rule is not None:
            weight = spx.quantization.fake_quant(weight, rule=quant_rule, contracting_axes=(1,), is_weight=True)
            inputs = spx.quantization.fake_quant(
                inputs, rule=quant_rule, contracting_axes=(inputs.ndim - 1,), is_weight=False
            )

        compute_f32 = jnp.dtype(inputs.dtype) == jnp.float32
        output = grouped_matmul(
            inputs,
            weight,
            group_sizes,
            preferred_element_type=jnp.float32 if compute_f32 else jnp.bfloat16,
            precision=jax.lax.Precision.HIGHEST if compute_f32 else jax.lax.Precision.DEFAULT,
            transpose_rhs=self.out_first,
            platform="xla",
            cfg=GroupedMatmulConfig(bypass_xla_tiling=True),
        )
        if self.bias is not None:
            output += self._expand_bias_ragged(group_sizes, sorted_experts=sorted_experts, total_rows=inputs.shape[0])
        return output

    def _expand_bias_ragged(
        self,
        group_sizes: Int[Array, "num_groups"],  # noqa
        sorted_experts: Int[Array, "tokens_ragged"] | None = None,  # noqa
        total_rows: int | None = None,
    ) -> Float[Array, "tokens_ragged out_dim"]:
        indices = (
            sorted_experts
            if sorted_experts is not None
            else jnp.repeat(jnp.arange(self.bias.value.shape[0]), group_sizes, total_repeat_length=total_rows)
        )
        return self.bias.value[indices]

    def kernel_view(self) -> Array | tuple[Array, Array]:
        """Return the expert kernel for the fused-MoE path."""
        return self.weight.value

    def quantization_supported(self, config) -> bool:
        """Return ``True`` when :meth:`to_quantized` supports ``config`` on this layer."""
        from easydel.layers.quantization import QuantizationType

        bits = 8 if config.bits is None else int(config.bits)
        return (
            config.dtype == QuantizationType.CHANNELWISE and bits in (4, 8) and not self.out_first and self.bias is None
        )

    def to_quantized(self, config, **kwargs) -> ParallelMoELinearQuantized:
        """Convert to a channelwise INT4/INT8 :class:`ParallelMoELinearQuantized` twin."""
        grouped_platform = kwargs.get("qmm_platform")
        if grouped_platform is not None and grouped_platform not in ("xla", "pallas"):
            raise ValueError(f"qmm_platform must be 'xla' or 'pallas' for MoE experts, got {grouped_platform!r}.")
        from easydel.layers.quantization import QuantizationType

        if config.dtype != QuantizationType.CHANNELWISE:
            raise NotImplementedError(f"MoE expert quantization supports channelwise only, got {config.dtype}.")
        bits = 8 if config.bits is None else int(config.bits)
        if bits not in (4, 8):
            raise NotImplementedError(f"MoE expert quantization supports 4/8-bit codes, got {bits}.")
        if self.out_first:
            raise NotImplementedError("Quantized MoE experts require out_first=False kernels.")
        if self.bias is not None:
            raise NotImplementedError("Quantized MoE experts do not support per-expert bias yet.")

        dense_axes = getattr(getattr(self.weight, "sharding", None), "axis_names", None) or ()
        fsdp_sharded = any(FSDP in (e if isinstance(e, (tuple, list)) else (e,)) for e in dense_axes)
        with moe_expert_param_layout_scope(fsdp_shard_expert_weights=fsdp_sharded):
            lazy_module = jax.eval_shape(
                lambda rngs: ParallelMoELinearQuantized(
                    num_experts=self.num_experts,
                    in_features=self.in_features,
                    out_features=self.out_features,
                    use_bias=False,
                    out_first=self.out_first,
                    kernel_init=self.kernel_init,
                    bias_init=self.bias_init,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    runtime_sharding_resolver=self.runtime_sharding_resolver,
                    direction=self._direction,
                    use_expert_tensor_mode=self.use_expert_tensor_mode,
                    quantization_bits=bits,
                    activation_bits=(
                        config.activation_bits if getattr(config, "activation_policy", "auto") == "explicit" else None
                    ),
                    grouped_platform=grouped_platform,
                    rngs=rngs,
                ),
                spx.Rngs(0),
            )
        if isinstance(self.weight.value, jax.ShapeDtypeStruct):
            return lazy_module
        return lazy_module.restage_from_dense(self.weight.value, expert_chunk=kwargs.get("expert_chunk"))


@jax.tree_util.register_pytree_node_class
class _QuantizedExpertKernel(tuple):
    """Tuple-compatible ``(codes, scales)`` kernel view carrying static activation/backend metadata."""

    def __new__(cls, codes, scales, activation_bits, grouped_platform=None):
        obj = super().__new__(cls, (codes, scales))
        obj.activation_bits = activation_bits
        obj.grouped_platform = grouped_platform
        return obj

    def tree_flatten(self):
        return tuple(self), (self.activation_bits, self.grouped_platform)

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        return cls(*leaves, *aux)


class ParallelMoELinearQuantized(ParallelMoELinear):
    """Channelwise INT4/INT8 stacked MoE expert weights."""

    def __init__(
        self,
        *args,
        quantization_bits: int = 8,
        activation_bits: int | None = None,
        grouped_platform: str | None = None,
        **kwargs,
    ):
        self._quantization_bits = int(quantization_bits)
        self._activation_bits = activation_bits
        if grouped_platform not in (None, "xla", "pallas"):
            raise ValueError(f"grouped_platform must be None, 'xla', or 'pallas'; got {grouped_platform!r}.")
        self._grouped_platform = grouped_platform
        super().__init__(*args, **kwargs)
        weight_layout = _moe_parameter_layout(
            direction=self._direction, use_expert_tensor_mode=self.use_expert_tensor_mode, is_bias=False
        )
        scales_layout = TensorLayout((weight_layout.axes[0], None, weight_layout.axes[2]))
        kshape = self.weight.value.shape
        code_dtype = jnp.int8 if self._quantization_bits == 8 else jnp.int4
        is_abstract = isinstance(self.weight.value, jax.ShapeDtypeStruct)
        self.quant_kernel = spx.Parameter(
            jax.ShapeDtypeStruct(kshape, code_dtype) if is_abstract else jnp.zeros(kshape, code_dtype),
            sharding=sharding_for_layout(weight_layout),
        )
        self.quant_scales = spx.Parameter(
            jax.ShapeDtypeStruct((kshape[0], 1, kshape[2]), jnp.float32)
            if is_abstract
            else jnp.ones((kshape[0], 1, kshape[2]), jnp.float32),
            sharding=sharding_for_layout(scales_layout),
        )
        self.quant_biases = None
        self.weight = None

    def quantization_supported(self, config) -> bool:
        del config
        return False

    def to_quantized(self, config, **kwargs) -> ParallelMoELinearQuantized:
        del config, kwargs
        return self

    def restage_from_dense(self, dense_kernel: Array, expert_chunk: int | None = None) -> ParallelMoELinearQuantized:
        """Quantize a concrete dense ``[experts, in, out]`` stack into ``quant_kernel`` / ``quant_scales``."""
        from ._linear_quantized import channelwise_quantize_array

        codes, scales, _ = channelwise_quantize_array(dense_kernel, self._quantization_bits, expert_chunk=expert_chunk)
        self.quant_kernel = spx.Parameter(codes, sharding=self.quant_kernel.sharding)
        self.quant_scales = spx.Parameter(scales, sharding=self.quant_scales.sharding)
        return self

    def kernel_view(self) -> tuple[Array, Array]:
        """Return ``(codes, scales)`` (with activation/backend metadata when explicit)."""
        if self._activation_bits is not None:
            return _QuantizedExpertKernel(
                self.quant_kernel.value, self.quant_scales.value, self._activation_bits, self._grouped_platform
            )
        return (self.quant_kernel.value, self.quant_scales.value)

    def forward(
        self,
        inputs: Float[Array, "tokens_ragged hidden_dim"],
        group_sizes: Int[Array, "num_groups"],  # noqa
        sorted_experts: Int[Array, "tokens_ragged"] | None = None,  # noqa
    ) -> Float[Array, "tokens_ragged out_dim"]:
        """Apply channelwise quantized grouped matmul."""
        del sorted_experts
        pref_dtype = jnp.bfloat16 if self.dtype != jnp.float32 else jnp.float32
        if self._activation_bits is not None:
            from ejkernel.modules import grouped_matmul_channelwise

            return grouped_matmul_channelwise(
                inputs,
                self.quant_kernel.value,
                self.quant_scales.value,
                group_sizes,
                activation_bits=self._activation_bits,
                preferred_element_type=pref_dtype,
                platform=self._grouped_platform or "xla",
            )
        from ejkernel.modules import grouped_matmul_w8a8  # pyright: ignore[reportMissingTypeStubs]

        codes = self.quant_kernel.value
        if codes.dtype != jnp.int8:
            codes = codes.astype(jnp.int8)
        return grouped_matmul_w8a8(
            inputs, codes, self.quant_scales.value, group_sizes, preferred_element_type=pref_dtype
        )


class RowParallelMoELinear(ParallelMoELinear):
    """Row-parallel MoE expert linear layer."""

    _direction: typing.Literal["row", "column"] | None = "row"

    if typing.TYPE_CHECKING:

        def __call__(
            self,
            inputs: Float[Array, "tokens_ragged hidden_dim"],
            group_sizes: Int[Array, "num_groups"],  # noqa
            sorted_experts: Int[Array, "tokens_ragged"] | None = None,  # noqa
        ) -> Float[Array, "tokens_ragged out_dim"]: ...


class ColumnParallelMoELinear(ParallelMoELinear):
    """Column-parallel MoE expert linear layer."""

    _direction: typing.Literal["row", "column"] | None = "column"

    if typing.TYPE_CHECKING:

        def __call__(
            self,
            inputs: Float[Array, "tokens_ragged hidden_dim"],
            group_sizes: Int[Array, "num_groups"],  # noqa
            sorted_experts: Int[Array, "tokens_ragged"] | None = None,  # noqa
        ) -> Float[Array, "tokens_ragged out_dim"]: ...
