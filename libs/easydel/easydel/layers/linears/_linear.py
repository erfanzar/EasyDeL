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

"""Tensor-parallel linear layers (base, row-parallel, and column-parallel)."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jax import lax
from jaxtyping import Array, Shaped
from spectrax.common_types import ColumnWise, Replicated, RowWise, SRowWise

from easydel.infra.sharding import TensorLayout, sharding_for_layout
from easydel.layers.norms import promote_dtype
from easydel.layers.quantization._configs import QuantizationConfig

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

    from ._linear_quantized import ColumnParallelLinearQuantized, RowParallelLinearQuantized


class FusedProjectionLayout(tp.Protocol):
    """Minimal protocol carried by fused projection linears."""

    def split(self, x: Array, *, config: EasyDeLBaseConfig | None = None) -> tuple[Array, ...]: ...

    def reform_param(
        self, target_prefix: str, *, config: EasyDeLBaseConfig | None = None, include_bias: bool = False
    ) -> dict: ...


Dtype = jnp.dtype
Initializer = jax.nn.initializers.Initializer
PrecisionLike = lax.PrecisionLike
Shape = collections.abc.Sequence[int]
AxisNames = str | collections.abc.Sequence[str] | tuple[str, ...]

default_kernel_init = jax.nn.initializers.lecun_normal()
default_bias_init = jax.nn.initializers.zeros


class ParallelLinear(spx.Module):
    """Base parallel linear layer ``y = scale * (x @ W) + b`` with explicit sharding hooks."""

    _direction: tp.Literal["row", "column"] | None = None

    if tp.TYPE_CHECKING:

        def __call__(
            self,
            inputs: Shaped[Array, "... in_features"],
            w: Array | None = None,
        ) -> Shaped[Array, "... out_features"]: ...

    def __init__(
        self,
        in_features: int,
        out_features: int | collections.abc.Sequence[int],
        *,
        scale: float | tp.Literal["fan_in", "fan_out"] = 1.0,
        use_bias: bool = True,
        dtype: Dtype | None = None,
        param_dtype: Dtype = jnp.float32,
        precision: PrecisionLike = None,
        kernel_init: Initializer = default_kernel_init,
        bias_init: Initializer = default_bias_init,
        rngs: spx.Rngs | None = None,
        layout: FusedProjectionLayout | None = None,
        sharding_layout: TensorLayout | tp.Any | None = None,
        bias_sharding_layout: TensorLayout | tp.Any | None = None,
        output_dtype: Dtype | None = None,
        input_cast_mode: tp.Literal["promote", "to_weight", "weight_to_input"] = "promote",
    ):
        if input_cast_mode not in ("promote", "to_weight", "weight_to_input"):
            raise ValueError(
                f"Invalid input_cast_mode={input_cast_mode!r}; expected 'promote', 'to_weight', or 'weight_to_input'."
            )
        rngs_computed = spx.Rngs(0) if rngs is None else rngs
        out_features_sum = sum(out_features) if isinstance(out_features, collections.abc.Sequence) else out_features
        scale_computed: float = (
            in_features**-0.5 if scale == "fan_in" else (out_features_sum**-0.5 if scale == "fan_out" else scale)
        )
        self._scale_operator: tp.Callable[[Array], Array] = (
            (lambda x: x * scale_computed) if scale_computed != 1.0 else (lambda x: x)
        )
        self.output_scale: float = scale_computed
        self.in_features: int = in_features
        self.out_features: int | collections.abc.Sequence[int] = out_features
        self.layout: FusedProjectionLayout | None = layout
        self.sharding_layout: TensorLayout | None = TensorLayout.from_any(sharding_layout)
        self.bias_sharding_layout: TensorLayout | None = TensorLayout.from_any(bias_sharding_layout)
        self.use_bias: bool = use_bias
        self.dtype: Dtype | None = dtype
        self.param_dtype: Dtype = param_dtype
        self.output_dtype: Dtype | None = output_dtype
        self.input_cast_mode: tp.Literal["promote", "to_weight", "weight_to_input"] = input_cast_mode
        self.precision: PrecisionLike = precision
        self.kernel_init: Initializer = kernel_init
        self.bias_init: Initializer = bias_init

        weight_layout = self.sharding_layout
        if weight_layout is None:
            if self._direction == "row":
                weight_layout = TensorLayout.from_any(RowWise)
            elif self._direction == "column":
                weight_layout = TensorLayout.from_any(ColumnWise)
        self.weight: spx.Parameter = spx.Parameter(
            kernel_init(rngs_computed.parameters, (in_features, out_features_sum), param_dtype),
            sharding=sharding_for_layout(weight_layout),
        )
        if use_bias:
            bias_layout = (
                self.bias_sharding_layout
                if self.bias_sharding_layout is not None
                else TensorLayout.from_any(SRowWise if self._direction == "column" else Replicated)
            )
            self.bias: spx.Parameter | None = spx.Parameter(
                bias_init(rngs_computed.parameters, (out_features_sum,), param_dtype),
                sharding=sharding_for_layout(bias_layout),
            )
        else:
            self.bias = None
        self.distributed_matmul: tp.Any | None = None

    def split(self, outputs: Array, *, config: EasyDeLBaseConfig | None = None) -> tuple[Array, ...]:
        """Split outputs with the projection's fused layout."""
        if self.layout is None:
            raise ValueError("This linear layer does not carry a fused projection layout.")
        return self.layout.split(outputs, config=config)

    def build_reform_param(
        self, target_prefix: str, *, config: EasyDeLBaseConfig | None = None, include_bias: bool | None = None
    ) -> dict:
        """Build checkpoint reform rules from the projection's fused layout."""
        if self.layout is None:
            raise ValueError("This linear layer does not carry a fused projection layout.")
        return self.layout.reform_param(
            target_prefix, config=config, include_bias=self.use_bias if include_bias is None else include_bias
        )

    def forward(
        self, inputs: Shaped[Array, "... in_features"], w: Array | None = None
    ) -> Shaped[Array, "... out_features"]:
        """Apply ``scale * (inputs @ kernel) + bias`` with optional QAT and collective matmul."""
        kernel = self.weight.value if w is None else w
        if kernel is None:
            raise ValueError("ParallelLinear kernel is missing. This layer cannot run without kernel weights.")
        bias = self.bias.value if (self.use_bias and self.bias is not None) else None

        if self.input_cast_mode == "to_weight":
            inputs_p, kernel_p = inputs.astype(kernel.dtype), kernel
            bias_p = bias.astype(self.output_dtype or kernel.dtype) if bias is not None else None
        elif self.input_cast_mode == "weight_to_input":
            inputs_p, kernel_p = inputs, kernel.astype(inputs.dtype)
            bias_p = bias.astype(self.output_dtype or inputs.dtype) if bias is not None else None
        elif bias is not None:
            inputs_p, kernel_p, bias_p = promote_dtype((inputs, kernel, bias), dtype=self.dtype)
            if self.output_dtype is not None and bias_p is not None:
                bias_p = bias.astype(self.output_dtype)
        else:
            inputs_p, kernel_p = promote_dtype((inputs, kernel), dtype=self.dtype)
            bias_p = None

        out_features = (
            sum(self.out_features) if isinstance(self.out_features, collections.abc.Sequence) else self.out_features
        )
        eff_precision = (
            lax.Precision.HIGHEST
            if (self.output_dtype is not None and jnp.dtype(inputs_p.dtype) == jnp.float32 and self.precision is None)
            else self.precision
        )
        quant_rule = spx.quantization.rule_for(self, "dot_general")
        with jax.named_scope(f"easydel/linear/{type(self).__name__}/in{self.in_features}/out{out_features}"):
            y: Shaped[Array, "... out_features"] | None = None
            if self.distributed_matmul is not None and (
                self.output_dtype is None or jnp.dtype(self.output_dtype) == jnp.dtype(inputs_p.dtype)
            ):
                if quant_rule is not None:
                    kernel_p = spx.quantization.fake_quant(
                        kernel_p, rule=quant_rule, contracting_axes=(0,), is_weight=True
                    )
                    inputs_p = spx.quantization.fake_quant(
                        inputs_p, rule=quant_rule, contracting_axes=(inputs_p.ndim - 1,), is_weight=False
                    )
                y = self.distributed_matmul(inputs_p, kernel_p)
            if y is None:
                if quant_rule is not None:
                    y = spx.quantization.qdot_general(
                        inputs_p,
                        kernel_p,
                        (((inputs_p.ndim - 1,), (0,)), ((), ())),
                        rule=quant_rule,
                        rhs_is_weight=True,
                        precision=eff_precision,
                        preferred_element_type=self.output_dtype,
                    )
                elif self.output_dtype is not None:
                    y = jnp.einsum(
                        "...i,io->...o",
                        inputs_p,
                        kernel_p,
                        precision=eff_precision,
                        preferred_element_type=self.output_dtype,
                    )
                else:
                    y = jnp.einsum("...i,io->...o", inputs_p, kernel_p, precision=self.precision)

        y_final = self._scale_operator(y)
        if bias_p is not None:
            y_final = y_final + bias_p
        return y_final.astype(self.output_dtype) if self.output_dtype is not None else y_final

    def native_forward(
        self, inputs: Shaped[Array, "... in_features"], *, w: Array | None = None
    ) -> Shaped[Array, "... out_features"]:
        """Trace-safe alias to :meth:`forward` used by chunked LM-head helpers."""
        return self.forward(inputs=inputs, w=w)

    def to_quantized(
        self, config: QuantizationConfig, **kwargs
    ) -> ColumnParallelLinearQuantized | RowParallelLinearQuantized:
        """Convert this dense layer into its quantized twin preserving layout, scale, and sharding."""
        friend = self._quantized_friend
        lazy_module = jax.eval_shape(
            lambda rngs: friend(
                in_features=self.in_features,
                out_features=self.out_features,
                scale=getattr(self, "output_scale", 1.0),
                use_bias=self.use_bias,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                precision=self.precision,
                kernel_init=self.kernel_init,
                bias_init=self.bias_init,
                config=config,
                layout=self.layout,
                sharding_layout=self.sharding_layout,
                bias_sharding_layout=self.bias_sharding_layout,
                output_dtype=self.output_dtype,
                input_cast_mode=self.input_cast_mode,
                **kwargs,
                rngs=rngs,
            ),
            spx.Rngs(0),
        )
        return (
            lazy_module
            if isinstance(self.weight.value, jax.ShapeDtypeStruct)
            else lazy_module.restage(kernel=self.weight, bias=self.bias)
        )

    @property
    def _quantized_friend(self) -> type[RowParallelLinearQuantized] | type[ColumnParallelLinearQuantized]:
        from ._linear_quantized import ColumnParallelLinearQuantized, RowParallelLinearQuantized

        if self._direction == "row":
            return RowParallelLinearQuantized
        if self._direction == "column":
            return ColumnParallelLinearQuantized
        raise ValueError("unknown direction, with no friend!")


class RowParallelLinear(ParallelLinear):
    """:class:`ParallelLinear` with kernel sharded along the contraction axis."""

    _direction: tp.Literal["row"] = "row"


class ColumnParallelLinear(ParallelLinear):
    """:class:`ParallelLinear` with kernel sharded along the output axis."""

    _direction: tp.Literal["column"] = "column"
