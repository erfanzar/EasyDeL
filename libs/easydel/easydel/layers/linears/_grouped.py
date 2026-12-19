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

"""Block-diagonal grouped linear projection."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Float
from spectrax.common_types import ColumnWise

from easydel.infra.sharding import sharding_for_layout

__all__ = ("GroupedLinear",)


class GroupedLinear(spx.Module):
    """Block-diagonal grouped linear mapping each group ``g`` through its own ``[in, out]`` block."""

    def __init__(
        self,
        in_features_per_group: int,
        out_features_per_group: int,
        n_groups: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        kernel_init: tp.Callable | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.in_features_per_group = in_features_per_group
        self.out_features_per_group = out_features_per_group
        self.n_groups = n_groups
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        init = jax.nn.initializers.lecun_normal() if kernel_init is None else kernel_init
        self.weight = spx.Parameter(
            init(rngs.param, (in_features_per_group, n_groups * out_features_per_group), param_dtype),
            sharding=sharding_for_layout(ColumnWise),
        )

    def forward(self, x: Float[Array, "batch seq groups in_per_group"]) -> Float[Array, "batch seq groups out"]:
        """Apply the per-group projection."""
        kernel = self.weight.value.astype(self.dtype if self.dtype is not None else x.dtype)
        kernel = kernel.reshape(self.in_features_per_group, self.n_groups, self.out_features_per_group)
        x = x.astype(kernel.dtype)
        quant_rule = spx.quantization.rule_for(self, "dot_general")
        if quant_rule is not None:
            kernel = spx.quantization.fake_quant(kernel, rule=quant_rule, contracting_axes=(0,), is_weight=True)
            x = spx.quantization.fake_quant(x, rule=quant_rule, contracting_axes=(x.ndim - 1,), is_weight=False)
        return jnp.einsum("bsgi,igr->bsgr", x, kernel, precision=self.precision)
