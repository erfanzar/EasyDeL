# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Variance-preserving orthogonal residual gate.

Mixes a sublayer branch output ``x`` and the incoming residual stream ``r``
using learned per-channel weights ``w`` parameterized so that the squared
weights sum to unity on every channel::

    branch_gate   = sigmoid(w)
    residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(w))
    output        = branch_gate * x + residual_gate * r

Because ``branch_gate**2 + residual_gate**2 == 1``, the gate preserves variance
for independent unit-variance inputs across arbitrary depth.
"""

from __future__ import annotations

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, DTypeLike, Float
from spectrax.common_types import Replicated

from easydel.infra.sharding import sharding_for_layout

__all__ = ("OrthogonalResidualGate",)


class OrthogonalResidualGate(spx.Module):
    """Per-channel variance-preserving orthogonal residual gate.

    Computes::

        branch_gate = sigmoid(weight)
        residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(weight))
        output = branch_gate * hidden_states + residual_gate * residual

    The learnable vector ``weight`` of shape ``(hidden_size,)`` is initialized
    to zeros (yielding ``branch_gate = 0.5``, ``residual_gate = sqrt(3)/2``)
    and replicated across all mesh axes.

    Attributes:
        hidden_size (int): Feature width of the residual stream.
        dtype (DTypeLike): Compute / output dtype for mixing (default ``jnp.float32``).
        param_dtype (DTypeLike): Storage dtype for ``weight`` (default ``jnp.float32``).
        weight (ArrayParam): Per-channel gate logits of shape ``(hidden_size,)``.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        rngs: spx.Rngs | None = None,
    ) -> None:
        """Initialize a zero-centered orthogonal residual gate.

        Args:
            hidden_size: Size of the trailing residual feature dimension.
            dtype: Compute and output dtype for the gated sum. Defaults to ``jnp.float32``.
            param_dtype: Storage dtype for ``weight``. Defaults to ``jnp.float32``.
            rngs: SpecTrax random number generators. Creates seed-0 default if None.
        """
        from easydel.infra.utils import ArrayParam

        if rngs is None:
            rngs = spx.Rngs(0)
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.weight = ArrayParam.bound(
            shape=(self.hidden_size,),
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.parameters,
            sharding=sharding_for_layout(Replicated),
        )

    @jax.named_scope("easydel-orthogonal-residual-gate")
    def forward(
        self,
        hidden_states: Float[Array, "... hidden"],
        residual: Float[Array, "... hidden"],
    ) -> Float[Array, "... hidden"]:
        """Mix ``hidden_states`` and ``residual`` with orthogonal per-channel gates.

        Args:
            hidden_states: Sublayer branch output ``(..., hidden_size)``.
            residual: Incoming residual stream ``(..., hidden_size)``.

        Returns:
            Mixed residual stream in ``self.dtype`` with shape ``(..., hidden_size)``.
        """
        compute_dtype = self.dtype if self.dtype is not None else jnp.float32
        weight = self.weight.value.astype(compute_dtype)
        branch_gate = jax.nn.sigmoid(weight)
        residual_gate = jnp.sqrt(1.0 + branch_gate) * jnp.exp(-0.5 * jax.nn.softplus(weight))
        return branch_gate * hidden_states.astype(compute_dtype) + residual_gate * residual.astype(compute_dtype)
