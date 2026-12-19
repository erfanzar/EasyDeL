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

"""Qwen4-style gated hyper-connections over flat ``[batch, seq, hc_count * hidden]`` streams."""

from __future__ import annotations

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Float

from ..linears import ColumnParallelLinear, RowParallelLinear
from ..norms import RMSNorm

__all__ = ("GatedResidual", "expand_streams", "inject_streams")


def expand_streams(
    hidden_states: Float[Array, "batch seq hidden"], hc_count: int
) -> Float[Array, "batch seq hc*hidden"]:
    """Widen ``hidden_states`` into ``hc_count`` concatenated streams along the last axis."""
    return jnp.tile(hidden_states, (1,) * (hidden_states.ndim - 1) + (hc_count,))


def inject_streams(
    hyper_input: Float[Array, "batch seq hc*hidden"],
    sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
    injection_weights: Float[Array, "batch seq hc"],
) -> Float[Array, "batch seq hc*hidden"]:
    """Write ``sublayer_output`` (or pre-expanded ``w * output``) back onto ``hyper_input``."""
    if sublayer_output.ndim == hyper_input.ndim + 1:
        return hyper_input + sublayer_output.astype(hyper_input.dtype).reshape(hyper_input.shape)
    return hyper_input + (sublayer_output[..., None, :] * injection_weights[..., None]).reshape(hyper_input.shape)


class GatedResidual(spx.Module):
    """Low-rank gated read + scalar-gated write over ``hc_count`` residual streams."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        *,
        use_combine: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
    ) -> None:
        if hc_count <= 1:
            raise ValueError(f"GatedResidual requires hc_count > 1, got {hc_count}.")
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.use_combine = use_combine
        hc_hidden_size = hc_count * hidden_size
        self.hc_hidden_size = hc_hidden_size

        self.hc_norm = RMSNorm(
            hc_hidden_size,
            eps=eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=hidden_size,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        lin_kw = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(0.02),
            rngs=rngs,
        )
        self.input_mix_weight_down = RowParallelLinear(hc_hidden_size, hc_lowrank, **lin_kw)
        self.input_mix_weight_up = ColumnParallelLinear(hc_lowrank, hc_hidden_size, **lin_kw)
        self.block_inject_weight = RowParallelLinear(hc_hidden_size, hc_count, **lin_kw) if use_combine else None

    def forward(
        self, hyper_input: Float[Array, "batch seq hc*hidden"]
    ) -> (
        Float[Array, "batch seq hidden"]
        | tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq hc*hidden"], Float[Array, "batch seq hc"]]
    ):
        """Run the read (and optionally write-gate) side of the hyper-connection exchange."""
        if hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(f"Expected {self.hc_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}.")
        hc, hidden = self.hc_count, self.hidden_size
        normed = self.hc_norm(hyper_input)
        mix = jax.nn.sigmoid(self.input_mix_weight_up(jax.nn.silu(self.input_mix_weight_down(normed) / hc)))
        mixed_input = jnp.mean(
            mix.reshape(*mix.shape[:-1], hc, hidden) * normed.reshape(*normed.shape[:-1], hc, hidden), axis=-2
        )
        if self.block_inject_weight is None:
            return mixed_input
        return mixed_input, hyper_input, 2.0 * jax.nn.sigmoid(self.block_inject_weight(normed) / hc)

    def fused_post_write_gate(
        self,
        hyper_input: Float[Array, "batch seq hc*hidden"],
        injection_weights: Float[Array, "batch seq hc"],
        *,
        mesh: object | None = None,
    ) -> Float[Array, "batch seq hc"] | None:
        """Return ``injection_weights`` when a sublayer may fuse ``output * injection_weights``, else ``None``."""
        if mesh is not None:
            from easydel.infra.sharding import is_mpmd_mesh

            if is_mpmd_mesh(getattr(mesh, "mesh", mesh)):
                return None
        return injection_weights.astype(hyper_input.dtype)
