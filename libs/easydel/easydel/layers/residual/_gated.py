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

"""Qwen4-style gated hyper-connections.

The residual state is ``hc_count`` parallel streams kept flat as
``[batch, seq, hc_count * hidden]``. Each sub-layer site owns one
:class:`GatedResidual` module, which performs both sides of the exchange:

**Read.** The flattened streams are normalized (a grouped, zero-centred
RMSNorm: each ``hidden``-sized group separately, scale ``(1 + w)``), mapped
through a silu/sigmoid low-rank bottleneck (``hc_hidden -> hc_lowrank ->
hc_hidden``), and used as an *element-wise* gate on the normed streams. The
gated streams are then averaged, producing the sub-layer input
``[batch, seq, hidden]``.

**Write.** When ``use_combine=True`` the module additionally returns the raw
(normed) streams and ``hc_count`` per-branch scalar gates
(``2 * sigmoid(W inject / hc_count)``). The caller writes the sub-layer output
``y`` back with :func:`inject_streams`: ``streams + (w_i * y)`` per branch.

At the model boundary the same module with ``use_combine=False`` collapses the
streams back to a single hidden sequence -- it *is* the final norm of the
Qwen4-Exp architecture (the checkpoint carries no separate final norm).

Attribute names (``hc_norm``, ``input_mix_weight_down``,
``input_mix_weight_up``, ``block_inject_weight``) match the released
checkpoint exactly so state-dict conversion needs no renaming.
"""

from __future__ import annotations

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float

from .. import _gpu_dispatch as gd
from ..linears import (
    ColumnParallelLinear,
    RowParallelLinear,
    can_fuse_parallel_linears,
    fused_parallel_projections_and_split,
)
from ..norms import RMSNorm

__all__ = ("GatedResidual", "can_defer_gated_inject", "expand_streams", "inject_streams")

_GPU_MIN_ROWS, _GPU_MAX_HC = 256, 16


def _valid_gpu_inject(h: Array, sub: Array, w: Array) -> bool:
    if not gd.has_gpu_ffi_support() or h.ndim < 1 or sub.ndim != h.ndim or w.ndim != h.ndim or not h.size:
        return False
    hc, d = int(w.shape[-1]), int(sub.shape[-1])
    ok_s = 1 <= hc <= _GPU_MAX_HC and d > 0 and int(h.shape[-1]) == hc * d
    return ok_s and h.shape[:-1] == sub.shape[:-1] == w.shape[:-1] and gd.is_gpu_float(h, sub, w)


def can_defer_gated_inject(
    x: Array, *, hc_count=None, next_has_ple=False, output_hidden_states=False, is_stage_boundary=False
):
    if next_has_ple or output_hidden_states or is_stage_boundary or not gd.has_gpu_ffi_support():
        return False
    if x.ndim < 1 or not x.size or (hc_count is not None and not (1 <= int(hc_count) <= _GPU_MAX_HC)):
        return False
    return gd.is_gpu_float(x) and gd.resolve_gpu_row_sharding(x, min_rows=_GPU_MIN_ROWS)[0]


def expand_streams(
    hidden_states: Float[Array, "batch seq hidden"], hc_count: int
) -> Float[Array, "batch seq hc*hidden"]:
    """Widen a single hidden sequence into ``hc_count`` concatenated streams.

    Args:
        hidden_states: Hidden states ``[batch, seq, hidden]``.
        hc_count: Number of residual streams.

    Returns:
        ``hidden_states`` tiled ``hc_count`` times along the last axis (block
        order ``[x | x | ...]``, matching ``torch.Tensor.repeat(1, 1, hc)``),
        giving ``[batch, seq, hc_count * hidden]``.
    """
    reps = (1,) * (hidden_states.ndim - 1) + (hc_count,)
    return jnp.tile(hidden_states, reps)


def inject_streams(
    hyper_input: Float[Array, "batch seq hc*hidden"],
    sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
    injection_weights: Float[Array, "batch seq hc"],
) -> Float[Array, "batch seq hc*hidden"]:
    """Write a sub-layer output back onto the residual streams.

    Args:
        hyper_input: The streams as returned by :class:`GatedResidual` (the
            *unnormalized* input), ``[batch, seq, hc * hidden]``.
        sublayer_output: Sub-layer output ``[batch, seq, hidden]``, or an
            already-expanded ``sublayer_output * injection_weights`` tensor
            ``[batch, seq, hc, hidden]`` from a sublayer that fused the write
            gate into its backward pass.
        injection_weights: Per-branch scalar gates ``[batch, seq, hc]``.

    Returns:
        Updated streams: ``hyper_input + flatten(w_i * sublayer_output)``.
    """
    if sublayer_output.ndim == hyper_input.ndim + 1:
        return hyper_input + sublayer_output.astype(hyper_input.dtype).reshape(hyper_input.shape)
    if _valid_gpu_inject(hyper_input, sublayer_output, injection_weights):
        gpu_out = gd.dispatch_gpu_row_op(
            "gated_residual_inject", (hyper_input, sublayer_output, injection_weights), min_rows=_GPU_MIN_ROWS
        )
        if gpu_out is not None:
            return gpu_out
    return hyper_input + (sublayer_output[..., None, :] * injection_weights[..., None]).reshape(hyper_input.shape)


class GatedResidual(spx.Module):
    """Low-rank gated read + scalar-gated write over ``hc_count`` residual streams.

    Attributes:
        hc_norm: Grouped RMSNorm over the flattened streams (each ``hidden``
            group normalized separately, ``(1 + w)`` scale convention).
        input_mix_weight_down: Bottleneck projection ``hc*hidden -> hc_lowrank``.
        input_mix_weight_up: Bottleneck projection ``hc_lowrank -> hc*hidden``.
        block_inject_weight: Per-branch gate projection ``hc*hidden -> hc_count``,
            present only when ``use_combine=True``.
    """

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
        """Build the gated residual module.

        Args:
            hidden_size: Width of each residual stream.
            hc_count: Number of parallel residual streams.
            hc_lowrank: Bottleneck rank of the input mixer.
            eps: RMSNorm epsilon.
            use_combine: When ``False`` the module only computes the read side
                (no ``block_inject_weight``); this is the model-entry/exit
                mixer form.
            dtype: Activation dtype.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision.
            rngs: Random number generators.
        """
        if hc_count <= 1:
            raise ValueError(f"GatedResidual requires hc_count > 1, got {hc_count}.")
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.use_combine = use_combine
        hc_hidden_size = hc_count * hidden_size
        self.hc_hidden_size = hc_hidden_size

        # The reference computes the norm in float32 and casts back; passing
        # dtype=float32 reproduces that exactly while keeping storage at
        # ``param_dtype``.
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
        kernel_init = jax.nn.initializers.normal(0.02)
        self.input_mix_weight_down = RowParallelLinear(
            hc_hidden_size,
            hc_lowrank,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.input_mix_weight_up = ColumnParallelLinear(
            hc_lowrank,
            hc_hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.block_inject_weight = (
            RowParallelLinear(
                hc_hidden_size,
                hc_count,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=kernel_init,
                rngs=rngs,
            )
            if use_combine
            else None
        )

    def _forward_from_normed(self, hyper_input: Array, normed: Array):
        hc, hidden, inject_logits = self.hc_count, self.hidden_size, None
        projs = (self.input_mix_weight_down, self.block_inject_weight)
        if self.block_inject_weight is not None and can_fuse_parallel_linears(projs, normed):
            mix_down_out, inject_logits = fused_parallel_projections_and_split(
                projs, normed, checkpoint_tag="gated_residual_down"
            )
        else:
            mix_down_out = checkpoint_name(self.input_mix_weight_down(normed), "gated_residual_down")
        up_logits = self.input_mix_weight_up(jax.nn.silu(mix_down_out / hc))
        mix_ok = (
            gd.has_gpu_ffi_support() and 1 <= hc <= _GPU_MAX_HC and up_logits.shape == normed.shape and up_logits.size
        )
        mixed_input = (
            gd.dispatch_gpu_row_op("gated_residual_mix_mean", (up_logits, normed), min_rows=_GPU_MIN_ROWS, hc_count=hc)
            if (mix_ok and gd.is_gpu_float(up_logits, normed))
            else None
        )
        if mixed_input is None:
            s_g = jax.nn.sigmoid(up_logits).reshape(*up_logits.shape[:-1], hc, hidden)
            mixed_input = jnp.mean(s_g * normed.reshape(*normed.shape[:-1], hc, hidden), axis=-2)
        if self.block_inject_weight is None:
            return mixed_input
        if inject_logits is None:
            inject_logits = checkpoint_name(self.block_inject_weight(normed), "gated_residual_down")
        return mixed_input, hyper_input, 2.0 * jax.nn.sigmoid(inject_logits / hc)

    def forward(self, hyper_input: Float[Array, "batch seq hc*hidden"]):
        if hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(f"Expected {self.hc_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}.")
        return self._forward_from_normed(hyper_input, self.hc_norm(hyper_input))

    def inject_and_forward(self, prev_h, prev_sub, prev_w, *, return_updated: bool = False):
        if prev_h.shape[-1] != self.hc_hidden_size:
            raise ValueError(f"Expected {self.hc_hidden_size} hyper-connection features, got {prev_h.shape[-1]}.")
        n = self.hc_norm
        ok_n = (
            isinstance(n, RMSNorm) and n.group_size == self.hidden_size and not n.fp32_scale and n.output_dtype is None
        )
        if prev_sub.ndim == prev_h.ndim and ok_n and _valid_gpu_inject(prev_h, prev_sub, prev_w):
            cdt, odt = jnp.dtype(n.dtype), jnp.dtype(jnp.result_type(prev_h.dtype, prev_sub.dtype, prev_w.dtype))
            w_arr = n.weight.value if (n.with_scale and n.weight is not None) else None
            if gd.is_gpu_float(cdt, odt):
                kw = dict(weight=w_arr, min_rows=_GPU_MIN_ROWS, out_count=2, pass_none_weight=True, eps=float(n.eps))
                kw.update(scale_offset=float(n.scale_offset), fp32_scale=False, compute_dtype=cdt, output_dtype=odt)
                pair = gd.dispatch_gpu_row_op("gated_residual_inject_rms_norm", (prev_h, prev_sub, prev_w), **kw)
                if pair is not None:
                    out = self._forward_from_normed(pair[0], pair[1])
                    return (out, pair[0]) if (return_updated and not self.use_combine) else out
        hidden_states = inject_streams(prev_h, prev_sub, prev_w)
        out = self(hidden_states)
        return (out, hidden_states) if (return_updated and not self.use_combine) else out

    def fused_post_write_gate(
        self,
        hyper_input: Float[Array, "batch seq hc*hidden"],
        injection_weights: Float[Array, "batch seq hc"],
        *,
        mesh: object | None = None,
    ) -> Float[Array, "batch seq hc"] | None:
        """Return ``injection_weights`` when a sublayer may fuse ``output * injection_weights``, else ``None``.

        Sublayers such as :meth:`~easydel.layers.BaseMoeModule.moe_call` can fold the scalar-gated stream
        expansion into their chunked custom-VJP backward so outer layer remat does not replay the sublayer
        forward solely for ``d_injection``. Returns ``None`` on an MPMD pipeline mesh (``pp > 1``).
        """
        if mesh is not None:
            from easydel.infra.sharding import is_mpmd_mesh

            raw_mesh = getattr(mesh, "mesh", mesh)
            if is_mpmd_mesh(raw_mesh):
                return None
        return injection_weights.astype(hyper_input.dtype)
