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

"""Attention-based residual connections (Block Attention Residuals & Looped Message Gates)."""

from __future__ import annotations

import typing as tp

import jax
import spectrax as spx
from eformer.pytree import auto_pytree
from jax import numpy as jnp
from jaxtyping import Array, Float
from spectrax.common_types import EMPTY, Replicated

from easydel.infra.sharding import TensorLayout, sharding_for_layout

from ..linears import ColumnParallelLinear, ParallelLinear
from ..norms import RMSNorm

__all__ = (
    "BlockAttentionResidual",
    "LoopMessageAttentionResidual",
    "LoopMessageGate",
    "PreNormalizedResidualBlock",
    "pre_normalize_residual_block",
)


@auto_pytree
class PreNormalizedResidualBlock:
    """Completed residual block pre-normalized once in float32 by unweighted RMSNorm."""

    normed: Float[Array, "... hidden_dim"]


def pre_normalize_residual_block(
    block: Array | PreNormalizedResidualBlock, *, eps: float = 1e-6
) -> PreNormalizedResidualBlock:
    """Pre-normalize a completed residual block once in float32 using unweighted RMSNorm."""
    if isinstance(block, PreNormalizedResidualBlock):
        return block
    block_f32 = block.astype(jnp.float32)
    return PreNormalizedResidualBlock(
        normed=block_f32 * jax.lax.rsqrt(jnp.square(block_f32).mean(-1, keepdims=True) + eps)
    )


def _unweighted_fp32_rmsnorm(eps: float = 1e-6) -> RMSNorm:
    return RMSNorm(
        dim=1,
        eps=eps,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        with_scale=False,
        fp32_scale=True,
        output_dtype=None,
        rngs=spx.Rngs(0),
    )


def _iter_residual_blocks(block_states: Array | tp.Sequence[Array], partial_block_states: Array) -> tuple[Array, ...]:
    """Collect completed residual blocks (sequence or stacked array) plus ``partial_block_states``."""
    if isinstance(block_states, (tuple, list)):
        return (*block_states, partial_block_states)
    if block_states.ndim != partial_block_states.ndim + 1:
        raise ValueError(
            "Stacked block_states must have rank partial_block_states.ndim + 1 "
            f"([..., num_blocks, hidden_size]), got {block_states.shape} vs {partial_block_states.shape}."
        )
    return (*(block_states[..., i, :] for i in range(int(block_states.shape[-2]))), partial_block_states)


def _iter_candidate_blocks(
    block_states: Array | tp.Sequence[Array], partial_block_states: Array | None, *, candidates_axis: int = -2
) -> tuple[Array, ...]:
    if partial_block_states is not None:
        return _iter_residual_blocks(block_states, partial_block_states)
    if isinstance(block_states, (tuple, list)):
        blocks = tuple(block_states)
    else:
        axis = candidates_axis % block_states.ndim
        blocks = tuple(jnp.take(block_states, i, axis=axis) for i in range(int(block_states.shape[axis])))
    if not blocks:
        raise ValueError("BlockAttentionResidual requires at least one candidate tensor.")
    return blocks


def _score_block(query: Array, vec: Array, *, use_vpu: bool) -> Array:
    if use_vpu:
        return jnp.stack([jnp.sum(vec * query[qi], axis=-1) for qi in range(int(query.shape[0]))], axis=-1)
    return jnp.einsum("qh,...h->...q", query, vec, precision=jax.lax.Precision.HIGHEST)


def _block_attention_residual_forward(
    norm: RMSNorm,
    query: Array,
    block_states: Array | tp.Sequence[Array | PreNormalizedResidualBlock],
    partial_block_states: Array | PreNormalizedResidualBlock | None,
    hidden_size: int,
    *,
    score_scale: float | None = None,
    normalize_values: bool = True,
    preserve_input_dtype: bool = False,
    candidates_axis: int = -2,
    quant_owner: spx.Module | None = None,
) -> tuple[Array, ...]:
    """Attend over residual blocks without materializing an ``[..., N, H]`` float32 buffer."""
    blocks = _iter_candidate_blocks(block_states, partial_block_states, candidates_axis=candidates_axis)
    num_queries = int(query.shape[0])
    first_block = blocks[0]
    first_arr = first_block.normed if isinstance(first_block, PreNormalizedResidualBlock) else first_block
    out_dtype = first_arr.dtype if preserve_input_dtype else None
    if len(blocks) == 1:
        if isinstance(first_block, PreNormalizedResidualBlock) and normalize_values and not norm.with_scale:
            single = first_block.normed
        else:
            single = norm(first_arr.astype(jnp.float32)) if normalize_values else first_arr
        if out_dtype is not None:
            single = single.astype(out_dtype)
        elif not normalize_values:
            single = single.astype(jnp.float32)
        return (single,) * num_queries

    scale_val = float(hidden_size**-0.5) if score_scale is None else float(score_scale)
    scale = jnp.asarray(scale_val, dtype=jnp.float32) if scale_val != 1.0 else None
    quant_rule = spx.quantization.rule_for(quant_owner, "dot_general") if quant_owner is not None else None
    if quant_rule is not None:
        query = spx.quantization.fake_quant(query, rule=quant_rule, contracting_axes=(query.ndim - 1,), is_weight=True)

    use_factored_rms = (
        normalize_values
        and quant_rule is None
        and isinstance(norm, RMSNorm)
        and not norm.with_scale
        and norm.group_size is None
        and norm.output_dtype in (None, jnp.float32)
    )
    if use_factored_rms:
        pass2_entries: list[tuple[Array, Array | None]] = []
        score_list: list[Array] = []
        use_vpu = num_queries > 1
        for block in blocks:
            if isinstance(block, PreNormalizedResidualBlock):
                vec, inv_rms = block.normed, None
            else:
                vec = block.astype(jnp.float32)
                inv_rms = jax.lax.rsqrt(jnp.square(vec).mean(-1, keepdims=True) + norm.eps)
            score = _score_block(query, vec, use_vpu=use_vpu)
            if inv_rms is not None:
                score = score * inv_rms
            score_list.append(score * scale if scale is not None else score)
            pass2_entries.append((vec, inv_rms))

        weights = jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)
        outs: list[Array] | None = None
        for bi, (val_i, inv_i) in enumerate(pass2_entries):
            wi = weights[..., bi] if inv_i is None else weights[..., bi] * inv_i
            terms = [wi[..., qi : qi + 1] * val_i for qi in range(num_queries)]
            outs = terms if outs is None else [o + t for o, t in zip(outs, terms, strict=True)]
        assert outs is not None
        return tuple(o.astype(out_dtype) for o in outs) if out_dtype is not None else tuple(outs)

    score_list = []
    raw_blocks = tuple(b.normed if isinstance(b, PreNormalizedResidualBlock) else b for b in blocks)
    for block in raw_blocks:
        key = norm(block.astype(jnp.float32)) if not norm.with_scale else norm(block).astype(jnp.float32)
        if quant_rule is not None:
            key = spx.quantization.fake_quant(key, rule=quant_rule, contracting_axes=(key.ndim - 1,), is_weight=False)
        score = jnp.einsum("qh,...h->...q", query, key, precision=jax.lax.Precision.HIGHEST)
        score_list.append(score * scale if scale is not None else score)
    weights = jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)

    outs = None
    for bi, block in enumerate(raw_blocks):
        vi = norm(block.astype(jnp.float32)) if normalize_values else block.astype(jnp.float32)
        terms = [weights[..., qi, bi : bi + 1] * vi for qi in range(num_queries)]
        outs = terms if outs is None else [o + t for o, t in zip(outs, terms, strict=True)]
    assert outs is not None
    return tuple(o.astype(out_dtype) for o in outs) if out_dtype is not None else tuple(outs)


class BlockAttentionResidual(spx.Module):
    """Attention-weighted aggregation over completed residual blocks and the current partial block."""

    def __init__(
        self,
        hidden_size: int,
        num_queries: int = 1,
        *,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        with_norm_scale: bool = False,
        score_scale: float | None = None,
        normalize_values: bool = True,
        query_param_name: tp.Literal["query", "weight"] = "query",
        preserve_input_dtype: bool = False,
        apply_quant_rule: bool = False,
        squeeze_single_query: bool = False,
        candidates_axis: int = -2,
        rngs: spx.Rngs,
    ) -> None:
        from easydel.infra.utils import ArrayParam

        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {num_queries}.")
        if query_param_name not in ("query", "weight"):
            raise ValueError(f"query_param_name must be 'query' or 'weight', got {query_param_name!r}.")
        self.num_queries = int(num_queries)
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.score_scale = score_scale
        self.normalize_values = bool(normalize_values)
        self.query_param_name = query_param_name
        self.preserve_input_dtype = bool(preserve_input_dtype)
        self.apply_quant_rule = bool(apply_quant_rule)
        self.squeeze_single_query = bool(squeeze_single_query)
        self.candidates_axis = int(candidates_axis)

        shape = (self.hidden_size,) if self.num_queries == 1 else (self.num_queries, self.hidden_size)
        setattr(
            self,
            query_param_name,
            ArrayParam.bound(
                shape=shape,
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.param,
                sharding=sharding_for_layout(Replicated),
            ),
        )
        self.norm = (
            RMSNorm(self.hidden_size, eps=eps, dtype=dtype, param_dtype=param_dtype, fp32_scale=True, rngs=rngs)
            if with_norm_scale
            else _unweighted_fp32_rmsnorm(eps=eps)
        )

    def forward(
        self,
        block_states: (
            Float[Array, "batch seq_len num_blocks hidden_dim"] | tp.Sequence[Float[Array, "batch seq_len hidden_dim"]]
        ),
        partial_block_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
    ) -> tuple[Array, ...] | Array:
        """Aggregate ``block_states`` (and optional ``partial_block_states``) for each query."""
        q = getattr(self, self.query_param_name).value.astype(jnp.float32).reshape(self.num_queries, self.hidden_size)
        outs = _block_attention_residual_forward(
            self.norm,
            q,
            block_states,
            partial_block_states,
            self.hidden_size,
            score_scale=self.score_scale,
            normalize_values=self.normalize_values,
            preserve_input_dtype=self.preserve_input_dtype,
            candidates_axis=self.candidates_axis,
            quant_owner=self if self.apply_quant_rule else None,
        )
        return outs[0] if (self.squeeze_single_query and self.num_queries == 1) else outs


class LoopMessageAttentionResidual(spx.Module):
    """Cross-pass block attention residual producing per-site messages for each looped layer."""

    def __init__(
        self,
        hidden_size: int,
        num_loop_layers: int,
        num_messages: int = 4,
        *,
        eps: float = 1e-6,
        rngs: spx.Rngs,
    ) -> None:
        from easydel.infra.utils import ArrayParam

        if hidden_size <= 0 or num_loop_layers <= 0 or num_messages <= 0:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_loop_layers ({num_loop_layers}), "
                f"and num_messages ({num_messages}) must all be positive."
            )
        self.hidden_size = int(hidden_size)
        self.num_loop_layers = int(num_loop_layers)
        self.num_messages = int(num_messages)
        self.query = ArrayParam.bound(
            shape=(self.num_loop_layers, self.num_messages, self.hidden_size),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.param,
            sharding=sharding_for_layout(Replicated),
        )
        self.norm = _unweighted_fp32_rmsnorm(eps=eps)

    def prepare_pass_weights(
        self,
        block_states: (
            Float[Array, "batch seq_len num_blocks hidden_dim"]
            | tp.Sequence[Float[Array, "batch seq_len hidden_dim"] | PreNormalizedResidualBlock]
        ),
        partial_block_states: Float[Array, "batch seq_len hidden_dim"] | PreNormalizedResidualBlock,
    ) -> tuple[tuple[Array, ...], Array]:
        """Pre-normalize pass candidates once and score all loop layers in one batched matmul."""
        normed_blocks = tuple(
            pre_normalize_residual_block(b, eps=self.norm.eps).normed
            for b in _iter_residual_blocks(block_states, partial_block_states)
        )
        lead_shape = normed_blocks[0].shape[:-1]
        if len(normed_blocks) == 1:
            return normed_blocks, jnp.ones((*lead_shape, self.num_loop_layers, self.num_messages, 1), dtype=jnp.float32)

        q_all = self.query.value.astype(jnp.float32).reshape(self.num_loop_layers * self.num_messages, self.hidden_size)
        scale = jnp.asarray(float(self.hidden_size**-0.5), dtype=jnp.float32)
        score_list = [
            (jnp.einsum("qh,...h->...q", q_all, nb, precision=jax.lax.Precision.HIGHEST) * scale).reshape(
                *lead_shape, self.num_loop_layers, self.num_messages
            )
            for nb in normed_blocks
        ]
        return normed_blocks, jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)

    @staticmethod
    def mix_layer_messages(
        normed_blocks: tuple[Array, ...], all_weights: Array, loop_layer_idx: int | Array
    ) -> Float[Array, "batch seq_len num_messages hidden_dim"]:
        """Mix pre-normalized pass candidates for one looped layer using precomputed softmax weights."""
        if len(normed_blocks) == 1:
            nb0 = normed_blocks[0]
            return jnp.broadcast_to(nb0[..., None, :], (*nb0.shape[:-1], int(all_weights.shape[-2]), nb0.shape[-1]))
        w = all_weights[..., loop_layer_idx, :, :]
        acc = w[..., :, 0:1] * normed_blocks[0][..., None, :]
        for bi in range(1, len(normed_blocks)):
            acc = acc + w[..., :, bi : bi + 1] * normed_blocks[bi][..., None, :]
        return acc

    def forward(
        self,
        block_states: (
            Float[Array, "batch seq_len num_blocks hidden_dim"] | tp.Sequence[Float[Array, "batch seq_len hidden_dim"]]
        ),
        partial_block_states: Float[Array, "batch seq_len hidden_dim"],
        loop_layer_idx: int,
    ) -> Float[Array, "batch seq_len num_messages hidden_dim"]:
        """Retrieve cross-pass messages for looped layer ``loop_layer_idx``."""
        outs = _block_attention_residual_forward(
            self.norm,
            self.query.value[loop_layer_idx].astype(jnp.float32),
            block_states,
            partial_block_states,
            self.hidden_size,
        )
        return jnp.stack(outs, axis=-2)


def _is_plain_parallel_linear(proj: tp.Any) -> bool:
    return (
        isinstance(proj, ParallelLinear)
        and getattr(proj, "weight", None) is not None
        and proj.bias is None
        and proj.distributed_matmul is None
        and getattr(proj, "output_scale", 1.0) == 1.0
        and spx.quantization.rule_for(proj, "dot_general") is None
    )


class LoopMessageGate(spx.Module):
    """Low-rank gated mixer ``(1 - tanh(forget)) * hidden_states + tanh(message_gate) * message``."""

    def __init__(
        self,
        hidden_size: int,
        gate_rank: int,
        *,
        eps: float = 1e-6,
        initializer_range: float = 0.02,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
    ) -> None:
        kernel_init = jax.nn.initializers.normal(initializer_range)
        replicated_2d = TensorLayout((EMPTY, EMPTY))
        self.norm = _unweighted_fp32_rmsnorm(eps=eps)
        self.down_proj = ColumnParallelLinear(
            2 * hidden_size,
            gate_rank,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            precision=precision,
            sharding_layout=replicated_2d,
            rngs=rngs,
        )
        up_kw = dict(
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=kernel_init,
            precision=precision,
            sharding_layout=replicated_2d,
            rngs=rngs,
        )
        self.forget_gate_proj = ColumnParallelLinear(gate_rank, hidden_size, **up_kw)
        self.message_gate_proj = ColumnParallelLinear(gate_rank, hidden_size, **up_kw)

    def forward(self, hidden_states: Array, message: Array, *, normed_hidden_states: Array | None = None) -> Array:
        """Blend ``hidden_states`` and ``message`` in float32 via learned forget/gain gates."""
        h, m = hidden_states.astype(jnp.float32), message.astype(jnp.float32)
        norm_h = self.norm(h) if normed_hidden_states is None else normed_hidden_states
        norm_m = self.norm(m)
        down_proj = self.down_proj
        down_weight = getattr(down_proj, "weight", None)
        down_dtype = down_weight.value.dtype if down_weight is not None else down_proj.dtype
        if (
            _is_plain_parallel_linear(down_proj)
            and down_weight.value.ndim == 2
            and int(down_weight.value.shape[0]) == 2 * int(norm_h.shape[-1])
        ):
            w_down, half = down_weight.value, int(norm_h.shape[-1])
            gate_hidden = (
                jnp.einsum("...i,io->...o", norm_h.astype(down_dtype), w_down[:half], precision=down_proj.precision)
                + jnp.einsum("...i,io->...o", norm_m.astype(down_dtype), w_down[half:], precision=down_proj.precision)
            ).astype(jnp.float32)
        else:
            gate_hidden = down_proj(jnp.concatenate([norm_h, norm_m], axis=-1).astype(down_dtype)).astype(jnp.float32)

        fg_proj, mg_proj = self.forget_gate_proj, self.message_gate_proj
        if (
            _is_plain_parallel_linear(fg_proj)
            and _is_plain_parallel_linear(mg_proj)
            and fg_proj.precision == mg_proj.precision
        ):
            fused_w = jnp.concatenate(
                [fg_proj.weight.value.astype(jnp.float32), mg_proj.weight.value.astype(jnp.float32)], axis=-1
            )
            forget_gate, message_gate = jnp.split(
                jnp.tanh(jnp.einsum("...i,io->...o", gate_hidden, fused_w, precision=fg_proj.precision)), 2, axis=-1
            )
        else:
            forget_gate, message_gate = jnp.tanh(fg_proj(gate_hidden)), jnp.tanh(mg_proj(gate_hidden))
        return (1.0 - forget_gate) * h + message_gate * m
