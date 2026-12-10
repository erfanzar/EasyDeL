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

"""Attention-based residual connections (Block Attention Residuals & Looped Message Gates).

Rather than summing every layer output uniformly into a single residual stream,
attention-residual architectures partition depth into residual blocks and attend
over completed block summaries plus the current partial block in float32 using
learned query vectors:

- :class:`BlockAttentionResidual`: attends over ``[block_states, partial_block]``
  with ``num_queries`` learned float32 queries (e.g. 1 query for sliding
  attention / MLP / final output, 3 queries for separate Q/K/V streams on full
  attention).
- :class:`LoopMessageAttentionResidual`: attends over the previous loop pass's
  completed block states + final state for each physical layer inside a looped
  core, producing per-site cross-pass messages (e.g. ``[q, k, v, mlp]``).
- :class:`LoopMessageGate`: low-rank forget/message gate blending a residual
  stream with an incoming cross-pass message:
  ``(1 - tanh(forget)) * hidden_states + tanh(message_gate) * message``.

Parameter attribute names (``query``, ``norm``, ``down_proj``,
``forget_gate_proj``, ``message_gate_proj``) match canonical Hugging Face
checkpoints directly so conversion requires no extra renaming.
"""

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
    """Completed residual block pre-normalized once in float32 by unweighted RMSNorm.

    Carrying one pre-normalized float32 tensor per completed block lets
    :class:`BlockAttentionResidual` and :class:`LoopMessageAttentionResidual`
    skip repeated bf16-to-fp32 casts and ``inv_rms`` reductions on immutable
    completed blocks across downstream layers without changing public
    ``forward`` signatures or stacking a ``[..., N, H]`` buffer.
    """

    normed: Float[Array, "... hidden_dim"]


def pre_normalize_residual_block(
    block: Array | PreNormalizedResidualBlock,
    *,
    eps: float = 1e-6,
) -> PreNormalizedResidualBlock:
    """Pre-normalize a completed residual block once in float32 using unweighted RMSNorm."""
    if isinstance(block, PreNormalizedResidualBlock):
        return block
    block_f32 = block.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.square(block_f32).mean(-1, keepdims=True) + eps)
    return PreNormalizedResidualBlock(normed=block_f32 * inv_rms)


def _unweighted_fp32_rmsnorm(eps: float = 1e-6) -> RMSNorm:
    """Build a parameter-free float32 RMSNorm for residual key/value normalization."""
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


def _iter_residual_blocks(
    block_states: Array | tp.Sequence[Array],
    partial_block_states: Array,
) -> tuple[Array, ...]:
    """Collect completed residual blocks (sequence or stacked array) plus ``partial_block_states``.

    Accepts either a sequence (``tuple`` / ``list``) of ``[..., hidden_size]`` block
    tensors or a legacy stacked ``[..., num_blocks, hidden_size]`` array (including
    ``num_blocks == 0``), without concatenating or upcasting the blocks.
    """
    if isinstance(block_states, (tuple, list)):
        return (*block_states, partial_block_states)
    if block_states.ndim != partial_block_states.ndim + 1:
        raise ValueError(
            "Stacked block_states must have rank partial_block_states.ndim + 1 "
            f"([..., num_blocks, hidden_size]), got {block_states.shape} vs {partial_block_states.shape}."
        )
    num_blocks = int(block_states.shape[-2])
    return (*(block_states[..., i, :] for i in range(num_blocks)), partial_block_states)


def _iter_candidate_blocks(
    block_states: Array | tp.Sequence[Array],
    partial_block_states: Array | None,
    *,
    candidates_axis: int = -2,
) -> tuple[Array, ...]:
    """Collect candidate blocks from ``(block_states, partial_block_states)`` or a single candidate collection."""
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
    """Attend over residual blocks without materializing an ``[..., N, H]`` float32 tensor.

    For unweighted float32 :class:`RMSNorm` with ``normalize_values=True``, factors out each
    raw block's scalar reciprocal RMS ``inv_rms`` (``[..., 1]``) while reusing already
    pre-normalized :class:`PreNormalizedResidualBlock` entries directly so Pass 1 and Pass 2
    avoid redundant casts, repeated ``inv_rms`` reductions on immutable completed blocks, and
    stacked ``[..., N, H]`` float32 buffers.
    """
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
        query = spx.quantization.fake_quant(
            query,
            rule=quant_rule,
            contracting_axes=(query.ndim - 1,),
            is_weight=True,
        )

    use_factored_rms = (
        normalize_values
        and quant_rule is None
        and isinstance(norm, RMSNorm)
        and not norm.with_scale
        and norm.group_size is None
        and norm.output_dtype in (None, jnp.float32)
    )
    if use_factored_rms:
        eps = norm.eps
        pass2_entries: list[tuple[Array, Array | None]] = []
        score_list: list[Array] = []
        # For narrow multi-query scoring (e.g. q=3 on full-attention layers), exact fp32 VPU
        # reductions avoid under-utilized Precision.HIGHEST MXU tiles on TPU.
        use_vpu_score = num_queries > 1
        for block in blocks:
            if isinstance(block, PreNormalizedResidualBlock):
                normed = block.normed
                if use_vpu_score:
                    score = jnp.stack([jnp.sum(normed * query[qi], axis=-1) for qi in range(num_queries)], axis=-1)
                else:
                    score = jnp.einsum("qh,...h->...q", query, normed, precision=jax.lax.Precision.HIGHEST)
                if scale is not None:
                    score = score * scale
                score_list.append(score)
                pass2_entries.append((normed, None))
            else:
                block_f32 = block.astype(jnp.float32)
                inv_rms = jax.lax.rsqrt(jnp.square(block_f32).mean(-1, keepdims=True) + eps)
                if use_vpu_score:
                    dot = jnp.stack([jnp.sum(block_f32 * query[qi], axis=-1) for qi in range(num_queries)], axis=-1)
                else:
                    dot = jnp.einsum("qh,...h->...q", query, block_f32, precision=jax.lax.Precision.HIGHEST)
                score = dot * inv_rms
                if scale is not None:
                    score = score * scale
                score_list.append(score)
                pass2_entries.append((block_f32, inv_rms))

        weights = jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)  # [..., Q, N]

        val0, inv0 = pass2_entries[0]
        w0 = weights[..., 0] if inv0 is None else weights[..., 0] * inv0
        outs = [w0[..., qi : qi + 1] * val0 for qi in range(num_queries)]
        for bi in range(1, len(blocks)):
            val_i, inv_i = pass2_entries[bi]
            wi = weights[..., bi] if inv_i is None else weights[..., bi] * inv_i
            for qi in range(num_queries):
                outs[qi] = outs[qi] + wi[..., qi : qi + 1] * val_i
        if out_dtype is not None:
            return tuple(o.astype(out_dtype) for o in outs)
        return tuple(outs)

    score_list = []
    raw_blocks = tuple(b.normed if isinstance(b, PreNormalizedResidualBlock) else b for b in blocks)
    for block in raw_blocks:
        key = norm(block.astype(jnp.float32)) if not norm.with_scale else norm(block).astype(jnp.float32)
        if quant_rule is not None:
            key = spx.quantization.fake_quant(
                key,
                rule=quant_rule,
                contracting_axes=(key.ndim - 1,),
                is_weight=False,
            )
        score = jnp.einsum("qh,...h->...q", query, key, precision=jax.lax.Precision.HIGHEST)
        if scale is not None:
            score = score * scale
        score_list.append(score)
    weights = jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)  # [..., Q, N]

    v0 = norm(raw_blocks[0].astype(jnp.float32)) if normalize_values else raw_blocks[0].astype(jnp.float32)
    outs = [weights[..., qi, 0:1] * v0 for qi in range(num_queries)]
    for bi in range(1, len(raw_blocks)):
        vi = norm(raw_blocks[bi].astype(jnp.float32)) if normalize_values else raw_blocks[bi].astype(jnp.float32)
        for qi in range(num_queries):
            outs[qi] = outs[qi] + weights[..., qi, bi : bi + 1] * vi
    if out_dtype is not None:
        return tuple(o.astype(out_dtype) for o in outs)
    return tuple(outs)


class BlockAttentionResidual(spx.Module):
    """Attention-weighted aggregation over completed residual blocks and the current partial block.

    By default computes float32 unweighted RMSNorm over the completed block summaries and
    current partial residual, scores them with ``num_queries`` learned float32
    query vectors scaled by ``1 / sqrt(hidden_size)``, applies float32 softmax,
    and returns one aggregated ``[..., hidden_size]`` tensor per query without
    materializing a stacked ``[..., num_blocks + 1, hidden_size]`` float32 buffer.

    Optional knobs also support Kimi-style depth-wise attention residuals
    (weighted ``RMSNorm`` on keys only, ``score_scale=1.0``, raw value mixing,
    ``weight`` query parameter name, quantization fake-quant hook, and input-dtype
    preservation).
    """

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
        """Initialize the block attention residual module.

        Args:
            hidden_size: Width of each residual stream.
            num_queries: Number of independent attention queries (1 produces a
                1-D ``[hidden_size]`` query parameter; ``> 1`` produces
                ``[num_queries, hidden_size]``).
            eps: Epsilon for the internal RMSNorm.
            dtype: Activation compute dtype for weighted ``RMSNorm`` when
                ``with_norm_scale=True``. Defaults to ``jnp.float32``.
            param_dtype: Storage dtype for the learned query parameter (and
                weighted ``RMSNorm`` scale when ``with_norm_scale=True``).
                Defaults to ``jnp.float32``.
            with_norm_scale: When ``False`` (default), uses parameter-free float32
                RMSNorm. When ``True``, uses a learnable ``RMSNorm(..., fp32_scale=True)``
                matching Kimi Attention-Residuals.
            score_scale: Optional explicit logit scale; ``None`` (default) uses
                ``hidden_size ** -0.5``. Pass ``1.0`` for unscaled scoring.
            normalize_values: When ``True`` (default), weights the normalized
                candidates; when ``False``, weights the raw unnormalized candidates
                while still scoring normalized keys.
            query_param_name: Attribute name for the learned query parameter:
                ``"query"`` (default) or ``"weight"`` (Kimi HF checkpoint layout).
            preserve_input_dtype: When ``True``, cast output(s) back to the first
                candidate's dtype instead of returning float32.
            apply_quant_rule: When ``True``, apply any attached ``dot_general``
                SpectraX quantization rule to the query and key during scoring.
            squeeze_single_query: When ``True`` and ``num_queries == 1``, return
                the single aggregated ``Array`` directly instead of a 1-tuple.
            candidates_axis: Axis indexing candidates when a single stacked array
                is passed with ``partial_block_states=None`` (``-2`` by default,
                ``0`` for Kimi's ``[num, batch, seq, dim]`` stack).
            rngs: Random number generator container.
        """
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
        query_param = ArrayParam.bound(
            shape=shape,
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.param,
            sharding=sharding_for_layout(Replicated),
        )
        setattr(self, query_param_name, query_param)
        if with_norm_scale:
            self.norm = RMSNorm(
                self.hidden_size,
                eps=eps,
                dtype=dtype,
                param_dtype=param_dtype,
                fp32_scale=True,
                rngs=rngs,
            )
        else:
            self.norm = _unweighted_fp32_rmsnorm(eps=eps)

    def forward(
        self,
        block_states: (
            Float[Array, "batch seq_len num_blocks hidden_dim"] | tp.Sequence[Float[Array, "batch seq_len hidden_dim"]]
        ),
        partial_block_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
    ) -> tuple[Array, ...] | Array:
        """Aggregate ``block_states`` (and optional ``partial_block_states``) for each query.

        Args:
            block_states: Completed residual block summaries, either as a
                sequence (``tuple`` / ``list``) of ``[batch, seq_len, hidden_size]``
                tensors or a stacked array (or all candidates when
                ``partial_block_states is None``).
            partial_block_states: Optional current partial block residual
                ``[batch, seq_len, hidden_size]``. When ``None``, ``block_states``
                is treated as the complete candidate sequence/stack.

        Returns:
            Tuple of length ``num_queries`` containing aggregated tensors of shape
            ``[batch, seq_len, hidden_size]`` (or a single ``Array`` when
            ``squeeze_single_query=True`` and ``num_queries == 1``).
        """
        q_param = getattr(self, self.query_param_name)
        q = q_param.value.astype(jnp.float32).reshape(self.num_queries, self.hidden_size)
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
        if self.squeeze_single_query and self.num_queries == 1:
            return outs[0]
        return outs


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
        """Initialize the cross-pass message attention residual.

        Args:
            hidden_size: Width of each residual stream.
            num_loop_layers: Number of physical layers inside the looped core.
            num_messages: Number of message streams produced per looped layer
                (defaults to 4 for ``[q, k, v, mlp]``).
            eps: Epsilon for the internal parameter-free float32 RMSNorm.
            rngs: Random number generator container.
        """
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
        """Pre-normalize pass candidates once and score all loop layers in one batched matmul.

        During a looped core pass, ``block_states`` and ``partial_block_states`` from the
        previous pass stay constant across all ``num_loop_layers`` layers. Pre-normalizing
        them once and scoring all ``num_loop_layers * num_messages`` queries in a single
        GEMM per candidate eliminates ``num_loop_layers`` repeated RMSNorm passes and
        replaces ``num_loop_layers`` narrow GEMMs with one wide GEMM without materializing
        a ``[..., num_loop_layers, num_messages, hidden_dim]`` activation buffer.

        Returns:
            Tuple ``(normed_blocks, all_weights)`` where ``normed_blocks`` holds the
            pre-normalized float32 candidate tensors and ``all_weights`` has shape
            ``[..., num_loop_layers, num_messages, num_candidates]``.
        """
        blocks = _iter_residual_blocks(block_states, partial_block_states)
        eps = self.norm.eps
        normed_blocks = tuple(pre_normalize_residual_block(b, eps=eps).normed for b in blocks)
        lead_shape = normed_blocks[0].shape[:-1]
        if len(normed_blocks) == 1:
            all_weights = jnp.ones((*lead_shape, self.num_loop_layers, self.num_messages, 1), dtype=jnp.float32)
            return normed_blocks, all_weights

        q_all = self.query.value.astype(jnp.float32).reshape(self.num_loop_layers * self.num_messages, self.hidden_size)
        scale = jnp.asarray(float(self.hidden_size**-0.5), dtype=jnp.float32)
        score_list: list[Array] = []
        for nb in normed_blocks:
            score = jnp.einsum("qh,...h->...q", q_all, nb, precision=jax.lax.Precision.HIGHEST) * scale
            score_list.append(score.reshape(*lead_shape, self.num_loop_layers, self.num_messages))
        all_weights = jax.nn.softmax(jnp.stack(score_list, axis=-1), axis=-1)
        return normed_blocks, all_weights

    @staticmethod
    def mix_layer_messages(
        normed_blocks: tuple[Array, ...],
        all_weights: Array,
        loop_layer_idx: int | Array,
    ) -> Float[Array, "batch seq_len num_messages hidden_dim"]:
        """Mix pre-normalized pass candidates for one looped layer using precomputed softmax weights."""
        if len(normed_blocks) == 1:
            nb0 = normed_blocks[0]
            num_messages = int(all_weights.shape[-2])
            return jnp.broadcast_to(nb0[..., None, :], (*nb0.shape[:-1], num_messages, nb0.shape[-1]))
        w = all_weights[..., loop_layer_idx, :, :]  # [..., M, N]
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
        """Retrieve cross-pass messages for looped layer ``loop_layer_idx``.

        Args:
            block_states: Previous pass's completed block states, either as a
                sequence of ``[batch, seq_len, hidden_size]`` tensors or a
                stacked ``[batch, seq_len, num_blocks, hidden_size]`` array.
            partial_block_states: Previous pass's terminal residual state
                ``[batch, seq_len, hidden_size]``.
            loop_layer_idx: Zero-based index inside the looped core.

        Returns:
            Float32 message tensor ``[batch, seq_len, num_messages, hidden_size]``.
        """
        q = self.query.value[loop_layer_idx].astype(jnp.float32)
        outs = _block_attention_residual_forward(
            self.norm,
            q,
            block_states,
            partial_block_states,
            self.hidden_size,
        )
        return jnp.stack(outs, axis=-2)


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
        """Initialize the low-rank cross-pass message gate.

        Args:
            hidden_size: Hidden representation dimension.
            gate_rank: Bottleneck rank for the shared down-projection.
            eps: Epsilon for the internal parameter-free float32 RMSNorm.
            initializer_range: Standard deviation for linear weight init.
            dtype: Activation dtype for ``down_proj``.
            param_dtype: Storage dtype for ``down_proj`` (gate up-projections
                remain float32 to preserve small-gate precision).
            precision: Matmul precision.
            rngs: Random number generator container.
        """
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
        self.forget_gate_proj = ColumnParallelLinear(
            gate_rank,
            hidden_size,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=kernel_init,
            precision=precision,
            sharding_layout=replicated_2d,
            rngs=rngs,
        )
        self.message_gate_proj = ColumnParallelLinear(
            gate_rank,
            hidden_size,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=kernel_init,
            precision=precision,
            sharding_layout=replicated_2d,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Array,
        message: Array,
        *,
        normed_hidden_states: Array | None = None,
    ) -> Array:
        """Blend ``hidden_states`` and ``message`` in float32 via learned forget/gain gates."""
        h = hidden_states.astype(jnp.float32)
        m = message.astype(jnp.float32)
        norm_h = self.norm(h) if normed_hidden_states is None else normed_hidden_states
        norm_m = self.norm(m)
        down_proj = self.down_proj
        down_weight = getattr(down_proj, "weight", None)
        down_dtype = down_weight.value.dtype if down_weight is not None else down_proj.dtype
        can_split_down = (
            isinstance(down_proj, ParallelLinear)
            and down_weight is not None
            and down_proj.bias is None
            and down_proj.distributed_matmul is None
            and getattr(down_proj, "output_scale", 1.0) == 1.0
            and spx.quantization.rule_for(down_proj, "dot_general") is None
            and down_weight.value.ndim == 2
            and int(down_weight.value.shape[0]) == 2 * int(norm_h.shape[-1])
        )
        if can_split_down:
            w_down = down_weight.value
            half = int(norm_h.shape[-1])
            gate_hidden = (
                jnp.einsum("...i,io->...o", norm_h.astype(down_dtype), w_down[:half], precision=down_proj.precision)
                + jnp.einsum("...i,io->...o", norm_m.astype(down_dtype), w_down[half:], precision=down_proj.precision)
            ).astype(jnp.float32)
        else:
            gate_in = jnp.concatenate([norm_h, norm_m], axis=-1)
            gate_hidden = down_proj(gate_in.astype(down_dtype)).astype(jnp.float32)

        fg_proj = self.forget_gate_proj
        mg_proj = self.message_gate_proj
        can_fuse_gates = (
            isinstance(fg_proj, ParallelLinear)
            and isinstance(mg_proj, ParallelLinear)
            and getattr(fg_proj, "weight", None) is not None
            and getattr(mg_proj, "weight", None) is not None
            and fg_proj.bias is None
            and mg_proj.bias is None
            and fg_proj.distributed_matmul is None
            and mg_proj.distributed_matmul is None
            and getattr(fg_proj, "output_scale", 1.0) == 1.0
            and getattr(mg_proj, "output_scale", 1.0) == 1.0
            and fg_proj.precision == mg_proj.precision
            and spx.quantization.rule_for(fg_proj, "dot_general") is None
            and spx.quantization.rule_for(mg_proj, "dot_general") is None
        )
        if can_fuse_gates:
            fused_w = jnp.concatenate(
                [fg_proj.weight.value.astype(jnp.float32), mg_proj.weight.value.astype(jnp.float32)],
                axis=-1,
            )
            gates = jnp.tanh(jnp.einsum("...i,io->...o", gate_hidden, fused_w, precision=fg_proj.precision))
            forget_gate, message_gate = jnp.split(gates, 2, axis=-1)
        else:
            forget_gate = jnp.tanh(fg_proj(gate_hidden))
            message_gate = jnp.tanh(mg_proj(gate_hidden))
        return (1.0 - forget_gate) * h + message_gate * m
