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

"""MiniMax (MiniMax-Text-01) hybrid Lightning/Softmax attention + Sparse MoE model."""

from __future__ import annotations

import typing

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheView,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import auxiliary_load_balancing_loss_func
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info, token_attention_mask_from_mask_info
from easydel.infra.utils import ACT2FN
from easydel.layers import (
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    dense_qkv_layout,
    split_fused_gate_up_projection,
    split_fused_qkv_projection,
)
from easydel.layers.attention import UnifiedAttention
from easydel.layers.layouts import mixtral_moe_reform_param
from easydel.layers.moe import normalize_selected_weights
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .minimax_configuration import MiniMaxConfig


class MiniMaxLightningAttention(spx.Module):
    """Lightning Attention — MiniMax's per-head exponentially-decaying linear-attention block."""

    # eSurge (runners/slot_contract.py): row r of every serving step reads and writes pool slot
    # cache_metadata.recurrent_state_indices[r], so requests keep stable slots across row moves and row windows.
    esurge_recurrent_slot_contract: typing.ClassVar[str] = "slots"

    def __init__(
        self,
        config: MiniMaxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the MiniMaxLightningAttention module."""
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_hidden_layers = config.num_hidden_layers
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.block_size = config.block_size
        self.precision = precision
        self.act_fn = ACT2FN[config.hidden_act]

        proj_dim = self.num_attention_heads * self.head_dim
        init = jax.nn.initializers.normal(config.initializer_range)
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            (proj_dim, proj_dim, proj_dim),
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=init,
            layout=dense_qkv_layout(proj_dim, proj_dim, source_is_fused=True),
        )
        self.out_proj = RowParallelLinear(
            proj_dim,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=init,
        )
        self.output_gate = ColumnParallelLinear(
            config.hidden_size,
            proj_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=init,
        )
        self.norm = RMSNorm(
            proj_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Reorder HF per-head ``qkv_proj`` into EasyDeL's contiguous ``[Q | K | V]`` layout."""
        heads, head_dim = self.num_attention_heads, self.head_dim
        rules = self.qkv_proj.build_reform_param("qkv_proj", config=self.config)
        rule = rules["qkv_proj.weight$"]
        split, inverse = rule["splits"][0]["spliter"], rule["inverse_spliter"]

        def _per_head_to_contiguous(tensor):
            rest = tensor.shape[1:]
            return tensor.reshape(heads, 3, head_dim, *rest).transpose(0, 1).reshape(3 * heads * head_dim, *rest)

        def _contiguous_to_per_head(tensor):
            rest = tensor.shape[1:]
            return tensor.reshape(3, heads, head_dim, *rest).transpose(0, 1).reshape(3 * heads * head_dim, *rest)

        rule["splits"][0]["spliter"] = lambda tensor: split(_per_head_to_contiguous(tensor))
        rule["inverse_spliter"] = lambda torch, tensor: _contiguous_to_per_head(inverse(torch, tensor)).contiguous()
        return rules

    def _get_slope_rate(self) -> Array:
        """Build the depth-scaled per-head exponential decay rates ``(num_heads, 1, 1)``."""
        base = 1.0 / (2.0 ** (8.0 / self.num_attention_heads))
        exponent = jnp.arange(self.num_attention_heads, dtype=jnp.float32) + 1.0
        factor = 1.0 - float(self.layer_idx) / (float(self.num_hidden_layers) - 1.0 + 1e-5) + 1e-5
        rate = (base**exponent) * factor
        return rate[:, None, None].astype(jnp.float32)

    def _decay_factors(self, slope_rate: Array) -> tuple[Array, Array, Array]:
        """Materialize ``(query_decay, key_decay, diagonal_decay)`` for block-wise prefill."""
        block_size_range = jnp.arange(self.block_size, dtype=jnp.float32) + 1.0
        block_size_range_2d = block_size_range[:, None]

        query_decay = jnp.exp(-slope_rate * block_size_range_2d)
        key_decay = jnp.exp(-slope_rate * (float(self.block_size) - block_size_range_2d))

        diagonal_decay = block_size_range_2d - block_size_range[None, :]
        diagonal_decay = slope_rate * diagonal_decay[None, None, :, :]
        diagonal_decay = jnp.exp(jnp.where(diagonal_decay >= 0, -diagonal_decay, -jnp.inf))

        return query_decay, key_decay, diagonal_decay

    def _forward_packed_single_rank(
        self,
        query_states: Float[Array, "num_heads total_tokens head_dim"],
        key_states: Float[Array, "num_heads total_tokens head_dim"],
        value_states: Float[Array, "num_heads total_tokens head_dim"],
        recurrent_pool: Float[Array, "num_slots num_heads head_dim head_dim"],
        slope_rate: Float[Array, "num_heads 1 1"],
        query_start_loc: Int[Array, "num_rows_plus_one"],
        num_requests: Int[Array, ""],
        state_indices: Int[Array, "num_rows"],
        context_lens: Int[Array, "num_rows"] | None = None,
    ) -> tuple[Float[Array, "total_tokens num_heads head_dim"], Float[Array, "num_slots num_heads head_dim head_dim"]]:
        """Run packed continuous-batching Lightning Attention over one DP rank."""
        num_heads, total_tokens, head_dim = query_states.shape
        num_pool_slots = int(recurrent_pool.shape[0])
        num_rows = int(query_start_loc.shape[0]) - 1
        state_dtype = recurrent_pool.dtype

        if total_tokens == 0 or num_rows <= 0 or num_pool_slots <= 0:
            return jnp.zeros((total_tokens, num_heads, head_dim), dtype=jnp.float32), recurrent_pool

        q_f32 = query_states.astype(jnp.float32)
        k_f32 = key_states.astype(jnp.float32)
        v_f32 = value_states.astype(jnp.float32)

        row_ids = jnp.arange(num_rows, dtype=jnp.int32)
        num_reqs = jnp.clip(num_requests.astype(jnp.int32), 0, num_rows)
        starts = query_start_loc[:-1]
        ends = query_start_loc[1:]
        lens = jnp.maximum(ends - starts, 0)
        safe_slots = jnp.clip(state_indices, 0, num_pool_slots - 1)

        active_row = (
            (row_ids < num_reqs)
            & (lens > 0)
            & (starts >= 0)
            & (starts < total_tokens)
            & (state_indices >= 0)
            & (state_indices < num_pool_slots)
        )
        has_prefix = (
            (context_lens[:num_rows] - lens) > 0 if context_lens is not None else jnp.ones((num_rows,), dtype=jnp.bool_)
        )

        # Stage A: vectorized single-token decode across all len==1 rows.
        is_decode_row = active_row & (lens == 1)
        safe_starts = jnp.clip(starts, 0, total_tokens - 1)
        q_dec = jnp.transpose(q_f32[:, safe_starts, :], (1, 0, 2))
        k_dec = jnp.transpose(k_f32[:, safe_starts, :], (1, 0, 2))
        v_dec = jnp.transpose(v_f32[:, safe_starts, :], (1, 0, 2))
        s_prev = jnp.where(has_prefix[:, None, None, None], recurrent_pool[safe_slots].astype(jnp.float32), 0.0)

        ratio = jnp.exp(-slope_rate)
        s_dec = ratio[None, ...] * s_prev + jnp.einsum("rhd,rhe->rhde", k_dec, v_dec, precision=self.precision)
        o_dec = jnp.einsum("rhd,rhde->rhe", q_dec, s_dec, precision=self.precision)

        token_outputs = jnp.zeros((total_tokens, num_heads, head_dim), dtype=jnp.float32)
        token_outputs = token_outputs.at[jnp.where(is_decode_row, safe_starts, total_tokens)].set(o_dec, mode="drop")
        updated_pool = recurrent_pool.at[jnp.where(is_decode_row, safe_slots, num_pool_slots)].set(
            s_dec.astype(state_dtype), mode="drop"
        )

        # Stage B: chunked blockwise Lightning Attention for len>1 rows.
        is_prefill_row = active_row & (lens > 1)

        def _run_prefill_rows(carry):
            tok_out, pool = carry
            chunk_size = min(int(self.block_size), total_tokens)
            pos_range = jnp.arange(chunk_size, dtype=jnp.float32)
            full_q_decay, _, full_diag_decay = self._decay_factors(slope_rate)
            q_decay = full_q_decay[:, :chunk_size]
            diag_decay = full_diag_decay[0, :, :chunk_size, :chunk_size]

            q_pad = jnp.pad(q_f32, ((0, 0), (0, chunk_size), (0, 0)))
            k_pad = jnp.pad(k_f32, ((0, 0), (0, chunk_size), (0, 0)))
            v_pad = jnp.pad(v_f32, ((0, 0), (0, chunk_size), (0, 0)))
            out_pad = jnp.pad(jnp.transpose(tok_out, (1, 0, 2)), ((0, 0), (0, chunk_size), (0, 0)))

            def _process_row(r, row_carry):
                out_buf, pool_buf = row_carry

                def _do_row(inner_carry):
                    o_b, p_b = inner_carry
                    row_start = starts[r]
                    row_end = jnp.minimum(ends[r], total_tokens)
                    slot = safe_slots[r]
                    s_init = jnp.where(
                        has_prefix[r],
                        p_b[slot].astype(jnp.float32),
                        jnp.zeros((num_heads, head_dim, head_dim), dtype=jnp.float32),
                    )

                    def _chunk_body(state):
                        pos, s_curr, o_cur = state
                        clen = jnp.minimum(chunk_size, row_end - pos)
                        valid_c = pos_range < clen.astype(jnp.float32)

                        q_c = jax.lax.dynamic_slice(q_pad, (0, pos, 0), (num_heads, chunk_size, head_dim))
                        k_c = jax.lax.dynamic_slice(k_pad, (0, pos, 0), (num_heads, chunk_size, head_dim))
                        v_c = jnp.where(
                            valid_c[None, :, None],
                            jax.lax.dynamic_slice(v_pad, (0, pos, 0), (num_heads, chunk_size, head_dim)),
                            0.0,
                        )

                        intra_w = jnp.matmul(q_c, jnp.swapaxes(k_c, -1, -2), precision=self.precision) * diag_decay
                        o_c = jnp.matmul(q_c * q_decay, s_curr, precision=self.precision) + jnp.matmul(
                            intra_w, v_c, precision=self.precision
                        )

                        k_exp = jnp.maximum(clen.astype(jnp.float32) - 1.0 - pos_range, 0.0)
                        k_dec = jnp.where(valid_c[None, :, None], jnp.exp(-slope_rate * k_exp[:, None]), 0.0)
                        b_dec = jnp.exp(-slope_rate * clen.astype(jnp.float32))
                        s_next = s_curr * b_dec + jnp.matmul(
                            jnp.swapaxes(k_c * k_dec, -1, -2), v_c, precision=self.precision
                        )

                        old_o = jax.lax.dynamic_slice(o_cur, (0, pos, 0), (num_heads, chunk_size, head_dim))
                        o_cur = jax.lax.dynamic_update_slice(
                            o_cur, jnp.where(valid_c[None, :, None], o_c, old_o), (0, pos, 0)
                        )
                        return (pos + chunk_size, s_next, o_cur)

                    _, s_final, o_b = jax.lax.while_loop(lambda s: s[0] < row_end, _chunk_body, (row_start, s_init, o_b))
                    return (o_b, p_b.at[slot].set(s_final.astype(state_dtype)))

                return jax.lax.cond(is_prefill_row[r], _do_row, lambda c: c, (out_buf, pool_buf))

            out_pad, pool = jax.lax.fori_loop(0, num_reqs, _process_row, (out_pad, pool))
            return (jnp.transpose(out_pad[:, :total_tokens, :], (1, 0, 2)), pool)

        return jax.lax.cond(jnp.any(is_prefill_row), _run_prefill_rows, lambda c: c, (token_outputs, updated_pool))

    def _project_output(self, attn_output: Array, hidden_states: Array) -> Array:
        """Apply RMSNorm, sigmoid output gate, output projection, and hidden sharding."""
        attn_output = self.norm(attn_output)
        attn_output = jax.nn.sigmoid(checkpoint_name(self.output_gate(hidden_states), "attn_gate")) * attn_output
        attn_output = apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        attn_output = checkpoint_name(self.out_proj(attn_output), "attn_output")
        return apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: RecurrentCacheView | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> tuple[Float[Array, "batch seq_len hidden_dim"], RecurrentCacheView | None]:
        """Run Lightning Attention over packed eSurge, dense prefill, or dense decode paths."""
        batch_size, seq_len, _ = hidden_states.shape
        slope_rate = self._get_slope_rate()

        qkv_states = self.act_fn(checkpoint_name(self.qkv_proj(hidden_states), "attn_qkv"))
        q_size = self.num_attention_heads * self.head_dim
        query_states, key_states, value_states = split_fused_qkv_projection(
            qkv_states, q_size=q_size, kv_size=q_size, config=self.config
        )
        query_states = apply_logical_sharding(
            query_states.reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim),
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        key_states = apply_logical_sharding(
            key_states.reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        value_states = apply_logical_sharding(
            value_states.reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        query_states = jnp.transpose(query_states, (0, 2, 1, 3))
        key_states = jnp.transpose(key_states, (0, 2, 1, 3))
        value_states = jnp.transpose(value_states, (0, 2, 1, 3))

        ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
        if ragged_meta is None:
            ragged_meta = cache_metadata
        packed_query_start_loc = getattr(ragged_meta, "query_start_loc", None) if ragged_meta is not None else None
        packed_num_seqs = getattr(ragged_meta, "num_seqs", None) if ragged_meta is not None else None
        packed_request_distribution = (
            getattr(ragged_meta, "request_distribution", None) if ragged_meta is not None else None
        )
        packed_context_lens = getattr(ragged_meta, "context_lens", None) if ragged_meta is not None else None
        packed_recurrent_state_indices = (
            getattr(ragged_meta, "recurrent_state_indices", None) if ragged_meta is not None else None
        )
        rank_major_packed = packed_query_start_loc is not None and getattr(packed_query_start_loc, "ndim", 0) == 2
        has_packed_count = packed_num_seqs is not None or packed_request_distribution is not None
        use_packed_state_updates = (
            cache_view is not None
            and cache_view.recurrent_state is not None
            and (batch_size == 1 or rank_major_packed)
            and packed_query_start_loc is not None
            and has_packed_count
        )

        if use_packed_state_updates:
            assert cache_view is not None and cache_view.recurrent_state is not None
            recurrent_pool = cache_view.recurrent_state
            if rank_major_packed:
                query_start_loc_by_rank = jnp.asarray(packed_query_start_loc, dtype=jnp.int32)
                dp_size = int(query_start_loc_by_rank.shape[0])
                rows_per_rank = int(query_start_loc_by_rank.shape[1]) - 1
                state_rows = dp_size * rows_per_rank
                num_slots = int(recurrent_pool.shape[0])
                if batch_size != dp_size or rows_per_rank < 1 or num_slots % dp_size != 0 or num_slots < state_rows:
                    raise ValueError(
                        f"Rank-major MiniMax packed updates expect batch_size={dp_size}, rows_per_rank >= 1, and "
                        f"recurrent_state.shape[0] divisible by {dp_size} and >= {state_rows}, "
                        f"got batch_size={batch_size} and recurrent_state.shape={tuple(recurrent_pool.shape)}."
                    )
                slots_per_rank = num_slots // dp_size

                if packed_request_distribution is not None and getattr(packed_request_distribution, "ndim", 0) == 2:
                    num_requests_by_rank = jnp.asarray(packed_request_distribution[:, 2], dtype=jnp.int32)
                elif packed_num_seqs is not None and int(jnp.asarray(packed_num_seqs).size) >= dp_size:
                    num_requests_by_rank = jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[:dp_size]
                else:
                    scheduled_by_rank = query_start_loc_by_rank[:, 1:] - query_start_loc_by_rank[:, :-1]
                    num_requests_by_rank = jnp.sum(scheduled_by_rank > 0, axis=1).astype(jnp.int32)

                if packed_recurrent_state_indices is None:
                    state_indices_by_rank = jnp.broadcast_to(
                        jnp.arange(rows_per_rank, dtype=jnp.int32)[None, :], (dp_size, rows_per_rank)
                    )
                else:
                    slots_arr = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32)
                    if (
                        slots_arr.ndim == 2
                        and int(slots_arr.shape[0]) == dp_size
                        and int(slots_arr.shape[1]) >= rows_per_rank
                    ):
                        state_indices_by_rank = slots_arr[:, :rows_per_rank]
                    elif slots_arr.ndim == 1 and int(slots_arr.shape[0]) >= state_rows:
                        state_indices_by_rank = slots_arr[:state_rows].reshape(dp_size, rows_per_rank)
                    else:
                        raise ValueError(
                            f"Rank-major MiniMax packed updates received incompatible recurrent_state_indices shape "
                            f"{tuple(slots_arr.shape)} for dp_size={dp_size}, rows_per_rank={rows_per_rank}."
                        )

                recurrent_by_rank = recurrent_pool.reshape(dp_size, slots_per_rank, *recurrent_pool.shape[1:])
                if packed_context_lens is not None:
                    ctx_arr = jnp.asarray(packed_context_lens, dtype=jnp.int32)
                    if ctx_arr.ndim == 2 and int(ctx_arr.shape[0]) == dp_size and int(ctx_arr.shape[1]) >= rows_per_rank:
                        context_lens_by_rank = ctx_arr[:, :rows_per_rank]
                    elif ctx_arr.ndim == 1 and int(ctx_arr.shape[0]) >= state_rows:
                        context_lens_by_rank = ctx_arr[:state_rows].reshape(dp_size, rows_per_rank)
                    else:
                        raise ValueError(
                            f"Rank-major MiniMax packed updates received incompatible context_lens shape "
                            f"{tuple(ctx_arr.shape)} for dp_size={dp_size}, rows_per_rank={rows_per_rank}."
                        )
                else:
                    context_lens_by_rank = None

                def _rank_step(q_r, k_r, v_r, pool_r, qsl_r, nreq_r, slots_r, ctx_r):
                    return self._forward_packed_single_rank(
                        q_r, k_r, v_r, pool_r, slope_rate, qsl_r, nreq_r, slots_r, ctx_r
                    )

                if context_lens_by_rank is None:
                    token_out_dp, updated_rec_dp = jax.vmap(
                        lambda q_r, k_r, v_r, pool_r, qsl_r, nreq_r, slots_r: _rank_step(
                            q_r, k_r, v_r, pool_r, qsl_r, nreq_r, slots_r, None
                        )
                    )(
                        query_states,
                        key_states,
                        value_states,
                        recurrent_by_rank,
                        query_start_loc_by_rank,
                        num_requests_by_rank,
                        state_indices_by_rank,
                    )
                else:
                    token_out_dp, updated_rec_dp = jax.vmap(_rank_step)(
                        query_states,
                        key_states,
                        value_states,
                        recurrent_by_rank,
                        query_start_loc_by_rank,
                        num_requests_by_rank,
                        state_indices_by_rank,
                        context_lens_by_rank,
                    )

                attn_output = token_out_dp.reshape(batch_size, seq_len, q_size)
                attn_weights_inter = updated_rec_dp.reshape(num_slots, *recurrent_pool.shape[1:])
                valid_end = jnp.take_along_axis(
                    query_start_loc_by_rank, jnp.clip(num_requests_by_rank, 0, rows_per_rank)[:, None], axis=1
                )
                packed_token_mask = jnp.arange(seq_len, dtype=jnp.int32)[None, :] < valid_end
            else:
                query_start_loc = jnp.asarray(packed_query_start_loc, dtype=jnp.int32).reshape(-1)
                num_rows = int(query_start_loc.shape[0]) - 1
                num_requests = (
                    jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[0]
                    if packed_num_seqs is not None
                    else jnp.asarray(packed_request_distribution, dtype=jnp.int32).reshape(-1)[2]
                )
                state_indices = (
                    jnp.arange(num_rows, dtype=jnp.int32)
                    if packed_recurrent_state_indices is None
                    else jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)[:num_rows]
                )
                ctx_lens = (
                    jnp.asarray(packed_context_lens, dtype=jnp.int32).reshape(-1)[:num_rows]
                    if packed_context_lens is not None
                    else None
                )
                token_out_1d, attn_weights_inter = self._forward_packed_single_rank(
                    query_states[0],
                    key_states[0],
                    value_states[0],
                    recurrent_pool,
                    slope_rate,
                    query_start_loc,
                    num_requests,
                    state_indices,
                    ctx_lens,
                )
                attn_output = token_out_1d.reshape(1, seq_len, q_size)
                valid_end = query_start_loc[jnp.clip(num_requests, 0, num_rows)]
                packed_token_mask = (jnp.arange(seq_len, dtype=jnp.int32) < valid_end)[None, :]

            attn_output = jnp.where(packed_token_mask[:, :, None], self._project_output(attn_output, hidden_states), 0)
            return typing.cast(Array, attn_output), cache_view.update_recurrent_state(attn_weights_inter)

        precision = getattr(self, "precision", None)
        segment_ids = packed_segment_ids_from_mask_info(mask_info, seq_len)
        token_mask = token_attention_mask_from_mask_info(mask_info, seq_len)
        if attention_mask is not None:
            explicit_mask = attention_mask[:, -seq_len:].astype(jnp.bool_)
            token_mask = explicit_mask if token_mask is None else token_mask & explicit_mask
        segment_runs = None
        if segment_ids is not None:
            segment_runs = jnp.cumsum(
                jnp.concatenate(
                    (jnp.zeros_like(segment_ids[:, :1]), (segment_ids[:, 1:] != segment_ids[:, :-1]).astype(jnp.int32)),
                    axis=1,
                ),
                axis=1,
            )

        query_decay, key_decay, diagonal_decay = self._decay_factors(slope_rate)
        attn_weights_inter: Array = (
            cache_view.recurrent_state
            if (cache_view is not None and cache_view.recurrent_state is not None)
            else jnp.zeros(
                (batch_size, self.num_attention_heads, self.head_dim, self.head_dim), dtype=value_states.dtype
            )
        )

        if token_mask is not None:
            value_states = jnp.where(token_mask[:, None, :, None], value_states, jnp.zeros_like(value_states))

        if seq_len == 0:
            attn_output = jnp.zeros_like(value_states)
        elif mode != common_types.MODE_DECODE:
            state_dtype = jnp.result_type(attn_weights_inter.dtype, slope_rate.dtype)
            attn_weights_inter = attn_weights_inter.astype(state_dtype)

            def _apply_block(state, q_blk, k_blk, v_blk, q_dec, k_dec, d_dec, b_dec, runs, incoming_run):
                if runs is not None and incoming_run is not None:
                    same_run = runs[:, :, None] == runs[:, None, :]
                    d_dec = d_dec * same_run[:, None]
                    q_dec = q_dec * (runs == incoming_run[:, None])[:, None, :, None]
                    k_dec = k_dec * (runs == runs[:, -1:])[:, None, :, None]
                    b_dec = b_dec * (runs[:, -1] == incoming_run)[:, None, None, None]

                attn_weights_intra = jnp.matmul(q_blk, jnp.swapaxes(k_blk, -1, -2), precision=precision)
                out_blk = jnp.matmul(q_blk * q_dec, state, precision=precision) + jnp.matmul(
                    attn_weights_intra * d_dec, v_blk, precision=precision
                )
                next_state = (
                    state * b_dec + jnp.matmul(jnp.swapaxes(k_blk * k_dec, -1, -2), v_blk, precision=precision)
                ).astype(state_dtype)
                return next_state, out_blk

            num_full_blocks = seq_len // self.block_size
            full_len = num_full_blocks * self.block_size
            rem = seq_len - full_len
            output_parts: list[Array] = []

            if num_full_blocks > 0:
                block_decay_full = jnp.exp(-slope_rate * float(self.block_size))
                blk_shape = (batch_size, self.num_attention_heads, num_full_blocks, self.block_size, self.head_dim)
                q_blocks = jnp.transpose(query_states[:, :, :full_len].reshape(blk_shape), (2, 0, 1, 3, 4))
                k_blocks = jnp.transpose(key_states[:, :, :full_len].reshape(blk_shape), (2, 0, 1, 3, 4))
                v_blocks = jnp.transpose(value_states[:, :, :full_len].reshape(blk_shape), (2, 0, 1, 3, 4))
                if segment_runs is not None:
                    block_runs = jnp.swapaxes(
                        segment_runs[:, :full_len].reshape(batch_size, num_full_blocks, self.block_size), 0, 1
                    )
                    prev_idx = jnp.maximum(jnp.arange(num_full_blocks, dtype=jnp.int32) * self.block_size - 1, 0)
                    incoming_runs = jnp.swapaxes(segment_runs[:, prev_idx], 0, 1)
                    attn_weights_inter, full_out = jax.lax.scan(
                        lambda s, xs: _apply_block(
                            s,
                            xs[0],
                            xs[1],
                            xs[2],
                            query_decay,
                            key_decay,
                            diagonal_decay,
                            block_decay_full,
                            xs[3],
                            xs[4],
                        ),
                        attn_weights_inter,
                        (q_blocks, k_blocks, v_blocks, block_runs, incoming_runs),
                    )
                else:
                    attn_weights_inter, full_out = jax.lax.scan(
                        lambda s, xs: _apply_block(
                            s, xs[0], xs[1], xs[2], query_decay, key_decay, diagonal_decay, block_decay_full, None, None
                        ),
                        attn_weights_inter,
                        (q_blocks, k_blocks, v_blocks),
                    )
                output_parts.append(
                    jnp.transpose(full_out, (1, 2, 0, 3, 4)).reshape(
                        batch_size, self.num_attention_heads, full_len, self.head_dim
                    )
                )

            if rem > 0:
                tail_runs = segment_runs[:, full_len:] if segment_runs is not None else None
                tail_incoming = segment_runs[:, max(full_len - 1, 0)] if segment_runs is not None else None
                attn_weights_inter, tail_out = _apply_block(
                    attn_weights_inter,
                    query_states[:, :, full_len:],
                    key_states[:, :, full_len:],
                    value_states[:, :, full_len:],
                    query_decay[:, :rem],
                    key_decay[:, -rem:],
                    diagonal_decay[:, :, :rem, :rem],
                    jnp.exp(-slope_rate * float(rem)),
                    tail_runs,
                    tail_incoming,
                )
                output_parts.append(tail_out)

            attn_output = output_parts[0] if len(output_parts) == 1 else jnp.concatenate(output_parts, axis=-2)
        else:
            ratio = jnp.exp(-slope_rate)
            state_dtype = jnp.result_type(attn_weights_inter.dtype, ratio.dtype)
            attn_weights_inter = attn_weights_inter.astype(state_dtype)
            if seq_len == 1:
                kv = jnp.matmul(jnp.swapaxes(key_states, -1, -2), value_states, precision=precision)
                attn_weights_inter = (ratio * attn_weights_inter + kv).astype(state_dtype)
                attn_output = jnp.matmul(query_states, attn_weights_inter, precision=precision)
            else:
                q_steps = jnp.transpose(query_states, (2, 0, 1, 3))[:, :, :, None, :]
                k_steps = jnp.transpose(key_states, (2, 0, 1, 3))[:, :, :, None, :]
                v_steps = jnp.transpose(value_states, (2, 0, 1, 3))[:, :, :, None, :]
                if segment_runs is not None:
                    reset_steps = jnp.swapaxes(
                        jnp.concatenate(
                            (jnp.zeros((batch_size, 1), dtype=jnp.bool_), segment_runs[:, 1:] != segment_runs[:, :-1]),
                            axis=1,
                        ),
                        0,
                        1,
                    )

                    def _decode_step_seg(state, xs):
                        q_t, k_t, v_t, reset_t = xs
                        state = jnp.where(reset_t[:, None, None, None], 0, state)
                        state = (ratio * state + jnp.matmul(jnp.swapaxes(k_t, -1, -2), v_t, precision=precision)).astype(
                            state_dtype
                        )
                        return state, jnp.matmul(q_t, state, precision=precision)

                    attn_weights_inter, step_outputs = jax.lax.scan(
                        _decode_step_seg, attn_weights_inter, (q_steps, k_steps, v_steps, reset_steps)
                    )
                else:

                    def _decode_step(state, xs):
                        q_t, k_t, v_t = xs
                        state = (ratio * state + jnp.matmul(jnp.swapaxes(k_t, -1, -2), v_t, precision=precision)).astype(
                            state_dtype
                        )
                        return state, jnp.matmul(q_t, state, precision=precision)

                    attn_weights_inter, step_outputs = jax.lax.scan(
                        _decode_step, attn_weights_inter, (q_steps, k_steps, v_steps)
                    )
                attn_output = jnp.transpose(step_outputs[:, :, :, 0, :], (1, 2, 0, 3))

        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3)).reshape(batch_size, seq_len, q_size)
        attn_output = self._project_output(attn_output, hidden_states)

        if token_mask is not None:
            attn_output = jnp.where(token_mask[:, :, None], attn_output, 0)
        if cache_view is not None:
            cache_view = cache_view.update_recurrent_state(attn_weights_inter)

        return typing.cast(Array, attn_output), cache_view


class MiniMaxAttention(UnifiedAttention[MiniMaxConfig]):
    """Standard causal multi-head attention layer for MiniMax full-attention blocks."""

    def __init__(
        self,
        config: MiniMaxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=getattr(config, "sliding_window", None),
        )


class MiniMaxExperts(spx.Module):
    """Batched SwiGLU expert networks for MiniMax MoE layers (``gate_up_proj`` + ``w2``)."""

    def __init__(
        self,
        config: MiniMaxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        init = jax.nn.initializers.normal(config.initializer_range)
        moe_kwargs = dict(
            num_experts=config.num_local_experts,
            rngs=rngs,
            use_bias=False,
            kernel_init=init,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.gate_up_proj = ColumnParallelMoELinear(
            in_features=config.hidden_size,
            out_features=2 * config.intermediate_size,
            **moe_kwargs,
        )
        self.w2 = RowParallelMoELinear(
            in_features=config.intermediate_size,
            out_features=config.hidden_size,
            **moe_kwargs,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: Float[Array, "tokens hidden_dim"],
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply gated SwiGLU expert transformation over grouped tokens."""
        gate_up = self.gate_up_proj(hidden_states, group_sizes, sorted_experts)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        return self.w2(self.act_fn(gate) * up, group_sizes, sorted_experts)


class MiniMaxSparseMoeBlock(StandardSparseMoeBlock):
    """Top-k sparse MoE block for MiniMax models with optional training router jitter."""

    _num_experts_attr = "num_local_experts"
    _top_k_attr = "num_experts_per_tok"
    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _experts_class = MiniMaxExperts
    _down_proj_attr = "w2"

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del dtype, param_dtype, precision
        self.rngs = rngs
        self.moe_hooks = self.moe_hooks.replace(refine_weights_hook=normalize_selected_weights)
        self.jitter_noise = config.router_jitter_noise

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        training: bool = False,
        layer_idx: int | None = None,
    ) -> tuple[Array, Array]:
        """Route tokens through top-k experts and return ``(hidden_states, router_logits)``."""
        if training and self.jitter_noise > 0:
            hidden_states = hidden_states * jax.random.uniform(
                self.rngs.param,
                shape=hidden_states.shape,
                minval=1.0 - self.jitter_noise,
                maxval=1.0 + self.jitter_noise,
            )
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.w2.kernel_view(),
            act_fn=self.experts.act_fn,
            layer_idx=layer_idx,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class MiniMaxDecoderLayer(spx.Module):
    """MiniMax hybrid-attention + sparse MoE decoder block with scaled residuals."""

    def __init__(
        self,
        config: MiniMaxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_type = config.layer_types[layer_idx] if config.layer_types is not None else "full_attention"
        self.is_full_attention = self.layer_type == "full_attention"

        if self.layer_type == "linear_attention":
            attn_block: type[spx.Module] = MiniMaxLightningAttention
            self.attn_alpha_factor = config.linear_attn_alpha_factor
            self.attn_beta_factor = config.linear_attn_beta_factor
        else:
            attn_block = MiniMaxAttention
            self.attn_alpha_factor = config.full_attn_alpha_factor
            self.attn_beta_factor = config.full_attn_beta_factor

        self.self_attn = attn_block(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.block_sparse_moe = MiniMaxSparseMoeBlock(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        norm_kwargs = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.mlp_alpha_factor = config.mlp_alpha_factor
        self.mlp_beta_factor = config.mlp_beta_factor

    @property
    def reform_param(self):
        return mixtral_moe_reform_param(config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | RecurrentCacheView | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Apply pre-norm attention (lightning or softmax) and sparse MoE with scaled residuals."""
        residual = apply_logical_sharding(
            self.input_layernorm(hidden_states),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        attn_weights = None
        captured_kv = None
        if self.layer_type == "linear_attention":
            linear_cache = cache_view if isinstance(cache_view, RecurrentCacheView) else None
            attn_out, cache_view = self.self_attn(
                residual,
                attention_mask=attention_mask,
                mode=mode,
                cache_view=linear_cache,
                mask_info=mask_info,
                cache_metadata=cache_metadata,
            )
        else:
            kv_cache = (
                cache_view
                if isinstance(cache_view, (TransformerCacheView, RaggedPagesCacheView, UnifiedAttentionCacheView))
                else None
            )
            attn_res = self.self_attn(
                residual,
                mask_info,
                position_ids,
                mode,
                kv_cache,
                cache_metadata,
                output_attentions,
                frequencies,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
            attn_out = attn_outputs.attention_output
            attn_weights = attn_outputs.attention_weight
            cache_view = attn_outputs.cache_view

        hidden_states = residual * self.attn_alpha_factor + attn_out * self.attn_beta_factor

        ff_input = self.post_attention_layernorm(hidden_states)
        ff_out, router_logits = self.block_sparse_moe(
            ff_input, training=mode == common_types.MODE_TRAIN, layer_idx=self.layer_idx
        )
        hidden_states = apply_logical_sharding(
            ff_input * self.mlp_alpha_factor + ff_out * self.mlp_beta_factor,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_weights if output_attentions else None,
            cache_view=cache_view,
            router_logits=router_logits if output_router_logits else None,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


class _MiniMaxCacheMixin:
    """Shared hybrid cache-discovery and recurrent-config hooks for MiniMax models."""

    def get_operations_cache_view(self) -> dict[int, type]:
        """Map ``linear_attention`` layers to :class:`RecurrentCacheView` and delegate softmax layers."""
        views = super().get_operations_cache_view()  # type: ignore[misc]
        text_config = self.config.get_text_config()  # type: ignore[attr-defined]
        layer_types = getattr(text_config, "effective_layer_types", None) or text_config.layer_types
        for idx, layer_type in enumerate(layer_types):
            if layer_type == "linear_attention":
                views[idx] = RecurrentCacheView
        return views

    def create_recurrent_cache_config(self, batch_size: int, layer_idx: int | None = None):
        """Create :class:`RecurrentCacheConfig` matching MiniMax lightning attention geometry."""
        del layer_idx
        from spectrax import PartitionAxis

        from easydel.caching import RecurrentCacheConfig

        text_config = self.config.get_text_config()  # type: ignore[attr-defined]
        partition_axis = getattr(text_config, "partition_axis", None) or PartitionAxis()
        num_hidden_layers = int(
            getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 1)
        )
        num_heads = int(getattr(text_config, "num_attention_heads", 1))
        head_dim = getattr(text_config, "head_dim", None)
        if head_dim is None:
            head_dim = int(text_config.hidden_size // text_config.num_attention_heads)

        return RecurrentCacheConfig.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=int(batch_size),
            conv_dim=1,
            conv_kernel_size=1,
            recurrent_state_shape=(num_heads, int(head_dim), int(head_dim)),
        )


@register_module(TaskType.BASE_MODULE, config=MiniMaxConfig, model_type="minimax")
@register_module(TaskType.BASE_MODULE, config=MiniMaxConfig, model_type="minimax_text_01")
@register_module(TaskType.BASE_MODULE, config=MiniMaxConfig, model_type="MiniMaxText01")
class MiniMaxModel(_MiniMaxCacheMixin, BaseDecoderModel):
    """MiniMax-Text-01 base trunk with hybrid Lightning/Softmax attention and sparse MoE."""

    _layer_class = MiniMaxDecoderLayer
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _output_router_logits_supported = True
    _validate_sequence_length = False

    def _make_extra_layer_kwargs(self, *, attention_mask, output_router_logits, **kwargs):
        del kwargs
        return {"attention_mask": attention_mask, "output_router_logits": output_router_logits}

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> MoeModelOutput:
        """Forward pass through the MiniMax decoder trunk."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")
        seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        is_ragged = isinstance(cache_metadata, RaggedPagesMetadata) or (
            isinstance(cache_metadata, OperationsMetadata) and cache_metadata.ragged is not None
        )
        if not is_ragged and seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Maximum Position Embedding Reached (expected <= {self.config.max_position_embeddings}, got {seq_len})."
            )

        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        outputs = self._run_decoder(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        router_losses = None
        if outputs.router_logits is not None:
            router_losses = (
                auxiliary_load_balancing_loss_func(
                    gate_logits=outputs.router_logits,
                    num_experts=self.config.num_local_experts,
                    top_k=self.config.num_experts_per_tok,
                    attention_mask=attention_mask,
                ),
            )
        return MoeModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            all_router_losses=router_losses,
            past_key_values=outputs.past_key_values,
        )


@register_module(TaskType.CAUSAL_LM, config=MiniMaxConfig, model_type="minimax")
@register_module(TaskType.CAUSAL_LM, config=MiniMaxConfig, model_type="minimax_text_01")
@register_module(TaskType.CAUSAL_LM, config=MiniMaxConfig, model_type="MiniMaxText01")
class MiniMaxForCausalLM(_MiniMaxCacheMixin, BaseCausalLMModule[MiniMaxModel, MiniMaxConfig]):  # type: ignore
    """MiniMax model with a causal language modeling head and hybrid cache support."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "minimax_text_01"
    _config_class = MiniMaxConfig

    def __init__(
        self,
        config: MiniMaxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=MiniMaxModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=config.router_aux_loss_coef,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass for causal language modeling with MoE auxiliary loss."""
        return self.forward_moe(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )

    def get_inference_cache_type(self) -> str:
        """Return ``"hybrid"`` indicating hybrid transformer + recurrent caching."""
        return "hybrid"
