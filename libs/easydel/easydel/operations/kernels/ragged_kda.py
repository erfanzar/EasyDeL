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
"""EasyDeL adapter for eJKernel ragged per-channel KDA, and flat-stream eSurge KDA drivers."""

import jax
import jax.numpy as jnp
from ejkernel.modules.operations import ragged_kda_head_sharded  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Float

from easydel.caching import KDACacheView

from .._operation_impl import OperationRegistry
from .._operation_meta import OperationMetadata
from ._recurrent_common import (
    RECURRENT_METADATA,
    KDAOperationBase,
    conv_compute_dtype,
    is_lowfloat,
    prep_kda_stream,
    resolve_head_axis_from_metadata,
    resolve_registered_op,
    validate_ragged_rows,
)
from .inference_conv1d import ragged_causal_conv1d_head_sharded

_KDA_METADATA = RECURRENT_METADATA

_is_lowfloat = is_lowfloat
_conv_compute_dtype = conv_compute_dtype
_resolve_kda_head_axis = resolve_head_axis_from_metadata
_validate_kda_rows = validate_ragged_rows


@OperationRegistry.register
class RaggedKDAOp(KDAOperationBase):
    """Ragged per-channel-decay KDA over a flat packed token stream and a recurrent-state pool."""

    impl_name = "ragged_kda"
    scope_name = "easydel-ragged-kda"

    def _run(
        self,
        query: Float[Array, "num_tokens num_heads head_dim"],
        key: Float[Array, "num_tokens num_heads head_dim"],
        value: Float[Array, "num_tokens num_heads v_dim"],
        beta: Float[Array, "num_tokens num_heads"],
        decay: Float[Array, "num_tokens num_heads head_dim"],
        recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
        query_start_loc: Array,
        state_indices: Array | None,
        has_initial_state: Array | None = None,
        *,
        chunk_size: int = 64,
        use_qk_l2norm: bool = True,
        decay_lower_bound: float | None = None,
        precision: str = "highest",
        head_axis: str | tuple[str, ...] | None = None,
        read_offset: Array | None = None,
        commit_lens: Array | None = None,
        conv_weights: tuple[Array, Array, Array] | None = None,
        conv_states: tuple[Array, Array, Array] | None = None,
        short_row_max: int = 1,
        platform: str | None = None,
    ) -> tuple[Array, ...]:
        metadata = self.get_impl_metadata()
        if (conv_weights is None) != (conv_states is None):
            raise ValueError("ragged_kda: conv_weights and conv_states are given together or not at all")
        conv = () if conv_weights is None else (*conv_weights, *conv_states)
        return ragged_kda_head_sharded(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            query_start_loc,
            state_indices,
            has_initial_state,
            read_offset,
            commit_lens,
            *conv,
            mesh=metadata.mesh,
            short_row_max=int(short_row_max),
            head_axis=(
                self.resolve_head_axis(int(query.shape[1]), int(query.shape[0])) if head_axis is None else head_axis
            ),
            chunk_size=int(chunk_size),
            use_qk_l2norm=bool(use_qk_l2norm),
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            platform=platform,
            cfg=metadata.get_operation_config("ragged_kda"),
        )


def kda_ragged_rows_forward(
    query: Float[Array, "1 seq_len key_dim"],
    key: Float[Array, "1 seq_len key_dim"],
    value: Float[Array, "1 seq_len value_dim"],
    beta: Float[Array, "1 seq_len num_heads"],
    decay: Float[Array, "1 seq_len num_heads head_dim"],
    conv_kernels: tuple[Array, Array, Array],
    cache_view: KDACacheView,
    query_start_loc: Array,
    context_lens: Array | None = None,
    *,
    metadata: OperationMetadata,
    conv_dtype: jnp.dtype = jnp.bfloat16,
    chunk_size: int = 64,
    decay_lower_bound: float | None = None,
    precision: str = "highest",
    state_indices: Array | None = None,
    head_axis: str | tuple[str, ...] | None = None,
) -> tuple[Float[Array, "1 seq_len num_heads d_state"], KDACacheView]:
    """Advance per-request per-channel KDA state over an eSurge flat packed token stream."""
    rows, num_slots, state_indices = validate_ragged_rows(
        "kda_ragged_rows_forward", query_start_loc, cache_view, state_indices
    )
    op = resolve_registered_op("ragged_kda", metadata, RaggedKDAOp)

    with jax.named_scope("easydel-kda-ragged-rows"):
        qsl, seq_len, num_heads, head_k, head_v, lens, _, fresh = prep_kda_stream(
            query, value, beta, query_start_loc, context_lens, rows
        )
        window_rows = jnp.arange(rows, dtype=jnp.int32)
        distribution = jnp.full((3,), rows, dtype=jnp.int32)
        mesh = metadata.mesh
        if head_axis is None:
            head_axis = op.resolve_head_axis(num_heads, seq_len)
        if state_indices is None:
            read_slots = write_slots = None
        else:
            in_range = (state_indices >= 0) & (state_indices < num_slots)
            read_slots = jnp.clip(state_indices, 0, num_slots - 1)
            write_slots = jnp.where((lens > 0) & in_range, state_indices, num_slots)

        def causal_conv(stream: Array, kernel: Array, pool_leaf: Array) -> tuple[Array, Array]:
            compute = conv_compute_dtype(stream.dtype, pool_leaf.dtype)
            live = pool_leaf[:rows] if read_slots is None else pool_leaf[read_slots]
            live = jnp.where(fresh[:, None, None], jnp.zeros((), compute), live.astype(compute))
            out, new_live = ragged_causal_conv1d_head_sharded(
                stream[0].astype(compute),
                live,
                kernel.astype(jnp.float32) if is_lowfloat(kernel.dtype) else kernel,
                qsl,
                window_rows,
                distribution,
                split_sizes=(int(stream.shape[-1]),),
                mesh=mesh,
                head_axis=head_axis,
                d_conv=int(kernel.shape[-1]),
                apply_silu=True,
                cfg=metadata.get_operation_config("ragged_causal_conv1d"),
            )
            new_live = new_live.astype(pool_leaf.dtype)
            if write_slots is not None:
                return out.astype(conv_dtype), pool_leaf.at[write_slots].set(new_live, mode="drop")
            if pool_leaf.shape[0] != rows:
                new_live = jnp.concatenate([new_live, pool_leaf[rows:]], axis=0)
            return out.astype(conv_dtype), new_live

        q_conv, q_pool = causal_conv(query, conv_kernels[0], cache_view.q_conv_state)
        k_conv, k_pool = causal_conv(key, conv_kernels[1], cache_view.k_conv_state)
        v_conv, v_pool = causal_conv(value, conv_kernels[2], cache_view.v_conv_state)
        out, recurrent_pool = op(
            q_conv.reshape(seq_len, num_heads, head_k),
            k_conv.reshape(seq_len, num_heads, head_k),
            v_conv.reshape(seq_len, num_heads, head_v),
            beta[0].astype(jnp.float32) if is_lowfloat(beta.dtype) else beta[0],
            decay[0],
            cache_view.recurrent_state,
            qsl,
            state_indices,
            jnp.logical_not(fresh),
            chunk_size=int(chunk_size),
            use_qk_l2norm=True,
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            head_axis=head_axis,
        )
    return out.astype(jnp.float32)[None], cache_view.update_kda_states(q_pool, k_pool, v_pool, recurrent_pool)


def kda_verify_rows_forward(
    query: Float[Array, "1 seq_len key_dim"],
    key: Float[Array, "1 seq_len key_dim"],
    value: Float[Array, "1 seq_len value_dim"],
    beta: Float[Array, "1 seq_len num_heads"],
    decay: Float[Array, "1 seq_len num_heads head_dim"],
    conv_kernels: tuple[Array, Array, Array],
    cache_view: KDACacheView,
    query_start_loc: Array,
    context_lens: Array,
    *,
    metadata: OperationMetadata,
    state_indices: Array,
    read_offset: Array,
    commit_lens: Array | None,
    short_row_max: int,
    conv_dtype: jnp.dtype = jnp.bfloat16,
    chunk_size: int = 64,
    decay_lower_bound: float | None = None,
    precision: str = "highest",
    head_axis: str | tuple[str, ...] | None = None,
) -> tuple[Float[Array, "1 seq_len num_heads d_state"], KDACacheView]:
    """eSurge speculative-serving KDA step over slot groups of ``W`` slots per request."""
    if query_start_loc.ndim != 1:
        raise ValueError(
            f"kda_verify_rows_forward requires 1-D query_start_loc [rows + 1], got shape {tuple(query_start_loc.shape)}"
        )
    rows = int(query_start_loc.shape[0]) - 1
    per_row = lambda x: None if x is None else jnp.asarray(x, dtype=jnp.int32).reshape(-1)[:rows]  # noqa: E731
    op = resolve_registered_op("ragged_kda", metadata, RaggedKDAOp)

    with jax.named_scope("easydel-kda-verify-rows"):
        qsl, seq_len, num_heads, head_k, head_v, lens, has_prefix, _ = prep_kda_stream(
            query, value, beta, query_start_loc, context_lens, rows
        )
        kernels = tuple(w.astype(jnp.float32) if is_lowfloat(w.dtype) else w for w in conv_kernels)
        out, q_pool, k_pool, v_pool, recurrent_pool = op(
            query[0].reshape(seq_len, num_heads, head_k),
            key[0].reshape(seq_len, num_heads, head_k),
            value[0].reshape(seq_len, num_heads, head_v),
            beta[0].astype(jnp.float32) if is_lowfloat(beta.dtype) else beta[0],
            decay[0],
            cache_view.recurrent_state,
            qsl,
            per_row(state_indices),
            has_prefix | (lens <= 0),
            chunk_size=int(chunk_size),
            use_qk_l2norm=True,
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            head_axis=op.resolve_head_axis(num_heads, seq_len) if head_axis is None else head_axis,
            read_offset=per_row(read_offset),
            commit_lens=per_row(commit_lens),
            conv_weights=kernels,
            conv_states=(cache_view.q_conv_state, cache_view.k_conv_state, cache_view.v_conv_state),
            short_row_max=int(short_row_max),
        )
    del conv_dtype
    return out.astype(jnp.float32)[None], cache_view.update_kda_states(q_pool, k_pool, v_pool, recurrent_pool)


__all__ = ("RaggedKDAOp", "kda_ragged_rows_forward", "kda_verify_rows_forward")
