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
from spectrax import common_types

from easydel.caching import KDACacheView
from easydel.infra.sharding import mesh_axis_size

from .._operation_impl import OperationImpl, OperationRegistry
from .._operation_meta import OperationMetadata
from ..requirements import CacheType, MetadataField
from .inference_conv1d import ragged_causal_conv1d_head_sharded

_KDA_METADATA = (
    MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
)


def _is_lowfloat(dtype: jnp.dtype) -> bool:
    """Whether ``dtype`` is an 8- or 4-bit float (one byte per element), which JAX never promotes implicitly."""
    dtype = jnp.dtype(dtype)
    return bool(jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize <= 1)


def _conv_compute_dtype(stream_dtype: jnp.dtype, pool_dtype: jnp.dtype) -> jnp.dtype:
    """Common compute dtype for the ragged conv stream and carried windows."""
    if _is_lowfloat(stream_dtype) or _is_lowfloat(pool_dtype):
        return jnp.dtype(jnp.float32)
    return jnp.promote_types(stream_dtype, pool_dtype)


def _resolve_kda_head_axis(metadata: OperationMetadata, num_heads: int, num_tokens: int) -> str | tuple[str, ...] | None:
    """Return the mesh axis the heads split over, or ``None`` for an unsharded call."""
    mesh = metadata.mesh
    if mesh is None:
        return None
    mode = common_types.MODE_DECODE if int(num_tokens) == 1 else common_types.MODE_TRAIN
    query_spec = metadata.get_shardings(mode, layout="bthd").query
    if query_spec is None or len(query_spec) < 3 or query_spec[2] is None:
        return None
    head_axis = query_spec[2]
    shards = mesh_axis_size(mesh, head_axis)
    return None if (shards <= 1 or int(num_heads) % shards) else head_axis


def _validate_kda_rows(
    fn_name: str,
    query_start_loc: Array,
    cache_view: KDACacheView,
    state_indices: Array | None,
) -> tuple[int, int, Array | None]:
    """Validate 1-D ``query_start_loc`` and ``state_indices`` against the recurrent state pool."""
    if query_start_loc.ndim != 1:
        raise ValueError(
            f"{fn_name} requires 1-D query_start_loc [rows + 1]; rank-major DP metadata "
            f"(got shape {tuple(query_start_loc.shape)}) is not supported for per-channel KDA layers."
        )
    rows = int(query_start_loc.shape[0]) - 1
    if rows < 1:
        raise ValueError(f"{fn_name} needs at least one row, got query_start_loc {query_start_loc.shape}")
    num_slots = int(cache_view.recurrent_state.shape[0])
    if state_indices is None:
        if num_slots < rows:
            raise ValueError(
                f"{fn_name}: without state_indices row r owns pool slot r, so the pool needs at least "
                f"{rows} slots, got {num_slots}"
            )
        return rows, num_slots, None
    state_indices = jnp.asarray(state_indices, dtype=jnp.int32).reshape(-1)
    if state_indices.shape[0] < rows:
        raise ValueError(
            f"{fn_name}: state_indices needs one pool slot per row ({rows}), got shape {tuple(state_indices.shape)}"
        )
    return rows, num_slots, state_indices[:rows]


@OperationRegistry.register
class RaggedKDAOp(OperationImpl):
    """Ragged per-channel-decay KDA over a flat packed token stream and a recurrent-state pool."""

    impl_name = "ragged_kda"
    required_metadata = _KDA_METADATA
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = KDACacheView

    def resolve_head_axis(self, num_heads: int, num_tokens: int) -> str | tuple[str, ...] | None:
        """Return the mesh axis the heads are split over, or ``None`` for an unsharded call."""
        return _resolve_kda_head_axis(self.get_impl_metadata(), num_heads, num_tokens)

    @jax.named_scope("easydel-ragged-kda")
    def forward_native(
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
    ) -> tuple[Array, ...]:
        """Run ragged KDA through ``ejkernel.modules.operations.ragged_kda_head_sharded`` on XLA."""
        return self._forward(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            query_start_loc,
            state_indices,
            has_initial_state,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            decay_lower_bound=decay_lower_bound,
            precision=precision,
            head_axis=head_axis,
            read_offset=read_offset,
            commit_lens=commit_lens,
            conv_weights=conv_weights,
            conv_states=conv_states,
            short_row_max=short_row_max,
            platform="xla",
        )

    @jax.named_scope("easydel-ragged-kda")
    def forward_tpu(self, *args, **kwargs) -> tuple[Array, ...]:
        """TPU path: use the operation config's platform (default ``"auto"``: Pallas TPU kernel)."""
        return self._forward(*args, **kwargs, platform=None)

    @jax.named_scope("easydel-ragged-kda")
    def forward_gpu(self, *args, **kwargs) -> tuple[Array, ...]:
        """GPU path: use the operation config's platform (default ``"auto"``: TileLang/Triton GPU kernel)."""
        return self._forward(*args, **kwargs, platform=None)

    def _forward(
        self,
        query: Array,
        key: Array,
        value: Array,
        beta: Array,
        decay: Array,
        recurrent_state: Array,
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
    rows, num_slots, state_indices = _validate_kda_rows(
        "kda_ragged_rows_forward", query_start_loc, cache_view, state_indices
    )
    op = OperationRegistry.create("ragged_kda", metadata)
    if not isinstance(op, RaggedKDAOp):
        raise TypeError(f"'ragged_kda' resolved to {type(op).__name__}, expected a RaggedKDAOp")

    with jax.named_scope("easydel-kda-ragged-rows"):
        qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
        seq_len = int(query.shape[1])
        num_heads = int(beta.shape[-1])
        head_k = int(query.shape[-1]) // num_heads
        head_v = int(value.shape[-1]) // num_heads
        lens = qsl[1:] - qsl[:-1]
        has_prefix = (lens <= 1) if context_lens is None else (jnp.asarray(context_lens, dtype=jnp.int32)[:rows] > lens)
        fresh = (lens > 0) & jnp.logical_not(has_prefix)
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
            compute = _conv_compute_dtype(stream.dtype, pool_leaf.dtype)
            live = pool_leaf[:rows] if read_slots is None else pool_leaf[read_slots]
            live = jnp.where(fresh[:, None, None], jnp.zeros((), compute), live.astype(compute))
            out, new_live = ragged_causal_conv1d_head_sharded(
                stream[0].astype(compute),
                live,
                kernel.astype(jnp.float32) if _is_lowfloat(kernel.dtype) else kernel,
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
            beta[0].astype(jnp.float32) if _is_lowfloat(beta.dtype) else beta[0],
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
    new_cache_view = cache_view.update_kda_states(
        new_q_conv_state=q_pool,
        new_k_conv_state=k_pool,
        new_v_conv_state=v_pool,
        new_recurrent_state=recurrent_pool,
    )
    return out.astype(jnp.float32)[None], new_cache_view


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

    def per_row(x):
        return None if x is None else jnp.asarray(x, dtype=jnp.int32).reshape(-1)[:rows]

    op = OperationRegistry.create("ragged_kda", metadata)
    if not isinstance(op, RaggedKDAOp):
        raise TypeError(f"'ragged_kda' resolved to {type(op).__name__}, expected a RaggedKDAOp")
    with jax.named_scope("easydel-kda-verify-rows"):
        qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
        seq_len = int(query.shape[1])
        num_heads = int(beta.shape[-1])
        head_k = int(query.shape[-1]) // num_heads
        head_v = int(value.shape[-1]) // num_heads
        lens = qsl[1:] - qsl[:-1]
        has_prefix = jnp.asarray(context_lens, dtype=jnp.int32)[:rows] > lens
        kernels = tuple(w.astype(jnp.float32) if _is_lowfloat(w.dtype) else w for w in conv_kernels)
        out, q_pool, k_pool, v_pool, recurrent_pool = op(
            query[0].reshape(seq_len, num_heads, head_k),
            key[0].reshape(seq_len, num_heads, head_k),
            value[0].reshape(seq_len, num_heads, head_v),
            beta[0].astype(jnp.float32) if _is_lowfloat(beta.dtype) else beta[0],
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
    new_cache_view = cache_view.update_kda_states(
        new_q_conv_state=q_pool,
        new_k_conv_state=k_pool,
        new_v_conv_state=v_pool,
        new_recurrent_state=recurrent_pool,
    )
    return out.astype(jnp.float32)[None], new_cache_view


__all__ = ("RaggedKDAOp", "kda_ragged_rows_forward", "kda_verify_rows_forward")
