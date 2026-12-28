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
"""Decode-only eSurge KDA drivers and adapters for ``ragged_kda_decode`` / ``ragged_kda_conv_decode``."""

from __future__ import annotations

import typing as tp
from collections.abc import Callable

import jax
import jax.numpy as jnp
from ejkernel.callib import has_tilelang_ffi_support  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    ragged_kda_conv_decode_head_sharded,
    ragged_kda_conv_decode_tilelang_unsupported_reason,
    ragged_kda_conv_decode_triton_unsupported_reason,
    ragged_kda_conv_decode_unsupported_reason,
    ragged_kda_decode_head_sharded,
)
from jax import lax
from jaxtyping import Array, Float

from easydel.caching import KDACacheView
from easydel.infra.sharding import inference_mode_single_token_rows
from easydel.utils.helpers import check_bool_flag

from .._operation_impl import OperationImpl, OperationRegistry
from .._operation_meta import OperationMetadata
from ..requirements import CacheType
from .ragged_kda import (
    _KDA_METADATA,
    _conv_compute_dtype,
    _is_lowfloat,
    _resolve_kda_head_axis,
    _validate_kda_rows,
    kda_ragged_rows_forward,
)

LEAF_NAMES = ("q_conv_state", "k_conv_state", "v_conv_state", "recurrent_state")
_head_axis = _resolve_kda_head_axis
_CONV_SELECT_MAX_ENTRIES = 32


@OperationRegistry.register
class RaggedKDADecodeOp(OperationImpl):
    """One per-channel-decay KDA decode token per row over a recurrent-state pool."""

    impl_name = "ragged_kda_decode"
    required_metadata = _KDA_METADATA
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = KDACacheView

    def resolve_head_axis(self, num_heads: int, num_tokens: int) -> str | tuple[str, ...] | None:
        return _resolve_kda_head_axis(self.get_impl_metadata(), num_heads, num_tokens)

    def _run(
        self,
        query: Array,
        key: Array,
        value: Array,
        beta: Array,
        decay: Array,
        recurrent_state: Array,
        state_indices: Array | None,
        valid: Array,
        has_initial_state: Array | None,
        *,
        num_tokens: int | None,
        use_qk_l2norm: bool,
        platform: str | None,
        head_axis: str | tuple[str, ...] | None = None,
    ) -> tuple[Array, Array]:
        metadata = self.get_impl_metadata()
        tokens = int(query.shape[0]) if num_tokens is None else int(num_tokens)
        return ragged_kda_decode_head_sharded(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            state_indices,
            valid,
            has_initial_state,
            mesh=metadata.mesh,
            head_axis=self.resolve_head_axis(int(query.shape[1]), tokens) if head_axis is None else head_axis,
            use_qk_l2norm=bool(use_qk_l2norm),
            platform=platform,
            cfg=metadata.get_operation_config("ragged_kda_decode"),
        )

    @jax.named_scope("easydel-ragged-kda-decode")
    def forward_native(
        self,
        query: Float[Array, "num_rows num_heads head_dim"],
        key: Float[Array, "num_rows num_heads head_dim"],
        value: Float[Array, "num_rows num_heads v_dim"],
        beta: Float[Array, "num_rows num_heads"],
        decay: Float[Array, "num_rows num_heads head_dim"],
        recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
        state_indices: Array | None,
        valid: Array,
        has_initial_state: Array | None = None,
        *,
        num_tokens: int | None = None,
        use_qk_l2norm: bool = True,
        head_axis: str | tuple[str, ...] | None = None,
    ) -> tuple[Float[Array, "num_rows num_heads v_dim"], Float[Array, "num_slots num_heads head_dim v_dim"]]:
        return self._run(
            query,
            key,
            value,
            beta,
            decay,
            recurrent_state,
            state_indices,
            valid,
            has_initial_state,
            num_tokens=num_tokens,
            use_qk_l2norm=use_qk_l2norm,
            platform="xla",
            head_axis=head_axis,
        )

    @jax.named_scope("easydel-ragged-kda-decode")
    def forward_tpu(self, *args, **kwargs) -> tuple[Array, Array]:
        num_tokens = kwargs.pop("num_tokens", None)
        use_qk_l2norm = kwargs.pop("use_qk_l2norm", True)
        return self._run(*args, **kwargs, num_tokens=num_tokens, use_qk_l2norm=use_qk_l2norm, platform=None)

    @jax.named_scope("easydel-ragged-kda-decode")
    def forward_gpu(self, *args, **kwargs) -> tuple[Array, Array]:
        num_tokens = kwargs.pop("num_tokens", None)
        use_qk_l2norm = kwargs.pop("use_qk_l2norm", True)
        return self._run(*args, **kwargs, num_tokens=num_tokens, use_qk_l2norm=use_qk_l2norm, platform=None)


@OperationRegistry.register
class RaggedKDAConvDecodeOp(OperationImpl):
    """Fused KDA decode step of one token per row (causal convs + recurrence) over in-place pools."""

    impl_name = "ragged_kda_conv_decode"
    required_metadata = _KDA_METADATA
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = KDACacheView

    def resolve_head_axis(self, num_heads: int, num_tokens: int) -> str | tuple[str, ...] | None:
        return _resolve_kda_head_axis(self.get_impl_metadata(), num_heads, num_tokens)

    def fused_kernel_unsupported_reason(
        self,
        query: tp.Any,
        key: tp.Any,
        value: tp.Any,
        beta: tp.Any,
        decay: tp.Any,
        conv_weights: tuple[tp.Any, ...],
        conv_pools: tuple[tp.Any, ...],
        recurrent_state: tp.Any,
        *,
        conv_dtype: jnp.dtype,
        head_axis: str | tuple[str, ...] | None,
    ) -> str | None:
        """Why this call would not run the fused Pallas TPU kernel, or ``None`` when it would."""
        metadata = self.get_impl_metadata()
        backend = getattr(metadata.backend, "value", metadata.backend)
        if backend not in ("tpu", "gpu"):
            return f"backend {backend} is not TPU or GPU"
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            return "FORCE_NATIVE_RUNTIME selects the native path"
        cfg = metadata.get_operation_config("ragged_kda_conv_decode")
        if cfg is not None and getattr(cfg, "platform", "auto") == "xla":
            return "the operation config selects the XLA platform"
        if not all(isinstance(leaf, jax.Array) for leaf in (*conv_pools, recurrent_state)):
            return "implicit (quantized) pool leaves"
        if backend == "gpu":
            cfg_platform = (
                str(getattr(getattr(cfg, "platform", None), "value", getattr(cfg, "platform", "auto"))).strip().lower()
                if cfg is not None
                else "auto"
            )
            meta_raw = getattr(metadata, "platform", None)
            meta_platform = str(getattr(meta_raw, "value", meta_raw)).strip().lower() if meta_raw is not None else "auto"
            effective_platform = cfg_platform if cfg_platform not in ("", "auto", "jax", "none") else meta_platform
            if effective_platform != "triton" and has_tilelang_ffi_support():
                return ragged_kda_conv_decode_tilelang_unsupported_reason(
                    query,
                    key,
                    value,
                    beta,
                    decay,
                    conv_weights,
                    conv_pools,
                    recurrent_state,
                    conv_dtype=conv_dtype,
                    mesh=metadata.mesh,
                    head_axis=head_axis,
                )
            return ragged_kda_conv_decode_triton_unsupported_reason(
                query,
                key,
                value,
                beta,
                decay,
                conv_weights,
                conv_pools,
                recurrent_state,
                conv_dtype=conv_dtype,
                mesh=metadata.mesh,
                head_axis=head_axis,
            )
        return ragged_kda_conv_decode_unsupported_reason(
            query,
            key,
            value,
            beta,
            decay,
            conv_weights,
            conv_pools,
            recurrent_state,
            conv_dtype=conv_dtype,
            mesh=metadata.mesh,
            head_axis=head_axis,
            cfg=cfg,
        )

    def _run(self, *arrays, conv_dtype, use_qk_l2norm, platform, head_axis):
        metadata = self.get_impl_metadata()
        if head_axis is None:
            head_axis = self.resolve_head_axis(int(arrays[3].shape[-1]), int(arrays[0].shape[0]))
        return ragged_kda_conv_decode_head_sharded(
            *arrays,
            mesh=metadata.mesh,
            head_axis=head_axis,
            conv_dtype=conv_dtype,
            use_qk_l2norm=bool(use_qk_l2norm),
            platform=platform,
            cfg=metadata.get_operation_config("ragged_kda_conv_decode"),
        )

    @jax.named_scope("easydel-ragged-kda-conv-decode")
    def forward_native(
        self,
        query: Float[Array, "num_tokens key_dim"],
        key: Float[Array, "num_tokens key_dim"],
        value: Float[Array, "num_tokens value_dim"],
        beta: Float[Array, "num_tokens num_heads"],
        decay: Float[Array, "num_tokens num_heads head_dim"],
        conv_weights: tuple[Array, Array, Array],
        conv_pools: tuple[Array, Array, Array],
        recurrent_state: Float[Array, "num_slots num_heads head_dim v_dim"],
        token_slots: Array,
        token_init: Array,
        *,
        conv_dtype: jnp.dtype = jnp.bfloat16,
        use_qk_l2norm: bool = True,
        head_axis: str | tuple[str, ...] | None = None,
    ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        return self._run(
            query,
            key,
            value,
            beta,
            decay,
            tuple(conv_weights),
            tuple(conv_pools),
            recurrent_state,
            token_slots,
            token_init,
            conv_dtype=conv_dtype,
            use_qk_l2norm=use_qk_l2norm,
            platform="xla",
            head_axis=head_axis,
        )

    @jax.named_scope("easydel-ragged-kda-conv-decode")
    def forward_tpu(self, *args, **kwargs) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        conv_dtype = kwargs.pop("conv_dtype", jnp.bfloat16)
        use_qk_l2norm = kwargs.pop("use_qk_l2norm", True)
        head_axis = kwargs.pop("head_axis", None)
        return self._run(
            *args, **kwargs, conv_dtype=conv_dtype, use_qk_l2norm=use_qk_l2norm, platform=None, head_axis=head_axis
        )

    @jax.named_scope("easydel-ragged-kda-conv-decode")
    def forward_gpu(self, *args, **kwargs) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        conv_dtype = kwargs.pop("conv_dtype", jnp.bfloat16)
        use_qk_l2norm = kwargs.pop("use_qk_l2norm", True)
        head_axis = kwargs.pop("head_axis", None)
        return self._run(
            *args, **kwargs, conv_dtype=conv_dtype, use_qk_l2norm=use_qk_l2norm, platform=None, head_axis=head_axis
        )


def _fused_decode_plan(
    query: Array,
    key: Array,
    value: Array,
    beta: Array,
    decay: Array,
    conv_kernels: tuple[Array, Array, Array],
    cache_view: KDACacheView,
    metadata: OperationMetadata,
    conv_dtype: jnp.dtype,
    head_axis: str | tuple[str, ...] | None,
) -> tuple[RaggedKDAConvDecodeOp, str | tuple[str, ...] | None, bool]:
    """Resolve the fused ``ragged_kda_conv_decode`` operation for one decode call."""
    fused = OperationRegistry.create("ragged_kda_conv_decode", metadata)
    if not isinstance(fused, RaggedKDAConvDecodeOp):
        raise TypeError(f"'ragged_kda_conv_decode' resolved to {type(fused).__name__}, expected a RaggedKDAConvDecodeOp")
    fused_head_axis = (
        fused.resolve_head_axis(int(beta.shape[-1]), int(query.shape[1])) if head_axis is None else head_axis
    )
    reason = fused.fused_kernel_unsupported_reason(
        *(jax.ShapeDtypeStruct(x.shape[1:], x.dtype) for x in (query, key, value, beta, decay)),
        tuple(conv_kernels),
        (cache_view.q_conv_state, cache_view.k_conv_state, cache_view.v_conv_state),
        cache_view.recurrent_state,
        conv_dtype=conv_dtype,
        head_axis=fused_head_axis,
    )
    return fused, fused_head_axis, reason is None


def kda_decode_rows_forward(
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
    state_indices: Array | None = None,
    head_axis: str | tuple[str, ...] | None = None,
    rows_are_tokens: bool = False,
    fused_decode: bool = False,
) -> tuple[Float[Array, "1 seq_len num_heads d_state"], KDACacheView]:
    """Advance KDA state for an eSurge step in which every row has at most one token."""
    rows, num_slots, state_indices = _validate_kda_rows(
        "kda_decode_rows_forward", query_start_loc, cache_view, state_indices
    )
    if state_indices is None and int(query.shape[1]) < rows:
        state_indices = jnp.arange(rows, dtype=jnp.int32)
    op = OperationRegistry.create("ragged_kda_decode", metadata)
    if not isinstance(op, RaggedKDADecodeOp):
        raise TypeError(f"'ragged_kda_decode' resolved to {type(op).__name__}, expected a RaggedKDADecodeOp")
    if rows_are_tokens and int(query.shape[1]) != rows:
        raise ValueError(
            f"kda_decode_rows_forward: rows_are_tokens needs one stream position per row, got {int(query.shape[1])} "
            f"positions for {rows} rows"
        )
    use_fused = False
    if fused_decode:
        fused, fused_head_axis, use_fused = _fused_decode_plan(
            query, key, value, beta, decay, conv_kernels, cache_view, metadata, conv_dtype, head_axis
        )
        conv_pools = (cache_view.q_conv_state, cache_view.k_conv_state, cache_view.v_conv_state)

    with jax.named_scope("easydel-kda-decode-rows"):
        f32 = jnp.float32
        qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
        seq_len = int(query.shape[1])
        num_heads = int(beta.shape[-1])
        head_k = int(query.shape[-1]) // num_heads
        head_v = int(value.shape[-1]) // num_heads
        lens = qsl[1:] - qsl[:-1]
        has_prefix = (lens <= 1) if context_lens is None else (jnp.asarray(context_lens, dtype=jnp.int32)[:rows] > lens)
        fresh = (lens > 0) & jnp.logical_not(has_prefix)
        advance = lens == 1
        if state_indices is not None:
            advance = advance & (state_indices >= 0) & (state_indices < num_slots)
            read_slots = jnp.clip(state_indices, 0, num_slots - 1)
            write_slots = jnp.where(advance, state_indices, num_slots)
        tok = jnp.clip(qsl[:-1], 0, seq_len - 1)
        if use_fused:
            row_slots = jnp.arange(rows, dtype=jnp.int32) if state_indices is None else state_indices
            dest = jnp.where(advance, tok, seq_len)
            token_slots = jnp.full((seq_len,), -1, jnp.int32).at[dest].set(row_slots, mode="drop")
            token_init = jnp.zeros((seq_len,), jnp.bool_).at[dest].set(jnp.logical_not(fresh), mode="drop")
            out, (q_pool, k_pool, v_pool, recurrent_pool) = fused(
                query[0],
                key[0],
                value[0],
                beta[0],
                decay[0],
                tuple(conv_kernels),
                conv_pools,
                cache_view.recurrent_state,
                token_slots,
                token_init,
                conv_dtype=conv_dtype,
                head_axis=fused_head_axis,
            )
            return out.astype(f32)[None], cache_view.update_kda_states(
                new_q_conv_state=q_pool,
                new_k_conv_state=k_pool,
                new_v_conv_state=v_pool,
                new_recurrent_state=recurrent_pool,
            )

        token_major = state_indices is not None and seq_len < rows
        entry_slots = state_indices
        if token_major:
            pos = jnp.arange(seq_len, dtype=jnp.int32)
            owner = (qsl[None, :-1] == pos[:, None]) & (lens > 0)[None, :]
            fields = jnp.stack([fresh.astype(jnp.int32), advance.astype(jnp.int32), state_indices, read_slots], axis=-1)
            per_entry = jnp.sum(jnp.where(owner[:, :, None], fields[None], 0), axis=1)
            owns = jnp.any(owner, axis=1)
            fresh = (per_entry[:, 0] != 0) & owns
            advance = (per_entry[:, 1] != 0) & owns
            entry_slots = jnp.where(owns, per_entry[:, 2], num_slots)
            read_slots = jnp.where(owns, per_entry[:, 3], 0)
            write_slots = jnp.where(advance, entry_slots, num_slots)
        entries = seq_len if token_major else rows
        direct = token_major or rows_are_tokens

        def take(stream_rows):
            return stream_rows if direct else stream_rows[tok]

        def causal_conv(stream: Array, kernel: Array, pool_leaf: Array) -> tuple[Array, Array]:
            compute = _conv_compute_dtype(stream.dtype, pool_leaf.dtype)
            held = pool_leaf[:rows] if state_indices is None else pool_leaf[read_slots]
            window = jnp.where(fresh[:, None, None], jnp.zeros((), compute), held.astype(compute))
            x = take(stream[0]).astype(compute)
            if window.shape[0] <= _CONV_SELECT_MAX_ENTRIES:
                last_tap = lax.broadcasted_iota(jnp.int32, window.shape, 2) == window.shape[-1] - 1
                new_window = jnp.where(last_tap, x[:, :, None], jnp.roll(window, -1, axis=-1))
            else:
                new_window = jnp.concatenate([window[:, :, 1:], x[:, :, None]], axis=-1)
            mixed = jnp.sum(new_window.astype(f32) * kernel.astype(f32)[None], axis=-1)
            out = jax.nn.silu(mixed).astype(compute).astype(conv_dtype)
            new_window = new_window.astype(pool_leaf.dtype)
            if state_indices is not None:
                return out, pool_leaf.at[write_slots].set(new_window, mode="drop")
            kept = jnp.where(advance[:, None, None], new_window, held)
            if pool_leaf.shape[0] == rows:
                return out, kept
            return out, lax.dynamic_update_slice_in_dim(pool_leaf, kept, 0, axis=0)

        q_conv, q_pool = causal_conv(query, conv_kernels[0], cache_view.q_conv_state)
        k_conv, k_pool = causal_conv(key, conv_kernels[1], cache_view.k_conv_state)
        v_conv, v_pool = causal_conv(value, conv_kernels[2], cache_view.v_conv_state)
        row_beta = take(beta[0])
        row_out, recurrent_pool = op(
            q_conv.reshape(entries, num_heads, head_k),
            k_conv.reshape(entries, num_heads, head_k),
            v_conv.reshape(entries, num_heads, head_v),
            row_beta.astype(f32) if _is_lowfloat(row_beta.dtype) else row_beta,
            take(decay[0]),
            cache_view.recurrent_state,
            entry_slots,
            advance,
            jnp.logical_not(fresh),
            num_tokens=seq_len,
            head_axis=head_axis,
        )
        if direct:
            out = jnp.where(advance[:, None, None], row_out.astype(f32), jnp.zeros((), f32))
        else:
            out = jnp.zeros((seq_len, num_heads, head_v), f32)
            out = out.at[jnp.where(advance, tok, seq_len)].set(row_out.astype(f32), mode="drop")
    return out[None], cache_view.update_kda_states(
        new_q_conv_state=q_pool,
        new_k_conv_state=k_pool,
        new_v_conv_state=v_pool,
        new_recurrent_state=recurrent_pool,
    )


def kda_rows_forward(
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
    flat_forward: Callable[..., tuple[Array, KDACacheView]] = kda_ragged_rows_forward,
    head_axis: str | tuple[str, ...] | None = None,
    fused_decode: bool = False,
) -> tuple[Float[Array, "1 seq_len num_heads d_state"], KDACacheView]:
    """eSurge KDA serving driver: ``kda_decode_rows_forward`` on decode-only steps, else ``flat_forward``."""
    common = dict(
        query=query,
        key=key,
        value=value,
        beta=beta,
        decay=decay,
        conv_kernels=conv_kernels,
        query_start_loc=query_start_loc,
        context_lens=context_lens,
        metadata=metadata,
        conv_dtype=conv_dtype,
        state_indices=state_indices,
    )
    if head_axis is not None:
        common["head_axis"] = head_axis
    flat_kwargs = dict(chunk_size=chunk_size, decay_lower_bound=decay_lower_bound, precision=precision)
    leaves = tuple(getattr(cache_view, name) for name in LEAF_NAMES)
    rows = int(query_start_loc.shape[-1]) - 1
    eligible = query_start_loc.ndim == 1 and all(isinstance(leaf, jax.Array) for leaf in leaves)
    seq_len = int(query.shape[1])
    fused_kw = {"fused_decode": True} if fused_decode else {}
    if eligible and inference_mode_single_token_rows():
        if state_indices is not None or seq_len > rows:
            return kda_decode_rows_forward(cache_view=cache_view, **common, **fused_kw)
        if (
            fused_decode
            and _fused_decode_plan(
                query, key, value, beta, decay, conv_kernels, cache_view, metadata, conv_dtype, head_axis
            )[2]
        ):
            return kda_decode_rows_forward(cache_view=cache_view, **common, **fused_kw)
        return _leading_rows_or_decode(cache_view, common, query_start_loc, context_lens, seq_len, leaves, **fused_kw)
    if not eligible or seq_len > rows:
        return flat_forward(cache_view=cache_view, **common, **flat_kwargs)
    qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
    decode_only = jnp.all(qsl[1:] - qsl[:-1] <= 1)
    branches = [
        _pool_branch(flat_forward, cache_view, common, **flat_kwargs),
        _pool_branch(kda_decode_rows_forward, cache_view, common, **fused_kw),
    ]
    index = decode_only.astype(jnp.int32)
    if state_indices is None:
        prefix, head = _leading_rows(common, query_start_loc, context_lens, seq_len)
        branches.append(_pool_branch(kda_decode_rows_forward, cache_view, head, rows_are_tokens=True, **fused_kw))
        index = jnp.where(prefix, 2, index)
    out, new_leaves = lax.switch(index, branches, leaves)
    return out, cache_view.update_kda_states(*new_leaves)


def _pool_branch(forward: Callable[..., tuple[Array, KDACacheView]], cache_view: KDACacheView, args: dict, **extra):
    def run(pool_leaves):
        out, new_view = forward(cache_view=cache_view.update_kda_states(*pool_leaves), **args, **extra)
        return out, tuple(getattr(new_view, name) for name in LEAF_NAMES)

    return run


def _leading_rows(common: dict, query_start_loc: Array, context_lens: Array | None, seq_len: int):
    qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
    pos = jnp.arange(seq_len + 1, dtype=jnp.int32)
    prefix = jnp.all(qsl[: seq_len + 1] == jnp.minimum(pos, qsl[-1]))
    head = dict(common, query_start_loc=query_start_loc[: seq_len + 1])
    if context_lens is not None:
        head["context_lens"] = jnp.asarray(context_lens)[:seq_len]
    return prefix, head


def _leading_rows_or_decode(
    cache_view: KDACacheView,
    common: dict,
    query_start_loc: Array,
    context_lens: Array | None,
    seq_len: int,
    leaves: tuple[Array, ...],
    *,
    fused_decode: bool = False,
) -> tuple[Array, KDACacheView]:
    prefix, head = _leading_rows(common, query_start_loc, context_lens, seq_len)
    extra = {"fused_decode": True} if fused_decode else {}
    out, new_leaves = lax.cond(
        prefix,
        _pool_branch(kda_decode_rows_forward, cache_view, head, rows_are_tokens=True, **extra),
        _pool_branch(kda_decode_rows_forward, cache_view, common, **extra),
        leaves,
    )
    return out, cache_view.update_kda_states(*new_leaves)


__all__ = ("RaggedKDAConvDecodeOp", "RaggedKDADecodeOp", "kda_decode_rows_forward", "kda_rows_forward")
