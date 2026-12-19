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

# ruff: noqa: F821

"""Generic drafter interface and JAX-pure draft-then-verify primitives for speculative decoding."""

from __future__ import annotations

import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from ejkernel.types import MaskInfo
from jaxtyping import Array, Float, Int
from spectrax import common_types

from easydel.caching import TransformerCache, TransformerCacheConfig, TransformerMetadata
from easydel.infra.spec_decode import SpecDecodeBase, register_drafter
from easydel.utils.graph_jit import module_jit
from easydel.utils.inference_mode import set_inference_mode


@dataclass(frozen=True)
class DraftStep:
    """One step of drafter output."""

    token_ids: Int[Array, "batch"]
    log_probs: Float[Array, "batch"] | None = None
    full_log_probs: Float[Array, "batch vocab"] | None = None
    hidden_states: Float[Array, "batch seq hidden"] | None = None


def _ensure_aux_buffers(base, incoming):
    """Materialize ``segment_ids`` / ``auxiliary_state`` on ``base`` when ``incoming`` carries them."""
    segment_ids = base.segment_ids
    if incoming.segment_ids is not None and segment_ids is None:
        width = base.key.shape[1]
        segment_ids = jnp.where(jnp.arange(width)[None, :] < base.indexes[:, None], 0, -1).astype(
            incoming.segment_ids.dtype
        )
    auxiliary_state = base.auxiliary_state
    if incoming.auxiliary_state is not None and auxiliary_state is None:
        auxiliary_state = jnp.zeros(
            (*base.key.shape[:2], incoming.auxiliary_state.shape[-1]), dtype=incoming.auxiliary_state.dtype
        )
    return segment_ids, auxiliary_state


def _slice_view_row(view, row):
    """Slice a batch-N cache view down to a batch-1 view at ``row``."""
    return view.replace(
        key=jax.lax.dynamic_slice_in_dim(view.key, row, 1, axis=0),
        value=jax.lax.dynamic_slice_in_dim(view.value, row, 1, axis=0),
        indexes=jax.lax.dynamic_slice_in_dim(view.indexes, row, 1, axis=0),
        starts=jax.lax.dynamic_slice_in_dim(view.starts, row, 1, axis=0),
        segment_ids=(
            None if view.segment_ids is None else jax.lax.dynamic_slice_in_dim(view.segment_ids, row, 1, axis=0)
        ),
        auxiliary_state=(
            None if view.auxiliary_state is None else jax.lax.dynamic_slice_in_dim(view.auxiliary_state, row, 1, axis=0)
        ),
    )


def _scatter_view_row(full, updated, row):
    """Write a batch-1 updated view back into ``row`` of the pool view."""
    segment_ids, auxiliary_state = _ensure_aux_buffers(full, updated)
    if updated.segment_ids is not None:
        segment_ids = jax.lax.dynamic_update_slice_in_dim(segment_ids, updated.segment_ids, row, axis=0)
    if updated.auxiliary_state is not None:
        auxiliary_state = jax.lax.dynamic_update_slice_in_dim(auxiliary_state, updated.auxiliary_state, row, axis=0)
    return full.replace(
        key=jax.lax.dynamic_update_slice_in_dim(full.key, updated.key, row, axis=0),
        value=jax.lax.dynamic_update_slice_in_dim(full.value, updated.value, row, axis=0),
        indexes=jax.lax.dynamic_update_slice_in_dim(full.indexes, updated.indexes, row, axis=0),
        starts=jax.lax.dynamic_update_slice_in_dim(full.starts, updated.starts, row, axis=0),
        segment_ids=segment_ids,
        auxiliary_state=auxiliary_state,
    )


def _rollback_cache_views(cache: TransformerCache, committed: jax.Array, collected_mask: jax.Array):
    """Roll collected rows' write index back to ``committed`` and save pre-forward indices/starts."""
    committed = committed.astype(jnp.int32)
    rolled_views: list = []
    orig_indexes: list = []
    orig_starts: list = []
    for v in cache.views:
        if v is None:
            rolled_views.append(None)
            orig_indexes.append(None)
            orig_starts.append(None)
            continue
        orig_indexes.append(v.indexes)
        orig_starts.append(v.starts)
        idx = v.indexes.astype(jnp.int32)
        rolled = jnp.where(collected_mask, jnp.minimum(idx, committed), idx)
        rolled_views.append(v.replace(indexes=rolled.astype(v.indexes.dtype)))
    return TransformerCache(views=rolled_views), orig_indexes, orig_starts


def _restore_cache_views(cache: TransformerCache, orig_indexes: list, orig_starts: list, collected_mask: jax.Array):
    """Keep advanced write indices/starts on collected rows and restore non-collected rows."""
    fixed_views = []
    for v, orig_idx, orig_st in zip(cache.views, orig_indexes, orig_starts, strict=False):
        if v is None:
            fixed_views.append(None)
            continue
        fixed_idx = jnp.where(collected_mask, v.indexes.astype(jnp.int32), orig_idx.astype(jnp.int32))
        v2 = v.replace(indexes=fixed_idx.astype(v.indexes.dtype))
        if orig_st is not None:
            mask_st = collected_mask.reshape((-1,) + (1,) * (v.starts.ndim - 1))
            v2 = v2.replace(starts=jnp.where(mask_st, v.starts, orig_st))
        fixed_views.append(v2)
    return TransformerCache(views=fixed_views)


DEFAULT_DRAFT_WINDOW_MIN = 256


def _windowable(view: typing.Any) -> bool:
    """Return whether a batched draft pass may slice leading slots of ``view``."""
    return (
        view is not None
        and isinstance(view.key, jax.Array)
        and isinstance(view.value, jax.Array)
        and getattr(view, "masking_details", None) is None
    )


def _cache_capacity(cache: TransformerCache | None) -> int | None:
    """Return widest per-row slot count across windowable views of ``cache``, or ``None``."""
    if cache is None:
        return None
    widths = [int(view.key.shape[1]) for view in cache.views if _windowable(view)]
    return max(widths) if widths else None


def _draft_window_widths(capacity: int, minimum: int) -> tuple[int, ...]:
    """Return ascending power-of-two cache window widths up to ``capacity``."""
    capacity = int(capacity)
    width = max(1, int(minimum))
    widths: list[int] = []
    while width < capacity:
        widths.append(width)
        width *= 2
    widths.append(capacity)
    return tuple(widths)


def _window_cache(cache: TransformerCache | None, width: int | None) -> TransformerCache | None:
    """Slice windowable views of ``cache`` to their leading ``width`` slots."""
    if cache is None or width is None:
        return cache
    width = int(width)
    views: list[typing.Any] = []
    for view in cache.views:
        if not _windowable(view) or int(view.key.shape[1]) <= width:
            views.append(view)
            continue
        views.append(
            view.replace(
                key=view.key[:, :width],
                value=view.value[:, :width],
                segment_ids=None if view.segment_ids is None else view.segment_ids[:, :width],
                auxiliary_state=None if view.auxiliary_state is None else view.auxiliary_state[:, :width],
            )
        )
    return TransformerCache(views=views)


def _unwindow_cache(full: TransformerCache | None, windowed: TransformerCache | None) -> TransformerCache | None:
    """Write a windowed cache back into the leading slots of donated ``full``."""
    if full is None or windowed is None:
        return windowed

    def put(dst: jax.Array, src: jax.Array) -> jax.Array:
        return jax.lax.dynamic_update_slice_in_dim(dst, src.astype(dst.dtype), 0, axis=1)

    views: list[typing.Any] = []
    for base, win in zip(full.views, windowed.views, strict=True):
        if base is None or win is None or base.key is None or int(win.key.shape[1]) == int(base.key.shape[1]):
            views.append(win)
            continue
        segment_ids, auxiliary_state = _ensure_aux_buffers(base, win)
        if win.segment_ids is not None:
            segment_ids = put(segment_ids, win.segment_ids)
        if win.auxiliary_state is not None:
            auxiliary_state = put(auxiliary_state, win.auxiliary_state)
        views.append(
            win.replace(
                key=put(base.key, win.key),
                value=put(base.value, win.value),
                segment_ids=segment_ids,
                auxiliary_state=auxiliary_state,
            )
        )
    return TransformerCache(views=views)


def _host_vector(x: typing.Any, dtype: typing.Any) -> np.ndarray | None:
    """Return ``x`` as a flat host array, or ``None`` if it is a device array."""
    return None if isinstance(x, jax.Array) else np.asarray(x, dtype=dtype).reshape(-1)


def _device_column(x: typing.Any) -> jax.Array:
    """Convert ``x`` to an ``(N, 1)`` int32 device array without unnecessary device casts."""
    if isinstance(x, jax.Array):
        return x.astype(jnp.int32).reshape(-1, 1)
    return jax.device_put(np.asarray(x, dtype=np.int32).reshape(-1, 1))


def _device_vector(x: typing.Any, dtype: typing.Any) -> jax.Array:
    """Convert ``x`` to a flat device array of ``dtype``."""
    if isinstance(x, jax.Array):
        return x.astype(dtype).reshape(-1)
    return jax.device_put(np.asarray(x, dtype=dtype).reshape(-1))


def _named_sharding(leaf: typing.Any) -> jax.sharding.NamedSharding | None:
    sharding = getattr(leaf, "sharding", None) if isinstance(leaf, jax.Array) else None
    return sharding if isinstance(sharding, jax.sharding.NamedSharding) else None


def _place_cache(cache: TransformerCache | None) -> TransformerCache | None:
    """Commit every unplaced array leaf of ``cache`` to a replicated ``NamedSharding`` over its mesh."""
    if cache is None:
        return None
    mesh = next((s.mesh for s in map(_named_sharding, jax.tree.leaves(cache)) if s is not None), None)
    if mesh is None:
        return cache
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def place(leaf: typing.Any) -> typing.Any:
        if not isinstance(leaf, jax.Array) or _named_sharding(leaf) is not None or not leaf.is_fully_addressable:
            return leaf
        host = np.asarray(jax.device_get(leaf))
        return jax.make_array_from_callback(host.shape, replicated, lambda index: host[index])

    return jax.tree.map(place, cache)


def _cache_out_shardings(cache: TransformerCache | None, num_outputs: int) -> tuple | None:
    """Return ``out_shardings`` replicating ``num_outputs`` leading arrays and preserving ``cache`` shardings."""
    if cache is None:
        return None
    leaves = jax.tree.leaves(cache)
    shardings = [_named_sharding(leaf) for leaf in leaves]
    if not leaves or any(sharding is None for sharding in shardings):
        return None
    replicated = jax.sharding.NamedSharding(shardings[0].mesh, jax.sharding.PartitionSpec())
    return (*([replicated] * int(num_outputs)), jax.tree.map(_named_sharding, cache))


def _restore_cache_placement(
    new_cache: TransformerCache | None, old_cache: TransformerCache | None
) -> TransformerCache | None:
    """Restore ``new_cache`` leaves onto the exact shardings of ``old_cache``."""
    if new_cache is None or old_cache is None:
        return new_cache
    return jax.tree.map(
        lambda new, old: jax.device_put(new, old.sharding) if isinstance(new, jax.Array) else new,
        new_cache,
        old_cache,
    )


def _select_draft_widths(capacity: int | None, reach: typing.Any) -> tuple[int | None, ...]:
    """Select the narrowest draft cache width holding ``reach`` (or all widths on an all-idle warmup call)."""
    if capacity is None or reach is None:
        return (None,)
    widths = _draft_window_widths(int(capacity), DEFAULT_DRAFT_WINDOW_MIN)
    as_arg = tuple(None if width >= int(capacity) else width for width in widths)
    reach = np.asarray(reach).reshape(-1)
    if reach.size == 0:
        return as_arg
    need = int(reach.max())
    for width, arg in zip(widths, as_arg, strict=True):
        if need <= width:
            return (arg,)
    return (None,)


def _array_signature(arr: typing.Any) -> tuple | str | None:
    """Return compact ``(shape, dtype)`` signature of an optional array for compile keys."""
    if arr is None:
        return None
    shape, dtype = getattr(arr, "shape", None), getattr(arr, "dtype", None)
    return (
        (tuple(int(s) for s in shape), str(dtype)) if (shape is not None and dtype is not None) else type(arr).__name__
    )


def _constraint_signature(
    logit_bias: typing.Any, allowed_token_ids_mask: typing.Any, bad_words_token_ids: typing.Any
) -> tuple:
    """Return compile-key signature for optional dense sampling constraints."""
    return (
        _array_signature(logit_bias),
        _array_signature(allowed_token_ids_mask),
        _array_signature(bad_words_token_ids),
    )


def _paged_view_signature(cache_view: typing.Any, cache_metadata: typing.Any) -> tuple | None:
    """Return compile-key signature for an optional paged cache view."""
    if cache_view is None:
        return None
    meta = getattr(cache_view, "metadata", None)
    return (
        type(cache_view).__name__,
        int(getattr(meta, "num_pages", 0)),
        int(getattr(meta, "page_size", 0)),
        cache_metadata is not None,
    )


def _get_input_embeddings(model: typing.Any) -> typing.Any:
    """Resolve the token embedding submodule from a target model."""
    return model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else model.model.get_embedding()


def _get_frequencies(model: typing.Any) -> Array | None:
    """Resolve the rotary frequency table from a target model."""
    base_model = getattr(model, "model", None)
    owner = getattr(base_model, "language_model", None)
    return getattr(owner if owner is not None else base_model, "frequencies", None)


def _tied_lm_head_weight_from_parts(
    embed_module: typing.Any,
    tie_embeddings: bool,
    tied_sharding: tuple[typing.Any, typing.Any, typing.Any] | None = None,
) -> Array | None:
    """Return transposed embedding weight for tied LM-head projections, preserving kernel sharding."""
    if not tie_embeddings:
        return None
    w = embed_module.weight.value.T
    if tied_sharding is not None:
        spec, mesh, metadata = tied_sharding
        w = spx.with_sharding_constraint(w, spec, mesh=mesh, metadata=metadata)
    return w


def _project_verify_hidden(
    hidden: jax.Array,
    project_fn: typing.Callable | None,
    embed_module: typing.Any,
    head_module: typing.Any,
    tie_embeddings: bool,
    tied_sharding: tuple[typing.Any, typing.Any, typing.Any] | None,
) -> jax.Array:
    """Project gathered verify hidden states to vocab logits via ``project_fn`` or the shared LM head."""
    if project_fn is not None:
        return project_fn(hidden)
    w = _tied_lm_head_weight_from_parts(embed_module, tie_embeddings, tied_sharding)
    return head_module(hidden, w=w)


def _host_verify_reach(collected_mask, committed_base, draft_counts, fresh_mask, k_live: int) -> np.ndarray | None:
    """Compute host-side per-collected-row cache slot reach, or ``None`` if any input is on device."""
    host = [
        _host_vector(collected_mask, bool),
        _host_vector(committed_base, np.int64),
        _host_vector(draft_counts, np.int64),
        _host_vector(fresh_mask, bool),
    ]
    if not all(h is not None for h in host):
        return None
    collected, base, counts, fresh = host
    return (np.where(fresh, 0, np.maximum(base, 0) + counts) + int(k_live))[collected]


def _finalize_draft_step(
    last_logits: jax.Array,
    *,
    hidden_states: jax.Array | None,
    return_full_log_probs: bool,
    sample: bool,
    rng_key: jax.Array | None,
    raw_full_logits: bool = False,
) -> DraftStep:
    """Select next-token ids and optional log-probs from ``(batch, vocab)`` last-step logits."""
    last = last_logits.astype(jnp.float32)
    if sample:
        if rng_key is None:
            raise ValueError("rng_key required when sample=True")
        token_ids = jax.random.categorical(rng_key, last)
        log_probs = jax.nn.log_softmax(last, axis=-1)
        token_log_probs = jnp.take_along_axis(log_probs, token_ids[:, None], axis=-1).squeeze(-1)
        return DraftStep(token_ids.astype(jnp.int32), token_log_probs, log_probs, hidden_states)
    token_ids = jnp.argmax(last, axis=-1)
    if return_full_log_probs:
        if raw_full_logits:
            return DraftStep(token_ids.astype(jnp.int32), None, last, hidden_states)
        log_probs = jax.nn.log_softmax(last, axis=-1)
        token_log_probs = jnp.take_along_axis(log_probs, token_ids[:, None], axis=-1).squeeze(-1)
        return DraftStep(token_ids.astype(jnp.int32), token_log_probs, log_probs, hidden_states)
    return DraftStep(token_ids.astype(jnp.int32), None, None, hidden_states)


def _advance_paged_cache_metadata(
    cache_metadata: typing.Any,
    cache_view: typing.Any = None,
    collected_mask: jax.Array | None = None,
) -> typing.Any:
    """Advance paged-attention metadata by one decode token between chained MTP draft steps."""
    if cache_metadata is None or not hasattr(cache_metadata, "replace"):
        return cache_metadata

    page_size = int(getattr(getattr(cache_view, "metadata", None), "page_size", 0) or 0)

    def _advance_inner(inner: typing.Any) -> typing.Any:
        if inner is None or not hasattr(inner, "replace"):
            return inner
        changes: dict[str, typing.Any] = {}
        context_lens = getattr(inner, "context_lens", None)
        if context_lens is not None:
            ctx = jnp.asarray(context_lens)
            if collected_mask is not None and ctx.shape == collected_mask.shape:
                delta = collected_mask.astype(ctx.dtype)
            else:
                delta = jnp.where(ctx > 0, jnp.asarray(1, dtype=ctx.dtype), jnp.asarray(0, dtype=ctx.dtype))
            next_ctx = ctx + delta
            pages_tables = getattr(inner, "pages_tables", None)
            if page_size > 0 and pages_tables is not None and getattr(pages_tables, "ndim", 0) >= 2:
                next_ctx = jnp.minimum(next_ctx, jnp.asarray(int(pages_tables.shape[1]) * page_size, dtype=ctx.dtype))
            changes["context_lens"] = next_ctx
        position_ids = getattr(inner, "position_ids", None)
        if position_ids is not None:
            pos_arr = jnp.asarray(position_ids)
            changes["position_ids"] = pos_arr + jnp.asarray(1, dtype=pos_arr.dtype)
        return inner.replace(**changes) if changes else inner

    ragged = getattr(cache_metadata, "ragged", None)
    if ragged is not None:
        return cache_metadata.replace(ragged=_advance_inner(ragged))
    return _advance_inner(cache_metadata)


def _mtp_forward_core(
    mtp: typing.Any,
    next_embeds: Array,
    frequencies: Array | None,
    ids: Array,
    hidden: Array,
    pos: Array | None,
    cache: TransformerCache | None,
    row: jax.Array | None,
    cache_view: typing.Any = None,
    cache_metadata: typing.Any = None,
) -> tuple[Array, TransformerCache | typing.Any | None]:
    """Fuse token embeddings + target hidden states and run the inline MTP layers."""
    h = mtp.fc(jnp.concatenate([mtp.pre_fc_norm_embedding(next_embeds), mtp.pre_fc_norm_hidden(hidden)], axis=-1))
    mask_info = MaskInfo.dynamic_init(mask_info=None, input_ids=None, inputs_embeds=h, attention_mask=None)
    if pos is None:
        batch_size, seq_len = h.shape[:2]
        pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :].repeat(batch_size, axis=0)
    use_paged = cache_view is not None
    views = cache.views if (cache is not None and not use_paged) else None
    new_views = []
    mtp_mode = common_types.MODE_PREFILL if ids.shape[1] > 1 else common_types.MODE_DECODE
    for layer in mtp.layers:
        cv_full = views[layer.layer_idx] if views is not None and layer.layer_idx < len(views) else None
        if use_paged:
            cv_in, step_metadata = cache_view, cache_metadata
        else:
            cv_in = _slice_view_row(cv_full, row) if (cv_full is not None and row is not None) else cv_full
            step_metadata = (
                TransformerMetadata(postpadded=False, starts=cv_in.starts, indexes=cv_in.indexes)
                if cv_in is not None
                else None
            )
        h, _cache_view = layer(h, mask_info, pos, mtp_mode, cv_in, step_metadata, frequencies)
        if not use_paged and cv_full is not None and row is not None:
            _cache_view = _scatter_view_row(cv_full, _cache_view, row)
        new_views.append(_cache_view)
    h = mtp.norm(h)
    if use_paged:
        new_cache = new_views[-1] if new_views else cache_view
    else:
        new_cache = TransformerCache(views=new_views) if cache is not None else None
    return h, new_cache


def _bind_bundle(graphdefs: tuple, mtp_st: spx.State, embed_st: spx.State, head_st: spx.State) -> tuple:
    """Bind ``(mtp, embed, head)`` modules inside a traced function from runtime States."""
    mtp_gd, embed_gd, head_gd = graphdefs
    return spx.bind(mtp_gd, mtp_st), spx.bind(embed_gd, embed_st), spx.bind(head_gd, head_st)


def _mtp_rollout_body(
    bundle: tuple,
    ct: jax.Array,
    ch: jax.Array,
    pos: jax.Array,
    *,
    k_steps: int,
    hidden_dtype: typing.Any,
    n_rows: int,
    cache0: TransformerCache | None,
    committed: jax.Array,
    collected_mask: jax.Array,
    width: int | None,
    use_paged: bool = False,
    paged_view_in: typing.Any = None,
    paged_meta_in: typing.Any = None,
    constraints: tuple[jax.Array | None, jax.Array | None, jax.Array | None] = (None, None, None),
) -> tuple[jax.Array, TransformerCache | None]:
    """Run EAGLE rollback, ``k_steps`` greedy batched MTP forwards, and non-collected cache restore."""
    from easydel.inference.sampling_processors import apply_sampling_constraints

    mtp, embed_module, head_module, freqs, tie_embeddings, tied_sharding = bundle
    lb_in, allow_mask_in, bad_words_in = constraints
    has_cache = cache0 is not None
    orig_indexes: list = []
    orig_starts: list = []
    if has_cache and not use_paged:
        cache, orig_indexes, orig_starts = _rollback_cache_views(_window_cache(cache0, width), committed, collected_mask)
    else:
        cache = cache0

    paged_view, paged_meta = paged_view_in, paged_meta_in
    has_constraints = lb_in is not None or allow_mask_in is not None or bad_words_in is not None
    drafts_cols = []
    for _ in range(int(k_steps)):
        h, step_logits, updated_cache = Qwen3_5MTPDrafter._mtp_forward_compute_parts(
            mtp,
            embed_module,
            head_module,
            freqs,
            tie_embeddings,
            ct,
            ch,
            pos,
            None if use_paged else cache,
            cache_view=paged_view if use_paged else None,
            cache_metadata=paged_meta if use_paged else None,
            tied_lm_head_sharding=tied_sharding,
        )
        if use_paged:
            paged_view = updated_cache
            paged_meta = _advance_paged_cache_metadata(paged_meta, paged_view, collected_mask)
        else:
            cache = updated_cache
        last = (
            apply_sampling_constraints(step_logits[:, -1, :], lb_in, allow_mask_in, bad_words_in)
            if has_constraints
            else step_logits[:, -1, :]
        )
        next_tok = jnp.argmax(last.astype(jnp.float32), axis=-1).astype(jnp.int32)
        drafts_cols.append(next_tok)
        ct, ch, pos = next_tok.reshape(-1, 1), h[:, -1:, :].astype(hidden_dtype), pos + 1

    drafts = jnp.stack(drafts_cols, axis=1) if drafts_cols else jnp.zeros((int(n_rows), 0), dtype=jnp.int32)
    if has_cache and cache is not None and not use_paged:
        cache = _restore_cache_views(cache, orig_indexes, orig_starts, collected_mask)
        cache = _unwindow_cache(cache0, cache)
    return drafts, cache


class DrafterProtocol(typing.Protocol):
    """Interface implemented by speculative-decoding drafters."""

    supports_return_full_log_probs: bool
    supports_prefix_draft: bool
    requires_target_kv_cache: bool
    num_draft_tokens: int

    def reset(self, batch_size: int) -> None: ...
    def reset_request(self, request_id: str | None = None) -> None: ...

    def draft(
        self,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: Float[Array, "batch seq hidden"] | None = None,
        target_kv_cache: typing.Any | None = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        return_full_log_probs: bool = False,
        sample: bool = False,
        rng_key: jax.Array | None = None,
        attention_mask: typing.Any | None = None,
    ) -> DraftStep: ...


def accept_or_reject(
    draft_log_probs: Float[Array, "batch"],
    target_log_probs: Float[Array, "batch"],
    rng_key: jax.Array,
) -> Int[Array, "batch"]:
    """Accept each draft token with probability ``min(1, p_target / p_draft)``, returning int32 ``(0, 1)``."""
    target_lp = jnp.asarray(target_log_probs, dtype=jnp.float32)
    draft_lp = jnp.asarray(draft_log_probs, dtype=jnp.float32)
    target_has_mass = jnp.isfinite(target_lp) & (jnp.exp(target_lp) > 0.0)
    log_ratio = jnp.where(
        target_has_mass,
        jnp.where(
            jnp.isfinite(draft_lp),
            jnp.minimum(target_lp - draft_lp, 0.0),
            jnp.where(draft_lp < 0.0, 0.0, -jnp.inf),
        ),
        -jnp.inf,
    )
    accept_prob = jnp.where(target_has_mass, jnp.exp(log_ratio), 0.0)
    return (jax.random.uniform(rng_key, accept_prob.shape, dtype=jnp.float32) < accept_prob).astype(jnp.int32)


def resample_rejected(
    target_log_probs: Float[Array, "batch vocab"],
    draft_log_probs: Float[Array, "batch vocab"],
    rng_key: jax.Array,
) -> Int[Array, "batch"]:
    """Sample a corrected token from ``norm(max(0, p_target - p_draft))`` (falling back to ``target_log_probs``)."""
    target_lp = jnp.asarray(target_log_probs, dtype=jnp.float32)
    draft_lp = jnp.asarray(draft_log_probs, dtype=jnp.float32)
    p_target = jnp.where(jnp.isfinite(target_lp), jnp.exp(target_lp), 0.0)
    p_draft = jnp.where(jnp.isfinite(draft_lp), jnp.exp(draft_lp), 0.0)
    residual = jnp.maximum(p_target - p_draft, 0.0)
    residual_sum = jnp.sum(residual, axis=-1, keepdims=True)
    has_residual = residual_sum > 0.0
    norm_residual = residual / jnp.where(has_residual, residual_sum, 1.0)
    residual_log_probs = jnp.where(residual > 0.0, jnp.log(jnp.where(residual > 0.0, norm_residual, 1.0)), -jnp.inf)
    sample_log_probs = jnp.where(has_residual, residual_log_probs, target_lp)
    return jax.random.categorical(rng_key, sample_log_probs, axis=-1).astype(jnp.int32)


class Qwen3_5MTPDrafter:
    """Wrap an inline Qwen3.5 / DeepSeek-style MTP head as a :class:`DrafterProtocol`."""

    def __init__(
        self,
        model: typing.Any,
        *,
        num_draft_tokens: int = 1,
        use_cache: bool = True,
        cache_length: int | None = None,
        persist_kv: bool = True,
    ):
        """Initialize the inline MTP drafter wrapper around ``model``."""
        if not getattr(model, "has_mtp", lambda: False)():
            raise ValueError("Qwen3_5MTPDrafter requires a Qwen3.5 model with config.mtp_num_hidden_layers > 0.")
        self.model = model
        self.supports_return_full_log_probs = True
        self.supports_prefix_draft = True
        self.uses_mtp_cache = bool(use_cache)
        self.persist_kv = bool(persist_kv)
        self._mtp_cache: TransformerCache | None = None
        self._mtp_cache_batch_size: int | None = None
        self._mtp_cache_max_length: int | None = max(1, int(cache_length)) if cache_length is not None else None
        self.num_draft_tokens = max(1, int(num_draft_tokens))
        self._jit_mtp: dict[tuple, typing.Callable] = {}
        self._jit_adaptive: dict[tuple, typing.Callable] = {}
        self._jit_batched: dict[tuple, typing.Callable] = {}
        self._jit_verify_draft: dict[tuple, typing.Callable] = {}
        self._jit_spec_step: dict[tuple, typing.Callable] = {}
        self._spec_step_defaults: dict[int, tuple[jax.Array, jax.Array, jax.Array]] = {}
        self.supports_batched_draft = True
        self.supports_draft_in_verify = True
        self.writes_draft_kv = callable(getattr(self.model, "_nextn_cache_view", None))
        self._bundle_graphdefs: tuple | None = None
        self._graphdef: spx.GraphDef | None = None

    def _clear_jit_caches(self) -> None:
        for cache in (self._jit_mtp, self._jit_adaptive, self._jit_batched, self._jit_verify_draft, self._jit_spec_step):
            cache.clear()

    def update_target_model(self, model: typing.Any) -> None:
        """Refresh the bound target model after weight reload, invalidating JITs only on structure change."""
        old_graphdef = self._graphdef
        self.model = model
        self.writes_draft_kv = callable(getattr(self.model, "_nextn_cache_view", None))
        new_graphdef, _ = spx.export(self.model)
        if old_graphdef is None or new_graphdef != old_graphdef:
            self._graphdef, self._bundle_graphdefs = new_graphdef, None
            self._clear_jit_caches()

    def release_target_model(self) -> None:
        """Drop target model references, MTP caches, and compiled closures to free HBM."""
        self.model = self._mtp_cache = self._mtp_cache_batch_size = self._graphdef = self._bundle_graphdefs = None
        self._spec_step_defaults.clear()
        self._clear_jit_caches()

    def _tied_lm_head_sharding(self, tie_embeddings: bool) -> tuple[typing.Any, typing.Any, typing.Any] | None:
        """Resolve ``(PartitionSpec, mesh, metadata)`` for tied LM-head projections."""
        if not tie_embeddings or self.model is None:
            return None
        model = self.model
        lm_head_spec_fn = getattr(model, "_lm_head_kernel_spec", None)
        if not callable(lm_head_spec_fn):
            return None
        try:
            head = model.get_lm_head()
            w_shape = getattr(getattr(_get_input_embeddings(model), "weight", None), "shape", None)
            if w_shape is None or len(w_shape) != 2:
                return None
            spec = lm_head_spec_fn(head, (int(w_shape[1]), int(w_shape[0])))
            if spec is None:
                return None
            mesh = getattr(getattr(model, "config", None), "mesh", None) or getattr(model, "mesh", None)
            metadata = getattr(getattr(head, "weight", None), "metadata", None)
            return (spec, mesh, metadata)
        except Exception:
            return None

    def _batched_bundle_graph_and_states(self):
        """Export only the MTP-touched submodules ``(mtp, embed, head)`` into cached GraphDefs and live States."""
        model = self.model
        mtp_gd, mtp_st = spx.export(model.mtp)
        embed_gd, embed_st = spx.export(_get_input_embeddings(model))
        head_gd, head_st = spx.export(model.get_lm_head())
        if self._bundle_graphdefs is None:
            self._bundle_graphdefs = (mtp_gd, embed_gd, head_gd)
        frequencies = _get_frequencies(model)
        tie_fn = getattr(model, "_tie_embeddings_enabled", None)
        if callable(tie_fn):
            tie_embeddings = bool(tie_fn())
        else:
            cfg = getattr(model, "config", None)
            config_tie = next(
                (
                    getattr(cfg, key)
                    for key in ("tie_word_embeddings", "use_lm_head", "share_input_output_layers")
                    if hasattr(cfg, key)
                ),
                False,
            )
            tie_embeddings = bool(config_tie) or bool(
                getattr(getattr(model, "_tie_embeddings_feature", None), "tie", False)
            )
        return self._bundle_graphdefs, (mtp_st, embed_st, head_st), frequencies, bool(tie_embeddings)

    @staticmethod
    def _mtp_forward_compute_parts(
        mtp: typing.Any,
        embed_module: typing.Any,
        lm_head_module: typing.Any,
        frequencies: Array | None,
        tie_embeddings: bool,
        ids: Int[Array, "batch seq"],
        hidden: Float[Array, "batch seq hidden"],
        pos: Int[Array, "batch seq"] | None,
        cache: TransformerCache | None,
        row: jax.Array | None = None,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
        tied_lm_head_sharding: tuple[typing.Any, typing.Any, typing.Any] | None = None,
    ) -> tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq vocab"], TransformerCache | typing.Any | None]:
        """Run one inline-MTP-head forward from explicit bound submodules."""
        next_embeds = embed_module(ids.astype("i4"))
        h, new_cache = _mtp_forward_core(
            mtp, next_embeds, frequencies, ids, hidden, pos, cache, row, cache_view, cache_metadata
        )
        w = _tied_lm_head_weight_from_parts(embed_module, tie_embeddings, tied_lm_head_sharding)
        return h, lm_head_module(h, w=w), new_cache

    def _warmup_mtp_eager(
        self,
        ids: Array,
        hidden: Array,
        pos: Array | None,
        cache: TransformerCache | None,
        row: jax.Array | None = None,
        *,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
    ) -> None:
        """Run one concrete forward on ``self.model`` to materialize lazy state before export/tracing."""
        model = self.model
        next_embeds = _get_input_embeddings(model)(ids.astype("i4"))
        h, _ = _mtp_forward_core(
            model.mtp, next_embeds, _get_frequencies(model), ids, hidden, pos, cache, row, cache_view, cache_metadata
        )
        model.apply_lm_head(h)

    def set_max_length(self, max_length: int) -> None:
        """Configure the MTP-local cache length used by runner-native decode."""
        self._mtp_cache_max_length = max(1, int(max_length))

    def reset(self, batch_size: int) -> None:
        """Reset the MTP-local KV cache for a new generation of ``batch_size`` sequences."""
        if not self.uses_mtp_cache:
            self._mtp_cache = None
            self._mtp_cache_batch_size = None
            return
        batch_size = int(batch_size)
        self._mtp_cache = None
        self._mtp_cache = self._init_mtp_cache(batch_size)
        self._mtp_cache_batch_size = batch_size if self._mtp_cache is not None else None

    def reset_request(self, request_id: str | None = None) -> None:
        """Clear the MTP-local KV cache at a request/window boundary."""
        del request_id
        self._mtp_cache = None
        self._mtp_cache_batch_size = None

    def rollback_to(self, committed_len: int, row_pos: int | None = None) -> int:
        """Truncate MTP cache write indices to ``committed_len`` (globally or for ``row_pos``)."""
        if not self.uses_mtp_cache or self._mtp_cache is None:
            return 0
        target = max(0, int(committed_len))
        target_arr = jnp.asarray(target, dtype=jnp.int32)
        row = None if row_pos is None else int(row_pos)
        new_views: list[typing.Any] = []
        for view in self._mtp_cache.views:
            if view is None:
                new_views.append(view)
                continue
            idx = view.indexes.astype(jnp.int32)
            clamped = jnp.minimum(idx, target_arr) if row is None else idx.at[row].set(jnp.minimum(idx[row], target_arr))
            new_views.append(view.replace(indexes=clamped.astype(view.indexes.dtype)))
        self._mtp_cache = TransformerCache(views=new_views)
        return target

    def _init_mtp_cache(self, batch_size: int) -> TransformerCache | None:
        """Allocate and place a dense ``TransformerCache`` for the inline MTP block."""
        if not self.uses_mtp_cache:
            return None
        cfg = getattr(self.model, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        mesh = getattr(self.model, "mesh", None) or getattr(text_cfg, "mesh", None)
        if text_cfg is None or mesh is None:
            return None
        spec_fn = getattr(getattr(self.model, "mtp", None), "cache_spec", None)
        if callable(spec_fn):
            spec = dict(spec_fn())
            max_length = int(spec["max_length"])
            if self._mtp_cache_max_length is not None:
                max_length = min(max_length, int(self._mtp_cache_max_length))
            geom = dict(
                sequence_length=max(1, max_length),
                num_hidden_layers=int(spec["num_hidden_layers"]),
                num_heads=int(spec["num_heads"]),
                head_dim=int(spec["key_dim"]),
                key_heads=int(spec["key_heads"]),
                value_heads=int(spec["value_heads"]),
                key_dim=int(spec["key_dim"]),
                value_dim=int(spec["value_dim"]),
                auxiliary_dim=spec.get("auxiliary_dim"),
            )
        else:
            head_dim = int(getattr(text_cfg, "head_dim", 0) or 0)
            if head_dim <= 0:
                num_heads = int(getattr(text_cfg, "num_attention_heads", 1) or 1)
                head_dim = int(getattr(text_cfg, "hidden_size", 0)) // max(1, num_heads)
            num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", getattr(text_cfg, "num_attention_heads", 1)))
            max_length = self._mtp_cache_max_length
            if max_length is None:
                max_length = int(
                    getattr(text_cfg, "max_position_embeddings", getattr(text_cfg, "max_sequence_length", 4096)) or 4096
                )
            auxiliary_dim = None
            config_factory = getattr(self.model, "create_transformer_cache_config", None)
            if callable(config_factory):
                model_cfg = config_factory(
                    batch_size=int(batch_size), max_length=max(1, int(max_length)), pad_token_id=0
                )
                auxiliary_dim = getattr(model_cfg, "auxiliary_dim", None)
            geom = dict(
                sequence_length=max(1, int(max_length)),
                num_hidden_layers=int(getattr(text_cfg, "mtp_num_hidden_layers", 1) or 1),
                num_heads=int(getattr(text_cfg, "num_attention_heads", num_kv_heads) or num_kv_heads),
                head_dim=head_dim,
                key_heads=num_kv_heads,
                value_heads=num_kv_heads,
                key_dim=head_dim,
                value_dim=head_dim,
                auxiliary_dim=auxiliary_dim,
            )
        cache_config = TransformerCacheConfig.create(batch_size=int(batch_size), pad_token_id=0, **geom)
        return _place_cache(
            TransformerCache.init_cache(
                mesh=mesh,
                config=cache_config,
                runtime_sharding_resolver=getattr(text_cfg, "runtime_sharding_resolver", None),
                dtype=getattr(self.model, "dtype", jnp.bfloat16),
            )
        )

    def _ensure_mtp_cache(self, batch_size: int) -> TransformerCache | None:
        if not self.uses_mtp_cache:
            return None
        batch_size = int(batch_size)
        if self._mtp_cache is None or self._mtp_cache_batch_size != batch_size:
            self._mtp_cache = self._init_mtp_cache(batch_size)
            self._mtp_cache_batch_size = batch_size if self._mtp_cache is not None else None
        return self._mtp_cache

    def mtp_cache_capacity(self) -> int | None:
        """Return token capacity of one MTP cache row, or ``None`` when unavailable."""
        if not self.uses_mtp_cache or self._mtp_cache is None:
            return None
        for view in self._mtp_cache.views:
            if view is not None and getattr(view, "key", None) is not None:
                return int(view.key.shape[1])
        return None

    def ensure_batch_size(self, batch_size: int) -> None:
        """Grow the MTP cache to hold at least ``batch_size`` rows without shrinking existing state."""
        if not self.uses_mtp_cache:
            return
        batch_size = max(1, int(batch_size))
        if self._mtp_cache is None or int(self._mtp_cache_batch_size or 0) < batch_size:
            self._mtp_cache = self._init_mtp_cache(batch_size)
            self._mtp_cache_batch_size = batch_size if self._mtp_cache is not None else None

    def _ensure_row_cache(self, batch_size: int, row_pos: int | None) -> TransformerCache | None:
        req = int(batch_size) if row_pos is None else max(int(self._mtp_cache_batch_size or 0), int(row_pos) + 1)
        return self._ensure_mtp_cache(req)

    def _update_row_cache(self, new_cache: TransformerCache | None, batch_size: int, row_pos: int | None) -> None:
        if new_cache is not None:
            self._mtp_cache = new_cache
            if row_pos is None:
                self._mtp_cache_batch_size = int(batch_size)

    def _mtp_hidden_and_logits(
        self,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: Float[Array, "batch seq hidden"],
        position_ids: Int[Array, "batch seq"] | None = None,
        mtp_cache: TransformerCache | None = None,
        row_pos: int | None = None,
    ) -> tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq vocab"], TransformerCache | None]:
        """JIT-cached single-step MTP-head forward returning ``(hidden, logits, new_cache)``."""
        use_row = row_pos is not None and mtp_cache is not None
        key = (
            _array_signature(input_ids),
            _array_signature(target_hidden_states),
            _array_signature(position_ids),
            self._cache_signature(mtp_cache),
            bool(use_row),
        )
        fn = self._jit_mtp.get(key)
        if fn is None:
            row_warm = jnp.asarray(int(row_pos), dtype=jnp.int32) if use_row else None
            self._warmup_mtp_eager(input_ids, target_hidden_states, position_ids, mtp_cache, row_warm)
            graphdefs, _states, _freqs, tie_embeddings = self._batched_bundle_graph_and_states()
            tied_sharding = self._tied_lm_head_sharding(tie_embeddings)

            @jax.jit
            def _fn(mtp_st, embed_st, head_st, freqs, ids, hidden, pos, cache, row):
                mtp, embed_mod, head_mod = _bind_bundle(graphdefs, mtp_st, embed_st, head_st)
                return self._mtp_forward_compute_parts(
                    mtp,
                    embed_mod,
                    head_mod,
                    freqs,
                    tie_embeddings,
                    ids,
                    hidden,
                    pos,
                    cache,
                    row if use_row else None,
                    tied_lm_head_sharding=tied_sharding,
                )

            fn = self._jit_mtp[key] = _fn
        _gds, (mtp_st, embed_st, head_st), freqs, _tie = self._batched_bundle_graph_and_states()
        row_arg = jnp.asarray(int(row_pos), dtype=jnp.int32) if use_row else None
        return fn(mtp_st, embed_st, head_st, freqs, input_ids, target_hidden_states, position_ids, mtp_cache, row_arg)

    def draft(
        self,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: Float[Array, "batch seq hidden"] | None = None,
        target_kv_cache: typing.Any = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        return_full_log_probs: bool = False,
        sample: bool = False,
        rng_key: jax.Array | None = None,
        row_pos: int | None = None,
    ) -> DraftStep:
        """Produce one MTP draft token per batch element."""
        del target_kv_cache
        if target_hidden_states is None:
            raise ValueError("Qwen3_5MTPDrafter.draft requires target_hidden_states")
        mtp_cache = self._ensure_row_cache(int(input_ids.shape[0]), row_pos)
        hidden_states, logits, new_cache = self._mtp_hidden_and_logits(
            input_ids, target_hidden_states, position_ids, mtp_cache, None if row_pos is None else int(row_pos)
        )
        self._update_row_cache(new_cache, int(input_ids.shape[0]), row_pos)
        return _finalize_draft_step(
            logits[:, -1, :],
            hidden_states=hidden_states,
            return_full_log_probs=return_full_log_probs,
            sample=sample,
            rng_key=rng_key,
            raw_full_logits=True,
        )

    def _get_adaptive_fn(
        self,
        k_max: int,
        cur_token: jax.Array,
        cur_hidden: jax.Array,
        position: jax.Array,
        mtp_cache: TransformerCache | None,
        use_row: bool,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
    ) -> typing.Callable:
        """Build or fetch the jitted confidence-gated early-exit ``while_loop`` draft program."""
        from easydel.inference.sampling_processors import apply_sampling_constraints

        key = (
            int(k_max),
            _array_signature(cur_token),
            _array_signature(cur_hidden),
            _array_signature(position),
            self._cache_signature(mtp_cache),
            bool(use_row),
            _constraint_signature(logit_bias, allowed_token_ids_mask, bad_words_token_ids),
        )
        fn = self._jit_adaptive.get(key)
        if fn is not None:
            return fn

        batch = int(cur_token.shape[0])
        self._warmup_mtp_eager(
            cur_token, cur_hidden, position, mtp_cache, jnp.asarray(0, dtype=jnp.int32) if use_row else None
        )
        graphdefs, _states, _freqs, tie_embeddings = self._batched_bundle_graph_and_states()
        tied_sharding = self._tied_lm_head_sharding(tie_embeddings)

        def _run(
            mtp_st,
            embed_st,
            head_st,
            freqs,
            ct0,
            ch0,
            pos0,
            lb_in,
            allow_mask_in,
            bad_words_in,
            cache0,
            conf_threshold,
            row,
        ):
            mtp, embed_module, head_module = _bind_bundle(graphdefs, mtp_st, embed_st, head_st)
            row_arg = row if use_row else None

            def _cond(carry):
                return jnp.logical_and(carry[0] < k_max, carry[6])

            def _body(carry):
                i, ct, ch, pos, drafts, cache_in, _keep = carry
                h, logits, new_cache = self._mtp_forward_compute_parts(
                    mtp,
                    embed_module,
                    head_module,
                    freqs,
                    tie_embeddings,
                    ct,
                    ch,
                    pos,
                    cache_in,
                    row_arg,
                    tied_lm_head_sharding=tied_sharding,
                )
                last = apply_sampling_constraints(logits[:, -1, :], lb_in, allow_mask_in, bad_words_in).astype(
                    jnp.float32
                )
                confidence = jnp.min(jnp.max(jax.nn.softmax(last, axis=-1), axis=-1))
                next_tok = jnp.argmax(last, axis=-1).astype(jnp.int32)
                drafts = drafts.at[i].set(next_tok[0])
                return (
                    i + 1,
                    next_tok.reshape(batch, 1),
                    h[:, -1:, :].astype(ch0.dtype),
                    pos + 1,
                    drafts,
                    new_cache,
                    confidence >= conf_threshold,
                )

            init = (
                jnp.asarray(0, dtype=jnp.int32),
                ct0,
                ch0,
                pos0,
                jnp.zeros((k_max,), dtype=jnp.int32),
                cache0,
                jnp.asarray(True),
            )
            final = jax.lax.while_loop(_cond, _body, init)
            return final[4], final[0], final[5]

        fn = jax.jit(_run)
        self._jit_adaptive[key] = fn
        return fn

    def draft_adaptive(
        self,
        seed_token: int,
        seed_hidden: Float[Array, "batch seq hidden"] | Float[Array, "hidden"],
        seed_position: int,
        k_max: int,
        conf_threshold: float,
        *,
        row_pos: int | None = None,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
    ) -> tuple[Int[Array, "k_max"], Int[Array, ""]]:
        """Run greedy adaptive-length drafting up to ``k_max`` tokens with on-device confidence early exit."""
        k_max = max(1, int(k_max))
        cur_token = jnp.asarray([[int(seed_token)]], dtype=jnp.int32)
        cur_hidden = jnp.asarray(seed_hidden)
        if cur_hidden.ndim == 1:
            cur_hidden = cur_hidden[None, None, :]
        position = jnp.asarray([[int(seed_position)]], dtype=jnp.int32)
        conf_threshold_arr = jnp.asarray(float(conf_threshold), dtype=jnp.float32)

        mtp_cache = self._ensure_row_cache(int(cur_token.shape[0]), row_pos)
        use_row = row_pos is not None and mtp_cache is not None
        fn = self._get_adaptive_fn(
            k_max,
            cur_token,
            cur_hidden,
            position,
            mtp_cache,
            use_row,
            logit_bias,
            allowed_token_ids_mask,
            bad_words_token_ids,
        )
        _gds, (mtp_st, embed_st, head_st), freqs, _tie = self._batched_bundle_graph_and_states()
        row_arg = jnp.asarray(int(row_pos) if use_row else 0, dtype=jnp.int32)
        drafts, valid_count, new_cache = fn(
            mtp_st,
            embed_st,
            head_st,
            freqs,
            cur_token,
            cur_hidden,
            position,
            logit_bias,
            allowed_token_ids_mask,
            bad_words_token_ids,
            mtp_cache,
            conf_threshold_arr,
            row_arg,
        )
        self._update_row_cache(new_cache, int(cur_token.shape[0]), row_pos)
        return drafts, valid_count

    def _compile_batched_mtp_program(
        self,
        cache_dict: dict[tuple, typing.Callable],
        key: tuple,
        *,
        mtp_cache: TransformerCache | None,
        width: int | None,
        warm_ids: jax.Array,
        warm_hidden: jax.Array,
        warm_pos: jax.Array,
        num_outputs: int,
        donate_argnum: int,
        build_run: typing.Callable,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
    ) -> typing.Callable:
        """Warm up, compile, donate the MTP pool cache, and cache a batched MTP program."""
        fn = cache_dict.get(key)
        if fn is not None:
            return fn
        if cache_view is not None:
            if cache_metadata is not None:
                self._warmup_mtp_eager(
                    warm_ids, warm_hidden, warm_pos, None, None, cache_view=cache_view, cache_metadata=cache_metadata
                )
        else:
            self._warmup_mtp_eager(warm_ids, warm_hidden, warm_pos, _window_cache(mtp_cache, width), None)
        graphdefs, _states, _freqs, tie_embeddings = self._batched_bundle_graph_and_states()
        tied_sharding = self._tied_lm_head_sharding(tie_embeddings)
        run_fn = build_run(graphdefs, tie_embeddings, tied_sharding)
        out_shardings = _cache_out_shardings(mtp_cache, num_outputs)
        jit_kwargs = {} if out_shardings is None else {"out_shardings": out_shardings}
        fn = jax.jit(run_fn, donate_argnums=(donate_argnum,), **jit_kwargs)
        cache_dict[key] = fn
        return fn

    def _run_batched_mtp_widths(
        self,
        widths: tuple[int | None, ...],
        get_fn: typing.Callable[[int | None, TransformerCache | None], typing.Callable],
        call_args: typing.Callable[[TransformerCache | None], tuple],
        *,
        mtp_cache: TransformerCache | None,
        restore_placement: bool = True,
    ) -> list[typing.Any]:
        """Dispatch a batched MTP program over ``widths``, updating ``self._mtp_cache`` in place."""
        outputs: list[typing.Any] = []
        with set_inference_mode():
            for width in widths:
                fn = get_fn(width, mtp_cache)
                _gds, (mtp_st, embed_st, head_st), freqs, _tie = self._batched_bundle_graph_and_states()
                *outputs, new_cache = fn(mtp_st, embed_st, head_st, freqs, *call_args(mtp_cache))
                if new_cache is not None:
                    if restore_placement:
                        new_cache = _restore_cache_placement(new_cache, mtp_cache)
                    self._mtp_cache = mtp_cache = new_cache
        return outputs

    @staticmethod
    def _normalize_width(mtp_cache: TransformerCache | None, width: int | None) -> int | None:
        capacity = _cache_capacity(mtp_cache)
        if width is not None and (capacity is None or int(width) >= capacity):
            return None
        return None if width is None else int(width)

    def _get_batched_draft_fn(
        self,
        k: int,
        ids0: jax.Array,
        hidden0: jax.Array,
        pos0: jax.Array,
        mtp_cache: TransformerCache | None,
        width: int | None = None,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
    ) -> typing.Callable:
        """Build or fetch the jitted fixed-``k`` batched MTP draft program."""
        use_paged = cache_view is not None
        width = self._normalize_width(mtp_cache, width)
        key = (
            int(k),
            _array_signature(ids0),
            _array_signature(hidden0),
            _array_signature(pos0),
            self._cache_signature(mtp_cache),
            width,
            _paged_view_signature(cache_view, cache_metadata),
            _constraint_signature(logit_bias, allowed_token_ids_mask, bad_words_token_ids),
        )

        def _build(graphdefs, tie_embeddings, tied_sharding):
            def _run(
                mtp_st,
                embed_st,
                head_st,
                freqs,
                ids0_in,
                hidden0_in,
                pos0_in,
                lb_in,
                allow_mask_in,
                bad_words_in,
                paged_view_in,
                paged_meta_in,
                cache0,
                committed_lens,
                collected_mask,
            ):
                mtp, embed_mod, head_mod = _bind_bundle(graphdefs, mtp_st, embed_st, head_st)
                return _mtp_rollout_body(
                    (mtp, embed_mod, head_mod, freqs, tie_embeddings, tied_sharding),
                    ids0_in,
                    hidden0_in,
                    pos0_in,
                    k_steps=int(k),
                    hidden_dtype=hidden0_in.dtype,
                    n_rows=int(ids0_in.shape[0]),
                    cache0=cache0,
                    committed=committed_lens,
                    collected_mask=collected_mask,
                    width=width,
                    use_paged=use_paged,
                    paged_view_in=paged_view_in,
                    paged_meta_in=paged_meta_in,
                    constraints=(lb_in, allow_mask_in, bad_words_in),
                )

            return _run

        return self._compile_batched_mtp_program(
            self._jit_batched,
            key,
            mtp_cache=mtp_cache,
            width=width,
            warm_ids=ids0,
            warm_hidden=hidden0,
            warm_pos=pos0,
            num_outputs=1,
            donate_argnum=12,
            build_run=_build,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
        )

    def draft_batched(
        self,
        *,
        seed_tokens: jax.Array,
        seed_hidden: jax.Array,
        seed_positions: jax.Array,
        committed_lens: jax.Array,
        collected_mask: jax.Array,
        num_draft_tokens: int,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
    ) -> Int[Array, "pool k"]:
        """Draft ``k`` greedy tokens for every pool row in one batched device pass."""
        ids0 = _device_column(seed_tokens)
        pos0 = _device_column(seed_positions)
        hidden0 = jnp.asarray(seed_hidden)
        if hidden0.ndim == 2:
            hidden0 = hidden0[:, None, :]
        self.ensure_batch_size(int(ids0.shape[0]))
        mtp_cache = self._mtp_cache if self.uses_mtp_cache else None
        k = int(num_draft_tokens)
        collected = _host_vector(collected_mask, bool)
        committed_host = _host_vector(committed_lens, np.int64)
        reach = None if collected is None or committed_host is None else committed_host[collected] + k
        committed = _device_vector(committed_lens, np.int32)
        mask = _device_vector(collected_mask, np.bool_)
        widths = (None,) if cache_view is not None else _select_draft_widths(_cache_capacity(mtp_cache), reach)
        (drafts,) = self._run_batched_mtp_widths(
            widths,
            lambda width, cache: self._get_batched_draft_fn(
                k,
                ids0,
                hidden0,
                pos0,
                cache,
                width,
                cache_view,
                cache_metadata,
                logit_bias,
                allowed_token_ids_mask,
                bad_words_token_ids,
            ),
            lambda cache: (
                ids0,
                hidden0,
                pos0,
                logit_bias,
                allowed_token_ids_mask,
                bad_words_token_ids,
                cache_view,
                cache_metadata,
                cache,
                committed,
                mask,
            ),
            mtp_cache=mtp_cache,
            restore_placement=True,
        )
        return drafts

    @staticmethod
    def _cache_signature(mtp_cache: TransformerCache | None) -> tuple | None:
        """Return shape/dtype signature of an MTP cache for drafter compile keys."""
        if mtp_cache is None:
            return None
        return tuple(
            None
            if view is None
            else (_array_signature(view.key), _array_signature(view.value), _array_signature(view.indexes))
            for view in mtp_cache.views
        )

    def _get_spec_step_fn(
        self,
        *,
        k_pad: int,
        k_live: int,
        gathered_hidden: jax.Array,
        mtp_cache: TransformerCache | None,
        project_fn: typing.Callable | None,
        width: int | None = None,
        input_ids: jax.Array | None = None,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
        n_rows: int | None = None,
        has_sampled: bool = False,
    ) -> typing.Callable:
        """Compile verify, acceptance, next drafts, and packed output as one program."""
        from easydel.inference.esurge.runners.spec import verify as _sv
        from easydel.inference.sampling_processors import apply_sampling_constraints

        use_paged = cache_view is not None
        width = self._normalize_width(mtp_cache, width)
        n_warm = (
            int(n_rows) if n_rows is not None else (int(self._mtp_cache_batch_size or 1) if mtp_cache is not None else 1)
        )
        k_pad, k_live = int(k_pad), int(k_live)
        k_out = max(k_pad, k_live)
        key = (
            k_pad,
            k_live,
            n_warm,
            tuple(gathered_hidden.shape),
            str(gathered_hidden.dtype),
            self._cache_signature(mtp_cache),
            None if project_fn is None else id(project_fn),
            width,
            _array_signature(input_ids),
            bool(has_sampled),
            _paged_view_signature(cache_view, cache_metadata),
            _constraint_signature(logit_bias, allowed_token_ids_mask, bad_words_token_ids),
        )

        def _build(graphdefs, tie_embeddings, tied_sharding):
            def _run(
                mtp_st,
                embed_st,
                head_st,
                freqs,
                hidden,
                row_offsets,
                draft_tokens,
                draft_counts,
                seed_pos_base,
                committed_base,
                fresh_mask,
                collected_mask,
                output_rows,
                sampled,
                params,
                rng_key,
                input_ids_in,
                draft_indices,
                spec_delta,
                lb_in,
                allow_mask_in,
                bad_words_in,
                target_cache_view,
                target_cache_metadata,
                cache0,
            ):
                mtp, embed_module, head_module = _bind_bundle(graphdefs, mtp_st, embed_st, head_st)
                logits = _project_verify_hidden(
                    hidden, project_fn, embed_module, head_module, tie_embeddings, tied_sharding
                ).astype(jnp.float32)
                r_total, n_rows_cur = int(logits.shape[0]), int(row_offsets.shape[0])
                stripe = jnp.arange(k_pad + 1, dtype=jnp.int32)[None, :]
                stripe_logits = apply_sampling_constraints(
                    logits[jnp.clip(row_offsets[:, None] + stripe, 0, r_total - 1)], lb_in, allow_mask_in, bad_words_in
                ).astype(jnp.float32)
                arg_mat = jnp.argmax(stripe_logits, axis=-1).astype(jnp.int32)
                counts = jnp.clip(draft_counts.astype(jnp.int32), 0, k_pad)
                if spec_delta is not None:
                    seed_pos_base = seed_pos_base - spec_delta
                    committed_base = jnp.maximum(committed_base - spec_delta, 0)
                greedy = (params[:, _sv.PARAM_TEMPERATURE] <= 0.0).astype(jnp.int32)
                live_i32 = collected_mask.astype(jnp.int32)
                rows = jnp.stack(
                    [
                        live_i32,
                        output_rows.astype(jnp.int32),
                        row_offsets.astype(jnp.int32),
                        jnp.ones((n_rows_cur,), dtype=jnp.int32),
                        counts,
                        seed_pos_base.astype(jnp.int32),
                        jnp.arange(n_rows_cur, dtype=jnp.int32),
                        fresh_mask.astype(jnp.int32),
                        greedy,
                        live_i32,
                    ],
                    axis=1,
                )
                if input_ids_in is not None:
                    draft_tokens = input_ids_in[draft_indices]
                greedy_bonus = jnp.take_along_axis(arg_mat, jnp.minimum(counts, k_pad)[:, None], axis=1)[:, 0]
                if has_sampled:
                    bonus, resolve_rng = jnp.where(greedy > 0, greedy_bonus, sampled.astype(jnp.int32)), rng_key
                else:
                    resolve_rng, bonus_rng = jax.random.split(rng_key)
                    bonus_logits = jnp.take_along_axis(stripe_logits, jnp.minimum(counts, k_pad)[:, None, None], axis=1)
                    filtered_bonus = jax.vmap(_sv.filter_logits)(
                        bonus_logits,
                        params[:, _sv.PARAM_TEMPERATURE],
                        params[:, _sv.PARAM_TOP_P],
                        params[:, _sv.PARAM_TOP_K],
                        params[:, _sv.PARAM_MIN_P],
                    )[:, 0, :]
                    sampled_bonus = jax.random.categorical(bonus_rng, filtered_bonus, axis=-1).astype(jnp.int32)
                    bonus = jnp.where(greedy > 0, greedy_bonus, sampled_bonus)
                resolution = _sv.resolve_rows(
                    stripe_logits[:, :k_pad, :] if k_pad > 0 else None, draft_tokens, bonus, rows, params, resolve_rng
                )
                accepted = resolution.accepted
                seed_rows = jnp.clip(row_offsets + jnp.maximum(accepted, 0), 0, r_total - 1)
                committed = jnp.where(
                    fresh_mask, jnp.zeros_like(accepted), jnp.maximum(committed_base + jnp.maximum(accepted, 0), 0)
                ).astype(jnp.int32)
                drafts, cache = _mtp_rollout_body(
                    (mtp, embed_module, head_module, freqs, tie_embeddings, tied_sharding),
                    resolution.seed_tokens.reshape(-1, 1),
                    hidden[seed_rows][:, None, :].astype(hidden.dtype),
                    resolution.seed_positions.reshape(-1, 1),
                    k_steps=k_live,
                    hidden_dtype=hidden.dtype,
                    n_rows=n_rows_cur,
                    cache0=cache0,
                    committed=committed,
                    collected_mask=collected_mask,
                    width=width,
                    use_paged=use_paged,
                    paged_view_in=target_cache_view,
                    paged_meta_in=target_cache_metadata,
                    constraints=(lb_in, allow_mask_in, bad_words_in),
                )
                drafts = jnp.where(collected_mask[:, None], drafts, -1)
                spec_out = _sv.pack_rows(
                    rows, resolution.emitted, accepted, drafts, num_rows=n_rows_cur, num_draft_tokens=k_out
                )
                return arg_mat, accepted, resolution.seed_positions, spec_out, cache

            return _run

        hidden_dim = int(gathered_hidden.shape[-1])
        return self._compile_batched_mtp_program(
            self._jit_spec_step,
            key,
            mtp_cache=mtp_cache,
            width=width,
            warm_ids=jnp.zeros((n_warm, 1), dtype=jnp.int32),
            warm_hidden=jnp.zeros((n_warm, 1, hidden_dim), dtype=gathered_hidden.dtype),
            warm_pos=jnp.zeros((n_warm, 1), dtype=jnp.int32),
            num_outputs=4,
            donate_argnum=24,
            build_run=_build,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
        )

    def _prepare_verify_inputs(
        self,
        gathered_hidden,
        row_offsets,
        draft_tokens,
        draft_counts,
        seed_pos_base,
        committed_base,
        fresh_mask,
        collected_mask,
        k_live: int,
    ):
        row_offsets = jnp.asarray(row_offsets, dtype=jnp.int32).reshape(-1)
        n = int(row_offsets.shape[0])
        self.ensure_batch_size(n)
        mtp_cache = self._mtp_cache if self.uses_mtp_cache else None
        draft_tokens = jnp.asarray(draft_tokens, dtype=jnp.int32).reshape(n, -1)
        reach = _host_verify_reach(collected_mask, committed_base, draft_counts, fresh_mask, int(k_live))
        base = (
            jnp.asarray(gathered_hidden),
            row_offsets,
            draft_tokens,
            *(jnp.asarray(v, dtype=jnp.int32).reshape(-1) for v in (draft_counts, seed_pos_base, committed_base)),
            _device_vector(fresh_mask, np.bool_),
            _device_vector(collected_mask, np.bool_),
        )
        return n, mtp_cache, draft_tokens, reach, base

    def spec_step(
        self,
        *,
        gathered_hidden: jax.Array,
        row_offsets: jax.Array,
        draft_tokens: jax.Array,
        draft_counts: jax.Array,
        seed_pos_base: jax.Array,
        committed_base: jax.Array,
        fresh_mask: jax.Array,
        collected_mask: jax.Array,
        num_draft_tokens: int,
        output_rows: jax.Array | None = None,
        input_ids: jax.Array | None = None,
        draft_indices: jax.Array | None = None,
        spec_delta: jax.Array | None = None,
        cache_view: typing.Any = None,
        cache_metadata: typing.Any = None,
        logit_bias: jax.Array | None = None,
        allowed_token_ids_mask: jax.Array | None = None,
        bad_words_token_ids: jax.Array | None = None,
        sampled: jax.Array | None = None,
        params: jax.Array | None = None,
        rng_key: jax.Array | None = None,
        project_fn: typing.Callable | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Resolve and draft every collected row, returning ``(arg_mat, accepted, seed_positions, spec_out)``."""
        from easydel.inference.esurge.runners.spec.verify import NUM_PARAM_FIELDS

        k_live = int(num_draft_tokens)
        replicated = jax.sharding.NamedSharding(self.model.mesh, jax.sharding.PartitionSpec())
        if input_ids is not None:
            if draft_indices is None:
                raise ValueError("input_ids requires draft_indices")
            input_ids = jax.device_put(input_ids, replicated)
        gathered_hidden = jax.device_put(gathered_hidden, replicated)
        n, mtp_cache, draft_tokens, reach, base = self._prepare_verify_inputs(
            gathered_hidden,
            row_offsets,
            draft_tokens,
            draft_counts,
            seed_pos_base,
            committed_base,
            fresh_mask,
            collected_mask,
            k_live,
        )
        draft_indices = (
            jnp.zeros((n, int(draft_tokens.shape[1])), dtype=jnp.int32) if draft_indices is None else draft_indices
        )
        spec_delta = jnp.zeros((n,), dtype=jnp.int32) if spec_delta is None else spec_delta
        output_rows = jnp.arange(n, dtype=jnp.int32) if output_rows is None else output_rows
        has_sampled = sampled is not None
        if sampled is None or params is None or rng_key is None:
            defaults = self._spec_step_defaults.get(n)
            if defaults is None:
                defaults = (
                    jnp.zeros((n,), dtype=jnp.int32),
                    jnp.broadcast_to(jnp.array([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32), (n, NUM_PARAM_FIELDS)),
                    jax.random.PRNGKey(0),
                )
                self._spec_step_defaults[n] = defaults
            sampled = defaults[0] if sampled is None else sampled
            params = defaults[1] if params is None else params
            rng_key = defaults[2] if rng_key is None else rng_key

        inputs = (
            *base,
            jnp.asarray(output_rows, dtype=jnp.int32).reshape(-1),
            jnp.asarray(sampled, dtype=jnp.int32).reshape(-1),
            jnp.asarray(params, dtype=jnp.float32).reshape(n, NUM_PARAM_FIELDS),
            rng_key,
            input_ids,
            draft_indices,
            jnp.asarray(spec_delta, dtype=jnp.int32).reshape(-1),
            logit_bias,
            allowed_token_ids_mask,
            bad_words_token_ids,
            cache_view,
            cache_metadata,
        )
        widths = (None,) if cache_view is not None else _select_draft_widths(_cache_capacity(mtp_cache), reach)
        arg_mat, accepted, seed_positions, spec_out = self._run_batched_mtp_widths(
            widths,
            lambda width, cache: self._get_spec_step_fn(
                k_pad=int(draft_tokens.shape[1]),
                k_live=k_live,
                gathered_hidden=gathered_hidden,
                mtp_cache=cache,
                project_fn=project_fn,
                width=width,
                input_ids=input_ids,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                logit_bias=logit_bias,
                allowed_token_ids_mask=allowed_token_ids_mask,
                bad_words_token_ids=bad_words_token_ids,
                n_rows=n,
                has_sampled=has_sampled,
            ),
            lambda cache: (*inputs, cache),
            mtp_cache=mtp_cache,
            restore_placement=True,
        )
        return arg_mat, accepted, seed_positions, spec_out

    def _get_verify_draft_fn(
        self,
        *,
        k_pad: int,
        k_live: int,
        gathered_hidden: jax.Array,
        mtp_cache: TransformerCache | None,
        project_fn: typing.Callable | None,
        width: int | None = None,
    ) -> typing.Callable:
        """Build or fetch the fused greedy verify+draft program with donated MTP pool cache (13 args)."""
        width = self._normalize_width(mtp_cache, width)
        k_pad, k_live = int(k_pad), int(k_live)
        key = (
            k_pad,
            k_live,
            tuple(gathered_hidden.shape),
            str(gathered_hidden.dtype),
            self._cache_signature(mtp_cache),
            None if project_fn is None else id(project_fn),
            width,
        )

        def _build(graphdefs, tie_embeddings, tied_sharding):
            def _run(
                mtp_st,
                embed_st,
                head_st,
                freqs,
                hidden,
                row_offsets,
                draft_tokens,
                draft_counts,
                seed_pos_base,
                committed_base,
                fresh_mask,
                collected_mask,
                cache0,
            ):
                mtp, embed_module, head_module = _bind_bundle(graphdefs, mtp_st, embed_st, head_st)
                logits = _project_verify_hidden(
                    hidden, project_fn, embed_module, head_module, tie_embeddings, tied_sharding
                )
                argmaxes = jnp.argmax(logits.astype(jnp.float32), axis=-1).astype(jnp.int32)
                r_total = int(argmaxes.shape[0])
                stripe = jnp.arange(k_pad + 1, dtype=jnp.int32)[None, :]
                arg_mat = argmaxes[jnp.clip(row_offsets[:, None] + stripe, 0, r_total - 1)]

                valid = jnp.arange(k_pad, dtype=jnp.int32)[None, :] < draft_counts[:, None]
                accepted = jnp.sum(
                    jnp.cumprod(jnp.logical_and(arg_mat[:, :k_pad] == draft_tokens, valid).astype(jnp.int32), axis=1),
                    axis=1,
                )
                seed_tokens = jnp.take_along_axis(arg_mat, accepted[:, None], axis=1)[:, 0]
                seed_rows = jnp.clip(row_offsets + accepted, 0, r_total - 1)
                seed_positions = jnp.maximum(seed_pos_base + accepted, 0).astype(jnp.int32)
                committed = jnp.where(
                    fresh_mask, jnp.zeros_like(accepted), jnp.maximum(committed_base + accepted, 0)
                ).astype(jnp.int32)
                drafts, cache = _mtp_rollout_body(
                    (mtp, embed_module, head_module, freqs, tie_embeddings, tied_sharding),
                    seed_tokens.reshape(-1, 1),
                    hidden[seed_rows][:, None, :].astype(hidden.dtype),
                    seed_positions.reshape(-1, 1),
                    k_steps=k_live,
                    hidden_dtype=hidden.dtype,
                    n_rows=int(row_offsets.shape[0]),
                    cache0=cache0,
                    committed=committed,
                    collected_mask=collected_mask,
                    width=width,
                )
                return arg_mat, accepted, seed_positions, drafts, cache

            return _run

        n = int(self._mtp_cache_batch_size or 1) if mtp_cache is not None else 1
        hidden_dim = int(gathered_hidden.shape[-1])
        return self._compile_batched_mtp_program(
            self._jit_verify_draft,
            key,
            mtp_cache=mtp_cache,
            width=width,
            warm_ids=jnp.zeros((n, 1), dtype=jnp.int32),
            warm_hidden=jnp.zeros((n, 1, hidden_dim), dtype=gathered_hidden.dtype),
            warm_pos=jnp.zeros((n, 1), dtype=jnp.int32),
            num_outputs=4,
            donate_argnum=12,
            build_run=_build,
        )

    def verify_draft_batched(
        self,
        *,
        gathered_hidden: jax.Array,
        row_offsets: jax.Array,
        draft_tokens: jax.Array,
        draft_counts: jax.Array,
        seed_pos_base: jax.Array,
        committed_base: jax.Array,
        fresh_mask: jax.Array,
        collected_mask: jax.Array,
        num_draft_tokens: int,
        project_fn: typing.Callable | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Run fused greedy verify and batched ``k``-token MTP draft in one device dispatch."""
        k_live = int(num_draft_tokens)
        _n, mtp_cache, draft_tokens, reach, inputs = self._prepare_verify_inputs(
            gathered_hidden,
            row_offsets,
            draft_tokens,
            draft_counts,
            seed_pos_base,
            committed_base,
            fresh_mask,
            collected_mask,
            k_live,
        )
        arg_mat, accepted, seed_positions, drafts = self._run_batched_mtp_widths(
            _select_draft_widths(_cache_capacity(mtp_cache), reach),
            lambda width, cache: self._get_verify_draft_fn(
                k_pad=int(draft_tokens.shape[1]),
                k_live=k_live,
                gathered_hidden=gathered_hidden,
                mtp_cache=cache,
                project_fn=project_fn,
                width=width,
            ),
            lambda cache: (*inputs, cache),
            mtp_cache=mtp_cache,
            restore_placement=False,
        )
        return arg_mat, accepted, seed_positions, drafts


class Gemma4AssistantDrafter:
    """Wrap a standalone Gemma4 Assistant model as a :class:`DrafterProtocol`."""

    def __init__(
        self,
        assistant_model: typing.Any,
        target_embed_module: typing.Any,
        *,
        num_draft_tokens: int = 1,
        layer_mapping: list[int] | None = None,
        target_config: typing.Any | None = None,
    ):
        """Initialize the Gemma4 assistant drafter with a target embedding reference."""
        self.assistant = assistant_model
        self.supports_return_full_log_probs = True
        self.num_draft_tokens = max(1, int(num_draft_tokens))
        self.target_embed = target_embed_module
        self.layer_mapping = list(layer_mapping) if layer_mapping is not None else None
        self.target_config = target_config
        self.requires_target_kv_cache = True
        self.draft_position_offset = 1
        self.advance_draft_position = False
        backbone_h = int(assistant_model.config.backbone_hidden_size)
        self._embed_scale = jnp.sqrt(jnp.array(backbone_h, dtype=jnp.float32))
        self._assistant_jit = module_jit(
            self._assistant_body,
            (lambda: self.assistant, lambda: self.target_embed),
            static_argnames=("return_dense_logits",),
        )

    def update_target_model(self, model: typing.Any) -> None:
        """Refresh the bound target embedding and config after a target weight reload."""
        resolver = getattr(model, "_resolve_drafter_target_embedding", None)
        if callable(resolver):
            self.target_embed = resolver()
        elif hasattr(model, "get_input_embeddings") or hasattr(getattr(model, "model", None), "get_embedding"):
            self.target_embed = _get_input_embeddings(model)
        cfg = getattr(model, "config", None)
        if cfg is not None:
            self.target_config = cfg

    def release_target_model(self) -> None:
        """Drop the target embedding reference to avoid pinning old weights in HBM."""
        self.target_embed = None

    def resolve_layer_mapping(self, target_cache: typing.Any | None = None) -> list[int]:
        """Resolve the assistant-layer to target-layer K/V donor mapping."""
        if self.layer_mapping is not None:
            return list(self.layer_mapping)
        assistant_text_config = self.assistant.config.text_config
        assistant_layers = int(assistant_text_config.num_hidden_layers)
        target_layers = None
        target_layer_types = None
        num_kv_shared_layers = 0
        if self.target_config is not None:
            text_config = getattr(self.target_config, "text_config", self.target_config)
            target_layers = getattr(text_config, "num_hidden_layers", None)
            target_layer_types = getattr(text_config, "layer_types", None)
            num_kv_shared_layers = int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
        if target_layers is None and target_cache is not None:
            views = getattr(target_cache, "views", None)
            if views is not None:
                target_layers = len(views)
        if target_layers is None:
            target_layers = assistant_layers

        from easydel.inference.esurge.runners.spec import default_assistant_layer_mapping

        return default_assistant_layer_mapping(
            assistant_layers,
            int(target_layers),
            assistant_layer_types=getattr(assistant_text_config, "layer_types", None),
            target_layer_types=target_layer_types,
            num_kv_shared_layers=num_kv_shared_layers,
        )

    def build_target_attention_mask(self, *, kv_len: int, context_len: int) -> dict[str, jax.Array]:
        """Build per-attention-type float32 additive masks over gathered target K/V."""
        sliding_window = int(getattr(self.assistant.config.text_config, "sliding_window", 0) or 0)
        positions = jnp.arange(int(kv_len), dtype=jnp.int32)[None, None, None, :]
        visible = positions < int(context_len)
        sliding_visible = (
            visible & (positions >= int(context_len) - 1 - sliding_window) if sliding_window > 0 else visible
        )
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        neg = jnp.asarray(-1.0e10, dtype=jnp.float32)
        return {
            "full_attention": jnp.where(visible, zero, neg),
            "sliding_attention": jnp.where(sliding_visible, zero, neg),
        }

    def reset(self, batch_size: int) -> None:
        """No-op: KV cache state is owned by the caller."""
        del batch_size

    def _assistant_body(
        self,
        assistant: typing.Any,
        target_embed: typing.Any,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: Float[Array, "batch seq backbone_hidden"],
        target_kv_cache: list[tuple[Array, Array] | None] | None,
        position_ids: Int[Array, "batch seq"] | None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | dict[str, Array] | None,
        *,
        return_dense_logits: bool,
    ) -> typing.Any:
        embeds = target_embed(input_ids.astype("i4")) * self._embed_scale.astype(target_hidden_states.dtype)
        return assistant(
            backbone_hidden_states=target_hidden_states,
            target_token_embeds=embeds,
            target_key_value_pairs=target_kv_cache,
            position_ids=position_ids,
            attention_mask=attention_mask,
            return_dense_logits=return_dense_logits,
        )

    def _assistant_forward(
        self, input_ids, target_hidden_states, target_kv_cache, position_ids, attention_mask, return_dense_logits: bool
    ) -> typing.Any:
        return self._assistant_jit(
            input_ids,
            target_hidden_states,
            target_kv_cache,
            position_ids,
            attention_mask,
            return_dense_logits=bool(return_dense_logits),
        )

    def draft(
        self,
        input_ids: Int[Array, "batch seq"],
        target_hidden_states: Float[Array, "batch seq backbone_hidden"] | None = None,
        target_kv_cache: list[tuple[Array, Array] | None] | None = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        attention_mask: Float[Array, "batch 1 q_len kv_len"] | dict[str, Array] | None = None,
        return_full_log_probs: bool = False,
        sample: bool = False,
        rng_key: jax.Array | None = None,
    ) -> DraftStep:
        """Produce one drafted token per batch element from the assistant model."""
        if target_hidden_states is None:
            raise ValueError("Gemma4AssistantDrafter.draft requires target_hidden_states")
        out = self._assistant_forward(
            input_ids,
            target_hidden_states,
            target_kv_cache,
            position_ids,
            attention_mask,
            bool(return_full_log_probs or sample),
        )
        if out.top_logits is not None and out.top_token_ids is not None:
            last_logits = out.top_logits[:, -1, :].astype(jnp.float32)
            last_ids = out.top_token_ids[:, -1, :].astype(jnp.int32)
            local_lp = jax.nn.log_softmax(last_logits, axis=-1)
            full_log_probs = (
                jax.nn.log_softmax(out.logits[:, -1, :].astype(jnp.float32), axis=-1) if out.logits is not None else None
            )
            if sample:
                if rng_key is None:
                    raise ValueError("rng_key required when sample=True")
                pick = jax.random.categorical(rng_key, last_logits)
            else:
                pick = jnp.argmax(last_logits, axis=-1)
            return DraftStep(
                token_ids=jnp.take_along_axis(last_ids, pick[:, None], axis=-1).squeeze(-1),
                log_probs=jnp.take_along_axis(local_lp, pick[:, None], axis=-1).squeeze(-1),
                full_log_probs=full_log_probs,
                hidden_states=out.backbone_hidden_state,
            )
        return _finalize_draft_step(
            out.logits[:, -1, :],
            hidden_states=out.backbone_hidden_state,
            return_full_log_probs=return_full_log_probs,
            sample=sample,
            rng_key=rng_key,
            raw_full_logits=False,
        )


def _drafter_target_layer_count(drafter: typing.Any) -> int:
    """Return how many target layers a standalone drafter concatenates (default 1)."""
    ids = getattr(getattr(drafter, "config", None), "target_layer_ids", None)
    if ids is None:
        return 1
    try:
        return len(tuple(ids))
    except TypeError:
        return 1


@register_drafter("mtp", "qwen3_5_mtp", "qwen35_mtp", "inline_mtp")
def _build_mtp_drafter(
    target_model: typing.Any, *, num_draft_tokens: int = 1, **kwargs: typing.Any
) -> "Qwen3_5MTPDrafter":
    """Build the inline Qwen3.5 MTP drafter for ``target_model``."""
    for unused in ("assistant_model", "target_embed_module", "layer_mapping", "target_config", "drafter_model"):
        kwargs.pop(unused, None)
    if not bool(getattr(target_model, "has_mtp", lambda: False)()):
        raise ValueError(f"{type(target_model).__name__} does not expose an inline MTP head.")
    return Qwen3_5MTPDrafter(target_model, num_draft_tokens=max(1, int(num_draft_tokens)), **kwargs)


@register_drafter("gemma4_assistant", "assistant", "gemma4", "gemma4_assistant_drafter")
def _build_gemma4_assistant_drafter(
    target_model: typing.Any,
    *,
    num_draft_tokens: int = 1,
    assistant_model: typing.Any | None = None,
    target_embed_module: typing.Any | None = None,
    layer_mapping: list[int] | None = None,
    target_config: typing.Any | None = None,
    drafter_model: typing.Any | None = None,
    **kwargs: typing.Any,
) -> "Gemma4AssistantDrafter":
    """Build the standalone Gemma4 assistant drafter."""
    assistant = assistant_model if assistant_model is not None else drafter_model
    if assistant is None:
        raise ValueError("method='gemma4_assistant' requires assistant_model=...")
    return Gemma4AssistantDrafter(
        assistant_model=assistant,
        target_embed_module=target_embed_module or target_model._resolve_drafter_target_embedding(),
        num_draft_tokens=max(1, int(num_draft_tokens)),
        layer_mapping=layer_mapping,
        target_config=target_config if target_config is not None else getattr(target_model, "config", None),
        **kwargs,
    )


@register_drafter("eagle3")
@register_drafter("dspark")
@register_drafter("dflash")
def _build_model_native_drafter(
    target_model: typing.Any,
    *,
    num_draft_tokens: int = 1,
    assistant_model: typing.Any | None = None,
    target_config: typing.Any | None = None,
    drafter_model: typing.Any | None = None,
    **_unused: typing.Any,
) -> typing.Any:
    """Validate and configure a standalone model-native drafter (EAGLE3 / DSpark / DFlash)."""
    drafter = drafter_model if drafter_model is not None else assistant_model
    if drafter is None:
        raise ValueError(
            "Model-native drafters (eagle3/dspark/dflash) require a standalone "
            "drafter_model=... (an EasyDeLBaseModule + SpecDecodeBase instance)."
        )
    if not isinstance(drafter, SpecDecodeBase):
        raise TypeError(f"drafter_model must be an EasyDeLBaseModule + SpecDecodeBase; got {type(drafter).__name__}.")
    n_layers = _drafter_target_layer_count(drafter)
    drafter_config = getattr(drafter, "config", None)
    layer_ids = tuple(getattr(drafter_config, "target_layer_ids", None) or ())
    if n_layers > 1:
        raise ValueError(
            f"{type(drafter).__name__} is configured with {n_layers} target layers "
            f"(target_layer_ids={layer_ids}), but the eSurge runner only exposes the target's FINAL "
            "hidden state to runner-native drafters, so multi-layer target features cannot be fed "
            "(capturing intermediate target layers per verify window is not implemented). EAGLE3 "
            "always requires 5 target layers and therefore cannot be served through eSurge "
            "speculative decoding yet; DSpark/DFlash drafters must be trained with a single target "
            "layer equal to the target's last decoder layer (target_layer_ids=(num_hidden_layers - 1,))."
        )
    resolved_target_config = target_config if target_config is not None else getattr(target_model, "config", None)
    if layer_ids:
        target_text_config = getattr(resolved_target_config, "text_config", None) or resolved_target_config
        num_target_layers = getattr(target_text_config, "num_hidden_layers", None) or getattr(
            drafter_config, "target_num_hidden_layers", None
        )
        if num_target_layers is not None and int(layer_ids[0]) != int(num_target_layers) - 1:
            raise ValueError(
                f"{type(drafter).__name__} reads target layer {int(layer_ids[0])} "
                f"(target_layer_ids={layer_ids}), but the eSurge runner seeds drafters with the target's "
                f"FINAL hidden state (layer {int(num_target_layers) - 1} of {int(num_target_layers)}). Serving "
                "it would feed the drafter features it was never trained on; train it with "
                f"target_layer_ids=({int(num_target_layers) - 1},)."
            )
    drafter.target_config = resolved_target_config
    if hasattr(drafter, "set_num_draft_tokens"):
        drafter.set_num_draft_tokens(int(num_draft_tokens))
    else:
        drafter.num_draft_tokens = max(1, int(num_draft_tokens))
    return drafter


__all__ = [
    "DraftStep",
    "DrafterProtocol",
    "Gemma4AssistantDrafter",
    "Qwen3_5MTPDrafter",
    "accept_or_reject",
    "resample_rejected",
]
