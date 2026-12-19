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

"""Sampler compilation, caching, and host-side runtime execution for eSurge."""

from __future__ import annotations

import typing as tp
from collections import OrderedDict
from functools import partial

import jax
import numpy
from jax import numpy as jnp
from jax.experimental import multihost_utils
from numpy.typing import DTypeLike

from easydel.inference.sampling_processors import (
    SamplingConstraints,
    apply_sparse_sampling_constraints,
    compact_sampling_constraints,
)
from easydel.utils import ejit

from ...core.sampler import (
    apply_history_penalties_from_counts,
    build_history_token_counts,
    overwrite_token_count_rows,
    sample_top_p_rows,
    update_token_counts,
)
from ...core.sampler import sample_tokens as sample_tokens_fn
from ...core.sampling_metadata import SamplingMetadata
from ..execution_types import StepFunctionInputs
from ..host_sync import device_put_equality_check_redundant, host_payload_broadcast_needed, put_host_payload
from .model_executor import resolve_model_logits_dtype, resolve_serving_vocab_size

if tp.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule

# (attr_name, sample_tokens_arg, dtype, neutral_fill_value) for the 14 SamplerRuntime CPU scratch vectors.
_SAMPLER_BUFFER_SPECS: tuple[tuple[str, str, tp.Any, int | float | bool], ...] = (
    ("_sampler_gather_positions_cpu", "gather_positions_cpu", numpy.int32, 0),
    ("_sampler_sampling_seeds_cpu", "sampling_seeds_cpu", numpy.int32, 0),
    ("_sampler_scatter_positions_cpu", "scatter_positions_cpu", numpy.int32, 0),
    ("_sampler_window_row_indices_cpu", "compact_window_row_indices_cpu", numpy.int32, 0),
    ("_sampler_scheduled_cpu", "compact_scheduled_cpu", numpy.int32, 0),
    ("_sampler_seq_lens_cpu", "compact_seq_lens_cpu", numpy.int32, 0),
    ("_sampler_active_mask_cpu", "compact_active_mask_cpu", numpy.bool_, False),
    ("_sampler_temperature_cpu", "compact_temperature_cpu", numpy.float32, 1.0),
    ("_sampler_top_p_cpu", "compact_top_p_cpu", numpy.float32, 1.0),
    ("_sampler_top_k_cpu", "compact_top_k_cpu", numpy.int32, 0),
    ("_sampler_min_p_cpu", "compact_min_p_cpu", numpy.float32, 0.0),
    ("_sampler_frequency_penalties_cpu", "compact_frequency_penalties_cpu", numpy.float32, 0.0),
    ("_sampler_presence_penalties_cpu", "compact_presence_penalties_cpu", numpy.float32, 0.0),
    ("_sampler_repetition_penalties_cpu", "compact_repetition_penalties_cpu", numpy.float32, 1.0),
)
_PACKED_F32_ARGS = tuple(
    "compact_temperature_cpu compact_top_p_cpu compact_min_p_cpu "
    "compact_frequency_penalties_cpu compact_presence_penalties_cpu compact_repetition_penalties_cpu".split()
)
_PACKED_I32_ARGS = tuple(
    "sampling_seeds_cpu compact_scheduled_cpu compact_seq_lens_cpu "
    "compact_window_row_indices_cpu compact_active_mask_cpu compact_top_k_cpu".split()
)
_GATHER_SCRATCH_SPECS = tuple(
    (attr, attr.removeprefix("_sampler_"), dtype, fill)
    for attr, _arg, dtype, fill in (_SAMPLER_BUFFER_SPECS[3], *_SAMPLER_BUFFER_SPECS[7:])
)


def _sampler_row_split(
    row_sharding: jax.sharding.NamedSharding | None, batch_size: int
) -> tuple[jax.sharding.NamedSharding | None, jax.sharding.NamedSharding | None]:
    """Return ``(row_sharding, replicated)`` when ``batch_size`` divides the mesh, else ``(None, None)``."""
    if row_sharding is None:
        return None, None
    size = int(row_sharding.mesh.size)
    if size <= 1 or int(batch_size) % size:
        return None, None
    return row_sharding, jax.sharding.NamedSharding(row_sharding.mesh, jax.sharding.PartitionSpec())


def _sampler_active_mask(packed_i32: jax.Array, packed_misc_i32: jax.Array, batch_size: int) -> jax.Array:
    """Active rows of a sampler window: inside ``num_requests`` and flagged active."""
    i_reqs = jnp.arange(batch_size, dtype=jnp.int32)
    return (i_reqs < packed_misc_i32[0]) & packed_i32[4][:batch_size].astype(jnp.bool_)


def _sampler_valid_mask(
    packed_i32: jax.Array,
    packed_misc_i32: jax.Array,
    batch_size: int,
    *,
    active_mask: jax.Array | None = None,
) -> jax.Array:
    """Rows that emit a token this step: active, scheduled, and past their prompt."""
    if active_mask is None:
        active_mask = _sampler_active_mask(packed_i32, packed_misc_i32, batch_size)
    emits_next_token = packed_i32[2][:batch_size] >= packed_i32[6][:batch_size]
    return active_mask & (packed_i32[1][:batch_size] > 0) & emits_next_token


def _finalize_sampler_outputs(
    sampled_flat: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    total_tokens: jax.Array,
    replicated: jax.sharding.NamedSharding | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Mask invalid rows to ``-1``, optionally constrain to ``replicated``, and fold ``rng_key``."""
    out_tokens = jnp.where(valid_mask, sampled_flat, -1)
    if replicated is not None:
        out_tokens = jax.lax.with_sharding_constraint(out_tokens, replicated)
        valid_mask = jax.lax.with_sharding_constraint(valid_mask, replicated)
    rng_key = jax.random.fold_in(rng_key, jnp.int32(total_tokens))
    return rng_key, out_tokens, valid_mask


class SamplerExecutor:
    """Compile, cache, and retrieve general, greedy, and plain top-p sampler executables."""

    def __init__(
        self,
        *,
        model: "EasyDeLBaseModule",
        max_model_len: int,
        empty_sharding: jax.sharding.Sharding,
        use_aot_forward: bool,
        cache_capacity: int = 64,
        row_sharding: jax.sharding.NamedSharding | None = None,
        logits_sharding: jax.sharding.Sharding | None = None,
    ) -> None:
        """Initialize the sampler functions and compilation caches."""
        self.model = model
        self.max_model_len = int(max_model_len)
        self._empty_sharding = empty_sharding
        self._logits_sharding = logits_sharding if logits_sharding is not None else empty_sharding
        self.use_aot_forward = bool(use_aot_forward)
        self._row_sharding = row_sharding
        del cache_capacity

        self._sampling_fn = self._build_sampling_fn()
        self._greedy_sampling_fn = self._build_greedy_sampling_fn()
        self._top_p_sampling_fn = build_top_p_sampling_fn(row_sharding)
        self._cache: OrderedDict[tuple[int, int, str, str], tp.Any] = OrderedDict()
        self._top_p_cache: dict[tuple[int, int, str, str], tp.Any] = {}

    def clear_cache(self) -> None:
        """Drop all cached compiled sampler executables."""
        self._cache.clear()
        getattr(self, "_top_p_cache", {}).clear()

    def _cache_put(self, key: tuple[int, int, str, str], value: tp.Any) -> None:
        """Store a compiled sampler under ``key`` and mark it most-recent."""
        self._cache[key] = value
        self._cache.move_to_end(key)

    def _cache_get(self, key: tuple[int, int, str, str]) -> tp.Any:
        """Retrieve a compiled sampler for ``key``, raising ``KeyError`` if absent."""
        value = self._cache[key]
        self._cache.move_to_end(key)
        return value

    def cache_keys(self) -> list[tuple[int, int, str, str]]:
        """Return all currently cached sampler keys."""
        return list(self._cache.keys())

    def cache_key(self, *, padded_num_reqs: int, greedy: bool = False) -> tuple[int, int, str, str]:
        """Return the token-bucket-independent sampler cache key."""
        mode = "aot" if self.use_aot_forward else "jit"
        variant = "sampler_greedy" if greedy else "sampler"
        return (0, int(padded_num_reqs), variant, mode)

    def has(self, key: tuple[int, int, str, str]) -> bool:
        """Return whether ``key`` is compiled and cached."""
        return key in self._cache

    def get_top_p_compiled(self, *, padded_num_reqs: int) -> tp.Any | None:
        """Return the compiled plain top-p sampler for ``padded_num_reqs``, or ``None``."""
        return getattr(self, "_top_p_cache", {}).get(self.cache_key(padded_num_reqs=padded_num_reqs))

    def get_compiled(self, *, num_tokens: int, padded_num_reqs: int, greedy: bool = False) -> tp.Any:
        """Return the pre-compiled sampler executable for ``padded_num_reqs``."""
        del num_tokens
        return self._cache_get(self.cache_key(padded_num_reqs=padded_num_reqs, greedy=greedy))

    def compile(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        inputs: StepFunctionInputs,
        metadata,
        greedy: bool = False,
    ) -> None:
        """Compile and cache the sampler (plus plain top-p companion when ``not greedy``)."""
        del metadata
        key = self.cache_key(padded_num_reqs=padded_num_reqs, greedy=greedy)
        if key in self._cache:
            return

        vocab_size = resolve_serving_vocab_size(self.model)
        logits_dtype = resolve_model_logits_dtype(self.model)
        pnr = int(padded_num_reqs)
        sampler_args = (
            jnp.ones((6, pnr), dtype=jnp.float32, device=self._empty_sharding),
            jnp.zeros((10, pnr), dtype=jnp.int32, device=self._empty_sharding),
            jnp.array([pnr, int(num_tokens)], dtype=jnp.int32, device=self._empty_sharding),
            jnp.zeros((pnr, vocab_size), dtype=logits_dtype, device=self._logits_sharding),
            jax.device_put(inputs.rng_key, self._empty_sharding),
            jnp.zeros(
                (int(inputs.req_num_tokens_full.shape[0]), vocab_size), dtype=jnp.uint32, device=self._empty_sharding
            ),
        )

        sampling_fn = self._greedy_sampling_fn if greedy else self._sampling_fn
        top_p_fn = getattr(self, "_top_p_sampling_fn", None)
        if self.use_aot_forward:
            compiled = sampling_fn.lower(*sampler_args).compile()  # pyright: ignore[reportFunctionMemberAccess]
            if not greedy and top_p_fn is not None:
                self._top_p_cache[key] = top_p_fn.lower(*sampler_args).compile()  # pyright: ignore
            self._cache_put(key, compiled)
            return

        _ = sampling_fn(*sampler_args)
        if not greedy and top_p_fn is not None:
            _ = top_p_fn(*sampler_args)
            self._top_p_cache[key] = top_p_fn
        self._cache_put(key, sampling_fn)

    def _build_greedy_sampling_fn(self) -> tp.Callable[..., tp.Any]:
        """Build an argmax-only sampler for all-greedy, penalty-free windows."""
        row_sharding = getattr(self, "_row_sharding", None)

        @ejit
        def _greedy_sampling_fn(
            packed_f32: jax.Array,
            packed_i32: jax.Array,
            packed_misc_i32: jax.Array,
            logits: jax.Array,
            rng_key: jax.Array,
            token_counts_full: jax.Array,
        ):
            del packed_f32
            with jax.named_scope("easydel/esurge/greedy_sampler_step"):
                batch_size = logits.shape[0]
                split_rows, replicated = _sampler_row_split(row_sharding, batch_size)
                if split_rows is not None:
                    logits = jax.lax.with_sharding_constraint(logits, split_rows)
                sampled_flat = jnp.argmax(logits, axis=-1).astype(jnp.int32)
                valid_mask = _sampler_valid_mask(packed_i32, packed_misc_i32, batch_size)
                rng_key, out_tokens, valid_mask = _finalize_sampler_outputs(
                    sampled_flat, valid_mask, rng_key, packed_misc_i32[1], replicated
                )
                return rng_key, out_tokens, valid_mask, token_counts_full

        return _greedy_sampling_fn

    def _build_sampling_fn(self) -> tp.Callable[..., tp.Any]:
        """Build the general JIT-compiled sampling step with penalties, filters, and per-row seeds."""
        row_sharding = getattr(self, "_row_sharding", None)
        logits_sharding = getattr(self, "_logits_sharding", None)
        needs_unshard_logits = logits_sharding is not None and not getattr(logits_sharding, "is_fully_replicated", True)

        @ejit
        def _sampling_fn(
            packed_f32: jax.Array,
            packed_i32: jax.Array,
            packed_misc_i32: jax.Array,
            logits: jax.Array,
            rng_key: jax.Array,
            token_counts_full: jax.Array,
        ):
            with jax.named_scope("easydel/esurge/sampler_step"):
                batch_size = logits.shape[0]
                split_rows, replicated = _sampler_row_split(row_sharding, batch_size)
                if split_rows is not None:
                    logits = jax.lax.with_sharding_constraint(logits, split_rows)
                elif needs_unshard_logits and row_sharding is not None:
                    logits = jax.lax.with_sharding_constraint(
                        logits,
                        jax.sharding.NamedSharding(row_sharding.mesh, jax.sharding.PartitionSpec()),
                    )

                with jax.named_scope("easydel/esurge/sampler_step/unpack_metadata"):
                    temperatures, top_ps, min_ps, frequency_penalties, presence_penalties, repetition_penalties = (
                        packed_f32[:6]
                    )
                    sampling_seeds, seq_lens, window_row_indices, top_ks = (
                        packed_i32[0],
                        packed_i32[2],
                        packed_i32[3],
                        packed_i32[5],
                    )
                    active_mask = _sampler_active_mask(packed_i32, packed_misc_i32, batch_size)
                    temp = temperatures[:batch_size].reshape(-1, 1).astype(logits.dtype)
                    temp = jnp.where(active_mask[:, None], temp, jnp.ones_like(temp))
                    topp, topk, minp = (
                        top_ps[:batch_size].astype(logits.dtype),
                        top_ks[:batch_size].astype(jnp.int32),
                        min_ps[:batch_size].astype(logits.dtype),
                    )

                with jax.named_scope("easydel/esurge/sampler_step/penalty_flags"):
                    is_all_greedy = jnp.all(jnp.where(active_mask[:, None], temp <= 0.0, True))
                    need_min_p_sampling = jnp.any((minp > 0.0) & active_mask)
                    need_history_penalties = jnp.any(
                        active_mask
                        & (
                            (presence_penalties[:batch_size] != 0.0)
                            | (frequency_penalties[:batch_size] != 0.0)
                            | (repetition_penalties[:batch_size] != 1.0)
                        )
                    )
                    window_rows = window_row_indices[:batch_size].astype(jnp.int32)

                with jax.named_scope("easydel/esurge/sampler_step/apply_history_penalties"):
                    logits = jax.lax.cond(
                        need_history_penalties,
                        lambda legi: apply_history_penalties_from_counts(
                            legi,
                            token_counts=token_counts_full[window_rows],
                            active_mask=active_mask,
                            presence_penalties=presence_penalties[:batch_size],
                            frequency_penalties=frequency_penalties[:batch_size],
                            repetition_penalties=repetition_penalties[:batch_size],
                        ),
                        lambda legi: legi,
                        logits,
                    )

                sampling_metadata = SamplingMetadata(
                    temperatures=temp,
                    top_ps=topp,
                    top_ks=topk,
                    min_ps=minp,
                    sampling_seeds=sampling_seeds[:batch_size],
                    is_all_greedy=is_all_greedy,
                    need_min_p_sampling=need_min_p_sampling,
                    do_penalties=False,
                    linear_penalty=None,
                )

                with jax.named_scope("easydel/esurge/sampler_step/sample_tokens"):
                    per_row_rng = None
                    if packed_i32.shape[0] >= 10:

                        def _make_row_rng(row_seed, low, high, seeded, pos):
                            impl = jax.random.key_impl(rng_key)
                            seeded_key = jax.random.PRNGKey(low.astype(jnp.uint32), impl=impl)
                            if jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
                                seeded_key = jax.random.wrap_key_data(seeded_key, impl=impl)
                            seeded_key = jax.random.fold_in(seeded_key, high.astype(jnp.uint32))
                            seeded_key = jax.random.fold_in(seeded_key, pos)
                            seeded_key = jax.random.fold_in(seeded_key, jnp.int32(0))
                            return jnp.where(seeded, seeded_key, jax.random.fold_in(rng_key, row_seed.astype(jnp.int32)))

                        per_row_rng = jax.vmap(_make_row_rng)(
                            sampling_seeds[:batch_size],
                            packed_i32[7][:batch_size],
                            packed_i32[8][:batch_size],
                            packed_i32[9][:batch_size].astype(jnp.bool_) & active_mask,
                            seq_lens[:batch_size],
                        )
                    sampled_flat = sample_tokens_fn(logits, sampling_metadata, rng_key, per_row_rng=per_row_rng)

                with jax.named_scope("easydel/esurge/sampler_step/valid_mask"):
                    valid_mask = _sampler_valid_mask(packed_i32, packed_misc_i32, batch_size, active_mask=active_mask)
                with jax.named_scope("easydel/esurge/sampler_step/update_token_counts"):
                    token_counts_full = jax.lax.cond(
                        need_history_penalties,
                        lambda counts: update_token_counts(
                            counts, row_indices=window_rows, sampled_tokens=sampled_flat, valid_mask=valid_mask
                        ),
                        lambda counts: counts,
                        token_counts_full,
                    )
                rng_key, out_tokens, valid_mask = _finalize_sampler_outputs(
                    sampled_flat, valid_mask, rng_key, packed_misc_i32[1], replicated
                )
                return rng_key, out_tokens, valid_mask, token_counts_full

        return _sampling_fn


def build_top_p_sampling_fn(row_sharding: jax.sharding.NamedSharding | None) -> tp.Callable[..., tp.Any]:
    """Build the branch-free sampler for plain top-p windows (no penalties, top-k, min-p, or seeds)."""

    def _rows(logits, offset, packed_f32, packed_i32, packed_misc_i32, rng_key):
        rows = logits.shape[0]
        active = _sampler_active_mask(packed_i32, packed_misc_i32, packed_f32.shape[1])
        temp = packed_f32[0].reshape(-1, 1).astype(logits.dtype)
        temp = jnp.where(active[:, None], temp, jnp.ones_like(temp))

        def local(values):
            return jax.lax.dynamic_slice_in_dim(values, offset, rows, axis=0)

        temp = local(temp)
        tokens = sample_top_p_rows(
            logits,
            temp,
            local(packed_f32[1].astype(logits.dtype)),
            local(packed_i32[0]),
            rng_key,
            unroll_search=True,
        )
        greedy = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        return jnp.where(temp[:, 0] <= 0.0, greedy, tokens)

    @ejit
    def _top_p_sampling_fn(packed_f32, packed_i32, packed_misc_i32, logits, rng_key, token_counts_full):
        del token_counts_full
        with jax.named_scope("easydel/esurge/top_p_sampler_step"):
            batch_size = logits.shape[0]
            split_rows, _ = _sampler_row_split(row_sharding, batch_size)
            if split_rows is None:
                if row_sharding is not None:
                    logits = jax.lax.with_sharding_constraint(
                        logits,
                        jax.sharding.NamedSharding(row_sharding.mesh, jax.sharding.PartitionSpec()),
                    )
                sampled = _rows(logits, jnp.int32(0), packed_f32, packed_i32, packed_misc_i32, rng_key)
            else:
                mesh = split_rows.mesh
                axes = tuple(mesh.axis_names)
                per_device = batch_size // int(mesh.size)

                def _local(logits_rows, packed_f32, packed_i32, packed_misc_i32, rng_key):
                    offset = jax.lax.axis_index(axes).astype(jnp.int32) * per_device
                    tokens = _rows(logits_rows, offset, packed_f32, packed_i32, packed_misc_i32, rng_key)
                    return jax.lax.all_gather(tokens, axes, tiled=True)

                replicated = jax.sharding.PartitionSpec()
                sampled = jax.shard_map(
                    _local,
                    mesh=mesh,
                    in_specs=(split_rows.spec, replicated, replicated, replicated, replicated),
                    out_specs=replicated,
                    check_vma=False,
                )(logits, packed_f32, packed_i32, packed_misc_i32, rng_key)
            valid_mask = _sampler_valid_mask(packed_i32, packed_misc_i32, batch_size)
            return _finalize_sampler_outputs(sampled, valid_mask, rng_key, packed_misc_i32[1])

    return _top_p_sampling_fn


def _mask_and_fold_greedy(
    tokens: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    total_tokens: jax.Array,
    padded_num_reqs: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Shared masking and RNG fold-in for greedy token helpers."""
    tokens_i32 = tokens.astype(jnp.int32)
    mask = valid_mask[:padded_num_reqs].astype(jnp.bool_)
    out = jnp.where(mask, tokens_i32, jnp.full_like(tokens_i32, -1))
    return jax.random.fold_in(rng_key, jnp.asarray(total_tokens, dtype=jnp.int32)), out, mask


@partial(jax.jit, static_argnames=("padded_num_reqs",))
def _greedy_argmax_tokens(
    logits: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    total_tokens: jax.Array,
    *,
    padded_num_reqs: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return greedy argmax tokens for prefix-layout decode windows."""
    with jax.named_scope("easydel/esurge/greedy_argmax_tokens"):
        return _mask_and_fold_greedy(
            jnp.argmax(logits[:padded_num_reqs], axis=-1), valid_mask, rng_key, total_tokens, padded_num_reqs
        )


@partial(jax.jit, static_argnames=("padded_num_reqs",))
def _mask_greedy_tokens(
    greedy_tokens: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    total_tokens: jax.Array,
    *,
    padded_num_reqs: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Mask precomputed in-step greedy tokens with ``valid_mask`` without touching logits."""
    with jax.named_scope("easydel/esurge/mask_greedy_tokens"):
        return _mask_and_fold_greedy(greedy_tokens[:padded_num_reqs], valid_mask, rng_key, total_tokens, padded_num_reqs)


@jax.jit
def _take_handoff_tokens(sampled: jax.Array, rows: jax.Array) -> jax.Array:
    """Gather previous-step sampled tokens at ``rows``, filling out-of-bounds indices with 0."""
    return jnp.take(sampled.astype(jnp.int32), rows, axis=0, mode="fill", fill_value=0)


@jax.jit
def _add_handoff_tokens(tokens: jax.Array, more: jax.Array) -> jax.Array:
    """Sum two non-overlapping handoff token gathers."""
    return tokens + more


def gather_handoff_tokens(
    parts: tp.Sequence[jax.Array],
    rows: tp.Sequence[jax.Array],
    sharding: jax.sharding.Sharding,
) -> jax.Array:
    """Gather previous-step sampled tokens across row windows and place with ``sharding``."""
    tokens = None
    for part, part_rows in zip(parts, rows, strict=True):
        taken = _take_handoff_tokens(part, part_rows)
        tokens = taken if tokens is None else _add_handoff_tokens(tokens, taken)
    return jax.device_put(tokens, sharding)


@partial(jax.jit, static_argnames=("rows",))
def _logit_rows_prefix(logits: jax.Array, *, rows: int) -> jax.Array:
    """Return ``logits[:rows]`` as one compiled program per ``(logits.shape[0], rows)`` pair."""
    return logits[:rows]


@jax.jit
def _logit_rows_at(logits: jax.Array, positions: jax.Array) -> jax.Array:
    """Return ``logits[positions]`` as one compiled gather program."""
    return logits[positions]


def _scratch_copy(array: jax.Array) -> jax.Array:
    """Return a fresh copy of ``array`` with its sharding for non-destructive warmup calls."""
    if jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key):
        return jax.random.wrap_key_data(_scratch_copy(jax.random.key_data(array)), impl=jax.random.key_impl(array))
    return jax.device_put(jnp.array(array, copy=True), array.sharding)


def _get_padded_num_reqs_with_upper_limit(x: int, upper_limit: int, min_input_pad: int) -> int:
    """Round ``x`` up to a power of 2 (at least ``min_input_pad``), capped at ``upper_limit``."""
    res = min_input_pad if x <= min_input_pad else 1 << (x - 1).bit_length()
    return min(res, upper_limit)


def _device_put_tree_uniform(tree, sharding):
    """Place every array leaf of ``tree`` on devices with ``sharding``."""
    return jax.tree_util.tree_map(lambda x: jax.device_put(x, sharding) if hasattr(x, "dtype") else x, tree)


def _cpu_vector_size(values: numpy.ndarray) -> int:
    """Return the leading dimension of a CPU scheduler vector."""
    return int(numpy.asarray(values).shape[0])


def _padded_cpu_window(
    values: numpy.ndarray,
    *,
    padded_num_reqs: int,
    dtype: DTypeLike,
    fill_value: int | float | bool,
) -> numpy.ndarray:
    """Return a 1D CPU vector padded (or truncated) to ``padded_num_reqs`` with ``fill_value``."""
    pnr = int(padded_num_reqs)
    array = numpy.asarray(values, dtype=dtype).reshape(-1)
    if array.shape[0] >= pnr:
        return array[:pnr]
    out = numpy.full((pnr,), fill_value, dtype=dtype)
    out[: array.shape[0]] = array
    return out


@jax.jit
def _overwrite_penalty_rows_jit(
    token_counts: jax.Array, row_indices: jax.Array, token_ids: jax.Array, counts: jax.Array
) -> jax.Array:
    with jax.named_scope("easydel/esurge/sampler/overwrite_penalty_rows"):
        return overwrite_token_count_rows(token_counts, row_indices=row_indices, token_ids=token_ids, counts=counts)


@partial(jax.jit, static_argnames=("padded_num_reqs",))
def _scatter_sampler_outputs_jit(
    sampled_tokens: jax.Array,
    valid_mask: jax.Array,
    scatter_positions: jax.Array,
    padded_num_reqs: int,
) -> tuple[jax.Array, jax.Array]:
    with jax.named_scope("easydel/esurge/sampler/scatter_outputs"):
        spill = int(scatter_positions.shape[0])
        full_tokens = jnp.full((int(padded_num_reqs) + spill,), -1, dtype=sampled_tokens.dtype)
        full_valid = jnp.zeros((int(padded_num_reqs) + spill,), dtype=jnp.bool_)
        full_tokens = full_tokens.at[scatter_positions].set(jnp.where(valid_mask, sampled_tokens, -1))
        full_valid = full_valid.at[scatter_positions].set(valid_mask)
        return full_tokens[:padded_num_reqs], full_valid[:padded_num_reqs]


class SamplerRuntime:
    """Host-side sampler scratch buffers, penalty-count state, and per-step ``sample_tokens`` driver."""

    _cpu_vector_size = staticmethod(_cpu_vector_size)
    _padded_cpu_window = staticmethod(_padded_cpu_window)

    def __init__(
        self,
        *,
        sampler_executor: SamplerExecutor,
        vocab_size: int,
        max_num_reqs: int,
        min_input_pad: int = 1,
        sampler_sharding: jax.sharding.Sharding,
        empty_sharding: jax.sharding.Sharding,
        host_payloads_replicated: bool = False,
        request_seeds: tp.Mapping[int, int] | None = None,
    ) -> None:
        """Initialize in-place CPU scratch buffers, penalty counts, and helper JIT programs."""
        self.host_payloads_replicated = bool(host_payloads_replicated)
        self.request_seeds = request_seeds
        self._sampler_executor = sampler_executor
        self._sampler_sharding = sampler_sharding
        self._empty_sharding = empty_sharding
        self.max_num_reqs = int(max_num_reqs)
        self._sampler_vocab_size = int(vocab_size)
        self._sampler_min_input_pad = int(min_input_pad)

        self._sampler_zero_token_counts: jax.Array | None = jnp.zeros(
            (self.max_num_reqs, self._sampler_vocab_size), dtype=jnp.uint32, device=self._sampler_sharding
        )
        self._sampler_zero_window_row_indices = jnp.zeros(
            (self.max_num_reqs,), dtype=jnp.int32, device=self._sampler_sharding
        )
        self._sampler_token_counts: jax.Array | None = self._sampler_zero_token_counts
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False
        self._sampler_penalty_rebuild_token_ids_cpu: numpy.ndarray | None = None
        self._sampler_penalty_rebuild_seq_lens_cpu: numpy.ndarray | None = None

        for attr, _arg, dtype, fill in _SAMPLER_BUFFER_SPECS:
            arr = (
                numpy.zeros((self.max_num_reqs,), dtype=dtype)
                if fill in (0, 0.0, False)
                else numpy.full((self.max_num_reqs,), fill, dtype=dtype)
            )
            setattr(self, attr, arr)

        self._sampler_packed_i32_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_packed_f32_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_packed_misc_i32_cpu = numpy.zeros((2,), dtype=numpy.int32)
        self._sampler_prefix_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_host_payload_cache: tuple[tuple, tuple[jax.Array, jax.Array, jax.Array]] | None = None

        rebuild_vocab_size = self._sampler_vocab_size

        @jax.jit
        def _rebuild_penalty_counts(token_history: jax.Array, seq_lens: jax.Array) -> jax.Array:
            with jax.named_scope("easydel/esurge/sampler/rebuild_penalty_counts"):
                return build_history_token_counts(
                    token_history=token_history,
                    seq_lens=seq_lens.astype(jnp.int32),
                    active_mask=seq_lens > 0,
                    vocab_size=rebuild_vocab_size,
                )

        self._rebuild_penalty_counts = _rebuild_penalty_counts
        self._overwrite_penalty_rows = _overwrite_penalty_rows_jit
        self._scatter_sampler_outputs = _scatter_sampler_outputs_jit

    def _broadcast_and_put(
        self,
        payload: tp.Any,
        sharding: jax.sharding.Sharding,
        *,
        mode: tp.Literal["put", "uniform", "auto"] = "put",
    ) -> tp.Any:
        """Broadcast ``payload`` when multi-host replicated drivers require it, then place on ``sharding``."""
        replicated = getattr(self, "host_payloads_replicated", False)
        broadcast_needed = host_payload_broadcast_needed(replicated)
        if broadcast_needed:
            payload = multihost_utils.broadcast_one_to_all(payload)
        if mode == "uniform":
            return _device_put_tree_uniform(payload, sharding)
        if mode == "auto":
            eff_replicated = True if broadcast_needed else replicated
            if device_put_equality_check_redundant(eff_replicated):
                return put_host_payload(payload, sharding, host_payloads_replicated=eff_replicated)
            return _device_put_tree_uniform(payload, sharding)
        return put_host_payload(payload, sharding, host_payloads_replicated=replicated)

    def _get_zero_token_counts(self) -> jax.Array:
        """Return the zeroed ``[max_num_reqs, vocab_size]`` device array, recreating lazily if released."""
        zeros = self._sampler_zero_token_counts
        if zeros is None:
            zeros = jnp.zeros(
                (self.max_num_reqs, self._sampler_vocab_size), dtype=jnp.uint32, device=self._sampler_sharding
            )
            self._sampler_zero_token_counts = zeros
        return zeros

    def release_device_buffers(self) -> None:
        """Release device-side token-count buffers and payload caches."""
        self._sampler_token_counts = None
        self._sampler_zero_token_counts = None
        self._sampler_host_payload_cache = None
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False

    def invalidate_sampler_penalty_state(
        self,
        token_ids_cpu: numpy.ndarray | None = None,
        seq_lens_cpu: numpy.ndarray | None = None,
    ) -> None:
        """Mark device token counts dirty and optionally record updated host history views."""
        if token_ids_cpu is not None:
            self._sampler_penalty_rebuild_token_ids_cpu = token_ids_cpu
        if seq_lens_cpu is not None:
            self._sampler_penalty_rebuild_seq_lens_cpu = seq_lens_cpu
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False

    def _ensure_sampler_penalty_state(self) -> None:
        """Rebuild device-side per-token frequency counts when dirty."""
        if (
            self._sampler_penalty_state_ready
            and not self._sampler_penalty_state_dirty
            and self._sampler_token_counts is not None
        ):
            return
        if self._sampler_penalty_rebuild_token_ids_cpu is None or self._sampler_penalty_rebuild_seq_lens_cpu is None:
            raise RuntimeError("Sampler penalty state rebuild requested without a full-sequence source.")
        token_history, seq_lens = self._broadcast_and_put(
            (self._sampler_penalty_rebuild_token_ids_cpu, self._sampler_penalty_rebuild_seq_lens_cpu),
            self._sampler_sharding,
            mode="put",
        )
        self._sampler_token_counts = self._rebuild_penalty_counts(token_history, seq_lens)
        self._sampler_penalty_state_dirty = False
        self._sampler_penalty_state_ready = True

    def overwrite_sampler_penalty_rows(self, rows: tp.Sequence[tuple[int, numpy.ndarray, numpy.ndarray]]) -> None:
        """Replace individual device count rows with exact sparse ``(token_ids, counts)`` entries."""
        if not rows:
            return
        self._ensure_sampler_penalty_state()
        num_rows = 1 << (max(1, len(rows)) - 1).bit_length()
        width = 1 << (max(1, max(int(numpy.asarray(ids).size) for _row, ids, _counts in rows)) - 1).bit_length()
        row_indices = numpy.full((num_rows,), self.max_num_reqs, dtype=numpy.int32)
        token_ids = numpy.zeros((num_rows, width), dtype=numpy.int32)
        counts = numpy.zeros((num_rows, width), dtype=numpy.uint32)
        for i, (row, ids, row_counts) in enumerate(rows):
            ids = numpy.asarray(ids, dtype=numpy.int64).reshape(-1)
            row_counts = numpy.asarray(row_counts, dtype=numpy.int64).reshape(-1)
            keep = (ids >= 0) & (ids < self._sampler_vocab_size) & (row_counts > 0)
            n = int(keep.sum())
            row_indices[i] = int(row)
            token_ids[i, :n] = ids[keep]
            counts[i, :n] = row_counts[keep]
        row_indices_dev, token_ids_dev, counts_dev = self._broadcast_and_put(
            (row_indices, token_ids, counts), self._sampler_sharding, mode="uniform"
        )
        self._sampler_token_counts = self._overwrite_penalty_rows(
            self._sampler_token_counts, row_indices_dev, token_ids_dev, counts_dev
        )

    def _plain_top_p_sampler(
        self,
        *,
        sampler_padded_num_reqs: int,
        need_penalties: bool,
        packed_f32: numpy.ndarray,
        packed_i32: numpy.ndarray,
        num_reqs: int,
    ) -> tp.Any | None:
        """Return the compiled plain top-p sampler if the window qualifies, else ``None``."""
        if need_penalties or num_reqs <= 0:
            return None
        f32 = packed_f32[:3, :num_reqs]
        live = packed_i32[4, :num_reqs] != 0
        sampled = live & (f32[0] > 0.0)
        blocked = (sampled & (f32[1] >= 1.0)) | (packed_i32[5, :num_reqs] > 0) | (f32[2] > 0.0)
        if packed_i32.shape[0] >= 10:
            blocked |= packed_i32[9, :num_reqs] != 0
        if not sampled.any() or (live & blocked).any():
            return None
        getter = getattr(self._sampler_executor, "get_top_p_compiled", None)
        return None if getter is None else getter(padded_num_reqs=int(sampler_padded_num_reqs))

    def warm_compaction_programs(
        self,
        *,
        logits_buckets: tp.Sequence[int],
        sampler_buckets: tp.Sequence[int],
        logits_dtype: DTypeLike,
        logits_sharding: jax.sharding.Sharding,
        rng_key: jax.Array,
    ) -> list[jax.Array]:
        """Pre-warm sampler compaction, constraint, penalty-rebuild, and scatter programs on scratch inputs."""
        vocab = self._sampler_vocab_size
        key = _scratch_copy(rng_key)
        counts = jnp.zeros((self.max_num_reqs, vocab), dtype=jnp.uint32, device=self._sampler_sharding)
        history = self._sampler_penalty_rebuild_token_ids_cpu
        lengths = self._sampler_penalty_rebuild_seq_lens_cpu
        if history is not None and lengths is not None:
            self._rebuild_penalty_counts.lower(  # pyright: ignore[reportFunctionMemberAccess]
                jax.ShapeDtypeStruct(
                    history.shape, jax.dtypes.canonicalize_dtype(history.dtype), sharding=self._sampler_sharding
                ),
                jax.ShapeDtypeStruct(
                    lengths.shape, jax.dtypes.canonicalize_dtype(lengths.dtype), sharding=self._sampler_sharding
                ),
            ).compile()
        empty = numpy.zeros((0,), dtype=numpy.int32)
        constraint = SamplingConstraints(
            bias_rows=numpy.zeros((1,), dtype=numpy.int32),
            bias_tokens=numpy.zeros((1,), dtype=numpy.int32),
            bias_values=numpy.zeros((1,), dtype=numpy.float32),
            restricted_rows=empty,
            allowed_rows=empty,
            allowed_tokens=empty,
            banned_rows=empty,
            banned_tokens=empty,
        )
        outputs: list[jax.Array] = []
        sampler_sizes = sorted({int(b) for b in sampler_buckets if int(b) > 0})
        logits_sizes = sorted({int(b) for b in logits_buckets if int(b) > 0})
        for m in logits_sizes:
            logits = jnp.zeros((m, vocab), dtype=logits_dtype, device=logits_sharding)
            req_num_tokens = numpy.zeros((max(m, self.max_num_reqs),), dtype=numpy.int32)
            for s in (b for b in sampler_sizes if b <= m):
                lead = numpy.arange(s, dtype=numpy.int32)
                shifted = (lead + 1) % m
                ones_i32, zeros_i32 = numpy.ones((s,), dtype=numpy.int32), numpy.zeros((s,), dtype=numpy.int32)
                ones_f32, zeros_f32 = numpy.ones((s,), dtype=numpy.float32), numpy.zeros((s,), dtype=numpy.float32)
                base_kw: dict[str, tp.Any] = dict(
                    sampler_padded_num_reqs=s,
                    sampler_num_reqs=s,
                    sampler_total_tokens=s,
                    req_num_tokens_full_cpu=req_num_tokens,
                    logits=logits,
                    rng_key=key,
                    compact_scheduled_cpu=ones_i32,
                    compact_seq_lens_cpu=ones_i32,
                    compact_active_mask_cpu=numpy.ones((s,), dtype=numpy.bool_),
                    compact_top_p_cpu=ones_f32,
                    compact_top_k_cpu=zeros_i32,
                    compact_min_p_cpu=zeros_f32,
                    compact_frequency_penalties_cpu=zeros_f32,
                    compact_presence_penalties_cpu=zeros_f32,
                    compact_repetition_penalties_cpu=ones_f32,
                    need_penalties=False,
                    token_counts_full=counts,
                )
                for positions, temperature, constraints in (
                    (lead, 1.0, None),
                    (shifted, 1.0, None),
                    (lead, 0.0, None),
                    (shifted, 0.0, None),
                    (lead, 1.0, constraint),
                ):
                    _, tokens, _, _ = self.sample_tokens(
                        m,
                        m,
                        gather_positions_cpu=positions,
                        sampling_seeds_cpu=positions,
                        scatter_positions_cpu=positions,
                        compact_window_row_indices_cpu=positions,
                        compact_temperature_cpu=numpy.full((s,), temperature, dtype=numpy.float32),
                        sampling_constraints=constraints,
                        **base_kw,
                    )
                    outputs.append(tokens)

        replicated = getattr(self, "host_payloads_replicated", False)
        for r in sampler_sizes:
            for s in (b for b in sampler_sizes if b <= r):
                scatter_pos = put_host_payload(
                    numpy.arange(s, dtype=numpy.int32), self._sampler_sharding, host_payloads_replicated=replicated
                )
                scattered_toks, _ = self._scatter_sampler_outputs(
                    jnp.zeros((s,), dtype=jnp.int32, device=self._sampler_sharding),
                    jnp.zeros((s,), dtype=jnp.bool_, device=self._sampler_sharding),
                    scatter_pos,
                    padded_num_reqs=r,
                )
                outputs.append(scattered_toks)
        jax.block_until_ready(outputs)
        return outputs

    def _prepare_compact_sampler_window(
        self,
        *,
        padded_num_reqs: int,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        window_row_indices_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        temperature_cpu: numpy.ndarray,
        top_p_cpu: numpy.ndarray,
        top_k_cpu: numpy.ndarray,
        min_p_cpu: numpy.ndarray,
        frequency_penalties_cpu: numpy.ndarray,
        presence_penalties_cpu: numpy.ndarray,
        repetition_penalties_cpu: numpy.ndarray,
    ) -> tuple[int, int, int]:
        """Compact active, scheduled rows in place into the 14 ``_sampler_*_cpu`` scratch buffers."""
        padded_num_reqs = int(padded_num_reqs)
        scheduled_window = self._padded_cpu_window(
            scheduled_full_cpu, padded_num_reqs=padded_num_reqs, dtype=numpy.int32, fill_value=0
        )
        active_window = self._padded_cpu_window(
            active_mask_full_cpu, padded_num_reqs=padded_num_reqs, dtype=numpy.bool_, fill_value=False
        )
        available_count = min(
            padded_num_reqs,
            self._cpu_vector_size(scheduled_full_cpu),
            self._cpu_vector_size(active_mask_full_cpu),
            self._cpu_vector_size(window_row_indices_cpu),
            self._cpu_vector_size(num_computed_tokens_cpu),
        )
        if available_count < padded_num_reqs:
            active_window[available_count:] = False
        sample_positions = numpy.flatnonzero(active_window & (scheduled_window > 0))
        sample_count = int(sample_positions.size)
        if sample_count <= 0:
            raise RuntimeError("Sampler compaction found no scheduled active rows for a non-empty execution window.")

        sampler_padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
            sample_count,
            upper_limit=padded_num_reqs,
            min_input_pad=int(getattr(self, "_sampler_min_input_pad", 1)),
        )

        # Reset all scratch slices in place so back-references stay valid.
        for attr, _arg, _dtype, fill in _SAMPLER_BUFFER_SPECS:
            getattr(self, attr)[:sampler_padded_num_reqs] = fill
        tail_ids = padded_num_reqs + numpy.arange(sampler_padded_num_reqs, dtype=numpy.int32)
        self._sampler_sampling_seeds_cpu[:sampler_padded_num_reqs] = tail_ids
        self._sampler_scatter_positions_cpu[:sampler_padded_num_reqs] = tail_ids

        self._sampler_gather_positions_cpu[:sample_count] = sample_positions
        self._sampler_sampling_seeds_cpu[:sample_count] = sample_positions
        self._sampler_scatter_positions_cpu[:sample_count] = sample_positions
        self._sampler_scheduled_cpu[:sample_count] = scheduled_window[sample_positions]
        computed_window = self._padded_cpu_window(
            num_computed_tokens_cpu, padded_num_reqs=padded_num_reqs, dtype=numpy.int32, fill_value=0
        )
        self._sampler_seq_lens_cpu[:sample_count] = (
            computed_window[sample_positions] + scheduled_window[sample_positions]
        )
        self._sampler_active_mask_cpu[:sample_count] = True

        loc = locals()
        for attr, arg, dtype, fill in _GATHER_SCRATCH_SPECS:
            padded = self._padded_cpu_window(loc[arg], padded_num_reqs=padded_num_reqs, dtype=dtype, fill_value=fill)
            getattr(self, attr)[:sample_count] = padded[sample_positions]

        return sample_count, sampler_padded_num_reqs, int(self._sampler_scheduled_cpu[:sample_count].sum())

    def sample_tokens(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        *,
        sampler_padded_num_reqs: int,
        sampler_num_reqs: int,
        sampler_total_tokens: int,
        req_num_tokens_full_cpu: numpy.ndarray,
        logits: jax.Array,
        rng_key: jax.Array,
        gather_positions_cpu: numpy.ndarray | None = None,
        sampling_seeds_cpu: numpy.ndarray | None = None,
        scatter_positions_cpu: numpy.ndarray | None = None,
        compact_window_row_indices_cpu: numpy.ndarray | None = None,
        compact_scheduled_cpu: numpy.ndarray | None = None,
        compact_seq_lens_cpu: numpy.ndarray | None = None,
        compact_active_mask_cpu: numpy.ndarray | None = None,
        compact_temperature_cpu: numpy.ndarray | None = None,
        compact_top_p_cpu: numpy.ndarray | None = None,
        compact_top_k_cpu: numpy.ndarray | None = None,
        compact_min_p_cpu: numpy.ndarray | None = None,
        compact_frequency_penalties_cpu: numpy.ndarray | None = None,
        compact_presence_penalties_cpu: numpy.ndarray | None = None,
        compact_repetition_penalties_cpu: numpy.ndarray | None = None,
        need_penalties: bool,
        sampling_constraints: SamplingConstraints | None = None,
        token_counts_full: jax.Array | None = None,
        logits_gather_positions_cpu: numpy.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Run the compiled sampler over compact active rows and scatter back to ``padded_num_reqs``."""
        loc = locals()
        bufs = {
            arg: (getattr(self, attr) if loc[arg] is None else loc[arg]) for attr, arg, _, _ in _SAMPLER_BUFFER_SPECS
        }
        gather_positions_cpu = bufs["gather_positions_cpu"]
        scatter_positions_cpu = bufs["scatter_positions_cpu"]
        compact_window_row_indices_cpu = bufs["compact_window_row_indices_cpu"]

        spnr = int(sampler_padded_num_reqs)
        sampler_active = bufs["compact_active_mask_cpu"][:spnr].astype(numpy.bool_, copy=False)
        use_greedy_sampler = bool(
            not need_penalties
            and numpy.all(numpy.where(sampler_active, bufs["compact_temperature_cpu"][:spnr] <= 0.0, True))
        )
        sampler_fn = self._sampler_executor.get_compiled(
            num_tokens=num_tokens, padded_num_reqs=spnr, greedy=use_greedy_sampler
        )
        sampler_sharding = getattr(self, "_sampler_sharding", self._empty_sharding)
        if token_counts_full is None:
            if need_penalties:
                self._ensure_sampler_penalty_state()
            if self._sampler_penalty_state_ready and self._sampler_token_counts is not None:
                token_counts_full = self._sampler_token_counts
            else:
                token_counts_full = self._get_zero_token_counts()

        if spnr not in self._sampler_packed_i32_cpu_by_reqs:
            self._sampler_packed_i32_cpu_by_reqs[spnr] = numpy.zeros((10, spnr), dtype=numpy.int32)
        if spnr not in self._sampler_packed_f32_cpu_by_reqs:
            self._sampler_packed_f32_cpu_by_reqs[spnr] = numpy.zeros((6, spnr), dtype=numpy.float32)
        sampler_packed_i32 = self._sampler_packed_i32_cpu_by_reqs[spnr]
        sampler_packed_f32 = self._sampler_packed_f32_cpu_by_reqs[spnr]
        for row_idx, arg in enumerate(_PACKED_F32_ARGS):
            sampler_packed_f32[row_idx] = bufs[arg][:spnr]
        for row_idx, arg in enumerate(_PACKED_I32_ARGS):
            arr = bufs[arg][:spnr]
            sampler_packed_i32[row_idx] = arr.astype(numpy.int32) if arg == "compact_active_mask_cpu" else arr
        sampler_packed_i32[6].fill(0)
        live_count = int(sampler_num_reqs)
        if live_count > 0:
            sampler_packed_i32[6, :live_count] = req_num_tokens_full_cpu[gather_positions_cpu[:live_count]]
        sampler_packed_i32[7:10].fill(0)
        request_seeds = getattr(self, "request_seeds", None)
        if request_seeds:
            seed_words = sampler_packed_i32[7:9].view(numpy.uint32)
            for local_row in range(live_count):
                seed = request_seeds.get(int(compact_window_row_indices_cpu[local_row]))
                if seed is not None:
                    unsigned_seed = int(seed) & ((1 << 64) - 1)
                    seed_words[0, local_row] = unsigned_seed & 0xFFFFFFFF
                    seed_words[1, local_row] = unsigned_seed >> 32
                    sampler_packed_i32[9, local_row] = 1
        self._sampler_packed_misc_i32_cpu[0] = numpy.int32(live_count)
        self._sampler_packed_misc_i32_cpu[1] = numpy.int32(sampler_total_tokens)

        top_p_fn = (
            None
            if use_greedy_sampler
            else self._plain_top_p_sampler(
                sampler_padded_num_reqs=spnr,
                need_penalties=need_penalties,
                packed_f32=sampler_packed_f32,
                packed_i32=sampler_packed_i32,
                num_reqs=live_count,
            )
        )

        # Bypass local host-payload cache whenever multi-host broadcast is required.
        replicated = getattr(self, "host_payloads_replicated", False)
        broadcast_needed = host_payload_broadcast_needed(replicated)
        payload_key = None
        cached_payload = None
        if not broadcast_needed:
            payload_key = (
                sampler_packed_f32.shape,
                sampler_packed_f32.tobytes(),
                sampler_packed_i32.tobytes(),
                self._sampler_packed_misc_i32_cpu.tobytes(),
                sampler_sharding,
            )
            cached_payload = getattr(self, "_sampler_host_payload_cache", None)
        if cached_payload is not None and cached_payload[0] == payload_key:
            packed_f32, packed_i32, packed_misc_i32 = cached_payload[1]
        else:
            sampler_host_payload = (
                sampler_packed_f32.copy(),
                sampler_packed_i32.copy(),
                self._sampler_packed_misc_i32_cpu.copy(),
            )
            with jax.named_scope("easydel/esurge/sampler/place_metadata"):
                packed_f32, packed_i32, packed_misc_i32 = self._broadcast_and_put(
                    sampler_host_payload, sampler_sharding, mode="auto"
                )
            if not broadcast_needed:
                self._sampler_host_payload_cache = (payload_key, (packed_f32, packed_i32, packed_misc_i32))

        sampler_prefix = self._sampler_prefix_cpu_by_reqs.get(spnr)
        if sampler_prefix is None:
            sampler_prefix = numpy.arange(spnr, dtype=numpy.int32)
            self._sampler_prefix_cpu_by_reqs[spnr] = sampler_prefix
        logits_gather_cpu = gather_positions_cpu if logits_gather_positions_cpu is None else logits_gather_positions_cpu
        prefix_gather_layout = live_count == 0 or (
            spnr <= int(logits.shape[0])
            and numpy.array_equal(logits_gather_cpu[:live_count], sampler_prefix[:live_count])
        )
        prefix_scatter_layout = live_count == 0 or (
            spnr <= int(padded_num_reqs)
            and numpy.array_equal(scatter_positions_cpu[:live_count], sampler_prefix[:live_count])
        )
        with jax.named_scope("easydel/esurge/sampler/gather_logits"):
            if prefix_gather_layout:
                compact_logits = logits if spnr == int(logits.shape[0]) else _logit_rows_prefix(logits, rows=spnr)
            else:
                logits_sharding = logits.sharding
                gather_positions = put_host_payload(
                    logits_gather_cpu[:spnr].copy(), sampler_sharding, host_payloads_replicated=replicated
                )
                gather_sharding: jax.sharding.Sharding = (
                    jax.sharding.NamedSharding(logits_sharding.mesh, jax.sharding.PartitionSpec())
                    if isinstance(logits_sharding, jax.sharding.NamedSharding)
                    else logits_sharding
                )
                compact_logits = _logit_rows_at(logits, jax.device_put(gather_positions, gather_sharding))

        constraints = compact_sampling_constraints(gather_positions_cpu[:spnr], sampling_constraints)
        if constraints is not None:
            with jax.named_scope("easydel/esurge/sampler/constraints"):
                placed = put_host_payload(constraints, sampler_sharding, host_payloads_replicated=replicated)
                compact_logits = apply_sparse_sampling_constraints(compact_logits, *placed)

        target_logits_sharding = getattr(self._sampler_executor, "_logits_sharding", sampler_sharding)
        if getattr(compact_logits, "sharding", None) != target_logits_sharding:
            compact_logits = jax.device_put(compact_logits, target_logits_sharding)

        with jax.named_scope("easydel/esurge/sampler/run_jit"):
            if top_p_fn is not None:
                rng_key, compact_tokens, compact_valid_mask = top_p_fn(
                    packed_f32, packed_i32, packed_misc_i32, compact_logits, rng_key, token_counts_full
                )
            else:
                rng_key, compact_tokens, compact_valid_mask, token_counts_full = sampler_fn(
                    packed_f32, packed_i32, packed_misc_i32, compact_logits, rng_key, token_counts_full
                )
        if prefix_scatter_layout and spnr == int(padded_num_reqs):
            return rng_key, compact_tokens, compact_valid_mask, token_counts_full
        with jax.named_scope("easydel/esurge/sampler/scatter_to_model_rows"):
            scatter_positions = put_host_payload(
                scatter_positions_cpu[:spnr].copy(), sampler_sharding, host_payloads_replicated=replicated
            )
            out_tokens_full, valid_mask_full = self._scatter_sampler_outputs(
                compact_tokens, compact_valid_mask, scatter_positions, padded_num_reqs=padded_num_reqs
            )
        return rng_key, out_tokens_full, valid_mask_full, token_counts_full
