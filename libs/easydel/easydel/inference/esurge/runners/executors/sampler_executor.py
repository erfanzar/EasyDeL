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

"""Sampler compilation/execution for eSurge.

This module isolates the token-sampling portion of an eSurge step, separating
it from the model forward pass. The SamplerExecutor compiles and caches
sampler function variants keyed by (num_tokens, padded_num_reqs).

The sampler handles:
    - Temperature-based sampling (greedy when temperature <= 0)
    - Top-k filtering (restricts to k most likely tokens)
    - Top-p (nucleus) sampling (restricts by cumulative probability)
    - Min-p filtering (filters tokens below a threshold)
    - RNG state management (fold_in based on total tokens)
    - Valid mask computation (determines which requests get tokens)

Separation Benefits:
    - Allows model forward pass and sampling to be independently optimized
    - Enables async scheduling where sampling overlaps with next forward pass
    - Reduces compilation variants (sampler compilation is lighter than model)
    - Simplifies debugging and profiling of sampling behavior

Classes:
    SamplerExecutor: Manages compilation, caching, and execution of the
        token sampling function.
    SamplerRuntime: Owns the host-side sampler scratch buffers, penalty-count
        state, and the per-step sampler wrapper used by ExecutionManager.

Example:
    >>> executor = SamplerExecutor(
    ...     model=model,
    ...     max_model_len=8192,
    ...     empty_sharding=sharding,
    ...     use_aot_forward=True,
    ... )
    >>>
    >>> # Compile for expected configurations
    >>> executor.compile(
    ...     num_tokens=256,
    ...     padded_num_reqs=16,
    ...     inputs=dummy_inputs,
    ...     metadata=batch_metadata,
    ... )
    >>>
    >>> # Execute sampling
    >>> sampler_fn = executor.get_compiled(num_tokens=256, padded_num_reqs=16)
    >>> rng_key, tokens, valid_mask = sampler_fn(
    ...     metadata,
    ...     req_num_tokens,
    ...     active_mask,
    ...     logits,
    ...     rng_key,
    ...     token_history,
    ... )
"""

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


def _sampler_row_split(
    row_sharding: jax.sharding.NamedSharding | None, batch_size: int
) -> tuple[jax.sharding.NamedSharding | None, jax.sharding.NamedSharding | None]:
    """``(rows, replicated)`` shardings of a sampler step over ``batch_size`` rows, or ``(None, None)``.

    The rows are split only when ``row_sharding`` is set and ``batch_size`` divides over its mesh; ``replicated`` is
    the same mesh's fully replicated sharding, which the per-row outputs return to.
    """
    if row_sharding is None:
        return None, None
    size = int(row_sharding.mesh.size)
    if size <= 1 or int(batch_size) % size:
        return None, None
    return row_sharding, jax.sharding.NamedSharding(row_sharding.mesh, jax.sharding.PartitionSpec())


class _DirectAotSamplerCaller:
    """Direct PJRT execution fastpath over an AOT-compiled sampler executable.

    In steady-state stochastic decode, four of the six sampler inputs
    (``packed_f32``, ``packed_i32``, ``packed_misc_i32``, ``token_counts_full``)
    are pointer-identical step over step. Bypassing C++ ``pjit`` PyTree
    flattening and ``CallSignature`` hashing avoids per-step Python/C++ dispatch
    overhead on every stochastic decode step while falling back transparently
    to ``compiled(*args)`` on any precondition or type mismatch (e.g. typed
    PRNG keys or active tracing).
    """

    __slots__ = (
        "_arg_slot_info",
        "_arg_slots",
        "_array_impl_type",
        "_bufs",
        "_compiled",
        "_handlers",
        "_in_dtypes",
        "_in_layouts",
        "_in_shapes",
        "_in_shardings",
        "_jax_config",
        "_jax_core",
        "_jax_dispatch",
        "_n_inputs",
        "_ok_shardings",
        "_prev_bufs",
        "_prev_leaves",
        "_reuse_semantics",
        "_shard_args",
        "_single_output",
        "_xla_executable",
    )

    @classmethod
    def try_wrap(cls, compiled: tp.Any, *, num_inputs: int, num_outputs: int, single_output: bool = False) -> tp.Any:
        """Wrap an AOT ``jax.stages.Compiled`` sampler executable when all fastpath preconditions hold."""
        try:
            from jax._src import config as jax_config
            from jax._src import core as jax_core
            from jax._src import dispatch as jax_dispatch
            from jax._src.interpreters import pxla
            from jax._src.lib import xla_client as xc
        except Exception:
            return compiled

        params = getattr(compiled, "_params", None)
        mesh_exe = getattr(compiled, "_executable", None)
        if params is None or mesh_exe is None or getattr(params, "is_high", False):
            return compiled

        unsafe_call = getattr(mesh_exe, "unsafe_call", None)
        if not isinstance(unsafe_call, pxla.ExecuteReplicated):
            return compiled
        if (
            unsafe_call.ordered_effects
            or unsafe_call.has_unordered_effects
            or unsafe_call.has_host_callbacks
            or unsafe_call.mut is not None
            or unsafe_call.pgle_profiler is not None
        ):
            return compiled

        xla_executable = getattr(unsafe_call, "xla_executable", None)
        in_handler = getattr(unsafe_call, "in_handler", None)
        out_handler = getattr(unsafe_call, "out_handler", None)
        if xla_executable is None or in_handler is None or out_handler is None:
            return compiled

        handlers = getattr(out_handler, "handlers", None)
        if handlers is None or len(handlers) != int(num_outputs):
            return compiled

        expected_out_tree = (
            jax.tree_util.tree_structure(0)
            if (single_output and int(num_outputs) == 1)
            else jax.tree_util.tree_structure(tuple([0] * int(num_outputs)))
        )
        if getattr(params, "out_tree", None) != expected_out_tree:
            return compiled

        in_tree = getattr(params, "in_tree", None)
        if in_tree is None:
            return compiled
        expected_in_tree = jax.tree_util.tree_structure((tuple([0] * int(num_inputs)), {}))
        if in_tree != expected_in_tree:
            return compiled

        kept_var_idx = getattr(unsafe_call, "kept_var_idx", None)
        if kept_var_idx is None:
            return compiled
        kept_sorted = sorted(int(i) for i in kept_var_idx)
        in_avals = getattr(mesh_exe, "in_avals", None)
        in_shardings = getattr(in_handler, "in_shardings", None)
        in_layouts = getattr(in_handler, "in_layouts", None)
        if (
            in_avals is None
            or in_shardings is None
            or in_layouts is None
            or not (len(kept_sorted) == len(in_avals) == len(in_shardings) == len(in_layouts))
        ):
            return compiled

        const_args = list(getattr(params, "const_args", ()))
        n_const = len(const_args)
        const_slots: list[tuple[int, int]] = []
        arg_slots: list[tuple[int, int]] = []
        for pos, raw_idx in enumerate(kept_sorted):
            if raw_idx < n_const:
                const_slots.append((pos, raw_idx))
            elif raw_idx < n_const + int(num_inputs):
                arg_slots.append((pos, raw_idx - n_const))
            else:
                return compiled

        bufs: list[tp.Any] = [None] * len(kept_sorted)
        reuse_semantics = xc.ArrayCopySemantics.REUSE_INPUT
        if const_slots:
            try:
                sharded_consts = mesh_exe.shard_const_args(const_args)
                c_vals = [sharded_consts[raw_idx] for _, raw_idx in const_slots]
                c_shardings = [in_shardings[pos] for pos, _ in const_slots]
                c_layouts = [in_layouts[pos] for pos, _ in const_slots]
                c_bufs = pxla.shard_args(c_shardings, c_layouts, [reuse_semantics] * len(const_slots), c_vals)
                for (pos, _), c_buf in zip(const_slots, c_bufs, strict=True):
                    bufs[pos] = c_buf
            except Exception:
                return compiled

        in_shapes_t = tuple(tuple(a.shape) for a in in_avals)
        in_dtypes_t = tuple(a.dtype for a in in_avals)
        in_shardings_t = tuple(in_shardings)
        in_layouts_t = tuple(in_layouts)

        self = cls.__new__(cls)
        self._compiled = compiled
        self._xla_executable = xla_executable
        self._handlers = handlers
        self._bufs = bufs
        self._n_inputs = int(num_inputs)
        self._arg_slots = tuple(arg_slots)
        self._arg_slot_info = tuple(
            (
                k,
                pos,
                a_idx,
                in_shapes_t[pos],
                in_dtypes_t[pos],
                in_shardings_t[pos],
                in_layouts_t[pos],
                not (int(num_inputs) == 6 and a_idx in (3, 4)),
            )
            for k, (pos, a_idx) in enumerate(arg_slots)
        )
        self._ok_shardings = [in_shardings_t[pos] for pos, _ in arg_slots]
        self._in_shapes = in_shapes_t
        self._in_dtypes = in_dtypes_t
        self._in_shardings = in_shardings_t
        self._in_layouts = in_layouts_t
        self._prev_leaves = [None] * len(arg_slots)
        self._prev_bufs = [None] * len(arg_slots)
        self._shard_args = pxla.shard_args
        self._single_output = bool(single_output and int(num_outputs) == 1)
        self._reuse_semantics = reuse_semantics
        self._array_impl_type = xc.ArrayImpl
        self._jax_core = jax_core
        self._jax_dispatch = jax_dispatch
        self._jax_config = jax_config
        return self

    def clear_bound_args(self) -> None:
        """Release cached non-donated device references held across calls."""
        for i in range(len(self._prev_leaves)):
            self._prev_leaves[i] = None
            self._prev_bufs[i] = None
            self._ok_shardings[i] = self._arg_slot_info[i][5]
        for pos, _ in self._arg_slots:
            self._bufs[pos] = None

    def _clear_arg_bufs(self) -> None:
        bufs = self._bufs
        for pos, _ in self._arg_slots:
            bufs[pos] = None

    def __call__(self, *args: tp.Any) -> tuple[tp.Any, ...]:
        if (
            len(args) != self._n_inputs
            or not self._jax_core.trace_state_clean()
            or self._jax_dispatch.needs_check_special()
            or self._jax_config.no_execution.value
        ):
            return self._compiled(*args)

        bufs = self._bufs
        arr_t = self._array_impl_type
        prev_leaves = self._prev_leaves
        prev_bufs = self._prev_bufs
        ok_shardings = self._ok_shardings
        for k, pos, a_idx, exp_shape, exp_dtype, exp_sharding, exp_layout, cacheable in self._arg_slot_info:
            leaf = args[a_idx]
            if cacheable and leaf is prev_leaves[k] and not prev_bufs[k].is_deleted():
                bufs[pos] = prev_bufs[k]
                continue
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != exp_shape
                or leaf.dtype != exp_dtype
            ):
                self._clear_arg_bufs()
                return self._compiled(*args)
            leaf_sharding = leaf.sharding
            if leaf_sharding is ok_shardings[k] or leaf_sharding is exp_sharding:
                sharding_ok = True
            elif leaf_sharding == exp_sharding:
                ok_shardings[k] = leaf_sharding
                sharding_ok = True
            else:
                sharding_ok = False
            if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                buf = leaf
            else:
                try:
                    buf = self._shard_args([exp_sharding], [exp_layout], [self._reuse_semantics], [leaf])[0]
                except Exception:
                    self._clear_arg_bufs()
                    return self._compiled(*args)
            if cacheable:
                prev_leaves[k] = leaf
                prev_bufs[k] = buf
            bufs[pos] = buf

        try:
            results = self._xla_executable.execute_sharded(bufs)
            out = results.consume_with_handlers(self._handlers)
        finally:
            self._clear_arg_bufs()
        return out[0] if self._single_output else tuple(out)

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._compiled, name)


class SamplerExecutor:
    """Compile, cache, and execute the token sampling step.

    The SamplerExecutor manages compilation and execution of the sampler
    function, which converts model logits into sampled tokens. It maintains
    compiled function variants for different input dimensions until the cache
    is explicitly cleared.

    The sampler function performs:
        1. Extract sampling parameters (temperature, top_k, top_p, min_p)
        2. Apply temperature scaling to logits
        3. Apply filtering (top_k, top_p, min_p) as configured
        4. Sample from the filtered distribution (or argmax for greedy)
        5. Compute validity mask for active requests
        6. Update RNG state for next iteration

    Attributes:
        model (EasyDeLBaseModule): The model instance (used for dtype/config).
        max_model_len (int): Maximum sequence length for buffer sizing.
        use_aot_forward (bool): Whether to use AOT compilation.

    Example:
        >>> executor = SamplerExecutor(
        ...     model=model,
        ...     max_model_len=8192,
        ...     empty_sharding=sharding,
        ...     use_aot_forward=True,
        ... )
        >>> sampler_fn = executor.get_compiled(num_tokens=256, padded_num_reqs=16)
        >>> rng_key, tokens, valid = sampler_fn(
        ...     batch_metadata,
        ...     req_num_tokens,
        ...     active_mask,
        ...     logits,
        ...     rng_key,
    ...     token_counts_full,
    ...     window_row_indices,
    ... )
    """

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
        """Initialize the SamplerExecutor.

        Args:
            model: The EasyDeL model instance. Used to access dtype and
                configuration (especially vocab_size).
            max_model_len: Maximum sequence length supported. Used for
                buffer sizing and validation.
            empty_sharding: Default JAX sharding for replicated arrays.
                Applied to scalar outputs and intermediate buffers.
            use_aot_forward: If True, use ahead-of-time compilation via
                lower().compile() for predictable latency. If False, use
                JIT compilation on first call.
            cache_capacity: Deprecated compatibility argument. Compiled
                variants are retained until ``clear_cache()`` is called.
            row_sharding: Optional sharding of the ``[rows, vocab]`` logits
                over their rows (``P(all mesh axes)``). When the padded row
                count divides over its mesh, every device samples only its own
                rows of the replicated logits and the sampled tokens are
                gathered back; each row's computation is unchanged. ``None``
                samples every row on every device.
        """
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
        # Plain top-p programs, compiled together with the general sampler of the same key (see ``compile``).
        self._top_p_cache: dict[tuple[int, int, str, str], tp.Any] = {}

    def clear_bound_args(self) -> None:
        """Release cached device references held inside AOT sampler wrappers."""
        for cache in (self._cache, getattr(self, "_top_p_cache", None)):
            if cache is None:
                continue
            for entry in cache.values():
                clear_fn = getattr(entry, "clear_bound_args", None)
                if callable(clear_fn):
                    clear_fn()

    def clear_cache(self) -> None:
        """Clear all cached compiled functions.

        Removes all entries from the compilation cache, forcing recompilation
        on subsequent calls. Useful when model weights change or when memory
        needs to be freed.
        """
        self.clear_bound_args()
        self._cache.clear()
        getattr(self, "_top_p_cache", {}).clear()

    def _cache_put(self, key: tuple[int, int, str, str], value: tp.Any) -> None:
        """Add a compiled function to the cache.

        Args:
            key: Cache key tuple (num_tokens, padded_num_reqs, "sampler", mode).
            value: Compiled function to cache.
        """

        self._cache[key] = value
        self._cache.move_to_end(key)

    def _cache_get(self, key: tuple[int, int, str, str]) -> tp.Any:
        """Retrieve a compiled function from the cache.

        Args:
            key: Cache key tuple (num_tokens, padded_num_reqs, "sampler", mode).

        Returns:
            The cached compiled function.

        Raises:
            KeyError: If the key is not in the cache.

        Note:
            This method updates insertion order by moving the accessed entry
            to the end.
        """
        value = self._cache[key]
        self._cache.move_to_end(key)
        return value

    def cache_keys(self) -> list[tuple[int, int, str, str]]:
        """Get all keys currently in the cache.

        Returns:
            List of cache key tuples.
        """
        return list(self._cache.keys())

    def cache_key(self, *, padded_num_reqs: int, greedy: bool = False) -> tuple[int, int, str, str]:
        """Return the sampler cache key.

        Sampler executable shapes are independent of the model token bucket:
        every token bucket passes the same ``[padded_num_reqs, vocab]`` logits
        and scalar ``total_tokens``.  Keying by ``num_tokens`` creates many
        redundant compiles during startup.
        """
        mode = "aot" if self.use_aot_forward else "jit"
        variant = "sampler_greedy" if greedy else "sampler"
        return (0, int(padded_num_reqs), variant, mode)

    def has(self, key: tuple[int, int, str, str]) -> bool:
        """Check if a key exists in the cache.

        Args:
            key: Cache key tuple to check.

        Returns:
            True if the key is in the cache, False otherwise.
        """
        return key in self._cache

    def get_top_p_compiled(self, *, padded_num_reqs: int) -> tp.Any | None:
        """The compiled plain top-p sampler of a bucket (:func:`build_top_p_sampling_fn`), or ``None``.

        Args:
            padded_num_reqs: Padded request count (for bucket selection).

        Returns:
            The compiled program with the sampler ABI returning ``(rng_key, tokens, valid_mask)``, or ``None`` when
            the bucket's general sampler was compiled without it.
        """
        return getattr(self, "_top_p_cache", {}).get(self.cache_key(padded_num_reqs=padded_num_reqs))

    def get_compiled(self, *, num_tokens: int, padded_num_reqs: int, greedy: bool = False) -> tp.Any:
        """Retrieve a pre-compiled sampler function for given dimensions.

        Args:
            num_tokens: Number of tokens (for bucket selection).
            padded_num_reqs: Padded request count (for bucket selection).
            greedy: Return the argmax-only sampler.

        Returns:
            Compiled sampler function matching the specified dimensions.

        Raises:
            KeyError: If no compiled function exists for this configuration.
                Call compile() first to create the cached entry.
        """
        del num_tokens
        key = self.cache_key(padded_num_reqs=padded_num_reqs, greedy=greedy)
        return self._cache_get(key)

    def compile(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        inputs: StepFunctionInputs,
        metadata,
        greedy: bool = False,
    ) -> None:
        """Compile and cache a sampler function for specific dimensions.

        Creates a compiled sampler function for the given token count and
        request count, caching it for later retrieval via get_compiled().
        Skips compilation if an entry already exists for this configuration.

        Args:
            num_tokens: Number of tokens for this compilation variant.
            padded_num_reqs: Padded request count for this variant.
            inputs: Step function inputs (used for shape/dtype inference).
            metadata: Batch metadata (used for shape/dtype inference).

        Note:
            For AOT compilation, uses lower().compile() to produce a fully
            compiled XLA executable. For JIT compilation, performs a warmup
            call to trigger tracing and compilation.
        """
        key = self.cache_key(padded_num_reqs=padded_num_reqs, greedy=greedy)
        if key in self._cache:
            return

        vocab_size = resolve_serving_vocab_size(self.model)
        logits_dtype = resolve_model_logits_dtype(self.model)
        # ``device`` accepts the full Sharding API promised by this executor;
        # array-creation ``out_sharding`` rejects SingleDeviceSharding.
        dummy_logits = jnp.zeros(
            (int(padded_num_reqs), vocab_size),
            dtype=logits_dtype,
            device=self._logits_sharding,
        )

        sampler_args = (
            jnp.ones((6, int(padded_num_reqs)), dtype=jnp.float32, device=self._empty_sharding),
            jnp.zeros((10, int(padded_num_reqs)), dtype=jnp.int32, device=self._empty_sharding),
            jnp.array([int(padded_num_reqs), int(num_tokens)], dtype=jnp.int32, device=self._empty_sharding),
            dummy_logits,
            jax.device_put(inputs.rng_key, self._empty_sharding),
            jnp.zeros(
                (int(inputs.req_num_tokens_full.shape[0]), vocab_size),
                dtype=jnp.uint32,
                device=self._empty_sharding,
            ),
        )

        sampling_fn = self._greedy_sampling_fn if greedy else self._sampling_fn
        top_p_fn = getattr(self, "_top_p_sampling_fn", None)
        if self.use_aot_forward:
            compiled = _DirectAotSamplerCaller.try_wrap(
                sampling_fn.lower(*sampler_args).compile(),  # pyright: ignore[reportFunctionMemberAccess]
                num_inputs=6,
                num_outputs=4,
            )
            if not greedy and top_p_fn is not None:
                self._top_p_cache[key] = _DirectAotSamplerCaller.try_wrap(
                    top_p_fn.lower(*sampler_args).compile(),  # pyright: ignore
                    num_inputs=6,
                    num_outputs=3,
                )
            self._cache_put(key, compiled)
            return

        _ = sampling_fn(*sampler_args)
        if not greedy and top_p_fn is not None:
            _ = top_p_fn(*sampler_args)
            self._top_p_cache[key] = top_p_fn
        self._cache_put(key, sampling_fn)

    def _build_greedy_sampling_fn(self) -> tp.Callable[..., tp.Any]:
        """Build an argmax-only sampler for all-greedy/no-penalty windows."""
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
                i_reqs = jnp.arange(batch_size, dtype=jnp.int32)

                scheduled = packed_i32[1]
                seq_lens = packed_i32[2]
                active_mask = packed_i32[4].astype(jnp.bool_)
                req_num_tokens = packed_i32[6]
                num_requests = packed_misc_i32[0]
                total_tokens = packed_misc_i32[1]

                active_mask = (i_reqs < num_requests) & active_mask[:batch_size]
                sampled_flat = jnp.argmax(logits, axis=-1).astype(jnp.int32)

                scheduled_slice = scheduled[:batch_size]
                seq_lens_now = seq_lens[:batch_size]
                req_num_tokens_slice = req_num_tokens[:batch_size]
                emits_next_token = seq_lens_now >= req_num_tokens_slice
                valid_mask = (i_reqs < num_requests) & active_mask & (scheduled_slice > 0) & emits_next_token
                out_tokens = jnp.where(valid_mask, sampled_flat, -1)
                if replicated is not None:
                    out_tokens = jax.lax.with_sharding_constraint(out_tokens, replicated)
                    valid_mask = jax.lax.with_sharding_constraint(valid_mask, replicated)
                rng_key = jax.random.fold_in(rng_key, jnp.int32(total_tokens))
                return rng_key, out_tokens, valid_mask, token_counts_full

        return _greedy_sampling_fn

    def _build_sampling_fn(self) -> tp.Callable[..., tp.Any]:
        """Build the JIT-compiled sampling function.

        Constructs the inner sampling function that will be compiled and
        cached. The function handles temperature scaling, filtering (top_k,
        top_p, min_p), sampling, and validity mask computation.

        Returns:
            JIT-decorated sampling function ready for compilation.

        Note:
            The returned function signature is:
            (
                packed_f32,
                packed_i32,
                packed_misc_i32,
                logits,
                rng_key,
                token_counts_full,
            ) -> (updated_rng_key, sampled_tokens, valid_mask, updated_token_counts_full)
        """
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
            """Compiled sampler core consuming packed sampler-side metadata.

            Unpacks the packed float (temperature / top-p / min-p /
            frequency / presence / repetition) and int (sampling seeds /
            scheduled / seq lens / window row indices / active mask /
            top-k / req_num_tokens) metadata rows, applies repetition /
            presence / frequency penalties from the live token-count buffer,
            runs ``sample_tokens_fn`` over the configured sampling
            distribution, and computes the per-row ``valid_mask`` (request
            actually emits a token this step). The token-count buffer is
            updated for sampled tokens, and the rng key is folded with the
            window's ``total_tokens`` so step-level randomness stays
            deterministic and unique per window.
            """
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
                i_reqs = jnp.arange(batch_size, dtype=jnp.int32)

                with jax.named_scope("easydel/esurge/sampler_step/unpack_metadata"):
                    temperatures = packed_f32[0]
                    top_ps = packed_f32[1]
                    min_ps = packed_f32[2]
                    frequency_penalties = packed_f32[3]
                    presence_penalties = packed_f32[4]
                    repetition_penalties = packed_f32[5]
                    sampling_seeds = packed_i32[0]
                    scheduled = packed_i32[1]
                    seq_lens = packed_i32[2]
                    window_row_indices = packed_i32[3]
                    active_mask = packed_i32[4].astype(jnp.bool_)
                    top_ks = packed_i32[5]
                    req_num_tokens = packed_i32[6]
                    num_requests = packed_misc_i32[0]
                    total_tokens = packed_misc_i32[1]
                    active_mask = (i_reqs < num_requests) & active_mask[:batch_size]

                    temp = temperatures[:batch_size].reshape(-1, 1).astype(logits.dtype)
                    temp = jnp.where(active_mask[:, None], temp, jnp.ones_like(temp))
                    topp = top_ps[:batch_size].astype(logits.dtype)
                    topk = top_ks[:batch_size].astype(jnp.int32)
                    minp = min_ps[:batch_size].astype(logits.dtype)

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
                        # Unseeded rows retain the engine-key + original-window-row fold-in.
                        # Seeded rows derive an independent stream from their configured
                        # 64-bit seed and request-local position, without duplicating the
                        # full filtering graph inside a second vmap/cond.
                        def _make_row_rng(row_seed, low, high, seeded, pos):
                            impl = jax.random.key_impl(rng_key)
                            seeded_key = jax.random.PRNGKey(low.astype(jnp.uint32), impl=impl)
                            if jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
                                seeded_key = jax.random.wrap_key_data(seeded_key, impl=impl)
                            seeded_key = jax.random.fold_in(seeded_key, high.astype(jnp.uint32))
                            seeded_key = jax.random.fold_in(seeded_key, pos)
                            seeded_key = jax.random.fold_in(seeded_key, jnp.int32(0))
                            unseeded_key = jax.random.fold_in(rng_key, row_seed.astype(jnp.int32))
                            return jnp.where(seeded, seeded_key, unseeded_key)

                        per_row_rng = jax.vmap(_make_row_rng)(
                            sampling_seeds[:batch_size],
                            packed_i32[7][:batch_size],
                            packed_i32[8][:batch_size],
                            packed_i32[9][:batch_size].astype(jnp.bool_) & active_mask,
                            seq_lens[:batch_size],
                        )
                    sampled_flat = sample_tokens_fn(
                        logits,
                        sampling_metadata,
                        rng_key,
                        per_row_rng=per_row_rng,
                    )
                    rng_key = jax.random.fold_in(rng_key, jnp.int32(total_tokens))

                with jax.named_scope("easydel/esurge/sampler_step/valid_mask"):
                    scheduled_slice = scheduled[:batch_size]
                    seq_lens_now = seq_lens[:batch_size]
                    req_num_tokens_slice = req_num_tokens[:batch_size]
                    emits_next_token = seq_lens_now >= req_num_tokens_slice
                    valid_mask = (i_reqs < num_requests) & active_mask & (scheduled_slice > 0) & emits_next_token
                    out_tokens = jnp.where(valid_mask, sampled_flat, -1)
                with jax.named_scope("easydel/esurge/sampler_step/update_token_counts"):
                    token_counts_full = jax.lax.cond(
                        need_history_penalties,
                        lambda counts: update_token_counts(
                            counts,
                            row_indices=window_rows,
                            sampled_tokens=sampled_flat,
                            valid_mask=valid_mask,
                        ),
                        lambda counts: counts,
                        token_counts_full,
                    )
                if replicated is not None:
                    out_tokens = jax.lax.with_sharding_constraint(out_tokens, replicated)
                    valid_mask = jax.lax.with_sharding_constraint(valid_mask, replicated)
                return rng_key, out_tokens, valid_mask, token_counts_full

        return _sampling_fn


def build_top_p_sampling_fn(row_sharding: jax.sharding.NamedSharding | None) -> tp.Callable[..., tp.Any]:
    """Build the straight-line sampler for windows the host classified as plain top-p.

    A plain top-p window has no history penalties, no top-k, no min-p and no seeded rows, and every live row with
    ``temperature > 0`` uses ``top_p < 1`` (greedy rows are allowed). For such a window every batch flag of the general
    sampler is decided, so this program takes the same branch of each of its ``lax.cond`` statically (top-p masking,
    temperature scaling, Gumbel-max with ``fold_in(rng_key, sampling_seed)``, argmax for greedy rows) with no runtime
    conditionals, no flag all-reduces and no copy of the token counts. The top-p threshold search is unrolled.

    With a row sharding whose mesh divides the rows, each device samples its own rows inside one ``shard_map`` and the
    tokens are all-gathered; a row's computation does not depend on the split.

    Args:
        row_sharding: Row sharding of the logits over the whole mesh, or ``None`` to sample every row everywhere.

    Returns:
        JIT-decorated function ``(packed_f32, packed_i32, packed_misc_i32, logits, rng_key, token_counts_full) ->
        (updated_rng_key, sampled_tokens, valid_mask)``; ``token_counts_full`` is unused.
    """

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
            out_tokens = jnp.where(valid_mask, sampled, -1)
            rng_key = jax.random.fold_in(rng_key, jnp.int32(packed_misc_i32[1]))
            return rng_key, out_tokens, valid_mask

    return _top_p_sampling_fn


def _sampler_active_mask(packed_i32: jax.Array, packed_misc_i32: jax.Array, batch_size: int) -> jax.Array:
    """Active rows of a sampler window: inside ``num_requests`` and flagged active."""
    i_reqs = jnp.arange(batch_size, dtype=jnp.int32)
    return (i_reqs < packed_misc_i32[0]) & packed_i32[4][:batch_size].astype(jnp.bool_)


def _sampler_valid_mask(packed_i32: jax.Array, packed_misc_i32: jax.Array, batch_size: int) -> jax.Array:
    """Rows that emit a token this step: active, scheduled, and past their prompt (the general sampler's mask)."""
    active_mask = _sampler_active_mask(packed_i32, packed_misc_i32, batch_size)
    emits_next_token = packed_i32[2][:batch_size] >= packed_i32[6][:batch_size]
    return active_mask & (packed_i32[1][:batch_size] > 0) & emits_next_token


@partial(jax.jit, static_argnames=("padded_num_reqs",))
def _greedy_argmax_tokens(
    logits: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    total_tokens: jax.Array,
    *,
    padded_num_reqs: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return greedy sampled tokens for prefix-layout decode windows."""
    with jax.named_scope("easydel/esurge/greedy_argmax_tokens"):
        tokens = jnp.argmax(logits[:padded_num_reqs], axis=-1).astype(jnp.int32)
        valid_mask = valid_mask[:padded_num_reqs].astype(jnp.bool_)
        tokens = jnp.where(valid_mask, tokens, jnp.full_like(tokens, -1))
        rng_key = jax.random.fold_in(rng_key, jnp.asarray(total_tokens, dtype=jnp.int32))
        return rng_key, tokens, valid_mask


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
        tokens = greedy_tokens[:padded_num_reqs].astype(jnp.int32)
        valid_mask = valid_mask[:padded_num_reqs].astype(jnp.bool_)
        tokens = jnp.where(valid_mask, tokens, jnp.full_like(tokens, -1))
        rng_key = jax.random.fold_in(rng_key, jnp.asarray(total_tokens, dtype=jnp.int32))
        return rng_key, tokens, valid_mask


@jax.jit
def _take_handoff_tokens(sampled: jax.Array, rows: jax.Array) -> jax.Array:
    """Gather the previous step's sampled tokens at ``rows`` in one device program (int32).

    A row index past the end of ``sampled`` (the padding of an unused handoff slot) yields 0.
    """
    return jnp.take(sampled.astype(jnp.int32), rows, axis=0, mode="fill", fill_value=0)


_DEFAULT_TAKE_HANDOFF_TOKENS = _take_handoff_tokens
_TAKE_HANDOFF_CALLERS: OrderedDict[tuple[tp.Any, ...], tp.Any] = OrderedDict()
_MAX_TAKE_HANDOFF_CALLERS = 128

try:
    from jax._src import core as _handoff_jax_core
    from jax._src.lib import xla_client as _handoff_xc

    _HANDOFF_ARRAY_IMPL = _handoff_xc.ArrayImpl
except Exception:
    _handoff_jax_core = None
    _HANDOFF_ARRAY_IMPL = None


def _take_handoff_tokens_fast(sampled: jax.Array, rows: jax.Array) -> jax.Array:
    """Direct-PJRT AOT fastpath over :func:`_take_handoff_tokens`.

    Compiles and wraps each ``(sampled_shape, sampled_dtype, sampled_sharding,
    rows_shape, rows_dtype, rows_sharding)`` variant on first call (during
    ``_warm_step_programs``), bypassing per-step Python ``jax.jit`` dispatch on
    staggered-finish decode handoffs while falling back cleanly when tracing or
    when non-device inputs are passed.
    """
    if (
        _take_handoff_tokens is not _DEFAULT_TAKE_HANDOFF_TOKENS
        or _handoff_jax_core is None
        or _HANDOFF_ARRAY_IMPL is None
        or not _handoff_jax_core.trace_state_clean()
        or not isinstance(sampled, _HANDOFF_ARRAY_IMPL)
        or not isinstance(rows, _HANDOFF_ARRAY_IMPL)
    ):
        return _take_handoff_tokens(sampled, rows)
    try:
        key = (
            tuple(sampled.shape),
            sampled.dtype,
            sampled.sharding,
            tuple(rows.shape),
            rows.dtype,
            rows.sharding,
        )
        caller = _TAKE_HANDOFF_CALLERS.get(key)
        if caller is None:
            compiled = _take_handoff_tokens.lower(sampled, rows).compile()
            caller = _DirectAotSamplerCaller.try_wrap(compiled, num_inputs=2, num_outputs=1, single_output=True)
            _TAKE_HANDOFF_CALLERS[key] = caller
            while len(_TAKE_HANDOFF_CALLERS) > _MAX_TAKE_HANDOFF_CALLERS:
                _TAKE_HANDOFF_CALLERS.popitem(last=False)
        else:
            _TAKE_HANDOFF_CALLERS.move_to_end(key)
        return caller(sampled, rows)
    except Exception:
        return _take_handoff_tokens(sampled, rows)


@jax.jit
def _add_handoff_tokens(tokens: jax.Array, more: jax.Array) -> jax.Array:
    """Sum of two row windows' handoff gathers (each one yields 0 on the rows the other owns)."""
    return tokens + more


def gather_handoff_tokens(
    parts: tp.Sequence[jax.Array],
    rows: tp.Sequence[jax.Array],
    sharding: jax.sharding.Sharding,
) -> jax.Array:
    """The previous step's sampled token of every handoff row, placed with ``sharding``.

    One gather per row window, so every program's shapes are one window bucket and the compile warm-up can reach
    them all; concatenating the windows first would give one program per combination of window buckets.

    Args:
        parts: Each row window's sampled-token array.
        rows: One device int32 row-index vector per window, all of one length. A row index past the end of its
            window's tokens (a row another window owns, or padding) contributes 0.
        sharding: Placement of the result.

    Returns:
        int32 tokens, one per entry of ``rows[0]``.
    """
    tokens = None
    take_fn = _take_handoff_tokens_fast if _take_handoff_tokens is _DEFAULT_TAKE_HANDOFF_TOKENS else _take_handoff_tokens
    for part, part_rows in zip(parts, rows, strict=True):
        taken = take_fn(part, part_rows)
        tokens = taken if tokens is None else _add_handoff_tokens(tokens, taken)
    tok_sh = getattr(tokens, "sharding", None)
    if tok_sh is sharding or tok_sh == sharding:
        return tokens
    return jax.device_put(tokens, sharding)


@partial(jax.jit, static_argnames=("rows",))
def _logit_rows_prefix(logits: jax.Array, *, rows: int) -> jax.Array:
    """``logits[:rows]`` in one program per ``(logits rows, rows)`` pair."""
    return logits[:rows]


@jax.jit
def _logit_rows_at(logits: jax.Array, positions: jax.Array) -> jax.Array:
    """``logits[positions]`` in one program per ``(logits rows, positions)`` pair.

    Eager indexing with an index array dispatches about six primitives (index normalisation, broadcasts, the gather),
    each compiled the first time its shapes appear.
    """
    return logits[positions]


def _scratch_copy(array: jax.Array) -> jax.Array:
    """A fresh buffer equal to ``array``, with its sharding, for warm-up calls that must leave live state alone."""
    if jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key):
        data = _scratch_copy(jax.random.key_data(array))
        return jax.random.wrap_key_data(data, impl=jax.random.key_impl(array))
    return jax.device_put(jnp.array(array, copy=True), array.sharding)


def _get_padded_num_reqs_with_upper_limit(x: int, upper_limit: int, min_input_pad: int) -> int:
    """Calculate padded request count for compilation efficiency.

    Pads the number of requests to powers of 2 (up to min_input_pad) or the nearest
    power of 2 above min_input_pad. This reduces the number of unique compilations
    needed while maintaining good utilization.

    Args:
        x: Actual number of requests to pad.
        upper_limit: Maximum allowed requests, acts as a cap on the returned value.
        min_input_pad: Minimum padding value to use when x is small.

    Returns:
        Padded request count, capped at upper_limit.

    Examples:
        >>> _get_padded_num_reqs_with_upper_limit(3, 32, 8)   # Returns 8
        >>> _get_padded_num_reqs_with_upper_limit(10, 32, 8)  # Returns 16
        >>> _get_padded_num_reqs_with_upper_limit(20, 16, 8)  # Returns 16

    Note:
        This function helps reduce JAX compilation overhead by bucketing
        request counts into a smaller set of sizes.
    """
    res = min_input_pad if x <= min_input_pad else 1 << (x - 1).bit_length()
    return min(res, upper_limit)


def _device_put_tree_uniform(tree, sharding):
    """Place every array leaf of ``tree`` on devices with the same sharding."""
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, sharding) if hasattr(x, "dtype") else x,
        tree,
    )


def _cpu_vector_size(values: numpy.ndarray) -> int:
    """Return the first-dimension size of a CPU scheduler vector."""
    return int(numpy.asarray(values).shape[0])


def _padded_cpu_window(
    values: numpy.ndarray,
    *,
    padded_num_reqs: int,
    dtype: DTypeLike,
    fill_value: int | float | bool,
) -> numpy.ndarray:
    """Return a one-dimensional CPU request vector padded to ``padded_num_reqs``.

    Scheduler payloads are sometimes active-row sized while the compiled
    model bucket is padded. Host-side predicates and sampler compaction must
    do their NumPy math on arrays with the same length, but padded rows must
    remain neutral.
    """
    pnr = int(padded_num_reqs)
    array = numpy.asarray(values, dtype=dtype).reshape(-1)
    if array.shape[0] >= pnr:
        return array[:pnr]
    out = numpy.full((pnr,), fill_value, dtype=dtype)
    out[: array.shape[0]] = array
    return out


class SamplerRuntime:
    """Host-side sampler runtime state and step wrapper for the execution manager.

    Owns the CPU scratch buffers used to compact the sampler window, the
    incremental penalty-count device state and its rebuild jit, the
    compact-to-window scatter jit, and the per-step ``sample_tokens`` wrapper
    that drives a compiled :class:`SamplerExecutor` variant.

    All state here was extracted verbatim from ``ExecutionManager`` (phase
    11.1 of the eSurge modularization). Threading contract is unchanged: only
    the scheduler thread calls into this object, and the numpy scratch buffers
    are mutated in place (never rebound) so back-references stay valid.
    """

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
        """Initialize sampler runtime buffers and jit closures.

        Args:
            sampler_executor: Compiled-variant cache used by ``sample_tokens``.
            vocab_size: Text-config vocabulary size for penalty-count shapes.
            max_num_reqs: Maximum concurrent requests (buffer row count).
            min_input_pad: Minimum sampler request-bucket padding.
            sampler_sharding: Sharding for sampler-side device arrays.
            empty_sharding: Replicated sharding fallback.
            host_payloads_replicated: Replication guarantee of this owning runner,
                independent of other engines in the same process.
            request_seeds: Live mapping of global sequence-buffer rows to configured
                request seeds. Row moves/removals must update this mapping in place.
        """
        self.host_payloads_replicated = bool(host_payloads_replicated)
        self.request_seeds = request_seeds
        self._sampler_executor = sampler_executor
        self._sampler_sharding = sampler_sharding
        self._empty_sharding = empty_sharding
        self.max_num_reqs = int(max_num_reqs)
        self._sampler_vocab_size = int(vocab_size)
        self._sampler_min_input_pad = int(min_input_pad)

        self._sampler_zero_token_counts: jax.Array | None = jnp.zeros(
            (self.max_num_reqs, self._sampler_vocab_size),
            dtype=jnp.uint32,
            device=self._sampler_sharding,
        )
        self._sampler_zero_window_row_indices = jnp.zeros(
            (self.max_num_reqs,),
            dtype=jnp.int32,
            device=self._sampler_sharding,
        )
        self._sampler_token_counts: jax.Array | None = self._sampler_zero_token_counts
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False
        self._sampler_penalty_rebuild_token_ids_cpu: numpy.ndarray | None = None
        self._sampler_penalty_rebuild_seq_lens_cpu: numpy.ndarray | None = None
        self._sampler_gather_positions_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_sampling_seeds_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_scatter_positions_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_window_row_indices_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_scheduled_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_seq_lens_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_active_mask_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.bool_)
        self._sampler_temperature_cpu = numpy.ones((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_top_p_cpu = numpy.ones((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_top_k_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.int32)
        self._sampler_min_p_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_frequency_penalties_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_presence_penalties_cpu = numpy.zeros((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_repetition_penalties_cpu = numpy.ones((self.max_num_reqs,), dtype=numpy.float32)
        self._sampler_packed_i32_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_packed_f32_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_packed_misc_i32_cpu = numpy.zeros((2,), dtype=numpy.int32)
        self._sampler_prefix_cpu_by_reqs: dict[int, numpy.ndarray] = {}
        self._sampler_host_payload_cache: dict[int, tuple[tuple, jax.Array]] | None = None
        self._sampler_index_payload_cache: dict[tuple, jax.Array] | None = None

        rebuild_vocab_size = self._sampler_vocab_size

        @jax.jit
        def _rebuild_penalty_counts(token_history: jax.Array, seq_lens: jax.Array) -> jax.Array:
            """Rebuild per-request token-frequency counts for sampling penalties.

            Closes over ``rebuild_vocab_size`` (an immutable int, not ``self``) and
            runs the JIT-compiled :func:`build_history_token_counts` over a
            ``[max_num_reqs, max_model_len]`` token-history buffer, treating only
            rows with ``seq_lens > 0`` as active. Used to refresh the device-side
            counts after a state mutation (request adds/removes, sequence drops)
            so frequency / presence / repetition penalties stay correct.

            Args:
                token_history: Token-id buffer ``[max_num_reqs, max_model_len]``.
                seq_lens: Active token counts per request ``[max_num_reqs]``.

            Returns:
                Count tensor ``[max_num_reqs, vocab_size]`` with frequency
                of each token id seen in each request's history.
            """
            with jax.named_scope("easydel/esurge/sampler/rebuild_penalty_counts"):
                return build_history_token_counts(
                    token_history=token_history,
                    seq_lens=seq_lens.astype(jnp.int32),
                    active_mask=seq_lens > 0,
                    vocab_size=rebuild_vocab_size,
                )

        self._rebuild_penalty_counts = _rebuild_penalty_counts

        @jax.jit
        def _overwrite_penalty_rows(
            token_counts: jax.Array, row_indices: jax.Array, token_ids: jax.Array, counts: jax.Array
        ) -> jax.Array:
            """Jitted :func:`overwrite_token_count_rows` over the live count matrix."""
            with jax.named_scope("easydel/esurge/sampler/overwrite_penalty_rows"):
                return overwrite_token_count_rows(
                    token_counts, row_indices=row_indices, token_ids=token_ids, counts=counts
                )

        self._overwrite_penalty_rows = _overwrite_penalty_rows

        @partial(jax.jit, static_argnames=("padded_num_reqs",))
        def _scatter_sampler_outputs(
            sampled_tokens: jax.Array,
            valid_mask: jax.Array,
            scatter_positions: jax.Array,
            padded_num_reqs: int,
        ) -> tuple[jax.Array, jax.Array]:
            """Scatter compact sampler outputs back to the padded window layout.

            The sampler runs on a compacted slice of the active window; this
            scatter inverts the gather by writing the compact ``sampled_tokens``
            and ``valid_mask`` into a full ``[padded_num_reqs]`` view at
            ``scatter_positions``. Out-of-range or padded positions stay
            ``-1`` / ``False`` to mark them invalid.

            Args:
                sampled_tokens: Compact sampled token ids ``[num_compact]``.
                valid_mask: Compact validity flags ``[num_compact]``.
                scatter_positions: Window-row indices for each compact entry.
                padded_num_reqs: Window padding size used for the output.

            Returns:
                Tuple ``(full_tokens, full_valid)`` of shape
                ``[padded_num_reqs]`` covering every window row.
            """
            with jax.named_scope("easydel/esurge/sampler/scatter_outputs"):
                spill = int(scatter_positions.shape[0])
                full_tokens = jnp.full((int(padded_num_reqs) + spill,), -1, dtype=sampled_tokens.dtype)
                full_valid = jnp.zeros((int(padded_num_reqs) + spill,), dtype=jnp.bool_)
                full_tokens = full_tokens.at[scatter_positions].set(jnp.where(valid_mask, sampled_tokens, -1))
                full_valid = full_valid.at[scatter_positions].set(valid_mask)
                return full_tokens[:padded_num_reqs], full_valid[:padded_num_reqs]

        self._scatter_sampler_outputs = _scatter_sampler_outputs

    def _get_zero_token_counts(self) -> jax.Array:
        """Return the zeroed ``[max_num_reqs, vocab_size]`` device array, allocating lazily after release."""
        zeros = self._sampler_zero_token_counts
        if zeros is None:
            zeros = jnp.zeros(
                (self.max_num_reqs, self._sampler_vocab_size),
                dtype=jnp.uint32,
                device=self._sampler_sharding,
            )
            self._sampler_zero_token_counts = zeros
        return zeros

    def release_device_buffers(self) -> None:
        """Drop device-side token-count buffers to free HBM across KV destroy / model release."""
        self._sampler_token_counts = None
        self._sampler_zero_token_counts = None
        self._sampler_host_payload_cache = None
        self._sampler_index_payload_cache = None
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False
        clear_bound = getattr(self._sampler_executor, "clear_bound_args", None)
        if callable(clear_bound):
            clear_bound()

    def invalidate_sampler_penalty_state(
        self,
        token_ids_cpu: numpy.ndarray | None = None,
        seq_lens_cpu: numpy.ndarray | None = None,
    ) -> None:
        """Mark sampler penalty counters dirty after host-side row reorderings.

        The frequency / presence / repetition penalty kernels keep an
        incremental device-side count of how often each token has appeared
        per request. That counter must be rebuilt whenever the runner
        permutes rows in :class:`SequenceBuffer` (e.g. swap_rows /
        condense). This method records the new ground-truth host views
        and flips the dirty flag so the next sampler call goes through
        :meth:`_ensure_sampler_penalty_state`.

        Args:
            token_ids_cpu: ``(max_num_reqs, max_model_len)`` host array of
                token ids per slot - the source of truth used during the
                next rebuild. ``None`` keeps the previously-recorded view.
            seq_lens_cpu: ``(max_num_reqs,)`` host array of effective
                sequence lengths. ``None`` keeps the previous view.
        """
        if token_ids_cpu is not None:
            self._sampler_penalty_rebuild_token_ids_cpu = token_ids_cpu
        if seq_lens_cpu is not None:
            self._sampler_penalty_rebuild_seq_lens_cpu = seq_lens_cpu
        self._sampler_penalty_state_dirty = True
        self._sampler_penalty_state_ready = False

    def _ensure_sampler_penalty_state(self) -> None:
        """Recompute device-side per-token frequency counts when dirty.

        No-op when the cached counters are clean. On dirty, takes the
        host views captured by :meth:`invalidate_sampler_penalty_state`,
        broadcasts them across ranks under multi-host JAX, transfers
        them onto the sampler sharding, and runs ``_rebuild_penalty_counts``
        to rebuild the exact device-side per-token counts. Toggles the
        dirty / ready flags on success.

        Raises:
            RuntimeError: If a rebuild is requested without a previously
                recorded host source - indicates a missing
                :meth:`invalidate_sampler_penalty_state` call earlier in the
                step.
        """
        if (
            self._sampler_penalty_state_ready
            and not self._sampler_penalty_state_dirty
            and self._sampler_token_counts is not None
        ):
            return
        if self._sampler_penalty_rebuild_token_ids_cpu is None or self._sampler_penalty_rebuild_seq_lens_cpu is None:
            raise RuntimeError("Sampler penalty state rebuild requested without a full-sequence source.")

        _token_ids_cpu = self._sampler_penalty_rebuild_token_ids_cpu
        _seq_lens_cpu = self._sampler_penalty_rebuild_seq_lens_cpu
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            _token_ids_cpu, _seq_lens_cpu = multihost_utils.broadcast_one_to_all((_token_ids_cpu, _seq_lens_cpu))
        token_history, seq_lens = put_host_payload(
            (_token_ids_cpu, _seq_lens_cpu),
            self._sampler_sharding,
            host_payloads_replicated=self.host_payloads_replicated,
        )
        self._sampler_token_counts = self._rebuild_penalty_counts(token_history, seq_lens)
        self._sampler_penalty_state_dirty = False
        self._sampler_penalty_state_ready = True

    def overwrite_sampler_penalty_rows(self, rows: tp.Sequence[tuple[int, numpy.ndarray, numpy.ndarray]]) -> None:
        """Replace individual device count rows with exact host-side histories.

        The sampler increments a row's counts with the token it sampled. A
        speculative verify step emits the accepted drafts plus a corrected
        token instead, so the row of a penalised request drifts after such a
        step. This rewrites only the listed rows (sparse ``(token, count)``
        entries) without a full ``[max_num_reqs, max_model_len]`` rebuild.
        A pending full rebuild runs first, so the patched rows are not
        overwritten by it afterwards.

        Args:
            rows: ``(global_row, token_ids, counts)`` per row to overwrite;
                ``token_ids`` are distinct ids and ``counts`` their counts.
        """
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
        payload = (row_indices, token_ids, counts)
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            payload = multihost_utils.broadcast_one_to_all(payload)
        row_indices_dev, token_ids_dev, counts_dev = _device_put_tree_uniform(payload, self._sampler_sharding)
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
        """The compiled plain top-p sampler when this window qualifies for it, else ``None``.

        A window qualifies when no row uses a history penalty and every live row either is greedy (temperature
        ``<= 0``) or samples with ``top_p < 1``, no top-k, no min-p and no configured seed. The general sampler then
        takes exactly the branches the plain program hard-codes, so both produce the same tokens and rng key.

        Args:
            sampler_padded_num_reqs: Sampler request bucket.
            need_penalties: Whether any request of the window uses penalties.
            packed_f32: Host float metadata ``[6, bucket]`` (temperature, top-p, min-p, penalties).
            packed_i32: Host int metadata ``[10, bucket]`` (top-k in row 5, seeded flag in row 9).
            num_reqs: Live rows of the window.

        Returns:
            The compiled program, or ``None``.
        """
        if need_penalties or num_reqs <= 0:
            return None
        f32 = packed_f32[:3, :num_reqs]
        live = packed_i32[4, :num_reqs] != 0
        sampled = live & (f32[0] > 0.0)
        # One pass: a live row disqualifies the window when it samples without top-p, or uses top-k, min-p or a seed.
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
        """Run :meth:`sample_tokens` once per row layout the bucket grid allows, on scratch inputs.

        A step's logits have a model request bucket ``m`` of rows, and the sampler compacts them to a sampler bucket
        ``s <= m``: a slice when the sampled rows lead the window, a gather otherwise, then a scatter back to ``m`` rows
        whenever ``s < m`` or the rows moved. Each ``(m, s)`` pair is its own program. Every pair runs here with the
        rows leading and shifted by one, under the sampling and the greedy sampler, and once with a minimal sparse
        constraint (8 entries per list, the smallest padded size); the penalty-count rebuild is compiled from its
        shapes. None of these then compiles on the first step that reaches it, where on a multi-host mesh one host
        compiling holds every other host in the next collective. Constraints with more than 8 entries per list still
        compile once per larger power of two.

        Nothing live is read or written: the logits are zeros, ``rng_key`` is copied, the token counts are a scratch
        zero buffer, penalties are off, and no program called here donates an argument.

        Args:
            logits_buckets: Request buckets ``m`` of the model step's logits rows.
            sampler_buckets: Compiled sampler request buckets ``s``; every pair with ``s <= m`` runs.
            logits_dtype: Dtype of the model step's logits.
            logits_sharding: Sharding of the model step's logits.
            rng_key: A key with the live key's shape, dtype and sharding (copied, never consumed).

        Returns:
            The sampled-token arrays of the runs (``[m]`` int32 each, in the shardings serving produces), for warming
            the programs that consume sampled tokens.
        """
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
                runs = [(lead, 1.0, None), (shifted, 1.0, None), (lead, 0.0, None), (shifted, 0.0, None)]
                runs.append((lead, 1.0, constraint))
                for positions, temperature, constraints in runs:
                    _, tokens, _, _ = self.sample_tokens(
                        m,
                        m,
                        sampler_padded_num_reqs=s,
                        sampler_num_reqs=s,
                        sampler_total_tokens=s,
                        req_num_tokens_full_cpu=req_num_tokens,
                        logits=logits,
                        rng_key=key,
                        gather_positions_cpu=positions,
                        sampling_seeds_cpu=positions,
                        scatter_positions_cpu=positions,
                        compact_window_row_indices_cpu=positions,
                        compact_scheduled_cpu=numpy.ones((s,), dtype=numpy.int32),
                        compact_seq_lens_cpu=numpy.ones((s,), dtype=numpy.int32),
                        compact_active_mask_cpu=numpy.ones((s,), dtype=numpy.bool_),
                        compact_temperature_cpu=numpy.full((s,), temperature, dtype=numpy.float32),
                        compact_top_p_cpu=numpy.ones((s,), dtype=numpy.float32),
                        compact_top_k_cpu=numpy.zeros((s,), dtype=numpy.int32),
                        compact_min_p_cpu=numpy.zeros((s,), dtype=numpy.float32),
                        compact_frequency_penalties_cpu=numpy.zeros((s,), dtype=numpy.float32),
                        compact_presence_penalties_cpu=numpy.zeros((s,), dtype=numpy.float32),
                        compact_repetition_penalties_cpu=numpy.ones((s,), dtype=numpy.float32),
                        need_penalties=False,
                        sampling_constraints=constraints,
                        token_counts_full=counts,
                    )
                    outputs.append(tokens)
        # Runtime windows may have padded_num_reqs < model_logits_padded_num_reqs
        # (e.g. padded_num_reqs=16 while model logits have 256 rows). Pre-warm the
        # tiny 1D scatter program for every reachable (req_bucket, sampler_bucket)
        # pair (sampler_sizes is a superset of all request buckets) so sparse or
        # non-power-of-two sampling windows never trigger a synchronous XLA
        # compile stall on the serving hot path.
        replicated = getattr(self, "host_payloads_replicated", False)
        for r in sampler_sizes:
            for s in (b for b in sampler_sizes if b <= r):
                compact_toks = jnp.zeros((s,), dtype=jnp.int32, device=self._sampler_sharding)
                compact_valid = jnp.zeros((s,), dtype=jnp.bool_, device=self._sampler_sharding)
                scatter_pos = put_host_payload(
                    numpy.arange(s, dtype=numpy.int32),
                    self._sampler_sharding,
                    host_payloads_replicated=replicated,
                )
                scattered_toks, _ = self._scatter_sampler_outputs(
                    compact_toks,
                    compact_valid,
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
        """Compact the sampler workload to rows that can actually emit tokens.

        The model forward may still need a wider request window to preserve
        sparse row layout, especially for async scheduling. The sampler only
        needs rows that are both active and scheduled, so compacting here
        avoids burning top-k/top-p work on zero-token rows.
        """
        padded_num_reqs = int(padded_num_reqs)
        sched_arr = numpy.asarray(scheduled_full_cpu, dtype=numpy.int32).reshape(-1)
        active_arr = numpy.asarray(active_mask_full_cpu, dtype=numpy.bool_).reshape(-1)
        row_idx_arr = numpy.asarray(window_row_indices_cpu, dtype=numpy.int32).reshape(-1)
        computed_arr = numpy.asarray(num_computed_tokens_cpu, dtype=numpy.int32).reshape(-1)
        available_count = min(
            padded_num_reqs,
            int(sched_arr.shape[0]),
            int(active_arr.shape[0]),
            int(row_idx_arr.shape[0]),
            int(computed_arr.shape[0]),
        )
        sched_avail = sched_arr[:available_count]
        active_avail = active_arr[:available_count]
        sample_positions = numpy.flatnonzero(active_avail & (sched_avail > 0))
        sample_count = int(sample_positions.size)
        if sample_count <= 0:
            raise RuntimeError("Sampler compaction found no scheduled active rows for a non-empty execution window.")

        sampler_padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
            sample_count,
            upper_limit=padded_num_reqs,
            min_input_pad=int(getattr(self, "_sampler_min_input_pad", 1)),
        )

        gather_positions = self._sampler_gather_positions_cpu
        sampling_seeds = self._sampler_sampling_seeds_cpu
        scatter_positions = self._sampler_scatter_positions_cpu
        window_rows = self._sampler_window_row_indices_cpu
        scheduled_out = self._sampler_scheduled_cpu
        seq_lens_out = self._sampler_seq_lens_cpu
        active_out = self._sampler_active_mask_cpu
        temperature_out = self._sampler_temperature_cpu
        top_p_out = self._sampler_top_p_cpu
        top_k_out = self._sampler_top_k_cpu
        min_p_out = self._sampler_min_p_cpu
        frequency_out = self._sampler_frequency_penalties_cpu
        presence_out = self._sampler_presence_penalties_cpu
        repetition_out = self._sampler_repetition_penalties_cpu

        prefix_cache = getattr(self, "_sampler_prefix_cpu_by_reqs", None)
        if prefix_cache is not None:
            padding_range = prefix_cache.get(sampler_padded_num_reqs)
            if padding_range is None:
                padding_range = numpy.arange(sampler_padded_num_reqs, dtype=numpy.int32)
                prefix_cache[sampler_padded_num_reqs] = padding_range
        else:
            padding_range = numpy.arange(sampler_padded_num_reqs, dtype=numpy.int32)

        if sample_count < sampler_padded_num_reqs:
            gather_positions[sample_count:sampler_padded_num_reqs] = 0
            window_rows[sample_count:sampler_padded_num_reqs] = 0
            scheduled_out[sample_count:sampler_padded_num_reqs] = 0
            seq_lens_out[sample_count:sampler_padded_num_reqs] = 0
            active_out[sample_count:sampler_padded_num_reqs] = False
            temperature_out[sample_count:sampler_padded_num_reqs] = 1.0
            top_p_out[sample_count:sampler_padded_num_reqs] = 1.0
            top_k_out[sample_count:sampler_padded_num_reqs] = 0
            min_p_out[sample_count:sampler_padded_num_reqs] = 0.0
            frequency_out[sample_count:sampler_padded_num_reqs] = 0.0
            presence_out[sample_count:sampler_padded_num_reqs] = 0.0
            repetition_out[sample_count:sampler_padded_num_reqs] = 1.0
            tail_ids = padded_num_reqs + padding_range[sample_count:sampler_padded_num_reqs]
            sampling_seeds[sample_count:sampler_padded_num_reqs] = tail_ids
            scatter_positions[sample_count:sampler_padded_num_reqs] = tail_ids

        # Fast contiguous-prefix path (steady decode): sample_positions == [0, ..., sample_count - 1].
        # Eliminates 14 padded-copy allocations and 12 fancy-index temporary arrays per decode step.
        is_dense_prefix = int(sample_positions[-1]) == sample_count - 1
        if (
            is_dense_prefix
            and int(temperature_cpu.shape[0]) >= sample_count
            and int(top_p_cpu.shape[0]) >= sample_count
            and int(top_k_cpu.shape[0]) >= sample_count
            and int(min_p_cpu.shape[0]) >= sample_count
            and int(frequency_penalties_cpu.shape[0]) >= sample_count
            and int(presence_penalties_cpu.shape[0]) >= sample_count
            and int(repetition_penalties_cpu.shape[0]) >= sample_count
        ):
            dense_idx = padding_range[:sample_count]
            gather_positions[:sample_count] = dense_idx
            sampling_seeds[:sample_count] = dense_idx
            scatter_positions[:sample_count] = dense_idx
            window_rows[:sample_count] = row_idx_arr[:sample_count]
            scheduled_out[:sample_count] = sched_avail[:sample_count]
            numpy.add(computed_arr[:sample_count], sched_avail[:sample_count], out=seq_lens_out[:sample_count])
            active_out[:sample_count] = True
            temperature_out[:sample_count] = temperature_cpu[:sample_count]
            top_p_out[:sample_count] = top_p_cpu[:sample_count]
            top_k_out[:sample_count] = top_k_cpu[:sample_count]
            min_p_out[:sample_count] = min_p_cpu[:sample_count]
            frequency_out[:sample_count] = frequency_penalties_cpu[:sample_count]
            presence_out[:sample_count] = presence_penalties_cpu[:sample_count]
            repetition_out[:sample_count] = repetition_penalties_cpu[:sample_count]
        else:
            gather_positions[:sample_count] = sample_positions
            sampling_seeds[:sample_count] = sample_positions
            scatter_positions[:sample_count] = sample_positions
            window_rows[:sample_count] = row_idx_arr[sample_positions]
            scheduled_out[:sample_count] = sched_avail[sample_positions]
            seq_lens_out[:sample_count] = computed_arr[sample_positions] + sched_avail[sample_positions]
            active_out[:sample_count] = True
            temperature_out[:sample_count] = self._padded_cpu_window(
                temperature_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=1.0,
            )[sample_positions]
            top_p_out[:sample_count] = self._padded_cpu_window(
                top_p_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=1.0,
            )[sample_positions]
            top_k_out[:sample_count] = self._padded_cpu_window(
                top_k_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.int32,
                fill_value=0,
            )[sample_positions]
            min_p_out[:sample_count] = self._padded_cpu_window(
                min_p_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=0.0,
            )[sample_positions]
            frequency_out[:sample_count] = self._padded_cpu_window(
                frequency_penalties_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=0.0,
            )[sample_positions]
            presence_out[:sample_count] = self._padded_cpu_window(
                presence_penalties_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=0.0,
            )[sample_positions]
            repetition_out[:sample_count] = self._padded_cpu_window(
                repetition_penalties_cpu,
                padded_num_reqs=padded_num_reqs,
                dtype=numpy.float32,
                fill_value=1.0,
            )[sample_positions]
        total_tokens = int(scheduled_out[:sample_count].sum())
        return sample_count, sampler_padded_num_reqs, total_tokens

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
        gather_positions_cpu: numpy.ndarray,
        sampling_seeds_cpu: numpy.ndarray,
        scatter_positions_cpu: numpy.ndarray,
        compact_window_row_indices_cpu: numpy.ndarray,
        compact_scheduled_cpu: numpy.ndarray,
        compact_seq_lens_cpu: numpy.ndarray,
        compact_active_mask_cpu: numpy.ndarray,
        compact_temperature_cpu: numpy.ndarray,
        compact_top_p_cpu: numpy.ndarray,
        compact_top_k_cpu: numpy.ndarray,
        compact_min_p_cpu: numpy.ndarray,
        compact_frequency_penalties_cpu: numpy.ndarray,
        compact_presence_penalties_cpu: numpy.ndarray,
        compact_repetition_penalties_cpu: numpy.ndarray,
        need_penalties: bool,
        sampling_constraints: SamplingConstraints | None = None,
        token_counts_full: jax.Array | None = None,
        logits_gather_positions_cpu: numpy.ndarray | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Run the compiled sampler step over only the rows that need sampling.

        Executes the pre-compiled sampler function, converting model logits
        into sampled tokens based on per-request sampling parameters.

        Args:
            num_tokens: Number of tokens for bucket selection.
            padded_num_reqs: Model-side padded request count for the current window.
            sampler_padded_num_reqs: Sampler-side padded request count after
                compacting out zero-token rows.
            sampler_num_reqs: Actual number of compacted sampler rows.
            sampler_total_tokens: Total scheduled tokens in the compacted sampler batch.
            req_num_tokens_full_cpu: Target token count per request [max_num_reqs].
            logits: Model output logits [padded_num_reqs, vocab_size].
            rng_key: JAX random key for stochastic sampling.
            gather_positions_cpu: Model-row indices used to gather compact logits.
            sampling_seeds_cpu: Original model-row indices used to preserve
                exact per-row RNG fold-ins.
            scatter_positions_cpu: Output positions used to scatter compact
                results back to the model-window layout.
            compact_window_row_indices_cpu: Global request-row indices aligned
                with the compact sampler rows.
            compact_scheduled_cpu: Scheduled token counts for compact rows.
            compact_seq_lens_cpu: Sequence lengths after the forward pass.
            compact_active_mask_cpu: Active sampler rows.
            compact_temperature_cpu: Temperature per compact row.
            compact_top_p_cpu: Top-p per compact row.
            compact_top_k_cpu: Top-k per compact row.
            compact_min_p_cpu: Min-p per compact row.
            compact_frequency_penalties_cpu: Frequency penalty per compact row.
            compact_presence_penalties_cpu: Presence penalty per compact row.
            compact_repetition_penalties_cpu: Repetition penalty per compact row.
            need_penalties: Whether any request in the window uses penalties.
            sampling_constraints: The window rows' sparse logit bias, allow-lists and banned next tokens, or
                ``None``. Applied to the compact logits before sampling.
            token_counts_full: Token counts to sample with instead of the live ones (the compile warm-up passes
                scratch counts). ``None`` uses the live counts, rebuilding them first when penalties need it.

        Returns:
            Tuple of (updated_rng_key, sampled_tokens, valid_mask, updated_token_counts) where:
            - updated_rng_key: New RNG key for next step.
            - sampled_tokens: Generated token IDs [padded_num_reqs], -1 for invalid.
            - valid_mask: Boolean mask indicating valid samples [padded_num_reqs].
            - updated_token_counts: Exact device-side token counts [max_num_reqs, vocab_size].

        Note:
            This method does not block on completion, allowing the caller to
            overlap host work while the device executes. The caller should
            synchronize on the returned arrays when ready to use them.
        """
        sampler_active = compact_active_mask_cpu[:sampler_padded_num_reqs].astype(numpy.bool_, copy=False)
        use_greedy_sampler = bool(
            not need_penalties
            and numpy.all(
                numpy.where(
                    sampler_active,
                    compact_temperature_cpu[:sampler_padded_num_reqs] <= 0.0,
                    True,
                )
            )
        )
        sampler_fn = self._sampler_executor.get_compiled(
            num_tokens=num_tokens,
            padded_num_reqs=sampler_padded_num_reqs,
            greedy=use_greedy_sampler,
        )
        sampler_sharding = getattr(self, "_sampler_sharding", self._empty_sharding)
        if token_counts_full is None:
            if need_penalties:
                self._ensure_sampler_penalty_state()
            if self._sampler_penalty_state_ready and self._sampler_token_counts is not None:
                token_counts_full = self._sampler_token_counts
            else:
                token_counts_full = self._get_zero_token_counts()
        sampler_packed_i32 = self._sampler_packed_i32_cpu_by_reqs.get(int(sampler_padded_num_reqs))
        if sampler_packed_i32 is None:
            sampler_packed_i32 = numpy.zeros((10, int(sampler_padded_num_reqs)), dtype=numpy.int32)
            self._sampler_packed_i32_cpu_by_reqs[int(sampler_padded_num_reqs)] = sampler_packed_i32
        sampler_packed_f32 = self._sampler_packed_f32_cpu_by_reqs.get(int(sampler_padded_num_reqs))
        if sampler_packed_f32 is None:
            sampler_packed_f32 = numpy.zeros((6, int(sampler_padded_num_reqs)), dtype=numpy.float32)
            self._sampler_packed_f32_cpu_by_reqs[int(sampler_padded_num_reqs)] = sampler_packed_f32

        sampler_packed_f32[0] = compact_temperature_cpu[:sampler_padded_num_reqs]
        sampler_packed_f32[1] = compact_top_p_cpu[:sampler_padded_num_reqs]
        sampler_packed_f32[2] = compact_min_p_cpu[:sampler_padded_num_reqs]
        sampler_packed_f32[3] = compact_frequency_penalties_cpu[:sampler_padded_num_reqs]
        sampler_packed_f32[4] = compact_presence_penalties_cpu[:sampler_padded_num_reqs]
        sampler_packed_f32[5] = compact_repetition_penalties_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[0] = sampling_seeds_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[1] = compact_scheduled_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[2] = compact_seq_lens_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[3] = compact_window_row_indices_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[4] = compact_active_mask_cpu[:sampler_padded_num_reqs].astype(numpy.int32)
        sampler_packed_i32[5] = compact_top_k_cpu[:sampler_padded_num_reqs]
        sampler_packed_i32[6].fill(0)
        if int(sampler_num_reqs) > 0:
            live_gather_positions = gather_positions_cpu[: int(sampler_num_reqs)]
            sampler_packed_i32[6, : int(sampler_num_reqs)] = req_num_tokens_full_cpu[live_gather_positions]
        # Preserve all 64 seed bits and use an explicit presence bit: every
        # integer, including zero and negative seeds, is a legitimate stream.
        sampler_packed_i32[7:10].fill(0)
        request_seeds = getattr(self, "request_seeds", None)
        if request_seeds:
            seed_words = sampler_packed_i32[7:9].view(numpy.uint32)
            for local_row in range(int(sampler_num_reqs)):
                global_row = int(compact_window_row_indices_cpu[local_row])
                seed = request_seeds.get(global_row)
                if seed is not None:
                    unsigned_seed = int(seed) & ((1 << 64) - 1)
                    seed_words[0, local_row] = unsigned_seed & 0xFFFFFFFF
                    seed_words[1, local_row] = unsigned_seed >> 32
                    sampler_packed_i32[9, local_row] = 1
            # Unseeded rows only consume ``seq_lens`` and ``req_num_tokens`` via
            # ``seq_lens >= req_num_tokens`` across all compiled samplers. Normalize
            # unseeded rows so steady-state decode keeps ``sampler_packed_i32``
            # byte-identical across steps and hits the host payload cache (0 H2D puts),
            # while seeded rows retain exact ``seq_lens`` for per-position RNG folding.
            unseeded_mask = sampler_packed_i32[9] == 0
            if unseeded_mask.any():
                emits_next = sampler_packed_i32[2] >= sampler_packed_i32[6]
                sampler_packed_i32[2, unseeded_mask] = emits_next[unseeded_mask].astype(numpy.int32)
                sampler_packed_i32[6, unseeded_mask] = 1
        else:
            emits_next = sampler_packed_i32[2] >= sampler_packed_i32[6]
            sampler_packed_i32[2] = emits_next.astype(numpy.int32)
            sampler_packed_i32[6].fill(1)
        self._sampler_packed_misc_i32_cpu[0] = numpy.int32(sampler_num_reqs)
        self._sampler_packed_misc_i32_cpu[1] = numpy.int32(sampler_total_tokens)

        top_p_fn = None
        if not use_greedy_sampler:
            top_p_fn = self._plain_top_p_sampler(
                sampler_padded_num_reqs=int(sampler_padded_num_reqs),
                need_penalties=need_penalties,
                packed_f32=sampler_packed_f32,
                packed_i32=sampler_packed_i32,
                num_reqs=int(sampler_num_reqs),
            )
        # Snapshot reused host scratch buffers before async device_put so an
        # overlapped next step cannot overwrite bytes while PJRT/CPU transfer
        # or execution is still reading them. Content-cache each of the three
        # packed arrays independently so steady-state stochastic decode reuses
        # unchanged ``packed_f32`` and ``packed_misc_i32`` even though
        # ``packed_i32`` (seq_lens / req_num_tokens) increments every step.
        # Disable the local cache whenever multi-host broadcast is required so
        # every process enters broadcast_one_to_all symmetrically and never
        # reuses stale host payloads.
        replicated = getattr(self, "host_payloads_replicated", False)
        broadcast_needed = host_payload_broadcast_needed(replicated)
        if broadcast_needed:
            sampler_host_payload = (
                sampler_packed_f32.copy(),
                sampler_packed_i32.copy(),
                self._sampler_packed_misc_i32_cpu.copy(),
            )
            sampler_host_payload = multihost_utils.broadcast_one_to_all(sampler_host_payload)
            with jax.named_scope("easydel/esurge/sampler/place_metadata"):
                if device_put_equality_check_redundant(True):
                    packed_f32, packed_i32, packed_misc_i32 = put_host_payload(
                        sampler_host_payload, sampler_sharding, host_payloads_replicated=True
                    )
                else:
                    packed_f32, packed_i32, packed_misc_i32 = _device_put_tree_uniform(
                        sampler_host_payload, sampler_sharding
                    )
        else:
            slot_cache = getattr(self, "_sampler_host_payload_cache", None)
            if not isinstance(slot_cache, dict):
                slot_cache = {}
                self._sampler_host_payload_cache = slot_cache
            raw_slots = (sampler_packed_f32, sampler_packed_i32, self._sampler_packed_misc_i32_cpu)
            placed_slots: list[jax.Array | None] = [None, None, None]
            miss_indices: list[int] = []
            miss_keys: list[tuple] = []
            miss_copies: list[numpy.ndarray] = []
            for slot_idx, raw_arr in enumerate(raw_slots):
                slot_key = (raw_arr.shape, raw_arr.tobytes(), sampler_sharding)
                cached_slot = slot_cache.get(slot_idx)
                if cached_slot is not None and cached_slot[0] == slot_key:
                    placed_slots[slot_idx] = cached_slot[1]
                else:
                    miss_indices.append(slot_idx)
                    miss_keys.append(slot_key)
                    miss_copies.append(raw_arr.copy())
            if miss_copies:
                with jax.named_scope("easydel/esurge/sampler/place_metadata"):
                    if len(miss_copies) == 1:
                        if device_put_equality_check_redundant(replicated):
                            miss_placed = (
                                put_host_payload(miss_copies[0], sampler_sharding, host_payloads_replicated=replicated),
                            )
                        else:
                            miss_placed = (jax.device_put(miss_copies[0], sampler_sharding),)
                    elif device_put_equality_check_redundant(replicated):
                        miss_placed = put_host_payload(
                            tuple(miss_copies), sampler_sharding, host_payloads_replicated=replicated
                        )
                    else:
                        miss_placed = _device_put_tree_uniform(tuple(miss_copies), sampler_sharding)
                for slot_idx, slot_key, dev_arr in zip(miss_indices, miss_keys, miss_placed, strict=True):
                    slot_cache[slot_idx] = (slot_key, dev_arr)
                    placed_slots[slot_idx] = dev_arr
            packed_f32, packed_i32, packed_misc_i32 = placed_slots[0], placed_slots[1], placed_slots[2]
        sampler_prefix = self._sampler_prefix_cpu_by_reqs.get(int(sampler_padded_num_reqs))
        if sampler_prefix is None:
            sampler_prefix = numpy.arange(sampler_padded_num_reqs, dtype=numpy.int32)
            self._sampler_prefix_cpu_by_reqs[int(sampler_padded_num_reqs)] = sampler_prefix
        logits_gather_cpu = gather_positions_cpu if logits_gather_positions_cpu is None else logits_gather_positions_cpu
        live_count = int(sampler_num_reqs)
        # Only live rows [0:live_count] are active; padded tail slots have active=False
        # and are masked out by the sampler, so a contiguous 0..live_count-1 prefix
        # qualifies for zero-gather slicing / zero-scatter return even when live_count
        # is not a power of two.
        prefix_gather_layout = live_count == 0 or (
            int(sampler_padded_num_reqs) <= int(logits.shape[0])
            and numpy.array_equal(
                logits_gather_cpu[:live_count],
                sampler_prefix[:live_count],
            )
        )
        prefix_scatter_layout = live_count == 0 or (
            int(sampler_padded_num_reqs) <= int(padded_num_reqs)
            and numpy.array_equal(
                scatter_positions_cpu[:live_count],
                sampler_prefix[:live_count],
            )
        )
        with jax.named_scope("easydel/esurge/sampler/gather_logits"):
            if prefix_gather_layout:
                rows = int(sampler_padded_num_reqs)
                compact_logits = logits if rows == int(logits.shape[0]) else _logit_rows_prefix(logits, rows=rows)
            else:
                logits_sharding = logits.sharding
                if isinstance(logits_sharding, jax.sharding.NamedSharding):
                    gather_sharding: jax.sharding.Sharding = jax.sharding.NamedSharding(
                        logits_sharding.mesh, jax.sharding.PartitionSpec()
                    )
                else:
                    gather_sharding = logits_sharding
                gather_slice = logits_gather_cpu[:sampler_padded_num_reqs]
                gather_positions_for_logits = None
                if not broadcast_needed:
                    idx_cache = getattr(self, "_sampler_index_payload_cache", None)
                    if not isinstance(idx_cache, dict):
                        idx_cache = {}
                        self._sampler_index_payload_cache = idx_cache
                    gather_key = (
                        "gather",
                        gather_slice.shape,
                        gather_slice.tobytes(),
                        sampler_sharding,
                        gather_sharding,
                    )
                    gather_positions_for_logits = idx_cache.get(gather_key)
                if gather_positions_for_logits is None:
                    gather_positions = put_host_payload(
                        gather_slice.copy(),
                        sampler_sharding,
                        host_payloads_replicated=replicated,
                    )
                    if gather_sharding is sampler_sharding or gather_sharding == sampler_sharding:
                        gather_positions_for_logits = gather_positions
                    else:
                        gather_positions_for_logits = jax.device_put(gather_positions, gather_sharding)
                    if not broadcast_needed:
                        if len(idx_cache) >= 64:
                            idx_cache.pop(next(iter(idx_cache)))
                        idx_cache[gather_key] = gather_positions_for_logits
                compact_logits = _logit_rows_at(logits, gather_positions_for_logits)

        constraints = compact_sampling_constraints(gather_positions_cpu[:sampler_padded_num_reqs], sampling_constraints)
        if constraints is not None:
            # Only steps whose requests carry a constraint pay this (a few sparse entries, one scatter program); the
            # compiled sampler signature is unchanged.
            with jax.named_scope("easydel/esurge/sampler/constraints"):
                placed = put_host_payload(constraints, sampler_sharding, host_payloads_replicated=replicated)
                compact_logits = apply_sparse_sampling_constraints(compact_logits, *placed)

        target_logits_sharding = getattr(self._sampler_executor, "_logits_sharding", sampler_sharding)
        compact_logits_sharding = getattr(compact_logits, "sharding", None)
        if compact_logits_sharding is not target_logits_sharding and compact_logits_sharding != target_logits_sharding:
            compact_logits = jax.device_put(compact_logits, target_logits_sharding)

        with jax.named_scope("easydel/esurge/sampler/run_jit"):
            if top_p_fn is not None:
                # Penalties are off for this window, so the token counts are neither read nor updated.
                rng_key, compact_tokens, compact_valid_mask = top_p_fn(
                    packed_f32, packed_i32, packed_misc_i32, compact_logits, rng_key, token_counts_full
                )
            else:
                rng_key, compact_tokens, compact_valid_mask, token_counts_full = sampler_fn(
                    packed_f32,
                    packed_i32,
                    packed_misc_i32,
                    compact_logits,
                    rng_key,
                    token_counts_full,
                )
        if prefix_scatter_layout and int(sampler_padded_num_reqs) == int(padded_num_reqs):
            return rng_key, compact_tokens, compact_valid_mask, token_counts_full
        with jax.named_scope("easydel/esurge/sampler/scatter_to_model_rows"):
            scatter_slice = scatter_positions_cpu[:sampler_padded_num_reqs]
            scatter_positions = None
            if not broadcast_needed:
                idx_cache = getattr(self, "_sampler_index_payload_cache", None)
                if not isinstance(idx_cache, dict):
                    idx_cache = {}
                    self._sampler_index_payload_cache = idx_cache
                scatter_key = ("scatter", scatter_slice.shape, scatter_slice.tobytes(), sampler_sharding)
                scatter_positions = idx_cache.get(scatter_key)
            if scatter_positions is None:
                scatter_positions = put_host_payload(
                    scatter_slice.copy(),
                    sampler_sharding,
                    host_payloads_replicated=replicated,
                )
                if not broadcast_needed:
                    if len(idx_cache) >= 64:
                        idx_cache.pop(next(iter(idx_cache)))
                    idx_cache[scatter_key] = scatter_positions
            out_tokens_full, valid_mask_full = self._scatter_sampler_outputs(
                compact_tokens,
                compact_valid_mask,
                scatter_positions,
                padded_num_reqs=padded_num_reqs,
            )
        return rng_key, out_tokens_full, valid_mask_full, token_counts_full
