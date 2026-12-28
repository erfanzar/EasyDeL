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

"""CPU-first batch metadata preparation for eSurge execution.

This module extracts the host-side batch preparation logic from the runner's
execution manager. The step inputs are built on the host by surgecore's compiled
``HostPayloadBuilder`` (EasyDeL's native host library, GIL released) into
preallocated NumPy staging buffers, and the consolidated payload moves to the
device via `jax.device_put`.

The CPU-first approach offers several performance benefits:
    - Avoids repeated small device transfers (high latency overhead)
    - Enables NumPy vectorization for metadata computation
    - Consolidates all data into a single device_put call
    - Supports async/double-buffered transfers for pipelining

The BatchMetadataPreparer handles:
    - Token packing: Flattening multiple requests into a contiguous batch
    - Position computation: Computing absolute positions for each token
    - Page table preparation: Setting up KV cache page mappings
    - Slot mapping (v2): Computing per-slice KV cache slot assignments
    - Request distribution (v3): Computing decode/prefill request splits
    - Sampling parameter extraction: Temperature, top_k, top_p, min_p
    - VLM data preparation: mRoPE positions, prefill embeddings, visual data

Classes:
    BatchMetadataPreparer: Prepares and transfers per-step metadata for
        model execution using CPU-first computation strategy.

Example:
    >>> preparer = BatchMetadataPreparer(
    ...     metadata=cache_config,
    ...     empty_sharding=sharding,
    ...     max_num_tokens=4096,
    ...     max_num_reqs=32,
    ...     max_model_len=8192,
    ...     min_input_pad=8,
    ... )
    >>>
    >>> batch_metadata, *buffers = preparer.prepare_batch_metadata(
    ...     num_tokens_static=256,
    ...     scheduled_full_cpu=scheduled,
    ...     active_mask_full_cpu=active_mask,
    ...     input_ids_buf=input_ids_buf,
    ...     position_ids_buf=position_ids_buf,
    ...     token_ids_cpu=token_ids,
    ...     num_computed_tokens_cpu=num_computed,
    ...     temperature_cpu=temperatures,
    ...     top_p_cpu=top_ps,
    ...     top_k_cpu=top_ks,
    ...     min_p_cpu=min_ps,
    ...     page_table_cpu=page_table,
    ...     padded_num_reqs_in=16,
    ... )
"""

from __future__ import annotations

import dataclasses
import os
import time
import typing as tp
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp
from jax.sharding import NamedSharding, SingleDeviceSharding

from easydel.caching import RaggedPagesCacheConfig, RaggedPagesMetadata, UnifiedAttentionCacheConfig
from easydel.inference.esurge.runners.host_sync import host_payload_broadcast_needed, put_host_payload
from easydel.utils import flags

from ...page_table import PAGE_TABLE_PADDING_VAL, SLOT_MAPPING_PADDING_VAL
from ..async_types import DeviceInputTokenHandoff, DeviceSpecWindowHandoff
from ..execution_types import BatchMetadata, CacheGroupInputs, StepI32SlabLayout

_DEFAULT_PUT_HOST_PAYLOAD = put_host_payload
_DEFAULT_JAX_DEVICE_PUT = jax.device_put

try:
    from jax._src import config as _jax_config
    from jax._src import core as _jax_core
    from jax._src.lib import _jax as _jax_cpp
    from jax._src.lib import xla_client as _jax_xc

    _FAST_SHARD_ARGS = getattr(_jax_cpp, "shard_args", None)
    _FAST_BATCHED_DEVICE_PUT = getattr(_jax_xc, "batched_device_put", None)
    _ShapedArray = getattr(_jax_core, "ShapedArray", None)
    _FAST_REUSE_SEMANTICS = _jax_xc.ArrayCopySemantics.REUSE_INPUT
    _FAST_NONE_1 = [None]
    _FAST_REUSE_1 = [_FAST_REUSE_SEMANTICS]
except Exception:
    _jax_config = None
    _jax_core = None
    _FAST_SHARD_ARGS = None
    _FAST_BATCHED_DEVICE_PUT = None
    _ShapedArray = None
    _FAST_REUSE_SEMANTICS = None
    _FAST_NONE_1 = [None]
    _FAST_REUSE_1 = []

_FAST_CANONICAL_DTYPES = frozenset(
    (
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.int16),
        np.dtype(np.uint16),
        np.dtype(np.int8),
        np.dtype(np.uint8),
        np.dtype(np.bool_),
        np.dtype(np.float32),
        np.dtype(np.float16),
    )
)


def _align4_i32(n: int) -> int:
    """Round an ``int32`` element count up to a multiple of 4 (16-byte alignment)."""
    return (int(n) + 3) & ~3


@dataclasses.dataclass(frozen=True)
class _V2SlabTailLayout:
    """16-byte-aligned v2 slot-mapping tail appended after :attr:`StepI32SlabLayout.total_len`.

    Carries main and per-cache-group ``(slot_mapping, num_kv_update_slices)``
    slices inside ``BatchMetadata.packed_step_i32`` so ``unified_attention``
    (v2) models share the single-H2D-put slab transport without changing
    :class:`StepI32SlabLayout`.
    """

    base_off: int
    slot_off: int
    slot_slices: int
    nkv_off: int
    group_tails: tuple[tuple[int, int, int], ...]
    total_len: int


def compute_v2_slab_tail_layout(
    layout: StepI32SlabLayout,
    *,
    metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None,
    cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
    max_num_tokens: int,
    max_num_reqs: int,
) -> _V2SlabTailLayout:
    """Compute the deterministic 16-byte-aligned v2 tail layout for ``packed_step_i32``."""
    cursor = int(layout.total_len)

    def _alloc(count: int) -> int:
        nonlocal cursor
        off = cursor
        cursor += _align4_i32(count)
        return off

    if metadata is not None and getattr(metadata, "version", "v3") == "v2":
        slot_slices = int(metadata.get_padded_num_slices(int(max_num_tokens), int(max_num_reqs)))
        slot_off = _alloc(3 * slot_slices)
        nkv_off = _alloc(1)
    else:
        slot_slices = 0
        slot_off = -1
        nkv_off = -1

    group_tails: list[tuple[int, int, int]] = []
    for cfg in cache_group_configs:
        if getattr(cfg, "version", "v3") == "v2":
            g_slices = int(cfg.get_padded_num_slices(int(max_num_tokens), int(max_num_reqs)))
            g_slot_off = _alloc(3 * g_slices)
            g_nkv_off = _alloc(1)
            group_tails.append((g_slot_off, g_slices, g_nkv_off))
        else:
            group_tails.append((-1, 0, -1))

    return _V2SlabTailLayout(
        base_off=int(layout.total_len),
        slot_off=slot_off,
        slot_slices=slot_slices,
        nkv_off=nkv_off,
        group_tails=tuple(group_tails),
        total_len=cursor,
    )


#: Host-payload slots at or below this size are content-hashed and their
#: device copies reused when unchanged (steady decode keeps most slots
#: byte-identical). Larger slots always transfer: hashing them would cost
#: more than the dispatch it saves.
_PAYLOAD_PUT_CACHE_LIMIT_BYTES = 1 << 16

#: The page-table slot keeps its own version-driven device cache upstream;
#: when it arrives here as a host array that cache already decided a fresh
#: transfer is required (bumped or unknown version), and the content cache
#: must not alias it back to a stale device array.
_PAYLOAD_PAGE_TABLE_INDEX = 3
_PAYLOAD_PACKED_I32_INDEX = 4


_batch_metadata_dump_dir: str | None = None


def set_batch_metadata_dump_dir(path: str | None) -> None:
    """Enable (or disable with ``None``) the per-step batch-metadata ring dump.

    Debug API: when set, every ``prepare_batch_metadata`` call writes an
    8-slot ring of ``batchmeta_{step%%8}.npz`` files (scheduled/computed/
    seq_lens/qsl/page_table snapshots) to *path*. This is the capture that
    root-caused the RPA v3 empty-row device hang; pair it with a standalone
    kernel replay to reproduce device faults from live engine metadata.

    Args:
        path: Target directory (created on first write), or ``None`` to
            disable dumping.
    """
    global _batch_metadata_dump_dir
    _batch_metadata_dump_dir = path


def get_batch_metadata_dump_dir() -> str | None:
    """Return the active batch-metadata dump directory (``None`` = off)."""
    return _batch_metadata_dump_dir


def _host_payload_builder(buffers: dict[str, np.ndarray], **config: tp.Any) -> tp.Any:
    """Construct surgecore's step-input builder over one set of staging buffers.

    surgecore is EasyDeL's compiled host library. It is imported here, when a
    preparer (or its async buffer set) is constructed, so ``import easydel`` and
    training without generation never load it.

    Raises:
        ImportError: surgecore or its compiled module is not available.
    """
    try:
        from surgecore import HostPayloadBuilder
    except ImportError as exc:
        raise ImportError(
            "eSurge's batch preparer builds its step inputs with surgecore, EasyDeL's compiled host library "
            "(libs/surgecore). Install the surgecore wheel, or build it with maturin as libs/surgecore/README.md "
            "describes."
        ) from exc
    return HostPayloadBuilder(buffers=buffers, **config)


class BatchMetadataPreparer:
    """Prepare and transfer per-step metadata for model execution.

    The BatchMetadataPreparer handles the CPU-side preparation of batch
    metadata required for each inference step. It uses preallocated NumPy
    buffers to minimize per-step allocation overhead and consolidates all
    data into efficient device transfers.

    The preparer supports two operation modes:
        - Synchronous: prepare_batch_metadata() computes and transfers immediately
        - Async (double-buffered): start_async_prep() initiates transfer,
          get_async_prep_result() retrieves results

    Attributes:
        metadata (RaggedPagesCacheConfig | UnifiedAttentionCacheConfig): KV cache
            configuration containing page size and attention version.
        max_num_tokens (int): Maximum tokens per batch.
        max_num_reqs (int): Maximum concurrent requests.
        max_model_len (int): Maximum sequence length.
        min_input_pad (int): Minimum padding for request count bucketing.
        last_prep_stats (dict[str, float]): Timing statistics from the last
            prepare_batch_metadata() call.

    Example:
        >>> preparer = BatchMetadataPreparer(
        ...     metadata=cache_config,
        ...     empty_sharding=sharding,
        ...     max_num_tokens=4096,
        ...     max_num_reqs=32,
        ...     max_model_len=8192,
        ...     min_input_pad=8,
        ... )
        >>> batch_metadata, *_ = preparer.prepare_batch_metadata(...)
    """

    def __init__(
        self,
        *,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None,
        empty_sharding: jax.sharding.Sharding,
        max_num_tokens: int,
        max_num_reqs: int,
        max_model_len: int,
        min_input_pad: int,
        enable_spec_recurrent_commit: bool = False,
        input_sharding: jax.sharding.Sharding | None = None,
        slot_indexed_state: bool = False,
        recurrent_slot_group_size: int = 1,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
        host_payloads_replicated: bool = False,
        pack_step_i32: bool = False,
        pack_v2_step_i32: bool = False,
    ) -> None:
        """Initialize the BatchMetadataPreparer.

        Args:
            metadata: KV cache configuration. Determines which attention
                version (v2 with slot_mapping or v3 with request_distribution)
                is used for metadata preparation.
            empty_sharding: Default JAX sharding for replicated arrays.
                Applied to all transferred tensors.
            max_num_tokens: Maximum tokens per batch. Determines buffer sizes
                for token-level arrays (input_ids, positions).
            max_num_reqs: Maximum concurrent requests. Determines buffer sizes
                for request-level arrays (temperatures, page tables).
            max_model_len: Maximum sequence length. Used for validation and
                some buffer sizing.
            min_input_pad: Minimum padding for request count bucketing.
                Request counts are padded to powers of 2 starting from this
                minimum.
            enable_spec_recurrent_commit: If True, the host payload reserves a
                slot for the speculative recurrent commit metadata. Required
                when running the recurrent-drafter speculative decoding path.
            slot_indexed_state: If True (requests own pooled state slots: compressed-window caches and recurrent
                layers that declare the eSurge slot contract), the per-row physical state-slot ids ride the payload as
                ``dp_recurrent_state_indices`` (shape ``[1, rows]``) even
                without SPMD DP, so the model can address per-request slot
                state that survives SequenceBuffer row moves.
            recurrent_slot_group_size: Recurrent slots per request, ``W``. Under rank-major DP every request's group
                lies in its rank's block of ``rows_per_rank * W`` slots and the payload carries rank-local slots.
            cache_group_configs: Independent pool configurations in runtime order.
                Empty preserves the single-table preparation API.
            layer_to_cache_group: Static model-layer to pool-index ownership mapping.
            host_payloads_replicated: This runner's host payloads are replicated
                by its coordinator, so redundant broadcasts can be omitted.

        Note:
            This constructor preallocates all CPU buffers to avoid per-step
            memory allocation. The memory footprint scales with max_num_tokens
            and max_num_reqs.
        """
        self.metadata = metadata
        self.host_payloads_replicated = bool(host_payloads_replicated)
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        if bool(self.cache_group_configs) != bool(self.layer_to_cache_group) or any(
            index < 0 or index >= len(self.cache_group_configs) for index in self.layer_to_cache_group
        ):
            raise ValueError("Grouped cache configs require a valid layer_to_cache_group mapping")
        for config in self.cache_group_configs:
            if int(getattr(config, "data_parallel_size", 1)) != int(getattr(metadata, "data_parallel_size", 1)):
                raise ValueError("Every cache group must use the model batch's data-parallel layout")
            if min(int(config.get_max_num_seqs()), int(max_num_reqs)) != min(
                int(metadata.get_max_num_seqs()), int(max_num_reqs)
            ):
                raise ValueError("Every cache group must use the same request-row capacity")
        self._cache_group_preparers: dict[int, tuple[tuple[int, ...], BatchMetadataPreparer]] = {}
        self._pending_group_result = None
        self._empty_sharding = empty_sharding
        self._input_sharding = input_sharding if input_sharding is not None else empty_sharding

        self.max_num_tokens = int(max_num_tokens)
        self.max_num_reqs = int(max_num_reqs)
        self.max_model_len = int(max_model_len)
        self.min_input_pad = int(min_input_pad)
        self._enable_spec_recurrent_commit = bool(enable_spec_recurrent_commit)
        self._slot_indexed_state = bool(slot_indexed_state)
        self._recurrent_slot_group_size = max(1, int(recurrent_slot_group_size))
        # Non-DP steps carry the per-row physical state slots as ``dp_recurrent_state_indices`` [1, rows].
        self._plain_recurrent_slots = self._slot_indexed_state

        self._metadata_version = metadata.version
        self._use_slot_mapping = self._metadata_version == "v2"
        self._use_request_distribution = not self._use_slot_mapping
        self._pack_step_i32 = (
            bool(pack_step_i32)
            and not self._use_slot_mapping
            and all(getattr(cfg, "version", "v3") != "v2" for cfg in self.cache_group_configs)
        )
        self._pack_v2_step_i32 = (
            bool(pack_v2_step_i32)
            and not self._pack_step_i32
            and (
                self._use_slot_mapping or any(getattr(cfg, "version", "v3") == "v2" for cfg in self.cache_group_configs)
            )
        )
        self._use_step_i32_slab = self._pack_step_i32 or self._pack_v2_step_i32
        self._step_slab_layouts: dict[int, StepI32SlabLayout] = {}
        self._v2_slab_tail_layouts: dict[StepI32SlabLayout, _V2SlabTailLayout] = {}
        self._empty_sharding_list: list[jax.sharding.Sharding] = [self._empty_sharding]
        self._last_fast_slab_meta: BatchMetadata | None = None
        self._last_fast_slab_leaves: tuple[tp.Any, ...] | None = None
        self._enable_dp_local_page_path = flags.get_bool(flags.EASYDEL_ENABLE_DP_LOCAL_PAGE_PATH)
        self._data_parallel_size = max(1, int(getattr(metadata, "data_parallel_size", 1) or 1))

        # Ragged paging shapes (compile-stable).
        num_reqs_max_model_len = (
            min(int(metadata.get_max_num_seqs()), self.max_num_reqs) if metadata is not None else self.max_num_reqs
        )
        self._num_reqs_max_model_len = max(int(num_reqs_max_model_len), 1)

        max_pages_per_req = int(getattr(metadata, "max_num_pages_per_req", 0)) if metadata is not None else 0
        self._max_pages_per_req = max(int(max_pages_per_req), 1)

        # Pre-allocate CPU buffers for fast batch metadata preparation
        self._input_ids_cpu = np.zeros((self.max_num_tokens,), dtype=np.int32)
        self._positions_cpu = np.zeros((self.max_num_tokens,), dtype=np.int32)
        self._query_start_loc_cpu = np.zeros((self.max_num_reqs + 1,), dtype=np.int32)
        self._seq_lens_cpu = np.zeros((self.max_num_reqs,), dtype=np.int32)
        self._logits_indices_cpu = np.zeros((self.max_num_reqs,), dtype=np.int32)
        self._scheduled_cpu = np.zeros((self.max_num_reqs,), dtype=np.int32)
        self._packed_qsl_seqlens_cpu = np.zeros((2, self.max_num_reqs + 1), dtype=np.int32)
        self._packed_i32_padded_cpu = np.zeros((3, self.max_num_reqs), dtype=np.int32)
        self._packed_f32_padded_cpu = np.zeros((6, self.max_num_reqs), dtype=np.float32)
        self._packed_misc_i32_cpu = np.zeros((5,), dtype=np.int32)
        self._spec_recurrent_commit_cpu = np.zeros((2, self.max_num_reqs), dtype=np.int32)
        self._pages_tables_cpu = np.full(
            (self._num_reqs_max_model_len, self._max_pages_per_req),
            PAGE_TABLE_PADDING_VAL,
            dtype=np.int32,
        )
        self._request_distribution_cpu = np.zeros((3,), dtype=np.int32)
        dp_query_rows = (
            (self._num_reqs_max_model_len // self._data_parallel_size) + 1
            if self._data_parallel_size > 0 and self._num_reqs_max_model_len % self._data_parallel_size == 0
            else 1
        )
        self._dp_query_start_loc_cpu = np.zeros((self._data_parallel_size, dp_query_rows), dtype=np.int32)
        self._dp_request_distribution_cpu = np.zeros((self._data_parallel_size, 3), dtype=np.int32)
        dp_rows_per_rank = max(1, dp_query_rows - 1)
        self._dp_context_lens_cpu = np.zeros((self._data_parallel_size, dp_rows_per_rank), dtype=np.int32)
        self._dp_recurrent_state_indices_cpu = np.zeros_like(self._dp_context_lens_cpu)
        self._dp_model_row_for_request_cpu = np.full((self.max_num_reqs,), -1, dtype=np.int32)
        self._num_kv_update_cpu = np.zeros((1,), dtype=np.int32)
        self._scheduled_full_placeholder_dev = jax.device_put(
            np.zeros((self.max_num_reqs,), dtype=np.int32),
            self._empty_sharding,
        )
        self._active_mask_full_placeholder_dev = jax.device_put(
            np.zeros((self.max_num_reqs,), dtype=np.bool_),
            self._empty_sharding,
        )

        # Async staging buffers are allocated lazily by ``_ensure_async_buffers`` on the first
        # ``start_async_prep`` call, so synchronous-only preparers do not pay for a second
        # full set of CPU buffers.
        self._async_buffers_ready = False

        # Device cache for `pages_tables`. This table is derived from the CPU page
        # table and is only required to change when pages are allocated/replaced
        # or request rows are moved/swapped/condensed.
        self._cached_pages_tables_dev: jax.Array | None = None
        self._cached_page_table_version: int | None = None
        self._cached_rows_to_copy: int | None = None

        if self._use_slot_mapping and metadata is not None:
            self._slices_per_page = metadata.num_slices_per_kv_cache_update_page
            self._max_padded_slices = int(metadata.get_padded_num_slices(self.max_num_tokens, self.max_num_reqs))
            self._slot_mapping_cpu = np.full(
                (3, self._max_padded_slices),
                SLOT_MAPPING_PADDING_VAL,
                dtype=np.int32,
            )
        else:
            self._max_padded_slices = None
            self._slot_mapping_cpu = None
            self._slices_per_page = None

        # Double buffering: store pending async device transfer
        self._pending_transfer: tuple | None = None
        self._pending_transfer_metadata: dict | None = None

        # Last-prep timing breakdown (seconds) and last CPU logits indices.
        self.last_prep_stats: dict[str, float] = {}
        self.last_logits_indices_cpu: np.ndarray | None = None

        # Cache device-side zero buffers for optional VLM inputs. This lets us keep
        # the input PyTree stable (non-None fields) without paying host→device cost
        # on steps where those buffers are effectively unused (e.g., all-false masks).
        self._zero_dev_cache: dict[tuple[str, tuple[int, ...], str], jax.Array] = {}
        self._default_handoff_zeros: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
        # Content-keyed device copies of small host-payload slots. In steady
        # decode most metadata slots (sampling params, misc counters, slot
        # indices) are byte-identical step over step; reusing the previous
        # device array skips their per-step device_put dispatch. Metadata is
        # never donated by the compiled step (only kv_pages is), so cached
        # arrays stay valid across calls.
        self._payload_put_cache: dict[int, tuple[bytes, tuple[int, ...], str, jax.Array]] = {}

        # surgecore's step-input builder fills the staging buffers above in place, with the GIL released.
        staging = self._sync_staging_buffers()
        self._builder = _host_payload_builder(staging, **self._host_payload_builder_config())
        self._payload_layout = self._payload_layout_of(staging)

    @property
    def host_payloads_replicated(self) -> bool:
        """Return this preparer's owning runner's host-replication guarantee."""
        return self._host_payloads_replicated

    @host_payloads_replicated.setter
    def host_payloads_replicated(self, enabled: bool) -> None:
        """Update the policy, including already-created grouped/async preparers.

        Engine coordination may be initialized after preparation has warmed up.
        Assigning the engine-owned policy must also update retained children;
        copying it only in child constructors leaves their broadcasts enabled.
        Call between steps, on the same scheduler thread as preparation.
        """
        self._host_payloads_replicated = bool(enabled)
        for _, child in getattr(self, "_cache_group_preparers", {}).values():
            child.host_payloads_replicated = enabled
        async_preparer = getattr(self, "_async_group_preparer", None)
        if async_preparer is not None:
            async_preparer.host_payloads_replicated = enabled

    def invalidate_page_table_cache(self) -> None:
        """Drop cached device page-table state on this preparer and any retained children."""
        self._cached_pages_tables_dev = None
        self._cached_page_table_version = None
        self._cached_rows_to_copy = None
        for _, child in getattr(self, "_cache_group_preparers", {}).values():
            child.invalidate_page_table_cache()
        async_preparer = getattr(self, "_async_group_preparer", None)
        if async_preparer is not None:
            async_preparer.invalidate_page_table_cache()

    def clear_device_caches(self) -> None:
        """Drop all cached device arrays and pending transfers on this preparer and any retained children."""
        self._cached_pages_tables_dev = None
        self._cached_page_table_version = None
        self._cached_rows_to_copy = None
        zero_cache = getattr(self, "_zero_dev_cache", None)
        if zero_cache is not None:
            zero_cache.clear()
        self._default_handoff_zeros = None
        payload_cache = getattr(self, "_payload_put_cache", None)
        if payload_cache is not None:
            payload_cache.clear()
        self._pending_transfer = None
        self._pending_transfer_metadata = None
        self._last_fast_slab_meta = None
        self._last_fast_slab_leaves = None
        self._empty_sharding_devices_cache = None
        self._empty_sharding_list = None
        aval_cache = getattr(self, "_fast_put_aval_cache", None)
        if aval_cache is not None:
            aval_cache.clear()
        if hasattr(self, "_pending_group_result"):
            self._pending_group_result = None
        for _, child in getattr(self, "_cache_group_preparers", {}).values():
            if hasattr(child, "clear_device_caches"):
                child.clear_device_caches()
            else:
                child.invalidate_page_table_cache()
        async_preparer = getattr(self, "_async_group_preparer", None)
        if async_preparer is not None:
            if hasattr(async_preparer, "clear_device_caches"):
                async_preparer.clear_device_caches()
            else:
                async_preparer.invalidate_page_table_cache()

    def _broadcast_host_payload(self, host_payload: tuple) -> tuple:
        """Broadcast only non-device entries of ``host_payload`` from process 0.

        Already-device leaves (such as ``_cached_pages_tables_dev``) were already
        synchronized across processes when cached; passing them to
        ``broadcast_one_to_all`` forces an unnecessary D2H + collective + H2D
        round-trip every step.
        """
        from jax.experimental import multihost_utils

        host_indices = [idx for idx, value in enumerate(host_payload) if not isinstance(value, jax.Array)]
        if not host_indices:
            return host_payload
        if len(host_indices) == len(host_payload):
            return multihost_utils.broadcast_one_to_all(host_payload)
        broadcast_values = multihost_utils.broadcast_one_to_all(tuple(host_payload[idx] for idx in host_indices))
        merged = list(host_payload)
        for idx, value in zip(host_indices, broadcast_values, strict=True):
            merged[idx] = value
        return tuple(merged)

    def _put_extra_host_payload(self, payload: tp.Any) -> tp.Any:
        """Broadcast (when needed on replicated drivers) and place optional host payload via ``put_host_payload``."""
        replicated = getattr(self, "host_payloads_replicated", None)
        if host_payload_broadcast_needed(replicated):
            from jax.experimental import multihost_utils

            payload = multihost_utils.broadcast_one_to_all(payload)
            replicated = True
        return put_host_payload(payload, self._empty_sharding, host_payloads_replicated=replicated)

    def _get_zero_dev(self, *, namespace: str, shape: tuple[int, ...], dtype: np.dtype) -> jax.Array:
        """Get or create a cached zero-filled device array.

        Retrieves a cached device array of zeros with the specified shape and
        dtype. If no cached array exists, creates one and caches it for reuse.
        This avoids repeated device_put calls for zero arrays.

        Args:
            namespace: Identifier for the array purpose (e.g., "prefill_embeds").
            shape: Shape of the zero array.
            dtype: NumPy dtype of the array.

        Returns:
            Device-resident JAX array of zeros with the specified shape/dtype.
        """
        key = (str(namespace), tuple(int(x) for x in shape), str(np.dtype(dtype)))
        cached = self._zero_dev_cache.get(key)
        if cached is None:
            cached = put_host_payload(
                np.zeros(shape, dtype=dtype),
                self._empty_sharding,
                host_payloads_replicated=getattr(self, "host_payloads_replicated", None),
            )
            self._zero_dev_cache[key] = cached
        return cached

    def _get_default_handoff_zeros(self) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return cached zero device arrays for default (inactive) token handoff fields."""
        cached = getattr(self, "_default_handoff_zeros", None)
        if cached is None:
            cached = (
                self._get_zero_dev(
                    namespace="input_token_handoff_positions",
                    shape=(self.max_num_reqs,),
                    dtype=np.int32,
                ),
                self._get_zero_dev(
                    namespace="input_token_handoff_ids",
                    shape=(self.max_num_reqs,),
                    dtype=np.int32,
                ),
                self._get_zero_dev(
                    namespace="input_token_handoff_count",
                    shape=(),
                    dtype=np.int32,
                ),
                self._get_zero_dev(
                    namespace="input_token_handoff_offset",
                    shape=(),
                    dtype=np.int32,
                ),
            )
            self._default_handoff_zeros = cached
        return cached

    def _device_put_host_payload(
        self,
        host_payload: tuple,
        *,
        page_table_index: int = _PAYLOAD_PAGE_TABLE_INDEX,
        input_sharding_indices: tuple[int, ...] = (0, 1),
        already_broadcast: bool = False,
    ) -> tuple:
        """Transfer only host leaves to device, preserving already-device leaves.

        Iterates over the input tuple and partitions entries into existing
        ``jax.Array`` leaves (preserved as-is) and host-side values (collected
        into a single ``jax.device_put`` call). This avoids redundant transfers
        for cached device buffers like the page-table cache.

        Args:
            host_payload: Tuple of mixed host arrays and device arrays.
            page_table_index: Payload index holding ``pages_tables`` (excluded
                from content-hash caching because it uses explicit version
                invalidation upstream).
            input_sharding_indices: Payload indices that receive
                ``self._input_sharding`` when SPMD DP is active.

        Returns:
            Tuple of the same length where each element is device-resident.
        """
        outputs: list[object | None] = [None] * len(host_payload)
        put_indices: list[int] = []
        put_values: list[object] = []
        put_shardings: list[jax.sharding.Sharding] = []
        pending_cache_keys: dict[int, tuple[bytes, tuple[int, ...], str]] = {}
        use_spmd_dp = self._uses_spmd_dp()
        for idx, value in enumerate(host_payload):
            if isinstance(value, jax.Array):
                outputs[idx] = value
                continue
            arr = np.asarray(value)
            cache_entry = None
            if idx != page_table_index and arr.nbytes <= _PAYLOAD_PUT_CACHE_LIMIT_BYTES:
                shape = arr.shape
                dtype = arr.dtype.name
                key = arr.tobytes()
                cached = self._payload_put_cache.get(idx)
                if cached is not None and cached[0] == key and cached[1] == shape and cached[2] == dtype:
                    outputs[idx] = cached[3]
                    continue
                cache_entry = (key, shape, dtype)
                pending_cache_keys[idx] = cache_entry
            put_indices.append(idx)
            # Snapshot reused host scratch arrays before async device_put so an
            # overlapped next step cannot mutate backing memory while PJRT/CPU
            # transfer or execution still reads it.
            put_values.append(arr.copy() if isinstance(value, np.ndarray) else value)
            put_shardings.append(
                self._input_sharding if use_spmd_dp and idx in input_sharding_indices else self._empty_sharding
            )

        if put_values:
            put_replicated = True if already_broadcast else getattr(self, "host_payloads_replicated", None)
            all_empty_sharding = not use_spmd_dp or all(s is self._empty_sharding for s in put_shardings)
            if len(put_values) == 1:
                put_results = (
                    put_host_payload(
                        put_values[0],
                        put_shardings[0],
                        host_payloads_replicated=put_replicated,
                    ),
                )
            else:
                put_results = put_host_payload(
                    tuple(put_values),
                    self._empty_sharding if all_empty_sharding else tuple(put_shardings),
                    host_payloads_replicated=put_replicated,
                )
            for idx, value in zip(put_indices, put_results, strict=True):
                outputs[idx] = value
                cache_entry = pending_cache_keys.get(idx)
                if cache_entry is not None:
                    self._payload_put_cache[idx] = (*cache_entry, value)

        return tuple(outputs)

    def _get_step_slab_layout(self, num_tokens_static: int) -> StepI32SlabLayout:
        """Return the cached 16-byte-aligned :class:`StepI32SlabLayout` for ``num_tokens_static``."""
        use_dp = self._uses_spmd_dp()
        key = 0 if use_dp else int(num_tokens_static)
        cached = self._step_slab_layouts.get(key)
        if cached is not None:
            return cached
        dp_query_rows = int(self._dp_query_start_loc_cpu.shape[1])
        dp_rows_per_rank = int(self._dp_context_lens_cpu.shape[1])
        group_caps = tuple(min(int(cfg.get_max_num_seqs()), self.max_num_reqs) for cfg in self.cache_group_configs)
        layout = StepI32SlabLayout.build(
            num_tokens=key,
            max_num_reqs=self.max_num_reqs,
            includes_tokens=not use_dp,
            dp_size=self._data_parallel_size,
            dp_query_rows=dp_query_rows,
            dp_rows_per_rank=dp_rows_per_rank,
            has_recurrent_slots=self._plain_recurrent_slots,
            enable_spec_recurrent_commit=self._enable_spec_recurrent_commit,
            group_caps=group_caps,
        )
        self._step_slab_layouts[key] = layout
        return layout

    def _get_v2_slab_tail_layout(self, layout: StepI32SlabLayout) -> _V2SlabTailLayout | None:
        """Return the cached v2 tail layout for ``layout`` when ``_pack_v2_step_i32`` is active."""
        if not getattr(self, "_pack_v2_step_i32", False):
            return None
        cache = getattr(self, "_v2_slab_tail_layouts", None)
        if cache is None:
            cache = {}
            self._v2_slab_tail_layouts = cache
        cached = cache.get(layout)
        if cached is None:
            cached = compute_v2_slab_tail_layout(
                layout,
                metadata=self.metadata,
                cache_group_configs=self.cache_group_configs,
                max_num_tokens=self.max_num_tokens,
                max_num_reqs=self.max_num_reqs,
            )
            cache[layout] = cached
        return cached

    def _put_single_i32_slab(self, slab_np: np.ndarray, *, put_replicated: bool | None) -> jax.Array:
        """Transfer one contiguous 1D int32 slab to device, bypassing Python ``device_put`` overhead on 1-host runs."""
        if (
            _jax_core is not None
            and put_host_payload is _DEFAULT_PUT_HOST_PAYLOAD
            and jax.device_put is _DEFAULT_JAX_DEVICE_PUT
            and type(slab_np) is np.ndarray
            and slab_np.dtype == np.int32
            and slab_np.flags.c_contiguous
            and jax.process_count() == 1
            and _jax_core.trace_state_clean()
        ):
            sharding = self._empty_sharding
            if (
                isinstance(sharding, (NamedSharding, SingleDeviceSharding))
                and getattr(sharding, "is_fully_replicated", False)
                and getattr(sharding, "is_fully_addressable", False)
            ):
                if _FAST_SHARD_ARGS is not None and _jax_config is not None and _jax_config.use_cpp_shard_args.value:
                    try:
                        sharding_list = getattr(self, "_empty_sharding_list", None)
                        if sharding_list is None or sharding_list[0] is not sharding:
                            sharding_list = [sharding]
                            self._empty_sharding_list = sharding_list
                        return _FAST_SHARD_ARGS(sharding_list, _FAST_NONE_1, _FAST_REUSE_1, [slab_np])[0]
                    except Exception:
                        pass
                elif _FAST_BATCHED_DEVICE_PUT is not None and _ShapedArray is not None:
                    try:
                        dev_cache = getattr(self, "_empty_sharding_devices_cache", None)
                        if dev_cache is None or dev_cache[0] is not sharding:
                            devices = list(sharding._addressable_device_assignment)
                            dev_cache = (sharding, devices, len(devices))
                            self._empty_sharding_devices_cache = dev_cache
                        _, devices, n_dev = dev_cache
                        aval_cache = getattr(self, "_fast_put_aval_cache", None)
                        if aval_cache is None:
                            aval_cache = {}
                            self._fast_put_aval_cache = aval_cache
                        aval_key = (slab_np.shape, slab_np.dtype)
                        aval = aval_cache.get(aval_key)
                        if aval is None:
                            aval = _ShapedArray(slab_np.shape, slab_np.dtype)
                            if len(aval_cache) >= 256:
                                aval_cache.clear()
                            aval_cache[aval_key] = aval
                        return _FAST_BATCHED_DEVICE_PUT(aval, sharding, [slab_np] * n_dev, devices, True)
                    except Exception:
                        pass
        return put_host_payload(
            slab_np,
            self._empty_sharding,
            host_payloads_replicated=put_replicated,
        )

    def _put_replicated_np_items(
        self,
        items: list[np.ndarray],
        *,
        put_replicated: bool | None,
    ) -> tuple[jax.Array, ...]:
        """Transfer 1..N contiguous replicated NumPy arrays to ``self._empty_sharding`` via the C++ fastpath."""
        if (
            _jax_core is not None
            and put_host_payload is _DEFAULT_PUT_HOST_PAYLOAD
            and jax.device_put is _DEFAULT_JAX_DEVICE_PUT
            and jax.process_count() == 1
            and _jax_core.trace_state_clean()
            and all(
                type(arr) is np.ndarray and arr.dtype in _FAST_CANONICAL_DTYPES and arr.flags.c_contiguous
                for arr in items
            )
        ):
            sharding = self._empty_sharding
            if (
                isinstance(sharding, (NamedSharding, SingleDeviceSharding))
                and getattr(sharding, "is_fully_replicated", False)
                and getattr(sharding, "is_fully_addressable", False)
            ):
                n = len(items)
                if (
                    _FAST_SHARD_ARGS is not None
                    and _FAST_REUSE_SEMANTICS is not None
                    and _jax_config is not None
                    and _jax_config.use_cpp_shard_args.value
                ):
                    try:
                        return tuple(
                            _FAST_SHARD_ARGS(
                                [sharding] * n,
                                [None] * n,
                                [_FAST_REUSE_SEMANTICS] * n,
                                items,
                            )
                        )
                    except Exception:
                        pass
                elif _FAST_BATCHED_DEVICE_PUT is not None and _ShapedArray is not None:
                    try:
                        dev_cache = getattr(self, "_empty_sharding_devices_cache", None)
                        if dev_cache is None or dev_cache[0] is not sharding:
                            devices = list(sharding._addressable_device_assignment)
                            dev_cache = (sharding, devices, len(devices))
                            self._empty_sharding_devices_cache = dev_cache
                        _, devices, n_dev = dev_cache
                        aval_cache = getattr(self, "_fast_put_aval_cache", None)
                        if aval_cache is None:
                            aval_cache = {}
                            self._fast_put_aval_cache = aval_cache
                        out: list[jax.Array] = []
                        for arr in items:
                            aval_key = (arr.shape, arr.dtype)
                            aval = aval_cache.get(aval_key)
                            if aval is None:
                                aval = _ShapedArray(arr.shape, arr.dtype)
                                if len(aval_cache) >= 256:
                                    aval_cache.clear()
                                aval_cache[aval_key] = aval
                            out.append(_FAST_BATCHED_DEVICE_PUT(aval, sharding, [arr] * n_dev, devices, True))
                        return tuple(out)
                    except Exception:
                        pass
        return put_host_payload(
            tuple(items),
            self._empty_sharding,
            host_payloads_replicated=put_replicated,
        )

    def _pack_step_slab_np(
        self,
        layout: StepI32SlabLayout,
        buffers: dict[str, np.ndarray],
        group_entries: list[tuple[dict[str, np.ndarray], bool]],
    ) -> np.ndarray:
        """Pack all per-step ``int32`` staging arrays into one fresh 16-byte-aligned 1D buffer."""
        v2_tail = self._get_v2_slab_tail_layout(layout)
        total_len = v2_tail.total_len if v2_tail is not None else layout.total_len
        slab = np.zeros((total_len,), dtype=np.int32)
        t = layout.num_tokens
        r = layout.max_num_reqs
        if layout.includes_tokens:
            slab[layout.ids_off : layout.ids_off + t] = buffers["input_ids"][:t]
            slab[layout.pos_off : layout.pos_off + t] = buffers["positions"][:t]
        packed_qsl = buffers["packed_qsl_seqlens"]
        slab[layout.qsl_off : layout.qsl_off + r + 1] = packed_qsl[0]
        slab[layout.seq_off : layout.seq_off + r] = packed_qsl[1, :r]
        packed_i32 = buffers["packed_i32_padded"]
        slab[layout.sched_off : layout.sched_off + r] = packed_i32[0]
        slab[layout.logits_off : layout.logits_off + r] = packed_i32[1]
        slab[layout.topk_off : layout.topk_off + r] = packed_i32[2]
        packed_misc = buffers["packed_misc_i32"]
        slab[layout.misc_off : layout.misc_off + 2] = packed_misc[:2]
        slab[layout.rdist_off : layout.rdist_off + 3] = packed_misc[2:5]
        if layout.dp_qsl_off >= 0:
            dp_qsl = buffers["dp_query_start_loc"].reshape(-1)
            slab[layout.dp_qsl_off : layout.dp_qsl_off + dp_qsl.size] = dp_qsl
            dp_rdist = buffers["dp_request_distribution"].reshape(-1)
            slab[layout.dp_rdist_off : layout.dp_rdist_off + dp_rdist.size] = dp_rdist
            dp_ctx = buffers["dp_context_lens"].reshape(-1)
            slab[layout.dp_ctx_off : layout.dp_ctx_off + dp_ctx.size] = dp_ctx
        if layout.rslot_off >= 0:
            rslot = buffers["dp_recurrent_state_indices"].reshape(-1)
            slab[layout.rslot_off : layout.rslot_off + rslot.size] = rslot
        if layout.scom0_off >= 0:
            scom = buffers["spec_recurrent_commit"]
            slab[layout.scom0_off : layout.scom0_off + r] = scom[0, :r]
            slab[layout.scom1_off : layout.scom1_off + r] = scom[1, :r]
        if layout.groups:
            use_dp = self._uses_spmd_dp()
            parent_pos = buffers["positions"][:t] if layout.includes_tokens else None
            for g_slice, (g_bufs, reuse_parent_pos) in zip(layout.groups, group_entries, strict=True):
                cap = g_slice.ctx_len
                g_qsl_seqlens = g_bufs["packed_qsl_seqlens"]
                g_ctx = g_bufs["dp_context_lens"].reshape(-1)[:cap] if use_dp else g_qsl_seqlens[1, :cap]
                slab[g_slice.ctx_off : g_slice.ctx_off + cap] = g_ctx
                g_qsl = g_bufs["dp_query_start_loc"].reshape(-1) if use_dp else g_qsl_seqlens[0, : cap + 1]
                slab[g_slice.qsl_off : g_slice.qsl_off + g_qsl.size] = g_qsl
                slab[g_slice.nseq_off] = g_bufs["packed_misc_i32"][0]
                g_rdist = g_bufs["dp_request_distribution"].reshape(-1) if use_dp else g_bufs["packed_misc_i32"][2:5]
                slab[g_slice.rdist_off : g_slice.rdist_off + g_rdist.size] = g_rdist
                if g_slice.pos_off >= 0:
                    slab[g_slice.pos_off : g_slice.pos_off + t] = (
                        parent_pos if reuse_parent_pos else g_bufs["positions"][:t]
                    )
        if v2_tail is not None:
            if v2_tail.slot_off >= 0:
                slot_flat = buffers["slot_mapping"].reshape(-1)
                slab[v2_tail.slot_off : v2_tail.slot_off + slot_flat.size] = slot_flat
                slab[v2_tail.nkv_off] = buffers["num_kv_update"][0]
            if v2_tail.group_tails and group_entries:
                for (g_slot_off, _g_slices, g_nkv_off), (g_bufs, _reuse) in zip(
                    v2_tail.group_tails, group_entries, strict=True
                ):
                    if g_slot_off >= 0:
                        g_slot_flat = g_bufs["slot_mapping"].reshape(-1)
                        slab[g_slot_off : g_slot_off + g_slot_flat.size] = g_slot_flat
                        slab[g_nkv_off] = g_bufs["num_kv_update"][0]
        return slab

    def _prepare_step_i32_slab_batch(
        self,
        *,
        num_tokens_static: int,
        scheduled_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_cpu: np.ndarray,
        top_p_cpu: np.ndarray,
        top_k_cpu: np.ndarray,
        min_p_cpu: np.ndarray,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
        padded_num_reqs_in: int,
        window_row_indices_cpu: np.ndarray | None,
        recurrent_slot_indices_cpu: np.ndarray | None,
        spec_recurrent_commit_cpu: np.ndarray | None,
        page_table_version: int | None,
        mrope_position_ids_cpu: np.ndarray | None,
        prefill_embeds_cpu: np.ndarray | None,
        prefill_embeds_mask_cpu: np.ndarray | None,
        visual_pos_masks_cpu: np.ndarray | None,
        deepstack_visual_embeds_cpu: list[np.ndarray] | None,
        pixel_values: np.ndarray | None,
        image_grid_thw: np.ndarray | None,
        pixel_values_videos: np.ndarray | None,
        video_grid_thw: np.ndarray | None,
        model_side_inputs_cpu: dict[str, np.ndarray] | None,
        cache_group_inputs: tuple[CacheGroupInputs, ...],
    ) -> tuple[BatchMetadata, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Consolidated single-slab path for :meth:`prepare_batch_metadata`.

        Packs all per-step ``int32`` metadata (and on non-DP, ``input_ids``,
        ``positions``, and all cache-group ``int32`` arrays) into ONE contiguous
        16-byte-aligned ``np.int32`` buffer so steady-state decode issues a
        single ``device_put`` per step.
        """
        host_build_start = time.time()
        t = int(num_tokens_static)
        host_payload, _padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._builder,
            self._payload_layout,
            num_tokens_static=t,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            temperature_cpu=temperature_cpu,
            top_p_cpu=top_p_cpu,
            top_k_cpu=top_k_cpu,
            min_p_cpu=min_p_cpu,
            frequency_penalties_cpu=frequency_penalties_cpu,
            presence_penalties_cpu=presence_penalties_cpu,
            repetition_penalties_cpu=repetition_penalties_cpu,
            page_table_cpu=page_table_cpu,
            page_table_version=page_table_version,
            padded_num_reqs_in=padded_num_reqs_in,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
        )
        parent_buffers = self._payload_layout[5]
        parent_pages_entry = host_payload[_PAYLOAD_PAGE_TABLE_INDEX]

        group_entries: list[tuple[dict[str, np.ndarray], bool]] = []
        group_state: list[tuple[BatchMetadataPreparer, tp.Any, tp.Any, int, int | None, bool, np.ndarray | None]] = []
        if cache_group_inputs:
            row_count = int(token_ids_cpu.shape[0])
            for index, (config, group) in enumerate(zip(self.cache_group_configs, cache_group_inputs, strict=True)):
                if group.page_table_cpu.ndim != 2 or group.page_table_cpu.shape[0] != row_count:
                    raise ValueError("Every group page table must align with the compact token window rows")
                identity = group.window_identity
                if identity is None:
                    identity = (
                        tuple(range(row_count))
                        if window_row_indices_cpu is None
                        else tuple(int(row) for row in window_row_indices_cpu[:row_count])
                    )
                if len(identity) != row_count:
                    raise ValueError("Cache group window identity must identify every compact token window row")
                if group.num_computed_tokens_cpu is not None and group.num_computed_tokens_cpu.shape != (row_count,):
                    raise ValueError("Cache group computed progress must align with the compact token window rows")
                cached = self._cache_group_preparers.get(index)
                if cached is None:
                    child = BatchMetadataPreparer(
                        metadata=config,
                        empty_sharding=self._empty_sharding,
                        max_num_tokens=self.max_num_tokens,
                        max_num_reqs=self.max_num_reqs,
                        max_model_len=self.max_model_len,
                        min_input_pad=self.min_input_pad,
                        enable_spec_recurrent_commit=self._enable_spec_recurrent_commit,
                        input_sharding=self._input_sharding,
                        slot_indexed_state=self._slot_indexed_state,
                        recurrent_slot_group_size=self._recurrent_slot_group_size,
                        host_payloads_replicated=self.host_payloads_replicated,
                        pack_step_i32=False,
                    )
                    self._cache_group_preparers[index] = (identity, child)
                else:
                    prev_identity, child = cached
                    if prev_identity != identity:
                        child.invalidate_page_table_cache()
                        self._cache_group_preparers[index] = (identity, child)
                reuse_parent_pos = group.num_computed_tokens_cpu is None
                g_payload, _, _, g_rows_to_copy = child._fill_step_inputs(
                    child._builder,
                    child._payload_layout,
                    num_tokens_static=t,
                    scheduled_full_cpu=scheduled_full_cpu,
                    active_mask_full_cpu=active_mask_full_cpu,
                    token_ids_cpu=token_ids_cpu,
                    num_computed_tokens_cpu=(
                        num_computed_tokens_cpu if reuse_parent_pos else group.num_computed_tokens_cpu
                    ),
                    temperature_cpu=temperature_cpu,
                    top_p_cpu=top_p_cpu,
                    top_k_cpu=top_k_cpu,
                    min_p_cpu=min_p_cpu,
                    frequency_penalties_cpu=frequency_penalties_cpu,
                    presence_penalties_cpu=presence_penalties_cpu,
                    repetition_penalties_cpu=repetition_penalties_cpu,
                    page_table_cpu=group.page_table_cpu,
                    page_table_version=group.page_table_version,
                    padded_num_reqs_in=padded_num_reqs_in,
                    window_row_indices_cpu=window_row_indices_cpu,
                    recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                    spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
                )
                g_bufs = child._payload_layout[5]
                g_pages_entry = g_payload[_PAYLOAD_PAGE_TABLE_INDEX]
                group_entries.append((g_bufs, reuse_parent_pos))
                group_state.append(
                    (
                        child,
                        config,
                        g_pages_entry,
                        g_rows_to_copy,
                        group.page_table_version,
                        reuse_parent_pos,
                        None if reuse_parent_pos else g_bufs["positions"][:t],
                    )
                )

        layout = self._get_step_slab_layout(t)
        slab_np = self._pack_step_slab_np(layout, parent_buffers, group_entries)
        host_build_took = time.time() - host_build_start

        device_put_start = time.time()
        use_dp = self._uses_spmd_dp()
        put_items: list[np.ndarray] = [slab_np]
        put_shardings: list[jax.sharding.Sharding] = [self._empty_sharding]
        dp_ids_put_idx = -1
        dp_pos_put_idx = -1
        if use_dp:
            dp_ids_put_idx = len(put_items)
            put_items.append(parent_buffers["input_ids"][:t].copy())
            put_shardings.append(self._input_sharding)
            dp_pos_put_idx = len(put_items)
            put_items.append(parent_buffers["positions"][:t].copy())
            put_shardings.append(self._input_sharding)

        pages_put_idx = -1
        if not isinstance(parent_pages_entry, jax.Array):
            pages_put_idx = len(put_items)
            put_items.append(np.asarray(parent_pages_entry).copy())
            put_shardings.append(self._empty_sharding)

        group_pages_put_idxs: list[int] = []
        group_dp_pos_put_idxs: list[int] = []
        for _child, _cfg, g_pages_entry, _g_rows, _g_ver, reuse_parent_pos, g_pos_cpu in group_state:
            if not isinstance(g_pages_entry, jax.Array):
                group_pages_put_idxs.append(len(put_items))
                put_items.append(np.asarray(g_pages_entry).copy())
                put_shardings.append(self._empty_sharding)
            else:
                group_pages_put_idxs.append(-1)
            if use_dp and not reuse_parent_pos and g_pos_cpu is not None:
                group_dp_pos_put_idxs.append(len(put_items))
                put_items.append(g_pos_cpu.copy())
                put_shardings.append(self._input_sharding)
            else:
                group_dp_pos_put_idxs.append(-1)

        side_input_names: tuple[str, ...] = ()
        side_input_put_idxs: list[int] = []
        if model_side_inputs_cpu:
            side_input_names = tuple(sorted(model_side_inputs_cpu.keys()))
            for side_name in side_input_names:
                side_input_put_idxs.append(len(put_items))
                put_items.append(np.ascontiguousarray(model_side_inputs_cpu[side_name]).copy())
                put_shardings.append(self._empty_sharding)

        broadcasted = False
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            from jax.experimental import multihost_utils

            if len(put_items) == 1:
                put_items = [multihost_utils.broadcast_one_to_all(put_items[0])]
            else:
                put_items = list(multihost_utils.broadcast_one_to_all(tuple(put_items)))
            broadcasted = True

        put_replicated = True if broadcasted else getattr(self, "host_payloads_replicated", None)
        if len(put_items) == 1:
            placed_items = (self._put_single_i32_slab(put_items[0], put_replicated=put_replicated),)
        else:
            all_empty = not use_dp or all(s is self._empty_sharding for s in put_shardings)
            if all_empty:
                placed_items = self._put_replicated_np_items(put_items, put_replicated=put_replicated)
            else:
                placed_items = put_host_payload(
                    tuple(put_items),
                    tuple(put_shardings),
                    host_payloads_replicated=put_replicated,
                )

        slab_dev = placed_items[0]
        dp_input_ids_dev = placed_items[dp_ids_put_idx] if dp_ids_put_idx >= 0 else None
        dp_position_ids_dev = placed_items[dp_pos_put_idx] if dp_pos_put_idx >= 0 else None
        pages_tables_dev = placed_items[pages_put_idx] if pages_put_idx >= 0 else parent_pages_entry
        model_side_inputs_dev = (
            {
                side_name: placed_items[p_idx]
                for side_name, p_idx in zip(side_input_names, side_input_put_idxs, strict=True)
            }
            if side_input_names
            else None
        )

        group_metas: list[RaggedPagesMetadata] = []
        for idx, (child, cfg, g_pages_entry, g_rows_to_copy, g_ver, reuse_parent_pos, _g_pos_cpu) in enumerate(
            group_state
        ):
            g_pages_put_idx = group_pages_put_idxs[idx]
            g_pages_dev = placed_items[g_pages_put_idx] if g_pages_put_idx >= 0 else g_pages_entry
            if g_ver is not None:
                child._cached_pages_tables_dev = g_pages_dev
                child._cached_page_table_version = int(g_ver)
                child._cached_rows_to_copy = int(g_rows_to_copy)
            g_pos_dev = None
            if use_dp:
                g_dp_pos_idx = group_dp_pos_put_idxs[idx]
                g_pos_dev = dp_position_ids_dev if reuse_parent_pos else placed_items[g_dp_pos_idx]
            group_metas.append(
                RaggedPagesMetadata(
                    pages_tables=g_pages_dev,
                    context_lens=None,
                    query_start_loc=None,
                    num_seqs=None,
                    position_ids=g_pos_dev,
                    request_distribution=None,
                    slot_mapping=None,
                    num_kv_update_slices=None,
                    spec_recurrent_commit=None,
                    recurrent_state_indices=None,
                    version=cfg.version,
                    page_size=cfg.page_size,
                    num_slices_per_kv_cache_update_page=cfg.num_slices_per_kv_cache_update_page,
                )
            )

        device_put_took = time.time() - device_put_start

        if page_table_version is not None:
            self._cached_pages_tables_dev = pages_tables_dev
            self._cached_page_table_version = int(page_table_version)
            self._cached_rows_to_copy = int(rows_to_copy)

        mrope_position_ids_dev = None
        prefill_embeds_dev = None
        prefill_embeds_mask_dev = None
        visual_pos_masks_dev = None
        deepstack_visual_embeds_dev = None
        pixel_values_dev = None
        image_grid_thw_dev = None
        pixel_values_videos_dev = None
        video_grid_thw_dev = None
        extra_put_took = 0.0
        has_vlm_inputs = bool(
            mrope_position_ids_cpu is not None
            or prefill_embeds_cpu is not None
            or visual_pos_masks_cpu is not None
            or deepstack_visual_embeds_cpu is not None
            or pixel_values is not None
            or image_grid_thw is not None
            or pixel_values_videos is not None
            or video_grid_thw is not None
        )
        if has_vlm_inputs:
            extra_put_start = time.time()
            if mrope_position_ids_cpu is not None:
                mrope_position_ids_dev = self._put_extra_host_payload(mrope_position_ids_cpu)
            if prefill_embeds_cpu is not None:
                prefill_embeds_dev = self._get_zero_dev_like(namespace="prefill_embeds", arr=prefill_embeds_cpu)
                if prefill_embeds_mask_cpu is not None:
                    prefill_embeds_mask_dev = self._get_zero_dev_like(
                        namespace="prefill_embeds_mask", arr=prefill_embeds_mask_cpu
                    )
                    if bool(prefill_embeds_mask_cpu.any()):
                        prefill_embeds_dev, prefill_embeds_mask_dev = self._put_extra_host_payload(
                            (prefill_embeds_cpu, prefill_embeds_mask_cpu)
                        )
                else:
                    prefill_embeds_mask_dev = self._get_zero_dev(
                        namespace="prefill_embeds_mask",
                        shape=(prefill_embeds_cpu.shape[0],),
                        dtype=np.bool_,
                    )
            if visual_pos_masks_cpu is not None:
                visual_pos_masks_dev = self._get_zero_dev_like(namespace="visual_pos_masks", arr=visual_pos_masks_cpu)
                if bool(visual_pos_masks_cpu.any()):
                    visual_pos_masks_dev = self._put_extra_host_payload(visual_pos_masks_cpu)
            if deepstack_visual_embeds_cpu is not None:
                deepstack_visual_embeds_dev = tuple(
                    self._get_zero_dev_like(namespace=f"deepstack_visual_embeds:{idx}", arr=arr)
                    for idx, arr in enumerate(deepstack_visual_embeds_cpu)
                )
                if visual_pos_masks_cpu is not None and bool(visual_pos_masks_cpu.any()):
                    deepstack_visual_embeds_dev = self._put_extra_host_payload(tuple(deepstack_visual_embeds_cpu))
            if pixel_values is not None:
                pixel_values_dev = self._put_extra_host_payload(pixel_values)
            if image_grid_thw is not None:
                image_grid_thw_dev = self._put_extra_host_payload(image_grid_thw)
            if pixel_values_videos is not None:
                pixel_values_videos_dev = self._put_extra_host_payload(pixel_values_videos)
            if video_grid_thw is not None:
                video_grid_thw_dev = self._put_extra_host_payload(video_grid_thw)
            extra_put_took = time.time() - extra_put_start

        self.last_prep_stats = {
            "prep_host_time": float(host_build_took),
            "prep_put_time": float(device_put_took),
            "prep_extra_put_time": float(extra_put_took),
        }
        if broadcasted:
            broadcast_logits = np.asarray(
                put_items[0][layout.logits_off : layout.logits_off + layout.max_num_reqs],
                dtype=np.int32,
            )
            if self._logits_indices_cpu.shape == broadcast_logits.shape:
                np.copyto(self._logits_indices_cpu, broadcast_logits)
                self.last_logits_indices_cpu = self._logits_indices_cpu
            else:
                self.last_logits_indices_cpu = broadcast_logits
        else:
            self.last_logits_indices_cpu = self._logits_indices_cpu

        handoff_positions_dev, handoff_ids_dev, handoff_count_dev, handoff_offset_dev = self._get_default_handoff_zeros()
        metadata = BatchMetadata(
            pages_tables=pages_tables_dev,
            input_ids_buf=dp_input_ids_dev,
            position_ids_buf=dp_position_ids_dev,
            packed_step_i32=slab_dev,
            step_i32_layout=layout,
            input_token_handoff_positions=handoff_positions_dev,
            input_token_handoff_ids=handoff_ids_dev,
            input_token_handoff_count=handoff_count_dev,
            input_token_handoff_offset=handoff_offset_dev,
            pixel_values=pixel_values_dev,
            image_grid_thw=image_grid_thw_dev,
            pixel_values_videos=pixel_values_videos_dev,
            video_grid_thw=video_grid_thw_dev,
            mrope_position_ids=mrope_position_ids_dev,
            prefill_embeds=prefill_embeds_dev,
            prefill_embeds_mask=prefill_embeds_mask_dev,
            visual_pos_masks=visual_pos_masks_dev,
            deepstack_visual_embeds=deepstack_visual_embeds_dev,
            model_side_inputs=model_side_inputs_dev,
            cache_groups=tuple(group_metas),
            layer_to_cache_group=self.layer_to_cache_group,
        )
        if not use_dp and not has_vlm_inputs:
            self._last_fast_slab_meta = metadata
            side_leaves = (
                tuple(model_side_inputs_dev[name] for name in side_input_names)
                if model_side_inputs_dev is not None
                else ()
            )
            if side_leaves or group_metas:
                self._last_fast_slab_leaves = (
                    pages_tables_dev,
                    slab_dev,
                    handoff_positions_dev,
                    handoff_ids_dev,
                    handoff_count_dev,
                    handoff_offset_dev,
                    *side_leaves,
                    *(g.pages_tables for g in group_metas),
                )
            else:
                self._last_fast_slab_leaves = (
                    pages_tables_dev,
                    slab_dev,
                    handoff_positions_dev,
                    handoff_ids_dev,
                    handoff_count_dev,
                    handoff_offset_dev,
                )
        else:
            self._last_fast_slab_meta = None
            self._last_fast_slab_leaves = None
        out_ids = (
            dp_input_ids_dev
            if dp_input_ids_dev is not None
            else (input_ids_buf if input_ids_buf is not None else metadata.effective_input_ids)
        )
        out_pos = (
            dp_position_ids_dev
            if dp_position_ids_dev is not None
            else (position_ids_buf if position_ids_buf is not None else metadata.effective_position_ids)
        )
        return (
            metadata,
            out_ids,
            out_pos,
            self._scheduled_full_placeholder_dev,
            self._active_mask_full_placeholder_dev,
        )

    def _get_zero_dev_like(self, *, namespace: str, arr: np.ndarray) -> jax.Array:
        """Get a cached zero device array with shape/dtype matching an array.

        Args:
            namespace: Identifier for the array purpose.
            arr: NumPy array whose shape/dtype should be matched.

        Returns:
            Device-resident JAX array of zeros matching arr's shape/dtype.
        """
        return self._get_zero_dev(namespace=namespace, shape=tuple(arr.shape), dtype=arr.dtype)

    @property
    def uses_slot_mapping(self) -> bool:
        """Check if this preparer uses v2-style slot mapping.

        Returns:
            True if using ragged page attention v2 with slot mapping.
        """
        return self._use_slot_mapping

    @property
    def uses_request_distribution(self) -> bool:
        """Check if this preparer uses v3-style request distribution.

        Returns:
            True if using ragged page attention v3 with request distribution.
        """
        return self._use_request_distribution

    def _uses_spmd_dp(self) -> bool:
        """Return whether this step should build rank-major DP model inputs."""
        return self._data_parallel_size > 1

    def _sync_staging_buffers(self) -> dict[str, np.ndarray]:
        """The synchronous buffer set's staging arrays, keyed by surgecore's builder names."""
        buffers = {
            "scheduled": self._scheduled_cpu,
            "query_start_loc": self._query_start_loc_cpu,
            "input_ids": self._input_ids_cpu,
            "positions": self._positions_cpu,
            "seq_lens": self._seq_lens_cpu,
            "logits_indices": self._logits_indices_cpu,
            "pages_tables": self._pages_tables_cpu,
            "packed_qsl_seqlens": self._packed_qsl_seqlens_cpu,
            "packed_i32_padded": self._packed_i32_padded_cpu,
            "packed_f32_padded": self._packed_f32_padded_cpu,
            "packed_misc_i32": self._packed_misc_i32_cpu,
            "spec_recurrent_commit": self._spec_recurrent_commit_cpu,
            "request_distribution": self._request_distribution_cpu,
            "dp_query_start_loc": self._dp_query_start_loc_cpu,
            "dp_request_distribution": self._dp_request_distribution_cpu,
            "dp_context_lens": self._dp_context_lens_cpu,
            "dp_recurrent_state_indices": self._dp_recurrent_state_indices_cpu,
            "dp_model_row_for_request": self._dp_model_row_for_request_cpu,
            "num_kv_update": self._num_kv_update_cpu,
        }
        if self._slot_mapping_cpu is not None:
            buffers["slot_mapping"] = self._slot_mapping_cpu
        return buffers

    def _host_payload_builder_config(self) -> dict[str, tp.Any]:
        """The static layout surgecore's builder takes (shared by the synchronous and async buffer sets)."""
        return {
            "max_num_reqs": self.max_num_reqs,
            "num_reqs_max_model_len": self._num_reqs_max_model_len,
            "data_parallel_size": self._data_parallel_size,
            "use_slot_mapping": self._use_slot_mapping,
            "use_request_distribution": self._use_request_distribution,
            "plain_recurrent_slots": self._plain_recurrent_slots,
            "recurrent_slot_group_size": self._recurrent_slot_group_size,
            "enable_spec_recurrent_commit": self._enable_spec_recurrent_commit,
            "enable_dp_local_page_path": self._enable_dp_local_page_path,
            "page_size": int(getattr(self.metadata, "page_size", 1)),
            "max_num_pages_per_req": int(getattr(self.metadata, "max_num_pages_per_req", 0)),
            "slices_per_page": int(self._slices_per_page or 1),
            "max_padded_slices": int(self._max_padded_slices or 1),
        }

    def _payload_layout_of(self, buffers: dict[str, np.ndarray]) -> tuple:
        """``(input_ids, positions, packed_qsl_seqlens, pages_tables, tail, buffers)`` of one buffer set.

        A step's host payload is ``(input_ids[:T], positions[:T], packed_qsl_seqlens, pages_tables, *tail)``. The
        tail depends only on the preparer's static layout: rank-major DP vectors (or the plain per-row state slots),
        the speculative recurrent commit, then the v2 KV slot mapping and its slice count.
        """
        tail = (buffers["packed_i32_padded"], buffers["packed_f32_padded"], buffers["packed_misc_i32"])
        if self._uses_spmd_dp():
            tail += (
                buffers["dp_query_start_loc"],
                buffers["dp_request_distribution"],
                buffers["dp_context_lens"],
                buffers["dp_recurrent_state_indices"],
            )
        elif self._plain_recurrent_slots:
            tail += (buffers["dp_recurrent_state_indices"],)
        if self._enable_spec_recurrent_commit:
            tail += (buffers["spec_recurrent_commit"],)
        if self._use_slot_mapping:
            tail += (buffers["slot_mapping"], buffers["num_kv_update"])
        return (
            buffers["input_ids"],
            buffers["positions"],
            buffers["packed_qsl_seqlens"],
            buffers["pages_tables"],
            tail,
            buffers,
        )

    def _fill_step_inputs(
        self,
        builder: tp.Any,
        layout: tuple,
        *,
        num_tokens_static: int,
        scheduled_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_cpu: np.ndarray,
        top_p_cpu: np.ndarray,
        top_k_cpu: np.ndarray,
        min_p_cpu: np.ndarray,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
        page_table_version: int | None,
        padded_num_reqs_in: int,
        window_row_indices_cpu: np.ndarray | None,
        recurrent_slot_indices_cpu: np.ndarray | None,
        spec_recurrent_commit_cpu: np.ndarray | None,
    ) -> tuple[tuple, int, int, int]:
        """Fill one buffer set's staging arrays for a forward window and return its host payload.

        surgecore's builder runs with the GIL released over the preallocated staging arrays. It packs the tokens and
        positions (in request order, or rank-major under SPMD DP), the query start locations and sequence lengths
        (zero for budget-skipped rows), the logits indices, the page-table rows, the positional request distribution
        (v3) or the KV slot mapping (v2), the per-row recurrent state slots and the padded sampling vectors, and
        checks that DP rows only use their shard's pages. It leaves the page-table rows untouched when the device copy
        cached for the same ``page_table_version`` and row count is reused.

        Args:
            builder: The buffer set's ``surgecore.HostPayloadBuilder``.
            layout: The buffer set's :meth:`_payload_layout_of`.
            num_tokens_static: Token bucket of the step.
            scheduled_full_cpu: Scheduled tokens per window row.
            active_mask_full_cpu: Live window rows.
            token_ids_cpu: Token history of the window rows.
            num_computed_tokens_cpu: Computed tokens per window row.
            temperature_cpu: Temperature per row.
            top_p_cpu: Top-p per row.
            top_k_cpu: Top-k per row.
            min_p_cpu: Min-p per row.
            frequency_penalties_cpu: Frequency penalty per row.
            presence_penalties_cpu: Presence penalty per row.
            repetition_penalties_cpu: Repetition penalty per row.
            page_table_cpu: Page table of the window rows.
            page_table_version: Version of ``page_table_cpu`` for the device page-table cache, or ``None``.
            padded_num_reqs_in: Requested request-count bucket.
            window_row_indices_cpu: Global row of each window row (rank-major DP and the DP-local page check).
            recurrent_slot_indices_cpu: Physical recurrent state slot of each window row.
            spec_recurrent_commit_cpu: Optional speculative recurrent commit metadata ``[2, rows]``.

        Returns:
            ``(host_payload, padded_num_reqs, num_requests, rows_to_copy)``. ``host_payload`` references the staging
            arrays, and the cached device page table when it is reused.

        Raises:
            ValueError: The window does not fit the token bucket, the DP layout, the token history or its pages.
        """
        num_tokens_static = int(num_tokens_static)
        page_table_cached = self._cached_pages_tables_dev is not None
        num_requests, padded_num_reqs, rows_to_copy, reuse_pages_tables, _total_pages = builder.build(
            num_tokens_static=num_tokens_static,
            scheduled_full=scheduled_full_cpu,
            active_mask_full=active_mask_full_cpu,
            token_ids=token_ids_cpu,
            num_computed_tokens=num_computed_tokens_cpu,
            temperature=temperature_cpu,
            top_p=top_p_cpu,
            top_k=top_k_cpu,
            min_p=min_p_cpu,
            frequency_penalties=frequency_penalties_cpu,
            presence_penalties=presence_penalties_cpu,
            repetition_penalties=repetition_penalties_cpu,
            page_table=page_table_cpu,
            padded_num_reqs_in=int(padded_num_reqs_in),
            window_row_indices=window_row_indices_cpu,
            recurrent_slot_indices=recurrent_slot_indices_cpu,
            spec_recurrent_commit=spec_recurrent_commit_cpu,
            page_table_version=None if page_table_version is None else int(page_table_version),
            cached_page_table_version=self._cached_page_table_version if page_table_cached else None,
            cached_rows_to_copy=self._cached_rows_to_copy,
            num_pages=int(getattr(self.metadata, "num_pages", 0) or 0),
            metadata_data_parallel_size=int(getattr(self.metadata, "data_parallel_size", 1) or 1),
        )
        input_ids, positions, packed_qsl_seqlens, pages_tables, tail, buffers = layout
        dump_dir = get_batch_metadata_dump_dir()
        if dump_dir:
            self._dump_batch_metadata(
                dump_dir,
                buffers,
                num_requests=num_requests,
                num_tokens_static=num_tokens_static,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                page_table_cpu=page_table_cpu,
            )
        host_payload = (
            input_ids[:num_tokens_static],
            positions[:num_tokens_static],
            packed_qsl_seqlens,
            self._cached_pages_tables_dev if reuse_pages_tables else pages_tables,
            *tail,
        )
        return host_payload, padded_num_reqs, num_requests, rows_to_copy

    def _dump_batch_metadata(
        self,
        dump_dir: str,
        buffers: dict[str, np.ndarray],
        *,
        num_requests: int,
        num_tokens_static: int,
        num_computed_tokens_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
    ) -> None:
        """Write one slot of the ``batchmeta_{step % 8}.npz`` ring (see :func:`set_batch_metadata_dump_dir`)."""
        os.makedirs(dump_dir, exist_ok=True)
        self._meta_dump_step = getattr(self, "_meta_dump_step", -1) + 1
        rows = max(num_requests, 1)
        np.savez(
            f"{dump_dir}/batchmeta_{self._meta_dump_step % 8}.npz",
            step=np.int64(self._meta_dump_step),
            num_requests=np.int64(num_requests),
            num_tokens_static=np.int64(num_tokens_static),
            scheduled=buffers["scheduled"][:rows].copy(),
            computed=num_computed_tokens_cpu[:rows].copy(),
            seq_lens=buffers["seq_lens"].copy(),
            qsl=buffers["query_start_loc"].copy(),
            page_table=page_table_cpu[:rows, :64].copy(),
        )

    def _prepare_cache_group_metadata(
        self,
        *,
        parent_metadata: BatchMetadata,
        reuse_parent_positions: bool,
        num_tokens_static: int,
        scheduled_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_cpu: np.ndarray,
        top_p_cpu: np.ndarray,
        top_k_cpu: np.ndarray,
        min_p_cpu: np.ndarray,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
        page_table_version: int | None,
        padded_num_reqs_in: int,
        window_row_indices_cpu: np.ndarray | None,
        recurrent_slot_indices_cpu: np.ndarray | None,
        spec_recurrent_commit_cpu: np.ndarray | None,
    ) -> RaggedPagesMetadata:
        """Prepare one cache group's :class:`RaggedPagesMetadata` with zero eager device slices.

        Slices all fixed-shape metadata views on the host before a single
        consolidated ``device_put`` and reuses already-resident parent leaves
        (``position_ids_buf`` when progress is not rebased, ``spec_recurrent_commit``,
        and ``dp_recurrent_state_indices``) instead of transferring redundant
        copies or dispatching eager per-field TPU slices.
        """
        host_build_start = time.time()
        host_payload, _padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._builder,
            self._payload_layout,
            num_tokens_static=num_tokens_static,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            temperature_cpu=temperature_cpu,
            top_p_cpu=top_p_cpu,
            top_k_cpu=top_k_cpu,
            min_p_cpu=min_p_cpu,
            frequency_penalties_cpu=frequency_penalties_cpu,
            presence_penalties_cpu=presence_penalties_cpu,
            repetition_penalties_cpu=repetition_penalties_cpu,
            page_table_cpu=page_table_cpu,
            page_table_version=page_table_version,
            padded_num_reqs_in=padded_num_reqs_in,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
        )
        _, positions_cpu, packed_qsl_seqlens_cpu, _pages_tables_cpu, _tail, buffers = self._payload_layout
        use_dp = self._uses_spmd_dp()
        cap = min(int(self.metadata.get_max_num_seqs()), self.max_num_reqs)
        pages_tables_entry = host_payload[_PAYLOAD_PAGE_TABLE_INDEX]
        context_lens_cpu = buffers["dp_context_lens"].reshape(-1)[:cap] if use_dp else packed_qsl_seqlens_cpu[1, :cap]
        query_start_loc_cpu = buffers["dp_query_start_loc"] if use_dp else packed_qsl_seqlens_cpu[0, : cap + 1]
        num_seqs_cpu = buffers["packed_misc_i32"][:1]
        request_distribution_cpu = buffers["dp_request_distribution"] if use_dp else buffers["packed_misc_i32"][2:5]

        group_payload: list[object] = [
            context_lens_cpu,
            query_start_loc_cpu,
            num_seqs_cpu,
            request_distribution_cpu,
            pages_tables_entry,
        ]
        input_sharding_indices: tuple[int, ...] = ()
        positions_idx: int | None = None
        if not reuse_parent_positions:
            positions_idx = len(group_payload)
            group_payload.append(positions_cpu[: int(num_tokens_static)])
            if use_dp:
                input_sharding_indices = (positions_idx,)
        slot_mapping_idx: int | None = None
        num_kv_update_idx: int | None = None
        if self._use_slot_mapping:
            slot_mapping_idx = len(group_payload)
            group_payload.append(buffers["slot_mapping"])
            num_kv_update_idx = len(group_payload)
            group_payload.append(buffers["num_kv_update"])
        group_host_payload = tuple(group_payload)
        host_build_took = time.time() - host_build_start

        device_put_start = time.time()
        group_broadcast = False
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            group_host_payload = self._broadcast_host_payload(group_host_payload)
            group_broadcast = True
        device_payload = self._device_put_host_payload(
            group_host_payload,
            page_table_index=4,
            input_sharding_indices=input_sharding_indices,
            already_broadcast=group_broadcast,
        )
        device_put_took = time.time() - device_put_start

        context_lens_dev = device_payload[0]
        query_start_loc_dev = device_payload[1]
        num_seqs_dev = device_payload[2]
        request_distribution_dev = device_payload[3]
        pages_tables_dev = device_payload[4]
        position_ids_dev = parent_metadata.position_ids_buf if positions_idx is None else device_payload[positions_idx]
        slot_mapping_dev = None if slot_mapping_idx is None else device_payload[slot_mapping_idx]
        num_kv_update_dev = None if num_kv_update_idx is None else device_payload[num_kv_update_idx]

        if page_table_version is not None:
            self._cached_pages_tables_dev = pages_tables_dev
            self._cached_page_table_version = int(page_table_version)
            self._cached_rows_to_copy = int(rows_to_copy)

        self.last_prep_stats = {
            "prep_host_time": float(host_build_took),
            "prep_put_time": float(device_put_took),
            "prep_extra_put_time": 0.0,
        }

        return RaggedPagesMetadata(
            pages_tables=pages_tables_dev,
            context_lens=context_lens_dev,
            query_start_loc=query_start_loc_dev,
            num_seqs=num_seqs_dev,
            position_ids=position_ids_dev,
            request_distribution=request_distribution_dev,
            slot_mapping=slot_mapping_dev,
            num_kv_update_slices=num_kv_update_dev,
            spec_recurrent_commit=parent_metadata.spec_recurrent_commit if self._enable_spec_recurrent_commit else None,
            recurrent_state_indices=(
                parent_metadata.rank_recurrent_state_indices if (use_dp or self._plain_recurrent_slots) else None
            ),
            version=self.metadata.version,
            page_size=self.metadata.page_size,
            num_slices_per_kv_cache_update_page=self.metadata.num_slices_per_kv_cache_update_page,
        )

    def _prepare_cache_groups(
        self,
        result: tuple,
        cache_group_inputs: tuple[CacheGroupInputs, ...],
        **kwargs: tp.Any,
    ) -> tuple:
        """Attach independently prepared read/write payloads in static group order.

        Each pool owns its transfer/version cache. Window identity is part of
        that cache's identity, so equal allocator versions from different row
        packings cannot alias. Child preparers perform the same inactive-row
        padding, rank-major DP packing and v2 slot construction as a single pool.
        """
        if len(cache_group_inputs) != len(self.cache_group_configs):
            raise ValueError("cache_group_inputs must contain one payload per configured cache group")
        metadata, *rest = result
        stats = dict(self.last_prep_stats)
        groups = []
        row_count = int(kwargs["token_ids_cpu"].shape[0])
        base_group_kwargs = {k: v for k, v in kwargs.items() if k not in ("input_ids_buf", "position_ids_buf")}
        for index, (config, group) in enumerate(zip(self.cache_group_configs, cache_group_inputs, strict=True)):
            if group.page_table_cpu.ndim != 2 or group.page_table_cpu.shape[0] != row_count:
                raise ValueError("Every group page table must align with the compact token window rows")
            identity = group.window_identity
            if identity is None:
                rows = kwargs.get("window_row_indices_cpu")
                identity = tuple(range(row_count)) if rows is None else tuple(int(row) for row in rows[:row_count])
            if len(identity) != row_count:
                raise ValueError("Cache group window identity must identify every compact token window row")
            if group.num_computed_tokens_cpu is not None and group.num_computed_tokens_cpu.shape != (row_count,):
                raise ValueError("Cache group computed progress must align with the compact token window rows")
            cached = self._cache_group_preparers.get(index)
            if cached is None:
                child = BatchMetadataPreparer(
                    metadata=config,
                    empty_sharding=self._empty_sharding,
                    max_num_tokens=self.max_num_tokens,
                    max_num_reqs=self.max_num_reqs,
                    max_model_len=self.max_model_len,
                    min_input_pad=self.min_input_pad,
                    enable_spec_recurrent_commit=self._enable_spec_recurrent_commit,
                    input_sharding=self._input_sharding,
                    slot_indexed_state=self._slot_indexed_state,
                    recurrent_slot_group_size=self._recurrent_slot_group_size,
                    host_payloads_replicated=self.host_payloads_replicated,
                )
                self._cache_group_preparers[index] = (identity, child)
            else:
                prev_identity, child = cached
                if prev_identity != identity:
                    child.invalidate_page_table_cache()
                    self._cache_group_preparers[index] = (identity, child)
            group_kwargs = dict(
                base_group_kwargs,
                page_table_cpu=group.page_table_cpu,
                page_table_version=group.page_table_version,
            )
            reuse_parent_positions = group.num_computed_tokens_cpu is None
            if not reuse_parent_positions:
                group_kwargs["num_computed_tokens_cpu"] = group.num_computed_tokens_cpu
            group_meta = child._prepare_cache_group_metadata(
                parent_metadata=metadata,
                reuse_parent_positions=reuse_parent_positions,
                **group_kwargs,
            )
            for key, value in child.last_prep_stats.items():
                stats[key] = stats.get(key, 0.0) + value
            groups.append(group_meta)
        metadata = metadata.replace(cache_groups=tuple(groups), layer_to_cache_group=self.layer_to_cache_group)
        self.last_prep_stats = stats
        return (metadata, *rest)

    def prepare_batch_metadata(
        self,
        *,
        num_tokens_static: int,
        scheduled_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_cpu: np.ndarray,
        top_p_cpu: np.ndarray,
        top_k_cpu: np.ndarray,
        min_p_cpu: np.ndarray,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
        padded_num_reqs_in: int,
        window_row_indices_cpu: np.ndarray | None = None,
        recurrent_slot_indices_cpu: np.ndarray | None = None,
        spec_recurrent_commit_cpu: np.ndarray | None = None,
        page_table_version: int | None = None,
        # VLM prefill helpers (optional)
        mrope_position_ids_cpu: np.ndarray | None = None,
        prefill_embeds_cpu: np.ndarray | None = None,
        prefill_embeds_mask_cpu: np.ndarray | None = None,
        # DeepStack-style visual injection (optional)
        visual_pos_masks_cpu: np.ndarray | None = None,
        deepstack_visual_embeds_cpu: list[np.ndarray] | None = None,
        # Vision-language model data (optional)
        pixel_values: np.ndarray | None = None,
        image_grid_thw: np.ndarray | None = None,
        pixel_values_videos: np.ndarray | None = None,
        video_grid_thw: np.ndarray | None = None,
        model_side_inputs_cpu: dict[str, np.ndarray] | None = None,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
    ) -> tuple[BatchMetadata, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Prepare batch metadata using CPU-first computation strategy.

        This is the main entry point for synchronous batch preparation. It
        builds all metadata on CPU using preallocated buffers, then transfers
        everything to device in a single consolidated device_put call.

        Args:
            num_tokens_static: Static token count for bucket selection.
            scheduled_full_cpu: Tokens scheduled per request [max_num_reqs].
            active_mask_full_cpu: Boolean mask for active requests [max_num_reqs].
            input_ids_buf: Device buffer for input token IDs (reused).
            position_ids_buf: Device buffer for position IDs (reused).
            token_ids_cpu: All token IDs [max_num_reqs, max_model_len].
            num_computed_tokens_cpu: Computed tokens per request [max_num_reqs].
            temperature_cpu: Temperature per request [max_num_reqs].
            top_p_cpu: Top-p per request [max_num_reqs].
            top_k_cpu: Top-k per request [max_num_reqs].
            min_p_cpu: Min-p per request [max_num_reqs].
            frequency_penalties_cpu: Frequency penalty per request [max_num_reqs].
            presence_penalties_cpu: Presence penalty per request [max_num_reqs].
            repetition_penalties_cpu: Repetition penalty per request [max_num_reqs].
            page_table_cpu: Page table [max_num_reqs, max_pages_per_req].
            padded_num_reqs_in: Requested padding for request count bucketing.
            spec_recurrent_commit_cpu: Optional speculative recurrent commit
                metadata [2, max_num_reqs]. Row 0 is the active mask, row 1 is
                the real prefix length before drafts.
            page_table_version: Optional version for page table caching.
            cache_group_inputs: Complete per-pool inputs in configured group order,
                with independent versions, row identities and optional rebased progress.
            mrope_position_ids_cpu: Optional mRoPE positions [3, num_tokens].
            prefill_embeds_cpu: Optional prefill embeddings [num_tokens, hidden].
            prefill_embeds_mask_cpu: Optional mask for prefill [num_tokens].
            visual_pos_masks_cpu: Optional visual position masks [num_tokens].
            deepstack_visual_embeds_cpu: Optional DeepStack embeddings list.
            pixel_values: Optional raw image pixel values for VLMs.
            image_grid_thw: Optional image grid shape for VLMs.
            pixel_values_videos: Optional raw video pixel values for VLMs.
            video_grid_thw: Optional video grid shape for VLMs.
            model_side_inputs_cpu: Optional model-declared per-token side inputs ``{name: [num_tokens, ...]}`` aligned
                with the flat token stream (see ``multimodal/side_inputs.py``).

        Returns:
            Tuple of (batch_metadata, input_ids_buf, position_ids_buf,
            scheduled_full_dev, active_mask_full_dev) with all tensors
            device-resident and ready for model execution.

        Note:
            Updates self.last_prep_stats with timing information:
            - prep_host_time: CPU computation time
            - prep_put_time: Main device_put time
            - prep_extra_put_time: VLM data transfer time
        """
        if len(cache_group_inputs) != len(self.cache_group_configs):
            raise ValueError("cache_group_inputs must contain one payload per configured cache group")
        if getattr(self, "_use_step_i32_slab", getattr(self, "_pack_step_i32", False)):
            return self._prepare_step_i32_slab_batch(
                num_tokens_static=num_tokens_static,
                scheduled_full_cpu=scheduled_full_cpu,
                active_mask_full_cpu=active_mask_full_cpu,
                input_ids_buf=input_ids_buf,
                position_ids_buf=position_ids_buf,
                token_ids_cpu=token_ids_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                temperature_cpu=temperature_cpu,
                top_p_cpu=top_p_cpu,
                top_k_cpu=top_k_cpu,
                min_p_cpu=min_p_cpu,
                frequency_penalties_cpu=frequency_penalties_cpu,
                presence_penalties_cpu=presence_penalties_cpu,
                repetition_penalties_cpu=repetition_penalties_cpu,
                page_table_cpu=page_table_cpu,
                padded_num_reqs_in=padded_num_reqs_in,
                window_row_indices_cpu=window_row_indices_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
                page_table_version=page_table_version,
                mrope_position_ids_cpu=mrope_position_ids_cpu,
                prefill_embeds_cpu=prefill_embeds_cpu,
                prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
                visual_pos_masks_cpu=visual_pos_masks_cpu,
                deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                model_side_inputs_cpu=model_side_inputs_cpu,
                cache_group_inputs=cache_group_inputs,
            )
        # Capture only public inputs, before local staging variables exist.
        group_kwargs = None
        if cache_group_inputs:
            group_kwargs = {
                "num_tokens_static": num_tokens_static,
                "scheduled_full_cpu": scheduled_full_cpu,
                "active_mask_full_cpu": active_mask_full_cpu,
                "input_ids_buf": input_ids_buf,
                "position_ids_buf": position_ids_buf,
                "token_ids_cpu": token_ids_cpu,
                "num_computed_tokens_cpu": num_computed_tokens_cpu,
                "temperature_cpu": temperature_cpu,
                "top_p_cpu": top_p_cpu,
                "top_k_cpu": top_k_cpu,
                "min_p_cpu": min_p_cpu,
                "frequency_penalties_cpu": frequency_penalties_cpu,
                "presence_penalties_cpu": presence_penalties_cpu,
                "repetition_penalties_cpu": repetition_penalties_cpu,
                "page_table_cpu": page_table_cpu,
                "page_table_version": page_table_version,
                "padded_num_reqs_in": padded_num_reqs_in,
                "window_row_indices_cpu": window_row_indices_cpu,
                "recurrent_slot_indices_cpu": recurrent_slot_indices_cpu,
                "spec_recurrent_commit_cpu": spec_recurrent_commit_cpu,
            }
        host_build_start = time.time()
        host_payload, _padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._builder,
            self._payload_layout,
            num_tokens_static=num_tokens_static,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            temperature_cpu=temperature_cpu,
            top_p_cpu=top_p_cpu,
            top_k_cpu=top_k_cpu,
            min_p_cpu=min_p_cpu,
            frequency_penalties_cpu=frequency_penalties_cpu,
            presence_penalties_cpu=presence_penalties_cpu,
            repetition_penalties_cpu=repetition_penalties_cpu,
            page_table_cpu=page_table_cpu,
            page_table_version=page_table_version,
            padded_num_reqs_in=padded_num_reqs_in,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
        )
        host_build_took = time.time() - host_build_start

        device_put_start = time.time()

        # Replicated-driver multi-host: broadcast host-side arrays from
        # process 0 so all hosts pass identical data to `device_put` with
        # replicated sharding. Skipped under the ZMQ step-replication plane,
        # where payloads are identical by construction (see host_sync).
        broadcasted = False
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            host_payload = self._broadcast_host_payload(host_payload)
            broadcasted = True

        device_payload = self._device_put_host_payload(host_payload, already_broadcast=broadcasted)

        payload_idx = 0
        input_ids_buf = device_payload[payload_idx]
        payload_idx += 1
        position_ids_buf = device_payload[payload_idx]
        payload_idx += 1
        packed_qsl_seqlens_dev = device_payload[payload_idx]
        payload_idx += 1
        pages_tables_dev = device_payload[payload_idx]
        payload_idx += 1
        packed_i32_padded_dev = device_payload[payload_idx]
        payload_idx += 1
        packed_f32_padded_dev = device_payload[payload_idx]
        payload_idx += 1
        packed_misc_i32_dev = device_payload[payload_idx]
        payload_idx += 1
        dp_query_start_loc_dev = None
        dp_request_distribution_dev = None
        dp_context_lens_dev = None
        dp_recurrent_state_indices_dev = None
        if self._uses_spmd_dp():
            dp_query_start_loc_dev = device_payload[payload_idx]
            payload_idx += 1
            dp_request_distribution_dev = device_payload[payload_idx]
            payload_idx += 1
            dp_context_lens_dev = device_payload[payload_idx]
            payload_idx += 1
            dp_recurrent_state_indices_dev = device_payload[payload_idx]
            payload_idx += 1
        elif self._plain_recurrent_slots:
            dp_recurrent_state_indices_dev = device_payload[payload_idx]
            payload_idx += 1
        spec_recurrent_commit_dev = None
        if self._enable_spec_recurrent_commit:
            spec_recurrent_commit_dev = device_payload[payload_idx]
            payload_idx += 1
        slot_mapping_dev = None
        num_kv_update_dev = None
        if self._use_slot_mapping:
            slot_mapping_dev = device_payload[payload_idx]
            payload_idx += 1
            num_kv_update_dev = device_payload[payload_idx]
            payload_idx += 1
        scheduled_full_dev = self._scheduled_full_placeholder_dev
        active_mask_full_dev = self._active_mask_full_placeholder_dev
        device_put_took = time.time() - device_put_start

        # Cache device `pages_tables` when the caller provides a version counter.
        if page_table_version is not None:
            self._cached_pages_tables_dev = pages_tables_dev
            self._cached_page_table_version = int(page_table_version)
            self._cached_rows_to_copy = int(rows_to_copy)

        mrope_position_ids_dev = None
        prefill_embeds_dev = None
        prefill_embeds_mask_dev = None
        extra_put_start = time.time()
        if mrope_position_ids_cpu is not None:
            mrope_position_ids_dev = self._put_extra_host_payload(mrope_position_ids_cpu)

        # Prefill embedding overrides are rare outside of multimodal prompt regions.
        # Keep device buffers stable, but only transfer when the mask selects any rows.
        if prefill_embeds_cpu is not None:
            prefill_embeds_dev = self._get_zero_dev_like(namespace="prefill_embeds", arr=prefill_embeds_cpu)
            if prefill_embeds_mask_cpu is not None:
                prefill_embeds_mask_dev = self._get_zero_dev_like(
                    namespace="prefill_embeds_mask", arr=prefill_embeds_mask_cpu
                )
                if bool(prefill_embeds_mask_cpu.any()):
                    prefill_embeds_dev, prefill_embeds_mask_dev = self._put_extra_host_payload(
                        (prefill_embeds_cpu, prefill_embeds_mask_cpu)
                    )
            else:
                prefill_embeds_mask_dev = self._get_zero_dev(
                    namespace="prefill_embeds_mask",
                    shape=(prefill_embeds_cpu.shape[0],),
                    dtype=np.bool_,
                )

        visual_pos_masks_dev = None
        deepstack_visual_embeds_dev = None
        if visual_pos_masks_cpu is not None:
            visual_pos_masks_dev = self._get_zero_dev_like(namespace="visual_pos_masks", arr=visual_pos_masks_cpu)
            if bool(visual_pos_masks_cpu.any()):
                visual_pos_masks_dev = self._put_extra_host_payload(visual_pos_masks_cpu)
        if deepstack_visual_embeds_cpu is not None:
            deepstack_visual_embeds_dev = tuple(
                self._get_zero_dev_like(namespace=f"deepstack_visual_embeds:{idx}", arr=arr)
                for idx, arr in enumerate(deepstack_visual_embeds_cpu)
            )
            if visual_pos_masks_cpu is not None and bool(visual_pos_masks_cpu.any()):
                deepstack_visual_embeds_dev = self._put_extra_host_payload(tuple(deepstack_visual_embeds_cpu))

        pixel_values_dev = None
        image_grid_thw_dev = None
        pixel_values_videos_dev = None
        video_grid_thw_dev = None
        if pixel_values is not None:
            pixel_values_dev = self._put_extra_host_payload(pixel_values)
        if image_grid_thw is not None:
            image_grid_thw_dev = self._put_extra_host_payload(image_grid_thw)
        if pixel_values_videos is not None:
            pixel_values_videos_dev = self._put_extra_host_payload(pixel_values_videos)
        if video_grid_thw is not None:
            video_grid_thw_dev = self._put_extra_host_payload(video_grid_thw)
        model_side_inputs_dev = None
        if model_side_inputs_cpu:
            side_names = tuple(model_side_inputs_cpu.keys())
            side_values = self._put_extra_host_payload(tuple(model_side_inputs_cpu.values()))
            model_side_inputs_dev = dict(zip(side_names, side_values, strict=True))
        extra_put_took = time.time() - extra_put_start

        # Expose a timing breakdown to the execution manager (for perf logs).
        # Keep in seconds to match other internal metrics.
        self.last_prep_stats = {
            "prep_host_time": float(host_build_took),
            "prep_put_time": float(device_put_took),
            "prep_extra_put_time": float(extra_put_took),
        }
        if broadcasted:
            broadcast_logits = np.asarray(host_payload[_PAYLOAD_PACKED_I32_INDEX][1], dtype=np.int32)
            if self._logits_indices_cpu.shape == broadcast_logits.shape:
                np.copyto(self._logits_indices_cpu, broadcast_logits)
                self.last_logits_indices_cpu = self._logits_indices_cpu
            else:
                self.last_logits_indices_cpu = broadcast_logits
        else:
            self.last_logits_indices_cpu = self._logits_indices_cpu

        handoff_positions_dev, handoff_ids_dev, handoff_count_dev, handoff_offset_dev = self._get_default_handoff_zeros()
        metadata = BatchMetadata(
            packed_qsl_seqlens=packed_qsl_seqlens_dev,
            packed_i32_padded=packed_i32_padded_dev,
            packed_f32_padded=packed_f32_padded_dev,
            packed_misc_i32=packed_misc_i32_dev,
            pages_tables=pages_tables_dev,
            input_ids_buf=input_ids_buf,
            position_ids_buf=position_ids_buf,
            dp_query_start_loc=dp_query_start_loc_dev,
            dp_request_distribution=dp_request_distribution_dev,
            dp_context_lens=dp_context_lens_dev,
            dp_recurrent_state_indices=dp_recurrent_state_indices_dev,
            input_token_handoff_positions=handoff_positions_dev,
            input_token_handoff_ids=handoff_ids_dev,
            input_token_handoff_count=handoff_count_dev,
            input_token_handoff_offset=handoff_offset_dev,
            slot_mapping=slot_mapping_dev if self._use_slot_mapping else None,
            num_kv_update_slices=num_kv_update_dev if self._use_slot_mapping else None,
            pixel_values=pixel_values_dev,
            image_grid_thw=image_grid_thw_dev,
            pixel_values_videos=pixel_values_videos_dev,
            video_grid_thw=video_grid_thw_dev,
            mrope_position_ids=mrope_position_ids_dev,
            prefill_embeds=prefill_embeds_dev,
            prefill_embeds_mask=prefill_embeds_mask_dev,
            visual_pos_masks=visual_pos_masks_dev,
            deepstack_visual_embeds=deepstack_visual_embeds_dev,
            model_side_inputs=model_side_inputs_dev,
            spec_recurrent_commit=spec_recurrent_commit_dev,
        )
        self._last_fast_slab_meta = None
        self._last_fast_slab_leaves = None

        result = (metadata, input_ids_buf, position_ids_buf, scheduled_full_dev, active_mask_full_dev)
        if group_kwargs is not None:
            return self._prepare_cache_groups(result, cache_group_inputs, **group_kwargs)
        return result

    def _ensure_async_buffers(self) -> None:
        """Allocate the async (double-buffer) CPU staging buffers on first use.

        Synchronous-only preparers never call :meth:`start_async_prep`, so the
        second full set of CPU buffers is only materialized when the async path
        is actually exercised. Idempotent.
        """
        if self._async_buffers_ready:
            return
        max_reqs = self.max_num_reqs
        self._async_input_ids_cpu = np.zeros((self.max_num_tokens,), dtype=np.int32)
        self._async_positions_cpu = np.zeros((self.max_num_tokens,), dtype=np.int32)
        self._async_query_start_loc_cpu = np.zeros((max_reqs + 1,), dtype=np.int32)
        self._async_seq_lens_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_logits_indices_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_scheduled_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_packed_qsl_seqlens_cpu = np.zeros((2, max_reqs + 1), dtype=np.int32)
        self._async_packed_i32_padded_cpu = np.zeros((3, max_reqs), dtype=np.int32)
        self._async_packed_f32_padded_cpu = np.zeros((6, max_reqs), dtype=np.float32)
        self._async_packed_misc_i32_cpu = np.zeros((5,), dtype=np.int32)
        self._async_spec_recurrent_commit_cpu = np.zeros((2, max_reqs), dtype=np.int32)
        self._async_pages_tables_cpu = np.full(
            (self._num_reqs_max_model_len, self._max_pages_per_req),
            PAGE_TABLE_PADDING_VAL,
            dtype=np.int32,
        )
        self._async_request_distribution_cpu = np.zeros((3,), dtype=np.int32)
        self._async_dp_query_start_loc_cpu = np.zeros_like(self._dp_query_start_loc_cpu)
        self._async_dp_request_distribution_cpu = np.zeros_like(self._dp_request_distribution_cpu)
        self._async_dp_context_lens_cpu = np.zeros_like(self._dp_context_lens_cpu)
        self._async_dp_recurrent_state_indices_cpu = np.zeros_like(self._dp_recurrent_state_indices_cpu)
        self._async_dp_model_row_for_request_cpu = np.full_like(self._dp_model_row_for_request_cpu, -1)
        self._async_num_kv_update_cpu = np.zeros((1,), dtype=np.int32)

        self._async_num_computed_tokens_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_scheduled_full_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_active_mask_full_cpu = np.zeros((max_reqs,), dtype=bool)
        self._async_window_row_indices_cpu = np.arange(max_reqs, dtype=np.int32)
        self._async_recurrent_slot_indices_cpu = np.arange(max_reqs, dtype=np.int32)
        self._async_temperature_cpu = np.zeros((max_reqs,), dtype=np.float32)
        self._async_top_p_cpu = np.zeros((max_reqs,), dtype=np.float32)
        self._async_top_k_cpu = np.zeros((max_reqs,), dtype=np.int32)
        self._async_min_p_cpu = np.zeros((max_reqs,), dtype=np.float32)
        self._async_frequency_penalties_cpu = np.zeros((max_reqs,), dtype=np.float32)
        self._async_presence_penalties_cpu = np.zeros((max_reqs,), dtype=np.float32)
        self._async_repetition_penalties_cpu = np.ones((max_reqs,), dtype=np.float32)
        self._async_page_table_cpu = np.zeros((max_reqs, self._max_pages_per_req), dtype=np.int32)
        if self._slot_mapping_cpu is not None:
            self._async_slot_mapping_cpu = np.full(
                (3, self._max_padded_slices),
                SLOT_MAPPING_PADDING_VAL,
                dtype=np.int32,
            )
        else:
            self._async_slot_mapping_cpu = None
        staging = {
            "scheduled": self._async_scheduled_cpu,
            "query_start_loc": self._async_query_start_loc_cpu,
            "input_ids": self._async_input_ids_cpu,
            "positions": self._async_positions_cpu,
            "seq_lens": self._async_seq_lens_cpu,
            "logits_indices": self._async_logits_indices_cpu,
            "pages_tables": self._async_pages_tables_cpu,
            "packed_qsl_seqlens": self._async_packed_qsl_seqlens_cpu,
            "packed_i32_padded": self._async_packed_i32_padded_cpu,
            "packed_f32_padded": self._async_packed_f32_padded_cpu,
            "packed_misc_i32": self._async_packed_misc_i32_cpu,
            "spec_recurrent_commit": self._async_spec_recurrent_commit_cpu,
            "request_distribution": self._async_request_distribution_cpu,
            "dp_query_start_loc": self._async_dp_query_start_loc_cpu,
            "dp_request_distribution": self._async_dp_request_distribution_cpu,
            "dp_context_lens": self._async_dp_context_lens_cpu,
            "dp_recurrent_state_indices": self._async_dp_recurrent_state_indices_cpu,
            "dp_model_row_for_request": self._async_dp_model_row_for_request_cpu,
            "num_kv_update": self._async_num_kv_update_cpu,
        }
        if self._async_slot_mapping_cpu is not None:
            staging["slot_mapping"] = self._async_slot_mapping_cpu
        # The async set has its own builder, so a pending async payload is never overwritten by a synchronous build.
        self._async_builder = _host_payload_builder(staging, **self._host_payload_builder_config())
        self._async_payload_layout = self._payload_layout_of(staging)
        self._async_buffers_ready = True

    def start_async_prep(
        self,
        *,
        num_tokens_static: int,
        scheduled_full_cpu: np.ndarray,
        active_mask_full_cpu: np.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        token_ids_cpu: np.ndarray,
        num_computed_tokens_cpu: np.ndarray,
        temperature_cpu: np.ndarray,
        top_p_cpu: np.ndarray,
        top_k_cpu: np.ndarray,
        min_p_cpu: np.ndarray,
        frequency_penalties_cpu: np.ndarray,
        presence_penalties_cpu: np.ndarray,
        repetition_penalties_cpu: np.ndarray,
        page_table_cpu: np.ndarray,
        padded_num_reqs_in: int,
        window_row_indices_cpu: np.ndarray | None = None,
        recurrent_slot_indices_cpu: np.ndarray | None = None,
        spec_recurrent_commit_cpu: np.ndarray | None = None,
        page_table_version: int | None = None,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
    ) -> None:
        """Start async device transfer for double-buffered batch preparation.

        Initiates an asynchronous device transfer for the next batch's metadata
        while the current batch is being processed. This enables pipelining
        of CPU preparation with device computation.

        The async workflow is:
            1. Call start_async_prep() with next batch's data
            2. Continue processing current batch
            3. Call get_async_prep_result() to retrieve the prepared metadata

        Args:
            num_tokens_static: Static token count for the next batch.
            scheduled_full_cpu: Tokens scheduled per request for next batch.
            active_mask_full_cpu: Active request mask for next batch.
            input_ids_buf: Device buffer for input IDs (unused, for API compat).
            position_ids_buf: Device buffer for positions (unused, for API compat).
            token_ids_cpu: Token IDs for all requests.
            num_computed_tokens_cpu: Computed tokens per request.
            temperature_cpu: Temperature per request.
            top_p_cpu: Top-p per request.
            top_k_cpu: Top-k per request.
            min_p_cpu: Min-p per request.
            frequency_penalties_cpu: Frequency penalty per request.
            presence_penalties_cpu: Presence penalty per request.
            repetition_penalties_cpu: Repetition penalty per request.
            page_table_cpu: Page table for all requests.
            padded_num_reqs_in: Requested padding for request count.
            spec_recurrent_commit_cpu: Optional speculative recurrent commit
                metadata [2, max_num_reqs].
            page_table_version: Optional version for page table caching.
            cache_group_inputs: Complete per-pool inputs in configured group order,
                with independent versions, row identities and optional rebased progress.

        Raises:
            RuntimeError: If a previous async prep is still pending. Must call
                get_async_prep_result() before starting another.

        Note:
            This method snapshots mutable CPU arrays into async staging buffers
            to avoid data races. The actual device_put is non-blocking.
        """
        if self._pending_transfer is not None:
            raise RuntimeError("Async prep already in-flight; call get_async_prep_result() before starting another.")

        if len(cache_group_inputs) != len(self.cache_group_configs):
            raise ValueError("cache_group_inputs must contain one payload per configured cache group")
        if cache_group_inputs:
            # Dispatch every pool now, before the caller can mutate its host
            # inputs. Device puts are asynchronous; completed metadata is kept
            # separate from the single-pool double-buffer unpacking ABI.
            snapshot = tuple(
                CacheGroupInputs(
                    page_table_cpu=group.page_table_cpu.copy(),
                    page_table_version=group.page_table_version,
                    window_identity=group.window_identity,
                    num_computed_tokens_cpu=(
                        None if group.num_computed_tokens_cpu is None else group.num_computed_tokens_cpu.copy()
                    ),
                )
                for group in cache_group_inputs
            )
            # Preserve true double buffering: synchronous preparation while
            # this result is pending must never overwrite its staging arrays.
            async_preparer = getattr(self, "_async_group_preparer", None)
            if async_preparer is None:
                async_preparer = BatchMetadataPreparer(
                    metadata=self.metadata,
                    empty_sharding=self._empty_sharding,
                    max_num_tokens=self.max_num_tokens,
                    max_num_reqs=self.max_num_reqs,
                    max_model_len=self.max_model_len,
                    min_input_pad=self.min_input_pad,
                    enable_spec_recurrent_commit=self._enable_spec_recurrent_commit,
                    input_sharding=self._input_sharding,
                    slot_indexed_state=self._slot_indexed_state,
                    recurrent_slot_group_size=self._recurrent_slot_group_size,
                    host_payloads_replicated=self.host_payloads_replicated,
                    cache_group_configs=self.cache_group_configs,
                    layer_to_cache_group=self.layer_to_cache_group,
                    pack_step_i32=getattr(self, "_pack_step_i32", False),
                    pack_v2_step_i32=getattr(self, "_pack_v2_step_i32", False),
                )
                self._async_group_preparer = async_preparer
            self._pending_group_result = async_preparer.prepare_batch_metadata(
                num_tokens_static=num_tokens_static,
                scheduled_full_cpu=scheduled_full_cpu,
                active_mask_full_cpu=active_mask_full_cpu,
                input_ids_buf=input_ids_buf,
                position_ids_buf=position_ids_buf,
                token_ids_cpu=token_ids_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                temperature_cpu=temperature_cpu,
                top_p_cpu=top_p_cpu,
                top_k_cpu=top_k_cpu,
                min_p_cpu=min_p_cpu,
                frequency_penalties_cpu=frequency_penalties_cpu,
                presence_penalties_cpu=presence_penalties_cpu,
                repetition_penalties_cpu=repetition_penalties_cpu,
                page_table_cpu=page_table_cpu,
                padded_num_reqs_in=padded_num_reqs_in,
                window_row_indices_cpu=window_row_indices_cpu,
                recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
                spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
                page_table_version=page_table_version,
                cache_group_inputs=snapshot,
            )
            self._pending_transfer = ()
            self._pending_transfer_metadata = dict(
                async_preparer.last_prep_stats,
                num_tokens_static=num_tokens_static,
                padded_num_reqs=padded_num_reqs_in,
                page_table_version=page_table_version,
                rows_to_copy=async_preparer._cached_rows_to_copy,
                host_build_time=async_preparer.last_prep_stats.get("prep_host_time", 0.0),
                device_put_time=async_preparer.last_prep_stats.get("prep_put_time", 0.0),
            )
            return

        self._ensure_async_buffers()

        # Snapshot mutable CPU state into staging buffers (avoid per-call allocations).
        np.copyto(self._async_num_computed_tokens_cpu, num_computed_tokens_cpu)
        np.copyto(self._async_scheduled_full_cpu, scheduled_full_cpu)
        np.copyto(self._async_active_mask_full_cpu, active_mask_full_cpu)
        if window_row_indices_cpu is None:
            self._async_window_row_indices_cpu[:] = np.arange(self.max_num_reqs, dtype=np.int32)
        else:
            np.copyto(self._async_window_row_indices_cpu, window_row_indices_cpu)
        if recurrent_slot_indices_cpu is None:
            self._async_recurrent_slot_indices_cpu[:] = self._async_window_row_indices_cpu
        else:
            np.copyto(self._async_recurrent_slot_indices_cpu, recurrent_slot_indices_cpu)
        np.copyto(self._async_temperature_cpu, temperature_cpu)
        np.copyto(self._async_top_p_cpu, top_p_cpu)
        np.copyto(self._async_top_k_cpu, top_k_cpu)
        np.copyto(self._async_min_p_cpu, min_p_cpu)
        np.copyto(self._async_frequency_penalties_cpu, frequency_penalties_cpu)
        np.copyto(self._async_presence_penalties_cpu, presence_penalties_cpu)
        np.copyto(self._async_repetition_penalties_cpu, repetition_penalties_cpu)
        np.copyto(self._async_page_table_cpu, page_table_cpu)

        host_build_start = time.time()
        host_payload, padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._async_builder,
            self._async_payload_layout,
            num_tokens_static=num_tokens_static,
            scheduled_full_cpu=self._async_scheduled_full_cpu,
            active_mask_full_cpu=self._async_active_mask_full_cpu,
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=self._async_num_computed_tokens_cpu,
            temperature_cpu=self._async_temperature_cpu,
            top_p_cpu=self._async_top_p_cpu,
            top_k_cpu=self._async_top_k_cpu,
            min_p_cpu=self._async_min_p_cpu,
            frequency_penalties_cpu=self._async_frequency_penalties_cpu,
            presence_penalties_cpu=self._async_presence_penalties_cpu,
            repetition_penalties_cpu=self._async_repetition_penalties_cpu,
            page_table_cpu=self._async_page_table_cpu,
            page_table_version=page_table_version,
            padded_num_reqs_in=padded_num_reqs_in,
            window_row_indices_cpu=self._async_window_row_indices_cpu,
            recurrent_slot_indices_cpu=self._async_recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
        )
        host_build_took = time.time() - host_build_start

        if getattr(self, "_use_step_i32_slab", getattr(self, "_pack_step_i32", False)):
            t = int(num_tokens_static)
            async_buffers = self._async_payload_layout[5]
            slab_layout = self._get_step_slab_layout(t)
            slab_np = self._pack_step_slab_np(slab_layout, async_buffers, [])
            host_build_took = time.time() - host_build_start

            device_put_start = time.time()
            use_dp = self._uses_spmd_dp()
            pages_entry = host_payload[_PAYLOAD_PAGE_TABLE_INDEX]
            put_items: list[np.ndarray] = [slab_np]
            put_shardings: list[jax.sharding.Sharding] = [self._empty_sharding]
            dp_ids_idx = -1
            dp_pos_idx = -1
            if use_dp:
                dp_ids_idx = len(put_items)
                put_items.append(async_buffers["input_ids"][:t].copy())
                put_shardings.append(self._input_sharding)
                dp_pos_idx = len(put_items)
                put_items.append(async_buffers["positions"][:t].copy())
                put_shardings.append(self._input_sharding)
            pages_idx = -1
            if not isinstance(pages_entry, jax.Array):
                pages_idx = len(put_items)
                put_items.append(np.asarray(pages_entry).copy())
                put_shardings.append(self._empty_sharding)

            async_broadcast = False
            if host_payload_broadcast_needed(self.host_payloads_replicated):
                from jax.experimental import multihost_utils

                if len(put_items) == 1:
                    put_items = [multihost_utils.broadcast_one_to_all(put_items[0])]
                else:
                    put_items = list(multihost_utils.broadcast_one_to_all(tuple(put_items)))
                async_broadcast = True
            async_logits_indices_cpu = self._async_logits_indices_cpu
            if async_broadcast:
                broadcast_logits = np.asarray(
                    put_items[0][slab_layout.logits_off : slab_layout.logits_off + slab_layout.max_num_reqs],
                    dtype=np.int32,
                )
                if self._async_logits_indices_cpu.shape == broadcast_logits.shape:
                    np.copyto(self._async_logits_indices_cpu, broadcast_logits)
                else:
                    async_logits_indices_cpu = broadcast_logits
            put_replicated = True if async_broadcast else getattr(self, "host_payloads_replicated", None)
            if len(put_items) == 1:
                self._pending_transfer = (self._put_single_i32_slab(put_items[0], put_replicated=put_replicated),)
            else:
                all_empty = not use_dp or all(s is self._empty_sharding for s in put_shardings)
                if all_empty:
                    self._pending_transfer = self._put_replicated_np_items(put_items, put_replicated=put_replicated)
                else:
                    self._pending_transfer = put_host_payload(
                        tuple(put_items),
                        tuple(put_shardings),
                        host_payloads_replicated=put_replicated,
                    )
            device_put_took = time.time() - device_put_start
            self._pending_transfer_metadata = {
                "num_tokens_static": num_tokens_static,
                "padded_num_reqs": padded_num_reqs,
                "page_table_version": page_table_version,
                "rows_to_copy": rows_to_copy,
                "host_build_time": float(host_build_took),
                "device_put_time": float(device_put_took),
                "logits_indices_cpu": async_logits_indices_cpu,
                "slab_mode": True,
                "slab_layout": slab_layout,
                "dp_ids_idx": dp_ids_idx,
                "dp_pos_idx": dp_pos_idx,
                "pages_idx": pages_idx,
                "pages_cached": pages_entry if pages_idx < 0 else None,
                "caller_input_ids_buf": input_ids_buf,
                "caller_position_ids_buf": position_ids_buf,
            }
            return

        device_put_start = time.time()
        async_broadcast = False
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            host_payload = self._broadcast_host_payload(host_payload)
            async_broadcast = True
        async_logits_indices_cpu = self._async_logits_indices_cpu
        if async_broadcast:
            broadcast_logits = np.asarray(host_payload[_PAYLOAD_PACKED_I32_INDEX][1], dtype=np.int32)
            if self._async_logits_indices_cpu.shape == broadcast_logits.shape:
                np.copyto(self._async_logits_indices_cpu, broadcast_logits)
            else:
                async_logits_indices_cpu = broadcast_logits
        self._pending_transfer = self._device_put_host_payload(host_payload, already_broadcast=async_broadcast)
        device_put_took = time.time() - device_put_start
        self._pending_transfer_metadata = {
            "num_tokens_static": num_tokens_static,
            "padded_num_reqs": padded_num_reqs,
            "page_table_version": page_table_version,
            "rows_to_copy": rows_to_copy,
            "host_build_time": float(host_build_took),
            "device_put_time": float(device_put_took),
            "logits_indices_cpu": async_logits_indices_cpu,
        }

    def get_async_prep_result(
        self,
    ) -> (
        tuple[
            tuple[BatchMetadata, jax.Array, jax.Array, jax.Array, jax.Array],
            dict,
        ]
        | None
    ):
        """Retrieve results from a previously started async batch preparation.

        Completes an async prep operation started by start_async_prep(),
        returning the prepared batch metadata and associated buffers. This
        may block briefly if the device transfer is not yet complete.

        Returns:
            If an async prep was pending, returns a tuple of:
            - (batch_metadata, input_ids_buf, position_ids_buf,
               scheduled_full_dev, active_mask_full_dev)
            - Metadata dict with timing and configuration information

            If no async prep was pending, returns None.

        Note:
            After calling this method, the async prep state is cleared and
            start_async_prep() can be called again. The returned buffers
            are device-resident and ready for model execution.
        """

        if self._pending_transfer is None:
            return None
        if self._pending_group_result is not None:
            result = self._pending_group_result
            timings = self._pending_transfer_metadata or {}
            async_preparer = getattr(self, "_async_group_preparer", None)
            if async_preparer is not None:
                self.last_logits_indices_cpu = getattr(async_preparer, "last_logits_indices_cpu", None)
                self._last_fast_slab_meta = getattr(async_preparer, "_last_fast_slab_meta", None)
                self._last_fast_slab_leaves = getattr(async_preparer, "_last_fast_slab_leaves", None)
            self._pending_group_result = None
            self._pending_transfer = None
            self._pending_transfer_metadata = None
            return result, timings

        device_put_took = 0.0
        host_build_took = 0.0
        transfer_meta = self._pending_transfer_metadata or {}
        try:
            device_put_took = float(transfer_meta.get("device_put_time", 0.0))
        except Exception:
            device_put_took = 0.0
        try:
            host_build_took = float(transfer_meta.get("host_build_time", 0.0))
        except Exception:
            host_build_took = 0.0

        if transfer_meta.get("slab_mode"):
            slab_dev = self._pending_transfer[0]
            dp_ids_idx = int(transfer_meta["dp_ids_idx"])
            dp_pos_idx = int(transfer_meta["dp_pos_idx"])
            pages_idx = int(transfer_meta["pages_idx"])
            dp_ids_dev = self._pending_transfer[dp_ids_idx] if dp_ids_idx >= 0 else None
            dp_pos_dev = self._pending_transfer[dp_pos_idx] if dp_pos_idx >= 0 else None
            pages_tables_dev = self._pending_transfer[pages_idx] if pages_idx >= 0 else transfer_meta["pages_cached"]
            pt_ver = transfer_meta.get("page_table_version")
            rows_to_copy = transfer_meta.get("rows_to_copy")
            if pt_ver is not None and rows_to_copy is not None:
                try:
                    self._cached_pages_tables_dev = pages_tables_dev
                    self._cached_page_table_version = int(pt_ver)
                    self._cached_rows_to_copy = int(rows_to_copy)
                except Exception:
                    pass
            self.last_prep_stats = {
                "prep_host_time": float(host_build_took),
                "prep_put_time": float(device_put_took),
                "prep_extra_put_time": 0.0,
            }
            self.last_logits_indices_cpu = transfer_meta.get("logits_indices_cpu", self._async_logits_indices_cpu)
            handoff_positions_dev, handoff_ids_dev, handoff_count_dev, handoff_offset_dev = (
                self._get_default_handoff_zeros()
            )
            metadata = BatchMetadata(
                pages_tables=pages_tables_dev,
                input_ids_buf=dp_ids_dev,
                position_ids_buf=dp_pos_dev,
                packed_step_i32=slab_dev,
                step_i32_layout=transfer_meta["slab_layout"],
                input_token_handoff_positions=handoff_positions_dev,
                input_token_handoff_ids=handoff_ids_dev,
                input_token_handoff_count=handoff_count_dev,
                input_token_handoff_offset=handoff_offset_dev,
            )
            if dp_ids_dev is None and dp_pos_dev is None:
                self._last_fast_slab_meta = metadata
                self._last_fast_slab_leaves = (
                    pages_tables_dev,
                    slab_dev,
                    handoff_positions_dev,
                    handoff_ids_dev,
                    handoff_count_dev,
                    handoff_offset_dev,
                )
            else:
                self._last_fast_slab_meta = None
                self._last_fast_slab_leaves = None
            caller_ids = transfer_meta["caller_input_ids_buf"]
            caller_pos = transfer_meta["caller_position_ids_buf"]
            out_ids = (
                dp_ids_dev
                if dp_ids_dev is not None
                else (caller_ids if caller_ids is not None else metadata.effective_input_ids)
            )
            out_pos = (
                dp_pos_dev
                if dp_pos_dev is not None
                else (caller_pos if caller_pos is not None else metadata.effective_position_ids)
            )
            self._pending_transfer = None
            self._pending_transfer_metadata = None
            return (
                (
                    metadata,
                    out_ids,
                    out_pos,
                    self._scheduled_full_placeholder_dev,
                    self._active_mask_full_placeholder_dev,
                ),
                transfer_meta,
            )

        payload_idx = 0
        input_ids_buf = self._pending_transfer[payload_idx]
        payload_idx += 1
        position_ids_buf = self._pending_transfer[payload_idx]
        payload_idx += 1
        packed_qsl_seqlens_dev = self._pending_transfer[payload_idx]
        payload_idx += 1
        pages_tables_dev = self._pending_transfer[payload_idx]
        payload_idx += 1
        packed_i32_padded_dev = self._pending_transfer[payload_idx]
        payload_idx += 1
        packed_f32_padded_dev = self._pending_transfer[payload_idx]
        payload_idx += 1
        packed_misc_i32_dev = self._pending_transfer[payload_idx]
        payload_idx += 1
        dp_query_start_loc_dev = None
        dp_request_distribution_dev = None
        dp_context_lens_dev = None
        dp_recurrent_state_indices_dev = None
        if self._uses_spmd_dp():
            dp_query_start_loc_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
            dp_request_distribution_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
            dp_context_lens_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
            dp_recurrent_state_indices_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
        elif self._plain_recurrent_slots:
            dp_recurrent_state_indices_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
        spec_recurrent_commit_dev = None
        if self._enable_spec_recurrent_commit:
            spec_recurrent_commit_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
        slot_mapping_dev = None
        num_kv_update_dev = None
        if self._use_slot_mapping:
            slot_mapping_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
            num_kv_update_dev = self._pending_transfer[payload_idx]
            payload_idx += 1
        scheduled_full_dev = self._scheduled_full_placeholder_dev
        active_mask_full_dev = self._active_mask_full_placeholder_dev

        pt_ver = transfer_meta.get("page_table_version")
        rows_to_copy = transfer_meta.get("rows_to_copy")
        if pt_ver is not None and rows_to_copy is not None:
            try:
                self._cached_pages_tables_dev = pages_tables_dev
                self._cached_page_table_version = int(pt_ver)
                self._cached_rows_to_copy = int(rows_to_copy)
            except Exception:
                pass

        # For async prep, host build happened in `start_async_prep`.
        self.last_prep_stats = {
            "prep_host_time": float(host_build_took),
            "prep_put_time": float(device_put_took),
            "prep_extra_put_time": 0.0,
        }
        self.last_logits_indices_cpu = transfer_meta.get("logits_indices_cpu", self._async_logits_indices_cpu)

        handoff_positions_dev, handoff_ids_dev, handoff_count_dev, handoff_offset_dev = self._get_default_handoff_zeros()
        metadata = BatchMetadata(
            packed_qsl_seqlens=packed_qsl_seqlens_dev,
            packed_i32_padded=packed_i32_padded_dev,
            packed_f32_padded=packed_f32_padded_dev,
            packed_misc_i32=packed_misc_i32_dev,
            pages_tables=pages_tables_dev,
            input_ids_buf=input_ids_buf,
            position_ids_buf=position_ids_buf,
            dp_query_start_loc=dp_query_start_loc_dev,
            dp_request_distribution=dp_request_distribution_dev,
            dp_context_lens=dp_context_lens_dev,
            dp_recurrent_state_indices=dp_recurrent_state_indices_dev,
            input_token_handoff_positions=handoff_positions_dev,
            input_token_handoff_ids=handoff_ids_dev,
            input_token_handoff_count=handoff_count_dev,
            input_token_handoff_offset=handoff_offset_dev,
            slot_mapping=slot_mapping_dev if self._use_slot_mapping else None,
            num_kv_update_slices=num_kv_update_dev if self._use_slot_mapping else None,
            spec_recurrent_commit=spec_recurrent_commit_dev,
        )

        self._pending_transfer = None
        self._pending_transfer_metadata = None
        self._last_fast_slab_meta = None
        self._last_fast_slab_leaves = None
        self._empty_sharding_devices_cache = None
        self._empty_sharding_list = None
        aval_cache = getattr(self, "_fast_put_aval_cache", None)
        if aval_cache is not None:
            aval_cache.clear()

        return (
            (
                metadata,
                input_ids_buf,
                position_ids_buf,
                scheduled_full_dev,
                active_mask_full_dev,
            ),
            transfer_meta,
        )

    @staticmethod
    def _apply_device_token_handoff(
        batch_metadata: BatchMetadata,
        handoff: DeviceInputTokenHandoff,
    ) -> BatchMetadata:
        """Attach a compiled-step token handoff to batch metadata.

        PP async decode has a one-token loop-carried dependency: token ``N``
        sampled by the final stage is token ``N+1``'s input on stage 0. The old
        path resolved that dependency by materializing token ``N`` on the host
        and repairing the CPU sequence buffer before the next launch. This
        helper keeps the dependency on device by carrying the sampled-token
        arrays into :class:`BatchMetadata`; the compiled model step resolves
        placeholders via ``BatchMetadata.model_input_ids`` inside the JIT region.

        The returned :class:`BatchMetadata` is a fresh PyTree with all metadata
        leaves preserved except the handoff buffers. CPU request state is
        repaired separately after dispatch, which keeps scheduler/accounting
        correctness while removing host token materialization from the
        stage-launch critical path.
        """
        return batch_metadata.replace(
            input_token_handoff_positions=handoff.input_positions,
            input_token_handoff_ids=handoff.token_ids,
            input_token_handoff_count=handoff.count,
            input_token_handoff_offset=(
                handoff.offset if handoff.offset is not None else jnp.zeros((), dtype=jnp.int32)
            ),
        )

    def apply_spec_window_handoff(
        self,
        batch_metadata: BatchMetadata,
        handoff: DeviceSpecWindowHandoff,
    ) -> tuple[BatchMetadata, jax.Array]:
        """Rewrite step ``N+1``'s optimistic verify windows from step ``N``'s device results.

        The host built ``batch_metadata`` as if every draft step ``N`` verified was accepted. One compiled program
        replaces each fed window's input ids with ``[last emitted token, next drafts]`` and moves its positions,
        sequence length (and every cache group's) back by ``delta = d - a``; with slot-group recurrent state it also
        rebases the slot read so the row reads slot ``g + a``. Nothing is read back to the host, so every host of a
        multi-host run builds the same inputs from the same plan.

        Args:
            batch_metadata: Step ``N+1``'s metadata as the host built it.
            handoff: Step ``N``'s device results and the window-row map.

        Returns:
            ``(metadata, delta)``: the corrected metadata, and int32 ``[max_num_reqs]`` per window row the tokens its
            host-built start ran ahead (``d - a``, 0 for rows without a source). The verify program subtracts it
            from its host-built seed positions and drafter-cache bases.

        Raises:
            ValueError: For layouts whose host-built KV write map depends on the position (the v2 slot mapping, in
                the main pool or a cache group) or that pack rows rank-major (SPMD DP).
        """
        groups = tuple(batch_metadata.cache_groups)
        if self._use_slot_mapping or any(group.slot_mapping is not None or group.version == "v2" for group in groups):
            raise ValueError("Speculative window handoff needs request-distribution (v3) metadata, not a slot mapping.")
        if self._uses_spmd_dp():
            raise ValueError("Speculative window handoff does not serve rank-major SPMD DP batches.")
        sources = handoff.sources
        if not isinstance(sources, jax.Array):
            sources = self._put_extra_host_payload(np.asarray(sources, dtype=np.int32))
        # The verify program may run on another placement (the drafter's mesh); move its outputs device-to-device
        # onto the step's input placement (no copy when it already matches, never a host read).
        last_token, accepted, drafts = (
            jax.device_put(x, self._empty_sharding) for x in (handoff.last_token, handoff.accepted, handoff.drafts)
        )
        if batch_metadata.packed_step_i32 is not None and batch_metadata.step_i32_layout is not None:
            delta, updated_slab = _rewrite_spec_windows_slab(
                batch_metadata.packed_step_i32,
                sources,
                last_token,
                accepted,
                drafts,
                layout=batch_metadata.step_i32_layout,
                rewrite_recurrent_base=bool(handoff.rewrite_recurrent_base),
            )
            return batch_metadata.replace(packed_step_i32=updated_slab), delta
        recurrent_commit = batch_metadata.spec_recurrent_commit if handoff.rewrite_recurrent_base else None
        group_commits = tuple(
            group.spec_recurrent_commit if handoff.rewrite_recurrent_base else None for group in groups
        )
        delta, ids, positions, packed, commit, group_lens, group_positions, group_commits = _rewrite_spec_windows(
            batch_metadata.input_ids_buf,
            batch_metadata.position_ids_buf,
            batch_metadata.packed_qsl_seqlens,
            batch_metadata.packed_misc_i32[0],
            sources,
            last_token,
            accepted,
            drafts,
            recurrent_commit,
            tuple(group.context_lens for group in groups),
            tuple(group.position_ids for group in groups),
            group_commits,
        )
        new_groups = tuple(
            group.replace(
                context_lens=lens,
                position_ids=pos,
                spec_recurrent_commit=group.spec_recurrent_commit if group_commit is None else group_commit,
            )
            for group, lens, pos, group_commit in zip(groups, group_lens, group_positions, group_commits, strict=True)
        )
        fixed = batch_metadata.replace(
            input_ids_buf=ids,
            position_ids_buf=positions,
            packed_qsl_seqlens=packed,
            spec_recurrent_commit=batch_metadata.spec_recurrent_commit if commit is None else commit,
            cache_groups=new_groups,
        )
        return fixed, delta


@jax.jit
def _rewrite_spec_windows(
    input_ids: jax.Array,
    positions: jax.Array,
    packed_qsl_seqlens: jax.Array,
    num_requests: jax.Array,
    sources: jax.Array,
    last_token: jax.Array,
    accepted: jax.Array,
    drafts: jax.Array,
    recurrent_commit: jax.Array | None,
    group_context_lens: tuple[jax.Array, ...],
    group_positions: tuple[jax.Array | None, ...],
    group_commits: tuple[jax.Array | None, ...],
):
    """The device half of :meth:`BatchMetadataPreparer.apply_spec_window_handoff` (see there)."""
    qsl = packed_qsl_seqlens[0]
    rows = qsl.shape[0] - 1
    row_ids = jnp.arange(rows, dtype=jnp.int32)
    src = sources[0, :rows]
    fed = (row_ids < num_requests) & (src >= 0)
    src = jnp.clip(src, 0, last_token.shape[0] - 1)
    acc = accepted.astype(jnp.int32)[src]
    delta = jnp.where(fed, sources[1, :rows] - acc, 0)

    tok = jnp.arange(input_ids.shape[0], dtype=jnp.int32)
    tok_row = jnp.clip(jnp.searchsorted(qsl[1:], tok, side="right"), 0, rows - 1).astype(jnp.int32)
    live_end = qsl[jnp.clip(num_requests, 0, rows)]
    tok_fed = (tok < live_end) & fed[tok_row]
    j = tok - qsl[tok_row]
    tok_src = src[tok_row]
    window_token = jnp.where(
        j == 0,
        last_token.astype(jnp.int32)[tok_src],
        drafts.astype(jnp.int32)[tok_src, jnp.clip(j - 1, 0, drafts.shape[1] - 1)],
    )
    ids = jnp.where(tok_fed & (j <= drafts.shape[1]), window_token.astype(input_ids.dtype), input_ids)
    tok_delta = jnp.where(tok_fed, delta[tok_row], 0)
    new_positions = positions - tok_delta.astype(positions.dtype)

    seq_lens = packed_qsl_seqlens[1, :rows] - delta
    packed = packed_qsl_seqlens.at[1, :rows].set(seq_lens)

    query_lens = qsl[1:] - qsl[:-1]

    def rebase(commit):
        # Slot g covers the request's tokens through its last step's first token: corrected context before this
        # step minus the drafts that step accepted. Bases count absolute tokens, so every pool uses the main lengths.
        if commit is None:
            return None
        n = min(rows, commit.shape[1])
        before = seq_lens[:n] - query_lens[:n]
        return commit.at[0, :n].set(jnp.where(fed[:n], before - acc[:n], commit[0, :n]))

    new_lens = tuple(lens - delta[: lens.shape[0]] for lens in group_context_lens)
    new_group_positions = tuple(
        None if pos is None else pos - tok_delta[: pos.shape[0]].astype(pos.dtype) for pos in group_positions
    )
    return (
        delta,
        ids,
        new_positions,
        packed,
        rebase(recurrent_commit),
        new_lens,
        new_group_positions,
        tuple(rebase(commit) for commit in group_commits),
    )


@partial(jax.jit, static_argnames=("layout", "rewrite_recurrent_base"))
def _rewrite_spec_windows_slab(
    slab: jax.Array,
    sources: jax.Array,
    last_token: jax.Array,
    accepted: jax.Array,
    drafts: jax.Array,
    *,
    layout: StepI32SlabLayout,
    rewrite_recurrent_base: bool,
) -> tuple[jax.Array, jax.Array]:
    """The slab-packed device half of :meth:`BatchMetadataPreparer.apply_spec_window_handoff`."""
    rows = layout.max_num_reqs
    t = layout.num_tokens
    input_ids = slab[layout.ids_off : layout.ids_off + t]
    positions = slab[layout.pos_off : layout.pos_off + t]
    qsl = slab[layout.qsl_off : layout.qsl_off + rows + 1]
    seq_lens_in = slab[layout.seq_off : layout.seq_off + rows]
    num_requests = slab[layout.misc_off]

    row_ids = jnp.arange(rows, dtype=jnp.int32)
    src = sources[0, :rows]
    fed = (row_ids < num_requests) & (src >= 0)
    src = jnp.clip(src, 0, last_token.shape[0] - 1)
    acc = accepted.astype(jnp.int32)[src]
    delta = jnp.where(fed, sources[1, :rows] - acc, 0)

    tok = jnp.arange(t, dtype=jnp.int32)
    tok_row = jnp.clip(jnp.searchsorted(qsl[1:], tok, side="right"), 0, rows - 1).astype(jnp.int32)
    live_end = qsl[jnp.clip(num_requests, 0, rows)]
    tok_fed = (tok < live_end) & fed[tok_row]
    j = tok - qsl[tok_row]
    tok_src = src[tok_row]
    window_token = jnp.where(
        j == 0,
        last_token.astype(jnp.int32)[tok_src],
        drafts.astype(jnp.int32)[tok_src, jnp.clip(j - 1, 0, drafts.shape[1] - 1)],
    )
    ids = jnp.where(tok_fed & (j <= drafts.shape[1]), window_token.astype(input_ids.dtype), input_ids)
    tok_delta = jnp.where(tok_fed, delta[tok_row], 0)
    new_positions = positions - tok_delta.astype(positions.dtype)
    seq_lens = seq_lens_in - delta

    updated = slab.at[layout.ids_off : layout.ids_off + t].set(ids)
    updated = updated.at[layout.pos_off : layout.pos_off + t].set(new_positions)
    updated = updated.at[layout.seq_off : layout.seq_off + rows].set(seq_lens)

    if rewrite_recurrent_base and layout.scom0_off >= 0:
        query_lens = qsl[1:] - qsl[:-1]
        before = seq_lens - query_lens
        commit_row0 = slab[layout.scom0_off : layout.scom0_off + rows]
        rebased = jnp.where(fed, before - acc, commit_row0)
        updated = updated.at[layout.scom0_off : layout.scom0_off + rows].set(rebased)

    for g_slice in layout.groups:
        g_lens = slab[g_slice.ctx_off : g_slice.ctx_off + g_slice.ctx_len] - delta[: g_slice.ctx_len]
        updated = updated.at[g_slice.ctx_off : g_slice.ctx_off + g_slice.ctx_len].set(g_lens)
        if g_slice.pos_off >= 0:
            g_pos = slab[g_slice.pos_off : g_slice.pos_off + t] - tok_delta.astype(slab.dtype)
            updated = updated.at[g_slice.pos_off : g_slice.pos_off + t].set(g_pos)

    return delta, updated
