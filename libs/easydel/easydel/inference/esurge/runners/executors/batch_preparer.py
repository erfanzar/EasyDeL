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

Builds per-step host payloads in preallocated NumPy staging buffers via
``surgecore.HostPayloadBuilder`` (GIL released) and transfers them to device
in consolidated ``device_put`` calls, with optional async double-buffering.
"""

from __future__ import annotations

import os
import time
import typing as tp

import jax
import numpy as np
from jax import numpy as jnp

from easydel.caching import RaggedPagesCacheConfig, RaggedPagesMetadata, UnifiedAttentionCacheConfig
from easydel.inference.esurge.runners.host_sync import host_payload_broadcast_needed, put_host_payload
from easydel.utils import flags

from ...page_table import PAGE_TABLE_PADDING_VAL, SLOT_MAPPING_PADDING_VAL
from ..async_types import DeviceInputTokenHandoff, DeviceSpecWindowHandoff
from ..execution_types import BatchMetadata, CacheGroupInputs

# Small host-payload slots (<= 64 KiB) are content-hashed and reused when unchanged.
_PAYLOAD_PUT_CACHE_LIMIT_BYTES = 1 << 16
# Page-table slot uses explicit version invalidation upstream, so skip content-hash caching.
_PAYLOAD_PAGE_TABLE_INDEX = 3
_PAYLOAD_PACKED_I32_INDEX = 4

_STAGING_KEYS = tuple(
    "scheduled query_start_loc input_ids positions seq_lens logits_indices pages_tables "
    "packed_qsl_seqlens packed_i32_padded packed_f32_padded packed_misc_i32 spec_recurrent_commit "
    "request_distribution dp_query_start_loc dp_request_distribution dp_context_lens "
    "dp_recurrent_state_indices dp_model_row_for_request num_kv_update".split()
)
_ASYNC_COPY_FIELDS = tuple(
    "num_computed_tokens scheduled_full active_mask_full temperature top_p top_k min_p "
    "frequency_penalties presence_penalties repetition_penalties page_table".split()
)
_BUILDER_CPU_KEYS = tuple(
    "scheduled_full_cpu active_mask_full_cpu token_ids_cpu num_computed_tokens_cpu "
    "temperature_cpu top_p_cpu top_k_cpu min_p_cpu frequency_penalties_cpu presence_penalties_cpu "
    "repetition_penalties_cpu page_table_cpu window_row_indices_cpu recurrent_slot_indices_cpu "
    "spec_recurrent_commit_cpu".split()
)
_FILL_KEYS = ("num_tokens_static", "padded_num_reqs_in", "page_table_version", *_BUILDER_CPU_KEYS)
_VLM_KEYS = tuple(
    "mrope_position_ids_cpu prefill_embeds_cpu prefill_embeds_mask_cpu visual_pos_masks_cpu "
    "deepstack_visual_embeds_cpu pixel_values image_grid_thw pixel_values_videos "
    "video_grid_thw model_side_inputs_cpu".split()
)

_batch_metadata_dump_dir: str | None = None


def set_batch_metadata_dump_dir(path: str | None) -> None:
    """Enable (or disable with ``None``) the 8-slot ``batchmeta_{step%8}.npz`` ring dump."""
    global _batch_metadata_dump_dir
    _batch_metadata_dump_dir = path


def get_batch_metadata_dump_dir() -> str | None:
    """Return the active batch-metadata dump directory (``None`` = disabled)."""
    return _batch_metadata_dump_dir


def validate_cache_group_configs(
    metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None,
    cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...],
    layer_to_cache_group: tuple[int, ...],
    max_num_reqs: int,
) -> None:
    """Validate grouped KV-cache configs against ``metadata`` and ``layer_to_cache_group``."""
    if bool(cache_group_configs) != bool(layer_to_cache_group):
        raise ValueError("cache_group_configs and layer_to_cache_group must be supplied together")
    if any(
        not isinstance(index, int) or index < 0 or index >= len(cache_group_configs) for index in layer_to_cache_group
    ):
        raise ValueError("layer_to_cache_group contains an invalid cache group index")
    for config in cache_group_configs:
        if int(getattr(config, "data_parallel_size", 1)) != int(getattr(metadata, "data_parallel_size", 1)):
            raise ValueError("Every cache group must use the model batch's data-parallel layout")
        if min(int(config.get_max_num_seqs()), int(max_num_reqs)) != min(
            int(metadata.get_max_num_seqs()), int(max_num_reqs)
        ):
            raise ValueError("Every cache group must use the same request-row capacity")


def validate_cache_group_inputs(
    cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...],
    cache_group_inputs: tuple[CacheGroupInputs, ...],
) -> None:
    """Verify ``cache_group_inputs`` provides one entry per configured cache group."""
    if len(cache_group_inputs) != len(cache_group_configs):
        raise ValueError("cache_group_inputs must contain one payload per configured cache group")


def validate_cache_group_rows(cache_group_inputs: tuple[CacheGroupInputs, ...], row_count: int) -> None:
    """Verify each group's page table, window identity, and computed progress match ``row_count``."""
    for group in cache_group_inputs:
        if group.page_table_cpu.ndim != 2 or group.page_table_cpu.shape[0] != row_count:
            raise ValueError("Every group page table must align with the compact token window rows")
        if group.window_identity is not None and len(group.window_identity) != row_count:
            raise ValueError("Cache group window identity must identify every compact token window row")
        if group.num_computed_tokens_cpu is not None and group.num_computed_tokens_cpu.shape != (row_count,):
            raise ValueError("Cache group computed progress must align with the compact token window rows")


def _host_payload_builder(buffers: dict[str, np.ndarray], **config: tp.Any) -> tp.Any:
    """Construct ``surgecore.HostPayloadBuilder`` lazily over one set of staging buffers."""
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
    """Prepare and transfer per-step batch metadata from preallocated CPU buffers."""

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
    ) -> None:
        """Initialize staging buffers, device caches, and ``surgecore.HostPayloadBuilder``."""
        self.metadata = metadata
        self.host_payloads_replicated = bool(host_payloads_replicated)
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        validate_cache_group_configs(metadata, self.cache_group_configs, self.layer_to_cache_group, max_num_reqs)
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
        self._plain_recurrent_slots = self._slot_indexed_state

        self._metadata_version = metadata.version
        self._use_slot_mapping = self._metadata_version == "v2"
        self._use_request_distribution = not self._use_slot_mapping
        self._enable_dp_local_page_path = flags.get_bool(flags.EASYDEL_ENABLE_DP_LOCAL_PAGE_PATH)
        self._data_parallel_size = max(1, int(getattr(metadata, "data_parallel_size", 1) or 1))

        num_reqs_max_model_len = (
            min(int(metadata.get_max_num_seqs()), self.max_num_reqs) if metadata is not None else self.max_num_reqs
        )
        self._num_reqs_max_model_len = max(int(num_reqs_max_model_len), 1)
        max_pages_per_req = int(getattr(metadata, "max_num_pages_per_req", 0)) if metadata is not None else 0
        self._max_pages_per_req = max(int(max_pages_per_req), 1)

        if self._use_slot_mapping and metadata is not None:
            self._slices_per_page = metadata.num_slices_per_kv_cache_update_page
            self._max_padded_slices = int(metadata.get_padded_num_slices(self.max_num_tokens, self.max_num_reqs))
        else:
            self._max_padded_slices = None
            self._slices_per_page = None

        staging = self._allocate_staging_set("_")
        self._scheduled_full_placeholder_dev = jax.device_put(
            np.zeros((self.max_num_reqs,), dtype=np.int32), self._empty_sharding
        )
        self._active_mask_full_placeholder_dev = jax.device_put(
            np.zeros((self.max_num_reqs,), dtype=np.bool_), self._empty_sharding
        )

        # Async buffers are allocated lazily on first start_async_prep().
        self._async_buffers_ready = False
        self._cached_pages_tables_dev: jax.Array | None = None
        self._cached_page_table_version: int | None = None
        self._cached_rows_to_copy: int | None = None
        self._pending_transfer: tuple | None = None
        self._pending_transfer_metadata: dict | None = None
        self.last_prep_stats: dict[str, float] = {}
        self.last_logits_indices_cpu: np.ndarray | None = None
        self._zero_dev_cache: dict[tuple[str, tuple[int, ...], str], jax.Array] = {}
        self._payload_put_cache: dict[int, tuple[bytes, tuple[int, ...], str, jax.Array]] = {}

        self._builder = _host_payload_builder(staging, **self._host_payload_builder_config())
        self._payload_layout = self._payload_layout_of(staging)

    def _allocate_staging_set(self, prefix: str) -> dict[str, np.ndarray]:
        """Allocate one complete set of C-contiguous NumPy staging buffers under ``prefix``."""
        max_reqs = self.max_num_reqs
        dp = self._data_parallel_size
        dp_query_rows = (
            (self._num_reqs_max_model_len // dp) + 1 if dp > 0 and self._num_reqs_max_model_len % dp == 0 else 1
        )
        dp_rows_per_rank = max(1, dp_query_rows - 1)
        specs: tuple[tuple[str, tuple[int, ...], tp.Any, int | None], ...] = (
            ("input_ids", (self.max_num_tokens,), np.int32, None),
            ("positions", (self.max_num_tokens,), np.int32, None),
            ("query_start_loc", (max_reqs + 1,), np.int32, None),
            ("seq_lens", (max_reqs,), np.int32, None),
            ("logits_indices", (max_reqs,), np.int32, None),
            ("scheduled", (max_reqs,), np.int32, None),
            ("packed_qsl_seqlens", (2, max_reqs + 1), np.int32, None),
            ("packed_i32_padded", (3, max_reqs), np.int32, None),
            ("packed_f32_padded", (6, max_reqs), np.float32, None),
            ("packed_misc_i32", (5,), np.int32, None),
            ("spec_recurrent_commit", (2, max_reqs), np.int32, None),
            ("pages_tables", (self._num_reqs_max_model_len, self._max_pages_per_req), np.int32, PAGE_TABLE_PADDING_VAL),
            ("request_distribution", (3,), np.int32, None),
            ("dp_query_start_loc", (dp, dp_query_rows), np.int32, None),
            ("dp_request_distribution", (dp, 3), np.int32, None),
            ("dp_context_lens", (dp, dp_rows_per_rank), np.int32, None),
            ("dp_recurrent_state_indices", (dp, dp_rows_per_rank), np.int32, None),
            ("dp_model_row_for_request", (max_reqs,), np.int32, -1),
            ("num_kv_update", (1,), np.int32, None),
        )
        buffers: dict[str, np.ndarray] = {}
        for key, shape, dtype, fill_val in specs:
            arr = np.zeros(shape, dtype=dtype) if fill_val is None else np.full(shape, fill_val, dtype=dtype)
            setattr(self, f"{prefix}{key}_cpu", arr)
            buffers[key] = arr
        if self._max_padded_slices is not None:
            slot_arr = np.full((3, self._max_padded_slices), SLOT_MAPPING_PADDING_VAL, dtype=np.int32)
            setattr(self, f"{prefix}slot_mapping_cpu", slot_arr)
            buffers["slot_mapping"] = slot_arr
        else:
            setattr(self, f"{prefix}slot_mapping_cpu", None)
        return buffers

    def _iter_child_preparers(self) -> tp.Iterator[BatchMetadataPreparer]:
        """Yield retained cache-group and async-group child preparers."""
        for _, child in getattr(self, "_cache_group_preparers", {}).values():
            yield child
        async_preparer = getattr(self, "_async_group_preparer", None)
        if async_preparer is not None:
            yield async_preparer

    def _spawn_child_preparer(
        self,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None,
        *,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
    ) -> BatchMetadataPreparer:
        """Create a child preparer inheriting this preparer's static layout and host policy."""
        return BatchMetadataPreparer(
            metadata=metadata,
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
            cache_group_configs=cache_group_configs,
            layer_to_cache_group=layer_to_cache_group,
        )

    @property
    def host_payloads_replicated(self) -> bool:
        """Return this preparer's owning runner's host-replication guarantee."""
        return self._host_payloads_replicated

    @host_payloads_replicated.setter
    def host_payloads_replicated(self, enabled: bool) -> None:
        """Update the replication policy recursively across retained child preparers."""
        self._host_payloads_replicated = bool(enabled)
        for child in self._iter_child_preparers():
            child.host_payloads_replicated = enabled

    def invalidate_page_table_cache(self) -> None:
        """Drop cached device page-table state on this preparer and any retained children."""
        self._cached_pages_tables_dev = None
        self._cached_page_table_version = None
        self._cached_rows_to_copy = None
        for child in self._iter_child_preparers():
            child.invalidate_page_table_cache()

    def clear_device_caches(self) -> None:
        """Drop all cached device arrays and pending transfers recursively."""
        self._cached_pages_tables_dev = None
        self._cached_page_table_version = None
        self._cached_rows_to_copy = None
        for cache_attr in ("_zero_dev_cache", "_payload_put_cache"):
            cache = getattr(self, cache_attr, None)
            if cache is not None:
                cache.clear()
        self._pending_transfer = None
        self._pending_transfer_metadata = None
        if hasattr(self, "_pending_group_result"):
            self._pending_group_result = None
        for child in self._iter_child_preparers():
            if hasattr(child, "clear_device_caches"):
                child.clear_device_caches()
            else:
                child.invalidate_page_table_cache()

    def _update_page_table_cache(
        self,
        pages_tables_dev: jax.Array,
        page_table_version: int | None,
        rows_to_copy: int | None,
    ) -> None:
        """Record the transferred device page table when version tracking is active."""
        if page_table_version is None or rows_to_copy is None:
            return
        self._cached_pages_tables_dev = pages_tables_dev
        self._cached_page_table_version = int(page_table_version)
        self._cached_rows_to_copy = int(rows_to_copy)

    @staticmethod
    def _sync_broadcast_logits(
        host_payload: tuple,
        target_buf: np.ndarray,
        broadcasted: bool,
    ) -> np.ndarray:
        """Copy broadcast logits indices from ``host_payload`` into ``target_buf`` if broadcast ran."""
        if not broadcasted:
            return target_buf
        broadcast_logits = np.asarray(host_payload[_PAYLOAD_PACKED_I32_INDEX][1], dtype=np.int32)
        if target_buf.shape == broadcast_logits.shape:
            np.copyto(target_buf, broadcast_logits)
            return target_buf
        return broadcast_logits

    def _broadcast_host_payload(self, host_payload: tuple) -> tuple:
        """Broadcast only non-device entries of ``host_payload`` from process 0."""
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
        """Broadcast (when needed) and place optional host payload via ``put_host_payload``."""
        replicated = getattr(self, "host_payloads_replicated", None)
        if host_payload_broadcast_needed(replicated):
            from jax.experimental import multihost_utils

            payload = multihost_utils.broadcast_one_to_all(payload)
            replicated = True
        return put_host_payload(payload, self._empty_sharding, host_payloads_replicated=replicated)

    def _get_zero_dev(self, *, namespace: str, shape: tuple[int, ...], dtype: np.dtype) -> jax.Array:
        """Return a cached device zero array for ``(namespace, shape, dtype)``."""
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

    def _get_zero_dev_like(self, *, namespace: str, arr: np.ndarray) -> jax.Array:
        """Return a cached device zero array matching ``arr.shape`` and ``arr.dtype``."""
        return self._get_zero_dev(namespace=namespace, shape=tuple(arr.shape), dtype=arr.dtype)

    def _device_put_host_payload(
        self,
        host_payload: tuple,
        *,
        page_table_index: int = _PAYLOAD_PAGE_TABLE_INDEX,
        input_sharding_indices: tuple[int, ...] = (0, 1),
        already_broadcast: bool = False,
    ) -> tuple:
        """Transfer host leaves to device in one batch, reusing cached small slots and device leaves."""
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
            if idx != page_table_index and arr.nbytes <= _PAYLOAD_PUT_CACHE_LIMIT_BYTES:
                shape = tuple(int(dim) for dim in arr.shape)
                dtype = str(arr.dtype)
                key = arr.tobytes()
                cached = self._payload_put_cache.get(idx)
                if cached is not None and cached[0] == key and cached[1] == shape and cached[2] == dtype:
                    outputs[idx] = cached[3]
                    continue
                pending_cache_keys[idx] = (key, shape, dtype)
            put_indices.append(idx)
            # Snapshot reused scratch memory before async device_put.
            put_values.append(arr.copy() if isinstance(value, np.ndarray) else value)
            put_shardings.append(
                self._input_sharding if use_spmd_dp and idx in input_sharding_indices else self._empty_sharding
            )

        if put_values:
            put_replicated = True if already_broadcast else getattr(self, "host_payloads_replicated", None)
            put_results = put_host_payload(
                tuple(put_values),
                tuple(put_shardings),
                host_payloads_replicated=put_replicated,
            )
            for idx, value in zip(put_indices, put_results, strict=True):
                outputs[idx] = value
                cache_entry = pending_cache_keys.get(idx)
                if cache_entry is not None:
                    self._payload_put_cache[idx] = (*cache_entry, value)

        return tuple(outputs)

    def _broadcast_and_put(
        self,
        host_payload: tuple,
        *,
        page_table_index: int = _PAYLOAD_PAGE_TABLE_INDEX,
        input_sharding_indices: tuple[int, ...] = (0, 1),
    ) -> tuple[tuple, tuple, bool, float]:
        """Broadcast host leaves when needed and transfer them to device in one consolidated put."""
        start = time.time()
        broadcasted = False
        if host_payload_broadcast_needed(self.host_payloads_replicated):
            host_payload = self._broadcast_host_payload(host_payload)
            broadcasted = True
        device_payload = self._device_put_host_payload(
            host_payload,
            page_table_index=page_table_index,
            input_sharding_indices=input_sharding_indices,
            already_broadcast=broadcasted,
        )
        return device_payload, host_payload, broadcasted, time.time() - start

    @property
    def uses_slot_mapping(self) -> bool:
        """Whether this preparer uses v2-style slot mapping."""
        return self._use_slot_mapping

    @property
    def uses_request_distribution(self) -> bool:
        """Whether this preparer uses v3-style request distribution."""
        return self._use_request_distribution

    def _uses_spmd_dp(self) -> bool:
        """Whether rank-major DP model inputs are enabled."""
        return self._data_parallel_size > 1

    def _sync_staging_buffers(self) -> dict[str, np.ndarray]:
        """Return the synchronous staging arrays keyed by ``surgecore`` builder names."""
        buffers = {key: getattr(self, f"_{key}_cpu") for key in _STAGING_KEYS}
        if self._slot_mapping_cpu is not None:
            buffers["slot_mapping"] = self._slot_mapping_cpu
        return buffers

    def _host_payload_builder_config(self) -> dict[str, tp.Any]:
        """Static layout configuration shared by sync and async ``HostPayloadBuilder`` instances."""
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
        """Return ``(input_ids, positions, packed_qsl_seqlens, pages_tables, tail, buffers)``."""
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

    def _unpack_device_payload(
        self,
        device_payload: tuple,
        extra_metadata_fields: dict[str, tp.Any] | None = None,
    ) -> tuple[BatchMetadata, jax.Array, jax.Array, jax.Array]:
        """Unpack ``device_payload`` into ``(BatchMetadata, input_ids_buf, position_ids_buf, pages_tables_dev)``."""
        (
            input_ids_buf,
            position_ids_buf,
            packed_qsl_seqlens_dev,
            pages_tables_dev,
            packed_i32_padded_dev,
            packed_f32_padded_dev,
            packed_misc_i32_dev,
        ) = device_payload[:7]
        idx = 7
        dp_query_start_loc_dev = dp_request_distribution_dev = dp_context_lens_dev = dp_recurrent_state_indices_dev = (
            None
        )
        if self._uses_spmd_dp():
            dp_query_start_loc_dev, dp_request_distribution_dev, dp_context_lens_dev, dp_recurrent_state_indices_dev = (
                device_payload[idx : idx + 4]
            )
            idx += 4
        elif self._plain_recurrent_slots:
            dp_recurrent_state_indices_dev = device_payload[idx]
            idx += 1
        spec_recurrent_commit_dev = None
        if self._enable_spec_recurrent_commit:
            spec_recurrent_commit_dev = device_payload[idx]
            idx += 1
        slot_mapping_dev = num_kv_update_dev = None
        if self._use_slot_mapping:
            slot_mapping_dev, num_kv_update_dev = device_payload[idx : idx + 2]

        handoff_zeros = {
            f"input_token_handoff_{k}": self._get_zero_dev(namespace=f"input_token_handoff_{k}", shape=s, dtype=np.int32)
            for k, s in (
                ("positions", (self.max_num_reqs,)),
                ("ids", (self.max_num_reqs,)),
                ("count", ()),
                ("offset", ()),
            )
        }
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
            slot_mapping=slot_mapping_dev if self._use_slot_mapping else None,
            num_kv_update_slices=num_kv_update_dev if self._use_slot_mapping else None,
            spec_recurrent_commit=spec_recurrent_commit_dev,
            **handoff_zeros,
            **(extra_metadata_fields or {}),
        )
        return metadata, input_ids_buf, position_ids_buf, pages_tables_dev

    def _fill_step_inputs(
        self,
        builder: tp.Any,
        layout: tuple,
        fill_kwargs: dict[str, tp.Any],
    ) -> tuple[tuple, int, int, int]:
        """Run ``builder.build`` into staging buffers and assemble the host payload tuple."""
        num_tokens_static = int(fill_kwargs["num_tokens_static"])
        page_table_version = fill_kwargs["page_table_version"]
        page_table_cached = self._cached_pages_tables_dev is not None
        cpu_args = {k.removesuffix("_cpu"): fill_kwargs[k] for k in _BUILDER_CPU_KEYS}
        num_requests, padded_num_reqs, rows_to_copy, reuse_pages_tables, _total_pages = builder.build(
            num_tokens_static=num_tokens_static,
            padded_num_reqs_in=int(fill_kwargs["padded_num_reqs_in"]),
            page_table_version=None if page_table_version is None else int(page_table_version),
            cached_page_table_version=self._cached_page_table_version if page_table_cached else None,
            cached_rows_to_copy=self._cached_rows_to_copy,
            num_pages=int(getattr(self.metadata, "num_pages", 0) or 0),
            metadata_data_parallel_size=int(getattr(self.metadata, "data_parallel_size", 1) or 1),
            **cpu_args,
        )
        input_ids, positions, packed_qsl_seqlens, pages_tables, tail, buffers = layout
        dump_dir = get_batch_metadata_dump_dir()
        if dump_dir:
            self._dump_batch_metadata(
                dump_dir,
                buffers,
                num_requests=num_requests,
                num_tokens_static=num_tokens_static,
                num_computed_tokens_cpu=fill_kwargs["num_computed_tokens_cpu"],
                page_table_cpu=fill_kwargs["page_table_cpu"],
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
        """Write one slot of the ``batchmeta_{step % 8}.npz`` debug ring."""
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
        fill_kwargs: dict[str, tp.Any],
    ) -> RaggedPagesMetadata:
        """Build one cache group's :class:`RaggedPagesMetadata` via a single consolidated ``device_put``."""
        host_build_start = time.time()
        host_payload, _padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._builder, self._payload_layout, fill_kwargs
        )
        _, positions_cpu, packed_qsl_seqlens_cpu, _pages_tables_cpu, _tail, buffers = self._payload_layout
        use_dp = self._uses_spmd_dp()
        cap = min(int(self.metadata.get_max_num_seqs()), self.max_num_reqs)
        group_payload: list[object] = [
            buffers["dp_context_lens"].reshape(-1)[:cap] if use_dp else packed_qsl_seqlens_cpu[1, :cap],
            buffers["dp_query_start_loc"] if use_dp else packed_qsl_seqlens_cpu[0, : cap + 1],
            buffers["packed_misc_i32"][:1],
            buffers["dp_request_distribution"] if use_dp else buffers["packed_misc_i32"][2:5],
            host_payload[_PAYLOAD_PAGE_TABLE_INDEX],
        ]
        input_sharding_indices: tuple[int, ...] = ()
        positions_idx: int | None = None
        if not reuse_parent_positions:
            positions_idx = len(group_payload)
            group_payload.append(positions_cpu[: int(fill_kwargs["num_tokens_static"])])
            if use_dp:
                input_sharding_indices = (positions_idx,)
        slot_mapping_idx = num_kv_update_idx = None
        if self._use_slot_mapping:
            slot_mapping_idx = len(group_payload)
            group_payload.append(buffers["slot_mapping"])
            num_kv_update_idx = len(group_payload)
            group_payload.append(buffers["num_kv_update"])
        group_host_payload = tuple(group_payload)
        host_build_took = time.time() - host_build_start

        device_payload, _host_payload, _broadcasted, device_put_took = self._broadcast_and_put(
            group_host_payload,
            page_table_index=4,
            input_sharding_indices=input_sharding_indices,
        )

        context_lens_dev, query_start_loc_dev, num_seqs_dev, request_distribution_dev, pages_tables_dev = device_payload[
            :5
        ]
        self._update_page_table_cache(pages_tables_dev, fill_kwargs["page_table_version"], rows_to_copy)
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
            position_ids=parent_metadata.position_ids_buf if positions_idx is None else device_payload[positions_idx],
            request_distribution=request_distribution_dev,
            slot_mapping=None if slot_mapping_idx is None else device_payload[slot_mapping_idx],
            num_kv_update_slices=None if num_kv_update_idx is None else device_payload[num_kv_update_idx],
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
        fill_kwargs: dict[str, tp.Any],
    ) -> tuple:
        """Attach independently prepared per-pool :class:`RaggedPagesMetadata` in static group order."""
        validate_cache_group_inputs(self.cache_group_configs, cache_group_inputs)
        metadata, *rest = result
        stats = dict(self.last_prep_stats)
        groups = []
        row_count = int(fill_kwargs["token_ids_cpu"].shape[0])
        validate_cache_group_rows(cache_group_inputs, row_count)
        for index, (config, group) in enumerate(zip(self.cache_group_configs, cache_group_inputs, strict=True)):
            identity = group.window_identity
            if identity is None:
                rows = fill_kwargs.get("window_row_indices_cpu")
                identity = tuple(range(row_count)) if rows is None else tuple(int(row) for row in rows[:row_count])
                if len(identity) != row_count:
                    raise ValueError("Cache group window identity must identify every compact token window row")
            cached = self._cache_group_preparers.get(index)
            if cached is None:
                child = self._spawn_child_preparer(config)
                self._cache_group_preparers[index] = (identity, child)
            else:
                prev_identity, child = cached
                if prev_identity != identity:
                    child.invalidate_page_table_cache()
                    self._cache_group_preparers[index] = (identity, child)
            group_fill = dict(
                fill_kwargs,
                page_table_cpu=group.page_table_cpu,
                page_table_version=group.page_table_version,
            )
            reuse_parent_positions = group.num_computed_tokens_cpu is None
            if not reuse_parent_positions:
                group_fill["num_computed_tokens_cpu"] = group.num_computed_tokens_cpu
            group_meta = child._prepare_cache_group_metadata(
                parent_metadata=metadata,
                reuse_parent_positions=reuse_parent_positions,
                fill_kwargs=group_fill,
            )
            for key, value in child.last_prep_stats.items():
                stats[key] = stats.get(key, 0.0) + value
            groups.append(group_meta)
        metadata = metadata.replace(cache_groups=tuple(groups), layer_to_cache_group=self.layer_to_cache_group)
        self.last_prep_stats = stats
        return (metadata, *rest)

    def _put_optional_vlm_inputs(
        self,
        *,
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
    ) -> dict[str, tp.Any]:
        """Transfer optional VLM and per-token side inputs, using cached device zeros when masks are empty."""

        prefill_embeds_dev = prefill_embeds_mask_dev = None
        if prefill_embeds_cpu is not None:
            if prefill_embeds_mask_cpu is not None and bool(prefill_embeds_mask_cpu.any()):
                prefill_embeds_dev, prefill_embeds_mask_dev = self._put_extra_host_payload(
                    (prefill_embeds_cpu, prefill_embeds_mask_cpu)
                )
            else:
                prefill_embeds_dev = self._get_zero_dev_like(namespace="prefill_embeds", arr=prefill_embeds_cpu)
                prefill_embeds_mask_dev = (
                    self._get_zero_dev_like(namespace="prefill_embeds_mask", arr=prefill_embeds_mask_cpu)
                    if prefill_embeds_mask_cpu is not None
                    else self._get_zero_dev(
                        namespace="prefill_embeds_mask", shape=(prefill_embeds_cpu.shape[0],), dtype=np.bool_
                    )
                )

        has_visual = visual_pos_masks_cpu is not None and bool(visual_pos_masks_cpu.any())
        visual_pos_masks_dev = (
            None
            if visual_pos_masks_cpu is None
            else (
                self._put_extra_host_payload(visual_pos_masks_cpu)
                if has_visual
                else self._get_zero_dev_like(namespace="visual_pos_masks", arr=visual_pos_masks_cpu)
            )
        )
        deepstack_visual_embeds_dev = (
            None
            if deepstack_visual_embeds_cpu is None
            else (
                self._put_extra_host_payload(tuple(deepstack_visual_embeds_cpu))
                if has_visual
                else tuple(
                    self._get_zero_dev_like(namespace=f"deepstack_visual_embeds:{i}", arr=a)
                    for i, a in enumerate(deepstack_visual_embeds_cpu)
                )
            )
        )
        direct_fields = {
            name: (None if arr is None else self._put_extra_host_payload(arr))
            for name, arr in (
                ("mrope_position_ids", mrope_position_ids_cpu),
                ("pixel_values", pixel_values),
                ("image_grid_thw", image_grid_thw),
                ("pixel_values_videos", pixel_values_videos),
                ("video_grid_thw", video_grid_thw),
            )
        }
        model_side_inputs_dev = (
            dict(
                zip(
                    model_side_inputs_cpu.keys(),
                    self._put_extra_host_payload(tuple(model_side_inputs_cpu.values())),
                    strict=True,
                )
            )
            if model_side_inputs_cpu
            else None
        )
        return {
            **direct_fields,
            "prefill_embeds": prefill_embeds_dev,
            "prefill_embeds_mask": prefill_embeds_mask_dev,
            "visual_pos_masks": visual_pos_masks_dev,
            "deepstack_visual_embeds": deepstack_visual_embeds_dev,
            "model_side_inputs": model_side_inputs_dev,
        }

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
        mrope_position_ids_cpu: np.ndarray | None = None,
        prefill_embeds_cpu: np.ndarray | None = None,
        prefill_embeds_mask_cpu: np.ndarray | None = None,
        visual_pos_masks_cpu: np.ndarray | None = None,
        deepstack_visual_embeds_cpu: list[np.ndarray] | None = None,
        pixel_values: np.ndarray | None = None,
        image_grid_thw: np.ndarray | None = None,
        pixel_values_videos: np.ndarray | None = None,
        video_grid_thw: np.ndarray | None = None,
        model_side_inputs_cpu: dict[str, np.ndarray] | None = None,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
    ) -> tuple[BatchMetadata, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Build batch metadata on host and transfer to device in one consolidated ``device_put``."""
        validate_cache_group_inputs(self.cache_group_configs, cache_group_inputs)
        loc = locals()
        fill_kwargs = {k: loc[k] for k in _FILL_KEYS}

        host_build_start = time.time()
        host_payload, _padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._builder, self._payload_layout, fill_kwargs
        )
        host_build_took = time.time() - host_build_start

        device_payload, host_payload, broadcasted, device_put_took = self._broadcast_and_put(host_payload)

        extra_put_start = time.time()
        vlm_fields = self._put_optional_vlm_inputs(**{k: loc[k] for k in _VLM_KEYS})
        extra_put_took = time.time() - extra_put_start

        metadata, input_ids_buf, position_ids_buf, pages_tables_dev = self._unpack_device_payload(
            device_payload, vlm_fields
        )
        self._update_page_table_cache(pages_tables_dev, page_table_version, rows_to_copy)
        self.last_prep_stats = {
            "prep_host_time": float(host_build_took),
            "prep_put_time": float(device_put_took),
            "prep_extra_put_time": float(extra_put_took),
        }
        self.last_logits_indices_cpu = self._sync_broadcast_logits(host_payload, self._logits_indices_cpu, broadcasted)
        result = (
            metadata,
            input_ids_buf,
            position_ids_buf,
            self._scheduled_full_placeholder_dev,
            self._active_mask_full_placeholder_dev,
        )
        return self._prepare_cache_groups(result, cache_group_inputs, fill_kwargs) if cache_group_inputs else result

    def _ensure_async_buffers(self) -> None:
        """Lazily allocate the async double-buffer staging set on first ``start_async_prep``."""
        if self._async_buffers_ready:
            return
        n = self.max_num_reqs
        staging = self._allocate_staging_set("_async_")
        for name in ("num_computed_tokens", "scheduled_full", "top_k"):
            setattr(self, f"_async_{name}_cpu", np.zeros((n,), dtype=np.int32))
        for name in ("temperature", "top_p", "min_p", "frequency_penalties", "presence_penalties"):
            setattr(self, f"_async_{name}_cpu", np.zeros((n,), dtype=np.float32))
        self._async_active_mask_full_cpu = np.zeros((n,), dtype=bool)
        self._async_page_table_cpu = np.zeros((n, self._max_pages_per_req), dtype=np.int32)
        self._async_repetition_penalties_cpu = np.ones((n,), dtype=np.float32)
        self._async_window_row_indices_cpu = np.arange(n, dtype=np.int32)
        self._async_recurrent_slot_indices_cpu = np.arange(n, dtype=np.int32)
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
        """Snapshot host inputs and initiate an asynchronous double-buffered device transfer."""
        if self._pending_transfer is not None:
            raise RuntimeError("Async prep already in-flight; call get_async_prep_result() before starting another.")
        validate_cache_group_inputs(self.cache_group_configs, cache_group_inputs)
        loc = locals()
        raw_inputs = {k: loc[k] for k in _FILL_KEYS}

        if cache_group_inputs:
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
            async_preparer = getattr(self, "_async_group_preparer", None)
            if async_preparer is None:
                async_preparer = self._spawn_child_preparer(
                    self.metadata,
                    cache_group_configs=self.cache_group_configs,
                    layer_to_cache_group=self.layer_to_cache_group,
                )
                self._async_group_preparer = async_preparer
            self._pending_group_result = async_preparer.prepare_batch_metadata(
                input_ids_buf=input_ids_buf,
                position_ids_buf=position_ids_buf,
                cache_group_inputs=snapshot,
                **raw_inputs,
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
        async_fill = dict(raw_inputs)
        for name in _ASYNC_COPY_FIELDS:
            dst = getattr(self, f"_async_{name}_cpu")
            np.copyto(dst, raw_inputs[f"{name}_cpu"])
            async_fill[f"{name}_cpu"] = dst
        if window_row_indices_cpu is None:
            self._async_window_row_indices_cpu[:] = np.arange(self.max_num_reqs, dtype=np.int32)
        else:
            np.copyto(self._async_window_row_indices_cpu, window_row_indices_cpu)
        if recurrent_slot_indices_cpu is None:
            self._async_recurrent_slot_indices_cpu[:] = self._async_window_row_indices_cpu
        else:
            np.copyto(self._async_recurrent_slot_indices_cpu, recurrent_slot_indices_cpu)
        async_fill["window_row_indices_cpu"] = self._async_window_row_indices_cpu
        async_fill["recurrent_slot_indices_cpu"] = self._async_recurrent_slot_indices_cpu

        host_build_start = time.time()
        host_payload, padded_num_reqs, _num_requests, rows_to_copy = self._fill_step_inputs(
            self._async_builder, self._async_payload_layout, async_fill
        )
        host_build_took = time.time() - host_build_start

        self._pending_transfer, host_payload, async_broadcast, device_put_took = self._broadcast_and_put(host_payload)
        async_logits_indices_cpu = self._sync_broadcast_logits(
            host_payload, self._async_logits_indices_cpu, async_broadcast
        )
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
    ) -> tuple[tuple[BatchMetadata, jax.Array, jax.Array, jax.Array, jax.Array], dict] | None:
        """Complete a pending async prep and return ``((metadata, ...), timings)``, or ``None``."""
        if self._pending_transfer is None:
            return None
        if self._pending_group_result is not None:
            result = self._pending_group_result
            timings = self._pending_transfer_metadata or {}
            async_preparer = getattr(self, "_async_group_preparer", None)
            if async_preparer is not None:
                self.last_logits_indices_cpu = getattr(async_preparer, "last_logits_indices_cpu", None)
            self._pending_group_result = None
            self._pending_transfer = None
            self._pending_transfer_metadata = None
            return result, timings

        transfer_meta = self._pending_transfer_metadata or {}
        metadata, input_ids_buf, position_ids_buf, pages_tables_dev = self._unpack_device_payload(self._pending_transfer)
        try:
            self._update_page_table_cache(
                pages_tables_dev, transfer_meta.get("page_table_version"), transfer_meta.get("rows_to_copy")
            )
        except Exception:
            pass
        self.last_prep_stats = {
            "prep_host_time": float(transfer_meta.get("host_build_time") or 0.0),
            "prep_put_time": float(transfer_meta.get("device_put_time") or 0.0),
            "prep_extra_put_time": 0.0,
        }
        self.last_logits_indices_cpu = transfer_meta.get("logits_indices_cpu", self._async_logits_indices_cpu)
        self._pending_transfer = self._pending_transfer_metadata = None
        result = (
            metadata,
            input_ids_buf,
            position_ids_buf,
            self._scheduled_full_placeholder_dev,
            self._active_mask_full_placeholder_dev,
        )
        return result, transfer_meta

    @staticmethod
    def _apply_device_token_handoff(
        batch_metadata: BatchMetadata,
        handoff: DeviceInputTokenHandoff,
    ) -> BatchMetadata:
        """Attach a device-resident PP sampled-token handoff to ``batch_metadata``."""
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
        """Rewrite optimistic step ``N+1`` verify windows on device from step ``N``'s outputs.

        Returns:
            ``(corrected_metadata, delta)`` where ``delta`` is ``int32[max_num_reqs]`` (``d - a``).
        """
        groups = tuple(batch_metadata.cache_groups)
        if self._use_slot_mapping or any(group.slot_mapping is not None for group in groups):
            raise ValueError("Speculative window handoff needs request-distribution (v3) metadata, not a slot mapping.")
        if self._uses_spmd_dp():
            raise ValueError("Speculative window handoff does not serve rank-major SPMD DP batches.")
        sources = handoff.sources
        if not isinstance(sources, jax.Array):
            sources = self._put_extra_host_payload(np.asarray(sources, dtype=np.int32))
        last_token, accepted, drafts = (
            jax.device_put(x, self._empty_sharding) for x in (handoff.last_token, handoff.accepted, handoff.drafts)
        )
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
    """Device half of :meth:`BatchMetadataPreparer.apply_spec_window_handoff`."""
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
