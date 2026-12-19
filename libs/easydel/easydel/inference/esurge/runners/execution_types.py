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

"""Typed PyTree structures for eSurge execution-manager step functions.

Uses dense packed arrays (``packed_qsl_seqlens``, ``packed_i32_padded``,
``packed_f32_padded``, ``packed_misc_i32``) to minimize host-to-device transfer
leaves, exposing logical fields through unpacking properties.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from eformer.pytree import auto_pytree, field

from easydel.caching import HybridCache, RaggedPagesCache, RaggedPagesMetadata, UnifiedAttentionCache


@dataclass(frozen=True)
class CacheGroupInputs:
    """Host inputs for one independently allocated KV pool, in compact window-row order.

    ``page_table_version`` belongs to this pool; ``window_identity`` distinguishes
    packed windows at the same allocator version; ``num_computed_tokens_cpu`` supplies
    optional cache-local progress for rebased sliding windows.
    """

    page_table_cpu: np.ndarray
    page_table_version: int | None = None
    window_identity: tuple[int, ...] | None = None
    num_computed_tokens_cpu: np.ndarray | None = None

    def for_rows(self, rows: np.ndarray) -> CacheGroupInputs:
        """Window every group leaf together for a packed window or PP microbatch."""
        rows = np.asarray(rows, dtype=np.int32)
        identity = self.window_identity
        return CacheGroupInputs(
            page_table_cpu=self.page_table_cpu[rows],
            page_table_version=self.page_table_version,
            window_identity=tuple(int(identity[row]) if identity is not None else int(row) for row in rows),
            num_computed_tokens_cpu=(
                None if self.num_computed_tokens_cpu is None else self.num_computed_tokens_cpu[rows]
            ),
        )


@auto_pytree(frozen=True)
class MinimalDeviceState:
    """Minimal frozen device state updated during sampling (``token_ids``, ``num_tokens``)."""

    token_ids: jax.Array
    num_tokens: jax.Array


@auto_pytree(frozen=True)
class BatchMetadata:
    """Precomputed packed batch layout tensors for v2, v3, and unified attention kernels."""

    # [2, max_num_reqs+1]: (query_start_loc, seq_lens_padded)
    packed_qsl_seqlens: jax.Array
    # [3, padded_num_reqs]: (scheduled, logits_indices, top_k)
    packed_i32_padded: jax.Array
    # [6, padded_num_reqs]: (temperature, top_p, min_p, freq_pen, pres_pen, rep_pen)
    packed_f32_padded: jax.Array
    # [5]: (num_requests, padded_num_reqs, request_distribution[0:3])
    packed_misc_i32: jax.Array
    pages_tables: jax.Array
    input_ids_buf: jax.Array
    position_ids_buf: jax.Array
    dp_query_start_loc: jax.Array | None = None
    dp_request_distribution: jax.Array | None = None
    dp_context_lens: jax.Array | None = None
    dp_recurrent_state_indices: jax.Array | None = None
    input_token_handoff_positions: jax.Array | None = None
    input_token_handoff_ids: jax.Array | None = None
    input_token_handoff_count: jax.Array | None = None
    input_token_handoff_offset: jax.Array | None = None

    num_tokens: jax.Array | None = None
    slot_mapping: jax.Array | None = None
    num_kv_update_slices: jax.Array | None = None

    # Vision-language model data and prefill helpers
    pixel_values: jax.Array | None = None
    image_grid_thw: jax.Array | None = None
    pixel_values_videos: jax.Array | None = None
    video_grid_thw: jax.Array | None = None
    mrope_position_ids: jax.Array | None = None
    prefill_embeds: jax.Array | None = None
    prefill_embeds_mask: jax.Array | None = None
    visual_pos_masks: jax.Array | None = None
    deepstack_visual_embeds: tuple[jax.Array, ...] | None = None
    model_side_inputs: dict[str, jax.Array] | None = None
    spec_recurrent_commit: jax.Array | None = None

    cache_groups: tuple[RaggedPagesMetadata, ...] = field(pytree_node=True, default=())
    layer_to_cache_group: tuple[int, ...] = field(pytree_node=False, default=())

    @property
    def model_input_ids(self) -> jax.Array:
        """Input token IDs with any device-resident PP sampled-token handoff applied."""
        if (
            self.input_token_handoff_positions is None
            or self.input_token_handoff_ids is None
            or self.input_token_handoff_count is None
            or self.input_token_handoff_offset is None
        ):
            return self.input_ids_buf

        buf_len = int(self.input_ids_buf.shape[0])
        handoff_slots = jnp.arange(self.input_token_handoff_positions.shape[0], dtype=jnp.int32)
        offset = jnp.asarray(self.input_token_handoff_offset, dtype=jnp.int32).reshape(())
        count = jnp.asarray(self.input_token_handoff_count, dtype=jnp.int32).reshape(())
        live = (handoff_slots >= offset) & (handoff_slots < (offset + count))
        handoff_positions = self.input_token_handoff_positions - offset
        valid_pos = live & (handoff_positions >= 0) & (handoff_positions < buf_len)
        target_positions = jnp.where(valid_pos, handoff_positions, buf_len)
        input_ids_buf = jnp.asarray(self.input_ids_buf)
        handoff_ids = jnp.asarray(self.input_token_handoff_ids, dtype=input_ids_buf.dtype)
        if hasattr(input_ids_buf, "at"):
            return input_ids_buf.at[target_positions].set(handoff_ids, mode="drop")
        out = input_ids_buf.copy()
        out[handoff_positions[valid_pos]] = handoff_ids[valid_pos]
        return out

    @property
    def query_start_loc(self) -> jax.Array:
        """Cumulative query start offsets ``[max_num_reqs+1]``."""
        return self.packed_qsl_seqlens[0]

    @property
    def seq_lens(self) -> jax.Array:
        """Current sequence lengths per request ``[max_num_reqs]``."""
        return self.packed_qsl_seqlens[1, :-1]

    @property
    def scheduled(self) -> jax.Array:
        """Scheduled token counts per request ``[padded_num_reqs]``."""
        return self.packed_i32_padded[0]

    @property
    def logits_indices(self) -> jax.Array:
        """Last-token extraction indices per request ``[padded_num_reqs]``."""
        return self.packed_i32_padded[1]

    @property
    def top_k(self) -> jax.Array:
        """Top-k sampling thresholds ``[padded_num_reqs]``."""
        return self.packed_i32_padded[2]

    @property
    def temperature(self) -> jax.Array:
        """Sampling temperatures ``[padded_num_reqs]``."""
        return self.packed_f32_padded[0]

    @property
    def top_p(self) -> jax.Array:
        """Nucleus top-p thresholds ``[padded_num_reqs]``."""
        return self.packed_f32_padded[1]

    @property
    def min_p(self) -> jax.Array:
        """Min-p sampling thresholds ``[padded_num_reqs]``."""
        return self.packed_f32_padded[2]

    @property
    def frequency_penalties(self) -> jax.Array:
        """Frequency penalty coefficients ``[padded_num_reqs]``."""
        return self.packed_f32_padded[3]

    @property
    def presence_penalties(self) -> jax.Array:
        """Presence penalty coefficients ``[padded_num_reqs]``."""
        return self.packed_f32_padded[4]

    @property
    def repetition_penalties(self) -> jax.Array:
        """Repetition penalty factors ``[padded_num_reqs]``."""
        return self.packed_f32_padded[5]

    @property
    def num_requests(self) -> jax.Array:
        """Scalar count of active (unpadded) requests."""
        return self.packed_misc_i32[0]

    @property
    def padded_num_reqs(self) -> jax.Array:
        """Scalar padded request count."""
        return self.packed_misc_i32[1]

    @property
    def request_distribution(self) -> jax.Array:
        """Ragged v3 request distribution triple ``[decode_end, prefill_end, total]``."""
        return self.packed_misc_i32[2:5]

    @property
    def rank_request_distribution(self) -> jax.Array:
        """Rank-local request distributions when rank-major DP is active."""
        return self.dp_request_distribution if self.dp_request_distribution is not None else self.request_distribution

    @property
    def rank_query_start_loc(self) -> jax.Array:
        """Rank-local query start offsets when rank-major DP is active."""
        return self.dp_query_start_loc if self.dp_query_start_loc is not None else self.query_start_loc

    @property
    def rank_context_lens(self) -> jax.Array:
        """Context lengths aligned with rank-major DP page tables."""
        return self.dp_context_lens.reshape(-1) if self.dp_context_lens is not None else self.seq_lens

    @property
    def rank_recurrent_state_indices(self) -> jax.Array | None:
        """Physical recurrent-state slots aligned with rank-local request rows."""
        return self.dp_recurrent_state_indices


@auto_pytree(frozen=True)
class BackboneOutputs:
    """Outputs from the transformer backbone forward pass (without ``lm_head``)."""

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    hidden_states: jax.Array


@auto_pytree(frozen=True)
class ModelStepOutputs:
    """Outputs from a model forward step (cache, hidden states, logits, optional greedy tokens)."""

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    hidden_states: jax.Array
    logits: jax.Array
    greedy_tokens: jax.Array | None = None


_STATUS_REQ_FIELDS = ("scheduled_full", "req_num_tokens_full", "active_mask_full", "rng_key")
_STATUS_META_FIELDS = (
    "scheduled",
    "query_start_loc",
    "seq_lens",
    "pages_tables",
    "padded_num_reqs",
    "request_distribution",
    "logits_indices",
    "input_ids_buf",
    "position_ids_buf",
    "num_requests",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
)
_STATUS_OPT_META_FIELDS = ("slot_mapping", "num_kv_update_slices")
_STATUS_VLM_FIELDS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "spec_recurrent_commit",
)


@auto_pytree(frozen=True)
class StepFunctionInputs:
    """Consolidated device-resident PyTree inputs for fused step execution."""

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    scheduled_full: jax.Array  # [max_num_reqs] int32
    req_num_tokens_full: jax.Array  # [max_num_reqs] int32
    active_mask_full: jax.Array  # [max_num_reqs] bool
    rng_key: jax.Array
    batch_metadata: BatchMetadata

    def print_status(self) -> None:
        """Print shapes of all fields for debugging compilation or input layouts."""
        lines = ["StepFunctionInputs Status", "\nPaged KV Cache:"]
        last_view = self.kv_pages.views[-1]
        if hasattr(last_view, "kv_pages"):
            lines.append(f"  kv_pages:        {len(self.kv_pages.views)}x{last_view.kv_pages.shape}")
        elif hasattr(last_view, "key_cache") and hasattr(last_view, "value_cache"):
            lines.append(f"  key_cache:       {len(self.kv_pages.views)}x{last_view.key_cache.shape}")
            lines.append(f"  value_cache:     {len(self.kv_pages.views)}x{last_view.value_cache.shape}")
        else:
            lines.append(f"  views:           {len(self.kv_pages.views)}x{type(last_view)}")
        lines.append("\nRequest Arrays:")
        for name in _STATUS_REQ_FIELDS:
            lines.append(f"  {name + ':':<21}{getattr(self, name).shape}")
        lines.append("\nBatchMetadata:")
        bm = self.batch_metadata
        for name in _STATUS_META_FIELDS:
            lines.append(f"  {name + ':':<22}{getattr(bm, name).shape}")
        for name in _STATUS_OPT_META_FIELDS:
            val = getattr(bm, name)
            if val is not None:
                lines.append(f"  {name + ':':<22}{val.shape}")
        for name in _STATUS_VLM_FIELDS:
            val = getattr(bm, name)
            if val is not None:
                if name == "pixel_values":
                    lines.append("\nVision-Language Model Data:")
                lines.append(f"  {name + ':':<22}{val.shape}")
        print("\n".join(lines))
