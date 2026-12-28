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

"""Typed PyTree structures for execution manager step functions.

This module defines strongly-typed input and output structures for the
execution manager's step function, consolidating long parameter lists into
clean PyTree-compatible structures that support automatic sharding and
enable better type safety.

The structures in this module are designed to be:
    - Immutable (frozen) for JIT compatibility and safety
    - PyTree-compatible for automatic JAX transformations
    - Memory-efficient through packed arrays to reduce transfer overhead
    - Self-documenting with comprehensive attribute descriptions

Key structures:
    MinimalDeviceState: Minimal state for sampler updates (token_ids, num_tokens).
    BatchMetadata: Precomputed batch layout tensors with packed storage.
    ModelStepOutputs: Pure model forward pass outputs (cache, hidden, logits).
    StepFunctionInputs: Consolidated inputs for fused step execution.

Architecture Notes:
    The module uses array packing to minimize host-device transfer overhead.
    Instead of many small arrays (high latency), related values are packed
    into dense 2D arrays:

    - packed_qsl_seqlens: [2, max_num_reqs+1] for query_start_loc and seq_lens
    - packed_i32_padded: [3, padded_num_reqs] for scheduled, logits_indices, top_k
    - packed_f32_padded: [6, padded_num_reqs] for temperature, top_p, min_p,
      frequency_penalty, presence_penalty, repetition_penalty
    - packed_misc_i32: [5] for num_requests, padded_num_reqs, request_distribution

    Properties provide unpacking for convenient access while maintaining
    transfer efficiency.

Example:
    >>> # Create step inputs
    >>> inputs = StepFunctionInputs(
    ...     kv_pages=cache,
    ...     scheduled_full=scheduled,
    ...     req_num_tokens_full=req_tokens,
    ...     active_mask_full=active_mask,
    ...     rng_key=rng_key,
    ...     batch_metadata=batch_metadata,
    ... )
    >>>
    >>> # Execute step and unpack outputs
    >>> outputs = step_fn(inputs)
    >>> new_tokens = outputs.out_tokens
    >>> updated_cache = outputs.kv_pages
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from eformer.pytree import auto_pytree, field

from easydel.caching import HybridCache, RaggedPagesCache, RaggedPagesMetadata, UnifiedAttentionCache

if typing.TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class CacheGroupInputs:
    """Host inputs for one independently allocated KV pool, in compact window-row order.

    ``page_table_version`` belongs to this pool, not to the legacy/FULL table.
    ``window_identity`` additionally distinguishes packed windows at the same allocator
    version. ``num_computed_tokens_cpu`` optionally supplies cache-local progress for
    rebased sliding windows; it never changes the model's absolute token positions.
    Configurations and the static layer mapping are supplied to ExecutionManager.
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
    """Minimal device state for sampler updates only.

    This structure contains only the fields that must be updated on device
    during the sampling phase of token generation. By keeping this minimal,
    we reduce host-device transfer overhead and maintain most metadata as
    CPU-resident NumPy arrays in the SequenceBuffer.

    The MinimalDeviceState is designed to be part of the step function's
    input/output PyTree, enabling efficient JAX transformations while
    minimizing the data that needs to cross the host-device boundary.

    Attributes:
        token_ids (jax.Array): Token IDs buffer with shape [max_num_reqs, max_model_len].
            Contains all tokens (prompt + generated) for each request. Updated
            by the sampler to append newly generated tokens.
        num_tokens (jax.Array): Total token count per request with shape [max_num_reqs].
            Tracks the current sequence length for each request, incremented
            after successful token generation.

    Note:
        This class is frozen (immutable) for JIT safety. Updates create new
        instances rather than modifying in place.

    Example:
        >>> state = MinimalDeviceState(
        ...     token_ids=jnp.zeros((32, 2048), dtype=jnp.int32),
        ...     num_tokens=jnp.zeros((32,), dtype=jnp.int32),
        ... )
    """

    token_ids: jax.Array
    num_tokens: jax.Array


@dataclass(frozen=True)
class StepI32GroupSlice:
    """16-byte-aligned slice offsets of one cache group inside :attr:`BatchMetadata.packed_step_i32`.

    Every offset is in ``int32`` elements and is guaranteed to be a multiple of 4
    (16 bytes). Shapes are static compile-time metadata so slices fold into XLA
    consumers with zero runtime overhead.
    """

    ctx_off: int
    ctx_len: int
    qsl_off: int
    qsl_shape: tuple[int, ...]
    nseq_off: int
    rdist_off: int
    rdist_shape: tuple[int, ...]
    pos_off: int = -1


def _align4(n: int) -> int:
    """Round an ``int32`` element count up to a multiple of 4 (16-byte alignment)."""
    return (int(n) + 3) & ~3


@dataclass(frozen=True)
class StepI32SlabLayout:
    """Static 16-byte-aligned layout of :attr:`BatchMetadata.packed_step_i32`.

    Packs all per-step ``int32`` metadata vectors into one contiguous 1D ``int32``
    buffer so the host performs a single H2D transfer per step and PJRT tracks a
    single metadata leaf instead of 7-20 separate arrays. Every slice offset is
    aligned to 4 ``int32`` elements (16 bytes).
    """

    num_tokens: int
    max_num_reqs: int
    includes_tokens: bool
    ids_off: int
    pos_off: int
    qsl_off: int
    seq_off: int
    sched_off: int
    logits_off: int
    topk_off: int
    misc_off: int
    rdist_off: int
    dp_qsl_off: int
    dp_qsl_shape: tuple[int, int]
    dp_rdist_off: int
    dp_rdist_shape: tuple[int, int]
    dp_ctx_off: int
    dp_ctx_shape: tuple[int, int]
    rslot_off: int
    rslot_shape: tuple[int, int]
    scom0_off: int
    scom1_off: int
    groups: tuple[StepI32GroupSlice, ...]
    total_len: int

    @classmethod
    def build(
        cls,
        *,
        num_tokens: int,
        max_num_reqs: int,
        includes_tokens: bool,
        dp_size: int = 1,
        dp_query_rows: int = 1,
        dp_rows_per_rank: int = 1,
        has_recurrent_slots: bool = False,
        enable_spec_recurrent_commit: bool = False,
        group_caps: tuple[int, ...] = (),
    ) -> StepI32SlabLayout:
        """Build a 16-byte-aligned slab layout for a fixed bucket configuration."""
        cursor = 0

        def alloc(count: int) -> int:
            nonlocal cursor
            off = cursor
            cursor += _align4(count)
            return off

        t = int(num_tokens)
        r = int(max_num_reqs)
        dp = max(1, int(dp_size))
        use_dp = dp > 1

        if includes_tokens:
            ids_off = alloc(t)
            pos_off = alloc(t)
        else:
            ids_off = -1
            pos_off = -1

        qsl_off = alloc(r + 1)
        seq_off = alloc(r)
        sched_off = alloc(r)
        logits_off = alloc(r)
        topk_off = alloc(r)
        misc_off = alloc(2)
        rdist_off = alloc(3)

        if use_dp:
            dp_qsl_shape = (dp, int(dp_query_rows))
            dp_rdist_shape = (dp, 3)
            dp_ctx_shape = (dp, int(dp_rows_per_rank))
            dp_qsl_off = alloc(dp_qsl_shape[0] * dp_qsl_shape[1])
            dp_rdist_off = alloc(dp_rdist_shape[0] * dp_rdist_shape[1])
            dp_ctx_off = alloc(dp_ctx_shape[0] * dp_ctx_shape[1])
        else:
            dp_qsl_shape = (0, 0)
            dp_rdist_shape = (0, 0)
            dp_ctx_shape = (0, 0)
            dp_qsl_off = -1
            dp_rdist_off = -1
            dp_ctx_off = -1

        if use_dp or has_recurrent_slots:
            rslot_shape = (dp, int(dp_rows_per_rank))
            rslot_off = alloc(rslot_shape[0] * rslot_shape[1])
        else:
            rslot_shape = (0, 0)
            rslot_off = -1

        if enable_spec_recurrent_commit:
            scom0_off = alloc(r)
            scom1_off = alloc(r)
        else:
            scom0_off = -1
            scom1_off = -1

        group_slices: list[StepI32GroupSlice] = []
        for cap in group_caps:
            cap_i = int(cap)
            g_ctx_off = alloc(cap_i)
            if use_dp:
                g_qsl_shape: tuple[int, ...] = (dp, int(dp_query_rows))
                g_rdist_shape: tuple[int, ...] = (dp, 3)
                g_qsl_off = alloc(dp * int(dp_query_rows))
                g_nseq_off = alloc(1)
                g_rdist_off = alloc(dp * 3)
                g_pos_off = -1
            else:
                g_qsl_shape = (cap_i + 1,)
                g_rdist_shape = (3,)
                g_qsl_off = alloc(cap_i + 1)
                g_nseq_off = alloc(1)
                g_rdist_off = alloc(3)
                g_pos_off = alloc(t) if includes_tokens else -1
            group_slices.append(
                StepI32GroupSlice(
                    ctx_off=g_ctx_off,
                    ctx_len=cap_i,
                    qsl_off=g_qsl_off,
                    qsl_shape=g_qsl_shape,
                    nseq_off=g_nseq_off,
                    rdist_off=g_rdist_off,
                    rdist_shape=g_rdist_shape,
                    pos_off=g_pos_off,
                )
            )

        return cls(
            num_tokens=t if includes_tokens else 0,
            max_num_reqs=r,
            includes_tokens=bool(includes_tokens),
            ids_off=ids_off,
            pos_off=pos_off,
            qsl_off=qsl_off,
            seq_off=seq_off,
            sched_off=sched_off,
            logits_off=logits_off,
            topk_off=topk_off,
            misc_off=misc_off,
            rdist_off=rdist_off,
            dp_qsl_off=dp_qsl_off,
            dp_qsl_shape=dp_qsl_shape,
            dp_rdist_off=dp_rdist_off,
            dp_rdist_shape=dp_rdist_shape,
            dp_ctx_off=dp_ctx_off,
            dp_ctx_shape=dp_ctx_shape,
            rslot_off=rslot_off,
            rslot_shape=rslot_shape,
            scom0_off=scom0_off,
            scom1_off=scom1_off,
            groups=tuple(group_slices),
            total_len=cursor,
        )


@auto_pytree(frozen=True)
class BatchMetadata:
    """Precomputed tensors describing the current batch layout.

    This metadata supports both v2 and v3 attention kernels:
    - v2: Uses slot_mapping and num_kv_update_slices for KV cache updates
    - v3: Uses request_distribution for optimized ragged attention

    Performance note:
        This structure is part of the step-function input PyTree. To keep host→device
        transfer overhead low, several small vectors/scalars are packed into a few
        dense arrays (rather than many independent leaves). Public attributes like
        `scheduled`, `seq_lens`, etc. are exposed as properties backed by those
        packed arrays.

    Vision-language model support:
    - pixel_values: Image pixel values for VLMs [batch, seq, channels]
    - image_grid_thw: Grid shape (T, H, W) for each image
    - pixel_values_videos: Video pixel values for VLMs
    - video_grid_thw: Grid shape (T, H, W) for each video
    """

    # Packed int32: [2, max_num_reqs+1] => (query_start_loc, seq_lens_padded)
    packed_qsl_seqlens: jax.Array | None = None

    # Packed per-request parameters (padded to batch bucket):
    # - int32: [3, padded_num_reqs] => (scheduled, logits_indices, top_k)
    # - float32: [6, padded_num_reqs] => (
    #       temperature, top_p, min_p,
    #       frequency_penalty, presence_penalty, repetition_penalty
    #   )
    packed_i32_padded: jax.Array | None = None
    packed_f32_padded: jax.Array | None = None

    # Packed int32: [5] => (num_requests, padded_num_reqs, request_distribution[0:3])
    packed_misc_i32: jax.Array | None = None
    pages_tables: jax.Array | None = None
    input_ids_buf: jax.Array | None = None
    position_ids_buf: jax.Array | None = None
    # Optional consolidated 16-byte-aligned 1D int32 slab holding all per-step int32
    # metadata (and on non-DP, input_ids + positions + cache-group int32s) in one H2D put.
    packed_step_i32: jax.Array | None = None
    step_i32_layout: StepI32SlabLayout | None = field(pytree_node=False, default=None)
    # Optional int32[dp, rows_per_dp+1] rank-local query starts for rank-major DP batches.
    dp_query_start_loc: jax.Array | None = None
    # Optional int32[dp, 3] per-rank request distributions for rank-major DP model batches.
    dp_request_distribution: jax.Array | None = None
    # Optional int32[dp, rows_per_dp] rank-major context lengths for model metadata.
    dp_context_lens: jax.Array | None = None
    # Optional int32[dp, rows_per_dp] physical recurrent-state slots per rank-local request row.
    dp_recurrent_state_indices: jax.Array | None = None
    input_token_handoff_positions: jax.Array | None = None
    input_token_handoff_ids: jax.Array | None = None
    input_token_handoff_count: jax.Array | None = None
    input_token_handoff_offset: jax.Array | None = None

    # Total number of tokens in the batch (used by hybrid mode)
    num_tokens: jax.Array | None = None

    # v2-specific fields (optional, only populated when version="v2")
    slot_mapping: jax.Array | None = None
    num_kv_update_slices: jax.Array | None = None

    # Vision-language model data (None for text-only requests)
    pixel_values: jax.Array | None = None
    image_grid_thw: jax.Array | None = None
    pixel_values_videos: jax.Array | None = None
    video_grid_thw: jax.Array | None = None

    # VLM prefill helpers (kept explicit to avoid JIT-incompatible model codepaths)
    # - mrope_position_ids: 3D RoPE indices for mRoPE-style models [3, num_tokens]
    # - prefill_embeds: Optional per-token embedding overrides [num_tokens, hidden]
    # - prefill_embeds_mask: Mask selecting which rows in `prefill_embeds` to use [num_tokens]
    mrope_position_ids: jax.Array | None = None
    prefill_embeds: jax.Array | None = None
    prefill_embeds_mask: jax.Array | None = None

    # DeepStack-style visual injection (optional, model-specific)
    visual_pos_masks: jax.Array | None = None
    deepstack_visual_embeds: tuple[jax.Array, ...] | None = None

    # Model-declared per-token side inputs ``{name: [num_tokens, *per_token_shape]}`` (None unless the model declares
    # ``esurge_side_input_specs``; see ``multimodal/side_inputs.py``). Passed to the forward as ``[1, T, ...]`` kwargs.
    model_side_inputs: dict[str, jax.Array] | None = None

    spec_recurrent_commit: jax.Array | None = None

    # Complete group payloads travel as dynamic PyTree leaves; the layer mapping
    # is static so all compiled forward variants dispatch identically.
    cache_groups: tuple[RaggedPagesMetadata, ...] = field(pytree_node=True, default=())
    layer_to_cache_group: tuple[int, ...] = field(pytree_node=False, default=())

    @property
    def num_token_slots(self) -> int:
        """Static token-bucket width without touching device arrays."""
        if self.step_i32_layout is not None and self.step_i32_layout.includes_tokens:
            return int(self.step_i32_layout.num_tokens)
        return int(self.input_ids_buf.shape[-1])

    @property
    def effective_input_ids(self) -> jax.Array:
        """Input token IDs ``[num_tokens]``, sliced from :attr:`packed_step_i32` when packed."""
        if (
            self.packed_step_i32 is not None
            and self.step_i32_layout is not None
            and self.step_i32_layout.includes_tokens
        ):
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.ids_off : layout.ids_off + layout.num_tokens]
        return self.input_ids_buf

    @property
    def effective_position_ids(self) -> jax.Array:
        """Position IDs ``[num_tokens]``, sliced from :attr:`packed_step_i32` when packed."""
        if (
            self.packed_step_i32 is not None
            and self.step_i32_layout is not None
            and self.step_i32_layout.includes_tokens
        ):
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.pos_off : layout.pos_off + layout.num_tokens]
        return self.position_ids_buf

    @property
    def model_input_ids(self) -> jax.Array:
        """Get input ids with any device-resident PP sampled-token handoff applied.

        Pipeline decode has a one-token loop-carried dependency: the token
        sampled by the final pipeline stage on step N is the next input consumed
        by stage 0 on step N+1. The host-prepared ``input_ids_buf`` may still
        contain scheduler placeholders at those positions. When the optional
        handoff buffers are present, this property resolves those placeholders
        inside the compiled model step by selecting replacement ids from the
        fixed-size handoff arrays.

        The handoff arrays are padded to a stable shape;
        ``input_token_handoff_count`` marks the live span length and
        ``input_token_handoff_offset`` selects that span inside the padded
        arrays. The offset is what lets PP microbatches reuse the full-window
        sampled-token handoff directly instead of constructing a new device
        scatter buffer for each stage launch.

        Returns:
            jax.Array: Input token ids with shape matching ``input_ids_buf``,
                with placeholder positions replaced by the corresponding ids
                from the device-resident handoff arrays when present.
        """
        base_input_ids = self.effective_input_ids
        if (
            self.input_token_handoff_positions is None
            or self.input_token_handoff_ids is None
            or self.input_token_handoff_count is None
            or self.input_token_handoff_offset is None
        ):
            return base_input_ids

        buf_len = int(base_input_ids.shape[0])
        handoff_slots = jnp.arange(self.input_token_handoff_positions.shape[0], dtype=jnp.int32)
        offset = jnp.asarray(self.input_token_handoff_offset, dtype=jnp.int32).reshape(())
        count = jnp.asarray(self.input_token_handoff_count, dtype=jnp.int32).reshape(())
        live = (handoff_slots >= offset) & (handoff_slots < (offset + count))
        handoff_positions = self.input_token_handoff_positions - offset
        valid_pos = live & (handoff_positions >= 0) & (handoff_positions < buf_len)
        if not hasattr(base_input_ids, "at"):
            out_ids = np.array(base_input_ids, copy=True)
            valid_np = np.asarray(valid_pos, dtype=bool)
            if np.any(valid_np):
                pos_np = np.asarray(handoff_positions, dtype=np.intp)[valid_np]
                ids_np = np.asarray(self.input_token_handoff_ids, dtype=out_ids.dtype)[valid_np]
                out_ids[pos_np] = ids_np
            return out_ids
        target_positions = jnp.where(valid_pos, handoff_positions, buf_len)
        return base_input_ids.at[target_positions].set(
            self.input_token_handoff_ids.astype(base_input_ids.dtype),
            mode="drop",
        )

    @property
    def query_start_loc(self) -> jax.Array:
        """Get cumulative query start locations for each request.

        Returns:
            jax.Array: Cumulative start indices with shape [max_num_reqs+1].
                Element i contains the starting index in the packed token buffer
                where request i's tokens begin. The last element contains the
                total number of tokens across all requests.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.qsl_off : layout.qsl_off + layout.max_num_reqs + 1]
        return self.packed_qsl_seqlens[0]

    @property
    def seq_lens(self) -> jax.Array:
        """Get current sequence lengths for each request.

        Returns:
            jax.Array: Sequence lengths with shape [max_num_reqs]. Each element
                contains the total number of tokens (prompt + generated) for
                the corresponding request after this step completes.

        Note:
            The packed row is padded to `max_num_reqs+1` to share a single
            buffer with query_start_loc, so we slice off the last element.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.seq_off : layout.seq_off + layout.max_num_reqs]
        return self.packed_qsl_seqlens[1, :-1]

    @property
    def scheduled(self) -> jax.Array:
        """Get number of tokens scheduled for each request in this step.

        Returns:
            jax.Array: Scheduled token counts with shape [padded_num_reqs].
                Indicates how many tokens from each request are being processed
                in this step. Zero means the request is not participating.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.sched_off : layout.sched_off + layout.max_num_reqs]
        return self.packed_i32_padded[0]

    @property
    def logits_indices(self) -> jax.Array:
        """Get indices for extracting logits from hidden states.

        Returns:
            jax.Array: Logits indices with shape [padded_num_reqs]. For each
                request, this is the index of the last token in the packed
                batch, which is used to extract logits for next-token prediction.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.logits_off : layout.logits_off + layout.max_num_reqs]
        return self.packed_i32_padded[1]

    @property
    def top_k(self) -> jax.Array:
        """Get top-k sampling parameters for each request.

        Returns:
            jax.Array: Top-k values with shape [padded_num_reqs]. Zero means
                no top-k filtering is applied for that request.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            layout = self.step_i32_layout
            return self.packed_step_i32[layout.topk_off : layout.topk_off + layout.max_num_reqs]
        return self.packed_i32_padded[2]

    @property
    def temperature(self) -> jax.Array:
        """Get temperature sampling parameters for each request.

        Returns:
            jax.Array: Temperature values with shape [padded_num_reqs]. Values
                <= 0 indicate greedy sampling. Higher values increase randomness.
        """
        return self.packed_f32_padded[0]

    @property
    def top_p(self) -> jax.Array:
        """Get top-p (nucleus) sampling parameters for each request.

        Returns:
            jax.Array: Top-p values with shape [padded_num_reqs]. Values of 1.0
                indicate no nucleus filtering. Lower values restrict sampling
                to tokens with highest cumulative probability.
        """
        return self.packed_f32_padded[1]

    @property
    def min_p(self) -> jax.Array:
        """Get min-p sampling parameters for each request.

        Returns:
            jax.Array: Min-p threshold values with shape [padded_num_reqs].
                Filters out tokens with probability below this fraction of
                the maximum token probability.
        """
        return self.packed_f32_padded[2]

    @property
    def frequency_penalties(self) -> jax.Array:
        """Get frequency penalties for each request.

        Returns:
            jax.Array: Frequency penalty values with shape [padded_num_reqs].
                Values > 0 penalize tokens proportionally to how often they
                already appear in the generated sequence.
        """
        return self.packed_f32_padded[3]

    @property
    def presence_penalties(self) -> jax.Array:
        """Get presence penalties for each request.

        Returns:
            jax.Array: Presence penalty values with shape [padded_num_reqs].
                Values > 0 penalize tokens that have appeared at least once
                in the generated sequence, regardless of frequency.
        """
        return self.packed_f32_padded[4]

    @property
    def repetition_penalties(self) -> jax.Array:
        """Get repetition penalties for each request.

        Returns:
            jax.Array: Repetition penalty values with shape [padded_num_reqs].
                Values > 1.0 reduce the probability of previously generated
                tokens; 1.0 means no penalty.
        """
        return self.packed_f32_padded[5]

    @property
    def num_requests(self) -> jax.Array:
        """Get the actual number of active requests (unpadded).

        Returns:
            jax.Array: Scalar containing the number of active requests in
                this batch, excluding padding.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            return self.packed_step_i32[self.step_i32_layout.misc_off]
        return self.packed_misc_i32[0]

    @property
    def num_requests_1d(self) -> jax.Array:
        """Return ``num_requests`` as a 16-byte-aligned 1-element int32 vector ``[1]``."""
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            off = self.step_i32_layout.misc_off
            return self.packed_step_i32[off : off + 1]
        return jnp.array([self.packed_misc_i32[0]], dtype=jnp.int32)

    @property
    def padded_num_reqs(self) -> jax.Array:
        """Get the padded number of requests for compilation efficiency.

        Returns:
            jax.Array: Scalar containing the padded request count. This is
                typically a power of 2 to reduce the number of unique
                compiled function variants.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            return self.packed_step_i32[self.step_i32_layout.misc_off + 1]
        return self.packed_misc_i32[1]

    @property
    def request_distribution(self) -> jax.Array:
        """Get request distribution for v3 attention kernel optimization.

        Returns:
            jax.Array: Distribution triple [decode_end, prefill_end, total].
                Used by ragged page attention v3 to optimize memory access patterns
                based on whether requests are in decode or prefill phase.
        """
        if self.packed_step_i32 is not None and self.step_i32_layout is not None:
            off = self.step_i32_layout.rdist_off
            return self.packed_step_i32[off : off + 3]
        return self.packed_misc_i32[2:5]

    @property
    def rank_request_distribution(self) -> jax.Array:
        """Get rank-local request distributions when rank-major DP is active."""
        if self.dp_request_distribution is not None:
            return self.dp_request_distribution
        if (
            self.packed_step_i32 is not None
            and self.step_i32_layout is not None
            and self.step_i32_layout.dp_rdist_off >= 0
        ):
            layout = self.step_i32_layout
            n = layout.dp_rdist_shape[0] * layout.dp_rdist_shape[1]
            return self.packed_step_i32[layout.dp_rdist_off : layout.dp_rdist_off + n].reshape(layout.dp_rdist_shape)
        return self.request_distribution

    @property
    def rank_query_start_loc(self) -> jax.Array:
        """Get rank-local query starts when rank-major DP is active."""
        if self.dp_query_start_loc is not None:
            return self.dp_query_start_loc
        if (
            self.packed_step_i32 is not None
            and self.step_i32_layout is not None
            and self.step_i32_layout.dp_qsl_off >= 0
        ):
            layout = self.step_i32_layout
            n = layout.dp_qsl_shape[0] * layout.dp_qsl_shape[1]
            return self.packed_step_i32[layout.dp_qsl_off : layout.dp_qsl_off + n].reshape(layout.dp_qsl_shape)
        return self.query_start_loc

    @property
    def rank_context_lens(self) -> jax.Array:
        """Get context lengths aligned with rank-major DP page tables."""
        if self.dp_context_lens is not None:
            return self.dp_context_lens.reshape(-1)
        if (
            self.packed_step_i32 is not None
            and self.step_i32_layout is not None
            and self.step_i32_layout.dp_ctx_off >= 0
        ):
            layout = self.step_i32_layout
            n = layout.dp_ctx_shape[0] * layout.dp_ctx_shape[1]
            return self.packed_step_i32[layout.dp_ctx_off : layout.dp_ctx_off + n]
        return self.seq_lens

    @property
    def rank_recurrent_state_indices(self) -> jax.Array | None:
        """Get physical recurrent-state slots aligned with rank-local request rows."""
        if self.dp_recurrent_state_indices is not None:
            return self.dp_recurrent_state_indices
        if self.packed_step_i32 is not None and self.step_i32_layout is not None and self.step_i32_layout.rslot_off >= 0:
            layout = self.step_i32_layout
            n = layout.rslot_shape[0] * layout.rslot_shape[1]
            return self.packed_step_i32[layout.rslot_off : layout.rslot_off + n].reshape(layout.rslot_shape)
        return None

    @property
    def effective_spec_recurrent_commit(self) -> jax.Array | None:
        """Get speculative recurrent commit ``[2, max_num_reqs]``, unpacked from slab when packed."""
        if self.spec_recurrent_commit is not None:
            return self.spec_recurrent_commit
        if self.packed_step_i32 is not None and self.step_i32_layout is not None and self.step_i32_layout.scom0_off >= 0:
            layout = self.step_i32_layout
            r = layout.max_num_reqs
            row0 = self.packed_step_i32[layout.scom0_off : layout.scom0_off + r]
            row1 = self.packed_step_i32[layout.scom1_off : layout.scom1_off + r]
            return jnp.stack([row0, row1], axis=0)
        return None

    @property
    def effective_cache_groups(self) -> tuple[RaggedPagesMetadata, ...]:
        """Reconstruct complete cache-group metadata from :attr:`packed_step_i32` when slab-backed."""
        if (
            self.packed_step_i32 is None
            or self.step_i32_layout is None
            or not self.step_i32_layout.groups
            or not self.cache_groups
        ):
            return self.cache_groups
        slab = self.packed_step_i32
        layout = self.step_i32_layout
        shared_spec_commit = self.effective_spec_recurrent_commit
        shared_rec_slots = self.rank_recurrent_state_indices
        reconstructed: list[RaggedPagesMetadata] = []
        for group_meta, g_slice in zip(self.cache_groups, layout.groups, strict=True):
            ctx = slab[g_slice.ctx_off : g_slice.ctx_off + g_slice.ctx_len]
            qsl_n = int(np.prod(g_slice.qsl_shape, dtype=np.int64))
            qsl = slab[g_slice.qsl_off : g_slice.qsl_off + qsl_n].reshape(g_slice.qsl_shape)
            nseq = slab[g_slice.nseq_off : g_slice.nseq_off + 1]
            rdist_n = int(np.prod(g_slice.rdist_shape, dtype=np.int64))
            rdist = slab[g_slice.rdist_off : g_slice.rdist_off + rdist_n].reshape(g_slice.rdist_shape)
            pos = (
                slab[g_slice.pos_off : g_slice.pos_off + layout.num_tokens]
                if g_slice.pos_off >= 0
                else group_meta.position_ids
            )
            reconstructed.append(
                group_meta.replace(
                    context_lens=ctx,
                    query_start_loc=qsl,
                    num_seqs=nseq,
                    request_distribution=rdist,
                    position_ids=pos,
                    spec_recurrent_commit=(
                        shared_spec_commit
                        if group_meta.spec_recurrent_commit is None and shared_spec_commit is not None
                        else group_meta.spec_recurrent_commit
                    ),
                    recurrent_state_indices=(
                        shared_rec_slots
                        if group_meta.recurrent_state_indices is None and shared_rec_slots is not None
                        else group_meta.recurrent_state_indices
                    ),
                )
            )
        return tuple(reconstructed)


@auto_pytree(frozen=True)
class BackboneOutputs:
    """Outputs from the transformer backbone (forward pass without lm_head).

    Separating the backbone from the lm_head allows the backbone to be
    compiled once per ``num_tokens`` bucket, while the lm_head (which
    gathers by ``logits_indices[padded_num_reqs]``) is compiled separately
    per ``padded_num_reqs`` bucket.

    Attributes:
        kv_pages: Updated key-value cache pages after the forward pass.
        hidden_states: Last-layer hidden states ``[num_tokens, hidden_dim]``.
    """

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    hidden_states: jax.Array


@auto_pytree(frozen=True)
class ModelStepOutputs:
    """Outputs returned from the pure model forward pass.

    This frozen PyTree structure encapsulates all outputs from a single
    model forward step. It separates the model computation from sampling,
    allowing the caller to perform additional processing (e.g., logprob
    computation) before sampling.

    Attributes:
        kv_pages (HybridCache | RaggedPagesCache | UnifiedAttentionCache):
            Updated key-value cache pages containing newly computed attention
            states. The cache type depends on the configured attention mechanism
            (v2 uses RaggedPagesCache, v3 uses RaggedPagesCache with request
            distribution, unified uses UnifiedAttentionCache).
        hidden_states (jax.Array): Final layer hidden states with shape
            [num_tokens, hidden_dim]. These are the raw transformer outputs
            before the language model head projection, useful for tasks
            requiring access to token representations.
        logits (jax.Array): Vocabulary logits with shape [padded_num_reqs, vocab_size].
            Output from the language model head applied to the last token
            position of each request. These are unfiltered probability
            distributions ready for sampling.

    Note:
        The structure is frozen for immutability and JIT safety. Output tensors
        maintain device placement from inputs. The logits are extracted only
        for the last token position of each request (using logits_indices from
        BatchMetadata) to minimize computation.

    Example:
        >>> outputs = model_step_fn(graphstate, graphother, kv_pages, metadata)
        >>> new_cache = outputs.kv_pages
        >>> logits_for_sampling = outputs.logits
        >>> hidden_for_analysis = outputs.hidden_states
    """

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    hidden_states: jax.Array
    logits: jax.Array
    greedy_tokens: jax.Array | None = None


@auto_pytree(frozen=True)
class StepFunctionInputs:
    """Consolidated inputs for fused step execution.

    This frozen PyTree replaces a 12-parameter function signature with a single
    typed structure, improving code maintainability and enabling automatic sharding
    via JAX pytree transformations.

    Attributes:
        kv_pages: Paged key-value cache storage for attention computation.
            Uses ragged paging for memory-efficient caching across variable-length
            sequences.
        scheduled_full: Number of tokens scheduled for processing per request
            [max_num_reqs]. Determines how many tokens from each request will be
            processed in this step.
        req_num_tokens_full: Total number of tokens required per request
            [max_num_reqs]. Used for tracking completion and memory allocation.
        active_mask_full: Boolean mask indicating which requests are active
            [max_num_reqs]. Inactive requests are skipped during processing.
        rng_key: JAX random key for stochastic sampling operations. Split and
            updated at each step for proper random state management.
        batch_metadata: Pre-computed batch metadata prepared from CPU arrays.

    Note:
        All arrays are device-resident. The structure is frozen for immutability
        and JIT safety. Shardings are applied at the PyTree level.

    Example:
        >>> inputs = StepFunctionInputs(
        ...     kv_pages=cache,
        ...     scheduled_full=jnp.array([4, 8, 2]),
        ...     req_num_tokens_full=jnp.array([512, 256, 128]),
        ...     active_mask_full=jnp.array([True, True, False]),
        ...     rng_key=jax.random.PRNGKey(0),
        ...     batch_metadata=metadata,
        ... )
    """

    kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache
    scheduled_full: jax.Array  # [max_num_reqs] int32
    req_num_tokens_full: jax.Array  # [max_num_reqs] int32
    active_mask_full: jax.Array  # [max_num_reqs] bool
    rng_key: jax.Array
    batch_metadata: BatchMetadata

    def print_status(self) -> None:
        """Print the shapes of all fields in this StepFunctionInputs structure.

        Outputs a formatted summary of all array shapes in this input structure,
        useful for debugging compilation issues or verifying input dimensions.
        The output includes sections for Paged KV Cache, Request Arrays,
        BatchMetadata, and optional VLM data.

        Note:
            This method accesses device arrays and should not be called in
            performance-critical code paths. It's intended for debugging only.
        """
        lines = []

        lines.append("StepFunctionInputs Status")
        lines.append("\nPaged KV Cache:")
        last_view = self.kv_pages.views[-1]
        if hasattr(last_view, "kv_pages"):
            lines.append(f"  kv_pages:        {len(self.kv_pages.views)}x{last_view.kv_pages.shape}")
        elif hasattr(last_view, "key_cache") and hasattr(last_view, "value_cache"):
            lines.append(f"  key_cache:       {len(self.kv_pages.views)}x{last_view.key_cache.shape}")
            lines.append(f"  value_cache:     {len(self.kv_pages.views)}x{last_view.value_cache.shape}")
        else:
            lines.append(f"  views:           {len(self.kv_pages.views)}x{type(last_view)}")
        lines.append("\nRequest Arrays:")
        lines.append(f"  scheduled_full:      {self.scheduled_full.shape}")
        lines.append(f"  req_num_tokens_full: {self.req_num_tokens_full.shape}")
        lines.append(f"  active_mask_full:    {self.active_mask_full.shape}")
        lines.append(f"  rng_key:             {self.rng_key.shape}")
        lines.append("\nBatchMetadata:")
        lines.append(f"  scheduled:            {self.batch_metadata.scheduled.shape}")
        lines.append(f"  query_start_loc:      {self.batch_metadata.query_start_loc.shape}")
        lines.append(f"  seq_lens:             {self.batch_metadata.seq_lens.shape}")
        lines.append(f"  pages_tables:         {self.batch_metadata.pages_tables.shape}")
        lines.append(f"  padded_num_reqs:      {self.batch_metadata.padded_num_reqs.shape}")
        lines.append(f"  request_distribution: {self.batch_metadata.request_distribution.shape}")
        lines.append(f"  logits_indices:       {self.batch_metadata.logits_indices.shape}")
        lines.append(f"  input_ids_buf:        {self.batch_metadata.effective_input_ids.shape}")
        lines.append(f"  position_ids_buf:     {self.batch_metadata.effective_position_ids.shape}")
        lines.append(f"  num_requests:         {self.batch_metadata.num_requests.shape}")
        if self.batch_metadata.packed_f32_padded is not None:
            lines.append(f"  temperature:          {self.batch_metadata.temperature.shape}")
            lines.append(f"  top_p:                {self.batch_metadata.top_p.shape}")
            lines.append(f"  top_k:                {self.batch_metadata.top_k.shape}")
            lines.append(f"  min_p:                {self.batch_metadata.min_p.shape}")
        if self.batch_metadata.slot_mapping is not None:
            lines.append(f"  slot_mapping:         {self.batch_metadata.slot_mapping.shape}")
        if self.batch_metadata.num_kv_update_slices is not None:
            lines.append(f"  num_kv_update_slices: {self.batch_metadata.num_kv_update_slices.shape}")
        if self.batch_metadata.pixel_values is not None:
            lines.append("\nVision-Language Model Data:")
            lines.append(f"  pixel_values:         {self.batch_metadata.pixel_values.shape}")
        if self.batch_metadata.image_grid_thw is not None:
            lines.append(f"  image_grid_thw:       {self.batch_metadata.image_grid_thw.shape}")
        if self.batch_metadata.pixel_values_videos is not None:
            lines.append(f"  pixel_values_videos:  {self.batch_metadata.pixel_values_videos.shape}")
        if self.batch_metadata.video_grid_thw is not None:
            lines.append(f"  video_grid_thw:       {self.batch_metadata.video_grid_thw.shape}")
        if self.batch_metadata.spec_recurrent_commit is not None:
            lines.append(f"  spec_recurrent_commit:{self.batch_metadata.spec_recurrent_commit.shape}")
        print("\n".join(lines))
