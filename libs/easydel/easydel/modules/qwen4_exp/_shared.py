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

"""Shared runtime, MTP, packed-position, and multimodal helpers for Qwen4 models.

Consumed by both ``qwen4_exp`` and ``qwen4_moe`` so runtime mode resolution,
packed-segment associative-scan position resets, mRoPE index computation,
multimodal embedding merging, and Multi-Token Prediction (MTP) training/loss
logic live in a single place without altering any public class or parameter
names.
"""

from __future__ import annotations

import typing as tp

import jax
import numpy as np
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jaxtyping import Array
from spectrax import common_types

from easydel.modules._base import mrope_position_ids_from_mm_token_types
from easydel.modules.qwen3_vl.modeling_qwen3_vl import merge_multimodal_embeddings

__all__ = (
    "_compute_qwen4_mtp_loss",
    "_is_qwen4_training_call",
    "_packed_mtp_next_ids",
    "_packed_segment_positions",
    "_qwen4_compute_embedding",
    "_qwen4_get_rope_index",
    "_qwen4_mtp_shifted_labels",
    "_resolve_qwen4_mtp_context",
    "_resolve_qwen4_runtime_mode",
    "_run_qwen4_mtp_outputs",
    "_run_qwen4_mtp_training_outputs",
)


def _is_qwen4_training_call(mode, past_key_values, cache_metadata) -> bool:
    """Return ``True`` only for stateless or explicit training calls, never cached serving calls."""
    return mode == common_types.MODE_TRAIN or (mode is None and past_key_values is None and cache_metadata is None)


def _resolve_qwen4_runtime_mode(mode, sequence_length: int, has_cache: bool):
    """Resolve train, prefill, or decode mode without misclassifying cached serving steps."""
    if mode is not None:
        return mode
    if not has_cache:
        return common_types.MODE_TRAIN
    return common_types.MODE_DECODE if sequence_length == 1 else common_types.MODE_PREFILL


def _resolve_qwen4_mtp_context(
    input_ids: Array | None,
    inputs_embeds: Array | None,
    attention_mask: Array | None,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
) -> tuple[MaskInfo, Array]:
    """Derive ``(mask_info, mrope_position_ids)`` for the Qwen4 MTP draft head."""
    resolved_mask = MaskInfo.dynamic_init(
        mask_info=mask_info,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
    )
    if position_ids is None:
        positions = resolved_mask.q_position_ids
        position_ids = jnp.broadcast_to(positions[None], (3, *positions.shape))
    elif position_ids.ndim == 2:
        position_ids = jnp.broadcast_to(position_ids[None], (3, *position_ids.shape))
    elif position_ids.shape[0] == 4:
        position_ids = position_ids[1:]
    return resolved_mask, position_ids


def _packed_mtp_next_ids(input_ids: Array, mask_info: MaskInfo) -> tuple[Array, Array | None]:
    """Shift input IDs left by one token without crossing packed document boundaries."""
    next_ids = jnp.concatenate([input_ids[:, 1:], jnp.zeros((input_ids.shape[0], 1), input_ids.dtype)], axis=-1)
    segments = None if getattr(mask_info, "all_valid", False) else getattr(mask_info, "_q_segment_ids", None)
    if segments is None:
        return next_ids, None
    if segments.ndim == 3:
        segments = segments[:, 0, :]
    next_segments = jnp.concatenate([segments[:, 1:], jnp.full((segments.shape[0], 1), -1, segments.dtype)], axis=-1)
    next_ids = jnp.where((segments >= 0) & (next_segments == segments), next_ids, 0)
    return next_ids, segments


def _qwen4_mtp_shifted_labels(
    targets: Array,
    attention_mask: Array | None = None,
    segment_ids: Array | None = None,
) -> Array:
    """Build ``labels[t + 2]`` MTP targets without crossing packed documents or padding."""
    batch, seq_len = targets.shape
    pad_w = min(2, seq_len)
    shifted = jnp.concatenate([targets[:, pad_w:], jnp.full((batch, pad_w), -100, targets.dtype)], axis=-1)
    if segment_ids is not None:
        target_segments = jnp.concatenate(
            [segment_ids[:, pad_w:], jnp.full((batch, pad_w), -1, segment_ids.dtype)],
            axis=-1,
        )
        shifted = jnp.where((segment_ids >= 0) & (target_segments == segment_ids), shifted, -100)
    if attention_mask is not None:
        target_mask = jnp.concatenate(
            [attention_mask[:, pad_w:], jnp.zeros((batch, pad_w), attention_mask.dtype)],
            axis=-1,
        )
        shifted = jnp.where(target_mask.astype(jnp.bool_), shifted, -100)
    return shifted


def _compute_qwen4_mtp_loss(
    mtp_logits: Array,
    labels: Array,
    attention_mask: Array | None = None,
    segment_ids: Array | None = None,
) -> Array:
    """Compute cross-entropy for ``labels[t + 2]`` without crossing packed documents."""
    shifted = _qwen4_mtp_shifted_labels(labels, attention_mask, segment_ids)
    log_probs = jax.nn.log_softmax(mtp_logits.astype(jnp.float32), axis=-1)
    nll = -jnp.take_along_axis(log_probs, jnp.maximum(shifted, 0)[..., None], axis=-1).squeeze(-1)
    valid = (shifted != -100).astype(jnp.float32)
    return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)


def _run_qwen4_mtp_outputs(
    mtp,
    text_model,
    last_stream_state: Array,
    next_token_ids: Array,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
    mode,
    past_key_values,
    *,
    require_dedicated_embeddings_for_pp: bool = False,
):
    """Run a Qwen4 MTP head with shared text embeddings and runtime RoPE defaults."""
    if mtp is None:
        return None
    if require_dedicated_embeddings_for_pp and mtp.embed_tokens is None and text_model._pipeline_stage_regions_enabled():
        raise ValueError(
            "Qwen4Moe MTP training under pipeline parallelism (pp > 1) requires "
            "`mtp_use_dedicated_embeddings=True` so the final-stage MTP head does not "
            "reference stage-0 `embed_tokens` across MPMD pipeline stages."
        )
    embed_layer = mtp.embed_tokens or text_model.embed_tokens
    embeds = embed_layer(next_token_ids.astype("i4"))
    if mask_info is None:
        mask_info = MaskInfo.dynamic_init(mask_info=None, input_ids=next_token_ids.astype("i4"))
    if position_ids is None:
        batch, seq_len = next_token_ids.shape
        rows = jnp.arange(seq_len, dtype="i4")[None, None, :]
        position_ids = jnp.broadcast_to(rows, (3, batch, seq_len))
    runtime_frequencies = getattr(text_model, "_runtime_frequencies", None)
    frequencies = runtime_frequencies() if callable(runtime_frequencies) else text_model.frequencies
    return mtp(
        last_stream_state,
        embeds,
        mask_info=mask_info,
        position_ids=position_ids,
        mode=mode,
        frequencies=frequencies,
        past_key_values=past_key_values,
    )


def _run_qwen4_mtp_training_outputs(
    wrapper,
    text_config,
    last_stream_state: Array | None,
    input_ids: Array | None,
    labels: Array | None,
    inputs_embeds: Array | None,
    attention_mask: Array | None,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
    mode,
    past_key_values,
    cache_metadata,
    project_mtp,
    compute_loss,
    *,
    apply_lm_head: bool = True,
    loss_config=None,
) -> tuple[Array | None, Array | None]:
    """Compute optional MTP logits and scaled cross-entropy loss during training.

    When ``apply_lm_head=False`` (chunked trainer loss path), evaluates MTP
    cross-entropy through :func:`causal_lm_loss_chunked_lm_head` so a full
    ``[B, L, V]`` logit tensor is never materialized.
    """
    coef = float(getattr(text_config, "mtp_loss_coef", 0.0))
    if (
        wrapper.mtp is None
        or input_ids is None
        or last_stream_state is None
        or coef <= 0.0
        or not _is_qwen4_training_call(mode, past_key_values, cache_metadata)
    ):
        return None, None
    mtp_mask_info, mtp_position_ids = _resolve_qwen4_mtp_context(
        input_ids, inputs_embeds, attention_mask, mask_info, position_ids
    )
    next_ids, mtp_segments = _packed_mtp_next_ids(input_ids, mtp_mask_info)
    mtp_out = wrapper.compute_mtp_outputs(
        last_stream_state,
        next_ids,
        mask_info=mtp_mask_info,
        position_ids=mtp_position_ids,
        mode=mode,
    )
    mtp_targets = input_ids if labels is None else labels
    if apply_lm_head:
        mtp_logits = project_mtp(mtp_out)
        mtp_loss = compute_loss(mtp_logits, mtp_targets, attention_mask, mtp_segments) * coef
        return mtp_logits, mtp_loss

    from easydel.infra.loss_utils import (
        LossConfig,
        SpecialLossNormalizingFactor,
        causal_lm_loss_chunked_lm_head,
        get_active_loss_config,
    )

    shifted_labels = _qwen4_mtp_shifted_labels(mtp_targets, attention_mask, mtp_segments)
    hidden = mtp_out.last_hidden_state
    if hasattr(wrapper, "prepare_lm_head_inputs"):
        hidden = wrapper.prepare_lm_head_inputs(hidden)
    lm_head_fn = wrapper.make_lm_head_fn() if hasattr(wrapper, "make_lm_head_fn") else wrapper.compute_lm_logits
    vocab_size = int(getattr(text_config, "vocab_size", getattr(wrapper.config, "vocab_size", 0)))
    caller_loss_config = (
        loss_config
        if loss_config is not None
        else (
            get_active_loss_config()
            or getattr(wrapper, "loss_config", None)
            or getattr(wrapper.config, "loss_config", None)
            or getattr(text_config, "loss_config", None)
        )
    )
    chunk_size = getattr(wrapper.config, "lmhead_chunksize", None)
    if chunk_size is None:
        chunk_size = getattr(text_config, "lmhead_chunksize", None)
    if chunk_size is None:
        chunk_size = getattr(caller_loss_config, "chunk_token_size", None)
    mtp_metrics = causal_lm_loss_chunked_lm_head(
        hidden_states=hidden,
        labels=shifted_labels,
        lm_head_fn=lm_head_fn,
        vocab_size=vocab_size,
        attention_mask=None,
        config=LossConfig(
            ignore_index=-100,
            shift_tokens=False,
            loss_normalizing_factor=SpecialLossNormalizingFactor.NUM_REAL_TARGET_TOKENS,
            compute_dtype=getattr(caller_loss_config, "compute_dtype", None),
            cross_entropy_platform=getattr(caller_loss_config, "cross_entropy_platform", None),
            sparse_loss=bool(getattr(caller_loss_config, "sparse_loss", False)),
        ),
        token_chunk_size=chunk_size,
    )
    return None, mtp_metrics.loss.astype(jnp.float32) * coef


def _packed_segment_positions(
    segment_ids: Array,
    attention_mask: Array | None = None,
) -> Array:
    """Compute per-document 0-based token positions for packed sequences via associative scan.

    Args:
        segment_ids: Packed segment IDs ``[B, T]`` or ``[B, 1, T]`` (negative for padding).
        attention_mask: Optional boolean/integer mask ``[B, T]`` intersected with valid segments.

    Returns:
        Int32 per-document positions ``[B, T]`` with ``0`` on invalid/padded tokens.
    """
    seg = segment_ids[:, 0, :] if segment_ids.ndim == 3 else segment_ids
    valid = seg >= 0
    if attention_mask is not None:
        valid = valid & attention_mask.astype(jnp.bool_)
    eff_seg = jnp.where(valid, seg, -1)
    pos_idx = jnp.broadcast_to(jnp.arange(seg.shape[1], dtype=jnp.int32)[None, :], seg.shape)
    is_run_start = jnp.concatenate(
        [jnp.ones((seg.shape[0], 1), dtype=jnp.bool_), eff_seg[:, 1:] != eff_seg[:, :-1]],
        axis=1,
    )
    run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(is_run_start, pos_idx, 0), axis=1)
    return jnp.where(valid, pos_idx - run_start, 0)


def _qwen4_get_rope_index(
    config: tp.Any,
    input_ids: Array,
    image_grid_thw: Array | None = None,
    video_grid_thw: Array | None = None,
    attention_mask: Array | None = None,
    mm_token_type_ids: Array | None = None,
    segment_ids: Array | None = None,
    position_ids: Array | None = None,
    mask_info: MaskInfo | None = None,
) -> tuple[Array, Array]:
    """Compute 3-row mRoPE position IDs and deltas for text-only packed or multimodal Qwen4 inputs.

    Args:
        config: Composite Qwen4 multimodal configuration providing ``image_token_id``,
            ``video_token_id``, and ``vision_config.spatial_merge_size``.
        input_ids: Token IDs ``[B, T]``.
        image_grid_thw: Optional image grids ``[n_images, 3]``.
        video_grid_thw: Optional video grids ``[n_videos, 3]``.
        attention_mask: Optional padding mask ``[B, T]``.
        mm_token_type_ids: Optional modality IDs ``[B, T]``.
        segment_ids: Optional packed-sequence segment IDs ``[B, T]``.
        position_ids: Optional precomputed 2-D or 3-D position IDs.
        mask_info: Optional :class:`MaskInfo` carrying packed segments or positions.

    Returns:
        Tuple ``(position_ids, mrope_position_deltas)`` with shapes ``[3, B, T]`` and ``[B, 1]``.
    """
    if image_grid_thw is None and video_grid_thw is None:
        zeros_delta = jnp.zeros((input_ids.shape[0], 1), jnp.int32)
        if position_ids is None and mask_info is not None and getattr(mask_info, "q_positions", None) is not None:
            position_ids = mask_info.q_positions
        if position_ids is not None:
            pos_arr = jnp.asarray(position_ids, dtype=jnp.int32)
            if pos_arr.ndim == 2:
                return jnp.broadcast_to(pos_arr[None, :, :], (3, *pos_arr.shape)), zeros_delta
            if pos_arr.ndim == 3 and pos_arr.shape[0] == 4:
                return pos_arr[1:], zeros_delta
            return pos_arr, zeros_delta

        if segment_ids is None and mask_info is not None and not getattr(mask_info, "all_valid", False):
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            if q_seg is not None and not getattr(mask_info, "padding_only", False):
                segment_ids = q_seg

        if segment_ids is not None:
            pos = _packed_segment_positions(segment_ids, attention_mask=attention_mask)
        elif attention_mask is None:
            pos = jnp.broadcast_to(jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :], input_ids.shape)
        else:
            valid = attention_mask.astype(jnp.bool_)
            pos = jnp.maximum(jnp.cumsum(valid, axis=-1, dtype=jnp.int32) - 1, 0)
            pos = jnp.where(valid, pos, 0)
        return jnp.broadcast_to(pos[None, :, :], (3, *pos.shape)), zeros_delta

    video_grid = None
    if video_grid_thw is not None:
        video_grid = np.asarray(video_grid_thw)
        # Timestamps separate frames: split the video into per-frame grids.
        video_grid = np.repeat(video_grid, video_grid[:, 0], axis=0)
        video_grid[:, 0] = 1
    if mm_token_type_ids is None:
        ids = np.asarray(input_ids)
        mm_types = np.zeros_like(ids)
        mm_types[ids == config.image_token_id] = 1
        mm_types[ids == config.video_token_id] = 2
    else:
        mm_types = np.asarray(mm_token_type_ids)
    return tp.cast(
        tuple[Array, Array],
        mrope_position_ids_from_mm_token_types(
            input_ids=np.asarray(input_ids),
            mm_token_type_ids=mm_types,
            image_grid_thw=np.asarray(image_grid_thw) if image_grid_thw is not None else None,
            video_grid_thw=video_grid,
            attention_mask=np.asarray(attention_mask) if attention_mask is not None else None,
            spatial_merge_size=config.vision_config.spatial_merge_size,
        ),
    )


def _qwen4_compute_embedding(
    model: tp.Any,
    input_ids,
    *,
    inputs_embeds=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    image_max_grid_size=None,
    video_max_grid_size=None,
    image_embeds=None,
    video_embeds=None,
):
    """Compute text token embeddings with visual features merged at image/video placeholders."""
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        inputs_embeds = model.language_model.embed_tokens(input_ids.astype("i4"))

    if input_ids is None and (image_embeds is not None or video_embeds is not None):
        raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")

    if image_embeds is None and pixel_values is not None:
        image_embeds = model.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)
        if isinstance(image_embeds, tuple):
            image_embeds = jnp.concatenate(list(image_embeds), axis=0)
    if image_embeds is not None:
        inputs_embeds = merge_multimodal_embeddings(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=image_embeds.astype(inputs_embeds.dtype),
            placeholder_token_id=model.config.image_token_id,
        )

    if video_embeds is None and pixel_values_videos is not None:
        video_embeds = model.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)
        if isinstance(video_embeds, tuple):
            video_embeds = jnp.concatenate(list(video_embeds), axis=0)
    if video_embeds is not None:
        inputs_embeds = merge_multimodal_embeddings(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=video_embeds.astype(inputs_embeds.dtype),
            placeholder_token_id=model.config.video_token_id,
        )
    return inputs_embeds
