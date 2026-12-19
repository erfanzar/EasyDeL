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
"""Shared dynamic sequence-length bucketing utilities for all EasyDeL trainers."""

from __future__ import annotations

import collections.abc
import math
import typing as tp

import jax
import numpy as np

_CAUSAL_ALIGNED_KEYS: frozenset[str] = frozenset(
    "input_ids attention_mask labels loss_mask completion_mask action_mask done_mask action_end_mask "
    "transition_mask target_attention_mask target_action_mask target_transition_mask position_ids "
    "token_type_ids segment_ids teacher_logits teacher_logprobs teacher_top_k_indices teacher_top_k_logprobs".split()
)
_COMPLETION_ALIGNED_KEYS: frozenset[str] = frozenset(
    "completion_ids completion_mask completion_attention_mask completion_loss_mask action_mask "
    "old_per_token_logps ref_per_token_logps sampling_per_token_logps behavior_per_token_logps "
    "importance_sampling_ratio sampling_topk_indices sampling_topk_logps sn_bridge_shadow_ids "
    "sn_bridge_shadow_deltas old_logps old_values returns advantages completion_weight_versions".split()
)
_CHOSEN_ALIGNED_KEYS: frozenset[str] = frozenset(
    "chosen_input_ids chosen_attention_mask chosen_labels chosen_loss_mask chosen_position_ids".split()
)
_REJECTED_ALIGNED_KEYS: frozenset[str] = frozenset(
    "rejected_input_ids rejected_attention_mask rejected_labels rejected_loss_mask rejected_position_ids".split()
)


def normalize_sequence_length_buckets(raw_buckets: tp.Any) -> tuple[int, ...] | None:
    """Validate and normalize ``sequence_length_buckets`` to a sorted unique tuple of positive ints."""
    if raw_buckets is None:
        return None
    if isinstance(raw_buckets, str):
        parsed = tuple(int(p) for p in raw_buckets.strip("()[] ").replace(",", " ").split() if p.strip())
    else:
        parsed_list: list[int] = []
        for value in raw_buckets:
            if isinstance(value, bool):
                raise ValueError(
                    f"`sequence_length_buckets` must contain positive integers, not bool; got {raw_buckets!r}."
                )
            parsed_list.append(int(value))
        parsed = tuple(parsed_list)
    if not parsed or any(v <= 0 for v in parsed):
        raise ValueError(
            f"`sequence_length_buckets` must be a non-empty sequence of positive integers; got {raw_buckets!r}."
        )
    return tuple(sorted(set(parsed)))


def sync_max_int_across_hosts(value: int) -> int:
    """Return the global maximum of ``value`` across all JAX processes."""
    local_val = int(value)
    if int(jax.process_count()) <= 1:
        return local_val
    from jax.experimental import multihost_utils

    gathered = np.asarray(
        multihost_utils.process_allgather(np.asarray([local_val], dtype=np.int32), tiled=True), dtype=np.int32
    )
    return int(np.max(gathered))


def _align_bucket(candidate: int, *, alignment: int, max_bound: int) -> int:
    align = max(1, int(alignment))
    if align <= 1 or candidate >= max_bound:
        return min(int(candidate), int(max_bound))
    return min(int(math.ceil(candidate / align) * align), int(max_bound))


def _build_bucket_ladder(
    *,
    lo: int,
    hi: int,
    strict_lo: bool,
    sequence_length_buckets: collections.abc.Sequence[int] | None,
    alignment: int,
    default_start: int,
) -> list[int]:
    align = max(1, int(alignment))
    accept = (lambda v: v > lo) if strict_lo else (lambda v: v >= lo)
    if sequence_length_buckets is not None:
        raw = sorted({int(b) for b in sequence_length_buckets if accept(int(b)) and int(b) <= hi})
        buckets = sorted({_align_bucket(b, alignment=align, max_bound=hi) for b in raw if accept(b)})
    else:
        buckets: list[int] = []
        b = default_start
        while b < hi:
            aligned_b = _align_bucket(b, alignment=align, max_bound=hi)
            if accept(aligned_b) and (not buckets or aligned_b > buckets[-1]):
                buckets.append(aligned_b)
            b <<= 1
    if not buckets or buckets[-1] < hi:
        buckets.append(hi)
    return buckets


def resolve_dynamic_sequence_widths(
    *,
    prompt_width: int,
    max_comp_width: int,
    max_observed_comp_len: int,
    sequence_length_buckets: collections.abc.Sequence[int] | None = None,
    loss_type: str | None = None,
    alignment: int = 1,
) -> tuple[int, int]:
    """Select the smallest sequence-length bucket covering ``max_observed_comp_len``."""
    p_w, max_c_w = max(1, int(prompt_width)), max(1, int(max_comp_width))
    if str(loss_type or "").strip().lower() == "dr_grpo":
        return p_w, max_c_w
    max_total = p_w + max_c_w
    buckets = _build_bucket_ladder(
        lo=p_w,
        hi=max_total,
        strict_lo=True,
        sequence_length_buckets=sequence_length_buckets,
        alignment=alignment,
        default_start=1 << p_w.bit_length(),
    )
    needed_total = p_w + max(1, min(int(max_observed_comp_len), max_c_w))
    for bucket_total in buckets:
        if bucket_total >= needed_total and bucket_total > p_w:
            return p_w, bucket_total - p_w
    return p_w, max_c_w


def resolve_dynamic_sequence_length(
    *,
    max_length: int,
    max_observed_len: int,
    min_length: int = 1,
    sequence_length_buckets: collections.abc.Sequence[int] | None = None,
    alignment: int = 1,
) -> int:
    """Select the smallest single-axis sequence-length bucket covering ``max_observed_len``."""
    max_l = max(1, int(max_length))
    min_l = max(1, min(int(min_length), max_l))
    start = max(min_l, min(128, max_l))
    default_start = max(min_l, 1 << (start - 1).bit_length())
    buckets = _build_bucket_ladder(
        lo=min_l,
        hi=max_l,
        strict_lo=False,
        sequence_length_buckets=sequence_length_buckets,
        alignment=alignment,
        default_start=default_start,
    )
    needed = max(min_l, min(int(max_observed_len), max_l))
    return next((b for b in buckets if b >= needed), max_l)


def _rightmost_active_length(mask: tp.Any) -> int:
    arr = np.asarray(jax.device_get(mask))
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return int(arr.shape[-1]) if arr.ndim >= 1 else 0
    nz = np.flatnonzero(np.any(arr != 0, axis=0))
    return 1 if nz.size == 0 else int(nz[-1]) + 1


def _labels_tail_is_ignored(labels: tp.Any, cutoff: int, pad_token_id: int | None) -> bool:
    arr = np.asarray(jax.device_get(labels))
    if arr.ndim != 2 or cutoff >= arr.shape[1]:
        return True
    tail = arr[:, cutoff:]
    ignored = (tail == -100) | (tail == int(pad_token_id)) if pad_token_id is not None else (tail == -100)
    return bool(np.all(ignored))


def _can_slice_2d(value: tp.Any, expected_width: int) -> bool:
    shape = getattr(value, "shape", None)
    return shape is not None and len(shape) >= 2 and int(shape[1]) == int(expected_width)


def _slice_axis1(value: tp.Any, width: int) -> tp.Any:
    return value[:, :width]


def bucket_right_padded_batch(
    batch: dict[str, tp.Any],
    *,
    sequence_length_buckets: collections.abc.Sequence[int] | None = None,
    alignment: int = 1,
    loss_type: str | None = None,
    pad_token_id: int | None = None,
    sync_multihost: bool = True,
) -> tuple[dict[str, tp.Any], int | None]:
    """Safely trim trailing right-padding in a trainer batch to the tightest dynamic bucket."""
    if not isinstance(batch, collections.abc.Mapping) or not batch:
        return batch, None

    # Layout 1: Prompt + completion RL batch
    if "prompt_ids" in batch and "completion_ids" in batch:
        p_ids, c_ids = batch["prompt_ids"], batch["completion_ids"]
        if getattr(p_ids, "ndim", 0) == 2 and getattr(c_ids, "ndim", 0) == 2 and int(c_ids.shape[1]) > 0:
            p_w, c_w = int(p_ids.shape[1]), int(c_ids.shape[1])
            mask_keys = [
                k
                for k in ("completion_attention_mask", "completion_mask")
                if k in batch and _can_slice_2d(batch[k], c_w)
            ]
            if not mask_keys:
                return batch, None
            max_obs = max(_rightmost_active_length(batch[k]) for k in mask_keys)
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            _, target_c_w = resolve_dynamic_sequence_widths(
                prompt_width=p_w,
                max_comp_width=c_w,
                max_observed_comp_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                loss_type=loss_type,
                alignment=alignment,
            )
            if target_c_w >= c_w:
                return batch, None
            total_w, target_total_w = p_w + c_w, p_w + target_c_w
            updated = dict(batch)
            for k, v in batch.items():
                if k in _COMPLETION_ALIGNED_KEYS and _can_slice_2d(v, c_w):
                    updated[k] = _slice_axis1(v, target_c_w)
                elif (
                    (k in _CAUSAL_ALIGNED_KEYS and k not in _COMPLETION_ALIGNED_KEYS) or k == "sequences"
                ) and _can_slice_2d(v, total_w):
                    updated[k] = _slice_axis1(v, target_total_w)
            return updated, target_total_w
        return batch, None

    # Layout 2: Paired preference batch
    if "chosen_attention_mask" in batch and "rejected_attention_mask" in batch:
        cm, rm = batch["chosen_attention_mask"], batch["rejected_attention_mask"]
        if getattr(cm, "ndim", 0) == 2 and getattr(rm, "ndim", 0) == 2 and int(cm.shape[1]) == int(rm.shape[1]) > 0:
            seq_w = int(cm.shape[1])
            max_obs = max(_rightmost_active_length(cm), _rightmost_active_length(rm))
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            target_w = resolve_dynamic_sequence_length(
                max_length=seq_w,
                max_observed_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                alignment=alignment,
            )
            if target_w >= seq_w or any(
                k in batch and not _labels_tail_is_ignored(batch[k], target_w, pad_token_id)
                for k in ("chosen_labels", "rejected_labels")
            ):
                return batch, None
            paired_keys = _CHOSEN_ALIGNED_KEYS | _REJECTED_ALIGNED_KEYS
            return {
                k: (_slice_axis1(v, target_w) if k in paired_keys and _can_slice_2d(v, seq_w) else v)
                for k, v in batch.items()
            }, target_w
        return batch, None

    # Layout 3: Standard causal-LM / distillation / PPO / reward / embedding batch
    if "input_ids" in batch and "attention_mask" in batch:
        ids, attn = batch["input_ids"], batch["attention_mask"]
        if (
            getattr(ids, "ndim", 0) == 2
            and getattr(attn, "ndim", 0) == 2
            and int(ids.shape[1]) == int(attn.shape[1]) > 0
        ):
            seq_w = int(ids.shape[1])
            comp_keys = [
                k
                for k in _COMPLETION_ALIGNED_KEYS
                if k in batch and getattr(batch[k], "ndim", 0) >= 2 and 0 < int(batch[k].shape[1]) < seq_w
            ]
            if comp_keys:
                comp_widths = {int(batch[k].shape[1]) for k in comp_keys}
                if len(comp_widths) != 1:
                    return batch, None
                c_w = next(iter(comp_widths))
                p_w = seq_w - c_w
                if p_w <= 0:
                    return batch, None
                max_obs_c = max(1, _rightmost_active_length(attn) - p_w)
                if "completion_mask" in batch and _can_slice_2d(batch["completion_mask"], c_w):
                    max_obs_c = max(max_obs_c, _rightmost_active_length(batch["completion_mask"]))
                if sync_multihost:
                    max_obs_c = sync_max_int_across_hosts(max_obs_c)
                _, target_c_w = resolve_dynamic_sequence_widths(
                    prompt_width=p_w,
                    max_comp_width=c_w,
                    max_observed_comp_len=max_obs_c,
                    sequence_length_buckets=sequence_length_buckets,
                    loss_type=loss_type,
                    alignment=alignment,
                )
                target_total_w = p_w + target_c_w
                if target_total_w >= seq_w or (
                    "labels" in batch
                    and _can_slice_2d(batch["labels"], seq_w)
                    and not _labels_tail_is_ignored(batch["labels"], target_total_w, pad_token_id)
                ):
                    return batch, None
                updated = dict(batch)
                for k, v in batch.items():
                    if k in _COMPLETION_ALIGNED_KEYS and _can_slice_2d(v, c_w):
                        updated[k] = _slice_axis1(v, target_c_w)
                    elif k in _CAUSAL_ALIGNED_KEYS and _can_slice_2d(v, seq_w):
                        updated[k] = _slice_axis1(v, target_total_w)
                return updated, target_total_w

            max_obs = max(
                _rightmost_active_length(batch[k])
                for k in ("attention_mask", "loss_mask", "completion_mask")
                if k in batch and _can_slice_2d(batch[k], seq_w)
            )
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            target_w = resolve_dynamic_sequence_length(
                max_length=seq_w,
                max_observed_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                alignment=alignment,
            )
            if target_w >= seq_w or (
                "labels" in batch
                and _can_slice_2d(batch["labels"], seq_w)
                and not _labels_tail_is_ignored(batch["labels"], target_w, pad_token_id)
            ):
                return batch, None
            return {
                k: (_slice_axis1(v, target_w) if k in _CAUSAL_ALIGNED_KEYS and _can_slice_2d(v, seq_w) else v)
                for k, v in batch.items()
            }, target_w

    return batch, None


__all__ = [
    "bucket_right_padded_batch",
    "normalize_sequence_length_buckets",
    "resolve_dynamic_sequence_length",
    "resolve_dynamic_sequence_widths",
    "sync_max_int_across_hosts",
]
