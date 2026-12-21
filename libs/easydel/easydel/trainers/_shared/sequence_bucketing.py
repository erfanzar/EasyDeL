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

"""Shared dynamic sequence-length bucketing utilities for all EasyDeL trainers.

Every trainer inherits :meth:`~easydel.trainers.base_trainer.BaseTrainer.supports_dynamic_sequence_buckets`,
:meth:`~easydel.trainers.base_trainer.BaseTrainer.resolve_dynamic_sequence_widths`,
:meth:`~easydel.trainers.base_trainer.BaseTrainer.resolve_dynamic_sequence_length`,
:meth:`~easydel.trainers.base_trainer.BaseTrainer.bucket_rollout_results`, and
:meth:`~easydel.trainers.base_trainer.BaseTrainer.bucket_training_batch` backed by the
pure, composable helpers in this module so rollout and training-batch bucketing
optimizations apply uniformly across all online and offline trainers.
"""

from __future__ import annotations

import collections.abc
import math
import typing as tp

import jax
import numpy as np

# Standard 2D sequence keys aligned with `input_ids` / `attention_mask`.
_CAUSAL_ALIGNED_KEYS: frozenset[str] = frozenset(
    {
        "input_ids",
        "attention_mask",
        "labels",
        "loss_mask",
        "completion_mask",
        "assistant_masks",
        "action_mask",
        "done_mask",
        "action_end_mask",
        "transition_mask",
        "target_attention_mask",
        "target_action_mask",
        "target_transition_mask",
        "position_ids",
        "token_type_ids",
        "segment_ids",
        "teacher_logits",
        "teacher_logprobs",
        "teacher_top_k_indices",
        "teacher_top_k_logprobs",
        "teacher_topk_idx",
        "teacher_topk_logp",
        "teacher_tail_logp",
        "loss_group_ids",
        "loss_token_weights",
    }
)

# Completion-only 2D/3D keys aligned with `completion_ids` / `completion_mask` along axis 1.
_COMPLETION_ALIGNED_KEYS: frozenset[str] = frozenset(
    {
        "completion_ids",
        "completion_mask",
        "completion_attention_mask",
        "completion_loss_mask",
        "action_mask",
        "action_end_mask",
        "transition_mask",
        "target_attention_mask",
        "target_action_mask",
        "target_transition_mask",
        "old_per_token_logps",
        "ref_per_token_logps",
        "ref_token_logps",
        "sampling_per_token_logps",
        "behavior_per_token_logps",
        "importance_sampling_ratio",
        "sampling_topk_indices",
        "sampling_topk_logps",
        "sn_bridge_shadow_ids",
        "sn_bridge_shadow_deltas",
        "old_logps",
        "behavior_logps",
        "old_values",
        "returns",
        "critic_returns",
        "advantages",
        "rewards",
        "done_mask",
        "completion_weight_versions",
    }
)

_MROPE_POSITION_KEYS: frozenset[str] = frozenset(
    {
        "position_ids",
        "chosen_position_ids",
        "rejected_position_ids",
    }
)

# Paired preference (DPO / ORPO / CPO / BCO / KTO / TPO) chosen/rejected sequence keys.
_CHOSEN_ALIGNED_KEYS: frozenset[str] = frozenset(
    {
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_labels",
        "chosen_loss_mask",
        "chosen_position_ids",
    }
)
_REJECTED_ALIGNED_KEYS: frozenset[str] = frozenset(
    {
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_labels",
        "rejected_loss_mask",
        "rejected_position_ids",
    }
)


def normalize_sequence_length_buckets(raw_buckets: tp.Any) -> tuple[int, ...] | None:
    """Validate and normalize ``sequence_length_buckets`` to a sorted unique tuple of positive ints.

    Accepts ``None``, an iterable of positive integers, or a comma/space-separated string
    such as ``"8192,16384,32768"`` or ``"(8192, 16384)"``.

    Args:
        raw_buckets: Raw config value to normalize.

    Returns:
        Sorted unique tuple of positive ints, or ``None`` if ``raw_buckets`` is ``None``.

    Raises:
        ValueError: If the sequence is empty or contains non-positive or boolean entries.
    """
    if raw_buckets is None:
        return None
    if isinstance(raw_buckets, str):
        parts = [p.strip() for p in raw_buckets.strip("()[] ").replace(",", " ").split() if p.strip()]
        parsed = tuple(int(p) for p in parts)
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
    """Return the global maximum of ``value`` across all JAX processes.

    Zero-overhead pass-through on single-host runtimes (``jax.process_count() <= 1``).
    On multi-host meshes, performs a single-scalar ``process_allgather`` so every host
    selects the identical dynamic sequence bucket shape and avoids collective mismatches.
    """
    local_val = int(value)
    if int(jax.process_count()) <= 1:
        return local_val
    from jax.experimental import multihost_utils

    gathered = np.asarray(
        multihost_utils.process_allgather(np.asarray([local_val], dtype=np.int32), tiled=True),
        dtype=np.int32,
    )
    return int(np.max(gathered))


def _align_bucket(candidate: int, *, alignment: int, max_bound: int) -> int:
    """Round ``candidate`` up to a multiple of ``alignment`` without exceeding ``max_bound``."""
    align = max(1, int(alignment))
    if align <= 1 or candidate >= max_bound:
        return min(int(candidate), int(max_bound))
    aligned = int(math.ceil(candidate / align) * align)
    return min(aligned, int(max_bound))


def resolve_dynamic_sequence_widths(
    *,
    prompt_width: int,
    max_comp_width: int,
    max_observed_comp_len: int,
    sequence_length_buckets: collections.abc.Sequence[int] | None = None,
    loss_type: str | None = None,
    alignment: int = 1,
) -> tuple[int, int]:
    """Select the smallest sequence-length bucket covering ``max_observed_comp_len``.

    Keeps ``prompt_width`` fixed so causal left-padding positions, RoPE offsets,
    and per-token log-probabilities stay identical to the full-budget width,
    while shrinking trailing right-padded completion width down to the smallest
    bucket in ``sequence_length_buckets`` (or automatic powers of two up to
    ``prompt_width + max_comp_width``).

    Automatically returns ``(prompt_width, max_comp_width)`` unchanged for
    ``loss_type == "dr_grpo"``, whose denominator divides by the padded
    completion width ``completion_ids.shape[1]``.

    Args:
        prompt_width: Fixed prompt width ``P`` (tokens).
        max_comp_width: Maximum configured completion width ``C_max`` (tokens).
        max_observed_comp_len: Longest active completion observed in this batch/wave.
        sequence_length_buckets: Optional explicit ascending total-length buckets
            (``P + C``). When ``None``, uses automatic powers of two strictly greater
            than ``P`` up to ``P + C_max``.
        loss_type: Optional RL loss type name (disables shrinking for ``"dr_grpo"``).
        alignment: Optional required total-length alignment (e.g. sequence-parallel
            mesh axis size).

    Returns:
        ``(prompt_width, bucket_comp_width)`` tuple.
    """
    p_w = max(1, int(prompt_width))
    max_c_w = max(1, int(max_comp_width))
    if str(loss_type or "").strip().lower() == "dr_grpo":
        return p_w, max_c_w

    max_total = p_w + max_c_w
    align = max(1, int(alignment))
    if sequence_length_buckets is not None:
        raw_candidates = sorted({int(b) for b in sequence_length_buckets if p_w < int(b) <= max_total})
        buckets = sorted({_align_bucket(b, alignment=align, max_bound=max_total) for b in raw_candidates if b > p_w})
        if not buckets or buckets[-1] < max_total:
            buckets.append(max_total)
    else:
        buckets = []
        b = 1 << p_w.bit_length()
        while b < max_total:
            aligned_b = _align_bucket(b, alignment=align, max_bound=max_total)
            if aligned_b > p_w and (not buckets or aligned_b > buckets[-1]):
                buckets.append(aligned_b)
            b <<= 1
        if not buckets or buckets[-1] < max_total:
            buckets.append(max_total)

    clamped_comp = max(1, min(int(max_observed_comp_len), max_c_w))
    needed_total = p_w + clamped_comp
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
    """Select the smallest single-axis sequence-length bucket covering ``max_observed_len``.

    Used for standard causal-LM / distillation / preference / reward / embedding batches
    whose active tokens are right-padded up to ``max_length``.

    Args:
        max_length: Full padded sequence width of the batch.
        max_observed_len: Rightmost active token position (1-indexed count) in the batch.
        min_length: Lower bound on the chosen bucket length.
        sequence_length_buckets: Optional explicit ascending sequence-length buckets.
            When ``None``, uses automatic powers of two starting from ``max(min_length, 128)``
            up to ``max_length``.
        alignment: Required divisibility (e.g. sequence-parallel mesh axis size).

    Returns:
        Selected bucket length in ``[min_length, max_length]``.
    """
    max_l = max(1, int(max_length))
    min_l = max(1, min(int(min_length), max_l))
    align = max(1, int(alignment))

    if sequence_length_buckets is not None:
        raw_candidates = sorted({int(b) for b in sequence_length_buckets if min_l <= int(b) <= max_l})
        buckets = sorted({_align_bucket(b, alignment=align, max_bound=max_l) for b in raw_candidates})
        if not buckets or buckets[-1] < max_l:
            buckets.append(max_l)
    else:
        buckets = []
        # Default power-of-two ladder starts at 128 (or min_l when smaller/larger)
        # to keep compiled bucket count compact while still yielding big savings on
        # medium/long context budgets (e.g. 128, 256, 512, 1024, 2048, ...).
        start = max(min_l, min(128, max_l))
        b = 1 << (start - 1).bit_length()
        if b < min_l:
            b = min_l
        while b < max_l:
            aligned_b = _align_bucket(b, alignment=align, max_bound=max_l)
            if aligned_b >= min_l and (not buckets or aligned_b > buckets[-1]):
                buckets.append(aligned_b)
            b <<= 1
        if not buckets or buckets[-1] < max_l:
            buckets.append(max_l)

    needed = max(min_l, min(int(max_observed_len), max_l))
    for bucket_len in buckets:
        if bucket_len >= needed:
            return bucket_len
    return max_l


def _iter_local_2d_shards(value: tp.Any) -> list[tuple[np.ndarray, int]]:
    """Yield ``(shard_np, col_start)`` for each unique locally addressable 2D shard of ``value``.

    Inspects ``shard.index[1]`` so sequence-parallel (``sp > 1``) sharding along axis 1
    preserves true global column coordinates rather than silently truncating to ``S // sp``,
    while deduplicating replicated shards across local devices.
    """
    if isinstance(value, jax.Array) and not getattr(value, "is_fully_addressable", True):
        shards = getattr(value, "addressable_shards", None) or ()
        if not shards:
            return []
        result: list[tuple[np.ndarray, int]] = []
        seen_indices: set[tp.Any] = set()
        for shard in shards:
            idx = getattr(shard, "index", None)
            if idx is not None:
                if idx in seen_indices:
                    continue
                seen_indices.add(idx)
                col_start = int(idx[1].start or 0) if len(idx) >= 2 and isinstance(idx[1], slice) else 0
            else:
                col_start = 0
            result.append((np.asarray(shard.data), col_start))
        return result
    return [(np.asarray(jax.device_get(value)), 0)]


def _sync_all_true_across_hosts(flag: bool, *, sync_multihost: bool) -> bool:
    """Return True iff every host reports ``flag == True`` (zero-overhead on single-host)."""
    if not sync_multihost:
        return bool(flag)
    return sync_max_int_across_hosts(0 if flag else 1) == 0


def _rightmost_active_length(mask: tp.Any) -> int:
    """Return the 1-indexed rightmost non-zero position along axis 1 of a 2D mask."""
    shards = _iter_local_2d_shards(mask)
    if not shards:
        shape = getattr(mask, "shape", None)
        if shape is not None and len(shape) == 2 and int(shape[1]) == 0:
            return 0
        return 1
    max_len = 1
    saw_2d = False
    for arr, col_start in shards:
        if arr.ndim != 2 or arr.shape[1] == 0:
            if not saw_2d:
                return int(arr.shape[-1]) if arr.ndim >= 1 else 0
            continue
        saw_2d = True
        if arr.shape[0] == 0:
            continue
        active_cols = np.any(arr != 0, axis=0)
        nz = np.flatnonzero(active_cols)
        if nz.size > 0:
            max_len = max(max_len, col_start + int(nz[-1]) + 1)
    return max_len


def _labels_tail_is_ignored(labels: tp.Any, cutoff: int, pad_token_id: int | None) -> bool:
    """Return True iff every label at global positions ``>= cutoff`` is ignored (``-100`` or pad)."""
    for arr, col_start in _iter_local_2d_shards(labels):
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        local_cutoff = max(0, int(cutoff) - col_start)
        if local_cutoff >= arr.shape[1]:
            continue
        tail = arr[:, local_cutoff:]
        ignored = tail == -100
        if pad_token_id is not None:
            ignored = ignored | (tail == int(pad_token_id))
        if not bool(np.all(ignored)):
            return False
    return True


def _mask_tail_is_zero(mask: tp.Any, cutoff: int) -> bool:
    """Return True iff every mask entry at global positions ``>= cutoff`` is zero."""
    for arr, col_start in _iter_local_2d_shards(mask):
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        local_cutoff = max(0, int(cutoff) - col_start)
        if local_cutoff >= arr.shape[1]:
            continue
        if not bool(np.all(arr[:, local_cutoff:] == 0)):
            return False
    return True


def _is_mrope_position_ids(key: str, value: tp.Any, batch_size: int | None, expected_width: int) -> bool:
    """Return True for rank-3 mRoPE position IDs shaped ``(3, batch, seq_len)``."""
    if key not in _MROPE_POSITION_KEYS:
        return False
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) != 3 or int(shape[0]) != 3:
        return False
    if batch_size is not None and int(shape[1]) != int(batch_size):
        return False
    return int(shape[2]) == int(expected_width)


def _slice_axis1(value: tp.Any, width: int) -> tp.Any:
    """Slice an array-like along axis 1 to ``:width`` while preserving array type."""
    return value[:, :width]


def _can_slice_2d(value: tp.Any, expected_width: int, *, key: str | None = None) -> bool:
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) < 2:
        return False
    # Never slice rank-3 mRoPE position_ids (3, B, S) along axis 1 (the batch axis).
    if key in _MROPE_POSITION_KEYS and len(shape) == 3 and int(shape[0]) == 3:
        return False
    return int(shape[1]) == int(expected_width)


def _maybe_slice_aligned_value(
    key: str,
    value: tp.Any,
    *,
    expected_width: int,
    target_width: int,
    batch_size: int | None = None,
) -> tuple[bool, tp.Any]:
    """Slice ``value`` along its sequence axis (axis 2 for mRoPE 3D position_ids, else axis 1)."""
    if _is_mrope_position_ids(key, value, batch_size, expected_width):
        return True, value[:, :, :target_width]
    if _can_slice_2d(value, expected_width, key=key):
        return True, _slice_axis1(value, target_width)
    return False, value


def bucket_right_padded_batch(
    batch: dict[str, tp.Any],
    *,
    sequence_length_buckets: collections.abc.Sequence[int] | None = None,
    alignment: int = 1,
    loss_type: str | None = None,
    pad_token_id: int | None = None,
    sync_multihost: bool = True,
) -> tuple[dict[str, tp.Any], int | None]:
    """Safely trim trailing right-padding in a trainer batch to the tightest dynamic bucket.

    Handles three standard EasyDeL batch layouts without mutating ``batch`` in place:

    1. **Separate prompt + completion RL batches** (``prompt_ids`` + ``completion_ids`` +
       ``completion_mask``/``completion_attention_mask``): keeps ``prompt_ids`` fixed and
       snaps the completion dimension via :func:`resolve_dynamic_sequence_widths`.
    2. **Paired preference batches** (``chosen_input_ids``/``chosen_attention_mask`` and
       ``rejected_input_ids``/``rejected_attention_mask``): snaps both chosen and rejected
       right-padded sequences together to one shared bucket width (never touching left-padded
       ``prompt_input_ids``).
    3. **Standard causal-LM / distillation / PPO / reward / embedding batches**
       (``input_ids`` + ``attention_mask``, optionally accompanied by shorter completion-only
       tensors like PPO's ``completion_mask``/``advantages``/``returns``/``old_values``/``old_logps``):
       verifies that trailing tokens beyond the target bucket have zero ``attention_mask``
       and ignored ``labels`` before slicing all aligned arrays atomically.

    Left-padded tensors have active tokens at the right edge, so ``max_observed_len == seq_len``
    and they are left untouched automatically.

    Args:
        batch: Mapping of tensor names to arrays.
        sequence_length_buckets: Optional explicit ascending sequence-length buckets.
        alignment: Required divisibility (e.g. sequence-parallel axis size).
        loss_type: Optional RL loss type (``"dr_grpo"`` disables completion shrinking).
        pad_token_id: Optional pad token ID considered ignored in ``labels``.
        sync_multihost: Synchronize the chosen active length across JAX hosts when
            ``jax.process_count() > 1``.

    Returns:
        ``(bucketed_batch, effective_seq_length)`` where ``effective_seq_length`` is the
        bucketed total sequence width when trimming occurred (or ``None`` if unchanged).
    """
    if not isinstance(batch, collections.abc.Mapping) or not batch:
        return batch, None

    # Layout 1: Prompt + completion RL batch (GRPO / GSPO / AgentFlow / SSD / NashMD / etc.)
    if "prompt_ids" in batch and "completion_ids" in batch:
        prompt_ids = batch["prompt_ids"]
        comp_ids = batch["completion_ids"]
        if getattr(prompt_ids, "ndim", 0) == 2 and getattr(comp_ids, "ndim", 0) == 2 and int(comp_ids.shape[1]) > 0:
            prompt_w = int(prompt_ids.shape[1])
            comp_w = int(comp_ids.shape[1])
            mask_key = (
                "completion_attention_mask"
                if "completion_attention_mask" in batch and _can_slice_2d(batch["completion_attention_mask"], comp_w)
                else (
                    "completion_mask"
                    if "completion_mask" in batch and _can_slice_2d(batch["completion_mask"], comp_w)
                    else None
                )
            )
            if mask_key is None:
                return batch, None
            max_obs = _rightmost_active_length(batch[mask_key])
            if (
                "completion_mask" in batch
                and mask_key != "completion_mask"
                and _can_slice_2d(batch["completion_mask"], comp_w)
            ):
                max_obs = max(max_obs, _rightmost_active_length(batch["completion_mask"]))
            # SDPO / SDFT batches carry teacher_ids/teacher_mask of shape (B, P_t + C).
            # Their completion suffix must shrink by the exact same delta as completion_ids
            # so derived teacher_prompt_length = teacher_ids.shape[1] - completion_ids.shape[1]
            # stays invariant.
            has_teacher_pair = "teacher_ids" in batch or "teacher_mask" in batch
            teacher_w: int | None = None
            if has_teacher_pair:
                t_ids = batch.get("teacher_ids")
                t_mask = batch.get("teacher_mask")
                if (
                    t_ids is None
                    or t_mask is None
                    or getattr(t_ids, "ndim", 0) != 2
                    or getattr(t_mask, "ndim", 0) != 2
                    or int(t_ids.shape[1]) != int(t_mask.shape[1])
                    or int(t_ids.shape[1]) < comp_w
                ):
                    return batch, None
                teacher_w = int(t_ids.shape[1])
                teacher_prompt_w = teacher_w - comp_w
                teacher_obs_comp = max(1, _rightmost_active_length(t_mask) - teacher_prompt_w)
                max_obs = max(max_obs, teacher_obs_comp)
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            _, target_comp_w = resolve_dynamic_sequence_widths(
                prompt_width=prompt_w,
                max_comp_width=comp_w,
                max_observed_comp_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                loss_type=loss_type,
                alignment=alignment,
            )
            if target_comp_w >= comp_w:
                return batch, None
            target_teacher_w: int | None = None
            if has_teacher_pair and teacher_w is not None:
                target_teacher_w = teacher_w - (comp_w - target_comp_w)
                if target_teacher_w <= 0:
                    return batch, None
                teacher_tail_ok = _mask_tail_is_zero(batch["teacher_mask"], target_teacher_w)
                if not _sync_all_true_across_hosts(teacher_tail_ok, sync_multihost=sync_multihost):
                    return batch, None
            total_w = prompt_w + comp_w
            target_total_w = prompt_w + target_comp_w
            comp_batch_size = int(comp_ids.shape[0])
            updated = dict(batch)
            for key, val in batch.items():
                if key in _COMPLETION_ALIGNED_KEYS and _can_slice_2d(val, comp_w, key=key):
                    updated[key] = _slice_axis1(val, target_comp_w)
                elif key in _CAUSAL_ALIGNED_KEYS and key not in _COMPLETION_ALIGNED_KEYS:
                    did_slice, sliced = _maybe_slice_aligned_value(
                        key, val, expected_width=total_w, target_width=target_total_w, batch_size=comp_batch_size
                    )
                    if did_slice:
                        updated[key] = sliced
                elif key == "sequences" and _can_slice_2d(val, total_w, key=key):
                    updated[key] = _slice_axis1(val, target_total_w)
            if target_teacher_w is not None:
                updated["teacher_ids"] = _slice_axis1(batch["teacher_ids"], target_teacher_w)
                updated["teacher_mask"] = _slice_axis1(batch["teacher_mask"], target_teacher_w)
            return updated, target_total_w
        return batch, None

    # Layout 2: Paired preference batch (DPO / ORPO / CPO / BCO / KTO)
    if "chosen_attention_mask" in batch and "rejected_attention_mask" in batch:
        chosen_mask = batch["chosen_attention_mask"]
        rejected_mask = batch["rejected_attention_mask"]
        if (
            getattr(chosen_mask, "ndim", 0) == 2
            and getattr(rejected_mask, "ndim", 0) == 2
            and int(chosen_mask.shape[1]) == int(rejected_mask.shape[1])
            and int(chosen_mask.shape[1]) > 0
        ):
            seq_w = int(chosen_mask.shape[1])
            pref_batch_size = int(chosen_mask.shape[0])
            max_obs = max(_rightmost_active_length(chosen_mask), _rightmost_active_length(rejected_mask))
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            target_w = resolve_dynamic_sequence_length(
                max_length=seq_w,
                max_observed_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                alignment=alignment,
            )
            if target_w >= seq_w:
                return batch, None
            tail_ok = True
            if "chosen_labels" in batch and not _labels_tail_is_ignored(batch["chosen_labels"], target_w, pad_token_id):
                tail_ok = False
            if (
                tail_ok
                and "rejected_labels" in batch
                and not _labels_tail_is_ignored(batch["rejected_labels"], target_w, pad_token_id)
            ):
                tail_ok = False
            if not _sync_all_true_across_hosts(tail_ok, sync_multihost=sync_multihost):
                return batch, None
            updated = dict(batch)
            for key, val in batch.items():
                if key in _CHOSEN_ALIGNED_KEYS or key in _REJECTED_ALIGNED_KEYS:
                    did_slice, sliced = _maybe_slice_aligned_value(
                        key, val, expected_width=seq_w, target_width=target_w, batch_size=pref_batch_size
                    )
                    if did_slice:
                        updated[key] = sliced
            return updated, target_w
        return batch, None

    # Layout 3: Standard causal-LM / distillation / PPO / reward / embedding batch
    if "input_ids" in batch and "attention_mask" in batch:
        input_ids = batch["input_ids"]
        attn_mask = batch["attention_mask"]
        if (
            getattr(input_ids, "ndim", 0) == 2
            and getattr(attn_mask, "ndim", 0) == 2
            and int(input_ids.shape[1]) == int(attn_mask.shape[1])
            and int(input_ids.shape[1]) > 0
        ):
            seq_w = int(input_ids.shape[1])
            causal_batch_size = int(input_ids.shape[0])
            # Detect PPO / OnlineActorCritic combined batches where input_ids has length P + C
            # (or L) while completion_mask / action_mask / advantages / returns / old_values / old_logps
            # have width C < seq_w. Exclude width-1 broadcast tensors like (B, 1) advantages/rewards
            # unless seq_w == 2 (where L - 1 == 1 is genuine).
            comp_keys_present = [
                k
                for k in _COMPLETION_ALIGNED_KEYS
                if k in batch
                and getattr(batch[k], "ndim", 0) >= 2
                and int(batch[k].shape[0]) == causal_batch_size
                and 0 < int(batch[k].shape[1]) < seq_w
                and (int(batch[k].shape[1]) > 1 or seq_w == 2)
            ]
            if comp_keys_present:
                comp_widths = {int(batch[k].shape[1]) for k in comp_keys_present}
                if len(comp_widths) != 1:
                    return batch, None
                comp_w = next(iter(comp_widths))
                prompt_w = seq_w - comp_w
                if prompt_w <= 0:
                    return batch, None
                max_obs_total = _rightmost_active_length(attn_mask)
                max_obs_comp = max(1, max_obs_total - prompt_w)
                if "completion_mask" in batch and _can_slice_2d(batch["completion_mask"], comp_w, key="completion_mask"):
                    max_obs_comp = max(max_obs_comp, _rightmost_active_length(batch["completion_mask"]))
                if "action_mask" in batch and _can_slice_2d(batch["action_mask"], comp_w, key="action_mask"):
                    max_obs_comp = max(max_obs_comp, _rightmost_active_length(batch["action_mask"]))
                if sync_multihost:
                    max_obs_comp = sync_max_int_across_hosts(max_obs_comp)
                _, target_comp_w = resolve_dynamic_sequence_widths(
                    prompt_width=prompt_w,
                    max_comp_width=comp_w,
                    max_observed_comp_len=max_obs_comp,
                    sequence_length_buckets=sequence_length_buckets,
                    loss_type=loss_type,
                    alignment=alignment,
                )
                target_total_w = prompt_w + target_comp_w
                if target_total_w >= seq_w:
                    return batch, None
                tail_ok = True
                if "labels" in batch and _can_slice_2d(batch["labels"], seq_w, key="labels"):
                    tail_ok = _labels_tail_is_ignored(batch["labels"], target_total_w, pad_token_id)
                if not _sync_all_true_across_hosts(tail_ok, sync_multihost=sync_multihost):
                    return batch, None
                updated = dict(batch)
                for key, val in batch.items():
                    if key in _COMPLETION_ALIGNED_KEYS and _can_slice_2d(val, comp_w, key=key):
                        updated[key] = _slice_axis1(val, target_comp_w)
                    elif key in _CAUSAL_ALIGNED_KEYS:
                        did_slice, sliced = _maybe_slice_aligned_value(
                            key, val, expected_width=seq_w, target_width=target_total_w, batch_size=causal_batch_size
                        )
                        if did_slice:
                            updated[key] = sliced
                return updated, target_total_w

            max_obs = _rightmost_active_length(attn_mask)
            for extra_mask_key in ("loss_mask", "completion_mask", "assistant_masks"):
                if extra_mask_key in batch and _can_slice_2d(batch[extra_mask_key], seq_w, key=extra_mask_key):
                    max_obs = max(max_obs, _rightmost_active_length(batch[extra_mask_key]))
            if sync_multihost:
                max_obs = sync_max_int_across_hosts(max_obs)
            target_w = resolve_dynamic_sequence_length(
                max_length=seq_w,
                max_observed_len=max_obs,
                sequence_length_buckets=sequence_length_buckets,
                alignment=alignment,
            )
            if target_w >= seq_w:
                return batch, None
            tail_ok = True
            if "labels" in batch and _can_slice_2d(batch["labels"], seq_w, key="labels"):
                tail_ok = _labels_tail_is_ignored(batch["labels"], target_w, pad_token_id)
            if not _sync_all_true_across_hosts(tail_ok, sync_multihost=sync_multihost):
                return batch, None
            updated = dict(batch)
            for key, val in batch.items():
                if key in _CAUSAL_ALIGNED_KEYS:
                    did_slice, sliced = _maybe_slice_aligned_value(
                        key, val, expected_width=seq_w, target_width=target_w, batch_size=causal_batch_size
                    )
                    if did_slice:
                        updated[key] = sliced
            return updated, target_w

    return batch, None


__all__ = [
    "bucket_right_padded_batch",
    "normalize_sequence_length_buckets",
    "resolve_dynamic_sequence_length",
    "resolve_dynamic_sequence_widths",
    "sync_max_int_across_hosts",
]
