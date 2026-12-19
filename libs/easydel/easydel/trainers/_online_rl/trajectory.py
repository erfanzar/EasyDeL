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
"""Immutable online-RL trajectory records and mask-preserving collation."""

from __future__ import annotations

import types
import typing as tp
from dataclasses import dataclass, field

import numpy as np

SpanKind = tp.Literal["prompt", "action", "observation", "compaction", "resume"]
SegmentKind = tp.Literal["execution", "compaction"]
PaddingSide = tp.Literal["left", "right"]
TruncationSide = tp.Literal["left", "right"]

_SPAN_KINDS = frozenset({"prompt", "action", "observation", "compaction", "resume"})
_SEGMENT_KINDS = frozenset({"execution", "compaction"})


def _readonly_array(value: np.ndarray | tp.Sequence[tp.Any], *, dtype: np.dtype) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.flags.writeable = False
    return result


def _validate_collation_options(max_length: int, padding_side: str, truncation_side: str) -> None:
    if max_length < 2:
        raise ValueError(f"max_length must be at least 2, got {max_length}")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
    if truncation_side not in {"left", "right"}:
        raise ValueError(f"truncation_side must be 'left' or 'right', got {truncation_side!r}")


@dataclass(frozen=True, slots=True)
class TrajectorySpan:
    """One semantically homogeneous token span in a rollout."""

    start: int
    stop: int
    kind: SpanKind
    segment_id: int | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError(f"span bounds must satisfy 0 <= start < stop; got [{self.start}, {self.stop})")
        if self.kind not in _SPAN_KINDS:
            raise ValueError(f"unsupported span kind {self.kind!r}")
        if self.segment_id is not None and self.segment_id < 0:
            raise ValueError(f"segment_id must be non-negative, got {self.segment_id}")

    @property
    def length(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True, slots=True)
class TrajectorySegment:
    """One execution or policy-generated compaction segment."""

    segment_id: int
    start: int
    stop: int
    kind: SegmentKind = "execution"
    is_terminal: bool = False

    def __post_init__(self) -> None:
        if self.segment_id < 0:
            raise ValueError(f"segment_id must be non-negative, got {self.segment_id}")
        if self.start < 0 or self.stop <= self.start:
            raise ValueError(f"segment bounds must satisfy 0 <= start < stop; got [{self.start}, {self.stop})")
        if self.kind not in _SEGMENT_KINDS:
            raise ValueError(f"unsupported segment kind {self.kind!r}")

    @property
    def length(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True, slots=True, eq=False)
class OnlineRLTrajectory:
    """Immutable token-level record for a single online-RL episode."""

    input_ids: np.ndarray
    attention_mask: np.ndarray
    action_mask: np.ndarray
    rewards: np.ndarray
    behavior_logps: np.ndarray | None = None
    transition_mask: np.ndarray | None = None
    spans: tuple[TrajectorySpan, ...] = ()
    segments: tuple[TrajectorySegment, ...] = ()
    trajectory_id: int | None = None
    policy_version: int = 0
    metadata: tp.Mapping[str, tp.Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        input_ids = _readonly_array(self.input_ids, dtype=np.dtype(np.int64))
        attention_mask = _readonly_array(self.attention_mask, dtype=np.dtype(np.bool_))
        action_mask = _readonly_array(self.action_mask, dtype=np.dtype(np.bool_))
        rewards = _readonly_array(self.rewards, dtype=np.dtype(np.float32))
        behavior_logps = (
            None if self.behavior_logps is None else _readonly_array(self.behavior_logps, dtype=np.dtype(np.float32))
        )

        arrays = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "action_mask": action_mask,
            "rewards": rewards,
        }
        if behavior_logps is not None:
            arrays["behavior_logps"] = behavior_logps
        for name, val in arrays.items():
            if val.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional, got shape {val.shape}")
        length = input_ids.shape[0]
        if any(val.shape[0] != length for val in arrays.values()):
            shapes = {k: v.shape for k, v in arrays.items()}
            raise ValueError(f"all token arrays must have identical lengths, got {shapes}")
        if length == 0:
            raise ValueError("a trajectory must contain at least one token")
        if np.any(action_mask & ~attention_mask):
            raise ValueError("action_mask cannot select tokens outside attention_mask")
        if not np.all(np.isfinite(rewards)):
            raise ValueError("rewards must contain only finite values")
        if behavior_logps is not None and not np.all(np.isfinite(behavior_logps)):
            raise ValueError("behavior_logps must contain only finite values")

        spans, segments = tuple(self.spans), tuple(self.segments)
        self._validate_regions(spans, length, "span")
        self._validate_regions(segments, length, "segment")
        seg_ids = [s.segment_id for s in segments]
        if len(set(seg_ids)) != len(seg_ids):
            raise ValueError("segment IDs must be unique within a trajectory")
        known_segs = set(seg_ids)
        for span in spans:
            if span.segment_id is not None and span.segment_id not in known_segs:
                raise ValueError(f"span references unknown segment_id {span.segment_id}")

        if self.transition_mask is None:
            transition_mask = np.zeros(length, dtype=np.bool_)
            act_pos = np.flatnonzero(action_mask)
            if act_pos.size > 1:
                if segments:
                    tok_segs = np.full(length, -1, dtype=np.int32)
                    for seg in segments:
                        tok_segs[seg.start : seg.stop] = seg.segment_id
                    cur_s, nxt_s = tok_segs[act_pos[:-1]], tok_segs[act_pos[1:]]
                    transition_mask[act_pos[:-1]] = (cur_s >= 0) & (cur_s == nxt_s)
                else:
                    transition_mask[act_pos[:-1]] = True
            transition_mask.flags.writeable = False
        else:
            transition_mask = _readonly_array(self.transition_mask, dtype=np.dtype(np.bool_))
            if transition_mask.ndim != 1 or transition_mask.shape[0] != length:
                raise ValueError(
                    "transition_mask must be one-dimensional and match input_ids; "
                    f"got {transition_mask.shape} and {input_ids.shape}"
                )
            if np.any(transition_mask & ~action_mask):
                raise ValueError("transition_mask can only select action tokens")

        if self.trajectory_id is not None and self.trajectory_id < 0:
            raise ValueError(f"trajectory_id must be non-negative when set, got {self.trajectory_id}")
        if self.policy_version < 0:
            raise ValueError(f"policy_version must be non-negative, got {self.policy_version}")

        for attr, val in (
            ("input_ids", input_ids),
            ("attention_mask", attention_mask),
            ("action_mask", action_mask),
            ("rewards", rewards),
            ("behavior_logps", behavior_logps),
            ("transition_mask", transition_mask),
            ("spans", spans),
            ("segments", segments),
            ("metadata", types.MappingProxyType(dict(self.metadata))),
        ):
            object.__setattr__(self, attr, val)

    @staticmethod
    def _validate_regions(
        regions: tuple[TrajectorySpan, ...] | tuple[TrajectorySegment, ...], trajectory_length: int, name: str
    ) -> None:
        prev_stop = 0
        for reg in regions:
            if reg.stop > trajectory_length:
                raise ValueError(f"{name} [{reg.start}, {reg.stop}) exceeds trajectory length {trajectory_length}")
            if reg.start < prev_stop:
                raise ValueError(f"{name}s must be ordered and non-overlapping")
            prev_stop = reg.stop

    @property
    def length(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def optimized_token_count(self) -> int:
        return int(np.count_nonzero(self.action_mask))

    def segment_ids(self) -> np.ndarray:
        """Materialize read-only token-aligned segment IDs (``-1`` outside declared segments)."""
        ids = np.full(self.length, -1, dtype=np.int32)
        if self.segments:
            for seg in self.segments:
                ids[seg.start : seg.stop] = seg.segment_id
        else:
            ids[self.attention_mask] = 0
        ids.flags.writeable = False
        return ids


def _truncate_trajectory(
    trajectory: OnlineRLTrajectory, *, max_length: int, truncation_side: TruncationSide
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice one trajectory and sever transitions whose successor was truncated."""
    length = trajectory.length
    start, stop = (
        (0, length)
        if length <= max_length
        else ((0, max_length) if truncation_side == "right" else (length - max_length, length))
    )
    input_ids = np.array(trajectory.input_ids[start:stop], copy=True)
    attention_mask = np.array(trajectory.attention_mask[start:stop], copy=True)
    action_mask = np.array(trajectory.action_mask[start:stop], copy=True)
    rewards = np.array(trajectory.rewards[start:stop], copy=True)
    transition_mask = np.array(trajectory.transition_mask[start:stop], copy=True)
    segment_ids = np.array(trajectory.segment_ids()[start:stop], copy=True)
    behavior_logps = np.full(stop - start, np.nan, dtype=np.float32)
    if trajectory.behavior_logps is not None:
        behavior_logps[action_mask] = np.asarray(trajectory.behavior_logps[start:stop], dtype=np.float32)[action_mask]

    retained = np.flatnonzero(action_mask)
    if retained.size:
        last_local = int(retained[-1])
        if np.any(np.flatnonzero(trajectory.action_mask) > start + last_local):
            transition_mask[last_local] = False
    return input_ids, attention_mask, action_mask, rewards, behavior_logps, transition_mask, segment_ids


def collate_trajectories(
    trajectories: tp.Sequence[OnlineRLTrajectory],
    *,
    max_length: int,
    pad_token_id: int,
    padding_side: PaddingSide = "right",
    truncation_side: TruncationSide = "right",
) -> dict[str, np.ndarray]:
    """Pad trajectories and expose both token- and target-aligned training arrays."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty")
    _validate_collation_options(max_length, padding_side, truncation_side)

    b = len(trajectories)
    input_ids = np.full((b, max_length), pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((b, max_length), dtype=np.bool_)
    action_mask = np.zeros((b, max_length), dtype=np.bool_)
    rewards = np.zeros((b, max_length), dtype=np.float32)
    behavior_logps = np.full((b, max_length), np.nan, dtype=np.float32)
    transition_mask = np.zeros((b, max_length), dtype=np.bool_)
    segment_ids = np.full((b, max_length), -1, dtype=np.int32)
    policy_versions = np.empty((b,), dtype=np.int64)
    trajectory_ids = np.empty((b,), dtype=np.int64)
    lengths = np.empty((b,), dtype=np.int32)
    reserved = {int(t.trajectory_id) for t in trajectories if t.trajectory_id is not None}
    next_auto_id = 0

    for row, traj in enumerate(trajectories):
        parts = _truncate_trajectory(traj, max_length=max_length, truncation_side=truncation_side)
        row_len = parts[0].shape[0]
        dst = slice(max_length - row_len, max_length) if padding_side == "left" else slice(0, row_len)
        for arr, val in zip(
            (input_ids, attention_mask, action_mask, rewards, behavior_logps, transition_mask, segment_ids),
            parts,
            strict=True,
        ):
            arr[row, dst] = val
        if traj.trajectory_id is None:
            while next_auto_id in reserved:
                next_auto_id += 1
            trajectory_ids[row] = next_auto_id
            reserved.add(next_auto_id)
            next_auto_id += 1
        else:
            trajectory_ids[row] = traj.trajectory_id
        policy_versions[row], lengths[row] = traj.policy_version, row_len

    valid_pair = attention_mask[:, :-1] & attention_mask[:, 1:]
    target_action = action_mask[:, 1:] & valid_pair
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "action_mask": action_mask,
        "rewards": rewards,
        "behavior_logps": behavior_logps,
        "transition_mask": transition_mask,
        "segment_ids": segment_ids,
        "trajectory_ids": trajectory_ids,
        "policy_versions": policy_versions,
        "lengths": lengths,
        "target_ids": input_ids[:, 1:],
        "target_attention_mask": valid_pair,
        "target_action_mask": target_action,
        "target_rewards": rewards[:, 1:],
        "target_behavior_logps": behavior_logps[:, 1:],
        "target_transition_mask": transition_mask[:, 1:] & target_action,
        "target_segment_ids": segment_ids[:, 1:],
    }


@dataclass(frozen=True, slots=True)
class OnlineRLTrajectoryCollator:
    """Callable configuration wrapper around :func:`collate_trajectories`."""

    max_length: int
    pad_token_id: int
    padding_side: PaddingSide = "right"
    truncation_side: TruncationSide = "right"

    def __post_init__(self) -> None:
        _validate_collation_options(self.max_length, self.padding_side, self.truncation_side)

    def __call__(self, trajectories: tp.Sequence[OnlineRLTrajectory]) -> dict[str, np.ndarray]:
        return collate_trajectories(
            trajectories,
            max_length=self.max_length,
            pad_token_id=self.pad_token_id,
            padding_side=self.padding_side,
            truncation_side=self.truncation_side,
        )


__all__ = (
    "OnlineRLTrajectory",
    "OnlineRLTrajectoryCollator",
    "PaddingSide",
    "SegmentKind",
    "SpanKind",
    "TrajectorySegment",
    "TrajectorySpan",
    "TruncationSide",
    "collate_trajectories",
)
