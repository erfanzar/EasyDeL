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

"""Scheduler-to-runner sequence-state synchronization for eSurge."""

from __future__ import annotations

import copy
import typing

import numpy as np
from eformer.loggings import get_logger

from ..core.dp_sharding import dp_shard_for_page_id, pages_per_dp_shard
from .states import CachedRequestState

if typing.TYPE_CHECKING:
    from ..scheduler import SchedulerOutput
    from .async_types import AsyncPreResults
    from .sequence_buffer import SequenceBuffer
    from .slot_pool import RecurrentSlotPool

logger = get_logger("eSurge")


def _clear_prefill_helpers(
    req_state: CachedRequestState,
    *,
    clear_rope_deltas: bool = False,
    clear_token_types: bool = False,
) -> None:
    """Drop cached VLM prefill helper arrays from ``req_state``."""
    req_state.prefill_inputs_embeds = None
    req_state.prefill_position_ids = None
    req_state.prefill_visual_pos_masks = None
    req_state.prefill_deepstack_visual_embeds = None
    if clear_rope_deltas:
        req_state.prefill_rope_deltas = None
    if clear_token_types:
        req_state.token_types = None


class SequenceStateSync:
    """Synchronizes runner request/sequence state with scheduler output."""

    def __init__(
        self,
        *,
        sequence_buffer: SequenceBuffer,
        requests: dict[str, CachedRequestState],
        slot_pool: RecurrentSlotPool,
        metadata: typing.Any,
        executor_manager: typing.Any,
        max_model_len: int,
        spec_decode_recurrent_candidates: bool,
        spec_recurrent_commit_cpu: np.ndarray,
        pending_spec_recurrent_commit_by_req: dict[str, int],
        defer_row_clears: bool = False,
    ) -> None:
        """Capture the live state handles this synchronizer operates on."""
        self.defer_row_clears = bool(defer_row_clears)
        self.sequence_buffer = sequence_buffer
        self.requests = requests
        self.slot_pool = slot_pool
        self.metadata = metadata
        self.executor_manager = executor_manager
        self.max_model_len = int(max_model_len)
        self.spec_decode_recurrent_candidates = bool(spec_decode_recurrent_candidates)
        self.spec_recurrent_commit_cpu = spec_recurrent_commit_cpu
        self.pending_spec_recurrent_commit_by_req = pending_spec_recurrent_commit_by_req

    def _trim_empty_slots(self, *, clear_when_empty: bool = False) -> None:
        """Trim trailing empty rows on the sequence buffer when supported."""
        if hasattr(self.sequence_buffer, "trim_trailing_empty_slots"):
            self.sequence_buffer.trim_trailing_empty_slots()
        elif clear_when_empty and self.sequence_buffer.num_reqs == 0:
            self.sequence_buffer.req_ids.clear()
            self.sequence_buffer.req_output_token_ids.clear()

    def _partition_decode_first(
        self,
        lo: int,
        hi: int,
        scheduled_tokens: typing.Mapping[str, int],
        *,
        skip_right_none: bool = False,
    ) -> None:
        """Partition ``[lo, hi)`` in place so single-token decode rows precede prefill rows."""
        req_ids = self.sequence_buffer.req_ids
        computed = self.sequence_buffer.num_computed_tokens
        i, j = lo, hi - 1
        while i < j:
            i_req_id = req_ids[i]
            j_req_id = req_ids[j]
            if i_req_id is None:
                break
            if j_req_id is None:
                if skip_right_none:
                    j -= 1
                    continue
                break
            i_is_decode = scheduled_tokens.get(i_req_id, 0) == 1 and computed[i] > 0
            j_is_decode = scheduled_tokens.get(j_req_id, 0) == 1 and computed[j] > 0
            if i_is_decode:
                i += 1
            elif not j_is_decode:
                j -= 1
            else:
                self.sequence_buffer.swap_states(i, j)
                i += 1
                j -= 1

    def update_states(self, scheduler_output: SchedulerOutput) -> bool:
        """Reconcile runner tracking, sequence buffer, and recurrent slots with ``scheduler_output``.

        Returns:
            ``True`` if requests were added, finished, or preempted.
        """
        dp_size = int(getattr(self.metadata, "data_parallel_size", 1) or 1)
        pages_per_shard_opt = pages_per_dp_shard(int(getattr(self.metadata, "num_pages", 0) or 0), dp_size)
        use_dp_local_rows = (
            dp_size > 1
            and int(self.sequence_buffer.max_num_reqs) > 0
            and int(self.sequence_buffer.max_num_reqs) % dp_size == 0
            and pages_per_shard_opt is not None
        )
        rows_per_shard = int(self.sequence_buffer.max_num_reqs) // dp_size if use_dp_local_rows else 0
        pages_per_shard = int(pages_per_shard_opt or 0) if use_dp_local_rows else 0

        def infer_req_shard(page_ids: tuple[list[int], ...]) -> int | None:
            if not use_dp_local_rows or pages_per_shard <= 0:
                return None
            inferred: int | None = None
            for group_ids in page_ids:
                for pid in group_ids:
                    if int(pid) <= 0:
                        continue
                    shard = dp_shard_for_page_id(int(pid), pages_per_shard, dp_size)
                    if shard is None:
                        continue
                    if inferred is None:
                        inferred = shard
                    elif inferred != shard:
                        return None
            return inferred

        for req_id, dp_rank in getattr(scheduler_output, "req_id_to_dp_rank", {}).items():
            self.slot_pool.dp_rank_by_req[str(req_id)] = int(dp_rank)

        # 1-2) Remove finished and preempted requests from tracking, slot pool, and sequence buffer.
        removed_recurrent_slots: list[int] = []
        removed_req_indices: list[int] = []
        removed_req_index_by_id: dict[str, int] = {}

        def _evict_req(req_id: str, *, forget_rank: bool) -> int | None:
            slot = self.slot_pool.release_slot(str(req_id), forget_rank=forget_rank)
            if slot is not None:
                removed_recurrent_slots.extend(self.slot_pool.group_slots(int(slot)))
            self.pending_spec_recurrent_commit_by_req.pop(str(req_id), None)
            req_index = self.sequence_buffer.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)
            return req_index

        for req_id in sorted(scheduler_output.finished_req_ids):
            finished_req = self.requests.pop(req_id, None)
            if finished_req is not None:
                if isinstance(finished_req, CachedRequestState):
                    # Detach instead of mutating shared features in place so queued siblings keep raw media.
                    finished_req.clear_vision_data(detach_features=True)
                elif hasattr(finished_req, "clear_vision_data"):
                    finished_req.clear_vision_data()
                _clear_prefill_helpers(finished_req, clear_rope_deltas=True, clear_token_types=True)
            _evict_req(req_id, forget_rank=True)

        for req_id in sorted(scheduler_output.preempted_req_ids):
            req_index = _evict_req(req_id, forget_rank=False)
            if req_index is not None:
                removed_req_index_by_id[req_id] = req_index

        # 3) Clear recurrent state and spec commit scratch for freed slots.
        slots_to_clear = removed_recurrent_slots if self.slot_pool.is_enabled() else removed_req_indices
        if slots_to_clear and (self.slot_pool.is_enabled() or not self.defer_row_clears):
            self.executor_manager.clear_recurrent_slots(slots_to_clear)
        if self.spec_decode_recurrent_candidates and removed_req_indices:
            limit = int(self.spec_recurrent_commit_cpu.shape[1])
            for req_index in removed_req_indices:
                if 0 <= int(req_index) < limit:
                    self.spec_recurrent_commit_cpu[:, int(req_index)] = 0

        # 4) Register newly scheduled requests.
        req_ids_to_add: list[str] = []
        for new_req_data in scheduler_output.scheduled_new_reqs:
            if new_req_data.sampling_params is None:
                raise ValueError("Pooling not supported in TPU")
            req_id = new_req_data.req_id
            if new_req_data.dp_rank is not None:
                self.slot_pool.dp_rank_by_req[str(req_id)] = int(new_req_data.dp_rank)
            self.requests[req_id] = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                sampling_params=new_req_data.sampling_params,
                generator=None,
                page_ids=tuple(list(ids) for ids in new_req_data.page_ids),
                num_computed_tokens=new_req_data.num_computed_tokens,
                output_token_ids=[],
                pixel_values=new_req_data.pixel_values,
                image_grid_thw=new_req_data.image_grid_thw,
                pixel_values_videos=new_req_data.pixel_values_videos,
                video_grid_thw=new_req_data.video_grid_thw,
                mm_features=[copy.copy(feat) for feat in new_req_data.mm_features] if new_req_data.mm_features else [],
            )
            req_ids_to_add.append(req_id)

        # 5) Update cached requests and page tables.
        req_data = scheduler_output.scheduled_cached_reqs
        inflight_drafts = getattr(scheduler_output, "inflight_drafts", None) or {}
        upd_req_indices: list[int] = []
        upd_num_computed_vals: list[int] = []
        batched_page_rows: list[tuple[int, tuple[list[int], ...]]] = []

        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests.get(req_id)
            if req_state is None:
                continue
            if i < len(req_data.dp_ranks) and req_data.dp_ranks[i] is not None:
                self.slot_pool.dp_rank_by_req[str(req_id)] = int(req_data.dp_ranks[i])

            nct = req_data.num_computed_tokens[i]
            new_page_ids = req_data.new_page_ids[i]
            resumed_from_preemption = req_data.resumed_from_preemption[i]

            req_state.num_computed_tokens = nct
            if not resumed_from_preemption:
                for page_ids, new_ids in zip(req_state.page_ids, new_page_ids, strict=False):
                    page_ids.extend(new_ids)
            else:
                req_state.page_ids = tuple(list(ids) for ids in new_page_ids)
                if int(nct) < int(req_state.num_prompt_tokens):
                    needs_vision_reprefill = req_state.prefill_inputs_embeds is None or (
                        req_state.prefill_rope_deltas is not None and req_state.prefill_position_ids is None
                    )
                    if needs_vision_reprefill:
                        req_state._vision_processed = False
                        _clear_prefill_helpers(req_state, clear_rope_deltas=True, clear_token_types=True)

            req_index = self.sequence_buffer.req_id_to_index.get(req_id)
            if req_index is None:
                req_ids_to_add.append(req_id)
                continue
            if self.slot_pool.uses_spmd_dp():
                self.slot_pool.assign_slot(req_id, self.slot_pool.dp_rank_by_req.get(str(req_id)))

            upd_req_indices.append(req_index)
            upd_num_computed_vals.append(int(nct))
            if not resumed_from_preemption and req_id not in inflight_drafts:
                new_tokens = req_data.new_token_ids[i] if i < len(req_data.new_token_ids) else ()
                self._rewind_to_committed(req_state, req_index, int(nct), new_tokens, scheduler_output)
            if resumed_from_preemption:
                self.sequence_buffer.page_table.add_row(new_page_ids, req_index)
            elif any(len(ids) for ids in new_page_ids):
                batched_page_rows.append((req_index, new_page_ids))

        if upd_req_indices:
            self.sequence_buffer.num_computed_tokens[np.array(upd_req_indices, dtype=np.int32)] = np.array(
                upd_num_computed_vals, dtype=np.int32
            )
        if batched_page_rows:
            self.sequence_buffer.page_table.append_rows_batch(
                [ids for _, ids in batched_page_rows], [ix for ix, _ in batched_page_rows]
            )

        # 6) Insert new / resumed requests, preferring vacated rows (and respecting DP shard bounds).
        removed_pool = set(removed_req_indices)

        def _find_reuse_index_in_shard(shard_idx: int) -> int | None:
            if not use_dp_local_rows:
                return None
            lo = int(shard_idx) * rows_per_shard
            hi = lo + rows_per_shard
            shard_removed = [ix for ix in removed_pool if lo <= int(ix) < hi]
            if shard_removed:
                return max(shard_removed)
            req_slots = self.sequence_buffer.req_ids
            return next((ix for ix in range(lo, hi) if ix >= len(req_slots) or req_slots[ix] is None), None)

        for req_id in req_ids_to_add:
            req_state = self.requests[req_id]
            reuse_index = removed_req_index_by_id.pop(req_id, None)
            if reuse_index is not None and reuse_index not in removed_pool:
                reuse_index = None

            target_shard = self.slot_pool.dp_rank_by_req.get(str(req_id))
            if target_shard is None:
                target_shard = infer_req_shard(req_state.page_ids)
            if target_shard is not None:
                self.slot_pool.dp_rank_by_req[str(req_id)] = int(target_shard)
            if target_shard is not None and use_dp_local_rows:
                lo = target_shard * rows_per_shard
                hi = lo + rows_per_shard
                if reuse_index is not None and not (lo <= int(reuse_index) < hi):
                    logger.warning(
                        "Dropping out-of-shard row reuse for req %s: reuse_index=%s target_shard=%s range=[%s,%s).",
                        req_id,
                        reuse_index,
                        target_shard,
                        lo,
                        hi,
                    )
                    reuse_index = None
                if reuse_index is None:
                    reuse_index = _find_reuse_index_in_shard(target_shard)
                if reuse_index is None:
                    raise RuntimeError(
                        "No free sequence row available in target DP shard for request insertion. "
                        f"req_id={req_id} shard={target_shard} rows_per_shard={rows_per_shard} "
                        f"removed_pool_size={len(removed_pool)}."
                    )

            if reuse_index is None and removed_pool:
                reuse_index = max(removed_pool)
            if reuse_index is not None:
                removed_pool.discard(reuse_index)
            if self.slot_pool.uses_spmd_dp():
                self.slot_pool.assign_slot(req_id, target_shard)
            self.sequence_buffer.add_request(req_state, reuse_index)

        if removed_pool:
            if not use_dp_local_rows:
                self.sequence_buffer.condense(sorted(removed_pool))
            else:
                self._compact_dp_shards(dp_size, rows_per_shard)

        # Drop cached VLM prefill helpers once prompt prefill finishes (keep raw media for preemption).
        for req_state in self.requests.values():
            if (
                req_state.prefill_inputs_embeds is not None
                and req_state.num_computed_tokens >= req_state.num_prompt_tokens
            ):
                _clear_prefill_helpers(req_state)

        return bool(scheduler_output.finished_req_ids or scheduler_output.preempted_req_ids or req_ids_to_add)

    def _compact_dp_shards(self, dp_size: int, rows_per_shard: int) -> None:
        """Compact intra-shard holes and trim trailing empty slots for DP-local rows."""
        if self.sequence_buffer.num_reqs > 0 and rows_per_shard > 1:
            num_slots = self.sequence_buffer.num_slots
            for shard in range(dp_size):
                lo = shard * rows_per_shard
                if lo >= num_slots:
                    break
                self.sequence_buffer.compact_holes_in_range(lo, min(lo + rows_per_shard, num_slots))
        self._trim_empty_slots(clear_when_empty=True)

    def _rewind_to_committed(
        self,
        req_state: CachedRequestState,
        req_index: int,
        num_computed: int,
        new_tokens: typing.Sequence[int],
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Rebuild a decode row scheduled from committed state using the engine core's tokens."""
        scheduled = int(scheduler_output.num_scheduled_tokens.get(req_state.req_id, 0) or 0)
        num_prompt = int(req_state.num_prompt_tokens)
        if scheduled <= 0 or num_computed < num_prompt:
            return
        if req_state.req_id not in (getattr(scheduler_output, "spec_slots", None) or {}):
            return
        drafts = [int(t) for t in (scheduler_output.scheduled_spec_decode_tokens or {}).get(req_state.req_id, [])]
        real = scheduled - len(drafts)
        if real <= 0:
            return
        buf = self.sequence_buffer
        known = min(num_computed + real, self.max_model_len)
        tokens = [int(t) for t in new_tokens][: known - num_computed]
        out = req_state.output_token_ids
        if len(tokens) == known - num_computed and len(out) >= num_computed - num_prompt:
            buf.token_ids[req_index, num_computed:known] = np.asarray(tokens, dtype=np.int32)
            del out[num_computed - num_prompt :]
            out.extend(tokens)
        elif int(buf.num_tokens_no_spec[req_index]) > known:
            del out[max(0, known - num_prompt) :]
        else:
            return
        buf.num_tokens_no_spec[req_index] = known
        end = min(known + len(drafts), self.max_model_len)
        if drafts and all(t >= 0 for t in drafts):
            buf.token_ids[req_index, known:end] = np.asarray(drafts[: end - known], dtype=np.int32)
        buf.num_tokens[req_index] = end

    @staticmethod
    def _repair_placeholder(
        sequence_buffer: typing.Any,
        requests: dict[str, CachedRequestState],
        req_state: CachedRequestState,
        placeholder_idx: int,
        token: int,
        max_model_len: int,
    ) -> None:
        """Replace one async placeholder in ``req_state`` and (if still resident) ``sequence_buffer``."""
        req_id = req_state.req_id
        if req_id not in requests:
            return
        if req_state is not requests[req_id]:
            raise RuntimeError("Request state mismatch")
        if placeholder_idx < 0 or placeholder_idx + 1 > max_model_len:
            raise ValueError(f"Token position {placeholder_idx} exceeds max_model_len {max_model_len}")
        output_pos = placeholder_idx - int(req_state.num_prompt_tokens)
        if not (0 <= output_pos < len(req_state.output_token_ids)):
            return
        req_state.output_token_ids[output_pos] = token
        req_idx = sequence_buffer.req_id_to_index.get(req_id)
        if req_idx is not None:
            sequence_buffer.token_ids[req_idx, placeholder_idx] = token

    def modify_prev_results(self, pre_results: AsyncPreResults | None) -> None:
        """Materialize deferred async sampled tokens from the previous step into the sequence buffer."""
        if pre_results is None:
            return
        sampled_token_ids: list[list[int]] = []
        for window in pre_results.windows:
            next_tokens_cpu = np.asarray(window.sampled_token_ids)
            for row_pos, is_valid in zip(window.row_positions, window.valid_mask, strict=False):
                sampled_token_ids.append([int(next_tokens_cpu[row_pos])] if is_valid else [])
        self.finalize_async_runner_state(
            sampled_token_ids,
            request_seq_lens=pre_results.request_seq_lens,
            sequence_buffer=self.sequence_buffer,
            requests=self.requests,
            max_model_len=self.max_model_len,
        )

    @staticmethod
    def finalize_async_runner_state(
        sampled_token_ids: list[list[int]],
        *,
        request_seq_lens: list[tuple[int, int, CachedRequestState, int]],
        sequence_buffer: typing.Any,
        requests: dict[str, CachedRequestState],
        max_model_len: int,
    ) -> None:
        """Repair runner-side placeholders after an async scheduler handle drains."""
        for pre_req_idx, _, req_state, placeholder_idx in request_seq_lens:
            if pre_req_idx >= len(sampled_token_ids):
                continue
            sampled_ids = sampled_token_ids[pre_req_idx]
            if len(sampled_ids) == 0:
                continue
            SequenceStateSync._repair_placeholder(
                sequence_buffer, requests, req_state, int(placeholder_idx), int(sampled_ids[-1]), max_model_len
            )

    def reorder_decode_first(self, scheduler_output: SchedulerOutput) -> None:
        """Partition active rows so decode requests (1 token, computed > 0) precede prefill requests."""
        self._partition_decode_first(0, self.sequence_buffer.num_reqs, scheduler_output.num_scheduled_tokens)

    def reorder_decode_first_per_shard(
        self,
        scheduler_output: SchedulerOutput,
        dp_size: int,
    ) -> None:
        """Compact holes and partition decode requests first independently within each DP shard."""
        max_reqs = self.sequence_buffer.max_num_reqs
        if max_reqs <= 1 or dp_size <= 1:
            return
        if self.sequence_buffer.num_reqs == 0:
            self._trim_empty_slots()
            return
        rows_per_shard = max_reqs // dp_size
        if rows_per_shard <= 1 or max_reqs % dp_size != 0:
            return

        num_slots = self.sequence_buffer.num_slots
        req_ids = self.sequence_buffer.req_ids
        for shard in range(dp_size):
            lo = shard * rows_per_shard
            if lo >= num_slots:
                break
            hi = min(lo + rows_per_shard, num_slots)
            self.sequence_buffer.compact_holes_in_range(lo, hi)
            shard_end = hi
            while shard_end > lo and (shard_end - 1 >= len(req_ids) or req_ids[shard_end - 1] is None):
                shard_end -= 1
            self._partition_decode_first(lo, shard_end, scheduler_output.num_scheduled_tokens, skip_right_none=True)

        self._trim_empty_slots()
