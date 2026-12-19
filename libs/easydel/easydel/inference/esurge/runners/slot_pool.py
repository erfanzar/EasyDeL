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

"""Host-side physical recurrent-state slot group bookkeeping for the eSurge runner."""

from __future__ import annotations

import typing


class RecurrentSlotPool:
    """Stable physical recurrent-state slot groups (width ``group_size``), partitioned by DP rank."""

    def __init__(
        self,
        *,
        metadata: typing.Any,
        max_num_reqs: int,
        slot_indexed_state: bool,
        group_size: int = 1,
    ) -> None:
        """Initialize the pool and per-rank free-lists of group base slots."""
        self.metadata = metadata
        self.max_num_reqs = int(max_num_reqs)
        self.slot_indexed_state = bool(slot_indexed_state)
        self.group_size = max(1, int(group_size))
        self.reset()

    def uses_spmd_dp(self) -> bool:
        """Whether rank-major data-parallel execution is active."""
        return int(getattr(self.metadata, "data_parallel_size", 1) or 1) > 1

    def is_enabled(self) -> bool:
        """Whether requests are pinned to pooled physical state slots."""
        return self.uses_spmd_dp() or self.slot_indexed_state

    def _dp_size(self) -> int:
        """Data-parallel size of the cache metadata (at least 1)."""
        return max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))

    def rows_per_dp_rank(self) -> int:
        """Return ``max_num_reqs // dp_size``, raising ``ValueError`` if not divisible."""
        dp_size = self._dp_size()
        if int(self.max_num_reqs) % dp_size != 0:
            raise ValueError(
                "Rank-major SPMD DP requires recurrent slots divisible by DP size: "
                f"max_num_reqs={self.max_num_reqs}, dp_size={dp_size}."
            )
        return int(self.max_num_reqs) // dp_size

    def slots_per_dp_rank(self) -> int:
        """Physical slots in each DP rank's block (``rows_per_dp_rank() * group_size``)."""
        return self.rows_per_dp_rank() * self.group_size

    def num_slots(self) -> int:
        """Total physical slots in the pool (``max_num_reqs * group_size``)."""
        return int(self.max_num_reqs) * self.group_size

    def group_slots(self, base_slot: int) -> list[int]:
        """Return all physical slots in the group starting at ``base_slot``."""
        return [int(base_slot) + j for j in range(self.group_size)]

    def reset(self) -> None:
        """Clear all assignments and rebuild sorted per-rank free-lists."""
        self.slot_by_req: dict[str, int] = {}
        self.dp_rank_by_req: dict[str, int] = {}
        width = self.group_size
        if not self.uses_spmd_dp():
            self.free_slots_by_rank = [list(range(0, self.num_slots(), width))]
            return
        slots_per_rank = self.rows_per_dp_rank() * width
        self.free_slots_by_rank = [
            list(range(rank * slots_per_rank, (rank + 1) * slots_per_rank, width)) for rank in range(self._dp_size())
        ]

    def _rank_of_slot(self, slot: int) -> int:
        """Return the DP rank owning ``slot``."""
        return min(max(int(slot), 0) // self.slots_per_dp_rank(), self._dp_size() - 1)

    def assign_slot(self, req_id: str, dp_rank: int | None) -> int | None:
        """Return ``req_id``'s existing base slot or allocate the lowest free group on ``dp_rank``."""
        if not self.is_enabled():
            return None
        existing = self.slot_by_req.get(req_id)
        if existing is not None:
            existing_rank = self._rank_of_slot(int(existing))
            if dp_rank is not None and existing_rank != int(dp_rank):
                raise RuntimeError(
                    "Existing recurrent slot rank does not match scheduler DP rank: "
                    f"req_id={req_id} slot={existing} slot_rank={existing_rank} dp_rank={dp_rank}."
                )
            return int(existing)

        rank = 0 if dp_rank is None else int(dp_rank)
        if rank < 0 or rank >= len(self.free_slots_by_rank):
            raise RuntimeError(f"Invalid DP rank for recurrent slot assignment: req_id={req_id} dp_rank={rank}.")
        free_slots = self.free_slots_by_rank[rank]
        if not free_slots:
            raise RuntimeError(f"No free recurrent state slots in DP rank {rank} for request {req_id}.")
        slot = int(free_slots.pop(0))
        self.slot_by_req[req_id] = slot
        self.dp_rank_by_req[req_id] = rank
        return slot

    def release_slot(self, req_id: str, *, forget_rank: bool) -> int | None:
        """Release ``req_id``'s slot group back to its rank's free-list and return its base slot."""
        slot = self.slot_by_req.pop(req_id, None)
        if forget_rank:
            self.dp_rank_by_req.pop(req_id, None)
        if slot is None or not self.is_enabled():
            return slot
        free_slots = self.free_slots_by_rank[self._rank_of_slot(int(slot))]
        if int(slot) not in free_slots:
            free_slots.append(int(slot))
            free_slots.sort()
        return int(slot)
