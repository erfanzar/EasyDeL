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

"""Startup validation of the recurrent slot contract declared by serving layers.

Layers declare ``esurge_recurrent_slot_contract`` as ``"none"``, ``"slots"``
(reads/writes ``cache_metadata.recurrent_state_indices[r]``), or ``"verify"``
(``"slots"`` plus speculative per-token commit groups).
"""

from __future__ import annotations

import typing

import spectrax as spx

RECURRENT_SLOT_CONTRACT_ATTR = "esurge_recurrent_slot_contract"
SLOT_CONTRACT_LEVELS: tuple[str, ...] = ("none", "slots", "verify")


def declared_slot_contract(module: typing.Any) -> str | None:
    """Return the validated contract level declared on ``type(module)``, or ``None``."""
    level = getattr(type(module), RECURRENT_SLOT_CONTRACT_ATTR, None)
    if level is None:
        return None
    if level not in SLOT_CONTRACT_LEVELS:
        raise ValueError(
            f"{type(module).__name__}.{RECURRENT_SLOT_CONTRACT_ATTR}={level!r} is not one of {SLOT_CONTRACT_LEVELS}."
        )
    return str(level)


def lowest_slot_contract(declared: typing.Iterable[str], *, num_recurrent_layers: int) -> str:
    """Return the weakest declared level across recurrent layers, or ``"none"`` if incomplete."""
    levels = list(declared)
    if int(num_recurrent_layers) <= 0 or len(levels) < int(num_recurrent_layers):
        return "none"
    return min(levels, key=SLOT_CONTRACT_LEVELS.index)


def resolve_recurrent_slot_contract(model: typing.Any, *, num_recurrent_layers: int) -> str:
    """Walk ``model`` once and resolve its effective recurrent slot contract level."""
    if int(num_recurrent_layers) <= 0 or not isinstance(model, spx.Module):
        return "none"
    declared = [
        level
        for module in spx.iter_modules(model, with_path=False)
        if (level := declared_slot_contract(module)) is not None
    ]
    return lowest_slot_contract(declared, num_recurrent_layers=num_recurrent_layers)


def check_identity_layout_row_windows(
    *,
    family: str,
    rows_per_forward: int,
    max_num_reqs: int,
    speculative_candidate_rows: bool,
) -> None:
    """Reject multi-window steps when recurrent pools use identity layout (slot == window row)."""
    if int(rows_per_forward) >= int(max_num_reqs):
        return
    reason = (
        "speculative decoding lays the recurrent candidate rows out by the window's row count"
        if speculative_candidate_rows
        else f"its recurrent layers do not declare {RECURRENT_SLOT_CONTRACT_ATTR}, so they address pool slots by "
        "window-local row instead of cache_metadata.recurrent_state_indices"
    )
    raise ValueError(
        f"max_num_seqs={max_num_reqs} exceeds rows per forward={rows_per_forward} for {family}: eSurge would run "
        f"each step as several row windows, and {reason}, so later windows would read and overwrite the first "
        f"window's recurrent states. Lower max_num_seqs to <= {rows_per_forward}, or raise the rows per forward "
        "(metadata.get_max_num_seqs() = 131072 // ceil(max_model_len / page_size) unless the window-aware "
        "runtime cap is on) with a larger page_size or a smaller max_model_len."
    )


def uses_pooled_recurrent_slots(
    *,
    family: str,
    contract: str,
    has_recurrent_layers: bool,
    slot_indexed_cache: bool,
    rank_major_dp: bool,
    speculative_candidate_rows: bool,
    rows_per_forward: int,
    max_num_reqs: int,
    sparse_row_packing: bool,
    group_size: int,
) -> bool:
    """Return whether requests own pooled recurrent-state slots instead of identity row slots.

    Raises:
        ValueError: If ``group_size > 1`` without ``"verify"``, or if identity layout requires
            multiple row windows per step.
    """
    if slot_indexed_cache:
        return True
    if not has_recurrent_layers or rank_major_dp:
        return False
    if int(group_size) > 1 and contract != "verify":
        raise ValueError(
            f"{family}: {group_size} recurrent slots per request need recurrent layers that declare "
            f'{RECURRENT_SLOT_CONTRACT_ATTR} = "verify", got {contract!r}.'
        )
    rows_leave_window_index = int(rows_per_forward) < int(max_num_reqs) or bool(sparse_row_packing)
    if contract != "none" and not speculative_candidate_rows and (rows_leave_window_index or int(group_size) > 1):
        return True
    check_identity_layout_row_windows(
        family=family,
        rows_per_forward=rows_per_forward,
        max_num_reqs=max_num_reqs,
        speculative_candidate_rows=speculative_candidate_rows,
    )
    return False
