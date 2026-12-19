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

"""Async scheduling and device-handoff payloads for overlapped TPU/JAX execution."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from functools import partial

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp

from .states import CachedRequestState


@partial(jax.jit, static_argnums=1)
def _unpack_spec_out(spec_out: Array, num_draft_tokens: int) -> tuple[Array, Array, Array]:
    """Split packed ``spec_out[R, 2k+2]`` into ``(last_token, accepted, next_drafts)`` per row."""
    k = int(num_draft_tokens)
    spec_out = spec_out.astype(jnp.int32)
    accepted = jnp.maximum(spec_out[:, k + 1], 0)
    last = jnp.take_along_axis(spec_out[:, : k + 1], jnp.minimum(accepted, k)[:, None], axis=1)[:, 0]
    drafts = jnp.maximum(spec_out[:, k + 2 : 2 * k + 2], 0)
    return last, accepted, drafts


def spec_window_sources(
    window_req_ids: tp.Sequence[str | None],
    fed_by: tp.Mapping[str, tuple[int, int]],
    max_num_reqs: int,
) -> np.ndarray:
    """Build host ``int32[2, max_num_reqs]`` mapping step ``N+1`` rows to step ``N`` verify outputs.

    Row 0 holds the source output row (``-1`` if none); row 1 holds drafts verified (``d``).
    """
    sources = np.zeros((2, int(max_num_reqs)), dtype=np.int32)
    sources[0] = -1
    for row, rid in enumerate(window_req_ids[: int(max_num_reqs)]):
        hit = None if rid is None else fed_by.get(str(rid))
        if hit is not None:
            sources[0, row], sources[1, row] = int(hit[0]), int(hit[1])
    return sources


@dataclass(frozen=True)
class DeviceSpecWindowHandoff:
    """Device verify results from step ``N`` plus the host map rewriting step ``N+1``'s speculative windows."""

    last_token: Array
    accepted: Array
    drafts: Array
    sources: tp.Any
    rewrite_recurrent_base: bool = False

    @classmethod
    def from_spec_out(
        cls,
        *,
        spec_out: Array,
        num_draft_tokens: int,
        sources: tp.Any,
        rewrite_recurrent_base: bool = False,
    ) -> DeviceSpecWindowHandoff:
        """Build a handoff on device from packed ``spec_out[R, 2k+2]`` without host readback."""
        last_token, accepted, drafts = _unpack_spec_out(spec_out, int(num_draft_tokens))
        return cls(
            last_token=last_token,
            accepted=accepted,
            drafts=drafts,
            sources=sources,
            rewrite_recurrent_base=rewrite_recurrent_base,
        )


@dataclass(frozen=True)
class SpecWindowCarry:
    """Step ``N`` speculative output carried forward when step ``N+1`` dispatches before ``N`` drains."""

    spec_out: Array
    num_draft_tokens: int
    rows: tp.Mapping[str, int]

    def handoff_for(
        self,
        window_req_ids: tp.Sequence[str | None],
        inflight_drafts: tp.Mapping[str, int],
        max_num_reqs: int,
        *,
        rewrite_recurrent_base: bool = False,
    ) -> DeviceSpecWindowHandoff | None:
        """Build the handoff for one of step ``N+1``'s windows, or ``None`` if no row is optimistic."""
        missing = [rid for rid in inflight_drafts if rid not in self.rows]
        if missing:
            raise ValueError(f"Requests scheduled behind an in-flight step that it did not run: {missing[:4]}")
        fed_by = {str(rid): (int(self.rows[rid]), int(d)) for rid, d in inflight_drafts.items()}
        sources = spec_window_sources(window_req_ids, fed_by, max_num_reqs)
        if not bool((sources[0] >= 0).any()):
            return None
        return DeviceSpecWindowHandoff.from_spec_out(
            spec_out=self.spec_out,
            num_draft_tokens=self.num_draft_tokens,
            sources=sources,
            rewrite_recurrent_base=rewrite_recurrent_base,
        )


@dataclass(frozen=True)
class DeviceInputTokenHandoff:
    """Device-resident sampled tokens replacing decode placeholder positions in the next step."""

    input_positions: Array
    token_ids: Array
    count: Array
    offset: Array | None = None


@dataclass
class AsyncWindowResult:
    """In-flight sampled-token device arrays and row mapping for one scheduler window."""

    req_ids: list[str]
    row_positions: list[int]
    sampled_token_ids: Array
    valid_mask: list[bool]
    token_logprobs: Array | None = None
    device_handoff_token_ids: Array | None = None


@dataclass
class AsyncPreResults:
    """Deferred host-copy window payloads and sequence-length rendezvous entries from step ``N``."""

    windows: list[AsyncWindowResult]
    request_seq_lens: list[tuple[int, int, CachedRequestState, int]]
