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

"""Pluggable speculative-decoding strategy interface for the eSurge runner."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    import jax
    import numpy as np

    from ...scheduler import SchedulerOutput
    from ..states import CachedRequestState
    from .strategy import _SpecVerifyMetadata


class SpeculativeStrategy(typing.Protocol):
    """Call surface ``eSurgeRunner`` uses to drive speculative decoding."""

    num_draft_tokens: int
    live_num_draft_tokens: int
    uses_recurrent_candidates: bool
    num_drafts_generated: int
    num_drafts_accepted: int
    num_verify_steps: int
    reject_backoff_steps: int
    debug_traces: list[dict[str, typing.Any]]
    debug_max_traces: int
    draft_full_log_probs_by_req: dict[str, jax.Array]

    def resolve_step_draft_budget(self, concurrency: int, *, num_draft_tokens_next: int | None = None) -> int: ...
    def on_states_applied(self, scheduler_output: SchedulerOutput) -> None: ...
    def on_reset(self) -> None: ...
    def update_target_model(self, model: typing.Any) -> None: ...
    def release_target_model(self) -> None: ...
    def is_spec_request(self, req_state: CachedRequestState | None) -> bool: ...
    def is_greedy_request(self, req_state: CachedRequestState | None) -> bool: ...
    def uses_history_penalties(self, req_state: CachedRequestState | None) -> bool: ...

    def penalized_verify_argmaxes(
        self,
        logits: jax.Array,
        entries: typing.Sequence[tuple[_SpecVerifyMetadata, int, int]],
    ) -> typing.Any: ...

    def penalized_replay_token(
        self,
        *,
        meta: _SpecVerifyMetadata,
        req_state: CachedRequestState | None,
        hidden_row: jax.Array,
        draft_prefix: int,
    ) -> int | None: ...

    def sync_penalty_counts(self, scheduler_output: SchedulerOutput) -> None: ...
    def cache_replay_required(self) -> bool: ...
    def recurrent_candidate_count(self) -> int: ...
    def cache_has_recurrent_state(self) -> bool: ...
    def rng_split(self, n: int = 1) -> list[jax.Array]: ...
    def filtered_log_probs(self, logits_or_log_probs: jax.Array, req_state: CachedRequestState) -> jax.Array: ...
    def sample_distribution(self, log_probs: jax.Array, req_state: CachedRequestState) -> int: ...

    def filter_and_sample_log_probs(
        self,
        logits_or_log_probs: jax.Array,
        req_state: CachedRequestState,
    ) -> tuple[jax.Array, jax.Array]: ...

    def verify_sampled_window(
        self,
        *,
        target_logits: jax.Array,
        draft_log_probs: jax.Array,
        draft_tokens: list[int],
        req_state: CachedRequestState,
    ) -> tuple[int, int]: ...

    def build_verify_metadata(
        self,
        *,
        request_id: str,
        row_pos: int,
        req_idx: int,
        start_pos: int,
        real_count: int,
        scheduled_draft_tokens: list[int],
        token_ids_window_cpu: np.ndarray,
        token_offset: int,
    ) -> _SpecVerifyMetadata: ...

    def record_verify_trace(
        self,
        *,
        meta: _SpecVerifyMetadata,
        logits_rows: jax.Array | np.ndarray | None,
        accepted: int,
        corrected_token: int,
        greedy: bool,
        source: str,
    ) -> None: ...

    def project_hidden_rows(self, hidden_rows: jax.Array) -> jax.Array: ...

    def draft_next(
        self,
        *,
        req_id: str,
        seed_token: int,
        seed_position: int,
        seed_hidden: jax.Array,
        req_state: CachedRequestState | None,
        prefix_input_ids: jax.Array | None = None,
        prefix_hidden_states: jax.Array | None = None,
        prefix_position_ids: jax.Array | None = None,
    ) -> list[int]: ...

    def can_draft_in_verify(self) -> bool: ...

    def begin_draft_in_verify(
        self,
        entries: list[tuple[_SpecVerifyMetadata, int, int]],
        *,
        gathered_hidden: jax.Array,
        k_pad: int,
    ) -> dict | None: ...

    def finish_draft_in_verify(self, handle: dict) -> dict[str, dict[str, typing.Any]]: ...
    def record_acceptance(self, req_id: str, accepted: int, num_drafts: int) -> None: ...

    def queue_or_commit_recurrent_candidate_state(
        self,
        *,
        req_id: str,
        row_pos: int,
        prefix_len: int,
        defer: bool,
    ) -> bool: ...

    def commit_recurrent_candidate_state(self, row_pos: int, prefix_len: int) -> bool: ...
    def commit_cache_replay(self, **kwargs: typing.Any) -> None: ...

    def run_suffix_sample(
        self, row_pos: int, start_len: int, suffix_len: int = 1, **kwargs: typing.Any
    ) -> tuple[int, jax.Array]: ...

    def replay_prefix_sample(self, row_pos: int, prefix_len: int, **kwargs: typing.Any) -> tuple[int, jax.Array]: ...
    def replay_prefix_sequential(self, row_pos: int, prefix_len: int, **kwargs: typing.Any) -> tuple[int, jax.Array]: ...


def _const_op(name: str, value: typing.Any) -> typing.Callable[..., typing.Any]:
    """Create a bound inert method returning a constant value."""

    def _method(self: NullSpeculation, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        del self, args, kwargs
        return value

    _method.__name__ = name
    _method.__qualname__ = f"NullSpeculation.{name}"
    _method.__doc__ = f"Inert no-op returning ``{value!r}``."
    return _method


def _unsupported_op(operation: str) -> typing.Callable[..., typing.NoReturn]:
    """Create a bound method that raises ``RuntimeError`` when speculation is disabled."""

    def _method(self: NullSpeculation, *args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        del args, kwargs
        self._unsupported(operation)

    _method.__name__ = operation
    _method.__qualname__ = f"NullSpeculation.{operation}"
    _method.__doc__ = f"Unreachable without a drafter; raises ``RuntimeError`` for ``{operation!r}``."
    return _method


class NullSpeculation:
    """Inert speculation strategy used when no drafter is attached."""

    uses_recurrent_candidates: bool = False

    def __init__(self) -> None:
        """Initialize the inert strategy with zeroed counters and no state."""
        self.num_draft_tokens = 0
        self.live_num_draft_tokens = 0
        self.num_drafts_generated = 0
        self.num_drafts_accepted = 0
        self.num_verify_steps = 0
        self.reject_backoff_steps = 0
        self.debug_traces: list[dict[str, typing.Any]] = []
        self.debug_max_traces = 0
        self.draft_full_log_probs_by_req: dict[str, jax.Array] = {}

    def _unsupported(self, operation: str) -> typing.NoReturn:
        """Raise for draft/verify/commit surfaces that require a drafter."""
        raise RuntimeError(f"NullSpeculation cannot perform {operation!r}: speculative decoding is disabled.")

    def draft_next(self, **kwargs: typing.Any) -> list[int]:
        """Return an empty draft list when no drafter is attached."""
        del kwargs
        return []

    resolve_step_draft_budget = _const_op("resolve_step_draft_budget", 0)
    on_states_applied = _const_op("on_states_applied", None)
    on_reset = _const_op("on_reset", None)
    update_target_model = _const_op("update_target_model", None)
    release_target_model = _const_op("release_target_model", None)
    is_spec_request = _const_op("is_spec_request", False)
    is_greedy_request = _const_op("is_greedy_request", False)
    uses_history_penalties = _const_op("uses_history_penalties", False)
    sync_penalty_counts = _const_op("sync_penalty_counts", None)
    cache_replay_required = _const_op("cache_replay_required", False)
    recurrent_candidate_count = _const_op("recurrent_candidate_count", 0)
    cache_has_recurrent_state = _const_op("cache_has_recurrent_state", False)
    record_acceptance = _const_op("record_acceptance", None)
    can_draft_in_verify = _const_op("can_draft_in_verify", False)

    penalized_verify_argmaxes = _unsupported_op("penalized_verify_argmaxes")
    penalized_replay_token = _unsupported_op("penalized_replay_token")
    begin_draft_in_verify = _unsupported_op("begin_draft_in_verify")
    finish_draft_in_verify = _unsupported_op("finish_draft_in_verify")
    rng_split = _unsupported_op("rng_split")
    filtered_log_probs = _unsupported_op("filtered_log_probs")
    sample_distribution = _unsupported_op("sample_distribution")
    filter_and_sample_log_probs = _unsupported_op("filter_and_sample_log_probs")
    verify_sampled_window = _unsupported_op("verify_sampled_window")
    build_verify_metadata = _unsupported_op("build_verify_metadata")
    record_verify_trace = _unsupported_op("record_verify_trace")
    project_hidden_rows = _unsupported_op("project_hidden_rows")
    queue_or_commit_recurrent_candidate_state = _unsupported_op("queue_or_commit_recurrent_candidate_state")
    commit_recurrent_candidate_state = _unsupported_op("commit_recurrent_candidate_state")
    commit_cache_replay = _unsupported_op("commit_cache_replay")
    run_suffix_sample = _unsupported_op("run_suffix_sample")
    replay_prefix_sample = _unsupported_op("replay_prefix_sample")
    replay_prefix_sequential = _unsupported_op("replay_prefix_sequential")
