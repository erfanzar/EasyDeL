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

"""Driver bridging surgecore's Rust ``EngineCore`` to eSurge's runner step interface."""

from __future__ import annotations

import itertools
import time
import typing
from collections.abc import Iterable

import numpy as np

from ..benchmarking import zero_schedule_needs_update
from ..core.interface import ChunkedLocalAttentionSpec, FullAttentionSpec, SlidingWindowSpec
from ..core.manager import page_hash_extra_key
from ..engine_types import EngineCoreOutput, EngineCoreOutputs, FinishReason
from ..logger import logger
from ..metrics import get_metrics_collector
from ..outputs import ModelRunnerOutput
from ..request import AdmissionRecord
from ..scheduler.output import CachedRequestData, NewRequestData, SchedulerOutput
from .admission import expand_request_images

if typing.TYPE_CHECKING:
    from ..core.interface import CacheGroupSpec
    from ..runners.model_runner import eSurgeRunner

FINISH_STOP = 1
FINISH_LENGTH = 2
FINISH_ABORT = 3

_FINISH_REASON = (None, FinishReason.STOP, FinishReason.LENGTH, FinishReason.ABORT)
_GROUP_KIND = {FullAttentionSpec: 0, SlidingWindowSpec: 1, ChunkedLocalAttentionSpec: 2}
_FLAG_GRAMMAR, _FLAG_NO_PREFIX_HIT, _FLAG_VISION = 1, 2, 4
_PLAN_ASYNC_SAFE, _PLAN_STRUCTURED_PENDING = 1, 16
_KIND_NEW, _KIND_RESUMED = 1, 2
_U64 = (1 << 64) - 1
_SNAPSHOT_STAT_KEYS = tuple(
    "restores saves decode_saves evictions cancels ready pending free lost_hits lost_hit_tokens".split()
)
_RECURRENT_LAYER_TYPES = frozenset(
    {"linear_attention", "kda_linear_attention", "parallel_hybrid", "hybrid", "hybrid_sliding"}
)


def _clear_multimodal_payload(rec: AdmissionRecord) -> None:
    """Release heavy host-side multimodal tensors held on an ``AdmissionRecord``."""
    rec.pixel_values = rec.image_grid_thw = rec.pixel_values_videos = rec.video_grid_thw = None
    rec.mm_features = []
    rec.images = rec.token_types = None


def _sorted_step_table(step_ms: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``{bucket: ms}`` mapping into sorted ``(int64, float64)`` arrays for surgecore."""
    buckets = sorted(int(b) for b in step_ms)
    return np.asarray(buckets, np.int64), np.asarray([float(step_ms[b]) for b in buckets], np.float64)


def runner_has_recurrent_state(runner: typing.Any) -> bool:
    """Return whether ``runner``'s model maintains per-request recurrent (linear-attention/SSM) state."""
    if (flag := getattr(runner, "_has_recurrent_layers", None)) is not None:
        return bool(flag)
    if (config := getattr(getattr(runner, "model", None), "config", None)) is None:
        return False
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    layer_types = getattr(text_cfg, "effective_layer_types", None) or getattr(text_cfg, "layer_types", None) or ()
    return any(str(lt).lower() in _RECURRENT_LAYER_TYPES for lt in layer_types)


def cache_group_rows(kv_cache_groups: list[CacheGroupSpec]) -> np.ndarray:
    """Build the core's ``int32[G, 4]`` descriptor ``(kind, page_size, window_or_chunk, type_index)``."""
    types: dict[str, int] = {}
    rows = []
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        kind = _GROUP_KIND[type(spec)]
        window = (0, getattr(spec, "sliding_window", 0), getattr(spec, "attention_chunk_size", 0))[kind]
        rows.append((kind, int(spec.page_size), int(window), types.setdefault(spec.type_id, len(types))))
    return np.asarray(rows, np.int32).reshape(-1, 4)


class _Step:
    """Scheduled step awaiting ``commit()``: plan, runner view, handles, ids, and dropped empty ids."""

    __slots__ = ("empty_rids", "handles", "plan", "rids", "so")

    def __init__(
        self,
        so: SchedulerOutput,
        plan: typing.Any,
        handles: list[int],
        rids: list[str],
        empty_rids: list[str] | None = None,
    ) -> None:
        self.so, self.plan, self.handles, self.rids = so, plan, handles, rids
        self.empty_rids = list(empty_rids) if empty_rids else []


class EngineCoreDriver:
    """eSurge scheduler owning a surgecore ``EngineCore``, handle registry, and plan adapter."""

    def __init__(
        self,
        *,
        kv_cache_groups: list[CacheGroupSpec],
        max_num_seqs: int,
        max_num_batched_tokens: int | None,
        max_model_len: int,
        num_pages: int,
        data_parallel_size: int = 1,
        enable_prefix_caching: bool = True,
        max_num_seq_buckets: list[int] | None = None,
        async_scheduling: bool = True,
        long_prefill_token_threshold: int | None = None,
        chunked_prefill_enabled: bool = True,
        token_safety_margin: int | None = None,
        policy: typing.Literal["fcfs", "priority"] = "fcfs",
        num_draft_tokens: int = 0,
        use_eagle: bool = False,
        include_finished_set: bool = False,
        recurrent_prefix_snapshot_slots: int = 0,
        image_expander: typing.Any | None = None,
        dp_admission_hold: int = 0,
        decode_snapshots: bool = False,
        snapshot_routing: bool = False,
    ) -> None:
        from surgecore import CoreClosed, EngineCore, InvariantError

        if policy not in ("fcfs", "priority"):
            raise ValueError(f"Unknown scheduling policy: {policy}")
        self.max_model_len = int(max_model_len)
        self.max_num_scheduled_tokens = (
            int(max_num_batched_tokens) if max_num_batched_tokens is not None else self.max_model_len
        )
        self.async_scheduling = bool(async_scheduling)
        self.data_parallel_size = max(1, int(data_parallel_size))
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.policy, self.num_pages = policy, int(num_pages)
        self.num_draft_tokens = int(num_draft_tokens)
        self.include_finished_set = bool(include_finished_set)
        self.image_expander, self.num_groups = image_expander, len(kv_cache_groups)
        buckets = [int(b) for b in (max_num_seq_buckets or []) if int(b) > 0]
        self._core = EngineCore(
            max_rows=int(max_num_seqs),
            max_model_len=self.max_model_len,
            num_pages=self.num_pages,
            dp_size=self.data_parallel_size,
            groups=cache_group_rows(kv_cache_groups),
            token_budget=self.max_num_scheduled_tokens,
            long_prefill_threshold=max(0, int(long_prefill_token_threshold or 0)),
            chunked_prefill=bool(chunked_prefill_enabled),
            token_safety_margin=-1 if token_safety_margin is None else int(token_safety_margin),
            policy=1 if policy == "priority" else 0,
            prefix_caching=self.enable_prefix_caching,
            snapshot_slots=int(recurrent_prefix_snapshot_slots) if self.enable_prefix_caching else 0,
            async_scheduling=self.async_scheduling,
            req_buckets=np.asarray(buckets, np.int64) if buckets else None,
            num_draft_tokens=self.num_draft_tokens,
            use_eagle=bool(use_eagle and self.num_draft_tokens > 0),
            include_finished_set=self.include_finished_set,
            dp_admission_hold=max(0, int(dp_admission_hold)),
            decode_snapshots=bool(decode_snapshots),
            snapshot_routing=bool(snapshot_routing),
        )
        self.closed_error: type[BaseException] = CoreClosed
        self.invariant_error: type[BaseException] = InvariantError
        self._handles: dict[str, int] = {}
        self._records: dict[int, AdmissionRecord] = {}
        self._names: dict[int, str] = {}
        self._reports_due: dict[int, int] = {}
        self._steps: dict[int, _Step] = {}
        self._empty, self._empty_freed = [], []
        self._kv_versions, self._preempted_kv_requests = {}, set()

    def set_verify_budget(
        self, step_ms: dict[int, float], *, prior: float = 0.7, alpha: float = 0.2, correction: float = 0.1
    ) -> None:
        """Enable load-aware speculative verification budgets for synchronous steps."""
        buckets, times = _sorted_step_table(step_ms)
        self._core.set_verify_budget(
            buckets, times, prior=float(prior), alpha=float(alpha), correction=float(correction)
        )

    def set_step_cost(self, step_ms: dict[int, float]) -> None:
        """Enable bucket-aligned prefill chunking using measured per-bucket step times."""
        buckets, times = _sorted_step_table(step_ms)
        self._core.set_step_cost(buckets, times)

    @classmethod
    def from_runner(
        cls,
        runner: eSurgeRunner,
        *,
        max_num_batched_tokens: int | None = None,
        enable_prefix_caching: bool = True,
        async_scheduling: bool = True,
        long_prefill_token_threshold: int | None = None,
        num_draft_tokens: int = 0,
        chunked_prefill_enabled: bool = True,
        token_safety_margin: int | None = None,
        include_finished_set: bool = False,
        dp_admission_hold: int = 0,
        decode_snapshots: bool = False,
        snapshot_routing: bool = False,
    ) -> EngineCoreDriver:
        """Construct an :class:`EngineCoreDriver` configured from ``runner``'s metadata and capabilities."""
        from ..core.interface import create_kv_cache_specs_from_config

        metadata = runner.metadata
        if enable_prefix_caching and getattr(runner.model, "esurge_cache_family", None) == "compressed_window":
            logger.warning("Disabling prefix caching: compressed-window cache models must process every prompt token.")
            enable_prefix_caching = False
        snapshot_slots = 0
        if enable_prefix_caching and runner_has_recurrent_state(runner):
            snapshot_slots = int(getattr(runner, "recurrent_prefix_snapshot_slots", 0) or 0)
            if snapshot_slots <= 0:
                logger.warning(
                    "Disabling prefix caching: recurrent-state prefix snapshots are unavailable for this runner "
                    "(speculative decoding, compressed-window caches, or cache.recurrent_prefix_snapshots=0)."
                )
                enable_prefix_caching = False
        kv_cache_groups = getattr(runner, "kv_cache_groups", None) or create_kv_cache_specs_from_config(
            config=runner.model.config,
            page_size=metadata.page_size,
            num_kv_heads=metadata.num_kv_heads,
            head_size=getattr(metadata, "k_headdim", None) or getattr(metadata, "head_dim", None),
            dtype=metadata.kvdtype,
            use_mla=False,
        )
        expander_builder = getattr(type(runner.model), "esurge_image_expander_builder", None)
        loc = locals()
        pass_keys = (
            "enable_prefix_caching",
            "async_scheduling",
            "long_prefill_token_threshold",
            "chunked_prefill_enabled",
            "token_safety_margin",
            "include_finished_set",
            "dp_admission_hold",
        )
        driver = cls(
            kv_cache_groups=kv_cache_groups,
            max_num_seqs=runner.max_num_seqs,
            max_num_batched_tokens=runner.max_model_len if max_num_batched_tokens is None else max_num_batched_tokens,
            max_model_len=runner.max_model_len,
            num_pages=metadata.num_pages,
            data_parallel_size=int(getattr(metadata, "data_parallel_size", 1) or 1),
            max_num_seq_buckets=list(runner.max_num_seq_buckets) if runner.max_num_seq_buckets else None,
            num_draft_tokens=int(num_draft_tokens),
            recurrent_prefix_snapshot_slots=snapshot_slots,
            image_expander=expander_builder(runner.model) if expander_builder is not None else None,
            decode_snapshots=decode_snapshots and snapshot_slots > 0,
            snapshot_routing=snapshot_routing and snapshot_slots > 0,
            **{k: loc[k] for k in pass_keys},
        )
        if step_ms := getattr(runner, "step_time_table", None):
            driver.set_step_cost(step_ms)
            if driver.num_draft_tokens > 0 and not driver.async_scheduling:
                driver.set_verify_budget(step_ms)
        return driver

    # ------------------------------------------------------------------------------------------------ admission
    def add_requests(self, records: list[AdmissionRecord]) -> None:
        """Atomically admit ``records`` in order into the Rust core (rejecting duplicates or oversize images)."""
        if not records:
            return
        ids = [r.request_id for r in records]
        if len(set(ids)) != len(ids) or any(rid in self._handles or rid in self._empty for rid in ids):
            raise ValueError(f"Requests {ids} include an id that is already scheduled")
        for r in records:
            if r.images is not None and len(r.images) > 0:
                expand_request_images(
                    r,
                    self.image_expander,
                    max_num_scheduled_tokens=self.max_num_scheduled_tokens,
                    max_model_len=self.max_model_len,
                )
        self._empty.extend(r.request_id for r in records if not r.prompt_token_ids)
        records = [r for r in records if r.prompt_token_ids]
        if not records:
            return

        n = len(records)
        prompt_offsets = np.zeros(n + 1, np.int32)
        stop_offsets = np.zeros(n + 1, np.int32)
        span_offsets = np.zeros(n + 1, np.int32)
        max_tokens, min_tokens, priority = np.empty(n, np.int64), np.zeros(n, np.int64), np.empty(n, np.int64)
        eos, top_k, seed = np.empty(n, np.int32), np.zeros(n, np.int32), np.full(n, -1, np.int64)
        arrival, ignore_eos, flags = np.empty(n, np.float64), np.zeros(n, np.bool_), np.zeros(n, np.uint32)
        temperature, top_p, rep = np.ones(n, np.float32), np.ones(n, np.float32), np.ones(n, np.float32)
        min_p, freq, pres = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        hash_extra = np.zeros((n, 2), np.uint64)
        prompts: list[int] = []
        stops: list[int] = []
        spans: list[tuple[int, int]] = []

        for i, r in enumerate(records):
            prompts.extend(r.prompt_token_ids)
            prompt_offsets[i + 1] = len(prompts)
            max_tokens[i], priority[i], arrival[i] = r.max_tokens, int(r.priority), float(r.arrival_time)
            eos[i] = -1 if r.eos_token_id is None else int(r.eos_token_id)
            if (sp := r.sampling_params) is not None:
                min_tokens[i], ignore_eos[i] = int(sp.min_tokens or 0), bool(sp.ignore_eos)
                stops.extend(int(t) for t in (sp.stop_token_ids or ()))
                if getattr(sp, "guided_decoding", None) is not None:
                    flags[i] |= _FLAG_GRAMMAR
                if sp.prompt_logprobs is not None:
                    flags[i] |= _FLAG_NO_PREFIX_HIT
                temperature[i] = 1.0 if sp.temperature is None else float(sp.temperature)
                top_p[i], min_p[i], top_k[i] = float(sp.top_p), float(sp.min_p), int(sp.top_k)
                freq[i], pres[i], rep[i] = (
                    float(sp.frequency_penalty),
                    float(sp.presence_penalty),
                    float(sp.repetition_penalty),
                )
                seed[i] = -1 if sp.seed is None else int(sp.seed)
            if r.has_vision:
                flags[i] |= _FLAG_VISION
            extra = page_hash_extra_key(r)
            hash_extra[i] = ((extra >> 64) & _U64, extra & _U64)
            stop_offsets[i + 1] = len(stops)
            spans.extend((int(a), int(b)) for a, b in r.image_spans)
            span_offsets[i + 1] = len(spans)

        handles = self._core.add_requests(
            prompt_tokens=np.asarray(prompts, np.int32),
            prompt_offsets=prompt_offsets,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            eos_token=eos,
            priority=priority,
            arrival=arrival,
            ignore_eos=ignore_eos,
            flags=flags,
            stop_tokens=np.asarray(stops, np.int32),
            stop_offsets=stop_offsets,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            frequency_penalty=freq,
            presence_penalty=pres,
            repetition_penalty=rep,
            top_k=top_k,
            seed=seed,
            hash_extra=hash_extra,
            image_spans=np.asarray(spans, np.int64).reshape(-1, 2),
            span_offsets=span_offsets,
        )
        for r, h in zip(records, handles.tolist(), strict=True):
            self._handles[r.request_id], self._records[h], self._names[h] = h, r, r.request_id

    def finish_requests(self, request_ids: str | Iterable[str], reason: int) -> list[str]:
        """Finish live requests with ``reason`` and return freed request ids in input order."""
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        ordered_unique = list(dict.fromkeys(request_ids))
        empty_set = set(self._empty)
        removed_empty = {rid for rid in ordered_unique if rid in empty_set}
        handles = [h for rid in ordered_unique if rid not in removed_empty and (h := self._handles.get(rid)) is not None]
        if removed_empty:
            self._empty = [rid for rid in self._empty if rid not in removed_empty]
            if self.include_finished_set:
                self._empty_freed.extend(rid for rid in ordered_unique if rid in removed_empty)
        freed_set = set(removed_empty)
        if handles:
            for h in self._core.finish(np.asarray(handles, np.int64), int(reason)).tolist():
                rid = self._names[h]
                if (rec := self._records.get(h)) is not None:
                    _clear_multimodal_payload(rec)
                self._drop_live(rid, h)
                freed_set.add(rid)
        return [rid for rid in ordered_unique if rid in freed_set]

    # ------------------------------------------------------------------------------------------------ registry
    def _drop_live(self, rid: str, h: int) -> None:
        if self._handles.get(rid) == h:
            del self._handles[rid]
            self._kv_versions.pop(rid, None)

    def _computed(self, h: int) -> int:
        info = self._core.request_info(h)
        return 0 if info is None else int(info[4])

    def mark_kv_weight_version(self, version: int) -> dict[str, int]:
        """Tag every untracked live request holding computed KV with outgoing weight ``version``."""
        marked, ver = {}, int(version)
        for rid, h in self._handles.items():
            if rid not in self._kv_versions and self._computed(h) > 0:
                self._kv_versions[rid] = marked[rid] = ver
        return marked

    def oldest_kv_weight_version(self, request_id: str, current_version: int) -> int | None:
        """Return the oldest weight version behind ``request_id``'s live KV, or ``None``."""
        if (tracked := self._kv_versions.get(request_id)) is not None:
            return tracked
        h = self._handles.get(request_id)
        return None if (h is None or self._computed(h) <= 0) else int(current_version)

    def drain_preempted_kv_requests(self) -> set[str]:
        """Return and clear request ids whose KV was freed by preemption since the previous drain."""
        pending, self._preempted_kv_requests = self._preempted_kv_requests, set()
        return pending

    def stale_kv_parent_ids(self, min_version: int, current_version: int) -> list[str]:
        """Return unique parent ids (in admission order) holding KV older than ``min_version``."""
        out, seen, threshold = [], set(), int(min_version)
        for rid, h in self._handles.items():
            version = self.oldest_kv_weight_version(rid, current_version)
            if version is None or version >= threshold:
                continue
            rec = self._records.get(h)
            parent = (rec.parent_request_id if rec is not None else None) or rid
            if parent not in seen:
                seen.add(parent)
                out.append(parent)
        return out

    def _reported(self, h: int) -> None:
        due = self._reports_due.get(h, 2 if self.include_finished_set else 1) - 1
        if due > 0:
            self._reports_due[h] = due
            return
        self._reports_due.pop(h, None)
        rid = self._names.pop(h, None)
        self._records.pop(h, None)
        if rid is not None:
            self._drop_live(rid, h)

    def is_live(self, request_id: str) -> bool:
        """Return whether ``request_id`` is waiting, running, or preempted."""
        return request_id in self._handles or request_id in self._empty

    def live_request_ids(self) -> list[str]:
        """Return ids of every unfinished request in admission order."""
        return [*self._handles, *self._empty]

    def record_of(self, request_id: str) -> AdmissionRecord | None:
        """Return the :class:`AdmissionRecord` for a live request, or ``None``."""
        return None if (h := self._handles.get(request_id)) is None else self._records.get(h)

    def request_state(self, request_id: str) -> tuple[int, int, int, list[int]] | None:
        """Return ``(status, computed, num_tokens, drafts)`` for a live request, or ``None``."""
        if (h := self._handles.get(request_id)) is None or (info := self._core.request_info(h)) is None:
            return None
        drafts = self._core.drafts_of(h)
        return int(info[1]), int(info[4]), int(info[3]), [] if drafts is None else [int(t) for t in drafts]

    def children_of(self, parent_request_id: str) -> list[str]:
        """Return live ``n>1`` child request ids belonging to ``parent_request_id``."""
        return [rid for rid, h in self._handles.items() if self._records[h].parent_request_id == parent_request_id]

    def counts(self) -> list[int]:
        """Return global and per-DP-rank ``[running, waiting, free_pages, pending_prefill_tokens]``."""
        return self._core.counts().tolist()

    def snapshot_stats(self) -> dict[str, int] | None:
        """Return recurrent-snapshot counters summed across DP ranks, or ``None`` if disabled."""
        if not (values := self._core.snapshot_stats().tolist()):
            return None
        stride = len(_SNAPSHOT_STAT_KEYS)
        totals = [sum(int(values[s + k]) for s in range(0, len(values), stride)) for k in range(stride)]
        return dict(zip(_SNAPSHOT_STAT_KEYS, totals, strict=True))

    num_running = property(lambda self: int(self.counts()[0]))
    num_waiting = property(lambda self: int(self.counts()[1]))
    num_free_pages = property(lambda self: int(self.counts()[2]))
    pending_prefill_tokens = property(lambda self: int(self.counts()[3]))

    # ------------------------------------------------------------------------------------------------ steps
    def schedule(self) -> SchedulerOutput:
        """Schedule one step and adapt the core's ``Plan`` into a :class:`SchedulerOutput`."""
        start = time.time()
        plan = self._core.schedule()
        handles = plan.handles.tolist()
        names = self._names
        rids = [names[h] for h in handles]
        n, groups, dp = len(handles), self.num_groups, self.data_parallel_size
        scheduled, computed, kinds = plan.scheduled.tolist(), plan.computed.tolist(), plan.kinds.tolist()
        pages, page_off = plan.new_pages.tolist(), plan.new_page_offsets.tolist()
        drafts, draft_off = plan.draft_tokens.tolist(), plan.draft_offsets.tolist()
        tokens, token_off = plan.new_tokens.tolist(), plan.new_token_offsets.tolist()
        rank_off, stats = plan.rank_offsets.tolist(), plan.stats.tolist()

        new_reqs, c_ids, c_resumed, c_tokens, c_pages, c_computed, c_ranks, per_rank = [], [], [], [], [], [], [], {}

        def _append_cached(i: int, page_ids: tuple[list[int], ...], is_resumed: bool, dp_rank: int | None) -> None:
            c_ids.append(rids[i])
            c_resumed.append(is_resumed)
            c_tokens.append(tokens[token_off[i] : token_off[i + 1]])
            c_pages.append(page_ids)
            c_computed.append(computed[i])
            c_ranks.append(dp_rank)

        for rank in range(len(rank_off) - 1):
            lo, hi = rank_off[rank], rank_off[rank + 1]
            dp_rank = rank if dp > 1 else None
            if dp > 1:
                per_rank[rank] = rids[lo:hi]
            resumed: list[tuple[int, tuple[list[int], ...]]] = []
            for i in range(lo, hi):
                base = i * groups
                page_ids = tuple(pages[page_off[base + g] : page_off[base + g + 1]] for g in range(groups))
                if kinds[i] == _KIND_NEW:
                    rec = self._records[handles[i]]
                    new_reqs.append(
                        NewRequestData(
                            req_id=rids[i],
                            prompt_token_ids=rec.prompt_token_ids,
                            sampling_params=rec.sampling_params,
                            page_ids=page_ids,
                            num_computed_tokens=computed[i],
                            dp_rank=dp_rank,
                            pixel_values=rec.pixel_values,
                            image_grid_thw=rec.image_grid_thw,
                            pixel_values_videos=rec.pixel_values_videos,
                            video_grid_thw=rec.video_grid_thw,
                            mm_features=rec.mm_features,
                        )
                    )
                    _clear_multimodal_payload(rec)
                elif kinds[i] == _KIND_RESUMED:
                    resumed.append((i, page_ids))
                else:
                    _append_cached(i, page_ids, False, dp_rank)
            for i, page_ids in resumed:
                _append_cached(i, page_ids, True, dp_rank)

        finished_handles = plan.finished.tolist()
        finished: set[str] = set()
        for h in finished_handles:
            rid = names[h]
            finished.add(rid)
            self._drop_live(rid, h)
        for h in finished_handles:
            self._reported(h)

        step_empty: list[str] = []
        if self._empty:
            for rid in self._empty:
                logger.warning("Dropping request %s: zero schedulable prompt tokens (empty prompt).", rid)
            finished.update(self._empty)
            step_empty = list(self._empty)
            if self.include_finished_set:
                self._empty_freed.extend(step_empty)
            self._empty = []

        preempted = {names[h] for h in plan.preempted.tolist()}
        if self._kv_versions:
            for rid in preempted:
                self._kv_versions.pop(rid, None)

        def pairs(arr) -> dict[str, int]:
            return {rids[int(e)]: int(s) for e, s in arr.tolist()}

        so = SchedulerOutput(
            scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=CachedRequestData(
                req_ids=c_ids,
                resumed_from_preemption=c_resumed,
                new_token_ids=c_tokens,
                new_page_ids=c_pages,
                num_computed_tokens=c_computed,
                dp_ranks=c_ranks,
            ),
            num_scheduled_tokens=dict(zip(rids, scheduled, strict=True)),
            total_num_scheduled_tokens=int(sum(scheduled)),
            scheduled_spec_decode_tokens={
                rids[i]: drafts[draft_off[i] : draft_off[i + 1]] for i in range(n) if draft_off[i + 1] > draft_off[i]
            },
            num_common_prefix_pages=plan.common_prefix_pages.tolist(),
            finished_req_ids=finished,
            preempted_req_ids=preempted,
            suggested_bucket=int(plan.req_bucket),
            async_scheduling=self.async_scheduling,
            num_running_reqs=int(stats[1]),
            num_waiting_reqs=int(stats[2]),
            free_pages=int(stats[3]),
            token_budget_initial=int(stats[4]),
            token_budget_remaining=int(stats[5]),
            req_id_to_dp_rank=({rid: rank for rank, ids in per_rank.items() for rid in ids} if dp > 1 else {}),
            max_num_scheduled_tokens_per_dp_rank=int(stats[7]) if dp > 1 else 0,
            req_ids_per_rank=per_rank,
            pending_structured_output_tokens=bool(plan.flags & _PLAN_STRUCTURED_PENDING),
            recurrent_snapshot_restores=pairs(plan.snapshot_restores),
            recurrent_snapshot_saves=pairs(plan.snapshot_saves),
            num_draft_tokens_next=int(plan.num_draft_tokens_next),
            spec_slots={rids[i]: s for i, s in enumerate(plan.spec_slots.tolist()) if s > 0},
            inflight_drafts={rids[i]: d for i, d in enumerate(plan.inflight_drafts.tolist()) if d >= 0},
            async_safe=bool(plan.flags & _PLAN_ASYNC_SAFE),
        )
        if n or zero_schedule_needs_update(so):
            self._steps[id(so)] = _Step(so, plan, handles, rids, step_empty)
        elif preempted:
            self._preempted_kv_requests.update(preempted)
        if collector := get_metrics_collector():
            collector.record_scheduler_metrics(
                num_waiting=int(stats[2]),
                num_running=int(stats[1]),
                num_scheduled_tokens=so.total_num_scheduled_tokens,
                num_preempted=int(stats[6]),
                batch_size=n,
                schedule_time=time.time() - start,
            )
            collector.record_cache_metrics(total_pages=self.num_pages, used_pages=self.num_pages - int(stats[3]))
        return so

    def can_prefetch(self, current: SchedulerOutput) -> bool:
        """Return whether ``schedule()`` may safely run while ``current`` is still in flight."""
        step = self._steps.get(id(current))
        if step is None or step.so is not current:
            return False
        for h in step.handles:
            info = self._core.request_info(h)
            if info is not None and (info[5] > 0 or info[4] >= info[3]):
                return False
        return True

    def commit(self, scheduler_output: SchedulerOutput, model_output: ModelRunnerOutput) -> dict[int, EngineCoreOutputs]:
        """Commit runner outputs in schedule order and return engine outputs for the pipeline."""
        step = self._steps.pop(id(scheduler_output), None)
        if step is None or step.so is not scheduler_output:
            raise RuntimeError("commit() of a schedule this engine core did not return, or that was already committed")
        if step.so.preempted_req_ids:
            self._preempted_kv_requests.update(step.so.preempted_req_ids)

        index = model_output.req_id_to_index or {}
        sampled, spec = model_output.sampled_token_ids, model_output.spec_token_ids
        spec_emitted, spec_drafts = model_output.spec_emitted, model_output.spec_drafts
        logprobs = model_output.logprobs
        logprob_offsets: list[int] = []
        if logprobs is not None:
            logprob_offsets = list(itertools.accumulate((len(t) for t in sampled), initial=0))
            if any(len(field) != logprob_offsets[-1] for field in logprobs):
                raise ValueError("Runner logprobs must contain one position per sampled token in output order.")

        n = len(step.handles)
        if n:
            accepted_by_id, row_index_map = (
                model_output.num_accepted_spec_tokens or {},
                model_output.req_id_to_row_index or {},
            )
            present, accepted = np.ones(n, np.uint8), np.full(n, -1, np.int32)
            flat: list[int] = []
            offsets, new_drafts, draft_offsets = [0], [], [0]
            for i, rid in enumerate(step.rids):
                out = index.get(rid)
                if out is None:
                    present[i] = 0
                    logger.warning(
                        "Skipping scheduler output for request %s: missing req_id_to_index entry in model output.", rid
                    )
                elif sampled and not 0 <= out < len(sampled):
                    present[i] = 2
                    logger.warning(
                        "Skipping scheduler output for request %s: req_index=%s out of sampled_token_ids range=%s.",
                        rid,
                        out,
                        len(sampled),
                    )
                else:
                    row, count = row_index_map.get(rid, out), accepted_by_id.get(rid)
                    row_tokens = None
                    if count is not None and spec_emitted is not None and 0 <= row < len(spec_emitted):
                        row_tokens = [int(t) for t in spec_emitted[row] if int(t) >= 0]
                        if len(row_tokens) != int(count) + 1:
                            row_tokens = None
                    if row_tokens is not None:
                        flat.extend(row_tokens)
                    elif sampled:
                        flat.extend(sampled[out])
                    packed_drafts = (
                        [int(t) for t in spec_drafts[row] if int(t) >= 0]
                        if (spec_drafts is not None and 0 <= row < len(spec_drafts))
                        else None
                    )
                    if packed_drafts:
                        new_drafts.extend(packed_drafts)
                    elif spec is not None and out < len(spec):
                        new_drafts.extend(spec[out])
                    if count is not None:
                        accepted[i] = int(count)
                offsets.append(len(flat))
                draft_offsets.append(len(new_drafts))
            has_drafts = spec is not None or spec_drafts is not None
            events = self._core.commit(
                step.plan,
                sampled_tokens=np.asarray(flat, np.int32),
                sampled_offsets=np.asarray(offsets, np.int32),
                accepted=accepted,
                new_drafts=np.asarray(new_drafts, np.int32) if has_drafts else None,
                new_draft_offsets=np.asarray(draft_offsets, np.int32) if has_drafts else None,
                present=present,
            )
        else:
            events = self._core.commit(step.plan)

        names = dict(zip(step.handles, step.rids, strict=True))
        prompt_logprobs = model_output.prompt_logprobs_dict or {}
        ev_tokens, ev_off = events.tokens.tolist(), events.token_offsets.tolist()
        ev_finish, ev_stop, ev_cached = events.finish.tolist(), events.stop_token.tolist(), events.cached_tokens.tolist()
        outputs: list[EngineCoreOutput] = []
        for k, h in enumerate(events.handles.tolist()):
            rid = names[h]
            new_tokens = ev_tokens[ev_off[k] : ev_off[k + 1]]
            rec = self._records.get(h)
            new_logprobs = None
            if (
                logprobs is not None
                and rec is not None
                and rec.sampling_params is not None
                and rec.sampling_params.logprobs is not None
            ):
                start = logprob_offsets[index[rid]]
                new_logprobs = logprobs.slice(start, start + len(new_tokens))
            code = ev_finish[k]
            outputs.append(
                EngineCoreOutput(
                    request_id=rid,
                    new_token_ids=new_tokens,
                    new_logprobs=new_logprobs,
                    finish_reason=_FINISH_REASON[code],
                    new_prompt_logprobs_tensors=prompt_logprobs.get(rid),
                    stop_reason=ev_stop[k] if ev_stop[k] >= 0 else None,
                    num_cached_tokens=ev_cached[k],
                )
            )
            if code:
                self._drop_live(rid, h)
        outputs.extend(
            EngineCoreOutput(request_id=rid, new_token_ids=[], finish_reason=FinishReason.ABORT)
            for rid in step.empty_rids
        )

        timestamp = time.perf_counter()
        result: dict[int, EngineCoreOutputs] = {}
        if outputs:
            result[0] = EngineCoreOutputs(outputs=outputs, timestamp=timestamp)
        if self.include_finished_set:
            freed = events.finished_all.tolist()
            if freed or self._empty_freed:
                finished_ids = {self._names[h] for h in freed} | set(self._empty_freed)
                self._empty_freed = []
                for h in freed:
                    self._reported(h)
                if 0 in result:
                    result[0].finished_requests = finished_ids
                else:
                    result[0] = EngineCoreOutputs(finished_requests=finished_ids, timestamp=timestamp)
        return result

    # ------------------------------------------------------------------------------------------------ lifecycle
    def reset_prefix_cache(self) -> bool:
        """Forget every published page and recurrent snapshot; ``False`` while pages are in use."""
        return bool(self._core.reset_prefix_cache())

    def check(self) -> None:
        """Run the core's invariant checks, raising ``InvariantError`` on failure."""
        self._core.check()

    def shutdown(self) -> None:
        """Close the core and drop all retained host bookkeeping."""
        try:
            self._core.shutdown()
        finally:
            for attr in "_handles _records _names _reports_due _steps _empty _empty_freed _kv_versions _preempted_kv_requests".split():
                getattr(self, attr).clear()
            self.image_expander = None


__all__ = ("FINISH_ABORT", "FINISH_LENGTH", "FINISH_STOP", "EngineCoreDriver", "cache_group_rows")
