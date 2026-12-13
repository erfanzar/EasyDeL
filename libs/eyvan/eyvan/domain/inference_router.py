# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prefix-cache locality index and composite load/KV-aware replica router."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_PREFIX_CHUNKS = 512
_BLAKE2B = hashlib.blake2b
_ISFINITE = math.isfinite
_FROM_BYTES = int.from_bytes


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if isinstance(text := item.get("text"), str):
                    parts.append(text)
                elif isinstance(inp := item.get("input_text"), str):
                    parts.append(inp)
        return "\n".join(parts)
    if isinstance(content, Mapping) and isinstance(text := content.get("text"), str):
        return text
    return ""


def extract_canonical_prefix(payload: Mapping[str, Any]) -> str:
    """Extract a deterministic prompt prefix string from OpenAI or Anthropic payloads."""
    segments: list[str] = []
    append = segments.append

    if (system := payload.get("system")) is not None:
        if sys_txt := (system if type(system) is str else _extract_text_blocks(system)):
            append(f"system\x1f{sys_txt}")
    if isinstance(instructions := payload.get("instructions"), str) and instructions:
        append(f"instructions\x1f{instructions}")
    if isinstance(tools := payload.get("tools"), list) and tools:
        try:
            append("tools\x1f" + json.dumps(tools, sort_keys=True, separators=(",", ":")))
        except (TypeError, ValueError):
            pass
    if isinstance(messages := payload.get("messages"), list):
        for msg in messages:
            if type(msg) is dict or isinstance(msg, Mapping):
                raw_c = msg.get("content")
                text = raw_c if type(raw_c) is str else _extract_text_blocks(raw_c)
                append(f"{msg.get('role') or ''}\x1f{text}")
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt:
        append(f"prompt\x1f{prompt}")
    elif isinstance(prompt, list) and prompt and isinstance(prompt[0], str) and prompt[0]:
        append(f"prompt\x1f{prompt[0]}")
    if (inp := payload.get("input")) is not None:
        if isinstance(inp, str) and inp:
            append(f"input\x1f{inp}")
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, str):
                    append(f"input\x1f{item}")
                elif isinstance(item, Mapping):
                    raw_c = item.get("content")
                    if text := (raw_c if type(raw_c) is str else _extract_text_blocks(raw_c)):
                        append(f"{item.get('role') or 'input'}\x1f{text}")
    return "\x1e".join(segments)


def compute_prefix_chunk_hashes(
    text: str, *, chunk_chars: int = 256, max_chunks: int = MAX_PREFIX_CHUNKS
) -> tuple[bytes, ...]:
    """Compute chained 64-bit BLAKE2b chunk hashes over ``text``."""
    if not text or chunk_chars <= 0 or max_chunks <= 0:
        return ()
    limit = min(len(text), chunk_chars * max_chunks)
    blake2b = _BLAKE2B
    hashes: list[bytes] = []
    append = hashes.append
    prev = b""
    for offset in range(0, limit, chunk_chars):
        prev = blake2b(prev + text[offset : offset + chunk_chars].encode("utf-8", "ignore"), digest_size=8).digest()
        append(prev)
    return tuple(hashes)


class PrefixLocalityIndex:
    """Bounded LRU + TTL prefix-cache index mapping chained prompt chunks to replicas."""

    def __init__(self, *, ttl_s: float = 300.0, max_entries: int = 50_000) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_entries = max(64, int(max_entries))
        self._nodes: OrderedDict[bytes, dict[str, float]] = OrderedDict()
        self._replica_keys: dict[str, set[bytes]] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def _evict_if_needed(self) -> None:
        nodes = self._nodes
        replica_keys = self._replica_keys
        max_entries = self.max_entries
        while len(nodes) > max_entries:
            oldest_key, oldest_replicas = nodes.popitem(last=False)
            for rid in oldest_replicas:
                if (keys := replica_keys.get(rid)) is not None:
                    keys.discard(oldest_key)
                    if not keys:
                        replica_keys.pop(rid, None)

    def record_route(self, chunk_hashes: Sequence[bytes], replica_id: str, *, now: float) -> None:
        """Record that ``replica_id`` has cached/served ``chunk_hashes`` at timestamp ``now``."""
        if not chunk_hashes or not replica_id:
            return
        nodes = self._nodes
        nodes_get = nodes.get
        move_to_end = nodes.move_to_end
        rep_add = self._replica_keys.setdefault(replica_id, set()).add
        for key in chunk_hashes:
            if (replicas := nodes_get(key)) is None:
                nodes[key] = {replica_id: now}
            else:
                move_to_end(key)
                replicas[replica_id] = now
            rep_add(key)
        if len(nodes) > self.max_entries:
            self._evict_if_needed()

    def match_fractions(
        self, chunk_hashes: Sequence[bytes], eligible_replicas: Sequence[str], *, now: float
    ) -> dict[str, float]:
        """Return longest-prefix match fraction in ``[0.0, 1.0]`` per eligible replica."""
        total = len(chunk_hashes)
        if total == 0 or not eligible_replicas:
            return {rid: 0.0 for rid in eligible_replicas}
        nodes = self._nodes
        first_replicas = nodes.get(chunk_hashes[0])
        if first_replicas is None:
            return {rid: 0.0 for rid in eligible_replicas}

        # Intersect eligible replicas with chunk 0 in C to shrink the active set immediately.
        active = list(first_replicas.keys() & eligible_replicas)
        if not active:
            nodes.move_to_end(chunk_hashes[0])
            return {rid: 0.0 for rid in eligible_replicas}

        cutoff = now - self.ttl_s
        nodes_get = nodes.get
        move_to_end = nodes.move_to_end
        replica_keys = self._replica_keys
        matched: dict[str, int] = {}
        for idx, key in enumerate(chunk_hashes):
            replicas = first_replicas if idx == 0 else nodes_get(key)
            if replicas is None:
                break
            move_to_end(key)
            next_active: list[str] = []
            expired: list[str] | None = None
            depth = idx + 1
            for rid in active:
                if (touched := replicas.get(rid)) is None:
                    continue
                if touched < cutoff:
                    if expired is None:
                        expired = [rid]
                    else:
                        expired.append(rid)
                else:
                    matched[rid] = depth
                    next_active.append(rid)
            if expired is not None:
                for rid in expired:
                    replicas.pop(rid, None)
                    if (keys := replica_keys.get(rid)) is not None:
                        keys.discard(key)
            active = next_active
            if not active:
                break

        if not matched:
            return {rid: 0.0 for rid in eligible_replicas}
        inv_total = 1.0 / float(total)
        return {rid: matched.get(rid, 0) * inv_total for rid in eligible_replicas}

    def invalidate_replica(self, replica_id: str) -> int:
        """Remove every prefix entry held by ``replica_id`` (called on drain/restart)."""
        if not (keys := self._replica_keys.pop(replica_id, None)):
            return 0
        nodes = self._nodes
        removed = 0
        for key in keys:
            replicas = nodes.get(key)
            if replicas is not None and replicas.pop(replica_id, None) is not None:
                removed += 1
                if not replicas:
                    nodes.pop(key, None)
        return removed

    def replica_cached_chunks(self, replica_id: str) -> int:
        """Return number of tracked prefix chunks currently associated with ``replica_id``."""
        keys = self._replica_keys.get(replica_id)
        return 0 if keys is None else len(keys)


@dataclass(frozen=True, slots=True)
class RouterScoringWeights:
    """Weights and thresholds for composite replica routing."""

    weight_prefix_hit: float = 0.45
    weight_load: float = 0.30
    weight_kv_pressure: float = 0.20
    weight_ttft: float = 0.05
    kv_soft_limit: float = 0.85
    preemption_warn_penalty: float = 0.35
    idle_bonus: float = 0.05


_DEFAULT_WEIGHTS = RouterScoringWeights()


@dataclass(frozen=True, slots=True)
class ReplicaRoutingCandidate:
    """Immutable view of one eligible replica for a routing decision."""

    replica_id: str
    endpoint_url: str
    is_preemption_warn: bool = False
    running_requests: int = 0
    waiting_requests: int = 0
    router_inflight: int = 0
    capacity_seqs: int = 32
    kv_cache_utilization: float | None = None
    ttft_ms_ewma: float | None = None


@dataclass(frozen=True, slots=True)
class RankedReplica:
    """Scored replica returned in preference order by :func:`rank_replicas`."""

    replica_id: str
    endpoint_url: str
    score: float
    prefix_hit_fraction: float
    effective_load: float
    kv_pressure: float


def rank_replicas(
    candidates: Sequence[ReplicaRoutingCandidate],
    *,
    prefix_hits: Mapping[str, float] | None = None,
    weights: RouterScoringWeights | None = None,
    tie_break_seed: int = 0,
) -> list[RankedReplica]:
    """Score and rank eligible replicas balancing prefix locality, load, KV pressure, and TTFT."""
    if not candidates:
        return []
    w = _DEFAULT_WEIGHTS if weights is None else weights
    hits_get = None if prefix_hits is None else prefix_hits.get

    ttft_vals = sorted(c.ttft_ms_ewma for c in candidates if c.ttft_ms_ewma is not None and c.ttft_ms_ewma > 0.0)
    if ttft_vals:
        n = len(ttft_vals)
        mid = n >> 1
        med = ttft_vals[mid] if (n & 1) else (ttft_vals[mid - 1] + ttft_vals[mid]) * 0.5
        ttft_ref = 100.0 if med < 100.0 else med
    else:
        ttft_ref = 100.0

    w_hit = w.weight_prefix_hit
    w_load = w.weight_load
    w_kv = w.weight_kv_pressure
    w_ttft = w.weight_ttft
    kv_soft = w.kv_soft_limit
    warn_pen = w.preemption_warn_penalty
    idle_bonus = w.idle_bonus
    isfinite = _ISFINITE
    scored: list[tuple[float, RankedReplica]] = []
    seen_scores: set[float] = set()
    has_ties = False

    for c in candidates:
        raw_hit = 0.0 if hits_get is None else float(hits_get(c.replica_id, 0.0))
        p_hit = 0.0 if raw_hit <= 0.0 else (1.0 if raw_hit >= 1.0 else raw_hit)
        inflight = c.running_requests if c.running_requests >= c.router_inflight else c.router_inflight
        waiting = c.waiting_requests if c.waiting_requests > 0 else 0
        cap = int(c.capacity_seqs)
        load = (inflight + waiting) / (cap if cap >= 1 else 1)
        if load > 1.5:
            load = 1.5

        if (kv_u := c.kv_cache_utilization) is None:
            kv_pen = 0.0
        else:
            kv_raw = float(kv_u)
            kv_raw = 0.0 if kv_raw < 0.0 else (1.0 if kv_raw > 1.0 else kv_raw)
            kv_excess = kv_raw - kv_soft
            kv_pen = kv_raw + 2.0 * kv_excess * kv_excess if kv_excess > 0.0 else kv_raw

        ttft = c.ttft_ms_ewma
        ttft_norm = min(1.0, ttft / ttft_ref) if (ttft is not None and ttft > 0.0 and isfinite(ttft)) else 0.0
        score = (
            w_hit * p_hit
            - w_load * load
            - w_kv * kv_pen
            - w_ttft * ttft_norm
            + (idle_bonus if inflight == 0 and c.waiting_requests == 0 else 0.0)
            - (warn_pen if c.is_preemption_warn else 0.0)
        )
        r_score = round(score, 6)
        if r_score in seen_scores:
            has_ties = True
        else:
            seen_scores.add(r_score)
        scored.append((r_score, RankedReplica(c.replica_id, c.endpoint_url, score, p_hit, load, kv_pen)))

    if not has_ties:
        scored.sort(key=lambda item: -item[0])
        return [item[1] for item in scored]

    blake2b = _BLAKE2B
    from_bytes = _FROM_BYTES
    seed_prefix = f"{tie_break_seed}:"
    counts: dict[float, int] = {}
    for r_score, _ in scored:
        counts[r_score] = counts.get(r_score, 0) + 1
    with_ties = [
        (
            -r_score,
            from_bytes(blake2b((seed_prefix + rep.replica_id).encode(), digest_size=4).digest(), "big")
            if counts[r_score] > 1
            else 0,
            rep,
        )
        for r_score, rep in scored
    ]
    with_ties.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in with_ties]


__all__ = (
    "MAX_PREFIX_CHUNKS",
    "PrefixLocalityIndex",
    "RankedReplica",
    "ReplicaRoutingCandidate",
    "RouterScoringWeights",
    "compute_prefix_chunk_hashes",
    "extract_canonical_prefix",
    "rank_replicas",
)
