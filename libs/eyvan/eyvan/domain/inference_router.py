# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prefix-cache locality index and composite load/KV-aware replica router.

Pure domain module with zero network, persistence, or provider dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_PREFIX_CHUNKS = 512


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(item.get("input_text"), str):
                    parts.append(str(item["input_text"]))
        return "\n".join(parts)
    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def extract_canonical_prefix(payload: Mapping[str, Any]) -> str:
    """Extract a deterministic prompt prefix string from OpenAI or Anthropic payloads."""

    segments: list[str] = []

    system = payload.get("system")
    if system is not None:
        sys_txt = _extract_text_blocks(system)
        if sys_txt:
            segments.append(f"system\x1f{sys_txt}")

    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        segments.append(f"instructions\x1f{instructions}")

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        try:
            segments.append("tools\x1f" + json.dumps(tools, sort_keys=True, separators=(",", ":")))
        except (TypeError, ValueError):
            pass

    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "")
            text = _extract_text_blocks(msg.get("content"))
            segments.append(f"{role}\x1f{text}")

    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt:
        segments.append(f"prompt\x1f{prompt}")
    elif isinstance(prompt, list) and prompt:
        first = prompt[0]
        if isinstance(first, str) and first:
            segments.append(f"prompt\x1f{first}")

    inp = payload.get("input")
    if inp is not None:
        if isinstance(inp, str) and inp:
            segments.append(f"input\x1f{inp}")
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, str):
                    segments.append(f"input\x1f{item}")
                elif isinstance(item, Mapping):
                    role = str(item.get("role") or "input")
                    text = _extract_text_blocks(item.get("content"))
                    if text:
                        segments.append(f"{role}\x1f{text}")

    return "\x1e".join(segments)


def compute_prefix_chunk_hashes(
    text: str,
    *,
    chunk_chars: int = 256,
    max_chunks: int = MAX_PREFIX_CHUNKS,
) -> tuple[bytes, ...]:
    """Compute chained 64-bit BLAKE2b chunk hashes over ``text``."""

    if not text or chunk_chars <= 0 or max_chunks <= 0:
        return ()
    limit = min(len(text), chunk_chars * max_chunks)
    hashes: list[bytes] = []
    prev = b""
    for offset in range(0, limit, chunk_chars):
        chunk = text[offset : offset + chunk_chars].encode("utf-8", errors="ignore")
        digest = hashlib.blake2b(prev + chunk, digest_size=8).digest()
        hashes.append(digest)
        prev = digest
    return tuple(hashes)


@dataclass(slots=True)
class _PrefixNode:
    """One prefix-chain node storing per-replica touch timestamps."""

    key: bytes
    replicas: dict[str, float] = field(default_factory=dict)


class PrefixLocalityIndex:
    """Bounded LRU + TTL prefix-cache index mapping chained prompt chunks to replicas."""

    def __init__(self, *, ttl_s: float = 300.0, max_entries: int = 50_000) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_entries = max(64, int(max_entries))
        self._nodes: OrderedDict[bytes, _PrefixNode] = OrderedDict()
        self._replica_keys: dict[str, set[bytes]] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def _evict_if_needed(self) -> None:
        while len(self._nodes) > self.max_entries:
            oldest_key, oldest_node = self._nodes.popitem(last=False)
            for replica_id in oldest_node.replicas:
                keys = self._replica_keys.get(replica_id)
                if keys is not None:
                    keys.discard(oldest_key)
                    if not keys:
                        self._replica_keys.pop(replica_id, None)

    def record_route(self, chunk_hashes: Sequence[bytes], replica_id: str, *, now: float) -> None:
        """Record that ``replica_id`` has cached/served ``chunk_hashes`` at timestamp ``now``."""

        if not chunk_hashes or not replica_id:
            return
        rep_keys = self._replica_keys.setdefault(replica_id, set())
        for key in chunk_hashes:
            node = self._nodes.get(key)
            if node is None:
                node = _PrefixNode(key=key)
                self._nodes[key] = node
            else:
                self._nodes.move_to_end(key)
            node.replicas[replica_id] = now
            rep_keys.add(key)
        self._evict_if_needed()

    def match_fractions(
        self,
        chunk_hashes: Sequence[bytes],
        eligible_replicas: Sequence[str],
        *,
        now: float,
    ) -> dict[str, float]:
        """Return longest-prefix match fraction in ``[0.0, 1.0]`` per eligible replica."""

        total = len(chunk_hashes)
        if total == 0 or not eligible_replicas:
            return {rid: 0.0 for rid in eligible_replicas}

        eligible_set = set(eligible_replicas)
        active = set(eligible_set)
        matched_counts: dict[str, int] = {rid: 0 for rid in eligible_set}
        cutoff = now - self.ttl_s

        for idx, key in enumerate(chunk_hashes):
            if not active:
                break
            node = self._nodes.get(key)
            if node is None:
                break
            self._nodes.move_to_end(key)
            still_matching: set[str] = set()
            expired: list[str] = []
            for rid in active:
                touched = node.replicas.get(rid)
                if touched is None:
                    continue
                if touched < cutoff:
                    expired.append(rid)
                    continue
                matched_counts[rid] = idx + 1
                still_matching.add(rid)
            for rid in expired:
                node.replicas.pop(rid, None)
                keys = self._replica_keys.get(rid)
                if keys is not None:
                    keys.discard(key)
            active = still_matching

        inv_total = 1.0 / float(total)
        return {rid: matched_counts[rid] * inv_total for rid in eligible_replicas}

    def invalidate_replica(self, replica_id: str) -> int:
        """Remove every prefix entry held by ``replica_id`` (called on drain/restart)."""

        keys = self._replica_keys.pop(replica_id, None)
        if not keys:
            return 0
        removed = 0
        for key in keys:
            node = self._nodes.get(key)
            if node is not None and replica_id in node.replicas:
                node.replicas.pop(replica_id, None)
                removed += 1
                if not node.replicas:
                    self._nodes.pop(key, None)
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
    w = weights or RouterScoringWeights()
    hits = prefix_hits or {}

    ttft_values = [c.ttft_ms_ewma for c in candidates if c.ttft_ms_ewma is not None and c.ttft_ms_ewma > 0.0]
    ttft_ref = max(100.0, statistics.median(ttft_values)) if ttft_values else 100.0

    ranked: list[tuple[float, int, RankedReplica]] = []
    for c in candidates:
        p_hit = min(1.0, max(0.0, float(hits.get(c.replica_id, 0.0))))
        inflight = max(c.running_requests, c.router_inflight)
        cap = max(1, int(c.capacity_seqs))
        load = min(1.5, float(inflight + max(0, c.waiting_requests)) / float(cap))

        kv_raw = 0.0 if c.kv_cache_utilization is None else min(1.0, max(0.0, float(c.kv_cache_utilization)))
        kv_excess = max(0.0, kv_raw - w.kv_soft_limit)
        kv_pen = kv_raw + 2.0 * (kv_excess * kv_excess)

        ttft_norm = 0.0
        if c.ttft_ms_ewma is not None and c.ttft_ms_ewma > 0.0 and math.isfinite(c.ttft_ms_ewma):
            ttft_norm = min(1.0, c.ttft_ms_ewma / ttft_ref)

        is_idle = inflight == 0 and c.waiting_requests == 0
        score = (
            w.weight_prefix_hit * p_hit
            - w.weight_load * load
            - w.weight_kv_pressure * kv_pen
            - w.weight_ttft * ttft_norm
            + (w.idle_bonus if is_idle else 0.0)
            - (w.preemption_warn_penalty if c.is_preemption_warn else 0.0)
        )
        # Deterministic per-request tie-breaker avoids synchronized herding across cold replicas.
        tie = int.from_bytes(
            hashlib.blake2b(f"{tie_break_seed}:{c.replica_id}".encode(), digest_size=4).digest(),
            "big",
        )
        ranked.append(
            (
                round(score, 6),
                tie,
                RankedReplica(
                    replica_id=c.replica_id,
                    endpoint_url=c.endpoint_url,
                    score=score,
                    prefix_hit_fraction=p_hit,
                    effective_load=load,
                    kv_pressure=kv_pen,
                ),
            )
        )

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in ranked]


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
