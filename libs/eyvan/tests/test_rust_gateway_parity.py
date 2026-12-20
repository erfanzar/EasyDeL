# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Differential Python-vs-Rust parity, internal API, and live end-to-end tests for ``eyvan-gateway``.

Covers:
1. 1,000 randomized OpenAI/Anthropic payload parity for ``extract_canonical_prefix`` and
   ``compute_prefix_chunk_hashes`` against the compiled ``eyvan-gateway`` binary.
2. 1,000 randomized fleet scenarios for ``rank_replicas`` (exact ordering, tie-breaking,
   and floating-point score parity).
3. Multi-hundred-step ``PrefixLocalityIndex`` LRU eviction, TTL expiry, and instant replica
   invalidation parity.
4. Anti-SSRF pinned-IP validation vectors (RFC 5737 / loopback / link-local / private / mismatch).
5. Control-plane ``gateway_internal.py`` routes: constant-time bearer auth, monotonic revision
   snapshots with ``304 Not Modified``, scale-from-zero wake RPC, and batched activity flush.
6. Live end-to-end HTTP/SSE proxy against the compiled ``eyvan-gateway`` binary:
   all 12 ``/inference/*`` routes, unbuffered SSE streaming without gzip, prefix stickiness and
   drain eviction, pre-first-token failover (HTTP 503 + mid-header TCP drop), strict anti-SSRF
   blocking without ``--allow-loopback-upstreams``, scale-from-zero hold + wake, batched
   activity flush, and zero-leak churn cleanup.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import socket
import subprocess
import threading
import time
import typing as tp
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from eyvan.config import EyvanSettings
from eyvan.domain.inference_router import (
    MAX_PREFIX_CHUNKS,
    PrefixLocalityIndex,
    ReplicaRoutingCandidate,
    RouterScoringWeights,
    compute_prefix_chunk_hashes,
    extract_canonical_prefix,
    rank_replicas,
)
from eyvan.records import (
    InferenceReplicaState,
    InferenceReplicaTelemetry,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    Role,
    RoleGrant,
)
from eyvan.server.api.app import create_app
from eyvan.server.api.dashboard_sessions import SESSION_COOKIE
from eyvan.server.persistence.memory import InMemoryRepository

pytestmark = pytest.mark.fast

_EYVAN_ROOT = Path(__file__).resolve().parents[1]
_SYNTHETIC_INTERNAL_TOKEN = "eyv_internal_gw_synthetic_test_token_0001"


def _find_or_build_gateway_binary() -> Path:
    candidates = (
        _EYVAN_ROOT / "rust" / "target" / "release" / "eyvan-gateway",
        _EYVAN_ROOT / "rust" / "crates" / "eyvan-gateway" / "target" / "release" / "eyvan-gateway",
        _EYVAN_ROOT / "rust" / "target" / "debug" / "eyvan-gateway",
        _EYVAN_ROOT / "rust" / "crates" / "eyvan-gateway" / "target" / "debug" / "eyvan-gateway",
    )
    for cand in candidates:
        if cand.is_file():
            return cand

    crate_manifest = _EYVAN_ROOT / "rust" / "crates" / "eyvan-gateway" / "Cargo.toml"
    workspace_manifest = _EYVAN_ROOT / "rust" / "Cargo.toml"
    manifest = workspace_manifest if workspace_manifest.is_file() else crate_manifest
    env = dict(os.environ)
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:/opt/homebrew/bin:{env.get('PATH', '')}"
    cmd = ["cargo", "build", "--offline", "--manifest-path", str(manifest)]
    if manifest == workspace_manifest:
        cmd.extend(["-p", "eyvan-gateway"])
    subprocess.run(cmd, check=True, env=env)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise RuntimeError("eyvan-gateway binary was not produced by cargo build")


@pytest.fixture(scope="module")
def gateway_bin() -> Path:
    return _find_or_build_gateway_binary()


def _eval_rust_batch(gateway_bin: Path, items: list[dict[str, tp.Any]]) -> list[dict[str, tp.Any]]:
    payload = json.dumps({"op": "batch", "items": items}, separators=(",", ":")).encode("utf-8")
    proc = subprocess.run(
        [str(gateway_bin), "--eval-router-stdin"],
        input=payload,
        capture_output=True,
        check=True,
    )
    decoded = json.loads(proc.stdout.decode("utf-8"))
    return list(decoded["results"])


def _rand_text(rng: random.Random, min_len: int = 0, max_len: int = 90) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.;:-_/\n\téüñ日本語🚀"
    n = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(n))


def _rand_content(rng: random.Random) -> tp.Any:
    kind = rng.randint(0, 5)
    if kind == 0:
        return _rand_text(rng, 0, 80)
    if kind == 1:
        blocks: list[tp.Any] = []
        for _ in range(rng.randint(0, 4)):
            bkind = rng.randint(0, 4)
            if bkind == 0:
                blocks.append(_rand_text(rng, 0, 40))
            elif bkind == 1:
                blocks.append({"type": "text", "text": _rand_text(rng, 0, 40)})
            elif bkind == 2:
                blocks.append({"type": "input_text", "input_text": _rand_text(rng, 0, 40)})
            elif bkind == 3:
                blocks.append({"type": "image_url", "url": "https://example.invalid/img.png"})
            else:
                blocks.append(123)
        return blocks
    if kind == 2:
        return {"text": _rand_text(rng, 0, 50)}
    if kind == 3:
        return {"other": "ignored"}
    if kind == 4:
        return None
    return 42


def _rand_tool_value(rng: random.Random, depth: int = 0) -> tp.Any:
    if depth >= 2:
        choice = rng.randint(0, 4)
        if choice == 0:
            return _rand_text(rng, 0, 24)
        if choice == 1:
            return rng.randint(-1000, 1000)
        if choice == 2:
            return round(rng.uniform(-50.0, 50.0), 3)
        if choice == 3:
            return rng.choice([True, False])
        return None
    choice = rng.randint(0, 5)
    if choice == 0:
        return {f"k_{rng.choice(['z', 'a', 'm', 'b', 'é'])}": _rand_tool_value(rng, depth + 1) for _ in range(3)}
    if choice == 1:
        return [_rand_tool_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return _rand_tool_value(rng, 2)


def _rand_payload(rng: random.Random) -> dict[str, tp.Any]:
    payload: dict[str, tp.Any] = {}
    if rng.random() < 0.55:
        payload["system"] = _rand_content(rng)
    if rng.random() < 0.40:
        payload["instructions"] = _rand_text(rng, 0, 60) if rng.random() < 0.8 else 999
    if rng.random() < 0.45:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": f"fn_{rng.randint(0, 9)}",
                    "parameters": _rand_tool_value(rng, 0),
                },
            }
            for _ in range(rng.randint(0, 3))
        ]
    if rng.random() < 0.70:
        msgs: list[tp.Any] = []
        for _ in range(rng.randint(0, 5)):
            if rng.random() < 0.1:
                msgs.append("not-a-dict")
            else:
                role = rng.choice(["system", "user", "assistant", "tool", "", None, False, 0, 7])
                msgs.append({"role": role, "content": _rand_content(rng)})
        payload["messages"] = msgs
    if rng.random() < 0.35:
        pkind = rng.randint(0, 2)
        if pkind == 0:
            payload["prompt"] = _rand_text(rng, 0, 100)
        elif pkind == 1:
            payload["prompt"] = [_rand_text(rng, 0, 100) for _ in range(rng.randint(0, 2))]
        else:
            payload["prompt"] = [123]
    if rng.random() < 0.40:
        ikind = rng.randint(0, 2)
        if ikind == 0:
            payload["input"] = _rand_text(rng, 0, 80)
        elif ikind == 1:
            items: list[tp.Any] = []
            for _ in range(rng.randint(0, 4)):
                if rng.random() < 0.4:
                    items.append(_rand_text(rng, 0, 40))
                else:
                    items.append(
                        {
                            "role": rng.choice(["user", "developer", "", None]),
                            "content": _rand_content(rng),
                        }
                    )
            payload["input"] = items
        else:
            payload["input"] = None
    return payload


# ------------------------------------------------------------------ 1. Differential Router Parity


def test_differential_extract_canonical_prefix_and_chunk_hashes_1000_payloads(gateway_bin: Path) -> None:
    rng = random.Random(20261212)
    payloads = [_rand_payload(rng) for _ in range(1000)]
    # Explicitly cover CPython dtoa float serialization boundaries (< 1e-4 and >= 1e16) inside `tools`.
    float_edge_values = [
        0.0,
        -0.0,
        1e-10,
        1e-5,
        2.5e-5,
        -1e-5,
        9.999e-5,
        1e-4,
        0.5,
        1.0,
        1e15,
        9.999e15,
        1e16,
        1.2345e16,
        1e20,
        -1e20,
    ]
    payloads[0] = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "float_edges", "values": float_edge_values},
            }
        ],
        "messages": [{"role": "user", "content": "float boundary parity check"}],
    }
    chunk_params = [(rng.choice([16, 32, 64, 128, 256]), rng.choice([2, 8, 64, MAX_PREFIX_CHUNKS])) for _ in range(1000)]

    py_prefixes: list[str] = []
    py_hashes: list[list[str]] = []
    rust_commands: list[dict[str, tp.Any]] = []

    for payload, (chunk_chars, max_chunks) in zip(payloads, chunk_params, strict=True):
        prefix = extract_canonical_prefix(payload)
        hashes = [h.hex() for h in compute_prefix_chunk_hashes(prefix, chunk_chars=chunk_chars, max_chunks=max_chunks)]
        py_prefixes.append(prefix)
        py_hashes.append(hashes)
        rust_commands.append({"op": "extract_canonical_prefix", "payload": payload})
        rust_commands.append(
            {
                "op": "compute_prefix_chunk_hashes",
                "text": prefix,
                "chunk_chars": chunk_chars,
                "max_chunks": max_chunks,
            }
        )

    rust_results = _eval_rust_batch(gateway_bin, rust_commands)
    assert len(rust_results) == 2000

    for idx in range(1000):
        rs_prefix = rust_results[idx * 2]["prefix"]
        rs_hashes = rust_results[idx * 2 + 1]["hashes_hex"]
        assert rs_prefix == py_prefixes[idx], f"prefix mismatch at payload #{idx}"
        assert rs_hashes == py_hashes[idx], f"chunk hash mismatch at payload #{idx}"


def test_differential_rank_replicas_1000_scenarios(gateway_bin: Path) -> None:
    rng = random.Random(20261213)
    rust_commands: list[dict[str, tp.Any]] = []
    py_outputs: list[list[tp.Any]] = []

    for idx in range(1000):
        num_cands = rng.randint(1, 10)
        # Every 10th scenario intentionally creates identical metrics to stress BLAKE2b tie-breaking!
        force_tie = idx % 10 == 0
        candidates: list[ReplicaRoutingCandidate] = []
        prefix_hits: dict[str, float] = {}
        for j in range(num_cands):
            rid = f"rep-{idx}-{j}"
            if force_tie:
                cand = ReplicaRoutingCandidate(
                    replica_id=rid,
                    endpoint_url=f"http://198.51.100.{10 + j}:8001",
                    is_preemption_warn=False,
                    running_requests=2,
                    waiting_requests=0,
                    router_inflight=2,
                    capacity_seqs=32,
                    kv_cache_utilization=0.35,
                    ttft_ms_ewma=50.0,
                )
                prefix_hits[rid] = 0.5
            else:
                cand = ReplicaRoutingCandidate(
                    replica_id=rid,
                    endpoint_url=f"http://198.51.100.{10 + j}:8001",
                    is_preemption_warn=rng.random() < 0.2,
                    running_requests=rng.randint(0, 64),
                    waiting_requests=rng.randint(0, 32),
                    router_inflight=rng.randint(0, 64),
                    capacity_seqs=rng.choice([1, 8, 16, 32, 64]),
                    kv_cache_utilization=None if rng.random() < 0.2 else round(rng.uniform(0.0, 1.0), 4),
                    ttft_ms_ewma=None if rng.random() < 0.25 else round(rng.uniform(0.0, 2000.0), 3),
                )
                if rng.random() < 0.8:
                    prefix_hits[rid] = round(rng.uniform(-0.1, 1.1), 4)
            candidates.append(cand)

        weights = RouterScoringWeights(
            weight_prefix_hit=round(rng.uniform(0.0, 1.5), 3),
            weight_load=round(rng.uniform(0.0, 1.5), 3),
            weight_kv_pressure=round(rng.uniform(0.0, 1.5), 3),
            weight_ttft=round(rng.uniform(0.0, 0.5), 3),
            kv_soft_limit=round(rng.uniform(0.5, 0.95), 3),
            preemption_warn_penalty=round(rng.uniform(0.0, 1.0), 3),
            idle_bonus=round(rng.uniform(0.0, 0.2), 3),
        )
        seed = rng.randint(0, 1_000_000)

        py_ranked = rank_replicas(candidates, prefix_hits=prefix_hits, weights=weights, tie_break_seed=seed)
        py_outputs.append(py_ranked)
        rust_commands.append(
            {
                "op": "rank_replicas",
                "candidates": [
                    {
                        "replica_id": c.replica_id,
                        "endpoint_url": c.endpoint_url,
                        "is_preemption_warn": c.is_preemption_warn,
                        "running_requests": c.running_requests,
                        "waiting_requests": c.waiting_requests,
                        "router_inflight": c.router_inflight,
                        "capacity_seqs": c.capacity_seqs,
                        "kv_cache_utilization": c.kv_cache_utilization,
                        "ttft_ms_ewma": c.ttft_ms_ewma,
                    }
                    for c in candidates
                ],
                "prefix_hits": prefix_hits,
                "weights": {
                    "weight_prefix_hit": weights.weight_prefix_hit,
                    "weight_load": weights.weight_load,
                    "weight_kv_pressure": weights.weight_kv_pressure,
                    "weight_ttft": weights.weight_ttft,
                    "kv_soft_limit": weights.kv_soft_limit,
                    "preemption_warn_penalty": weights.preemption_warn_penalty,
                    "idle_bonus": weights.idle_bonus,
                },
                "tie_break_seed": seed,
            }
        )

    rust_results = _eval_rust_batch(gateway_bin, rust_commands)
    assert len(rust_results) == 1000
    for idx, (py_ranked, rs_res) in enumerate(zip(py_outputs, rust_results, strict=True)):
        rs_ranked = rs_res["ranked"]
        assert [r["replica_id"] for r in rs_ranked] == [r.replica_id for r in py_ranked], (
            f"ranking order mismatch at scenario #{idx}"
        )
        for py_r, rs_r in zip(py_ranked, rs_ranked, strict=True):
            assert math.isclose(rs_r["score"], py_r.score, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rs_r["prefix_hit_fraction"], py_r.prefix_hit_fraction, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rs_r["effective_load"], py_r.effective_load, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rs_r["kv_pressure"], py_r.kv_pressure, rel_tol=1e-12, abs_tol=1e-12)


def test_differential_prefix_locality_index_lru_ttl_and_invalidation(gateway_bin: Path) -> None:
    rng = random.Random(20261214)
    ttl_s = 30.0
    max_entries = 64
    py_index = PrefixLocalityIndex(ttl_s=ttl_s, max_entries=max_entries)

    # Pool of 20 distinct prompt chunk chains so LRU eviction and partial-prefix hits trigger heavily.
    prompt_chains: list[tuple[bytes, ...]] = []
    for i in range(20):
        shared = f"shared-prefix-group-{i % 4}: " + ("abc " * 40)
        unique = f"turn-{i}-" + ("xyz " * rng.randint(5, 25))
        prompt_chains.append(compute_prefix_chunk_hashes(shared + unique, chunk_chars=32))

    replicas = [f"r-{i}" for i in range(6)]
    actions: list[dict[str, tp.Any]] = []
    py_results: list[dict[str, tp.Any]] = []
    now = 100.0

    for _step in range(300):
        now += rng.uniform(0.5, 8.0)
        kind = rng.choice(["record", "record", "match", "match", "invalidate", "count", "len"])
        if kind == "record":
            chain = rng.choice(prompt_chains)
            rid = rng.choice(replicas)
            py_index.record_route(chain, rid, now=now)
            actions.append(
                {"action": "record_route", "hashes_hex": [h.hex() for h in chain], "replica_id": rid, "now": now}
            )
            py_results.append({"len": len(py_index)})
        elif kind == "match":
            chain = rng.choice(prompt_chains)
            eligible = rng.sample(replicas, rng.randint(1, len(replicas)))
            fracs = py_index.match_fractions(chain, eligible, now=now)
            actions.append(
                {
                    "action": "match_fractions",
                    "hashes_hex": [h.hex() for h in chain],
                    "eligible_replicas": eligible,
                    "now": now,
                }
            )
            py_results.append({"fractions": fracs})
        elif kind == "invalidate":
            rid = rng.choice(replicas)
            removed = py_index.invalidate_replica(rid)
            actions.append({"action": "invalidate_replica", "replica_id": rid})
            py_results.append({"removed": removed, "len": len(py_index)})
        elif kind == "count":
            rid = rng.choice(replicas)
            actions.append({"action": "replica_cached_chunks", "replica_id": rid})
            py_results.append({"count": py_index.replica_cached_chunks(rid)})
        else:
            actions.append({"action": "len"})
            py_results.append({"len": len(py_index)})

    rs_session = _eval_rust_batch(
        gateway_bin,
        [{"op": "prefix_index_session", "ttl_s": ttl_s, "max_entries": max_entries, "actions": actions}],
    )[0]["results"]
    assert len(rs_session) == len(py_results)
    for step, (py_r, rs_r) in enumerate(zip(py_results, rs_session, strict=True)):
        if "fractions" in py_r:
            assert rs_r["fractions"].keys() == py_r["fractions"].keys(), f"keys mismatch at step {step}"
            for k, v in py_r["fractions"].items():
                assert math.isclose(rs_r["fractions"][k], v, rel_tol=1e-12, abs_tol=1e-12), (
                    f"fraction mismatch for {k} at step {step}"
                )
        else:
            assert rs_r == py_r, f"state mismatch at step {step}: py={py_r} rs={rs_r}"


def test_anti_ssrf_validation_vectors(gateway_bin: Path) -> None:
    vectors: list[tuple[str, str | None, bool, bool]] = [
        # (endpoint_url, pinned_cell_ip, allow_loopback, expected_ok)
        ("http://169.254.169.254/latest/meta-data", None, False, False),
        ("http://169.254.169.254/latest/meta-data", "169.254.169.254", False, False),
        ("http://169.254.169.254/latest/meta-data", None, True, False),
        ("http://[::ffff:169.254.169.254]:8001", None, False, False),
        ("http://127.0.0.1:8001", None, False, False),
        ("http://[::1]:8001", None, False, False),
        ("http://[::ffff:127.0.0.1]:8001", None, False, False),
        ("http://0.0.0.0:8001", None, False, False),
        ("http://[fe80::1]:8001", None, False, False),
        ("http://[fd00::1]:8001", None, False, False),
        ("http://10.0.0.10:8001", None, False, False),
        ("http://172.16.0.10:8001", None, False, False),
        ("http://192.168.1.10:8001", None, False, False),
        ("http://100.64.0.10:8001", None, False, False),
        ("http://unpinned.example:8001", None, False, False),
        ("http://user:pass@198.51.100.10:8001", "198.51.100.10", False, False),
        ("http://198.51.100.11:8001", "198.51.100.10", False, False),
        ("http://198.51.100.99:8001", "127.0.0.1", True, False),
        ("https://replica.example:8001", "198.51.100.10", False, False),
        # Valid pinned endpoints (RFC 5737 doc IP + pinned VPC IP + HTTPS IP) and explicit loopback dev mode.
        ("http://198.51.100.10:8001", "198.51.100.10", False, True),
        ("https://198.51.100.10:8443", "198.51.100.10", False, True),
        ("http://10.0.0.10:8001", "10.0.0.10", False, True),
        ("http://127.0.0.1:8001", None, True, True),
        ("http://127.0.0.1:8001", "127.0.0.1", True, True),
    ]
    cmds = [
        {"op": "validate_ssrf", "endpoint_url": url, "pinned_cell_ip": pinned, "allow_loopback": allow_lb}
        for url, pinned, allow_lb, _ in vectors
    ]
    results = _eval_rust_batch(gateway_bin, cmds)
    for (url, pinned, allow_lb, expected_ok), res in zip(vectors, results, strict=True):
        assert res["ok"] is expected_ok, f"SSRF mismatch for ({url}, {pinned}, allow_lb={allow_lb}): {res}"


# ------------------------------------------------------------------ 2. Control-Plane Internal API Tests


class _TestVerifier:
    _PRINCIPALS: tp.ClassVar[dict[str, Principal]] = {
        "alice": Principal(subject="alice", grants=(RoleGrant(role=Role.FLEET_ADMIN),)),
    }

    async def verify(self, token: str) -> Principal:
        if token not in self._PRINCIPALS:
            raise ValueError("unknown token")
        return self._PRINCIPALS[token]


def _dashboard_headers(app: FastAPI) -> dict[str, str]:
    cookie = app.state.dashboard_sessions.create_session(access_token="alice", id_token=None, expires_in=600)
    return {"Cookie": f"{SESSION_COOKIE}={cookie}", "Origin": app.state.authenticator.settings.public_url}


async def _build_control_plane_app(tmp_path: Path):
    repo = InMemoryRepository()
    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
        await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))

    settings = EyvanSettings(
        controller_enabled=False,
        artifact_token_key="synthetic-test-inference-secret-key-0001",
        artifact_store_uri=str(tmp_path / "artifacts"),
        local_state_path=str(tmp_path / "state.json"),
    )
    app = create_app(
        settings=settings,
        repository=repo,
        verifier=_TestVerifier(),
        gateway_internal_token=_SYNTHETIC_INTERNAL_TOKEN,
    )
    return app, repo


def test_gateway_internal_routes_auth_snapshot_revision_wake_and_activity(tmp_path: Path) -> None:
    async def _run() -> None:
        app, _ = await _build_control_plane_app(tmp_path)
        transport = httpx.ASGITransport(app=app)
        gw_headers = {"Authorization": f"Bearer {_SYNTHETIC_INTERNAL_TOKEN}"}
        dashboard = _dashboard_headers(app)

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Missing or wrong bearer token must be rejected with 401 and no-store.
            r_unauth = await client.get("/api/v1/internal/gateway/snapshot")
            assert r_unauth.status_code == 401
            r_wrong = await client.get(
                "/api/v1/internal/gateway/snapshot",
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert r_wrong.status_code == 401
            assert r_wrong.headers.get("cache-control") == "no-store"

            # Create a scaled-to-zero deployment via management API.
            create_resp = await client.post(
                "/api/v1/inference/deployments",
                headers=dashboard,
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": "qwen3-8b",
                    "name": "Qwen3 8B",
                    "engine_spec": {
                        "engine": "esurge",
                        "model": "Qwen/Qwen3-8B",
                        "served_model_name": "qwen3-8b",
                        "model_aliases": ["qwen-8b"],
                    },
                    "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                    "autoscale_policy": {
                        "min_replicas": 0,
                        "target_replicas": 0,
                        "max_replicas": 4,
                        "cold_start_hold_timeout_s": 10,
                    },
                },
            )
            assert create_resp.status_code == 201, create_resp.text
            dep_id = create_resp.json()["deployment"]["id"]
            api_key = create_resp.json()["api_key"]

            # First snapshot fetch returns revision 1 with decrypted upstream key and no-store.
            s1 = await client.get("/api/v1/internal/gateway/snapshot", headers=gw_headers)
            assert s1.status_code == 200
            assert s1.headers.get("cache-control") == "no-store"
            body1 = s1.json()
            rev1 = body1["revision"]
            assert rev1 >= 1
            assert len(body1["deployments"]) == 1
            dep_snap = body1["deployments"][0]
            assert dep_snap["id"] == dep_id
            assert dep_snap["upstream_api_key"] == api_key
            assert dep_snap["state"] == "scaled_to_zero"

            # Same since_revision -> 304 Not Modified, even under concurrent overlapping snapshot requests!
            concurrent_snaps = await asyncio.gather(
                *(
                    client.get(
                        f"/api/v1/internal/gateway/snapshot?since_revision={rev1}",
                        headers=gw_headers,
                    )
                    for _ in range(8)
                )
            )
            for s_not_mod in concurrent_snaps:
                assert s_not_mod.status_code == 304
                assert s_not_mod.headers.get("x-eyvan-gateway-revision") == str(rev1)

            # Wake from zero via internal endpoint -> bumps revision on next snapshot!
            wake_missing = await client.post(
                "/api/v1/internal/gateway/deployments/inf_nonexistent/wake",
                headers=gw_headers,
            )
            assert wake_missing.status_code == 404

            wake_ok = await client.post(
                f"/api/v1/internal/gateway/deployments/{dep_id}/wake",
                headers=gw_headers,
            )
            assert wake_ok.status_code == 200
            assert wake_ok.json()["state"] == "active"
            assert wake_ok.json()["desired_replicas"] == 1

            # Spawn a replica and set pinned cell IP.
            service = app.state.service
            rep = await service.spawn_inference_replica(dep_id)
            assert rep is not None
            service.record_cell_head_ip("cell-1", "198.51.100.20")
            await service.apply_inference_replica_update(
                rep.replica_id,
                state=InferenceReplicaState.READY,
                cell_id="cell-1",
                endpoint_url="http://198.51.100.20:8001",
                telemetry=InferenceReplicaTelemetry(
                    running_requests=1,
                    waiting_requests=0,
                    kv_cache_utilization=0.25,
                    observed_at=datetime.now(UTC),
                ),
            )

            s2 = await client.get(
                f"/api/v1/internal/gateway/snapshot?since_revision={rev1}",
                headers=gw_headers,
            )
            assert s2.status_code == 200
            body2 = s2.json()
            assert body2["revision"] > rev1
            rep_snap = body2["deployments"][0]["replicas"][0]
            assert rep_snap["pinned_cell_ip"] == "198.51.100.20"
            assert rep_snap["state"] == "ready"

            # Activity batch updates last_request_at and ignores unknown/ghost replicas (no leaks).
            now_ms = int(time.time() * 1000)
            act_resp = await client.post(
                "/api/v1/internal/gateway/activity",
                headers=gw_headers,
                json={
                    "gateway_id": "gw-test-1",
                    "reported_at_epoch_ms": now_ms,
                    "deployments": [
                        {
                            "deployment_id": dep_id,
                            "last_request_epoch_ms": now_ms,
                            "request_count": 5,
                            "error_count": 0,
                            "prefix_hit_sum": 3.5,
                        }
                    ],
                    "replicas": [
                        {
                            "deployment_id": dep_id,
                            "replica_id": rep.replica_id,
                            "inflight": 0,
                            "ttft_ms_ewma": 22.5,
                            "request_count": 5,
                            "error_count": 0,
                        },
                        {
                            "deployment_id": dep_id,
                            "replica_id": "ghost-replica-must-not-leak",
                            "inflight": 0,
                            "ttft_ms_ewma": 99.0,
                            "request_count": 1,
                            "error_count": 0,
                        },
                    ],
                },
            )
            assert act_resp.status_code == 200
            assert act_resp.json()["accepted_deployments"] == 1
            assert act_resp.json()["accepted_replicas"] == 1
            assert "ghost-replica-must-not-leak" not in app.state.inference_router._router_ttft_ms

            # Delete deployment -> next snapshot prunes router_runtime cleanly.
            del_resp = await client.delete(f"/api/v1/inference/deployments/{dep_id}", headers=dashboard)
            assert del_resp.status_code == 204
            s3 = await client.get(
                f"/api/v1/internal/gateway/snapshot?since_revision={body2['revision']}",
                headers=gw_headers,
            )
            assert s3.status_code == 200
            assert s3.json()["deployments"] == []
            assert rep.replica_id not in app.state.inference_router._router_ttft_ms

        await app.state.inference_router.close()

    asyncio.run(_run())


# ------------------------------------------------------------------ 3. Live End-to-End Binary Integration Tests


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ThreadedUvicorn:
    """Run a real FastAPI ASGI app on 127.0.0.1 in a background thread with deterministic teardown."""

    def __init__(self, app: tp.Any, port: int) -> None:
        self.port = port
        self._config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self._server.started:
                return
            time.sleep(0.02)
        raise RuntimeError("background uvicorn server failed to start")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


def _start_mock_upstream_thread(label: str, fail_mode: dict[str, str]) -> tuple[int, threading.Event, threading.Thread]:
    """Start a lightweight raw-TCP HTTP/SSE mock upstream server on an ephemeral loopback port."""

    ready = threading.Event()
    stop = threading.Event()
    port_holder: list[int] = []

    def _serve() -> None:
        async def _run() -> None:
            async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    raw_headers = await reader.readuntil(b"\r\n\r\n")
                    req_line = raw_headers.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
                    path = req_line.split(" ")[1] if len(req_line.split(" ")) >= 2 else "/"
                    content_length = 0
                    headers_map: dict[str, str] = {}
                    for line in raw_headers.split(b"\r\n")[1:]:
                        if b":" in line:
                            k, v = line.split(b":", 1)
                            headers_map[k.decode("ascii", errors="replace").lower()] = v.decode(
                                "ascii", errors="replace"
                            ).strip()
                    if "content-length" in headers_map:
                        content_length = int(headers_map["content-length"])
                    body = await reader.readexactly(content_length) if content_length > 0 else b""
                    mode = fail_mode.get(label, "ok")

                    if mode == "status_503":
                        err = b'{"error":"replica overloaded"}'
                        writer.write(
                            b"HTTP/1.1 503 Service Unavailable\r\n"
                            b"Content-Type: application/json\r\n"
                            + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode("ascii")
                            + err
                        )
                        await writer.drain()
                        return

                    if mode == "drop_before_first_token":
                        writer.write(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                        )
                        await writer.drain()
                        return

                    decoded = json.loads(body.decode("utf-8")) if body else {}
                    if decoded.get("stream") is True:
                        chunks = [
                            f'data: {{"replica":"{label}","delta":"hello"}}\n\n'.encode(),
                            b'data: {"delta":"!"}\n\n',
                            b"data: [DONE]\n\n",
                        ]
                        writer.write(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: text/event-stream\r\n"
                            b"Transfer-Encoding: chunked\r\n"
                            b"Connection: close\r\n\r\n"
                        )
                        for ch in chunks:
                            writer.write(f"{len(ch):x}\r\n".encode("ascii") + ch + b"\r\n")
                        writer.write(b"0\r\n\r\n")
                        await writer.drain()
                        return

                    resp_obj: dict[str, tp.Any]
                    if path == "/v1/messages":
                        resp_obj = {
                            "id": "msg_live",
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "text", "text": f"anthropic from {label}"}],
                            "seen_x_api_key": headers_map.get("x-api-key"),
                            "seen_anthropic_version": headers_map.get("anthropic-version"),
                        }
                    elif path == "/v1/messages/count_tokens":
                        resp_obj = {"input_tokens": 17, "replica": label}
                    else:
                        resp_obj = {
                            "id": "cmpl_live",
                            "replica": label,
                            "path": path,
                            "seen_auth": headers_map.get("authorization"),
                        }
                    resp_bytes = json.dumps(resp_obj).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(resp_bytes)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        + resp_bytes
                    )
                    await writer.drain()
                except Exception:
                    pass
                finally:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass

            server = await asyncio.start_server(_handle, "127.0.0.1", 0)
            assert server.sockets
            port_holder.append(int(server.sockets[0].getsockname()[1]))
            ready.set()
            try:
                while not stop.is_set():
                    await asyncio.sleep(0.05)
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(_run())

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    return port_holder[0], stop, thread


def _wait_gateway_ready(port: int, min_revision: int = 0) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1.0)
            if resp.status_code == 200 and resp.json().get("revision", 0) >= min_revision:
                return
        except Exception:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"eyvan-gateway on port {port} did not reach revision >= {min_revision}")


def _wait_for_metric(port: int, predicate: tp.Callable[[str], bool], timeout_s: float = 5.0) -> str:
    deadline = time.monotonic() + timeout_s
    last_text = ""
    while time.monotonic() < deadline:
        resp = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=2.0)
        last_text = resp.text
        if predicate(last_text):
            return last_text
        time.sleep(0.05)
    raise AssertionError(f"metric predicate not satisfied within {timeout_s}s; last metrics:\n{last_text}")


def test_live_rust_gateway_e2e_streaming_failover_ssrf_scale_from_zero_and_zero_leak_churn(
    tmp_path: Path,
    gateway_bin: Path,
) -> None:
    app, _ = asyncio.run(_build_control_plane_app(tmp_path))
    cp_port = _pick_free_port()
    cp_server = _ThreadedUvicorn(app, cp_port)
    cp_server.start()

    fail_mode: dict[str, str] = {"rep-a": "ok", "rep-b": "ok"}
    up_a_port, up_a_stop, up_a_thread = _start_mock_upstream_thread("rep-a", fail_mode)
    up_b_port, up_b_stop, up_b_thread = _start_mock_upstream_thread("rep-b", fail_mode)

    gw_port = _pick_free_port()
    strict_gw_port = _pick_free_port()
    token_file = tmp_path / "gw-internal-token.txt"
    token_file.write_text(_SYNTHETIC_INTERNAL_TOKEN + "\n", encoding="utf-8")

    gw_proc: subprocess.Popen[bytes] | None = None
    strict_proc: subprocess.Popen[bytes] | None = None

    try:
        gw_proc = subprocess.Popen(
            [
                str(gateway_bin),
                "--listen",
                f"127.0.0.1:{gw_port}",
                "--control-plane-url",
                f"http://127.0.0.1:{cp_port}",
                "--internal-token-file",
                str(token_file),
                "--snapshot-poll-interval-ms",
                "50",
                "--activity-flush-interval-secs",
                "1",
                "--wake-poll-interval-ms",
                "30",
                "--allow-loopback-upstreams",
                "--gateway-id",
                "gw-e2e-test",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # Second gateway WITHOUT --allow-loopback-upstreams to verify live anti-SSRF enforcement.
        strict_proc = subprocess.Popen(
            [
                str(gateway_bin),
                "--listen",
                f"127.0.0.1:{strict_gw_port}",
                "--control-plane-url",
                f"http://127.0.0.1:{cp_port}",
                "--internal-token-file",
                str(token_file),
                "--snapshot-poll-interval-ms",
                "50",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        _wait_gateway_ready(gw_port, min_revision=1)
        _wait_gateway_ready(strict_gw_port, min_revision=1)

        cp_base = f"http://127.0.0.1:{cp_port}"
        gw_base = f"http://127.0.0.1:{gw_port}"
        strict_base = f"http://127.0.0.1:{strict_gw_port}"
        dashboard = _dashboard_headers(app)

        with httpx.Client(timeout=10.0) as client:
            # 1. Create active deployment with 2 replicas.
            create = client.post(
                f"{cp_base}/api/v1/inference/deployments",
                headers=dashboard,
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": "qwen-live",
                    "name": "Qwen Live",
                    "engine_spec": {
                        "engine": "esurge",
                        "model": "Qwen/Qwen3-27B",
                        "served_model_name": "qwen-live",
                        "model_aliases": ["qwen-alias"],
                    },
                    "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                    "autoscale_policy": {"min_replicas": 1, "target_replicas": 2, "max_replicas": 4},
                },
            )
            assert create.status_code == 201, create.text
            dep_id = create.json()["deployment"]["id"]
            api_key = create.json()["api_key"]

            service = app.state.service
            rep_a = asyncio.run(service.spawn_inference_replica(dep_id))
            rep_b = asyncio.run(service.spawn_inference_replica(dep_id))
            assert rep_a is not None and rep_b is not None
            now = datetime.now(UTC)
            asyncio.run(
                service.apply_inference_replica_update(
                    rep_a.replica_id,
                    state=InferenceReplicaState.READY,
                    endpoint_url=f"http://127.0.0.1:{up_a_port}",
                    telemetry=InferenceReplicaTelemetry(kv_cache_utilization=0.10, observed_at=now),
                )
            )
            asyncio.run(
                service.apply_inference_replica_update(
                    rep_b.replica_id,
                    state=InferenceReplicaState.READY,
                    endpoint_url=f"http://127.0.0.1:{up_b_port}",
                    telemetry=InferenceReplicaTelemetry(kv_cache_utilization=0.10, observed_at=now),
                )
            )
            cp_rev_1 = client.get(
                f"{cp_base}/api/v1/internal/gateway/snapshot",
                headers={"Authorization": f"Bearer {_SYNTHETIC_INTERNAL_TOKEN}"},
            ).json()["revision"]
            _wait_gateway_ready(gw_port, min_revision=cp_rev_1)
            _wait_gateway_ready(strict_gw_port, min_revision=cp_rev_1)

            # 2. Strict gateway (no --allow-loopback-upstreams) blocks loopback upstream via anti-SSRF!
            blocked = client.post(
                f"{strict_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "qwen-live", "messages": [{"role": "user", "content": "ssrf check"}]},
            )
            assert blocked.status_code == 503
            strict_metrics = client.get(f"{strict_base}/metrics").text
            assert 'eyvan_gateway_upstream_errors_total{reason="ssrf_blocked"} 2' in strict_metrics

            # 3. Verify all 12 /inference/* routes on the live Rust binary!
            for m_path in ("/inference/v1/models", "/inference/qwen-live/v1/models"):
                mr = client.get(f"{gw_base}{m_path}", headers={"Authorization": f"Bearer {api_key}"})
                assert mr.status_code == 200
                ids = [m["id"] for m in mr.json()["data"]]
                assert ids == ["qwen-live", "qwen-alias"]

            long_sys = "You are an expert TPU compiler and serving engineer. " * 25
            chat_payload = {
                "model": "qwen-live",
                "messages": [
                    {"role": "system", "content": long_sys},
                    {"role": "user", "content": "Explain paged KV caching."},
                ],
            }
            r1 = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=chat_payload,
            )
            assert r1.status_code == 200, r1.text
            hot_replica_id = r1.headers["x-eyvan-replica-id"]
            hot_label = r1.json()["replica"]

            # Follow-up with identical prefix MUST stick to the same replica with high prefix hit!
            r2 = client.post(
                f"{gw_base}/inference/qwen-live/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "qwen-live",
                    "messages": [
                        {"role": "system", "content": long_sys},
                        {"role": "user", "content": "Explain paged KV caching. Now detail prefix reuse."},
                    ],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-eyvan-replica-id"] == hot_replica_id
            assert float(r2.headers["x-eyvan-prefix-hit"]) >= 0.80

            # Remaining OpenAI + Anthropic routes
            for path, expected in (
                ("/inference/v1/completions", "/v1/completions"),
                ("/inference/qwen-live/v1/completions", "/v1/completions"),
                ("/inference/v1/responses", "/v1/responses"),
                ("/inference/qwen-live/v1/responses", "/v1/responses"),
            ):
                rr = client.post(
                    f"{gw_base}{path}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": "qwen-live", "prompt": "hi"},
                )
                assert rr.status_code == 200
                assert rr.json()["path"] == expected

            for path in ("/inference/v1/messages", "/inference/qwen-live/v1/messages"):
                ar = client.post(
                    f"{gw_base}{path}",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    json={"model": "qwen-alias", "messages": [{"role": "user", "content": "hello"}]},
                )
                assert ar.status_code == 200
                assert ar.json()["type"] == "message"
                assert ar.json()["seen_x_api_key"] == api_key
                assert ar.json()["seen_anthropic_version"] == "2023-06-01"

            for path in ("/inference/v1/messages/count_tokens", "/inference/qwen-live/v1/messages/count_tokens"):
                cr = client.post(
                    f"{gw_base}{path}",
                    headers={"x-api-key": api_key},
                    json={"model": "qwen-alias", "messages": [{"role": "user", "content": "count"}]},
                )
                assert cr.status_code == 200
                assert cr.json()["input_tokens"] == 17

            # 4. Unbuffered SSE streaming (no gzip even with Accept-Encoding: gzip).
            sse_r = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Accept-Encoding": "gzip"},
                json={**chat_payload, "stream": True},
            )
            assert sse_r.status_code == 200
            assert "gzip" not in sse_r.headers.get("content-encoding", "").lower()
            assert sse_r.headers.get("x-accel-buffering") == "no"
            assert "data: [DONE]" in sse_r.text

            # 5. Pre-first-token SSE failover on HTTP 503 AND on mid-header TCP drop!
            other_label = "rep-b" if hot_label == "rep-a" else "rep-a"
            fail_mode[hot_label] = "status_503"
            fo_503 = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={**chat_payload, "stream": True},
            )
            assert fo_503.status_code == 200
            assert f'"replica":"{other_label}"' in fo_503.text

            fail_mode[other_label] = "drop_before_first_token"
            fail_mode[hot_label] = "ok"
            fo_drop = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={**chat_payload, "stream": True},
            )
            assert fo_drop.status_code == 200
            assert f'"replica":"{hot_label}"' in fo_drop.text
            fail_mode["rep-a"] = "ok"
            fail_mode["rep-b"] = "ok"

            # 6. Wait for batched activity flush to populate last_request_at in control plane!
            deadline = time.monotonic() + 4.0
            touched = False
            while time.monotonic() < deadline:
                snap = asyncio.run(service.get_inference_routing_snapshot(dep_id))
                if snap is not None and snap.deployment.last_request_at is not None:
                    touched = True
                    break
                time.sleep(0.1)
            assert touched, "gateway did not flush batched activity to control plane"

            # 7. Scale-from-zero hold + wake end-to-end!
            z_create = client.post(
                f"{cp_base}/api/v1/inference/deployments",
                headers=dashboard,
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": "qwen-zero",
                    "name": "Qwen Zero",
                    "engine_spec": {"engine": "esurge", "model": "Qwen/Qwen3-Zero"},
                    "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                    "autoscale_policy": {
                        "min_replicas": 0,
                        "target_replicas": 0,
                        "max_replicas": 2,
                        "cold_start_hold_timeout_s": 8,
                    },
                },
            )
            assert z_create.status_code == 201
            z_dep_id = z_create.json()["deployment"]["id"]
            z_key = z_create.json()["api_key"]
            _wait_for_metric(gw_port, lambda m: "eyvan_gateway_routable_deployments 2" in m)

            def _boot_after_wake() -> None:
                end = time.monotonic() + 5.0
                while time.monotonic() < end:
                    snap = asyncio.run(service.get_inference_routing_snapshot(z_dep_id))
                    if snap is not None and snap.deployment.desired_replicas >= 1:
                        rep = asyncio.run(service.spawn_inference_replica(z_dep_id))
                        assert rep is not None
                        asyncio.run(
                            service.apply_inference_replica_update(
                                rep.replica_id,
                                state=InferenceReplicaState.READY,
                                endpoint_url=f"http://127.0.0.1:{up_a_port}",
                            )
                        )
                        return
                    time.sleep(0.03)

            boot_thread = threading.Thread(target=_boot_after_wake, daemon=True)
            boot_thread.start()
            z_resp = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {z_key}"},
                json={"model": "Qwen/Qwen3-Zero", "messages": [{"role": "user", "content": "wake up"}]},
            )
            boot_thread.join(timeout=5.0)
            assert z_resp.status_code == 200, z_resp.text
            assert z_resp.json()["replica"] == "rep-a"

            # 8. Zero-leak deployment & replica churn: delete all deployments and verify index drops to 0!
            del_main = client.delete(f"{cp_base}/api/v1/inference/deployments/{dep_id}", headers=dashboard)
            assert del_main.status_code == 204
            del_zero = client.delete(f"{cp_base}/api/v1/inference/deployments/{z_dep_id}", headers=dashboard)
            assert del_zero.status_code == 204
            _wait_for_metric(gw_port, lambda m: "eyvan_gateway_routable_deployments 0" in m)

            for churn_idx in range(10):
                c_resp = client.post(
                    f"{cp_base}/api/v1/inference/deployments",
                    headers=dashboard,
                    json={
                        "org_id": "org-a",
                        "project_id": "proj-a",
                        "slug": f"churn-{churn_idx}",
                        "name": f"Churn {churn_idx}",
                        "engine_spec": {"engine": "esurge", "model": f"Model/Churn-{churn_idx}"},
                        "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                        "autoscale_policy": {"min_replicas": 1, "target_replicas": 1, "max_replicas": 2},
                    },
                )
                assert c_resp.status_code == 201
                cid = c_resp.json()["deployment"]["id"]
                ckey = c_resp.json()["api_key"]
                crep = asyncio.run(service.spawn_inference_replica(cid))
                assert crep is not None
                asyncio.run(
                    service.apply_inference_replica_update(
                        crep.replica_id,
                        state=InferenceReplicaState.READY,
                        endpoint_url=f"http://127.0.0.1:{up_a_port}",
                    )
                )
                # Poll control plane snapshot revision and wait for gateway to sync it.
                cp_snap_rev = client.get(
                    f"{cp_base}/api/v1/internal/gateway/snapshot",
                    headers={"Authorization": f"Bearer {_SYNTHETIC_INTERNAL_TOKEN}"},
                ).json()["revision"]
                _wait_gateway_ready(gw_port, min_revision=cp_snap_rev)
                hit_resp = client.post(
                    f"{gw_base}/inference/v1/chat/completions",
                    headers={"Authorization": f"Bearer {ckey}"},
                    json={"model": f"Model/Churn-{churn_idx}", "messages": [{"role": "user", "content": long_sys}]},
                )
                assert hit_resp.status_code == 200
                # Drain replica -> verify instant eviction, then delete deployment!
                asyncio.run(
                    service.apply_inference_replica_update(
                        crep.replica_id,
                        state=InferenceReplicaState.DRAINING,
                    )
                )
                _wait_for_metric(gw_port, lambda m: "eyvan_gateway_prefix_index_entries 0" in m)
                del_churn = client.delete(f"{cp_base}/api/v1/inference/deployments/{cid}", headers=dashboard)
                assert del_churn.status_code == 204
                _wait_for_metric(gw_port, lambda m: "eyvan_gateway_routable_deployments 0" in m)

            final_metrics = _wait_for_metric(
                gw_port,
                lambda m: (
                    "eyvan_gateway_active_streams 0" in m
                    and "eyvan_gateway_routable_deployments 0" in m
                    and "eyvan_gateway_prefix_index_entries 0" in m
                ),
            )
            assert "eyvan_gateway_failovers_total " in final_metrics
            assert "eyvan_gateway_scale_from_zero_wakes_total 1" in final_metrics
            assert "eyvan_gateway_ttft_seconds_count " in final_metrics
    finally:
        for proc in (gw_proc, strict_proc):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        up_a_stop.set()
        up_b_stop.set()
        up_a_thread.join(timeout=3.0)
        up_b_thread.join(timeout=3.0)
        cp_server.stop()
        asyncio.run(app.state.inference_router.close())


def test_create_app_gateway_internal_token_e2e_with_rust_gateway_and_upstream(
    tmp_path: Path,
    gateway_bin: Path,
) -> None:
    """Prove ``create_app(..., gateway_internal_token=...)`` <-> ``eyvan-gateway`` <-> upstream loop."""

    synthetic_token = "eyv_internal_gw_create_app_e2e_token_0002"

    # 1. Default create_app without token does not mount internal gateway routes.
    unwired_settings = EyvanSettings(
        controller_enabled=False,
        artifact_token_key="synthetic-test-inference-secret-key-0002",
        artifact_store_uri=str(tmp_path / "artifacts-unwired"),
        local_state_path=tmp_path / "state-unwired.json",
    )
    unwired_app = create_app(settings=unwired_settings, repository=InMemoryRepository(), verifier=_TestVerifier())

    async def _check_unwired_and_settings() -> None:
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=unwired_app),
                base_url="http://testserver",
            ) as client:
                missing = await client.get("/api/v1/internal/gateway/snapshot")
                assert missing.status_code == 404
        finally:
            await unwired_app.state.inference_router.close()

        # Blank token fails closed.
        with pytest.raises(ValueError, match="gateway_internal_token"):
            create_app(
                settings=unwired_settings,
                repository=InMemoryRepository(),
                verifier=_TestVerifier(),
                gateway_internal_token="   ",
            )

        # EyvanSettings(gateway_internal_token=...) keeps the secret out of repr and mounts routes.
        settings_with_token = EyvanSettings(
            controller_enabled=False,
            artifact_token_key="synthetic-test-inference-secret-key-0003",
            artifact_store_uri=str(tmp_path / "artifacts-settings"),
            local_state_path=tmp_path / "state-settings.json",
            gateway_internal_token=synthetic_token,
        )
        assert synthetic_token not in repr(settings_with_token)
        settings_app = create_app(
            settings=settings_with_token,
            repository=InMemoryRepository(),
            verifier=_TestVerifier(),
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=settings_app),
                base_url="http://testserver",
            ) as client:
                unauth = await client.get("/api/v1/internal/gateway/snapshot")
                assert unauth.status_code == 401
                ok = await client.get(
                    "/api/v1/internal/gateway/snapshot",
                    headers={"Authorization": f"Bearer {synthetic_token}"},
                )
                assert ok.status_code == 200
                assert ok.headers.get("cache-control") == "no-store"
                assert ok.json()["revision"] >= 1
        finally:
            await settings_app.state.inference_router.close()

    asyncio.run(_check_unwired_and_settings())

    # 2. Full end-to-end loop: create_app(..., gateway_internal_token=...) <-> eyvan-gateway <-> mock upstream.
    repo = InMemoryRepository()

    async def _seed_repo() -> None:
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-e2e", owner="alice", created_by="alice"))
            await tx.put_project(ProjectRecord(org_id="org-e2e", id="proj-e2e", owner="alice", created_by="alice"))

    asyncio.run(_seed_repo())
    cp_settings = EyvanSettings(
        controller_enabled=False,
        artifact_token_key="synthetic-test-inference-secret-key-0004",
        artifact_store_uri=str(tmp_path / "artifacts-e2e"),
        local_state_path=tmp_path / "state-e2e.json",
    )
    app = create_app(
        settings=cp_settings,
        repository=repo,
        verifier=_TestVerifier(),
        gateway_internal_token=synthetic_token,
    )
    cp_port = _pick_free_port()
    cp_server = _ThreadedUvicorn(app, cp_port)
    cp_server.start()

    fail_mode: dict[str, str] = {"rep-wired": "ok"}
    up_port, up_stop, up_thread = _start_mock_upstream_thread("rep-wired", fail_mode)
    gw_port = _pick_free_port()
    token_file = tmp_path / "wired-gw-token.txt"
    token_file.write_text(synthetic_token + "\n", encoding="utf-8")
    gw_proc: subprocess.Popen[bytes] | None = None

    try:
        gw_proc = subprocess.Popen(
            [
                str(gateway_bin),
                "--listen",
                f"127.0.0.1:{gw_port}",
                "--control-plane-url",
                f"http://127.0.0.1:{cp_port}",
                "--internal-token-file",
                str(token_file),
                "--snapshot-poll-interval-ms",
                "50",
                "--activity-flush-interval-secs",
                "1",
                "--allow-loopback-upstreams",
                "--gateway-id",
                "gw-create-app-wired",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        _wait_gateway_ready(gw_port, min_revision=1)

        cp_base = f"http://127.0.0.1:{cp_port}"
        gw_base = f"http://127.0.0.1:{gw_port}"
        dashboard = _dashboard_headers(app)

        with httpx.Client(timeout=10.0) as client:
            created = client.post(
                f"{cp_base}/api/v1/inference/deployments",
                headers=dashboard,
                json={
                    "org_id": "org-e2e",
                    "project_id": "proj-e2e",
                    "slug": "wired-model",
                    "name": "Wired Model",
                    "engine_spec": {
                        "engine": "esurge",
                        "model": "Qwen/Qwen3-Wired",
                        "served_model_name": "wired-model",
                    },
                    "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                    "autoscale_policy": {"min_replicas": 1, "target_replicas": 1, "max_replicas": 2},
                },
            )
            assert created.status_code == 201, created.text
            dep_id = created.json()["deployment"]["id"]
            api_key = created.json()["api_key"]

            service = app.state.service
            replica = asyncio.run(service.spawn_inference_replica(dep_id))
            assert replica is not None
            asyncio.run(
                service.apply_inference_replica_update(
                    replica.replica_id,
                    state=InferenceReplicaState.READY,
                    endpoint_url=f"http://127.0.0.1:{up_port}",
                )
            )
            cp_snap_rev = client.get(
                f"{cp_base}/api/v1/internal/gateway/snapshot",
                headers={"Authorization": f"Bearer {synthetic_token}"},
            ).json()["revision"]
            _wait_gateway_ready(gw_port, min_revision=cp_snap_rev)

            # Non-streaming completion via eyvan-gateway -> mock upstream.
            chat = client.post(
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "wired-model", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert chat.status_code == 200, chat.text
            assert chat.json()["replica"] == "rep-wired"

            # Unbuffered SSE streaming via eyvan-gateway -> mock upstream.
            with client.stream(
                "POST",
                f"{gw_base}/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Accept-Encoding": "gzip"},
                json={"model": "wired-model", "stream": True, "messages": [{"role": "user", "content": "stream"}]},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert "content-encoding" not in stream_resp.headers
                body = "".join(stream_resp.iter_text())
                assert '"replica":"rep-wired"' in body
                assert "data: [DONE]" in body

            # Verify batched activity flush reaches create_app's service.
            deadline = time.monotonic() + 5.0
            touched = False
            while time.monotonic() < deadline:
                snap = asyncio.run(service.get_inference_routing_snapshot(dep_id))
                if snap is not None and snap.deployment.last_request_at is not None:
                    touched = True
                    break
                time.sleep(0.05)
            assert touched, "gateway activity flush did not update deployment via create_app"
    finally:
        if gw_proc is not None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
                gw_proc.wait(timeout=5)
        up_stop.set()
        up_thread.join(timeout=3.0)
        cp_server.stop()
        asyncio.run(app.state.inference_router.close())
