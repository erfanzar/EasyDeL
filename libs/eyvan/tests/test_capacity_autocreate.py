# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline contract for automatic capacity. No fleet writes, credentials or provider calls."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from eyvan import records as rec
from eyvan.capacity import automatic
from eyvan.capacity.automatic import AutomaticCapacity, AutomaticCapacityProfile
from eyvan.capacity.autoscale import AutoscaleConfigCache
from eyvan.capacity.intent import CapacityIntent
from eyvan.capacity.providers.gcp.quota_discovery import TpuQuotaAvailability

PROFILE = {
    "org_id": "org-a",
    "project_id": "project-a",
    "provider_project": "example-project",
    "provider_account": "worker@example.com",
    "fleet_prefix": "auto",
    "zones": ["us-east5-b"],
    "accelerator_types": ["v6e-8", "v6e-16", "v5p-16"],
    "runtime_python": "3.12",
    "agent_endpoint": "https://agent.example.com",
    "max_workers": 4,
    "quota_limit": 32,
    "unit_prices": {"tpu": 1.25},
    "idle_timeout_s": 600,
}
SCOPE = ("org-a", "project-a")


def profile(**changes: object) -> AutomaticCapacityProfile:
    return AutomaticCapacityProfile.model_validate({**PROFILE, **changes})


def intent(**changes: object) -> CapacityIntent:
    return CapacityIntent.model_validate(
        {
            "accelerator_type": "v6e-8",
            "zone": "us-east5-b",
            "capacity_class": rec.CapacityClass.SPOT,
            "pods": 2,
            "python": "3.12",
            "estimated_duration_seconds": 3600,
            **changes,
        }
    )


def quota(shape: str = "v6e-8") -> TpuQuotaAvailability:
    generation = shape.split("-")[0]
    return TpuQuotaAvailability(
        zone="us-east5-b",
        accelerator_type=shape,
        generation=generation,
        quota_tpus=64,
        preemptible=True,
        metric=f"tpu.googleapis.com/tpu-{generation}-preemptible",
        available_tpus=48,
        usage_observed_at=datetime.now(UTC),
    )


class Discovery:
    def __init__(self, *rows: TpuQuotaAvailability):
        self.rows = rows
        self.calls: list[dict[str, object]] = []

    def discover(self, **kwargs: object) -> tuple[TpuQuotaAvailability, ...]:
        assert threading.current_thread() is not threading.main_thread()
        self.calls.append(kwargs)
        return self.rows


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))


async def test_exact_spot_pool_is_stable_and_bounded(tmp_path: Path) -> None:
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    assert auto.fleet_name(*SCOPE, intent()) == "auto-us-east5-b"
    assert not discovery.calls
    pool, expires_at = await auto.propose(*SCOPE, intent(), [])
    assert expires_at == discovery.rows[0].usage_observed_at + timedelta(minutes=5)
    assert discovery.calls == [
        {
            "project": "example-project",
            "account": "worker@example.com",
            "zones": ("us-east5-b",),
            "generations": ("v6e",),
            "accelerator_types": ("v6e-8",),
            "preemptible": True,
        }
    ]
    assert pool.id == "auto-us-east5-b-v6e-8"
    assert pool.owner_org_id == "org-a" and pool.automatic_project_id == "project-a" and pool.automatic_policy_id
    assert pool.provider_project == "example-project" and pool.provider_account == "worker@example.com"
    assert pool.capacity_backend == "gcp-tpu" and pool.capacity_class is rec.CapacityClass.SPOT
    assert pool.executor == "eyvan-native" and pool.runtime.python == "3.12"
    assert pool.agent_endpoint == PROFILE["agent_endpoint"] and pool.unit_prices == PROFILE["unit_prices"]
    assert pool.idle_timeout_s == 600 and pool.min_cells == pool.initial_cells == 0 and not pool.warm_windows
    assert pool.max_cells == 4 and pool.quota_limit == 32 and pool.quota_units_per_cell == 8
    assert pool.quota_group == "gcp-tpu-spot:example-project:us-east5-b:v6e"
    assert auto.allows(pool, *SCOPE) and len(discovery.calls) == 1
    discovery.rows = (replace(quota(), available_tpus=16),)
    again, _ = await auto.propose(*SCOPE, intent(pods=1, python=None), [pool])
    assert again.id == pool.id and again.template_fingerprint == pool.template_fingerprint
    assert again.automatic_policy_id == pool.automatic_policy_id and auto.allows(again, *SCOPE)
    assert not list(tmp_path.iterdir())


async def test_sharing_follows_gcp_quota_not_schedulable_chip_count() -> None:
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    pool, _ = await auto.propose(*SCOPE, intent(), [])
    discovery.rows = (quota("v6e-16"),)
    sibling, _ = await auto.propose(*SCOPE, intent(accelerator_type="v6e-16"), [pool])
    assert sibling.id != pool.id and sibling.quota_group == pool.quota_group
    assert sibling.quota_limit == pool.quota_limit and sibling.quota_units_per_cell == 16
    assert sibling.max_cells == 2
    rec.validate_capacity_pool_quota_groups([pool, sibling])
    discovery.rows = (quota("v5p-16"),)
    request = intent(accelerator_type="v5p-16")
    other, _ = await auto.propose(*SCOPE, request, [pool])
    assert other.capacity.tpu == 8 and other.quota_units_per_cell == 16 and other.quota_group != pool.quota_group
    discovery.rows = (replace(quota("v5p-16"), available_tpus=31),)
    with pytest.raises(ValueError, match=r"^quota_insufficient$"):
        await auto.propose(*SCOPE, request, [])


@pytest.mark.parametrize(
    "change",
    [
        {"provider_account": "other@example.com"},
        {"owner_org_id": None},
        {"automatic_project_id": None},
        {"automatic_policy_id": "forged"},
        {"agent_endpoint": "https://evil.invalid"},
        {"unit_prices": {}},
        {"initial_cells": 1},
        {"min_cells": 1},
        {"max_cells": 9},
        {"quota_limit": 99},
        {"quota_group": "other"},
        {"quota_units_per_cell": 1},
        {"idle_timeout_s": 0},
        {"provider_options": {"startup_script": "echo bad"}},
        {"runtime": rec.NativeRuntimeConfig(python="3.11")},
        {"id": "forged"},
        {"enabled": False},
    ],
)
async def test_no_template_or_policy_drift(change: dict[str, object]) -> None:
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    pool, _ = await auto.propose(*SCOPE, intent(), [])
    assert not auto.allows(pool.model_copy(update=change), *SCOPE)
    assert auto.allows(pool.model_copy(update={"generation": 2, "initialized_at": datetime.now(UTC)}), *SCOPE)
    assert not auto.allows(pool, "org-a", "other") and not auto.allows(pool, "other", "project-a")
    assert not AutomaticCapacity(profile(zones=["us-east5-b", "us-east1-d"]), discovery).allows(pool, *SCOPE)
    assert len(discovery.calls) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"unit_prices": {}},
        {"unit_prices": {"tpu": 0}},
        {"unit_prices": {"tpu": float("inf")}},
        {"runtime_python": None},
        {"runtime_python": "python"},
        {"max_workers": 0},
        {"quota_limit": True},
        {"agent_endpoint": "https://token@agent.example.com"},
        {"agent_endpoint": "https://agent.example.com?key=secret"},
        {"provider_account": "bad"},
        {"provider_project": "gs://bucket"},
        {"zones": ["*"]},
        {"accelerator_types": []},
        {"min_workers": 1},
        {"warm_windows": []},
        {"provider_options": {"token": "secret"}},
        {"idle_timeout_s": -1},
    ],
)
def test_invalid_operator_contract(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as error:
        profile(**changes)
    assert "secret" not in str(error.value)


async def test_local_refusals_do_not_probe() -> None:
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    for scope, request in [
        (("other", "project-a"), intent()),
        (("org-a", "other"), intent()),
        (SCOPE, intent(fleet_name="explicit")),
        (SCOPE, intent(capacity_class=rec.CapacityClass.ON_DEMAND)),
        (SCOPE, intent(python="3.11")),
        (SCOPE, intent(zone="us-central1-b")),
        (SCOPE, intent(accelerator_type="v6e-32")),
        (SCOPE, intent(pods=5)),
        (SCOPE, intent(accelerator_type="v6e-16", pods=3)),
    ]:
        assert auto.fleet_name(*scope, request) is None
        with pytest.raises(ValueError, match=r"^[a-z_]+$"):
            await auto.propose(*scope, request, [])
    with pytest.raises(ValueError, match=r"^profile_missing$"):
        await AutomaticCapacity(None, discovery).propose(*SCOPE, intent(), [])
    blocked = AutomaticCapacity(profile(zones=["us-central1-c"]), discovery)
    with pytest.raises(ValueError, match=r"^unsupported_shape$"):
        await blocked.propose(*SCOPE, intent(zone="us-central1-c"), [])
    compute = AutomaticCapacity(profile(accelerator_types=["v5p-8"]), discovery)
    with pytest.raises(ValueError, match=r"^unsupported_shape$"):
        await compute.propose(*SCOPE, intent(accelerator_type="v5p-8"), [])
    assert not discovery.calls


async def test_invalid_quota_fails_closed() -> None:
    row = quota()
    for rows in [
        (),
        (row, row),
        (replace(row, available_tpus=15),),
        (replace(row, usage_observed_at=None),),
        (replace(row, available_tpus=None, usage_observed_at=None),),
        (replace(row, quota_tpus=None, available_tpus=None, usage_observed_at=None),),
        (replace(row, usage_observed_at=datetime.now(UTC) - timedelta(hours=1)),),
        (replace(row, usage_observed_at=datetime.now(UTC) + timedelta(hours=1)),),
        (replace(row, zone="us-east5-c"),),
        (replace(row, generation="v5p"),),
        (quota("v6e-16"),),
        (replace(row, preemptible=False),),
    ]:
        with pytest.raises(ValueError, match=r"^quota_[a-z_]+$"):
            await AutomaticCapacity(profile(), Discovery(*rows)).propose(*SCOPE, intent(), [])


async def test_reject_conflicting_existing_budgets_and_id_collisions() -> None:
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    pool, _ = await auto.propose(*SCOPE, intent(), [])
    conflicts: list[dict[str, object]] = [
        {"automatic_policy_id": None},
        {"id": "manual", "quota_group": "other"},
        {"id": "manual", "quota_limit": 33},
        {"id": "manual", "quota_group": None, "quota_units_per_cell": None, "quota_limit": None},
        {"id": "manual", "provider_project": "other-project"},
        {"id": "manual", "quota_units_per_cell": 1},
    ]
    for change in conflicts:
        with pytest.raises(ValueError, match=r"^quota_overlap$"):
            await auto.propose(*SCOPE, intent(), [pool.model_copy(update=change)])


async def test_cached_denial_is_read_only_even_when_expired(tmp_path: Path) -> None:
    cache = AutoscaleConfigCache()
    discovery = Discovery(quota())
    auto = AutomaticCapacity(profile(), discovery)
    for age in [48, 0]:
        cache.record_queue_admission_denial(
            project="example-project",
            zone="us-east5-b",
            accelerator_type="v6e-8",
            capacity_class=rec.CapacityClass.SPOT,
            observed_at=datetime.now(UTC) - timedelta(hours=age),
        )
        # A read-only replica of the cache need not carry the writer's lock file.
        (cache.root / ".queue-admission-denials.lock").unlink()
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        if age:
            await auto.propose(*SCOPE, intent(), [])
        else:
            with pytest.raises(ValueError, match=r"^queue_admission_denied$"):
                await auto.propose(*SCOPE, intent(), [])
        assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert len(discovery.calls) == 1


async def test_quota_timeout_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    discovery = Discovery()

    def stall(**kwargs: object) -> tuple[TpuQuotaAvailability, ...]:
        release.wait(2)
        return (quota(),)

    monkeypatch.setattr(automatic, "_DISCOVERY_TIMEOUT_S", 0.02)
    monkeypatch.setattr(discovery, "discover", stall)
    try:
        with pytest.raises(ValueError, match=r"^quota_unavailable$"):
            await AutomaticCapacity(profile(), discovery).propose(*SCOPE, intent(), [])
    finally:
        release.set()


async def test_discovery_errors_are_safe_and_cancellation_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    discovery = Discovery()
    auto = AutomaticCapacity(profile(), discovery)

    def fail(**kwargs: object) -> tuple[TpuQuotaAvailability, ...]:
        raise RuntimeError("credential=secret")

    monkeypatch.setattr(discovery, "discover", fail)
    with pytest.raises(ValueError, match=r"^quota_unavailable$"):
        await auto.propose(*SCOPE, intent(), [])

    def cancel(**kwargs: object) -> tuple[TpuQuotaAvailability, ...]:
        raise asyncio.CancelledError

    monkeypatch.setattr(discovery, "discover", cancel)
    with pytest.raises(asyncio.CancelledError):
        await auto.propose(*SCOPE, intent(), [])
