# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Capacity provider ABI conformance suite and pytest mix-in."""

from __future__ import annotations

import typing as tp
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass

from eyvan._internal.json_types import JsonObject
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES, READY_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.drivers.base import (
    CapacityDriver,
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellObservation,
    MutationContext,
    StaleMutationError,
    canonical_execution_backend,
)

KNOWN_CAPACITY_CLASSES = frozenset({"spot", "on-demand", "reserved", "guaranteed", "flex_start"})
CONCLUSIVE_STATUSES = frozenset(DEFINITIVE_CAPACITY_LOSS_STATUSES | READY_CAPACITY_STATUSES)
CONCLUSIVE_FAILURE_CODES = frozenset(
    {
        CapacityProviderFailureCode.CONFIGURATION,
        CapacityProviderFailureCode.QUOTA_EXCEEDED,
        CapacityProviderFailureCode.PROVIDER_ERROR,
    }
)


class ConformanceViolation(AssertionError):
    """One conformance property was not satisfied."""


@dataclass(frozen=True, slots=True)
class ConformanceResult:
    check: str
    passed: bool
    detail: str = ""

    def describe(self) -> str:
        return f"{'PASS' if self.passed else 'FAIL'} {self.check}" + (f": {self.detail}" if self.detail else "")


@dataclass(frozen=True, slots=True)
class ConformanceReport:
    results: tuple[ConformanceResult, ...] = ()

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> tuple[ConformanceResult, ...]:
        return tuple(r for r in self.results if not r.passed)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(r.check for r in self.failures)

    def require(self) -> None:
        if not self.passed:
            detail = "\n".join(r.describe() for r in self.failures)
            raise ConformanceViolation(f"{len(self.failures)} capacity provider conformance failure(s):\n{detail}")

    def describe(self) -> str:
        return "\n".join(r.describe() for r in self.results)


class ProviderConformanceHarness(ABC):
    """Six substrate hooks required to exercise a capacity provider against the ABI."""

    @abstractmethod
    def new_driver(self) -> CapacityDriver: ...
    @abstractmethod
    def desired_capacity(self, cell_id: str) -> JsonObject: ...
    @abstractmethod
    def provider_incarnations(self, driver: CapacityDriver, cell_id: str) -> int: ...
    @abstractmethod
    def leak_previous_incarnation(self, driver: CapacityDriver, cell_id: str) -> None: ...
    @abstractmethod
    def provider_unreachable(self, driver: CapacityDriver) -> AbstractContextManager[None]: ...
    @abstractmethod
    def provider_rejects_permanently(self, driver: CapacityDriver) -> AbstractContextManager[None]: ...

    @property
    def provider_name(self) -> str:
        return type(self).__name__


def context(key: str, *, generation: int = 1, token: str = "fence-1") -> MutationContext:
    return MutationContext(idempotency_key=key, generation=generation, fencing_token=token)


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise ConformanceViolation(detail)


def _endpoints(obs: CellObservation) -> tuple[str, ...]:
    pub = obs.metadata.get("native_worker_endpoints")
    endpoints = tuple(e for e in pub if isinstance(e, str)) if isinstance(pub, list) else ()
    return (*endpoints, obs.execution_endpoint) if obs.execution_endpoint else endpoints


def _provider_generation(obs: CellObservation) -> int | None:
    return v if isinstance(v := obs.metadata.get("provider_generation"), int) and not isinstance(v, bool) else None


def _assert_rejected(
    harness: ProviderConformanceHarness, *, bad_ctx: MutationContext, include_drain: bool, accept_msg: str, label: str
) -> None:
    driver = harness.new_driver()
    desired = harness.desired_capacity("cell-a")
    driver.apply_capacity("cell-a", desired, context("apply", generation=5))
    before = driver.observe("cell-a")
    incarnations = harness.provider_incarnations(driver, "cell-a")
    calls: list[tuple[str, tp.Callable[[], object]]] = [
        ("apply_capacity", lambda: driver.apply_capacity("cell-a", desired, bad_ctx)),
        ("reconcile", lambda: driver.reconcile("cell-a", bad_ctx)),
        *([] if not include_drain else [("drain", lambda: driver.drain("cell-a", bad_ctx))]),
        ("release", lambda: driver.release("cell-a", bad_ctx)),
    ]
    for action, call in calls:
        try:
            call()
        except StaleMutationError:
            pass
        else:
            raise ConformanceViolation(f"{action} {accept_msg}")
        after = driver.observe("cell-a")
        tag = label.format(action=action)
        _require(before.generation == after.generation, f"{tag} changed durable generation")
        _require(before.state == after.state, f"{tag} changed cell state from {before.state} to {after.state}")
        _require(_provider_generation(before) == _provider_generation(after), f"{tag} changed provider generation")
        now = harness.provider_incarnations(driver, "cell-a")
        _require(now == incarnations, f"{tag} changed provider from {incarnations} to {now} incarnations")


def _assert_apply_fails(
    harness: ProviderConformanceHarness,
    fault: AbstractContextManager[None],
    driver: CapacityDriver,
    *,
    label: str,
    expect_retryable: bool,
    codes: frozenset[CapacityProviderFailureCode],
) -> None:
    with fault:
        try:
            driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply"))
        except CapacityProviderError as exc:
            _require(
                exc.retryable is expect_retryable and exc.code in codes,
                f"{label} failed with {exc.code} retryable={exc.retryable}",
            )
            return
        except Exception as exc:
            raise ConformanceViolation(f"{label} raised {type(exc).__name__}") from exc
    raise ConformanceViolation(f"apply_capacity reported success while {label}")


def check_capabilities_are_routable(harness: ProviderConformanceHarness) -> None:
    """Capabilities must use the vocabularies the scheduler routes on."""

    caps = harness.new_driver().capabilities()
    _require(bool(caps.provider.strip()), "capabilities() must name a provider")
    _require(caps.executor == canonical_execution_backend(caps.executor), f"executor {caps.executor!r} is not canonical")
    _require(bool(caps.accelerator_types), "capabilities() must declare at least one accelerator type")
    _require(bool(caps.capacity_classes), "capabilities() must declare at least one capacity class")
    unknown = sorted(set(caps.capacity_classes) - KNOWN_CAPACITY_CLASSES)
    _require(not unknown, f"capacity class(es) {unknown} are outside {sorted(KNOWN_CAPACITY_CLASSES)}")


def check_unknown_cell_is_absent(harness: ProviderConformanceHarness) -> None:
    """Observing a cell that was never applied is ABSENT, not an error."""

    obs = harness.new_driver().observe("never-applied")
    _require(obs.state is CapacityStatus.ABSENT, f"unknown cell reported {obs.state}, expected ABSENT")
    _require(obs.cell_id == "never-applied", "observation must carry the cell it describes")


def check_apply_publishes_a_fenced_incarnation(harness: ProviderConformanceHarness) -> None:
    """Apply creates exactly one incarnation and reports it under the fence."""

    driver = harness.new_driver()
    obs = driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply", generation=7))
    _require(obs.cell_id == "cell-a" and obs.generation == 7, f"apply reported {obs.cell_id!r} gen={obs.generation}")
    _require(obs.state not in DEFINITIVE_CAPACITY_LOSS_STATUSES, f"apply_capacity reported {obs.state}")
    for key in ("provider", "capacity_backend", "provider_generation"):
        _require(key in obs.metadata, f"an observation must carry {key!r} in its metadata")
    inc = harness.provider_incarnations(driver, "cell-a")
    _require(inc == 1, f"apply_capacity created {inc} provider incarnations, expected 1")


def check_apply_is_idempotent_under_replay(harness: ProviderConformanceHarness) -> None:
    """Replaying one mutation must not create a second incarnation."""

    driver = harness.new_driver()
    desired = harness.desired_capacity("cell-a")
    ctx = context("apply", generation=3)
    first = driver.apply_capacity("cell-a", desired, ctx)
    second = driver.apply_capacity("cell-a", desired, ctx)
    inc = harness.provider_incarnations(driver, "cell-a")
    _require(inc == 1, f"replaying one mutation left {inc} provider incarnations")
    _require(_provider_generation(first) == _provider_generation(second), "replay bumped the provider generation")


def check_stale_generation_cannot_mutate(harness: ProviderConformanceHarness) -> None:
    """An older generation changes nothing, durably or on the provider."""

    _assert_rejected(
        harness,
        bad_ctx=context("stale", generation=4),
        include_drain=True,
        accept_msg="accepted a generation older than the cell's",
        label="a rejected stale {action}",
    )


def check_stale_fencing_token_cannot_mutate(harness: ProviderConformanceHarness) -> None:
    """A foreign fencing token at the same generation changes nothing."""

    _assert_rejected(
        harness,
        bad_ctx=context("usurp", generation=5, token="someone-else"),
        include_drain=False,
        accept_msg="accepted a fencing token that does not own the cell",
        label="a rejected {action} with a foreign fencing token",
    )


def check_leaked_incarnation_is_not_adopted(harness: ProviderConformanceHarness) -> None:
    """Provider state that the fence disowns is reported, never adopted."""

    driver = harness.new_driver()
    driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply"))
    harness.leak_previous_incarnation(driver, "cell-a")
    obs = driver.observe("cell-a")
    _require(
        obs.state is CapacityStatus.NEEDS_RECREATE, f"leaked incarnation reported {obs.state}; expected NEEDS_RECREATE"
    )
    _require(not (ep := _endpoints(obs)), f"a leaked incarnation published execution endpoints {ep}")


def check_unreachable_provider_is_not_a_conclusion(harness: ProviderConformanceHarness) -> None:
    """An observation that could not reach the provider concludes nothing."""

    driver = harness.new_driver()
    driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply"))
    with harness.provider_unreachable(driver):
        try:
            obs = driver.observe("cell-a")
        except CapacityProviderError as exc:
            _require(
                exc.retryable and exc.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                f"unreachable provider raised {exc.code} retryable={exc.retryable}",
            )
            return
        except Exception as exc:
            raise ConformanceViolation(f"unreachable provider raised {type(exc).__name__}") from exc
    _require(obs.state not in CONCLUSIVE_STATUSES, f"an unreachable provider reported {obs.state}")
    _require(
        obs.failure_code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
        "an inconclusive observation must set failure_code=PROVIDER_UNAVAILABLE",
    )
    _require(not _endpoints(obs), "an unobserved cell must not publish execution endpoints")


def check_unreachable_provider_does_not_fake_capacity(harness: ProviderConformanceHarness) -> None:
    """A mutation that could not be established is retryable and claims nothing."""

    driver = harness.new_driver()
    _assert_apply_fails(
        harness,
        harness.provider_unreachable(driver),
        driver,
        label="unreachable apply",
        expect_retryable=True,
        codes=frozenset({CapacityProviderFailureCode.PROVIDER_UNAVAILABLE}),
    )
    if harness.provider_incarnations(driver, "cell-a") == 0:
        obs = driver.observe("cell-a")
        _require(obs.state not in READY_CAPACITY_STATUSES, f"failed apply left cell {obs.state}")


def check_permanent_failure_is_conclusive(harness: ProviderConformanceHarness) -> None:
    """A failure that retrying cannot fix must say so."""

    driver = harness.new_driver()
    _assert_apply_fails(
        harness,
        harness.provider_rejects_permanently(driver),
        driver,
        label="permanent failure",
        expect_retryable=False,
        codes=CONCLUSIVE_FAILURE_CODES,
    )


def check_release_frees_the_substrate(harness: ProviderConformanceHarness) -> None:
    """Drain keeps the cell releasable; release leaves nothing behind."""

    driver = harness.new_driver()
    driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply"))
    _require(driver.drain("cell-a", context("drain")).state is CapacityStatus.DRAINING, "drain did not report DRAINING")
    _require(
        driver.release("cell-a", context("release", generation=2)).state is CapacityStatus.RELEASED,
        "release did not report RELEASED",
    )
    _require(harness.provider_incarnations(driver, "cell-a") == 0, "release left provider incarnations behind")
    obs = driver.observe("cell-a")
    _require(obs.state in DEFINITIVE_CAPACITY_LOSS_STATUSES, f"released cell observes as {obs.state}")


def check_release_is_idempotent(harness: ProviderConformanceHarness) -> None:
    """Replaying a release succeeds instead of holding the command forever."""

    driver = harness.new_driver()
    rel = context("release", generation=2)
    driver.apply_capacity("cell-a", harness.desired_capacity("cell-a"), context("apply"))
    driver.release("cell-a", rel)
    _require(driver.release("cell-a", rel).state is CapacityStatus.RELEASED, "replayed release did not report RELEASED")
    _require(harness.provider_incarnations(driver, "cell-a") == 0, "replayed release left incarnations behind")


@dataclass(frozen=True, slots=True)
class ConformanceCheck:
    name: str
    run: tp.Callable[[ProviderConformanceHarness], None]

    @property
    def description(self) -> str:
        return (self.run.__doc__ or self.name).strip().splitlines()[0]


CONFORMANCE_CHECKS: tuple[ConformanceCheck, ...] = tuple(
    ConformanceCheck(fn.__name__.removeprefix("check_").replace("_", "-"), fn)
    for fn in (
        check_capabilities_are_routable,
        check_unknown_cell_is_absent,
        check_apply_publishes_a_fenced_incarnation,
        check_apply_is_idempotent_under_replay,
        check_stale_generation_cannot_mutate,
        check_stale_fencing_token_cannot_mutate,
        check_leaked_incarnation_is_not_adopted,
        check_unreachable_provider_is_not_a_conclusion,
        check_unreachable_provider_does_not_fake_capacity,
        check_permanent_failure_is_conclusive,
        check_release_frees_the_substrate,
        check_release_is_idempotent,
    )
)
CONFORMANCE_CHECK_NAMES: tuple[str, ...] = tuple(c.name for c in CONFORMANCE_CHECKS)


def run_conformance(
    harness: ProviderConformanceHarness, *, checks: tp.Sequence[ConformanceCheck] = CONFORMANCE_CHECKS
) -> ConformanceReport:
    results: list[ConformanceResult] = []
    for check in checks:
        try:
            check.run(harness)
        except ConformanceViolation as exc:
            results.append(ConformanceResult(check=check.name, passed=False, detail=str(exc)))
        except Exception as exc:
            results.append(
                ConformanceResult(check=check.name, passed=False, detail=f"raised {type(exc).__name__}: {exc}")
            )
        else:
            results.append(ConformanceResult(check=check.name, passed=True))
    return ConformanceReport(results=tuple(results))


class CapacityProviderConformanceTests:
    """Pytest mix-in exposing one test method per conformance property."""

    def harness(self) -> ProviderConformanceHarness:
        raise NotImplementedError("a conformance test class must implement harness()")


for _check in CONFORMANCE_CHECKS:
    setattr(
        CapacityProviderConformanceTests,
        f"test_{_check.name.replace('-', '_')}",
        lambda self, _fn=_check.run: _fn(self.harness()),
    )


__all__ = (
    "CONCLUSIVE_FAILURE_CODES",
    "CONCLUSIVE_STATUSES",
    "CONFORMANCE_CHECKS",
    "CONFORMANCE_CHECK_NAMES",
    "KNOWN_CAPACITY_CLASSES",
    "CapacityProviderConformanceTests",
    "ConformanceCheck",
    "ConformanceReport",
    "ConformanceResult",
    "ConformanceViolation",
    "ProviderConformanceHarness",
    "context",
    "run_conformance",
)
