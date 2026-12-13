# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded longitudinal observations and fail-closed P8 evaluator receipts."""

from __future__ import annotations

import bisect
import contextlib
import decimal
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import typing as tp
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import click

from eyvan.sdk.commands.common import emit_json
from eyvan.sdk.commands.receipts import write_receipt_atomic

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession
    from eyvan.soak_contract import ExpectedExecution, ParticipantBinding, ParticipantExecutionIdentity
    from eyvan.soak_evidence import ExternalEvidenceSample

PERSISTENCE_THRESHOLD = 3
RECEIPT_SCHEMA_ID = "eyvan.soak.receipt"
RECEIPT_SCHEMA_VERSION = 1
REQUIRED_INVARIANTS = tuple(f"I{n}" for n in range(1, 10))
VERDICT_EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2}
MAX_TRANSIENT_DETAILS = 100
MAX_RECEIPT_REASONS = 128
MAX_CONFIG_FILES = 64
MAX_CONFIG_BYTES = 16 * 1024 * 1024
MAX_SOAK_DURATION_S = 31 * 24 * 60 * 60
MAX_SOAK_HOURS = MAX_SOAK_DURATION_S // 3600
MAX_INTERVAL_S = MAX_SOAK_DURATION_S
MAX_OBSERVATION_SLOTS = 10_000_000
MAX_DECIMAL_TEXT_LENGTH = MAX_DECIMAL_DIGITS = MAX_DECIMAL_ABS_EXPONENT = 128
_OBSERVATION_GAP_TOLERANCE = 2.0
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64}|sha256:[0-9a-f]{64})")
_DIGITS_RE = re.compile(r"[0-9]+")
_RESOURCE_SPECS = (
    ("max_rss_growth_bytes", "rss_growth_bytes", "rss_growth", "rss_growth_bound_missing"),
    ("max_fd_growth", "fd_growth", "fd_growth", "fd_growth_bound_missing"),
    ("max_database_growth_bytes", "database_growth_bytes", "database_growth", "database_growth_bound_missing"),
    ("max_artifact_net_growth_bytes", None, None, "artifact_growth_bound_missing"),
)
_BOUND_FIELDS = tuple(s[0] for s in _RESOURCE_SPECS)
_REPORT_SELF_KEYS = (
    "artifact_growth artifact_collected coverage_observations coverage_counter_regressions "
    "coverage_duplicates_deduplicated coverage_unclassified max_consecutive_availability_failures"
).split()


def _pairs(spec: str) -> tuple[tuple[str, str], ...]:
    return tuple((a, b) for item in spec.split() for a, b in (item.split(":"),))


_REPORT_RENAMES = _pairs(
    "observations:ticks failed_observations:failures attempted_observations:attempts "
    "unreachable_observations:availability_failures availability_budgeted_observations:availability_failures "
    "non_transient_failed_observations:non_transient_failures "
    "max_consecutive_failed_observations:max_consecutive_failures "
    "transient_violation_observations:transient_observations"
)
_TRUNC_MAP = _pairs(
    "violations:violation_response_truncated transient_details:transient_details_truncated "
    "longitudinal_details:longitudinal_details_truncated budget_scopes:budget_spend_truncated "
    "coverage:coverage_truncated"
)
_OBS_COUNT_MAP = _pairs(
    "attempted:attempts successful:ticks failed:failures availability_budgeted:availability_failures "
    "non_transient_failed:non_transient_failures max_consecutive_failed:max_consecutive_failures "
    "max_consecutive_availability_failed:max_consecutive_availability_failures"
)
_opt = click.option
_path_opt = click.Path(path_type=Path)

REASON_CODES: tp.Final[frozenset[str]] = frozenset(
    "artifact_collection_missing artifact_creation_missing artifact_growth_bound_missing "
    "artifact_net_growth_exceeded availability_budget_exceeded candidate_identity_missing "
    "cleanup_evidence_missing cleanup_incomplete config_execution_binding_missing "
    "configuration_snapshot_missing coverage_binding_mismatch coverage_counter_regression "
    "coverage_duplicate coverage_missing coverage_unclassified database_growth_bound_missing "
    "database_growth_evidence_missing database_growth_exceeded duration_evidence_invalid "
    "duration_shortfall evidence_truncated expected_execution_missing "
    "expected_execution_not_exercised fd_growth_bound_missing fd_growth_evidence_missing "
    "fd_growth_exceeded internal_preflight_error invalid_configuration_input "
    "invalid_expected_execution_input invalid_numeric_input invalid_output_input_alias "
    "invalid_proof_identity longitudinal_invariant_violation no_successful_observation "
    "non_transient_observation_error observation_gap observation_slot_shortfall "
    "p8_cpu_mix_missing p8_evidence_binding_mismatch p8_evidence_missing p8_tpu_mix_missing "
    "persistent_invariant_violation provider_inventory_evidence_missing "
    "provider_inventory_not_empty reason_collection_truncated rss_growth_bound_missing "
    "rss_growth_evidence_missing rss_growth_exceeded run_interrupted run_not_started "
    "run_still_running runner_filesystem_error runner_internal_error source_identity_missing "
    "spend_reconciliation_evidence_missing spend_unreconciled".split()
)
_SCHEMAS = {
    "payload": frozenset("checked violations violations_truncated snapshot".split()),
    "violation": frozenset("invariant subject detail".split()),
    "snapshot": frozenset(
        "observed_at budget_spend budget_spend_truncated artifact_bytes "
        "workload_count cell_count coverage p8_evidence".split()
    ),
    "budget": frozenset("scope_id spent revision period_id period_started_at".split()),
    "coverage": frozenset("proof_id manifest_sha256 executions truncated".split()),
    "counter": frozenset("participant_id capability backend provider execution_count".split()),
}


def _contract() -> tp.Any:
    from eyvan import soak_contract

    return soak_contract


def _check(cond: object, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _is_int(value: object, lo: int = 0, hi: int | None = None) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and lo <= value and (hi is None or value <= hi)


def _is_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _require_schema(value: object, kind: str, message: str) -> dict[str, object]:
    _check(isinstance(value, dict) and value.keys() == _SCHEMAS[kind], message)
    return tp.cast(dict[str, object], value)


def _decimal_ratio(value: Decimal, *, name: str) -> tuple[int, int]:
    """Return exact integer ratio for a bounded finite decimal without ambient context."""
    _check(value.is_finite(), f"{name} is outside its finite bound")
    _, digits, exp = value.as_tuple()
    ok = isinstance(exp, int) and 0 < len(digits) <= MAX_DECIMAL_DIGITS and abs(exp) <= MAX_DECIMAL_ABS_EXPONENT
    _check(ok, f"{name} must be a bounded finite decimal")
    return value.as_integer_ratio()


def _rational_float(num: int, den: int, *, name: str, exact: bool = False) -> float:
    """Convert exact ratio ``num/den`` to a finite float, optionally verifying decimal roundtrip."""
    if exact and num == 0:
        return 0.0
    msg = f"{name} cannot be represented {'as a finite runtime number' if exact else 'by the monotonic clock'}"
    try:
        converted = num / den
    except OverflowError as err:
        raise ValueError(msg) from err
    _check(math.isfinite(converted), msg)
    if exact:
        r_num, r_den = _decimal_ratio(Decimal(str(converted)), name=name)
        _check(num * r_den == r_num * den, f"{name} cannot be represented without changing its decimal value")
    return converted


def _parse_ratio(value: object, *, name: str, maximum: int, allow_zero: bool = False) -> tuple[Decimal, int, int]:
    _check(not isinstance(value, bool), f"{name} must be a finite decimal")
    if not isinstance(value, Decimal):
        try:
            rendered = str(value)
        except (ValueError, TypeError) as err:
            raise ValueError(f"{name} must be a finite decimal") from err
        _check(len(rendered) <= MAX_DECIMAL_TEXT_LENGTH, f"{name} must be a bounded finite decimal")
        try:
            value = Decimal(rendered)
        except (ArithmeticError, ValueError, TypeError) as err:
            raise ValueError(f"{name} must be a finite decimal") from err
    num, den = _decimal_ratio(value, name=name)
    _check((num >= 0 if allow_zero else num > 0) and num <= maximum * den, f"{name} is outside its finite bound")
    return value, num, den


def _require_bounded_int(
    value: object, *, name: str, maximum: int | None = None, allow_none: bool = False, allow_str: bool = False
) -> int | None:
    if value is None and allow_none:
        return None
    msg = f"{name} must be a bounded non-negative integer"
    cap = _contract().MAX_SAFE_COUNTER if maximum is None else maximum
    if allow_str and isinstance(value, str):
        _check(bool(value) and len(value) <= 32 and _DIGITS_RE.fullmatch(value) is not None, msg)
        value = int(value)
    _check(_is_int(value, 0, cap), msg)
    return tp.cast(int, value)


def _slot_count(d_n: int, d_d: int, i_n: int, i_d: int) -> int:
    num = d_n * i_d
    den = d_d * i_n
    slots = (num + den - 1) // den
    _check(slots <= MAX_OBSERVATION_SLOTS, "the requested observation grid exceeds its fixed bound")
    return slots


def observation_slot_count(duration_s: object, interval_s: object) -> int:
    """Return exact decimal slots in the half-open interval ``[0, duration)``."""
    _, d_n, d_d = _parse_ratio(duration_s, name="duration_s", maximum=MAX_SOAK_DURATION_S)
    _, i_n, i_d = _parse_ratio(interval_s, name="interval_s", maximum=MAX_INTERVAL_S)
    return _slot_count(d_n, d_d, i_n, i_d)


def _parse_grid(
    duration_s: object, interval_s: object, *, dur_name: str = "requested_duration_s"
) -> tuple[Decimal, Decimal, int, float, float, int, int]:
    dur, d_n, d_d = _parse_ratio(duration_s, name=dur_name, maximum=MAX_SOAK_DURATION_S)
    iv, i_n, i_d = _parse_ratio(interval_s, name="interval_s", maximum=MAX_INTERVAL_S)
    slots = _slot_count(d_n, d_d, i_n, i_d)
    dur_f = _rational_float(d_n, d_d, name="duration_s", exact=True)
    iv_f = _rational_float(i_n, i_d, name="interval_s", exact=True)
    _check(
        slots <= 1 or _rational_float(i_n * (slots - 1), i_d, name="observation grid") < dur_f,
        "the observation grid cannot be represented by the monotonic clock",
    )
    return dur, iv, slots, dur_f, iv_f, i_n, i_d


@dataclass(frozen=True, slots=True)
class AvailabilityPolicy:
    """Explicit budget for timeout/unreachable observation windows."""

    max_failed_observations: int = 0
    max_consecutive_failed_observations: int = 0

    def __post_init__(self) -> None:
        _require_bounded_int(self.max_failed_observations, name="max_failed_observations")
        _require_bounded_int(self.max_consecutive_failed_observations, name="max_consecutive_failed_observations")

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class _FrozenConfigFile(tp.NamedTuple):
    sha256: str
    payload: bytes


def _write_readonly(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)


@dataclass(frozen=True, slots=True)
class ConfigCapture:
    """In-memory config byte snapshot that materializes content-addressably."""

    files: tuple[_FrozenConfigFile, ...]
    combined_sha256: str

    @classmethod
    def capture(cls, paths: tp.Iterable[Path]) -> ConfigCapture:
        captured: list[_FrozenConfigFile] = []
        total = 0
        for raw_path in paths:
            _check(len(captured) < MAX_CONFIG_FILES, "the configuration file count exceeds its fixed bound")
            path = Path(raw_path)
            remaining = MAX_CONFIG_BYTES - total
            meta = path.stat()
            _check(
                stat.S_ISREG(meta.st_mode) and 0 <= meta.st_size <= remaining,
                "the configuration snapshot exceeds its fixed byte bound",
            )
            with path.open("rb") as handle:
                payload = handle.read(remaining + 1)
            total += len(payload)
            _check(total <= MAX_CONFIG_BYTES, "the configuration snapshot exceeds its fixed byte bound")
            captured.append(_FrozenConfigFile(hashlib.sha256(payload).hexdigest(), payload))
        _check(captured, "at least one config file is required")
        entries = [{"index": i, "sha256": f.sha256, "size_bytes": len(f.payload)} for i, f in enumerate(captured)]
        manifest = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(b"eyvan-soak-frozen-config-v2\0" + manifest).hexdigest()
        return cls(tuple(captured), f"sha256:{digest}")

    @property
    def file_count(self) -> int:
        return len(self.files)

    def materialize(self, root: Path) -> Path:
        """Atomically create and verify a read-only content-addressed snapshot."""
        from eyvan._internal.workspace import create_private_directory
        from eyvan.sdk.commands.receipts import _fsync_dir

        snapshot_root = Path(root)
        create_private_directory(snapshot_root)
        target = snapshot_root / self.combined_sha256.removeprefix("sha256:")
        entries = [
            {"name": f"{i:04d}.config", "sha256": f.sha256, "size_bytes": len(f.payload)}
            for i, f in enumerate(self.files)
        ]
        manifest = {"schema": "eyvan.soak.config-snapshot.v1", "sha256": self.combined_sha256, "files": entries}

        def verify() -> None:
            _check(
                json.loads((target / "manifest.json").read_text(encoding="utf-8")) == manifest,
                "an existing configuration snapshot has conflicting content",
            )
            for i, item in enumerate(self.files):
                payload = (target / f"{i:04d}.config").read_bytes()
                _check(
                    payload == item.payload and hashlib.sha256(payload).hexdigest() == item.sha256,
                    "an existing configuration snapshot failed content verification",
                )

        if target.exists():
            verify()
            return target
        temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=snapshot_root))
        try:
            for i, item in enumerate(self.files):
                _write_readonly(temporary / f"{i:04d}.config", item.payload)
            raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            _write_readonly(temporary / "manifest.json", raw)
            try:
                os.rename(temporary, target)
            except FileExistsError:
                pass
            else:
                temporary = target
                target.chmod(0o555)
                _fsync_dir(snapshot_root, ignore_errors=False)
            verify()
            return target
        finally:
            if temporary != target:
                shutil.rmtree(temporary, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class SoakRunInputs:
    """Immutable proof identity, exact participants, observation grid, and safety bounds."""

    candidate_sha: str | None
    source_sha: str | None
    config_sha256: str | None
    config_file_count: int
    config_snapshot_materialized: bool
    proof_id: str | None
    requested_duration_s: float
    interval_s: float
    requested_duration_decimal: str
    interval_decimal: str
    expected_executions: tuple[ExpectedExecution, ...] = ()
    max_rss_growth_bytes: int | None = None
    max_fd_growth: int | None = None
    max_database_growth_bytes: int | None = None
    max_artifact_net_growth_bytes: int | None = None
    availability_policy: AvailabilityPolicy = field(default_factory=AvailabilityPolicy)

    def __post_init__(self) -> None:
        _, _, _, dur_f, iv_f, _, _ = _parse_grid(self.requested_duration_decimal, self.interval_decimal)
        for actual, expected, label in (
            (self.requested_duration_s, dur_f, "requested duration"),
            (self.interval_s, iv_f, "interval"),
        ):
            _check(_is_num(actual) and expected == actual, f"{label} decimal and numeric values disagree")
        _check(_is_int(self.config_file_count, 0, MAX_CONFIG_FILES), "config_file_count is outside its bound")
        _check(isinstance(self.config_snapshot_materialized, bool), "config_snapshot_materialized must be boolean")
        ee = self.expected_executions
        _check(isinstance(ee, tuple), "expected executions must be an immutable tuple")
        _check(ee == tuple(sorted(set(ee))), "expected executions must be sorted and deduplicated")
        _check(len(ee) <= _contract().MAX_PARTICIPANTS, "expected executions exceed their fixed bound")
        _check(
            len(self.participants) == len(set(self.participants)),
            "each exact participant may have only one expected joint identity",
        )
        for name in _BOUND_FIELDS:
            _require_bounded_int(getattr(self, name), name=name, allow_none=True)

    @classmethod
    def capture(
        cls,
        *,
        candidate_sha: str | None,
        source_sha: str | None,
        config_sha256: str | None,
        config_file_count: int,
        requested_duration_s: object,
        interval_s: object,
        proof_id: str | None = None,
        config_snapshot_materialized: bool = False,
        expected_executions: tp.Iterable[ExpectedExecution] = (),
        availability_policy: AvailabilityPolicy | None = None,
        **bounds: int | None,
    ) -> SoakRunInputs:
        dur, iv, _, dur_f, iv_f, _, _ = _parse_grid(requested_duration_s, interval_s)
        c_sha, s_sha, cfg_sha, pid = (
            (str(v).strip() or None) if v is not None else None
            for v in (candidate_sha, source_sha, config_sha256, proof_id)
        )
        base = (c_sha, s_sha, cfg_sha, config_file_count, config_snapshot_materialized, pid, dur_f, iv_f)
        ee = tuple(sorted(set(expected_executions)))
        b: dict[str, tp.Any] = dict(bounds)
        return cls(*base, str(dur), str(iv), ee, availability_policy=availability_policy or AvailabilityPolicy(), **b)

    @property
    def requested_observations(self) -> int:
        return observation_slot_count(self.requested_duration_decimal, self.interval_decimal)

    @property
    def participants(self) -> tuple[ParticipantBinding, ...]:
        return tuple(item.participant for item in self.expected_executions)

    @property
    def participant_manifest_sha256(self) -> str | None:
        sc = _contract()
        if sc.is_opaque_id(self.proof_id) and self.participants:
            return sc.participant_manifest_sha256(self.proof_id, self.participants)
        return None

    def expected_execution_report(self) -> list[dict[str, object]]:
        if self.proof_id is None or not _contract().is_opaque_id(self.proof_id):
            return []
        return [item.as_receipt_dict(self.proof_id) for item in self.expected_executions]

    def request_manifest(self) -> dict[str, object]:
        sc = _contract()
        _check(
            sc.is_opaque_id(self.proof_id) and sc.is_opaque_id(self.config_sha256) and self.participants,
            "a scoped observation requires a complete frozen proof manifest",
        )
        return {
            "proof_id": self.proof_id,
            "config_sha256": self.config_sha256,
            "participants": [p.as_request_dict() for p in self.participants],
        }


class _BudgetCounter(tp.NamedTuple):
    spent: float
    revision: int
    period_id: str
    period_started_at: datetime | None


class _CoverageSample(tp.NamedTuple):
    proof_id: str
    manifest_sha256: str
    counts: dict[ParticipantExecutionIdentity, int]
    truncated: bool = False
    unclassified: bool = False
    duplicates_deduplicated: int = 0


def _sorted_dicts(mapping: tp.Mapping[tp.Any, dict[str, object]]) -> list[dict[str, object]]:
    return [dict(x) for x in sorted(mapping.values(), key=lambda x: (str(x.get("invariant")), str(x.get("subject_id"))))]


def _add_capped(current: int, delta: int, cap: int) -> tuple[int, bool]:
    total = current + delta
    return min(total, cap), total > cap


class SoakState:
    """Bounded longitudinal state for one proof run."""

    failure_categories: dict[str, int]
    streaks: dict[tuple[str, str], int]
    confirmed: dict[tuple[str, str], dict[str, object]]
    transient: dict[tuple[str, str], dict[str, object]]
    longitudinal_findings: dict[tuple[str, str], dict[str, object]]
    coverage_previous: dict[ParticipantExecutionIdentity, int]
    coverage_exercised: dict[ParticipantExecutionIdentity, int]
    coverage_proof_ids: set[str]
    coverage_manifest_ids: set[str]
    p8_evidence_proof_ids: set[str]
    previous_snapshot: dict[str, object] | None
    first_artifact_bytes: int | None
    p8_first: ExternalEvidenceSample | None
    p8_last: ExternalEvidenceSample | None
    p8_max_rss_bytes: int | None
    p8_max_fd_count: int | None
    p8_max_database_bytes: int | None

    def __init__(self) -> None:
        self.ticks = self.attempts = self.failures = self.availability_failures = self.non_transient_failures = 0
        self.consecutive_failures = self.max_consecutive_failures = 0
        self.consecutive_availability_failures = self.max_consecutive_availability_failures = 0
        self.longest_observation_gap_s = self.unobserved_s = 0.0
        self.transient_observations = self.artifact_growth = self.artifact_collected = 0
        self.coverage_observations = self.coverage_counter_regressions = self.coverage_duplicates_deduplicated = 0
        self.p8_evidence_observations = 0
        self.failure_categories = {}
        self.streaks = {}
        self.confirmed = {}
        self.transient = {}
        self.longitudinal_findings = {}
        self.coverage_previous = {}
        self.coverage_exercised = {}
        self.coverage_proof_ids = set()
        self.coverage_manifest_ids = set()
        self.p8_evidence_proof_ids = set()
        self.previous_snapshot = self.first_artifact_bytes = self.p8_first = self.p8_last = None
        self.p8_max_rss_bytes = self.p8_max_fd_count = self.p8_max_database_bytes = None
        self.transient_details_truncated = self.violation_response_truncated = False
        self.longitudinal_details_truncated = self.budget_spend_truncated = False
        self.coverage_truncated = self.coverage_unclassified = self.p8_spend_unreconciled = False

    def observe(self, payload: dict[str, object]) -> None:
        max_v = _contract().MAX_SERVER_VIOLATIONS
        parsed, snapshot, coverage, evidence, resp_trunc, budget_trunc = self._validate_payload(payload)
        self.violation_response_truncated |= resp_trunc
        self.budget_spend_truncated |= budget_trunc
        self.attempts += 1
        self.ticks += 1
        self.consecutive_failures = self.consecutive_availability_failures = 0
        seen = set(parsed)
        for key in parsed:
            inv, subj = key
            streak = self.streaks[key] = self.streaks.get(key, 0) + 1
            self.transient_observations += 1
            if key not in self.confirmed:
                if key not in self.transient and len(self.transient) >= MAX_TRANSIENT_DETAILS:
                    self.transient_details_truncated = True
                else:
                    row = {"invariant": inv, "subject_id": subj, "observations": 0, "max_consecutive_observations": 0}
                    s: tp.Any = self.transient.setdefault(key, row)
                    s["observations"] += 1
                    s["max_consecutive_observations"] = max(s["max_consecutive_observations"], streak)
            if streak >= PERSISTENCE_THRESHOLD:
                if key not in self.confirmed and len(self.confirmed) >= max_v:
                    self.violation_response_truncated = True
                else:
                    prev: tp.Any = self.confirmed.get(key, {}).get("consecutive_observations", 0)
                    self.confirmed[key] = {
                        "invariant": inv,
                        "subject_id": subj,
                        "consecutive_observations": max(streak, prev),
                    }
                self.transient.pop(key, None)
        self.streaks = {k: v for k, v in self.streaks.items() if k in seen}
        self._compare(snapshot, coverage)
        self._observe_p8_evidence(evidence)

    @staticmethod
    def _validate_payload(payload: dict[str, object]) -> tuple[tp.Any, ...]:
        sc = _contract()
        doc: dict[str, tp.Any] = _require_schema(
            payload, "payload", "the invariant response has an invalid closed schema"
        )
        checked = doc["checked"]
        violations = doc["violations"]
        declared_trunc = doc["violations_truncated"]
        ok_chk = isinstance(checked, list) and all(isinstance(i, str) for i in checked)
        _check(ok_chk, "the invariant response omitted checked invariant names")
        same_set = len(checked) == len(REQUIRED_INVARIANTS) and set(checked) == set(REQUIRED_INVARIANTS)
        _check(same_set, "the invariant response checked set is invalid")
        ok_v = isinstance(violations, list) and all(isinstance(i, dict) for i in violations)
        _check(ok_v, "the invariant violations are invalid")
        _check(isinstance(declared_trunc, bool), "violations_truncated must be boolean")
        parsed: set[tuple[str, str]] = set()
        for violation in violations[: sc.MAX_SERVER_VIOLATIONS]:
            _require_schema(violation, "violation", "a violation contains unexpected fields")
            inv = violation["invariant"]
            subj = violation["subject"]
            detail = violation["detail"]
            _check(inv in REQUIRED_INVARIANTS, "a violation names an unchecked invariant")
            ok_diag = isinstance(subj, str) and bool(subj) and isinstance(detail, str)
            _check(ok_diag, "a violation has invalid diagnostic fields")
            parsed.add((inv, sc.safe_subject_id(inv, subj)))
        snap = _require_schema(doc["snapshot"], "snapshot", "the invariant snapshot has an invalid closed schema")
        ok_ts = isinstance(snap["observed_at"], str) and len(snap["observed_at"]) <= 128
        _check(ok_ts, "the invariant observed_at field is invalid")
        for name in ("artifact_bytes", "workload_count", "cell_count"):
            _require_bounded_int(snap[name], name=f"the invariant snapshot {name}")
        budget_spend, budget_trunc = _parse_budget_spend(snap["budget_spend"])
        _check(isinstance(snap["budget_spend_truncated"], bool), "budget_spend_truncated must be boolean")
        norm = {k: snap[k] for k in ("artifact_bytes", "workload_count", "cell_count")} | {"budget_spend": budget_spend}
        cov = _parse_coverage(snap["coverage"])
        ev = _parse_p8_evidence(snap["p8_evidence"])
        v_trunc = declared_trunc or len(violations) > sc.MAX_SERVER_VIOLATIONS
        b_trunc = budget_trunc or snap["budget_spend_truncated"]
        return sorted(parsed), norm, cov, ev, v_trunc, b_trunc

    def record_failure(self, error: BaseException) -> None:
        self.attempts += 1
        self.failures += 1
        cat = _exception_category(error)
        self.failure_categories[cat] = self.failure_categories.get(cat, 0) + 1
        self.consecutive_failures += 1
        self.max_consecutive_failures = max(self.max_consecutive_failures, self.consecutive_failures)
        if cat in _contract().AVAILABILITY_BUDGET_CATEGORIES:
            self.availability_failures += 1
            self.consecutive_availability_failures += 1
            self.max_consecutive_availability_failures = max(
                self.max_consecutive_availability_failures, self.consecutive_availability_failures
            )
        else:
            self.non_transient_failures += 1
            self.consecutive_availability_failures = 0
        self.streaks.clear()

    def _compare(self, snapshot: dict[str, object], coverage: _CoverageSample | None) -> None:
        sc = _contract()
        self._compare_coverage(coverage)
        previous, self.previous_snapshot = self.previous_snapshot, dict(snapshot)
        cur_bytes = tp.cast(int, snapshot["artifact_bytes"])
        if self.first_artifact_bytes is None:
            self.first_artifact_bytes = cur_bytes
        if previous is None:
            return

        def note(code: str, scope_id: str) -> None:
            if (code, scope_id) in self.longitudinal_findings or len(self.longitudinal_findings) < sc.MAX_BUDGET_SCOPES:
                self.longitudinal_findings[(code, scope_id)] = {"invariant": "I6", "subject_id": scope_id, "code": code}
            else:
                self.longitudinal_details_truncated = True

        before = previous.get("budget_spend")
        after = snapshot.get("budget_spend")
        if isinstance(before, dict) and isinstance(after, dict):
            for scope_id, cur in sorted(after.items()):
                prev = before.get(scope_id)
                if not isinstance(prev, _BudgetCounter) or not isinstance(cur, _BudgetCounter):
                    continue
                if cur.revision < prev.revision:
                    note("budget_revision_regressed", scope_id)
                elif cur.period_id == prev.period_id:
                    if cur.period_started_at != prev.period_started_at:
                        note("budget_period_identity_conflict", scope_id)
                    elif cur.spent < prev.spent:
                        note("budget_spend_decreased", scope_id)
                elif not (
                    prev.period_started_at
                    and cur.period_started_at
                    and cur.period_started_at > prev.period_started_at
                    and cur.revision > prev.revision
                ):
                    note("budget_period_advance_unproved", scope_id)
        if isinstance(earlier := previous.get("artifact_bytes"), int):
            cap = sc.MAX_SAFE_COUNTER
            self.artifact_growth, g_t = _add_capped(self.artifact_growth, max(0, cur_bytes - earlier), cap)
            self.artifact_collected, c_t = _add_capped(self.artifact_collected, max(0, earlier - cur_bytes), cap)
            self.longitudinal_details_truncated |= g_t or c_t

    def _compare_coverage(self, sample: _CoverageSample | None) -> None:
        if sample is None:
            return
        sc = _contract()
        first = self.coverage_observations == 0
        self.coverage_observations += 1
        self.coverage_proof_ids.add(sample.proof_id)
        self.coverage_manifest_ids.add(sample.manifest_sha256)
        self.coverage_truncated |= sample.truncated
        self.coverage_unclassified |= sample.unclassified
        self.coverage_duplicates_deduplicated += sample.duplicates_deduplicated
        if not first:
            for ident in sorted(set(self.coverage_previous) | set(sample.counts)):
                prev = self.coverage_previous.get(ident, 0)
                cur = sample.counts.get(ident, 0)
                if cur < prev:
                    self.coverage_counter_regressions += 1
                elif delta := cur - prev:
                    if ident not in self.coverage_exercised and len(self.coverage_exercised) >= sc.MAX_COVERAGE_ENTRIES:
                        self.coverage_truncated = True
                    else:
                        acc, trunc = _add_capped(self.coverage_exercised.get(ident, 0), delta, sc.MAX_SAFE_COUNTER)
                        self.coverage_truncated |= trunc
                        self.coverage_exercised[ident] = acc
        self.coverage_previous = dict(sample.counts)

    def _observe_p8_evidence(self, sample: ExternalEvidenceSample | None) -> None:
        if sample is None:
            return
        self.p8_evidence_observations += 1
        self.p8_evidence_proof_ids.add(sample.proof_id)
        self.p8_first = self.p8_first or sample
        self.p8_last = sample
        self.p8_max_rss_bytes = max(self.p8_max_rss_bytes or sample.rss_bytes, sample.rss_bytes)
        self.p8_max_fd_count = max(self.p8_max_fd_count or sample.fd_count, sample.fd_count)
        self.p8_max_database_bytes = max(self.p8_max_database_bytes or sample.database_bytes, sample.database_bytes)
        self.p8_spend_unreconciled |= not sample.spend_reconciled

    def report(self, availability_policy: AvailabilityPolicy | None = None) -> dict[str, object]:
        policy = availability_policy or AvailabilityPolicy()
        persistent = _sorted_dicts(self.confirmed)
        transient = _sorted_dicts(self.transient)
        longitudinal = _sorted_dicts(self.longitudinal_findings)
        avail_ok = (
            self.availability_failures <= policy.max_failed_observations
            and self.max_consecutive_availability_failures <= policy.max_consecutive_failed_observations
        )
        truncation = {k: getattr(self, attr) for k, attr in _TRUNC_MAP}
        ev_trunc = any(truncation.values())
        ending = (self.previous_snapshot or {}).get("artifact_bytes")
        end_int = ending if isinstance(ending, int) else None
        net = None if self.first_artifact_bytes is None or end_int is None else end_int - self.first_artifact_bytes
        artifact: dict[str, object] = {"start_bytes": self.first_artifact_bytes, "end_bytes": end_int}
        artifact |= {"created_bytes": self.artifact_growth, "collected_bytes": self.artifact_collected}
        artifact |= {"net_growth_bytes": net, "creation_exercised": self.artifact_growth > 0}
        artifact["collection_exercised"] = self.artifact_collected > 0
        first = self.p8_first
        last = self.p8_last

        def growth(peak: int | None, attr: str) -> int | None:
            return None if peak is None or first is None else max(0, peak - getattr(first, attr))

        p8: dict[str, object] = {
            "observations": self.p8_evidence_observations,
            "fd_growth": growth(self.p8_max_fd_count, "fd_count"),
        }
        p8 |= {
            "rss_growth_bytes": growth(self.p8_max_rss_bytes, "rss_bytes"),
            "database_growth_bytes": growth(self.p8_max_database_bytes, "database_bytes"),
        }
        p8 |= {"spend_reconciled": None if last is None else not self.p8_spend_unreconciled}
        p8 |= {"final_provider_inventory_count": None if last is None else last.provider_inventory_count}
        p8["cleanup_complete"] = None if last is None else last.cleanup_complete
        healthy = (
            self.ticks > 0
            and avail_ok
            and self.non_transient_failures == 0
            and not (persistent or longitudinal or ev_trunc)
        )
        ex = [{**i.as_dict(), "exercise_count": n} for i, n in sorted(self.coverage_exercised.items())]
        doc: dict[str, object] = {k: getattr(self, k) for k in _REPORT_SELF_KEYS}
        doc.update((k, getattr(self, attr)) for k, attr in _REPORT_RENAMES)
        doc |= {"persistence_threshold": PERSISTENCE_THRESHOLD, "violations": persistent, "over_time": longitudinal}
        doc |= {"artifact_bytes": end_int, "healthy": healthy, "availability_policy": policy.as_dict()}
        doc |= {
            "longest_observation_gap_s": round(self.longest_observation_gap_s, 3),
            "unobserved_s": round(self.unobserved_s, 3),
        }
        doc |= {
            "failure_categories": dict(sorted(self.failure_categories.items())),
            "availability_within_policy": avail_ok,
        }
        doc |= {"persistent_violations": persistent, "transient_violations": transient, "evidence_truncated": ev_trunc}
        return doc | {"truncation": truncation, "artifact": artifact, "identity": {"executions": ex}, "p8_evidence": p8}


_EXC_CATEGORIES = (
    (TimeoutError, "timeout"),
    (PermissionError, "filesystem"),
    (ConnectionError, "unreachable"),
    (OSError, "filesystem"),
    (click.ClickException, "unreachable"),
    ((ValueError, TypeError, KeyError, json.JSONDecodeError, OverflowError), "invalid_response"),
)


def _exception_category(error: BaseException) -> str:
    """Map an exception chain to one closed receipt-safe failure category."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(status := getattr(current, "status_code", None), int):
            if status in {401, 403}:
                return "authorization"
            return "timeout" if status in {408, 504} else ("server" if status >= 500 else "request")
        for exc_types, category in _EXC_CATEGORIES:
            if isinstance(current, exc_types):
                return category
        current = current.__cause__ or current.__context__
    return "internal"


def _parse_timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    _check(isinstance(value, str) and bool(value) and len(value) <= 128, "a budget period timestamp is invalid")
    try:
        parsed = datetime.fromisoformat(tp.cast(str, value).replace("Z", "+00:00"))
    except ValueError as err:
        raise ValueError("a budget period timestamp is invalid") from err
    _check(
        parsed.tzinfo is not None and 2000 <= parsed.year <= 9999,
        "a budget period timestamp must be bounded and timezone-aware",
    )
    return parsed.astimezone(UTC)


def _parse_budget_spend(value: object) -> tuple[dict[str, _BudgetCounter], bool]:
    sc = _contract()
    cap = sc.MAX_SAFE_COUNTER
    _check(isinstance(value, list), "the invariant snapshot omitted versioned budget spend")
    rows: list[tp.Any] = tp.cast(list[tp.Any], value)
    parsed: dict[str, _BudgetCounter] = {}
    for entry in rows[: sc.MAX_BUDGET_SCOPES]:
        doc: tp.Any = _require_schema(entry, "budget", "a budget counter has an invalid closed schema")
        scope_id = doc["scope_id"]
        period_id = doc["period_id"]
        raw = doc["period_started_at"]
        spent = doc["spent"]
        rev = doc["revision"]
        _check(
            sc.is_opaque_id(scope_id) and sc.is_opaque_id(period_id), "a budget counter has an invalid opaque identity"
        )
        _check(
            _is_num(spent) and 0 <= spent <= cap and _is_int(rev, 0, cap), "a budget counter has invalid bounded values"
        )
        started = _parse_timestamp(raw)
        _check(period_id == sc.safe_period_id(raw), "a budget period identity does not match its stable period")
        _check(scope_id not in parsed, "the invariant snapshot repeats a budget scope")
        parsed[scope_id] = _BudgetCounter(float(spent), rev, period_id, started)
    return parsed, len(rows) > sc.MAX_BUDGET_SCOPES


def _parse_coverage(value: object) -> _CoverageSample | None:
    if value is None:
        return None
    sc = _contract()
    doc: tp.Any = _require_schema(value, "coverage", "coverage has an invalid closed schema")
    proof_id = doc["proof_id"]
    manifest = doc["manifest_sha256"]
    entries = doc["executions"]
    declared_trunc = doc["truncated"]
    _check(sc.is_opaque_id(proof_id) and sc.is_opaque_id(manifest), "coverage has an invalid proof binding")
    _check(
        isinstance(entries, list) and isinstance(declared_trunc, bool), "coverage has invalid executions or truncation"
    )
    counts: dict[ParticipantExecutionIdentity, int] = {}
    dups = 0
    unclassified = False
    for entry in entries[: sc.MAX_COVERAGE_ENTRIES]:
        row: tp.Any = _require_schema(entry, "counter", "an execution counter has an invalid closed schema")
        count = row["execution_count"]
        _check(_is_int(count, 0, 1), "an exact participant execution counter must be zero or one")
        ei = sc.ExecutionIdentity.from_dict({k: row[k] for k in ("capability", "backend", "provider")})
        ident = sc.ParticipantExecutionIdentity(participant_id=row["participant_id"], identity=ei)
        unclassified |= not ident.identity.classified
        dups += ident in counts
        counts[ident] = max(counts.get(ident, 0), count)
    trunc = bool(declared_trunc) or len(entries) > sc.MAX_COVERAGE_ENTRIES
    return _CoverageSample(proof_id, manifest, dict(sorted(counts.items())), trunc, unclassified, dups)


def _parse_p8_evidence(value: object) -> ExternalEvidenceSample | None:
    from eyvan.soak_evidence import ExternalEvidenceSample

    return None if value is None else ExternalEvidenceSample.from_dict(value)


def _poll_once(state: SoakState, observe: tp.Callable[[], dict[str, object]]) -> None:
    try:
        state.observe(observe())
    except Exception as error:
        state.record_failure(error)


def run_soak(
    observe: tp.Callable[[], dict[str, object]],
    *,
    ticks: int,
    sleep: tp.Callable[[float], None],
    interval_s: float,
    on_tick: tp.Callable[[int, SoakState], None] | None = None,
    state: SoakState | None = None,
) -> SoakState:
    """Make exactly ``ticks`` injected attempts (the unit-test primitive)."""
    _check(_is_int(ticks, 0, MAX_OBSERVATION_SLOTS), "ticks is outside its fixed bound")
    _check(_is_num(interval_s) and interval_s >= 0, "interval_s must be finite and non-negative")
    current = state or SoakState()
    for tick in range(ticks):
        _poll_once(current, observe)
        if on_tick is not None:
            on_tick(tick, current)
        if tick + 1 < ticks:
            sleep(interval_s)
    return current


def _finite_monotonic(monotonic: tp.Callable[[], float]) -> float:
    val = monotonic()
    _check(_is_num(val), "monotonic clock returned a non-finite value")
    return float(val)


def _as_utc(value: object, message: str) -> datetime:
    _check(isinstance(value, datetime), message)
    val = tp.cast(datetime, value)
    return (val.replace(tzinfo=UTC) if val.tzinfo is None else val).astimezone(UTC)


def run_soak_for_duration(
    observe: tp.Callable[[], dict[str, object]],
    *,
    duration_s: object,
    interval_s: object,
    sleep: tp.Callable[[float], None],
    monotonic: tp.Callable[[], float],
    wall_clock: tp.Callable[[], datetime] | None = None,
    on_tick: tp.Callable[[int, SoakState], None] | None = None,
    state: SoakState | None = None,
) -> SoakState:
    """Schedule monotonic observation slots while checking continuity against both clocks."""
    _, _, total_slots, dur_f, _, iv_num, iv_den = _parse_grid(duration_s, interval_s, dur_name="duration_s")
    iv_f = _rational_float(iv_num, iv_den, name="observation interval")
    current = state or SoakState()
    started = _finite_monotonic(monotonic)
    deadline = started + dur_f
    _check(math.isfinite(deadline), "the monotonic deadline overflowed")
    slot = 0
    prev_mono = tp.cast(float | None, None)
    prev_wall = tp.cast(datetime | None, None)
    wall_clock = wall_clock or (lambda: datetime.now(UTC))

    def slot_time(idx: int) -> float:
        return started + _rational_float(iv_num * idx, iv_den, name="observation grid")

    def record_boundary(now: float, wall: datetime) -> None:
        nonlocal prev_mono, prev_wall
        if prev_mono is not None and prev_wall is not None:
            gap = max(now - prev_mono, (wall - prev_wall).total_seconds())
            if gap > iv_f * _OBSERVATION_GAP_TOLERANCE:
                current.longest_observation_gap_s = max(current.longest_observation_gap_s, gap)
                current.unobserved_s += gap - iv_f
        prev_mono = now
        prev_wall = wall

    slot_range = range(total_slots)
    while slot < total_slots:
        if (now := _finite_monotonic(monotonic)) < (scheduled := slot_time(slot)):
            sleep(scheduled - now)
        if (now := _finite_monotonic(monotonic)) >= deadline:
            break
        slot = max(slot, bisect.bisect_right(slot_range, now, lo=slot, key=slot_time) - 1)
        record_boundary(now, _as_utc(wall_clock(), "wall clock returned a non-datetime value"))
        _poll_once(current, observe)
        if on_tick is not None:
            on_tick(current.attempts - 1, current)
        slot += 1
    if (remaining := deadline - _finite_monotonic(monotonic)) > 0:
        sleep(remaining)
    record_boundary(_finite_monotonic(monotonic), _as_utc(wall_clock(), "wall clock returned a non-datetime value"))
    return current


def _valid_sha(value: str | None) -> bool:
    return value is not None and _SHA_RE.fullmatch(value) is not None


def _input_reason_counts(inputs: SoakRunInputs) -> dict[str, int]:
    is_opaque = _contract().is_opaque_id
    res = {item.identity.provider.resource_class for item in inputs.expected_executions}
    bad_cfg = (
        not is_opaque(inputs.config_sha256) or inputs.config_file_count <= 0 or not inputs.config_snapshot_materialized
    )
    checks = (
        (not _valid_sha(inputs.candidate_sha), "candidate_identity_missing"),
        (not _valid_sha(inputs.source_sha), "source_identity_missing"),
        (bad_cfg, "configuration_snapshot_missing"),
        (not is_opaque(inputs.proof_id), "invalid_proof_identity"),
        (not inputs.expected_executions, "expected_execution_missing"),
        ("cpu" not in res, "p8_cpu_mix_missing"),
        ("tpu" not in res, "p8_tpu_mix_missing"),
        *((getattr(inputs, s[0]) is None, s[3]) for s in _RESOURCE_SPECS),
    )
    return {code: 1 for bad, code in checks if bad}


def _add_reason(mapping: dict[str, int], code: str, count: int = 1) -> None:
    safe_code = code if code in REASON_CODES else "internal_preflight_error"
    mapping[safe_code] = mapping.get(safe_code, 0) + max(1, count)


def build_soak_receipt(
    state: SoakState,
    inputs: SoakRunInputs,
    *,
    started_at: datetime,
    ended_at: datetime,
    actual_duration_s: object,
    status: str,
    config_unchanged: bool | None = None,
    extra_reasons: tp.Iterable[str] = (),
    extra_reason_codes: tp.Iterable[str] = (),
) -> dict[str, object]:
    """Build a deterministic soak receipt containing closed reason codes and opaque IDs only."""
    del config_unchanged, extra_reasons
    _check(status in {"not_started", "running", "completed", "interrupted"}, "unsupported soak status")
    sc = _contract()
    numeric_invalid = False
    shortfall_exceeded = False
    try:
        _, act_n, act_d = _parse_ratio(
            actual_duration_s, name="actual_duration_s", maximum=MAX_SOAK_DURATION_S, allow_zero=True
        )
        _, req_n, req_d = _parse_ratio(
            inputs.requested_duration_decimal, name="requested_duration_s", maximum=MAX_SOAK_DURATION_S
        )
        actual = _rational_float(act_n, act_d, name="actual_duration_s", exact=True)
        sf_n = max(0, req_n * act_d - act_n * req_d)
        sf_d = req_d * act_d
        shortfall = _rational_float(sf_n, sf_d, name="duration_shortfall_s", exact=True)
        shortfall_exceeded = sf_n * 1_000_000_000 > sf_d
    except ValueError:
        actual = 0.0
        shortfall = inputs.requested_duration_s
        numeric_invalid = True

    report = state.report(inputs.availability_policy)
    artifact: tp.Any = report["artifact"]
    p8: tp.Any = report["p8_evidence"]
    exp_proof: str | None = inputs.proof_id if sc.is_opaque_id(inputs.proof_id) else None
    exp_manifest = inputs.participant_manifest_sha256
    observed = {i for i, n in state.coverage_exercised.items() if n > 0}
    missing_exec = (
        [
            k.as_dict()
            for item in inputs.expected_executions
            if (k := sc.ParticipantExecutionIdentity(item.participant.opaque_id(exp_proof), item.identity))
            not in observed
        ]
        if exp_proof is not None
        else []
    )

    failures: dict[str, int] = {}
    inconclusive = _input_reason_counts(inputs)

    def req(cond: object, code: str, count: int = 1, *, fail: bool = False) -> None:
        if cond:
            _add_reason(failures if fail else inconclusive, code, count)

    s_map = {"not_started": "run_not_started", "running": "run_still_running", "interrupted": "run_interrupted"}
    status_code = s_map.get(status)
    cov_ids_ok = state.coverage_proof_ids == {exp_proof} and state.coverage_manifest_ids == {exp_manifest}
    cov_ok = bool(exp_proof and exp_manifest and cov_ids_ok)
    req_obs = inputs.requested_observations
    net_g = artifact["net_growth_bytes"]
    max_art = inputs.max_artifact_net_growth_bytes
    done = status == "completed"
    inv_cnt = p8["final_provider_inventory_count"]
    clean = p8["cleanup_complete"]
    p8_ok = state.p8_evidence_observations == state.ticks and state.ticks > 0

    req(state.longest_observation_gap_s > 0, "observation_gap")
    req(state.confirmed, "persistent_invariant_violation", len(state.confirmed), fail=True)
    req(state.longitudinal_findings, "longitudinal_invariant_violation", len(state.longitudinal_findings), fail=True)
    req(status_code, status_code or "")
    req(numeric_invalid, "duration_evidence_invalid")
    req(not numeric_invalid and shortfall_exceeded, "duration_shortfall")
    req(state.attempts < req_obs, "observation_slot_shortfall", req_obs - state.attempts)
    req(state.ticks == 0, "no_successful_observation")
    req(report["availability_within_policy"] is not True, "availability_budget_exceeded")
    req(state.non_transient_failures, "non_transient_observation_error", state.non_transient_failures)
    req(state.coverage_observations < state.ticks, "coverage_missing", state.ticks - state.coverage_observations)
    req(not cov_ok, "coverage_binding_mismatch")
    req(missing_exec, "expected_execution_not_exercised", len(missing_exec))
    req(report["evidence_truncated"] is True, "evidence_truncated")
    req(state.coverage_counter_regressions, "coverage_counter_regression", state.coverage_counter_regressions)
    req(state.coverage_duplicates_deduplicated, "coverage_duplicate", state.coverage_duplicates_deduplicated)
    req(state.coverage_unclassified, "coverage_unclassified")
    req(artifact["creation_exercised"] is not True, "artifact_creation_missing")
    req(artifact["collection_exercised"] is not True, "artifact_collection_missing")
    req(max_art is not None and isinstance(net_g, int) and net_g > max_art, "artifact_net_growth_exceeded", fail=True)
    req(not p8_ok, "p8_evidence_missing", max(1, state.ticks - state.p8_evidence_observations))
    req(exp_proof is None or state.p8_evidence_proof_ids != {exp_proof}, "p8_evidence_binding_mismatch")
    for bound_name, fname, prefix, _ in _RESOURCE_SPECS:
        if fname is not None:
            val = p8[fname]
            bound = getattr(inputs, bound_name)
            req(val is None, f"{prefix}_evidence_missing")
            req(val is not None and bound is not None and val > bound, f"{prefix}_exceeded", fail=True)
    req(p8["spend_reconciled"] is None, "spend_reconciliation_evidence_missing")
    req(p8["spend_reconciled"] is False, "spend_unreconciled", fail=True)
    req(inv_cnt is None, "provider_inventory_evidence_missing")
    req(inv_cnt is not None and done and inv_cnt != 0, "provider_inventory_not_empty", fail=True)
    req(clean is None, "cleanup_evidence_missing")
    req(clean is not None and done and clean is not True, "cleanup_incomplete", fail=True)

    for idx, code in enumerate(extra_reason_codes):
        if idx >= MAX_RECEIPT_REASONS:
            _add_reason(inconclusive, "reason_collection_truncated")
            break
        _add_reason(inconclusive, code)
    if len(failures) + len(inconclusive) > MAX_RECEIPT_REASONS:
        keep = set(sorted({*failures, *inconclusive})[: MAX_RECEIPT_REASONS - 1])
        failures = {k: v for k, v in failures.items() if k in keep}
        inconclusive = {k: v for k, v in inconclusive.items() if k in keep}
        _add_reason(inconclusive, "reason_collection_truncated")

    v_cand = inputs.candidate_sha if _valid_sha(inputs.candidate_sha) else None
    v_src = inputs.source_sha if _valid_sha(inputs.source_sha) else None
    v_cfg = inputs.config_sha256 if sc.is_opaque_id(inputs.config_sha256) else None
    expected = inputs.expected_execution_report()
    cfg_doc = {
        "sha256": v_cfg,
        "file_count": inputs.config_file_count if v_cfg else 0,
        "frozen_content_addressed_snapshot": inputs.config_snapshot_materialized and v_cfg is not None,
        "execution_binding_key": "workload_metadata",
    }
    obs_counts = {"requested": req_obs, **{k: getattr(state, a) for k, a in _OBS_COUNT_MAP}}
    env_doc = _receipt_envelope(status, failures, inconclusive, proof_id=exp_proof, cand=v_cand, src=v_src, cfg=v_cfg)
    doc: dict[str, object] = {**report, **env_doc, "participant_manifest_sha256": exp_manifest}
    doc |= {"candidate": {"sha": v_cand, "source_sha": v_src}, "configuration": cfg_doc}
    started_ts, ended_ts = (
        _as_utc(dt, "receipt timestamps must be datetime values").isoformat().replace("+00:00", "Z")
        for dt in (started_at, ended_at)
    )
    doc |= {"started_at": started_ts, "ended_at": ended_ts}
    doc |= {"requested_duration_s": inputs.requested_duration_s, "actual_duration_s": actual}
    doc |= {"duration_shortfall_s": shortfall, "observation_counts": obs_counts}
    doc |= {"duration": {"requested_s": inputs.requested_duration_s, "actual_s": actual, "shortfall_s": shortfall}}
    doc |= {"longitudinal_findings": [dict(i) for i in tp.cast(list[dict[str, object]], report["over_time"])]}
    doc |= {"expected_executions": expected, "missing_expected_executions": missing_exec}
    doc |= {"identity_requirements_met": bool(expected) and not missing_exec, "resource_evidence": dict(p8)}
    doc |= {"resource_bounds": {name: getattr(inputs, name) for name in _BOUND_FIELDS}}
    return doc | {"execution_evidence_scope": "durable_control_plane_state", "hardware_attested": False}


def _receipt_envelope(
    status: str,
    failures: dict[str, int],
    inconclusive: dict[str, int],
    *,
    proof_id: str | None = None,
    cand: str | None = None,
    src: str | None = None,
    cfg: str | None = None,
) -> dict[str, object]:
    verdict = "fail" if failures else ("inconclusive" if inconclusive else "pass")
    reasons = sorted({*failures, *inconclusive})
    doc: dict[str, object] = {"schema_id": RECEIPT_SCHEMA_ID, "schema_version": RECEIPT_SCHEMA_VERSION, "status": status}
    doc |= {"run_proof_id": proof_id, "candidate_sha": cand, "source_sha": src, "config_hash": cfg}
    doc |= {"reason_counts": {code: failures.get(code, inconclusive.get(code, 0)) for code in reasons}}
    doc |= {"failure_reason_codes": sorted(failures), "inconclusive_reason_codes": sorted(inconclusive)}
    return doc | {
        "reasons": reasons,
        "verdict": verdict,
        "exit_code": VERDICT_EXIT_CODES[verdict],
        "healthy": verdict == "pass",
    }


def build_preflight_receipt(reason_codes: tp.Iterable[str]) -> dict[str, object]:
    """Return the minimal closed receipt used before full inputs can exist."""
    counts: dict[str, int] = {}
    for code in reason_codes:
        _add_reason(counts, code)
    if not counts:
        _add_reason(counts, "internal_preflight_error")
    return _receipt_envelope("not_started", {}, counts)


def _persist(output: Path | None, receipt: tp.Mapping[str, object]) -> None:
    if output is not None:
        sys.modules[__name__].write_receipt_atomic(output, receipt)


def execute_soak(
    observe: tp.Callable[[], dict[str, object]],
    *,
    inputs: SoakRunInputs,
    output: Path | None,
    sleep: tp.Callable[[float], None] = time.sleep,
    monotonic: tp.Callable[[], float] = time.monotonic,
    now: tp.Callable[[], datetime] | None = None,
    config_is_unchanged: tp.Callable[[], bool] | None = None,
    on_tick: tp.Callable[[int, SoakState], None] | None = None,
    preflight_reasons: tp.Iterable[str] = (),
    preflight_reason_codes: tp.Iterable[str] = (),
) -> dict[str, object]:
    """Run, checkpoint, and finalize a soak without polling mutable config endpoints."""
    del config_is_unchanged, preflight_reasons
    wall_clock = now or (lambda: datetime.now(UTC))
    state = SoakState()
    closed_preflight = list(preflight_reason_codes)

    def save(doc: dict[str, object]) -> dict[str, object]:
        _persist(output, doc)
        return doc

    def rerr(err: BaseException) -> str:
        return "runner_filesystem_error" if _exception_category(err) == "filesystem" else "runner_internal_error"

    try:
        started_at = _as_utc(wall_clock(), "wall clock returned a non-datetime value")
        started_mono = _finite_monotonic(monotonic)
    except Exception as err:
        return save(build_preflight_receipt([*closed_preflight, rerr(err)]))

    def receipt(status: str, *, codes: tp.Iterable[str] = ()) -> dict[str, object]:
        try:
            ended = _as_utc(wall_clock(), "wall clock returned a non-datetime value")
        except Exception:
            ended = started_at
        try:
            elapsed = max(_finite_monotonic(monotonic) - started_mono, (ended - started_at).total_seconds())
        except Exception:
            elapsed = float("nan")
        extra = (*closed_preflight, *codes)
        rc_kw: dict[str, tp.Any] = {"started_at": started_at, "ended_at": ended, "actual_duration_s": elapsed}
        return build_soak_receipt(state, inputs, **rc_kw, status=status, extra_reason_codes=extra)

    if closed_preflight or _input_reason_counts(inputs):
        return save(receipt("not_started"))
    _persist(output, receipt("running"))

    def checkpoint(tick: int, current: SoakState) -> None:
        _persist(output, receipt("running"))
        if on_tick is not None:
            on_tick(tick, current)

    status = "completed"
    run_codes = []
    with _terminate_as_interrupt():
        try:
            dk: dict[str, tp.Any] = {
                "duration_s": inputs.requested_duration_decimal,
                "interval_s": inputs.interval_decimal,
            }
            dk |= {"sleep": sleep, "monotonic": monotonic, "wall_clock": wall_clock, "on_tick": checkpoint}
            run_soak_for_duration(observe, **dk, state=state)
        except KeyboardInterrupt:
            status = "interrupted"
        except Exception as err:
            status = "interrupted"
            run_codes.append(rerr(err))
    return save(receipt(status, codes=run_codes))


@contextlib.contextmanager
def _terminate_as_interrupt() -> tp.Iterator[None]:
    """Route SIGTERM into KeyboardInterrupt on the main thread and restore the prior handler."""
    import signal as _signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise_interrupt(_num: int, _frame: object) -> None:
        raise KeyboardInterrupt

    try:
        previous = _signal.signal(_signal.SIGTERM, _raise_interrupt)
    except (ValueError, OSError):
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(ValueError, OSError):
            _signal.signal(_signal.SIGTERM, previous)


def _parse_expected_execution_spec(value: str) -> ExpectedExecution:
    sc = _contract()
    _check(isinstance(value, str) and len(value) <= 1_024, "expected execution identity is too long")
    parts = tuple(p.strip() for p in value.split(","))
    _check(
        len(parts) == 12 and parts[4].lower() in {"true", "false"}, "expected execution must have twelve fixed fields"
    )
    enum_names = (
        "SAFE_EXECUTION_KINDS SAFE_COORDINATION_KINDS SAFE_EXECUTORS SAFE_CAPACITY_BACKENDS "
        "SAFE_EXECUTORS SAFE_PROVIDERS SAFE_RESOURCE_CLASSES SAFE_CAPACITY_CLASSES"
    ).split()
    vals = []
    for raw, attr in zip((parts[3], *parts[5:]), enum_names, strict=True):
        allowed = getattr(sc, attr)
        parsed = {item.replace("_", "-"): item for item in allowed if item != "other"}.get(raw.lower().replace("_", "-"))
        _check(parsed is not None, "identity contains a value outside the safe enum")
        vals.append(parsed)
    exe, coord, req_ex, cap_be, ex, prov, res_cls, cap_cls = vals
    return sc.ExpectedExecution(
        sc.ParticipantBinding(*parts[:3]),
        sc.ExecutionIdentity(
            sc.CapabilityIdentity(exe, parts[4].lower() == "true", coord, req_ex),
            sc.BackendIdentity(cap_be, ex),
            sc.ProviderIdentity(prov, res_cls, cap_cls),
        ),
    )


def _write_and_emit_preflight(output: Path | None, codes: tp.Iterable[str]) -> tp.NoReturn:
    receipt = build_preflight_receipt(codes)
    _persist(output, receipt)
    emit_json(tp.cast(tp.Any, receipt))
    raise SystemExit(2)


_SOAK_META = (
    "WORKLOAD,LEASE,CELL,EXECUTION,BOOL,COORDINATION,REQUIRED_EXECUTOR,"
    "CAPACITY_BACKEND,EXECUTOR,PROVIDER,RESOURCE_CLASS,CAPACITY_CLASS"
)
_CFG_H = "Config bytes to freeze; repeat for the complete execution snapshot."
_SNAP_H = "Directory in which to materialize the frozen content-addressed snapshot."
_EXP_H = "Exact participant and required joint identity; repeat for the P8 mix."


@click.command("soak")
@_opt("--hours", type=str, default="48", show_default=True, help="Finite decimal hours to watch.")
@_opt("--interval-s", type=str, default="60", show_default=True, help="Finite decimal seconds between slots.")
@_opt("--output", type=click.Path(dir_okay=False, path_type=Path), help="Atomically write the receipt as JSON.")
@_opt("--candidate-sha", envvar="EYVAN_CANDIDATE_SHA", help="Full immutable release-candidate SHA.")
@_opt("--source-sha", envvar="EYVAN_SOURCE_SHA", help="Full immutable source commit SHA.")
@_opt("--proof-id", envvar="EYVAN_SOAK_PROOF_ID", help="Opaque sha256 proof/run identifier.")
@_opt("--config", "configs", type=_path_opt, multiple=True, help=_CFG_H)
@_opt("--config-snapshot-dir", type=_path_opt, help=_SNAP_H)
@_opt("--expect-execution", "expected_execution_specs", multiple=True, metavar=_SOAK_META, help=_EXP_H)
@_opt("--max-rss-growth-bytes", type=str, help="Required bounded RSS peak growth.")
@_opt("--max-fd-growth", type=str, help="Required bounded file-descriptor growth.")
@_opt("--max-database-growth-bytes", type=str, help="Required bounded database growth.")
@_opt("--max-artifact-net-growth-bytes", type=str, help="Required bounded final artifact net growth.")
@_opt("--max-failed-observations", type=str, default="0", show_default=True)
@_opt("--max-consecutive-failed-observations", type=str, default="0", show_default=True)
@click.pass_obj
def soak(session: CliSession, **kw: tp.Any) -> None:
    """Observe the host-side P8 boundary and emit pass/fail/inconclusive JSON."""
    sc = _contract()
    preflight = []
    output = kw["output"]
    configs = kw["configs"]
    snap_dir = kw["config_snapshot_dir"]
    proof_id = kw["proof_id"]
    try:
        ctx = decimal.Context(
            prec=MAX_DECIMAL_DIGITS + 10, Emax=MAX_DECIMAL_ABS_EXPONENT + 10, Emin=-(MAX_DECIMAL_ABS_EXPONENT + 10)
        )
        with decimal.localcontext(ctx):
            dur_raw = (_parse_ratio(kw["hours"], name="hours", maximum=MAX_SOAK_HOURS)[0] * 3600).normalize()
        dur_dec, iv_dec, _, _, _, iv_num, iv_den = _parse_grid(dur_raw, kw["interval_s"])
        obs_per_hour = max(1, (3600 * iv_den) // iv_num)

        def bound(key: str, *, allow_none: bool = False) -> tp.Any:
            return _require_bounded_int(kw[key], name=key, allow_none=allow_none, allow_str=True)

        policy = AvailabilityPolicy(bound("max_failed_observations"), bound("max_consecutive_failed_observations"))
        bounds = {n: bound(n, allow_none=True) for n in _BOUND_FIELDS}
    except (ArithmeticError, ValueError):
        _write_and_emit_preflight(output, ("invalid_numeric_input",))

    if output is not None:
        try:
            out_id = output.resolve()
            if any(path.resolve() == out_id for path in configs):
                _write_and_emit_preflight(output, ("invalid_output_input_alias",))
        except OSError:
            preflight.append("invalid_configuration_input")

    capture = None
    materialized = False
    if configs:
        try:
            capture = ConfigCapture.capture(configs)
            if snap_dir is not None:
                capture.materialize(snap_dir)
                materialized = True
        except Exception:
            preflight.append("invalid_configuration_input")
    else:
        preflight.append("configuration_snapshot_missing")
    if snap_dir is None:
        preflight.append("configuration_snapshot_missing")
    if not sc.is_opaque_id(proof_id):
        preflight.append("invalid_proof_identity")

    expected = []
    bad_exec = False
    for spec in kw["expected_execution_specs"]:
        try:
            expected.append(_parse_expected_execution_spec(spec))
        except ValueError:
            bad_exec = True
    if bad_exec or len(expected) > sc.MAX_PARTICIPANTS or len(expected) != len({e.participant for e in expected}):
        preflight.append("invalid_expected_execution_input")
    if preflight and capture is None:
        _write_and_emit_preflight(output, preflight)

    try:
        ck: dict[str, tp.Any] = {
            "candidate_sha": kw["candidate_sha"],
            "source_sha": kw["source_sha"],
            "proof_id": proof_id,
        }
        ck |= {
            "config_sha256": None if capture is None else capture.combined_sha256,
            "config_snapshot_materialized": materialized,
        }
        ck |= {"config_file_count": 0 if capture is None else capture.file_count, "requested_duration_s": dur_dec}
        inputs = SoakRunInputs.capture(
            **ck, interval_s=iv_dec, expected_executions=expected, availability_policy=policy, **bounds
        )
    except (TypeError, ValueError, OverflowError):
        _write_and_emit_preflight(output, (*preflight, "internal_preflight_error"))

    def observe() -> dict[str, object]:
        payload = session.client.request(
            "POST", "/api/v1/system/invariants/soak", json=tp.cast(tp.Any, inputs.request_manifest())
        )
        _check(isinstance(payload, dict), "the scoped invariants route returned an unexpected document")
        return dict(tp.cast(dict[str, object], payload))

    def announce(_tick: int, state: SoakState) -> None:
        if state.attempts and state.attempts % obs_per_hour == 0:
            click.echo(
                f"[{state.ticks} successful/{state.attempts} attempted observations] "
                f"{len(state.confirmed)} persistent violation(s), {state.failures} failed",
                err=True,
            )

    receipt = execute_soak(observe, inputs=inputs, output=output, on_tick=announce, preflight_reason_codes=preflight)
    emit_json(tp.cast(tp.Any, receipt))
    if not isinstance(exit_code := receipt.get("exit_code"), int):
        raise RuntimeError("soak receipt omitted its integer exit code")
    raise SystemExit(exit_code)


def register_soak_commands(main: click.Group) -> None:
    """Attach the soak command to the CLI root."""
    main.add_command(soak)


__all__ = (
    "MAX_TRANSIENT_DETAILS",
    "PERSISTENCE_THRESHOLD",
    "REASON_CODES",
    "RECEIPT_SCHEMA_ID",
    "RECEIPT_SCHEMA_VERSION",
    "AvailabilityPolicy",
    "ConfigCapture",
    "SoakRunInputs",
    "SoakState",
    "build_preflight_receipt",
    "build_soak_receipt",
    "execute_soak",
    "observation_slot_count",
    "register_soak_commands",
    "run_soak",
    "run_soak_for_duration",
    "soak",
    "write_receipt_atomic",
)
