# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Machine-decided three-state verdicts (pass/fail/inconclusive) for hardware proofs."""

from __future__ import annotations

import json
import os
import sys
import typing as tp
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import click

from eyvan.sdk.commands.common import emit_json, scoped_params

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession


Verdict = StrEnum("Verdict", "PASS FAIL INCONCLUSIVE")


EXIT_CODES = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}
EXIT_NOT_RUN = 3
_UNFINISHED = frozenset("pending admitted leased dispatching running checkpointing cancelling".split())
_opt = click.option
_arg = click.argument
_existing_file = click.Path(exists=True, dir_okay=False)
_writable_file = click.Path(dir_okay=False, writable=True)
_EVALUATORS: dict[str, tp.Callable[..., ProofResult]] = {}


@dataclass(frozen=True, slots=True)
class Check:
    """One stated criterion and its verdict."""

    name: str
    verdict: Verdict
    detail: str

    def as_dict(self) -> dict[str, object]:
        return {"name": self.name, "verdict": self.verdict.value, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class ProofResult:
    """All checks for one proof and their combined verdict (FAIL > INCONCLUSIVE > PASS)."""

    proof: str
    checks: tuple[Check, ...]

    @property
    def verdict(self) -> Verdict:
        verdicts = {c.verdict for c in self.checks}
        if Verdict.FAIL in verdicts:
            return Verdict.FAIL
        return Verdict.PASS if verdicts == {Verdict.PASS} else Verdict.INCONCLUSIVE

    def as_dict(self) -> dict[str, object]:
        return {"proof": self.proof, "verdict": self.verdict.value, "checks": [c.as_dict() for c in self.checks]}


class _Checks(list[Check]):
    def ok(self, name: str, detail: str) -> None:
        self.append(Check(name, Verdict.PASS, detail))

    def fail(self, name: str, detail: str) -> None:
        self.append(Check(name, Verdict.FAIL, detail))

    def unk(self, name: str, detail: str) -> None:
        self.append(Check(name, Verdict.INCONCLUSIVE, detail))

    def add(self, name: str, passed: object, detail: str, *, bad: Verdict = Verdict.FAIL) -> None:
        self.append(Check(name, Verdict.PASS if passed else bad, detail))

    def result(self, proof_id: str) -> ProofResult:
        return ProofResult(proof_id, tuple(self))


def _single_unk(proof_id: str, name: str, detail: str) -> ProofResult:
    return ProofResult(proof_id, (Check(name, Verdict.INCONCLUSIVE, detail),))


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _decoded_strings(value: object) -> tp.Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _decoded_strings(k)
            yield from _decoded_strings(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _decoded_strings(item)


def evaluate_catalog_authority(
    pools: tp.Sequence[dict], cells: tp.Sequence[dict], *, accelerator_type: str, catalog_hosts: int | None
) -> ProofResult:
    """P1 -- verify pool host counts per slice match the hardware catalog."""
    matching = [p for p in pools if p.get("accelerator_type") == accelerator_type]
    if not matching:
        msg = f"no pool declares accelerator_type {accelerator_type!r}; the fleet never applied"
        return _single_unk("P1", "pool-exists", msg)
    c = _Checks()
    c.ok("pool-exists", f"{len(matching)} pool(s) for {accelerator_type}")
    if catalog_hosts is not None:
        c.ok("catalog-records-hosts", f"catalog says {catalog_hosts} host(s)")
    else:
        msg = f"the catalog has no host count for {accelerator_type}, so it cannot be the authority for one"
        c.unk("catalog-records-hosts", msg)
    pool_ids = {p["id"] for p in matching}
    members = [x for x in cells if x.get("pool_id") in pool_ids and x.get("state") != "deleted"]
    if not members:
        c.unk("cells-exist", "the pool holds no live cell, so no observation was made")
        return c.result("P1")
    c.ok("cells-exist", f"{len(members)} live cell(s)")
    unobserved = [x["id"] for x in members if x.get("observed_tpu_vms") is None]
    unsized = [x["id"] for x in members if not _is_positive_int(x.get("worker_count"))]
    if unobserved:
        msg = f"{len(unobserved)} cell(s) never reported observed_tpu_vms: {', '.join(sorted(unobserved)[:3])}"
        c.unk("hosts-observed", msg)
    elif unsized:
        names = ", ".join(sorted(unsized)[:3])
        c.unk(
            "hosts-observed",
            f"{len(unsized)} cell(s) report no usable worker_count, so hosts per slice cannot be derived: {names}",
        )
    elif catalog_hosts is not None:
        wrong = {
            x["id"]: f"{x['observed_tpu_vms']} VM(s) across {x['worker_count']} slice(s)"
            for x in members
            if x["observed_tpu_vms"] != catalog_hosts * x["worker_count"]
        }
        slices = sum(x["worker_count"] for x in members)
        if not wrong:
            c.ok("hosts-match-catalog", f"every cell reports {catalog_hosts} host(s) per slice across {slices} slice(s)")
        else:
            c.fail("hosts-match-catalog", f"expected {catalog_hosts} host(s) per slice; observed {wrong}")
    return c.result("P1")


def evaluate_spot_preemption(workload: dict, cells: tp.Sequence[dict], pools: tp.Sequence[dict]) -> ProofResult:
    """P5 -- verify a reclaimed Spot slice is charged to the preemption budget, not failures."""
    del cells, pools
    preemptions = int(workload.get("preemption_count", 0))
    losses = int(workload.get("capacity_loss_count", 0))
    if preemptions == 0 and losses == 0:
        msg = "the slice was never reclaimed; nothing about classification was exercised"
        return _single_unk("P5", "preemption-observed", msg)
    c = _Checks()
    c.ok("preemption-observed", f"preemption_count={preemptions}, capacity_loss_count={losses}")
    if preemptions == 0:
        c.fail(
            "charged-to-the-preemption-budget",
            f"capacity_loss_count moved to {losses} and preemption_count stayed at 0, "
            "so the reclamation was charged to the failure budget",
        )
    elif losses:
        c.fail(
            "charged-to-the-preemption-budget",
            f"both budgets moved: preemption_count={preemptions}, capacity_loss_count={losses}",
        )
    else:
        c.ok("charged-to-the-preemption-budget", "only preemption_count moved")
    c.unk(
        "classified-as-preempted",
        "cell inventory does not link a provider classification to this workload's reclamation",
    )
    c.unk("no-stockout-cooldown", "cell inventory does not link cooldown evidence to this workload's reclamation")
    state = workload.get("state")
    if state in {"running", "succeeded"}:
        c.ok("workload-survived", f"workload is {state}")
    elif state == "failed":
        c.fail("workload-survived", "the workload failed rather than retrying on its preemption budget")
    else:
        c.unk("workload-survived", f"workload is {state}, which settles nothing yet")
    return c.result("P5")


def evaluate_warm_window(inside: dict, outside: dict, billing: dict, *, pool_id: str) -> ProofResult:
    """P6 -- verify a warm window holds its floor while active, releases after, and accrues idle cost."""
    during, after = (
        next((e for e in rep.get("pools", []) if e.get("pool_id") == pool_id), None) for rep in (inside, outside)
    )
    if during is None or after is None:
        return _single_unk("P6", "pool-observed", f"pool {pool_id!r} is absent from one of the two warmth reports")
    c = _Checks()
    held = int(during.get("warm_cells", 0))
    floor = int(during.get("floor", 0))
    if during.get("window_active"):
        c.ok("window-was-active", f"floor {during.get('floor')} in force")
    else:
        msg = "the first observation was taken outside the window, so it says nothing about holding one"
        c.unk("window-was-active", msg)
    if floor <= 0:
        c.unk("floor-declared", "the window raised no floor, so nothing was promised")
    else:
        suffix = "" if held >= floor else " while the window was active"
        c.add("floor-held", held >= floor, f"{held} of {floor} cell(s) held{suffix}")
    if after.get("window_active"):
        c.unk("window-closed", "the second observation was still inside the window")
    elif floor <= 0:
        c.unk("floor-released", "no floor was raised, so its release says nothing")
    else:
        af = after.get("floor")
        fell = int(af or 0) < floor
        c.add("floor-released", fell, f"the floor {'fell to' if fell else 'stayed at'} {af} after the window closed")
    idle_s = float(billing.get("idle_seconds", 0))
    idle_cost = float(billing.get("idle_cost", 0))
    unpriced = int(billing.get("unpriced_cells", 0))
    if idle_s <= 0:
        c.unk("idle-cost-accrued", "no idle time was billed, so the warm period was not measured")
    elif idle_cost > 0:
        detail = f"{idle_s:.0f}s idle, {idle_cost:.4f} accrued"
        c.ok("idle-cost-accrued", detail if not unpriced else f"{detail} ({unpriced} released cell(s) unpriced)")
    elif unpriced:
        msg = (
            f"{unpriced} cell(s) carry no price and nothing accrued, "
            "so cost cannot distinguish a free pool from an unpriced one"
        )
        c.unk("idle-cost-accrued", msg)
    else:
        c.fail("idle-cost-accrued", f"{idle_s:.0f}s idle on a priced pool accrued no cost")
    return c.result("P6")


def evaluate_secret_delivery(events: tp.Sequence[dict], workload: dict, logs: str, *, secret_value: str) -> ProofResult:
    """P4 -- verify a secret is issued once per attempt, read once per mount, and recorded nowhere."""
    if not secret_value:
        return _single_unk("P4", "value-known", "no secret value was supplied, so absence cannot be checked")
    issued = [e.get("payload") or {} for e in events if e.get("action") == "secret.issued"]
    read = [e.get("payload") or {} for e in events if e.get("action") == "secret.read"]
    if not issued and not read:
        return _single_unk("P4", "secret-was-used", "the ledger shows no secret event; the mount was never exercised")
    issuances = Counter((p.get("attempt"), p.get("generation")) for p in issued)
    expected = {
        (p.get("attempt"), p.get("generation"), m)
        for p in issued
        for m in tp.cast(tp.Iterable[tp.Any], p.get("names") if p.get("names") is not None else (None,))
    }
    redemptions = Counter((p.get("attempt"), p.get("generation"), p.get("name")) for p in read)
    c = _Checks()
    repeated = sorted(str(k[0]) for k, n in issuances.items() if n != 1)
    if not issued:
        c.fail("one-issuance", "expected exactly one secret.issued per attempt; found none")
    elif repeated:
        c.fail(
            "one-issuance", f"expected exactly one secret.issued per attempt; attempt(s) {', '.join(repeated)} had more"
        )
    else:
        c.ok("one-issuance", f"exactly one secret.issued in each of {len(issuances)} attempt(s)")
    dups = sorted(str(k[0]) for k, n in redemptions.items() if n != 1)
    missing = expected - redemptions.keys()
    if dups:
        c.fail("one-read", f"expected exactly one secret.read per mount; attempt(s) {', '.join(dups)} had more")
    elif missing:
        detail = f"{len(missing)} issued mount(s) have no secret.read in their attempt and generation"
        (c.unk if workload.get("state") in _UNFINISHED else c.fail)("one-read", detail)
    elif read and expected:
        c.ok("one-read", f"exactly one secret.read per mount in each of {len(issuances)} attempt(s)")
    else:
        c.fail("one-read", "expected exactly one secret.read per issued mount; found none")
    orphans = redemptions.keys() - expected
    if not orphans:
        c.ok("read-matches-an-issuance", "every read matches an issued mount, attempt and generation")
    else:
        msg = f"{len(orphans)} read(s) with no issuance for that mount, attempt and generation"
        c.fail("read-matches-an-issuance", msg)
    read_attempts = {p.get("attempt") for p in read}
    if len(read_attempts) > 1 and not missing and not orphans and not dups:
        c.ok("redelivered", f"the value was issued and read afresh in {len(read_attempts)} attempts")
    sources = (
        ("the workload log", secret_value in logs),
        ("the workload record", any(secret_value in v for v in _decoded_strings(workload))),
        ("an audit payload", any(secret_value in v for v in _decoded_strings(list(events)))),
    )
    if leaks := [lbl for lbl, hit in sources if hit]:
        c.fail("value-never-recorded", f"the secret value appears in {', '.join(leaks)}")
    else:
        suppressed = (
            "the value appears in no record or audit payload; the plane serves no log output for a "
            "secret-bearing workload, so the log half holds by suppression rather than by inspection"
        )
        plain = "the value appears in no log, record or audit payload"
        c.ok("value-never-recorded", suppressed if (workload.get("spec") or {}).get("secret_mounts") else plain)
    return c.result("P4")


def evaluate_kubernetes_preconditions(observations: tp.Mapping[str, str | None]) -> ProofResult:
    """P7 -- verify Kueue queue safety checks allow safe queues and refuse unsafe/missing ones."""
    c = _Checks()
    for case, want, why in (
        ("no-queue", None, "a pool naming no queue has nothing to verify"),
        ("safe-queue", None, "preemption Never/Never cannot evict Eyvan's work"),
        ("unsafe-queue", "configuration", "preemption that could evict must be refused"),
        ("missing-queue", "configuration", "a queue that does not exist suspends every Job forever"),
    ):
        if case not in observations:
            c.unk(case, f"the run did not exercise this case ({why})")
        else:
            got = observations[case]
            ok = got == want
            ok_msg = "allowed" if want is None else f"refused with {want!r}"
            bad_msg = f"refused with {got!r}; {why}" if want is None else f"allowed; {why}"
            c.add(case, ok, ok_msg if ok else bad_msg)
    return c.result("P7")


def evaluate_control_plane_ran_it(workload: dict, cells: tp.Sequence[dict]) -> ProofResult:
    """P9 -- verify Eyvan scheduled the workload onto a fleet cell rather than a manual run."""
    if (state := workload.get("state")) != "succeeded":
        return _single_unk(
            "P9", "workload-succeeded", f"workload is {state!r}, so nothing can be concluded about how it was placed"
        )
    c = _Checks()
    c.ok("workload-succeeded", f"workload {workload.get('id')!r} reached succeeded")
    pool_id = (workload.get("required_labels") or {}).get("eyvan_pool")
    if not pool_id:
        c.fail("bound-to-a-pool", "the workload carries no eyvan_pool label; it was not placed by a fleet")
        c.unk("ran-on-a-fleet-cell", "no pool to attribute cells to")
    else:
        c.ok("bound-to-a-pool", f"placement was bound to pool {pool_id!r}")
        carried = [x for x in cells if x.get("pool_id") == pool_id]
        if carried:
            c.ok("ran-on-a-fleet-cell", f"{len(carried)} cell(s) in {pool_id!r} carried the workload")
        else:
            msg = f"no cell belongs to {pool_id!r}; the work did not run on capacity this plane created"
            c.fail("ran-on-a-fleet-cell", msg)
    workers = workload.get("worker_count")
    if _is_positive_int(workers):
        c.ok("worker-count-observed", f"the plane dispatched {workers} worker(s)")
    else:
        c.unk("worker-count-observed", "the workload records no worker count")
    return c.result("P9")


def evaluate_in_job_submission(
    parent: dict,
    children: tp.Sequence[dict],
    *,
    expected_children: int,
    late_submit_status: int | None,
    ceiling_status: int | None,
) -> ProofResult:
    """P3 -- verify in-job child submissions inherit owner/scope and enforce lifecycle limits."""
    if not children:
        msg = "the parent submitted no children; nothing about the capability was used"
        return _single_unk("P3", "children-created", msg)
    c = _Checks()
    if len(children) == expected_children:
        c.ok("children-created", f"{len(children)} child(ren) accepted")
    else:
        c.fail("children-created", f"expected {expected_children}, found {len(children)}")
    owner = parent.get("created_by")
    synthetic = [x["id"] for x in children if x.get("created_by") != owner]
    if not synthetic:
        c.ok("children-carry-the-owner", f"every child is attributed to {owner!r}")
    else:
        msg = f"{len(synthetic)} child(ren) not attributed to {owner!r}: {', '.join(sorted(synthetic)[:3])}"
        c.fail("children-carry-the-owner", msg)
    orphans = [x["id"] for x in children if x.get("parent_workload_id") != parent.get("id")]
    scope = {(x.get("org_id"), x.get("project_id")) for x in children}
    if orphans:
        c.fail("children-are-parented", f"{len(orphans)} child(ren) name a different parent")
    elif scope == {(parent.get("org_id"), parent.get("project_id"))}:
        c.ok("children-are-parented", "every child is parented and in the parent's scope")
    else:
        c.fail("children-are-parented", f"children landed in {sorted(scope)}, not the parent's scope")
    if late_submit_status is None:
        c.unk("capability-expires-with-the-parent", "reuse after termination was not attempted")
    elif late_submit_status == 409:
        c.ok("capability-expires-with-the-parent", "refused with 409 once the parent was terminal")
    else:
        msg = f"a terminated parent still accepted a child (HTTP {late_submit_status})"
        c.fail("capability-expires-with-the-parent", msg)
    if ceiling_status is None:
        from eyvan.server.service.subjobs import MAX_LIVE_CHILDREN

        msg = f"the live-children ceiling was not reached; it takes {MAX_LIVE_CHILDREN} concurrent children"
        c.unk("width-ceiling", msg)
    elif ceiling_status == 409:
        c.ok("width-ceiling", "the ceiling refused with 409")
    else:
        c.fail("width-ceiling", f"the ceiling did not refuse (HTTP {ceiling_status})")
    return c.result("P3")


def evaluate_structured_logs(page: dict, *, expected_ranks: int) -> ProofResult:
    """P2 -- verify per-rank structured log metadata and in-place reporting of lost ranks."""
    records = page.get("records") or []
    if page.get("unavailable") and not records:
        return _single_unk(
            "P2", "structured-records", f"the backend returned no structured page: {str(page.get('detail'))[:120]}"
        )
    if not records:
        return _single_unk("P2", "structured-records", "the page was empty; nothing was attributed")
    c = _Checks()
    c.ok("structured-records", f"{len(records)} record(s)")
    for name, valid, detail in (
        ("records-carry-a-timestamp", lambda r: _instant(r.get("timestamp")) is not None, "usable timestamps"),
        ("records-carry-a-stream", lambda r: r.get("stream") in {"stdout", "stderr"}, "stdout/stderr attribution"),
        ("records-are-resumable", lambda r: isinstance(r.get("cursor"), str) and bool(r["cursor"]), "backend cursors"),
    ):
        missing = [r for r in records if not valid(r)]
        if not missing:
            c.ok(name, f"all {len(records)} records preserve {detail}")
        else:
            ranks = ", ".join(sorted({str(r.get("rank")) for r in missing}))
            c.fail(name, f"{len(missing)} record(s) on rank(s) {ranks} lack {detail}")
    truncated = page.get("truncated_ranks") or []
    seen = {r.get("rank") for r in records} | set(truncated)
    if expected_ranks <= 1:
        msg = "a single-host run cannot show attribution; the failure mode needs at least two ranks"
        c.unk("per-rank-attribution", msg)
        c.unk("unreachable-rank-reported-in-place", "no second rank to lose")
    else:
        if len(seen) >= expected_ranks:
            c.ok("per-rank-attribution", f"{len(seen)} rank(s) accounted for")
        else:
            c.fail("per-rank-attribution", f"only {len(seen)} of {expected_ranks} rank(s) appear anywhere in the page")
        if truncated:
            c.ok("unreachable-rank-reported-in-place", f"rank(s) {sorted(truncated)} reported unavailable")
        else:
            msg = "no rank was unreachable during this run, so the reporting path was not exercised"
            c.unk("unreachable-rank-reported-in-place", msg)
    return c.result("P2")


class _ProofGroup(click.Group):
    """Click group that maps CLI usage errors to ``EXIT_NOT_RUN`` instead of INCONCLUSIVE (2)."""

    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except click.UsageError as error:
            error.show()
            raise SystemExit(EXIT_NOT_RUN) from error


@click.group("proof", cls=_ProofGroup)
def proof() -> None:
    """Decide a hardware proof's stated criterion against the live plane.

    Every criterion in ``docs/proofs.md`` is evaluated here rather than read off
    a screen at the end of a spend. Exits 0 on pass, 1 on failure, 2 when the
    run did not exercise the behaviour -- because "nothing contradicted it" is
    not evidence, and it is the answer most likely to be mistaken for one -- and
    3 when the proof was refused before it ran and so has no verdict.

    ``--receipt`` writes what a later reader needs to tell whether the run
    qualifies the build in front of them: the verdict, the digest of the
    criterion that decided it, the builds of the client and the plane, and the
    dimensions the run left unestablished. ``eyvan proof verify`` reads one back.
    """


def _refuse(message: str) -> tp.NoReturn:
    click.echo(f"eyvan proof: {message}", err=True)
    raise SystemExit(EXIT_NOT_RUN)


@dataclass
class _ProofRun:
    """Invocation context capturing observations, evidence redaction, and immutable receipt output."""

    proof: str
    evaluator: tp.Callable[..., ProofResult]
    session: CliSession | None = None
    receipt: str | None = None
    evidence: str | None = None
    secrets: tuple[str, ...] = ()
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    observations: dict[str, object] = field(default_factory=dict)

    def seen(self, name: str, value: tp.Any) -> tp.Any:
        self.observations[name] = value
        return value

    def get(self, path: str, name: str, *, params: dict[str, tp.Any] | None = None, text: bool = False) -> tp.Any:
        assert self.session is not None
        if text:
            return self.seen(name, self.session.client.request_text("GET", path))
        kw = {"params": params} if params is not None else {}
        return self.seen(name, self.session.client.request("GET", path, **kw))

    def finish(self, fetch: tp.Callable[[], ProofResult]) -> None:
        _emit(_gather(self.proof, fetch), self)

    def preflight(self) -> None:
        """Refuse conflicting, preexisting, or unwritable output paths before polling."""
        if self.receipt and self.evidence and Path(self.receipt).resolve() == Path(self.evidence).resolve():
            _refuse("receipt and evidence paths must be distinct; raw observations must be retained separately")
        for label, path in (("receipt", self.receipt), ("evidence", self.evidence)):
            if path is None:
                continue
            target = Path(path)
            if target.exists():
                _refuse(f"{label} path {path} already exists; a receipt is written once, never over another run")
            if not target.parent.is_dir():
                _refuse(f"{label} path {path} is not writable: {target.parent} is not a directory")

    def _get_dict(self, method: str, path: str) -> tuple[dict[str, tp.Any] | None, str]:
        if self.session is None:
            return None, "this proof does not poll a control plane"
        try:
            doc = self.session.client.request(method, path)
        except click.ClickException as err:
            return None, f"the plane did not report a build: {err.message}"
        except OSError as err:
            return None, f"the plane could not be reached for its build: {err}"
        return (doc, "") if isinstance(doc, dict) else (None, "the plane returned a malformed build document")

    def _write_evidence(self) -> dict[str, object] | None:
        if self.evidence is None or not self.observations:
            return None
        from eyvan.sdk.commands.receipts import file_evidence
        from eyvan.secrets import redact_secret_material

        def redact(val: object) -> object:
            if isinstance(val, dict):
                return {redact_secret_material(str(k), secrets=self.secrets): redact(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [redact(v) for v in val]
            if val is None or isinstance(val, (bool, int, float)):
                return val
            return redact_secret_material(str(val), secrets=self.secrets)

        with os.fdopen(os.open(self.evidence, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as h:
            h.write(json.dumps(redact(self.observations), indent=2, sort_keys=True, ensure_ascii=False))
        return file_evidence(self.evidence)

    def record(self, result: ProofResult) -> None:
        """Write retained evidence and immutable receipt when requested."""
        evidence = self._write_evidence()
        if self.receipt is None:
            return
        from eyvan.sdk.commands.receipts import build_proof_receipt, criterion_identity, write_receipt_atomic

        plane_build, plane_detail = self._get_dict("GET", "/api/v1/build")
        rk: dict[str, tp.Any] = {
            "proof": result.proof,
            "verdict": result.verdict.value,
            "exit_status": EXIT_CODES[result.verdict],
        }
        rk |= {"checks": [c.as_dict() for c in result.checks], "criterion": criterion_identity(self.evaluator)}
        rk |= {"plane_url": None if self.session is None else self.session.base_url, "plane_build": plane_build}
        rk |= {
            "plane_build_detail": plane_detail,
            "started_at": self.started_at,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        rk |= {
            "command": sys.argv,
            "evidence": evidence,
            "fleet_builds": self._get_dict("GET", "/api/v1/capacity/builds")[0],
        }
        write_receipt_atomic(self.receipt, build_proof_receipt(**rk), replace_existing=False)


def _emit(result: ProofResult, run: _ProofRun | None = None) -> None:
    if run is not None:
        run.record(result)
    emit_json(tp.cast(tp.Any, result.as_dict()))
    raise SystemExit(EXIT_CODES[result.verdict])


def _gather(proof_name: str, fetch: tp.Callable[[], ProofResult]) -> ProofResult:
    """Run ``fetch``, mapping plane reachability errors to INCONCLUSIVE."""
    try:
        return fetch()
    except click.ClickException as err:
        return _single_unk(proof_name, "plane-reachable", f"the plane could not answer: {err.message}")
    except OSError as err:
        return _single_unk(proof_name, "plane-reachable", f"the plane could not be reached: {err}")


def _proof_cmd(
    name: str,
    proof_id: str,
    evaluator: tp.Callable[..., ProofResult],
    *,
    with_session: bool = True,
    gather: bool = True,
) -> tp.Callable[[tp.Callable[..., tp.Any]], click.Command]:
    def decorator(fn: tp.Callable[..., tp.Any]) -> click.Command:
        _EVALUATORS[proof_id] = evaluator
        extra = list(getattr(fn, "__click_params__", ()))

        def runner(*args: tp.Any, receipt: str | None = None, evidence: str | None = None, **kw: tp.Any) -> None:
            run = _ProofRun(proof_id, evaluator, args[0] if with_session else None, receipt, evidence)
            run.preflight()
            if gather:
                run.finish(lambda: fn(run, **kw))
            else:
                fn(run, **kw)

        runner.__name__ = fn.__name__
        runner.__doc__ = fn.__doc__
        wrapped: tp.Any = _opt(
            "--evidence",
            type=_writable_file,
            help="Write the raw documents this proof read, redacted of secret material, to this path.",
        )(runner)
        wrapped = _opt(
            "--receipt",
            type=_writable_file,
            help="Write an immutable receipt naming the verdict, the criterion that decided it, and what it left "
            "unestablished. Refuses to overwrite an existing file.",
        )(wrapped)
        wrapped.__click_params__.extend(extra)
        if with_session:
            wrapped = click.pass_obj(wrapped)
        return proof.command(name)(wrapped)

    return decorator


@_proof_cmd("catalog", "P1", evaluate_catalog_authority)
@_opt("--accelerator-type", required=True, help="The shape the fleet declares, e.g. v5p-16.")
def catalog_proof(run: _ProofRun, accelerator_type: str) -> ProofResult:
    """P1 -- pool resources and host count come from the catalog."""
    from eyvan.capacity.hardware_catalog import shape_for

    return evaluate_catalog_authority(
        run.get("/api/v1/capacity-pools", "capacity-pools"),
        run.get("/api/v1/cells", "cells"),
        accelerator_type=accelerator_type,
        catalog_hosts=getattr(shape_for(accelerator_type), "hosts", None),
    )


@_proof_cmd("preemption", "P5", evaluate_spot_preemption)
@_arg("workload_id")
def preemption_proof(run: _ProofRun, workload_id: str) -> ProofResult:
    """P5 -- a reclaimed Spot slice is charged to the preemption budget."""
    return evaluate_spot_preemption(
        run.get(f"/api/v1/workloads/{workload_id}", "workload"),
        run.get("/api/v1/cells", "cells"),
        run.get("/api/v1/capacity-pools", "capacity-pools"),
    )


@_proof_cmd("warm-window", "P6", evaluate_warm_window)
@_opt("--pool", "pool_id", required=True)
@_opt("--inside", type=_existing_file, required=True, help="Warmth JSON from inside the window.")
def warm_window_proof(run: _ProofRun, pool_id: str, inside: str) -> ProofResult:
    """P6 -- a warm window held its floor and released it.

    ``--inside`` is a warmth report captured earlier, because one observation
    cannot distinguish a floor that is held from one that is never released.
    Capture it with ``eyvan capacity warmth --json`` during the window.
    """
    captured = run.seen("warmth-inside-window", json.loads(Path(inside).read_text(encoding="utf-8")))
    return evaluate_warm_window(
        captured,
        run.get("/api/v1/capacity/warmth", "warmth-now"),
        run.get("/api/v1/capacity/billing", "billing", params={"pool_id": pool_id}),
        pool_id=pool_id,
    )


@_proof_cmd("secret", "P4", evaluate_secret_delivery, gather=False)
@_arg("workload_id")
@_opt(
    "--value-file",
    type=_existing_file,
    required=True,
    help="File holding the secret's plaintext, for the absence check. A file rather than an argument: "
    "a value on the command line lands in shell history and in every process listing on the host.",
)
@_opt("--org", "org_id")
@_opt("--project", "project_id")
def secret_proof(run: _ProofRun, workload_id: str, value_file: str, org_id: str | None, project_id: str | None) -> None:
    """P4 -- the secret is delivered, used, and recorded nowhere.

    The absence half is why this is code. A person checks the log, remembers the
    workload record, and does not think to check the audit payloads -- which is
    the one place a well-meaning "context" field would put it.
    """
    value = Path(value_file).read_text(encoding="utf-8").strip()
    run.secrets = (value,)
    assert run.session is not None
    params = scoped_params(
        run.session, org_id=org_id, project_id=project_id, entity_type="workload", entity_id=workload_id, limit="1000"
    )
    run.finish(
        lambda: evaluate_secret_delivery(
            run.get("/api/v1/events", "events", params=params),
            run.get(f"/api/v1/workloads/{workload_id}", "workload"),
            run.get(f"/api/v1/workloads/{workload_id}/logs", "logs", text=True),
            secret_value=value,
        )
    )


@_proof_cmd("kubernetes", "P7", evaluate_kubernetes_preconditions, with_session=False)
@_opt("--api-server", required=True, help="https://<master-ip> of the cluster under test.")
@_opt("--token-file", type=_existing_file, required=True)
@_opt("--ca-file", type=_existing_file, required=True)
@_opt("--safe-queue", default="eyvan-safe", show_default=True)
@_opt("--unsafe-queue", default="eyvan-unsafe", show_default=True)
@_opt("--namespace", default="eyvan", show_default=True)
def kubernetes_proof(run: _ProofRun, **kw: tp.Any) -> ProofResult:
    """P7 -- drive the real Kubernetes transport against a real API server.

    Credentials are files rather than arguments for the same reason the secret
    proof takes a file: a bearer token on a command line lands in shell history
    and in every process listing on the host.

    Needs a cluster with Kueue installed and two LocalQueues in ``--namespace``,
    routing into two ClusterQueues -- one with preemption Never/Never, one with
    preemption enabled. The names given here are LocalQueue names, because that
    is what a Job may carry and therefore what the driver resolves from. Everything this decides
    is driver-to-API-server, so no workload has to run and no worker has to
    reach the control plane.
    """
    from eyvan.capacity.drivers.base import CapacityProviderError
    from eyvan.capacity.drivers.kubernetes import KubernetesCapacityDriver
    from eyvan.capacity.providers.kubernetes.api import KubernetesApi

    driver = KubernetesCapacityDriver(
        api=KubernetesApi(base_url=kw["api_server"], token_path=kw["token_file"], ca_path=kw["ca_file"])
    )

    def probe(queue: str | None) -> str | None:
        try:
            driver._require_safe_queue(queue, kw["namespace"])
        except CapacityProviderError as err:
            return err.code.value
        return None

    queues = {
        "no-queue": None,
        "safe-queue": kw["safe_queue"],
        "unsafe-queue": kw["unsafe_queue"],
        "missing-queue": "eyvan-proof-absent-queue",
    }
    return evaluate_kubernetes_preconditions(run.seen("queue-probes", {k: probe(v) for k, v in queues.items()}))


@_proof_cmd("children", "P3", evaluate_in_job_submission)
@_arg("parent_id")
@_opt("--expected", type=int, default=3, show_default=True, help="How many children the job submitted.")
@_opt(
    "--late-submit-status",
    type=int,
    help="HTTP status from reusing the capability after the parent terminated. Omit if not attempted.",
)
@_opt("--ceiling-status", type=int, help="HTTP status from exceeding the live-children ceiling.")
def children_proof(
    run: _ProofRun, parent_id: str, expected: int, late_submit_status: int | None, ceiling_status: int | None
) -> ProofResult:
    """P3 -- a running job submits children under its owner's identity.

    The two status codes are passed in rather than provoked here: reusing a
    capability needs the token the job was given, which only the job ever holds,
    and reaching the width ceiling needs hundreds of concurrent children. Both
    are omitted rather than faked when a run did not exercise them, and both
    report inconclusive when omitted.
    """
    return evaluate_in_job_submission(
        run.get(f"/api/v1/workloads/{parent_id}", "parent"),
        run.get(f"/api/v1/workloads/{parent_id}/children", "children"),
        expected_children=expected,
        late_submit_status=late_submit_status,
        ceiling_status=ceiling_status,
    )


@_proof_cmd("logs", "P2", evaluate_structured_logs)
@_arg("workload_id")
@_opt("--ranks", type=int, default=1, show_default=True, help="How many hosts the workload actually spans.")
@_opt("--limit", type=int, default=50, show_default=True)
def logs_proof(run: _ProofRun, workload_id: str, ranks: int, limit: int) -> ProofResult:
    """P2 -- per-rank structured logs, with an unreachable rank visible.

    ``--ranks`` is supplied rather than inferred, because inferring it from the
    page makes "one rank answered" indistinguishable from "one rank exists" --
    the exact confusion this proof is about.
    """
    return evaluate_structured_logs(
        run.get(f"/api/v1/workloads/{workload_id}/log-page", "log-page", params={"limit": limit}),
        expected_ranks=ranks,
    )


def _nested_str(mapping: object, *keys: str) -> str | None:
    cur = mapping
    for key in keys:
        if not isinstance(cur, tp.Mapping):
            return None
        cur = cur.get(key)
    return cur if isinstance(cur, str) and cur else None


def evaluate_receipt(
    document: tp.Mapping[str, object],
    *,
    digest_intact: bool | None,
    criterion_now: tp.Mapping[str, object] | None,
    build_now: tp.Mapping[str, object],
) -> ProofResult:
    """Decide whether a recorded proof receipt qualifies the running candidate build."""
    c = _Checks()
    if digest_intact is None:
        c.unk("receipt-intact", "this receipt records no digest, so editing cannot be ruled out")
    elif digest_intact:
        c.ok("receipt-intact", "the receipt digests to the value it records")
    else:
        c.fail("receipt-intact", "this receipt no longer digests to the value it records")
    verdict = document.get("verdict")
    if verdict == Verdict.PASS.value:
        c.ok("verdict", "the run passed its criterion")
    elif verdict in {Verdict.FAIL.value, Verdict.INCONCLUSIVE.value}:
        c.fail("verdict", f"the run recorded {verdict}, which qualifies nothing")
    else:
        c.unk("verdict", f"the receipt records no verdict this build understands: {verdict!r}")
    proof_id = document.get("proof")
    if criterion_now is None:
        c.unk("criterion-current", f"this build has no evaluator for {proof_id!r}, so the criterion cannot be compared")
    elif (rec_crit := _nested_str(document, "criterion", "source_digest")) is None:
        c.unk("criterion-current", "the receipt records no criterion digest to compare")
    elif rec_crit == criterion_now.get("source_digest"):
        c.ok("criterion-current", "the criterion that decided this verdict is the one running here")
    else:
        msg = "the criterion changed since this run: the recorded verdict was decided by different code"
        c.fail("criterion-current", msg)
    rec_src = _nested_str(document, "candidate", "build", "source_digest")
    running = _nested_str(build_now, "source_digest")
    if rec_src is None or running is None:
        c.unk("candidate-current", "one of the two builds has no source digest, so they cannot be compared")
    elif rec_src == running:
        c.ok("candidate-current", "the build that ran this proof is the build running here")
    else:
        c.fail("candidate-current", f"this receipt qualifies {rec_src}, and this build is {running}")
    if proof_id in {"P1", "P2", "P3", "P4", "P5", "P6"}:
        plane_src = _nested_str(document, "plane", "build", "source_digest")
        if plane_src is None or running is None:
            c.unk("plane-current", "the plane or candidate has no source digest to compare")
        else:
            same = plane_src == running
            c.add("plane-current", same, f"the observed control plane ran {'this' if same else 'a different'} candidate")
    if proof_id in {"P2", "P3", "P4", "P5"}:
        raw_fleet = document.get("fleet")
        fleet: dict[str, tp.Any] = raw_fleet if isinstance(raw_fleet, dict) else {}
        agree = fleet.get("in_agreement")
        fleet_src = _nested_str(fleet, "plane", "source_digest")
        if agree is False:
            c.fail("fleet-current", "the observed fleet explicitly ran different code from its plane")
        elif fleet_src and running and fleet_src != running:
            c.fail("fleet-current", "the fleet build sweep observed a different control-plane candidate")
        elif agree is True and fleet_src and running and fleet.get("agents") and not fleet.get("unreachable"):
            c.ok("fleet-current", "the observed fleet agrees with this candidate's plane")
        else:
            c.unk("fleet-current", "the receipt does not establish complete fleet build agreement")
    return c.result(f"verify:{proof_id}")


@proof.command("verify")
@_arg("receipt_path", type=_existing_file)
def verify_proof(receipt_path: str) -> None:
    """Decide whether a receipt qualifies *this* build.

    ``docs/proofs.md`` says no historical run qualifies the current candidate
    without an exact-candidate receipt. This is that sentence as a command: it
    compares the build and the criterion the receipt names against the ones in
    front of it, and refuses rather than assuming the intervening changes were
    irrelevant.

    Exits with the usual proof codes, so it can gate a release the same way a
    proof gates a spend.
    """
    from eyvan._internal.build_identity import build_identity
    from eyvan.sdk.commands.receipts import criterion_identity, read_receipt, receipt_digest_matches

    try:
        document = read_receipt(receipt_path)
    except (ValueError, OSError) as err:
        _refuse(f"{receipt_path} is not a receipt this build can read: {err}")
    evaluator = _EVALUATORS.get(str(document.get("proof")))
    _emit(
        evaluate_receipt(
            document,
            digest_intact=receipt_digest_matches(document),
            criterion_now=None if evaluator is None else criterion_identity(evaluator),
            build_now=build_identity().as_dict(),
        )
    )


def register_proof_commands(main: click.Group) -> None:
    """Attach the proof command group to the CLI root."""
    main.add_command(proof)


__all__ = (
    "EXIT_CODES",
    "EXIT_NOT_RUN",
    "Check",
    "ProofResult",
    "Verdict",
    "evaluate_catalog_authority",
    "evaluate_in_job_submission",
    "evaluate_kubernetes_preconditions",
    "evaluate_receipt",
    "evaluate_secret_delivery",
    "evaluate_spot_preemption",
    "evaluate_structured_logs",
    "evaluate_warm_window",
    "proof",
    "register_proof_commands",
)
