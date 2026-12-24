// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { type RefObject, useEffect, useRef, useState } from "react";
import { ApiError, type EyvanApiClient } from "../api/client";
import * as S from "../components/ui";
import type { AvailableShape, LocalGrant, LocalGrantSpec, TeamUser } from "../types";
import { RecordPicker } from "./RecordPicker";
import { type PendingWrite, reviewedWrite, utcTime } from "./reviewedWrite";

export type LocalGrantClient = EyvanApiClient["localGrants"];
type Props = {
  api: LocalGrantClient;
  org: string;
  project: string;
  loadShapes?: (signal: AbortSignal) => Promise<AvailableShape[]>;
};
type Limits = { max_tpu_units: number | null; priority_ceiling: number };
type Projection = { limits: Limits[]; effectiveAt: string; vetoes: string[]; checks: string[] };
type Review = { spec: LocalGrantSpec; projection: Projection; reviewedAt: number } | { grant: LocalGrant };
class ReviewError extends Error {}
const vetoReasons = [
  "Organization or project disabled or project not registered",
  "Fleet is not allowed for this account",
  "No enabled pool matches this fleet and shape under project policy",
];
const unchangedChecks = ["submit", "fleet and shape", "approval", "borrowing", "quotas", "budget"];
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
function projection(value: unknown, spec: LocalGrantSpec): Projection {
  const invalid = () => new ReviewError("Malformed or mismatched preview. Review the grant again.");
  if (!record(value)) throw invalid();
  for (const [key, expected] of Object.entries(spec)) {
    if (key === "reason") continue; // Deliberately excluded by the service.
    if (key === "starts_at" || key === "expires_at") {
      if (typeof value[key] !== "string" || Date.parse(value[key]) !== Date.parse(String(expected))) throw invalid();
    } else if (value[key] !== expected) throw invalid();
  }
  const limits = ["baseline", "before", "effective", "at_expiry"].map((key) => {
    const item = value[key];
    if (!record(item)) throw invalid();
    const cap = item.max_tpu_units,
      priority = item.priority_ceiling;
    if (
      !(cap === null || (typeof cap === "number" && Number.isSafeInteger(cap) && cap >= 0)) ||
      typeof priority !== "number" ||
      !Number.isInteger(priority) ||
      priority < 0 ||
      priority > 1000
    )
      throw invalid();
    return { max_tpu_units: cap, priority_ceiling: priority };
  });
  if (
    typeof value.effective_at !== "string" ||
    !Number.isFinite(Date.parse(value.effective_at)) ||
    Date.parse(value.effective_at) < Date.parse(spec.starts_at) ||
    Date.parse(value.effective_at) >= Date.parse(spec.expires_at) ||
    !Array.isArray(value.vetoes) ||
    !value.vetoes.every((v): v is string => typeof v === "string" && vetoReasons.includes(v)) ||
    !Array.isArray(value.unchanged_checks) ||
    value.unchanged_checks.length !== unchangedChecks.length ||
    !unchangedChecks.every((v, i) => value.unchanged_checks instanceof Array && value.unchanged_checks[i] === v) ||
    value.interrupts_running_jobs !== false ||
    value.stacking !== "maximum quota delta and maximum priority ceiling, never added together"
  )
    throw invalid();
  return { limits, effectiveAt: value.effective_at, vetoes: value.vetoes, checks: unchangedChecks };
}
function ProjectionSummary({ value }: { value: Projection }) {
  return (
    <>
      <table className="data-table" aria-label="Projected limits">
        <thead>
          <tr>
            <th>Stage</th>
            <th>TPU cap</th>
            <th>Priority ceiling</th>
          </tr>
        </thead>
        <tbody>
          {value.limits.map((limit, i) => (
            <tr key={i}>
              <th scope="row">{["Baseline", "Before", "Effective", "At expiry"][i]}</th>
              <td>{limit.max_tpu_units ?? "Unlimited"}</td>
              <td>{limit.priority_ceiling}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>Effective at: {utcTime(value.effectiveAt)}. Review valid for 60 seconds; admission is rechecked on issue.</p>
      <p>Stacking: maximum quota delta and maximum priority ceiling, never added together.</p>
      <p>Unchanged checks: {value.checks.join(", ")}. Expiry does not interrupt running jobs.</p>
      {value.vetoes.length ? (
        <p role="alert">Cannot issue: {value.vetoes.join("; ")}</p>
      ) : (
        <p>No preview vetoes. Placement is not guaranteed.</p>
      )}
    </>
  );
}

function readSpec(subject: string, form: FormData): LocalGrantSpec {
  const text = (name: string) => String(form.get(name) ?? "").trim();
  const scope = {
    org_id: text("org_id"),
    project_id: text("project_id"),
    fleet: text("fleet"),
    shape: text("shape"),
    reason: text("reason"),
  };
  if (Object.values(scope).some((v) => !v))
    throw new ReviewError("Organization, project, fleet, shape and reason are required.");
  const start = Date.parse(text("start") + "Z"),
    end = Date.parse(text("end") + "Z");
  if (!(end > start && end > Date.now() && end - start <= 7 * 86400000))
    throw new ReviewError("Choose a future expiry after the start, at most 7 days later.");
  const delta = Number(text("delta")),
    priority = text("priority") === "" ? null : Number(text("priority"));
  if (
    !Number.isSafeInteger(delta) ||
    delta < 0 ||
    (priority !== null && (!Number.isInteger(priority) || priority < 0 || priority > 1000)) ||
    (!delta && priority === null)
  )
    throw new ReviewError(
      "Enter a positive whole number of extra TPU units, a priority ceiling from 0 to 1000, or both.",
    );
  return {
    subject,
    ...scope,
    starts_at: new Date(start).toISOString(),
    expires_at: new Date(end).toISOString(),
    tpu_quota_delta: delta,
    priority_ceiling: priority,
  };
}
function Summary({ spec: s }: { spec: LocalGrantSpec }) {
  return S.kvList([
    ["User", s.subject, true],
    ["Project", `${s.org_id}/${s.project_id}`, true],
    ["Fleet", s.fleet, true],
    ["Shape", s.shape, true],
    ["Extra TPU units", s.tpu_quota_delta],
    ["Priority ceiling", s.priority_ceiling ?? "Unchanged"],
    ["Starts", utcTime(s.starts_at)],
    ["Expires", utcTime(s.expires_at)],
    ["Reason", s.reason],
  ]);
}
export function LocalGrants({ users, ...props }: Props & { users: TeamUser[] }) {
  const [subject, setSubject] = useState("");
  // A cancelled review or subject switch does not resolve a lost write receipt.
  const attempts = useRef(new Map<string, PendingWrite>());
  return (
    <S.RegionPanel
      title="Temporary grants"
      ariaLabel="Temporary grants"
      subtitle="Raise one user's limits for one project, fleet and shape, for up to 7 days. A grant does not reserve capacity, give a role, preempt work or guarantee placement. Running jobs continue after it expires."
    >
      <div className="form-stack panel-form">
        {S.fieldSel(
          "User",
          subject,
          setSubject,
          users.map((u) => u.subject),
          { empty: "Choose a user" },
        )}
      </div>
      {users.some((u) => u.subject === subject) && (
        <GrantEditor key={subject} {...props} subject={subject} attempts={attempts} />
      )}
    </S.RegionPanel>
  );
}

function GrantEditor({
  api,
  org,
  project,
  loadShapes,
  subject,
  attempts,
}: Props & { subject: string; attempts: RefObject<Map<string, PendingWrite>> }) {
  const [snapshot, setSnapshot] = useState<{ admin: string; grants: LocalGrant[] }>();
  const [review, setReview] = useState<Review>();
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const draftVersion = useRef(0);
  const [target, patchTarget] = S.useForm({ fleet: "", shape: "" });
  const shapesRes = S.useQuery((signal) => loadShapes!(signal), [org, project], { enabled: Boolean(loadShapes) });
  const shapes = shapesRes.data;
  const fleets = shapes && [...new Set(shapes.map((s) => s.fleet))].sort();
  const fleetShapes = shapes && [...new Set(shapes.filter((s) => s.fleet === target.fleet).map((s) => s.shape))].sort();
  useEffect(() => {
    if (!review || !("spec" in review)) return;
    const timer = setTimeout(
      () => {
        setReview(undefined);
        setError("Preview is stale. Review the grant again.");
      },
      Math.max(0, Math.min(review.reviewedAt + 60_000, Date.parse(review.spec.expires_at)) - Date.now()),
    );
    return () => clearTimeout(timer);
  }, [review]);
  useEffect(() => {
    const ctrl = new AbortController();
    const { signal } = ctrl;
    setSnapshot(undefined);
    setReview(undefined);
    setError("");
    setBusy(false);
    async function load() {
      const admin = await api.admin(signal);
      if (!admin) throw new ReviewError("A fleet admin session is required.");
      if (signal.aborted) return;
      const { grants } = await api.list(subject, signal);
      if (!signal.aborted) setSnapshot({ admin, grants });
    }
    void load().catch((e) => {
      if (!signal.aborted)
        setError(
          e instanceof ReviewError ? e.message : "Could not load grants. A same-origin team session is required.",
        );
    });
    return () => {
      ctrl.abort();
      pending.current?.abort();
      pending.current = null;
    };
  }, [api, subject]);
  function reset() {
    draftVersion.current += 1;
    setReview(undefined);
    setError("");
    setNotice("");
  }
  async function run(form?: FormData) {
    if (!snapshot || pending.current) return;
    const ctrl = new AbortController();
    const version = draftVersion.current;
    const { signal } = ctrl;
    pending.current = ctrl;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const spec = form ? readSpec(subject, form) : undefined;
      const admin = await api.admin(signal);
      if (signal.aborted) return;
      if (!admin || admin !== snapshot.admin) {
        setSnapshot(undefined);
        setReview(undefined);
        throw new ReviewError("Admin session changed. Choose the user again to reload grants.");
      }
      if (spec) {
        const value = await api.preview(spec, signal);
        if (signal.aborted || version !== draftVersion.current) return;
        setReview({ spec, projection: projection(value, spec), reviewedAt: Date.now() });
      } else if (review) {
        if (version !== draftVersion.current) return;
        if (
          "spec" in review &&
          (review.projection.vetoes.length ||
            Date.now() - review.reviewedAt >= 60_000 ||
            Date.now() >= Date.parse(review.spec.expires_at))
        ) {
          setReview(undefined);
          throw new ReviewError("Preview is stale or vetoed. Review the grant again.");
        }
        const write = reviewedWrite(
          attempts.current,
          admin,
          subject,
          "spec" in review ? review.spec : [review.grant.id, review.grant.revision],
        );
        attempts.current.set(write.intent, write);
        const { key } = write;
        const result =
          "spec" in review
            ? await api.issue(review.spec, admin, key, signal)
            : await api.revoke(review.grant, admin, key, signal);
        if (signal.aborted) return;
        const { grant, replayed } = result;
        if (
          !grant?.id ||
          grant.subject !== subject ||
          ("grant" in review && (grant.id !== review.grant.id || !grant.revoked_at))
        )
          throw new ReviewError("Could not confirm the grant change.");
        setReview(undefined);
        attempts.current.delete(write.intent);
        setNotice(`Grant ${grant.id} ${"spec" in review ? "issued" : "revoked"}${replayed ? " (replayed)" : ""}.`);
        setSnapshot({ admin, grants: [grant, ...snapshot.grants.filter((g) => g.id !== grant.id)] });
      }
    } catch (e) {
      if (signal.aborted) return;
      if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
        setReview(undefined);
        setSnapshot(undefined);
      }
      setError(
        e instanceof ReviewError
          ? e.message
          : "Could not confirm grant request. Check the same-origin team session and retry.",
      );
    } finally {
      if (!signal.aborted) {
        pending.current = null;
        setBusy(false);
      }
    }
  }
  const field = (label: string, name: string, type = "text", defaultValue = "") => (
    <label className="field">
      {label}
      <input type={type} name={name} defaultValue={defaultValue} disabled={busy} />
    </label>
  );
  return (
    <>
      <S.FormError error={error} pad />
      {notice && (
        <p className="panel-note" role="status">
          {notice}
        </p>
      )}
      {snapshot && (
        <>
          <p className="panel-note">Add TPU units, raise the priority ceiling (0 to 1000), or both.</p>
          <form
            className="form-grid form-grid-two panel-form"
            onChange={reset}
            onSubmit={(e) => {
              e.preventDefault();
              if (!review) void run(new FormData(e.currentTarget));
            }}
          >
            {field("Organization", "org_id", "text", org)}
            {field("Project", "project_id", "text", project)}
            <RecordPicker
              label="Fleet"
              typedLabel="Fleet"
              name="fleet"
              value={target.fleet}
              onChange={(fleet) => patchTarget({ fleet, ...(shapes && { shape: "" }) })}
              options={fleets}
              loading={shapesRes.loading}
              disabled={busy}
              prompt="Choose a fleet"
              emptyText="No fleets with enabled pools"
            />
            <RecordPicker
              label="Shape"
              typedLabel="Shape"
              name="shape"
              value={target.shape}
              onChange={(shape) => patchTarget({ shape })}
              options={fleetShapes}
              loading={shapesRes.loading}
              disabled={busy}
              prompt="Choose a shape"
              emptyText="Choose a fleet first"
            />
            {field("Extra TPU units", "delta", "number")}
            {field("Priority ceiling", "priority", "number")}
            {field("Starts (UTC)", "start", "datetime-local")}
            {field("Expires (UTC)", "end", "datetime-local")}
            {field("Reason", "reason")}
            <div className="form-actions">
              {S.submitBtn("Review grant", busy, undefined, { disabled: busy || !!review })}
            </div>
          </form>
          {review && (
            <div className="panel-form reviewed-write">
              <strong>
                {"spec" in review ? "Issue this grant" : `Revoke ${review.grant.id} revision ${review.grant.revision}`}{" "}
                as {snapshot.admin}?
              </strong>
              <Summary spec={"spec" in review ? review.spec : review.grant} />
              {"spec" in review && <ProjectionSummary value={review.projection} />}
              <div className="form-actions">
                {S.uiBtn(
                  null,
                  "spec" in review ? "Issue grant" : "Confirm revoke",
                  () => void run(),
                  "primary",
                  busy || ("spec" in review && review.projection.vetoes.length > 0),
                )}
                {S.uiBtn(null, "Cancel", reset, "secondary", busy)}
              </div>
            </div>
          )}
          <div className="panel-form reviewed-write">
            <h3>Grants for {subject}</h3>
            {!snapshot.grants.length && <p>No grants.</p>}
            {snapshot.grants.map((g) => (
              <article key={g.id}>
                <strong className="monospace">{g.id}</strong>
                <span className="muted">
                  Revision {g.revision}, issued by {g.issuer} at {utcTime(g.created_at)}
                </span>
                <Summary spec={g} />
                {g.revoked_at ? (
                  <span>
                    Revoked by {g.revoked_by} at {utcTime(g.revoked_at)}
                  </span>
                ) : Date.parse(g.expires_at) <= Date.now() ? (
                  <span>Expired</span>
                ) : (
                  S.uiBtn(
                    null,
                    `Revoke ${g.id}`,
                    () => {
                      reset();
                      setReview({ grant: g });
                    },
                    "sm",
                    busy || !!review,
                  )
                )}
              </article>
            ))}
          </div>
        </>
      )}
    </>
  );
}
