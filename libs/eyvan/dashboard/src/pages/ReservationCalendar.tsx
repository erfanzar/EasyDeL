// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  type EyvanApiClient,
  type Reservation,
  type ReservationRow,
  type ReservationSpec,
} from "../api/client";
import * as S from "../components/ui";
import type { CapacityPoolSummary } from "../types";
import { RecordPicker } from "./RecordPicker";
import { type PendingWrite, reviewedWrite, utcTime } from "./reviewedWrite";

export type ReservationClient = EyvanApiClient["reservations"];

/** Records a booking can name. Only queued workloads and ready cells can be booked, so pass only those. */
export interface ReservationChoices {
  workloads: Array<{ id: string; name: string; generation: number }>;
  cells: Array<{ id: string; poolId: string }>;
}
type Props = {
  api: ReservationClient;
  org: string;
  project: string;
  loadPools?: (signal: AbortSignal) => Promise<CapacityPoolSummary[]>;
  loadChoices?: (signal: AbortSignal) => Promise<ReservationChoices>;
};
type Page = Awaited<ReturnType<ReservationClient["list"]>> & { admin: string; offsets: number[] };
type Review = ({ row: ReservationRow; spec: ReservationSpec } | { row: Reservation }) & {
  expires: number;
};
class ReviewError extends Error {}

function readSpec(form: HTMLFormElement, org: string, project: string): ReservationSpec {
  const data = new FormData(form);
  function text(name: string) {
    const value = String(data.get(name) ?? "").trim();
    if (!value) throw new ReviewError("Complete all reservation fields.");
    return value;
  }
  function integer(name: string) {
    const value = Number(text(name));
    if (!Number.isSafeInteger(value) || value < 0) throw new ReviewError("Use non-negative whole numbers.");
    return value;
  }
  const utc = (name: string) => new Date(text(name) + "Z").toISOString();
  const starts_at = utc("starts_at"),
    ends_at = utc("ends_at");
  if (ends_at <= starts_at || Date.parse(ends_at) <= Date.now())
    throw new ReviewError("Choose a future end after the start.");
  // One entry per ticked cell, or a single comma-separated entry when they were typed.
  const cell_ids = data.getAll("cell_ids").flatMap((v) =>
    String(v)
      .split(",")
      .map((id) => id.trim()),
  );
  if (!cell_ids.length) throw new ReviewError("Choose at least one cell.");
  if (cell_ids.includes("") || new Set(cell_ids).size !== cell_ids.length)
    throw new ReviewError("Enter distinct cell IDs.");
  return {
    org_id: org,
    project_id: project,
    workload_id: text("workload_id"),
    expected_generation: integer("expected_generation"),
    pool_id: text("pool_id"),
    cell_ids,
    starts_at,
    ends_at,
    deadline: utc("deadline"),
    grace_seconds: integer("grace_seconds"),
    cold_start_seconds: integer("cold_start_seconds"),
    best_effort: data.has("best_effort"),
    reason: text("reason"),
  };
}
function matches(row: ReservationRow, spec: ReservationSpec) {
  return (
    row.generation === spec.expected_generation &&
    row.org_id === spec.org_id &&
    row.project_id === spec.project_id &&
    row.workload_id === spec.workload_id &&
    row.pool_id === spec.pool_id &&
    row.best_effort === spec.best_effort &&
    row.grace_seconds === spec.grace_seconds &&
    row.cold_start_seconds === spec.cold_start_seconds &&
    Array.isArray(row.cell_ids) &&
    row.cell_ids.length === spec.cell_ids.length &&
    spec.cell_ids.every((id) => row.cell_ids.includes(id)) &&
    Date.parse(row.starts_at) === Date.parse(spec.starts_at) &&
    Date.parse(row.ends_at) === Date.parse(spec.ends_at) &&
    Date.parse(row.deadline) === Date.parse(spec.deadline)
  );
}
function validRow(row: ReservationRow, org: string, project: string) {
  return (
    row.org_id === org &&
    row.project_id === project &&
    Number.isSafeInteger(row.revision) &&
    row.revision >= 1 &&
    Number.isSafeInteger(row.generation) &&
    Array.isArray(row.cell_ids) &&
    row.cell_ids.every((id) => typeof id === "string") &&
    typeof row.best_effort === "boolean" &&
    Number.isSafeInteger(row.grace_seconds) &&
    Number.isSafeInteger(row.cold_start_seconds) &&
    [
      row.owner,
      row.workload_id,
      row.pool_id,
      row.template_fingerprint,
      row.status,
      row.starts_at,
      row.ends_at,
      row.deadline,
    ].every((v) => typeof v === "string" && v.trim())
  );
}
function Summary({ row }: { row: ReservationRow }) {
  return S.kvList([
    ["Workload", row.workload_id, true],
    ["Generation", row.generation],
    ["Owner", row.owner],
    ["Status", row.status.replaceAll("_", " ")],
    ["Supply", row.best_effort ? "Best effort only" : "Local hold only"],
    ["Pool", row.pool_id, true],
    ["Cells", row.cell_ids.join(", "), true],
    ["Starts", utcTime(row.starts_at)],
    ["Ends", utcTime(row.ends_at)],
    ["Deadline", utcTime(row.deadline)],
    ["Grace", `${row.grace_seconds}s`],
    ["Cold start", `${row.cold_start_seconds}s`],
    ["Template", row.template_fingerprint, true],
  ]);
}
const reviewExpiry = () => Date.now() + 60_000;

export function ReservationCalendar({ api, org, project, loadPools, loadChoices }: Props) {
  const [page, setPage] = useState<Page>();
  const [review, setReview] = useState<Review>();
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const attempted = useRef<PendingWrite | null>(null);
  const form = useRef<HTMLFormElement>(null);
  const version = useRef(0);
  const [target, patchTarget] = S.useForm({ workload: "", pool: "" });
  const booking = page?.enabled === true;
  const poolsRes = S.useQuery((signal) => loadPools!(signal), [org, project], {
    enabled: booking && Boolean(loadPools),
  });
  const choicesRes = S.useQuery((signal) => loadChoices!(signal), [org, project], {
    enabled: booking && Boolean(loadChoices),
  });
  const choices = choicesRes.data;
  const choosing = Boolean(choices) || choicesRes.loading;
  const poolCells = choices?.cells.filter((c) => c.poolId === target.pool) ?? [];
  useEffect(() => {
    attempted.current = null;
    setPage(undefined);
    setReview(undefined);
    setBusy(false);
    return () => {
      pending.current?.abort();
      pending.current = null;
    };
  }, [api, org, project]);
  useEffect(() => {
    if (!review) return;
    const timer = setTimeout(() => setReview(undefined), Math.max(0, review.expires - Date.now()));
    return () => clearTimeout(timer);
  }, [review]);
  function discard() {
    version.current++;
    setReview(undefined);
    setError("");
    setNotice("");
  }
  async function run(action: "preview" | "confirm" | number[]) {
    if (pending.current) return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    const { signal } = ctrl;
    const draft = version.current;
    setBusy(true);
    setError("");
    setNotice("");
    if (action !== "confirm") setReview(undefined);
    try {
      const admin = await api.admin(signal);
      if (signal.aborted || draft !== version.current) return;
      if (!admin || (page && admin !== page.admin)) {
        setPage(undefined);
        setReview(undefined);
        throw new ReviewError("Fleet admin session missing or changed. Reload reservations.");
      }
      if (Array.isArray(action)) {
        const offset = action.at(-1) ?? 0;
        const result = await api.list(org, project, offset, 25, signal);
        if (signal.aborted) return;
        if (
          !result.items.every(
            (r) => validRow(r, org, project) && typeof r.reservation_id === "string" && r.reservation_id.trim(),
          ) ||
          (result.next_offset !== null && (!Number.isSafeInteger(result.next_offset) || result.next_offset <= offset))
        )
          throw new ReviewError("Invalid reservation calendar.");
        setPage({ ...result, admin, offsets: action });
      } else if (page) {
        if (action === "preview") {
          if (page.enabled !== true || !form.current) return;
          const spec = readSpec(form.current, org, project);
          const row = await api.preview(spec, signal);
          if (signal.aborted || version.current !== draft) return;
          if (row.enabled !== true) {
            setPage({ ...page, enabled: false });
            return;
          }
          if (!validRow(row, org, project) || !matches(row, spec))
            throw new ReviewError("Preview does not match the request.");
          setReview({ spec, row, expires: reviewExpiry() });
        } else if (review) {
          if (
            Date.now() >= review.expires ||
            ("spec" in review &&
              (page.enabled !== true ||
                !form.current ||
                JSON.stringify(readSpec(form.current, org, project)) !== JSON.stringify(review.spec)))
          ) {
            setReview(undefined);
            throw new ReviewError("Review expired or changed. Review again.");
          }
          attempted.current = reviewedWrite(
            attempted.current,
            admin,
            "spec" in review
              ? [review.spec, review.row.template_fingerprint]
              : [org, project, review.row.reservation_id, review.row.revision],
          );
          const { key } = attempted.current;
          const result =
            "spec" in review
              ? await api.create(review.spec, admin, review.row.template_fingerprint, key, signal)
              : await api.cancel(review.row, admin, key, signal);
          if (signal.aborted) return;
          setReview(undefined);
          setPage(undefined);
          if (
            !result.reservation_id ||
            !validRow(result, org, project) ||
            result.template_fingerprint !== review.row.template_fingerprint ||
            ("spec" in review
              ? !matches(result, review.spec)
              : result.reservation_id !== review.row.reservation_id ||
                result.status !== "cancelled" ||
                result.revision !== review.row.revision + 1)
          )
            throw new ReviewError("Unexpected result. Reload the calendar to verify.");
          attempted.current = null;
          setNotice(
            `Reservation ${result.reservation_id}: ${result.status}${result.replayed ? " (replayed)" : ""}. Reload to see the latest calendar.`,
          );
        }
      }
    } catch (e) {
      if (signal.aborted) return;
      if (e instanceof ApiError && e.status && e.status < 500) {
        setReview(undefined);
        if (e.status === 401 || e.status === 403) setPage(undefined);
      }
      const changed = e instanceof ApiError && e.status === 409;
      // The plane refused a stale generation or cell; offer the current records for the next preview.
      if (changed) choicesRes.reload();
      setError(
        e instanceof ReviewError
          ? e.message
          : changed
            ? "The workload, pool or cells changed, or the window conflicts with another booking. Check them and preview again."
            : "Could not verify the request. Check the team session and retry.",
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
      <input
        required
        name={name}
        type={type}
        defaultValue={defaultValue}
        min={type === "number" ? 0 : undefined}
        readOnly={busy}
      />
    </label>
  );
  return (
    <S.RegionPanel
      title="Reservations"
      ariaLabel="Reservation calendar"
      subtitle={`Hold cells for a workload in ${org}/${project}. A hold does not guarantee provider supply, placement or a start time, and best effort requests may go unfilled.`}
      actions={S.uiBtn(null, "Load reservations", () => void run([0]), "secondary", busy || !org || !project)}
    >
      <S.FormError error={error} pad />
      {notice && (
        <p className="panel-note" role="status">
          {notice}
        </p>
      )}
      {!page && !error && !notice && <p className="panel-note">Load the calendar to see or book reservations.</p>}
      {page && (
        <>
          {page.enabled !== true ? (
            <p className="panel-note">New reservations are disabled.</p>
          ) : (
            // Controls stay enabled while busy: FormData skips disabled ones, and an edit discards the review anyway.
            <form
              ref={form}
              className="form-grid form-grid-two panel-form"
              onChange={discard}
              onSubmit={(e) => {
                e.preventDefault();
                if (!review) void run("preview");
              }}
            >
              <RecordPicker
                label="Workload"
                typedLabel="Workload ID"
                name="workload_id"
                value={target.workload}
                onChange={(workload) => patchTarget({ workload })}
                options={choices?.workloads.map((w) => [w.id, `${w.name} (${w.id})`] as const)}
                loading={choicesRes.loading}
                prompt="Choose a queued workload"
                emptyText="No queued workloads"
              />
              {choosing ? (
                <input
                  type="hidden"
                  name="expected_generation"
                  value={choices?.workloads.find((w) => w.id === target.workload)?.generation ?? ""}
                />
              ) : (
                field("Workload generation", "expected_generation", "number")
              )}
              <RecordPicker
                label="Pool"
                typedLabel="Pool ID"
                name="pool_id"
                value={target.pool}
                onChange={(pool) => patchTarget({ pool })}
                options={poolsRes.data
                  ?.filter((p) => p.enabled && p.maxCells > 0)
                  .map((p) => [p.id, [p.id, p.acceleratorType, p.zone].filter(Boolean).join(", ")] as const)}
                loading={poolsRes.loading}
                prompt="Choose a pool"
                emptyText="No enabled pools"
              />
              {choosing ? (
                <fieldset className="reservation-cells">
                  <legend>Cells</legend>
                  {poolCells.map((c) => (
                    <label key={c.id} className="collab-checkbox-field">
                      <input type="checkbox" name="cell_ids" value={c.id} />
                      <span className="monospace">{c.id}</span>
                    </label>
                  ))}
                  {!poolCells.length && (
                    <span className="field-hint">
                      {target.pool ? "This pool has no ready cells to hold." : "Choose a pool to see its ready cells."}
                    </span>
                  )}
                </fieldset>
              ) : (
                field("Cell IDs (comma-separated)", "cell_ids")
              )}
              {field("Start (UTC)", "starts_at", "datetime-local")}
              {field("End (UTC)", "ends_at", "datetime-local")}
              {field("Deadline (UTC)", "deadline", "datetime-local")}
              {field("Grace seconds", "grace_seconds", "number")}
              {field("Cold start seconds", "cold_start_seconds", "number", "0")}
              {field("Reservation reason", "reason")}
              <label className="collab-checkbox-field">
                <input type="checkbox" name="best_effort" />
                <span>Best effort</span>
              </label>
              <div className="form-actions">
                {S.submitBtn("Preview reservation", busy, undefined, { disabled: busy || !!review })}
              </div>
            </form>
          )}
          {review && (
            <div className="panel-form reviewed-write">
              <strong>
                {"spec" in review
                  ? "Create reservation"
                  : `Cancel ${review.row.reservation_id} revision ${review.row.revision}`}{" "}
                as {page.admin}?
              </strong>
              <Summary row={review.row} />
              <p>Review valid for 60 seconds.</p>
              <div className="form-actions">
                {S.uiBtn(
                  null,
                  "spec" in review ? "Confirm reservation" : "Confirm cancellation",
                  () => void run("confirm"),
                  "primary",
                  busy,
                )}
                {S.uiBtn(null, "Discard review", discard, "secondary", busy)}
              </div>
            </div>
          )}
          {!page.items.length && <p className="panel-note">No reservations.</p>}
          {page.items.length > 0 && (
            <div className="panel-form reviewed-write">
              {page.items.map((row) => (
                <article key={row.reservation_id}>
                  <strong className="monospace">{row.reservation_id}</strong>
                  <span className="muted">Revision {row.revision}</span>
                  <Summary row={row} />
                  {["booked", "preparing", "ready", "no_show"].includes(row.status) &&
                    S.uiBtn(
                      null,
                      `Cancel ${row.reservation_id}`,
                      () => {
                        discard();
                        setReview({ row, expires: reviewExpiry() });
                      },
                      "sm",
                      busy || !!review,
                    )}
                </article>
              ))}
            </div>
          )}
          {(page.offsets.length > 1 || page.next_offset !== null) && (
            <div className="panel-form form-actions">
              {page.offsets.length > 1 &&
                S.uiBtn(null, "Previous reservations", () => void run(page.offsets.slice(0, -1)), "sm", busy)}
              {page.next_offset !== null &&
                S.uiBtn(
                  null,
                  "Next reservations",
                  () => page.next_offset !== null && void run([...page.offsets, page.next_offset]),
                  "sm",
                  busy,
                )}
            </div>
          )}
        </>
      )}
    </S.RegionPanel>
  );
}
