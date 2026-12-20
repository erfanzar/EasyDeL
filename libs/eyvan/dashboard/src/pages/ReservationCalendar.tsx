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
import { RegionPanel } from "../components/ui";
import { type PendingWrite, reviewedWrite } from "./reviewedWrite";

export type ReservationClient = EyvanApiClient["reservations"];
type Props = { api: ReservationClient; org: string; project: string };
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
  const cell_ids = text("cell_ids")
    .split(",")
    .map((id) => id.trim());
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
  return (
    <p>
      {row.workload_id} · generation {row.generation} · owner {row.owner} · {row.status}
      <br />
      {row.best_effort ? "Best effort only" : "Local hold only"} · Pool {row.pool_id} · Cells {row.cell_ids.join(", ")}
      <br />
      {row.starts_at} → {row.ends_at} · Deadline {row.deadline}
      <br />
      Grace {row.grace_seconds}s · Cold start {row.cold_start_seconds}s · Template{" "}
      <code>{row.template_fingerprint}</code>
    </p>
  );
}
const reviewExpiry = () => Date.now() + 60_000;

export function ReservationCalendar({ api, org, project }: Props) {
  const [page, setPage] = useState<Page>();
  const [review, setReview] = useState<Review>();
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const attempted = useRef<PendingWrite | null>(null);
  const form = useRef<HTMLFormElement>(null);
  const version = useRef(0);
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
      setError(
        e instanceof ReviewError ? e.message : "Could not verify the request. Check the team session and retry.",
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
    <RegionPanel
      title="Reservation calendar"
      ariaLabel="Reservation calendar"
      subtitle="Local holds do not guarantee provider supply, placement or a start time. Best effort requests may go unfilled."
    >
      <p>
        {org}/{project}
      </p>
      <button className="btn" disabled={busy || !org || !project} onClick={() => void run([0])}>
        Load reservations
      </button>
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {page && (
        <>
          {page.enabled !== true ? (
            <p>New reservations are disabled.</p>
          ) : (
            <form
              ref={form}
              className="form-grid form-grid-two panel-form"
              onChange={discard}
              onSubmit={(e) => {
                e.preventDefault();
                if (!review) void run("preview");
              }}
            >
              {field("Workload ID", "workload_id")}
              {field("Expected generation", "expected_generation", "number")}
              {field("Pool ID", "pool_id")}
              {field("Cell IDs (comma-separated)", "cell_ids")}
              {field("Start (UTC)", "starts_at", "datetime-local")}
              {field("End (UTC)", "ends_at", "datetime-local")}
              {field("Deadline (UTC)", "deadline", "datetime-local")}
              {field("Grace seconds", "grace_seconds", "number")}
              {field("Cold start seconds", "cold_start_seconds", "number", "0")}
              {field("Reservation reason", "reason")}
              <label>
                <input type="checkbox" name="best_effort" /> Best effort
              </label>
              <button className="btn" disabled={busy || !!review}>
                Preview reservation
              </button>
            </form>
          )}
          {review && (
            <div className="panel-form">
              <strong>
                {"spec" in review
                  ? "Create reservation"
                  : `Cancel ${review.row.reservation_id} revision ${review.row.revision}`}{" "}
                as {page.admin}?
              </strong>
              <Summary row={review.row} />
              <p>Review valid for 60 seconds.</p>
              <button className="btn" disabled={busy} onClick={() => void run("confirm")}>
                {"spec" in review ? "Confirm reservation" : "Confirm cancellation"}
              </button>
              <button className="btn" disabled={busy} onClick={discard}>
                Discard review
              </button>
            </div>
          )}
          {!page.items.length && <p>No reservations.</p>}
          {page.items.map((row) => (
            <article key={row.reservation_id}>
              <strong>
                {row.reservation_id} · revision {row.revision}
              </strong>
              <Summary row={row} />
              {["booked", "preparing", "ready", "no_show"].includes(row.status) && (
                <button
                  className="btn"
                  disabled={busy || !!review}
                  onClick={() => {
                    discard();
                    setReview({ row, expires: reviewExpiry() });
                  }}
                >
                  Cancel {row.reservation_id}
                </button>
              )}
            </article>
          ))}
          {page.offsets.length > 1 && (
            <button className="btn" disabled={busy} onClick={() => void run(page.offsets.slice(0, -1))}>
              Previous reservations
            </button>
          )}
          {page.next_offset !== null && (
            <button
              className="btn"
              disabled={busy}
              onClick={() => page.next_offset !== null && void run([...page.offsets, page.next_offset])}
            >
              Next reservations
            </button>
          )}
        </>
      )}
    </RegionPanel>
  );
}
