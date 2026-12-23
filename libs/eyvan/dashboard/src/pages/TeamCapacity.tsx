// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Cpu, RefreshCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { ApiError, type EyvanApiClient } from "../api/client";
import * as S from "../components/ui";
import { usePolledResource } from "../lib/usePolledResource";
import type { ReclaimPreview, ReclaimRequest, ReclaimTarget, TeamCapacitySnapshot } from "../types";
import "../styles/team-capacity.css";

export interface CapacityAccess {
  client: Pick<EyvanApiClient, "forceDemo" | "getTeamCapacity" | "previewTeamReclaim" | "issueTeamReclaim">;
  subject: string;
  authorityKey: string;
  guard: <T>(request: () => Promise<T>) => Promise<T>;
}

const count = (value: number | null): value is number => value !== null && Number.isSafeInteger(value) && value >= 0;

function validSnapshot(data: TeamCapacitySnapshot) {
  return (
    data?.scope === "account" &&
    [
      data.active_tpu_units,
      data.borrowed_tpu_units,
      data.remaining_guarantee_tpu_units,
      data.tpu_units_in_use_or_queued,
    ].every(count) &&
    [data.max_tpu_units, data.guaranteed_tpu_units, data.cap_headroom_tpu_units, data.approval_tpu_threshold].every(
      (value) => value === null || count(value),
    ) &&
    typeof data.approval_exempt === "boolean" &&
    typeof data.can_borrow === "boolean" &&
    data.active_tpu_by_priority != null &&
    typeof data.active_tpu_by_priority === "object" &&
    !Array.isArray(data.active_tpu_by_priority) &&
    Object.values(data.active_tpu_by_priority).every(count)
  );
}

function Ledger({ data }: { data: TeamCapacitySnapshot }) {
  const approval = data.approval_exempt
    ? "approval exempt"
    : data.approval_tpu_threshold === null
      ? "no TPU approval threshold"
      : `approval above ${data.approval_tpu_threshold} TPU units`;
  const priority = (["production", "interactive", "batch"] as const)
    .filter((band) => data.active_tpu_by_priority[band])
    .map((band) => `${band} ${data.active_tpu_by_priority[band]}`);
  return (
    <div className="capacity-ledger">
      <div>
        <strong>{data.active_tpu_units} active</strong>
        <span className={data.borrowed_tpu_units ? "capacity-warning" : undefined}>
          {data.borrowed_tpu_units} borrowed
        </span>
        <span>{data.guaranteed_tpu_units ?? 0} guaranteed</span>
        <span>{data.remaining_guarantee_tpu_units} remaining</span>
      </div>
      <div>
        <strong>{data.tpu_units_in_use_or_queued} active + queued</strong>
        <span>{data.max_tpu_units === null ? "No cap" : `${data.max_tpu_units} cap`}</span>
        {data.cap_headroom_tpu_units !== null && <span>{data.cap_headroom_tpu_units} headroom</span>}
      </div>
      <p>
        Active by priority: {priority.join(", ") || "none"}. Borrowing is {data.can_borrow ? "allowed" : "off"};{" "}
        {approval}.
      </p>
    </div>
  );
}

type Intent = { kind: "ready" | "uncertain"; body: ReclaimRequest; key: string; grace: string; affected: number };
type Review =
  | { kind: "wait" | "error"; message: string }
  | Intent
  | { kind: "receipt"; id: string; deadline: string; replayed: boolean };

// Project only private facts into UI state. An admin response may also contain workload and borrower identities.
function reviewPlan(plan: ReclaimPreview, target: ReclaimTarget): Review {
  const { grace_seconds_min: min, grace_seconds_max: max, preview_id: id } = plan;
  if (count(plan.remaining_guarantee_tpu_units) && target.tpu_units > plan.remaining_guarantee_tpu_units)
    return { kind: "wait", message: "This exceeds your remaining guarantee." };
  if (plan.allowed !== true)
    return { kind: "wait", message: "Not enough matching borrowed units can be reclaimed within account guarantees." };
  if (plan.checkpoint_ready !== true || plan.can_requeue !== true)
    return { kind: "wait", message: "Checkpoint and requeue are not both supported for this plan." };
  if (
    plan.issued !== false ||
    !Array.isArray(plan.choices) ||
    !plan.choices.includes("request_reclaim") ||
    typeof id !== "string" ||
    !/^[0-9a-f]{64}$/.test(id) ||
    !count(plan.remaining_guarantee_tpu_units) ||
    !count(plan.freed_tpu_units) ||
    plan.freed_tpu_units < target.tpu_units ||
    !count(min) ||
    !count(max) ||
    max < min
  )
    return { kind: "wait", message: "No valid checkpoint and requeue preview." };
  return {
    kind: "ready",
    body: { ...target, preview_id: id },
    key: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-"),
    grace: min === max ? `${min} s` : `${min}–${max} s`,
    affected: plan.freed_tpu_units,
  };
}

export function TeamCapacity({ client, guard }: CapacityAccess) {
  const { data, error, loading, reload } = usePolledResource(client.getTeamCapacity, { keepPreviousData: false });
  const [units, setUnits] = useState("");
  const [accelerator, setAccelerator] = useState("");
  const [review, setReview] = useState<Review>();
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);

  const validUnits = /^\d+$/.test(units) && Number(units) >= 1 && Number(units) <= 1_000_000;
  const acceleratorType = accelerator.trim();
  const validTarget = acceleratorType.length <= 128 && (!accelerator || !!acceleratorType);
  const intent = review?.kind === "ready" || review?.kind === "uncertain" ? review : null;
  const uncertain = intent?.kind === "uncertain";

  async function submit(confirmed?: Intent) {
    if (pending.current || !validUnits || !validTarget) return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    setBusy(true);
    try {
      if (!confirmed) {
        const target = { tpu_units: Number(units), required_accelerator_type: acceleratorType || undefined };
        setReview(undefined);
        const plan = await guard(() => client.previewTeamReclaim(target, ctrl.signal));
        if (!ctrl.signal.aborted) setReview(reviewPlan(plan, target));
        return;
      }
      const { body, key } = confirmed;
      const receipt = await guard(() => client.issueTeamReclaim(body, key, ctrl.signal));
      if (ctrl.signal.aborted) return;
      if (
        receipt.issued !== true ||
        receipt.allowed !== true ||
        receipt.preview_id !== body.preview_id ||
        receipt.idempotency_key !== key ||
        typeof receipt.replayed !== "boolean" ||
        typeof receipt.receipt_id !== "string" ||
        !/^reclaim_[0-9a-f]{32}$/.test(receipt.receipt_id) ||
        typeof receipt.deadline_at !== "string" ||
        !Number.isFinite(Date.parse(receipt.deadline_at))
      )
        throw new Error("Unverified receipt");
      setReview({ kind: "receipt", id: receipt.receipt_id, deadline: receipt.deadline_at, replayed: receipt.replayed });
    } catch (err) {
      if (ctrl.signal.aborted) return;
      const status = err instanceof ApiError ? err.status : undefined;
      if (status === 409) setReview({ kind: "error", message: "The plan changed. Preview again before confirming." });
      else if (confirmed && (!status || status === 408 || status === 425 || status === 429 || status >= 500))
        setReview({ ...confirmed, kind: "uncertain" });
      else
        setReview({ kind: "error", message: "Could not complete the request. Check your access and preview again." });
    } finally {
      pending.current = null;
      if (!ctrl.signal.aborted) setBusy(false);
    }
  }

  function refresh() {
    setReview(undefined);
    reload();
  }
  return (
    <S.Panel
      title="My TPU capacity"
      className="team-capacity"
      icon={S.ico(Cpu, 16)}
      subtitle="Account totals across all projects. Neither headroom nor unused guarantee means hardware is idle."
      actions={S.uiBtn(RefreshCw, "Refresh capacity", refresh, "ghost-sm", loading || busy || uncertain)}
    >
      {loading ? (
        S.note("Loading your capacity…")
      ) : error || !data || !validSnapshot(data) ? (
        <p className="panel-note" role="alert">
          Could not load capacity for this account. Check your access or refresh.
        </p>
      ) : (
        <>
          <Ledger data={data} />
          <div className="capacity-reclaim">
            <div className="capacity-inputs">
              <label className="field">
                TPU units
                <input
                  inputMode="numeric"
                  value={units}
                  disabled={busy || uncertain}
                  aria-invalid={!!units && !validUnits}
                  placeholder="1–1,000,000"
                  onChange={(e) => {
                    setUnits(e.target.value);
                    setReview(undefined);
                  }}
                />
              </label>
              <label className="field">
                Accelerator (optional)
                <input
                  value={accelerator}
                  disabled={busy || uncertain}
                  aria-invalid={!validTarget}
                  placeholder="e.g. v6e-8"
                  onChange={(e) => {
                    setAccelerator(e.target.value);
                    setReview(undefined);
                  }}
                />
              </label>
              {S.uiBtn(
                null,
                "Preview reclaim",
                () => submit(),
                "secondary",
                busy || uncertain || !validUnits || !validTarget,
              )}
            </div>
            {!!units && !validUnits && <p role="alert">Enter 1 to 1,000,000 whole TPU units.</p>}
            {!validTarget && <p role="alert">Enter an accelerator type of up to 128 characters or clear the field.</p>}
            {!review && <p>Private preview only. You can wait without requesting reclaim.</p>}
            {busy && <p role="status">{intent ? "Requesting reclaim…" : "Checking eligibility…"}</p>}
            {review?.kind === "error" && <p role="alert">{review.message}</p>}
            {review?.kind === "wait" && <p role="status">{review.message} Wait and preview again.</p>}
            {intent && (
              <>
                <p role="status">
                  {intent.body.tpu_units} units within your guarantee. Checkpoint and requeue would affect{" "}
                  {intent.affected} borrowed units. Grace: {intent.grace} from issuance. Saving, restoring and placement
                  are not guaranteed.
                </p>
                {uncertain && <p role="alert">Outcome unknown. Retry the same request to recover its receipt.</p>}
                <div className="capacity-inputs">
                  {S.uiBtn(
                    null,
                    uncertain ? "Retry same request" : "Confirm reclaim",
                    () => submit(intent),
                    "primary-sm",
                    busy,
                  )}
                  {!uncertain && S.uiBtn(null, "Wait", () => setReview(undefined), "ghost-sm", busy)}
                </div>
              </>
            )}
            {review?.kind === "receipt" && (
              <p role="status">
                {review.replayed ? "Replayed receipt" : "Request receipt"} <code>{review.id}</code>. Latest requested
                deadline: <time dateTime={review.deadline}>{new Date(review.deadline).toLocaleString()}</time>. This is
                not proof of checkpoint, release or placement.
              </p>
            )}
          </div>
        </>
      )}
    </S.Panel>
  );
}
