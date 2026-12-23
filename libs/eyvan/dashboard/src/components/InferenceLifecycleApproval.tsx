// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ShieldCheck } from "lucide-react";
import { useState } from "react";

import type {
  CamelScope,
  InferenceDeploymentDetailResponse,
  InferenceLifecycleChange,
  InferenceLifecycleReceipt,
  InferenceLifecycleRequest,
} from "../types";
import * as U from "./ui";
import { useInferenceApproval } from "./useInferenceApproval";

export interface LifecycleAccess extends CamelScope {
  subject: string;
  approve: (request: InferenceLifecycleRequest, signal: AbortSignal) => Promise<InferenceLifecycleReceipt>;
}

type Props = { access: LifecycleAccess; detail: InferenceDeploymentDetailResponse };

export function InferenceLifecycleApproval({ access, detail }: Props) {
  const { deployment: dep, summary, replicas } = detail;
  if (
    access.orgId !== dep.org_id ||
    access.projectId !== dep.project_id ||
    !["active", "scaled_to_zero", "paused"].includes(dep.state)
  )
    return null;

  const live = replicas.filter((r) => r.state !== "terminated");
  const drained =
    live.length === 0 &&
    [
      summary.ready_replicas,
      summary.warming_replicas,
      summary.provisioning_replicas,
      summary.preemption_warn_replicas,
      summary.draining_replicas,
      summary.total_running_requests,
      summary.total_waiting_requests,
    ].every((count) => count === 0);
  // Refreshes can change the version, available drain targets or retirement eligibility even with the dialog open.
  const key = JSON.stringify([
    access.subject,
    dep.org_id,
    dep.project_id,
    dep.id,
    dep.revision,
    dep.updated_at,
    dep.state,
    dep.desired_replicas,
    dep.autoscale_policy.min_replicas,
    dep.autoscale_policy.max_replicas,
    dep.reviewed_hourly_limit,
    dep.drain_policy.drain_timeout_s,
    drained,
    live
      .map((r) => [
        r.deployment_id,
        r.deployment_revision,
        r.replica_id,
        r.workload_generation,
        r.state,
        !!r.interruption_notice,
      ])
      .sort(),
  ]);
  return <Review key={key} access={access} detail={detail} drained={drained} />;
}

function Review({ access, detail, drained }: Props & { drained: boolean }) {
  const { deployment: dep, summary } = detail;
  const paused = dep.state === "paused";
  const { min_replicas: min, max_replicas: max } = dep.autoscale_policy;
  const [open, setOpen] = useState(false);
  const [action, setAction] = useState(paused ? "resume" : "scale");
  const [desired, setDesired] = useState(String(dep.desired_replicas));
  const [replicaId, setReplicaId] = useState("");
  const candidates = detail.replicas.filter(
    (r) =>
      r.deployment_id === dep.id &&
      r.deployment_revision === dep.revision &&
      r.state === "ready" &&
      !r.interruption_notice,
  );
  const replica = candidates.find((r) => r.replica_id === replicaId);
  const count = Number(desired);
  const target = { deployment_id: dep.id, revision: dep.revision, updated_at: dep.updated_at };
  let change: InferenceLifecycleChange | undefined;
  let consequence = "";
  if (
    action === "scale" &&
    !paused &&
    /^\d+$/.test(desired) &&
    Number.isSafeInteger(count) &&
    count >= min &&
    count <= max
  ) {
    change = { ...target, action, desired_replicas: count };
    const impact =
      count > dep.desired_replicas
        ? "Provisioning more capacity can increase cost."
        : count < dep.desired_replicas
          ? "Excess replicas drain, reducing serving capacity."
          : "The desired count is unchanged.";
    consequence = `Change desired replicas from ${dep.desired_replicas} to ${count}. ${impact} Rollback: review a new scale to the previous count.`;
  } else if (action === "pause" && !paused) {
    change = { ...target, action };
    consequence = "Stop serving new requests and drain all replicas. Rollback: review a resume to restore service.";
  } else if (action === "resume" && paused) {
    change = { ...target, action };
    consequence =
      "Re-enable serving and provisioning within the reviewed bounds. Capacity may incur charges before replicas are ready. Rollback: review a pause.";
  } else if (action === "drain" && !paused && replica) {
    change = { ...target, action, replica_id: replica.replica_id };
    consequence = `Drain ${replica.replica_id} (${replica.telemetry.running_requests} running, ${replica.telemetry.waiting_requests} waiting). Capacity may drop while a replacement starts. Rollback: a drain cannot be undone; verify replacement capacity.`;
  } else if (action === "retire" && paused && drained) {
    change = { ...target, action };
    consequence =
      "Permanently retire this deployment. No resume or rollback is possible. Restoring service requires a new deployment.";
  }
  const { reviewed, setReviewed, receipt, busy, error, reset, canApprove, submit } = useInferenceApproval(
    !!change,
    async (signal) => {
      if (!change) throw new Error("Invalid lifecycle change");
      const { approval_id, expires_at } = await access.approve({ ...change, expected_subject: access.subject }, signal);
      const idempotency_key = crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-");
      const args = { org_id: dep.org_id, project_id: dep.project_id, change, approval_id, idempotency_key };
      return { approval_id, expires_at, json: JSON.stringify(args, null, 2) };
    },
  );
  const edit = (set: (value: string) => void) => (value: string) => {
    if (busy) return;
    reset();
    set(value);
  };
  function close() {
    if (busy) return;
    reset();
    setOpen(false);
  }
  return (
    <>
      {U.uiBtn(ShieldCheck, "Review MCP change", () => setOpen(true), "secondary")}
      <U.ModalShell
        open={open}
        title="Review MCP deployment change"
        subtitle={`Signed in as ${access.subject}. Approval is time-limited and does not apply the change.`}
        className="modal inf-drawer"
        bodyClassName="modal-body inf-form"
        onClose={close}
        busy={busy}
        onSubmit={(event) => {
          event.preventDefault();
          void submit();
        }}
        footer={
          <>
            {U.btn("Close", close, { dis: busy })}
            {U.submitBtn("Record approval", busy, "Recording…", { disabled: !canApprove })}
          </>
        }
      >
        <p>
          {dep.name} in {dep.org_id}/{dep.project_id} ({dep.id}), revision {dep.revision}, updated {dep.updated_at}.
          State: {dep.state}.
          {dep.engine_spec.workflow_id &&
            ` Workflow ${dep.engine_spec.workflow_id} v${dep.engine_spec.workflow_version}.`}
        </p>
        <fieldset className="inf-fieldset" disabled={busy}>
          <legend>
            Original bounds: {min}–{max} replicas, hourly ceiling: {dep.reviewed_hourly_limit}
          </legend>
          <div className="inf-grid-2">
            <label>
              Action
              <select value={action} onChange={(e) => edit(setAction)(e.target.value)}>
                {paused ? (
                  <option value="resume">Resume</option>
                ) : (
                  <>
                    <option value="scale">Scale</option>
                    <option value="pause">Pause</option>
                    <option value="drain" disabled={!candidates.length}>
                      Drain
                    </option>
                  </>
                )}
                <option value="retire" disabled={!paused || !drained}>
                  Retire
                </option>
              </select>
            </label>
            {action === "scale" &&
              U.inp("Desired replicas", desired, edit(setDesired), {
                type: "number",
                min,
                max,
                step: 1,
                required: true,
              })}
            {action === "drain" &&
              U.fieldSel(
                "Replica",
                replicaId,
                edit(setReplicaId),
                candidates.map((r) => r.replica_id),
                { empty: "Select a replica", required: true },
              )}
          </div>
          <p>
            Replicas: {dep.desired_replicas} desired, {summary.ready_replicas} ready. Requests:{" "}
            {summary.total_running_requests} in-flight, {summary.total_waiting_requests} waiting. Drain timeout:{" "}
            {dep.drain_policy.drain_timeout_s}s. Unfinished requests may be interrupted.
          </p>
          <p>Retirement is irreversible and only available while paused and fully drained.</p>
          <p>
            {consequence ||
              (action === "scale" ? `Enter a whole number between ${min} and ${max}.` : "Select a replica to drain.")}
          </p>
        </fieldset>
        {change && !receipt && (
          <pre className="monospace inf-code-block" aria-label="Proposed deployment change">
            {JSON.stringify(change, null, 2)}
          </pre>
        )}
        {U.check(`I reviewed the ${action} change for ${dep.id} and its consequences.`, reviewed, setReviewed, {
          disabled: !change || busy || !!receipt,
        })}
        {error && <p role="alert">{error}</p>}
        {receipt && (
          <>
            <p role="status">
              Pass these exact arguments to <code>apply_deployment_change</code> before{" "}
              <time dateTime={receipt.expires_at}>{receipt.expires_at}</time>. Reuse the same key for retries.
            </p>
            <pre className="monospace inf-code-block" aria-label="apply_deployment_change arguments">
              {receipt.json}
            </pre>
            <U.CopyBtn btn text={receipt.json} label="Copy arguments" />
          </>
        )}
      </U.ModalShell>
    </>
  );
}
