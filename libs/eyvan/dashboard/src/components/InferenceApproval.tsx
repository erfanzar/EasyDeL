// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ShieldCheck } from "lucide-react";
import { useState } from "react";

import type {
  CamelScope,
  InferenceApprovalReceipt,
  InferenceApprovalRequest,
  InferenceApprovalSpec,
  WorkflowRecord,
} from "../types";
import * as U from "./ui";
import { useInferenceApproval } from "./useInferenceApproval";

export interface InferenceApprovalAccess extends CamelScope {
  subject: string;
  approve: (request: InferenceApprovalRequest, signal: AbortSignal) => Promise<InferenceApprovalReceipt>;
}

type Props = { access: InferenceApprovalAccess; workflow: WorkflowRecord };

export function InferenceApproval({ access, workflow }: Props) {
  const [open, setOpen] = useState(false);
  if (
    access.orgId !== workflow.org_id ||
    access.projectId !== workflow.project_id ||
    workflow.archived ||
    workflow.mode !== "serve" ||
    !Number.isSafeInteger(workflow.latest_version) ||
    workflow.latest_version < 1
  )
    return null;
  return (
    <>
      {U.uiBtn(ShieldCheck, "Review MCP approval", () => setOpen(true), "sm")}
      {open && <ApprovalForm access={access} workflow={workflow} onClose={() => setOpen(false)} />}
    </>
  );
}

function ApprovalForm({ access, workflow, onClose }: Props & { onClose: () => void }) {
  const [draft, setDraft] = useState({
    name: workflow.name,
    slug: "",
    fleet: "",
    shape: "",
    pods: "1",
    min: "1",
    target: "1",
    max: "1",
    hourlyCost: "",
    evaluationWorkloadId: "",
    evaluationGeneration: "",
  });
  const version = workflow.latest_version;
  const pods = Number(draft.pods);
  const min = Number(draft.min);
  const target = Number(draft.target);
  const max = Number(draft.max);
  const workloadId = draft.evaluationWorkloadId.trim();
  const generationText = draft.evaluationGeneration.trim();
  const generation = Number(generationText);
  const evaluation =
    workloadId && /^\d+$/.test(generationText) && Number.isSafeInteger(generation) && generation > 0
      ? { workload_id: workloadId, generation }
      : undefined;
  const noPin = !workloadId && !generationText;
  const evaluationReview = noPin
    ? "This approval is not evaluation-backed."
    : evaluation
      ? `Evaluation workload ${evaluation.workload_id}, generation ${evaluation.generation}.`
      : "Enter both the evaluation workload ID and a positive integer generation, or leave both blank.";
  const spec: InferenceApprovalSpec = {
    ...(evaluation && { evaluation }),
    slug: draft.slug.trim().toLowerCase(),
    name: draft.name.trim(),
    max_hourly_cost: Number(draft.hourlyCost),
    engine_spec: { workflow_id: workflow.id, workflow_version: version },
    capacity_policy: { fleet: draft.fleet.trim(), shape: draft.shape.trim(), pods },
    autoscale_policy: { min_replicas: min, target_replicas: target, max_replicas: max },
  };
  const { fleet, shape } = spec.capacity_policy;
  const valid = Boolean(
    (noPin || evaluation) &&
      spec.name &&
      spec.name.length <= 160 &&
      /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(spec.slug) &&
      fleet &&
      shape &&
      Number.isFinite(spec.max_hourly_cost) &&
      spec.max_hourly_cost > 0 &&
      [draft.pods, draft.min, draft.target, draft.max].every((v) => /^\d+$/.test(v)) &&
      pods >= 1 &&
      pods <= 256 &&
      min <= target &&
      target <= max &&
      max >= 1 &&
      max <= 256,
  );
  const { reviewed, setReviewed, receipt, busy, error, reset, canApprove, submit } = useInferenceApproval(
    valid,
    async (signal) => {
      const { approval_id, expires_at, max_pods } = await access.approve(
        { ...spec, expected_subject: access.subject },
        signal,
      );
      if (!Number.isSafeInteger(max_pods)) throw new Error("Invalid pod limit");
      return { approval_id, expires_at, max_pods };
    },
  );
  const edit = (key: keyof typeof draft) => (value: string) => {
    if (busy) return;
    setDraft({ ...draft, [key]: value });
    reset();
  };

  const count = (key: keyof typeof draft, label: string, min = 1, max = 256) =>
    U.inp(label, draft[key], edit(key), { type: "number", min, max, step: 1, required: true });
  return (
    <U.ModalShell
      open
      title="Review MCP deployment approval"
      subtitle={`Signed in as ${access.subject}. This records a time-limited approval only. It creates no resources.`}
      className="modal inf-drawer"
      bodyClassName="modal-body inf-form"
      onClose={onClose}
      busy={busy}
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
      footer={
        <>
          {U.btn("Close", onClose, { dis: busy })}
          {U.submitBtn("Record approval", busy, "Recording…", { disabled: !canApprove })}
        </>
      }
    >
      <fieldset className="inf-fieldset" disabled={busy}>
        <legend>Priced, strict Spot pools only</legend>
        <p className="muted">
          {workflow.id}, pinned to latest workflow version {version}.
        </p>
        <div className="inf-grid-3">
          {U.inp("Deployment name", draft.name, edit("name"), { required: true, maxLength: 160 })}
          {U.inp("Slug", draft.slug, edit("slug"), { required: true, ph: "qwen-spot" })}
          {U.inp("Fleet", draft.fleet, edit("fleet"), { required: true })}
          {U.inp("Shape", draft.shape, edit("shape"), { required: true })}
          {count("pods", "Pods per replica")}
          {count("min", "Min replicas", 0)}
          {count("target", "Target replicas", 0)}
          {count("max", "Max replicas")}
        </div>
        {U.inp("Max hourly cost", draft.hourlyCost, edit("hourlyCost"), {
          type: "number",
          step: "any",
          min: 0,
          required: true,
        })}
        <p className="muted">
          Set a positive ceiling for the entire fleet’s declared hourly cost at the maximum replica count. This is not a
          total spend limit.
        </p>
      </fieldset>
      <fieldset className="inf-fieldset" disabled={busy}>
        <legend>Optional evaluation pin</legend>
        {U.inp("Evaluation workload ID", draft.evaluationWorkloadId, edit("evaluationWorkloadId"))}
        {U.inp("Evaluation generation", draft.evaluationGeneration, edit("evaluationGeneration"), {
          inputMode: "numeric",
        })}
        <p className="muted">
          Leave both fields blank for an approval without evaluation backing. With a pin, the server checks that the
          specified generation successfully evaluated the sealed training output for this exact revision. This is not
          proof of model quality.
        </p>
      </fieldset>
      <p>
        Pass this exact spec and the approval ID to <code>create_deployment</code> using your own MCP token. Only
        authorized humans can retrieve deployment keys from the deployment details page.
      </p>
      {valid ? (
        <pre className="monospace inf-code-block" aria-label="MCP deployment spec">
          {JSON.stringify(spec, null, 2)}
        </pre>
      ) : (
        <p className="muted">
          Fill all required fields. Use letters, digits and internal hyphens for the slug, and min ≤ target ≤ max for
          replicas.
        </p>
      )}
      {U.check(
        `I reviewed ${access.orgId}/${access.projectId}, ${workflow.id} v${version}, strict Spot fleet ${fleet}, shape ${shape}, ${pods} pods per replica and up to ${max} replicas (${pods * max} pods total) with a fleet hourly cost ceiling of ${draft.hourlyCost || "-"}. ${evaluationReview}`,
        reviewed,
        setReviewed,
        { disabled: !valid || busy || Boolean(receipt) },
      )}
      {error && <p role="alert">{error}</p>}
      {receipt && (
        <p role="status">
          Approval ID: <code>{receipt.approval_id}</code>. Expires{" "}
          <time dateTime={receipt.expires_at}>{receipt.expires_at}</time>. Max pods: {receipt.max_pods}.
        </p>
      )}
    </U.ModalShell>
  );
}
