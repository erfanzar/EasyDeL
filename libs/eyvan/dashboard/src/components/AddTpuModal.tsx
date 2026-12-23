// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Copy, LoaderCircle } from "lucide-react";
import { useEffect, useRef, type FormEvent } from "react";

import { useCopyFeedback } from "../lib/clipboard";
import { errorMessage } from "../lib/errorDiagnostics";
import type { AttachmentInput, AttachmentJob, AttachmentPlan, DiscoveredTpus } from "../types";
import * as U from "./ui";

export interface AttachmentClient {
  planAttachment: (input: AttachmentInput, signal?: AbortSignal) => Promise<AttachmentPlan>;
  startAttachment: (input: AttachmentInput) => Promise<AttachmentJob>;
  getAttachment: (id: string, signal?: AbortSignal) => Promise<AttachmentJob>;
  listAttachments: (signal?: AbortSignal) => Promise<AttachmentJob[]>;
  listDiscoveredTpus?: (signal?: AbortSignal) => Promise<DiscoveredTpus>;
  setDiscoveryAccounts?: (accounts: string[]) => Promise<void>;
}

const ATTACH_FALLBACK = "Unable to attach this machine.";
const EMPTY_FIELDS = {
  kind: null as AttachmentInput["kind"] | null,
  target: "",
  fleet: "",
  project: "",
  zone: "",
  account: "",
};
const KINDS = [
  ["tpu", "Google Cloud TPU", "A TPU VM that already exists in one of your projects"],
  ["ssh", "Machine over SSH", "Any host you can reach with SSH"],
] as const;
const JOB_STATUS = { running: "Connecting", succeeded: "Connected", failed: "Failed" } as const;
const JOB_HEADING = { running: "Connecting to", succeeded: "Connected to", failed: "Could not connect to" } as const;

export function AddTpuModal({
  open,
  client,
  onClose,
  onConnected,
  initial = null,
  accounts,
}: {
  open: boolean;
  client: AttachmentClient;
  onClose: () => void;
  onConnected: () => Promise<void>;
  initial?: AttachmentInput | null;
  /** Undefined for legacy discovery; an empty list means all identities are disabled. */
  accounts?: string[];
}) {
  const connectedRef = useRef(onConnected);
  connectedRef.current = onConnected;
  const [f, patchF, setF] = U.usePatch(EMPTY_FIELDS);
  const [st, patch] = U.usePatch({
    plan: null as AttachmentPlan | null,
    job: null as AttachmentJob | null,
    recent: [] as AttachmentJob[],
    busy: false,
    error: null as string | null,
    warning: null as string | null,
  });
  const { copiedKey, copy, reset: resetCopy } = useCopyFeedback(1800);
  const progressLogRef = useRef<HTMLPreElement | null>(null);
  const previewRef = useRef<HTMLElement | null>(null);

  const running = st.job?.status === "running";
  const isTpu = f.kind === "tpu";
  const invalidAccount = isTpu && accounts !== undefined && !accounts.includes(f.account);
  const needsProject = isTpu && Boolean(f.account);
  const canSubmit =
    !st.busy &&
    f.kind !== null &&
    Boolean(f.target.trim()) &&
    !invalidAccount &&
    (!needsProject || Boolean(f.project.trim()));
  const initialAllowed = initial?.kind !== "tpu" || accounts === undefined || accounts.includes(initial.account ?? "");
  const input: AttachmentInput = {
    target: f.target.trim(),
    kind: f.kind ?? "ssh",
    fleet: f.fleet.trim() || null,
    project: isTpu ? f.project.trim() || null : null,
    zone: isTpu ? f.zone.trim() || null : null,
    ...(isTpu && f.account ? { account: f.account } : {}),
  };

  useEffect(() => {
    if (!open) {
      setF(EMPTY_FIELDS);
      patch({ plan: null, error: null, job: null });
      return resetCopy();
    }
    if (!initial) return;
    if (!initialAllowed) return patch({ plan: null });
    setF({
      target: initial.target,
      kind: initial.kind,
      project: initial.project ?? "",
      zone: initial.zone ?? "",
      account: initial.account ?? "",
      fleet: initial.fleet ?? "",
    });
    const ctrl = new AbortController();
    patch({ plan: null, error: null, busy: true });
    client
      .planAttachment(initial, ctrl.signal)
      .then((plan) => !ctrl.signal.aborted && patch({ plan }))
      .catch((err: unknown) => !ctrl.signal.aborted && patch({ error: errorMessage(err, ATTACH_FALLBACK) }))
      .finally(() => !ctrl.signal.aborted && patch({ busy: false }));
    return () => {
      ctrl.abort();
      patch({ busy: false });
    };
  }, [client, initial, initialAllowed, open, patch, resetCopy, setF]);

  useEffect(() => {
    if (!open) return;
    const ctrl = new AbortController();
    client
      .listAttachments(ctrl.signal)
      .then((recent) => {
        if (!ctrl.signal.aborted)
          patch((p) => ({
            recent,
            ...(!initial ? { job: p.job ?? recent.find((c) => c.status === "running") ?? null } : {}),
          }));
      })
      .catch((err: unknown) => !ctrl.signal.aborted && patch({ error: errorMessage(err, ATTACH_FALLBACK) }));
    return () => ctrl.abort();
  }, [client, initial, open, patch]);

  useEffect(() => {
    if (progressLogRef.current) progressLogRef.current.scrollTop = progressLogRef.current.scrollHeight;
  }, [st.job?.progress.length]);

  // Checking replaces the button that had focus. Land on the list of changes, never on Connect.
  useEffect(() => {
    if (st.plan) previewRef.current?.focus();
  }, [st.plan]);

  useEffect(() => {
    if (!st.job || st.job.status !== "running") return;
    const jobId = st.job.id,
      ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await client.getAttachment(jobId, ctrl.signal);
        if (ctrl.signal.aborted) return;
        patch({ job: next, warning: null });
        if (next.status === "succeeded")
          void connectedRef
            .current()
            .catch(() => patch({ warning: "Connected. Refresh fleet inventory to see the new cell." }));
        if (next.status !== "running") return;
      } catch {
        if (ctrl.signal.aborted) return;
        patch({
          warning: "Waiting for the local plane to reconnect. The attachment keeps running if the plane restarts.",
        });
      }
      if (!ctrl.signal.aborted) timer = globalThis.setTimeout(() => void poll(), 1500);
    };
    timer = globalThis.setTimeout(() => void poll(), 1500);
    return () => {
      ctrl.abort();
      globalThis.clearTimeout(timer);
    };
  }, [client, patch, st.job?.id, st.job?.status]);

  const change = (next: Partial<typeof f>) => {
    patchF(next);
    patch({ plan: null, error: null });
  };
  const preview = async (e: FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    patch({ busy: true, error: null, plan: null });
    try {
      patch({ plan: await client.planAttachment(input) });
    } catch (err) {
      patch({ error: errorMessage(err, ATTACH_FALLBACK) });
    } finally {
      patch({ busy: false });
    }
  };
  const connect = async () => {
    if (!canSubmit || !st.plan) return;
    patch({ busy: true, error: null });
    try {
      const next = await client.startAttachment(input);
      patch({ job: next });
      if (next.status === "succeeded") await connectedRef.current();
    } catch (err) {
      try {
        const jobs = await client.listAttachments();
        const rec = jobs.find((c) => c.target === input.target && c.status === "running");
        patch(
          rec
            ? { recent: jobs, job: rec }
            : {
                recent: jobs,
                error: `${errorMessage(err, ATTACH_FALLBACK)} Check recent attachments before trying again.`,
              },
        );
      } catch {
        patch({
          error: `${errorMessage(err, ATTACH_FALLBACK)} Reopen Add TPU after the plane reconnects to recover the job.`,
        });
      }
    } finally {
      patch({ busy: false });
    }
  };

  const { plan, job, busy, error, recent, warning } = st;
  const snippet = job?.result ? `init(fleet=${JSON.stringify(job.result.fleet)})` : "";

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      busy={busy}
      className="modal attachment-modal"
      scrimLabel="Close Add TPU dialog"
      closeLabel="Close dialog"
      title="Add TPU"
      subtitle="Connect a machine that already exists. No hardware is created."
      onSubmit={(e) => void preview(e)}
      footer={
        <>
          {U.btn("Close", onClose, { dis: busy })}
          {!job &&
            (plan && !invalidAccount
              ? U.pb("Connect", () => void connect(), { dis: !canSubmit, key: "connect" })
              : U.submitBtn("Check connection", busy, "Checking", {
                  busyIcon: LoaderCircle,
                  sz: 14,
                  disabled: !canSubmit,
                }))}
          {job &&
            !running &&
            U.btn("Attach another", () => {
              patch({ job: null, plan: null, error: null });
              resetCopy();
            })}
        </>
      }
    >
      <p className="muted">
        This works only when the Eyvan control plane runs on this machine, and it needs fleet admin access. Connecting
        can install workers, open tunnels, and restart the local control plane and agent.
      </p>
      <U.FormError error={error} />
      {!job && (
        <div className="form-stack">
          <fieldset className="attachment-kinds" disabled={busy}>
            <legend>What do you want to add?</legend>
            {KINDS.map(([kind, label, detail]) => (
              <label key={kind}>
                <input
                  type="radio"
                  name="attachment-kind"
                  aria-label={label}
                  checked={f.kind === kind}
                  onChange={() => change({ kind, target: "" })}
                />
                <span>
                  <strong>{label}</strong>
                  <small>{detail}</small>
                </span>
              </label>
            ))}
          </fieldset>
          {f.kind &&
            U.inp(isTpu ? "TPU name" : "SSH host or IP", f.target, (target) => change({ target }), {
              ph: isTpu ? "existing-tpu-vm" : "user@203.0.113.20 or 203.0.113.20",
              required: true,
              disabled: busy,
              autoComplete: "off",
              spellCheck: false,
            })}
          {isTpu && (
            <>
              {accounts &&
                U.fieldSel("GCP account", invalidAccount ? "" : f.account, (v) => change({ account: v }), accounts, {
                  empty: accounts.length ? "Choose an enabled account" : "No enabled accounts",
                  disabled: busy || !accounts.length,
                  aria: "GCP account",
                  required: true,
                  hint: !accounts.length ? "Enable a discovery account to attach a TPU." : undefined,
                })}
              {U.inp("GCP project", f.project, (v) => change({ project: v }), {
                disabled: busy,
                required: needsProject,
              })}
              {U.inp("Zone", f.zone, (zone) => change({ zone }), { ph: "us-east5-a", disabled: busy })}
            </>
          )}
          {f.kind &&
            U.inp("Fleet name (optional)", f.fleet, (fleet) => change({ fleet }), {
              ph: "Chosen automatically when empty",
              disabled: busy,
            })}
        </div>
      )}
      {plan && !job && !invalidAccount && (
        <section className="attachment-preview" aria-label="Attachment preview" ref={previewRef} tabIndex={-1}>
          <h3>What Connect will do</h3>
          {U.kvGrid("attachment-facts", [
            ["Fleet", plan.fleet],
            ...(input.account ? [["Account", input.account] as const] : []),
            ["Shape", plan.summary.shape ?? "Unknown"],
            ["Hosts", String(plan.summary.hosts)],
            ["Capacity class", plan.summary.capacity_class ?? "Unknown"],
            ["Endpoint mode", plan.summary.endpoint_mode ?? "Unknown"],
          ])}
          <ol className="attachment-steps">
            {plan.actions.map((a, i) => (
              <li key={`${i}-${a.step}`}>
                <span className="monospace">{a.step}</span>
                <span>{a.summary}</span>
                <small>{a.mutates ? "Makes a change" : "Reads only"}</small>
              </li>
            ))}
          </ol>
          {plan.limitations.map((l, i) => (
            <p className="muted" key={i}>
              {l}
            </p>
          ))}
        </section>
      )}
      {job && (
        <section aria-label="Attachment progress">
          <p role="status">
            {JOB_HEADING[job.status]} {job.target}
          </p>
          <pre
            ref={progressLogRef}
            className="attachment-progress"
            role="log"
            aria-live="polite"
            aria-label="Connection log"
          >
            {job.progress.join("\n") || "Waiting for the attachment runner…"}
          </pre>
          <U.FormError error={job.error} />
          {job.status === "succeeded" && job.result && (
            <div className="attachment-success">
              <p>{job.result.ready ? "Fleet is ready." : "Fleet registered; readiness is not yet confirmed."}</p>
              <div className="attachment-snippet">
                <code>{snippet}</code>
                {U.btn(
                  copiedKey ? "Copied" : "Copy",
                  () =>
                    void copy(snippet).then(
                      (ok) => !ok && patch({ error: "Could not copy. Select the snippet to copy it manually." }),
                    ),
                  { icon: Copy, size: 14, aria: "Copy init snippet" },
                )}
              </div>
              {job.result.limitations.map((l, i) => (
                <p key={i}>{l}</p>
              ))}
            </div>
          )}
        </section>
      )}
      {warning && <p role="status">{warning}</p>}
      {running && (
        <p className="muted">
          You can close this dialog. The job continues on the plane&apos;s machine and can be reopened here.
        </p>
      )}
      {!job && recent.length > 0 && (
        <section aria-label="Recent attachments">
          <h3>Recent attachments</h3>
          {recent.map((c) =>
            U.btn(
              <>
                {c.target} <span className="muted">{JOB_STATUS[c.status]}</span>
              </>,
              () => patch({ job: c }),
              { v: "g", key: c.id },
            ),
          )}
        </section>
      )}
      {!job && !plan && !error && (
        <p className="muted" role="note">
          {busy
            ? "Checking the connection. Nothing is changed…"
            : "Check connection lists what will change, without changing anything. You can connect after that."}
        </p>
      )}
    </U.ModalShell>
  );
}
