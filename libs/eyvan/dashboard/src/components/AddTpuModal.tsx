// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Copy, LoaderCircle } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";

import { useCopyFeedback } from "../lib/clipboard";
import { errorMessage } from "../lib/errorDiagnostics";
import type { AttachmentInput, AttachmentJob, AttachmentPlan, DiscoveredTpus } from "../types";
import { Field, FormError, ModalShell } from "./ui";

export interface AttachmentClient {
  planAttachment: (input: AttachmentInput, signal?: AbortSignal) => Promise<AttachmentPlan>;
  startAttachment: (input: AttachmentInput) => Promise<AttachmentJob>;
  getAttachment: (id: string, signal?: AbortSignal) => Promise<AttachmentJob>;
  listAttachments: (signal?: AbortSignal) => Promise<AttachmentJob[]>;
  listDiscoveredTpus?: (signal?: AbortSignal) => Promise<DiscoveredTpus>;
}

interface AddTpuModalProps {
  open: boolean;
  client: AttachmentClient;
  onClose: () => void;
  onConnected: () => Promise<void>;
  initial?: AttachmentInput | null;
}

const ATTACH_FALLBACK = "Unable to attach this machine.";
const EMPTY_FIELDS = { target: "", fleet: "", advanced: false, project: "", zone: "" };

export function AddTpuModal({ open, client, onClose, onConnected, initial = null }: AddTpuModalProps) {
  const connectedRef = useRef(onConnected);
  connectedRef.current = onConnected;
  const [f, setF] = useState(EMPTY_FIELDS);
  const [plan, setPlan] = useState<AttachmentPlan | null>(null);
  const [job, setJob] = useState<AttachmentJob | null>(null);
  const [recent, setRecent] = useState<AttachmentJob[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [connectionWarning, setConnectionWarning] = useState<string | null>(null);
  const { copiedKey, copy, reset: resetCopy } = useCopyFeedback(1800);
  const progressLogRef = useRef<HTMLPreElement | null>(null);

  const running = job?.status === "running";
  const input: AttachmentInput = {
    target: f.target.trim(),
    kind: f.advanced ? "tpu" : "ssh",
    fleet: f.fleet.trim() || null,
    project: f.advanced ? f.project.trim() || null : null,
    zone: f.advanced ? f.zone.trim() || null : null,
  };

  useEffect(() => {
    if (!open) {
      setF(EMPTY_FIELDS);
      setPlan(null);
      setError(null);
      setJob(null);
      resetCopy();
      return;
    }
    if (!initial) return;
    setF({
      target: initial.target,
      advanced: initial.kind === "tpu",
      project: initial.project ?? "",
      zone: initial.zone ?? "",
      fleet: initial.fleet ?? "",
    });
    setPlan(null);
    setError(null);
    const ctrl = new AbortController();
    setBusy(true);
    client
      .planAttachment(initial, ctrl.signal)
      .then((next) => !ctrl.signal.aborted && setPlan(next))
      .catch((err: unknown) => !ctrl.signal.aborted && setError(errorMessage(err, ATTACH_FALLBACK)))
      .finally(() => !ctrl.signal.aborted && setBusy(false));
    return () => {
      ctrl.abort();
      setBusy(false);
    };
  }, [client, initial, open, resetCopy]);

  useEffect(() => {
    if (!open) return;
    const ctrl = new AbortController();
    client
      .listAttachments(ctrl.signal)
      .then((jobs) => {
        if (ctrl.signal.aborted) return;
        setRecent(jobs);
        if (!initial) setJob((cur) => cur ?? jobs.find((c) => c.status === "running") ?? null);
      })
      .catch((err: unknown) => !ctrl.signal.aborted && setError(errorMessage(err, ATTACH_FALLBACK)));
    return () => ctrl.abort();
  }, [client, initial, open]);

  useEffect(() => {
    if (progressLogRef.current) progressLogRef.current.scrollTop = progressLogRef.current.scrollHeight;
  }, [job?.progress.length]);

  useEffect(() => {
    if (!job || job.status !== "running") return;
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await client.getAttachment(job.id, ctrl.signal);
        if (ctrl.signal.aborted) return;
        setJob(next);
        setConnectionWarning(null);
        if (next.status === "succeeded") {
          void connectedRef
            .current()
            .catch(() => setConnectionWarning("Connected. Refresh fleet inventory to see the new cell."));
        }
        if (next.status !== "running") return;
      } catch {
        if (ctrl.signal.aborted) return;
        setConnectionWarning(
          "Waiting for the local plane to reconnect. The attachment keeps running if the plane restarts.",
        );
      }
      if (!ctrl.signal.aborted) timer = globalThis.setTimeout(() => void poll(), 1500);
    };
    timer = globalThis.setTimeout(() => void poll(), 1500);
    return () => {
      ctrl.abort();
      globalThis.clearTimeout(timer);
    };
  }, [client, job?.id, job?.status]);

  const setField = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => {
    setF((cur) => ({ ...cur, [k]: v }));
    setPlan(null);
    setError(null);
  };

  const preview = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setPlan(null);
    try {
      setPlan(await client.planAttachment(input));
    } catch (err) {
      setError(errorMessage(err, ATTACH_FALLBACK));
    } finally {
      setBusy(false);
    }
  };

  const connect = async () => {
    setBusy(true);
    setError(null);
    try {
      const next = await client.startAttachment(input);
      setJob(next);
      if (next.status === "succeeded") await connectedRef.current();
    } catch (err) {
      try {
        const jobs = await client.listAttachments();
        setRecent(jobs);
        const recovered = jobs.find((c) => c.target === input.target && c.status === "running");
        if (recovered) setJob(recovered);
        else setError(`${errorMessage(err, ATTACH_FALLBACK)} Check recent attachments before trying again.`);
      } catch {
        setError(`${errorMessage(err, ATTACH_FALLBACK)} Reopen Add TPU after the plane reconnects to recover the job.`);
      }
    } finally {
      setBusy(false);
    }
  };

  const snippet = job?.result ? `init(fleet=${JSON.stringify(job.result.fleet)})` : "";
  const previewFacts = plan
    ? [
        ["Shape", plan.summary.shape ?? "Unknown"],
        ["Hosts", String(plan.summary.hosts)],
        ["Capacity class", plan.summary.capacity_class ?? "Unknown"],
        ["Endpoint mode", plan.summary.endpoint_mode ?? "Unknown"],
      ]
    : [];

  return (
    <ModalShell
      open={open}
      onClose={onClose}
      busy={busy}
      className="modal attachment-modal"
      scrimLabel="Close Add TPU dialog"
      closeLabel="Close dialog"
      title="Add TPU"
      subtitle="Attach an existing TPU VM or SSH host from your local plane. No hardware is created."
      onSubmit={(e) => void preview(e)}
      footer={
        <>
          <button className="button button-secondary" type="button" onClick={onClose} disabled={busy}>
            Close
          </button>
          {!job && (
            <>
              <button className="button button-secondary" type="submit" disabled={busy || !f.target.trim()}>
                {busy && <LoaderCircle className="spin" size={14} />}Preview
              </button>
              <button
                className="button button-primary"
                type="button"
                onClick={() => void connect()}
                disabled={busy || !f.target.trim()}
              >
                Connect
              </button>
            </>
          )}
          {job && !running && (
            <button
              className="button button-secondary"
              type="button"
              onClick={() => {
                setJob(null);
                setPlan(null);
                setError(null);
                resetCopy();
              }}
            >
              Attach another
            </button>
          )}
        </>
      }
    >
      <p className="muted">
        Requires a local loopback development plane and fleet-admin access. Connect may install workers, open tunnels
        and restart the local plane/agent.
      </p>
      <FormError error={error} />
      {!job && (
        <>
          <div className="form-grid form-grid-two">
            <Field label={f.advanced ? "TPU name" : "SSH host or IP"} className="field field-wide">
              <input
                value={f.target}
                placeholder={f.advanced ? "existing-tpu-vm" : "user@203.0.113.20 or 203.0.113.20"}
                onChange={(e) => setField("target", e.target.value)}
                required
                disabled={busy}
                autoComplete="off"
                spellCheck={false}
              />
            </Field>
            <Field label="Fleet name (optional)" className="field field-wide">
              <input
                value={f.fleet}
                onChange={(e) => setField("fleet", e.target.value)}
                disabled={busy}
                placeholder="Chosen automatically when empty"
              />
            </Field>
          </div>
          <label className="attachment-advanced">
            <input
              type="checkbox"
              checked={f.advanced}
              disabled={busy}
              onChange={(e) => setField("advanced", e.target.checked)}
            />
            Advanced: TPU name + project + zone
          </label>
          {f.advanced && (
            <div className="form-grid form-grid-two">
              <Field label="GCP project">
                <input value={f.project} onChange={(e) => setField("project", e.target.value)} disabled={busy} />
              </Field>
              <Field label="Zone">
                <input
                  value={f.zone}
                  placeholder="us-east5-a"
                  onChange={(e) => setField("zone", e.target.value)}
                  disabled={busy}
                />
              </Field>
            </div>
          )}
        </>
      )}
      {plan && !job && (
        <section className="attachment-preview" aria-label="Attachment preview">
          <h3>{plan.fleet}</h3>
          <dl className="attachment-facts">
            {previewFacts.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <ol className="attachment-steps">
            {plan.actions.map((action, i) => (
              <li key={`${i}-${action.step}`}>
                <span className="monospace">{action.step}</span>
                <span>{action.summary}</span>
                <small>{action.mutates ? "change" : "read"}</small>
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
            {running ? "Connecting" : job.status === "succeeded" ? "Connected" : "Connection failed"} · {job.target}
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
          <FormError error={job.error} />
          {job.status === "succeeded" && job.result && (
            <div className="attachment-success">
              <p>{job.result.ready ? "Fleet is ready." : "Fleet registered; readiness is not yet confirmed."}</p>
              <div className="attachment-snippet">
                <code>{snippet}</code>
                <button
                  className="button button-secondary"
                  type="button"
                  aria-label="Copy init snippet"
                  onClick={() =>
                    void copy(snippet).then(
                      (ok) => !ok && setError("Could not copy. Select the snippet to copy it manually."),
                    )
                  }
                >
                  <Copy size={14} />
                  {copiedKey ? "Copied" : "Copy"}
                </button>
              </div>
              {job.result.limitations.map((l, i) => (
                <p key={i}>{l}</p>
              ))}
            </div>
          )}
        </section>
      )}
      {connectionWarning && <p role="status">{connectionWarning}</p>}
      {running && (
        <p className="muted">
          You can close this dialog. The job continues on the plane&apos;s machine and can be reopened here.
        </p>
      )}
      {!job && recent.length > 0 && (
        <section aria-label="Recent attachments">
          <h3>Recent attachments</h3>
          {recent.map((c) => (
            <button className="button button-ghost" type="button" key={c.id} onClick={() => setJob(c)}>
              {c.target} · {c.status}
            </button>
          ))}
        </section>
      )}
      {!job && !plan && !error && (
        <p className="muted" role="note">
          {busy
            ? "Loading the read-only preview…"
            : "Preview is optional: it lists what Connect will change without changing anything."}
        </p>
      )}
    </ModalShell>
  );
}
