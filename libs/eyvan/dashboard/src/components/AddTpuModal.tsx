// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Copy, LoaderCircle, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";

import { copyTextToClipboard } from "../lib/clipboard";
import { errorMessage } from "../lib/errorDiagnostics";
import { useModalAccessibility } from "../lib/useModalAccessibility";
import type { AttachmentInput, AttachmentJob, AttachmentPlan, DiscoveredTpus } from "../types";
import { Field } from "./ui";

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

export function AddTpuModal({ open, client, onClose, onConnected, initial = null }: AddTpuModalProps) {
  const connectedRef = useRef(onConnected);
  connectedRef.current = onConnected;
  const [target, setTarget] = useState("");
  const [fleet, setFleet] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const [project, setProject] = useState("");
  const [zone, setZone] = useState("");
  const [plan, setPlan] = useState<AttachmentPlan | null>(null);
  const [job, setJob] = useState<AttachmentJob | null>(null);
  const [recent, setRecent] = useState<AttachmentJob[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [connectionWarning, setConnectionWarning] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const progressLogRef = useRef<HTMLPreElement | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const dialog = useModalAccessibility(open, onClose, busy);
  const running = job?.status === "running";
  const input: AttachmentInput = {
    target: target.trim(),
    kind: advanced ? "tpu" : "ssh",
    fleet: fleet.trim() || null,
    project: advanced ? project.trim() || null : null,
    zone: advanced ? zone.trim() || null : null,
  };

  useEffect(() => {
    if (!open) {
      setTarget("");
      setAdvanced(false);
      setProject("");
      setZone("");
      setFleet("");
      setPlan(null);
      setError(null);
      setJob(null);
      setCopied(false);
      return;
    }
    if (!initial) return;
    setTarget(initial.target);
    setAdvanced(initial.kind === "tpu");
    setProject(initial.project ?? "");
    setZone(initial.zone ?? "");
    setFleet(initial.fleet ?? "");
    setPlan(null);
    setError(null);
    const controller = new AbortController();
    setBusy(true);
    client
      .planAttachment(initial, controller.signal)
      .then((next) => !controller.signal.aborted && setPlan(next))
      .catch((failure: unknown) => !controller.signal.aborted && setError(errorMessage(failure, ATTACH_FALLBACK)))
      .finally(() => !controller.signal.aborted && setBusy(false));
    return () => {
      controller.abort();
      setBusy(false);
    };
  }, [client, initial, open]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    client
      .listAttachments(controller.signal)
      .then((jobs) => {
        if (controller.signal.aborted) return;
        setRecent(jobs);
        if (!initial) setJob((current) => current ?? jobs.find((c) => c.status === "running") ?? null);
      })
      .catch((failure: unknown) => !controller.signal.aborted && setError(errorMessage(failure, ATTACH_FALLBACK)));
    return () => controller.abort();
  }, [client, initial, open]);

  useEffect(() => {
    if (progressLogRef.current) progressLogRef.current.scrollTop = progressLogRef.current.scrollHeight;
  }, [job?.progress.length]);

  useEffect(
    () => () => {
      if (copyTimerRef.current) globalThis.clearTimeout(copyTimerRef.current);
    },
    [],
  );

  useEffect(() => {
    if (!job || job.status !== "running") return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await client.getAttachment(job.id, controller.signal);
        if (controller.signal.aborted) return;
        setJob(next);
        setConnectionWarning(null);
        if (next.status === "succeeded") {
          void connectedRef
            .current()
            .catch(() => setConnectionWarning("Connected. Refresh fleet inventory to see the new cell."));
        }
        if (next.status !== "running") return;
      } catch {
        if (controller.signal.aborted) return;
        setConnectionWarning(
          "Waiting for the local plane to reconnect. The attachment keeps running if the plane restarts.",
        );
      }
      if (!controller.signal.aborted) timer = globalThis.setTimeout(() => void poll(), 1500);
    };
    timer = globalThis.setTimeout(() => void poll(), 1500);
    return () => {
      controller.abort();
      globalThis.clearTimeout(timer);
    };
  }, [client, job?.id, job?.status]);

  if (!open) return null;

  const edit = (update: () => void) => {
    update();
    setPlan(null);
    setError(null);
  };

  const preview = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setPlan(null);
    try {
      setPlan(await client.planAttachment(input));
    } catch (failure) {
      setError(errorMessage(failure, ATTACH_FALLBACK));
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
    } catch (failure) {
      try {
        const jobs = await client.listAttachments();
        setRecent(jobs);
        const recovered = jobs.find((c) => c.target === input.target && c.status === "running");
        if (recovered) setJob(recovered);
        else setError(`${errorMessage(failure, ATTACH_FALLBACK)} Check recent attachments before trying again.`);
      } catch {
        setError(
          `${errorMessage(failure, ATTACH_FALLBACK)} Reopen Add TPU after the plane reconnects to recover the job.`,
        );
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
    <div className="modal-layer" role="presentation">
      <button
        className="modal-scrim"
        type="button"
        onClick={onClose}
        disabled={busy}
        aria-label="Close Add TPU dialog"
      />
      <div
        className="modal attachment-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="add-tpu-title"
        ref={dialog}
      >
        <div className="modal-header">
          <div>
            <h2 id="add-tpu-title">Add TPU</h2>
            <p>Attach an existing TPU VM or SSH host from your local plane. No hardware is created.</p>
          </div>
          <button className="icon-button" type="button" onClick={onClose} disabled={busy} aria-label="Close dialog">
            <X size={18} />
          </button>
        </div>
        <form onSubmit={(event) => void preview(event)}>
          <div className="modal-body">
            <p className="muted">
              Requires a local loopback development plane and fleet-admin access. Connect may install workers, open
              tunnels and restart the local plane/agent.
            </p>
            {error && (
              <div className="form-error" role="alert">
                {error}
              </div>
            )}
            {!job && (
              <>
                <div className="form-grid form-grid-two">
                  <Field label={advanced ? "TPU name" : "SSH host or IP"} className="field field-wide">
                    <input
                      value={target}
                      placeholder={advanced ? "existing-tpu-vm" : "user@203.0.113.20 or 203.0.113.20"}
                      onChange={(e) => edit(() => setTarget(e.target.value))}
                      required
                      disabled={busy}
                      autoComplete="off"
                      spellCheck={false}
                    />
                  </Field>
                  <Field label="Fleet name (optional)" className="field field-wide">
                    <input
                      value={fleet}
                      onChange={(e) => edit(() => setFleet(e.target.value))}
                      disabled={busy}
                      placeholder="Chosen automatically when empty"
                    />
                  </Field>
                </div>
                <label className="attachment-advanced">
                  <input
                    type="checkbox"
                    checked={advanced}
                    disabled={busy}
                    onChange={(e) => edit(() => setAdvanced(e.target.checked))}
                  />
                  Advanced: TPU name + project + zone
                </label>
                {advanced && (
                  <div className="form-grid form-grid-two">
                    <Field label="GCP project">
                      <input value={project} onChange={(e) => edit(() => setProject(e.target.value))} disabled={busy} />
                    </Field>
                    <Field label="Zone">
                      <input
                        value={zone}
                        placeholder="us-east5-a"
                        onChange={(e) => edit(() => setZone(e.target.value))}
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
                  {plan.actions.map((action, index) => (
                    <li key={`${index}-${action.step}`}>
                      <span className="monospace">{action.step}</span>
                      <span>{action.summary}</span>
                      <small>{action.mutates ? "change" : "read"}</small>
                    </li>
                  ))}
                </ol>
                {plan.limitations.map((limitation, index) => (
                  <p className="muted" key={index}>
                    {limitation}
                  </p>
                ))}
              </section>
            )}
            {job && (
              <section aria-label="Attachment progress">
                <p role="status">
                  {running ? "Connecting" : job.status === "succeeded" ? "Connected" : "Connection failed"} ·{" "}
                  {job.target}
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
                {job.error && (
                  <div className="form-error" role="alert">
                    {job.error}
                  </div>
                )}
                {job.status === "succeeded" && job.result && (
                  <div className="attachment-success">
                    <p>{job.result.ready ? "Fleet is ready." : "Fleet registered; readiness is not yet confirmed."}</p>
                    <div className="attachment-snippet">
                      <code>{snippet}</code>
                      <button
                        className="button button-secondary"
                        type="button"
                        aria-label="Copy init snippet"
                        onClick={() => {
                          void copyTextToClipboard(snippet).then((ok) => {
                            if (ok) {
                              setCopied(true);
                              if (copyTimerRef.current) globalThis.clearTimeout(copyTimerRef.current);
                              copyTimerRef.current = globalThis.setTimeout(() => setCopied(false), 1800);
                            } else setError("Could not copy. Select the snippet to copy it manually.");
                          });
                        }}
                      >
                        <Copy size={14} />
                        {copied ? "Copied" : "Copy"}
                      </button>
                    </div>
                    {job.result.limitations.map((limitation, index) => (
                      <p key={index}>{limitation}</p>
                    ))}
                  </div>
                )}
              </section>
            )}
            {connectionWarning && <p role="status">{connectionWarning}</p>}
            {running && (
              <p className="muted">
                You can close this dialog. The job continues on the plane's machine and can be reopened here.
              </p>
            )}
            {!job && recent.length > 0 && (
              <section aria-label="Recent attachments">
                <h3>Recent attachments</h3>
                {recent.map((candidate) => (
                  <button
                    className="button button-ghost"
                    type="button"
                    key={candidate.id}
                    onClick={() => setJob(candidate)}
                  >
                    {candidate.target} · {candidate.status}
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
          </div>
          <div className="modal-footer">
            <button className="button button-secondary" type="button" onClick={onClose} disabled={busy}>
              Close
            </button>
            {!job && (
              <>
                <button className="button button-secondary" type="submit" disabled={busy || !target.trim()}>
                  {busy && <LoaderCircle className="spin" size={14} />}Preview
                </button>
                <button
                  className="button button-primary"
                  type="button"
                  onClick={() => void connect()}
                  disabled={busy || !target.trim()}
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
                  setCopied(false);
                }}
              >
                Attach another
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
}
