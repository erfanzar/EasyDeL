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
}

const ATTACH_FALLBACK = "Unable to attach this machine.";
const EMPTY_FIELDS = { target: "", fleet: "", advanced: false, project: "", zone: "" };

export function AddTpuModal({
  open,
  client,
  onClose,
  onConnected,
  initial = null,
}: {
  open: boolean;
  client: AttachmentClient;
  onClose: () => void;
  onConnected: () => Promise<void>;
  initial?: AttachmentInput | null;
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

  const running = st.job?.status === "running";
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
      patch({ plan: null, error: null, job: null });
      return resetCopy();
    }
    if (!initial) return;
    setF({
      target: initial.target,
      advanced: initial.kind === "tpu",
      project: initial.project ?? "",
      zone: initial.zone ?? "",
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
  }, [client, initial, open, patch, resetCopy, setF]);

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

  const setField = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => {
    patchF({ [k]: v });
    patch({ plan: null, error: null });
  };
  const preview = async (e: FormEvent) => {
    e.preventDefault();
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
      subtitle="Attach an existing TPU VM or SSH host from your local plane. No hardware is created."
      onSubmit={(e) => void preview(e)}
      footer={
        <>
          {U.btn("Close", onClose, { dis: busy })}
          {!job && (
            <>
              {U.submitBtn("Preview", busy, "Preview", {
                kind: "secondary",
                busyIcon: LoaderCircle,
                sz: 14,
                disabled: busy || !f.target.trim(),
              })}
              {U.pb("Connect", () => void connect(), { dis: busy || !f.target.trim() })}
            </>
          )}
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
        Requires a local loopback development plane and fleet-admin access. Connect may install workers, open tunnels
        and restart the local plane/agent.
      </p>
      <U.FormError error={error} />
      {!job && (
        <>
          <div className="form-grid form-grid-two">
            {U.inp(f.advanced ? "TPU name" : "SSH host or IP", f.target, (v) => setField("target", v), {
              cls: "field field-wide",
              ph: f.advanced ? "existing-tpu-vm" : "user@203.0.113.20 or 203.0.113.20",
              required: true,
              disabled: busy,
              autoComplete: "off",
              spellCheck: false,
            })}
            {U.inp("Fleet name (optional)", f.fleet, (v) => setField("fleet", v), {
              cls: "field field-wide",
              ph: "Chosen automatically when empty",
              disabled: busy,
            })}
          </div>
          {U.check("Advanced: TPU name + project + zone", f.advanced, (v) => setField("advanced", v), {
            cls: "attachment-advanced",
            disabled: busy,
          })}
          {f.advanced && (
            <div className="form-grid form-grid-two">
              {U.inp("GCP project", f.project, (v) => setField("project", v), { disabled: busy })}
              {U.inp("Zone", f.zone, (v) => setField("zone", v), { ph: "us-east5-a", disabled: busy })}
            </div>
          )}
        </>
      )}
      {plan && !job && (
        <section className="attachment-preview" aria-label="Attachment preview">
          <h3>{plan.fleet}</h3>
          {U.kvGrid("attachment-facts", [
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
                <small>{a.mutates ? "change" : "read"}</small>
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
          {recent.map((c) => U.btn(`${c.target} · ${c.status}`, () => patch({ job: c }), { v: "g", key: c.id }))}
        </section>
      )}
      {!job && !plan && !error && (
        <p className="muted" role="note">
          {busy
            ? "Loading the read-only preview…"
            : "Preview is optional: it lists what Connect will change without changing anything."}
        </p>
      )}
    </U.ModalShell>
  );
}
