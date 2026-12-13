// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, RefreshCw, SquareTerminal, X } from "lucide-react";
import { useCallback, useEffect, useId, useRef } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import type { FleetInitScriptDocument } from "../types";
import { ConfirmDialog } from "./ConfirmDialog";
import * as U from "./ui";

export interface FleetInitScriptClient {
  getFleetInitScript: (fleet: string, signal?: AbortSignal) => Promise<FleetInitScriptDocument>;
  setFleetInitScript: (fleet: string, script: string, signal?: AbortSignal) => Promise<FleetInitScriptDocument>;
}

interface FleetInitScriptProps {
  fleet: string;
  client: FleetInitScriptClient;
  onClose?: () => void;
}

const encoder = new TextEncoder();

export function FleetInitScript({ fleet, client, onClose }: FleetInitScriptProps) {
  const editorId = useId(),
    counterId = useId(),
    sequence = useRef(0),
    loadController = useRef<AbortController | null>(null);
  const [st, patch] = U.usePatch({
    doc: null as FleetInitScriptDocument | null,
    draft: "",
    loading: true,
    loadError: null as string | null,
    confirm: null as "save" | "remove" | null,
    saving: false,
    saveError: null as string | null,
    notice: null as string | null,
  });

  const load = useCallback(() => {
    loadController.current?.abort();
    const controller = new AbortController();
    loadController.current = controller;
    const ticket = ++sequence.current;
    patch({ loading: true, loadError: null });
    client
      .getFleetInitScript(fleet, controller.signal)
      .then((next) => ticket === sequence.current && patch({ doc: next, draft: next.script }))
      .catch(
        (error: unknown) =>
          ticket === sequence.current &&
          patch({ loadError: errorMessage(error, "Could not read this fleet's init script") }),
      )
      .finally(() => ticket === sequence.current && patch({ loading: false }));
  }, [client, fleet, patch]);

  useEffect(() => {
    patch({ doc: null, draft: "", notice: null, confirm: null, saveError: null });
    load();
    return () => {
      loadController.current?.abort();
      sequence.current += 1;
    };
  }, [load, patch]);

  const submit = (script: string, kind: "save" | "remove") => {
    loadController.current?.abort();
    const ticket = ++sequence.current;
    patch({ saving: true, saveError: null, notice: null });
    client
      .setFleetInitScript(fleet, script)
      .then((next) => {
        if (ticket !== sequence.current) return;
        patch({
          doc: next,
          draft: next.script,
          loading: false,
          loadError: null,
          confirm: null,
          notice:
            kind === "remove"
              ? `Removed. New hosts of ${fleet} start without it; existing cells are replaced as they become idle.`
              : `Saved. New hosts of ${fleet} run this script; existing cells are replaced as they become idle.`,
        });
      })
      .catch(
        (error: unknown) =>
          ticket === sequence.current && patch({ saveError: errorMessage(error, "Could not save the init script") }),
      )
      .finally(() => ticket === sequence.current && patch({ saving: false }));
  };

  const { doc, draft, loading, saving, confirm } = st;
  const bytes = encoder.encode(draft).length,
    maxBytes = doc?.max_bytes ?? 0,
    overLimit = doc !== null && bytes > maxBytes,
    editable = doc !== null && doc.supported && !saving,
    changed = doc !== null && draft !== doc.script;

  return (
    <U.Panel
      className="data-panel fleet-init-script"
      ariaLabel={`Init script for ${fleet}`}
      title={`Init script · ${fleet}`}
      subtitle="Bash run as root on every new host of this fleet, before its worker starts"
      actions={
        <>
          <button className="button button-ghost" type="button" onClick={load} disabled={loading || saving}>
            <RefreshCw className={loading ? "spin" : undefined} size={15} aria-hidden="true" />
            Reload
          </button>
          {onClose && U.btn(null, onClose, { v: "i", icon: X, size: 16, aria: "Close init script" })}
        </>
      }
    >
      <div className="fleet-init-body">
        <p className="form-note">
          Runs with <code>bash</code> as root on each <strong>new</strong> host, after the worker environment exists and
          before the worker starts, with stdin from <code>/dev/null</code>. A non-zero exit fails that host&apos;s
          setup. Saving a changed script changes the pool template: existing cells are replaced as they become idle (a
          cell running a job is never drained for this) and new cells run the new script. Re-applying the fleet YAML (
          <code>eyvan up</code>) keeps this script.
        </p>
        <U.FormError error={st.loadError} />
        {doc && !doc.supported && (
          <div className="fleet-init-warning" role="alert">
            <AlertTriangle size={16} aria-hidden="true" />
            <div>
              <strong>This fleet cannot run an init script.</strong>
              <ul>
                {doc.unsupported_reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
        {doc && !doc.consistent && (
          <div className="fleet-init-warning" role="status">
            <AlertTriangle size={16} aria-hidden="true" />
            <span>
              The pools of this fleet carry different init scripts (their YAML was edited by hand). One of them is
              shown; saving writes this script to every pool.
            </span>
          </div>
        )}
        {doc === null && loading && <p className="muted">Reading the init script…</p>}
        {doc && (
          <>
            <div className="field">
              <label htmlFor={editorId}>
                <span>
                  <SquareTerminal size={13} aria-hidden="true" /> Script (bash)
                </span>
              </label>
              <textarea
                id={editorId}
                className="fleet-init-editor"
                value={draft}
                onChange={(e) => patch({ draft: e.target.value, notice: null })}
                disabled={!editable}
                spellCheck={false}
                autoComplete="off"
                autoCapitalize="off"
                wrap="off"
                rows={14}
                placeholder={doc.supported ? "pip install -r requirements.txt" : undefined}
                aria-describedby={counterId}
              />
            </div>
            <div className="fleet-init-meta">
              <span id={counterId} className={overLimit ? "fleet-init-over" : undefined}>
                {bytes} / {maxBytes} bytes{overLimit ? " — over the limit" : ""}
              </span>
              {changed && <span>Unsaved changes</span>}
            </div>
            {doc.other_init_commands.length > 0 && (
              <section className="fleet-init-yaml" aria-label="Also runs (from fleet YAML)">
                <h3>Also runs (from fleet YAML)</h3>
                <p className="muted">Declared in the fleet YAML; read-only here. Change them there.</p>
                <ul>
                  {doc.other_init_commands.map((command) => (
                    <li key={command}>
                      <code>{command}</code>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </>
        )}
        {st.notice && (
          <div className="inline-notice" role="status">
            {st.notice}
          </div>
        )}
      </div>
      <div className="fleet-init-actions">
        {U.btn("Remove script", () => patch({ saveError: null, confirm: "remove" }), {
          dis: !(doc !== null && doc.script !== "" && !saving),
        })}
        {U.pb("Save script", () => patch({ saveError: null, confirm: draft.trim() === "" ? "remove" : "save" }), {
          dis: !(editable && changed && !overLimit),
        })}
      </div>
      <ConfirmDialog
        open={confirm !== null}
        title={confirm === "remove" ? `Remove the init script of ${fleet}?` : `Save the init script of ${fleet}?`}
        confirmLabel={confirm === "remove" ? "Remove" : "Save"}
        destructive={confirm === "remove"}
        busy={saving}
        error={st.saveError}
        consequence={
          <p>
            Every pool of <strong>{fleet}</strong>{" "}
            {confirm === "remove"
              ? "drops the script and gets a new template. Existing idle cells are replaced; a cell running a job is never drained for this. New cells start without it. Init commands from the fleet YAML still run."
              : "gets this script and a new template. Existing idle cells are replaced; a cell running a job is never drained for this. Every new cell runs the new script before its worker starts, and a non-zero exit fails that host's setup."}
          </p>
        }
        onConfirm={() => submit(confirm === "remove" ? "" : draft, confirm ?? "save")}
        onCancel={() => patch({ confirm: null, saveError: null })}
      />
    </U.Panel>
  );
}
