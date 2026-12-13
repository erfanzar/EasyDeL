// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { MessageSquare, Send, Trash2 } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";

import { ApiError } from "../api/client";
import { formatDateTime } from "../lib/format";
import type { CollaborationNote, CollaborationNoteInput } from "../types";
import * as U from "./ui";

export interface TeamNotesPanelProps {
  targetType: "run" | "experiment";
  targetId: string;
  loadNotes: (targetType: "run" | "experiment", targetId: string, signal: AbortSignal) => Promise<CollaborationNote[]>;
  onCreateNote?: (input: CollaborationNoteInput) => Promise<CollaborationNote>;
  onDeleteNote?: (noteId: string) => Promise<void>;
  currentSubject?: string | null;
  canAdminister?: boolean;
  availableMetrics?: string[];
  collapsible?: boolean;
  defaultOpen?: boolean;
  refreshRevision?: number;
}

export function TeamNotesPanel({
  targetType,
  targetId,
  loadNotes,
  onCreateNote,
  onDeleteNote,
  currentSubject,
  canAdminister = false,
  availableMetrics = [],
  collapsible = false,
  defaultOpen = true,
  refreshRevision = 0,
}: TeamNotesPanelProps) {
  const targetKey = `${targetType}:${targetId}`;
  const activeKeyRef = useRef(targetKey);
  activeKeyRef.current = targetKey;

  const [open, setOpen] = useState(defaultOpen);
  const [notesState, setNotesState] = useState<{ targetKey: string; items: CollaborationNote[] } | null>(null);
  const [st, patch] = U.usePatch({
    unsupported: false,
    loadError: null as string | null,
    body: "",
    metricRef: "",
    stepRef: "",
    submitting: false,
    deletingId: null as string | null,
    formError: null as string | null,
  });

  useEffect(() => {
    patch({
      body: "",
      metricRef: "",
      stepRef: "",
      formError: null,
      loadError: null,
      unsupported: false,
      deletingId: null,
    });
  }, [targetKey, patch]);

  useEffect(() => {
    const controller = new AbortController();
    patch({ unsupported: false, loadError: null });
    loadNotes(targetType, targetId, controller.signal)
      .then((items) => !controller.signal.aborted && setNotesState({ targetKey, items }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError && (error.status === 404 || error.status === 405 || error.status === 501)) {
          patch({ unsupported: true });
        } else {
          patch({ loadError: error instanceof Error ? error.message : "Unable to load notes" });
        }
        setNotesState({ targetKey, items: [] });
      });
    return () => controller.abort();
  }, [loadNotes, targetType, targetId, targetKey, refreshRevision, patch]);

  const notes = notesState?.targetKey === targetKey ? notesState.items : null;
  if (st.unsupported) return null;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!onCreateNote) return;
    const trimmed = st.body.trim();
    if (!trimmed) return patch({ formError: "Write a note before posting." });
    const parsedStep = st.stepRef.trim() ? Number.parseInt(st.stepRef.trim(), 10) : null;
    if (st.stepRef.trim() && (parsedStep === null || !Number.isFinite(parsedStep) || parsedStep < 0)) {
      return patch({ formError: "Step reference must be a non-negative integer." });
    }
    const submittedKey = targetKey;
    patch({ submitting: true, formError: null });
    try {
      const created = await onCreateNote({
        target_type: targetType,
        target_id: targetId,
        body: trimmed,
        metric_ref: st.metricRef.trim() || null,
        step_ref: parsedStep,
      });
      if (activeKeyRef.current !== submittedKey) return;
      setNotesState((prev) => ({
        targetKey: submittedKey,
        items: [created, ...(prev?.targetKey === submittedKey ? prev.items : [])],
      }));
      patch({ body: "", metricRef: "", stepRef: "" });
    } catch (error) {
      if (activeKeyRef.current === submittedKey) {
        patch({ formError: error instanceof Error ? error.message : "Unable to post note" });
      }
    } finally {
      if (activeKeyRef.current === submittedKey) patch({ submitting: false });
    }
  };

  const handleDelete = async (noteId: string) => {
    if (!onDeleteNote) return;
    const submittedKey = targetKey;
    patch({ deletingId: noteId, formError: null });
    try {
      await onDeleteNote(noteId);
      if (activeKeyRef.current !== submittedKey) return;
      setNotesState((prev) =>
        prev?.targetKey === submittedKey
          ? { targetKey: submittedKey, items: prev.items.filter((item) => item.id !== noteId) }
          : prev,
      );
    } catch (error) {
      if (activeKeyRef.current === submittedKey) {
        patch({ formError: error instanceof Error ? error.message : "Unable to delete note" });
      }
    } finally {
      if (activeKeyRef.current === submittedKey) patch({ deletingId: null });
    }
  };

  const count = notes?.length ?? 0;
  const datalistId = `note-metrics-${targetType}-${targetId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;

  return (
    <section className="panel collab-notes-panel" aria-label="Team notes">
      <div className="panel-header">
        {collapsible ? (
          U.accordionBtn(
            open,
            () => setOpen((v) => !v),
            <>
              <MessageSquare size={14} aria-hidden="true" />
              <span className="metric-group-title">Team notes &amp; breakdowns</span>
            </>,
            { cls: "metric-group-toggle collab-notes-toggle", count },
          )
        ) : (
          <div className="collab-notes-heading">
            <MessageSquare size={15} aria-hidden="true" />
            <div>
              <h2>Team notes &amp; breakdowns</h2>
              <p>Observations, ablations, and metric references shared with collaborators</p>
            </div>
            <span className="panel-header-count">
              {count} {count === 1 ? "note" : "notes"}
            </span>
          </div>
        )}
      </div>

      {(!collapsible || open) && (
        <div className="collab-notes-body">
          <U.FormError error={st.loadError} />
          <U.FormError error={st.formError} />

          {onCreateNote && (
            <form className="collab-note-form" onSubmit={(e) => void handleSubmit(e)}>
              <label className="field">
                <span className="sr-only">Add team note</span>
                <textarea
                  rows={2}
                  placeholder="Log an observation, hypothesis, or breakdown…"
                  value={st.body}
                  disabled={st.submitting}
                  onChange={(e) => patch({ body: e.target.value })}
                />
              </label>
              <div className="collab-note-form-footer">
                <div className="collab-note-refs">
                  <label className="collab-inline-field">
                    <span>Metric</span>
                    <input
                      type="text"
                      list={availableMetrics.length ? datalistId : undefined}
                      placeholder="e.g. val/loss"
                      value={st.metricRef}
                      disabled={st.submitting}
                      onChange={(e) => patch({ metricRef: e.target.value })}
                    />
                  </label>
                  {availableMetrics.length > 0 && (
                    <datalist id={datalistId}>
                      {availableMetrics.slice(0, 64).map((key) => (
                        <option key={key} value={key} />
                      ))}
                    </datalist>
                  )}
                  <label className="collab-inline-field collab-step-field">
                    <span>Step</span>
                    <input
                      type="number"
                      min={0}
                      placeholder="optional"
                      value={st.stepRef}
                      disabled={st.submitting}
                      onChange={(e) => patch({ stepRef: e.target.value })}
                    />
                  </label>
                </div>
                {U.btn(st.submitting ? "Posting…" : "Post note", undefined, {
                  v: "p",
                  type: "submit",
                  icon: Send,
                  size: 13,
                  dis: st.submitting || !st.body.trim(),
                })}
              </div>
            </form>
          )}

          {notes === null ? (
            <p className="panel-note" role="status">
              Loading notes…
            </p>
          ) : notes.length === 0 ? (
            <p className="panel-note">No team notes yet. Share findings or pin a metric checkpoint above.</p>
          ) : (
            <ul className="collab-note-list">
              {notes.map((note) => {
                const canDelete = Boolean(
                  onDeleteNote && (canAdminister || (currentSubject && note.author === currentSubject)),
                );
                return (
                  <li key={note.id} className="collab-note-item">
                    <div className="collab-note-meta">
                      <span className="collab-owner-pill">{note.author}</span>
                      <time dateTime={note.created_at}>{formatDateTime(note.created_at)}</time>
                      {(note.metric_ref || note.step_ref !== null) && (
                        <span className="collab-metric-ref-badge monospace">
                          {note.metric_ref ?? "step"}
                          {note.step_ref !== null ? ` @ ${note.step_ref.toLocaleString()}` : ""}
                        </span>
                      )}
                      {canDelete &&
                        U.btn(null, () => void handleDelete(note.id), {
                          v: "i",
                          cls: "icon-button-small collab-note-delete",
                          icon: Trash2,
                          aria: `Delete note by ${note.author}`,
                          title: "Delete note",
                          dis: st.deletingId === note.id,
                        })}
                    </div>
                    <p className="collab-note-text">{note.body}</p>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
