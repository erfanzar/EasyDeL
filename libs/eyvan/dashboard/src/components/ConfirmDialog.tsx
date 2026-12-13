// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { LoaderCircle } from "lucide-react";
import { useEffect, useId, useState, type ReactNode } from "react";

import { useModalAccessibility } from "../lib/useModalAccessibility";
import { FormError } from "./ui";

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  consequence: ReactNode;
  confirmLabel: string;
  busy?: boolean;
  error?: string | null;
  destructive?: boolean;
  confirmPhrase?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmDialog({
  open,
  title,
  consequence,
  confirmLabel,
  busy = false,
  error = null,
  destructive = true,
  confirmPhrase,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const dialogRef = useModalAccessibility(open, onCancel, busy);
  const titleId = useId();
  const [typed, setTyped] = useState("");
  const unlocked = confirmPhrase === undefined || typed.trim() === confirmPhrase;

  useEffect(() => {
    if (open) setTyped("");
  }, [confirmPhrase, open, title]);

  if (!open) return null;

  return (
    <div className="modal-layer" role="presentation">
      <button
        className="modal-scrim"
        type="button"
        tabIndex={-1}
        onClick={onCancel}
        disabled={busy}
        aria-label={`Close ${title} dialog`}
      />
      <div className="modal modal-narrow" role="dialog" aria-modal="true" aria-labelledby={titleId} ref={dialogRef}>
        <div className="modal-header">
          <div>
            <h2 id={titleId}>{title}</h2>
          </div>
        </div>
        <div className="modal-body">
          <FormError error={error} />
          <div className="confirm-consequence">{consequence}</div>
          {confirmPhrase !== undefined && (
            <label className="field confirm-phrase">
              <span>
                Type <strong>{confirmPhrase}</strong> to confirm
              </span>
              <input
                value={typed}
                onChange={(e) => setTyped(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && unlocked && !busy) {
                    e.preventDefault();
                    onConfirm();
                  }
                }}
                disabled={busy}
                autoComplete="off"
                spellCheck={false}
              />
            </label>
          )}
        </div>
        <div className="modal-footer">
          <button className="button button-secondary" type="button" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button
            className={destructive ? "button button-danger" : "button button-primary"}
            type="button"
            onClick={onConfirm}
            disabled={busy || !unlocked}
          >
            {busy && <LoaderCircle className="spin" size={16} aria-hidden="true" />}
            {busy ? "Working" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
