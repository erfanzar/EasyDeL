// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { LoaderCircle } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { Field, FormError, ModalShell, btn } from "./ui";

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  consequence: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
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
  cancelLabel = "Cancel",
  busy = false,
  error = null,
  destructive = true,
  confirmPhrase,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const [typed, setTyped] = useState("");
  const unlocked = confirmPhrase === undefined || typed.trim() === confirmPhrase;

  useEffect(() => {
    if (open) setTyped("");
  }, [confirmPhrase, open, title]);

  return (
    <ModalShell
      open={open}
      title={title}
      onClose={onCancel}
      busy={busy}
      className="modal modal-narrow"
      hideCloseButton
      scrimLabel={`Close ${title} dialog`}
      footer={
        <>
          {btn(cancelLabel, onCancel, { dis: busy })}
          <button
            className={destructive ? "button button-danger" : "button button-primary"}
            type="button"
            onClick={onConfirm}
            disabled={busy || !unlocked}
          >
            {busy && <LoaderCircle className="spin" size={16} aria-hidden="true" />}
            {busy ? "Working" : confirmLabel}
          </button>
        </>
      }
    >
      <FormError error={error} />
      <div className="confirm-consequence">{consequence}</div>
      {confirmPhrase !== undefined && (
        <Field
          className="field confirm-phrase"
          label={
            <>
              Type <strong>{confirmPhrase}</strong> to confirm
            </>
          }
        >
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
        </Field>
      )}
    </ModalShell>
  );
}
