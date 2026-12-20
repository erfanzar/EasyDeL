// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useId } from "react";

/** Parse a `json` hook input. Empty text means "use the default" (no value, no error). */
export function parseHookJson(raw: string): { value?: unknown; error?: string } {
  if (!raw.trim()) return {};
  try {
    return { value: JSON.parse(raw) as unknown };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return { error: `Not valid JSON: ${msg}. Use double quotes for keys and strings, e.g. {"lr": 0.001}.` };
  }
}

export const formatHookJson = (v: unknown) => (v == null ? "" : typeof v === "string" ? v : JSON.stringify(v, null, 2));

export function JsonTextarea(p: {
  label: string;
  value: string;
  onChange: (raw: string) => void;
  disabled?: boolean;
  error?: string;
}) {
  const errId = useId();
  return (
    <>
      <textarea
        className="wf-json-input"
        rows={4}
        spellCheck={false}
        aria-label={p.label}
        aria-invalid={p.error ? true : undefined}
        aria-describedby={p.error ? errId : undefined}
        disabled={p.disabled}
        value={p.value}
        onChange={(e) => p.onChange(e.target.value)}
      />
      {p.error && (
        <small id={errId} className="wf-json-error" role="alert">
          {p.error}
        </small>
      )}
    </>
  );
}
