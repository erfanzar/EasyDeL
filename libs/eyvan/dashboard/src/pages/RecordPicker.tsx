// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { SelectOpt } from "../components/ui";

const valueOf = (option: SelectOpt) => (typeof option === "string" ? option : option[0]);

/**
 * Picks one record by name. When the list cannot be read (`options` is undefined and nothing is loading)
 * it becomes a text field, so a failed read never blocks the form.
 */
export function RecordPicker(p: {
  label: string;
  typedLabel: string;
  name: string;
  value: string;
  onChange: (value: string) => void;
  options: readonly SelectOpt[] | undefined;
  loading?: boolean;
  disabled?: boolean;
  prompt: string;
  emptyText: string;
}) {
  if (!p.options && !p.loading)
    return (
      <label className="field">
        {p.typedLabel}
        <input
          required
          name={p.name}
          value={p.value}
          disabled={p.disabled}
          onChange={(e) => p.onChange(e.target.value)}
        />
      </label>
    );
  const options = p.options ?? [];
  // A record that has since disappeared must not stay selected.
  const known = options.some((o) => valueOf(o) === p.value);
  return (
    <label className="field">
      {p.label}
      <select
        required
        name={p.name}
        value={known ? p.value : ""}
        disabled={p.disabled || !options.length}
        onChange={(e) => p.onChange(e.target.value)}
      >
        <option value="">{options.length ? p.prompt : p.loading ? "Loading…" : p.emptyText}</option>
        {options.map((o) => (
          <option key={valueOf(o)} value={valueOf(o)}>
            {typeof o === "string" ? o : o[1]}
          </option>
        ))}
      </select>
    </label>
  );
}
