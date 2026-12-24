// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export type PendingWrite = { intent: string; key: string };

// Review expiry requires another confirmation, not another write. Keep uncertain
// requests in component memory, never in browser storage.
export function reviewedWrite(
  pending: PendingWrite | Map<string, PendingWrite> | null,
  ...identity: unknown[]
): PendingWrite {
  const intent = JSON.stringify(identity);
  const previous = pending instanceof Map ? pending.get(intent) : pending;
  if (previous?.intent === intent) return previous;
  return { intent, key: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-") };
}

/** Both reviewed forms take UTC input, so their summaries read back in UTC too. */
export const utcTime = (value: string): string =>
  Number.isFinite(Date.parse(value)) ? `${new Date(value).toISOString().slice(0, 16).replace("T", " ")} UTC` : value;
