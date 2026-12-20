// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export type PendingWrite = { intent: string; key: string };

// Review expiry requires another confirmation, not another write. Keep only the
// last uncertain request in component memory, never in browser storage.
export function reviewedWrite(previous: PendingWrite | null, ...identity: unknown[]): PendingWrite {
  const intent = JSON.stringify(identity);
  if (previous?.intent === intent) return previous;
  return { intent, key: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-") };
}
