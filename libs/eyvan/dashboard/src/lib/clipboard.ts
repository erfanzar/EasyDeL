// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Copy plain text to the system clipboard, preferring the async Clipboard API
 * and falling back to an offscreen read-only textarea + `execCommand("copy")`
 * for restricted or non-secure contexts.
 */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (globalThis.navigator?.clipboard?.writeText) {
      await globalThis.navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall back to a temporary textarea when the Clipboard API is unavailable or restricted.
  }
  if (typeof document === "undefined" || !document.body) return false;
  let area: HTMLTextAreaElement | null = null;
  try {
    area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    area?.remove();
  }
}

/** Track transient "copied" feedback by key with guaranteed unmount cleanup. */
export function useCopyFeedback(durationMs = 1600) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (timerRef.current) globalThis.clearTimeout(timerRef.current);
    },
    [],
  );
  const copy = useCallback(
    async (text: string, key = "default"): Promise<boolean> => {
      const ok = await copyTextToClipboard(text);
      if (ok) {
        setCopiedKey(key);
        if (timerRef.current) globalThis.clearTimeout(timerRef.current);
        timerRef.current = globalThis.setTimeout(() => setCopiedKey((c) => (c === key ? null : c)), durationMs);
      }
      return ok;
    },
    [durationMs],
  );
  const reset = useCallback(() => {
    if (timerRef.current) globalThis.clearTimeout(timerRef.current);
    setCopiedKey(null);
  }, []);
  return { copiedKey, copy, reset };
}
