// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useRef, useState } from "react";

import type { InferenceLifecycleReceipt } from "../types";

// Callers key the form by reviewer and target, and reset the review on every draft edit.
export function useInferenceApproval<R extends InferenceLifecycleReceipt>(
  valid: boolean,
  record: (signal: AbortSignal) => Promise<R>,
) {
  const [reviewed, setReviewed] = useState(false);
  const [receipt, setReceipt] = useState<R>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => {
    if (!receipt) return;
    const expires = Date.parse(receipt.expires_at);
    let timer: number;
    function checkExpiry() {
      const remaining = expires - Date.now();
      if (remaining > 0) timer = window.setTimeout(checkExpiry, Math.min(remaining, 2_147_483_647));
      else {
        setReceipt(undefined);
        setError("Approval expired. Review the spec again to record a new approval.");
      }
    }
    checkExpiry();
    return () => window.clearTimeout(timer);
  }, [receipt]);

  function reset() {
    setReviewed(false);
    setReceipt(undefined);
    setError("");
  }
  const canApprove = valid && reviewed && !receipt && !busy;
  async function submit() {
    if (!canApprove || pending.current) return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    setBusy(true);
    reset();
    try {
      const result = await record(ctrl.signal);
      if (ctrl.signal.aborted) return;
      if (
        !result.approval_id.trim() ||
        typeof result.expires_at !== "string" ||
        !(Date.parse(result.expires_at) > Date.now())
      ) {
        setError("No valid, unexpired approval was returned. Review the spec before trying again.");
        return;
      }
      setReceipt(result);
    } catch {
      if (!ctrl.signal.aborted) setError("Could not confirm approval. Review the spec before trying again.");
    } finally {
      pending.current = null;
      if (!ctrl.signal.aborted) setBusy(false);
    }
  }
  return { reviewed, setReviewed, receipt, busy, error, reset, canApprove, submit };
}
