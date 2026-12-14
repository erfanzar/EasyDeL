// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useRef, useState } from "react";

export const COALESCE_MS = 400;

export interface LiveRefreshOptions {
  subscribe: (
    onEvent: () => void,
    signal: AbortSignal,
    onConnectionChange: (connected: boolean) => void,
  ) => Promise<void>;
  onChange: () => void;
  active?: boolean;
}

export function useLiveRefresh({ subscribe, onChange, active = true }: LiveRefreshOptions): boolean {
  const [connected, setConnected] = useState(false);
  const savedOnChange = useRef(onChange);
  savedOnChange.current = onChange;

  useEffect(() => {
    if (!active) return setConnected(false);
    const controller = new AbortController();
    let timer: ReturnType<typeof globalThis.setTimeout> | undefined;
    const schedule = () => {
      if (timer !== undefined) return;
      timer = globalThis.setTimeout(() => {
        timer = undefined;
        savedOnChange.current();
      }, COALESCE_MS);
    };
    void subscribe(schedule, controller.signal, (next) => {
      if (!controller.signal.aborted) setConnected(next);
    });
    return () => {
      controller.abort();
      if (timer !== undefined) globalThis.clearTimeout(timer);
      setConnected(false);
    };
  }, [subscribe, active]);

  return connected;
}
