// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";

/** Invoke `callback` every `intervalMs` while the tab is visible. */
export function useVisibilityPolling(callback: () => void, intervalMs: number, active = true): void {
  const savedRef = useRef(callback);
  savedRef.current = callback;
  useEffect(() => {
    if (!active) return;
    let interval: ReturnType<typeof globalThis.setInterval> | undefined;
    const tick = () => savedRef.current();
    const start = () => {
      interval ??= globalThis.setInterval(tick, intervalMs);
    };
    const stop = () => {
      if (interval === undefined) return;
      globalThis.clearInterval(interval);
      interval = undefined;
    };
    const onVis = () => {
      if (globalThis.document?.hidden) {
        stop();
      } else {
        tick();
        start();
      }
    };
    if (!globalThis.document?.hidden) start();
    globalThis.document?.addEventListener("visibilitychange", onVis);
    return () => {
      stop();
      globalThis.document?.removeEventListener("visibilitychange", onVis);
    };
  }, [intervalMs, active]);
}

export interface UsePolledResourceOptions<T> {
  enabled?: boolean;
  deps?: readonly unknown[];
  refreshRevision?: number;
  pollMs?: number;
  initialData?: T;
  /** Keep existing data visible during background reloads (default: true). */
  keepPreviousData?: boolean;
}

export interface PolledResourceState<T> {
  data: T | undefined;
  loading: boolean;
  error: Error | null;
  errorMessage: string | null;
  reload: () => void;
  setData: Dispatch<SetStateAction<T | undefined>>;
  setError: Dispatch<SetStateAction<Error | null>>;
}

export function errorMessageOf(error: unknown, fallback = "Unexpected error"): string {
  return error instanceof Error ? error.message : typeof error === "string" ? error : fallback;
}

/**
 * Shared AbortController-managed async loader with optional refresh-revision
 * triggers, visibility-aware polling, and manual reload. Replaces copy-pasted
 * `useEffect` + `AbortController` + loading/error state boilerplate across pages.
 */
export function usePolledResource<T>(
  loader: ((signal: AbortSignal) => Promise<T>) | undefined,
  options: UsePolledResourceOptions<T> = {},
): PolledResourceState<T> {
  const { enabled = true, deps = [], refreshRevision = 0, pollMs, initialData, keepPreviousData = true } = options;
  const [data, setData] = useState<T | undefined>(initialData);
  const [loading, setLoading] = useState<boolean>(Boolean(enabled && loader && initialData === undefined));
  const [error, setError] = useState<Error | null>(null);
  const [manualTick, setManualTick] = useState(0);

  const loaderRef = useRef(loader);
  loaderRef.current = loader;
  const abortRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);
  const hasDataRef = useRef(initialData !== undefined);
  hasDataRef.current = data !== undefined;

  const run = useCallback(
    (background: boolean) => {
      const fn = loaderRef.current;
      if (!enabled || !fn) {
        abortRef.current?.abort();
        setLoading(false);
        return;
      }
      const reqId = ++requestIdRef.current;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      if (!background && (!keepPreviousData || !hasDataRef.current)) {
        setLoading(true);
      }
      fn(controller.signal)
        .then((result) => {
          if (controller.signal.aborted || requestIdRef.current !== reqId) return;
          setData(result);
          setError(null);
          setLoading(false);
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted || requestIdRef.current !== reqId) return;
          setError(err instanceof Error ? err : new Error(errorMessageOf(err)));
          setLoading(false);
        });
    },
    [enabled, keepPreviousData],
  );

  // Deps key changes trigger a foreground load (resetting data if !keepPreviousData).
  useEffect(() => {
    if (!enabled || !loader) {
      abortRef.current?.abort();
      setLoading(false);
      return;
    }
    if (!keepPreviousData) setData(initialData);
    run(false);
    return () => {
      abortRef.current?.abort();
    };
  }, [enabled, loader, manualTick, ...deps]);

  // Parent refresh revisions refresh in background when data already exists.
  const prevRevRef = useRef(refreshRevision);
  useEffect(() => {
    if (prevRevRef.current === refreshRevision) return;
    prevRevRef.current = refreshRevision;
    if (enabled && loader) run(hasDataRef.current);
  }, [enabled, loader, refreshRevision, run]);

  useVisibilityPolling(() => run(true), pollMs ?? 30_000, Boolean(pollMs && pollMs > 0 && enabled && loader));

  const reload = useCallback(() => setManualTick((tick) => tick + 1), []);
  const setDataSafe: Dispatch<SetStateAction<T | undefined>> = useCallback((value) => {
    requestIdRef.current += 1;
    abortRef.current?.abort();
    setLoading(false);
    setData(value);
  }, []);

  return {
    data,
    loading,
    error,
    errorMessage: error ? error.message : null,
    reload,
    setData: setDataSafe,
    setError,
  };
}

/** Shared busy + error state wrapper for button/form async mutations. */
export function useAsyncAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async <T>(action: () => Promise<T>, fallbackError = "Action failed"): Promise<T | null> => {
    setBusy(true);
    setError(null);
    try {
      return await action();
    } catch (err) {
      setError(errorMessageOf(err, fallbackError));
      return null;
    } finally {
      setBusy(false);
    }
  }, []);

  return { busy, error, setError, clearError: useCallback(() => setError(null), []), run };
}

/** Keyed `usePolledResource` wrapper that clears stale data/errors whenever `key` changes. */
export function useKeyedQuery<K, R>(
  key: K | undefined,
  load: ((signal: AbortSignal) => Promise<R>) | undefined,
  fallback: string,
  opts: { enabled?: boolean; keep?: boolean; deps?: readonly unknown[] } = {},
) {
  const { enabled = true, keep = true, deps = [] } = opts;
  const wrapped = useMemo(
    () =>
      enabled && key !== undefined && load
        ? async (s: AbortSignal) => {
            try {
              return { key, data: await load(s), error: null as Error | null };
            } catch (err) {
              return { key, data: null as R | null, error: err instanceof Error ? err : new Error(fallback) };
            }
          }
        : undefined,
    [enabled, fallback, key, load],
  );
  const res = usePolledResource(wrapped, { enabled, keepPreviousData: keep, deps });
  const ok = enabled && key !== undefined && res.data?.key === key;
  return {
    data: ok ? res.data!.data : null,
    error: ok ? res.data!.error : null,
    errorMessage: ok ? (res.data!.error?.message ?? null) : null,
  };
}
