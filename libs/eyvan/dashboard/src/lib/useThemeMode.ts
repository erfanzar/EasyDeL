// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useState } from "react";

export type ThemeMode = "dark" | "light";

/** Read the active dashboard theme from `<html data-theme="...">`. */
export function readThemeMode(): ThemeMode {
  return typeof document !== "undefined" && document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

/**
 * Subscribe to `data-theme` attribute changes on `document.documentElement`.
 * Returns a cleanup callback that disconnects the observer.
 */
export function observeThemeMode(onChange: (theme: ThemeMode) => void): () => void {
  if (typeof document === "undefined" || typeof MutationObserver === "undefined") {
    return () => undefined;
  }
  const observer = new MutationObserver(() => {
    onChange(readThemeMode());
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => observer.disconnect();
}

/** Reactive hook tracking `<html data-theme="...">` across theme toggles. */
export function useThemeMode(): ThemeMode {
  const [theme, setTheme] = useState<ThemeMode>(readThemeMode);

  useEffect(() => {
    setTheme(readThemeMode());
    return observeThemeMode(setTheme);
  }, []);

  return theme;
}

/** Mount a HiDPI canvas that redraws on parent resize, window resize, and theme changes. */
export function mountResponsiveCanvas(
  canvas: HTMLCanvasElement,
  height: number,
  render: (ctx: CanvasRenderingContext2D, width: number, token: (name: string) => string) => void,
  minWidth = 220,
): () => void {
  const draw = () => {
    const width = Math.max(minWidth, canvas.parentElement?.clientWidth ?? 0);
    const ratio = globalThis.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const style = getComputedStyle(canvas);
    render(ctx, width, (name) => style.getPropertyValue(name).trim());
  };
  draw();
  const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(draw);
  if (canvas.parentElement) observer?.observe(canvas.parentElement);
  const disconnectTheme = observeThemeMode(draw);
  globalThis.addEventListener("resize", draw);
  return () => {
    observer?.disconnect();
    disconnectTheme();
    globalThis.removeEventListener("resize", draw);
  };
}
