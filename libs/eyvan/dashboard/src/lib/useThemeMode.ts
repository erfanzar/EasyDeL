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
