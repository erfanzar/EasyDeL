// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

/** Colorblind-safe, high-contrast palette tuned for dark and light console surfaces. */
export const COMPARE_RUN_PALETTE_DARK = [
  "#38a3ff",
  "#9ece6a",
  "#f7768e",
  "#bb9af7",
  "#ff9e64",
  "#73daca",
  "#fbbf24",
  "#7aa2f7",
];

export const COMPARE_RUN_PALETTE_LIGHT = [
  "#0055d4",
  "#116329",
  "#cf222e",
  "#8250df",
  "#c2410c",
  "#0e7490",
  "#b45309",
  "#047857",
];

export function compareRunColor(index: number, theme: "dark" | "light" = "dark"): string {
  const palette = theme === "light" ? COMPARE_RUN_PALETTE_LIGHT : COMPARE_RUN_PALETTE_DARK;
  return palette[index % palette.length];
}
