// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { observeThemeMode, readThemeMode, useThemeMode } from "./useThemeMode";

afterEach(() => {
  cleanup();
  delete document.documentElement.dataset.theme;
});

function Probe() {
  const theme = useThemeMode();
  return <output data-testid="theme">{theme}</output>;
}

describe("useThemeMode", () => {
  it("reads dark by default and light when data-theme is light", () => {
    expect(readThemeMode()).toBe("dark");
    document.documentElement.dataset.theme = "light";
    expect(readThemeMode()).toBe("light");
  });

  it("notifies imperative subscribers until disconnected", async () => {
    const onChange = vi.fn();
    const disconnect = observeThemeMode(onChange);

    document.documentElement.dataset.theme = "light";
    await waitFor(() => expect(onChange).toHaveBeenCalledWith("light"));

    disconnect();
    onChange.mockClear();
    document.documentElement.dataset.theme = "dark";
    await Promise.resolve();
    expect(onChange).not.toHaveBeenCalled();
  });

  it("keeps React components synchronized with document data-theme changes", async () => {
    render(<Probe />);
    expect(screen.getByTestId("theme").textContent).toBe("dark");

    document.documentElement.dataset.theme = "light";
    await waitFor(() => expect(screen.getByTestId("theme").textContent).toBe("light"));

    delete document.documentElement.dataset.theme;
    await waitFor(() => expect(screen.getByTestId("theme").textContent).toBe("dark"));
  });
});
