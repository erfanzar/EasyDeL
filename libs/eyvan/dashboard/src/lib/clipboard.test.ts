// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from "vitest";

import { copyTextToClipboard } from "./clipboard";

afterEach(() => {
  vi.restoreAllMocks();
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
});

describe("copyTextToClipboard", () => {
  it("writes through navigator.clipboard when available", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });

    await expect(copyTextToClipboard("eyvan dashboard")).resolves.toBe(true);
    expect(writeText).toHaveBeenCalledWith("eyvan dashboard");
  });

  it("falls back to an ephemeral textarea and removes it when Clipboard API fails", async () => {
    const writeText = vi.fn(async () => {
      throw new Error("permission denied");
    });
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    let capturedValue = "";
    const execCommand = vi.fn(() => {
      const area = document.querySelector("textarea");
      capturedValue = area?.value ?? "";
      return true;
    });
    Object.defineProperty(document, "execCommand", { configurable: true, value: execCommand });

    await expect(copyTextToClipboard("fallback text")).resolves.toBe(true);
    expect(execCommand).toHaveBeenCalledWith("copy");
    expect(capturedValue).toBe("fallback text");
    expect(document.querySelector("textarea")).toBeNull();
  });

  it("returns false and still cleans up the textarea when fallback throws", async () => {
    const execCommand = vi.fn(() => {
      throw new Error("unsupported");
    });
    Object.defineProperty(document, "execCommand", { configurable: true, value: execCommand });

    await expect(copyTextToClipboard("cannot copy")).resolves.toBe(false);
    expect(document.querySelector("textarea")).toBeNull();
  });
});
