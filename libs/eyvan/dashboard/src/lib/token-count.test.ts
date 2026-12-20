// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { MAX_TOKENS_LIMIT, parseTokenCount } from "./format";

describe("parseTokenCount", () => {
  it("treats an empty field as Auto", () => {
    expect(parseTokenCount("")).toEqual({ ok: true, value: null });
    expect(parseTokenCount("   ")).toEqual({ ok: true, value: null });
  });

  it("accepts any exact whole number, with or without separators", () => {
    expect(parseTokenCount("40000")).toEqual({ ok: true, value: 40_000 });
    expect(parseTokenCount("40,000")).toEqual({ ok: true, value: 40_000 });
    expect(parseTokenCount("1")).toEqual({ ok: true, value: 1 });
  });

  it("reads k and M shorthand the way context sizes are named", () => {
    expect(parseTokenCount("32k")).toEqual({ ok: true, value: 32_768 });
    expect(parseTokenCount("256K")).toEqual({ ok: true, value: 262_144 });
    expect(parseTokenCount("1M")).toEqual({ ok: true, value: 1_048_576 });
    expect(parseTokenCount("1.5k")).toEqual({ ok: true, value: 1_536 });
  });

  it("rejects garbage and raw decimals with a fix-it message", () => {
    for (const s of ["abc", "12x", "1000.5", "-5", "k"])
      expect(parseTokenCount(s)).toEqual({ ok: false, error: "Enter a whole number, like 32768 or 32k." });
  });

  it("enforces the control plane's range", () => {
    expect(parseTokenCount("0")).toEqual({ ok: false, error: "Use at least 1 token." });
    expect(parseTokenCount("2M")).toEqual({ ok: true, value: MAX_TOKENS_LIMIT });
    expect(parseTokenCount(String(MAX_TOKENS_LIMIT + 1))).toEqual({
      ok: false,
      error: "Use 2M (2,097,152) tokens or fewer.",
    });
  });
});
