// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getMockRun } from "../api/mockData";
import type { BlobRef, RunTable, RunTableOptions, RunTableResponse } from "../types";
import { RunMedia } from "./RunMedia";

const run = {
  ...getMockRun("pong-seed-3")!,
  table_keys: ["eval/rollouts", "eval/summary"],
};

const sampleBlob: BlobRef = {
  sha256: "a".repeat(64),
  content_type: "image/png",
  bytes: 2048,
  available: true,
};

function makeLongPrompt(index: number): string {
  const prefix = `Row ${index} prompt header with <b>literal html</b>.\n`;
  const filler = "Solve the recurrence relation carefully and verify every boundary case. ".repeat(175);
  const tail = ` END_OF_LONG_PROMPT_SENTINEL_${index}`;
  return (prefix + filler).slice(0, 12400 - tail.length) + tail;
}

function makeRichTable(step = 100): RunTable {
  return {
    key: "eval/rollouts",
    step,
    t: 1_700_000_000,
    steps: [50, 100],
    columns: [
      "STEP",
      "SOURCE",
      "SAMPLE_IDX",
      "COMPLETION_LENGTH",
      "GENERATION_TIME",
      "PROMPT",
      "REASONING",
      "TOOL_CALLS",
      "ARTIFACT",
    ],
    rows: [
      [
        step,
        "math_hard",
        0,
        4096,
        12.4,
        makeLongPrompt(1),
        "Line 1: analyze problem\nLine 2: check invariant\nLine 3: conclude",
        '[{"name":"bash","args":{"cmd":"pytest -q"}}]',
        sampleBlob,
      ],
      [
        step,
        "code_easy",
        1,
        512,
        3.1,
        makeLongPrompt(2),
        "Line 1: quick check\nLine 2: done",
        '{"status":"ok","score":1}',
        null,
      ],
    ],
  };
}

function makeLargeTable(count = 60, key = "eval/rollouts", step = 100): RunTable {
  return {
    key,
    step,
    t: 1_700_000_000,
    steps: [50, 100],
    columns: ["STEP", "SOURCE", "SAMPLE_IDX", "PROMPT"],
    rows: Array.from({ length: count }, (_, idx) => [
      step,
      idx < 20 ? "math_hard" : "code_easy",
      idx,
      `Prompt text for sample #${idx + 1} (${idx < 20 ? "algebra" : "python"})`,
    ]),
  };
}

function createProps(
  tableLoader: (id: string, options: RunTableOptions, signal: AbortSignal) => Promise<RunTableResponse>,
) {
  return {
    run,
    loadTable: vi.fn(tableLoader),
    loadMedia: vi.fn(async () => ({ media: [], total: 0 })),
    loadBlob: vi.fn(async () => new Blob(["png"], { type: "image/png" })),
    revision: 0,
    onRetry: () => {},
  };
}

beforeEach(() => {
  vi.stubGlobal(
    "URL",
    class extends URL {
      static createObjectURL = vi.fn(() => "blob:run-media-test");
      static revokeObjectURL = vi.fn();
    },
  );
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("RunMedia tables overhaul", () => {
  it("clamps long/multi-line cells with char badges while keeping short scalars compact and literal", async () => {
    const richTable = makeRichTable();
    const props = createProps(async (_id, options) => {
      if (!options.key) return { keys: [{ key: "eval/rollouts", count: 2, last_step: 100 }] };
      return richTable;
    });

    const view = render(<RunMedia {...props} />);
    await screen.findByText("math_hard");

    const table = screen.getByRole("table");
    const bodyRows = within(table).getAllByRole("row").slice(1);
    expect(bodyRows).toHaveLength(2);

    // Long prompt cell uses 4-line clamped preview + muted char badge and does NOT dump the 12.4k tail into <td>.
    const firstRow = bodyRows[0];
    const previews = firstRow.querySelectorAll(".tracking-cell-preview");
    expect(previews.length).toBeGreaterThanOrEqual(2);
    expect(within(firstRow).getByText("12.4k chars")).toBeDefined();
    expect(firstRow.textContent).not.toContain("END_OF_LONG_PROMPT_SENTINEL_1");

    // HTML-like text stays literal (never parsed into DOM tags).
    expect(firstRow.textContent).toContain("<b>literal html</b>");
    expect(view.container.querySelector("td b")).toBeNull();

    // Short scalar and numeric cells use compact scalar classes.
    expect(firstRow.querySelectorAll("td.tracking-cell-scalar").length).toBeGreaterThanOrEqual(5);
    expect(firstRow.querySelectorAll("td.tracking-cell-numeric").length).toBeGreaterThanOrEqual(4);
  });

  it("opens full Row Inspector modal on row click with untruncated text, pretty JSON, copy, Prev/Next, and Close", async () => {
    const writeText = vi.fn(async (text: string) => {
      void text;
    });
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });

    const richTable = makeRichTable();
    const props = createProps(async (_id, options) => {
      if (!options.key) return { keys: [{ key: "eval/rollouts", count: 2, last_step: 100 }] };
      return richTable;
    });

    render(<RunMedia {...props} />);
    const mathCell = await screen.findByText("math_hard");
    fireEvent.click(mathCell.closest("tr")!);

    const dialog = await screen.findByRole("dialog", { name: "Row #1 inspector" });
    expect(dialog.className).toContain("tracking-media-dialog");
    expect(dialog.className).toContain("tracking-row-dialog");
    expect(within(dialog).getByRole("heading", { name: "Row #1" })).toBeDefined();
    expect(within(dialog).getByText("Step 100")).toBeDefined();

    // Metadata grid displays short scalar fields.
    const metaGrid = within(dialog).getByLabelText("Row metadata");
    expect(within(metaGrid).getByText("math_hard")).toBeDefined();
    expect(within(metaGrid).getByText("4096")).toBeDefined();

    // Full untruncated 12.4k prompt text (including tail sentinel) is visible in <pre>.
    expect(dialog.textContent).toContain("END_OF_LONG_PROMPT_SENTINEL_1");
    expect(within(dialog).getByText("12.4k chars")).toBeDefined();
    expect(within(dialog).getByText("2 lines")).toBeDefined();

    // Valid JSON string renders pretty-printed by default and toggles to raw.
    expect(dialog.textContent).toContain('"cmd": "pytest -q"');
    fireEvent.click(within(dialog).getByRole("button", { name: "Raw" }));
    expect(dialog.textContent).toContain('[{"name":"bash","args":{"cmd":"pytest -q"}}]');

    // Per-field Copy and header Copy JSON write to clipboard.
    fireEvent.click(within(dialog).getByRole("button", { name: "Copy PROMPT" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(richTable.rows[0][5]));
    fireEvent.click(within(dialog).getByRole("button", { name: "Copy JSON" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(2));
    expect(writeText.mock.calls[1][0]).toContain('"SOURCE": "math_hard"');

    // Previous row disabled on Row #1; Next row advances to Row #2.
    const prevBtn = within(dialog).getByRole("button", { name: "Previous row" }) as HTMLButtonElement;
    const nextBtn = within(dialog).getByRole("button", { name: "Next row" }) as HTMLButtonElement;
    expect(prevBtn.disabled).toBe(true);
    expect(nextBtn.disabled).toBe(false);

    fireEvent.click(nextBtn);
    expect(await screen.findByRole("dialog", { name: "Row #2 inspector" })).toBeDefined();
    expect(screen.getByRole("dialog", { name: "Row #2 inspector" }).textContent).toContain(
      "END_OF_LONG_PROMPT_SENTINEL_2",
    );

    // Keyboard ArrowLeft steps back to Row #1.
    fireEvent.keyDown(screen.getByRole("dialog", { name: "Row #2 inspector" }), { key: "ArrowLeft" });
    expect(await screen.findByRole("dialog", { name: "Row #1 inspector" })).toBeDefined();

    // Close button dismisses the modal cleanly.
    fireEvent.click(
      within(screen.getByRole("dialog", { name: "Row #1 inspector" })).getByRole("button", { name: "Close" }),
    );
    expect(screen.queryByRole("dialog", { name: /Row #/ })).toBeNull();
  });

  it("supports client-side row search, pagination, page-size switching, and page reset on key/step/filter change", async () => {
    const props = createProps(async (_id, options) => {
      if (!options.key) {
        return {
          keys: [
            { key: "eval/rollouts", count: 60, last_step: 100 },
            { key: "eval/summary", count: 5, last_step: 100 },
          ],
        };
      }
      if (options.key === "eval/summary") return makeLargeTable(5, "eval/summary", 100);
      return makeLargeTable(60, "eval/rollouts", options.step ?? 100);
    });

    render(<RunMedia {...props} />);
    await screen.findByText("Showing 1–25 of 60 rows");
    expect(screen.getByText("1 / 3")).toBeDefined();
    expect(within(screen.getByRole("table")).getAllByRole("row").slice(1)).toHaveLength(25);

    // Navigate to page 2.
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    expect(screen.getByText("Showing 26–50 of 60 rows")).toBeDefined();
    expect(screen.getByText("2 / 3")).toBeDefined();
    expect(screen.getByText("#26")).toBeDefined();

    // Search filters rows and resets back to page 1.
    const searchInput = screen.getByRole("searchbox", { name: "Search rows" });
    fireEvent.change(searchInput, { target: { value: "math_hard" } });
    expect(screen.getByText("Showing 1–20 of 20 rows (filtered from 60)")).toBeDefined();
    expect(screen.getByText("1 / 1")).toBeDefined();
    expect(within(screen.getByRole("table")).getAllByRole("row").slice(1)).toHaveLength(20);

    // Unmatched search displays empty match state + Clear search restores all rows.
    fireEvent.change(searchInput, { target: { value: "nonexistent-needle-xyz" } });
    expect(screen.getByText("Showing 0 of 60 rows (0 matching)")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(screen.getByText("Showing 1–25 of 60 rows")).toBeDefined();

    // Switch page size to 50 and advance to page 2.
    fireEvent.change(screen.getByRole("combobox", { name: "Rows per page" }), { target: { value: "50" } });
    expect(screen.getByText("Showing 1–50 of 60 rows")).toBeDefined();
    expect(screen.getByText("1 / 2")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    expect(screen.getByText("Showing 51–60 of 60 rows")).toBeDefined();

    // Changing Table step resets pagination back to page 1.
    fireEvent.change(screen.getByRole("combobox", { name: "Table step" }), { target: { value: "50" } });
    await screen.findByText("Showing 1–50 of 60 rows");
    expect(screen.getByText("1 / 2")).toBeDefined();

    // Changing Table key loads new table and resets to page 1.
    fireEvent.change(screen.getByRole("combobox", { name: "Table key" }), { target: { value: "eval/summary" } });
    await screen.findByText("Showing 1–5 of 5 rows");
  });

  it("keeps blob chip clicks opening MediaViewer without being shadowed by row click, both in table and Row Inspector", async () => {
    const richTable = makeRichTable();
    const props = createProps(async (_id, options) => {
      if (!options.key) return { keys: [{ key: "eval/rollouts", count: 2, last_step: 100 }] };
      return richTable;
    });

    render(<RunMedia {...props} />);
    const blobBtn = await screen.findByRole("button", { name: "Open blob row 1 column ARTIFACT" });
    fireEvent.click(blobBtn);

    // MediaViewer opens and Row Inspector must NOT open when clicking the blob chip.
    expect(await screen.findByRole("dialog", { name: "Media viewer" })).toBeDefined();
    expect(screen.queryByRole("dialog", { name: /Row #1 inspector/ })).toBeNull();
    expect(props.loadBlob).toHaveBeenCalledWith(run.run_id, sampleBlob.sha256, expect.any(AbortSignal));

    fireEvent.click(screen.getByRole("button", { name: "Close viewer" }));
    expect(screen.queryByRole("dialog", { name: "Media viewer" })).toBeNull();

    // Opening Row Inspector via Inspect button and clicking its blob chip also opens MediaViewer cleanly.
    fireEvent.click(screen.getByRole("button", { name: "Inspect row 1" }));
    const rowDialog = await screen.findByRole("dialog", { name: "Row #1 inspector" });
    fireEvent.click(within(rowDialog).getByRole("button", { name: "Inspect blob row 1 column ARTIFACT" }));
    expect(await screen.findByRole("dialog", { name: "Media viewer" })).toBeDefined();
  });
});
