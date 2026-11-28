// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { LogViewer } from "../components/LogViewer";
import type { LogEntry } from "../types";
import { enrichLogEntry, foldInlineProgress, parseAnsiSegments, processLogEntries, stripAllAnsi } from "./logFormat";

afterEach(cleanup);

describe("logFormat ANSI parsing, progress folding, and deduplication", () => {
  it("parses both real ESC ANSI and ESC-stripped 256-color SGR codes while stripping cursor codes", () => {
    const raw = "[38;5;99m(16:28:23 eSurgeEngine) [0m Queued generate batch: parent_requests=9 [A";
    expect(stripAllAnsi(raw)).toBe("(16:28:23 eSurgeEngine)  Queued generate batch: parent_requests=9");
    const segs = parseAnsiSegments(raw);
    expect(segs.some((s) => s.color && s.text.includes("eSurgeEngine"))).toBe(true);
    expect(segs.map((s) => s.text).join("")).not.toContain("[38;5;99m");
    expect(segs.map((s) => s.text).join("")).not.toContain("[0m");
    expect(segs.map((s) => s.text).join("")).not.toContain("[A");

    const escRaw = "\x1b[36mINFO\x1b[0m runtime ready";
    expect(stripAllAnsi(escRaw)).toBe("INFO runtime ready");
    const escSegs = parseAnsiSegments(escRaw);
    expect(escSegs[0]).toMatchObject({ text: "INFO", color: "var(--ansi-cyan)" });
    expect(escSegs[1]).toMatchObject({ text: " runtime ready" });
  });

  it("preserves non-ANSI brackets like timestamps and rank identifiers", () => {
    expect(stripAllAnsi("[rank 0] step 10/10 [00:08<00:00, 1.16it/s]")).toBe(
      "[rank 0] step 10/10 [00:08<00:00, 1.16it/s]",
    );
  });

  it("folds both carriage-return and concatenated tqdm progress blobs to the final frame", () => {
    const crLine =
      "Generating:   0%|          | 0/10 [00:00<?, ?it/s]\r" +
      "Generating:  50%|█████     | 5/10 [00:04<00:04, 1.20it/s]\r" +
      "Generating: 100%|██████████| 10/10 [00:08<00:00, 1.16it/s]";
    const foldedCr = foldInlineProgress(crLine);
    expect(foldedCr.progress).toMatchObject({ label: "Generating", percent: 100, framesFolded: 3 });

    const concatLine = crLine.replaceAll("\r", "");
    const foldedConcat = foldInlineProgress(concatLine);
    expect(foldedConcat.progress).toMatchObject({ label: "Generating", percent: 100, framesFolded: 3 });
    expect(foldedConcat.text).toBe("Generating: 100%|██████████| 10/10 [00:08<00:00, 1.16it/s]");
  });

  it("recovers bracketed timestamps, ranks, components, and levels cleanly", () => {
    const entry: LogEntry = {
      id: "l1",
      source: "2026-11-28T19:02:07.699Z",
      message: "[rank 0] [38;5;46m(16:28:35 GRPOTrainer) [0m step=24/100 loss=1.3842",
      stream: "stdout",
    };
    const enriched = enrichLogEntry(entry);
    expect(enriched.timestamp).toBe("2026-11-28T19:02:07.699Z");
    expect(enriched.rank).toBe("rank 0");
    expect(enriched.rankNumber).toBe(0);
    expect(enriched.component).toBe("GRPOTrainer");
    expect(enriched.plainText).toBe("step=24/100 loss=1.3842");
  });

  it("collapses sequential tqdm ticks and deduplicates identical lines across ranks", () => {
    const entries: LogEntry[] = [
      {
        id: "p1",
        timestamp: "2026-11-28T19:01:57.000Z",
        source: "rank 1",
        message: "Generating:   0%| | 0/9 [00:00<?, ?it/s] [A",
        stream: "stderr",
      },
      {
        id: "p2",
        timestamp: "2026-11-28T19:01:58.000Z",
        source: "rank 1",
        message: "Generating:  56%|█████| 5/9 [00:05<00:04, 1.00it/s] [A",
        stream: "stderr",
      },
      {
        id: "p3",
        timestamp: "2026-11-28T19:02:00.000Z",
        source: "rank 1",
        message: "Generating: 100%|█████████| 9/9 [00:09<00:00, 1.00it/s] [A",
        stream: "stderr",
      },
      {
        id: "w0",
        timestamp: "2026-11-28T19:02:09.000Z",
        level: "WARN",
        source: "rank 0",
        message: "Spot probe slow",
        stream: "stderr",
      },
      {
        id: "w1",
        timestamp: "2026-11-28T19:02:09.010Z",
        level: "WARN",
        source: "rank 1",
        message: "Spot probe slow",
        stream: "stderr",
      },
      {
        id: "w2",
        timestamp: "2026-11-28T19:02:09.020Z",
        level: "WARN",
        source: "rank 2",
        message: "Spot probe slow",
        stream: "stderr",
      },
    ];
    const processed = processLogEntries(entries.map(enrichLogEntry), { dedupe: true, collapseProgress: true });
    expect(processed).toHaveLength(2);
    expect(processed[0].entry.progress?.percent).toBe(100);
    expect(processed[0].progressUpdates).toBe(3);
    expect(processed[1].ranks).toEqual(["rank 0", "rank 1", "rank 2"]);
    expect(processed[1].count).toBe(3);
  });
});

describe("LogViewer interactive rank filter, dedupe, and expansion", () => {
  const sampleEntries: LogEntry[] = [
    {
      id: "a",
      timestamp: "2026-11-28T19:02:09.000Z",
      level: "WARN",
      source: "rank 0",
      message: "Duplicate warning",
      stream: "stderr",
    },
    {
      id: "b",
      timestamp: "2026-11-28T19:02:09.010Z",
      level: "WARN",
      source: "rank 1",
      message: "Duplicate warning",
      stream: "stderr",
    },
    {
      id: "c",
      timestamp: "2026-11-28T19:02:10.000Z",
      level: "INFO",
      source: "rank 1",
      message: "[38;5;99m(16:28:23 eSurgeEngine) [0m Batch queued",
      stream: "stdout",
    },
  ];

  it("deduplicates across ranks by default, expands rank occurrences, and filters by rank", () => {
    render(
      <LogViewer
        entries={sampleEntries}
        workloadId="wl-test"
        following={false}
        connected={false}
        followAvailable={false}
        onToggleFollow={() => {}}
        followError={null}
        attemptNotice={null}
        droppedCount={0}
        bufferLimit={2000}
      />,
    );

    // Cross-rank duplicate collapsed into a single row with a `2 ranks` pill.
    expect(screen.getAllByText("Duplicate warning")).toHaveLength(1);
    expect(screen.getByText("eSurgeEngine")).toBeDefined();
    expect(screen.getByText("Batch queued")).toBeDefined();
    expect(screen.queryByText(/\[38;5;99m/)).toBeNull();

    // Expanding `2 ranks` reveals individual occurrences.
    fireEvent.click(screen.getByRole("button", { name: "2 ranks" }));
    expect(screen.getByRole("region", { name: "Collapsed log occurrences" })).toBeDefined();

    // Filtering by rank 0 shows only rank 0's line.
    fireEvent.change(screen.getByRole("combobox", { name: "Filter by rank" }), { target: { value: "rank 0" } });
    expect(screen.getByText("Duplicate warning")).toBeDefined();
    expect(screen.queryByText("Batch queued")).toBeNull();

    // Turning off Dedupe shows raw lines cleanly.
    fireEvent.change(screen.getByRole("combobox", { name: "Filter by rank" }), { target: { value: "all" } });
    fireEvent.click(screen.getByRole("button", { name: /Dedupe/ }));
    expect(screen.getAllByText("Duplicate warning")).toHaveLength(2);
  });
});
