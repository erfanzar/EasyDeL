// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ChevronLeft, ChevronRight, Code2, Eye, FileText } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { BlobMedia, type BlobLoader } from "../components/BlobMedia";
import { StepPicker } from "../components/StepPicker";
import type * as T from "../types";
import * as U from "../components/ui";

export interface MediaLoaders {
  loadTable: (id: string, options: T.RunTableOptions, signal: AbortSignal) => Promise<T.RunTableResponse>;
  loadMedia: (id: string, options: T.RunMediaOptions, signal: AbortSignal) => Promise<T.RunMediaResponse>;
  loadBlob: BlobLoader;
}

const PAGE_SIZES = ["25", "50", "100"] as const;
const isBlob = (v: T.TableCell): v is T.BlobRef => typeof v === "object" && v !== null && "sha256" in v;
const isLong = (v: T.TableCell) =>
  v != null &&
  typeof v !== "number" &&
  typeof v !== "boolean" &&
  !isBlob(v) &&
  (typeof v === "object" || v.length > 120 || /[\r\n]/.test(v));
const isScalar = (v: T.TableCell) =>
  v == null ||
  typeof v === "number" ||
  typeof v === "boolean" ||
  (!isBlob(v) && typeof v !== "object" && !/[\r\n]/.test(v) && v.length <= 60);
const rawOf = (c: T.TableCell) => (c == null ? "-" : typeof c === "object" ? JSON.stringify(c, null, 2) : String(c));
const searchOf = (c: T.TableCell) =>
  c == null
    ? ""
    : isBlob(c)
      ? `blob ${c.content_type} ${c.sha256}`
      : typeof c === "object"
        ? JSON.stringify(c)
        : String(c);
const fmtChars = (n: number) =>
  n >= 1_000_000
    ? `${(n / 1_000_000).toFixed(2)}M chars`
    : n >= 1_000
      ? `${(n / 1_000).toFixed(1)}k chars`
      : U.plural(n, "char");

function prettyJson(text: string): { formatted: string; isJson: boolean } {
  const t = text.trim();
  if (t.length >= 2 && ((t[0] === "{" && t.endsWith("}")) || (t[0] === "[" && t.endsWith("]")))) {
    try {
      const p: unknown = JSON.parse(t);
      if (p !== null && typeof p === "object") return { formatted: JSON.stringify(p, null, 2), isJson: true };
    } catch {
      /* literal text */
    }
  }
  return { formatted: text, isJson: false };
}

function NativeDialog(p: {
  cls: string;
  aria: string;
  onClose: () => void;
  backdropClose?: boolean;
  onKeyDown?: (e: KeyboardEvent<HTMLDialogElement>) => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (el && typeof el.showModal === "function") el.showModal();
    else el?.setAttribute("open", "");
    return () => {
      if (el?.open && typeof el.close === "function") el.close();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      className={p.cls}
      aria-label={p.aria}
      onCancel={(e) => {
        e.preventDefault();
        p.onClose();
      }}
      onClick={(e) => {
        if (p.backdropClose && e.target === ref.current) p.onClose();
      }}
      onKeyDown={p.onKeyDown}
    >
      {p.children}
    </dialog>
  );
}

function RowFieldCard(p: {
  name: string;
  cell: T.TableCell;
  rowNum: number;
  onBlob: (b: T.BlobRef, c: string) => void;
}) {
  const [st, patch] = U.usePatch({ open: true, rawMode: false });
  const blob = isBlob(p.cell) ? p.cell : null,
    raw = blob ? "" : rawOf(p.cell);
  const { formatted, isJson } = useMemo(() => (blob ? { formatted: "", isJson: false } : prettyJson(raw)), [blob, raw]);
  const display = isJson && !st.rawMode ? formatted : raw;

  return (
    <section className="tracking-row-field-card">
      <div className="tracking-row-field-header">
        {U.accordionBtn(st.open, () => patch({ open: !st.open }), <h4>{p.name}</h4>, {
          cls: "tracking-row-field-toggle",
          size: 13,
        })}
        {blob ? (
          <div className="tracking-row-field-actions">
            <span className="tracking-row-field-meta">{blob.content_type}</span>
            <span className="tracking-row-field-meta">{blob.bytes.toLocaleString()} bytes</span>
          </div>
        ) : (
          <div className="tracking-row-field-actions">
            <span className="tracking-row-field-meta">{fmtChars(raw.length)}</span>
            <span className="tracking-row-field-meta">{U.plural(raw.split(/\r?\n/).length, "line")}</span>
            {isJson &&
              U.rb(
                <span>{st.rawMode ? "JSON" : "Raw"}</span>,
                () => patch({ rawMode: !st.rawMode }),
                "parsed-copy-btn",
                {
                  icon: st.rawMode ? FileText : Code2,
                  size: 11,
                  title: st.rawMode ? "Format as pretty JSON" : "Show raw text",
                },
              )}
            <U.CopyBtn text={display} aria={`Copy ${p.name}`} size={12} />
          </div>
        )}
      </div>
      {st.open &&
        (blob ? (
          <div className="tracking-row-field-blob">
            {U.rb(
              `Open ${blob.content_type}`,
              () => p.onBlob(blob, `${p.name}, row #${p.rowNum}`),
              "run-tag blob-chip",
              { aria: `Inspect blob row ${p.rowNum} column ${p.name}` },
            )}
            <span className="tracking-row-field-meta">sha256 {blob.sha256.slice(0, 12)}</span>
          </div>
        ) : (
          <pre className="tracking-row-field-pre">{display}</pre>
        ))}
    </section>
  );
}

function RowInspectorDialog(p: {
  tableKey: string;
  table: T.RunTable;
  entry: { origIndex: number; cells: T.TableCell[] };
  pos: number;
  total: number;
  filtered: boolean;
  onMove: (d: -1 | 1) => void;
  onBlob: (b: T.BlobRef, c: string) => void;
  onClose: () => void;
}) {
  const { table, entry, pos, total, onMove, onClose } = p;
  const rowNum = entry.origIndex + 1,
    canPrev = pos > 0,
    canNext = pos + 1 < total;
  const { scalars, rich, rowJson } = useMemo(() => {
    const s: Array<[string, string]> = [],
      r: Array<{ name: string; cell: T.TableCell; idx: number }> = [],
      rec: Record<string, T.TableCell> = {};
    for (let j = 0; j < Math.max(table.columns.length, entry.cells.length); j += 1) {
      const name = table.columns[j] ?? `column_${j + 1}`,
        cell = j < entry.cells.length ? entry.cells[j] : null;
      rec[name] = cell;
      if (isBlob(cell) || isLong(cell) || (typeof cell === "string" && prettyJson(cell).isJson) || !isScalar(cell))
        r.push({ name, cell, idx: j });
      else s.push([name, cell === null ? "-" : String(cell)]);
    }
    return { scalars: s, rich: r, rowJson: JSON.stringify(rec, null, 2) };
  }, [table.columns, entry.cells]);

  const onKey = (e: KeyboardEvent<HTMLDialogElement>) => {
    if (
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      e.shiftKey ||
      /^(INPUT|TEXTAREA|SELECT)$/.test((e.target as HTMLElement | null)?.tagName ?? "")
    )
      return;
    const d = e.key === "ArrowLeft" && canPrev ? -1 : e.key === "ArrowRight" && canNext ? 1 : 0;
    if (d) {
      e.preventDefault();
      onMove(d);
    }
  };

  return (
    <NativeDialog
      cls="tracking-media-dialog tracking-row-dialog"
      aria={`Row #${rowNum} inspector`}
      onClose={onClose}
      backdropClose
      onKeyDown={onKey}
    >
      <div className="tracking-row-dialog-shell">
        <div className="tracking-row-dialog-header">
          <div className="tracking-row-dialog-title">
            <h2>Row #{rowNum}</h2>
            <span className="tracking-row-dialog-badge">Step {table.step ?? "unknown"}</span>
            <span className="tracking-row-dialog-meta">{p.tableKey}</span>
            <span className="tracking-row-dialog-meta">
              {pos + 1} of {total.toLocaleString()}
              {p.filtered ? " matching" : ""}
            </span>
          </div>
          <div className="tracking-row-dialog-actions">
            {U.btn(<span>Previous row</span>, () => onMove(-1), {
              icon: ChevronLeft,
              dis: !canPrev,
              aria: "Previous row",
              size: 13,
            })}
            {U.btn(<span>Next row</span>, () => onMove(1), {
              iconR: ChevronRight,
              dis: !canNext,
              aria: "Next row",
              size: 13,
            })}
            <U.CopyBtn text={rowJson} label="Copy JSON" copied="Copied JSON" aria="Copy JSON" btn size={12} />
            {U.btn("Close", onClose)}
          </div>
        </div>
        <div className="tracking-row-dialog-body">
          {scalars.length > 0 &&
            U.kvGrid("tracking-row-meta-grid", scalars, { aria: "Row metadata", itemCls: "tracking-row-meta-item" })}
          {rich.length > 0 && (
            <div className="tracking-row-fields">
              {rich.map((f) => (
                <RowFieldCard
                  key={`${rowNum}-${f.idx}-${f.name}`}
                  name={f.name}
                  cell={f.cell}
                  rowNum={rowNum}
                  onBlob={p.onBlob}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </NativeDialog>
  );
}

export function RunMedia(p: MediaLoaders & U.RunSubProps) {
  const { run, loadTable, loadMedia, loadBlob, revision, onRetry } = p;
  const [st, patch] = U.usePatch({
    sel: "",
    step: "",
    q: "",
    page: 0,
    size: 25,
    offset: 0,
    insp: null as number | null,
  });
  const [viewer, setViewer] = useState<{ runId: string; blob: T.BlobRef; caption: string } | null>(null);

  const mediaRes = U.useQuery(
    async (s) => {
      const [media, tables] = await Promise.all([
        loadMedia(run.run_id, { limit: 100, offset: st.offset }, s),
        loadTable(run.run_id, {}, s),
      ]);
      return { media, keys: "keys" in tables ? tables.keys.map((k) => k.key) : [] };
    },
    [run.run_id, st.offset, loadMedia, loadTable],
    { rev: revision, keep: false },
  );
  const keys = useMemo(
    () => [...new Set([...(run.table_keys ?? []), ...(mediaRes.data?.keys ?? [])])],
    [run.table_keys, mediaRes.data?.keys],
  );
  const key = keys.includes(st.sel) ? st.sel : keys[0];

  const tableRes = U.useQuery<T.RunTable | undefined>(
    async (s) => {
      const res = await loadTable(run.run_id, { key: key!, ...(st.step === "" ? {} : { step: Number(st.step) }) }, s);
      return "columns" in res ? res : undefined;
    },
    [run.run_id, key, st.step, loadTable],
    { enabled: Boolean(key), rev: revision, keep: false },
  );
  useEffect(() => {
    patch((prev) => (prev.page || prev.insp !== null ? { page: 0, insp: null } : {}));
  }, [run.run_id, key, st.step, patch]);

  const data = key ? tableRes.data : undefined,
    trimmed = st.q.trim().toLowerCase();
  const { filtered, posByOrig } = useMemo(() => {
    if (!data)
      return {
        filtered: [] as Array<{ origIndex: number; cells: T.TableCell[] }>,
        posByOrig: new Map<number, number>(),
      };
    const indexed = data.rows.map((cells, origIndex) => ({ origIndex, cells }));
    const list = trimmed
      ? indexed.filter((e) => e.cells.some((c) => searchOf(c).toLowerCase().includes(trimmed)))
      : indexed;
    return { filtered: list, posByOrig: new Map(list.map((e, i) => [e.origIndex, i])) };
  }, [data, trimmed]);

  const cards = useMemo(() => {
    const seen = new Map<string, number>();
    return (mediaRes.data?.media.media ?? []).map((item) => {
      const id = JSON.stringify([item.key, item.step, item.t, item.blob.sha256]),
        occ = seen.get(id) ?? 0;
      seen.set(id, occ + 1);
      return { item, key: `${id}-${occ}` };
    });
  }, [mediaRes.data?.media.media]);

  const gate = U.trackingGate(mediaRes, "Loading media and tables", onRetry);
  if (gate) return gate;

  const media = mediaRes.data!.media,
    tableGate = key ? U.trackingGate(tableRes, "Loading table", onRetry) : null;
  const totalRows = data?.rows.length ?? 0,
    totalFiltered = filtered.length,
    totalPages = Math.max(1, Math.ceil(totalFiltered / st.size)),
    safePage = Math.min(st.page, totalPages - 1),
    startIdx = safePage * st.size,
    pageRows = filtered.slice(startIdx, startIdx + st.size);
  const inspPos = st.insp === null ? -1 : (posByOrig.get(st.insp) ?? -1),
    inspEntry = inspPos >= 0 ? filtered[inspPos] : null;
  const openBlob = (blob: T.BlobRef, caption: string) => setViewer({ runId: run.run_id, blob, caption });
  const countText =
    totalFiltered === 0
      ? trimmed
        ? `Showing 0 of ${totalRows.toLocaleString()} rows (0 matching)`
        : "Showing 0 of 0 rows"
      : `Showing ${(startIdx + 1).toLocaleString()}–${Math.min(startIdx + pageRows.length, totalFiltered).toLocaleString()} of ${totalFiltered.toLocaleString()} rows${trimmed ? ` (filtered from ${totalRows.toLocaleString()})` : ""}`;

  const renderCell = (cell: T.TableCell, j: number, rowNum: number) => {
    if (isBlob(cell))
      return (
        <td key={j} className="tracking-cell-scalar">
          {U.rb(
            `Open ${cell.content_type}`,
            (e: MouseEvent) => {
              e.stopPropagation();
              openBlob(cell, "Table blob");
            },
            "run-tag blob-chip",
            { aria: `Open blob row ${rowNum} column ${data?.columns[j] ?? `column_${j + 1}`}` },
          )}
        </td>
      );
    if (cell == null)
      return (
        <td key={j} className="tracking-cell-scalar tracking-cell-null">
          -
        </td>
      );
    if (isLong(cell)) {
      const raw = rawOf(cell);
      return (
        <td key={j} className="tracking-cell-long">
          <div className="tracking-cell-long-wrap">
            <div className="tracking-cell-preview">{raw.length <= 600 ? raw : `${raw.slice(0, 600)}…`}</div>
            <span className="tracking-cell-meta" title={`${raw.length.toLocaleString()} characters`}>
              {fmtChars(raw.length)}
            </span>
          </div>
        </td>
      );
    }
    return (
      <td
        key={j}
        className={
          isScalar(cell)
            ? `tracking-cell-scalar${typeof cell === "number" ? " tracking-cell-numeric" : ""}`
            : "tracking-cell-medium"
        }
      >
        {String(cell)}
      </td>
    );
  };

  return (
    <div className="page-stack">
      <div className="run-section-header">
        <h3>Tables</h3>
        <span>{st.step === "" ? "Latest snapshot" : `Snapshot at step ${st.step}`}</span>
      </div>
      {key ? (
        <section className="run-chart-cell histogram-panel">
          <div className="tracking-toolbar">
            {U.sel("Table key", key, (sel) => patch({ sel, step: "", q: "", page: 0, insp: null }), keys)}
            <StepPicker
              steps={data?.steps ?? []}
              value={st.step}
              onChange={(step) => patch({ step, page: 0, insp: null })}
              ariaLabel="Table step"
              emptyLabel="Latest"
            />
            <span>Step {data?.step ?? "unknown"}</span>
            {data && <span>{U.plural(data.rows.length, "row")}</span>}
            {data && <span>{U.plural(data.columns.length, "column")}</span>}
          </div>
          {tableGate ??
            (data && (
              <>
                <div className="tracking-toolbar tracking-table-controls">
                  <div className="tracking-table-search-group">
                    {U.searchBox(
                      st.q,
                      (q) => patch({ q, page: 0, insp: null }),
                      "Search rows",
                      "Search rows…",
                      "search-field tracking-table-search",
                    )}
                    <span className="tracking-table-count">{countText}</span>
                  </div>
                  <div className="tracking-table-pagination">
                    {U.sel("Rows/page", String(st.size), (v) => patch({ size: Number(v), page: 0 }), PAGE_SIZES, {
                      aria: "Rows per page",
                      cls: "tracking-page-size",
                    })}
                    <div className="tracking-page-buttons">
                      {U.btn(<span>Prev</span>, () => patch({ page: Math.max(0, safePage - 1) }), {
                        icon: ChevronLeft,
                        dis: safePage <= 0,
                        aria: "Previous page",
                        size: 13,
                      })}
                      <span className="tracking-page-indicator">
                        {safePage + 1} / {totalPages}
                      </span>
                      {U.btn(<span>Next</span>, () => patch({ page: Math.min(totalPages - 1, safePage + 1) }), {
                        iconR: ChevronRight,
                        dis: safePage + 1 >= totalPages,
                        aria: "Next page",
                        size: 13,
                      })}
                    </div>
                  </div>
                </div>
                <div className="table-scroll tracking-table-scroll">
                  <table className="data-table tracking-table">
                    <thead>
                      <tr>
                        <th className="tracking-col-action">#</th>
                        {data.columns.map((n) => (
                          <th key={n}>{n}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {pageRows.map(({ origIndex, cells }) => {
                        const rowNum = origIndex + 1;
                        return (
                          <tr
                            key={origIndex}
                            className={`row-clickable tracking-table-row${st.insp === origIndex ? " tracking-table-row-active" : ""}`}
                            onClick={() => {
                              if (!globalThis.getSelection?.()?.toString()) patch({ insp: origIndex });
                            }}
                          >
                            <td className="tracking-cell-action">
                              <div className="tracking-row-action-cell">
                                <span className="tracking-row-index">#{rowNum}</span>
                                {U.rb(
                                  <span>Inspect</span>,
                                  (e: MouseEvent) => {
                                    e.stopPropagation();
                                    patch({ insp: origIndex });
                                  },
                                  "tracking-inspect-btn",
                                  { aria: `Inspect row ${rowNum}`, icon: Eye, size: 11 },
                                )}
                              </div>
                            </td>
                            {cells.map((c, j) => renderCell(c, j, rowNum))}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  {!data.rows.length ? (
                    <p className="run-panel-empty">No rows in this table snapshot.</p>
                  ) : (
                    !totalFiltered && (
                      <p className="run-panel-empty">
                        No rows matched &ldquo;{st.q.trim()}&rdquo;.{" "}
                        {U.tb("Clear search", () => patch({ q: "", page: 0 }), "tracking-clear-inline")}
                      </p>
                    )
                  )}
                </div>
              </>
            ))}
        </section>
      ) : (
        U.empty("No tables yet", "Log evaluation cases with run.table().")
      )}

      <div className="run-section-header">
        <h3>Media</h3>
        <span>{U.plural(media.total, "item")}</span>
      </div>
      {!media.total ? (
        U.empty("No media yet", "Log images, video or audio with run.media().")
      ) : (
        <>
          <div className="tracking-media-grid">
            {cards.map(({ item, key: cardKey }) =>
              U.chartCell(
                "",
                item.key,
                `Step ${item.step ?? "unknown"}`,
                <>
                  {U.btn("Open media", () => openBlob(item.blob, item.caption ?? item.key), {
                    aria: `Open media ${item.caption ?? item.key}`,
                  })}
                  {item.blob.available === false && (
                    <p className="run-panel-empty">This file was logged but not uploaded.</p>
                  )}
                  {item.caption && <p className="media-caption">{item.caption}</p>}
                  <div className="chart-readout">
                    <span>{item.blob.content_type}</span>
                    <span>{item.blob.bytes.toLocaleString()} bytes</span>
                  </div>
                </>,
                { cls: "histogram-panel", key: cardKey },
              ),
            )}
          </div>
          {media.total > 100 &&
            U.pager(st.offset, 100, media.total, (offset) => patch({ offset }), { item: "media", raw: true })}
        </>
      )}

      {data && inspEntry && (
        <RowInspectorDialog
          tableKey={key ?? data.key}
          table={data}
          entry={inspEntry}
          pos={inspPos}
          total={totalFiltered}
          filtered={Boolean(trimmed)}
          onMove={(d) => patch({ insp: filtered[inspPos + d].origIndex })}
          onBlob={openBlob}
          onClose={() => patch({ insp: null })}
        />
      )}
      {viewer?.runId === run.run_id && (
        <NativeDialog
          key={`${run.run_id}\0${viewer.blob.sha256}`}
          cls="tracking-media-dialog"
          aria="Media viewer"
          onClose={() => setViewer(null)}
        >
          <div className="panel-header">
            <h2>Media viewer</h2>
            {U.btn("Close viewer", () => setViewer(null))}
          </div>
          <BlobMedia
            key={viewer.blob.sha256}
            runId={run.run_id}
            blob={media.media.find((i) => i.blob.sha256 === viewer.blob.sha256)?.blob ?? viewer.blob}
            caption={viewer.caption}
            loadBlob={loadBlob}
            revision={revision}
            onRetry={onRetry}
          />
        </NativeDialog>
      )}
    </div>
  );
}
