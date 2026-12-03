// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Check, ChevronDown, ChevronLeft, ChevronRight, Code2, Copy, Eye, FileText, Search, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { BlobMedia, type BlobLoader } from "../components/BlobMedia";
import { EmptyState } from "../components/EmptyState";
import { LoadingState } from "../components/PageState";
import { StepPicker } from "../components/StepPicker";
import { TrackingState } from "../components/TrackingState";
import { copyTextToClipboard } from "../lib/clipboard";
import type {
  BlobRef,
  RunDetail,
  RunMediaOptions,
  RunMediaResponse,
  RunTable,
  RunTableKeys,
  RunTableOptions,
  RunTableResponse,
  TableCell,
} from "../types";

export interface MediaLoaders {
  loadTable: (id: string, options: RunTableOptions, signal: AbortSignal) => Promise<RunTableResponse>;
  loadMedia: (id: string, options: RunMediaOptions, signal: AbortSignal) => Promise<RunMediaResponse>;
  loadBlob: BlobLoader;
}

const DEFAULT_PAGE_SIZE = 25;
const PAGE_SIZE_OPTIONS = [25, 50, 100] as const;
const LONG_CELL_CHAR_THRESHOLD = 120;
const SHORT_SCALAR_CHAR_THRESHOLD = 60;
const PREVIEW_MAX_CHARS = 600;

interface IndexedRow {
  origIndex: number;
  cells: TableCell[];
}

function isBlob(value: TableCell): value is BlobRef {
  return typeof value === "object" && value !== null && "sha256" in value;
}

function isLongOrMultilineCell(value: TableCell): boolean {
  if (value === null || value === undefined || typeof value === "number" || typeof value === "boolean") return false;
  if (isBlob(value)) return false;
  if (typeof value === "object") return true;
  return value.length > LONG_CELL_CHAR_THRESHOLD || value.includes("\n") || value.includes("\r");
}

function isCompactScalarCell(value: TableCell): boolean {
  if (value === null || value === undefined || typeof value === "number" || typeof value === "boolean") return true;
  if (isBlob(value) || typeof value === "object") return false;
  return !value.includes("\n") && !value.includes("\r") && value.length <= SHORT_SCALAR_CHAR_THRESHOLD;
}

function tryFormatPrettyJson(text: string): { formatted: string; isJson: boolean } {
  const trimmed = text.trim();
  if (
    trimmed.length >= 2 &&
    ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]")))
  ) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed !== null && typeof parsed === "object") {
        return { formatted: JSON.stringify(parsed, null, 2), isJson: true };
      }
    } catch {
      // Not valid JSON; render verbatim.
    }
  }
  return { formatted: text, isJson: false };
}

function cellRawText(cell: TableCell): string {
  if (cell === null || cell === undefined) return "—";
  if (typeof cell === "object") return JSON.stringify(cell, null, 2);
  return String(cell);
}

function cellSearchText(cell: TableCell): string {
  if (cell === null || cell === undefined) return "";
  if (isBlob(cell)) return `blob ${cell.content_type} ${cell.sha256}`;
  if (typeof cell === "object") return JSON.stringify(cell);
  return String(cell);
}

function formatCharCount(length: number): string {
  if (length >= 1_000_000) return `${(length / 1_000_000).toFixed(2)}M chars`;
  if (length >= 1_000) return `${(length / 1_000).toFixed(1)}k chars`;
  return `${length} ${length === 1 ? "char" : "chars"}`;
}

function formatLineCount(text: string): string {
  const count = text.split(/\r?\n/).length;
  return `${count.toLocaleString()} ${count === 1 ? "line" : "lines"}`;
}

function formatPreviewText(text: string): string {
  if (text.length <= PREVIEW_MAX_CHARS) return text;
  return `${text.slice(0, PREVIEW_MAX_CHARS)}…`;
}

function buildRowJson(columns: string[], cells: TableCell[]): string {
  const record: Record<string, TableCell> = {};
  const count = Math.max(columns.length, cells.length);
  for (let idx = 0; idx < count; idx += 1) {
    const key = columns[idx] ?? `column_${idx + 1}`;
    record[key] = idx < cells.length ? cells[idx] : null;
  }
  return JSON.stringify(record, null, 2);
}

function CopyActionButton({
  text,
  label,
  copiedLabel,
  ariaLabel,
  className = "parsed-copy-btn",
}: {
  text: string;
  label: string;
  copiedLabel: string;
  ariaLabel: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (timer.current !== null) clearTimeout(timer.current);
    },
    [],
  );
  return (
    <button
      type="button"
      className={className}
      aria-label={copied ? copiedLabel : ariaLabel}
      onClick={(event) => {
        event.stopPropagation();
        void copyTextToClipboard(text).then((ok) => {
          if (!ok) return;
          setCopied(true);
          if (timer.current !== null) clearTimeout(timer.current);
          timer.current = setTimeout(() => setCopied(false), 1600);
        });
      }}
    >
      {copied ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
      <span>{copied ? copiedLabel : label}</span>
    </button>
  );
}

function RowFieldCard({
  name,
  cell,
  rowNumber,
  onOpenBlob,
}: {
  name: string;
  cell: TableCell;
  rowNumber: number;
  onOpenBlob: (blob: BlobRef, caption: string) => void;
}) {
  const [expanded, setExpanded] = useState(true);
  const [showRawJson, setShowRawJson] = useState(false);

  if (isBlob(cell)) {
    return (
      <section className="tracking-row-field-card">
        <div className="tracking-row-field-header">
          <button
            type="button"
            className="tracking-row-field-toggle"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
            <h4>{name}</h4>
          </button>
          <span className="tracking-row-field-meta">
            {cell.content_type} · {cell.bytes.toLocaleString()} bytes
          </span>
        </div>
        {expanded && (
          <div className="tracking-row-field-blob">
            <button
              type="button"
              className="run-tag blob-chip"
              aria-label={`Inspect blob row ${rowNumber} column ${name}`}
              onClick={() => onOpenBlob(cell, `${name} · Row #${rowNumber}`)}
            >
              blob · {cell.content_type}
            </button>
            <span className="tracking-row-field-meta">sha256 {cell.sha256.slice(0, 12)}</span>
          </div>
        )}
      </section>
    );
  }

  const rawText = cellRawText(cell);
  const { formatted, isJson } = tryFormatPrettyJson(rawText);
  const displayText = isJson && !showRawJson ? formatted : rawText;

  return (
    <section className="tracking-row-field-card">
      <div className="tracking-row-field-header">
        <button
          type="button"
          className="tracking-row-field-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
          <h4>{name}</h4>
        </button>
        <div className="tracking-row-field-actions">
          <span className="tracking-row-field-meta">
            {formatCharCount(rawText.length)} · {formatLineCount(rawText)}
          </span>
          {isJson && (
            <button
              type="button"
              className="parsed-copy-btn"
              onClick={() => setShowRawJson((prev) => !prev)}
              title={showRawJson ? "Format as pretty JSON" : "Show raw text"}
            >
              {showRawJson ? (
                <>
                  <FileText size={11} aria-hidden="true" />
                  <span>JSON</span>
                </>
              ) : (
                <>
                  <Code2 size={11} aria-hidden="true" />
                  <span>Raw</span>
                </>
              )}
            </button>
          )}
          <CopyActionButton text={displayText} label="Copy" copiedLabel="Copied" ariaLabel={`Copy ${name}`} />
        </div>
      </div>
      {expanded && <pre className="tracking-row-field-pre">{displayText}</pre>}
    </section>
  );
}

function RowInspectorDialog({
  tableKey,
  step,
  columns,
  row,
  rowNumber,
  position,
  totalVisible,
  filtered,
  canPrev,
  canNext,
  onPrev,
  onNext,
  onOpenBlob,
  onClose,
}: {
  tableKey: string;
  step: number | null;
  columns: string[];
  row: TableCell[];
  rowNumber: number;
  position: number;
  totalVisible: number;
  filtered: boolean;
  canPrev: boolean;
  canNext: boolean;
  onPrev: () => void;
  onNext: () => void;
  onOpenBlob: (blob: BlobRef, caption: string) => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    // Native modal focus containment in browsers; open fallback for jsdom.
    if (element && typeof element.showModal === "function") element.showModal();
    else element?.setAttribute("open", "");
    return () => {
      if (element?.open && typeof element.close === "function") element.close();
    };
  }, []);

  const scalarFields: Array<{ name: string; cell: TableCell; colIndex: number }> = [];
  const richFields: Array<{ name: string; cell: TableCell; colIndex: number }> = [];
  const colCount = Math.max(columns.length, row.length);
  for (let j = 0; j < colCount; j += 1) {
    const name = columns[j] ?? `column_${j + 1}`;
    const cell = j < row.length ? row[j] : null;
    const isStructuredJson = typeof cell === "string" && tryFormatPrettyJson(cell).isJson;
    if (isBlob(cell) || isLongOrMultilineCell(cell) || isStructuredJson) {
      richFields.push({ name, cell, colIndex: j });
    } else if (isCompactScalarCell(cell)) {
      scalarFields.push({ name, cell, colIndex: j });
    } else {
      richFields.push({ name, cell, colIndex: j });
    }
  }

  const rowJson = buildRowJson(columns, row);

  return (
    <dialog
      ref={dialog}
      className="tracking-media-dialog tracking-row-dialog"
      aria-label={`Row #${rowNumber} inspector`}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === dialog.current) onClose();
      }}
      onKeyDown={(event) => {
        if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const tag = (event.target as HTMLElement | null)?.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (event.key === "ArrowLeft" && canPrev) {
          event.preventDefault();
          onPrev();
        } else if (event.key === "ArrowRight" && canNext) {
          event.preventDefault();
          onNext();
        }
      }}
    >
      <div className="tracking-row-dialog-shell">
        <div className="tracking-row-dialog-header">
          <div className="tracking-row-dialog-title">
            <h2>Row #{rowNumber}</h2>
            <span className="tracking-row-dialog-badge">Step {step ?? "unknown"}</span>
            <span className="tracking-row-dialog-meta">
              {tableKey} · {position + 1} / {totalVisible.toLocaleString()}
              {filtered ? " matching" : ""}
            </span>
          </div>
          <div className="tracking-row-dialog-actions">
            <button
              type="button"
              className="button button-secondary"
              disabled={!canPrev}
              onClick={onPrev}
              aria-label="Previous row"
            >
              <ChevronLeft size={13} aria-hidden="true" />
              <span>Previous row</span>
            </button>
            <button
              type="button"
              className="button button-secondary"
              disabled={!canNext}
              onClick={onNext}
              aria-label="Next row"
            >
              <span>Next row</span>
              <ChevronRight size={13} aria-hidden="true" />
            </button>
            <CopyActionButton
              text={rowJson}
              label="Copy JSON"
              copiedLabel="Copied JSON"
              ariaLabel="Copy JSON"
              className="button button-secondary"
            />
            <button type="button" className="button button-secondary" onClick={onClose}>
              Close
            </button>
          </div>
        </div>
        <div className="tracking-row-dialog-body">
          {scalarFields.length > 0 && (
            <dl className="tracking-row-meta-grid" aria-label="Row metadata">
              {scalarFields.map((field) => (
                <div key={`${field.colIndex}-${field.name}`} className="tracking-row-meta-item">
                  <dt>{field.name}</dt>
                  <dd>{field.cell === null ? "—" : String(field.cell)}</dd>
                </div>
              ))}
            </dl>
          )}
          {richFields.length > 0 && (
            <div className="tracking-row-fields">
              {richFields.map((field) => (
                <RowFieldCard
                  key={`${rowNumber}-${field.colIndex}-${field.name}`}
                  name={field.name}
                  cell={field.cell}
                  rowNumber={rowNumber}
                  onOpenBlob={onOpenBlob}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </dialog>
  );
}

function MediaViewer({
  runId,
  blob,
  caption,
  loadBlob,
  revision,
  onRetry,
  onClose,
}: {
  runId: string;
  blob: BlobRef;
  caption: string;
  loadBlob: BlobLoader;
  revision: number;
  onRetry: () => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    // Native modal focus containment in browsers; open fallback for jsdom.
    if (element && typeof element.showModal === "function") element.showModal();
    else element?.setAttribute("open", "");
    return () => {
      if (element?.open && typeof element.close === "function") element.close();
    };
  }, []);
  return (
    <dialog
      ref={dialog}
      className="tracking-media-dialog"
      aria-label="Media viewer"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="panel-header">
        <h2>Media viewer</h2>
        <button type="button" className="button button-secondary" onClick={onClose}>
          Close viewer
        </button>
      </div>
      <BlobMedia
        runId={runId}
        blob={blob}
        key={blob.sha256}
        caption={caption}
        loadBlob={loadBlob}
        revision={revision}
        onRetry={onRetry}
      />
    </dialog>
  );
}

export function RunMedia({
  run,
  loadTable,
  loadMedia,
  loadBlob,
  revision,
  onRetry,
}: MediaLoaders & { run: RunDetail; revision: number; onRetry: () => void }) {
  const [selected, setSelected] = useState(""),
    [step, setStep] = useState("");
  const [offset, setOffset] = useState(0),
    [viewer, setViewer] = useState<{ runId: string; blob: BlobRef; caption: string } | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState<number>(DEFAULT_PAGE_SIZE);
  const [inspectedOrigIndex, setInspectedOrigIndex] = useState<number | null>(null);

  const query = JSON.stringify([run.run_id, offset]);
  const [result, setResult] = useState<{
    query: string;
    media?: RunMediaResponse;
    keys?: RunTableKeys;
    error?: Error;
  } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      loadMedia(run.run_id, { limit: 100, offset }, controller.signal),
      loadTable(run.run_id, {}, controller.signal),
    ])
      .then(([media, tables]) => {
        if (!controller.signal.aborted) setResult({ query, media, keys: "keys" in tables ? tables : { keys: [] } });
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted)
          setResult((prev) =>
            prev?.query === query && prev.media
              ? prev
              : { query, error: reason instanceof Error ? reason : new Error("Unable to load media") },
          );
      });
    return () => controller.abort();
  }, [run.run_id, offset, query, loadMedia, loadTable, revision]);
  const keys = [
    ...new Set([
      ...(run.table_keys ?? []),
      ...(result?.query === query ? (result.keys?.keys.map((item) => item.key) ?? []) : []),
    ]),
  ];
  const key = keys.includes(selected) ? selected : keys[0];
  const tableQuery = JSON.stringify([run.run_id, key, step]);
  const [table, setTable] = useState<{ query: string; data?: RunTable; error?: Error } | null>(null);
  useEffect(() => {
    setPage(0);
    setInspectedOrigIndex(null);
  }, [tableQuery]);
  useEffect(() => {
    const controller = new AbortController();
    if (key)
      loadTable(run.run_id, { key, ...(step === "" ? {} : { step: Number(step) }) }, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted && "columns" in data) setTable({ query: tableQuery, data });
        })
        .catch((reason: unknown) => {
          if (!controller.signal.aborted)
            setTable((prev) =>
              prev?.query === tableQuery && prev.data
                ? prev
                : {
                    query: tableQuery,
                    error: reason instanceof Error ? reason : new Error("Unable to load table"),
                  },
            );
        });
    return () => controller.abort();
  }, [run.run_id, key, step, tableQuery, loadTable, revision]);

  const data = table?.query === tableQuery ? table.data : undefined;
  const trimmedSearch = searchQuery.trim().toLowerCase();

  const filteredRows = useMemo<IndexedRow[]>(() => {
    if (!data) return [];
    const indexed = data.rows.map((cells, origIndex) => ({ origIndex, cells }));
    if (!trimmedSearch) return indexed;
    return indexed.filter((entry) =>
      entry.cells.some((cell) => cellSearchText(cell).toLowerCase().includes(trimmedSearch)),
    );
  }, [data, trimmedSearch]);

  if (result?.query !== query) return <LoadingState label="Loading media and tables" />;
  if (result.error) return <TrackingState error={result.error} onRetry={onRetry} />;

  const totalRows = data?.rows.length ?? 0;
  const totalFiltered = filteredRows.length;
  const totalPages = Math.max(1, Math.ceil(totalFiltered / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const pageStartIdx = safePage * pageSize;
  const pageRows = filteredRows.slice(pageStartIdx, pageStartIdx + pageSize);
  const showingFrom = totalFiltered === 0 ? 0 : pageStartIdx + 1;
  const showingTo = Math.min(pageStartIdx + pageRows.length, totalFiltered);

  const inspectedPos =
    inspectedOrigIndex === null ? -1 : filteredRows.findIndex((entry) => entry.origIndex === inspectedOrigIndex);
  const inspectedEntry = inspectedPos >= 0 ? filteredRows[inspectedPos] : null;

  const media = result.media!;
  const identities = new Map<string, number>();
  const cards = media.media.map((item) => {
    const identity = JSON.stringify([item.key, item.step, item.t, item.blob.sha256]);
    // Older trackers expose no segment ID. Disambiguate identical metadata
    // within that identity only, never by position in the whole newest-first list.
    const occurrence = identities.get(identity) ?? 0;
    identities.set(identity, occurrence + 1);
    return { item, key: `${identity}-${occurrence}` };
  });

  return (
    <div className="page-stack">
      <div className="run-section-header">
        <h3>m.0 · tables</h3>
        <span>Latest immutable snapshot</span>
      </div>
      {key ? (
        <section className="run-chart-cell histogram-panel">
          <div className="tracking-toolbar">
            <label>
              Table key{" "}
              <select
                aria-label="Table key"
                value={key}
                onChange={(event) => {
                  setSelected(event.target.value);
                  setStep("");
                  setSearchQuery("");
                  setPage(0);
                  setInspectedOrigIndex(null);
                }}
              >
                {keys.map((itemKey) => (
                  <option key={itemKey} value={itemKey}>
                    {itemKey}
                  </option>
                ))}
              </select>
            </label>
            <StepPicker
              steps={data?.steps ?? []}
              value={step}
              onChange={(next) => {
                setStep(next);
                setPage(0);
                setInspectedOrigIndex(null);
              }}
              ariaLabel="Table step"
              emptyLabel="Latest"
            />
            <span>
              Step {data?.step ?? "unknown"}
              {data ? ` · ${data.rows.length.toLocaleString()} rows · ${data.columns.length} cols` : ""}
            </span>
          </div>
          {table?.query !== tableQuery ? (
            <LoadingState label="Loading table" />
          ) : table.error ? (
            <TrackingState error={table.error} onRetry={onRetry} />
          ) : data ? (
            <>
              <div className="tracking-toolbar tracking-table-controls">
                <div className="tracking-table-search-group">
                  <label className="search-field tracking-table-search">
                    <Search size={13} aria-hidden="true" />
                    <span className="sr-only">Search rows</span>
                    <input
                      type="search"
                      aria-label="Search rows"
                      placeholder="Search rows…"
                      value={searchQuery}
                      onChange={(event) => {
                        setSearchQuery(event.target.value);
                        setPage(0);
                        setInspectedOrigIndex(null);
                      }}
                    />
                    {searchQuery && (
                      <button
                        type="button"
                        className="search-clear"
                        aria-label="Clear row search"
                        onClick={() => {
                          setSearchQuery("");
                          setPage(0);
                          setInspectedOrigIndex(null);
                        }}
                      >
                        <X size={12} aria-hidden="true" />
                      </button>
                    )}
                  </label>
                  <span className="tracking-table-count">
                    {totalFiltered === 0
                      ? trimmedSearch
                        ? `Showing 0 of ${totalRows.toLocaleString()} rows (0 matching)`
                        : "Showing 0 of 0 rows"
                      : `Showing ${showingFrom.toLocaleString()}–${showingTo.toLocaleString()} of ${totalFiltered.toLocaleString()} rows${
                          trimmedSearch ? ` (filtered from ${totalRows.toLocaleString()})` : ""
                        }`}
                  </span>
                </div>
                <div className="tracking-table-pagination">
                  <label className="tracking-page-size">
                    Rows/page{" "}
                    <select
                      aria-label="Rows per page"
                      value={pageSize}
                      onChange={(event) => {
                        setPageSize(Number(event.target.value));
                        setPage(0);
                      }}
                    >
                      {PAGE_SIZE_OPTIONS.map((size) => (
                        <option key={size} value={size}>
                          {size}
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="tracking-page-buttons">
                    <button
                      type="button"
                      className="button button-secondary"
                      aria-label="Previous page"
                      disabled={safePage <= 0}
                      onClick={() => setPage((prev) => Math.max(0, prev - 1))}
                    >
                      <ChevronLeft size={13} aria-hidden="true" />
                      <span>Prev</span>
                    </button>
                    <span className="tracking-page-indicator">
                      {safePage + 1} / {totalPages}
                    </span>
                    <button
                      type="button"
                      className="button button-secondary"
                      aria-label="Next page"
                      disabled={safePage + 1 >= totalPages}
                      onClick={() => setPage((prev) => Math.min(totalPages - 1, prev + 1))}
                    >
                      <span>Next</span>
                      <ChevronRight size={13} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              </div>
              <div className="table-scroll tracking-table-scroll">
                <table className="data-table tracking-table">
                  <thead>
                    <tr>
                      <th className="tracking-col-action">#</th>
                      {data.columns.map((name) => (
                        <th key={name}>{name}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {pageRows.map(({ origIndex, cells }) => {
                      const rowNumber = origIndex + 1;
                      const isActive = inspectedOrigIndex === origIndex;
                      return (
                        <tr
                          key={origIndex}
                          className={`row-clickable tracking-table-row${isActive ? " tracking-table-row-active" : ""}`}
                          onClick={() => {
                            if (globalThis.getSelection?.()?.toString()) return;
                            setInspectedOrigIndex(origIndex);
                          }}
                        >
                          <td className="tracking-cell-action">
                            <div className="tracking-row-action-cell">
                              <span className="tracking-row-index">#{rowNumber}</span>
                              <button
                                type="button"
                                className="tracking-inspect-btn"
                                aria-label={`Inspect row ${rowNumber}`}
                                onClick={(event) => {
                                  event.stopPropagation();
                                  setInspectedOrigIndex(origIndex);
                                }}
                              >
                                <Eye size={11} aria-hidden="true" />
                                <span>Inspect</span>
                              </button>
                            </div>
                          </td>
                          {cells.map((cell, j) => {
                            const colName = data.columns[j] ?? `column_${j + 1}`;
                            if (isBlob(cell)) {
                              return (
                                <td key={j} className="tracking-cell-scalar">
                                  <button
                                    type="button"
                                    className="run-tag blob-chip"
                                    aria-label={`Open blob row ${rowNumber} column ${colName}`}
                                    onClick={(event) => {
                                      event.stopPropagation();
                                      setViewer({ runId: run.run_id, blob: cell, caption: "Table blob" });
                                    }}
                                  >
                                    blob · {cell.content_type}
                                  </button>
                                </td>
                              );
                            }
                            if (cell === null || cell === undefined) {
                              return (
                                <td key={j} className="tracking-cell-scalar tracking-cell-null">
                                  —
                                </td>
                              );
                            }
                            if (isLongOrMultilineCell(cell)) {
                              const raw = cellRawText(cell);
                              return (
                                <td key={j} className="tracking-cell-long">
                                  <div className="tracking-cell-long-wrap">
                                    <div className="tracking-cell-preview">{formatPreviewText(raw)}</div>
                                    <span
                                      className="tracking-cell-meta"
                                      title={`${raw.length.toLocaleString()} characters`}
                                    >
                                      {formatCharCount(raw.length)}
                                    </span>
                                  </div>
                                </td>
                              );
                            }
                            if (isCompactScalarCell(cell)) {
                              const numericClass = typeof cell === "number" ? " tracking-cell-numeric" : "";
                              return (
                                <td key={j} className={`tracking-cell-scalar${numericClass}`}>
                                  {String(cell)}
                                </td>
                              );
                            }
                            return (
                              <td key={j} className="tracking-cell-medium">
                                {String(cell)}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {!data.rows.length ? (
                  <p className="run-panel-empty">No rows in this table snapshot.</p>
                ) : !totalFiltered ? (
                  <p className="run-panel-empty">
                    No rows matched &ldquo;{searchQuery.trim()}&rdquo;.{" "}
                    <button
                      type="button"
                      className="text-button tracking-clear-inline"
                      onClick={() => {
                        setSearchQuery("");
                        setPage(0);
                      }}
                    >
                      Clear search
                    </button>
                  </p>
                ) : null}
              </div>
            </>
          ) : null}
        </section>
      ) : (
        <EmptyState title="No tables yet" detail="Log evaluation cases with run.table()." />
      )}
      <div className="run-section-header">
        <h3>m.1 · media</h3>
        <span>{media.total} items · authenticated blob reads</span>
      </div>
      {!media.total ? (
        <EmptyState title="No media yet" detail="Log images, video or audio with run.media()." />
      ) : (
        <>
          <div className="tracking-media-grid">
            {cards.map(({ item, key: cardKey }, index) => (
              <article className="run-chart-cell histogram-panel" key={cardKey}>
                <div className="chart-cell-heading">
                  <span className="cell-index">m.{String(index + 1).padStart(2, "0")}</span>
                  <h4>{item.key}</h4>
                  <span>step {item.step ?? "unknown"}</span>
                </div>
                <button
                  type="button"
                  className="button button-secondary"
                  aria-label={`Open media ${item.caption ?? item.key}`}
                  onClick={() => setViewer({ runId: run.run_id, blob: item.blob, caption: item.caption ?? item.key })}
                >
                  Open media
                </button>
                {item.blob.available === false && <p className="run-panel-empty">Media not uploaded · unavailable</p>}
                {item.caption && <p className="media-caption">{item.caption}</p>}
                <p className="episode-note">
                  {item.blob.content_type} · {item.blob.bytes.toLocaleString()} bytes
                </p>
              </article>
            ))}
          </div>
          <div className="tracking-toolbar">
            <button type="button" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 100))}>
              Previous media
            </button>
            <button type="button" disabled={offset + 100 >= media.total} onClick={() => setOffset(offset + 100)}>
              Next media
            </button>
          </div>
        </>
      )}
      {data && inspectedEntry && (
        <RowInspectorDialog
          tableKey={key ?? data.key}
          step={data.step}
          columns={data.columns}
          row={inspectedEntry.cells}
          rowNumber={inspectedEntry.origIndex + 1}
          position={inspectedPos}
          totalVisible={totalFiltered}
          filtered={Boolean(trimmedSearch)}
          canPrev={inspectedPos > 0}
          canNext={inspectedPos + 1 < totalFiltered}
          onPrev={() => setInspectedOrigIndex(filteredRows[inspectedPos - 1].origIndex)}
          onNext={() => setInspectedOrigIndex(filteredRows[inspectedPos + 1].origIndex)}
          onOpenBlob={(blob, caption) => setViewer({ runId: run.run_id, blob, caption })}
          onClose={() => setInspectedOrigIndex(null)}
        />
      )}
      {viewer?.runId === run.run_id && (
        <MediaViewer
          key={JSON.stringify([run.run_id, viewer.blob.sha256])}
          runId={run.run_id}
          blob={media.media.find((item) => item.blob.sha256 === viewer.blob.sha256)?.blob ?? viewer.blob}
          caption={viewer.caption}
          loadBlob={loadBlob}
          revision={revision}
          onRetry={onRetry}
          onClose={() => setViewer(null)}
        />
      )}
    </div>
  );
}
