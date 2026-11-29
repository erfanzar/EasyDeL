// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileText,
  Search,
  Wrench,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { LazyLineChart } from "../components/charts/LazyLineChart";
import { EmptyState } from "../components/EmptyState";
import { LoadingState } from "../components/PageState";
import { ParsedPromptView, ParsedResponseView } from "../components/ParsedConversationView";
import { StepPicker, type StepMeta } from "../components/StepPicker";
import { TrackingState } from "../components/TrackingState";
import { copyTextToClipboard } from "../lib/clipboard";
import {
  extractPromptHeadline,
  parseCompletionPrompt,
  parseCompletionResponse,
  type ParsedResponse,
} from "../lib/completionParser";
import type {
  CompletionSort,
  CompletionStatsOptions,
  CompletionStatsResponse,
  RunCompletion,
  RunCompletionsOptions,
  RunCompletionsResponse,
  RunDetail,
  RunSeries,
  TrackingValue,
} from "../types";

export interface CompletionLoaders {
  loadCompletions: (id: string, options: RunCompletionsOptions, signal: AbortSignal) => Promise<RunCompletionsResponse>;
  loadCompletion: (id: string, itemId: string, signal: AbortSignal) => Promise<RunCompletion>;
  loadCompletionStats: (
    id: string,
    options: CompletionStatsOptions,
    signal: AbortSignal,
  ) => Promise<CompletionStatsResponse>;
}

type ResponseFilter = "all" | "passed" | "failed" | "truncated";

const fmt = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString(undefined, { maximumFractionDigits: 3 })
    : value == null
      ? "—"
      : String(value);
const percent = (value: number | null) => (value === null ? "—" : `${fmt(value * 100)}%`);

/** Descending numeric order, with encoded infinities decoded and NaN last. */
function compareValue(a: TrackingValue, b: TrackingValue): number {
  const decode = (value: TrackingValue) => (value === "inf" ? Infinity : value === "-inf" ? -Infinity : Number(value));
  const left = decode(a),
    right = decode(b);
  if (Number.isNaN(left)) return Number.isNaN(right) ? 0 : 1;
  if (Number.isNaN(right)) return -1;
  return left === right ? 0 : left > right ? -1 : 1;
}

function numericReward(value: TrackingValue): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function rewardToneClass(value: TrackingValue): string {
  const num = numericReward(value);
  if (num === null) return "";
  if (num > 0) return "completion-reward-pos";
  if (num <= 0) return "completion-reward-zero";
  return "";
}

function CopyResponseButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="parsed-copy-btn"
      aria-label={copied ? "Copied response" : "Copy raw response"}
      title="Copy raw response"
      onClick={(event) => {
        event.stopPropagation();
        void copyTextToClipboard(text).then((ok) => {
          if (!ok) return;
          setCopied(true);
          globalThis.setTimeout(() => setCopied(false), 1600);
        });
      }}
    >
      {copied ? <Check size={11} aria-hidden="true" /> : <Copy size={11} aria-hidden="true" />}
      <span>{copied ? "Copied" : "Copy"}</span>
    </button>
  );
}

function CompletionDetail({ group }: { group: RunCompletion }) {
  const [open, setOpen] = useState<Set<number>>(new Set());
  const [sort, setSort] = useState("index");
  const [responseFilter, setResponseFilter] = useState<ResponseFilter>("all");
  const [promptExpanded, setPromptExpanded] = useState(false);
  const [viewMode, setViewMode] = useState<"parsed" | "raw">("parsed");
  const [perCardRaw, setPerCardRaw] = useState<Set<number>>(new Set());
  const [showThinking, setShowThinking] = useState(false);

  const isLongPrompt = group.prompt.length > 400 || group.prompt.split("\n").length > 8;
  const parsedPrompt = useMemo(() => parseCompletionPrompt(group.prompt), [group.prompt]);

  const parsedResponses = useMemo(
    () =>
      group.responses.map((response, index) => ({
        ...response,
        index,
        parsed: parseCompletionResponse(response.text, {
          promptOpensThink: parsedPrompt.opensThinking,
          truncated: response.truncated === true,
        }),
      })),
    [group.responses, parsedPrompt.opensThinking],
  );

  const filterCounts = useMemo(() => {
    let passed = 0;
    let failed = 0;
    let truncated = 0;
    for (const row of parsedResponses) {
      const r = numericReward(row.reward);
      if (r !== null && r > 0) passed += 1;
      else if (r !== null) failed += 1;
      if (row.truncated) truncated += 1;
    }
    return { all: parsedResponses.length, passed, failed, truncated };
  }, [parsedResponses]);

  const rows = useMemo(() => {
    const filtered = parsedResponses.filter((row) => {
      if (responseFilter === "passed") {
        const r = numericReward(row.reward);
        return r !== null && r > 0;
      }
      if (responseFilter === "failed") {
        const r = numericReward(row.reward);
        return r !== null && r <= 0;
      }
      if (responseFilter === "truncated") return row.truncated === true;
      return true;
    });
    return [...filtered].sort((a, b) =>
      sort === "index"
        ? a.index - b.index
        : sort === "tokens"
          ? (b.tokens ?? -Infinity) - (a.tokens ?? -Infinity)
          : sort === "tokens_asc"
            ? (a.tokens ?? Infinity) - (b.tokens ?? Infinity)
            : compareValue(
                a[sort === "reward" ? "reward" : "advantage"],
                b[sort === "reward" ? "reward" : "advantage"],
              ) || a.index - b.index,
    );
  }, [parsedResponses, responseFilter, sort]);

  const maxAbsAdvantage = rows.reduce((best, row) => {
    const val = typeof row.advantage === "number" && Number.isFinite(row.advantage) ? Math.abs(row.advantage) : 0;
    return Math.max(best, val);
  }, 2.5);

  const hasAnyThinking = parsedResponses.some((r) => r.parsed.stats.thinkingCount > 0);
  const allExpanded = rows.length > 0 && rows.every((row) => open.has(row.index));

  const toggleRow = (index: number) => {
    setOpen((previous) => {
      const next = new Set(previous);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
  };

  const jumpToResponse = (index: number) => {
    setOpen((previous) => {
      const next = new Set(previous);
      next.add(index);
      return next;
    });
    const el = document.getElementById(`completion-card-${group.id}-${index}`);
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const renderStructurePills = (parsed: ParsedResponse) => {
    const { stats } = parsed;
    return (
      <span className="completion-structure-pills">
        {stats.turnCount > 0 && (
          <span className="parsed-meta-pill">
            {stats.turnCount} {stats.turnCount === 1 ? "turn" : "turns"}
          </span>
        )}
        {stats.toolCallCount > 0 && (
          <span className="parsed-meta-pill">
            <Wrench size={10} aria-hidden="true" />
            {stats.toolCallCount} {stats.toolCallCount === 1 ? "tool" : "tools"}
          </span>
        )}
        {stats.thinkingCount > 0 && (
          <span className="parsed-meta-pill">
            <Brain size={10} aria-hidden="true" />
            thinking
          </span>
        )}
        {stats.hasErrorSentinel && <span className="truncated-badge">env error</span>}
      </span>
    );
  };

  return (
    <section className="completion-detail" aria-label="Completion group detail">
      {group.zero_variance && (
        <p className="tracking-banner" role="note">
          Finite rewards have near-zero variance.
          {group.responses.every((response) => response.advantage === 0)
            ? " All logged advantages are 0."
            : " Explicitly supplied advantages may differ from automatically normalized advantages."}
        </p>
      )}

      <ParsedPromptView
        rawPrompt={group.prompt}
        parsed={parsedPrompt}
        answer={group.answer}
        groupLabel={group.group}
        mode={viewMode}
        onModeChange={(next) => {
          setViewMode(next);
          setPerCardRaw(new Set());
        }}
        promptExpanded={promptExpanded}
        onToggleExpand={() => setPromptExpanded((value) => !value)}
        isLongPrompt={isLongPrompt}
      />

      <dl className="run-stats completion-stats">
        {[
          ["Mean reward", fmt(group.mean_reward)],
          ["Std", fmt(group.std_reward)],
          ["Pass rate", percent(group.pass_rate)],
          ["Mean tokens", fmt(group.mean_tokens)],
          ["Truncated", fmt(group.truncated)],
        ].map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>

      <div className="tracking-toolbar completion-responses-toolbar">
        <div className="charts-toolbar-controls">
          <div className="segmented" role="group" aria-label="Filter responses">
            {(
              [
                ["all", `All (${filterCounts.all})`],
                ["passed", `Pass (${filterCounts.passed})`],
                ["failed", `Fail (${filterCounts.failed})`],
                ...(filterCounts.truncated > 0 ? [["truncated", `Truncated (${filterCounts.truncated})`]] : []),
              ] as Array<[ResponseFilter, string]>
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className={responseFilter === value ? "segment-active" : undefined}
                aria-pressed={responseFilter === value}
                onClick={() => setResponseFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>

          <label>
            Response sort{" "}
            <select aria-label="Response sort" value={sort} onChange={(event) => setSort(event.target.value)}>
              <option value="index">Index</option>
              <option value="reward">Highest reward</option>
              <option value="advantage">Advantage</option>
              <option value="tokens">Longest (tokens)</option>
              <option value="tokens_asc">Shortest (tokens)</option>
            </select>
          </label>

          {hasAnyThinking && viewMode === "parsed" && (
            <button
              type="button"
              className={`button button-secondary${showThinking ? " dock-toggle-active" : ""}`}
              aria-pressed={showThinking}
              onClick={() => setShowThinking((v) => !v)}
            >
              <Brain size={12} aria-hidden="true" />
              {showThinking ? "Hide thinking" : "Show thinking"}
            </button>
          )}

          {rows.length > 0 && (
            <button
              type="button"
              className="button button-secondary"
              onClick={() => setOpen(allExpanded ? new Set() : new Set(rows.map((row) => row.index)))}
            >
              {allExpanded ? "Collapse all responses" : "Expand all responses"}
            </button>
          )}
        </div>
        <span className="completion-safety-note">Parsed safely as text · click any response to inspect</span>
      </div>

      {rows.length > 0 ? (
        <>
          <div className="table-scroll completion-matrix-wrap">
            <table className="data-table completion-table completion-matrix-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Structure</th>
                  <th>Reward components</th>
                  <th className="numeric">Total reward</th>
                  <th>Advantage</th>
                  <th className="numeric">Tokens</th>
                  <th className="numeric">KL</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const advantage =
                    typeof row.advantage === "number" && Number.isFinite(row.advantage) ? row.advantage : null;
                  const rewardEntries = Object.entries(row.rewards);
                  const expanded = open.has(row.index);
                  return (
                    <tr
                      key={`matrix-${row.index}`}
                      className={`completion-matrix-row${expanded ? " completion-matrix-row-open" : ""}`}
                      onClick={() => {
                        if (globalThis.getSelection()?.toString()) return;
                        jumpToResponse(row.index);
                      }}
                    >
                      <td className="numeric monospace">{row.index + 1}</td>
                      <td className="completion-matrix-summary">
                        <div className="completion-matrix-preview">
                          {renderStructurePills(row.parsed)}
                          <span className="completion-card-chars">
                            {row.text.length.toLocaleString()} chars
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="reward-pills">
                          {rewardEntries.length ? (
                            rewardEntries.map(([key, value]) => (
                              <span key={key} className="run-tag">
                                {key} {fmt(value)}
                              </span>
                            ))
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </div>
                      </td>
                      <td className={`numeric monospace ${rewardToneClass(row.reward)}`}>{fmt(row.reward)}</td>
                      <td>
                        <div className="advantage-cell">
                          <span className="advantage-bar" aria-hidden="true">
                            <i
                              style={{
                                [advantage !== null && advantage < 0 ? "right" : "left"]: "50%",
                                width: `${advantage === null ? 0 : Math.min(50, (Math.abs(advantage) / maxAbsAdvantage) * 50)}%`,
                                background: advantage !== null && advantage < 0 ? "var(--red)" : "var(--ok)",
                              }}
                            />
                          </span>
                          <span className="numeric">{fmt(row.advantage)}</span>
                        </div>
                      </td>
                      <td className="numeric monospace">
                        {fmt(row.tokens)} {row.truncated && <span className="truncated-badge">truncated</span>}
                      </td>
                      <td className="numeric monospace">{fmt(row.kl)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="completion-cards-stack">
            {rows.map((row) => {
              const expanded = open.has(row.index);
              const cardMode: "parsed" | "raw" =
                viewMode === "raw" || perCardRaw.has(row.index) ? "raw" : "parsed";
              const advantage =
                typeof row.advantage === "number" && Number.isFinite(row.advantage) ? row.advantage : null;
              const rewardEntries = Object.entries(row.rewards);

              return (
                <article
                  key={`card-${row.index}`}
                  id={`completion-card-${group.id}-${row.index}`}
                  className={`completion-card${expanded ? " completion-card-expanded" : ""}`}
                >
                  <div className="completion-card-head">
                    <button
                      type="button"
                      className="completion-card-toggle"
                      aria-expanded={expanded}
                      aria-label={`${expanded ? "Collapse" : "Expand"} response ${row.index + 1}`}
                      onClick={() => toggleRow(row.index)}
                    >
                      {expanded ? (
                        <ChevronDown size={14} aria-hidden="true" />
                      ) : (
                        <ChevronRight size={14} aria-hidden="true" />
                      )}
                      <span className="completion-card-index">Response #{row.index + 1}</span>
                      <span className={`completion-reward-pill ${rewardToneClass(row.reward)}`}>
                        reward {fmt(row.reward)}
                      </span>
                      <span
                        className={`completion-adv-pill${
                          advantage !== null && advantage > 0
                            ? " completion-adv-pos"
                            : advantage !== null && advantage < 0
                              ? " completion-adv-neg"
                              : ""
                        }`}
                      >
                        adv {advantage !== null && advantage > 0 ? `+${fmt(advantage)}` : fmt(row.advantage)}
                      </span>
                      {row.tokens !== null && (
                        <span className="completion-card-stat">{row.tokens.toLocaleString()} tok</span>
                      )}
                      {row.kl !== null && <span className="completion-card-stat">kl {fmt(row.kl)}</span>}
                      {row.truncated && <span className="truncated-badge">truncated</span>}
                      {renderStructurePills(row.parsed)}
                    </button>

                    <div className="completion-card-actions">
                      {expanded && (
                        <button
                          type="button"
                          className="parsed-copy-btn"
                          onClick={() =>
                            setPerCardRaw((prev) => {
                              const next = new Set(prev);
                              if (next.has(row.index)) next.delete(row.index);
                              else next.add(row.index);
                              return next;
                            })
                          }
                          title={cardMode === "parsed" ? "Show raw response text" : "Show parsed view"}
                        >
                          {cardMode === "parsed" ? (
                            <>
                              <Code2 size={11} aria-hidden="true" />
                              <span>Raw</span>
                            </>
                          ) : (
                            <>
                              <FileText size={11} aria-hidden="true" />
                              <span>Parsed</span>
                            </>
                          )}
                        </button>
                      )}
                      <CopyResponseButton text={row.text} />
                    </div>
                  </div>

                  {rewardEntries.length > 0 && (
                    <div className="completion-card-rewards">
                      {rewardEntries.map(([key, value]) => (
                        <span key={key} className="run-tag">
                          {key} {fmt(value)}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="completion-response completion-card-body">
                    {expanded ? (
                      <ParsedResponseView
                        parsed={row.parsed}
                        rawText={row.text}
                        mode={cardMode}
                        showThinking={showThinking}
                      />
                    ) : (
                      <div className="completion-card-preview">
                        <span className="completion-card-preview-text">
                          {row.parsed.previewText || row.text.slice(0, 220)}
                        </span>
                        <span className="completion-card-chars">
                          {row.text.length.toLocaleString()} chars
                        </span>
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </>
      ) : (
        <EmptyState
          title="No responses match this filter"
          detail="Switch back to All responses to inspect every completion in this group."
        />
      )}
    </section>
  );
}

export function RunCompletions({
  run,
  loadCompletions,
  loadCompletion,
  loadCompletionStats,
  revision,
  onRetry,
}: CompletionLoaders & { run: RunDetail; revision: number; onRetry: () => void }) {
  const [step, setStep] = useState(""),
    [sort, setSort] = useState<CompletionSort>("recent"),
    [selected, setSelected] = useState(""),
    [groupFilter, setGroupFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const [chartsOpen, setChartsOpen] = useState(true);
  const query = JSON.stringify([run.run_id, step, sort, offset]);
  const [result, setResult] = useState<{
    query: string;
    list?: RunCompletionsResponse;
    stats?: CompletionStatsResponse;
    error?: Error;
  } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      loadCompletions(
        run.run_id,
        { ...(step === "" ? {} : { step: Number(step) }), sort, limit: 50, offset },
        controller.signal,
      ),
      loadCompletionStats(run.run_id, { points: 200 }, controller.signal),
    ])
      .then(([list, stats]) => {
        if (!controller.signal.aborted) setResult({ query, list, stats });
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted)
          setResult((prev) =>
            prev?.query === query && prev.list && prev.stats
              ? prev
              : { query, error: reason instanceof Error ? reason : new Error("Unable to load completions") },
          );
      });
    return () => controller.abort();
  }, [run.run_id, step, sort, offset, query, loadCompletions, loadCompletionStats, revision]);

  const trimmedGroupFilter = groupFilter.trim().toLowerCase();
  const visibleGroups =
    result?.query === query && result.list
      ? trimmedGroupFilter
        ? result.list.groups.filter(
            (group) =>
              group.group.toLowerCase().includes(trimmedGroupFilter) ||
              (group.prompt_preview ?? "").toLowerCase().includes(trimmedGroupFilter) ||
              group.prompt.toLowerCase().includes(trimmedGroupFilter),
          )
        : result.list.groups
      : [];

  const id = visibleGroups.find((item) => item.id === selected)?.id ?? visibleGroups[0]?.id;
  const detailQuery = JSON.stringify([run.run_id, id]);
  const [detail, setDetail] = useState<{ query: string; data?: RunCompletion; error?: Error } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    if (id)
      loadCompletion(run.run_id, id, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) setDetail({ query: detailQuery, data });
        })
        .catch((reason: unknown) => {
          if (!controller.signal.aborted)
            setDetail((prev) =>
              prev?.query === detailQuery && prev.data
                ? prev
                : {
                    query: detailQuery,
                    error: reason instanceof Error ? reason : new Error("Unable to load completion group"),
                  },
            );
        });
    return () => controller.abort();
  }, [run.run_id, id, detailQuery, loadCompletion, revision]);

  const stepMeta = useMemo(() => {
    const map = new Map<number, StepMeta>();
    for (const item of result?.stats?.steps ?? []) {
      const r = typeof item.mean_reward === "number" && Number.isFinite(item.mean_reward) ? item.mean_reward : null;
      const tok = typeof item.mean_tokens === "number" && Number.isFinite(item.mean_tokens) ? item.mean_tokens : null;
      const parts = [`Step ${item.step}`];
      if (r !== null) parts.push(`reward ${fmt(r)}`);
      if (tok !== null) parts.push(`${Math.round(tok).toLocaleString()} tok`);
      const tone: StepMeta["tone"] = r === null ? undefined : r >= 0.7 ? "ok" : r >= 0.35 ? "warn" : "bad";
      map.set(item.step, { title: parts.join(" · "), tone });
    }
    return map;
  }, [result?.stats?.steps]);

  if (result?.query !== query) return <LoadingState label="Loading completions" />;
  if (result.error) return <TrackingState error={result.error} onRetry={onRetry} />;
  const list = result.list!,
    stats = result.stats!;
  const pageStart = list.groups.length ? offset + 1 : 0;
  const pageEnd = offset + list.groups.length;

  return (
    <div className="page-stack">
      <div className="run-section-header run-section-accordion">
        <button
          type="button"
          className="metric-group-toggle"
          aria-expanded={chartsOpen}
          onClick={() => setChartsOpen((v) => !v)}
        >
          {chartsOpen ? (
            <ChevronDown size={14} aria-hidden="true" className="metric-group-chevron" />
          ) : (
            <ChevronRight size={14} aria-hidden="true" className="metric-group-chevron" />
          )}
          <span className="metric-group-title">g.0 · training signal</span>
          <span className="metric-group-count">
            Per step · {stats.steps.length} {stats.steps.length === 1 ? "step" : "steps"}
          </span>
        </button>
      </div>
      {chartsOpen && (
        <div className="run-chart-grid completion-signal">
          {(["mean_reward", "zero_variance_frac", "mean_tokens"] as const).map((key, i) => {
            const series: RunSeries = {
              key,
              rank: 0,
              total: stats.steps.length,
              nonfinite: 0,
              downsampled: false,
              attempts: [],
              replayed: [],
              points: stats.steps.map((item) => [item.step, item[key], item[key], item[key]]),
            };
            return (
              <article className="run-chart-cell" key={key}>
                <div className="chart-cell-heading">
                  <span className="cell-index">g.0{i + 1}</span>
                  <h4>{key}</h4>
                  <span>{stats.steps.length} steps</span>
                </div>
                <LazyLineChart series={series} x="step" smoothing={0} />
              </article>
            );
          })}
        </div>
      )}

      <div className="tracking-toolbar charts-toolbar">
        <div className="charts-toolbar-controls">
          <StepPicker
            steps={list.steps}
            value={step}
            onChange={(next) => {
              setStep(next);
              setSelected("");
              setOffset(0);
            }}
            ariaLabel="Completion step"
            emptyLabel="All"
            stepMeta={stepMeta}
          />
          <label>
            Sort groups{" "}
            <select
              aria-label="Group sort"
              value={sort}
              onChange={(event) => {
                setSort(event.target.value as CompletionSort);
                setSelected("");
                setOffset(0);
              }}
            >
              <option value="recent">Recent</option>
              <option value="zero_variance">Zero variance first</option>
              <option value="reward">Highest reward</option>
            </select>
          </label>
          {list.total > 0 && (
            <label className="search-field">
              <Search size={13} aria-hidden="true" />
              <span className="sr-only">Filter completion groups</span>
              <input
                type="search"
                aria-label="Filter completion groups"
                placeholder="Filter groups or problems…"
                value={groupFilter}
                onChange={(event) => setGroupFilter(event.target.value)}
              />
              {groupFilter && (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="Clear completion group filter"
                  onClick={() => setGroupFilter("")}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              )}
            </label>
          )}
        </div>
        <span>
          {list.total.toLocaleString()} groups
          {list.groups.length > 0 && list.total > list.groups.length ? ` · showing ${pageStart}–${pageEnd}` : ""}
        </span>
      </div>

      {!list.total ? (
        <EmptyState title="No completion groups yet" detail="Log prompt groups with run.completions()." />
      ) : !visibleGroups.length ? (
        <EmptyState
          title="No matching completion groups"
          detail={`No loaded groups matched "${groupFilter.trim()}". Clear the filter to inspect all groups.`}
        />
      ) : (
        <div className="completion-workspace">
          <aside className="completion-sidebar" aria-label="Completion groups panel">
            <section className="tracking-item-list completion-groups" aria-label="Completion groups">
              {visibleGroups.map((group) => {
                const headline = extractPromptHeadline(group.prompt, group.prompt_preview, 110);
                const passPct =
                  group.pass_rate !== null ? Math.max(0, Math.min(100, Math.round(group.pass_rate * 100))) : null;
                return (
                  <button
                    type="button"
                    key={group.id}
                    aria-pressed={group.id === id}
                    onClick={() => setSelected(group.id)}
                  >
                    <span className="completion-group-head">
                      <strong>{group.group}</strong>
                      <span>
                        step {group.step ?? "?"} · k={group.k}
                      </span>
                    </span>
                    {headline && (
                      <small className="completion-group-snippet" title={headline}>
                        {headline}
                      </small>
                    )}
                    <span className="completion-group-metrics">
                      <span>r={fmt(group.mean_reward)}</span>
                      {passPct !== null && (
                        <span className="completion-pass-badge">pass {passPct}%</span>
                      )}
                      {group.mean_tokens !== null && (
                        <span className="completion-tok-badge">{Math.round(group.mean_tokens).toLocaleString()} tok</span>
                      )}
                      {group.zero_variance && <span className="completion-zero-var-badge">σ=0</span>}
                      {group.truncated > 0 && <span className="truncated-badge">{group.truncated} trunc</span>}
                    </span>
                    {passPct !== null && (
                      <span className="completion-pass-track" aria-hidden="true">
                        <i style={{ width: `${passPct}%` }} />
                      </span>
                    )}
                  </button>
                );
              })}
            </section>
            {list.total > 50 && (
              <div className="tracking-toolbar completion-pagination">
                <button
                  type="button"
                  className="button button-secondary"
                  disabled={!offset}
                  onClick={() => setOffset(Math.max(0, offset - 50))}
                >
                  Previous groups
                </button>
                <button
                  type="button"
                  className="button button-secondary"
                  disabled={offset + 50 >= list.total}
                  onClick={() => setOffset(offset + 50)}
                >
                  Next groups
                </button>
              </div>
            )}
          </aside>

          <div className="completion-main">
            {detail?.query !== detailQuery ? (
              <LoadingState label="Loading completion group" />
            ) : detail.error ? (
              <TrackingState error={detail.error} onRetry={onRetry} />
            ) : detail.data ? (
              <CompletionDetail key={id} group={detail.data} />
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
