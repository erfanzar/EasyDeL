// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Brain, ChevronDown, ChevronRight, Code2, FileText, Wrench } from "lucide-react";
import { useMemo, useState } from "react";
import { LazyLineChart } from "../components/charts/LazyLineChart";
import { ParsedPromptView, ParsedResponseView } from "../components/ParsedConversationView";
import { StepPicker, type StepMeta } from "../components/StepPicker";
import * as U from "../components/ui";
import {
  extractPromptHeadline,
  parseCompletionPrompt,
  parseCompletionResponse,
  type ParsedResponse,
} from "../lib/completionParser";
import type * as T from "../types";

export interface CompletionLoaders {
  loadCompletions: (id: string, opts: T.RunCompletionsOptions, s: AbortSignal) => Promise<T.RunCompletionsResponse>;
  loadCompletion: (id: string, itemId: string, s: AbortSignal) => Promise<T.RunCompletion>;
  loadCompletionStats: (
    id: string,
    opts: T.CompletionStatsOptions,
    s: AbortSignal,
  ) => Promise<T.CompletionStatsResponse>;
}

type RespFilter = "all" | "positive" | "nonpositive" | "nonfinite" | "truncated";
type ParsedRow = T.RunCompletion["responses"][number] & { index: number; parsed: ParsedResponse };

const SIGNAL_KEYS = ["mean_reward", "zero_variance_frac", "mean_tokens"] as const;
const RESP_SORTS = [
  ["index", "Index"],
  ["reward", "Highest reward"],
  ["advantage", "Advantage"],
  ["tokens", "Longest (tokens)"],
  ["tokens_asc", "Shortest (tokens)"],
] as const;
const GROUP_SORTS = [
  ["recent", "Recent"],
  ["zero_variance", "Zero variance first"],
  ["reward", "Highest reward"],
] as const;

const numOrNull = (v: T.TrackingValue | null | undefined) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const rewardTone = (v: T.TrackingValue) =>
  numOrNull(v) === null ? "run-dropped" : Number(v) > 0 ? "completion-reward-pos" : "completion-reward-zero";
const decodeVal = (v: T.TrackingValue) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : Number(v));
const RESP_MATCH: Record<RespFilter, (r: ParsedRow) => boolean> = {
  all: () => true,
  positive: (r) => decodeVal(r.reward) > 0,
  nonpositive: (r) => decodeVal(r.reward) <= 0,
  nonfinite: (r) => numOrNull(r.reward) === null,
  truncated: (r) => r.truncated === true,
};
const RESP_COLS = [
  ["#", undefined],
  ["Response", undefined],
  ["Reward components", undefined],
  ["Total reward", "numeric"],
  ["Advantage", undefined],
  ["Tokens", "numeric"],
  ["KL", "numeric"],
] as const;
const cmpVal = (a: T.TrackingValue, b: T.TrackingValue) => {
  const l = decodeVal(a),
    r = decodeVal(b);
  return Number.isNaN(l) ? (Number.isNaN(r) ? 0 : 1) : Number.isNaN(r) ? -1 : l === r ? 0 : l > r ? -1 : 1;
};

const structurePills = (parsed: ParsedResponse) => {
  const { turnCount, toolCallCount, thinkingCount, hasErrorSentinel } = parsed.stats;
  return (
    <span className="completion-structure-pills">
      {turnCount > 0 && <span className="parsed-meta-pill">{U.plural(turnCount, "turn")}</span>}
      {toolCallCount > 0 && (
        <span className="parsed-meta-pill">
          <Wrench size={10} aria-hidden="true" />
          {U.plural(toolCallCount, "tool")}
        </span>
      )}
      {thinkingCount > 0 && (
        <span className="parsed-meta-pill">
          <Brain size={10} aria-hidden="true" />
          thinking
        </span>
      )}
      {hasErrorSentinel && <span className="truncated-badge">env error</span>}
    </span>
  );
};

const rewardPills = (rewards: Record<string, T.TrackingValue>) => {
  const entries = Object.entries(rewards);
  return entries.length ? (
    <div className="reward-pills">
      {entries.map(([k, v]) => (
        <span key={k} className="run-tag">
          {k} {U.fmtNum(v)}
        </span>
      ))}
    </div>
  ) : (
    U.DASH
  );
};

/** One response: a row of numbers with a short preview, and the full text in a second row when open. */
function ResponseRows(p: {
  row: ParsedRow;
  open: boolean;
  mode: "parsed" | "raw";
  showThinking: boolean;
  maxAdvantage: number;
  onToggle: () => void;
  onToggleRaw?: () => void;
}) {
  const { row, open, mode } = p;
  const adv = numOrNull(row.advantage),
    n = row.index + 1;
  const cells = [
    U.rb(
      n,
      (e) => {
        e.stopPropagation();
        p.onToggle();
      },
      "completion-toggle",
      {
        expanded: open,
        aria: `${open ? "Collapse" : "Expand"} response ${n}`,
        icon: open ? ChevronDown : ChevronRight,
        size: 14,
      },
    ),
    <>
      {!open && (
        <span className="completion-preview">
          {row.parsed.previewText || row.text.slice(0, 220) || "(empty response)"}
        </span>
      )}
      <span className="completion-row-facts">
        <span>{row.text.length.toLocaleString()} chars</span>
        {structurePills(row.parsed)}
      </span>
    </>,
    rewardPills(row.rewards),
    <span className={rewardTone(row.reward)}>{U.fmtNum(row.reward)}</span>,
    <div className="advantage-cell">
      <span className="advantage-bar" aria-hidden="true">
        <i
          style={{
            [adv !== null && adv < 0 ? "right" : "left"]: "50%",
            width: `${adv === null ? 0 : Math.min(50, (Math.abs(adv) / p.maxAdvantage) * 50)}%`,
            background: adv !== null && adv < 0 ? "var(--danger)" : "var(--success)",
          }}
        />
      </span>
      <span className="numeric">{U.fmtNum(row.advantage)}</span>
    </div>,
    <>
      {U.fmtNum(row.tokens)} {row.truncated && <span className="truncated-badge">truncated</span>}
    </>,
    U.fmtNum(row.kl),
  ];
  return (
    <>
      <tr
        className={U.cx("completion-row", open && "completion-row-open")}
        onClick={() => {
          if (!globalThis.getSelection()?.toString()) p.onToggle();
        }}
      >
        {cells.map((cell, i) => (
          <td key={RESP_COLS[i][0]} data-label={RESP_COLS[i][0]} className={RESP_COLS[i][1]}>
            {cell}
          </td>
        ))}
      </tr>
      {open && (
        <tr className="completion-detail-row">
          <td colSpan={RESP_COLS.length}>
            <div className="completion-detail-actions">
              {p.onToggleRaw &&
                U.rb(<span>{mode === "parsed" ? "Raw" : "Parsed"}</span>, p.onToggleRaw, "parsed-copy-btn", {
                  icon: mode === "parsed" ? Code2 : FileText,
                  size: 11,
                  title: mode === "parsed" ? "Show raw response text" : "Show parsed view",
                })}
              <U.CopyBtn text={row.text} aria={`Copy response ${n}`} title="Copy raw response" />
            </div>
            <div className="completion-response">
              <ParsedResponseView parsed={row.parsed} rawText={row.text} mode={mode} showThinking={p.showThinking} />
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

function CompletionDetail({ group }: { group: T.RunCompletion }) {
  const [open, setOpen] = useState<Set<number>>(() => new Set());
  const [rawRows, setRawRows] = useState<Set<number>>(() => new Set());
  const [ui, patch] = U.usePatch({
    sort: "index",
    filter: "all" as RespFilter,
    promptExp: false,
    viewMode: "parsed" as "parsed" | "raw",
    showThink: false,
  });

  const parsedPrompt = useMemo(() => parseCompletionPrompt(group.prompt), [group.prompt]);
  const parsed = useMemo<ParsedRow[]>(
    () =>
      group.responses.map((r, index) => ({
        ...r,
        index,
        parsed: parseCompletionResponse(r.text, {
          promptOpensThink: parsedPrompt.opensThinking,
          truncated: r.truncated === true,
        }),
      })),
    [group.responses, parsedPrompt.opensThinking],
  );

  const hasThink = parsed.some((r) => r.parsed.stats.thinkingCount > 0);
  const count = (filter: RespFilter) => parsed.filter(RESP_MATCH[filter]).length;

  const rows = useMemo(() => {
    return parsed
      .filter(RESP_MATCH[ui.filter])
      .sort((a, b) =>
        ui.sort === "index"
          ? a.index - b.index
          : ui.sort === "tokens"
            ? (b.tokens ?? -Infinity) - (a.tokens ?? -Infinity)
            : ui.sort === "tokens_asc"
              ? (a.tokens ?? Infinity) - (b.tokens ?? Infinity)
              : cmpVal(
                  a[ui.sort === "reward" ? "reward" : "advantage"],
                  b[ui.sort === "reward" ? "reward" : "advantage"],
                ) || a.index - b.index,
      );
  }, [parsed, ui.filter, ui.sort]);

  const maxAdv = useMemo(() => rows.reduce((m, r) => Math.max(m, Math.abs(numOrNull(r.advantage) ?? 0)), 2.5), [rows]);

  const allExp = rows.length > 0 && rows.every((r) => open.has(r.index));
  const filterOpts: Array<[RespFilter, string]> = [
    ["all", `All (${parsed.length})`],
    ["positive", `Reward > 0 (${count("positive")})`],
    ["nonpositive", `Reward ≤ 0 (${count("nonpositive")})`],
  ];
  if (count("nonfinite")) filterOpts.push(["nonfinite", `Non-finite (${count("nonfinite")})`]);
  if (count("truncated")) filterOpts.push(["truncated", `Truncated (${count("truncated")})`]);

  return (
    <section className="completion-detail" aria-label="Completion group detail">
      {group.zero_variance && (
        <p className="tracking-banner" role="note">
          Finite rewards have near-zero variance.
          {group.responses.every((r) => r.advantage === 0)
            ? " All logged advantages are 0."
            : " Explicitly supplied advantages may differ from automatically normalized advantages."}
        </p>
      )}
      <ParsedPromptView
        rawPrompt={group.prompt}
        parsed={parsedPrompt}
        answer={group.answer}
        groupLabel={group.group}
        mode={ui.viewMode}
        onModeChange={(viewMode) => {
          patch({ viewMode });
          setRawRows(new Set());
        }}
        promptExpanded={ui.promptExp}
        onToggleExpand={() => patch({ promptExp: !ui.promptExp })}
        isLongPrompt={group.prompt.length > 400 || group.prompt.split("\n").length > 8}
      />
      {U.kvGrid("run-stats completion-stats", [
        ["Mean reward", U.fmtNum(group.mean_reward)],
        ["Std", U.fmtNum(group.std_reward)],
        ["Reward > 0", U.fmtPct(group.pass_rate)],
        ["Mean tokens", U.fmtNum(group.mean_tokens)],
        ["Truncated", U.fmtNum(group.truncated)],
      ])}
      <div className="tracking-toolbar completion-responses-toolbar">
        <div className="charts-toolbar-controls">
          {U.segmented("Filter responses", ui.filter, (filter) => patch({ filter }), filterOpts)}
          {U.sel("Response sort", ui.sort, (sort) => patch({ sort }), RESP_SORTS)}
          {hasThink &&
            ui.viewMode === "parsed" &&
            U.btn(ui.showThink ? "Hide thinking" : "Show thinking", () => patch({ showThink: !ui.showThink }), {
              icon: Brain,
              cls: ui.showThink ? "dock-toggle-active" : undefined,
              pressed: ui.showThink,
            })}
          {rows.length > 0 &&
            U.btn(allExp ? "Collapse all responses" : "Expand all responses", () =>
              setOpen(allExp ? new Set() : new Set(rows.map((r) => r.index))),
            )}
        </div>
      </div>

      {rows.length > 0 ? (
        <div className="table-scroll completion-table-wrap">
          <table className="data-table completion-table" aria-label="Responses">
            <thead>
              <tr>
                {RESP_COLS.map(([label, cls]) => (
                  <th key={label} className={cls}>
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <ResponseRows
                  key={row.index}
                  row={row}
                  open={open.has(row.index)}
                  mode={ui.viewMode === "raw" || rawRows.has(row.index) ? "raw" : "parsed"}
                  showThinking={ui.showThink}
                  maxAdvantage={maxAdv}
                  onToggle={() => setOpen((p) => U.toggleSet(p, row.index))}
                  onToggleRaw={
                    ui.viewMode === "parsed" ? () => setRawRows((p) => U.toggleSet(p, row.index)) : undefined
                  }
                />
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        U.empty(
          "No responses match this filter",
          "Switch back to All responses to inspect every completion in this group.",
        )
      )}
    </section>
  );
}

export function RunCompletions(p: CompletionLoaders & U.RunSubProps) {
  const { run, loadCompletions, loadCompletion, loadCompletionStats, revision, onRetry } = p;
  const [st, patch] = U.usePatch({
    step: "",
    sort: "recent" as T.CompletionSort,
    sel: "",
    q: "",
    offset: 0,
    charts: true,
  });

  const listRes = U.useQuery(
    async (s) => {
      const [list, stats] = await Promise.all([
        loadCompletions(
          run.run_id,
          { ...(st.step === "" ? {} : { step: Number(st.step) }), sort: st.sort, limit: 50, offset: st.offset },
          s,
        ),
        loadCompletionStats(run.run_id, { points: 200 }, s),
      ]);
      return { list, stats };
    },
    [run.run_id, st.step, st.sort, st.offset, loadCompletions, loadCompletionStats],
    { rev: revision, keep: false },
  );

  const visibleGroups = useMemo(() => {
    const groups = listRes.data?.list.groups ?? [],
      q = st.q.trim().toLowerCase();
    return q
      ? groups.filter((g) => `${g.group}\0${g.prompt_preview ?? ""}\0${g.prompt}`.toLowerCase().includes(q))
      : groups;
  }, [listRes.data?.list.groups, st.q]);

  const id = visibleGroups.find((g) => g.id === st.sel)?.id ?? visibleGroups[0]?.id;
  const detailRes = U.useQuery((s) => loadCompletion(run.run_id, id!, s), [run.run_id, id, loadCompletion], {
    enabled: Boolean(id),
    rev: revision,
    keep: false,
  });

  const { stepMeta, signalSeries } = useMemo(() => {
    const steps = listRes.data?.stats.steps ?? [],
      map = new Map<number, StepMeta>();
    for (const item of steps) {
      const r = numOrNull(item.mean_reward),
        tok = numOrNull(item.mean_tokens);
      map.set(item.step, {
        title: [
          `Step ${item.step}`,
          ...(r !== null ? [`reward ${U.fmtNum(r)}`] : []),
          ...(tok !== null ? [`${Math.round(tok).toLocaleString()} tok`] : []),
        ].join(", "),
        tone: r === null ? undefined : r >= 0.7 ? "ok" : r >= 0.35 ? "warn" : "bad",
      });
    }
    return {
      stepMeta: map,
      signalSeries: SIGNAL_KEYS.map((key) =>
        U.mkSeries(
          key,
          steps.map((i) => [i.step, i[key], i[key], i[key]]),
        ),
      ),
    };
  }, [listRes.data?.stats.steps]);

  const gate = U.trackingGate(listRes, "Loading completions", onRetry);
  if (gate) return gate;
  const { list, stats } = listRes.data!,
    detailGate = id ? U.trackingGate(detailRes, "Loading completion group", onRetry) : null;

  return (
    <div className="page-stack">
      <div className="run-section-header run-section-accordion">
        {U.accordionBtn(st.charts, () => patch({ charts: !st.charts }), "Training signal", {
          count: U.plural(stats.steps.length, "step"),
        })}
      </div>
      {st.charts && (
        <div className="run-chart-grid completion-signal">
          {signalSeries.map((series) =>
            U.chartCell(
              "",
              series.key,
              U.plural(stats.steps.length, "step"),
              <LazyLineChart series={series} x="step" smoothing={0} />,
              {
                key: series.key,
              },
            ),
          )}
        </div>
      )}
      <div className="tracking-toolbar charts-toolbar">
        <div className="charts-toolbar-controls">
          <StepPicker
            steps={list.steps}
            value={st.step}
            onChange={(step) => patch({ step, sel: "", offset: 0 })}
            ariaLabel="Completion step"
            emptyLabel="All"
            stepMeta={stepMeta}
          />
          {U.sel(
            "Sort groups",
            st.sort,
            (v) => patch({ sort: v as T.CompletionSort, sel: "", offset: 0 }),
            GROUP_SORTS,
            {
              aria: "Group sort",
            },
          )}
          {list.total > 0 &&
            U.searchBox(st.q, (q) => patch({ q }), "Filter completion groups", "Filter groups or problems…")}
        </div>
        <span>
          {list.total.toLocaleString()} groups
          {list.groups.length > 0 && list.total > list.groups.length
            ? `, showing ${st.offset + 1}–${st.offset + list.groups.length}`
            : ""}
        </span>
      </div>

      {!list.total ? (
        U.empty("No completion groups yet", "Log prompt groups with run.completions().")
      ) : !visibleGroups.length ? (
        U.empty(
          "No matching completion groups",
          `No loaded groups matched "${st.q.trim()}". Clear the filter to inspect all groups.`,
        )
      ) : (
        <div className="completion-workspace">
          <aside className="completion-sidebar" aria-label="Completion groups panel">
            <section className="tracking-item-list completion-groups" aria-label="Completion groups">
              {visibleGroups.map((g) => {
                const headline = extractPromptHeadline(g.prompt, g.prompt_preview, 110);
                const passPct = g.pass_rate !== null ? Math.max(0, Math.min(100, Math.round(g.pass_rate * 100))) : null;
                return U.rb(
                  <>
                    <span className="completion-group-title" title={headline || g.group}>
                      {headline || g.group}
                    </span>
                    <span className="completion-group-line">
                      <span>Step {g.step ?? "?"}</span>
                      <span>k {g.k}</span>
                      <span>Reward {U.fmtNum(g.mean_reward)}</span>
                      {passPct !== null && <span>Reward &gt; 0: {passPct}%</span>}
                      {g.mean_tokens !== null && <span>{Math.round(g.mean_tokens).toLocaleString()} tokens</span>}
                    </span>
                    {(g.zero_variance || g.truncated > 0) && (
                      <span className="completion-group-line completion-group-warn">
                        {g.zero_variance && (
                          <span title={`All ${g.k} responses got the same reward`}>
                            <span className="run-status-dot run-dot-warn" aria-hidden="true" />
                            No learning signal
                          </span>
                        )}
                        {g.truncated > 0 && <span>{g.truncated} truncated</span>}
                      </span>
                    )}
                  </>,
                  () => patch({ sel: g.id }),
                  "completion-group-row",
                  { key: g.id, pressed: g.id === id },
                );
              })}
            </section>
            {list.total > 50 &&
              U.pager(st.offset, 50, list.total, (offset) => patch({ offset }), {
                item: "groups",
                cls: "tracking-toolbar completion-pagination",
              })}
          </aside>
          <div className="completion-main">
            {detailGate ?? (id && detailRes.data ? <CompletionDetail key={id} group={detailRes.data} /> : null)}
          </div>
        </div>
      )}
    </div>
  );
}
