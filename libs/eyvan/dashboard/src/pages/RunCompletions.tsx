// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Brain, ChevronDown, ChevronRight, Code2, FileText, Wrench } from "lucide-react";
import { useMemo, useState } from "react";
import { LazyLineChart } from "../components/charts/LazyLineChart";
import { ParsedPromptView, ParsedResponseView } from "../components/ParsedConversationView";
import { StepPicker, type StepMeta } from "../components/StepPicker";
import type { DataColumn } from "../components/ui";
import {
  extractPromptHeadline,
  parseCompletionPrompt,
  parseCompletionResponse,
  type ParsedResponse,
} from "../lib/completionParser";
import type * as T from "../types";
import * as U from "../components/ui";

export interface CompletionLoaders {
  loadCompletions: (id: string, opts: T.RunCompletionsOptions, s: AbortSignal) => Promise<T.RunCompletionsResponse>;
  loadCompletion: (id: string, itemId: string, s: AbortSignal) => Promise<T.RunCompletion>;
  loadCompletionStats: (
    id: string,
    opts: T.CompletionStatsOptions,
    s: AbortSignal,
  ) => Promise<T.CompletionStatsResponse>;
}

type RespFilter = "all" | "passed" | "failed" | "truncated";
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
const rewardTone = (v: T.TrackingValue) => {
  const n = numOrNull(v);
  return n === null ? "" : n > 0 ? "completion-reward-pos" : "completion-reward-zero";
};
const decodeVal = (v: T.TrackingValue) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : Number(v));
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

const rewardPills = (rewards: Record<string, T.TrackingValue>, cls: string, empty = false) => {
  const entries = Object.entries(rewards);
  return entries.length ? (
    <div className={cls}>
      {entries.map(([k, v]) => (
        <span key={k} className="run-tag">
          {k} {U.fmtNum(v)}
        </span>
      ))}
    </div>
  ) : empty ? (
    <div className={cls}>{U.DASH}</div>
  ) : null;
};

function CompletionDetail({ group }: { group: T.RunCompletion }) {
  const [open, setOpen] = useState<Set<number>>(() => new Set());
  const [cardRaw, setCardRaw] = useState<Set<number>>(() => new Set());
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

  const { counts, hasThink } = useMemo(() => {
    let passed = 0,
      failed = 0,
      truncated = 0,
      think = false;
    for (const r of parsed) {
      const n = numOrNull(r.reward);
      if (n !== null && n > 0) passed += 1;
      else if (n !== null) failed += 1;
      if (r.truncated) truncated += 1;
      if (r.parsed.stats.thinkingCount > 0) think = true;
    }
    return { counts: { all: parsed.length, passed, failed, truncated }, hasThink: think };
  }, [parsed]);

  const rows = useMemo(() => {
    const list = parsed.filter((r) => {
      if (ui.filter === "passed") return (numOrNull(r.reward) ?? 0) > 0;
      if (ui.filter === "failed") {
        const n = numOrNull(r.reward);
        return n !== null && n <= 0;
      }
      return ui.filter === "truncated" ? r.truncated === true : true;
    });
    return [...list].sort((a, b) =>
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
  const cols = useMemo<DataColumn<ParsedRow>[]>(
    () => [
      U.col("idx", "#", (r) => r.index + 1, "numeric monospace"),
      U.col(
        "struct",
        "Structure",
        (r) => (
          <div className="completion-matrix-preview">
            {structurePills(r.parsed)}
            <span className="completion-card-chars">{r.text.length.toLocaleString()} chars</span>
          </div>
        ),
        "completion-matrix-summary",
      ),
      U.col("rews", "Reward components", (r) => rewardPills(r.rewards, "reward-pills", true)),
      U.col(
        "rew",
        "Total reward",
        (r) => <span className={rewardTone(r.reward)}>{U.fmtNum(r.reward)}</span>,
        "H:numeric monospace",
      ),
      U.col("adv", "Advantage", (r) => {
        const a = numOrNull(r.advantage);
        return (
          <div className="advantage-cell">
            <span className="advantage-bar" aria-hidden="true">
              <i
                style={{
                  [a !== null && a < 0 ? "right" : "left"]: "50%",
                  width: `${a === null ? 0 : Math.min(50, (Math.abs(a) / maxAdv) * 50)}%`,
                  background: a !== null && a < 0 ? "var(--red)" : "var(--ok)",
                }}
              />
            </span>
            <span className="numeric">{U.fmtNum(r.advantage)}</span>
          </div>
        );
      }),
      U.col(
        "tok",
        "Tokens",
        (r) => (
          <>
            {U.fmtNum(r.tokens)} {r.truncated && <span className="truncated-badge">truncated</span>}
          </>
        ),
        "H:numeric monospace",
      ),
      U.col("kl", "KL", (r) => U.fmtNum(r.kl), "H:numeric monospace"),
    ],
    [maxAdv],
  );

  const allExp = rows.length > 0 && rows.every((r) => open.has(r.index));
  const filterOpts: Array<[RespFilter, string]> = [
    ["all", `All (${counts.all})`],
    ["passed", `Pass (${counts.passed})`],
    ["failed", `Fail (${counts.failed})`],
    ...(counts.truncated > 0
      ? ([["truncated", `Truncated (${counts.truncated})`]] as Array<[RespFilter, string]>)
      : []),
  ];
  const jumpTo = (i: number) => {
    if (globalThis.getSelection()?.toString()) return;
    setOpen((p) => new Set(p).add(i));
    const el = document.getElementById(`completion-card-${group.id}-${i}`);
    if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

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
          setCardRaw(new Set());
        }}
        promptExpanded={ui.promptExp}
        onToggleExpand={() => patch({ promptExp: !ui.promptExp })}
        isLongPrompt={group.prompt.length > 400 || group.prompt.split("\n").length > 8}
      />
      {U.kvGrid("run-stats completion-stats", [
        ["Mean reward", U.fmtNum(group.mean_reward)],
        ["Std", U.fmtNum(group.std_reward)],
        ["Pass rate", U.fmtPct(group.pass_rate)],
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
        <span className="completion-safety-note">Parsed safely as text · click any response to inspect</span>
      </div>

      {rows.length > 0 ? (
        <>
          {U.tbl(rows, cols, (r) => `matrix-${r.index}`, {
            rowCls: (r) => `completion-matrix-row${open.has(r.index) ? " completion-matrix-row-open" : ""}`,
            onClick: (r) => jumpTo(r.index),
            cls: "completion-table completion-matrix-table",
            wrapCls: "table-scroll completion-matrix-wrap",
          })}
          <div className="completion-cards-stack">
            {rows.map((row) => {
              const exp = open.has(row.index),
                mode: "parsed" | "raw" = ui.viewMode === "raw" || cardRaw.has(row.index) ? "raw" : "parsed";
              const adv = numOrNull(row.advantage),
                advCls =
                  adv !== null && adv > 0
                    ? " completion-adv-pos"
                    : adv !== null && adv < 0
                      ? " completion-adv-neg"
                      : "";
              return (
                <article
                  key={`card-${row.index}`}
                  id={`completion-card-${group.id}-${row.index}`}
                  className={`completion-card${exp ? " completion-card-expanded" : ""}`}
                >
                  <div className="completion-card-head">
                    {U.rb(
                      <>
                        <span className="completion-card-index">Response #{row.index + 1}</span>
                        <span className={`completion-reward-pill ${rewardTone(row.reward)}`}>
                          reward {U.fmtNum(row.reward)}
                        </span>
                        <span className={`completion-adv-pill${advCls}`}>
                          adv {adv !== null && adv > 0 ? `+${U.fmtNum(adv)}` : U.fmtNum(row.advantage)}
                        </span>
                        {row.tokens !== null && (
                          <span className="completion-card-stat">{row.tokens.toLocaleString()} tok</span>
                        )}
                        {row.kl !== null && <span className="completion-card-stat">kl {U.fmtNum(row.kl)}</span>}
                        {row.truncated && <span className="truncated-badge">truncated</span>}
                        {structurePills(row.parsed)}
                      </>,
                      () => setOpen((p) => U.toggleSet(p, row.index)),
                      "completion-card-toggle",
                      {
                        expanded: exp,
                        aria: `${exp ? "Collapse" : "Expand"} response ${row.index + 1}`,
                        icon: exp ? ChevronDown : ChevronRight,
                        size: 14,
                      },
                    )}
                    <div className="completion-card-actions">
                      {exp &&
                        U.rb(
                          <span>{mode === "parsed" ? "Raw" : "Parsed"}</span>,
                          () => setCardRaw((p) => U.toggleSet(p, row.index)),
                          "parsed-copy-btn",
                          {
                            icon: mode === "parsed" ? Code2 : FileText,
                            size: 11,
                            title: mode === "parsed" ? "Show raw response text" : "Show parsed view",
                          },
                        )}
                      <U.CopyBtn text={row.text} aria="Copy raw response" title="Copy raw response" />
                    </div>
                  </div>
                  {rewardPills(row.rewards, "completion-card-rewards")}
                  <div className="completion-response completion-card-body">
                    {exp ? (
                      <ParsedResponseView
                        parsed={row.parsed}
                        rawText={row.text}
                        mode={mode}
                        showThinking={ui.showThink}
                      />
                    ) : (
                      <div className="completion-card-preview">
                        <span className="completion-card-preview-text">
                          {row.parsed.previewText || row.text.slice(0, 220)}
                        </span>
                        <span className="completion-card-chars">{row.text.length.toLocaleString()} chars</span>
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </>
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
        ].join(" · "),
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
        {U.accordionBtn(st.charts, () => patch({ charts: !st.charts }), "g.0 · training signal", {
          count: `Per step · ${U.plural(stats.steps.length, "step")}`,
        })}
      </div>
      {st.charts && (
        <div className="run-chart-grid completion-signal">
          {signalSeries.map((series, i) =>
            U.chartCell(
              `g.0${i + 1}`,
              series.key,
              `${stats.steps.length} steps`,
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
            ? ` · showing ${st.offset + 1}–${st.offset + list.groups.length}`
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
                    <span className="completion-group-head">
                      <strong>{g.group}</strong>
                      <span>
                        step {g.step ?? "?"} · k={g.k}
                      </span>
                    </span>
                    {headline && (
                      <small className="completion-group-snippet" title={headline}>
                        {headline}
                      </small>
                    )}
                    <span className="completion-group-metrics">
                      <span>r={U.fmtNum(g.mean_reward)}</span>
                      {passPct !== null && <span className="completion-pass-badge">pass {passPct}%</span>}
                      {g.mean_tokens !== null && (
                        <span className="completion-tok-badge">{Math.round(g.mean_tokens).toLocaleString()} tok</span>
                      )}
                      {g.zero_variance && <span className="completion-zero-var-badge">σ=0</span>}
                      {g.truncated > 0 && <span className="truncated-badge">{g.truncated} trunc</span>}
                    </span>
                    {passPct !== null && (
                      <span className="completion-pass-track" aria-hidden="true">
                        <i style={{ width: `${passPct}%` }} />
                      </span>
                    )}
                  </>,
                  () => patch({ sel: g.id }),
                  undefined,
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
