// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/evals-inference.css";
import "../styles/evaluations.css";
import * as Ic from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { ApiError, workloadStatus } from "../api/client";
import { BUILTIN_EASYDEL_BENCHMARKS, BUILTIN_EASYDEL_CATALOG } from "../components/easydel/yamlSync";
import * as S from "../components/ui";
import {
  formatDateTime,
  formatDurationSeconds,
  formatSpend,
  formatTokenCount,
  groupShapeOffers,
  parseTokenCount,
  podsHint,
  titleCase,
  zonesForOffer,
} from "../lib/format";
import type * as T from "../types";
import { EvaluationReview, matchesEvaluation } from "./EvaluationReview";
import { extractServeSummary, loadServeBundle, Pairs, ServeSpecMeta } from "./InferencePage";

export interface EvaluationsPageProps {
  initialEvaluationId?: string;
  initialInferenceWorkflowId?: string;
  initialEndpointUrl?: string;
  initialServedModel?: string;
  loadCatalog: (signal?: AbortSignal) => Promise<T.EasyDeLCatalogResponse>;
  loadWorkflows: (options: T.WorkflowListOptions, signal: AbortSignal) => Promise<T.WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowDetailResponse>;
  loadEvaluations: (options?: { limit?: number }, signal?: AbortSignal) => Promise<T.EvaluationListResponse>;
  loadEvaluation: (workloadId: string, signal: AbortSignal) => Promise<T.EvaluationRunDetail>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  loadExperiments?: (signal?: AbortSignal) => Promise<T.ExperimentRecord[]>;
  onPreviewEvaluation: (input: T.EvalKickoffRequest, signal: AbortSignal) => Promise<T.EvaluationPreflight>;
  onKickoffEvaluation: (
    input: T.EvalKickoffRequest,
    key: string,
    signal: AbortSignal,
  ) => Promise<T.EvalKickoffResponse>;
  onCreateServeWorkflow?: () => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onOpenRun?: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

type Admission =
  | { phase: "checking" | "failed"; body: T.EvalKickoffRequest }
  | {
      phase: "review" | "sending" | "uncertain" | "rejected";
      body: T.EvalKickoffRequest;
      key: string;
      report: T.EvaluationPreflight;
    }
  | { phase: "accepted"; workloadId: string; workflowId?: string };

/** Names the plane generates repeat a workflow or workload ID (`evaluation_name` in _workflow_helpers.py). */
const GENERATED_NAME = /^eval-(?:w[fl]_[0-9a-f]+|live)(?:-|$)/;
const validId = (id: unknown): id is string => typeof id === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(id);

/** The API returns the newest evaluations first and accepts at most 200 per request. */
const PAGE_SIZE = 50;
const MAX_LOADED = 200;

/** [id, label, benchmarks, max tokens (null is Auto), reasoning effort (empty is Default), harbor agent] */
const SUITE_PRESETS: Array<[string, string, string[], number | null, string, string?]> = [
  ["frontier_262k", "Frontier reasoning 256K", ["aime25", "lcb_v6", "gpqa_diamond"], 262_144, "xhigh"],
  ["agentic_swe", "Agentic SWE", ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro"], null, "", "claude-code"],
  ["math_olympiad", "Math olympiad", ["aime24", "aime25", "hmmt_feb25", "math500", "amc23"], 32_768, ""],
  ["coding_suite", "Coding", ["lcb_v6", "livecodebench", "humaneval_plus", "mbpp_plus"], 65_536, ""],
];
/** The form starts on the first suite, with all of its settings applied. */
const [, , DEFAULT_BENCHMARKS, DEFAULT_MAX_TOKENS, DEFAULT_EFFORT] = SUITE_PRESETS[0];
const CATEGORY_TABS: Array<[string, string]> = [
  ["all", "All"],
  ["math", "Math"],
  ["science", "Science and knowledge"],
  ["coding", "Coding"],
  ["agentic", "Agentic SWE and terminal"],
  ["lm_eval", "lm-eval harness"],
];
/** Max tokens shortcuts beside the field; each fills the exact number (Auto clears it). */
const MAX_TOKENS_PRESETS: Array<[string, number | null]> = [
  ["Auto", null],
  ["32K", 32_768],
  ["64K", 65_536],
  ["128K", 131_072],
  ["256K", 262_144],
];
const REASONING_LEVELS: Array<[string, string]> = [
  ["Default", ""],
  ["Low", "low"],
  ["Medium", "medium"],
  ["High", "high"],
  ["Extra high", "xhigh"],
];
const HARBOR_AGENTS = ["claude-code", "mini-swe-agent", "terminus-2"];
const METRIC_LABELS: Array<[string, string]> = [
  ["avg_at_k", "Average over k samples"],
  ["pass_rate", "Pass rate"],
  ["pass_at_k", "Any of k samples passes"],
  ["acc_norm", "Normalized accuracy"],
  ["exact_match", "Exact match"],
  ["acc", "Accuracy"],
];
const GRADER_LABELS: Record<string, string> = {
  math_int: "Integer answer",
  math_expr: "Math expression",
  mcqa: "Multiple choice",
  short_answer: "Short answer",
  ifeval: "Instruction checks",
  livecodebench: "LiveCodeBench tests",
  evalplus: "EvalPlus tests",
  harbor_verifier: "Harbor verifier",
  lm_eval: "lm-eval",
};
/** Raw states whose dashboard word differs. The rest read as they are. */
const STATE_LABELS: Record<string, string> = {
  pending: "Queued",
  admitted: "Planning",
  leased: "Provisioning",
  dispatching: "Provisioning",
  succeeded: "Completed",
};
const WAITING_STATES = new Set(["pending", "admitted", "leased", "dispatching"]);
const FINISHED_STATES = new Set(["succeeded", "failed", "cancelled"]);
const stateLabel = (state: string) => (validId(state) ? (STATE_LABELS[state] ?? titleCase(state)) : "Unknown");
const shortId = (id: string) => (id.length > 14 ? `${id.slice(0, 11)}…` : id);
const NUM_OPT_FIELDS: ReadonlyArray<
  [
    "k" | "temperature" | "concurrency" | "num_fewshot" | "limit",
    string,
    string,
    string,
    number?,
    number?,
    string?,
    string?,
  ]
> = [
  ["temperature", "Temperature", "Eval temperature override", "0.6", 0, 5, "0.05"],
  ["k", "Samples (k)", "Samples k override", "Auto", 1, 256],
  ["concurrency", "Concurrency", "Eval concurrency override", "32", 1, 1024],
  ["num_fewshot", "Few-shot examples", "Few-shot count", "Auto", 0, 100],
  [
    "limit",
    "Limit items per benchmark",
    "Eval item limit",
    "All",
    1,
    undefined,
    undefined,
    "Use a small number for a quick check",
  ],
];
/** Temperature and samples sit in the Generation step; the rest live under Advanced. */
const GEN_FIELDS = NUM_OPT_FIELDS.slice(0, 2);
const ADVANCED_FIELDS = NUM_OPT_FIELDS.slice(2);
const ENDPOINT_FIELDS: ReadonlyArray<["openai" | "model" | "anthropic" | "secret", string, string, string, string?]> = [
  ["openai", "OpenAI-compatible URL", "Live endpoint OpenAI URL", "http://192.0.2.12:11556/v1"],
  ["model", "Served model ID", "Live endpoint served model", "Qwen/Qwen3-32B"],
  [
    "anthropic",
    "Anthropic URL (optional, for Harbor Claude Code)",
    "Live endpoint Anthropic URL",
    "http://192.0.2.12:11556",
  ],
  [
    "secret",
    "API key secret reference (optional)",
    "API key secret mount",
    "gcp-secret://project/esurge-key or ESURGE_API_KEY",
    "Use a gcp-secret:// or file:/// URI or a secret mount key. Never paste a plaintext key.",
  ],
];
const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const fmtScore = (v: number | null) => (v === null ? "-" : `${(v >= 0 && v <= 1 ? v * 100 : v).toFixed(1)}%`);
const metricLabel = (key: string | undefined) => METRIC_LABELS.find(([k]) => k === key)?.[1] ?? key ?? "Score";
const primaryMetric = (spec: T.EasyDeLBenchmarkSpec | undefined, m: T.EvaluationBenchmarkMetrics) =>
  spec?.primary_metric ?? METRIC_LABELS.find(([k]) => m[k] !== undefined)?.[0];
const progressPct = (m: T.EvaluationBenchmarkMetrics, state: string) => {
  const done = asNum(m.completed);
  const total = asNum(m.total);
  const exp = asNum(m.progress_pct);
  const raw =
    done !== null && total !== null && total > 0
      ? (done / total) * 100
      : exp !== null
        ? exp <= 1
          ? exp * 100
          : exp
        : (state === "succeeded" || state === "completed") && asNum(m.score) !== null
          ? 100
          : 0;
  return Math.max(0, Math.min(100, raw));
};

const step = (n: number, title: string, ready: boolean, summary: ReactNode, body: ReactNode, action?: ReactNode) => (
  <section className="ei-step" aria-labelledby={`ei-step-${n}`}>
    <header className="ei-step-head">
      <span className={S.cx("ei-step-num", ready && "ei-step-num-done")} aria-hidden="true">
        {ready ? S.ico(Ic.Check, 12) : n}
      </span>
      <h3 id={`ei-step-${n}`}>{title}</h3>
      <span className="ei-step-summary">{summary}</span>
      {action}
    </header>
    <div className="ei-step-body">{body}</div>
  </section>
);

const optionGroup = <V,>(label: string, items: Array<[string, V]>, active: V, onPick: (v: V) => void) => (
  <div className="ei-option-group" role="group" aria-label={label}>
    <span className="ei-option-label">{label}</span>
    <div className="ei-option-row">
      {items.map(([text, val]) =>
        S.rb(text, () => onPick(val), S.cx("ei-option", active === val && "ei-option-on"), {
          key: text,
          pressed: active === val,
        }),
      )}
    </div>
  </div>
);

interface BenchResult {
  id: string;
  spec?: T.EasyDeLBenchmarkSpec;
  m: T.EvaluationBenchmarkMetrics;
  /** Run state, or "missing" for a benchmark the tracker has no score for. */
  state: string;
}

const resultColumns = S.cols<BenchResult>([
  [
    "bench",
    "Benchmark",
    ({ id, spec }) => (
      <span className="ei-cell-stack">
        <strong>{spec?.display_name ?? id}</strong>
        <span className="ei-sub mono">{id}</span>
      </span>
    ),
  ],
  [
    "progress",
    "Progress",
    ({ id, spec, m, state }) => {
      const pct = progressPct(m, state);
      const done = asNum(m.completed);
      const total = asNum(m.total);
      return (
        <span className="ei-cell-stack ei-progress-cell">
          <span className="tabular">
            {done !== null && total !== null
              ? `${done} / ${total}`
              : pct > 0
                ? `${Math.round(pct)}%`
                : WAITING_STATES.has(state)
                  ? "Not started"
                  : "Not reported"}
          </span>
          <span
            className={S.cx("ei-bar", pct >= 100 && "ei-bar-done")}
            role="progressbar"
            aria-label={`${spec?.display_name ?? id} progress`}
            aria-valuenow={Math.round(pct)}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <span style={{ width: `${pct}%` }} />
          </span>
        </span>
      );
    },
  ],
  [
    "score",
    "Score",
    ({ spec, m }) => (
      <span className="ei-cell-stack">
        <strong className="ei-score tabular">{fmtScore(asNum(m.score))}</strong>
        <span className="ei-sub">{metricLabel(primaryMetric(spec, m))}</span>
      </span>
    ),
  ],
  [
    "details",
    "Details",
    ({ spec, m }) => {
      const n = (k: keyof T.EvaluationBenchmarkMetrics) => asNum(m[k]);
      const trunc = n("trunc_pct");
      const tokS = n("tok_per_s") ?? n("agg_tok_per_s");
      const elapsed = n("elapsed_s");
      const items: Array<[string, string | null, string?]> = [
        ["Majority of k samples", n("maj_at_k") === null ? null : fmtScore(n("maj_at_k"))],
        [
          metricLabel("pass_at_k"),
          primaryMetric(spec, m) === "pass_at_k" || n("pass_at_k") === null ? null : fmtScore(n("pass_at_k")),
        ],
        ["Passes among finished answers", n("pass_given_stop") === null ? null : fmtScore(n("pass_given_stop"))],
        // Already a percentage, unlike the scores: 0.5 here means 0.5%.
        [
          "Cut off at token limit",
          trunc === null ? null : `${trunc.toFixed(1)}%`,
          trunc !== null && trunc > 5 ? "ei-warn" : undefined,
        ],
        ["Speed", tokS === null ? null : `${tokS.toFixed(1)} tok/s`],
        ["Elapsed", elapsed === null ? null : formatDurationSeconds(elapsed)],
      ];
      const shown = items.filter(([, v]) => v !== null);
      return shown.length ? (
        <span className="ei-pairs ei-pairs-tight">
          {shown.map(([k, v, cls]) => (
            <span key={k} className={cls}>
              <span className="ei-k">{k}</span> <span className="tabular">{v}</span>
            </span>
          ))}
        </span>
      ) : (
        S.DASH
      );
    },
  ],
]);

export function EvaluationsPage(p: EvaluationsPageProps) {
  const {
    initialInferenceWorkflowId: initWfId,
    initialEndpointUrl: initUrl,
    initialServedModel: initModel,
    canSubmit = false,
    refreshRevision = 0,
  } = p;
  const [src, patchSrc, setSrc] = S.useForm({
    mode: (initUrl ? "endpoint" : "workflow") as "workflow" | "endpoint",
    wfId: initWfId ?? "",
    openai: initUrl ?? "",
    anthropic: "",
    model: initModel ?? "",
    secret: "",
  });
  /** Undefined until the first list arrives, which decides whether an empty project starts on the form. */
  const [formOpen, setFormOpen] = useState<boolean | undefined>(initWfId || initUrl ? true : undefined);
  const [selected, setSelected] = useState(DEFAULT_BENCHMARKS);
  const [ui, patchUi, setU] = S.useForm({
    cat: "all",
    search: "",
    custom: "",
    advanced: false,
    tracking: false,
    tokBlurred: false,
  });
  const [cfg, patchCfg, setC] = S.useForm({
    /** Raw Max tokens text as typed; parsed with parseTokenCount (empty = Auto). */
    maxTokens: String(DEFAULT_MAX_TOKENS ?? ""),
    effort: DEFAULT_EFFORT,
    k: "",
    temperature: "",
    concurrency: "",
    num_fewshot: "",
    limit: "",
    agent: "claude-code",
    claudeMax: "",
  });
  const [hwOverrides, patchHw, setH, resetHw] = S.useForm<{ offer?: string; pods?: number; zone?: string }>({});
  const [meta, , setM] = S.useForm({
    name: "",
    experimentId: "",
    group: "",
    tags: "",
    save: false,
    visibility: "team" as T.WorkflowVisibility,
  });
  const [admission, setAdmission] = useState<Admission>();
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  const initialLookup = validId(p.initialEvaluationId) ? p.initialEvaluationId : "";
  const [query, setQuery] = useState(initialLookup);
  const [lookupId, setLookupId] = useState(initialLookup);
  const [limit, setLimit] = useState(PAGE_SIZE);
  const showStudio = !initialLookup || !lookupId;
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [expandedRuns, setExpandedRuns] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (initWfId) patchSrc({ mode: "workflow", wfId: initWfId });
    else if (initUrl) patchSrc({ mode: "endpoint", openai: initUrl, ...(initModel && { model: initModel }) });
    if (initWfId || initUrl) setFormOpen(true);
  }, [initModel, initUrl, initWfId, patchSrc]);

  const studioRes = S.useQuery(
    async (sig) => {
      const [catRes, wfRes, shapesRes, expRes] = await Promise.allSettled([
        p.loadCatalog(sig),
        loadServeBundle(p.loadWorkflows, p.loadWorkflowDetail, sig),
        p.loadShapes(),
        p.loadExperiments ? p.loadExperiments(sig) : Promise.resolve([] as T.ExperimentRecord[]),
      ]);
      return {
        catalog: catRes.status === "fulfilled" ? catRes.value : BUILTIN_EASYDEL_CATALOG,
        workflowError: wfRes.status === "rejected" ? "Could not load saved inference workflows." : null,
        serveWorkflows: wfRes.status === "fulfilled" ? wfRes.value.items : [],
        serveDetails: wfRes.status === "fulfilled" ? wfRes.value.details : {},
        shapes: shapesRes.status === "fulfilled" ? shapesRes.value : [],
        shapesFailed: shapesRes.status === "rejected",
        experiments: expRes.status === "fulfilled" ? expRes.value : [],
      };
    },
    [p.loadCatalog, p.loadExperiments, p.loadShapes, p.loadWorkflowDetail, p.loadWorkflows],
    { enabled: showStudio, rev: refreshRevision },
  );
  const loadResults = lookupId ? p.loadEvaluation : p.loadEvaluations;
  const evalsRes = S.useQuery(
    async (sig) => {
      const detail = lookupId ? await p.loadEvaluation(lookupId, sig) : null;
      if (
        lookupId &&
        (detail?.workload_id !== lookupId ||
          !Array.isArray(detail.missing_benchmarks) ||
          !["available", "unconfigured", "unavailable"].includes(detail.tracker))
      ) {
        throw new Error("Invalid evaluation result");
      }
      const list: T.EvaluationListResponse = detail
        ? { items: [detail], total: 1 }
        : await p.loadEvaluations({ limit }, sig);
      return { ...list, limit, lookupId, loadResults, refreshedAt: new Date().toISOString() };
    },
    [limit, loadResults, lookupId],
    // A poll aborts the request before it, so give the slower, longer lists more time to answer.
    { rev: refreshRevision, pollMs: lookupId ? undefined : limit > PAGE_SIZE ? 20_000 : 5000 },
  );
  // Previous data stays on screen while more loads, but never across a lookup or a project switch.
  const evals =
    evalsRes.data?.lookupId === lookupId && evalsRes.data.loadResults === loadResults && !(lookupId && evalsRes.error)
      ? evalsRes.data
      : undefined;
  useEffect(() => {
    // Decide once, so a run that arrives later never closes a form someone is filling in.
    if (evals && !lookupId) setFormOpen((cur) => cur ?? (canSubmit && evals.items.length === 0));
  }, [canSubmit, evals, lookupId]);
  const serveWorkflows = useMemo(() => studioRes.data?.serveWorkflows ?? [], [studioRes.data?.serveWorkflows]);
  const serveDetails = useMemo(() => studioRes.data?.serveDetails ?? {}, [studioRes.data?.serveDetails]);
  const experiments = studioRes.data?.experiments ?? [];
  const evaluations = evals?.items ?? [];

  useEffect(() => {
    if (!initWfId && !initUrl && serveWorkflows.length > 0 && !src.wfId) patchSrc({ wfId: serveWorkflows[0].id });
  }, [initUrl, initWfId, patchSrc, serveWorkflows, src.wfId]);

  // Defaults may arrive asynchronously. Only a source switch discards the user's overrides, not a refetch.
  const hwSource = src.mode === "workflow" ? src.wfId : null;
  useEffect(() => resetHw({}), [hwSource, resetHw]);
  const offers = useMemo(() => groupShapeOffers(studioRes.data?.shapes ?? []), [studioRes.data?.shapes]);
  const inheritedHw = hwSource ? serveDetails[hwSource]?.latest_revision.hardware : undefined;
  const inheritedOffer = inheritedHw?.fleet && inheritedHw?.shape ? `${inheritedHw.fleet}/${inheritedHw.shape}` : "";
  // The service inherits an omitted zone independently of fleet and shape.
  const inheritedZone = inheritedHw?.zone?.trim() ?? "";
  const unknownPlacement = Boolean(hwSource && !inheritedHw);
  const hw = {
    offer: hwOverrides.offer ?? (inheritedOffer || (offers.length === 1 ? offers[0][0] : "")),
    pods: hwOverrides.pods ?? (inheritedHw?.pods || 1),
    zone: hwOverrides.zone || inheritedZone,
  };
  const pools = offers.find(([k]) => k === hw.offer)?.[1];
  const shapesKnown = Boolean(studioRes.data && !studioRes.data.shapesFailed);
  const unlistedOffer = Boolean(shapesKnown && hw.offer && !pools);
  const inheritedUnlisted = shapesKnown && !offers.some(([k]) => k === inheritedOffer);
  const availableZones = zonesForOffer(pools ?? []);
  const unlistedZone = Boolean(hw.zone && !availableZones.includes(hw.zone));
  const zoneOptions: [string, string][] = availableZones.map((z) => [z, z === inheritedZone ? `${z} (inherited)` : z]);
  if (unlistedZone) zoneOptions.unshift([hw.zone, `${hw.zone} (not listed)`]);
  const zoneRequired = unknownPlacement && !hw.zone;

  const [byId, catCounts, filtered, selectedSet, hasAgentic] = useMemo(() => {
    const all = studioRes.data?.catalog.benchmarks?.length
      ? studioRes.data.catalog.benchmarks
      : BUILTIN_EASYDEL_BENCHMARKS;
    const counts: Record<string, number> = { all: all.length };
    const map = new Map<string, T.EasyDeLBenchmarkSpec>();
    for (const b of all) {
      map.set(b.id, b);
      counts[b.category] = (counts[b.category] ?? 0) + 1;
    }
    const q = ui.search.trim().toLowerCase();
    const flt = all.filter(
      (b) =>
        (ui.cat === "all" || b.category === ui.cat) &&
        (!q ||
          [b.id, b.display_name, b.description, b.grader, GRADER_LABELS[b.grader] ?? "", ...b.aliases].some((s) =>
            s.toLowerCase().includes(q),
          )),
    );
    const selSet = new Set(selected);
    const agentic = selected.some((id) => {
      const s = map.get(id);
      return s?.category === "agentic" || s?.runner === "harbor" || s?.requires_docker;
    });
    return [map, counts, flt, selSet, agentic] as const;
  }, [selected, studioRes.data?.catalog.benchmarks, ui.cat, ui.search]);

  const [compareSet, serveWfById, serveSummaries] = useMemo(
    () =>
      [
        new Set(compareIds),
        new Map(serveWorkflows.map((w) => [w.id, w])),
        new Map(serveWorkflows.map((wf) => [wf.id, extractServeSummary(serveDetails[wf.id], wf)])),
      ] as const,
    [compareIds, serveDetails, serveWorkflows],
  );
  const toggleBench = (id: string) => setSelected((cur) => S.toggleList(cur, id));
  const addCustomTask = () => {
    const c = ui.custom.trim();
    if (!c) return;
    if (!selectedSet.has(c)) setSelected((cur) => [...cur, c]);
    setU("custom")("");
  };

  const source = serveWfById.get(src.wfId);
  const sourceVersion = serveDetails[src.wfId]?.latest_revision.version ?? source?.latest_version;
  const step1Ready =
    src.mode === "workflow"
      ? Boolean(source && sourceVersion && Number.isSafeInteger(sourceVersion) && sourceVersion > 0)
      : Boolean(src.openai.trim() && src.model.trim());
  const step2Ready = selected.length > 0;
  const [effectiveFleet, effectiveShape] = hw.offer.split("/", 2);
  const step3Ready = Boolean(effectiveFleet && effectiveShape && pools && !unlistedZone && !zoneRequired);
  const tok = parseTokenCount(cfg.maxTokens);
  const tokError = !tok.ok && ui.tokBlurred ? tok.error : null;
  const setMaxTokens = (raw: string) => {
    patchCfg({ maxTokens: raw });
    patchUi({ tokBlurred: false });
  };

  const canReview = canSubmit && step1Ready && step2Ready && step3Ready && tok.ok;
  const staleReview =
    admission?.phase === "review" &&
    (!canReview ||
      admission.body.fleet !== effectiveFleet ||
      admission.body.shape !== effectiveShape ||
      admission.body.pods !== hw.pods ||
      (admission.body.zone ?? "") !== hw.zone.trim() ||
      (admission.body.inference_workflow_id !== undefined &&
        (admission.body.inference_workflow_id !== src.wfId || admission.body.inference_version !== sourceVersion)));
  const reviewKickoff = async () => {
    if (!canReview || !tok.ok || admission || pending.current) return;
    const evalOptions: T.EvalOptionsInput = {};
    if (tok.value !== null) evalOptions.max_tokens = tok.value;
    if (cfg.effort.trim()) evalOptions.reasoning_effort = cfg.effort.trim();
    for (const [k] of NUM_OPT_FIELDS) {
      const r = cfg[k].trim();
      if (r && Number.isFinite(Number(r))) evalOptions[k] = Number(r);
    }
    if (hasAgentic) {
      if (cfg.agent.trim()) evalOptions.agent = cfg.agent.trim();
      if (cfg.claudeMax.trim() && Number.isFinite(Number(cfg.claudeMax)))
        evalOptions.claude_max_output_tokens = Number(cfg.claudeMax);
    }
    const tags = S.csv(meta.tags);
    const payload: T.EvalKickoffRequest = {
      ...(meta.name.trim() && { name: meta.name.trim() }),
      ...(src.mode === "workflow"
        ? { inference_workflow_id: src.wfId, inference_version: sourceVersion }
        : {
            live_endpoint: {
              openai_url: src.openai.trim(),
              ...(src.anthropic.trim() && { anthropic_url: src.anthropic.trim() }),
              served_model: src.model.trim(),
              ...(src.secret.trim() && { api_key_secret_mount: src.secret.trim() }),
            },
          }),
      benchmarks: selected,
      ...(Object.keys(evalOptions).length > 0 && { eval_options: evalOptions }),
      fleet: effectiveFleet,
      shape: effectiveShape,
      pods: hw.pods,
      ...(hw.zone.trim() && { zone: hw.zone.trim() }),
      ...(meta.experimentId.trim() && { experiment_id: meta.experimentId.trim() }),
      ...(meta.group.trim() && { run_group: meta.group.trim() }),
      ...(tags.length > 0 && { run_tags: tags }),
      save_as_workflow: meta.save,
      ...(meta.save && { visibility: meta.visibility }),
    };
    const ctrl = new AbortController();
    pending.current = ctrl;
    setAdmission({ phase: "checking", body: payload });
    try {
      const report = await p.onPreviewEvaluation(payload, ctrl.signal);
      if (ctrl.signal.aborted) return;
      if (!matchesEvaluation(payload, report)) throw new Error("Unverified preview");
      // The first submission and receipt recovery must use this exact snapshot, even after a refresh.
      setAdmission({
        phase: "review",
        body: payload,
        report,
        key: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-"),
      });
    } catch {
      if (!ctrl.signal.aborted) setAdmission({ phase: "failed", body: payload });
    } finally {
      if (pending.current === ctrl) pending.current = null;
    }
  };

  const handleKickoff = async () => {
    if (
      !canSubmit ||
      staleReview ||
      pending.current ||
      (admission?.phase !== "review" && admission?.phase !== "uncertain")
    )
      return;
    const ctrl = new AbortController();
    pending.current = ctrl;
    setAdmission({ ...admission, phase: "sending" });
    try {
      const res = await p.onKickoffEvaluation(admission.body, admission.key, ctrl.signal);
      if (ctrl.signal.aborted) return;
      if (!validId(res.workload?.id)) throw new Error("Unverified admission");
      setAdmission({ phase: "accepted", workloadId: res.workload.id, workflowId: res.workflow?.id });
    } catch (err) {
      if (ctrl.signal.aborted) return;
      const status = err instanceof ApiError ? err.status : undefined;
      const uncertain = !status || [408, 425, 429].includes(status) || status >= 500;
      setAdmission({ ...admission, phase: uncertain ? "uncertain" : "rejected" });
      return;
    } finally {
      pending.current = null;
    }
    p.onNotify?.(`Started evaluation of ${S.plural(admission.body.benchmarks.length, "benchmark")}`);
    if (!lookupId) evalsRes.reload();
  };

  const sourceLabel =
    src.mode === "workflow" ? (source ? `${source.name} v${sourceVersion}` : "No workflow chosen") : "Running endpoint";
  const hardwareLabel = step3Ready ? `${effectiveFleet}/${effectiveShape}${hw.pods > 1 ? ` × ${hw.pods}` : ""}` : null;
  const tokenLabel = !tok.ok
    ? "Max tokens needs a whole number"
    : tok.value === null
      ? "Max tokens auto"
      : `Max tokens ${formatTokenCount(tok.value)}`;
  const generationLabel = `${tokenLabel}, ${(
    REASONING_LEVELS.find(([, v]) => v === cfg.effort)?.[0] ?? cfg.effort
  ).toLowerCase()} effort`;
  const maxTokensField = (
    <div className="field ei-tokens">
      <label htmlFor="ei-max-tokens">Max tokens</label>
      <div className="ei-tokens-row">
        <input
          id="ei-max-tokens"
          type="text"
          inputMode="numeric"
          autoComplete="off"
          spellCheck={false}
          placeholder="Auto"
          value={cfg.maxTokens}
          aria-invalid={tokError ? true : undefined}
          aria-describedby="ei-max-tokens-note"
          onChange={(e) => setMaxTokens(e.target.value)}
          onBlur={() => setU("tokBlurred")(true)}
        />
        <div className="ei-preset-row" role="group" aria-label="Max tokens presets">
          {MAX_TOKENS_PRESETS.map(([text, val]) => {
            const on = tok.ok && tok.value === val;
            return S.rb(
              text,
              () => setMaxTokens(val === null ? "" : String(val)),
              S.cx("ei-preset", on && "ei-preset-on"),
              {
                key: text,
                pressed: on,
              },
            );
          })}
        </div>
      </div>
      {tokError ? (
        <small id="ei-max-tokens-note" className="ei-field-error" role="alert">
          {tokError}
        </small>
      ) : (
        <small id="ei-max-tokens-note" className="field-hint">
          {!tok.ok
            ? "Like 40000, 32k or 1M"
            : tok.value === null
              ? "Each benchmark uses its own default"
              : `${formatTokenCount(tok.value)} tokens`}
        </small>
      )}
    </div>
  );
  const numField = ([k, label, aria, ph, min, max, stepAttr, hint]: (typeof NUM_OPT_FIELDS)[number]) =>
    S.inp(label, cfg[k], setC(k), { type: "number", aria, ph, min, max, step: stepAttr, hint });

  const benchCols = S.cols<T.EasyDeLBenchmarkSpec>([
    [
      "sel",
      <span className="sr-only">Selected</span>,
      (b) => (
        <input
          type="checkbox"
          aria-label={`Select ${b.display_name}`}
          checked={selectedSet.has(b.id)}
          onClick={(e) => e.stopPropagation()}
          onChange={() => toggleBench(b.id)}
        />
      ),
      "ei-col-check",
    ],
    [
      "name",
      "Benchmark",
      (b) => (
        <span className="ei-cell-stack">
          <strong>{b.display_name}</strong>
          <span className="ei-sub mono">{b.id}</span>
        </span>
      ),
      undefined,
      (b) => b.description,
    ],
    ["items", "Items", (b) => (b.num_items != null ? b.num_items.toLocaleString() : "-"), "H:numeric ei-col-narrow"],
    ["k", "Samples (k)", (b) => b.default_k, "H:numeric"],
    ["metric", "Metric", (b) => metricLabel(b.primary_metric), "H:ei-col-opt"],
    ["grader", "Graded by", (b) => GRADER_LABELS[b.grader] ?? b.grader, "H:ei-col-opt"],
    [
      "needs",
      "Needs",
      (b) =>
        [b.requires_code_execution && "Code sandbox", b.requires_docker && "Docker"].filter(Boolean).join(", ") || "-",
      "H:ei-col-opt",
    ],
  ]);

  const renderRun = (run: T.EvaluationRunSummary | T.EvaluationRunDetail) => {
    if (!validId(run.workload_id)) return null;
    const detail = "missing_benchmarks" in run ? run : undefined;
    const missing = new Set(detail?.missing_benchmarks);
    const allIds = [...new Set([...run.benchmarks, ...Object.keys(run.live_metrics)])].filter(validId);
    // Raw tracker fields can contain arbitrary strings. Only show numeric metrics for known tasks.
    const rawEntries = Object.entries(run.raw_metrics)
      .flatMap(([k, v]): Array<[string, number]> => {
        const match = /^eval\/([\w.-]+)\/(\w+)$/.exec(k);
        const n = asNum(v);
        return match && byId.has(match[1]) && Object.hasOwn(run.live_metrics[match[1]] ?? {}, match[2]) && n !== null
          ? [[k, n]]
          : [];
      })
      .sort(([a], [b]) => a.localeCompare(b));
    const expanded = Boolean(expandedRuns[run.workload_id]);
    const toggleCmp = () => setCompareIds((cur) => S.toggleList(cur, run.tracker_run_id!));
    const rows: BenchResult[] = allIds.map((id) => ({
      id,
      spec: byId.get(id),
      m: run.live_metrics[id] ?? {},
      state: missing.has(id) ? "missing" : run.state,
    }));
    const names = rows.map((r) => r.spec?.display_name ?? r.id);
    const measures =
      names.length > 3 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more` : names.join(", ");
    const chosenName = run.name && !GENERATED_NAME.test(run.name) ? run.name : null;
    const title = chosenName ?? (measures || "Evaluation");
    const waiting = !detail && WAITING_STATES.has(run.state) && Object.keys(run.live_metrics).length === 0;
    return (
      <article key={run.workload_id} className="ei-run" data-testid={`eval-run-card-${run.workload_id}`}>
        <div className="ei-run-head">
          <div className="ei-run-title">
            {validId(run.tracker_run_id) && p.onCompareRuns && (
              <input
                type="checkbox"
                className="ei-run-check"
                aria-label={`Select ${run.workload_id} for comparison`}
                checked={compareSet.has(run.tracker_run_id)}
                onChange={toggleCmp}
              />
            )}
            {S.rb(title, () => p.onOpenWorkload(run.workload_id), "ei-link")}
            {S.statusPill(workloadStatus(run.state), stateLabel(run.state), { chip: true })}
            <S.CopyBtn
              text={run.workload_id}
              label={shortId(run.workload_id)}
              aria={`Copy workload ID ${run.workload_id}`}
              cls="ev-id mono"
            />
          </div>
          <div className="ei-run-links">
            {validId(run.inference_workflow_id) &&
              S.uiBtn(Ic.Server, "Inference workflow", () => p.onOpenWorkflow(run.inference_workflow_id!), "text")}
            {validId(run.workflow_id) &&
              S.uiBtn(null, "Eval workflow", () => p.onOpenWorkflow(run.workflow_id!), "text")}
            {S.uiBtn(null, "Workload", () => p.onOpenWorkload(run.workload_id), "text", { after: Ic.ArrowUpRight })}
            {validId(run.tracker_run_id) &&
              p.onOpenRun &&
              S.uiBtn(null, "Tracker run", () => p.onOpenRun!(run.tracker_run_id!), "text", {
                after: Ic.ArrowUpRight,
              })}
          </div>
        </div>
        <Pairs
          inline
          items={[
            Boolean(chosenName && measures) && ["Benchmarks", measures],
            Boolean(run.model) && ["Model", run.model],
            validId(run.fleet) &&
              validId(run.shape) && ["Hardware", `${run.fleet}/${run.shape}${run.pods > 1 ? ` × ${run.pods}` : ""}`],
            run.duration_seconds !== null && ["Duration", formatDurationSeconds(run.duration_seconds)],
            run.spend_usd !== null
              ? [FINISHED_STATES.has(run.state) ? "Cost" : "Reserved so far", formatSpend(run.spend_usd)]
              : run.duration_seconds !== null && ["Cost", "No price set"],
            ["Submitted", formatDateTime(run.created_at)],
            validId(run.tracker_run_status) && ["Tracker run", titleCase(run.tracker_run_status)],
            detail &&
              Number.isSafeInteger(detail.inference_version) && ["Inference version", `v${detail.inference_version}`],
            detail && validId(detail.launch_id) && ["Launch", detail.launch_id],
          ]}
        />
        {detail && (
          <p className="ei-note ei-run-note" role="status">
            {`Tracker ${detail.tracker}.`}
            {missing.size > 0 &&
              ` Partial results. Missing scores: ${[...missing]
                .map((id) => (validId(id) ? id : "custom task"))
                .join(", ")}.`}
          </p>
        )}
        {waiting && (
          <p className="ei-note ei-run-note">
            {names.length > 3 && `Benchmarks: ${names.join(", ")}. `}
            Scores appear here once the evaluation starts.
          </p>
        )}
        {!waiting &&
          rows.length > 0 &&
          S.tbl(rows, resultColumns, (r) => r.id, {
            cls: "ei-table ev-results",
            rawCls: true,
            wrapCls: "ei-table-wrap",
            rowTestId: (r) => `eval-metric-${run.workload_id}-${r.id}`,
          })}
        {rawEntries.length > 0 && (
          <div className="ei-raw-wrap">
            {S.accordionBtn(
              expanded,
              () => setExpandedRuns((cur) => ({ ...cur, [run.workload_id]: !expanded })),
              <span>Tracker metrics ({rawEntries.length})</span>,
              { cls: "ei-disclosure", size: 13 },
            )}
            {expanded && (
              <Pairs
                cls="ei-raw"
                keyCls="mono"
                items={rawEntries.map(
                  ([k, v]) =>
                    [k, <span className="mono tabular">{Number.isInteger(v) ? v : v.toFixed(4)}</span>] as const,
                )}
              />
            )}
          </div>
        )}
      </article>
    );
  };

  const renderStudio = () => {
    if (admission?.phase === "accepted") {
      const { workloadId, workflowId } = admission;
      return (
        <S.Panel className="ei-panel" ariaLabel="Evaluation admission" title="Evaluation started">
          <div className="ei-notice" role="status">
            <span>
              {S.ico(Ic.CheckCircle2, 14)} Started evaluation workload <strong className="mono">{workloadId}</strong>.
            </span>
            <div className="ei-actions">
              {S.uiBtn(null, "Open workload", () => p.onOpenWorkload(workloadId), "sm")}
              {S.uiBtn(null, "View results", () => lookup(workloadId), "sm")}
              {validId(workflowId) &&
                S.uiBtn(null, "Open saved eval workflow", () => p.onOpenWorkflow(workflowId), "sm")}
              {S.uiBtn(Ic.Plus, "New admission", () => setAdmission(undefined), "sm")}
              {S.uiBtn(
                null,
                "Done",
                () => {
                  setAdmission(undefined);
                  setFormOpen(false);
                },
                "sm",
              )}
            </div>
          </div>
        </S.Panel>
      );
    }
    if (admission) {
      const { body, phase } = admission;
      const busy = phase === "sending";
      const retry = phase === "uncertain";
      const options = Object.entries(body.eval_options ?? {});
      const reviewed = serveWorkflows.find((wf) => wf.id === body.inference_workflow_id);
      return (
        <S.Panel
          className="ei-panel ei-eval-review"
          ariaLabel="Evaluation review"
          title="Review evaluation"
          subtitle="Check placement and estimated cost, then start the evaluation."
        >
          <Pairs
            items={[
              [
                "Source",
                body.live_endpoint
                  ? "Running endpoint"
                  : `Saved workflow ${reviewed?.name ?? body.inference_workflow_id} v${body.inference_version}`,
              ],
              ["Hardware", `${body.fleet}/${body.shape} × ${body.pods}`],
              ["Zone", body.zone || "Any available zone"],
              ["Run type", body.save_as_workflow ? `Save as ${body.visibility} workflow` : "One-time run"],
              ["Benchmarks", body.benchmarks.map((id) => byId.get(id)?.display_name ?? "Custom task").join(", ")],
              options.length > 0 && ["Options", options.map(([k, v]) => `${k} ${v}`).join(", ")],
            ]}
          />
          {phase === "checking" && (
            <p className="ei-note" role="status">
              Checking eligibility, locality and estimated cost…
            </p>
          )}
          {phase === "failed" && (
            <p className="ei-alert" role="alert">
              Could not verify this evaluation. Check the request and project access, then review again.
            </p>
          )}
          {staleReview && (
            <p className="ei-alert" role="alert">
              The source or placement changed. Edit the request and review it again.
            </p>
          )}
          {"report" in admission && !staleReview && (
            <div className="ei-review-report">
              <EvaluationReview report={admission.report} />
            </div>
          )}
          {retry && (
            <p className="ei-alert" role="alert">
              Outcome unknown. Retry here before leaving this page. A new admission may create another workload.
            </p>
          )}
          {phase === "rejected" && (
            <p className="ei-alert" role="alert">
              Could not admit this evaluation. Check your inputs and project access.
            </p>
          )}
          <div className="ei-actions">
            {S.uiBtn(
              null,
              retry || phase === "rejected" ? "New admission" : "Edit request",
              () => {
                if (busy) return;
                pending.current?.abort();
                pending.current = null;
                setAdmission(undefined);
              },
              "sm",
              busy,
            )}
            {!staleReview &&
              (phase === "review" || retry || busy) &&
              S.spinBtn(
                retry ? "Retry same request" : `Start evaluation (${S.plural(body.benchmarks.length, "benchmark")})`,
                busy,
                "Starting evaluation…",
                () => void handleKickoff(),
                {
                  icon: Ic.Play,
                  busyIcon: Ic.LoaderCircle,
                  cls: "button button-primary",
                  disabled: busy || !canSubmit,
                },
              )}
          </div>
        </S.Panel>
      );
    }
    return (
      <S.Panel
        className="ei-panel ei-eval-setup"
        ariaLabel="New evaluation"
        title="New evaluation"
        subtitle="Pick a model, choose benchmarks, then review and start. Results appear in the list below."
      >
        {step(
          1,
          "Model",
          step1Ready,
          sourceLabel,
          <>
            {S.segTabs("Inference source mode", src.mode, setSrc("mode"), [
              { id: "workflow", label: `Saved workflow (${serveWorkflows.length})` },
              { id: "endpoint", label: "Running endpoint" },
            ])}
            {src.mode === "workflow" ? (
              studioRes.loading && serveWorkflows.length === 0 ? (
                <S.LoadingState label="Loading saved inference workflows" />
              ) : studioRes.data?.workflowError ? (
                S.errCard(studioRes.data.workflowError, "Unable to load inference workflows", {
                  retry: studioRes.reload,
                })
              ) : serveWorkflows.length === 0 ? (
                <div className="ei-empty-inline">
                  <p>
                    No saved eSurge serve workflows in this project. Create one, or switch to Running endpoint to
                    evaluate any OpenAI-compatible server.
                  </p>
                  <div className="ei-actions">
                    {canSubmit &&
                      p.onCreateServeWorkflow &&
                      S.uiBtn(Ic.Plus, "New serve workflow", p.onCreateServeWorkflow, "sm")}
                    {S.uiBtn(null, "Use a running endpoint", () => setSrc("mode")("endpoint"), "sm")}
                  </div>
                </div>
              ) : (
                <div className="ei-choice-list" role="radiogroup" aria-label="Saved inference workflows">
                  {serveWorkflows.map((wf) => {
                    const s = serveSummaries.get(wf.id);
                    const active = src.wfId === wf.id;
                    const duplicate = serveWorkflows.some((other) => other.id !== wf.id && other.name === wf.name);
                    return (
                      <button
                        key={wf.id}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        className={S.cx("ei-choice", active && "ei-choice-on")}
                        data-testid={`eval-source-workflow-${wf.id}`}
                        onClick={() => setSrc("wfId")(wf.id)}
                      >
                        <span className="ei-radio" aria-hidden="true" />
                        <span className="ei-choice-main">
                          <strong>{wf.name}</strong>
                          {duplicate && <span className="ei-sub mono">{shortId(wf.id)}</span>}
                          <span className="ei-sub mono">{s?.model ?? "No model set"}</span>
                          {wf.visibility === "private" && <span className="ei-sub">Private</span>}
                        </span>
                        <ServeSpecMeta
                          s={s}
                          version={serveDetails[wf.id]?.latest_revision.version ?? wf.latest_version}
                        />
                      </button>
                    );
                  })}
                </div>
              )
            ) : (
              <div className="ei-fields">
                {ENDPOINT_FIELDS.map(([k, label, aria, ph, hint]) =>
                  S.inp(label, src[k], setSrc(k), {
                    aria,
                    ph,
                    hint,
                    type: k === "model" ? "text" : "password",
                    autoComplete: "off",
                  }),
                )}
              </div>
            )}
          </>,
        )}

        {step(
          2,
          "Benchmarks",
          step2Ready,
          `${selected.length} selected`,
          <>
            <div className="ei-suites" role="group" aria-label="Benchmark suites">
              <span className="ei-option-label">Suites</span>
              <div className="ei-option-row">
                {SUITE_PRESETS.map(([id, label, benches, maxTok, effort, agent]) => {
                  const chosen = benches.length === selected.length && benches.every((x) => selectedSet.has(x));
                  const applied =
                    tok.ok && tok.value === maxTok && cfg.effort === effort && (!agent || cfg.agent === agent);
                  return (
                    <button
                      key={id}
                      type="button"
                      aria-pressed={chosen && applied}
                      className={S.cx("ei-suite", chosen && !applied && "ev-suite-modified")}
                      data-testid={`eval-preset-${id}`}
                      title={benches.map((b) => byId.get(b)?.display_name ?? b).join(", ")}
                      onClick={() => {
                        setSelected(benches);
                        patchCfg({
                          maxTokens: String(maxTok ?? ""),
                          effort,
                          ...(agent !== undefined && { agent }),
                        });
                      }}
                    >
                      {label}
                      <span className="ei-suite-count">{chosen && !applied ? "modified" : benches.length}</span>
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="ei-bench-toolbar">
              {S.segTabs(
                "Benchmark categories",
                ui.cat,
                setU("cat"),
                CATEGORY_TABS.map(([id, label]) => ({
                  id,
                  label,
                  badge: <span className="ei-tab-count">{catCounts[id] ?? 0}</span>,
                })),
                "segmented ei-cat-tabs",
              )}
              {S.searchBox(
                ui.search,
                setU("search"),
                "Search benchmarks",
                "Search benchmarks",
                "search-field ei-search",
              )}
            </div>
            {filtered.length === 0 ? (
              <div className="ei-empty-inline">
                <p>No benchmarks match this search and category.</p>
                {S.btn("Clear filters", () => patchUi({ cat: "all", search: "" }))}
              </div>
            ) : (
              <div className="ei-bench-scroll" aria-label="Selectable benchmark catalog" role="region" tabIndex={0}>
                {S.tbl(filtered, benchCols, (b) => b.id, {
                  cls: "ei-table ei-bench-table",
                  rawCls: true,
                  wrapCls: "ei-table-wrap",
                  rowTestId: (b) => `benchmark-card-${b.id}`,
                  rowCls: (b) => (selectedSet.has(b.id) ? "ei-row-selected" : undefined),
                  onClick: (b) => toggleBench(b.id),
                })}
              </div>
            )}
            <div className="ei-add-row">
              <input
                className="ei-input"
                aria-label="Custom lm-eval task name"
                value={ui.custom}
                onChange={(e) => setU("custom")(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addCustomTask();
                  }
                }}
                placeholder="Add an lm-eval task, for example minerva_math"
              />
              {S.uiBtn(Ic.Plus, "Add task", addCustomTask, "sm", !ui.custom.trim())}
            </div>
            {selected.length > 0 && (
              <div className="ei-selected" aria-label="Selected benchmarks">
                <span className="ei-option-label">Selected</span>
                {selected.map((id) => (
                  <span key={id} className="ei-chip">
                    {byId.get(id)?.display_name ?? id}
                    {S.rb(S.ico(Ic.X, 12), () => toggleBench(id), "ei-chip-x", { aria: `Remove ${id}` })}
                  </span>
                ))}
              </div>
            )}
          </>,
          selected.length > 0 && S.uiBtn(null, "Clear selection", () => setSelected([]), "text"),
        )}

        {step(
          3,
          "Generation",
          true,
          generationLabel,
          <div className="ei-settings">
            <div className="ei-fields">
              {maxTokensField}
              {optionGroup("Reasoning effort", REASONING_LEVELS, cfg.effort, setC("effort"))}
              <div className="ei-pair-row">{GEN_FIELDS.map(numField)}</div>
            </div>
            <div className="ei-disclosure-block">
              {S.accordionBtn(ui.advanced, () => setU("advanced")(!ui.advanced), <span>Advanced</span>, {
                cls: "ei-disclosure",
                size: 13,
                controls: "ei-generation-advanced",
              })}
              {ui.advanced && (
                <div id="ei-generation-advanced" className="ei-fields">
                  <div className="ei-pair-row">{ADVANCED_FIELDS.slice(0, 2).map(numField)}</div>
                  {ADVANCED_FIELDS.slice(2).map(numField)}
                </div>
              )}
            </div>
            {hasAgentic && (
              <div className="ei-callout" data-testid="harbor-agent-settings">
                <div>
                  <h4>Harbor agent</h4>
                  <p className="ei-note">Shown because an agentic benchmark that runs in Docker is selected.</p>
                </div>
                <div className="ei-pair-row">
                  {S.fieldSel("Agent", cfg.agent, setC("agent"), HARBOR_AGENTS, { aria: "Harbor agent" })}
                  {S.inp("Claude max output tokens", cfg.claudeMax, setC("claudeMax"), {
                    type: "number",
                    aria: "Claude max output tokens",
                    ph: "64000",
                    min: 1,
                  })}
                </div>
              </div>
            )}
          </div>,
        )}

        {step(
          4,
          "Hardware",
          step3Ready,
          hardwareLabel ??
            (unlistedOffer ? `${hw.offer} is not available now` : hw.offer ? "Needs a choice" : "No hardware chosen"),
          <div className="ei-fields">
            {S.fieldSel(
              "Hardware shape",
              hw.offer,
              (offer) => (!offer && inheritedOffer ? resetHw({}) : patchHw({ offer, zone: undefined })),
              [
                ...(unlistedOffer ? [[hw.offer, `${hw.offer} (not available)`] as const] : []),
                ...offers.map(([k, ps]): [string, string] => [k, `${k} (${S.plural(ps.length, "zone")})`]),
              ],
              {
                aria: "Evaluation hardware shape",
                cls: "field ei-w-long",
                empty:
                  inheritedOffer && !inheritedUnlisted
                    ? `Same as workflow: ${inheritedOffer}`
                    : "Choose a fleet and shape",
                hint: unlistedOffer ? (
                  <span className="ei-warn">Not available now. Choose another shape.</span>
                ) : shapesKnown && offers.length === 0 ? (
                  "No hardware is available to this project now."
                ) : undefined,
              },
            )}
            {studioRes.data?.shapesFailed && (
              <div className="ei-actions">
                <span className="ei-alert" role="alert">
                  Couldn&apos;t load available hardware.
                </span>
                {S.uiBtn(null, "Retry", studioRes.reload, "sm", { aria: "Retry loading hardware" })}
              </div>
            )}
            <div className="ei-pair-row">
              {S.fieldSel(
                "Zone",
                hw.zone,
                (zone) => setH("zone")(zone === inheritedZone ? undefined : zone),
                zoneOptions,
                {
                  aria: "Evaluation zone",
                  empty: inheritedZone ? undefined : unknownPlacement ? "Choose a zone" : "Any available zone",
                },
              )}
              {S.inp("Pods", hw.pods, (v) => setH("pods")(Math.max(1, Number(v) || 1)), {
                type: "number",
                aria: "Evaluation pods",
                min: 1,
                max: 256,
                hint: podsHint(effectiveShape || undefined, hw.pods),
              })}
            </div>
            {pools && (unlistedZone || zoneRequired) && (
              <small className="field-hint">
                {unlistedZone
                  ? "Choose a listed zone or change hardware."
                  : "Workflow placement unavailable. Choose a zone."}
              </small>
            )}
          </div>,
        )}

        <div className="ei-tracking">
          <div className="ei-tracking-head">
            {S.accordionBtn(ui.tracking, () => setU("tracking")(!ui.tracking), <span>Tracking (optional)</span>, {
              cls: "ei-disclosure ei-disclosure-strong",
              size: 13,
              controls: "ei-tracking-fields",
            })}
            {!ui.tracking && (
              <span className="ei-step-summary">
                {meta.name.trim() ? `Name: ${meta.name.trim()}` : "Name generated from model and benchmarks"}
              </span>
            )}
          </div>
          {ui.tracking && (
            <div id="ei-tracking-fields" className="ei-fields">
              {S.inp("Run name (optional)", meta.name, setM("name"), {
                aria: "Evaluation run name",
                ph: "Generated from model and benchmarks",
              })}
              {S.fieldSel(
                "Experiment (optional)",
                meta.experimentId,
                setM("experimentId"),
                experiments.map((e) => [e.id, e.name]),
                { aria: "Link experiment", empty: "None", cls: "field ei-w-long" },
              )}
              {S.inp("Run group (optional)", meta.group, setM("group"), {
                aria: "Run group",
                ph: "qwen3-reasoning-evals",
              })}
              {S.inp("Tags (comma-separated)", meta.tags, setM("tags"), {
                aria: "Evaluation tags",
                ph: "release-candidate, 262k",
              })}
            </div>
          )}
        </div>

        <div className="ei-launch">
          <Pairs
            inline
            items={[
              ["Model", sourceLabel],
              ["Benchmarks", String(selected.length)],
              ["Hardware", hardwareLabel ?? "-"],
            ]}
          />
          {!canSubmit && <p className="ei-note">You need submit access to this project to start an evaluation.</p>}
          <div className="ei-actions">
            {S.check("Save as a reusable eval workflow", meta.save, setM("save"), { cls: "ei-check" })}
            {meta.save && (
              <select
                className="ei-input ei-select"
                aria-label="Saved eval workflow visibility"
                value={meta.visibility}
                onChange={(e) => setM("visibility")(e.target.value as T.WorkflowVisibility)}
              >
                {(["private", "shared", "team"] as const).map((v) => (
                  <option key={v} value={v}>
                    {v[0].toUpperCase() + v.slice(1)}
                  </option>
                ))}
              </select>
            )}
            {S.uiBtn(Ic.ClipboardCheck, "Review evaluation", reviewKickoff, "primary", !canReview)}
          </div>
        </div>
      </S.Panel>
    );
  };

  const lookup = (id: string) => {
    evalsRes.setError(null);
    setQuery(id);
    if (lookupId === id) evalsRes.reload();
    else setLookupId(id);
  };

  const text = query.trim();
  const needle = text.toLowerCase();
  const matches =
    lookupId || !needle
      ? evaluations
      : evaluations.filter((run) =>
          [
            run.workload_id,
            run.name,
            run.model,
            stateLabel(run.state),
            run.fleet,
            run.shape,
            ...run.benchmarks.flatMap((id) => [id, byId.get(id)?.display_name]),
          ].some((s) => s?.toLowerCase().includes(needle)),
        );
  const canLookUp = validId(text) && (Boolean(lookupId) || matches.length === 0);
  const hasOlder = Boolean(evals && !lookupId && evals.total > evaluations.length);
  const loadingOlder = evals?.limit !== limit && !evalsRes.error;
  const loadOlder = () => {
    if (evals?.limit === limit) return setLimit(Math.min(MAX_LOADED, limit + PAGE_SIZE));
    evalsRes.setError(null);
    evalsRes.reload();
  };
  const updated = evals ? ` Updated ${formatDateTime(evals.refreshedAt)}.` : "";

  return (
    <div className="page-stack ei-page">
      <header className="index-heading ei-head">
        <div className="ei-head-title">
          <h1>Evaluations</h1>
          <p className="ei-head-sub">Benchmark a served model and follow scores as they stream in.</p>
        </div>
        {showStudio &&
          !admission &&
          (canSubmit || formOpen) &&
          S.btn(formOpen ? "Close form" : "New evaluation", () => setFormOpen(!formOpen), {
            v: formOpen ? "s" : "p",
            icon: formOpen ? Ic.X : Ic.Plus,
            size: 14,
          })}
      </header>

      {showStudio && (admission || formOpen) && renderStudio()}

      <S.Panel
        className="ei-panel"
        ariaLabel="Evaluation runs"
        title={lookupId ? "Evaluation results" : "Evaluation runs"}
        subtitle={
          (lookupId ? "Refresh to check for new scores." : "Newest first. New scores appear on their own.") + updated
        }
        actions={
          <div className="ei-actions">
            {p.onCompareRuns &&
              compareIds.length >= 2 &&
              S.uiBtn(
                Ic.GitCompareArrows,
                `Compare ${compareIds.length} runs`,
                () => p.onCompareRuns!(compareIds),
                "sm",
              )}
            {S.uiBtn(Ic.RefreshCw, "Refresh", evalsRes.reload, "sm")}
          </div>
        }
      >
        {(!evals || evaluations.length > 0 || text) && (
          <form
            className="ei-add-row"
            role="search"
            onSubmit={(event) => {
              event.preventDefault();
              if (canLookUp) lookup(text);
            }}
          >
            <input
              className="ei-input"
              type="search"
              aria-label="Search evaluations"
              placeholder="Name, model, benchmark, hardware, state or ID"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {canLookUp && S.submitBtn("Look up evaluation", false, undefined, { kind: "secondary" })}
            {lookupId && S.uiBtn(null, "Recent evaluations", () => lookup(""))}
          </form>
        )}
        {evalsRes.error && (
          <p className="ei-alert" role="alert">
            {lookupId
              ? "Evaluation unavailable. Check the workload ID and project access."
              : evals
                ? `Couldn't refresh. Showing evaluations from ${formatDateTime(evals.refreshedAt)}.`
                : "Unable to load evaluations. Try refreshing."}
          </p>
        )}
        {!evals ? (
          !evalsRes.error && <S.LoadingState label="Loading evaluation runs" />
        ) : evaluations.length === 0 ? (
          S.empty(
            "No evaluation runs yet",
            canSubmit
              ? formOpen
                ? "Pick a model and benchmarks above, then start an evaluation."
                : "Choose New evaluation, pick a model and benchmarks, then start it."
              : "Runs appear here when a project member starts an evaluation.",
            Ic.Target,
          )
        ) : matches.length === 0 ? (
          <p className="ei-note" role="status">
            None of the {evaluations.length} loaded evaluations match. To open one that is not loaded, enter its full
            workload ID.
          </p>
        ) : (
          <div className="ei-runs ev-runs">{matches.map(renderRun)}</div>
        )}
        {evals && hasOlder && (
          <div className="ei-actions">
            {limit < MAX_LOADED || evals.limit < limit
              ? S.btn(loadingOlder ? "Loading older…" : "Load older", loadOlder, { dis: loadingOlder })
              : null}
            <span className="ei-note">
              Showing the {evaluations.length} most recent of {evals.total}.
              {evals.limit >= MAX_LOADED && " Open an older one by its full workload ID."}
            </span>
          </div>
        )}
      </S.Panel>
    </div>
  );
}
