// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { ApiError, workloadStatus } from "../api/client";
import { BUILTIN_EASYDEL_BENCHMARKS, BUILTIN_EASYDEL_CATALOG } from "../components/easydel/yamlSync";
import * as S from "../components/ui";
import { formatDateTime, formatDurationSeconds, formatSpend, groupShapeOffers, zonesForOffer } from "../lib/format";
import type * as T from "../types";
import { EvaluationReview, matchesEvaluation } from "./EvaluationReview";
import { extractServeSummary, loadServeBundle, ServeSpecPills } from "./InferencePage";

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

const validId = (id: unknown): id is string => typeof id === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(id);

const SUITE_PRESETS: Array<[string, string, string, string[], number?, string?, string?]> = [
  [
    "frontier_262k",
    "Frontier Reasoning 262K",
    "AIME 2025 · LiveCodeBench v6 · GPQA Diamond",
    ["aime25", "lcb_v6", "gpqa_diamond"],
    262_144,
    "xhigh",
  ],
  [
    "agentic_swe",
    "Agentic SWE",
    "DeepSWE 1.1 · Terminal-Bench 2.1 · SWE-bench Pro",
    ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro"],
    undefined,
    undefined,
    "claude-code",
  ],
  [
    "math_olympiad",
    "Full Math Olympiad",
    "AIME 24 & 25 · HMMT Feb 25 · MATH-500 · AMC 23",
    ["aime24", "aime25", "hmmt_feb25", "math500", "amc23"],
    32_768,
  ],
  [
    "coding_suite",
    "Coding Suite",
    "LCB v6 · LiveCodeBench · HumanEval+ · MBPP+",
    ["lcb_v6", "livecodebench", "humaneval_plus", "mbpp_plus"],
    65_536,
  ],
];
const CATEGORY_TABS =
  "all:All|math:Math|science:Science & Knowledge|coding:Coding|agentic:Agentic SWE & Terminal|lm_eval:lm-eval Harness"
    .split("|")
    .map((s) => s.split(":") as [string, string]);
const MAX_TOKENS_PRESETS: Array<[string, number | null]> = [
  ["Auto", null],
  ["32K", 32_768],
  ["64K", 65_536],
  ["128K", 131_072],
  ["262K", 262_144],
];
const REASONING_LEVELS: Array<[string, string]> = ["", "low", "medium", "high", "xhigh"].map((v) => [
  v || "Default",
  v,
]);
const HARBOR_AGENTS = ["claude-code", "mini-swe-agent", "terminus-2"];
const METRIC_LABELS = "avg_at_k:avg@k|pass_rate:pass%|pass_at_k:pass@k|acc_norm:acc_norm|exact_match:EM"
  .split("|")
  .map((s) => s.split(":") as [string, string]);
const NUM_OPT_FIELDS: ReadonlyArray<
  ["k" | "temperature" | "concurrency" | "num_fewshot" | "limit", string, string, string, number?, number?, string?]
> = [
  ["k", "k override", "Samples k override", "auto", 1, 256],
  ["temperature", "Temperature", "Eval temperature override", "0.6", 0, 5, "0.05"],
  ["concurrency", "Concurrency", "Eval concurrency override", "32", 1, 1024],
  ["num_fewshot", "Few-shot", "Few-shot count", "auto", 0, 100],
  ["limit", "Item limit", "Eval item limit", "all", 1],
];
const ENDPOINT_FIELDS: ReadonlyArray<["openai" | "model" | "anthropic" | "secret", string, string, string, string?]> = [
  ["openai", "OpenAI-compatible URL *", "Live endpoint OpenAI URL", "http://192.0.2.12:11556/v1"],
  ["model", "Served Model ID *", "Live endpoint served model", "Qwen/Qwen3-32B"],
  [
    "anthropic",
    "Anthropic URL (optional, for Harbor Claude Code)",
    "Live endpoint Anthropic URL",
    "http://192.0.2.12:11556",
  ],
  [
    "secret",
    "API Key Secret Reference (optional)",
    "API key secret mount",
    "gcp-secret://project/esurge-key or ESURGE_API_KEY",
    "Never enter a plaintext key; pass a gcp-secret:// or file:/// URI or secret mount key.",
  ],
];
const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const fmtScore = (v: number | null) => (v === null ? "—" : `${(v >= 0 && v <= 1 ? v * 100 : v).toFixed(1)}%`);
const checkDot = (on: boolean) => (
  <span className={S.cx("eval-check-dot", on && "eval-check-dot-active")}>{on && S.ico(Ic.Check, 10)}</span>
);
const primaryLabel = (spec: T.EasyDeLBenchmarkSpec | undefined, m: T.EvaluationBenchmarkMetrics) =>
  METRIC_LABELS.find(([k]) => spec?.primary_metric === k || (m as Record<string, unknown>)[k] !== undefined)?.[1] ??
  spec?.primary_metric ??
  "score";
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

const stepCard = (step: number, title: string, subtitle: string, children: ReactNode, action?: ReactNode) => (
  <div className="eval-step-card">
    <div className="eval-step-head">
      <div className="eval-step-title">
        <span className="eval-step-badge">{step}</span>
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>
      {action}
    </div>
    {children}
  </div>
);

const chipGroup = <V,>(label: string, items: Array<[string, V]>, active: V, onPick: (v: V) => void) => (
  <div className="eval-settings-group">
    <span className="eval-settings-label">{label}</span>
    <div className="wf-chip-row">
      {items.map(([text, val]) =>
        S.rb(text, () => onPick(val), S.cx("wf-pill wf-pill-clickable", active === val && "wf-pill-model"), {
          key: text,
        }),
      )}
    </div>
  </div>
);

function renderMetricCard(
  runId: string,
  state: string,
  benchId: string,
  spec: T.EasyDeLBenchmarkSpec | undefined,
  m: T.EvaluationBenchmarkMetrics,
) {
  const n = (k: keyof T.EvaluationBenchmarkMetrics) => asNum(m[k]);
  const done = n("completed");
  const total = n("total");
  const trunc = n("trunc_pct");
  const tokS = n("tok_per_s") ?? n("agg_tok_per_s");
  const pct = progressPct(m, state);
  const label = primaryLabel(spec, m);
  const pill = (v: number | null, fmt: (x: number) => string, cls?: string): [string | false, string?] => [
    v !== null && fmt(v),
    cls,
  ];
  const pills: Array<[string | false, string?]> = [
    pill(n("maj_at_k"), (v) => `maj@k ${fmtScore(v)}`),
    pill(label !== "pass@k" ? n("pass_at_k") : null, (v) => `pass@k ${fmtScore(v)}`),
    pill(n("pass_given_stop"), (v) => `pass|stop ${fmtScore(v)}`, "wf-pill-hook"),
    pill(trunc, (v) => `trunc ${fmtScore(v)}`, trunc !== null && trunc > 5 ? "wf-pill-flow" : undefined),
    pill(tokS, (v) => `${v.toFixed(1)} tok/s`, "wf-pill-code"),
    pill(n("elapsed_s"), formatDurationSeconds),
  ];
  return (
    <div key={benchId} className="eval-metric-card" data-testid={`eval-metric-${runId}-${benchId}`}>
      <div className="eval-metric-head">
        <div>
          <strong>{spec?.display_name ?? benchId}</strong>
          <span className="eval-bench-id mono">{benchId}</span>
        </div>
        <span className="eval-metric-progress-label mono">
          {done !== null && total !== null ? `${done} / ${total}` : pct > 0 ? `${Math.round(pct)}%` : "pending"}
        </span>
      </div>
      <div className="eval-metric-score-row">
        <span className="eval-metric-score">{fmtScore(n("score"))}</span>
        <span className="eval-metric-score-label">{label}</span>
      </div>
      <div
        className="eval-progress-track"
        role="progressbar"
        aria-label={`${spec?.display_name ?? benchId} progress`}
        aria-valuenow={Math.round(pct)}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div className="eval-progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="wf-chip-row">
        {pills.map(([t, c]) =>
          t ? (
            <span key={t} className={S.cx("wf-pill", c)}>
              {t}
            </span>
          ) : null,
        )}
      </div>
    </div>
  );
}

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
  const [selected, setSelected] = useState(["aime25", "lcb_v6", "gpqa_diamond"]);
  const [ui, patchUi, setU] = S.useForm({ cat: "all", search: "", custom: "" });
  const [cfg, patchCfg, setC] = S.useForm({
    maxTokens: 262_144 as number | null,
    effort: "",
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
  const [searchId, setSearchId] = useState(initialLookup);
  const [lookupId, setLookupId] = useState(initialLookup);
  const showStudio = !initialLookup || !lookupId;
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [expandedRuns, setExpandedRuns] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (initWfId) patchSrc({ mode: "workflow", wfId: initWfId });
    else if (initUrl) patchSrc({ mode: "endpoint", openai: initUrl, ...(initModel && { model: initModel }) });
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
        experiments: expRes.status === "fulfilled" ? expRes.value : [],
      };
    },
    [p.loadCatalog, p.loadExperiments, p.loadShapes, p.loadWorkflowDetail, p.loadWorkflows],
    { enabled: showStudio, rev: refreshRevision },
  );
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
      const items = detail ? [detail] : (await p.loadEvaluations({ limit: 50 }, sig)).items;
      return { items, refreshedAt: new Date().toISOString() };
    },
    [lookupId, p.loadEvaluation, p.loadEvaluations],
    { rev: refreshRevision, pollMs: lookupId ? undefined : 5000, keep: false },
  );
  const serveWorkflows = useMemo(() => studioRes.data?.serveWorkflows ?? [], [studioRes.data?.serveWorkflows]);
  const serveDetails = useMemo(() => studioRes.data?.serveDetails ?? {}, [studioRes.data?.serveDetails]);
  const experiments = studioRes.data?.experiments ?? [];
  const evaluations = evalsRes.data?.items ?? [];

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
  const staleOffer = Boolean(hwOverrides.offer && !pools);
  const availableZones = zonesForOffer(pools ?? []);
  const unlistedZone = Boolean(hw.zone && !availableZones.includes(hw.zone));
  const zoneOptions: [string, string][] = availableZones.map((z) => [z, z === inheritedZone ? `${z} (inherited)` : z]);
  if (unlistedZone) zoneOptions.unshift([hw.zone, `${hw.zone} (not listed)`]);
  const zoneRequired = unknownPlacement && !hw.zone;

  const [allBenchmarks, byId, catCounts, filtered, selectedSet, hasAgentic] = useMemo(() => {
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
        (!q || [b.id, b.display_name, b.description, b.grader, ...b.aliases].some((s) => s.toLowerCase().includes(q))),
    );
    const selSet = new Set(selected);
    const agentic = selected.some((id) => {
      const s = map.get(id);
      return s?.category === "agentic" || s?.runner === "harbor" || s?.requires_docker;
    });
    return [all, map, counts, flt, selSet, agentic] as const;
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
  const step3Ready = Boolean(effectiveFleet && effectiveShape && !staleOffer && !unlistedZone && !zoneRequired);

  const canReview = canSubmit && step1Ready && step2Ready && step3Ready;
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
    if (!canReview || admission || pending.current) return;
    const evalOptions: T.EvalOptionsInput = {};
    if (cfg.maxTokens !== null) evalOptions.max_tokens = cfg.maxTokens;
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
    p.onNotify?.(`Evaluation kicked off (${admission.body.benchmarks.length} benchmarks)`);
    if (!lookupId) evalsRes.reload();
  };

  const sourceLabel =
    src.mode === "workflow"
      ? source
        ? `Saved workflow v${sourceVersion}`
        : "Select Inference Workflow"
      : "Attach Running Endpoint";
  const flowNodes: Array<[boolean, number, string, string]> = [
    [step1Ready, 1, "Inference Source", sourceLabel],
    [
      step2Ready,
      2,
      `Attached Benchmarks (${selected.length})`,
      selected.length
        ? selected.slice(0, 3).join(", ") + (selected.length > 3 ? ` +${selected.length - 3}` : "")
        : "Choose benchmarks",
    ],
    [step3Ready, 3, "Live Metrics & Tracker", step3Ready ? `${effectiveFleet}/${effectiveShape}` : "Pick hardware"],
  ];

  const renderRunCard = (run: T.EvaluationRunSummary | T.EvaluationRunDetail) => {
    if (!validId(run.workload_id)) return null;
    const detail = "missing_benchmarks" in run ? run : undefined;
    const missing = new Set(detail?.missing_benchmarks);
    const allIds = [...new Set([...run.benchmarks, ...Object.keys(run.live_metrics)])].filter(validId);
    // Raw tracker fields can contain arbitrary strings. Only show numeric metrics for known tasks.
    const rawEntries = Object.entries(run.raw_metrics).filter(([k, v]) => {
      const match = /^eval\/([\w.-]+)\/(\w+)$/.exec(k);
      return (
        match && byId.has(match[1]) && Object.hasOwn(run.live_metrics[match[1]] ?? {}, match[2]) && asNum(v) !== null
      );
    });
    const expanded = Boolean(expandedRuns[run.workload_id]);
    const metaParts = [
      validId(run.fleet) && validId(run.shape) && `${run.fleet}/${run.shape}${run.pods > 1 ? ` × ${run.pods}` : ""}`,
      run.duration_seconds !== null && formatDurationSeconds(run.duration_seconds),
      run.spend_usd !== null && formatSpend(run.spend_usd),
      formatDateTime(run.created_at),
    ].filter((x): x is string => Boolean(x));
    const toggleCmp = () => setCompareIds((cur) => S.toggleList(cur, run.tracker_run_id!));
    return (
      <article key={run.workload_id} className="eval-run-card" data-testid={`eval-run-card-${run.workload_id}`}>
        <div className="eval-run-top">
          <div className="eval-run-identity">
            {validId(run.tracker_run_id) && p.onCompareRuns && (
              <input
                type="checkbox"
                className="eval-compare-check"
                aria-label={`Select ${run.workload_id} for comparison`}
                checked={compareSet.has(run.tracker_run_id)}
                onChange={toggleCmp}
              />
            )}
            <div>
              <div className="wf-card-title-group">
                {S.uiBtn(null, run.workload_id, () => p.onOpenWorkload(run.workload_id), "title")}
                {S.badge(validId(run.state) ? run.state : "Unknown", workloadStatus(run.state), true)}
                {validId(run.tracker_run_status) && (
                  <span className="wf-pill wf-pill-hook">tracker: {run.tracker_run_status}</span>
                )}
              </div>
              <div className="wf-card-meta">{metaParts.join(" · ")}</div>
            </div>
          </div>
          <div className="eval-run-links">
            {validId(run.inference_workflow_id) &&
              S.uiBtn(
                Ic.Server,
                "Inference Workflow",
                () => p.onOpenWorkflow(run.inference_workflow_id!),
                "pill-model",
              )}
            {validId(run.workflow_id) &&
              S.uiBtn(Ic.Layers, "Eval Workflow", () => p.onOpenWorkflow(run.workflow_id!), "pill-flow")}
            {S.uiBtn(null, "Workload", () => p.onOpenWorkload(run.workload_id), "sm", { after: Ic.ExternalLink })}
            {validId(run.tracker_run_id) &&
              p.onOpenRun &&
              S.uiBtn(null, "Tracker Run", () => p.onOpenRun!(run.tracker_run_id!), "sm", { after: Ic.ExternalLink })}
          </div>
        </div>
        {detail && (
          <div className="wf-chip-row">
            <span className="wf-pill">Tracker {detail.tracker}</span>
            {Number.isSafeInteger(detail.inference_version) && (
              <span className="wf-pill">Inference v{detail.inference_version}</span>
            )}
            {validId(detail.launch_id) && <span className="wf-pill">Launch {detail.launch_id}</span>}
          </div>
        )}
        {missing.size > 0 && (
          <p role="status">
            Partial results · Missing scores: {[...missing].map((id) => (validId(id) ? id : "custom task")).join(", ")}
          </p>
        )}
        {allIds.length > 0 && (
          <div className="eval-metrics-grid">
            {allIds.map((id) =>
              renderMetricCard(
                run.workload_id,
                missing.has(id) ? "pending" : run.state,
                id,
                byId.get(id),
                run.live_metrics[id] ?? {},
              ),
            )}
          </div>
        )}
        {rawEntries.length > 0 && (
          <div className="eval-raw-wrap">
            {S.accordionBtn(
              expanded,
              () => setExpandedRuns((cur) => ({ ...cur, [run.workload_id]: !expanded })),
              <>Live tracker metrics ({rawEntries.length} keys)</>,
              { cls: "wf-drawer-toggle", size: 13 },
            )}
            {expanded && (
              <div className="eval-raw-grid">
                {rawEntries
                  .sort(([a], [b]) => a.localeCompare(b))
                  .map(([k, v]) => (
                    <div key={k} className="eval-raw-row">
                      <span className="mono">{k}</span>
                      <strong className="mono">
                        {typeof v === "number" && (Number.isInteger(v) ? v : v.toFixed(4))}
                      </strong>
                    </div>
                  ))}
              </div>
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
        <section className="panel eval-studio" aria-label="Evaluation admission">
          <div className="eval-kickoff-banner" role="status">
            <span>
              Launched evaluation workload <strong className="mono">{workloadId}</strong>.
            </span>
            <div className="wf-card-actions">
              {S.uiBtn(null, "Open Workload", () => p.onOpenWorkload(workloadId), "sm")}
              {S.uiBtn(null, "View results", () => lookup(workloadId), "sm")}
              {validId(workflowId) &&
                S.uiBtn(null, "Open Saved Eval Workflow", () => p.onOpenWorkflow(workflowId), "sm")}
              {S.uiBtn(Ic.Plus, "New admission", () => setAdmission(undefined), "sm")}
            </div>
          </div>
        </section>
      );
    }
    if (admission) {
      const { body, phase } = admission;
      const busy = phase === "sending";
      const retry = phase === "uncertain";
      return (
        <section className="panel eval-studio" aria-label="Evaluation review">
          <h2>Review evaluation</h2>
          <p>
            {body.live_endpoint
              ? "Running endpoint"
              : `Saved inference workflow ${body.inference_workflow_id} v${body.inference_version}`}{" "}
            · {body.fleet}/{body.shape} × {body.pods} · {body.zone || "Any available zone"} ·{" "}
            {body.save_as_workflow ? `Save as ${body.visibility} workflow` : "One-time run"}
          </p>
          <div className="wf-chip-row">
            {body.benchmarks.map((id) => (
              <span className="wf-pill wf-pill-hook" key={id}>
                {byId.get(id)?.display_name ?? "Custom task"}
              </span>
            ))}
            {Object.entries(body.eval_options ?? {}).map(([k, v]) => (
              <span className="wf-pill" key={k}>
                {k}: {v}
              </span>
            ))}
          </div>
          {phase === "checking" && <p role="status">Checking eligibility, locality and estimated cost…</p>}
          {phase === "failed" && (
            <p role="alert">
              Could not verify this evaluation. Check the request and project access, then review again.
            </p>
          )}
          {staleReview && <p role="alert">The source or placement changed. Edit the request and review it again.</p>}
          {"report" in admission && !staleReview && <EvaluationReview report={admission.report} />}
          {retry && (
            <p role="alert">
              Outcome unknown. Retry here before leaving this page. A new admission may create another workload.
            </p>
          )}
          {phase === "rejected" && (
            <p role="alert">Could not admit this evaluation. Check your inputs and project access.</p>
          )}
          <div className="eval-kickoff-footer">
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
                retry ? "Retry same request" : `Kick Off Evaluation (${S.plural(body.benchmarks.length, "benchmark")})`,
                busy,
                "Launching Evaluation…",
                () => void handleKickoff(),
                {
                  icon: Ic.Rocket,
                  busyIcon: Ic.LoaderCircle,
                  cls: "button button-primary",
                  disabled: busy || !canSubmit,
                },
              )}
          </div>
        </section>
      );
    }
    return (
      <section className="panel eval-studio" aria-label="Evaluation Kickoff Studio">
        <div className="eval-studio-header">
          <div>
            <h2>Kick Off Evaluation</h2>
            <p>Choose a workflow or endpoint and run benchmarks to track live scores.</p>
          </div>
          <div className="eval-flow-strip" aria-label="Evaluation kickoff flow">
            {flowNodes.map(([ready, num, title, sub], i) => (
              <Fragment key={num}>
                {i > 0 && S.ico(Ic.ArrowRight, 14, "eval-flow-arrow")}
                <div className={S.cx("eval-flow-node", ready && "eval-flow-node-ready")}>
                  <span className="eval-flow-num">{ready ? S.ico(Ic.Check, 11) : num}</span>
                  <div>
                    <strong>{title}</strong>
                    <small>{sub}</small>
                  </div>
                </div>
              </Fragment>
            ))}
          </div>
        </div>

        {stepCard(
          1,
          "Bring an Inference Workflow or Live Endpoint",
          "Inherit full eSurge sharding, context length & parsers, or attach to an already-running server.",
          src.mode === "workflow" ? (
            studioRes.loading && serveWorkflows.length === 0 ? (
              <S.LoadingState label="Loading saved inference workflows" />
            ) : studioRes.data?.workflowError ? (
              S.errCard(studioRes.data.workflowError, "Unable to load inference workflows", { retry: studioRes.reload })
            ) : serveWorkflows.length === 0 ? (
              <div className="eval-empty-inline">
                <div>
                  <strong>No saved eSurge serve workflows in this project yet.</strong>
                  <p>
                    Create a standalone eSurge workflow or toggle <em>Attach to Running Endpoint</em> above to evaluate
                    any live OpenAI-compatible server.
                  </p>
                </div>
                <div className="wf-card-actions">
                  {canSubmit &&
                    p.onCreateServeWorkflow &&
                    S.uiBtn(Ic.Plus, "New eSurge Endpoint", p.onCreateServeWorkflow, "primary-sm")}
                  {S.uiBtn(Ic.Radio, "Use Running Endpoint", () => setSrc("mode")("endpoint"), "sm")}
                </div>
              </div>
            ) : (
              <div className="eval-source-grid" role="radiogroup" aria-label="Saved inference workflows">
                {serveWorkflows.map((wf) => {
                  const s = serveSummaries.get(wf.id);
                  const active = src.wfId === wf.id;
                  return (
                    <button
                      key={wf.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      className={S.cx("eval-source-card", active && "eval-source-card-active")}
                      data-testid={`eval-source-workflow-${wf.id}`}
                      onClick={() => setSrc("wfId")(wf.id)}
                    >
                      <div className="eval-source-card-top">
                        <strong>{wf.visibility === "private" ? wf.id : wf.name}</strong>
                        {checkDot(active)}
                      </div>
                      {wf.visibility !== "private" && (
                        <div className="eval-source-model mono">{s?.model ?? "Model unset"}</div>
                      )}
                      <div className="wf-chip-row">
                        <span className="wf-pill wf-pill-flow">
                          v{serveDetails[wf.id]?.latest_revision.version ?? wf.latest_version}
                        </span>
                        <ServeSpecPills s={s} iconSz={9} />
                      </div>
                    </button>
                  );
                })}
              </div>
            )
          ) : (
            <div className="form-grid form-grid-two">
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
          ),
          S.segTabs("Inference source mode", src.mode, setSrc("mode"), [
            { id: "workflow", label: `Saved Inference Workflow (${serveWorkflows.length})` },
            { id: "endpoint", label: "Attach to Running Endpoint" },
          ]),
        )}

        {stepCard(
          2,
          `Attach Benchmarks (${allBenchmarks.length} official + custom lm-eval)`,
          "Start with a curated suite preset or pick individual reasoning, coding, and agentic SWE tasks.",
          <>
            <div className="eval-preset-grid" aria-label="Curated benchmark presets">
              {SUITE_PRESETS.map(([id, label, sub, benches, maxTok, effort, agent]) => {
                const active = benches.length === selected.length && benches.every((x) => selectedSet.has(x));
                return (
                  <button
                    key={id}
                    type="button"
                    className={S.cx("eval-preset-card", active && "eval-preset-card-active")}
                    data-testid={`eval-preset-${id}`}
                    onClick={() => {
                      setSelected(benches);
                      patchCfg({
                        ...(maxTok !== undefined && { maxTokens: maxTok }),
                        ...(effort !== undefined && { effort }),
                        ...(agent !== undefined && { agent }),
                      });
                    }}
                  >
                    <div className="eval-preset-top">
                      {S.ico(Ic.Sparkles, 12)}
                      <strong>{label}</strong>
                      <span className="wf-pill">{benches.length}</span>
                    </div>
                    <small>{sub}</small>
                  </button>
                );
              })}
            </div>
            <div className="eval-bench-toolbar">
              {S.segTabs(
                "Benchmark categories",
                ui.cat,
                setU("cat"),
                CATEGORY_TABS.map(([id, label]) => ({
                  id,
                  label,
                  badge: <span className="eval-cat-count">{catCounts[id] ?? 0}</span>,
                })),
              )}
              {S.searchBox(ui.search, setU("search"), "Search benchmarks", "Filter benchmarks…")}
            </div>
            <div className="eval-bench-grid" aria-label="Selectable benchmark catalog">
              {!filtered.length && (
                <div className="eval-empty-inline">
                  <strong>No matching benchmarks</strong>
                  {S.btn("Clear filters", () => patchUi({ cat: "all", search: "" }))}
                </div>
              )}
              {filtered.map((b) => {
                const checked = selectedSet.has(b.id);
                const metaStr = [
                  b.num_items != null && `${b.num_items.toLocaleString()} items`,
                  `k=${b.default_k}`,
                  b.grader,
                  b.requires_code_execution && "code",
                  b.requires_docker && "docker",
                ]
                  .filter(Boolean)
                  .join(" · ");
                return (
                  <button
                    key={b.id}
                    type="button"
                    aria-pressed={checked}
                    className={S.cx("eval-bench-card", checked && "eval-bench-card-selected")}
                    data-testid={`benchmark-card-${b.id}`}
                    onClick={() => toggleBench(b.id)}
                  >
                    <div className="eval-bench-card-top">
                      <div>
                        <strong>{b.display_name}</strong>
                        <span className="eval-bench-id mono">{b.id}</span>
                      </div>
                      {checkDot(checked)}
                    </div>
                    <p className="eval-bench-desc">{b.description}</p>
                    <div className="eval-bench-meta monospace">{metaStr}</div>
                  </button>
                );
              })}
            </div>
            <div className="eval-custom-task-row">
              <div className="wf-inline-add-row">
                <input
                  aria-label="Custom lm-eval task name"
                  value={ui.custom}
                  onChange={(e) => setU("custom")(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      addCustomTask();
                    }
                  }}
                  placeholder="Add any custom lm-eval task (e.g. minerva_math, triviaqa)…"
                />
                {S.uiBtn(Ic.Plus, "Add task", addCustomTask, "sm", !ui.custom.trim())}
              </div>
              {selected.length > 0 && (
                <div className="wf-chip-row" aria-label="Selected benchmarks">
                  {selected.map((id) => (
                    <span key={id} className="wf-pill wf-pill-hook">
                      {byId.get(id)?.display_name ?? id}
                      {S.rb("×", () => toggleBench(id), "wf-chip-x", { aria: `Remove ${id}` })}
                    </span>
                  ))}
                </div>
              )}
            </div>
            <div className="eval-settings-bar">
              {chipGroup("max_tokens", MAX_TOKENS_PRESETS, cfg.maxTokens, setC("maxTokens"))}
              {chipGroup("reasoning_effort", REASONING_LEVELS, cfg.effort, setC("effort"))}
              <div className="eval-settings-inputs">
                {NUM_OPT_FIELDS.map(([k, label, aria, ph, min, max, step]) =>
                  S.inp(label, cfg[k], setC(k), { type: "number", aria, ph, min, max, step }),
                )}
              </div>
              {hasAgentic && (
                <div className="eval-harbor-box" data-testid="harbor-agent-settings">
                  <div className="eval-harbor-head">
                    {S.ico(Ic.Terminal, 13)}
                    <strong>Harbor Agentic SWE Settings</strong>
                    <span className="wf-pill wf-pill-flow">Auto-enabled for Docker benchmarks</span>
                  </div>
                  <div className="form-grid form-grid-two">
                    {S.fieldSel("Harbor agent", cfg.agent, setC("agent"), HARBOR_AGENTS, { aria: "Harbor agent" })}
                    {S.inp("claude_max_output_tokens", cfg.claudeMax, setC("claudeMax"), {
                      type: "number",
                      aria: "Claude max output tokens",
                      ph: "64000",
                      min: 1,
                    })}
                  </div>
                </div>
              )}
            </div>
          </>,
          selected.length > 0 && S.uiBtn(null, `Clear (${selected.length})`, () => setSelected([]), "sm"),
        )}

        {stepCard(
          3,
          "Hardware, Tracking & Kick Off",
          "Hardware defaults inherit from your Inference workflow; every eval streams live to eyvan-tracker.",
          <>
            <div className="form-grid form-grid-two">
              {S.fieldSel(
                "Fleet / Hardware shape *",
                hw.offer,
                (offer) => (!offer && inheritedOffer ? resetHw({}) : patchHw({ offer, zone: undefined })),
                [
                  ...(staleOffer ? [hw.offer] : []),
                  ...offers.map(([k, ps]): [string, string] => [k, `${k} (${S.plural(ps.length, "zone")})`]),
                ],
                {
                  aria: "Evaluation hardware shape",
                  empty: inheritedOffer ? `Inherit ${inheritedOffer}` : "Choose fleet / hardware shape…",
                  hint: staleOffer ? "This shape is no longer listed. Choose another shape." : undefined,
                },
              )}
              <div className="wf-dual-input">
                {S.inp("Pods", hw.pods, (v) => setH("pods")(Math.max(1, Number(v) || 1)), {
                  type: "number",
                  aria: "Evaluation pods",
                  min: 1,
                  max: 256,
                })}
                {S.fieldSel(
                  "Zone",
                  hw.zone,
                  (zone) => setH("zone")(zone === inheritedZone ? undefined : zone),
                  zoneOptions,
                  {
                    aria: "Evaluation zone",
                    empty: inheritedZone ? undefined : unknownPlacement ? "Choose a zone…" : "Any available zone",
                  },
                )}
              </div>
              {(unlistedZone || zoneRequired) && (
                <small className="field-hint">
                  {unlistedZone
                    ? "Choose a listed zone or change hardware."
                    : "Workflow placement unavailable. Choose a zone."}
                </small>
              )}
              {S.inp("Run name (optional)", meta.name, setM("name"), {
                aria: "Evaluation run name",
                ph: "Auto-generated from model & benchmarks",
              })}
              {S.fieldSel(
                "Link Experiment (optional)",
                meta.experimentId,
                setM("experimentId"),
                experiments.map((e) => [e.id, e.name]),
                {
                  aria: "Link experiment",
                  empty: "None",
                },
              )}
              {S.inp("Run group (optional)", meta.group, setM("group"), {
                aria: "Run group",
                ph: "e.g. qwen3-reasoning-evals",
              })}
              {S.inp("Tags (comma-separated)", meta.tags, setM("tags"), {
                aria: "Evaluation tags",
                ph: "release-candidate, 262k",
              })}
            </div>
            <div className="eval-kickoff-footer">
              <div className="eval-save-toggle">
                {S.check("Save as reusable Eval Workflow", meta.save, setM("save"), { cls: "wf-inline-check" })}
                {meta.save && (
                  <select
                    aria-label="Saved eval workflow visibility"
                    value={meta.visibility}
                    onChange={(e) => setM("visibility")(e.target.value as T.WorkflowVisibility)}
                  >
                    {["private", "shared", "team"].map((v) => (
                      <option key={v} value={v}>
                        {v}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              {S.uiBtn(Ic.ClipboardCheck, "Review evaluation", reviewKickoff, "primary", !canReview)}
            </div>
          </>,
        )}
      </section>
    );
  };

  const lookup = (id: string) => {
    evalsRes.setError(null);
    setSearchId(id);
    if (lookupId === id) evalsRes.reload();
    else setLookupId(id);
  };

  return (
    <div className="page-stack">
      <div className="index-heading">
        <h1>Evaluations</h1>
      </div>
      {showStudio && renderStudio()}
      <section className="panel eval-scoreboard" aria-label="Live Evaluation Metrics Scoreboard">
        <div className="inf-section-head">
          <div>
            <div className="eval-live-title">
              <h3>{lookupId ? "Evaluation results" : "Live Evaluation Metrics & Scoreboard"}</h3>
              {!lookupId && <span className="wf-pill wf-pill-hook">{S.ico(Ic.Activity, 10)}Auto-refreshing</span>}
            </div>
            <p>
              {lookupId
                ? "Refresh to check for new scores."
                : "Showing the latest 50 evaluations. Look up an older evaluation by exact workload ID."}
              {evalsRes.data?.refreshedAt && ` Updated ${formatDateTime(evalsRes.data.refreshedAt)}.`}
            </p>
          </div>
          <div className="wf-card-actions">
            {p.onCompareRuns &&
              compareIds.length >= 2 &&
              S.uiBtn(
                Ic.GitCompareArrows,
                `Compare Runs (${compareIds.length})`,
                () => p.onCompareRuns!(compareIds),
                "primary-sm",
              )}
            {S.uiBtn(Ic.RefreshCw, "Refresh", evalsRes.reload, "sm")}
          </div>
        </div>
        <form
          className="wf-inline-add-row"
          onSubmit={(event) => {
            event.preventDefault();
            if (validId(searchId.trim())) lookup(searchId.trim());
          }}
        >
          <input
            aria-label="Evaluation workload ID"
            placeholder="Exact workload ID"
            value={searchId}
            onChange={(e) => setSearchId(e.target.value)}
          />
          {S.submitBtn("Look up evaluation", false, undefined, {
            kind: "secondary",
            disabled: !validId(searchId.trim()),
          })}
          {lookupId && S.uiBtn(null, "Recent evaluations", () => lookup(""), "sm")}
        </form>
        {evalsRes.error && (
          <p role="alert">
            {lookupId
              ? "Evaluation unavailable. Check the workload ID and project access."
              : "Unable to load live evaluations. Try refreshing."}
          </p>
        )}
        {evalsRes.error && !evaluations.length ? null : evalsRes.loading && evaluations.length === 0 ? (
          <S.LoadingState label="Loading evaluation runs and live tracker metrics" />
        ) : evaluations.length === 0 ? (
          <div className="wf-empty-wrap">
            {S.empty(
              "No evaluation runs yet in this project",
              canSubmit
                ? "Choose a workflow or endpoint and run a benchmark to see scores here."
                : "Scores will appear here when a project member starts an evaluation.",
              Ic.Target,
            )}
          </div>
        ) : (
          <div className="eval-run-list">{evaluations.map(renderRunCard)}</div>
        )}
      </section>
    </div>
  );
}
