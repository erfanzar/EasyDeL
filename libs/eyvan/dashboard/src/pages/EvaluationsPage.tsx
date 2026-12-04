// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Activity,
  ArrowRight,
  Box,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Cpu,
  ExternalLink,
  GitCompareArrows,
  Layers,
  LoaderCircle,
  Plus,
  Radio,
  RefreshCw,
  Rocket,
  Search,
  Server,
  Sparkles,
  Target,
  Terminal,
  Wrench,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { workloadStatus } from "../api/client";
import { BUILTIN_EASYDEL_BENCHMARKS, BUILTIN_EASYDEL_CATALOG } from "../components/easydel/yamlSync";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { StatusBadge } from "../components/StatusBadge";
import { formatDateTime, formatDurationSeconds, formatSpend } from "../lib/format";
import { useVisibilityPolling } from "../lib/useVisibilityPolling";
import type {
  AvailableShape,
  EasyDeLBenchmarkSpec,
  EasyDeLCatalogResponse,
  EvalKickoffRequest,
  EvalKickoffResponse,
  EvalOptionsInput,
  EvaluationBenchmarkMetrics,
  EvaluationListResponse,
  EvaluationRunSummary,
  ExperimentRecord,
  WorkflowDetailResponse,
  WorkflowListOptions,
  WorkflowListResponse,
  WorkflowRecord,
  WorkflowVisibility,
} from "../types";
import { extractServeSummary } from "./InferencePage";

export interface EvaluationsPageProps {
  initialInferenceWorkflowId?: string;
  initialEndpointUrl?: string;
  initialServedModel?: string;
  loadCatalog: (signal?: AbortSignal) => Promise<EasyDeLCatalogResponse>;
  loadWorkflows: (options: WorkflowListOptions, signal: AbortSignal) => Promise<WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowDetailResponse>;
  loadEvaluations: (options?: { limit?: number }, signal?: AbortSignal) => Promise<EvaluationListResponse>;
  loadShapes: () => Promise<AvailableShape[]>;
  loadExperiments?: (signal?: AbortSignal) => Promise<ExperimentRecord[]>;
  onKickoffEvaluation: (input: EvalKickoffRequest) => Promise<EvalKickoffResponse>;
  onCreateServeWorkflow?: () => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onOpenRun?: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

interface SuitePreset {
  id: string;
  label: string;
  subtitle: string;
  benchmarks: string[];
  maxTokens?: number;
  reasoningEffort?: string;
  agent?: string;
}

const SUITE_PRESETS: SuitePreset[] = [
  {
    id: "frontier_262k",
    label: "Frontier Reasoning 262K",
    subtitle: "AIME 2025 · LiveCodeBench v6 · GPQA Diamond",
    benchmarks: ["aime25", "lcb_v6", "gpqa_diamond"],
    maxTokens: 262_144,
    reasoningEffort: "xhigh",
  },
  {
    id: "agentic_swe",
    label: "Agentic SWE",
    subtitle: "DeepSWE 1.1 · Terminal-Bench 2.1 · SWE-bench Pro",
    benchmarks: ["deep_swe_1_1", "terminal_bench_2_1", "swe_bench_pro"],
    agent: "claude-code",
  },
  {
    id: "math_olympiad",
    label: "Full Math Olympiad",
    subtitle: "AIME 24 & 25 · HMMT Feb 25 · MATH-500 · AMC 23",
    benchmarks: ["aime24", "aime25", "hmmt_feb25", "math500", "amc23"],
    maxTokens: 32_768,
  },
  {
    id: "coding_suite",
    label: "Coding Suite",
    subtitle: "LCB v6 · LiveCodeBench · HumanEval+ · MBPP+",
    benchmarks: ["lcb_v6", "livecodebench", "humaneval_plus", "mbpp_plus"],
    maxTokens: 65_536,
  },
];

const CATEGORY_TABS: Array<{ id: string; label: string }> = [
  { id: "all", label: "All" },
  { id: "math", label: "Math" },
  { id: "science", label: "Science & Knowledge" },
  { id: "coding", label: "Coding" },
  { id: "agentic", label: "Agentic SWE & Terminal" },
  { id: "lm_eval", label: "lm-eval Harness" },
];

const MAX_TOKENS_PRESETS: Array<{ label: string; value: number | null }> = [
  { label: "Auto", value: null },
  { label: "32K", value: 32_768 },
  { label: "64K", value: 65_536 },
  { label: "128K", value: 131_072 },
  { label: "262K", value: 262_144 },
];

const HARBOR_AGENTS = ["claude-code", "mini-swe-agent", "terminus-2"] as const;
const LIVE_POLL_INTERVAL_MS = 5000;

function asFiniteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatScorePct(value: number | null): string {
  if (value === null) return "—";
  const pct = value >= 0 && value <= 1 ? value * 100 : value;
  return `${pct.toFixed(1)}%`;
}

function formatPlainPct(value: number | null): string {
  if (value === null) return "—";
  const pct = value >= 0 && value <= 1 ? value * 100 : value;
  return `${pct.toFixed(1)}%`;
}

function primaryMetricLabel(spec: EasyDeLBenchmarkSpec | undefined, metrics: EvaluationBenchmarkMetrics): string {
  if (spec?.primary_metric === "avg_at_k" || metrics.avg_at_k !== undefined) return "avg@k";
  if (spec?.primary_metric === "pass_rate" || metrics.pass_rate !== undefined) return "pass%";
  if (spec?.primary_metric === "pass_at_k" || metrics.pass_at_k !== undefined) return "pass@k";
  if (spec?.primary_metric === "acc_norm" || metrics.acc_norm !== undefined) return "acc_norm";
  if (spec?.primary_metric === "exact_match" || metrics.exact_match !== undefined) return "EM";
  return spec?.primary_metric ?? "score";
}

function progressPercent(metrics: EvaluationBenchmarkMetrics, state: string): number {
  const completed = asFiniteNumber(metrics.completed);
  const total = asFiniteNumber(metrics.total);
  if (completed !== null && total !== null && total > 0) {
    return Math.max(0, Math.min(100, (completed / total) * 100));
  }
  const explicitPct = asFiniteNumber(metrics.progress_pct);
  if (explicitPct !== null) {
    return Math.max(0, Math.min(100, explicitPct <= 1 ? explicitPct * 100 : explicitPct));
  }
  if (state === "succeeded" || state === "completed") return 100;
  return 0;
}

export function EvaluationsPage({
  initialInferenceWorkflowId,
  initialEndpointUrl,
  initialServedModel,
  loadCatalog,
  loadWorkflows,
  loadWorkflowDetail,
  loadEvaluations,
  loadShapes,
  loadExperiments,
  onKickoffEvaluation,
  onCreateServeWorkflow,
  onOpenWorkflow,
  onOpenWorkload,
  onOpenRun,
  onCompareRuns,
  onNotify,
  canSubmit = false,
  refreshRevision = 0,
}: EvaluationsPageProps) {
  // Catalog, serve workflows, shapes, experiments
  const [catalog, setCatalog] = useState<EasyDeLCatalogResponse>(BUILTIN_EASYDEL_CATALOG);
  const [serveWorkflows, setServeWorkflows] = useState<WorkflowRecord[]>([]);
  const [serveDetails, setServeDetails] = useState<Record<string, WorkflowDetailResponse>>({});
  const [shapes, setShapes] = useState<AvailableShape[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [loadingStudio, setLoadingStudio] = useState(true);

  // Step 1: Inference Source
  const [sourceMode, setSourceMode] = useState<"workflow" | "endpoint">(initialEndpointUrl ? "endpoint" : "workflow");
  const [selectedWorkflowId, setSelectedWorkflowId] = useState<string>(initialInferenceWorkflowId ?? "");
  const [openaiUrl, setOpenaiUrl] = useState(initialEndpointUrl ?? "");
  const [anthropicUrl, setAnthropicUrl] = useState("");
  const [servedModel, setServedModel] = useState(initialServedModel ?? "");
  const [apiKeySecretMount, setApiKeySecretMount] = useState("");

  // Step 2: Attached Benchmarks & Eval Settings
  const [selectedBenchmarks, setSelectedBenchmarks] = useState<string[]>(["aime25", "lcb_v6", "gpqa_diamond"]);
  const [activeCategory, setActiveCategory] = useState<string>("all");
  const [benchSearch, setBenchSearch] = useState("");
  const [customTaskInput, setCustomTaskInput] = useState("");
  const [maxTokens, setMaxTokens] = useState<number | null>(262_144);
  const [reasoningEffort, setReasoningEffort] = useState<string>("");
  const [kOverride, setKOverride] = useState<string>("");
  const [temperature, setTemperature] = useState<string>("");
  const [concurrency, setConcurrency] = useState<string>("");
  const [numFewshot, setNumFewshot] = useState<string>("");
  const [limitItems, setLimitItems] = useState<string>("");
  const [harborAgent, setHarborAgent] = useState<string>("claude-code");
  const [claudeMaxOutputTokens, setClaudeMaxOutputTokens] = useState<string>("");

  // Step 3: Hardware, Tracking & Kick Off
  const [selectedOfferKey, setSelectedOfferKey] = useState<string>("");
  const [pods, setPods] = useState<number>(1);
  const [zone, setZone] = useState<string>("");
  const [runName, setRunName] = useState<string>("");
  const [experimentId, setExperimentId] = useState<string>("");
  const [runGroup, setRunGroup] = useState<string>("");
  const [runTags, setRunTags] = useState<string>("");
  const [saveAsWorkflow, setSaveAsWorkflow] = useState<boolean>(false);
  const [visibility, setVisibility] = useState<WorkflowVisibility>("team");
  const [kickingOff, setKickingOff] = useState(false);
  const [kickoffError, setKickoffError] = useState<string | null>(null);
  const [lastKickoff, setLastKickoff] = useState<EvalKickoffResponse | null>(null);

  // Live Evaluation Scoreboard
  const [evaluations, setEvaluations] = useState<EvaluationRunSummary[]>([]);
  const [loadingEvals, setLoadingEvals] = useState(true);
  const [evalsError, setEvalsError] = useState<string | null>(null);
  const [selectedCompareIds, setSelectedCompareIds] = useState<string[]>([]);
  const [expandedRuns, setExpandedRuns] = useState<Record<string, boolean>>({});
  const [lastRefreshedAt, setLastRefreshedAt] = useState<string | null>(null);

  // Sync deep-link props (`#/evaluations?inference=<id>` or `?endpoint=<url>&model=<m>`)
  useEffect(() => {
    if (initialInferenceWorkflowId) {
      setSourceMode("workflow");
      setSelectedWorkflowId(initialInferenceWorkflowId);
    } else if (initialEndpointUrl) {
      setSourceMode("endpoint");
      setOpenaiUrl(initialEndpointUrl);
      if (initialServedModel) setServedModel(initialServedModel);
    }
  }, [initialEndpointUrl, initialInferenceWorkflowId, initialServedModel]);

  // Load studio catalog, serve workflows, shapes, and experiments
  useEffect(() => {
    const controller = new AbortController();
    setLoadingStudio(true);
    Promise.allSettled([
      loadCatalog(controller.signal),
      loadWorkflows({ mode: "serve", limit: 100 }, controller.signal),
      loadShapes(),
      loadExperiments ? loadExperiments(controller.signal) : Promise.resolve([] as ExperimentRecord[]),
    ])
      .then(async ([catRes, wfRes, shapesRes, expRes]) => {
        if (controller.signal.aborted) return;
        if (catRes.status === "fulfilled") setCatalog(catRes.value);
        if (shapesRes.status === "fulfilled") setShapes(shapesRes.value);
        if (expRes.status === "fulfilled") setExperiments(expRes.value);
        if (wfRes.status === "fulfilled") {
          setServeWorkflows(wfRes.value.items);
          if (!initialInferenceWorkflowId && !initialEndpointUrl && wfRes.value.items.length > 0) {
            setSelectedWorkflowId((cur) => cur || wfRes.value.items[0].id);
          }
          const detailSettlements = await Promise.allSettled(
            wfRes.value.items.slice(0, 24).map((wf) => loadWorkflowDetail(wf.id, controller.signal)),
          );
          if (controller.signal.aborted) return;
          const nextDetails: Record<string, WorkflowDetailResponse> = {};
          for (const item of detailSettlements) {
            if (item.status === "fulfilled") nextDetails[item.value.workflow.id] = item.value;
          }
          setServeDetails(nextDetails);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingStudio(false);
      });
    return () => controller.abort();
  }, [
    initialEndpointUrl,
    initialInferenceWorkflowId,
    loadCatalog,
    loadExperiments,
    loadShapes,
    loadWorkflowDetail,
    loadWorkflows,
    refreshRevision,
  ]);

  // Offers grouped by `fleet/shape`
  const offers = useMemo(() => {
    const grouped = new Map<string, AvailableShape[]>();
    for (const pool of shapes) {
      const key = `${pool.fleet}/${pool.shape}`;
      grouped.set(key, [...(grouped.get(key) ?? []), pool]);
    }
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [shapes]);

  const chosenPools = offers.find(([k]) => k === selectedOfferKey)?.[1] ?? [];
  const availableZones = [...new Set(chosenPools.map((p) => p.zone).filter((z): z is string => Boolean(z)))].sort();

  // Pre-fill hardware from selected inference workflow (or sole offer)
  const selectedWorkflowDetail = selectedWorkflowId ? serveDetails[selectedWorkflowId] : undefined;
  useEffect(() => {
    if (sourceMode === "workflow" && selectedWorkflowDetail) {
      const hw = selectedWorkflowDetail.latest_revision.hardware;
      if (hw.fleet && hw.shape) {
        setSelectedOfferKey(`${hw.fleet}/${hw.shape}`);
        setPods(hw.pods || 1);
        setZone(hw.zone ?? "");
        return;
      }
    }
    if (!selectedOfferKey && offers.length === 1) {
      setSelectedOfferKey(offers[0][0]);
    }
  }, [offers, selectedOfferKey, selectedWorkflowDetail, sourceMode]);

  // Load & poll live evaluations scoreboard
  const fetchEvaluations = useCallback(
    (signal?: AbortSignal, silent = false) => {
      if (!silent) setLoadingEvals(true);
      loadEvaluations({ limit: 50 }, signal)
        .then((res) => {
          if (signal?.aborted) return;
          setEvaluations(res.items);
          setEvalsError(null);
          setLastRefreshedAt(new Date().toISOString());
        })
        .catch((err: unknown) => {
          if (signal?.aborted) return;
          setEvalsError(err instanceof Error ? err.message : "Unable to load live evaluations");
        })
        .finally(() => {
          if (!signal?.aborted && !silent) setLoadingEvals(false);
        });
    },
    [loadEvaluations],
  );

  useEffect(() => {
    const controller = new AbortController();
    fetchEvaluations(controller.signal, false);
    return () => controller.abort();
  }, [fetchEvaluations, refreshRevision]);

  const pollEvaluations = useCallback(() => {
    fetchEvaluations(undefined, true);
  }, [fetchEvaluations]);

  useVisibilityPolling(pollEvaluations, LIVE_POLL_INTERVAL_MS, true);

  // Benchmark catalog helpers
  const allBenchmarks: EasyDeLBenchmarkSpec[] = useMemo(
    () => (catalog.benchmarks && catalog.benchmarks.length > 0 ? catalog.benchmarks : BUILTIN_EASYDEL_BENCHMARKS),
    [catalog.benchmarks],
  );
  const benchmarksById = useMemo(() => new Map(allBenchmarks.map((b) => [b.id, b])), [allBenchmarks]);
  const selectedSet = useMemo(() => new Set(selectedBenchmarks), [selectedBenchmarks]);

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: allBenchmarks.length };
    for (const b of allBenchmarks) {
      counts[b.category] = (counts[b.category] ?? 0) + 1;
    }
    return counts;
  }, [allBenchmarks]);

  const filteredBenchmarks = useMemo(() => {
    const q = benchSearch.trim().toLowerCase();
    return allBenchmarks.filter((b) => {
      if (activeCategory !== "all" && b.category !== activeCategory) return false;
      if (!q) return true;
      return (
        b.id.toLowerCase().includes(q) ||
        b.display_name.toLowerCase().includes(q) ||
        b.description.toLowerCase().includes(q) ||
        b.grader.toLowerCase().includes(q) ||
        b.aliases.some((alias) => alias.toLowerCase().includes(q))
      );
    });
  }, [activeCategory, allBenchmarks, benchSearch]);

  const hasAgenticSelected = useMemo(
    () =>
      selectedBenchmarks.some((id) => {
        const spec = benchmarksById.get(id);
        return spec?.category === "agentic" || spec?.runner === "harbor" || spec?.requires_docker;
      }),
    [benchmarksById, selectedBenchmarks],
  );

  const toggleBenchmark = (benchId: string) => {
    setSelectedBenchmarks((cur) => (cur.includes(benchId) ? cur.filter((id) => id !== benchId) : [...cur, benchId]));
  };

  const applySuitePreset = (preset: SuitePreset) => {
    setSelectedBenchmarks(preset.benchmarks);
    if (preset.maxTokens !== undefined) setMaxTokens(preset.maxTokens);
    if (preset.reasoningEffort !== undefined) setReasoningEffort(preset.reasoningEffort);
    if (preset.agent !== undefined) setHarborAgent(preset.agent);
  };

  const addCustomTask = () => {
    const cleaned = customTaskInput.trim();
    if (!cleaned) return;
    if (!selectedSet.has(cleaned)) {
      setSelectedBenchmarks((cur) => [...cur, cleaned]);
    }
    setCustomTaskInput("");
  };

  // Step completion checks for the visual mini-flow header
  const step1Ready =
    sourceMode === "workflow" ? Boolean(selectedWorkflowId) : Boolean(openaiUrl.trim() && servedModel.trim());
  const step2Ready = selectedBenchmarks.length > 0;
  const inheritedHw = sourceMode === "workflow" ? selectedWorkflowDetail?.latest_revision.hardware : undefined;
  const effectiveFleet = selectedOfferKey ? selectedOfferKey.split("/", 2)[0] : (inheritedHw?.fleet ?? "");
  const effectiveShape = selectedOfferKey ? selectedOfferKey.split("/", 2)[1] : (inheritedHw?.shape ?? "");
  const step3Ready = Boolean(effectiveFleet && effectiveShape);

  const handleKickoff = async () => {
    setKickoffError(null);
    if (!step1Ready) {
      setKickoffError(
        sourceMode === "workflow"
          ? "Select a saved Inference workflow in Step 1 (or switch to Attach to Running Endpoint)."
          : "Enter both OpenAI URL and Served Model in Step 1.",
      );
      return;
    }
    if (!step2Ready) {
      setKickoffError("Attach at least one benchmark or custom lm-eval task in Step 2.");
      return;
    }
    if (!step3Ready) {
      setKickoffError("Select a fleet and hardware shape in Step 3.");
      return;
    }

    const evalOptions: EvalOptionsInput = {};
    if (maxTokens !== null) evalOptions.max_tokens = maxTokens;
    if (reasoningEffort.trim()) evalOptions.reasoning_effort = reasoningEffort.trim();
    if (kOverride.trim() && Number.isFinite(Number(kOverride))) evalOptions.k = Number(kOverride);
    if (temperature.trim() && Number.isFinite(Number(temperature))) evalOptions.temperature = Number(temperature);
    if (concurrency.trim() && Number.isFinite(Number(concurrency))) evalOptions.concurrency = Number(concurrency);
    if (numFewshot.trim() && Number.isFinite(Number(numFewshot))) evalOptions.num_fewshot = Number(numFewshot);
    if (limitItems.trim() && Number.isFinite(Number(limitItems))) evalOptions.limit = Number(limitItems);
    if (hasAgenticSelected) {
      if (harborAgent.trim()) evalOptions.agent = harborAgent.trim();
      if (claudeMaxOutputTokens.trim() && Number.isFinite(Number(claudeMaxOutputTokens))) {
        evalOptions.claude_max_output_tokens = Number(claudeMaxOutputTokens);
      }
    }

    const parsedTags = runTags
      .split(",")
      .map((t) => t.trim())
      .filter(Boolean);

    const payload: EvalKickoffRequest = {
      ...(runName.trim() ? { name: runName.trim() } : {}),
      ...(sourceMode === "workflow"
        ? { inference_workflow_id: selectedWorkflowId }
        : {
            live_endpoint: {
              openai_url: openaiUrl.trim(),
              ...(anthropicUrl.trim() ? { anthropic_url: anthropicUrl.trim() } : {}),
              served_model: servedModel.trim(),
              ...(apiKeySecretMount.trim() ? { api_key_secret_mount: apiKeySecretMount.trim() } : {}),
            },
          }),
      benchmarks: selectedBenchmarks,
      ...(Object.keys(evalOptions).length > 0 ? { eval_options: evalOptions } : {}),
      fleet: effectiveFleet,
      shape: effectiveShape,
      pods,
      ...(zone.trim() ? { zone: zone.trim() } : {}),
      ...(experimentId.trim() ? { experiment_id: experimentId.trim() } : {}),
      ...(runGroup.trim() ? { run_group: runGroup.trim() } : {}),
      ...(parsedTags.length > 0 ? { run_tags: parsedTags } : {}),
      save_as_workflow: saveAsWorkflow,
      ...(saveAsWorkflow ? { visibility } : {}),
    };

    setKickingOff(true);
    try {
      const response = await onKickoffEvaluation(payload);
      setLastKickoff(response);
      onNotify?.(`Evaluation kicked off (${response.benchmarks.length} benchmarks)`);
      fetchEvaluations(undefined, true);
    } catch (err) {
      setKickoffError(err instanceof Error ? err.message : "Failed to kick off evaluation");
    } finally {
      setKickingOff(false);
    }
  };

  const toggleCompareRun = (runId: string) => {
    setSelectedCompareIds((cur) => (cur.includes(runId) ? cur.filter((id) => id !== runId) : [...cur, runId]));
  };

  const selectedSourceWorkflow = serveWorkflows.find((wf) => wf.id === selectedWorkflowId);
  const sourceLabel =
    sourceMode === "workflow"
      ? (selectedSourceWorkflow?.name ?? "Select Inference Workflow")
      : servedModel.trim() || "Attach Running Endpoint";

  return (
    <div className="page-stack">
      {/* TOP SECTION: 3-Step Eval Kickoff Studio */}
      <section className="panel eval-studio" aria-label="Evaluation Kickoff Studio">
        <div className="eval-studio-header">
          <div>
            <div className="inf-hero-eyebrow">
              <Target size={13} aria-hidden="true" />
              <span>EasyDeL Official Benchmark Studio</span>
            </div>
            <h2>Kick Off Evaluation</h2>
            <p>
              Bring any saved eSurge inference workflow or running endpoint, attach official benchmarks, and stream live
              per-benchmark scores via <strong>eyvan-tracker</strong>.
            </p>
          </div>

          {/* Visual Mini-Flow Header */}
          <div className="eval-flow-strip" aria-label="Evaluation kickoff flow">
            <div className={`eval-flow-node${step1Ready ? " eval-flow-node-ready" : ""}`}>
              <span className="eval-flow-num">{step1Ready ? <Check size={11} aria-hidden="true" /> : "1"}</span>
              <div>
                <strong>Inference Source</strong>
                <small>{sourceLabel}</small>
              </div>
            </div>
            <ArrowRight size={14} className="eval-flow-arrow" aria-hidden="true" />
            <div className={`eval-flow-node${step2Ready ? " eval-flow-node-ready" : ""}`}>
              <span className="eval-flow-num">{step2Ready ? <Check size={11} aria-hidden="true" /> : "2"}</span>
              <div>
                <strong>Attached Benchmarks ({selectedBenchmarks.length})</strong>
                <small>
                  {selectedBenchmarks.length > 0
                    ? selectedBenchmarks.slice(0, 3).join(", ") +
                      (selectedBenchmarks.length > 3 ? ` +${selectedBenchmarks.length - 3}` : "")
                    : "Choose benchmarks"}
                </small>
              </div>
            </div>
            <ArrowRight size={14} className="eval-flow-arrow" aria-hidden="true" />
            <div className={`eval-flow-node${step3Ready ? " eval-flow-node-ready" : ""}`}>
              <span className="eval-flow-num">{step3Ready ? <Check size={11} aria-hidden="true" /> : "3"}</span>
              <div>
                <strong>Live Metrics &amp; Tracker</strong>
                <small>{step3Ready ? `${effectiveFleet}/${effectiveShape}` : "Pick hardware"}</small>
              </div>
            </div>
          </div>
        </div>

        {/* STEP 1: Inference Source */}
        <div className="eval-step-card">
          <div className="eval-step-head">
            <div className="eval-step-title">
              <span className="eval-step-badge">1</span>
              <div>
                <h3>Bring an Inference Workflow or Live Endpoint</h3>
                <p>
                  Inherit full eSurge sharding, context length &amp; parsers, or attach to an already-running server.
                </p>
              </div>
            </div>
            <div className="wf-tab-group" role="tablist" aria-label="Inference source mode">
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "workflow"}
                className={`wf-tab-btn${sourceMode === "workflow" ? " wf-tab-btn-active" : ""}`}
                onClick={() => setSourceMode("workflow")}
              >
                <Server size={12} aria-hidden="true" />
                Saved Inference Workflow ({serveWorkflows.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "endpoint"}
                className={`wf-tab-btn${sourceMode === "endpoint" ? " wf-tab-btn-active" : ""}`}
                onClick={() => setSourceMode("endpoint")}
              >
                <Radio size={12} aria-hidden="true" />
                Attach to Running Endpoint
              </button>
            </div>
          </div>

          {sourceMode === "workflow" ? (
            loadingStudio && serveWorkflows.length === 0 ? (
              <LoadingState label="Loading saved inference workflows" />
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
                  {canSubmit && onCreateServeWorkflow && (
                    <button
                      type="button"
                      className="button button-primary button-small"
                      onClick={onCreateServeWorkflow}
                    >
                      <Plus size={12} aria-hidden="true" />
                      New eSurge Endpoint
                    </button>
                  )}
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={() => setSourceMode("endpoint")}
                  >
                    <Radio size={12} aria-hidden="true" />
                    Use Running Endpoint
                  </button>
                </div>
              </div>
            ) : (
              <div className="eval-source-grid" role="radiogroup" aria-label="Saved inference workflows">
                {serveWorkflows.map((wf) => {
                  const summary = extractServeSummary(serveDetails[wf.id], wf);
                  const active = selectedWorkflowId === wf.id;
                  return (
                    <button
                      key={wf.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      className={`eval-source-card${active ? " eval-source-card-active" : ""}`}
                      data-testid={`eval-source-workflow-${wf.id}`}
                      onClick={() => setSelectedWorkflowId(wf.id)}
                    >
                      <div className="eval-source-card-top">
                        <strong>{wf.name}</strong>
                        <span className={`eval-check-dot${active ? " eval-check-dot-active" : ""}`}>
                          {active && <Check size={10} aria-hidden="true" />}
                        </span>
                      </div>
                      <div className="eval-source-model mono">{summary.model ?? "Model unset"}</div>
                      <div className="wf-chip-row">
                        <span className="wf-pill wf-pill-flow">v{wf.latest_version}</span>
                        {summary.dpTpLabel && <span className="wf-pill">{summary.dpTpLabel}</span>}
                        {summary.maxModelLenLabel && <span className="wf-pill">{summary.maxModelLenLabel} ctx</span>}
                        {summary.toolParser && (
                          <span className="wf-pill wf-pill-code">
                            <Wrench size={9} aria-hidden="true" />
                            {summary.toolParser}
                          </span>
                        )}
                        {summary.reasoningParser && (
                          <span className="wf-pill wf-pill-hook">think: {summary.reasoningParser}</span>
                        )}
                        {summary.hardwareLabel && (
                          <span className="wf-pill">
                            <Cpu size={9} aria-hidden="true" />
                            {summary.hardwareLabel}
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            )
          ) : (
            <div className="form-grid form-grid-two">
              <label className="field">
                <span>OpenAI-compatible URL *</span>
                <input
                  aria-label="Live endpoint OpenAI URL"
                  value={openaiUrl}
                  onChange={(e) => setOpenaiUrl(e.target.value)}
                  placeholder="http://10.0.0.12:11556/v1"
                />
              </label>
              <label className="field">
                <span>Served Model ID *</span>
                <input
                  aria-label="Live endpoint served model"
                  value={servedModel}
                  onChange={(e) => setServedModel(e.target.value)}
                  placeholder="Qwen/Qwen3-32B"
                />
              </label>
              <label className="field">
                <span>Anthropic URL (optional, for Harbor Claude Code)</span>
                <input
                  aria-label="Live endpoint Anthropic URL"
                  value={anthropicUrl}
                  onChange={(e) => setAnthropicUrl(e.target.value)}
                  placeholder="http://10.0.0.12:11556"
                />
              </label>
              <label className="field">
                <span>API Key Secret Reference (optional)</span>
                <input
                  aria-label="API key secret mount"
                  value={apiKeySecretMount}
                  onChange={(e) => setApiKeySecretMount(e.target.value)}
                  placeholder="gcp-secret://project/esurge-key or ESURGE_API_KEY"
                />
                <small className="field-hint">
                  Never enter a plaintext key; pass a gcp-secret:// or file:/// URI or secret mount key.
                </small>
              </label>
            </div>
          )}
        </div>

        {/* STEP 2: Attach Benchmarks & Eval Settings */}
        <div className="eval-step-card">
          <div className="eval-step-head">
            <div className="eval-step-title">
              <span className="eval-step-badge">2</span>
              <div>
                <h3>Attach Benchmarks ({allBenchmarks.length} official + custom lm-eval)</h3>
                <p>Start with a curated suite preset or pick individual reasoning, coding, and agentic SWE tasks.</p>
              </div>
            </div>
            {selectedBenchmarks.length > 0 && (
              <button
                type="button"
                className="button button-secondary button-small"
                onClick={() => setSelectedBenchmarks([])}
              >
                Clear ({selectedBenchmarks.length})
              </button>
            )}
          </div>

          {/* 1-Click Curated Suite Presets */}
          <div className="eval-preset-grid" aria-label="Curated benchmark presets">
            {SUITE_PRESETS.map((preset) => {
              const allIncluded =
                preset.benchmarks.length === selectedBenchmarks.length &&
                preset.benchmarks.every((id) => selectedSet.has(id));
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`eval-preset-card${allIncluded ? " eval-preset-card-active" : ""}`}
                  data-testid={`eval-preset-${preset.id}`}
                  onClick={() => applySuitePreset(preset)}
                >
                  <div className="eval-preset-top">
                    <Sparkles size={12} aria-hidden="true" />
                    <strong>{preset.label}</strong>
                    <span className="wf-pill">{preset.benchmarks.length}</span>
                  </div>
                  <small>{preset.subtitle}</small>
                </button>
              );
            })}
          </div>

          {/* Category Tabs & Search */}
          <div className="eval-bench-toolbar">
            <div className="wf-tab-group" role="tablist" aria-label="Benchmark categories">
              {CATEGORY_TABS.map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={activeCategory === cat.id}
                  className={`wf-tab-btn${activeCategory === cat.id ? " wf-tab-btn-active" : ""}`}
                  onClick={() => setActiveCategory(cat.id)}
                >
                  {cat.label}
                  <span className="eval-cat-count">{categoryCounts[cat.id] ?? 0}</span>
                </button>
              ))}
            </div>
            <label className="search-field">
              <Search size={13} aria-hidden="true" />
              <span className="sr-only">Search benchmarks</span>
              <input
                type="search"
                placeholder="Filter benchmarks…"
                value={benchSearch}
                onChange={(e) => setBenchSearch(e.target.value)}
              />
            </label>
          </div>

          {/* Selectable Benchmark Cards */}
          <div className="eval-bench-grid" aria-label="Selectable benchmark catalog">
            {filteredBenchmarks.map((bench) => {
              const checked = selectedSet.has(bench.id);
              return (
                <button
                  key={bench.id}
                  type="button"
                  aria-pressed={checked}
                  className={`eval-bench-card${checked ? " eval-bench-card-selected" : ""}`}
                  data-testid={`benchmark-card-${bench.id}`}
                  onClick={() => toggleBenchmark(bench.id)}
                >
                  <div className="eval-bench-card-top">
                    <div>
                      <strong>{bench.display_name}</strong>
                      <span className="eval-bench-id mono">{bench.id}</span>
                    </div>
                    <span className={`eval-check-dot${checked ? " eval-check-dot-active" : ""}`}>
                      {checked && <Check size={10} aria-hidden="true" />}
                    </span>
                  </div>
                  <p className="eval-bench-desc">{bench.description}</p>
                  <div className="wf-chip-row">
                    {bench.num_items !== null && bench.num_items !== undefined && (
                      <span className="wf-pill">{bench.num_items.toLocaleString()} items</span>
                    )}
                    <span className="wf-pill">k={bench.default_k}</span>
                    <span className="wf-pill">{bench.grader}</span>
                    {bench.requires_code_execution && (
                      <span className="wf-pill wf-pill-code">
                        <Code2 size={9} aria-hidden="true" />
                        Code
                      </span>
                    )}
                    {bench.requires_docker && (
                      <span className="wf-pill wf-pill-flow">
                        <Box size={9} aria-hidden="true" />
                        Docker
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Custom lm-eval task input & selected chips */}
          <div className="eval-custom-task-row">
            <div className="wf-inline-add-row">
              <input
                aria-label="Custom lm-eval task name"
                value={customTaskInput}
                onChange={(e) => setCustomTaskInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addCustomTask();
                  }
                }}
                placeholder="Add any custom lm-eval task (e.g. minerva_math, triviaqa)…"
              />
              <button
                type="button"
                className="button button-secondary button-small"
                disabled={!customTaskInput.trim()}
                onClick={addCustomTask}
              >
                <Plus size={12} aria-hidden="true" />
                Add task
              </button>
            </div>

            {selectedBenchmarks.length > 0 && (
              <div className="wf-chip-row" aria-label="Selected benchmarks">
                {selectedBenchmarks.map((id) => {
                  const spec = benchmarksById.get(id);
                  return (
                    <span key={id} className="wf-pill wf-pill-hook">
                      {spec?.display_name ?? id}
                      <button
                        type="button"
                        className="wf-chip-x"
                        aria-label={`Remove ${id}`}
                        onClick={() => toggleBenchmark(id)}
                      >
                        ×
                      </button>
                    </span>
                  );
                })}
              </div>
            )}
          </div>

          {/* Eval Settings Bar */}
          <div className="eval-settings-bar">
            <div className="eval-settings-group">
              <span className="eval-settings-label">max_tokens</span>
              <div className="wf-chip-row">
                {MAX_TOKENS_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    className={`wf-pill wf-pill-clickable${maxTokens === preset.value ? " wf-pill-model" : ""}`}
                    onClick={() => setMaxTokens(preset.value)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="eval-settings-group">
              <span className="eval-settings-label">reasoning_effort</span>
              <div className="wf-chip-row">
                {(["", "low", "medium", "high", "xhigh"] as const).map((level) => (
                  <button
                    key={level || "auto"}
                    type="button"
                    className={`wf-pill wf-pill-clickable${reasoningEffort === level ? " wf-pill-model" : ""}`}
                    onClick={() => setReasoningEffort(level)}
                  >
                    {level || "Default"}
                  </button>
                ))}
              </div>
            </div>

            <div className="eval-settings-inputs">
              <label className="field">
                <span>k override</span>
                <input
                  aria-label="Samples k override"
                  type="number"
                  min={1}
                  max={256}
                  value={kOverride}
                  onChange={(e) => setKOverride(e.target.value)}
                  placeholder="auto"
                />
              </label>
              <label className="field">
                <span>Temperature</span>
                <input
                  aria-label="Eval temperature override"
                  type="number"
                  min={0}
                  max={5}
                  step="0.05"
                  value={temperature}
                  onChange={(e) => setTemperature(e.target.value)}
                  placeholder="0.6"
                />
              </label>
              <label className="field">
                <span>Concurrency</span>
                <input
                  aria-label="Eval concurrency override"
                  type="number"
                  min={1}
                  max={1024}
                  value={concurrency}
                  onChange={(e) => setConcurrency(e.target.value)}
                  placeholder="32"
                />
              </label>
              <label className="field">
                <span>Few-shot</span>
                <input
                  aria-label="Few-shot count"
                  type="number"
                  min={0}
                  max={100}
                  value={numFewshot}
                  onChange={(e) => setNumFewshot(e.target.value)}
                  placeholder="auto"
                />
              </label>
              <label className="field">
                <span>Item limit</span>
                <input
                  aria-label="Eval item limit"
                  type="number"
                  min={1}
                  value={limitItems}
                  onChange={(e) => setLimitItems(e.target.value)}
                  placeholder="all"
                />
              </label>
            </div>

            {hasAgenticSelected && (
              <div className="eval-harbor-box" data-testid="harbor-agent-settings">
                <div className="eval-harbor-head">
                  <Terminal size={13} aria-hidden="true" />
                  <strong>Harbor Agentic SWE Settings</strong>
                  <span className="wf-pill wf-pill-flow">Auto-enabled for Docker benchmarks</span>
                </div>
                <div className="form-grid form-grid-two">
                  <label className="field">
                    <span>Harbor agent</span>
                    <select
                      aria-label="Harbor agent"
                      value={harborAgent}
                      onChange={(e) => setHarborAgent(e.target.value)}
                    >
                      {HARBOR_AGENTS.map((ag) => (
                        <option key={ag} value={ag}>
                          {ag}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span>claude_max_output_tokens</span>
                    <input
                      aria-label="Claude max output tokens"
                      type="number"
                      min={1}
                      value={claudeMaxOutputTokens}
                      onChange={(e) => setClaudeMaxOutputTokens(e.target.value)}
                      placeholder="64000"
                    />
                  </label>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* STEP 3: Hardware, Tracking & Kick Off */}
        <div className="eval-step-card">
          <div className="eval-step-head">
            <div className="eval-step-title">
              <span className="eval-step-badge">3</span>
              <div>
                <h3>Hardware, Tracking &amp; Kick Off</h3>
                <p>Hardware defaults inherit from your Inference workflow; every eval streams live to eyvan-tracker.</p>
              </div>
            </div>
          </div>

          <div className="form-grid form-grid-two">
            <label className="field">
              <span>Fleet / Hardware shape *</span>
              <select
                aria-label="Evaluation hardware shape"
                value={selectedOfferKey}
                onChange={(e) => {
                  setSelectedOfferKey(e.target.value);
                  setZone("");
                }}
              >
                <option value="">
                  {inheritedHw?.fleet && inheritedHw?.shape
                    ? `Inherit ${inheritedHw.fleet}/${inheritedHw.shape}`
                    : "Choose fleet / hardware shape…"}
                </option>
                {offers.map(([key, pools]) => (
                  <option key={key} value={key}>
                    {key} ({pools.length} {pools.length === 1 ? "zone" : "zones"})
                  </option>
                ))}
              </select>
            </label>

            <div className="wf-dual-input">
              <label className="field">
                <span>Pods</span>
                <input
                  aria-label="Evaluation pods"
                  type="number"
                  min={1}
                  max={256}
                  value={pods}
                  onChange={(e) => setPods(Math.max(1, Number(e.target.value) || 1))}
                />
              </label>
              <label className="field">
                <span>Zone</span>
                <select aria-label="Evaluation zone" value={zone} onChange={(e) => setZone(e.target.value)}>
                  <option value="">Any available zone</option>
                  {availableZones.map((z) => (
                    <option key={z} value={z}>
                      {z}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="field">
              <span>Run name (optional)</span>
              <input
                aria-label="Evaluation run name"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="Auto-generated from model & benchmarks"
              />
            </label>

            <label className="field">
              <span>Link Experiment (optional)</span>
              <select
                aria-label="Link experiment"
                value={experimentId}
                onChange={(e) => setExperimentId(e.target.value)}
              >
                <option value="">None</option>
                {experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Run group (optional)</span>
              <input
                aria-label="Run group"
                value={runGroup}
                onChange={(e) => setRunGroup(e.target.value)}
                placeholder="e.g. qwen3-reasoning-evals"
              />
            </label>

            <label className="field">
              <span>Tags (comma-separated)</span>
              <input
                aria-label="Evaluation tags"
                value={runTags}
                onChange={(e) => setRunTags(e.target.value)}
                placeholder="release-candidate, 262k"
              />
            </label>
          </div>

          <div className="eval-kickoff-footer">
            <div className="eval-save-toggle">
              <label className="wf-inline-check">
                <input type="checkbox" checked={saveAsWorkflow} onChange={(e) => setSaveAsWorkflow(e.target.checked)} />
                <span>Save as reusable Eval Workflow</span>
              </label>
              {saveAsWorkflow && (
                <select
                  aria-label="Saved eval workflow visibility"
                  value={visibility}
                  onChange={(e) => setVisibility(e.target.value as WorkflowVisibility)}
                >
                  <option value="private">private</option>
                  <option value="shared">shared</option>
                  <option value="team">team</option>
                </select>
              )}
            </div>

            <button
              type="button"
              className="button button-primary"
              disabled={!canSubmit || kickingOff || !step1Ready || !step2Ready || !step3Ready}
              onClick={() => void handleKickoff()}
            >
              {kickingOff ? (
                <LoaderCircle size={14} className="spin" aria-hidden="true" />
              ) : (
                <Rocket size={14} aria-hidden="true" />
              )}
              {kickingOff
                ? "Launching Evaluation…"
                : `Kick Off Evaluation (${selectedBenchmarks.length} ${selectedBenchmarks.length === 1 ? "benchmark" : "benchmarks"})`}
            </button>
          </div>

          {kickoffError && (
            <div className="form-error" role="alert">
              <span>{kickoffError}</span>
              <button
                type="button"
                className="icon-button icon-button-small"
                aria-label="Dismiss error"
                onClick={() => setKickoffError(null)}
              >
                <X size={13} />
              </button>
            </div>
          )}

          {lastKickoff && (
            <div className="eval-kickoff-banner" role="status">
              <span>
                <CheckCircle2 size={14} aria-hidden="true" />
                Launched evaluation workload{" "}
                <strong className="mono">
                  {String((lastKickoff.workload as { id?: string }).id ?? "")}
                </strong> covering <strong>{lastKickoff.benchmarks.join(", ")}</strong>.
              </span>
              <div className="wf-card-actions">
                {typeof (lastKickoff.workload as { id?: string }).id === "string" && (
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={() => onOpenWorkload(String((lastKickoff.workload as { id?: string }).id))}
                  >
                    Open Workload
                  </button>
                )}
                {lastKickoff.workflow && (
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={() => onOpenWorkflow(lastKickoff.workflow!.id)}
                  >
                    Open Saved Eval Workflow
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* BOTTOM SECTION: Live Evaluation Metrics & Scoreboard */}
      <section className="panel eval-scoreboard" aria-label="Live Evaluation Metrics Scoreboard">
        <div className="inf-section-head">
          <div>
            <div className="eval-live-title">
              <h3>Live Evaluation Metrics &amp; Scoreboard</h3>
              <span className="wf-pill wf-pill-hook">
                <Activity size={10} aria-hidden="true" />
                Auto-refreshing
              </span>
            </div>
            <p>
              Real-time per-benchmark progress, primary scores, truncation, and throughput streamed from{" "}
              <code>eyvan-tracker</code>.{lastRefreshedAt && ` Updated ${formatDateTime(lastRefreshedAt)}.`}
            </p>
          </div>

          <div className="wf-card-actions">
            {onCompareRuns && selectedCompareIds.length >= 2 && (
              <button
                type="button"
                className="button button-primary button-small"
                onClick={() => onCompareRuns(selectedCompareIds)}
              >
                <GitCompareArrows size={13} aria-hidden="true" />
                Compare Runs ({selectedCompareIds.length})
              </button>
            )}
            <button
              type="button"
              className="button button-secondary button-small"
              onClick={() => fetchEvaluations(undefined, false)}
            >
              <RefreshCw size={12} aria-hidden="true" />
              Refresh
            </button>
          </div>
        </div>

        {evalsError && <ErrorCard error={evalsError} context={{ fallbackTitle: "Unable to load live evaluations" }} />}

        {loadingEvals && evaluations.length === 0 ? (
          <LoadingState label="Loading evaluation runs and live tracker metrics" />
        ) : evaluations.length === 0 ? (
          <div className="wf-empty-wrap">
            <EmptyState
              title="No evaluation runs yet in this project"
              detail="Select an Inference workflow or running endpoint above, attach benchmarks, and click Kick Off Evaluation to watch live scores appear here."
            />
          </div>
        ) : (
          <div className="eval-run-list">
            {evaluations.map((run) => {
              const allBenchIds = [...new Set([...run.benchmarks, ...Object.keys(run.live_metrics)])];
              const expanded = Boolean(expandedRuns[run.workload_id]);
              const canCompare = Boolean(run.tracker_run_id && onCompareRuns);
              const isSelectedForCompare = Boolean(
                run.tracker_run_id && selectedCompareIds.includes(run.tracker_run_id),
              );

              return (
                <article
                  key={run.workload_id}
                  className="eval-run-card"
                  data-testid={`eval-run-card-${run.workload_id}`}
                >
                  <div className="eval-run-top">
                    <div className="eval-run-identity">
                      {canCompare && run.tracker_run_id && (
                        <input
                          type="checkbox"
                          className="eval-compare-check"
                          aria-label={`Select ${run.name} for comparison`}
                          checked={isSelectedForCompare}
                          onChange={() => toggleCompareRun(run.tracker_run_id!)}
                        />
                      )}
                      <div>
                        <div className="wf-card-title-group">
                          <button
                            type="button"
                            className="wf-card-title-btn"
                            onClick={() => onOpenWorkload(run.workload_id)}
                          >
                            {run.name}
                          </button>
                          <StatusBadge value={run.state} tone={workloadStatus(run.state)} chip />
                          {run.tracker_run_status && (
                            <span className="wf-pill wf-pill-hook">tracker: {run.tracker_run_status}</span>
                          )}
                        </div>
                        <div className="wf-card-meta">
                          <span>
                            by <strong>{run.submitted_by}</strong>
                          </span>
                          {run.fleet && run.shape && (
                            <>
                              <span>·</span>
                              <span>
                                {run.fleet}/{run.shape}
                                {run.pods > 1 ? ` × ${run.pods}` : ""}
                              </span>
                            </>
                          )}
                          {run.duration_seconds !== null && (
                            <>
                              <span>·</span>
                              <span>{formatDurationSeconds(run.duration_seconds)}</span>
                            </>
                          )}
                          {run.spend_usd !== null && (
                            <>
                              <span>·</span>
                              <span>{formatSpend(run.spend_usd)}</span>
                            </>
                          )}
                          <span>·</span>
                          <span>{formatDateTime(run.created_at)}</span>
                        </div>
                      </div>
                    </div>

                    <div className="eval-run-links">
                      {run.inference_workflow_id && (
                        <button
                          type="button"
                          className="wf-pill wf-pill-model wf-pill-clickable"
                          onClick={() => onOpenWorkflow(run.inference_workflow_id!)}
                        >
                          <Server size={10} aria-hidden="true" />
                          {run.inference_workflow_name ?? run.inference_workflow_id}
                        </button>
                      )}
                      {run.workflow_id && (
                        <button
                          type="button"
                          className="wf-pill wf-pill-flow wf-pill-clickable"
                          onClick={() => onOpenWorkflow(run.workflow_id!)}
                        >
                          <Layers size={10} aria-hidden="true" />
                          Eval Workflow
                        </button>
                      )}
                      <button
                        type="button"
                        className="button button-secondary button-small"
                        onClick={() => onOpenWorkload(run.workload_id)}
                      >
                        Workload
                        <ExternalLink size={11} aria-hidden="true" />
                      </button>
                      {run.tracker_run_id && onOpenRun && (
                        <button
                          type="button"
                          className="button button-secondary button-small"
                          onClick={() => onOpenRun(run.tracker_run_id!)}
                        >
                          Tracker Run
                          <ExternalLink size={11} aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Per-Benchmark Live Metric Cards */}
                  {allBenchIds.length > 0 && (
                    <div className="eval-metrics-grid">
                      {allBenchIds.map((benchId) => {
                        const spec = benchmarksById.get(benchId);
                        const metrics: EvaluationBenchmarkMetrics = run.live_metrics[benchId] ?? {};
                        const score = asFiniteNumber(metrics.score);
                        const completed = asFiniteNumber(metrics.completed);
                        const total = asFiniteNumber(metrics.total);
                        const pct = progressPercent(metrics, run.state);
                        const majAtK = asFiniteNumber(metrics.maj_at_k);
                        const passAtK = asFiniteNumber(metrics.pass_at_k);
                        const passGivenStop = asFiniteNumber(metrics.pass_given_stop);
                        const truncPct = asFiniteNumber(metrics.trunc_pct);
                        const tokPerS = asFiniteNumber(metrics.tok_per_s) ?? asFiniteNumber(metrics.agg_tok_per_s);
                        const elapsedS = asFiniteNumber(metrics.elapsed_s);
                        const metricLabel = primaryMetricLabel(spec, metrics);

                        return (
                          <div
                            key={benchId}
                            className="eval-metric-card"
                            data-testid={`eval-metric-${run.workload_id}-${benchId}`}
                          >
                            <div className="eval-metric-head">
                              <div>
                                <strong>{spec?.display_name ?? benchId}</strong>
                                <span className="eval-bench-id mono">{benchId}</span>
                              </div>
                              <span className="eval-metric-progress-label mono">
                                {completed !== null && total !== null
                                  ? `${completed} / ${total}`
                                  : pct > 0
                                    ? `${Math.round(pct)}%`
                                    : "pending"}
                              </span>
                            </div>

                            <div className="eval-metric-score-row">
                              <span className="eval-metric-score">{formatScorePct(score)}</span>
                              <span className="eval-metric-score-label">{metricLabel}</span>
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
                              {majAtK !== null && <span className="wf-pill">maj@k {formatPlainPct(majAtK)}</span>}
                              {passAtK !== null && metricLabel !== "pass@k" && (
                                <span className="wf-pill">pass@k {formatPlainPct(passAtK)}</span>
                              )}
                              {passGivenStop !== null && (
                                <span className="wf-pill wf-pill-hook">pass|stop {formatPlainPct(passGivenStop)}</span>
                              )}
                              {truncPct !== null && (
                                <span className={`wf-pill${truncPct > 5 ? " wf-pill-flow" : ""}`}>
                                  trunc {formatPlainPct(truncPct)}
                                </span>
                              )}
                              {tokPerS !== null && (
                                <span className="wf-pill wf-pill-code">{tokPerS.toFixed(1)} tok/s</span>
                              )}
                              {elapsedS !== null && <span className="wf-pill">{formatDurationSeconds(elapsedS)}</span>}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {/* Expandable Live Raw Metrics Drawer */}
                  {Object.keys(run.raw_metrics).length > 0 && (
                    <div className="eval-raw-wrap">
                      <button
                        type="button"
                        className="wf-drawer-toggle"
                        onClick={() => setExpandedRuns((cur) => ({ ...cur, [run.workload_id]: !cur[run.workload_id] }))}
                      >
                        {expanded ? (
                          <ChevronDown size={13} aria-hidden="true" />
                        ) : (
                          <ChevronRight size={13} aria-hidden="true" />
                        )}
                        Live tracker metrics ({Object.keys(run.raw_metrics).length} keys)
                      </button>
                      {expanded && (
                        <div className="eval-raw-grid">
                          {Object.entries(run.raw_metrics)
                            .sort(([a], [b]) => a.localeCompare(b))
                            .map(([k, v]) => (
                              <div key={k} className="eval-raw-row">
                                <span className="mono">{k}</span>
                                <strong className="mono">
                                  {typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(4)) : String(v)}
                                </strong>
                              </div>
                            ))}
                        </div>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
