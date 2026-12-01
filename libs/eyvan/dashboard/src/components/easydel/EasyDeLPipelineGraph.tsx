// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertCircle,
  AlertTriangle,
  Boxes,
  CheckCircle2,
  Code2,
  Cpu,
  Database,
  Flame,
  GitBranch,
  Layers,
  Plus,
  Rocket,
  Sparkles,
} from "lucide-react";
import { useMemo, useState } from "react";

import type {
  EasyDeLRuntimeSpec,
  EasyDeLValidationIssue,
  WorkflowHardwareTemplate,
  WorkflowTrackingTemplate,
} from "../../types";

export type WorkflowNodeId = "code" | "hooks" | "model" | "data" | "train" | "stage2" | "infra";

export interface EasyDeLPipelineGraphProps {
  config: Record<string, unknown>;
  runtime: EasyDeLRuntimeSpec;
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
  secretMounts: Record<string, string>;
  selectedNode: WorkflowNodeId;
  onSelectNode: (node: WorkflowNodeId) => void;
  errors?: EasyDeLValidationIssue[];
  warnings?: EasyDeLValidationIssue[];
  readOnly?: boolean;
  onQuickAddPackage?: () => void;
  onQuickAddHook?: () => void;
  onQuickAddStage?: (kind: "eval" | "serve" | "custom_step") => void;
}

/** Map a validation issue path back to its visual pipeline node. */
export function nodeIdForIssuePath(path: string): WorkflowNodeId {
  const lower = path.toLowerCase();
  if (
    lower.includes("extra_packages") ||
    lower.includes("runtime.repo") ||
    lower.includes("runtime.ref") ||
    lower.includes("install_mode")
  ) {
    return "code";
  }
  if (lower.includes("python_imports") || lower.includes("python_hooks") || lower.includes("hook")) {
    return "hooks";
  }
  if (
    lower.includes("model") ||
    lower.includes("loader") ||
    lower.includes("sharding") ||
    lower.includes("quantization") ||
    lower.includes("base_config")
  ) {
    return "model";
  }
  if (
    lower.includes("mixture") ||
    (lower.includes("environment") && lower.includes("trainer.")) ||
    lower.includes("prime_hub")
  ) {
    return "data";
  }
  if (lower.includes("trainer")) {
    return "train";
  }
  if (lower.includes("esurge") || lower.includes("eval") || lower.includes("serve") || lower.includes("actions")) {
    return "stage2";
  }
  if (
    lower.includes("secret_mount") ||
    lower.includes("environment.") ||
    lower.includes("hardware") ||
    lower.includes("tracking")
  ) {
    return "infra";
  }
  return "train";
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function extractActions(config: Record<string, unknown>): Array<{ name: string; params?: Record<string, unknown> }> {
  const raw = config.actions;
  if (!Array.isArray(raw)) return [];
  const list: Array<{ name: string; params?: Record<string, unknown> }> = [];
  for (const item of raw) {
    if (typeof item === "string") {
      list.push({ name: item });
    } else if (item && typeof item === "object" && !Array.isArray(item)) {
      const entries = Object.entries(item as Record<string, unknown>);
      if (entries.length > 0) {
        const [name, params] = entries[0];
        list.push({ name, params: asRecord(params) });
      }
    }
  }
  return list;
}

function shortRef(ref: string | null | undefined, resolved?: string | null): string {
  if (resolved) return `@${resolved.slice(0, 7)}`;
  if (!ref) return "@main";
  return ref.length > 14 ? `@${ref.slice(0, 10)}…` : `@${ref}`;
}

function formatAxisDims(dims: unknown): string {
  if (!Array.isArray(dims) || dims.length === 0) return "auto mesh";
  const names = ["pp", "dp", "fsdp", "ep", "tp", "sp"];
  const parts = dims
    .slice(0, 6)
    .map((val, idx) => `${names[idx]}${val}`)
    .filter((entry) => !entry.endsWith("1"));
  return parts.length > 0 ? parts.join(" · ") : "1× single";
}

interface NodeLayout {
  id: WorkflowNodeId;
  x: number;
  y: number;
  w: number;
  h: number;
}

// Clean, spacious 4-column coordinates inside a 1080×410 SVG/CSS coordinate system.
const CANVAS_W = 1080;
const CANVAS_H = 406;
const NODE_W = 232;
const NODE_H = 152;

const LAYOUTS: Record<WorkflowNodeId, NodeLayout> = {
  code: { id: "code", x: 18, y: 26, w: NODE_W, h: NODE_H },
  hooks: { id: "hooks", x: 18, y: 224, w: NODE_W, h: NODE_H },
  model: { id: "model", x: 288, y: 26, w: NODE_W, h: NODE_H },
  data: { id: "data", x: 288, y: 224, w: NODE_W, h: NODE_H },
  train: { id: "train", x: 558, y: 26, w: NODE_W, h: NODE_H },
  stage2: { id: "stage2", x: 558, y: 224, w: NODE_W, h: NODE_H },
  infra: { id: "infra", x: 828, y: 125, w: NODE_W, h: NODE_H },
};

interface GraphEdge {
  id: string;
  from: WorkflowNodeId;
  to: WorkflowNodeId;
  kind: "code" | "hook" | "model" | "flow";
  label: string;
}

function bezierPath(from: NodeLayout, to: NodeLayout): { d: string; midX: number; midY: number } {
  const sameColumn = from.x === to.x;
  if (sameColumn) {
    const x1 = from.x + from.w / 2;
    const y1 = from.y + from.h;
    const x2 = to.x + to.w / 2;
    const y2 = to.y;
    const cy = (y1 + y2) / 2;
    return {
      d: `M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${y2}`,
      midX: x1,
      midY: cy,
    };
  }
  const x1 = from.x + from.w;
  const y1 = from.y + from.h / 2;
  const x2 = to.x;
  const y2 = to.y + to.h / 2;
  const dx = Math.max(40, (x2 - x1) * 0.48);
  return {
    d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
    midX: (x1 + x2) / 2,
    midY: (y1 + y2) / 2 - 7,
  };
}

export function EasyDeLPipelineGraph({
  config,
  runtime,
  hardware,
  tracking,
  secretMounts,
  selectedNode,
  onSelectNode,
  errors = [],
  warnings = [],
  readOnly = false,
  onQuickAddPackage,
  onQuickAddHook,
  onQuickAddStage,
}: EasyDeLPipelineGraphProps) {
  const [stageMenuOpen, setStageMenuOpen] = useState(false);

  const model = asRecord(config.model);
  const loader = asRecord(config.loader);
  const sharding = asRecord(config.sharding);
  const quant = asRecord(config.quantization);
  const mixture = asRecord(config.mixture);
  const trainer = asRecord(config.trainer);
  const esurge = asRecord(config.esurge);
  const actions = useMemo(() => extractActions(config), [config]);

  const hasTrain = actions.some((a) => a.name === "train") || Object.keys(trainer).length > 0;
  const evalAction = actions.find((a) => a.name === "eval");
  const serveAction = actions.find((a) => a.name === "serve" || a.name === "serve_replica");
  const customStepHooks = runtime.python_hooks.filter((h) => h.enabled && h.target === "custom_step");
  const hasStage2 = Boolean(evalAction || serveAction || customStepHooks.length > 0);

  const auxRoles = (["reference_model", "reward_model", "teacher_model", "target_model"] as const)
    .filter((key) => Boolean(asRecord(config[key]).name_or_path))
    .map((key) => key.replace("_model", ""));

  const enabledHooks = runtime.python_hooks.filter((h) => h.enabled);
  const optHook = enabledHooks.find((h) => h.target === "register_optimizer");
  const rewardHooks = enabledHooks.filter((h) => h.target === "reward_func" || h.target === "env_factory");

  const healthByNode = useMemo(() => {
    const map: Record<WorkflowNodeId, { errors: number; warnings: number }> = {
      code: { errors: 0, warnings: 0 },
      hooks: { errors: 0, warnings: 0 },
      model: { errors: 0, warnings: 0 },
      data: { errors: 0, warnings: 0 },
      train: { errors: 0, warnings: 0 },
      stage2: { errors: 0, warnings: 0 },
      infra: { errors: 0, warnings: 0 },
    };
    for (const err of errors) map[nodeIdForIssuePath(err.path)].errors += 1;
    for (const warn of warnings) map[nodeIdForIssuePath(warn.path)].warnings += 1;
    return map;
  }, [errors, warnings]);

  const edges = useMemo<GraphEdge[]>(() => {
    const primaryStage: WorkflowNodeId = hasTrain ? "train" : "stage2";
    const list: GraphEdge[] = [
      { id: "code-hooks", from: "code", to: "hooks", kind: "code", label: "installs" },
      { id: "code-stage", from: "code", to: primaryStage, kind: "code", label: "runtime" },
      { id: "model-stage", from: "model", to: primaryStage, kind: "model", label: "weights + mesh" },
    ];
    if (runtime.python_imports.length > 0 || enabledHooks.length > 0) {
      list.push({
        id: "hooks-stage",
        from: "hooks",
        to: primaryStage,
        kind: "hook",
        label: optHook ? "opt + hooks" : "binds fn",
      });
    }
    if (hasTrain) {
      list.push({ id: "data-train", from: "data", to: "train", kind: "hook", label: "batches / env" });
    }
    if (hasTrain && hasStage2) {
      list.push({ id: "train-stage2", from: "train", to: "stage2", kind: "flow", label: "checkpoint" });
      list.push({ id: "stage2-infra", from: "stage2", to: "infra", kind: "flow", label: "metrics" });
    } else if (hasTrain) {
      list.push({ id: "train-infra", from: "train", to: "infra", kind: "flow", label: "telemetry" });
    } else {
      list.push({ id: "stage2-infra", from: "stage2", to: "infra", kind: "flow", label: "serve / eval" });
    }
    return list;
  }, [enabledHooks.length, hasStage2, hasTrain, optHook, runtime.python_imports.length]);

  const informs = Array.isArray(mixture.informs) ? mixture.informs : [];
  const firstInform = asRecord(informs[0]);
  const trainerType = String(trainer.trainer_type ?? (hasTrain ? "sft" : "—"));
  const optimizerName = String(trainer.optimizer ?? (optHook ? optHook.label : "adamw"));
  const isCustomOpt =
    Boolean(optHook || runtime.python_imports.length > 0) &&
    !["adamw", "lion", "rmsprop", "adafactor", "muon"].includes(optimizerName.toLowerCase());

  const renderHealth = (id: WorkflowNodeId) => {
    const h = healthByNode[id];
    if (h.errors > 0) {
      return (
        <span className="wf-node-health wf-health-error" title={`${h.errors} error(s)`}>
          <AlertCircle size={12} aria-hidden="true" />
          {h.errors}
        </span>
      );
    }
    if (h.warnings > 0) {
      return (
        <span className="wf-node-health wf-health-warn" title={`${h.warnings} warning(s)`}>
          <AlertTriangle size={12} aria-hidden="true" />
          {h.warnings}
        </span>
      );
    }
    return (
      <span className="wf-node-health wf-health-ok" title="Ready">
        <CheckCircle2 size={12} aria-hidden="true" />
      </span>
    );
  };

  const nodeCards: Array<{
    id: WorkflowNodeId;
    eyebrow: string;
    title: string;
    icon: typeof Code2;
    accentClass: string;
    inactive?: boolean;
    lines: Array<{ label?: string; text: string; highlight?: "code" | "hook" | "model" | "flow" }>;
    footerTag?: string;
  }> = [
    {
      id: "code",
      eyebrow: "Code & Libraries",
      title:
        runtime.install_mode === "preinstalled"
          ? "Preinstalled env"
          : `EasyDeL ${shortRef(runtime.ref, runtime.resolved_commit)}`,
      icon: GitBranch,
      accentClass: "wf-node-code",
      lines: [
        { text: runtime.repo || "erfanzar/EasyDeL" },
        ...(runtime.extra_packages.length > 0
          ? runtime.extra_packages.slice(0, 2).map((pkg) => ({
              text:
                pkg.kind === "git"
                  ? `+ ${pkg.label || pkg.repo} ${shortRef(pkg.ref, pkg.resolved_commit)}`
                  : `+ ${pkg.package_spec || pkg.label}`,
              highlight: "code" as const,
            }))
          : [{ text: "No custom repos yet — click to add" }]),
      ],
      footerTag:
        runtime.extra_packages.length > 2
          ? `+${runtime.extra_packages.length - 2} more libraries`
          : runtime.extra_packages.length > 0
            ? `${runtime.extra_packages.length} extra ${runtime.extra_packages.length === 1 ? "library" : "libraries"}`
            : runtime.pin_ref
              ? "commit-pinned"
              : "floating ref",
    },
    {
      id: "hooks",
      eyebrow: "Imports & Python Hooks",
      title:
        enabledHooks.length > 0
          ? `${enabledHooks.length} Python ${enabledHooks.length === 1 ? "hook" : "hooks"}`
          : runtime.python_imports.length > 0
            ? `${runtime.python_imports.length} auto-import${runtime.python_imports.length === 1 ? "" : "s"}`
            : "Standard eLarge",
      icon: Code2,
      accentClass: "wf-node-hook",
      lines: [
        ...runtime.python_imports.slice(0, 1).map((mod) => ({
          label: "import",
          text: mod,
          highlight: "hook" as const,
        })),
        ...enabledHooks.slice(0, 2).map((hook) => {
          const inputSummary = Object.entries(hook.inputs)
            .slice(0, 2)
            .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
            .join(", ");
          return {
            label: hook.target.replace("_", " "),
            text: `${hook.label}${inputSummary ? ` (${inputSummary})` : ""}`,
            highlight: "hook" as const,
          };
        }),
        ...(runtime.python_imports.length === 0 && enabledHooks.length === 0
          ? [{ text: "Add custom optimizer, reward fn, or step" }]
          : []),
      ],
      footerTag:
        runtime.python_imports.length > 0 || enabledHooks.length > 0
          ? "emits run_easydel_workflow.py"
          : "direct elarge CLI",
    },
    {
      id: "model",
      eyebrow: "Model & Sharding",
      title: String(model.name_or_path ?? "Unset model"),
      icon: Boxes,
      accentClass: "wf-node-model",
      lines: [
        {
          text: `${String(loader.dtype ?? "bf16")} · ${formatAxisDims(sharding.axis_dims)}`,
          highlight: "model",
        },
        {
          text:
            auxRoles.length > 0
              ? `Aux roles: ${auxRoles.join(", ")}`
              : Object.keys(quant).length > 0
                ? "Quantization configured"
                : String(model.task ?? "causal-language-model"),
        },
      ],
      footerTag: String(asRecord(asRecord(config.base_config).values).attn_mechanism ?? "attn: auto"),
    },
    {
      id: "data",
      eyebrow: "Data & Environments",
      title:
        informs.length > 0
          ? String(firstInform.data_files ?? firstInform.type ?? "Dataset mixture")
          : trainer.environment
            ? `Env: ${String(trainer.environment)}`
            : rewardHooks.length > 0
              ? `Hook: ${rewardHooks[0].label}`
              : "No dataset attached",
      icon: Database,
      accentClass: "wf-node-hook",
      inactive: !hasTrain,
      lines: [
        {
          text:
            informs.length > 0
              ? `${informs.length} source${informs.length === 1 ? "" : "s"}${mixture.pack_tokens ? " · packed" : ""}`
              : hasTrain
                ? "Configure mixture or RL environment"
                : "Not used for eval/serve-only runs",
        },
        ...(trainer.environment || trainer.prime_hub_envs
          ? [
              {
                text: `RL env: ${String(trainer.environment ?? "PrimeHub")}${trainer.max_turns ? ` · ${String(trainer.max_turns)} turns` : ""}`,
                highlight: "hook" as const,
              },
            ]
          : rewardHooks.length > 0
            ? [{ text: `Bound ${rewardHooks.map((h) => h.target).join(", ")}`, highlight: "hook" as const }]
            : []),
      ],
      footerTag: trainer.environment_backend
        ? `backend: ${String(trainer.environment_backend)}`
        : informs.length > 0
          ? String(firstInform.split ?? "train")
          : undefined,
    },
    {
      id: "train",
      eyebrow: "Stage 1 · Train / ORL",
      title: hasTrain
        ? trainer.base_trainer_type
          ? `${trainerType} (${String(trainer.base_trainer_type)})`
          : trainerType.toUpperCase()
        : "Skipped (No train stage)",
      icon: Flame,
      accentClass: "wf-node-flow",
      inactive: !hasTrain,
      lines: hasTrain
        ? [
            {
              text: `opt: ${optimizerName}${isCustomOpt || optHook ? " (custom)" : ""} · lr ${String(trainer.learning_rate ?? "auto")}`,
              highlight: optHook ? "hook" : "flow",
            },
            {
              text: `batch ${String(trainer.total_batch_size ?? 32)} · seq ${String(trainer.max_length ?? trainer.max_completion_length ?? 4096)}${trainer.esurge_importance_sampling_mode ? ` · ${String(trainer.esurge_importance_sampling_mode)}` : ""}`,
            },
          ]
        : [{ text: "Click to add a training stage" }],
      footerTag: hasTrain ? `save: ${String(trainer.save_directory ?? "EasyDeL-Checkpoints")}` : undefined,
    },
    {
      id: "stage2",
      eyebrow: "Stage 2 · Eval / Serve / Step",
      title: serveAction
        ? "eSurge OpenAI Server"
        : evalAction
          ? "Benchmark Eval"
          : customStepHooks.length > 0
            ? customStepHooks[0].label
            : "Optional Post-Stage",
      icon: Rocket,
      accentClass: "wf-node-flow",
      inactive: !hasStage2,
      lines: [
        ...(serveAction
          ? [
              {
                text: `port ${String(serveAction.params?.port ?? 11556)} · max_seqs ${String(asRecord(esurge.runtime).max_num_seqs ?? 128)}`,
                highlight: "flow" as const,
              },
            ]
          : []),
        ...(evalAction
          ? [
              {
                text: `tasks: ${Array.isArray(evalAction.params?.tasks) ? (evalAction.params?.tasks as string[]).join(", ") : "gsm8k"}`,
                highlight: "flow" as const,
              },
            ]
          : []),
        ...(customStepHooks.length > 0
          ? [
              {
                text: `custom step: ${customStepHooks.map((h) => h.entrypoint).join(", ")}`,
                highlight: "hook" as const,
              },
            ]
          : []),
        ...(!hasStage2 ? [{ text: "Add eval, eSurge serve, or custom Python step" }] : []),
      ],
      footerTag: hasStage2
        ? `${actions.length} pipeline action${actions.length === 1 ? "" : "s"}`
        : "click + Add Stage",
    },
    {
      id: "infra",
      eyebrow: "Hardware & Telemetry",
      title: hardware.fleet && hardware.shape ? `${hardware.fleet}/${hardware.shape}` : "Choose hardware",
      icon: Cpu,
      accentClass: "wf-node-infra",
      lines: [
        {
          text: `${hardware.pods} pod${hardware.pods === 1 ? "" : "s"} · ${hardware.priority_band}${hardware.zone ? ` · ${hardware.zone}` : ""}`,
        },
        {
          text: `${tracking.auto_link_eyvan_track ? "Eyvan Runs linked" : "Tracking off"} · ${Object.keys(secretMounts).length} secret mount${Object.keys(secretMounts).length === 1 ? "" : "s"}`,
        },
      ],
      footerTag: hardware.checkpointable
        ? "spot checkpointing on"
        : `${Math.round(hardware.estimated_duration_seconds / 3600)}h est.`,
    },
  ];

  return (
    <div className="wf-graph-shell" data-testid="easydel-pipeline-graph">
      <div className="wf-graph-toolbar">
        <div className="wf-graph-legend" aria-label="Graph connector legend">
          <span className="wf-legend-item">
            <span className="wf-legend-swatch wf-swatch-code" /> Code &amp; repos
          </span>
          <span className="wf-legend-item">
            <span className="wf-legend-swatch wf-swatch-hook" /> Imports, hooks &amp; data
          </span>
          <span className="wf-legend-item">
            <span className="wf-legend-swatch wf-swatch-model" /> Model &amp; mesh
          </span>
          <span className="wf-legend-item">
            <span className="wf-legend-swatch wf-swatch-flow" /> Stage flow
          </span>
        </div>

        {!readOnly && (
          <div className="wf-graph-quick-actions">
            {onQuickAddPackage && (
              <button type="button" className="button button-secondary wf-quick-btn" onClick={onQuickAddPackage}>
                <Plus size={13} aria-hidden="true" />
                Add Repo / Library
              </button>
            )}
            {onQuickAddHook && (
              <button type="button" className="button button-secondary wf-quick-btn" onClick={onQuickAddHook}>
                <Sparkles size={13} aria-hidden="true" />
                Add Python Import or Function
              </button>
            )}
            {onQuickAddStage && (
              <div className="wf-stage-menu-wrap">
                <button
                  type="button"
                  className="button button-secondary wf-quick-btn"
                  aria-expanded={stageMenuOpen}
                  onClick={() => setStageMenuOpen((open) => !open)}
                >
                  <Layers size={13} aria-hidden="true" />
                  Add Stage
                </button>
                {stageMenuOpen && (
                  <div className="wf-stage-popover" role="menu">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setStageMenuOpen(false);
                        onQuickAddStage("eval");
                      }}
                    >
                      Benchmark Eval (lm-eval)
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setStageMenuOpen(false);
                        onQuickAddStage("serve");
                      }}
                    >
                      eSurge OpenAI Server
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setStageMenuOpen(false);
                        onQuickAddStage("custom_step");
                      }}
                    >
                      Custom Python Step Hook
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="wf-graph-scroll">
        <div className="wf-graph-canvas" style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}>
          <svg
            className="wf-graph-edges"
            viewBox={`0 0 ${CANVAS_W} ${CANVAS_H}`}
            width={CANVAS_W}
            height={CANVAS_H}
            aria-hidden="true"
          >
            <defs>
              {(["code", "hook", "model", "flow"] as const).map((kind) => (
                <marker
                  key={kind}
                  id={`wf-arrow-${kind}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" className={`wf-marker-${kind}`} />
                </marker>
              ))}
            </defs>
            {edges.map((edge) => {
              const fromLayout = LAYOUTS[edge.from];
              const toLayout = LAYOUTS[edge.to];
              const { d, midX, midY } = bezierPath(fromLayout, toLayout);
              const connected = edge.from === selectedNode || edge.to === selectedNode;
              return (
                <g key={edge.id} className={`wf-edge wf-edge-${edge.kind}${connected ? " wf-edge-active" : ""}`}>
                  <path d={d} fill="none" markerEnd={`url(#wf-arrow-${edge.kind})`} />
                  <text x={midX} y={midY} textAnchor="middle" className="wf-edge-label">
                    {edge.label}
                  </text>
                </g>
              );
            })}
          </svg>

          {nodeCards.map((node) => {
            const box = LAYOUTS[node.id];
            const Icon = node.icon;
            const isSelected = selectedNode === node.id;
            return (
              <button
                key={node.id}
                type="button"
                data-testid={`wf-node-${node.id}`}
                aria-pressed={isSelected}
                className={`wf-node-card ${node.accentClass}${isSelected ? " wf-node-selected" : ""}${node.inactive ? " wf-node-inactive" : ""}`}
                style={{
                  left: `${box.x}px`,
                  top: `${box.y}px`,
                  width: `${box.w}px`,
                  height: `${box.h}px`,
                }}
                onClick={() => onSelectNode(node.id)}
              >
                <div className="wf-node-top">
                  <span className="wf-node-eyebrow">
                    <Icon size={12} aria-hidden="true" />
                    {node.eyebrow}
                  </span>
                  {renderHealth(node.id)}
                </div>
                <strong className="wf-node-title" title={node.title}>
                  {node.title}
                </strong>
                <div className="wf-node-lines">
                  {node.lines.slice(0, 2).map((line, i) => (
                    <span
                      key={i}
                      className={`wf-node-line${line.highlight ? ` wf-line-${line.highlight}` : ""}`}
                      title={line.text}
                    >
                      {line.label && <em>{line.label}: </em>}
                      {line.text}
                    </span>
                  ))}
                </div>
                {node.footerTag && <span className="wf-node-footer">{node.footerTag}</span>}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
