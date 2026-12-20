// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, AlertTriangle, CheckCircle2, Layers, Plus, Sparkles } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import type * as T from "../../types";
import * as U from "../ui";
import { asObj, NODE_ICONS, plural, rows } from "./inspectorFields";

export type WorkflowNodeId = "code" | "hooks" | "model" | "data" | "train" | "stage2" | "infra";

export interface EasyDeLPipelineGraphProps {
  config: Record<string, unknown>;
  runtime: T.EasyDeLRuntimeSpec;
  hardware: T.WorkflowHardwareTemplate;
  tracking: T.WorkflowTrackingTemplate;
  secretMounts: Record<string, string>;
  selectedNode: WorkflowNodeId;
  onSelectNode: (node: WorkflowNodeId) => void;
  errors?: T.EasyDeLValidationIssue[];
  warnings?: T.EasyDeLValidationIssue[];
  readOnly?: boolean;
  onQuickAddPackage?: () => void;
  onQuickAddHook?: () => void;
  onQuickAddStage?: (kind: "eval" | "serve" | "custom_step") => void;
}

const ISSUE_RULES = rows(`code|extra_packages,runtime.repo,runtime.ref,install_mode
hooks|python_imports,python_hooks,hook
model|model,loader,sharding,quantization,base_config
data|mixture,prime_hub
train|trainer
stage2|esurge,eval,serve,actions
infra|secret_mount,environment.,hardware,tracking`).map(([id, k]) => [id as WorkflowNodeId, k.split(",")] as const);

/** Map a validation issue path back to its visual pipeline node. */
export function nodeIdForIssuePath(path: string): WorkflowNodeId {
  const s = path.toLowerCase();
  if (s.includes("environment") && s.includes("trainer.")) return "data";
  return ISSUE_RULES.find(([, keys]) => keys.some((k) => s.includes(k)))?.[0] ?? "train";
}

const AXES = ["pp", "dp", "fsdp", "ep", "tp", "sp"];
const shortRef = (ref?: string | null, res?: string | null) =>
  res ? `@${res.slice(0, 7)}` : !ref ? "@main" : ref.length > 14 ? `@${ref.slice(0, 10)}…` : `@${ref}`;
const sv = (v: unknown, fb = "") => String(v ?? fb);

function formatAxisDims(dims: unknown) {
  if (!Array.isArray(dims) || !dims.length) return "Auto";
  const parts = dims.slice(0, 6).flatMap((v, i) => (String(v).endsWith("1") ? [] : [`${AXES[i]}=${v}`]));
  return parts.length ? parts.join(", ") : "Single device";
}

/**
 * id | sentence-case title | edge colour family. Placement lives in CSS
 * (grid-template-areas on .wf-graph-canvas, keyed by data-node), so nodes size
 * to their content and edges are drawn from the measured node boxes.
 */
const NODES = rows(`code|Code and libraries|wf-node-code
hooks|Imports and hooks|wf-node-hook
model|Model and sharding|wf-node-model
data|Data and environments|wf-node-hook
train|Training|wf-node-flow
stage2|Evaluation and serving|wf-node-flow
infra|Hardware and tracking|wf-node-infra`).map(([id, title, acc]) => [id as WorkflowNodeId, title, acc] as const);
const LEGEND = [
  ["code", "Dashed cyan: code and installed repos"],
  ["hook", "Green: imports, hooks and data"],
  ["model", "Violet: model weights and mesh"],
  ["flow", "Amber: stage order"],
] as const;
const STAGE_MENU = [
  ["eval", "Benchmark eval (lm-eval)"],
  ["serve", "eSurge OpenAI server"],
  ["custom_step", "Custom Python step"],
] as const;
const EDGE_KINDS = ["code", "hook", "model", "flow"] as const;
const MARKER_ATTRS = { viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6 };

type EdgeKind = (typeof EDGE_KINDS)[number];
type EdgeRow = [string, WorkflowNodeId, WorkflowNodeId, EdgeKind, string];
type NodeRow = (typeof NODES)[number];
/** A node's box in canvas pixels, measured from the DOM. */
type Box = { x: number; y: number; w: number; h: number };
type CanvasLayout = { w: number; h: number; boxes: Partial<Record<WorkflowNodeId, Box>> };
/** A label/value pair shown on a node; `hl` tints the value with the edge colour it feeds. */
type Fact = [label: string, value: string, hl?: EdgeKind];
type CardData = { facts: Fact[]; empty?: string; inactive?: boolean };

/**
 * Bezier between two measured boxes: bottom to top when the target sits below the source (labelled when
 * they share a column), otherwise right edge to left edge.
 */
function bezierPath(a: Box, b: Box) {
  if (b.y >= a.y + a.h - 1) {
    const x1 = a.x + a.w / 2;
    const x2 = x1 >= b.x && x1 <= b.x + b.w ? x1 : b.x + b.w / 2;
    const y1 = a.y + a.h;
    const cy = (y1 + b.y) / 2;
    return {
      d: `M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${b.y}`,
      midX: x1,
      midY: cy + 4,
      vertical: Math.abs(a.x - b.x) < 1 && Math.abs(a.w - b.w) < 1,
    };
  }
  const x1 = a.x + a.w;
  const y1 = a.y + a.h / 2;
  const y2 = b.y + b.h / 2;
  const dx = Math.max(24, (b.x - x1) * 0.48);
  return {
    d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${b.x - dx} ${y2}, ${b.x} ${y2}`,
    midX: (x1 + b.x) / 2,
    midY: (y1 + y2) / 2 - 7,
    vertical: false,
  };
}

/** Measures node boxes relative to the canvas and re-measures whenever the canvas or a node resizes. */
function useCanvasLayout() {
  const ref = useRef<HTMLDivElement>(null);
  const [layout, setLayout] = useState<CanvasLayout | null>(null);
  useLayoutEffect(() => {
    const canvas = ref.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const nodes = Array.from(canvas.querySelectorAll<HTMLElement>("[data-node]"));
    const measure = () => {
      const boxes: CanvasLayout["boxes"] = {};
      for (const el of nodes)
        boxes[el.dataset.node as WorkflowNodeId] = {
          x: el.offsetLeft,
          y: el.offsetTop,
          w: el.offsetWidth,
          h: el.offsetHeight,
        };
      const next = { w: canvas.clientWidth, h: canvas.clientHeight, boxes };
      setLayout((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next));
    };
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    for (const el of nodes) observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, layout] as const;
}

function buildGraphModel(p: EasyDeLPipelineGraphProps) {
  const { config: cfg, runtime: rt, hardware: hw, tracking, secretMounts } = p;
  const actions = (Array.isArray(cfg.actions) ? cfg.actions : []).flatMap((it) => {
    if (typeof it === "string") return [{ name: it, params: undefined as Record<string, unknown> | undefined }];
    const first = Object.entries(asObj(it))[0];
    return first ? [{ name: first[0], params: asObj(first[1]) }] : [];
  });
  const [model, loader, sharding, quant, mixture, tr, esurge] =
    "model,loader,sharding,quantization,mixture,trainer,esurge".split(",").map((k) => asObj(cfg[k]));
  const evalAct = actions.find((a) => a.name === "eval");
  const serveAct = actions.find((a) => a.name === "serve" || a.name === "serve_replica");
  const hooks = rt.python_hooks.filter((h) => h.enabled);
  const customSteps = hooks.filter((h) => h.target === "custom_step");
  const optHook = hooks.find((h) => h.target === "register_optimizer");
  const rewardHooks = hooks.filter((h) => h.target === "reward_func" || h.target === "env_factory");
  const hasTrain = actions.some((a) => a.name === "train") || Object.keys(tr).length > 0;
  const hasStage2 = Boolean(evalAct || serveAct || customSteps.length);
  const pkgs = rt.extra_packages;
  const imps = rt.python_imports;
  const primary: WorkflowNodeId = hasTrain ? "train" : "stage2";

  const edgeRows: EdgeRow[] = [
    ["code-hooks", "code", "hooks", "code", "installs"],
    ["code-stage", "code", primary, "code", "runtime"],
    ["model-stage", "model", primary, "model", "weights and mesh"],
  ];
  if (imps.length || hooks.length)
    edgeRows.push(["hooks-stage", "hooks", primary, "hook", optHook ? "optimizer and hooks" : "binds functions"]);
  if (hasTrain) edgeRows.push(["data-train", "data", "train", "hook", "batches"]);
  if (hasTrain && hasStage2)
    edgeRows.push(
      ["train-stage2", "train", "stage2", "flow", "checkpoint"],
      ["stage2-infra", "stage2", "infra", "flow", "metrics"],
    );
  else
    edgeRows.push(
      hasTrain
        ? ["train-infra", "train", "infra", "flow", "telemetry"]
        : ["stage2-infra", "stage2", "infra", "flow", "serve or eval"],
    );
  const edges = edgeRows.map(([id, from, to, kind, label]) => ({ id, from, to, kind, label }));

  const informs = Array.isArray(mixture.informs) ? mixture.informs : [];
  const inf0 = asObj(informs[0]);
  const tType = sv(tr.trainer_type, "sft");
  const optName = sv(tr.optimizer, optHook ? optHook.label : "adamw");
  const customOpt =
    Boolean(optHook || imps.length) &&
    !["adamw", "lion", "rmsprop", "adafactor", "muon"].includes(optName.toLowerCase());
  const more = (n: number) => (n > 0 ? `, +${n} more` : "");

  const pText = (x: T.WorkflowPackageSpec) =>
    x.kind === "git" ? `${x.label || x.repo} ${shortRef(x.ref, x.resolved_commit)}` : (x.package_spec ?? x.label);
  const hookText = (h: T.WorkflowCallableHook) => {
    const inp = Object.entries(h.inputs)
      .slice(0, 2)
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
    return `${h.label}${inp ? ` (${inp})` : ""}`;
  };

  const cards: Record<WorkflowNodeId, CardData> = {
    code: {
      facts: [
        ["EasyDeL", rt.install_mode === "preinstalled" ? "Preinstalled" : shortRef(rt.ref, rt.resolved_commit)],
        ["Repo", rt.repo || "erfanzar/EasyDeL"],
        [
          "Libraries",
          pkgs.length ? `${pText(pkgs[0])}${more(pkgs.length - 1)}` : "None",
          pkgs.length ? "code" : undefined,
        ],
        ["Ref", rt.pin_ref ? "Pinned on save" : "Floating"],
      ],
    },
    hooks: {
      facts: [
        ["Imports", imps.length ? `${imps[0]}${more(imps.length - 1)}` : "None", imps.length ? "hook" : undefined],
        [
          "Hooks",
          hooks.length ? `${hookText(hooks[0])}${more(hooks.length - 1)}` : "None",
          hooks.length ? "hook" : undefined,
        ],
        ["Launcher", imps.length || hooks.length ? "run_easydel_workflow.py" : "elarge CLI"],
      ],
    },
    model: {
      facts: [
        ["Model", sv(model.name_or_path, "Not set"), "model"],
        ["Dtype", sv(loader.dtype, "bf16")],
        ["Mesh", formatAxisDims(sharding.axis_dims)],
        ["Attention", sv(asObj(asObj(cfg.base_config).values).attn_mechanism, "Auto")],
        ...(quant.apply_quantization || quant.method || quant.model || quant.kv_cache || quant.training
          ? ([["Quantization", "Requested", "model"]] as Fact[])
          : []),
      ],
    },
    data: {
      inactive: !hasTrain,
      empty: hasTrain ? "No dataset yet. Select to add one." : "Not used by eval or serve runs.",
      facts: [
        ...(informs.length
          ? ([
              ["Dataset", sv(inf0.data_files ?? inf0.type, "Mixture")],
              ["Sources", `${informs.length}${mixture.pack_tokens ? ", packed" : ""}`],
            ] as Fact[])
          : []),
        ...(tr.environment || tr.prime_hub_envs
          ? ([
              [
                "Environment",
                `${sv(tr.environment, "PrimeHub")}${tr.max_turns ? `, ${sv(tr.max_turns)} turns` : ""}`,
                "hook",
              ],
            ] as Fact[])
          : rewardHooks.length
            ? ([["Bound", rewardHooks.map((h) => h.label).join(", "), "hook"]] as Fact[])
            : []),
      ],
    },
    train: {
      inactive: !hasTrain,
      empty: "No training stage. Select to add one.",
      facts: hasTrain
        ? [
            ["Trainer", tr.base_trainer_type ? `${tType} (${sv(tr.base_trainer_type)})` : tType, "flow"],
            ["Optimizer", `${optName}${customOpt || optHook ? " (custom)" : ""}`, optHook ? "hook" : undefined],
            ["Learning rate", sv(tr.learning_rate, "Auto")],
            ["Batch size", sv(tr.total_batch_size, "32")],
          ]
        : [],
    },
    stage2: {
      inactive: !hasStage2,
      empty: "Optional. Add an eval, a server or a custom step.",
      facts: [
        ...(serveAct
          ? ([
              ["Serve port", sv(serveAct.params?.port, "11556"), "flow"],
              ["Max sequences", sv(asObj(esurge.runtime).max_num_seqs, "128")],
            ] as Fact[])
          : []),
        ...(evalAct
          ? ([
              ["Eval tasks", Array.isArray(evalAct.params?.tasks) ? evalAct.params.tasks.join(", ") : "gsm8k", "flow"],
            ] as Fact[])
          : []),
        ...(customSteps.length
          ? ([["Custom step", customSteps.map((h) => h.entrypoint).join(", "), "hook"]] as Fact[])
          : []),
      ],
    },
    infra: {
      facts: [
        ["Hardware", hw.fleet && hw.shape ? `${hw.fleet}/${hw.shape}` : "Not chosen"],
        ["Pods", String(hw.pods)],
        ["Priority", hw.priority_band],
        [
          "Tracking",
          `${tracking.auto_link_eyvan_track ? "Linked" : "Off"}, ${plural(Object.keys(secretMounts).length, "secret")}`,
        ],
      ],
    },
  };
  return { cards, edges };
}

function renderNode(node: NodeRow, data: CardData, health: [number, number], selected: boolean, onSelect: () => void) {
  const [id, title, accent] = node;
  const [e, w] = health;
  const Icon = NODE_ICONS[id];
  const [hCls, hText, HIcon, hCount] = e
    ? ["error", plural(e, "error"), AlertCircle, e]
    : w
      ? ["warn", plural(w, "warning"), AlertTriangle, w]
      : ["ok", "Ready", CheckCircle2, null];
  const className = U.cx("wf-node-card", accent, selected && "wf-node-selected", data.inactive && "wf-node-inactive");
  const bp = {
    "data-testid": `wf-node-${id}`,
    "data-node": id,
    "aria-pressed": selected,
    className,
    onClick: onSelect,
  };
  return (
    <button key={id} type="button" {...bp}>
      <span className="wf-node-head">
        <Icon size={14} aria-hidden="true" className="wf-node-icon" />
        <strong className="wf-node-title">{title}</strong>
        <span className={`wf-node-health wf-health-${hCls}`} title={hText}>
          <HIcon size={13} aria-hidden="true" />
          {hCount}
          <span className="sr-only">{hText}</span>
        </span>
      </span>
      {data.facts.length ? (
        <span className="wf-node-facts">
          {data.facts.slice(0, 5).map(([label, value, hl]) => (
            <span key={label} className="wf-node-fact">
              <span className="wf-node-label">{label}</span>
              <span className={U.cx("wf-node-value", hl && `wf-line-${hl}`)} title={value}>
                {value}
              </span>
            </span>
          ))}
        </span>
      ) : (
        <span className="wf-node-empty">{data.empty}</span>
      )}
    </button>
  );
}

export function EasyDeLPipelineGraph(props: EasyDeLPipelineGraphProps) {
  const { selectedNode, onSelectNode, errors = [], warnings = [], readOnly = false } = props;
  const [stageMenuOpen, setStageMenuOpen] = useState(false);
  const { cards, edges } = useMemo(() => buildGraphModel(props), [props]);
  const [canvasRef, layout] = useCanvasLayout();

  const healthByNode = useMemo(() => {
    const map = Object.fromEntries(NODES.map(([k]) => [k, [0, 0]])) as Record<WorkflowNodeId, [number, number]>;
    for (const e of errors) map[nodeIdForIssuePath(e.path)][0] += 1;
    for (const w of warnings) map[nodeIdForIssuePath(w.path)][1] += 1;
    return map;
  }, [errors, warnings]);

  const pickStage = (kind: "eval" | "serve" | "custom_step") => {
    setStageMenuOpen(false);
    props.onQuickAddStage?.(kind);
  };
  const menuRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!stageMenuOpen) return;
    menuRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]')?.focus();
    const dismiss = (event: PointerEvent) => {
      if (!menuRef.current?.contains(event.target as Node)) setStageMenuOpen(false);
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, [stageMenuOpen]);
  const ghost = { v: "g" as const, cls: "wf-quick-btn", size: 14 };

  return (
    <div className="wf-graph-shell" data-testid="easydel-pipeline-graph">
      <ul className="sr-only" aria-label="Graph connector legend">
        {LEGEND.map(([k, label]) => (
          <li key={k}>{label}</li>
        ))}
      </ul>
      {!readOnly && (props.onQuickAddPackage || props.onQuickAddHook || props.onQuickAddStage) && (
        <div className="wf-graph-toolbar">
          {props.onQuickAddPackage && U.btn("Add repo / library", props.onQuickAddPackage, { ...ghost, icon: Plus })}
          {props.onQuickAddHook &&
            U.btn("Add Python import or function", props.onQuickAddHook, { ...ghost, icon: Sparkles })}
          {props.onQuickAddStage && (
            <div
              className="wf-stage-menu-wrap"
              ref={menuRef}
              onBlur={(event) => {
                if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setStageMenuOpen(false);
              }}
              onKeyDown={(event) => {
                if (!stageMenuOpen) return;
                if (event.key === "Escape") {
                  event.preventDefault();
                  event.stopPropagation();
                  setStageMenuOpen(false);
                  menuRef.current?.querySelector("button")?.focus();
                }
                if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                  event.preventDefault();
                  const items = Array.from(
                    event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="menuitem"]'),
                  );
                  const index = items.indexOf(event.target as HTMLButtonElement);
                  const next = event.key === "ArrowDown" ? index + 1 : Math.max(index, 0) - 1;
                  items[(next + items.length) % items.length]?.focus();
                }
              }}
            >
              {U.btn("Add stage", () => setStageMenuOpen((o) => !o), {
                ...ghost,
                icon: Layers,
                aria: "Add Stage",
                expanded: stageMenuOpen,
              })}
              {stageMenuOpen && (
                <div className="wf-stage-popover" role="menu">
                  {STAGE_MENU.map(([kind, label]) => (
                    <button key={kind} type="button" role="menuitem" onClick={() => pickStage(kind)}>
                      {label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="wf-graph-scroll">
        <div className="wf-graph-canvas" ref={canvasRef}>
          <svg
            className="wf-graph-edges"
            width={layout?.w ?? 0}
            height={layout?.h ?? 0}
            viewBox={`0 0 ${layout?.w ?? 0} ${layout?.h ?? 0}`}
            aria-hidden="true"
          >
            <defs>
              {EDGE_KINDS.map((k) => (
                <marker key={k} id={`wf-arrow-${k}`} {...MARKER_ATTRS} orient="auto-start-reverse">
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" className={`wf-marker-${k}`} />
                </marker>
              ))}
            </defs>
            {edges.map((e) => {
              const a = layout?.boxes[e.from];
              const b = layout?.boxes[e.to];
              if (!a || !b || !a.w || !b.w) return null;
              const path = bezierPath(a, b);
              const act = e.from === selectedNode || e.to === selectedNode ? " wf-edge-active" : "";
              return (
                <g key={e.id} className={`wf-edge wf-edge-${e.kind}${act}`}>
                  <path d={path.d} fill="none" markerEnd={`url(#wf-arrow-${e.kind})`} />
                  <title>{e.label}</title>
                  {path.vertical && (
                    <text x={path.midX} y={path.midY} textAnchor="middle" className="wf-edge-label">
                      {e.label}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
          {NODES.map((n) =>
            renderNode(n, cards[n[0]], healthByNode[n[0]], selectedNode === n[0], () => onSelectNode(n[0])),
          )}
        </div>
      </div>
    </div>
  );
}
