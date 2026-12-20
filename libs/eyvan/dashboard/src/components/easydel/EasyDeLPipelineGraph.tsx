// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertCircle, AlertTriangle, CheckCircle2, Layers, Plus, Sparkles } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import type * as T from "../../types";
import { asObj, Btn, NODE_ICONS, pairs, plural, rows } from "./inspectorFields";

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
  if (!Array.isArray(dims) || !dims.length) return "auto mesh";
  const parts = dims.slice(0, 6).flatMap((v, i) => (String(v).endsWith("1") ? [] : [`${AXES[i]}${v}`]));
  return parts.length ? parts.join(" · ") : "1× single";
}

const CANVAS_W = 1080;
const CANVAS_H = 406;
const NODE_W = 232;
const NODE_H = 152;
const NODES = rows(`code|18|26|Code & Libraries|wf-node-code
hooks|18|224|Imports & Python Hooks|wf-node-hook
model|288|26|Model & Sharding|wf-node-model
data|288|224|Data & Environments|wf-node-hook
train|558|26|Stage 1 · Train / ORL|wf-node-flow
stage2|558|224|Stage 2 · Eval / Serve / Step|wf-node-flow
infra|828|125|Hardware & Telemetry|wf-node-infra`).map(
  ([id, x, y, eb, acc]) => [id as WorkflowNodeId, +x, +y, eb, acc] as const,
);
const COORDS = Object.fromEntries(NODES.map(([id, x, y]) => [id, [x, y]])) as Record<WorkflowNodeId, [number, number]>;
const LEGEND = pairs("code=Code & repos|hook=Imports, hooks & data|model=Model & mesh|flow=Stage flow");
const STAGE_MENU = pairs(
  "eval=Benchmark Eval (lm-eval)|serve=eSurge OpenAI Server|custom_step=Custom Python Step Hook",
) as Array<["eval" | "serve" | "custom_step", string]>;
const EDGE_KINDS = ["code", "hook", "model", "flow"] as const;
const MARKER_ATTRS = { viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6 };
const SVG_ATTRS = {
  className: "wf-graph-edges",
  viewBox: `0 0 ${CANVAS_W} ${CANVAS_H}`,
  width: "100%",
  preserveAspectRatio: "none",
  height: CANVAS_H,
};

type EdgeKind = (typeof EDGE_KINDS)[number];
type EdgeRow = [string, WorkflowNodeId, WorkflowNodeId, EdgeKind, string];
type NodeRow = (typeof NODES)[number];
type CardLine = { label?: string; text: string; hl?: EdgeKind };
type CardData = [title: string, lines: CardLine[], footer?: string, inactive?: boolean];
const ln = (text: string, hl?: EdgeKind, label?: string): CardLine => ({ text, hl, label });

function bezierPath(fromId: WorkflowNodeId, toId: WorkflowNodeId) {
  const [fx, fy] = COORDS[fromId];
  const [tx, ty] = COORDS[toId];
  if (fx === tx) {
    const x = fx + NODE_W / 2;
    const y1 = fy + NODE_H;
    const cy = (fy + NODE_H + ty) / 2;
    return { d: `M ${x} ${y1} C ${x} ${cy}, ${x} ${cy}, ${x} ${ty}`, midX: x, midY: cy };
  }
  const x1 = fx + NODE_W;
  const y1 = fy + NODE_H / 2;
  const y2 = ty + NODE_H / 2;
  const dx = Math.max(40, (tx - x1) * 0.48);
  return {
    d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${tx - dx} ${y2}, ${tx} ${y2}`,
    midX: (x1 + tx) / 2,
    midY: (y1 + y2) / 2 - 7,
  };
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

  const tailEdge: EdgeRow = hasTrain
    ? ["train-infra", "train", "infra", "flow", "telemetry"]
    : ["stage2-infra", "stage2", "infra", "flow", "serve / eval"];
  const edgeRows: EdgeRow[] = [
    ["code-hooks", "code", "hooks", "code", "installs"],
    ["code-stage", "code", primary, "code", "runtime"],
    ["model-stage", "model", primary, "model", "weights + mesh"],
  ];
  if (imps.length || hooks.length)
    edgeRows.push(["hooks-stage", "hooks", primary, "hook", optHook ? "opt + hooks" : "binds fn"]);
  if (hasTrain) edgeRows.push(["data-train", "data", "train", "hook", "batches / env"]);
  if (hasTrain && hasStage2)
    edgeRows.push(
      ["train-stage2", "train", "stage2", "flow", "checkpoint"],
      ["stage2-infra", "stage2", "infra", "flow", "metrics"],
    );
  else edgeRows.push(tailEdge);
  const edges = edgeRows.map(([id, from, to, kind, label]) => ({ id, from, to, kind, label, ...bezierPath(from, to) }));

  const aux = ["reference_model", "reward_model", "teacher_model", "target_model"]
    .filter((k) => Boolean(asObj(cfg[k]).name_or_path))
    .map((k) => k.replace("_model", ""));
  const informs = Array.isArray(mixture.informs) ? mixture.informs : [];
  const inf0 = asObj(informs[0]);
  const tType = sv(tr.trainer_type, hasTrain ? "sft" : "—");
  const optName = sv(tr.optimizer, optHook ? optHook.label : "adamw");
  const customOpt =
    Boolean(optHook || imps.length) &&
    !["adamw", "lion", "rmsprop", "adafactor", "muon"].includes(optName.toLowerCase());

  const pText = (x: T.WorkflowPackageSpec) =>
    x.kind === "git"
      ? `+ ${x.label || x.repo} ${shortRef(x.ref, x.resolved_commit)}`
      : `+ ${x.package_spec || x.label}`;
  const pkgLines = pkgs.length
    ? pkgs.slice(0, 2).map((x) => ln(pText(x), "code"))
    : [ln("No custom repos yet — click to add")];
  const pkgFoot = !pkgs.length
    ? rt.pin_ref
      ? "commit-pinned"
      : "floating ref"
    : pkgs.length > 2
      ? `+${pkgs.length - 2} more libraries`
      : `${pkgs.length} extra ${pkgs.length === 1 ? "library" : "libraries"}`;

  const hookLines = [
    ...imps.slice(0, 1).map((m) => ln(m, "hook", "import")),
    ...hooks.slice(0, 2).map((h) => {
      const inp = Object.entries(h.inputs)
        .slice(0, 2)
        .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
        .join(", ");
      return ln(`${h.label}${inp ? ` (${inp})` : ""}`, "hook", h.target.replace("_", " "));
    }),
  ];
  if (!hookLines.length) hookLines.push(ln("Add custom optimizer, reward fn, or step"));

  const d0 =
    (informs.length && `${plural(informs.length, "source")}${mixture.pack_tokens ? " · packed" : ""}`) ||
    (hasTrain ? "Configure mixture or RL environment" : "Not used for eval/serve-only runs");
  const dataLines = [ln(d0)];
  if (tr.environment || tr.prime_hub_envs) {
    const tStr = tr.max_turns ? ` · ${sv(tr.max_turns)} turns` : "";
    dataLines.push(ln(`RL env: ${sv(tr.environment, "PrimeHub")}${tStr}`, "hook"));
  } else if (rewardHooks.length) dataLines.push(ln(`Bound ${rewardHooks.map((h) => h.target).join(", ")}`, "hook"));

  const seq = `${sv(tr.max_length ?? tr.max_completion_length, "4096")}${tr.esurge_importance_sampling_mode ? ` · ${sv(tr.esurge_importance_sampling_mode)}` : ""}`;
  const optLine = `opt: ${optName}${customOpt || optHook ? " (custom)" : ""} · lr ${sv(tr.learning_rate, "auto")}`;
  const s2Lines: CardLine[] = [];
  if (serveAct) {
    const sTxt = `port ${sv(serveAct.params?.port, "11556")} · max_seqs ${sv(asObj(esurge.runtime).max_num_seqs, "128")}`;
    s2Lines.push(ln(sTxt, "flow"));
  }
  if (evalAct) {
    const ts = Array.isArray(evalAct.params?.tasks) ? evalAct.params.tasks.join(", ") : "gsm8k";
    s2Lines.push(ln(`tasks: ${ts}`, "flow"));
  }
  if (customSteps.length) s2Lines.push(ln(`custom step: ${customSteps.map((h) => h.entrypoint).join(", ")}`, "hook"));
  if (!hasStage2) s2Lines.push(ln("Add eval, eSurge serve, or custom Python step"));

  const mSub =
    (aux.length && `Aux roles: ${aux.join(", ")}`) ||
    (Boolean(quant.apply_quantization || quant.method || quant.model || quant.kv_cache || quant.training) &&
      "Quantization requested") ||
    sv(model.task, "causal-language-model");
  const dTitle =
    (informs.length && sv(inf0.data_files ?? inf0.type, "Dataset mixture")) ||
    (Boolean(tr.environment) && `Env: ${sv(tr.environment)}`) ||
    (rewardHooks[0] && `Hook: ${rewardHooks[0].label}`) ||
    "No dataset attached";
  const dFoot =
    (Boolean(tr.environment_backend) && `backend: ${sv(tr.environment_backend)}`) ||
    (informs.length ? sv(inf0.split, "train") : undefined);
  const tTitle = !hasTrain
    ? "Skipped (No train stage)"
    : tr.base_trainer_type
      ? `${tType} (${sv(tr.base_trainer_type)})`
      : tType.toUpperCase();
  const s2Title =
    (serveAct && "eSurge OpenAI Server") ||
    (evalAct && "Benchmark Eval") ||
    customSteps[0]?.label ||
    "Optional Post-Stage";
  const hTitle =
    (hooks.length && plural(hooks.length, "Python hook")) ||
    (imps.length && plural(imps.length, "auto-import")) ||
    "Standard eLarge";
  const trackText = `${tracking.auto_link_eyvan_track ? "Eyvan Runs linked" : "Tracking off"} · ${plural(Object.keys(secretMounts).length, "secret mount")}`;
  const trainLines = hasTrain
    ? [ln(optLine, optHook ? "hook" : "flow"), ln(`batch ${sv(tr.total_batch_size, "32")} · seq ${seq}`)]
    : [ln("Click to add a training stage")];
  const hwLine = `${plural(hw.pods, "pod")} · ${hw.priority_band}${hw.zone ? ` · ${hw.zone}` : ""}`;
  const cTitle =
    rt.install_mode === "preinstalled" ? "Preinstalled env" : `EasyDeL ${shortRef(rt.ref, rt.resolved_commit)}`;
  const mLine = `${sv(loader.dtype, "bf16")} · ${formatAxisDims(sharding.axis_dims)}`;
  const attnFoot = sv(asObj(asObj(cfg.base_config).values).attn_mechanism, "attn: auto");
  const tFoot = hasTrain ? `save: ${sv(tr.save_directory, "EasyDeL-Checkpoints")}` : undefined;
  const hwFoot = hw.checkpointable
    ? "spot checkpointing on"
    : `${Math.round(hw.estimated_duration_seconds / 3600)}h est.`;

  const cards: Record<WorkflowNodeId, CardData> = {
    code: [cTitle, [ln(rt.repo || "erfanzar/EasyDeL"), ...pkgLines], pkgFoot],
    hooks: [hTitle, hookLines, imps.length || hooks.length ? "emits run_easydel_workflow.py" : "direct elarge CLI"],
    model: [sv(model.name_or_path, "Unset model"), [ln(mLine, "model"), ln(mSub)], attnFoot],
    data: [dTitle, dataLines, dFoot, !hasTrain],
    train: [tTitle, trainLines, tFoot, !hasTrain],
    stage2: [s2Title, s2Lines, hasStage2 ? plural(actions.length, "pipeline action") : "click + Add Stage", !hasStage2],
    infra: [hw.fleet && hw.shape ? `${hw.fleet}/${hw.shape}` : "Choose hardware", [ln(hwLine), ln(trackText)], hwFoot],
  };
  return { cards, edges };
}

function renderNode(node: NodeRow, data: CardData, health: [number, number], selected: boolean, onSelect: () => void) {
  const [id, x, y, eyebrow, accent] = node;
  const [title, lines, footer, inactive] = data;
  const [e, w] = health;
  const Icon = NODE_ICONS[id];
  const [hCls, hTitle, HIcon, hCount] = e
    ? ["error", `${e} error(s)`, AlertCircle, e]
    : w
      ? ["warn", `${w} warning(s)`, AlertTriangle, w]
      : ["ok", "Ready", CheckCircle2, null];
  const className = `wf-node-card ${accent}${selected ? " wf-node-selected" : ""}${inactive ? " wf-node-inactive" : ""}`;
  const style = {
    left: `${(x / CANVAS_W) * 100}%`,
    top: `${y}px`,
    width: `${(NODE_W / CANVAS_W) * 100}%`,
    height: `${NODE_H}px`,
  };
  const bp = { "data-testid": `wf-node-${id}`, "aria-pressed": selected, className, style, onClick: onSelect };
  return (
    <button key={id} type="button" {...bp}>
      <div className="wf-node-top">
        <span className="wf-node-eyebrow">
          <Icon size={12} aria-hidden="true" />
          {eyebrow}
        </span>
        <span className={`wf-node-health wf-health-${hCls}`} title={hTitle}>
          <HIcon size={12} aria-hidden="true" />
          {hCount}
        </span>
      </div>
      <strong className="wf-node-title" title={title}>
        {title}
      </strong>
      <div className="wf-node-lines">
        {lines.slice(0, 2).map((l, i) => (
          <span key={i} className={`wf-node-line${l.hl ? ` wf-line-${l.hl}` : ""}`} title={l.text}>
            {l.label && <em>{l.label}: </em>}
            {l.text}
          </span>
        ))}
      </div>
      {footer && <span className="wf-node-footer">{footer}</span>}
    </button>
  );
}

export function EasyDeLPipelineGraph(props: EasyDeLPipelineGraphProps) {
  const { selectedNode, onSelectNode, errors = [], warnings = [], readOnly = false } = props;
  const [stageMenuOpen, setStageMenuOpen] = useState(false);
  const { cards, edges } = useMemo(() => buildGraphModel(props), [props]);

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
  const toggleMenu = () => setStageMenuOpen((o) => !o);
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

  return (
    <div className="wf-graph-shell" data-testid="easydel-pipeline-graph">
      <div className="wf-graph-toolbar">
        <div className="wf-graph-legend" aria-label="Graph connector legend">
          {LEGEND.map(([k, label]) => (
            <span key={k} className="wf-legend-item">
              <span className={`wf-legend-swatch wf-swatch-${k}`} /> {label}
            </span>
          ))}
        </div>
        {!readOnly && (
          <div className="wf-graph-quick-actions">
            {props.onQuickAddPackage && (
              <Btn v="quick" icon={Plus} onClick={props.onQuickAddPackage} label="Add Repo / Library" />
            )}
            {props.onQuickAddHook && (
              <Btn v="quick" icon={Sparkles} onClick={props.onQuickAddHook} label="Add Python Import or Function" />
            )}
            {props.onQuickAddStage && (
              <div
                className="wf-stage-menu-wrap"
                ref={menuRef}
                onBlur={(event) => {
                  if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget))
                    setStageMenuOpen(false);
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
                <Btn v="quick" icon={Layers} expanded={stageMenuOpen} onClick={toggleMenu} label="Add Stage" />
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
      </div>

      <div className="wf-graph-scroll">
        <div className="wf-graph-canvas" style={{ maxWidth: CANVAS_W, height: CANVAS_H }}>
          <svg {...SVG_ATTRS} aria-hidden="true">
            <defs>
              {EDGE_KINDS.map((k) => (
                <marker key={k} id={`wf-arrow-${k}`} {...MARKER_ATTRS} orient="auto-start-reverse">
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" className={`wf-marker-${k}`} />
                </marker>
              ))}
            </defs>
            {edges.map((e) => {
              const act = e.from === selectedNode || e.to === selectedNode ? " wf-edge-active" : "";
              return (
                <g key={e.id} className={`wf-edge wf-edge-${e.kind}${act}`}>
                  <path d={e.d} fill="none" markerEnd={`url(#wf-arrow-${e.kind})`} />
                  <title>{e.label}</title>
                  {COORDS[e.from][0] === COORDS[e.to][0] && (
                    <text x={e.midX} y={e.midY} textAnchor="middle" className="wf-edge-label">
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
