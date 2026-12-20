// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export interface MetricSubgroup {
  id: string;
  label: string;
  keys: string[];
}
export interface MetricGroup {
  id: string;
  label: string;
  priority: number;
  defaultExpanded: boolean;
  noisy: boolean;
  keys: string[];
  subgroups: MetricSubgroup[];
}

export const DEFAULT_EXPANDED_MAX_KEYS = 24;
export const INITIAL_GROUP_PAGE_SIZE = 12;
export const GROUP_PAGE_INCREMENT = 24;
export const SUBGROUP_THRESHOLD = 12;

const TERMINAL_RUN_STATUSES = new Set(["finished", "failed", "crashed", "cancelled", "killed", "aborted"]);
export const isTerminalRunStatus = (status: string | null | undefined): boolean =>
  Boolean(status && TERMINAL_RUN_STATUSES.has(status.toLowerCase()));
export const naturalCompare = (a: string, b: string): number =>
  a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });

interface GroupRule {
  id: string;
  label: string;
  priority: number;
  noisy: boolean;
}
const RULES: Array<[GroupRule, string[]]> = [
  [{ id: "rl", label: "RL Health & IcePop", priority: 10, noisy: false }, ["train/rl/", "rl/"]],
  [{ id: "agent_flow", label: "AgentFlow", priority: 20, noisy: false }, ["train/agent_flow/", "agent_flow/"]],
  [{ id: "clip_ratio", label: "Policy Clipping", priority: 30, noisy: false }, ["train/clip_ratio/", "clip_ratio/"]],
  [
    { id: "grad_norm", label: "Gradient Norms", priority: 900, noisy: true },
    ["grad_norm/", "grad_norms/", "train/grad_norm/", "eval/grad_norm/"],
  ],
  [
    { id: "parameters", label: "Weights & Parameters", priority: 950, noisy: true },
    ["weight_distribution/", "parameters/", "weights/", "params/", "train/weight_distribution/", "train/parameters/"],
  ],
  [
    { id: "performance", label: "Performance", priority: 800, noisy: true },
    ["performance/", "train/performance/", "eval/performance/"],
  ],
  [{ id: "esurge", label: "eSurge", priority: 60, noisy: false }, ["esurge/", "train/esurge/"]],
  [{ id: "train", label: "Train", priority: 40, noisy: false }, ["train/"]],
  [{ id: "eval", label: "Eval", priority: 50, noisy: false }, ["eval/", "validation/"]],
  [{ id: "reward", label: "Rewards", priority: 25, noisy: false }, ["reward/", "rewards/"]],
  [{ id: "loss", label: "Loss", priority: 28, noisy: false }, ["loss/"]],
  [{ id: "policy", label: "Policy", priority: 65, noisy: false }, ["policy/"]],
  [{ id: "groups", label: "Completion Groups", priority: 66, noisy: false }, ["groups/"]],
];
const BY_ID = Object.fromEntries(RULES.map(([r]) => [r.id, r]));

const formatLabel = (prefix: string) =>
  !prefix || prefix === "metrics"
    ? "Metrics"
    : prefix
        .split(/[_-]+/)
        .filter(Boolean)
        .map((p) => p[0].toUpperCase() + p.slice(1))
        .join(" ");

export function classifyMetricKey(key: string): GroupRule {
  const lower = key.toLowerCase();
  const hit = RULES.find(([, ps]) => ps.some((p) => lower.startsWith(p)));
  if (hit) return hit[0];
  const slash = key.indexOf("/");
  return slash > 0
    ? { id: key.slice(0, slash).toLowerCase(), label: formatLabel(key.slice(0, slash)), priority: 100, noisy: false }
    : { id: "metrics", label: "Metrics", priority: 90, noisy: false };
}

export function classifyHistogramKey(key: string): GroupRule {
  const l = key.toLowerCase();
  if (
    /^(?:train\/)?rl\/|(?:^|\/)advantages$|reward_dist|advantage_dist|icepop_ratio|episode_turns|completion_length/.test(
      l,
    )
  ) {
    return { id: "rl", label: "RL Distributions", priority: 10, noisy: false };
  }
  if (/^(?:train\/)?agent_flow\//.test(l))
    return { id: "agent_flow", label: "AgentFlow Distributions", priority: 20, noisy: false };
  if (l.startsWith("policy/")) return { id: "policy", label: "Policy", priority: 30, noisy: false };
  if (/^(parameters|weight_distribution|weights|params)\//.test(l)) return BY_ID.parameters;
  if (/^grad_norms?\//.test(l)) return BY_ID.grad_norm;
  return classifyMetricKey(key);
}

const LAYER_INDEX_RE = /(?:^|[./_-])(?:layers?|blocks?|h)[./](\d+)(?:[./]|$)/i;
const pushMap = <K, V>(m: Map<K, V[]>, k: K, v: V) => {
  const b = m.get(k);
  if (b) b.push(v);
  else m.set(k, [v]);
};

function buildSubgroups(groupId: string, keys: string[]): MetricSubgroup[] {
  if (keys.length <= SUBGROUP_THRESHOLD) return [];
  const layerMatches = new Map<number, string[]>();
  const nonLayer: string[] = [];
  for (const k of keys) {
    const m = LAYER_INDEX_RE.exec(k);
    if (m) pushMap(layerMatches, Number.parseInt(m[1], 10), k);
    else nonLayer.push(k);
  }
  if (layerMatches.size >= 2) {
    const indices = [...layerMatches.keys()].sort((a, b) => a - b);
    const maxLayer = indices.at(-1)!;
    const sz = maxLayer >= 16 ? 8 : maxLayer >= 8 ? 4 : 1;
    const buckets = new Map<number, { start: number; end: number; keys: string[] }>();
    for (const idx of indices) {
      const bi = Math.floor(idx / sz),
        start = bi * sz;
      const b = buckets.get(bi);
      if (b) b.keys.push(...layerMatches.get(idx)!);
      else buckets.set(bi, { start, end: Math.min(maxLayer, start + sz - 1), keys: [...layerMatches.get(idx)!] });
    }
    const result: MetricSubgroup[] = [
      ...(nonLayer.length ? [{ id: "non-layer", label: "Embeddings & Head", keys: nonLayer }] : []),
      ...[...buckets.entries()]
        .sort(([a], [b]) => a - b)
        .map(([bi, b]) => ({
          id: `layers-${bi}`,
          label: b.start === b.end ? `Layer ${b.start}` : `Layers ${b.start}–${b.end}`,
          keys: b.keys,
        })),
    ];
    return result.length >= 2 ? result : [];
  }
  const segs = new Map<string, string[]>();
  for (const k of keys) {
    const parts = k.split("/");
    const sub =
      parts.length >= 3
        ? parts[0].toLowerCase() === groupId
          ? parts[1]
          : parts[1] === groupId
            ? parts[2]
            : parts[1]
        : parts.length === 2 && parts[1].indexOf(".") > 0
          ? parts[1].slice(0, parts[1].indexOf("."))
          : "general";
    pushMap(segs, sub, k);
  }
  return segs.size < 2 || segs.size > 16
    ? []
    : [...segs.entries()]
        .sort(([a], [b]) => naturalCompare(a, b))
        .map(([sub, sk]) => ({ id: sub.toLowerCase(), label: formatLabel(sub), keys: sk }));
}

function assembleGroups(keys: readonly string[], classify: (key: string) => GroupRule): MetricGroup[] {
  const map = new Map<string, { rule: GroupRule; keys: string[] }>();
  for (const key of new Set(keys)) {
    const rule = classify(key);
    const cur = map.get(rule.id);
    if (cur) cur.keys.push(key);
    else map.set(rule.id, { rule, keys: [key] });
  }
  return [...map.values()]
    .sort((a, b) => a.rule.priority - b.rule.priority || naturalCompare(a.rule.label, b.rule.label))
    .map(({ rule, keys: gk }) => {
      const sorted = [...gk].sort(naturalCompare);
      return {
        ...rule,
        defaultExpanded: !rule.noisy && sorted.length <= DEFAULT_EXPANDED_MAX_KEYS,
        keys: sorted,
        subgroups: buildSubgroups(rule.id, sorted),
      };
    });
}

export const groupMetricKeys = (keys: readonly string[]): MetricGroup[] => assembleGroups(keys, classifyMetricKey);
export const groupHistogramKeys = (keys: readonly string[]): MetricGroup[] =>
  assembleGroups(keys, classifyHistogramKey);

export function filterMetricGroups(groups: readonly MetricGroup[], rawQuery: string): MetricGroup[] {
  const terms = rawQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return [...groups];
  return groups.flatMap((g) => {
    const direct = g.keys.filter((k) => terms.every((t) => k.toLowerCase().includes(t)));
    const hay = `${g.label} ${g.id}`.toLowerCase();
    const keys = direct.length
      ? direct
      : g.keys.filter((k) => terms.every((t) => `${hay} ${k.toLowerCase()}`.includes(t)));
    return keys.length ? [{ ...g, keys, subgroups: buildSubgroups(g.id, keys) }] : [];
  });
}

export function formatChartValue(value: number | null | undefined, compact = false): string {
  if (value == null || !Number.isFinite(value)) return "-";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs < 1e-3 || abs >= 1e6) return value.toExponential(compact ? 1 : 2);
  const digits = abs >= 1000 ? (compact ? 0 : 2) : abs >= 1 ? (compact ? 2 : 4) : compact ? 3 : 5;
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function splitMetricKey(key: string): { prefix: string; leaf: string } {
  const i = key.lastIndexOf("/");
  return i <= 0 ? { prefix: "", leaf: key } : { prefix: key.slice(0, i + 1), leaf: key.slice(i + 1) };
}

export const COMPARE_RUN_PALETTE_DARK = [
  "#38a3ff",
  "#9ece6a",
  "#f7768e",
  "#bb9af7",
  "#ff9e64",
  "#73daca",
  "#fbbf24",
  "#7aa2f7",
];
export const COMPARE_RUN_PALETTE_LIGHT = [
  "#0055d4",
  "#116329",
  "#cf222e",
  "#8250df",
  "#c2410c",
  "#0e7490",
  "#b45309",
  "#047857",
];
export const compareRunColor = (index: number, theme: "dark" | "light" = "dark"): string => {
  const palette = theme === "light" ? COMPARE_RUN_PALETTE_LIGHT : COMPARE_RUN_PALETTE_DARK;
  return palette[index % palette.length];
};
