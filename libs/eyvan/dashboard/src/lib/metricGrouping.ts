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

const KNOWN_GROUPS: Record<string, GroupRule> = {
  rl: { id: "rl", label: "RL Health & IcePop", priority: 10, noisy: false },
  agent_flow: { id: "agent_flow", label: "AgentFlow", priority: 20, noisy: false },
  reward: { id: "reward", label: "Rewards", priority: 25, noisy: false },
  loss: { id: "loss", label: "Loss", priority: 28, noisy: false },
  clip_ratio: { id: "clip_ratio", label: "Policy Clipping", priority: 30, noisy: false },
  train: { id: "train", label: "Train", priority: 40, noisy: false },
  eval: { id: "eval", label: "Eval", priority: 50, noisy: false },
  esurge: { id: "esurge", label: "eSurge", priority: 60, noisy: false },
  policy: { id: "policy", label: "Policy", priority: 65, noisy: false },
  groups: { id: "groups", label: "Completion Groups", priority: 66, noisy: false },
  performance: { id: "performance", label: "Performance", priority: 800, noisy: true },
  grad_norm: { id: "grad_norm", label: "Gradient Norms", priority: 900, noisy: true },
  parameters: { id: "parameters", label: "Weights & Parameters", priority: 950, noisy: true },
};

const METRIC_PREFIX_RULES: Array<[readonly string[], GroupRule]> = [
  [["train/rl/", "rl/"], KNOWN_GROUPS.rl],
  [["train/agent_flow/", "agent_flow/"], KNOWN_GROUPS.agent_flow],
  [["train/clip_ratio/", "clip_ratio/"], KNOWN_GROUPS.clip_ratio],
  [["grad_norm/", "grad_norms/", "train/grad_norm/", "eval/grad_norm/"], KNOWN_GROUPS.grad_norm],
  [
    ["weight_distribution/", "parameters/", "weights/", "params/", "train/weight_distribution/", "train/parameters/"],
    KNOWN_GROUPS.parameters,
  ],
  [["performance/", "train/performance/", "eval/performance/"], KNOWN_GROUPS.performance],
  [["esurge/", "train/esurge/"], KNOWN_GROUPS.esurge],
  [["train/"], KNOWN_GROUPS.train],
  [["eval/", "validation/"], KNOWN_GROUPS.eval],
  [["reward/", "rewards/"], KNOWN_GROUPS.reward],
  [["loss/"], KNOWN_GROUPS.loss],
  [["policy/"], KNOWN_GROUPS.policy],
  [["groups/"], KNOWN_GROUPS.groups],
];

const formatCustomGroupLabel = (prefix: string) =>
  !prefix || prefix === "metrics"
    ? "Metrics"
    : prefix
        .split(/[_-]+/)
        .filter(Boolean)
        .map((part) => part[0].toUpperCase() + part.slice(1))
        .join(" ");

export function classifyMetricKey(key: string): GroupRule {
  const lower = key.toLowerCase();
  for (const [prefixes, rule] of METRIC_PREFIX_RULES) {
    if (prefixes.some((p) => lower.startsWith(p))) return rule;
  }
  const slash = key.indexOf("/");
  if (slash > 0) {
    const prefix = key.slice(0, slash);
    return { id: prefix.toLowerCase(), label: formatCustomGroupLabel(prefix), priority: 100, noisy: false };
  }
  return { id: "metrics", label: "Metrics", priority: 90, noisy: false };
}

export function classifyHistogramKey(key: string): GroupRule {
  const lower = key.toLowerCase();
  if (
    lower.startsWith("rl/") ||
    lower.startsWith("train/rl/") ||
    lower === "advantages" ||
    lower.endsWith("/advantages") ||
    /reward_dist|advantage_dist|icepop_ratio|episode_turns|completion_length/.test(lower)
  ) {
    return { id: "rl", label: "RL Distributions", priority: 10, noisy: false };
  }
  if (lower.startsWith("agent_flow/") || lower.startsWith("train/agent_flow/")) {
    return { id: "agent_flow", label: "AgentFlow Distributions", priority: 20, noisy: false };
  }
  if (lower.startsWith("policy/")) return { id: "policy", label: "Policy", priority: 30, noisy: false };
  if (/^(parameters|weight_distribution|weights|params)\//.test(lower)) return KNOWN_GROUPS.parameters;
  if (/^grad_norms?\//.test(lower)) return KNOWN_GROUPS.grad_norm;
  return classifyMetricKey(key);
}

const LAYER_INDEX_RE = /(?:^|[./_-])(?:layers?|blocks?|h)[./](\d+)(?:[./]|$)/i;

function buildSubgroups(groupId: string, keys: string[]): MetricSubgroup[] {
  if (keys.length <= SUBGROUP_THRESHOLD) return [];
  const layerMatches = new Map<number, string[]>();
  const nonLayerKeys: string[] = [];

  for (const key of keys) {
    const match = LAYER_INDEX_RE.exec(key);
    if (match) {
      const idx = Number.parseInt(match[1], 10);
      const bucket = layerMatches.get(idx);
      if (bucket) bucket.push(key);
      else layerMatches.set(idx, [key]);
    } else {
      nonLayerKeys.push(key);
    }
  }

  if (layerMatches.size >= 2) {
    const indices = [...layerMatches.keys()].sort((a, b) => a - b);
    const maxLayer = indices[indices.length - 1];
    const bucketSize = maxLayer >= 16 ? 8 : maxLayer >= 8 ? 4 : 1;
    const buckets = new Map<number, { start: number; end: number; keys: string[] }>();
    for (const idx of indices) {
      const bucketIdx = Math.floor(idx / bucketSize);
      const start = bucketIdx * bucketSize;
      const existing = buckets.get(bucketIdx);
      const layerKeys = layerMatches.get(idx)!;
      if (existing) existing.keys.push(...layerKeys);
      else buckets.set(bucketIdx, { start, end: Math.min(maxLayer, start + bucketSize - 1), keys: [...layerKeys] });
    }
    const result: MetricSubgroup[] = nonLayerKeys.length
      ? [{ id: "non-layer", label: "Embeddings & Head", keys: nonLayerKeys }]
      : [];
    for (const [bucketIdx, bucket] of [...buckets.entries()].sort((a, b) => a[0] - b[0])) {
      result.push({
        id: `layers-${bucketIdx}`,
        label: bucket.start === bucket.end ? `Layer ${bucket.start}` : `Layers ${bucket.start}–${bucket.end}`,
        keys: bucket.keys,
      });
    }
    return result.length >= 2 ? result : [];
  }

  const segments = new Map<string, string[]>();
  for (const key of keys) {
    const parts = key.split("/");
    let sub = "general";
    if (parts.length >= 3) {
      sub = parts[0].toLowerCase() === groupId ? parts[1] : parts[1] === groupId ? parts[2] : parts[1];
    } else if (parts.length === 2) {
      const dot = parts[1].indexOf(".");
      if (dot > 0) sub = parts[1].slice(0, dot);
    }
    const list = segments.get(sub);
    if (list) list.push(key);
    else segments.set(sub, [key]);
  }
  if (segments.size < 2 || segments.size > 16) return [];
  return [...segments.entries()]
    .sort(([a], [b]) => naturalCompare(a, b))
    .map(([sub, subKeys]) => ({ id: sub.toLowerCase(), label: formatCustomGroupLabel(sub), keys: subKeys }));
}

function assembleGroups(keys: readonly string[], classify: (key: string) => GroupRule): MetricGroup[] {
  const map = new Map<string, { rule: GroupRule; keys: string[] }>();
  const seen = new Set<string>();
  for (const key of keys) {
    if (seen.has(key)) continue;
    seen.add(key);
    const rule = classify(key);
    const existing = map.get(rule.id);
    if (existing) existing.keys.push(key);
    else map.set(rule.id, { rule, keys: [key] });
  }
  return [...map.values()]
    .sort((a, b) => a.rule.priority - b.rule.priority || naturalCompare(a.rule.label, b.rule.label))
    .map(({ rule, keys: groupKeys }) => {
      const sortedKeys = [...groupKeys].sort(naturalCompare);
      return {
        ...rule,
        defaultExpanded: !rule.noisy && sortedKeys.length <= DEFAULT_EXPANDED_MAX_KEYS,
        keys: sortedKeys,
        subgroups: buildSubgroups(rule.id, sortedKeys),
      };
    });
}

export const groupMetricKeys = (keys: readonly string[]): MetricGroup[] => assembleGroups(keys, classifyMetricKey);
export const groupHistogramKeys = (keys: readonly string[]): MetricGroup[] =>
  assembleGroups(keys, classifyHistogramKey);

export function filterMetricGroups(groups: readonly MetricGroup[], rawQuery: string): MetricGroup[] {
  const terms = rawQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return [...groups];
  const matched: MetricGroup[] = [];
  for (const group of groups) {
    const direct = group.keys.filter((k) => {
      const l = k.toLowerCase();
      return terms.every((t) => l.includes(t));
    });
    const hay = `${group.label} ${group.id}`.toLowerCase();
    const matchingKeys = direct.length
      ? direct
      : group.keys.filter((k) => {
          const combined = `${hay} ${k.toLowerCase()}`;
          return terms.every((t) => combined.includes(t));
        });
    if (matchingKeys.length) {
      matched.push({ ...group, keys: matchingKeys, subgroups: buildSubgroups(group.id, matchingKeys) });
    }
  }
  return matched;
}

export function formatChartValue(value: number | null | undefined, compact = false): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs < 1e-3 || abs >= 1e6) return value.toExponential(compact ? 1 : 2);
  const digits = abs >= 1000 ? (compact ? 0 : 2) : abs >= 1 ? (compact ? 2 : 4) : compact ? 3 : 5;
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function splitMetricKey(key: string): { prefix: string; leaf: string } {
  const lastSlash = key.lastIndexOf("/");
  return lastSlash <= 0
    ? { prefix: "", leaf: key }
    : { prefix: key.slice(0, lastSlash + 1), leaf: key.slice(lastSlash + 1) };
}
