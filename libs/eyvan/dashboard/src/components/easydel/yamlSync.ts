// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type * as T from "../../types";

export interface YamlParseError {
  message: string;
  line: number;
  column: number;
}
export interface YamlParseResult {
  value: Record<string, unknown> | null;
  error?: YamlParseError;
}
export interface ClientSecretFinding {
  code: string;
  path: string;
  message: string;
}

// --- Path Helpers for Plain Objects ---

type PathSeg = string | number;
type AnyObj = Record<string, unknown>;
const isObj = (v: unknown): v is AnyObj => v !== null && typeof v === "object" && !Array.isArray(v);
const asMap = (v: unknown) => (isObj(v) ? v : {});
const indentOf = (s: string) => s.length - s.trimStart().length;
const defEntries = (o: AnyObj) => Object.entries(o).filter(([, v]) => v !== undefined);

export function getAtPath(obj: unknown, path: ReadonlyArray<PathSeg>): unknown {
  let cur: unknown = obj;
  for (const seg of path) {
    if (cur === null || typeof cur !== "object") return undefined;
    cur = Array.isArray(cur) ? (typeof seg === "number" ? cur[seg] : undefined) : (cur as AnyObj)[String(seg)];
  }
  return cur;
}

function mutateAtPath(obj: AnyObj, path: ReadonlyArray<PathSeg>, del: boolean, value?: unknown) {
  const clone = structuredClone(obj);
  if (!path.length) return clone;
  let cur: unknown = clone;
  for (let i = 0; i < path.length - 1; i += 1) {
    if (cur === null || typeof cur !== "object") return clone;
    const slot = Array.isArray(cur) ? Number(path[i]) : String(path[i]);
    const box = cur as Record<string | number, unknown>;
    if (!del && (box[slot] === null || typeof box[slot] !== "object"))
      box[slot] = typeof path[i + 1] === "number" ? [] : {};
    cur = box[slot];
  }
  if (cur === null || typeof cur !== "object") return clone;
  const last = path[path.length - 1];
  if (Array.isArray(cur) && typeof last === "number") {
    if (del) cur.splice(last, 1);
    else cur[last] = value;
  } else if (del) delete (cur as AnyObj)[String(last)];
  else (cur as AnyObj)[String(last)] = value;
  return clone;
}

export const setAtPath = (obj: AnyObj, path: ReadonlyArray<PathSeg>, value: unknown) =>
  mutateAtPath(obj, path, false, value);
export const deleteAtPath = (obj: AnyObj, path: ReadonlyArray<PathSeg>) => mutateAtPath(obj, path, true);

// --- Pure-TS CSP-Safe YAML 1.2 Parser (Block + Flow + Multiline + JSON) ---

type RawLine = { lineNo: number; indent: number; trimmed: string };
const yamlErr = (message: string, line: number, column = 1): YamlParseError => ({ message, line, column });
const isSeqItem = (s: string) => s === "-" || s.startsWith("- ");

function scanUnquoted(text: string, onChar?: (ch: string, i: number, depth: number) => boolean | void): number {
  let quote: '"' | "'" | null = null;
  let esc = false;
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (quote === '"' && esc) esc = false;
      else if (quote === '"' && ch === "\\") esc = true;
      else if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") quote = ch;
    else {
      if (onChar?.(ch, i, depth) === true) return depth;
      depth += ch === "[" || ch === "{" ? 1 : ch === "]" || ch === "}" ? -1 : 0;
    }
  }
  return depth;
}

function splitComment(text: string): [string, string] {
  let idx = -1;
  scanUnquoted(text, (ch, i) => {
    if (ch === "#" && (i === 0 || /\s/.test(text[i - 1]))) {
      idx = i;
      return true;
    }
  });
  return idx >= 0 ? [text.slice(0, idx).trimEnd(), text.slice(idx)] : [text.trimEnd(), ""];
}

function findColon(text: string, compact = false): number {
  let found = -1;
  const ok = (c: string | undefined) => compact || !c || c === " " || c === "\t";
  scanUnquoted(text, (ch, i, d) => {
    if (ch === ":" && d <= 0 && ok(text[i + 1])) {
      found = i;
      return true;
    }
  });
  return found;
}

function splitCommas(text: string): string[] {
  const parts: string[] = [];
  let start = 0;
  scanUnquoted(text, (ch, i, d) => {
    if (ch === "," && d === 0) {
      parts.push(text.slice(start, i).trim());
      start = i + 1;
    }
  });
  const tail = text.slice(start).trim();
  if (tail) parts.push(tail);
  return parts;
}

function unquote(raw: string, lineNo?: number): string {
  const s = raw.trim();
  const q = s[0];
  if (q !== '"' && q !== "'") return s;
  if (!s.endsWith(q) || s.length < 2) {
    if (lineNo !== undefined) throw yamlErr(`Unterminated ${q === '"' ? "double" : "single"}-quoted string`, lineNo);
    return s;
  }
  if (q === "'") return s.slice(1, -1).replace(/''/g, "'");
  try {
    return JSON.parse(s) as string;
  } catch {
    if (lineNo !== undefined) throw yamlErr("Invalid double-quoted escape sequence", lineNo);
    return s.slice(1, -1);
  }
}

function parseScalarOrFlow(raw: string, lineNo: number): unknown {
  const text = raw.trim();
  if (!text || /^(?:null|~)$/i.test(text)) return null;
  if (/^(?:true|false)$/i.test(text)) return text[0].toLowerCase() === "t";
  if (text[0] === '"' || text[0] === "'") return unquote(text, lineNo);
  if (text[0] === "[" || text[0] === "{") {
    const isArr = text[0] === "[";
    if (!text.endsWith(isArr ? "]" : "}"))
      throw yamlErr(`Unclosed flow ${isArr ? "sequence '['" : "mapping '{'"}`, lineNo);
    const inner = text.slice(1, -1).trim();
    if (!inner) return isArr ? [] : {};
    const items = splitCommas(inner);
    if (isArr) return items.map((item) => parseScalarOrFlow(item, lineNo));
    const out: AnyObj = {};
    for (const pair of items) {
      const ci = findColon(pair, true);
      if (ci < 0) throw yamlErr(`Expected ':' in flow mapping entry '${pair}'`, lineNo);
      out[unquote(pair.slice(0, ci))] = parseScalarOrFlow(pair.slice(ci + 1), lineNo);
    }
    return out;
  }
  const num = Number(text);
  if (/^-?(?:0|[1-9]\d*)$/.test(text) && Number.isSafeInteger(num)) return num;
  if (/^-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$/.test(text) && !/^0\d/.test(text) && Number.isFinite(num))
    return num;
  return text;
}

function parseYamlLines(allLines: string[]): unknown {
  const lines: RawLine[] = [];
  allLines.forEach((l, i) => {
    const raw = l.replace(/\r$/, "");
    if (/^\s*\t/.test(raw)) throw yamlErr("Tabs are not allowed for YAML indentation", i + 1);
    const trimmed = splitComment(raw)[0].trim();
    if (trimmed && trimmed !== "---" && trimmed !== "...")
      lines.push({ lineNo: i + 1, indent: indentOf(raw), trimmed });
  });
  if (!lines.length) return {};

  let idx = 0;
  const collectFlow = (initial: string) => {
    if (initial[0] !== "[" && initial[0] !== "{") return initial;
    let combined = initial;
    while (scanUnquoted(combined) > 0 && idx < lines.length) combined = `${combined} ${lines[idx++].trimmed}`;
    return combined;
  };
  const parseBlock = (parentIndent: number, style: string, startLine: number) => {
    const out: string[] = [];
    let blockIndent: number | null = null;
    for (let r = startLine; r < allLines.length; r += 1) {
      const line = allLines[r].replace(/\r$/, "");
      if (!line.trim()) out.push("");
      else {
        const li = indentOf(line);
        if (li <= parentIndent) break;
        out.push(line.slice(Math.min((blockIndent ??= li), li)));
        while (idx < lines.length && lines[idx].lineNo <= r + 1) idx += 1;
      }
    }
    if (!style.endsWith("+")) while (out.length && !out[out.length - 1]) out.pop();
    const joined = out.join(style.startsWith(">") ? " " : "\n");
    return style.endsWith("-") ? joined : `${joined}\n`;
  };
  const parseVal = (val: string, parentIndent: number, lineNo: number, sameSeq: boolean): unknown => {
    if (val)
      return /^[|>][+-]?$/.test(val)
        ? parseBlock(parentIndent, val, lineNo)
        : parseScalarOrFlow(collectFlow(val), lineNo);
    const next = lines[idx];
    if (next && next.indent > parentIndent) return parseNode(next.indent);
    return sameSeq && next && next.indent === parentIndent && isSeqItem(next.trimmed) ? parseSeq(parentIndent) : null;
  };
  const parseNode = (minIndent: number): unknown => {
    const first = lines[idx];
    if (!first || first.indent < minIndent) return null;
    if (first.trimmed[0] === "[" || first.trimmed[0] === "{")
      return parseScalarOrFlow(collectFlow(lines[idx++].trimmed), first.lineNo);
    return isSeqItem(first.trimmed) ? parseSeq(first.indent) : parseMap(first.indent);
  };
  const nextLine = (expected: number, ctx: string): RawLine | null => {
    const line = lines[idx];
    if (!line || line.indent < expected) return null;
    if (line.indent > expected) {
      const msg = `Unexpected indentation${ctx} (expected ${expected} spaces, got ${line.indent})`;
      throw yamlErr(msg, line.lineNo, line.indent + 1);
    }
    return line;
  };
  const parseSeq = (seqIndent: number): unknown[] => {
    const items: unknown[] = [];
    for (let line: RawLine | null; (line = nextLine(seqIndent, " inside sequence")) && isSeqItem(line.trimmed); ) {
      const rest = line.trimmed.slice(1).trim();
      idx += 1;
      if (!rest) {
        items.push(lines[idx]?.indent > seqIndent ? parseNode(lines[idx].indent) : null);
        continue;
      }
      const ci = findColon(rest);
      if (ci > 0 && rest[0] !== "{" && rest[0] !== "[") {
        const itemIndent = seqIndent + 2;
        const k = unquote(rest.slice(0, ci));
        const v = rest.slice(ci + 1).trim();
        const obj: AnyObj = { [k]: parseVal(v, itemIndent - 1, line.lineNo, false) };
        if (lines[idx]?.indent >= itemIndent) Object.assign(obj, parseMap(lines[idx].indent));
        items.push(obj);
      } else items.push(parseScalarOrFlow(collectFlow(rest), line.lineNo));
    }
    return items;
  };
  const parseMap = (mapIndent: number): AnyObj => {
    const result: AnyObj = {};
    for (let line: RawLine | null; (line = nextLine(mapIndent, "")) && !isSeqItem(line.trimmed); ) {
      const ci = findColon(line.trimmed);
      if (ci < 0)
        throw yamlErr(`Expected 'key: value' mapping entry, found '${line.trimmed}'`, line.lineNo, line.indent + 1);
      idx += 1;
      const k = unquote(line.trimmed.slice(0, ci));
      const v = line.trimmed.slice(ci + 1).trim();
      result[k] = parseVal(v, mapIndent, line.lineNo, true);
    }
    return result;
  };
  return parseNode(lines[0].indent);
}

const asRootMap = (val: unknown, msg: string): YamlParseResult =>
  isObj(val) ? { value: val } : { value: null, error: yamlErr(msg, 1) };

export function parseYamlDocument(text: string): YamlParseResult {
  const trimmed = text.trim();
  if (!trimmed) return { value: {} };
  if (trimmed.startsWith("{")) {
    try {
      return asRootMap(JSON.parse(trimmed), "Root eLarge document must be a mapping/object.");
    } catch {
      /* fall through */
    }
  }
  try {
    return asRootMap(parseYamlLines(text.split("\n")), "Root eLarge YAML document must be a mapping.");
  } catch (err) {
    const isErr = isObj(err) && "message" in err && "line" in err && "column" in err;
    const error = isErr
      ? (err as unknown as YamlParseError)
      : yamlErr(err instanceof Error ? err.message : "Failed to parse YAML", 1);
    return { value: null, error };
  }
}

// --- Deterministic YAML Serializer & Lossless Comment-Preserving Patcher ---

const NEEDS_QUOTING_RE =
  /^(?:true|false|yes|no|on|off|null|~|-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$|^[\s"'[\]{}&*!|>%@`?,:#-]|[:]|#\s|\s#|\s$|\n|\r/i;

export function formatYamlScalar(value: unknown): string {
  if (value == null || (typeof value === "number" && !Number.isFinite(value))) return "null";
  if (typeof value === "boolean" || typeof value === "number") return String(value);
  if (typeof value === "string") return !value ? '""' : NEEDS_QUOTING_RE.test(value) ? JSON.stringify(value) : value;
  return JSON.stringify(value);
}

const isSimpleScalar = (x: unknown) =>
  x === null ||
  typeof x === "boolean" ||
  typeof x === "number" ||
  (typeof x === "string" && x.length <= 28 && !x.includes("\n"));
const isSimpleArr = (arr: unknown[]) => arr.length <= 8 && arr.every(isSimpleScalar);
const formatKey = (key: string) =>
  /^[A-Za-z0-9_.-]+$/.test(key) && !NEEDS_QUOTING_RE.test(key) ? key : JSON.stringify(key);

function renderEntry(prefix: string, indent: number, key: string, value: unknown): string {
  const inline =
    value === null ||
    typeof value !== "object" ||
    (Array.isArray(value) ? isSimpleArr(value) : !defEntries(value as AnyObj).length);
  return `${prefix}${formatKey(key)}:${inline ? ` ${serializeYaml(value, indent)}` : `\n${serializeYaml(value, indent + 2)}`}`;
}

export function serializeYaml(value: unknown, indent = 0): string {
  const pad = " ".repeat(indent);
  if (value == null || typeof value !== "object") return formatYamlScalar(value);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    if (isSimpleArr(value)) return `[${value.map(formatYamlScalar).join(", ")}]`;
    const fmtItem = (item: unknown) => {
      if (isObj(item)) {
        const entries = defEntries(item);
        if (!entries.length) return `${pad}- {}`;
        const p2 = " ".repeat(indent + 2);
        const [k0, v0] = entries[0];
        return [
          renderEntry(`${pad}- `, indent + 2, k0, v0),
          ...entries.slice(1).map(([k, v]) => renderEntry(p2, indent + 2, k, v)),
        ].join("\n");
      }
      if (Array.isArray(item))
        return isSimpleArr(item)
          ? `${pad}- [${item.map(formatYamlScalar).join(", ")}]`
          : `${pad}-\n${serializeYaml(item, indent + 2)}`;
      return `${pad}- ${formatYamlScalar(item)}`;
    };
    return value.map(fmtItem).join("\n");
  }
  const entries = defEntries(value as AnyObj);
  return !entries.length ? "{}" : entries.map(([k, v]) => renderEntry(pad, indent, k, v)).join("\n");
}

function findMappingSpan(lines: string[], start: number, end: number, expectedIndent: number, targetKey: string) {
  for (let i = start; i < end; i += 1) {
    const raw = lines[i];
    const trimmed = splitComment(raw)[0].trim();
    if (!trimmed) continue;
    const indent = indentOf(raw);
    if (indent < expectedIndent) break;
    if (indent !== expectedIndent || isSeqItem(trimmed)) continue;
    const ci = findColon(trimmed);
    if (ci < 0 || unquote(trimmed.slice(0, ci)) !== targetKey) continue;
    const valPart = trimmed.slice(ci + 1).trim();
    let blockEnd = i + 1;
    if (valPart[0] === "{" || valPart[0] === "[") {
      for (let bal = scanUnquoted(valPart); bal > 0 && blockEnd < end; blockEnd += 1) {
        const t = splitComment(lines[blockEnd])[0].trim();
        if (t) bal += scanUnquoted(t);
      }
    } else {
      for (; blockEnd < end; blockEnd += 1) {
        const t = splitComment(lines[blockEnd])[0].trim();
        if (!t) continue;
        const ni = indentOf(lines[blockEnd]);
        if (ni <= expectedIndent && !(ni === expectedIndent && !valPart && isSeqItem(t))) break;
      }
    }
    while (blockEnd > i + 1 && (!lines[blockEnd - 1].trim() || lines[blockEnd - 1].trim().startsWith("#")))
      blockEnd -= 1;
    return { keyLine: i, endLine: blockEnd, valPart, isScalarOnSameLine: Boolean(valPart) && blockEnd === i + 1 };
  }
  return null;
}

function buildNestedBlock(keys: string[], value: unknown, baseIndent: number): string[] {
  let nested: unknown = value;
  for (let i = keys.length - 1; i >= 1; i -= 1) nested = { [keys[i]]: nested };
  return renderEntry(" ".repeat(baseIndent), baseIndent, keys[0], nested).split("\n");
}

function patchYamlPath(yamlText: string, path: ReadonlyArray<PathSeg>, del: boolean, value?: unknown): string {
  if (!path.length) return yamlText;
  const trimmed = yamlText.trim();
  const firstArr = path.findIndex((seg) => typeof seg === "number");
  if (trimmed.startsWith("{") || firstArr >= 0) {
    const parsed = parseYamlDocument(yamlText);
    if (!parsed.value) return yamlText;
    const updated = mutateAtPath(parsed.value, path, del, value);
    if (trimmed.startsWith("{")) return `${JSON.stringify(updated, null, 2)}\n`;
    if (firstArr === 0) return `${serializeYaml(updated)}\n`;
    const parentPath = path.slice(0, firstArr) as string[];
    return setYamlPath(yamlText, parentPath, getAtPath(updated, parentPath));
  }
  const strPath = path.map(String);
  const hadNewline = yamlText.endsWith("\n") || (!del && !trimmed);
  const lines = !trimmed ? [] : yamlText.replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n");
  const splice = (start: number, count: number, ...items: string[]) => {
    lines.splice(start, count, ...items);
    return `${lines.join("\n")}${hadNewline ? "\n" : ""}`;
  };
  let rangeStart = 0;
  let rangeEnd = lines.length;
  let indent = 0;
  for (let depth = 0; depth < strPath.length; depth += 1) {
    const seg = strPath[depth];
    const span = findMappingSpan(lines, rangeStart, rangeEnd, indent, seg);
    if (!span) {
      if (del) return yamlText;
      let insertAt = rangeEnd;
      while (insertAt > rangeStart && !lines[insertAt - 1].trim()) insertAt -= 1;
      return splice(insertAt, 0, ...buildNestedBlock(strPath.slice(depth), value, indent));
    }
    const spanLen = span.endLine - span.keyLine;
    const comment = splitComment(lines[span.keyLine])[1];
    if (depth === strPath.length - 1) {
      if (del) return splice(span.keyLine, spanLen);
      const rendered = renderEntry(" ".repeat(indent), indent, seg, value).split("\n");
      if (span.isScalarOnSameLine && comment && rendered.length === 1) rendered[0] = `${rendered[0]} ${comment}`;
      return splice(span.keyLine, spanLen, ...rendered);
    }
    if (span.valPart) {
      const rem = strPath.slice(depth + 1);
      if (span.valPart.startsWith("{")) {
        const rest = lines.slice(span.keyLine + 1, span.endLine).map((l) => splitComment(l)[0].trim());
        try {
          const existing = parseScalarOrFlow([span.valPart, ...rest].filter(Boolean).join(" "), span.keyLine + 1);
          if (isObj(existing)) {
            const updatedObj = mutateAtPath(existing, rem, del, value);
            if (del && JSON.stringify(updatedObj) === JSON.stringify(existing)) return yamlText;
            const rendered = renderEntry(" ".repeat(indent), indent, seg, updatedObj).split("\n");
            if (comment) rendered[0] = `${rendered[0]} ${comment}`;
            return splice(span.keyLine, spanLen, ...rendered);
          }
        } catch {
          /* fall through */
        }
      }
      if (del) return yamlText;
      const header = `${" ".repeat(indent)}${formatKey(seg)}:${comment ? ` ${comment}` : ""}`;
      return splice(span.keyLine, spanLen, header, ...buildNestedBlock(rem, value, indent + 2));
    }
    const firstChild = lines.slice(span.keyLine + 1, span.endLine).find((l) => splitComment(l)[0].trim());
    indent = firstChild ? indentOf(firstChild) : indent + 2;
    rangeStart = span.keyLine + 1;
    rangeEnd = span.endLine;
  }
  return yamlText;
}

export const setYamlPath = (yamlText: string, path: ReadonlyArray<PathSeg>, value: unknown) =>
  patchYamlPath(yamlText, path, false, value);
export const deleteYamlPath = (yamlText: string, path: ReadonlyArray<PathSeg>) => patchYamlPath(yamlText, path, true);

// --- Defaults & Curated Fallback Catalog ---

const STATIC = parseYamlDocument(`
runtime: { install_mode: easydel_setup, repo: erfanzar/EasyDeL, ref: main, resolved_commit: null,
  pin_ref: true, accelerator: auto, torch_cpu: true, extra_dependencies: [], extra_packages: [],
  python_imports: [], python_hooks: [], python_executable: python, config_filename: easydel-workflow.yaml,
  extra_elarge_args: [], custom_setup_script: null, setup_timeout_seconds: 1800, workspace: null }
hardware: { fleet: null, shape: null, pods: 1, zone: null, tpu_chips: null, priority_band: interactive,
  estimated_duration_seconds: 28800, max_retries: 10, max_failure_retries: 0, max_preemption_retries: 10,
  checkpointable: false, checkpoint_hook: null, checkpoint_output_uri: null, checkpoint_grace_seconds: 0,
  reclaim_policy: requeue, named_assets: [], cross_region_transfer_policy: null }
tracking: { auto_link_eyvan_track: true, experiment_id: null, run_group: null, run_tags: [],
  run_visibility: null, report_progress: true }
catalog: { etag: builtin-fallback, catalog_sha256: builtin-fallback, easydel_revision: workspace,
  schema_revision: workspace, trainers_by_family: {},
  elarge_schema: { root_keys: {}, sections: {}, auxiliary_roles: {}, enums: {},
    elarge_only_trainer_keys: [], elarge_environment_trainer_keys: [] },
  environments: { registered: [math_verify, python_tir, code_judge, swe_repo, terminal],
    harnesses: [local, kiri, docker, primehub] },
  tool_parsers: [hermes, qwen3_xml, llama3_json, mistral, deepseek_v3, openai],
  reasoning_parsers: [deepseek_r1, qwen3, qwq, granite],
  actions: { validate: { aliases: [], params: {} }, train: { aliases: [], params: {} },
    eval: { aliases: [], params: { tasks: {}, num_fewshot: { default: 0 }, output_path: {} } },
    serve: { aliases: [server], params: { host: { default: "0.0.0.0" }, port: { default: 11556 } } },
    serve_replica: { aliases: [], params: {} }, to_yaml: { aliases: [], params: {} },
    to_json: { aliases: [], params: {} } } }
cats:
  keys: [category, runner, default_max_tokens, default_temperature, grader, primary_metric,
    requires_code_execution, requires_docker, default_agent]
  m: [math, api, 32768, 0.6, math_expr, avg_at_k, false, false, null]
  s: [science, api, 16384, 0.6, mcqa, avg_at_k, false, false, null]
  c: [coding, api, 65536, 0.6, livecodebench, pass_at_k, true, false, null]
  a: [agentic, harbor, null, 0.6, harbor_verifier, pass_rate, true, true, claude-code]
  l: [lm_eval, lm_eval, null, 0.0, lm_eval, acc, false, false, null]
ov: { aime: { default_k: 8, grader: math_int }, k4: { default_k: 4 }, t8k: { default_max_tokens: 8192 },
  gpqa: { default_k: 4, default_max_tokens: 32768 }, hle: { default_max_tokens: 32768, grader: short_answer },
  if: { default_max_tokens: 8192, grader: ifeval }, ep: { default_max_tokens: 16384, grader: evalplus },
  an: { primary_metric: acc_norm }, em: { primary_metric: exact_match } }
secrets:
  env: [ANTHROPIC_API_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN,
    EYVAN_API_KEY, EYVAN_API_TOKEN, EYVAN_TOKEN, EYVAN_TRACK_TOKEN, GEMINI_API_KEY, GH_TOKEN,
    GITHUB_TOKEN, GITLAB_TOKEN, GOOGLE_API_KEY, HF_TOKEN, HUGGING_FACE_HUB_TOKEN, OPENAI_API_KEY,
    PRIME_API_KEY, WANDB_API_KEY]
  prefixes: [hf_, ghp_, gho_, ghu_, ghs_, ghr_, github_pat_, sk-, AIza, wandb_, eyv_, glpat-,
    AKIA, xoxb-, xoxp-, "-----BEGIN "]
  blocked: [esurge.distributed.distributed_auth_token, mixture.save.hub_token, serve.admin_key,
    serve.replicas.auth_token, serve_replica.auth_token]
  exact: [access_token, admin_key, api_key, auth_token, bearer_token, hub_token, password,
    private_key, refresh_token, secret, secret_key, token]
  nonSecret: [audio_token, bos_token, cls_token, eos_token, image_token, mask_token, pad_token,
    reasoning_end_token, reasoning_start_token, sep_token, stop_token, think_end_token,
    think_start_token, tool_call_end_token, tool_call_start_token, unk_token, video_token]
modes:
  sft: { label: SFT, desc: Supervised fine-tuning on chat or instruction datasets with sequence packing.,
    trainers: [sft, base, clm], baseCfg: { attn_softmax_dtype: fp32 },
    hf: { data_files: trl-lib/Capybara, content_field: messages, pack_tokens: true },
    loader: { dtype: bf16, param_dtype: bf16, precision: default },
    trainer: { trainer_type: sft, learning_rate: 2e-5, total_batch_size: 32, max_length: 4096,
      optimizer: adamw, scheduler: cosine, warmup_steps: 100 } }
  preference: { label: Preference,
    desc: "Offline & online preference alignment (DPO, ORPO, CPO, KTO, BCO, XPO, Nash-MD).",
    trainers: [dpo, orpo, cpo, kto, bco, online_dpo, tpo, nash-md, xpo], baseCfg: {},
    hf: { data_files: trl-lib/ultrafeedback_binarized },
    trainer: { trainer_type: dpo, beta: 0.1, loss_type: sigmoid, learning_rate: 1e-6,
      total_batch_size: 32, max_length: 2048, max_prompt_length: 1024, optimizer: adamw } }
  online_rl: { label: Online RL / ORL,
    desc: "Rollout-based RL with eSurge generation (GRPO, GSPO, GFPO, GDPO, PPO, RLOO, SAO, RLVR).",
    trainers: [grpo, gspo, gspo_token, gfpo, gdpo, gmpo, dppo, rloo, reinforce_plus_plus, ppo,
      vapo, sao, compaction_rl, async_grpo, rlvr, papo, nemo_gym, sdpo, sdft, ssd], baseCfg: {},
    es: { max_model_len: 4096, max_num_seqs: 64 }, hf: { data_files: openai/gsm8k },
    trainer: { trainer_type: grpo, loss_type: grpo, num_generations: 8, beta: 0.04, learning_rate: 1e-6,
      total_batch_size: 16, max_prompt_length: 1024, max_completion_length: 1024, temperature: 0.7,
      esurge_importance_sampling_mode: token_icepop, environment: math_verify, optimizer: adamw, save_steps: 100 } }
  agent_flow: { label: AgentFlow,
    desc: "Multi-turn agentic RL over local, Kiri, Docker, or PrimeHub environments.",
    trainers: [agent_flow], noEpochs: true, baseCfg: {},
    es: { max_model_len: 8192, max_num_seqs: 64, parsing: { tool_parser: hermes } },
    trainer: { trainer_type: agent_flow, base_trainer_type: gspo, environment: python_tir,
      environment_backend: local, max_turns: 6, context_mode: chat, reward_mode: final,
      per_turn_max_tokens: 1024, num_generations: 8, learning_rate: 2e-6, total_batch_size: 16, save_steps: 100 } }
  distillation: { label: Distillation,
    desc: "Teacher-to-student knowledge distillation (GKD, On-Policy Distillation, SeqKD, GOLD, MiniLLM).",
    trainers: [distillation, gkd, on_policy_distillation, seq_kd, sparse_distillation, gold, minillm, speculative_decoding],
    hf: { data_files: trl-lib/Capybara, content_field: messages },
    model: { name_or_path: Qwen/Qwen3-1.7B, task: causal-language-model },
    teacher_model: { name_or_path: Qwen/Qwen3-8B, task: causal-language-model },
    trainer: { trainer_type: distillation, temperature: 2.0, alpha: 0.9, learning_rate: 2e-5,
      total_batch_size: 32, max_length: 4096 } }
  reward: { label: Reward / PRM, desc: "Scalar reward models, process reward models (PRM), and text embedding models.",
    trainers: [reward, prm, embedding], hf: { data_files: trl-lib/ultrafeedback_binarized },
    model: { name_or_path: Qwen/Qwen3-8B, task: sequence-classification, extra_kwargs: { num_labels: 1 } },
    trainer: { trainer_type: reward, learning_rate: 1e-5, total_batch_size: 32, max_length: 2048 } }
  eval: { label: Eval, desc: Benchmark evaluation with lm-evaluation-harness backed by eSurge.,
    trainers: [], tp: true, es: { max_model_len: 8192, max_num_seqs: 64 },
    eval: { max_new_tokens: 2048, temperature: 0.0, apply_chat_template: true },
    actions: [validate, { eval: { tasks: [gsm8k], num_fewshot: 5, output_path: eval_results.json } }] }
  serve: { label: eSurge Serve,
    desc: "OpenAI-compatible eSurge inference server (single-engine, multi-host ZMQ, or DP replicas).",
    trainers: [], tp: true, defActs: [validate, { serve: { host: "0.0.0.0", port: 11556 } }],
    es: { max_model_len: 8192, max_num_seqs: 128, rt: { async_scheduling: true, overlap_execution: true },
      cache: { page_size: 128 }, parsing: { tool_parser: null, reasoning_parser: null } },
    actions: [validate, { serve: { host: "0.0.0.0", port: 11556, enable_function_calling: true } }] }
  custom: { label: Custom Pipeline,
    desc: "Composable multi-stage pipeline combining training, eval, serving, and custom Python steps.",
    trainers: [sft, grpo, gspo, dpo, agent_flow], hf: { data_files: trl-lib/Capybara, content_field: messages },
    trainer: { trainer_type: sft, learning_rate: 2e-5, total_batch_size: 32, max_length: 4096, optimizer: adamw },
    actions: [validate, train, { eval: { tasks: [gsm8k], num_fewshot: 5 } }] }
`).value!;
export const createDefaultRuntime = () => structuredClone(STATIC.runtime) as T.EasyDeLRuntimeSpec;
export const createDefaultHardware = () => structuredClone(STATIC.hardware) as T.WorkflowHardwareTemplate;
export const createDefaultTracking = () => structuredClone(STATIC.tracking) as T.WorkflowTrackingTemplate;

const CAT_TUPLES = STATIC.cats as Record<string, unknown[]>;
const OV = STATIC.ov as Record<string, Partial<T.EasyDeLBenchmarkSpec>>;
const BENCH_KEYS = CAT_TUPLES.keys as string[];

export const BUILTIN_EASYDEL_BENCHMARKS: T.EasyDeLBenchmarkSpec[] = `
m|aime24|AIME 2024|HuggingFaceH4/aime_2024|30|aime_2024 aime-2024|aime|30 American Invitational Mathematics Examination 2024 competition problems with integer answers.
m|aime25|AIME 2025|opencompass/AIME2025|30|aime_2025 aime-2025|aime|30 AIME 2025 I and II competition problems with integer answers.
m|amc23|AMC 2023|math-ai/amc23|40|amc_2023 amc-23|k4|40 American Mathematics Competitions 2023 problems with symbolic and numeric answers.
m|math500|MATH-500|HuggingFaceH4/MATH-500|500|math_500 math-500||500 competition mathematics problems spanning seven subjects from the Hendrycks MATH benchmark.
m|hmmt_feb25|HMMT Feb 2025|MathArena/hmmt_feb_2025|30|hmmt_feb_2025 hmmt25|k4|30 Harvard-MIT Mathematics Tournament February 2025 competition problems.
m|olympiadbench_math|OlympiadBench Math (EN)|Hothan/OlympiadBench||olympiadbench olympiad_bench_math||English open-ended text-only competition mathematics problems (OE_TO_maths_en_COMP).
m|gsm8k_cot|GSM8K (CoT API)|openai/gsm8k|1319|gsm8k-cot|t8k|1,319 grade-school math word problems evaluated with chain-of-thought reasoning over chat API.
s|gpqa_diamond|GPQA Diamond|Idavidrein/gpqa|198|gpqa-diamond|gpqa|198 PhD-level biology, chemistry, and physics multiple-choice questions (gpqa_diamond split).
s|mmlu_pro|MMLU-Pro|TIGER-Lab/MMLU-Pro|12032|mmlu-pro||12,032 reasoning-focused 10-way multiple-choice questions across 14 academic disciplines.
s|supergpqa|SuperGPQA|m-a-p/SuperGPQA|26529|super_gpqa super-gpqa||26,529 graduate-level 10-way multiple-choice questions across 285 disciplines.
s|hle_text|Humanity's Last Exam (Text)|cais/hle||hle hle-text|hle|Text-only subset of Humanity's Last Exam frontier research questions.
s|ifeval|IFEval|google/IFEval|541|if_eval if-eval|if|541 instruction-following prompts with programmatic verifiable formatting and content constraints.
c|lcb_v6|LiveCodeBench v6|livecodebench/code_generation_lite|175|livecodebench_v6 lcb-v6||175 competitive programming problems from LiveCodeBench test6.jsonl graded by real execution.
c|livecodebench|LiveCodeBench (v5 + v6)|livecodebench/code_generation_lite||lcb lcb_v5_v6||Combined LiveCodeBench test5.jsonl and test6.jsonl competitive programming suite with execution.
c|humaneval_plus|HumanEval+|evalplus/humanevalplus|164|humaneval+ humaneval-plus|ep|164 Python function synthesis problems with EvalPlus expanded unit test suites.
c|mbpp_plus|MBPP+|evalplus/mbppplus|378|mbpp+ mbpp-plus|ep|378 practical Python programming problems with EvalPlus expanded unit test suites.
a|deep_swe_1_1|DeepSWE 1.1|datacurve/deep-swe-1-1|113|deep-swe-1-1 deepswe_1_1 deepswe||113 multi-language feature software engineering tasks executed in Docker via Harbor.
a|terminal_bench_2_1|Terminal-Bench 2.1|terminal-bench/terminal-bench-2-1|89|terminal-bench-2-1 terminal_bench tbench_2_1||89 end-to-end Linux terminal, systems, and DevOps tasks executed in Docker via Harbor.
a|swe_bench_pro|SWE-bench Pro|cais/swebenchpro|731|swe-bench-pro swebenchpro swebench_pro||731 multi-language repository-level software engineering tasks executed in Docker via Harbor.
a|swe_bench_verified|SWE-bench Verified|swebench-verified|500|swe-bench-verified swebench_verified swebench-verified||500 human-verified Python repository bug-fixing tasks executed in Docker via Harbor.
l|mmlu|MMLU||14042|||Massive Multitask Language Understanding 57-subject multiple-choice benchmark via lm-eval.
l|hellaswag|HellaSwag||10042||an|Commonsense natural language inference completion benchmark via lm-eval.
l|arc_challenge|ARC-Challenge||1172||an|AI2 Reasoning Challenge difficult grade-school science multiple-choice benchmark via lm-eval.
l|winogrande|WinoGrande||1267|||Large-scale adversarial Winograd schema commonsense coreference benchmark via lm-eval.
l|bbh|BIG-Bench Hard||6511||em|23 challenging BIG-Bench reasoning tasks evaluated via lm-evaluation-harness.
l|truthfulqa_mc2|TruthfulQA MC2||817|||TruthfulQA multi-true normalized probability truthfulness benchmark via lm-eval.
l|gsm8k|GSM8K (lm-eval)||1319||em|Grade-school math word problems evaluated via lm-evaluation-harness.
l|piqa|PIQA||1838||an|Physical Interaction QA commonsense benchmark via lm-evaluation-harness.
l|boolq|BoolQ||3270|||Yes/no reading comprehension questions from naturally occurring queries via lm-eval.
`
  .split("\n")
  .flatMap((row) => {
    if (!row.trim()) return [];
    const [cat, id, display_name, ds, num, al, ovKey, description] = row.split("|");
    const base = Object.fromEntries(BENCH_KEYS.map((k, i) => [k, CAT_TUPLES[cat][i]]));
    const meta = { id, display_name, description, dataset: ds || id, num_items: num ? Number(num) : null };
    return [
      {
        ...base,
        ...meta,
        aliases: al ? al.split(" ") : [],
        default_k: 1,
        default_top_p: 0.95,
        ...OV[ovKey],
      } as T.EasyDeLBenchmarkSpec,
    ];
  });

const BENCHMARKS_BY_CAT: Record<string, T.EasyDeLBenchmarkSpec[]> = {};
for (const b of BUILTIN_EASYDEL_BENCHMARKS) (BENCHMARKS_BY_CAT[b.category] ??= []).push(b);

const BUILTIN_MODES: Record<string, T.EasyDeLModePreset> = Object.fromEntries(
  Object.entries(asMap(STATIC.modes)).map(([id, raw]) => {
    const { label, desc, trainers, tp, noEpochs, defActs, baseCfg, es, hf, ...rest } = asMap(raw);
    const trainerList = trainers as string[];
    const actions = (rest.actions as Array<string | AnyObj>) ?? ["validate", "train"];
    const esM = asMap(es);
    const { pack_tokens, ...hfInform } = asMap(hf);
    const dims = tp ? [1, 1, 1, 1, -1, 1] : [1, 1, -1, 1, 1, 1];
    const tpl: AnyObj = {
      model: rest.model ?? { name_or_path: "Qwen/Qwen3-8B", task: "causal-language-model" },
      loader: rest.loader ?? { dtype: "bf16", param_dtype: "bf16" },
      sharding: { axis_dims: dims, axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"], auto_shard_model: true },
    };
    if (baseCfg)
      tpl.base_config = {
        values: { attn_mechanism: "auto", gradient_checkpointing: "nothing_saveable", ...asMap(baseCfg) },
      };
    if (es)
      tpl.esurge = {
        runtime: { max_model_len: esM.max_model_len, max_num_seqs: esM.max_num_seqs, ...asMap(esM.rt) },
        cache: { hbm_utilization: 0.85, ...asMap(esM.cache), enable_prefix_caching: true },
        ...(esM.parsing ? { parsing: esM.parsing } : {}),
      };
    if (hf)
      tpl.mixture = {
        informs: [{ type: "huggingface", split: "train", ...hfInform }],
        ...(pack_tokens ? { pack_tokens } : {}),
      };
    Object.assign(tpl, rest, { actions: structuredClone(actions) });
    if (isObj(tpl.trainer))
      tpl.trainer = {
        gradient_accumulation_steps: 1,
        save_directory: "EasyDeL-Checkpoints",
        save_steps: 250,
        ...(noEpochs ? {} : { num_train_epochs: 1 }),
        ...tpl.trainer,
      };
    const preset: T.EasyDeLModePreset = {
      id,
      label: String(label),
      description: String(desc),
      default_trainer: trainerList[0] ?? null,
      trainers: trainerList,
      default_actions: (defActs as Array<string | AnyObj>) ?? actions,
      template: tpl,
    };
    return [id, preset];
  }),
);

const TRAINER_ROWS = `
sft|SFTConfig|sft|Supervised Fine-Tuning
dpo|DPOConfig|preference|Direct Preference Optimization
orpo|ORPOConfig|preference|Odds Ratio Preference Optimization
cpo|CPOConfig|preference|Contrastive Preference Optimization
kto|KTOConfig|preference|Kahneman-Tversky Optimization
grpo|GRPOConfig|online_rl|Group Relative Policy Optimization
gspo|GSPOConfig|online_rl|Group Sequence Policy Optimization
gfpo|GFPOConfig|online_rl|Group Filtered Policy Optimization
gdpo|GDPOConfig|online_rl|Group Decoupled Policy Optimization
rloo|RLOOConfig|online_rl|REINFORCE Leave-One-Out
ppo|PPOConfig|online_rl|Proximal Policy Optimization
sao|SAOConfig|online_rl|Self-Alignment Optimization
agent_flow|AgentFlowConfig|agent_flow|Multi-turn Agentic RL
distillation|DistillationConfig|distillation|Knowledge Distillation
gkd|GKDConfig|distillation|Generalized Knowledge Distillation
on_policy_distillation|OnPolicyDistillationConfig|distillation|On-Policy Distillation
reward|RewardConfig|reward|Scalar Reward Model Training
prm|PRMConfig|reward|Process Reward Model Training
embedding|EmbeddingConfig|reward|Contrastive Embedding Training
`
  .split("\n")
  .flatMap((row) => {
    if (!row.trim()) return [];
    const [id, c, family, summary] = row.split("|");
    return [{ id, class: c, module: "easydel.trainers", family, summary, elarge_trainer_type: id }];
  });

export const BUILTIN_EASYDEL_CATALOG: T.EasyDeLCatalogResponse = {
  ...(STATIC.catalog as unknown as T.EasyDeLCatalogResponse),
  modes: BUILTIN_MODES,
  trainers: TRAINER_ROWS,
  benchmarks: BUILTIN_EASYDEL_BENCHMARKS,
  benchmarks_by_category: BENCHMARKS_BY_CAT,
};

export const catalogEntryId = (entry: string | { id?: string; name?: string }): string =>
  typeof entry === "string" ? entry : (entry.id ?? entry.name ?? "");
export const catalogEntrySummary = (entry: string | { summary?: string }): string | undefined =>
  typeof entry === "string" ? undefined : entry.summary;
export const templateForMode = (mode: T.EasyDeLWorkflowMode, catalog: T.EasyDeLCatalogResponse | null | undefined) =>
  structuredClone(catalog?.modes?.[mode]?.template ?? BUILTIN_MODES[mode]?.template ?? BUILTIN_MODES.sft.template);

// --- Instant Client-Side Secret Literal Guard (mirrors backend security.py) ---

const SECRET_LISTS = STATIC.secrets as Record<string, string[]>;
const SECRET_PREFIXES = SECRET_LISTS.prefixes;
const [SENSITIVE_ENV_NAMES, BLOCKED_YAML_KEYS, SENSITIVE_YAML_EXACT_KEYS, NON_SECRET_TOKEN_KEYS] =
  "env,blocked,exact,nonSecret".split(",").map((k) => new Set(SECRET_LISTS[k]));
const SENSITIVE_ENV_SUFFIX_RE = /(?:_TOKEN|_API_KEY|_SECRET|_SECRET_KEY|_PASSWORD|_PRIVATE_KEY|_ACCESS_KEY)$/i;
const SENSITIVE_YAML_SUFFIX_RE = /(?:_token|_api_key|_secret|_secret_key|_password|_private_key)$/i;
const ENV_PLACEHOLDER_RE = /^\$\{[A-Za-z_][A-Za-z0-9_]*\}$/;
const URL_CREDS_RE = /(?:git\+)?https?:\/\/[^/\s@]+@/i;

const isSensitiveKey = (key: string) => {
  const k = key.trim().toLowerCase();
  return !NON_SECRET_TOKEN_KEYS.has(k) && (SENSITIVE_YAML_EXACT_KEYS.has(k) || SENSITIVE_YAML_SUFFIX_RE.test(k));
};
const normalizeBlockPath = (path: string) => {
  const parts = path
    .replace(/\[\d+\]/g, "")
    .split(".")
    .filter(Boolean);
  if (["config", "elarge_model", "elm"].includes(parts[0])) parts.shift();
  if (parts[0] === "actions") parts.shift();
  return parts.join(".");
};
const looksLikeSecret = (val: string) => {
  let t = val.trim();
  if (!t || ENV_PLACEHOLDER_RE.test(t)) return false;
  if (t.toLowerCase().startsWith("bearer ")) t = t.slice(7).trim();
  return SECRET_PREFIXES.some((p) => t.startsWith(p));
};
const hasSecretInText = (text: string) =>
  text.includes("-----BEGIN ") ||
  text
    .split(/[\s"'=;,()]+/)
    .some((tok) => tok && !ENV_PLACEHOLDER_RE.test(tok) && SECRET_PREFIXES.some((p) => tok.startsWith(p)));

const MSG = {
  url: (s: string, tail = "") => `${s} must not embed URL credentials.${tail}`,
  tok: (s: string, tail = " Move it to Secret Mounts.") => `${s} looks like a plaintext API token.${tail}`,
  blk: (p: string) =>
    `Plaintext secret in '${p}' is blocked. Use a \${ENV_VAR} placeholder and bind it in Secret Mounts instead.`,
  yUrl: (p: string) => `URL at '${p}' must not embed credentials. Bind credentials via Secret Mounts instead.`,
  hBlk: (n: string) =>
    `Default value for sensitive hook input '${n}' is blocked. Use a \${ENV_VAR} placeholder backed by Secret Mounts.`,
  git: "Git repository URL must not embed credentials. Use an Auth Secret Mount (e.g. GH_TOKEN) instead.",
  env: (k: string) => `'${k}' must be bound in Secret Mounts (secret://...), never in plaintext Environment.`,
  eTok: (k: string) => `Value for '${k}' looks like a plaintext token. Bind it via Secret Mounts instead.`,
  sUrl: "Custom setup script must not embed URL credentials. Reference Secret Mounts via environment variables.",
  sTok: "Custom setup script appears to contain a plaintext API token. Inject it via Secret Mounts instead.",
};

export function scanClientSecrets(
  elargeConfig: AnyObj | null,
  environment: Record<string, string>,
  runtime: Partial<T.EasyDeLRuntimeSpec>,
): ClientSecretFinding[] {
  const findings: ClientSecretFinding[] = [];
  const add = (code: string, path: string, message: string) => findings.push({ code, path, message });
  const checkStr = (val: string | null | undefined, path: string, subj: string, code: string, multi = false) => {
    if (typeof val !== "string" || !val.trim()) return;
    if (URL_CREDS_RE.test(val)) add("embedded_url_credentials", path, MSG.url(subj));
    else if (multi ? hasSecretInText(val) : looksLikeSecret(val)) add(code, path, MSG.tok(subj));
  };
  const checkRepo = (repo: string | null | undefined, path: string) => {
    if (!repo?.trim()) return;
    if (URL_CREDS_RE.test(repo)) add("embedded_git_credentials", path, MSG.git);
    else if (looksLikeSecret(repo))
      add("secret_prefix_in_repo", path, MSG.tok(`Value at '${path}'`, " Use an Auth Secret Mount instead."));
  };
  const scanObj = (obj: unknown, prefix: string): void => {
    if (!obj || typeof obj !== "object") return;
    const visit = (val: unknown, path: string, key?: string) => {
      if (typeof val === "string") {
        const t = val.trim();
        if (!t || ENV_PLACEHOLDER_RE.test(t)) return;
        if (key !== undefined && (BLOCKED_YAML_KEYS.has(normalizeBlockPath(path)) || isSensitiveKey(key)))
          add("secret_literal_in_yaml", path, MSG.blk(path));
        else if (URL_CREDS_RE.test(t)) add("embedded_url_credentials", path, MSG.yUrl(path));
        else if (looksLikeSecret(t)) add("secret_prefix_in_yaml", path, MSG.tok(`Value at '${path}'`));
      } else if (val && typeof val === "object") scanObj(val, path);
    };
    if (Array.isArray(obj)) obj.forEach((item, i) => visit(item, `${prefix}[${i}]`));
    else for (const [k, v] of Object.entries(obj as AnyObj)) visit(v, prefix ? `${prefix}.${k}` : k, k);
  };

  if (elargeConfig) scanObj(elargeConfig, "");
  for (const [k, v] of Object.entries(environment)) {
    const p = `environment.${k}`;
    if (SENSITIVE_ENV_NAMES.has(k.toUpperCase()) || SENSITIVE_ENV_SUFFIX_RE.test(k))
      add("sensitive_env_var", p, MSG.env(k));
    else if (looksLikeSecret(v)) add("secret_prefix_in_env", p, MSG.eTok(k));
    else if (URL_CREDS_RE.test(v))
      add("embedded_url_credentials", p, MSG.url(`Value for '${k}'`, " Bind it via Secret Mounts instead."));
  }
  checkRepo(runtime.repo, "runtime.repo");
  (runtime.extra_packages ?? []).forEach((pkg, i) => {
    checkRepo(pkg.repo, `runtime.extra_packages[${i}].repo`);
    const p = `runtime.extra_packages[${i}].package_spec`;
    checkStr(pkg.package_spec, p, `Package spec at '${p}'`, "secret_prefix_in_package_spec", true);
  });
  (runtime.python_hooks ?? []).forEach((hook, i) => {
    if (hook.inputs && typeof hook.inputs === "object") scanObj(hook.inputs, `runtime.python_hooks[${i}].inputs`);
    (hook.input_schema ?? []).forEach((field, j) => {
      const p = `runtime.python_hooks[${i}].input_schema[${j}].default`;
      if (typeof field.default === "string") {
        const t = field.default.trim();
        if (!t || ENV_PLACEHOLDER_RE.test(t)) return;
        if (isSensitiveKey(field.name)) add("secret_literal_in_hook", p, MSG.hBlk(field.name));
        else checkStr(t, p, `Default value at '${p}'`, "secret_prefix_in_hook");
      } else if (field.default && typeof field.default === "object") scanObj(field.default, p);
    });
  });
  const s = runtime.custom_setup_script;
  if (typeof s === "string" && s.trim()) {
    if (URL_CREDS_RE.test(s)) add("embedded_url_credentials", "runtime.custom_setup_script", MSG.sUrl);
    else if (hasSecretInText(s)) add("secret_prefix_in_setup_script", "runtime.custom_setup_script", MSG.sTok);
  }
  (runtime.extra_dependencies ?? []).forEach((dep, i) =>
    checkStr(
      dep,
      `runtime.extra_dependencies[${i}]`,
      `Extra dependency at 'runtime.extra_dependencies[${i}]'`,
      "secret_prefix_in_dependency",
      true,
    ),
  );
  return findings;
}

/** Estimate total chips for a shape like `v5p-128`, `v6e-8`, `h100-8`, `a100-4`. */
export function inferShapeChips(shape: string | null | undefined, pods = 1): number | null {
  if (!shape) return null;
  const match = /-(\d+)$/.exec(shape.trim());
  const perSlice = match ? Number(match[1]) : 0;
  if (!Number.isFinite(perSlice) || perSlice <= 0) return null;
  const chipsPerSlice = /^(?:v4|v5p)-/i.test(shape.trim()) ? Math.max(1, Math.floor(perSlice / 2)) : perSlice;
  return chipsPerSlice * Math.max(1, pods);
}
