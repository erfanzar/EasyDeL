// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  Boxes,
  Code2,
  Cpu,
  Database,
  Flame,
  GitBranch,
  type LucideIcon,
  Plus,
  Rocket,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { type ReactNode, useState } from "react";

import { getAtPath } from "./yamlSync";

export type Path = Array<string | number>;
export type Opt = string | readonly [string, string, string?];
export type Opts = string | ReadonlyArray<Opt>;
export type Ch = { target: { value: string } };
type SetP = (p: Path, v: unknown) => void;
type DelP = (p: Path) => void;
export type FieldBinding = { get: (p: Path) => unknown; set: SetP; del: DelP };
export type FieldDef = Partial<Record<"aria" | "ph" | "def" | "flags", string> & Record<"desc" | "hint", ReactNode>> & {
  kind: "t" | "n" | "c" | "s" | "b";
  path: Path;
  label: ReactNode;
  options?: Opts;
  list?: [string, ReadonlyArray<string | { id: string; label?: string }>];
  format?: (v: unknown) => string;
  parse?: (raw: string) => unknown;
  onRaw?: (raw: string) => void;
};
export type ParamRowItem = Partial<Record<"type" | "help", string> & Record<"choicesAllowList" | "typed", boolean>> & {
  key: string;
  path: Path;
  label: string;
  defaultVal?: unknown;
  choices?: unknown[];
};

export const asObj = (v: unknown) =>
  v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
export const strVal = (v: unknown, fb = "") => (typeof v === "string" ? v : v == null ? fb : String(v));
export const numStr = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? String(v) : "");
export const splitCsv = (raw: string) => raw.split(",").flatMap((s) => (s.trim() ? [s.trim()] : []));
export const rows = (s: string) => s.split("\n").flatMap((l) => (l.trim() ? [l.trim().split("|")] : []));
export const pairs = (s: string) => s.split("|").map((x) => x.split("=") as [string, string]);
export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
export const slugify = (s: string) => s.toLowerCase().replace(/[^a-z0-9_]+/g, "_");
export const groupBy = <T,>(items: ReadonlyArray<T>, key: (x: T) => string) => {
  const m = new Map<string, T[]>();
  for (const x of items) m.set(key(x), [...(m.get(key(x)) ?? []), x]);
  return [...m.entries()];
};
export const opt = (v: string, l = v, t?: string) => (
  <option key={v} value={v} title={t}>
    {l}
  </option>
);

export function setNumericPath(set: SetP, del: DelP, path: Path, raw: string) {
  if (!raw.trim()) return del(path);
  const n = Number(raw);
  if (Number.isFinite(n)) set(path, n);
}

export function pathBinding(cfg: Record<string, unknown>, set: SetP, del: DelP, prefix?: string): FieldBinding {
  const full = (p: Path) => (prefix ? [prefix, ...p] : p);
  return { get: (p) => getAtPath(cfg, full(p)), set: (p, v) => set(full(p), v), del: (p) => del(full(p)) };
}

export const objBinding = <T extends object>(obj: T, onPatch: (patch: Partial<T>) => void): FieldBinding => ({
  get: ([k]) => (obj as Record<string, unknown>)[String(k)],
  set: ([k], v) => onPatch({ [k]: v } as Partial<T>),
  del: ([k]) => onPatch({ [k]: null } as Partial<T>),
});

const splitOnce = (s: string, sep: string): [string, string] => {
  const i = s.indexOf(sep);
  return i >= 0 ? [s.slice(0, i), s.slice(i + 1)] : [s, s];
};
const pref = (toks: string[], p: string) => toks.find((t) => t.startsWith(p))?.slice(p.length);
const parseOpts = (opts?: Opts): Array<readonly [string, string, string?]> =>
  !opts
    ? []
    : typeof opts !== "string"
      ? opts.map((o) => (typeof o === "string" ? [o, o] : o))
      : opts.split(";").map((s) => splitOnce(s, "="));

/** Parse pipe-delimited field rows: `kind | path | label[~aria] | phOrDef | flags | extra`. */
export function fields(
  table: string,
  overrides?: Record<string, Partial<FieldDef> & { show?: boolean }>,
  when?: Record<string, boolean>,
): FieldDef[] {
  return rows(table).flatMap((cols) => {
    const [kind, rawPath, rawLabel = "", phDef = "", flags = "", extra = ""] = cols.map((s) => s.trim());
    const [toks, ov] = [flags.split(" "), overrides?.[rawPath]];
    const wKey = pref(toks, "when:");
    if (!kind || ov?.show === false || (wKey && !when?.[wKey])) return [];
    const [label, aria] = splitOnce(rawLabel, "~").map((s) => s.trim());
    const [isSel, e] = [kind === "s", extra || undefined];
    const ex = isSel ? { options: e } : kind === "b" ? { desc: e } : { hint: e };
    const def = isSel ? phDef || undefined : pref(toks, "def:");
    const ph = !isSel && phDef ? phDef : undefined;
    const base = {
      kind: kind as FieldDef["kind"],
      path: rawPath.split("."),
      label,
      aria,
      ph,
      def,
      flags: flags || undefined,
    };
    return [{ ...base, ...ex, ...ov }];
  });
}

function readVal(s: FieldDef, cur: unknown, numText: boolean): string {
  if (s.format) return s.format(cur);
  if (s.kind === "c") return Array.isArray(cur) ? (cur as string[]).join(", ") : "";
  if (numText) return cur != null ? String(cur) : "";
  return s.kind === "n" ? numStr(cur) : strVal(cur) || s.def || "";
}

const optEl = (o: string | { id: string; label?: string }) =>
  typeof o === "string" ? <option key={o} value={o} /> : <option key={o.id} value={o.id} label={o.label} />;

function renderField(s: FieldDef, bind: FieldBinding, readOnly?: boolean) {
  const toks = (s.flags ?? "").split(" ").filter(Boolean);
  const has = (t: string) => toks.includes(t);
  const [bounds = "", step] = (toks.find((t) => t.includes("..") || t.startsWith("/")) ?? "").split("/");
  const [min, max] = bounds.includes("..") ? bounds.split("..") : [bounds, ""];
  const [delPath, rowsN] = [pref(toks, "del:"), Number(pref(toks, "rows:")) || undefined];
  const [del, emptyNull, numText] = [has("del") || Boolean(delPath), has("null"), has("numText")];
  const [key, cur, cls, delTarget] = [
    s.path.join("."),
    bind.get(s.path),
    has("wide") ? " field-wide" : "",
    delPath ? delPath.split(".") : s.path,
  ];
  if (s.kind === "b") {
    const onC = (c: boolean) => (!c && del ? bind.del(delTarget) : bind.set(s.path, c));
    const chk = has("on") ? cur !== false : Boolean(cur);
    return (
      <label key={key} className={`checkbox-field${cls}`}>
        <input type="checkbox" disabled={readOnly} checked={chk} onChange={(e) => onC(e.target.checked)} />
        <span>
          <strong>{s.label}</strong>
          <small>{s.desc}</small>
        </span>
      </label>
    );
  }
  const write = (raw: string) => {
    if (s.onRaw) return s.onRaw(raw);
    if (s.parse) return bind.set(s.path, s.parse(raw));
    if (s.kind === "c") {
      const items = splitCsv(raw);
      return items.length ? bind.set(s.path, items) : bind.del(delTarget);
    }
    if (s.kind === "n" || numText) return setNumericPath(bind.set, bind.del, s.path, raw);
    const v = has("trim") ? raw.trim() : raw;
    if (!v && del) bind.del(delTarget);
    else bind.set(s.path, !v && emptyNull ? null : v);
  };
  const onChange = (e: Ch) => write(e.target.value);
  const base = { "aria-label": s.aria ?? key, disabled: readOnly, value: readVal(s, cur, numText), onChange };
  const inBase = { ...base, required: has("req"), placeholder: s.ph };
  const range = { min: min || undefined, max: max || undefined, step: step || undefined };
  const type = numText ? "text" : s.kind === "n" ? "number" : undefined;
  const ctrl =
    s.kind === "s" ? (
      <select {...base}>{parseOpts(s.options).map(([v, l, t]) => opt(v, l, t))}</select>
    ) : rowsN ? (
      <textarea {...inBase} rows={rowsN} />
    ) : (
      <input {...inBase} {...range} type={type} list={s.list?.[0]} />
    );
  return (
    <label key={key} className={`field${cls}`}>
      <span>{s.label}</span>
      {ctrl}
      {s.list && <datalist id={s.list[0]}>{s.list[1].map(optEl)}</datalist>}
      {s.hint && <small className="field-hint">{s.hint}</small>}
    </label>
  );
}

type GridP = { specs: ReadonlyArray<FieldDef>; bind: FieldBinding; className?: string; after?: ReactNode } & Partial<
  Record<"readOnly" | "bare", boolean>
>;
export const FieldGrid = (p: GridP) => {
  const body = (
    <>
      {p.specs.map((s) => renderField(s, p.bind, p.readOnly))}
      {p.after}
    </>
  );
  return p.bare ? body : <div className={p.className ?? "form-grid form-grid-two"}>{body}</div>;
};

export const NODE_ICONS = {
  code: GitBranch,
  hooks: Code2,
  model: Boxes,
  data: Database,
  train: Flame,
  stage2: Rocket,
  infra: Cpu,
} as const;
const NODE_COPY = Object.fromEntries(
  rows(`code|wf-icon-code|Code & Libraries|EasyDeL base version plus custom Git repos at any commit hash or PyPI packages.
hooks|wf-icon-hook|Python Imports & Callable Hooks|Import custom modules to register optimizers/models, or call Python functions with typed GUI inputs.
model|wf-icon-model|Model, Sharding & Quantization|Primary checkpoint, precision triple, 6-axis mesh, auxiliary roles, and PTQ/QAT settings.
data|wf-icon-hook|Data Mixture & RL Environments|EasyData dataset sources, sequence packing, and Online RL / AgentFlow environments.
train|wf-icon-flow|Trainer & Algorithm|
stage2|wf-icon-flow|Eval, eSurge Serving & Actions|Configure eSurge runtime/cache/parsers, benchmark evaluation tasks, and pipeline actions.
infra|wf-icon-infra|Hardware, Telemetry & Secrets|Fleet hardware shape, Spot checkpointing, Eyvan run tracking, and secret mounts.`).map(
    ([id, ...rest]) => [id, rest],
  ),
) as Record<keyof typeof NODE_ICONS, [string, string, string]>;

export function Header(p: { kind: keyof typeof NODE_ICONS; desc?: ReactNode }) {
  const [Icon, [cls, title, defDesc]] = [NODE_ICONS[p.kind], NODE_COPY[p.kind]];
  return (
    <div className="wf-inspector-header">
      <span className={`wf-inspector-icon ${cls}`}>
        <Icon size={15} aria-hidden="true" />
      </span>
      <div>
        <h3>{title}</h3>
        <p>{p.desc ?? defDesc}</p>
      </div>
    </div>
  );
}

type CardP = { title: ReactNode; specs?: ReadonlyArray<FieldDef>; bind?: FieldBinding; readOnly?: boolean } & Partial<
  Record<"hint" | "action" | "children" | "after", ReactNode>
>;
export function Card(p: CardP) {
  const head = (
    <>
      <div className="wf-section-title">{p.title}</div>
      {p.hint && <small className="field-hint">{p.hint}</small>}
    </>
  );
  const top = p.action ? (
    <div className="wf-section-head-row">
      {p.hint ? <div>{head}</div> : head}
      {p.action}
    </div>
  ) : (
    head
  );
  return (
    <div className="wf-section-card">
      {top}
      {p.specs && p.bind && <FieldGrid specs={p.specs} bind={p.bind} readOnly={p.readOnly} after={p.after} />}
      {p.children}
    </div>
  );
}

export const Alert = (p: { children: ReactNode; wide?: boolean; icon?: LucideIcon | boolean }) => {
  const Icon = p.icon === false ? null : typeof p.icon === "boolean" || !p.icon ? AlertTriangle : p.icon;
  return (
    <div className={`form-error${p.wide ? " field-wide" : ""}`} role="alert">
      {Icon && <Icon size={14} aria-hidden="true" />}
      {p.children}
    </div>
  );
};

const BTN_V = {
  primary: "button-primary",
  mini: "button-secondary wf-mini-btn",
  small: "button-secondary button-small",
  quick: "button-secondary wf-quick-btn",
} as const;
type BtnP = { onClick: () => void; v?: keyof typeof BTN_V; icon?: LucideIcon; size?: number } & Partial<
  Record<"label" | "children", ReactNode> & Record<"disabled" | "expanded", boolean>
>;
export const Btn = (p: BtnP) => {
  const [Icon, cls] = [p.icon, `button ${p.v ? BTN_V[p.v] : "button-secondary"}`];
  return (
    <button type="button" className={cls} disabled={p.disabled} aria-expanded={p.expanded} onClick={p.onClick}>
      {Icon && <Icon size={p.size ?? 13} aria-hidden="true" />}
      {p.label ?? p.children}
    </button>
  );
};

type SegP<T extends string> = {
  aria: string;
  value: T;
  onChange: (v: T) => void;
  items: ReadonlyArray<readonly [T, string, LucideIcon?]>;
  pressed?: boolean;
  cls?: readonly [string, string, string];
};
export function Seg<T extends string>(p: SegP<T>) {
  const [wrap, base, active] = p.cls ?? ["segmented", "", "segment-active"];
  return (
    <div className={wrap} role="group" aria-label={p.aria}>
      {p.items.map(([id, label, Icon]) => {
        const on = p.value === id;
        const [c, ap] = [[base, on ? active : ""].filter(Boolean).join(" "), p.pressed ? on : undefined];
        return (
          <button key={id} type="button" className={c} aria-pressed={ap} onClick={() => p.onChange(id)}>
            {Icon && <Icon size={12} aria-hidden="true" />}
            {label}
          </button>
        );
      })}
    </div>
  );
}

export const RemoveBtn = (p: { label: string; onClick: () => void; size?: number }) => (
  <button type="button" className="icon-button icon-button-small" aria-label={p.label} onClick={p.onClick}>
    <Trash2 size={p.size ?? 13} />
  </button>
);

export const ChipList = (p: {
  items: ReadonlyArray<readonly [string, string, string?, (() => void)?]>;
  pillClass: string;
  readOnly?: boolean;
}) => (
  <div className="wf-chip-row">
    {p.items.map(([k, lbl, aria, onRm]) => (
      <span key={k} className={`wf-pill ${p.pillClass}`}>
        {lbl}
        {!p.readOnly && onRm && (
          <button type="button" className="wf-chip-x" aria-label={aria} onClick={onRm}>
            ×
          </button>
        )}
      </span>
    ))}
  </div>
);

export function InlineAdd(
  p: Record<"aria" | "ph" | "btn", string> & { onAdd: (v: string) => boolean | void; small?: boolean },
) {
  const [val, setVal] = useState("");
  const go = () => {
    if (p.onAdd(val) !== false) setVal("");
  };
  const onCh = (e: Ch) => setVal(e.target.value);
  const onKey = (e: { key: string; preventDefault: () => void }) => e.key === "Enter" && (e.preventDefault(), go());
  const bp = p.small ? { size: 12, v: "small" as const, disabled: !val.trim() } : {};
  return (
    <div className="wf-inline-add-row">
      <input aria-label={p.aria} value={val} placeholder={p.ph} onChange={onCh} onKeyDown={onKey} />
      <Btn icon={Plus} {...bp} onClick={go} label={p.btn} />
    </div>
  );
}

type KvP = {
  values: Record<string, string>;
  onChange: (n: Record<string, string>) => void;
  labels: string;
  readOnly?: boolean;
  presets?: ReadonlyArray<string>;
  defaultVal?: (k: string) => string;
};
export function KvMapEditor(p: KvP) {
  const [[kDraft, vDraft], setDraft] = useState(["", ""]);
  const [vTpl, rmTpl, kA, vA, kP, vP, addBtn] = p.labels.split("|");
  const entries = Object.entries(p.values);
  const set = (k: string, v: string) => p.onChange({ ...p.values, [k]: v });
  const rm = (k: string) => p.onChange(Object.fromEntries(entries.filter(([ek]) => ek !== k)));
  const add = (preset?: string) => {
    const key = (preset ?? kDraft).trim();
    if (!key) return;
    set(key, p.defaultVal ? vDraft.trim() || p.defaultVal(key) : vDraft);
    if (!preset) setDraft(["", ""]);
  };
  const chips = !p.readOnly && p.presets ? p.presets.filter((n) => !(n in p.values)) : [];
  const row = ([k, v]: [string, string]) => {
    const [aria, onV] = [vTpl.replace("{}", k), (e: Ch) => set(k, e.target.value)];
    return (
      <div key={k} className="wf-kv-row">
        <code className="wf-kv-key">{k}</code>
        <input aria-label={aria} disabled={p.readOnly} value={v} onChange={onV} />
        {!p.readOnly && <RemoveBtn size={12} label={rmTpl.replace("{}", k)} onClick={() => rm(k)} />}
      </div>
    );
  };
  const onK = (e: Ch) => setDraft([e.target.value, vDraft]);
  const onV = (e: Ch) => setDraft([kDraft, e.target.value]);
  return (
    <>
      {chips.length > 0 && (
        <div className="wf-chip-row">
          {chips.map((n) => (
            <Btn key={n} v="mini" onClick={() => add(n)} label={`+ ${n}`} />
          ))}
        </div>
      )}
      {entries.length > 0 && <div className="wf-kv-list">{entries.map(row)}</div>}
      {!p.readOnly && (
        <div className="wf-inline-add-row">
          <input aria-label={kA} placeholder={kP} value={kDraft} onChange={onK} />
          <input aria-label={vA} placeholder={vP} value={vDraft} onChange={onV} />
          <Btn icon={Plus} size={12} onClick={() => add()} label={addBtn} />
        </div>
      )}
    </>
  );
}

function renderParamCtrl(it: ParamRowItem, bind: FieldBinding, readOnly?: boolean) {
  const [val, set, ty] = [bind.get(it.path), (v: unknown) => bind.set(it.path, v), it.type ?? ""];
  const setRaw = (raw: string) => {
    const t = raw.trim();
    if (!t) return bind.del(it.path);
    if (!it.typed) return set(t === "true" ? true : t === "false" ? false : /^-?\d+(\.\d+)?$/.test(t) ? Number(t) : t);
    set((ty.includes("int") || ty.includes("float")) && Number.isFinite(Number(t)) ? Number(t) : t);
  };
  if (it.typed && ty.toLowerCase().includes("bool")) {
    const chk = val === undefined ? Boolean(it.defaultVal) : Boolean(val);
    return <input type="checkbox" disabled={readOnly} checked={chk} onChange={(e) => set(e.target.checked)} />;
  }
  if (it.choices?.length && !it.choicesAllowList) {
    const onS = (e: Ch) => (e.target.value ? set(e.target.value) : bind.del(it.path));
    return (
      <select disabled={readOnly} value={val === undefined ? "" : String(val)} onChange={onS}>
        {opt("", `Default (${String(it.defaultVal ?? "unset")})`)}
        {it.choices.map((c) => opt(String(c)))}
      </select>
    );
  }
  const txtVal = val === undefined ? "" : typeof val === "string" ? val : JSON.stringify(val);
  const ph = it.defaultVal !== undefined ? String(it.defaultVal) : "unset";
  return <input disabled={readOnly} value={txtVal} placeholder={ph} onChange={(e) => setRaw(e.target.value)} />;
}

type DrawerP = {
  title: ReactNode | ((n: number) => ReactNode);
  ph: string;
  items: ParamRowItem[] | null;
  limit: number;
  bind: FieldBinding;
  onOpen?: () => void;
  emptyHint?: (q: string) => ReactNode;
  beforeList?: ReactNode;
} & Partial<{ testId: string; readOnly: boolean }>;
export function ParamDrawer(p: DrawerP) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const needle = q.trim().toLowerCase();
  const vis = p.items?.filter((i) => !needle || `${i.label} ${i.help ?? ""}`.toLowerCase().includes(needle)) ?? null;
  const toggle = () => {
    if (!open) p.onOpen?.();
    setOpen(!open);
  };
  const onQ = (e: Ch) => setQ(e.target.value);
  const row = (it: ParamRowItem) => (
    <div key={it.key} className="wf-param-row">
      <div>
        <code>{it.label}</code>
        {it.type && <small className="wf-param-type">{it.type}</small>}
        {it.help && <div className="wf-param-help">{it.help}</div>}
      </div>
      {renderParamCtrl(it, p.bind, p.readOnly)}
    </div>
  );
  return (
    <div className="wf-section-card">
      <button type="button" className="wf-drawer-toggle" aria-expanded={open} onClick={toggle}>
        <SlidersHorizontal size={13} aria-hidden="true" />
        {typeof p.title === "function" ? p.title(vis?.length ?? 0) : p.title}
      </button>
      {open && (
        <div className="wf-drawer-body" data-testid={p.testId}>
          <input type="search" className="wf-drawer-search" placeholder={p.ph} value={q} onChange={onQ} />
          {p.beforeList}
          {vis && (
            <div className="wf-param-list">
              {vis.slice(0, p.limit).map(row)}
              {vis.length === 0 && p.emptyHint?.(q)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
