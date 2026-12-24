// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { type ReactNode, useState } from "react";

import { parseCsv } from "../../lib/format";
import * as U from "../ui";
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

export const asObj = U.asMap;
export const plural = U.plural;
export const strVal = (v: unknown, fb = "") => (typeof v === "string" ? v : v == null ? fb : String(v));
export const numStr = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? String(v) : "");
export const rows = (s: string) => s.split("\n").flatMap((l) => (l.trim() ? [l.trim().split("|")] : []));
export const pairs = (s: string) => s.split("|").map((x) => x.split("=") as [string, string]);
export const slugify = (s: string) => s.toLowerCase().replace(/[^a-z0-9_]+/g, "_");
export const groupBy = <T, K extends string>(items: ReadonlyArray<T>, key: (x: T) => K) => {
  const m = new Map<K, T[]>();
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
    const toks = flags.split(" ");
    const ov = overrides?.[rawPath];
    const wKey = pref(toks, "when:");
    if (!kind || ov?.show === false || (wKey && !when?.[wKey])) return [];
    const [label, aria] = splitOnce(rawLabel, "~").map((s) => s.trim());
    const isSel = kind === "s";
    const extraVal = extra || undefined;
    const ex = isSel ? { options: extraVal } : kind === "b" ? { desc: extraVal } : { hint: extraVal };
    return [
      {
        kind: kind as FieldDef["kind"],
        path: rawPath.split("."),
        label,
        aria,
        ph: !isSel && phDef ? phDef : undefined,
        def: isSel ? phDef || undefined : pref(toks, "def:"),
        flags: flags || undefined,
        ...ex,
        ...ov,
      },
    ];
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

/** Label and value text for views that cannot be edited. Fields without a value are named once, at the end. */
export function ReadOnlyFields({ rows: all }: { rows: ReadonlyArray<readonly [string, string]> }) {
  const unset = all.filter(([, value]) => !value).map(([label]) => label);
  return (
    <>
      {unset.length < all.length &&
        U.kvList(
          all.filter(([, value]) => value),
          "wf-ro-fields",
        )}
      {unset.length > 0 && <p className="field-hint">Not set: {unset.join(", ")}</p>}
    </>
  );
}

function readOnlyRow(s: FieldDef, cur: unknown): readonly [string, string] {
  const label =
    typeof s.label === "string"
      ? s.label.replace(/\s*\((?:required|optional|comma-separated)[^)]*\)/, "").trim()
      : s.path.join(".");
  if (s.kind === "b") return [label, cur == null ? "" : cur ? "Yes" : "No"];
  const raw = s.format ? s.format(cur) : Array.isArray(cur) ? cur.join(", ") : strVal(cur);
  return [label, parseOpts(s.options).find(([value]) => value === raw)?.[1] ?? raw];
}

function renderField(s: FieldDef, bind: FieldBinding) {
  const toks = (s.flags ?? "").split(" ").filter(Boolean);
  const has = (t: string) => toks.includes(t);
  const [bounds = "", step] = (toks.find((t) => t.includes("..") || t.startsWith("/")) ?? "").split("/");
  const [min, max] = bounds.includes("..") ? bounds.split("..") : [bounds, ""];
  const delPath = pref(toks, "del:");
  const rowsN = Number(pref(toks, "rows:")) || undefined;
  const del = has("del") || Boolean(delPath);
  const emptyNull = has("null");
  const numText = has("numText");
  const key = s.path.join(".");
  const cur = bind.get(s.path);
  // D19: numbers and short selects keep their natural width and may sit side by side; the rest fill the column.
  const short = !rowsN && (s.kind === "n" || numText || (s.kind === "s" && !has("wide")));
  const cls = short ? " field-short" : "";
  const delTarget = delPath ? delPath.split(".") : s.path;
  if (s.kind === "b") {
    const onC = (c: boolean) => (!c && del ? bind.del(delTarget) : bind.set(s.path, c));
    const chk = has("on") ? cur !== false : Boolean(cur);
    return (
      <label key={key} className="checkbox-field">
        <input type="checkbox" checked={chk} onChange={(e) => onC(e.target.checked)} />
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
      const items = parseCsv(raw);
      return items.length ? bind.set(s.path, items) : bind.del(delTarget);
    }
    if (s.kind === "n" || numText) return setNumericPath(bind.set, bind.del, s.path, raw);
    const v = has("trim") ? raw.trim() : raw;
    if (!v && del) bind.del(delTarget);
    else bind.set(s.path, !v && emptyNull ? null : v);
  };
  const base = {
    "aria-label": s.aria ?? key,
    value: readVal(s, cur, numText),
    onChange: (e: Ch) => write(e.target.value),
  };
  const inBase = { ...base, required: has("req"), placeholder: s.ph };
  const range = { min: min || undefined, max: max || undefined, step: step || undefined };
  const type = numText ? "text" : s.kind === "n" ? "number" : undefined;
  const ctrl =
    s.kind === "s" ? (
      <select {...base}>{parseOpts(s.options).map(([v, l, t]) => opt(v, l, t))}</select>
    ) : rowsN ? (
      <textarea {...inBase} rows={rowsN} />
    ) : (
      <input {...inBase} {...range} type={type} inputMode={numText ? "decimal" : undefined} list={s.list?.[0]} />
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

export const FieldGrid = (p: {
  specs: ReadonlyArray<FieldDef>;
  bind: FieldBinding;
  className?: string;
  after?: ReactNode;
  readOnly?: boolean;
  bare?: boolean;
}) => {
  if (p.readOnly)
    return (
      <>
        <ReadOnlyFields rows={p.specs.map((s) => readOnlyRow(s, p.bind.get(s.path)))} />
        {p.after}
      </>
    );
  const body = (
    <>
      {p.specs.map((s) => renderField(s, p.bind))}
      {p.after}
    </>
  );
  return p.bare ? body : <div className={p.className ?? "form-col"}>{body}</div>;
};

export const NODE_ICONS = {
  code: Ic.GitBranch,
  hooks: Ic.Code2,
  model: Ic.Boxes,
  data: Ic.Database,
  train: Ic.Flame,
  stage2: Ic.Rocket,
  infra: Ic.Cpu,
} as const;
const NODE_COPY = Object.fromEntries(
  rows(`code|Code and libraries|The EasyDeL version to install, plus extra Git repos (at any commit) or PyPI packages.
hooks|Imports and hooks|Import modules that register optimizers or models, or call Python functions with typed inputs.
model|Model and sharding|Checkpoint, precision, the 6-axis mesh, auxiliary models and quantization.
data|Data and environments|Dataset sources, sequence packing, and RL or AgentFlow environments.
train|Training|
stage2|Evaluation and serving|eSurge runtime, cache and parsers, benchmark tasks, and the order of pipeline actions.
infra|Hardware and tracking|Where it runs, spot checkpointing, run tracking and secret mounts.`).map(
    ([id, ...rest]) => [id, rest],
  ),
) as Record<keyof typeof NODE_ICONS, [string, string]>;

export function Header(p: { kind: keyof typeof NODE_ICONS; desc?: ReactNode }) {
  const [title, defDesc] = NODE_COPY[p.kind];
  return (
    <div className="wf-inspector-header">
      <h3>{title}</h3>
      {(p.desc ?? defDesc) && <p>{p.desc ?? defDesc}</p>}
    </div>
  );
}

export function Card(p: {
  title: ReactNode;
  specs?: ReadonlyArray<FieldDef>;
  bind?: FieldBinding;
  readOnly?: boolean;
  hint?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  after?: ReactNode;
}) {
  const head = (
    <>
      <h4 className="wf-section-title">{p.title}</h4>
      {p.hint && <small className="field-hint">{p.hint}</small>}
    </>
  );
  return (
    <section className="wf-section-card">
      {p.action ? (
        <div className="wf-section-head-row">
          {p.hint ? <div>{head}</div> : head}
          {p.action}
        </div>
      ) : (
        head
      )}
      {p.specs && p.bind && <FieldGrid specs={p.specs} bind={p.bind} readOnly={p.readOnly} after={p.after} />}
      {p.children}
    </section>
  );
}

export const Alert = (p: { children: ReactNode; wide?: boolean; icon?: Ic.LucideIcon | boolean }) => {
  const Icon = p.icon === false ? null : typeof p.icon === "boolean" || !p.icon ? Ic.AlertTriangle : p.icon;
  return (
    <div className={U.cx("form-error", p.wide && "field-wide")} role="alert">
      {Icon && U.ico(Icon, 14)}
      {p.children}
    </div>
  );
};

const BTN_CLS = { primary: undefined, mini: "wf-mini-btn", small: "button-small", quick: "wf-quick-btn" } as const;
export const Btn = (p: {
  onClick: () => void;
  v?: keyof typeof BTN_CLS;
  icon?: Ic.LucideIcon;
  size?: number;
  label?: ReactNode;
  children?: ReactNode;
  disabled?: boolean;
  expanded?: boolean;
}) =>
  U.btn(p.label ?? p.children, p.onClick, {
    v: p.v === "primary" ? "p" : "s",
    cls: p.v ? BTN_CLS[p.v] : undefined,
    icon: p.icon,
    size: p.size ?? 13,
    dis: p.disabled,
    expanded: p.expanded,
  });

export const RemoveBtn = (p: { label: string; onClick: () => void; size?: number }) =>
  U.btn(null, p.onClick, { v: "i", cls: "icon-button-small", icon: Ic.Trash2, size: p.size ?? 13, aria: p.label });

export const ChipList = (p: {
  items: ReadonlyArray<readonly [string, string, string?, (() => void)?]>;
  pillClass: string;
  readOnly?: boolean;
}) => (
  <div className="wf-chip-row">
    {p.items.map(([k, lbl, aria, onRm]) => (
      <span key={k} className={`wf-pill ${p.pillClass}`}>
        {lbl}
        {!p.readOnly && onRm && U.rb("×", onRm, "wf-chip-x", { aria })}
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
  return (
    <div className="wf-inline-add-row">
      <input
        aria-label={p.aria}
        value={val}
        placeholder={p.ph}
        onChange={(e) => setVal(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            go();
          }
        }}
      />
      <Btn
        icon={Ic.Plus}
        {...(p.small ? { size: 12, v: "small" as const, disabled: !val.trim() } : {})}
        onClick={go}
        label={p.btn}
      />
    </div>
  );
}

export function KvMapEditor(p: {
  values: Record<string, string>;
  onChange: (n: Record<string, string>) => void;
  labels: string;
  readOnly?: boolean;
  presets?: ReadonlyArray<string>;
  defaultVal?: (k: string) => string;
}) {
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
  if (p.readOnly)
    return entries.length ? (
      U.kvList(
        entries.map(([k, v]) => [k, v, true] as const),
        "wf-ro-fields",
      )
    ) : (
      <p className="field-hint">None</p>
    );
  const chips = p.presets?.filter((n) => !(n in p.values)) ?? [];
  return (
    <>
      {chips.length > 0 && (
        <div className="wf-chip-row">
          {chips.map((n) => (
            <Btn key={n} v="mini" onClick={() => add(n)} label={`+ ${n}`} />
          ))}
        </div>
      )}
      {entries.length > 0 && (
        <div className="wf-kv-list">
          {entries.map(([k, v]) => (
            <div key={k} className="wf-kv-row">
              <code className="wf-kv-key">{k}</code>
              <input aria-label={vTpl.replace("{}", k)} value={v} onChange={(e) => set(k, e.target.value)} />
              <RemoveBtn size={12} label={rmTpl.replace("{}", k)} onClick={() => rm(k)} />
            </div>
          ))}
        </div>
      )}
      <div className="wf-inline-add-row">
        <input aria-label={kA} placeholder={kP} value={kDraft} onChange={(e) => setDraft([e.target.value, vDraft])} />
        <input aria-label={vA} placeholder={vP} value={vDraft} onChange={(e) => setDraft([kDraft, e.target.value])} />
        <Btn icon={Ic.Plus} size={12} onClick={() => add()} label={addBtn} />
      </div>
    </>
  );
}

function renderParamCtrl(it: ParamRowItem, bind: FieldBinding) {
  const val = bind.get(it.path);
  const set = (v: unknown) => bind.set(it.path, v);
  const ty = it.type ?? "";
  const setRaw = (raw: string) => {
    const t = raw.trim();
    if (!t) return bind.del(it.path);
    if (!it.typed) return set(t === "true" ? true : t === "false" ? false : /^-?\d+(\.\d+)?$/.test(t) ? Number(t) : t);
    set((ty.includes("int") || ty.includes("float")) && Number.isFinite(Number(t)) ? Number(t) : t);
  };
  if (it.typed && ty.toLowerCase().includes("bool")) {
    const chk = val === undefined ? Boolean(it.defaultVal) : Boolean(val);
    return <input type="checkbox" checked={chk} onChange={(e) => set(e.target.checked)} />;
  }
  if (it.choices?.length && !it.choicesAllowList) {
    return (
      <select
        value={val === undefined ? "" : String(val)}
        onChange={(e) => (e.target.value ? set(e.target.value) : bind.del(it.path))}
      >
        {opt("", `Default (${String(it.defaultVal ?? "unset")})`)}
        {it.choices.map((c) => opt(String(c)))}
      </select>
    );
  }
  const txtVal = val === undefined ? "" : typeof val === "string" ? val : JSON.stringify(val);
  return (
    <input
      value={txtVal}
      placeholder={it.defaultVal !== undefined ? String(it.defaultVal) : "unset"}
      onChange={(e) => setRaw(e.target.value)}
    />
  );
}

export function ParamDrawer(p: {
  title: ReactNode | ((n: number) => ReactNode);
  ph: string;
  items: ParamRowItem[] | null;
  limit: number;
  bind: FieldBinding;
  onOpen?: () => void;
  emptyHint?: (q: string) => ReactNode;
  beforeList?: ReactNode;
  testId?: string;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const needle = q.trim().toLowerCase();
  const vis = p.items?.filter((i) => !needle || `${i.label} ${i.help ?? ""}`.toLowerCase().includes(needle)) ?? null;
  return (
    <div className="wf-section-card">
      {U.rb(
        typeof p.title === "function" ? p.title(vis?.length ?? 0) : p.title,
        () => {
          if (!open) p.onOpen?.();
          setOpen(!open);
        },
        "wf-drawer-toggle",
        { icon: Ic.SlidersHorizontal, size: 13, expanded: open },
      )}
      {open && (
        <div className="wf-drawer-body" data-testid={p.testId}>
          <input
            type="search"
            className="wf-drawer-search"
            placeholder={p.ph}
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          {p.beforeList}
          {vis && (
            <div className="wf-param-list">
              {vis.slice(0, p.limit).map((it) => (
                <div key={it.key} className="wf-param-row">
                  <div>
                    <code>{it.label}</code>
                    {it.type && <small className="wf-param-type">{it.type}</small>}
                    {it.help && <div className="wf-param-help">{it.help}</div>}
                  </div>
                  {renderParamCtrl(it, p.bind)}
                </div>
              ))}
              {vis.length === 0 && p.emptyHint?.(q)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
