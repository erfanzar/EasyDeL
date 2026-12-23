// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import { useCallback, useMemo, useState, type FormEvent } from "react";

import { ErrorCard, type ErrorCardAction } from "../components/ErrorCard";
import * as S from "../components/ui";
import { diagnoseError, groupQuotaFailures, type ParsedError } from "../lib/errorDiagnostics";
import { formatAgeSeconds, formatDateTime } from "../lib/format";
import { eventLabel, isSystemActor } from "../lib/status";
import { useKeyedQuery, useVisibilityPolling } from "../lib/usePolledResource";
import "../styles/capacity.css";
import type * as T from "../types";

export type { QuotaLoadOptions } from "../types";

interface CapacityPageProps {
  loadQuota: (signal: AbortSignal, options?: T.QuotaLoadOptions) => Promise<T.TpuQuotaSnapshot>;
  listDiscoveredTpus?: (signal: AbortSignal) => Promise<T.DiscoveredTpus>;
  cells?: T.Cell[];
  loadCapacityEvents?: (signal: AbortSignal) => Promise<T.AuditEvent[]>;
  onNotify?: (message: string) => void;
}

type SortKey = "free" | "limit" | "zone";
type Opt = [string, string];
type Loader = CapacityPageProps["loadQuota"];
type Target = { account: string; project: string };
type QScope = { loadQuota: Loader; account?: string; project?: string; enabled: boolean };
type QState = {
  scope: QScope;
  project?: string;
  refresh: boolean;
  tick: number;
  pending: "refresh" | "switch" | null;
};

const UNKNOWN = "unknown";
const INIT_F = { q: "", cls: "all", gen: "all", free: false, sort: "free" as SortKey, fit: "any", n: 1 };
const SWITCH_CODES = new Set(["permission_denied", "project_not_found", "api_disabled"]);
const LOAD_DETAIL =
  "Listing accelerator types in every quota zone this project can see. The first read takes up to a minute; later ones are served from a two-minute cache.";
const CLASS_OPTS: Opt[] = [
  ["all", "Spot and on-demand"],
  ["spot", "Spot only"],
  ["on_demand", "On-demand only"],
];
const SORT_OPTS: Opt[] = [
  ["free", "Most unused quota"],
  ["limit", "Largest quota"],
  ["zone", "Zone"],
];
const isMeasured = (e: T.TpuQuotaEntry) => e.state === "known" && e.free_chips !== null;
const chips = (v: number | null) => (v === null ? UNKNOWN : v.toLocaleString());
const initQ = (scope: QScope): QState => ({ scope, refresh: false, tick: 0, pending: null });

const BETA_MISSING = /do not currently have this command group installed[\s\S]*\[beta\]/i;
const BETA_INSTALL = "gcloud components install beta";
/** gcloud buries the missing component inside an install prompt: name it, and offer the command that fixes it. */
const quotaDiagnostic = (d: ParsedError): ParsedError =>
  BETA_MISSING.test(d.raw)
    ? {
        ...d,
        title: "Google Cloud CLI is missing its beta component",
        summary: "Eyvan needs it to read TPU quota.",
        remediation: "Run this on the machine that runs the Eyvan server, then try again.",
        command: BETA_INSTALL,
      }
    : d;
const quotaFailures = (snap: T.TpuQuotaSnapshot | null, project?: string | null) =>
  groupQuotaFailures(snap?.failures ?? [], { project }).map((g) => ({
    key: g.key,
    diagnostic: quotaDiagnostic(g.diagnostic),
  }));

function groupQuotaRows(rows: T.TpuQuotaEntry[], trackBestFit = false) {
  const map = new Map<
    string,
    { entry: T.TpuQuotaEntry; n: number; hi: number; lo: number; bestFit: T.TpuQuotaEntry }
  >();
  for (const e of rows) {
    const key = `${e.zone}:${e.generation}:${e.capacity_class}`;
    const cur = map.get(key);
    const cps = e.chips_per_slice ?? 0;
    if (!cur) map.set(key, { entry: e, n: 1, hi: cps, lo: cps, bestFit: e });
    else {
      cur.n += 1;
      cur.hi = Math.max(cur.hi, cps);
      cur.lo = Math.min(cur.lo, cps);
      if (trackBestFit && (e.free_slices ?? 0) > (cur.bestFit.free_slices ?? -1)) cur.bestFit = e;
    }
  }
  return [...map.values()];
}
type QuotaRow = ReturnType<typeof groupQuotaRows>[number];
const totalFree = (rows: QuotaRow[]) => rows.reduce((sum, r) => sum + (r.entry.free_chips ?? 0), 0);
type ZoneRow = { zone: string; held: number; cooling: number; interruptions: number; until?: string };

const quotaKey = (r: QuotaRow) => `${r.entry.zone}:${r.entry.generation}:${r.entry.capacity_class}`;
const quotaCount = (n: number) => <span className="table-count">{S.plural(n, "quota")}</span>;
const BASE_COLS = S.cols<QuotaRow>([
  ["zone", "Zone", ({ entry: e }) => S.resCell(e.zone, e.region, true)],
  [
    "gen",
    "Generation",
    ({ entry: e, n, lo, hi }) =>
      S.resCell(n === 1 ? e.accelerator_type : e.generation, n > 1 ? `${n} slice sizes, ${lo}-${hi} chips` : undefined),
  ],
  ["class", "Class", ({ entry: e }) => S.badge(e.capacity_class, e.capacity_class, false, false)],
  ["limit", "Limit", ({ entry: e }) => chips(e.limit_chips), "numeric"],
]);
const MEASURED_COLS = [
  ...BASE_COLS,
  ...S.cols<QuotaRow>([
    [
      "inUse",
      "In use",
      ({ entry: e }) => {
        const used = e.in_use_chips;
        const lim = e.limit_chips;
        const pctUsed = used !== null && lim ? Math.round((used / lim) * 100) : null;
        return (
          <span className="quota-usage-cell">
            {chips(used)}
            {S.progress(pctUsed, `${e.zone} ${e.generation} quota in use`, (pctUsed ?? 0) > 85 ? "amber" : "accent")}
          </span>
        );
      },
      "numeric",
    ],
    [
      "free",
      "Free",
      ({ entry: e }) => (
        <strong className={(e.free_chips ?? 0) > 0 ? "quota-free-positive" : "quota-free-zero"}>
          {chips(e.free_chips)}
        </strong>
      ),
      "numeric",
    ],
    [
      "fits",
      "Fits",
      ({ bestFit: b }) => (b.free_slices === null ? UNKNOWN : `${b.free_slices} x ${b.accelerator_type}`),
      "numeric",
    ],
    ["age", "Usage read", ({ entry: e }) => formatAgeSeconds(e.usage_age_s), "numeric"],
  ]),
];
const UNMEASURED_COLS = [
  ...BASE_COLS,
  ...S.cols<QuotaRow>([
    ["free", "Free", () => UNKNOWN, "numeric"],
    [
      "why",
      "Why",
      ({ entry: e }) =>
        e.state === "unlimited"
          ? "no quota ceiling, so there is no free balance to report"
          : "usage unavailable, only the limit is known",
    ],
  ]),
];
const ZONE_COLS = S.cols<ZoneRow>([
  ["zone", "Zone", (r) => r.zone, "monospace"],
  ["held", "Cells held", (r) => r.held, "numeric"],
  [
    "cooling",
    "Paused after failures",
    (r) =>
      r.cooling ? (
        <span className="quota-cooldown-badge">
          {S.plural(r.cooling, "cell")} until {formatDateTime(r.until!)}
        </span>
      ) : (
        <span className="muted">none</span>
      ),
  ],
  [
    "preempted",
    "Times preempted",
    // The plane decays this count over time, so it is rarely a whole number.
    (r) =>
      r.interruptions ? (
        S.resCell(r.interruptions.toFixed(1), "older ones count less")
      ) : (
        <span className="muted">none</span>
      ),
    "numeric",
  ],
]);

// Only visible accounts read quota. Changing pages unmounts and aborts their requests.
const PAGE_SIZE = 3;
const initialView = { source: "", offset: 0, projects: new Map<string, string>() };

export function CapacityPage({
  listDiscoveredTpus,
  loadQuota,
  cells,
  loadCapacityEvents,
  onNotify,
}: CapacityPageProps) {
  const [revision, retryDiscovery] = useState(0);
  const scope = useMemo(() => ({ listDiscoveredTpus, loadQuota }), [listDiscoveredTpus, loadQuota]);
  const { data: discovery, error } = useKeyedQuery(scope, listDiscoveredTpus, "Unable to discover GCP accounts", {
    deps: [revision],
  });
  // The first GET can start discovery and return before any account is available.
  const scanning = discovery !== null && !discovery.discovered_at;
  useVisibilityPolling(() => retryDiscovery((n) => n + 1), revision < 20 ? 3000 : 60_000, scanning);
  const [selection, setSelection] = useState({ scope, ...initialView });
  const view = selection.scope === scope ? selection : initialView;
  const update = (patch: Partial<typeof initialView>) => setSelection({ scope, ...view, ...patch });
  const accounts = (discovery?.accounts ?? []).filter((a) => a.enabled && a.account.trim());
  const sources: Opt[] = [["", "Configured / custom project"]];
  if (accounts.length > 1) sources.push(["all", "All accounts"]);
  for (const { account } of accounts) sources.push([account, account]);
  const selected = accounts.find((a) => a.account === view.source);
  const comparing = view.source === "all";
  const projectOf = (a: T.DiscoveryAccount) => {
    const saved = view.projects.get(a.account);
    return saved && a.projects.includes(saved) ? saved : a.projects.find((p) => p.trim());
  };
  const projectField = (a: T.DiscoveryAccount, project: string) =>
    S.sel(
      "Project",
      project,
      (value) => update({ projects: new Map(view.projects).set(a.account, value) }),
      a.projects.filter((p) => p.trim()),
      { cls: "select-field", aria: comparing ? `Project for ${a.account}` : "GCP project" },
    );
  const project = selected && projectOf(selected);
  const target = selected && project ? { account: selected.account, project } : undefined;
  const readsOne = !comparing && (!selected || target !== undefined);
  const reading = useQuotaReading(loadQuota, target, readsOne);

  return (
    <div className="page-stack">
      {S.errCard(error, "Unable to discover GCP accounts", {
        retryLabel: "Retry discovery",
        retry: () => retryDiscovery((n) => n + 1),
      })}
      {scanning && S.note("Scanning Google Cloud accounts…")}
      <S.RegionPanel ariaLabel="Quota source">
        <div className="quota-source-bar">
          {accounts.length > 0 &&
            S.sel("Account", view.source, (source) => update({ source }), sources, {
              cls: "select-field",
              aria: "GCP account",
            })}
          {selected && project && projectField(selected, project)}
          {selected && !project && !selected.error && <span>No projects discovered for this account.</span>}
          {!selected && !comparing && <ProjectPicker reading={reading} />}
          {readsOne &&
            S.spinBtn("Refresh quota", reading.loading, "Reading quota", reading.refresh, {
              cls: "button button-secondary quota-refresh",
            })}
        </div>
        {readsOne && <ReadStatus reading={reading} />}
        {S.errCard(selected?.error, "Project discovery failed", { compact: true })}
      </S.RegionPanel>
      {comparing ? (
        <S.RegionPanel
          ariaLabel="Quota by account"
          title="Quota by account"
          subtitle="One project per enabled account. Shared projects use the same quota; balances are not added."
        >
          {accounts.slice(view.offset, view.offset + PAGE_SIZE).map((a) => {
            const project = projectOf(a);
            return (
              <div key={a.account} role="group" aria-label={a.account}>
                <div className="quota-project-bar">
                  <strong>{a.account}</strong>
                  {project ? (
                    <>
                      {projectField(a, project)}
                      <QuotaBalance key={project} loadQuota={loadQuota} target={{ account: a.account, project }} />
                      {S.uiBtn(null, "View details", () => update({ source: a.account }), "ghost-sm")}
                    </>
                  ) : (
                    !a.error && <span>No projects discovered for this account.</span>
                  )}
                </div>
                {S.errCard(a.error, "Project discovery failed", { compact: true })}
              </div>
            );
          })}
          {accounts.length > PAGE_SIZE && (
            <div className="quota-project-bar">
              {S.uiBtn(
                null,
                "Previous accounts",
                () => update({ offset: view.offset - PAGE_SIZE }),
                "ghost-sm",
                view.offset === 0,
              )}
              {view.offset + 1}-{Math.min(view.offset + PAGE_SIZE, accounts.length)} of {accounts.length}
              {S.uiBtn(
                null,
                "Next accounts",
                () => update({ offset: view.offset + PAGE_SIZE }),
                "ghost-sm",
                view.offset + PAGE_SIZE >= accounts.length,
              )}
            </div>
          )}
        </S.RegionPanel>
      ) : (
        readsOne && (
          <QuotaDetail
            key={JSON.stringify([target?.account, reading.requestedProject])}
            reading={reading}
            onNotify={onNotify}
          />
        )
      )}
      <ZoneHistory cells={cells} loadCapacityEvents={loadCapacityEvents} onNotify={onNotify} />
    </div>
  );
}

function useQuotaReading(loadQuota: Loader, target?: Target, enabled = true) {
  const account = target?.account;
  const targetProject = target?.project;
  const scope = useMemo<QScope>(
    () => ({ loadQuota, account, project: targetProject, enabled }),
    [loadQuota, account, targetProject, enabled],
  );
  const [qs, setQs] = useState<QState>(() => initQ(scope));
  const scoped = qs.scope === scope ? qs : initQ(scope);
  const busy = scoped.pending !== null;
  const switching = scoped.pending === "switch" ? (scoped.project ?? null) : null;
  const project = targetProject ?? scoped.project;

  const runQuota = useCallback(
    async (signal: AbortSignal) => {
      const opts: T.QuotaLoadOptions = { refresh: scoped.refresh };
      if (project) opts.project = project;
      if (account) opts.account = account;
      try {
        return await loadQuota(signal, opts);
      } finally {
        if (!signal.aborted) setQs((s) => (s.scope === scope ? { ...s, pending: null } : s));
      }
    },
    [scope, loadQuota, account, project, scoped.refresh, scoped.tick],
  );
  const key = useMemo(() => ({ scope, project }), [scope, project]);
  const { data: snap, error } = useKeyedQuery(key, runQuota, "Unable to read provider quota", { enabled, keep: true });
  const activeProject = project ?? snap?.project ?? null;
  /** Projects this view may switch between. A discovered account brings its own list. */
  const projects = target
    ? []
    : [
        ...new Set(
          [...(snap?.available_projects ?? []), snap?.project, scoped.project].flatMap((n) =>
            n?.trim() ? [n.trim()] : [],
          ),
        ),
      ];
  const refresh = () =>
    setQs((s) => {
      const c = s.scope === scope ? s : initQ(scope);
      return { ...c, refresh: true, tick: c.tick + 1, pending: "refresh" };
    });
  const switchProject = (project: string) => {
    const trimmed = project.trim();
    if (target || !trimmed || (trimmed === activeProject && !error)) return;
    setQs((s) => ({ scope, project: trimmed, refresh: false, tick: s.tick + 1, pending: "switch" }));
  };
  return {
    snap,
    error,
    busy,
    loading: busy || (!snap && !error),
    switching,
    requestedProject: project,
    activeProject,
    projects,
    refresh,
    switchProject,
  };
}
type Reading = ReturnType<typeof useQuotaReading>;

function ProjectPicker({ reading }: { reading: Reading }) {
  const { projects, activeProject, switching, busy, switchProject } = reading;
  const [custom, setCustom] = useState<string | null>(null);
  const select = (project: string) => {
    switchProject(project);
    setCustom(null);
  };
  const submitCustom = (e: FormEvent) => {
    e.preventDefault();
    if (custom) select(custom);
  };
  return (
    <div className="quota-project-picker" role="group" aria-label="GCP project">
      <span>Project</span>
      {projects.map((name) => {
        const cur = name === activeProject;
        return S.rb(
          <>
            {switching === name && S.ico(Icon.LoaderCircle, 12, "spin")}
            <span className="monospace">{name}</span>
          </>,
          () => select(name),
          S.cx("project-pill", cur && "project-pill-active"),
          { key: name, pressed: cur, dis: busy && !cur },
        );
      })}
      {custom !== null ? (
        <form className="project-custom-form" onSubmit={submitCustom}>
          <label className="sr-only" htmlFor="quota-custom-project">
            Custom GCP project ID
          </label>
          <input
            id="quota-custom-project"
            type="text"
            placeholder="my-gcp-project"
            value={custom}
            onChange={(e) => setCustom(e.target.value)}
            autoFocus
          />
          {S.submitBtn("Read", busy, undefined, { disabled: !custom.trim() || busy })}
          {S.uiBtn(null, "Cancel", () => setCustom(null), "ghost")}
        </form>
      ) : (
        S.rb("+ Other project", () => setCustom(""), "project-pill project-pill-custom", { dis: busy })
      )}
    </div>
  );
}

/** When quota was last read. A failed read says so instead of passing its age off as data. */
function ReadStatus({ reading: { snap, error } }: { reading: Reading }) {
  if (!error && !snap) return null;
  const age = snap?.age_s ?? null;
  const failed = Boolean(error) || snap?.status === "unavailable";
  const text = failed
    ? error || age === null
      ? "Last attempt failed"
      : `Last attempt ${age < 5 ? "just now" : formatAgeSeconds(age)}, failed`
    : snap?.refreshed_at === null
      ? "The provider has not been read"
      : `Provider read ${formatAgeSeconds(age)}${snap?.cached ? " (cached reading, not re-read for this view)" : ""}`;
  return (
    <div className="quota-read-status">
      <span>{text}</span>
      {!failed && snap?.cached && age !== null && age > snap.ttl_s && (
        <span className="quota-stale-pill">Older than the {Math.round(snap.ttl_s)}s refresh window</span>
      )}
    </div>
  );
}

function QuotaBalance({ loadQuota, target }: { loadQuota: Loader; target: Target }) {
  const { snap, error, refresh, busy } = useQuotaReading(loadQuota, target);
  if (busy) return <span role="status">Retrying…</span>;
  if (error)
    return S.errCard(error, "Unable to read provider quota", {
      compact: true,
      retry: refresh,
      retryLabel: "Try again",
    });
  if (!snap) return <span role="status">Reading quota…</span>;
  const measured = groupQuotaRows(snap.entries.filter(isMeasured));
  const failures = quotaFailures(snap, target.project);
  return (
    <>
      <span role="status">
        {snap.status !== "ok"
          ? "Quota unavailable"
          : measured.length
            ? `${chips(totalFree(measured))} free chips (measured)`
            : "Free chips unknown"}
      </span>
      {snap.status === "ok" && snap.refreshed_at && <span className="muted">{formatAgeSeconds(snap.age_s)}</span>}
      {failures.map((g) => (
        <ErrorCard key={g.key} compact error={g.diagnostic} />
      ))}
      {(failures.length > 0 || snap.status !== "ok") && S.uiBtn(null, "Try again", refresh, "ghost-sm")}
    </>
  );
}

const SHOWN_UNKNOWN = 10;
function QuotaDetail({ reading, onNotify }: Pick<CapacityPageProps, "onNotify"> & { reading: Reading }) {
  const { snap, error, busy, switching, activeProject, projects, refresh, switchProject } = reading;
  const [f, patchF, setFK, setF] = S.useForm(INIT_F);
  const [showAllUnknown, setShowAllUnknown] = useState(false);

  const view = useMemo(() => {
    const entries = snap?.entries ?? [];
    const gens = [...new Set(entries.map((e) => e.generation))].sort();
    const accels = [
      ...new Set(entries.filter((e) => f.gen === "all" || e.generation === f.gen).map((e) => e.accelerator_type)),
    ].sort();
    const effGen = f.gen === "all" || gens.includes(f.gen) ? f.gen : "all";
    const effFits = f.fit === "any" || accels.includes(f.fit) ? f.fit : "any";
    const q = f.q.trim().toLowerCase();
    const selRows = entries.filter(
      (e) =>
        (!q || e.zone.toLowerCase().includes(q) || e.region.toLowerCase().includes(q)) &&
        (f.cls === "all" || e.capacity_class === f.cls) &&
        (effGen === "all" || e.generation === effGen) &&
        (effFits === "any" || e.accelerator_type === effFits),
    );
    const cmp = (a: QuotaRow, b: QuotaRow) =>
      f.sort === "zone"
        ? a.entry.zone.localeCompare(b.entry.zone) || a.entry.generation.localeCompare(b.entry.generation)
        : f.sort === "limit"
          ? (b.entry.limit_chips ?? 0) - (a.entry.limit_chips ?? 0)
          : (b.entry.free_chips ?? 0) - (a.entry.free_chips ?? 0);
    const measured = groupQuotaRows(
      selRows.filter(
        (e) =>
          isMeasured(e) && (!f.free || (e.free_chips ?? 0) > 0) && (effFits === "any" || (e.free_slices ?? 0) >= f.n),
      ),
      true,
    ).sort(cmp);
    const unmeasured = groupQuotaRows(selRows.filter((e) => !isMeasured(e)));
    const freeChips = totalFree(measured);
    const mZones = new Set(measured.filter((r) => (r.entry.free_chips ?? 0) > 0).map((r) => r.entry.zone)).size;
    const uZones = new Set(unmeasured.map((r) => r.entry.zone)).size;
    const spots = entries.filter((e) => e.capacity_class === "spot").length;
    const stats: S.StatRow[] = [
      [
        "Zones with unused quota",
        String(mZones),
        "quota does not guarantee a machine",
        mZones ? "positive" : "warning",
      ],
      ["Free chips", freeChips.toLocaleString(), "quota units across measured rows only"],
      ["Zones with unknown usage", String(uZones), "excluded from unused quota", uZones ? "warning" : "neutral"],
      ["Rows read", entries.length.toLocaleString(), `${spots.toLocaleString()} on preemptible quota`],
    ];
    return {
      failures: quotaFailures(snap, snap?.project),
      gens,
      accels,
      effGen,
      effFits,
      measured,
      unmeasured,
      stats,
      uZones,
    };
  }, [f, snap]);

  if (!error && !snap)
    return (
      <S.LoadingState
        label={switching ? `Reading provider quota for ${switching}…` : "Reading provider quota"}
        detail={LOAD_DETAIL}
      />
    );

  const { failures, gens, accels, effGen, effFits, measured, unmeasured, stats, uZones } = view;
  const filtered = Boolean(f.q || f.cls !== "all" || effGen !== "all" || effFits !== "any" || f.free);
  const altProjects = projects.filter((n) => n !== activeProject);
  const actBtn = (
    label: string,
    onClick: () => void,
    variant: ErrorCardAction["variant"] = "secondary",
  ): ErrorCardAction => ({ label, onClick, variant, disabled: busy });
  const switchActs = (allPrimary: boolean) =>
    altProjects.map((n, i) =>
      actBtn(`Switch to ${n}`, () => switchProject(n), allPrimary || i === 0 ? "primary" : "secondary"),
    );
  const retryAct = actBtn(busy ? "Trying again" : "Try again", refresh);

  return (
    <>
      {error ? (
        <ErrorCard
          error={quotaDiagnostic(
            diagnoseError(error, { project: activeProject, fallbackTitle: "Unable to read provider quota" }),
          )}
          actions={[retryAct, ...switchActs(true)]}
          onCopied={onNotify}
        />
      ) : (
        failures.map((g) => (
          <ErrorCard
            key={g.key}
            error={g.diagnostic}
            role="status"
            actions={[
              ...(g.diagnostic.command === BETA_INSTALL ? [retryAct] : []),
              ...(SWITCH_CODES.has(g.diagnostic.code) ? switchActs(false) : []),
            ]}
            onCopied={onNotify}
          />
        ))
      )}
      {(error || snap?.status === "unavailable") && (
        <p className="quota-unread-note">No zone is shown as empty, because none of them were read.</p>
      )}
      {!error && snap?.status === "unconfigured" && (
        <S.RegionPanel ariaLabel="No quota to report">
          {S.empty(
            "This fleet declares no provider project",
            "No GCP capacity pool declares a provider project, so there is nothing to read. Apply a GCP pool, or choose another project above. This does not mean your quota is empty.",
            Icon.Gauge,
          )}
        </S.RegionPanel>
      )}

      {!error && snap?.status === "ok" && (
        <>
          {S.statGrid(stats, "metric-grid metric-grid-four", "Quota summary")}
          <S.RegionPanel ariaLabel="Free capacity by zone">
            <S.FilterBar className="table-toolbar quota-toolbar">
              <div className="filter-group">
                {S.searchBox(f.q, setFK("q"), "Filter by zone or region", "Zone or region")}
                {S.srSel("Filter by purchase class", f.cls, setFK("cls"), CLASS_OPTS)}
                {S.srSel("Filter by generation", effGen, (gen) => patchF({ gen, fit: "any" }), [
                  ["all", "All generations"],
                  ...gens,
                ])}
                {S.srSel("Only zones that fit this accelerator type", effFits, setFK("fit"), [
                  ["any", "Fits anything"],
                  ...accels.map((t): Opt => [t, `Fits ${t}`]),
                ])}
                <label className="select-field quota-fit-count" title="Minimum number of slices that fit">
                  <span className="sr-only">How many of that accelerator type</span>
                  <input
                    type="number"
                    min={1}
                    value={f.n}
                    disabled={effFits === "any"}
                    onChange={(e) => setFK("n")(Math.max(1, Number(e.target.value) || 1))}
                  />
                  {effFits !== "any" && (
                    <span className="quota-fit-unit" aria-hidden="true">
                      slices
                    </span>
                  )}
                </label>
                {S.srSel("Sort rows", f.sort, (v) => setFK("sort")(v as SortKey), SORT_OPTS)}
                {S.check("Free > 0 only", f.free, setFK("free"))}
                {filtered &&
                  S.uiBtn(Icon.FilterX, "Clear", () => setF((p) => ({ ...INIT_F, sort: p.sort })), "ghost-sm")}
              </div>
              {quotaCount(measured.length)}
            </S.FilterBar>
            {S.table(
              measured,
              MEASURED_COLS,
              quotaKey,
              effFits === "any"
                ? "No zone reports a measured free balance"
                : `No measured zone fits ${f.n} x ${effFits}`,
              unmeasured.length
                ? `${S.plural(uZones, "zone")} could not be measured and are listed below. They are not proven full.`
                : "Change the filters, or refresh quota.",
              "data-table quota-table",
            )}
          </S.RegionPanel>
          {unmeasured.length > 0 && (
            <S.RegionPanel
              ariaLabel="Zones with no measurable free balance"
              icon={S.ico(Icon.HelpCircle, 16)}
              title="Usage unknown"
              subtitle="These zones have no usage reading, so the totals above leave them out."
              actions={quotaCount(unmeasured.length)}
            >
              {S.table(
                showAllUnknown ? unmeasured : unmeasured.slice(0, SHOWN_UNKNOWN),
                UNMEASURED_COLS,
                quotaKey,
                undefined,
                undefined,
                "data-table quota-table quota-table-unknown",
              )}
              {unmeasured.length > SHOWN_UNKNOWN && (
                <div className="table-footer">
                  <span>
                    Showing {showAllUnknown ? unmeasured.length : SHOWN_UNKNOWN} of {unmeasured.length}
                  </span>
                  {S.uiBtn(
                    null,
                    showAllUnknown ? `Show first ${SHOWN_UNKNOWN}` : `Show all ${unmeasured.length}`,
                    () => setShowAllUnknown(!showAllUnknown),
                    "ghost-sm",
                  )}
                </div>
              )}
            </S.RegionPanel>
          )}
        </>
      )}
    </>
  );
}

/** The states either side of a cell event, as the client writes them: "unavailable -> draining". */
const statesOf = (e: T.AuditEvent) => {
  const m = /^(\S+) -> (\S+)$/.exec(e.detail);
  return { from: m?.[1], to: m?.[2] };
};
/** What entering a state means, while the fleet still holds the cell and after it is gone. */
const CELL_PHASES = new Map<string, readonly [string, string]>([
  ["registering", ["was requested", "was requested"]],
  ["ready", ["became ready", "became ready"]],
  ["unavailable", ["failed", "failed"]],
  ["draining", ["is being drained", "was drained"]],
  ["deleting", ["is being deleted", "was deleted"]],
  ["deleted", ["was deleted", "was deleted"]],
]);
const shortCellId = (id: string) => {
  const suffix = id.length > 16 ? /-(\w+)$/.exec(id)?.[1] : undefined;
  return suffix ? `…${suffix}` : id;
};

/** One cell's history, newest first, as one sentence about where it ended up. */
function describeCell(history: readonly T.AuditEvent[], held: boolean): { text: string; severity: T.Severity } {
  const [latest] = history;
  const { from, to } = statesOf(latest);
  const phase = to && from !== to ? CELL_PHASES.get(to)?.[held ? 0 : 1] : undefined;
  if (!phase) return { text: eventLabel(latest.action), severity: latest.severity };
  // A cell that came back ready, or was requested again, has put earlier failures behind it.
  const fresh = history.findIndex((e) => ["ready", "registering"].includes(statesOf(e).to ?? ""));
  const failed = (fresh < 0 ? history : history.slice(0, fresh)).some((e) => {
    const s = statesOf(e);
    return s.from === "unavailable" || s.to === "unavailable";
  });
  return {
    text: `Cell ${shortCellId(latest.target)} ${failed && to !== "unavailable" ? `failed and ${phase}` : phase}`,
    severity: failed ? "critical" : latest.severity,
  };
}

const SHOWN_CELLS = 12;
function ZoneHistory({
  cells,
  loadCapacityEvents,
  onNotify,
}: Omit<CapacityPageProps, "loadQuota" | "listDiscoveredTpus">) {
  const [showAll, setShowAll] = useState(false);
  const { data: events, error: historyError } = useKeyedQuery(
    loadCapacityEvents,
    loadCapacityEvents,
    "Unable to read capacity history",
    { keep: false },
  );
  const histories = useMemo(() => {
    const byCell = new Map<string, T.AuditEvent[]>();
    const newestFirst = [...(events ?? [])].sort(
      (a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp) || (b.sequence ?? 0) - (a.sequence ?? 0),
    );
    for (const e of newestFirst) {
      const history = byCell.get(e.target);
      if (history) history.push(e);
      else byCell.set(e.target, [e]);
    }
    return [...byCell.values()];
  }, [events]);
  const shown = showAll ? histories : histories.slice(0, SHOWN_CELLS);
  const zones = useMemo<ZoneRow[]>(() => {
    const now = Date.now();
    const map = new Map<string, ZoneRow>();
    for (const c of cells ?? []) {
      const zone = c.zone || c.region;
      const r = map.get(zone) ?? { zone, held: 0, cooling: 0, interruptions: 0 };
      r.held += 1;
      const cd = c.availability?.cooldownUntil;
      if (cd && Date.parse(cd) > now) {
        r.cooling += 1;
        if (!r.until || Date.parse(cd) > Date.parse(r.until)) r.until = cd;
      }
      r.interruptions += c.availability?.interruptions ?? 0;
      map.set(zone, r);
    }
    return [...map.values()].sort((a, b) => a.zone.localeCompare(b.zone));
  }, [cells]);
  if (!zones.length && !historyError && !events) return null;
  return (
    <S.RegionPanel
      ariaLabel="Zone activity"
      icon={S.ico(Icon.MapPin, 16)}
      title="Zone activity"
      subtitle="Cells held in each zone, and the latest change to each recent cell"
      actions={
        histories.length > SHOWN_CELLS &&
        S.uiBtn(
          null,
          showAll ? `Show latest ${SHOWN_CELLS}` : `Show all (${histories.length})`,
          () => setShowAll(!showAll),
          "ghost",
        )
      }
    >
      {S.errCard(historyError, "Unable to read capacity history", {
        wrapCls: "quota-alerts-stack",
        onCopied: onNotify,
      })}
      {zones.length > 0 && S.table(zones, ZONE_COLS, (r) => r.zone, undefined, undefined, "data-table zone-table")}
      {shown.length > 0 && (
        <ol className="timeline-list">
          {shown.map((history) => {
            const [ev] = history;
            const { text, severity } = describeCell(history, !cells || cells.some((c) => c.id === ev.target));
            return S.timelineItem(
              ev.id,
              severity,
              ev.timestamp,
              <>
                <span className="timeline-heading">
                  <strong title={[ev.action, ev.detail].filter(Boolean).join(": ")}>{text}</strong>
                  {ev.actor && !isSystemActor(ev.actor) && <small>by {ev.actor}</small>}
                </span>
                <p className="monospace timeline-target">{ev.target}</p>
              </>,
            );
          })}
        </ol>
      )}
      {events &&
        events.length === 0 &&
        !historyError &&
        S.note("No capacity has been granted or released recently.", "quota-honesty-note")}
    </S.RegionPanel>
  );
}
