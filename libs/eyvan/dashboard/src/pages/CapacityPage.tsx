// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import { useCallback, useMemo, useState, type FormEvent } from "react";

import { ErrorCard, type ErrorCardAction } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { FilterBar } from "../components/ui";
import { groupQuotaFailures } from "../lib/errorDiagnostics";
import { formatAgeSeconds, formatDateTime } from "../lib/format";
import { usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";

export interface QuotaLoadOptions {
  refresh?: boolean;
  project?: string;
}

interface CapacityPageProps {
  loadQuota: (signal: AbortSignal, options?: QuotaLoadOptions) => Promise<T.TpuQuotaSnapshot>;
  cells?: T.Cell[];
  loadCapacityEvents?: (signal: AbortSignal) => Promise<T.AuditEvent[]>;
  onNotify?: (message: string) => void;
}

type SortKey = "free" | "limit" | "zone";
type Opt = [string, string];
type Loader = CapacityPageProps["loadQuota"];
type QState = {
  loader: Loader;
  project?: string;
  refresh: boolean;
  tick: number;
  pending: "refresh" | "switch" | null;
};

const UNKNOWN = "unknown";
const INIT_F = { q: "", cls: "all", gen: "all", free: false, sort: "free" as SortKey, fit: "any", n: 1 };
const SWITCH_CODES = new Set(["permission_denied", "project_not_found", "api_disabled"]);
const HIST_ERR_CTX = { fallbackTitle: "Unable to read capacity history" };
const LOAD_DETAIL =
  "Listing accelerator types in every quota zone this project can see. The first read takes up to a minute; later ones are served from a two-minute cache.";
const CLASS_OPTS: Opt[] = [
  ["all", "Spot and on-demand"],
  ["spot", "Spot only"],
  ["on_demand", "On-demand only"],
];
const SORT_OPTS: Opt[] = [
  ["free", "Most free capacity"],
  ["limit", "Largest quota"],
  ["zone", "Zone"],
];
const isMeasured = (e: T.TpuQuotaEntry) => e.state === "known" && e.free_chips !== null;
const chips = (v: number | null) => (v === null ? UNKNOWN : v.toLocaleString());
const initQ = (loader: Loader): QState => ({ loader, refresh: false, tick: 0, pending: null });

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
type ZoneRow = { zone: string; held: number; cooling: number; interruptions: number; until?: string };

const quotaKey = (r: QuotaRow) => `${r.entry.zone}:${r.entry.generation}:${r.entry.capacity_class}`;
const quotaCount = (n: number) => (
  <span className="table-count">
    {n} {n === 1 ? "quota" : "quotas"}
  </span>
);
const BASE_COLS = S.cols<QuotaRow>([
  ["zone", "Zone", ({ entry: e }) => S.resCell(e.zone, e.region, true)],
  [
    "gen",
    "Generation",
    ({ entry: e, n, lo, hi }) =>
      S.resCell(
        n === 1 ? e.accelerator_type : e.generation,
        n > 1 ? `${n} slice sizes · ${lo}-${hi} chips` : undefined,
      ),
  ],
  ["class", "Class", ({ entry: e }) => S.badge(e.capacity_class, e.capacity_class, false, false)],
  ["limit", "Limit", ({ entry: e }) => chips(e.limit_chips), "numeric"],
]);
const MEASURED_COLS = [
  ...BASE_COLS,
  ...S.cols<QuotaRow>([
    ["inUse", "In use", ({ entry: e }) => chips(e.in_use_chips), "numeric"],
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
          ? "no quota ceiling -- the provider reports no limit to be free of"
          : "usage unavailable -- the limit is known and how much of it is in use is not",
    ],
  ]),
];
const ZONE_COLS = S.cols<ZoneRow>([
  ["zone", "Zone", (r) => r.zone, "monospace"],
  ["held", "Cells held", (r) => r.held, "numeric"],
  [
    "cooling",
    "Not being asked",
    (r) =>
      r.cooling ? (
        <span className="quota-cooldown-badge">
          {r.cooling} cooling until {formatDateTime(r.until!)}
        </span>
      ) : (
        <span className="muted">none</span>
      ),
  ],
  [
    "reclamations",
    "Reclamations",
    (r) => (r.interruptions ? r.interruptions.toFixed(1) : <span className="muted">none</span>),
    "numeric",
  ],
]);

function useScopedResource<L, R>(
  key: L | undefined,
  load: ((s: AbortSignal) => Promise<R>) | undefined,
  fallback: string,
  keep: boolean,
) {
  const wrapped = useMemo(
    () =>
      key && load
        ? async (s: AbortSignal) => {
            try {
              return { key, data: await load(s), error: null as Error | null };
            } catch (err) {
              return { key, data: null as R | null, error: err instanceof Error ? err : new Error(fallback) };
            }
          }
        : undefined,
    [fallback, key, load],
  );
  const res = usePolledResource(wrapped, { keepPreviousData: keep });
  const ok = key !== undefined && res.data?.key === key;
  return { data: ok ? res.data!.data : null, error: ok ? res.data!.error : null };
}

export function CapacityPage({ loadQuota, cells = [], loadCapacityEvents, onNotify }: CapacityPageProps) {
  const [qs, setQs] = useState<QState>(() => initQ(loadQuota));
  const [ui, patchUi, setUi] = S.usePatch({ customOpen: false, customInput: "", showAllHistory: false });
  const [f, patchF, setFK, setF] = S.usePatch(INIT_F);

  const scoped = qs.loader === loadQuota ? qs : initQ(loadQuota);
  const busy = scoped.pending !== null;
  const switching = scoped.pending === "switch" ? (scoped.project ?? null) : null;

  const runQuota = useCallback(
    async (signal: AbortSignal) => {
      const opts: QuotaLoadOptions =
        scoped.project !== undefined
          ? { refresh: scoped.refresh, project: scoped.project }
          : { refresh: scoped.refresh };
      try {
        return await loadQuota(signal, opts);
      } finally {
        if (!signal.aborted) setQs((s) => (s.loader === loadQuota ? { ...s, pending: null } : s));
      }
    },
    [loadQuota, scoped.project, scoped.refresh, scoped.tick],
  );
  const { data: snap, error } = useScopedResource(loadQuota, runQuota, "Unable to read provider quota", true);
  const { data: events, error: historyError } = useScopedResource(
    loadCapacityEvents,
    loadCapacityEvents,
    "Unable to read capacity history",
    false,
  );

  const activeProject = scoped.project ?? snap?.project ?? null;
  const refresh = () =>
    setQs((s) => {
      const c = s.loader === loadQuota ? s : initQ(loadQuota);
      return { ...c, refresh: true, tick: c.tick + 1, pending: "refresh" };
    });
  const selectProject = (project: string) => {
    const trimmed = project.trim();
    if (!trimmed || (trimmed === activeProject && !error)) return;
    setQs((s) => ({ loader: loadQuota, project: trimmed, refresh: false, tick: s.tick + 1, pending: "switch" }));
    patchUi({ customOpen: false, customInput: "" });
  };
  const submitCustom = (e: FormEvent) => {
    e.preventDefault();
    selectProject(ui.customInput);
  };

  const zones = useMemo<ZoneRow[]>(() => {
    const now = Date.now();
    const map = new Map<string, ZoneRow>();
    for (const c of cells) {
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

  const view = useMemo(() => {
    const projSet = new Set<string>();
    for (const n of [...(snap?.available_projects ?? []), snap?.project, scoped.project])
      if (n?.trim()) projSet.add(n.trim());
    const entries = snap?.entries ?? [];
    const gens = [...new Set(entries.map((e) => e.generation))].sort();
    const accels = [
      ...new Set(entries.filter((e) => f.gen === "all" || e.generation === f.gen).map((e) => e.accelerator_type)),
    ].sort();
    const [effGen, effFits] = [
      f.gen === "all" || gens.includes(f.gen) ? f.gen : "all",
      f.fit === "any" || accels.includes(f.fit) ? f.fit : "any",
    ];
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
    const freeChips = measured.reduce((sum, r) => sum + (r.entry.free_chips ?? 0), 0);
    const mZones = new Set(measured.filter((r) => (r.entry.free_chips ?? 0) > 0).map((r) => r.entry.zone)).size;
    const uZones = new Set(unmeasured.map((r) => r.entry.zone)).size;
    const spots = entries.filter((e) => e.capacity_class === "spot").length;
    const stats: S.StatRow[] = [
      ["Zones with free capacity", String(mZones), "measured balance above zero", mZones ? "positive" : "warning"],
      ["Free chips", freeChips.toLocaleString(), "quota units across measured rows only"],
      [
        "Zones with unknown usage",
        String(uZones),
        "not empty and not full -- nobody could tell",
        uZones ? "warning" : "neutral",
      ],
      ["Rows read", entries.length.toLocaleString(), `${spots.toLocaleString()} on preemptible quota`],
    ];
    return {
      availableProjects: [...projSet],
      groupedFailures: groupQuotaFailures(snap?.failures ?? [], { project: snap?.project }),
      gens,
      accels,
      effGen,
      effFits,
      measured,
      unmeasured,
      stats,
      uZones,
    };
  }, [f, scoped.project, snap]);

  if (!error && !snap)
    return (
      <div className="page-stack">
        <LoadingState label="Reading provider quota" detail={LOAD_DETAIL} />
      </div>
    );

  const { availableProjects, groupedFailures, gens, accels, effGen, effFits, measured, unmeasured, stats, uZones } =
    view;
  const filtered = Boolean(f.q || f.cls !== "all" || effGen !== "all" || effFits !== "any" || f.free);
  const altProjects = availableProjects.filter((n) => n !== (error ? activeProject : snap?.project));
  const actBtn = (
    label: string,
    onClick: () => void,
    variant: ErrorCardAction["variant"] = "secondary",
  ): ErrorCardAction => ({ label, onClick, variant, disabled: busy });
  const switchActs = (allPrimary: boolean) =>
    altProjects.map((n, i) =>
      actBtn(`Switch to ${n}`, () => selectProject(n), allPrimary || i === 0 ? "primary" : "secondary"),
    );
  const age = snap?.age_s ?? null;
  const stale = snap !== null && snap.cached && age !== null && age > snap.ttl_s;
  const shownEvents = events ? (ui.showAllHistory ? events : events.slice(0, 12)) : [];
  const ageText = switching
    ? `Reading provider quota for ${switching}…`
    : snap?.refreshed_at === null
      ? "The provider has not been read"
      : `Provider read ${formatAgeSeconds(age)}${snap?.cached ? " (cached reading, not re-read for this view)" : ""}`;
  const uncfg = snap?.status === "unconfigured";
  const rereadAct = actBtn(busy ? "Reading provider" : "Re-read provider", refresh);
  const retryAct = actBtn(scoped.pending === "refresh" ? "Retrying" : "Retry", refresh);
  const uncfgCopy = uncfg
    ? [
        "This fleet declares no provider project",
        "Apply a GCP capacity pool, or read another project explicitly. Nothing here is a statement about capacity.",
      ]
    : [
        "No provider quota could be read",
        "No zone is counted, listed, or shown as empty, because none of them were read. The reasons are above.",
      ];

  return (
    <div className="page-stack">
      <S.RegionPanel
        ariaLabel={error ? "Provider quota" : "Provider quota source"}
        icon={S.ico(Icon.Gauge, 16)}
        title="Provider quota"
        subtitle={
          error
            ? "Where TPU quota is free right now"
            : snap?.project
              ? `${snap.provider} project ${snap.project}`
              : "no provider project is configured"
        }
        actions={S.spinBtn("Re-read provider", busy, "Reading provider", refresh)}
      >
        {(error || availableProjects.length > 0 || uncfg) && (
          <div className="quota-project-bar" role="group" aria-label="GCP project">
            <span className="quota-project-label">{S.ico(Icon.FolderKanban, 13)}Project</span>
            <div className="quota-project-pills">
              {availableProjects.map((name) => {
                const cur = name === activeProject;
                return (
                  <button
                    key={name}
                    type="button"
                    className={S.cx("project-pill", cur && "project-pill-active")}
                    aria-pressed={cur}
                    disabled={busy && !cur}
                    onClick={() => selectProject(name)}
                  >
                    {switching === name && S.ico(Icon.LoaderCircle, 12, "spin")}
                    <span className="monospace">{name}</span>
                  </button>
                );
              })}
              {ui.customOpen ? (
                <form className="project-custom-form" onSubmit={submitCustom}>
                  <label className="sr-only" htmlFor="quota-custom-project">
                    Custom GCP project ID
                  </label>
                  <input
                    id="quota-custom-project"
                    type="text"
                    placeholder="my-gcp-project"
                    value={ui.customInput}
                    onChange={(e) => setUi("customInput")(e.target.value)}
                    autoFocus
                  />
                  {S.submitBtn("Read", busy, undefined, { disabled: !ui.customInput.trim() || busy })}
                  {S.uiBtn(null, "Cancel", () => patchUi({ customOpen: false, customInput: "" }), "ghost")}
                </form>
              ) : (
                <button
                  type="button"
                  className="project-pill project-pill-custom"
                  disabled={busy}
                  onClick={() => setUi("customOpen")(true)}
                >
                  + Other project
                </button>
              )}
            </div>
          </div>
        )}
        {error ? (
          <>
            <div className="quota-alerts-stack">
              <ErrorCard
                error={error}
                context={{ project: activeProject, fallbackTitle: "Unable to read provider quota" }}
                actions={[retryAct, ...switchActs(true)]}
                onCopied={onNotify}
              />
            </div>
            {S.note(
              "No zone is shown as empty, because none of them were read.",
              "resource-row-detail quota-honesty-note",
            )}
          </>
        ) : (
          snap && (
            <>
              <div className="quota-source-meta">
                <span className="quota-age-item">
                  {S.ico(Icon.Clock, 12)}
                  {ageText}
                </span>
                {stale && (
                  <span className="quota-stale-pill">Older than the {Math.round(snap.ttl_s)}s refresh window</span>
                )}
              </div>
              {uncfg &&
                S.note(
                  "No GCP capacity pool declares a provider project, so there is nothing to read quota for. This is not an empty quota.",
                  "quota-honesty-note",
                )}
              {groupedFailures.length > 0 && (
                <div className="quota-alerts-stack">
                  {groupedFailures.map((g) => (
                    <ErrorCard
                      key={g.key}
                      error={g.diagnostic}
                      role="status"
                      actions={[
                        ...(altProjects.length > 0 && SWITCH_CODES.has(g.diagnostic.code) ? switchActs(false) : []),
                        rereadAct,
                      ]}
                      onCopied={onNotify}
                    />
                  ))}
                </div>
              )}
            </>
          )
        )}
      </S.RegionPanel>

      {!error && snap && snap.status !== "ok" && (
        <S.RegionPanel ariaLabel="No quota to report">
          <div className="quota-empty-compact">
            <strong>{uncfgCopy[0]}</strong>
            <span>{uncfgCopy[1]}</span>
          </div>
        </S.RegionPanel>
      )}

      {!error && snap?.status === "ok" && (
        <>
          {S.statGrid(stats, "metric-grid metric-grid-four", "Quota summary")}
          <S.RegionPanel ariaLabel="Free capacity by zone">
            <FilterBar className="table-toolbar quota-toolbar">
              <div className="filter-group">
                {S.searchBox(f.q, setFK("q"), "Zone or region", "Filter by zone or region")}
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
            </FilterBar>
            {S.table(
              measured,
              MEASURED_COLS,
              quotaKey,
              effFits === "any"
                ? "No zone reports a measured free balance"
                : `No measured zone fits ${f.n} x ${effFits}`,
              unmeasured.length
                ? `${uZones} zone(s) could not be measured and are listed below. They are not proven full.`
                : "Change the filters, or re-read the provider.",
            )}
          </S.RegionPanel>
          {unmeasured.length > 0 && (
            <S.RegionPanel
              ariaLabel="Zones with no measurable free balance"
              icon={S.ico(Icon.HelpCircle, 16)}
              title="Usage unknown"
              subtitle="Not empty and not full. These zones were never measured, so they carry no free balance."
              actions={quotaCount(unmeasured.length)}
            >
              {S.table(unmeasured, UNMEASURED_COLS, quotaKey)}
            </S.RegionPanel>
          )}
        </>
      )}

      {(zones.length > 0 || historyError || events) && (
        <S.RegionPanel
          ariaLabel="Zone capacity history"
          icon={S.ico(Icon.MapPin, 16)}
          title="What each zone has been doing"
          subtitle="What the fleet holds, what the planner is not asking, and why"
          actions={
            events &&
            events.length > 12 &&
            S.uiBtn(
              null,
              ui.showAllHistory ? "Show latest 12" : `Show all (${events.length})`,
              () => setUi("showAllHistory")(!ui.showAllHistory),
              "ghost",
            )
          }
        >
          {historyError && (
            <div className="quota-alerts-stack">
              <ErrorCard compact error={historyError} context={HIST_ERR_CTX} onCopied={onNotify} />
            </div>
          )}
          {zones.length > 0 && S.table(zones, ZONE_COLS, (r) => r.zone)}
          {shownEvents.length > 0 && (
            <ol className="timeline-list">
              {shownEvents.map((ev) =>
                S.timelineItem(
                  ev.id,
                  ev.severity,
                  ev.timestamp,
                  <>
                    <span className="timeline-heading">
                      <strong>{ev.action}</strong>
                      {ev.actor && <small>{ev.actor}</small>}
                    </span>
                    <p className="monospace timeline-target">{ev.target}</p>
                    {ev.detail && <p>{ev.detail}</p>}
                  </>,
                ),
              )}
            </ol>
          )}
          {events &&
            events.length === 0 &&
            !historyError &&
            S.note("No capacity has been granted or released recently.", "quota-honesty-note")}
        </S.RegionPanel>
      )}
    </div>
  );
}
