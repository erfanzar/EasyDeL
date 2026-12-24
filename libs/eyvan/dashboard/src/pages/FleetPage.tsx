// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";

import { AddTpuModal, type AttachmentClient } from "../components/AddTpuModal";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { DiscoveryAccounts } from "../components/DiscoveryAccounts";
import { FleetInitScript, type FleetInitScriptClient } from "../components/FleetInitScript";
import * as S from "../components/ui";
import {
  formatDateTime,
  formatMoney,
  formatRelativeTime,
  formatShape,
  formatSpend,
  percent,
  summarizeShapes,
} from "../lib/format";
import { cellFailed, cellFailureSummary, cellStateLabel, cellTone } from "../lib/status";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";

const ACTIVE_LEASE_STATES = new Set(["active", "activating", "revoking"]);
const STATUS_OPTIONS =
  "all:All states|failed:Failed|healthy:Ready|starting:Starting|unavailable:Unavailable|draining:Draining|deleting:Deleting|unknown:Unknown state"
    .split("|")
    .map((s) => s.split(":") as [string, string]);
const CELL_STATE_BADGE = {
  ready: ["Ready", "healthy"],
  connecting: ["Connecting", "starting"],
  failing: ["Failing", "degraded"],
  waiting: ["No cell yet", "maintenance"],
} as const;
/** `max_workers: 0` (unbounded) is stored as this ceiling: MAX_POOL_WORKERS in eyvan/capacity/fleet_config.py. */
const UNBOUNDED_POOL_CELLS = 10_000;
/** Long lists open with this many rows; the rest are one click away. */
const FIRST_ROWS = 10;
/** Definitions follow docs/tutorial/01-what-is-eyvan.md. */
const WORDS: readonly S.KvRow[] = [
  ["Fleet", "A named group of pools you can send jobs to."],
  ["Pool", "One kind of machine, in one zone, with one purchase type."],
  ["Cell", "One machine allocation Eyvan obtained. This is what costs money."],
  ["Shape", "The hardware a job asks for."],
  ["Lease", "A job's hold on a cell."],
  ["Workload", "Your code plus the shape it asks for. This is what the scheduler runs."],
];

interface FleetPageProps {
  cells: T.Cell[];
  leases: T.CapacityLease[];
  onRefresh: () => Promise<void>;
  loadWarmth: (signal: AbortSignal) => Promise<T.WarmthReport>;
  loadBilling: (signal: AbortSignal) => Promise<T.BillingReport>;
  loadLaunchLatency: (signal: AbortSignal) => Promise<T.LaunchLatencyReport>;
  onDrainCell?: (cellId: string) => Promise<void>;
  onDeleteCell?: (cellId: string, options?: { force?: boolean }) => Promise<void>;
  onStopFleet?: (fleetName: string) => Promise<void>;
  loadPools?: (signal: AbortSignal) => Promise<T.CapacityPoolSummary[]>;
  loadFleetLeases?: (signal: AbortSignal) => Promise<T.CapacityLease[]>;
  onOpenWorkload?: (workloadId: string) => void;
  refreshRevision?: number;
  attachmentClient?: AttachmentClient;
  initScriptClient?: FleetInitScriptClient;
}
type FleetTab = "cells" | "fleets" | "leases" | "cloud" | "cost";
type TabDef = { id: FleetTab; label: string; problem?: string | false | null };
type Cred = { key: string; project: string | null; account: string | null };
type FleetGroup = {
  name: string;
  pools: T.CapacityPoolSummary[];
  shapes: string[];
  zones: string[];
  credentials: Cred[];
  disabled: number;
};

/** Whole dollars, except that a real cost under a dollar must not read as $0. */
const money = (value: number) => (value > 0 && value < 1 ? formatSpend(value) : formatMoney(value));
const capital = (value: string) => value.charAt(0).toUpperCase() + value.slice(1);
const words = (value: string) => value.toLowerCase().replace(/_/g, " ");

const credLabel = ({ project, account }: { project: string | null; account: string | null }) => (
  <>
    {project && <strong>{project}</strong>} {account && <span className="pool-credential-account">{account}</span>}
  </>
);

const cellLimit = (fleet: FleetGroup) => {
  const enabled = fleet.pools.filter((pool) => pool.enabled);
  return enabled.some((pool) => pool.maxCells >= UNBOUNDED_POOL_CELLS)
    ? "No limit set"
    : S.plural(
        enabled.reduce((n, pool) => n + pool.maxCells, 0),
        "cell",
      );
};

const warmthText = (pool: T.PoolWarmth) =>
  [
    pool.warm_cells > pool.floor
      ? `Ready now: ${pool.warm_cells}, ${pool.floor || "none"} requested`
      : `Kept ready: ${pool.warm_cells} of ${pool.floor}`,
    pool.window_active && "window active",
    pool.warm_idle_cells > 0 && `${pool.warm_idle_cells} idle`,
    pool.provisioning_cells && `${pool.provisioning_cells} provisioning`,
  ]
    .filter(Boolean)
    .join(", ");

const poolDefPanel = (o: {
  title: string;
  subtitle: string;
  error: string | null;
  errorTitle: string;
  /** Null while the report is still loading. */
  rows: S.KvRow[] | null;
  rowsLabel: string;
  loadingText: string;
  /** What the rows leave out, or why there are none. */
  rest?: string | false;
  header?: ReactNode;
}) => (
  <S.RegionPanel ariaLabel={o.title} title={o.title} subtitle={o.subtitle}>
    {S.errCard(o.error, o.errorTitle, { wrap: true })}
    {!o.error && !o.rows && S.note(o.loadingText)}
    {o.header}
    {o.rows && o.rows.length > 0 && S.kvList(o.rows, "definition-grid", { aria: o.rowsLabel })}
    {o.rows && o.rest && S.note(o.rest)}
  </S.RegionPanel>
);

export function FleetPage(p: FleetPageProps) {
  const { cells, leases, refreshRevision = 0, attachmentClient, initScriptClient } = p;
  const tabId = useId();
  const [ui, patchUi, setU] = S.useForm({
    attach: false as T.AttachmentInput | null | false,
    initScriptFleet: null as string | null,
    tab: "cells" as FleetTab,
    allLeases: false,
    allTpus: false,
    stopping: null as string | null,
    confirm: null as null | { kind: "stop"; fleet: string } | { kind: "drain" | "delete"; cell: T.Cell },
  });
  const [filters, , setF] = S.useForm({ region: "all", q: "", status: "all", lq: "", active: false });
  const [notices, patchNotice] = S.useForm<{ refreshed?: boolean; drained?: string; deleted?: string }>({});
  const refreshRevRef = useRef(refreshRevision);
  refreshRevRef.current = refreshRevision;
  const refreshAct = useAsyncAction();
  const dialogAct = useAsyncAction();
  const stopAct = useAsyncAction();

  const hasDiscovery = Boolean(attachmentClient?.listDiscoveredTpus);
  const fleetLeasesRes = S.useQuery((sig) => p.loadFleetLeases!(sig).catch(() => null), [p.loadFleetLeases], {
    enabled: Boolean(p.loadFleetLeases),
    rev: refreshRevision,
  });
  const costRes = S.useQuery(
    async (sig) => {
      const [warmth, billing] = await Promise.all([p.loadWarmth(sig), p.loadBilling(sig)]);
      return { warmth, billing };
    },
    [p.loadBilling, p.loadWarmth],
    { rev: refreshRevision },
  );
  const latencyRes = S.useQuery((sig) => p.loadLaunchLatency(sig), [p.loadLaunchLatency], { rev: refreshRevision });
  const poolsRes = S.useQuery((sig) => p.loadPools!(sig), [p.loadPools], {
    enabled: Boolean(p.loadPools),
    rev: refreshRevision,
  });
  const [pendingAccounts, setPendingAccounts] = useState<string[] | null>(null);
  const [fastPoll, setFastPoll] = useState(false);
  const discoveredRes = S.useQuery((sig) => attachmentClient!.listDiscoveredTpus!(sig), [attachmentClient], {
    enabled: hasDiscovery,
    rev: refreshRevision,
    pollMs: fastPoll ? 3000 : 60_000,
  });

  const fleetLeases = p.loadFleetLeases ? (fleetLeasesRes.data ?? null) : null;
  const effectiveLeases = fleetLeases ?? leases;
  const isFleetLeases = fleetLeases !== null;
  const isFleetOccupancy = cells.some((c) => c.occupancyScope === "fleet");
  const warmth = costRes.data?.warmth ?? null;
  const billing = costRes.data?.billing ?? null;
  const latency = latencyRes.data ?? null;
  const discovered = discoveredRes.data ?? null;
  const [scope, setScope] = S.usePatch({ account: "", project: "", zone: "" });
  const accounts = discovered?.accounts ?? [];
  const enabled = accounts.filter((a) => a.enabled).map((a) => a.account);
  // A scan can return no index (null), a provisional selection (0), or the previous snapshot.
  const awaitingScan =
    (discovered !== null && !discovered.discovered_at) ||
    (pendingAccounts !== null &&
      (enabled.length !== pendingAccounts.length || enabled.some((id) => !pendingAccounts.includes(id))));
  useEffect(() => {
    setFastPoll(awaitingScan);
    if (!awaitingScan) return setPendingAccounts(null);
    // Fall back to the normal polling cadence if a scan stalls or a signed-in identity changes.
    const timer = globalThis.setTimeout(() => {
      setFastPoll(false);
      setPendingAccounts(null);
    }, 60_000);
    return () => globalThis.clearTimeout(timer);
  }, [awaitingScan, pendingAccounts]);

  const applyAccounts = async (ids: string[]) => {
    if (!attachmentClient?.setDiscoveryAccounts) return;
    await attachmentClient.setDiscoveryAccounts(ids);
    setPendingAccounts(ids);
    setScope({ account: "", project: "", zone: "" });
    discoveredRes.reload();
  };

  const account = enabled.includes(scope.account) ? scope.account : "";
  const attachmentAccounts =
    accounts.length || pendingAccounts
      ? enabled.filter((id) => !pendingAccounts || pendingAccounts.includes(id))
      : undefined;
  const failingTpus = (discovered?.tpus ?? []).filter((t) => t.cell_state === "failing");
  const scopedTpus = [...failingTpus, ...(discovered?.tpus ?? []).filter((t) => t.cell_state !== "failing")]
    .filter((t) => !account || t.accounts?.includes(account))
    .map((t) =>
      attachmentAccounts ? { ...t, accounts: t.accounts?.filter((id) => attachmentAccounts.includes(id)) } : t,
    );
  const projects = [...new Set(scopedTpus.map((t) => t.project))].sort();
  const project = projects.includes(scope.project) ? scope.project : "";
  const projectTpus = scopedTpus.filter((t) => !project || t.project === project);
  const zones = [...new Set(projectTpus.map((t) => t.zone))].sort();
  const zone = zones.includes(scope.zone) ? scope.zone : "";
  const visibleTpus = projectTpus.filter((t) => !zone || t.zone === zone);

  // A lease reports 0 both for "no price" and for a declared price of zero. Only a billing report
  // that found a price on every cell proves the zero is real.
  const zeroIsPriced = billing !== null && billing.unpriced_cells === 0;
  const everyCellUnpriced = billing !== null && billing.cells > 0 && billing.unpriced_cells >= billing.cells;

  const { regions, effectiveRegion, visibleRegions, activeLeases, visibleLeases } = useMemo(() => {
    const regs = [...new Set(cells.map((c) => c.region))];
    const effReg = filters.region === "all" || regs.includes(filters.region) ? filters.region : "all";
    const cq = filters.q.trim().toLowerCase();
    const lq = filters.lq.trim().toLowerCase();
    const byRegion = new Map<string, T.Cell[]>();
    for (const c of cells) {
      if (effReg !== "all" && c.region !== effReg) continue;
      if (filters.status === "failed" ? !cellFailed(c) : filters.status !== "all" && c.status !== filters.status)
        continue;
      if (cq && ![c.name, c.zone, c.backend, ...(c.activeProjects ?? [])].some((s) => s.toLowerCase().includes(cq)))
        continue;
      byRegion.set(c.region, [...(byRegion.get(c.region) ?? []), c]);
    }
    const isActive = (l: T.CapacityLease) => ACTIVE_LEASE_STATES.has(l.state);
    return {
      regions: regs,
      effectiveRegion: effReg,
      visibleRegions: [...byRegion],
      activeLeases: effectiveLeases.filter(isActive),
      // Active leases first, so a shortened list never hides one behind history.
      visibleLeases: effectiveLeases
        .filter(
          (l) =>
            (!filters.active || isActive(l)) &&
            (!lq || [l.id, l.workloadId ?? "", l.owner, l.cell].some((s) => s.toLowerCase().includes(lq))),
        )
        .sort((a, b) => Number(isActive(b)) - Number(isActive(a)) || b.expiresAt.localeCompare(a.expiresAt)),
    };
  }, [cells, effectiveLeases, filters]);

  const failedCells = cells.filter(cellFailed).length;
  const healthyCells = cells.filter((c) => c.status === "healthy").length;
  const avgUtil = Math.round(cells.reduce((s, c) => s + c.utilization, 0) / Math.max(cells.length, 1));
  const spotLeases = activeLeases.filter((l) => l.class === "spot").length;
  const rate = activeLeases.reduce((s, l) => s + l.spendPerHour, 0);
  const unpricedLeases = zeroIsPriced ? 0 : activeLeases.filter((l) => !l.spendPerHour).length;
  const rateDetail = !activeLeases.length
    ? "No active leases"
    : !unpricedLeases
      ? "For all active leases"
      : billing
        ? `${everyCellUnpriced ? "No price set" : "No price set, or free,"} for ${S.plural(unpricedLeases, "active lease")}`
        : costRes.errorMessage
          ? "Could not check prices"
          : "Checking prices";
  const statRows: S.StatRow[] = [
    [
      "Cells online",
      `${healthyCells}/${cells.length}`,
      `${cells.length - healthyCells} not ready${failedCells ? `, ${failedCells} failed` : ""}`,
      failedCells ? "critical" : healthyCells === cells.length ? "positive" : "warning",
    ],
    [
      "Average utilization",
      `${avgUtil}%`,
      `Scheduler allocation ${isFleetOccupancy ? "across all projects" : "for the selected project only"}, not device activity`,
      avgUtil > 85 ? "warning" : "positive",
    ],
    [
      "Active leases",
      String(activeLeases.length),
      `${spotLeases} on preemptible capacity${isFleetLeases ? ", across all projects" : ""}`,
      "accent",
    ],
    [
      "Current rate",
      !unpricedLeases ? `${money(rate)}/h` : rate > 0 ? `At least ${money(rate)}/h` : "Unknown",
      rateDetail,
      unpricedLeases ? "warning" : "accent",
    ],
  ];

  const [fleets, poolCredentials] = useMemo(() => {
    const grouped = new Map<
      string,
      {
        name: string;
        pools: T.CapacityPoolSummary[];
        shapes: Set<string>;
        zones: Set<string>;
        creds: Map<string, Cred>;
        disabled: number;
      }
    >();
    const creds = new Map<string, Cred & { poolCount: number }>();
    for (const pool of poolsRes.data ?? []) {
      let g = grouped.get(pool.fleetName);
      if (!g) {
        g = { name: pool.fleetName, pools: [], shapes: new Set(), zones: new Set(), creds: new Map(), disabled: 0 };
        grouped.set(pool.fleetName, g);
      }
      g.pools.push(pool);
      if (pool.acceleratorType) g.shapes.add(pool.acceleratorType);
      if (pool.zone) g.zones.add(pool.zone);
      if (!pool.enabled) g.disabled += 1;
      if (pool.providerProject || pool.providerAccount) {
        const project = pool.providerProject ?? null;
        const account = pool.providerAccount ?? null;
        const key = `${project ?? ""}::${account ?? ""}`;
        if (!g.creds.has(key)) g.creds.set(key, { key, project, account });
        const cur = creds.get(key);
        if (cur) cur.poolCount += 1;
        else creds.set(key, { key, project, account, poolCount: 1 });
      }
    }
    const fl: FleetGroup[] = [...grouped.values()]
      .map((g) => ({
        name: g.name,
        pools: g.pools,
        shapes: [...g.shapes],
        zones: [...g.zones],
        credentials: [...g.creds.values()],
        disabled: g.disabled,
      }))
      .sort((a, b) => a.name.localeCompare(b.name));
    const pc = [...creds.values()].sort((a, b) =>
      `${a.project ?? ""}:${a.account ?? ""}`.localeCompare(`${b.project ?? ""}:${b.account ?? ""}`),
    );
    return [fl, pc] as const;
  }, [poolsRes.data]);

  const [warmRows, latencyRows] = useMemo(() => {
    const warm = warmth?.pools
      .filter((pl) => pl.floor > 0 || pl.warm_cells > 0 || pl.window_active || Boolean(pl.provisioning_cells))
      .sort((a, b) => b.warm_cells - a.warm_cells || b.floor - a.floor || a.pool_id.localeCompare(b.pool_id))
      .map((pl): S.KvRow => [pl.pool_id, warmthText(pl), undefined, "monospace"]);
    const measured = latency?.pools
      .filter((pl) => pl.samples > 0 || pl.cells_in_cooldown > 0)
      .map(
        (pl): S.KvRow => [
          pl.pool_id,
          `${pl.samples === 0 ? "No start times measured" : `p95 ${Math.round(pl.p95_seconds ?? 0)}s over ${S.plural(pl.samples, "provision")}`}${pl.cells_in_cooldown > 0 ? `, ${pl.cells_in_cooldown} in cooldown` : ""}`,
          undefined,
          "monospace",
        ],
      );
    return [warm ?? null, measured ?? null] as const;
  }, [latency, warmth]);
  const poolsWithoutWarm = (warmth?.pools.length ?? 0) - (warmRows?.length ?? 0);
  const poolsWithoutTimes = (latency?.pools.length ?? 0) - (latencyRows?.length ?? 0);

  const refreshInventory = async () => {
    patchNotice({ refreshed: false });
    if (await refreshAct.run(() => p.onRefresh().then(() => true), "Unable to refresh fleet inventory")) {
      patchNotice({ refreshed: true });
    }
  };
  const openCellConfirm = (kind: "drain" | "delete", cell: T.Cell) => {
    dialogAct.clearError();
    patchNotice(kind === "drain" ? { drained: undefined } : { deleted: undefined });
    patchUi({ confirm: { kind, cell } });
  };

  const leaseColumns = useMemo(
    () =>
      S.cols<T.CapacityLease>([
        [
          "lease",
          "Lease",
          (l) =>
            S.resCell(
              l.id,
              l.workloadId && p.onOpenWorkload
                ? S.uiBtn(null, l.workloadId, () => p.onOpenWorkload!(l.workloadId!), "text", { cls: "monospace" })
                : (l.workloadId ?? "Cell kept ready, no workload"),
              true,
            ),
        ],
        ["owner", "Project", (l) => l.owner, "monospace"],
        ["cell", "Cell", (l) => <span title={l.cell}>{l.cell}</span>, "monospace cell-ellipsis"],
        ["cap", "Capacity", (l) => S.resCell(l.resource, l.amount)],
        ["cls", "Class", (l) => (l.class ? S.badge(l.class, l.class, false, false) : S.DASH)],
        ["state", "State", (l) => S.badge(l.state, l.state)],
        [
          "spend",
          "Rate",
          (l) =>
            l.spendPerHour || zeroIsPriced
              ? `${money(l.spendPerHour)}/h`
              : everyCellUnpriced
                ? "No price set"
                : billing
                  ? "No price set, or free"
                  : "Unknown",
        ],
        ["exp", "Expires", (l) => formatDateTime(l.expiresAt), "nowrap"],
      ]),
    [billing, everyCellUnpriced, p.onOpenWorkload, zeroIsPriced],
  );

  const fleetColumns = useMemo(
    () =>
      S.cols<FleetGroup>([
        [
          "fleet",
          "Fleet",
          (f) => S.resCell(f.name, f.disabled > 0 ? `${S.plural(f.disabled, "pool")} disabled` : undefined),
        ],
        [
          "state",
          "State",
          (f) =>
            f.disabled >= f.pools.length
              ? S.badge("stopped", "maintenance")
              : f.disabled > 0
                ? S.badge("partly enabled", "starting")
                : S.badge("enabled", "healthy"),
        ],
        ["ceiling", "Cell limit", cellLimit, "nowrap"],
        [
          "cred",
          "Project and account",
          (f) =>
            f.credentials.length > 0 ? (
              <div className="pool-credential-stack">
                {f.credentials.map((c) => (
                  <span className="pool-credential-line monospace" key={c.key}>
                    {credLabel(c)}
                  </span>
                ))}
              </div>
            ) : (
              S.DASH
            ),
        ],
        ["pools", "Pools", (f) => f.pools.length],
        ["shapes", "Shapes", (f) => S.resCell(summarizeShapes(f.shapes))],
        [
          "zone",
          "Zone",
          (f) =>
            f.zones.length > 0 ? (
              <div className="pool-credential-stack">
                {f.zones.map((z) => (
                  <span className="pool-credential-line monospace" key={z}>
                    {z}
                  </span>
                ))}
              </div>
            ) : (
              S.DASH
            ),
        ],
        (Boolean(p.onStopFleet) || Boolean(initScriptClient)) && [
          "actions",
          S.sr("Actions"),
          (f) => (
            <div className="attachment-actions fleet-row-actions">
              {initScriptClient &&
                S.uiBtn(
                  null,
                  "Init script",
                  () => patchUi({ initScriptFleet: ui.initScriptFleet === f.name ? null : f.name }),
                  "secondary",
                  { pressed: ui.initScriptFleet === f.name, aria: `Init script for ${f.name}` },
                )}
              {p.onStopFleet &&
                (f.disabled < f.pools.length ? (
                  S.uiBtn(
                    null,
                    ui.stopping === f.name ? "Stopping" : "Stop",
                    () => patchUi({ confirm: { kind: "stop", fleet: f.name } }),
                    "danger",
                    { disabled: ui.stopping === f.name, cls: "fleet-quiet-danger" },
                  )
                ) : (
                  <details className="fleet-disclosure">
                    <summary>How to start again</summary>
                    <p>
                      If Eyvan generated this fleet, run <code>eyvan up --select {f.name}</code>. If it has its own
                      config file, run <code>eyvan up</code> with the path to that file.
                    </p>
                  </details>
                ))}
            </div>
          ),
        ],
      ]),
    [initScriptClient, p.onStopFleet, patchUi, ui.initScriptFleet, ui.stopping],
  );

  const discoveredColumns = useMemo(
    () =>
      S.cols<T.DiscoveredTpu>([
        [
          "tpu",
          "TPU",
          (t) => (
            <>
              <strong>{t.name}</strong>
              <span className="fleet-cell-sub">
                <span>Fleet</span>
                <span className="monospace discovered-fleet" title={t.fleet}>
                  {t.fleet}
                </span>
              </span>
              {t.accounts && t.accounts.length > 0 && (
                <span className="fleet-cell-sub">
                  {t.accounts.map((id) => (
                    <span key={id}>{id}</span>
                  ))}
                </span>
              )}
            </>
          ),
        ],
        ["type", "Type", (t) => S.resCell(t.accelerator_type, t.capacity_class.replace("_", "-"))],
        [
          "zone",
          "Zone",
          (t) => (
            <>
              <span className="monospace">{t.zone}</span>
              <span className="fleet-cell-sub">{t.project}</span>
            </>
          ),
        ],
        [
          "state",
          "State",
          (t) => {
            if (!t.connected) return S.statusPill(t.state === "READY" ? "healthy" : "unknown", capital(words(t.state)));
            const [label, tone] = t.cell_state ? CELL_STATE_BADGE[t.cell_state] : (["Connected", "healthy"] as const);
            return (
              <>
                {S.badge(label, tone)}
                {t.state !== "READY" && <span className="fleet-cell-sub">Google Cloud reports {words(t.state)}</span>}
                {t.cell_state === "failing" && (
                  <p className="fleet-cell-failure">
                    {t.last_error ?? "The last capacity request failed."}
                    {t.next_attempt_at ? ` Retrying automatically after ${formatDateTime(t.next_attempt_at)}.` : ""}
                  </p>
                )}
              </>
            );
          },
          "discovered-state",
        ],
        [
          "action",
          "Action",
          (t) => {
            if (t.connected) return <span className="muted">Already added</span>;
            const identity = account || t.accounts?.[0];
            return S.uiBtn(
              null,
              "Connect",
              () =>
                patchUi({
                  attach: {
                    target: t.name,
                    kind: "tpu",
                    fleet: t.fleet,
                    project: t.project,
                    zone: t.zone,
                    ...(identity ? { account: identity } : {}),
                  },
                }),
              "secondary",
              {
                disabled: t.state !== "READY" || awaitingScan || (accounts.length > 0 && !identity),
                title: t.state !== "READY" ? "Only a ready TPU can be connected" : undefined,
              },
            );
          },
        ],
      ]),
    [account, accounts.length, awaitingScan, patchUi],
  );

  const runConfirm = async () => {
    const cf = ui.confirm;
    if (!cf) return;
    if (cf.kind === "stop") {
      if (!p.onStopFleet) return;
      const name = cf.fleet;
      const revBefore = refreshRevRef.current;
      patchUi({ confirm: null, stopping: name });
      void stopAct
        .run(() => p.onStopFleet!(name), "Could not stop the fleet")
        .finally(() => {
          patchUi({ stopping: null });
          if (refreshRevRef.current === revBefore) poolsRes.reload();
        });
      return;
    }
    const isDrain = cf.kind === "drain";
    const fn = isDrain
      ? p.onDrainCell
        ? () => p.onDrainCell!(cf.cell.id)
        : null
      : p.onDeleteCell
        ? () =>
            cf.cell.state === "deleting" ? p.onDeleteCell!(cf.cell.id, { force: true }) : p.onDeleteCell!(cf.cell.id)
        : null;
    if (!fn) return;
    const ok = await dialogAct.run(
      () => fn().then(() => true),
      isDrain ? "Unable to drain this cell" : "Unable to delete this cell",
    );
    if (ok) {
      patchNotice(isDrain ? { drained: cf.cell.name } : { deleted: cf.cell.name });
      patchUi({ confirm: null });
    }
  };

  const confirmDialogProps = (() => {
    const cf = ui.confirm;
    if (!cf) return null;
    if (cf.kind === "stop") {
      return {
        title: `Stop ${cf.fleet}?`,
        confirmLabel: "Stop fleet",
        destructive: true,
        busy: ui.stopping === cf.fleet,
        error: stopAct.error,
        consequence:
          "Every pool in this fleet is disabled and its ceiling set to zero, so the autoscaler releases what is running. The fleet definition survives. Apply the same config again to bring it back.",
      };
    }
    const c = cf.cell;
    const base = { busy: dialogAct.busy, error: dialogAct.error };
    if (cf.kind === "drain") {
      const fl = c.occupancyScope === "fleet";
      return {
        ...base,
        title: `Drain ${c.name}`,
        confirmLabel: "Drain cell",
        confirmPhrase: c.name,
        consequence: (
          <>
            <p>
              The scheduler stops placing new work on <strong>{c.name}</strong>. Its agent begins releasing capacity,
              and the cell is released once every lease has left it.
            </p>
            <p>
              {c.activeWorkloads
                ? `${c.activeWorkloads} ${fl ? "" : "selected-project "}workload${c.activeWorkloads === 1 ? (fl ? " currently holds" : " currently hold") : "s currently hold"} capacity here${fl && c.activeProjects?.length ? ` (${c.activeProjects.join(", ")})` : ""}. Their leases end when this cell releases, and each one reschedules elsewhere if its retry budget allows.`
                : `No ${fl ? "active" : "selected-project"} workloads currently hold capacity here${fl ? " across the fleet" : ""}.`}
            </p>
            {!fl && <p>Other-project occupancy is unknown. Draining this cell may also interrupt their workloads.</p>}
          </>
        ),
      };
    }
    if (c.state === "deleting") {
      return {
        ...base,
        title: `Force delete cell ${c.name}?`,
        confirmLabel: "Force delete",
        confirmPhrase: c.name,
        destructive: true,
        consequence: (
          <>
            <p>
              <strong>The machine may keep running, and billing.</strong> Check your cloud provider and delete the
              machine there if it still exists.
            </p>
            <p>
              Eyvan removes <strong>{c.name}</strong> from its inventory now, without waiting for the cell agent to
              confirm release, and stops retrying the release. Use this only when the agent is gone for good or cannot
              be reached.
            </p>
          </>
        ),
      };
    }
    return {
      ...base,
      title: `Delete cell ${c.name}?`,
      confirmLabel: "Delete cell",
      destructive: true,
      consequence: (
        <p>
          Permanently marks cell <strong>{c.name}</strong> as deleted in the fleet inventory. This works only for an
          unavailable or draining cell with no active leases.
        </p>
      ),
    };
  })();

  const showProjects = cells.some((c) => (c.activeProjects?.length ?? 0) > 0);
  const hasCellActions = Boolean(p.onDrainCell || p.onDeleteCell);
  const cellColCount = 6 + (showProjects ? 1 : 0) + (hasCellActions ? 1 : 0);
  const workloadsLabel = isFleetOccupancy ? "Fleet workloads" : "Selected-project workloads";

  const renderCellRow = (cell: T.Cell) => {
    const { name, status, state, activeWorkloads, utilization, unavailableReason, unavailableDetail } = cell;
    const multiHost = (cell.observedHosts ?? 1) > 1;
    const force = state === "deleting";
    const hasHb = Number.isFinite(Date.parse(cell.lastHeartbeat)) && Date.parse(cell.lastHeartbeat) > 0;
    // Provider text without a reason code is still a reported error, not "no reason".
    const failure = cellFailureSummary({
      ...cell,
      unavailableReason: unavailableReason || (unavailableDetail ? "provider_error" : undefined),
    });
    const raw = [unavailableReason, unavailableDetail].filter(Boolean).join(": ");
    // "0% allocated" on a dead cell says nothing; its size still does.
    const dead = cellFailed(cell) && !activeWorkloads;
    const shape = cell.acceleratorType ? formatShape(cell.acceleratorType, cell.workers) : cell.topology;
    const leaving = status === "draining" || status === "deleting";
    const deletable = Boolean(p.onDeleteCell) && status !== "healthy" && status !== "starting";
    return (
      <tr className="fleet-cell-row" key={cell.id}>
        <td className="fleet-cell-name" data-label="Cell">
          <strong className="monospace" title={name}>
            {name}
          </strong>
          <span className="fleet-cell-sub">
            <span>{cell.backend}</span>
            {cell.providerAccount && <span>{cell.providerAccount}</span>}
          </span>
        </td>
        <td data-label="Shape">
          <span className="fleet-cell-shape">{shape}</span>
          <span className="fleet-cell-sub">
            <span className="monospace" title="Zone">
              {cell.zone}
            </span>
            {shape !== cell.topology && cell.topology !== "Unspecified" && (
              <span title="Topology">{cell.topology}</span>
            )}
            {multiHost && <span>{S.plural(cell.observedHosts ?? 1, "host")}</span>}
          </span>
        </td>
        <td className="fleet-cell-state" data-label="State">
          {S.statusPill(cellTone(cell), cellStateLabel(cell))}
          {cell.capacityClass && (
            <span className="fleet-cell-sub">
              <span>{cell.capacityClass.replace("_", "-")}</span>
            </span>
          )}
          {failure && <p className="fleet-cell-failure">{failure}</p>}
          {raw && (failure || unavailableDetail) && (
            <details className="fleet-disclosure">
              <summary>Details</summary>
              <pre className="fleet-cell-raw">{raw}</pre>
            </details>
          )}
        </td>
        <td className="fleet-cell-resources" data-label="Chips and resources">
          {cell.resources.map((res) => {
            const util = percent(res.used, res.total);
            return (
              <div key={res.name} className="fleet-cell-resource">
                <span className="fleet-cell-resource-label">
                  {res.name}
                  {multiHost && (res.name === "CPU" || res.name === "Memory GiB") && (
                    <span className="resource-unit-hint">per host</span>
                  )}
                </span>
                <span className="fleet-cell-resource-count">
                  {dead ? res.total.toLocaleString() : `${res.used.toLocaleString()}/${res.total.toLocaleString()}`}
                </span>
                {!dead && S.progress(util, `${name} ${res.name} allocated`, util > 85 ? "amber" : "accent")}
              </div>
            );
          })}
        </td>
        <td data-label={workloadsLabel}>
          <span>{activeWorkloads} active</span>
          {!dead && (
            <span className="fleet-cell-sub">
              <span>{utilization}% allocated</span>
            </span>
          )}
        </td>
        {showProjects && (
          <td data-label="In use by">
            {cell.activeProjects && cell.activeProjects.length > 0 ? (
              <span className="fleet-cell-projects" title="Projects holding an active lease">
                {cell.activeProjects.map((proj) => (
                  <span key={proj}>{proj}</span>
                ))}
              </span>
            ) : (
              S.DASH
            )}
          </td>
        )}
        <td className="nowrap" data-label="Heartbeat" title={hasHb ? formatDateTime(cell.lastHeartbeat) : undefined}>
          {hasHb ? formatRelativeTime(cell.lastHeartbeat) : <span className="muted">not received</span>}
        </td>
        {hasCellActions && (
          <td className="fleet-cell-actions">
            {p.onDrainCell &&
              S.uiBtn(
                Ic.MinusCircle,
                !leaving ? "Drain" : force ? "Releasing" : "Draining",
                () => openCellConfirm("drain", cell),
                "ghost-sm",
                leaving,
              )}
            {deletable &&
              S.uiBtn(
                Ic.Trash2,
                force ? "Force delete" : "Delete cell",
                () => openCellConfirm("delete", cell),
                "danger",
                { aria: `${force ? "Force delete" : "Delete"} cell ${name}`, cls: "fleet-quiet-danger" },
              )}
          </td>
        )}
      </tr>
    );
  };

  const renderCellTable = (groups: typeof visibleRegions) => (
    <div className="table-scroll fleet-cells-scroll">
      <table className="data-table fleet-cells-table" aria-label="Scheduling cells">
        <thead>
          <tr>
            <th>Cell</th>
            <th>Shape</th>
            <th>State</th>
            <th>Chips and resources</th>
            <th>{workloadsLabel}</th>
            {showProjects && <th>In use by</th>}
            <th>Heartbeat</th>
            {hasCellActions && <th>{S.sr("Actions")}</th>}
          </tr>
        </thead>
        {groups.map(([region, list]) => (
          <tbody key={region}>
            <tr className="fleet-region-row">
              <th colSpan={cellColCount} scope="rowgroup">
                {region} <span>{S.plural(list.length, "cell")}</span>
              </th>
            </tr>
            {list.map(renderCellRow)}
          </tbody>
        ))}
      </table>
    </div>
  );

  const showAll = (total: number, noun: string, on: () => void) => (
    <div className="fleet-show-all">{S.uiBtn(null, `Show all ${total} ${noun}`, on, "ghost-sm")}</div>
  );

  const cost = (value: number, suffix = "") =>
    `${money(value)}${suffix}${billing && billing.unpriced_cells > 0 ? " (priced cells only)" : ""}`;
  const warmCells = (warmth?.pools ?? []).reduce((n, pool) => n + pool.warm_cells, 0);
  const warmHourlyCost = (warmth?.pools ?? []).reduce((t, pool) => t + pool.hourly_cost, 0);

  const tabs = (
    [
      {
        id: "cells",
        label: `Cells (${cells.length})`,
        problem: failedCells > 0 && `${S.plural(failedCells, "cell")} failed`,
      },
      p.loadPools && {
        id: "fleets",
        label: poolsRes.data ? `Fleets (${fleets.length})` : "Fleets",
        problem:
          (poolsRes.errorMessage && "could not read capacity pools") || (stopAct.error && "could not stop a fleet"),
      },
      { id: "leases", label: `Leases (${effectiveLeases.length})` },
      hasDiscovery && {
        id: "cloud",
        label: discovered?.discovered_at ? `Cloud TPUs (${discovered.tpus.length})` : "Cloud TPUs",
        problem:
          (discoveredRes.errorMessage && "could not read discovered TPUs") ||
          (failingTpus.length > 0 && `${S.plural(failingTpus.length, "TPU")} failing`) ||
          (accounts.some((a) => a.enabled && a.error) && "an account could not be read"),
      },
      {
        id: "cost",
        label: "Cost and speed",
        problem:
          (costRes.errorMessage && "could not read fleet cost") ||
          (latencyRes.errorMessage && "could not read launch latency"),
      },
    ] satisfies Array<TabDef | false | undefined>
  ).filter((t): t is Exclude<typeof t, false | undefined> => Boolean(t));
  const tab = tabs.some((t) => t.id === ui.tab) ? ui.tab : "cells";
  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const next: number | undefined = {
      ArrowRight: (index + 1) % tabs.length,
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    document.getElementById(`${tabId}-${tabs[next].id}-tab`)?.focus();
    setU("tab")(tabs[next].id);
  };
  // Every panel stays mounted: leaving a tab must not drop an unsaved init script or account choice.
  const panel = (id: FleetTab, children: ReactNode) => (
    <div
      role="tabpanel"
      id={`${tabId}-${id}-panel`}
      aria-labelledby={`${tabId}-${id}-tab`}
      hidden={tab !== id}
      className="fleet-tab-panel"
    >
      {children}
    </div>
  );

  return (
    <div className="page-stack">
      {attachmentClient && (
        <AddTpuModal
          open={ui.attach !== false}
          client={attachmentClient}
          initial={ui.attach || null}
          accounts={attachmentAccounts}
          onClose={() => patchUi({ attach: false })}
          onConnected={async () => {
            await p.onRefresh();
            discoveredRes.reload();
          }}
        />
      )}
      {S.statGrid(statRows, "metric-grid metric-grid-four")}
      <details className="fleet-disclosure">
        <summary>What these words mean</summary>
        {S.kvList(WORDS, "fleet-words")}
      </details>

      <div className="fleet-toolbar">
        <div className="tabs fleet-tabs" role="tablist" aria-label="Fleet views">
          {tabs.map((t, index) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              id={`${tabId}-${t.id}-tab`}
              aria-controls={`${tabId}-${t.id}-panel`}
              aria-selected={tab === t.id}
              tabIndex={tab === t.id ? 0 : -1}
              className={tab === t.id ? "tab-active" : undefined}
              title={t.problem ? capital(t.problem) : undefined}
              onClick={() => setU("tab")(t.id)}
              onKeyDown={(e) => onTabKey(e, index)}
            >
              {t.label}
              {t.problem && (
                <>
                  {S.ico(Ic.AlertTriangle, 14, "fleet-tab-problem")}
                  {S.sr(`: ${t.problem}`)}
                </>
              )}
            </button>
          ))}
        </div>
        <div className="attachment-actions">
          {S.spinBtn("Refresh inventory", refreshAct.busy, "Refreshing", () => void refreshInventory(), { sz: 16 })}
          {attachmentClient && S.uiBtn(Ic.Plus, "Add TPU", () => patchUi({ attach: null }), "primary")}
        </div>
      </div>
      {S.errCard(refreshAct.error, "Unable to refresh fleet inventory", {
        wrap: true,
        retry: () => void refreshInventory(),
        onDismiss: refreshAct.clearError,
      })}
      {notices.refreshed && (
        <div className="inline-status" role="status">
          Fleet inventory reloaded from Eyvan.
        </div>
      )}

      {panel(
        "cells",
        <S.Panel className="fleet-cells-section">
          <div className="section-toolbar">
            <div>
              <h2>Scheduling cells</h2>
              <p>Shape, state, and committed resources for each cell</p>
            </div>
            <div className="filter-group">
              {cells.length > 2 && S.searchBox(filters.q, setF("q"), "Filter cells", "Search cells…")}
              {S.srSel("Filter by status", filters.status, setF("status"), STATUS_OPTIONS)}
              {regions.length > 1 &&
                S.srSel("Filter by region", effectiveRegion, setF("region"), [["all", "All regions"], ...regions])}
            </div>
          </div>
          {!attachmentClient && (
            <p className="panel-note">
              To attach an existing TPU, run <code>eyvan gcp connect --tpu NAME</code> on the control-plane host, then
              refresh inventory here to see the registered cells and pools.
            </p>
          )}
          {notices.drained && (
            <div className="inline-notice" role="status">
              {notices.drained} is draining. It stops accepting work now and releases once its leases end.
            </div>
          )}
          {notices.deleted && (
            <div className="inline-notice" role="status">
              {notices.deleted} was removed from active fleet inventory.
            </div>
          )}
          {visibleRegions.length > 0
            ? renderCellTable(visibleRegions)
            : S.empty(
                cells.length === 0 ? "No scheduling cells registered" : "No cells match these filters",
                cells.length > 0
                  ? "Adjust the region, status, or search filter to inspect other cells."
                  : attachmentClient
                    ? "Use Add TPU to connect a machine. Cells also appear when a fleet starts one for a job."
                    : "Cells appear when a fleet starts one for a job, or when you attach a machine.",
              )}
        </S.Panel>,
      )}

      {p.loadPools &&
        panel(
          "fleets",
          <>
            <S.RegionPanel
              ariaLabel="Applied fleets"
              title="Applied fleets"
              subtitle="What this project may submit to, whether or not anything is running on it"
            >
              {poolsRes.loading && <p className="panel-note">Reading capacity pools…</p>}
              {!poolsRes.loading && !poolsRes.errorMessage && fleets.length === 0 && (
                <p className="panel-note">No fleets are applied.</p>
              )}
              {poolCredentials.length > 0 && (
                <div className="pool-credentials-bar" aria-label="Configured GCP projects and accounts">
                  <span className="pool-credentials-label">Cloud projects and accounts</span>
                  <div className="pool-credentials-list">
                    {poolCredentials.map((c) => (
                      <span className="pool-credential-pill monospace" key={c.key}>
                        {credLabel(c)}
                        <span className="pool-credential-count">{S.plural(c.poolCount, "pool")}</span>
                      </span>
                    ))}
                  </div>
                </div>
              )}
              {fleets.length > 0 && S.table(fleets, fleetColumns, (f) => f.name)}
              {S.errCard(poolsRes.errorMessage, "Could not read capacity pools", {
                wrap: true,
                retry: poolsRes.reload,
                retryLabel: "Retry pool listing",
              })}
            </S.RegionPanel>
            {S.errCard(stopAct.error, "Could not stop fleet", { compact: true, onDismiss: stopAct.clearError })}
            {initScriptClient && ui.initScriptFleet && (
              <FleetInitScript
                key={ui.initScriptFleet}
                fleet={ui.initScriptFleet}
                client={initScriptClient}
                onClose={() => patchUi({ initScriptFleet: null })}
              />
            )}
          </>,
        )}

      {panel(
        "leases",
        <S.Panel
          className="data-panel"
          title="Leases"
          subtitle={`What holds each cell: a workload, or a pool that keeps cells ready${isFleetLeases ? ". Shows all projects." : "."}`}
        >
          {effectiveLeases.length > 0 &&
            S.filterBar(
              filters.lq,
              setF("lq"),
              "Filter leases",
              "Filter lease, workload, project, or cell…",
              visibleLeases.length,
              effectiveLeases.length,
              S.check(`Active only (${activeLeases.length})`, filters.active, setF("active"), {
                cls: "replayed-toggle",
              }),
            )}
          {S.table(
            ui.allLeases ? visibleLeases : visibleLeases.slice(0, FIRST_ROWS),
            leaseColumns,
            (l) => l.id,
            effectiveLeases.length === 0 ? "No capacity leases yet" : "No leases match these filters",
            effectiveLeases.length === 0
              ? "Leases appear once workloads claim capacity on registered cells."
              : "Uncheck Active only or clear the search filter to inspect historical leases.",
          )}
          {!ui.allLeases &&
            visibleLeases.length > FIRST_ROWS &&
            showAll(visibleLeases.length, "leases", () => patchUi({ allLeases: true }))}
        </S.Panel>,
      )}

      {hasDiscovery &&
        panel(
          "cloud",
          <S.RegionPanel
            ariaLabel="TPUs in your Google Cloud"
            title="TPUs in your Google Cloud"
            subtitle={
              <>
                Refreshes every 5 minutes. Use <code>init(fleet=…)</code> to connect a TPU on first use.
              </>
            }
          >
            {S.errCard(discoveredRes.errorMessage, "Could not read discovered TPUs", {
              wrap: true,
              retry: discoveredRes.reload,
            })}
            {discovered === null && !discoveredRes.errorMessage && (
              <p className="panel-note">Reading discovered TPUs…</p>
            )}
            {awaitingScan && (
              <p role="status" className="panel-note">
                The local plane is reading your GCP projects…
              </p>
            )}
            {discovered && (
              <DiscoveryAccounts
                data={discovered}
                pending={pendingAccounts}
                apply={attachmentClient?.setDiscoveryAccounts ? applyAccounts : undefined}
              />
            )}
            {discovered && !awaitingScan && discovered.tpus.length === 0 && (
              <p className="panel-note">
                {accounts.length && !enabled.length
                  ? "Discovery is disabled for all accounts."
                  : Object.keys(discovered.skipped).length || accounts.some((a) => a.error)
                    ? "No TPU VMs observed. Discovery was incomplete."
                    : `No TPU VMs observed in ${S.plural(discovered.projects.length, "project")}.`}
              </p>
            )}
            {discovered && discovered.tpus.length > 0 && (
              <div className="filter-group discovery-filters">
                {accounts.length > 0 &&
                  S.srSel("Filter by account", account, (v) => setScope({ account: v, project: "", zone: "" }), [
                    ["", "All accounts"],
                    ...enabled,
                  ])}
                {S.srSel("Filter by project", project, (v) => setScope({ project: v, zone: "" }), [
                  ["", "All projects"],
                  ...projects,
                ])}
                {S.srSel("Filter by zone", zone, (v) => setScope({ zone: v }), [["", "All zones"], ...zones])}
                <span role="status" className="table-count">
                  {S.plural(visibleTpus.length, "TPU")}
                </span>
              </div>
            )}
            {visibleTpus.length > 0 &&
              S.table(
                ui.allTpus ? visibleTpus : visibleTpus.slice(0, FIRST_ROWS),
                discoveredColumns,
                (t) => t.fleet,
                undefined,
                undefined,
                "data-table discovered-table",
              )}
            {!ui.allTpus &&
              visibleTpus.length > FIRST_ROWS &&
              showAll(visibleTpus.length, "TPUs", () => patchUi({ allTpus: true }))}
          </S.RegionPanel>,
        )}

      {panel(
        "cost",
        <>
          {poolDefPanel({
            title: "Warm capacity and cost",
            subtitle: "Which idle cost you asked for, and which you did not",
            error: costRes.errorMessage,
            errorTitle: "Unable to read fleet cost",
            rows: warmRows,
            rowsLabel: "Cells kept ready",
            loadingText: "Reading the billing clock…",
            rest: warmth?.pools.length
              ? poolsWithoutWarm > 0 &&
                `${S.plural(poolsWithoutWarm, "pool")} ${poolsWithoutWarm === 1 ? "keeps" : "keep"} no cells ready.`
              : "No pool declares a warm floor.",
            header: billing && (
              <>
                {S.kvList(
                  [
                    ["Fleet cost, all time", everyCellUnpriced ? "No price set" : cost(billing.accrued_cost)],
                    ["Idle cost, all time", everyCellUnpriced ? "No price set" : cost(billing.idle_cost)],
                    [
                      "Current rate for ready cells",
                      warmCells > 0 && !warmHourlyCost && !zeroIsPriced
                        ? everyCellUnpriced
                          ? "No price set"
                          : "No price set, or free"
                        : warmCells > 0
                          ? cost(warmHourlyCost, "/h")
                          : "$0/h, no cells ready",
                    ],
                  ],
                  "definition-grid",
                  { aria: "Fleet cost" },
                )}
                {billing.unpriced_cells > 0 && (
                  <p className="panel-note">
                    No price set for {billing.unpriced_cells} of {S.plural(billing.cells, "cell")}, so that cost is
                    unknown, not free. Across all cells, {(billing.billed_seconds / 3600).toFixed(1)}h were billed and{" "}
                    {(billing.idle_seconds / 3600).toFixed(1)}h of that was idle. To see costs, set{" "}
                    <code>unit_prices</code> in the fleet config. Use zero for capacity you know is free.
                  </p>
                )}
              </>
            ),
          })}
          {poolDefPanel({
            title: "Launch latency",
            subtitle: "How long each pool takes to hand over usable capacity",
            error: latencyRes.errorMessage,
            errorTitle: "Unable to read launch latency",
            rows: latencyRows,
            rowsLabel: "Start times by pool",
            loadingText: "Reading provisioning history…",
            rest: latency?.pools.length
              ? poolsWithoutTimes > 0 && `No start times measured for ${S.plural(poolsWithoutTimes, "pool")}.`
              : "No capacity pool is configured.",
          })}
        </>,
      )}

      {confirmDialogProps && (
        <ConfirmDialog
          open
          {...confirmDialogProps}
          onConfirm={() => void runConfirm()}
          onCancel={() => {
            patchUi({ confirm: null });
            dialogAct.clearError();
          }}
        />
      )}
    </div>
  );
}
