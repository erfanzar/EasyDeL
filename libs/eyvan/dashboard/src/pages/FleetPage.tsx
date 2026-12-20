// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useMemo, useRef, type ReactNode } from "react";

import { AddTpuModal, type AttachmentClient } from "../components/AddTpuModal";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { ErrorCard } from "../components/ErrorCard";
import { FleetInitScript, type FleetInitScriptClient } from "../components/FleetInitScript";
import * as S from "../components/ui";
import { diagnoseError } from "../lib/errorDiagnostics";
import { formatDateTime, formatMoney, formatRelativeTime, percent, summarizeShapes } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";

const ACTIVE_LEASE_STATES = new Set(["active", "activating", "revoking"]);
const STATUS_OPTIONS = "all:All states|healthy:Healthy|starting:Starting|degraded:Degraded|maintenance:Maintenance"
  .split("|")
  .map((s) => s.split(":") as [string, string]);
const CELL_STATE_BADGE = {
  ready: ["Ready", "healthy"],
  connecting: ["Connecting", "starting"],
  failing: ["Failing", "degraded"],
  waiting: ["No cell yet", "maintenance"],
} as const;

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
type Cred = { key: string; project: string | null; account: string | null };
type FleetGroup = {
  name: string;
  pools: T.CapacityPoolSummary[];
  shapes: string[];
  zones: string[];
  credentials: Cred[];
  disabled: number;
};

const credLabel = ({ project, account }: { project: string | null; account: string | null }) => (
  <>
    {project && <strong>{project}</strong>}
    {project && account && <span className="pool-credential-sep"> · </span>}
    {account && <span className="pool-credential-account">{account}</span>}
  </>
);

const poolDefPanel = (
  title: string,
  subtitle: string,
  Icon: Ic.LucideIcon,
  error: string | null,
  errorTitle: string,
  loading: boolean,
  loadingText: string,
  emptyText: string,
  rows: S.KvRow[] | null,
  header?: ReactNode,
) => (
  <S.RegionPanel ariaLabel={title} title={title} subtitle={subtitle} actions={S.ico(Icon, 15)}>
    {S.errCard(error, errorTitle, { wrap: true })}
    {!error && loading && S.note(loadingText)}
    {header}
    {rows && (rows.length > 0 ? S.kvList(rows, "definition-grid") : S.note(emptyText))}
  </S.RegionPanel>
);

export function FleetPage(p: FleetPageProps) {
  const { cells, leases, refreshRevision = 0, attachmentClient, initScriptClient } = p;
  const [ui, patchUi, setU] = S.useForm({
    attach: false as T.AttachmentInput | null | false,
    initScriptFleet: null as string | null,
    tab: "cells" as "cells" | "leases",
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
  const discoveredRes = S.useQuery((sig) => attachmentClient!.listDiscoveredTpus!(sig), [attachmentClient], {
    enabled: hasDiscovery,
    rev: refreshRevision,
    pollMs: 60_000,
  });

  const fleetLeases = p.loadFleetLeases ? (fleetLeasesRes.data ?? null) : null;
  const effectiveLeases = fleetLeases ?? leases;
  const isFleetLeases = fleetLeases !== null;
  const isFleetOccupancy = cells.some((c) => c.occupancyScope === "fleet");
  const warmth = costRes.data?.warmth ?? null;
  const billing = costRes.data?.billing ?? null;
  const latency = latencyRes.data ?? null;
  const discovered = discoveredRes.data ?? null;

  const { cellsByRegion, regions, effectiveRegion, visibleCells, activeLeases, visibleLeases, fleetStatRows } =
    useMemo(() => {
      const byReg = new Map<string, T.Cell[]>();
      for (const c of cells) (byReg.get(c.region) ?? byReg.set(c.region, []).get(c.region)!).push(c);
      const regs = [...byReg.keys()];
      const effReg = filters.region === "all" || byReg.has(filters.region) ? filters.region : "all";
      const cq = filters.q.trim().toLowerCase();
      const lq = filters.lq.trim().toLowerCase();
      const vCells = cells.filter(
        (c) =>
          (effReg === "all" || c.region === effReg) &&
          (filters.status === "all" || c.status === filters.status) &&
          (!cq || [c.name, c.zone, c.backend, ...(c.activeProjects ?? [])].some((s) => s.toLowerCase().includes(cq))),
      );
      const aLeases = effectiveLeases.filter((l) => ACTIVE_LEASE_STATES.has(l.state));
      const vLeases = effectiveLeases.filter(
        (l) =>
          (!filters.active || ACTIVE_LEASE_STATES.has(l.state)) &&
          (!lq || [l.id, l.workloadId ?? "", l.owner, l.cell].some((s) => s.toLowerCase().includes(lq))),
      );
      const healthy = cells.filter((c) => c.status === "healthy").length;
      const avgUtil = Math.round(cells.reduce((s, c) => s + c.utilization, 0) / Math.max(cells.length, 1));
      const spend = aLeases.reduce((s, l) => s + l.spendPerHour, 0);
      const spotCount = aLeases.filter((l) => l.class === "spot").length;
      const fStats: S.StatRow[] = [
        [
          "Cells online",
          `${healthy}/${cells.length}`,
          `${cells.length - healthy} not ready`,
          healthy === cells.length ? "positive" : "warning",
        ],
        [
          isFleetOccupancy ? "Mean fleet utilization" : "Mean scoped utilization",
          `${avgUtil}%`,
          `Scheduler allocation · ${isFleetOccupancy ? "all projects" : "configured project"}, not device activity`,
          avgUtil > 85 ? "warning" : "positive",
        ],
        [
          "Active leases",
          String(aLeases.length),
          `${spotCount} on preemptible capacity${isFleetLeases ? ", across all projects" : ""}`,
          "accent",
        ],
        ["Lease spend", `${formatMoney(spend)}/h`, "active and activating leases", "accent"],
      ];
      return {
        cellsByRegion: byReg,
        regions: regs,
        effectiveRegion: effReg,
        visibleCells: vCells,
        activeLeases: aLeases,
        visibleLeases: vLeases,
        fleetStatRows: fStats,
      };
    }, [cells, effectiveLeases, filters, isFleetLeases, isFleetOccupancy]);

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

  const [warmRows, latencyRows, warmHourlyCost, discoveredSummary] = useMemo(() => {
    const wRows: S.KvRow[] | null = warmth
      ? [...warmth.pools]
          .sort((a, b) => b.warm_cells - a.warm_cells || b.floor - a.floor || a.pool_id.localeCompare(b.pool_id))
          .map((pl) => [
            pl.pool_id,
            `${pl.warm_cells}/${pl.floor} held${pl.window_active ? ", window active" : ""}${pl.warm_idle_cells ? `, ${pl.warm_idle_cells} idle` : ""}${pl.provisioning_cells ? `, ${pl.provisioning_cells} provisioning` : ""}`,
            undefined,
            "monospace",
          ])
      : null;
    const lRows: S.KvRow[] | null = latency
      ? latency.pools.map((pl) => [
          pl.pool_id,
          `${pl.samples === 0 ? "never provisioned - no measurement" : `p95 ${Math.round(pl.p95_seconds ?? 0)}s over ${S.plural(pl.samples, "provision")}`}${pl.cells_in_cooldown > 0 ? `, ${pl.cells_in_cooldown} in cooldown` : ""}`,
          undefined,
          "monospace",
        ])
      : null;
    const wCost = (warmth?.pools ?? []).reduce((t, x) => t + x.hourly_cost, 0);
    let dSum: {
      counts: Array<{ project: string; count: number }>;
      withTpus: Array<{ project: string; count: number }>;
      compact: boolean;
    } | null = null;
    if (discovered?.discovered_at && discovered.projects.length > 0) {
      const byProj = new Map<string, number>();
      for (const tpu of discovered.tpus) byProj.set(tpu.project, (byProj.get(tpu.project) ?? 0) + 1);
      const counts = discovered.projects.map((project) => ({ project, count: byProj.get(project) ?? 0 }));
      dSum = { counts, withTpus: counts.filter((e) => e.count > 0), compact: discovered.projects.length > 6 };
    }
    return [wRows, lRows, wCost, dSum] as const;
  }, [discovered, latency, warmth]);

  const unpriced = (billing?.unpriced_cells ?? 0) > 0;
  const everyCellUnpriced = billing !== null && billing.cells > 0 && billing.unpriced_cells >= billing.cells;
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
                : (l.workloadId ?? "fleet warm pool"),
              true,
            ),
        ],
        ["owner", "Project / Owner", (l) => l.owner, "monospace"],
        ["cell", "Cell", (l) => <span title={l.cell}>{l.cell}</span>, "monospace cell-ellipsis"],
        ["cap", "Capacity", (l) => S.resCell(l.resource, l.amount)],
        ["cls", "Class", (l) => (l.class ? S.badge(l.class, l.class, false, false) : S.DASH)],
        ["state", "State", (l) => S.badge(l.state, l.state)],
        ["spend", "Spend", (l) => `${formatMoney(l.spendPerHour)}/h`],
        ["exp", "Expires", (l) => formatDateTime(l.expiresAt), "nowrap"],
      ]),
    [p.onOpenWorkload],
  );

  const fleetColumns = useMemo(
    () =>
      S.cols<FleetGroup>([
        ["fleet", "Fleet", (f) => S.resCell(f.name, f.disabled > 0 ? `${f.disabled} pool(s) disabled` : undefined)],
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
        [
          "ceiling",
          "Ceiling",
          (f) =>
            S.plural(
              f.pools.reduce((n, pl) => n + (pl.enabled ? pl.maxCells : 0), 0),
              "cell",
            ),
          "nowrap",
        ],
        [
          "cred",
          "Project & account",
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
        ["zone", "Zone", (f) => f.zones.join(", ") || "-", "monospace"],
        (Boolean(p.onStopFleet) || Boolean(initScriptClient)) && [
          "actions",
          S.sr("Actions"),
          (f) => (
            <span className="attachment-actions">
              {initScriptClient &&
                S.uiBtn(
                  null,
                  "Init script",
                  () => patchUi({ initScriptFleet: ui.initScriptFleet === f.name ? null : f.name }),
                  "secondary",
                  { pressed: ui.initScriptFleet === f.name, aria: `Init script for ${f.name}` },
                )}
              {p.onStopFleet &&
                S.uiBtn(
                  null,
                  ui.stopping === f.name ? "Stopping" : "Stop",
                  () => patchUi({ confirm: { kind: "stop", fleet: f.name } }),
                  "danger",
                  { disabled: ui.stopping === f.name, cls: "fleet-quiet-danger" },
                )}
            </span>
          ),
        ],
      ]),
    [initScriptClient, p.onStopFleet, patchUi, ui.initScriptFleet, ui.stopping],
  );

  const discoveredColumns = useMemo(
    () =>
      S.cols<T.DiscoveredTpus["tpus"][number]>([
        ["fleet", "Fleet", (t) => t.fleet, "monospace discovered-fleet", (t) => t.fleet],
        ["project", "Project", (t) => t.project],
        ["zone", "Zone", (t) => t.zone, "monospace"],
        ["tpu", "TPU", (t) => t.name],
        ["type", "Type", (t) => t.accelerator_type],
        ["cls", "Class", (t) => t.capacity_class.replace("_", "-")],
        ["state", "State", (t) => t.state],
        [
          "conn",
          S.sr("Connection"),
          (t) => {
            const b = t.cell_state ? CELL_STATE_BADGE[t.cell_state] : null;
            if (!t.connected) {
              return S.uiBtn(
                null,
                "Connect",
                () =>
                  patchUi({
                    attach: { target: t.name, kind: "tpu", fleet: t.fleet, project: t.project, zone: t.zone },
                  }),
                "secondary",
                t.state !== "READY",
              );
            }
            if (!b) return S.badge("connected", "healthy");
            return (
              <div>
                {S.badge(b[0], b[1])}
                {t.cell_state === "failing" && (
                  <p className="panel-note">
                    {t.last_error ?? "The last capacity request failed."}
                    {t.next_attempt_at ? ` Retrying automatically after ${formatDateTime(t.next_attempt_at)}.` : ""}
                  </p>
                )}
              </div>
            );
          },
        ],
      ]),
    [patchUi],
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
          "Every pool in this fleet is disabled and its ceiling set to zero, so the autoscaler releases what is running. The fleet definition survives -- re-applying the same config brings it back.",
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
    const force = c.state === "deleting";
    return {
      ...base,
      title: force ? `Force delete cell ${c.name}?` : `Delete cell ${c.name}?`,
      confirmLabel: force ? "Force delete" : "Delete cell",
      destructive: true,
      consequence: (
        <p>
          {force ? (
            <>
              Removes cell <strong>{c.name}</strong> from fleet inventory immediately without waiting for its cell agent
              to confirm release, and discards pending release retries. Use this only when the agent is permanently gone
              or unreachable - verify no cloud instance remains billed.
            </>
          ) : (
            <>
              Permanently marks cell <strong>{c.name}</strong> deleted in fleet inventory. Only drained, maintenance, or
              degraded cells without active leases can be deleted.
            </>
          )}
        </p>
      ),
    };
  })();

  const showProjects = cells.some((c) => (c.activeProjects?.length ?? 0) > 0);
  const hasCellActions = Boolean(p.onDrainCell || p.onDeleteCell);
  const cellColCount = 6 + (showProjects ? 1 : 0) + (hasCellActions ? 1 : 0);

  const renderCellRows = (cell: T.Cell) => {
    const { name, status, state, activeWorkloads, utilization } = cell;
    const multiHost = (cell.observedHosts ?? 1) > 1;
    const force = state === "deleting";
    const hasHb = Number.isFinite(Date.parse(cell.lastHeartbeat)) && Date.parse(cell.lastHeartbeat) > 0;
    const detail = cell.unavailableDetail ?? "";
    const longOrNoisy = detail.length > 160 || detail.includes("\n") || /@type|error_info_id/i.test(detail);
    const hasIssue = Boolean(cell.unavailableReason || cell.unavailableDetail);
    const shape = cell.acceleratorType || cell.topology;
    const deletable =
      Boolean(p.onDeleteCell) &&
      status !== "healthy" &&
      status !== "starting" &&
      (status === "maintenance" || status === "degraded" || state === "draining");
    return (
      <Fragment key={cell.id}>
        <tr className={hasIssue ? "fleet-cell-row fleet-cell-row-issue" : "fleet-cell-row"}>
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
              {shape !== cell.topology && <span title="Topology">{cell.topology}</span>}
              {multiHost && <span>{S.plural(cell.observedHosts ?? 1, "host")}</span>}
            </span>
          </td>
          <td data-label="State">
            {S.badge(status, status)}
            {cell.capacityClass && (
              <span className="fleet-cell-sub">
                <span>{cell.capacityClass.replace("_", "-")}</span>
              </span>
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
                    {res.used.toLocaleString()}/{res.total.toLocaleString()}
                  </span>
                  {S.progress(util, `${name} ${res.name} allocated`, util > 85 ? "amber" : "accent")}
                </div>
              );
            })}
          </td>
          <td data-label="Workloads">
            <span>{activeWorkloads} active</span>
            <span className="fleet-cell-sub">
              <span>{utilization}% allocated</span>
            </span>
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
                  status !== "maintenance" ? "Drain" : force ? "Releasing" : "Draining",
                  () => openCellConfirm("drain", cell),
                  "ghost-sm",
                  status === "maintenance",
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
        {hasIssue && (
          <tr className="fleet-cell-issue-row">
            <td colSpan={cellColCount}>
              {longOrNoisy ? (
                S.errCard(detail, "Cell unavailable", {
                  wrapCls: "cell-card-error-wrap",
                  title: cell.unavailableReason ?? "Cell unavailable",
                })
              ) : (
                <p className="cell-card-error" role="alert">
                  {S.ico(Ic.AlertTriangle, 14)}
                  <span>
                    {cell.unavailableReason && <strong>{cell.unavailableReason}</strong>}
                    {cell.unavailableReason && cell.unavailableDetail ? ": " : ""}
                    {cell.unavailableDetail}
                  </span>
                </p>
              )}
            </td>
          </tr>
        )}
      </Fragment>
    );
  };

  const renderCellTable = (list: readonly T.Cell[]) => (
    <div className="table-scroll fleet-cells-scroll">
      <table className="data-table fleet-cells-table" aria-label="Scheduling cells">
        <thead>
          <tr>
            <th>Cell</th>
            <th>Shape</th>
            <th>State</th>
            <th>Chips and resources</th>
            <th>{isFleetOccupancy ? "Fleet workloads" : "Selected-project workloads"}</th>
            {showProjects && <th>In use by</th>}
            <th>Heartbeat</th>
            {hasCellActions && <th>{S.sr("Actions")}</th>}
          </tr>
        </thead>
        <tbody>{list.map(renderCellRows)}</tbody>
      </table>
    </div>
  );

  const fmtProjCounts = (list: Array<{ project: string; count: number }>) =>
    list.map((e) => `${e.project} (${e.count})`).join(", ");
  const emptyCount = discoveredSummary ? discoveredSummary.counts.length - discoveredSummary.withTpus.length : 0;
  const scopeDetail = discoveredSummary
    ? discoveredSummary.compact
      ? `${discoveredSummary.withTpus.length > 0 ? `: ${fmtProjCounts(discoveredSummary.withTpus)}` : ""}${emptyCount > 0 ? `${discoveredSummary.withTpus.length > 0 ? " · " : ": "}${S.plural(emptyCount, "empty project")}` : ""}.`
      : `: ${fmtProjCounts(discoveredSummary.counts)}.`
    : "";
  const billSpans = billing
    ? [
        everyCellUnpriced
          ? "Accrued: Not costed"
          : `${formatMoney(billing.accrued_cost)} accrued${unpriced ? " (priced cells only)" : ""}`,
        everyCellUnpriced
          ? "Idle: Not costed"
          : `${formatMoney(billing.idle_cost)} idle${unpriced ? " (priced cells only)" : ""}`,
        `${formatMoney(warmHourlyCost)}/h held warm${unpriced ? " (declared prices only)" : ""}`,
      ]
    : [];

  return (
    <div className="page-stack">
      {attachmentClient && (
        <AddTpuModal
          open={ui.attach !== false}
          client={attachmentClient}
          initial={ui.attach || null}
          onClose={() => patchUi({ attach: false })}
          onConnected={async () => {
            await p.onRefresh();
            discoveredRes.reload();
          }}
        />
      )}
      {S.statGrid(fleetStatRows, "metric-grid metric-grid-four")}

      <S.Panel
        className="topology-panel"
        title="Fleet topology"
        subtitle="Cells grouped by failure region. Select a cell to filter the table below."
        actions={
          <div className="attachment-actions">
            {attachmentClient && S.uiBtn(Ic.Plus, "Add TPU", () => patchUi({ attach: null }), "primary")}
            {S.spinBtn("Refresh inventory", refreshAct.busy, "Refreshing", () => void refreshInventory(), { sz: 16 })}
          </div>
        }
      >
        {!attachmentClient && (
          <p className="panel-note">
            To attach an existing TPU, run <code>eyvan gcp connect --tpu NAME</code> on the control-plane host, then
            refresh inventory here to see the registered cells and pools.
          </p>
        )}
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
        <div className="topology-regions">
          {regions.map((regionName) => {
            const rCells = cellsByRegion.get(regionName) ?? [];
            return (
              <div className="topology-region" key={regionName}>
                <div className="topology-region-label">
                  {S.ico(Ic.MapPin, 15)}
                  <strong>{regionName}</strong>
                  <span>{S.plural(rCells.length, "cell")}</span>
                </div>
                <div className="topology-cell-row">
                  {rCells.map((c) =>
                    S.rb(
                      <>
                        <span className={`topology-node-state topology-${c.status}`} aria-hidden="true" />
                        <span>
                          <strong>{c.name}</strong>
                          <small>
                            <span>{c.backend}</span>
                            <span>{c.utilization}% allocated</span>
                          </small>
                        </span>
                      </>,
                      () => {
                        setF("region")(regionName);
                        setU("tab")("cells");
                      },
                      "topology-node",
                      { key: c.id },
                    ),
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </S.Panel>

      {p.loadPools && (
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
      )}

      {initScriptClient && ui.initScriptFleet && (
        <FleetInitScript
          key={ui.initScriptFleet}
          fleet={ui.initScriptFleet}
          client={initScriptClient}
          onClose={() => patchUi({ initScriptFleet: null })}
        />
      )}
      {S.errCard(stopAct.error, "Could not stop fleet", { compact: true, onDismiss: stopAct.clearError })}

      {S.segTabs(
        "Fleet views",
        ui.tab,
        setU("tab"),
        [
          { id: "cells", label: `Cells (${cells.length})` },
          { id: "leases", label: `Capacity leases (${effectiveLeases.length})` },
        ],
        "tabs fleet-tabs",
        "tab-active",
      )}

      {ui.tab === "cells" && (
        <S.Panel className="fleet-cells-section">
          <div className="section-toolbar">
            <div>
              <h2>Scheduling cells</h2>
              <p>Shape, state, and committed resources for each cell</p>
            </div>
            <div className="filter-group">
              {cells.length > 2 && S.searchBox(filters.q, setF("q"), "Filter cells", "Search cells…")}
              {S.srSel("Filter by status", filters.status, setF("status"), STATUS_OPTIONS, {
                aria: "Filter by status",
              })}
              {S.srSel("Filter by region", effectiveRegion, setF("region"), [["all", "All regions"], ...regions])}
            </div>
          </div>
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
          {S.emptyOr(
            visibleCells,
            cells.length === 0 ? "No scheduling cells registered" : "No cells match these filters",
            cells.length === 0
              ? "Connect a TPU or GPU machine with `eyvan gcp connect` or Add TPU above."
              : "Adjust the region, status, or search filter to inspect other cells.",
            renderCellTable,
          )}
        </S.Panel>
      )}

      {ui.tab === "leases" && (
        <S.Panel
          className="data-panel"
          title="Capacity leases"
          subtitle={
            isFleetLeases
              ? "Fenced workload and warm-pool allocations across all projects"
              : "Fenced workload and warm-pool allocations"
          }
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
            visibleLeases,
            leaseColumns,
            (l) => l.id,
            effectiveLeases.length === 0 ? "No capacity leases yet" : "No leases match these filters",
            effectiveLeases.length === 0
              ? "Leases appear once workloads claim capacity on registered cells."
              : "Uncheck Active only or clear the search filter to inspect historical leases.",
          )}
        </S.Panel>
      )}

      {hasDiscovery && (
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
          {discovered === null && !discoveredRes.errorMessage && <p className="panel-note">Reading discovered TPUs…</p>}
          {discovered !== null && discovered.discovered_at === null && (
            <p className="panel-note">Not listed yet; the local plane is reading your GCP projects.</p>
          )}
          {discovered && discoveredSummary && (
            <div className="discovered-scope-wrap">
              <p className="panel-note discovered-scope">
                {discovered.account ? (
                  <>
                    Listed as <strong>{discovered.account}</strong> across{" "}
                  </>
                ) : (
                  "Listed across "
                )}
                {S.plural(discovered.projects.length, "project")}
                {scopeDetail}
              </p>
              {discoveredSummary.compact && (
                <details className="discovered-projects-details">
                  <summary>Show all {discovered.projects.length} scanned projects</summary>
                  <p className="discovered-projects-list">{fmtProjCounts(discoveredSummary.counts)}</p>
                </details>
              )}
            </div>
          )}
          {discovered?.discovered_at && discovered.tpus.length === 0 && (
            <p className="panel-note">No TPU VMs observed in {discovered.projects.length} project(s).</p>
          )}
          {discovered &&
            discovered.tpus.length > 0 &&
            S.table(
              discovered.tpus,
              discoveredColumns,
              (t) => t.fleet,
              undefined,
              undefined,
              "data-table discovered-table",
            )}
          {discovered && Object.keys(discovered.skipped).length > 0 && (
            <div className="panel-alert-stack">
              {Object.entries(discovered.skipped).map(([project, reason]) => {
                const parsed = diagnoseError(reason, { project, fallbackTitle: `${project}: skipped` });
                return parsed.hasTechnicalDetails ? (
                  <ErrorCard
                    key={project}
                    compact
                    tone="warning"
                    role="status"
                    error={parsed}
                    title={`${project}: skipped`}
                  />
                ) : (
                  <p className="panel-note" key={project}>
                    {project}: skipped ({reason})
                  </p>
                );
              })}
            </div>
          )}
        </S.RegionPanel>
      )}

      {poolDefPanel(
        "Warm capacity and cost",
        "Which idle cost you asked for, and which you did not",
        Ic.Gauge,
        costRes.errorMessage,
        "Unable to read fleet cost",
        !billing,
        "Reading the billing clock…",
        "No pool declares a warm floor.",
        warmRows,
        billing && (
          <>
            <div className="resource-row-detail">
              {billSpans.map((t, i) => (
                <span key={i}>{t}</span>
              ))}
            </div>
            {unpriced && (
              <p className="panel-note">
                {billing.unpriced_cells} of {billing.cells} cell(s) have no declared unit price; their cost is unknown,
                not free. {(billing.billed_seconds / 3600).toFixed(1)}h billed,{" "}
                {(billing.idle_seconds / 3600).toFixed(1)}h idle are measured across all cells. Declare{" "}
                <code>unit_prices</code>, including zero for known-free capacity, to cost them.
              </p>
            )}
          </>
        ),
      )}
      {poolDefPanel(
        "Launch latency",
        "How long each pool takes to hand over usable capacity",
        Ic.Timer,
        latencyRes.errorMessage,
        "Unable to read launch latency",
        !latency,
        "Reading provisioning history…",
        "No capacity pool is configured.",
        latencyRows,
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
