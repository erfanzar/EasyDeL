// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useMemo, useRef, type ReactNode } from "react";

import { AddTpuModal, type AttachmentClient } from "../components/AddTpuModal";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { ErrorCard } from "../components/ErrorCard";
import { FleetInitScript, type FleetInitScriptClient } from "../components/FleetInitScript";
import { FilterBar, Panel } from "../components/ui";
import { diagnoseError } from "../lib/errorDiagnostics";
import { formatDateTime, formatMoney, formatRelativeTime, percent, summarizeShapes } from "../lib/format";
import { useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";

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
  const [ui, patchUi, setU] = S.usePatch({
    attach: false as T.AttachmentInput | null | false,
    initScriptFleet: null as string | null,
    tab: "cells" as "cells" | "leases",
    stopping: null as string | null,
    confirm: null as null | { kind: "stop"; fleet: string } | { kind: "drain" | "delete"; cell: T.Cell },
  });
  const [filters, , setF] = S.usePatch({ region: "all", q: "", status: "all", lq: "", active: false });
  const [notices, patchNotice] = S.usePatch<{ refreshed?: boolean; drained?: string; deleted?: string }>({});
  const refreshRevRef = useRef(refreshRevision);
  refreshRevRef.current = refreshRevision;
  const [refreshAct, dialogAct, stopAct] = [useAsyncAction(), useAsyncAction(), useAsyncAction()];

  const loadFleetLeasesCb = useCallback(
    (sig: AbortSignal) => p.loadFleetLeases!(sig).catch(() => null),
    [p.loadFleetLeases],
  );
  const loadCostCb = useCallback(
    async (sig: AbortSignal) => {
      const [warmth, billing] = await Promise.all([p.loadWarmth(sig), p.loadBilling(sig)]);
      return { warmth, billing };
    },
    [p.loadBilling, p.loadWarmth],
  );
  const hasDiscovery = Boolean(attachmentClient?.listDiscoveredTpus);
  const loadDiscoveredCb = useCallback(
    (sig: AbortSignal) => attachmentClient!.listDiscoveredTpus!(sig),
    [attachmentClient],
  );
  const fleetLeasesRes = usePolledResource(p.loadFleetLeases ? loadFleetLeasesCb : undefined, { refreshRevision });
  const costRes = usePolledResource(loadCostCb, { refreshRevision });
  const latencyRes = usePolledResource(p.loadLaunchLatency, { refreshRevision });
  const poolsRes = usePolledResource(p.loadPools, { refreshRevision });
  const discoveredRes = usePolledResource(hasDiscovery ? loadDiscoveredCb : undefined, {
    refreshRevision,
    pollMs: 60_000,
  });

  const fleetLeases = p.loadFleetLeases ? (fleetLeasesRes.data ?? null) : null;
  const effectiveLeases = fleetLeases ?? leases;
  const [isFleetLeases, isFleetOccupancy] = [fleetLeases !== null, cells.some((c) => c.occupancyScope === "fleet")];
  const [warmth, billing, latency, discovered] = [
    costRes.data?.warmth ?? null,
    costRes.data?.billing ?? null,
    latencyRes.data ?? null,
    discoveredRes.data ?? null,
  ];

  const [cellsByRegion, regions, effectiveRegion, visibleCells, activeLeases, visibleLeases, fleetStatRows] =
    useMemo(() => {
      const byReg = new Map<string, T.Cell[]>();
      for (const c of cells) (byReg.get(c.region) ?? byReg.set(c.region, []).get(c.region)!).push(c);
      const regs = [...byReg.keys()];
      const effReg = filters.region === "all" || byReg.has(filters.region) ? filters.region : "all";
      const [cq, lq] = [filters.q.trim().toLowerCase(), filters.lq.trim().toLowerCase()];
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
          isFleetOccupancy ? "active leases across all projects" : "active leases in the configured project",
          avgUtil > 85 ? "warning" : "positive",
        ],
        [
          "Active leases",
          String(aLeases.length),
          `${spotCount} on preemptible capacity${isFleetLeases ? " · all projects" : ""}`,
          "accent",
        ],
        ["Lease spend", `${formatMoney(spend)}/h`, "active and activating leases", "accent"],
      ];
      return [byReg, regs, effReg, vCells, aLeases, vLeases, fStats] as const;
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
        const [project, account] = [pool.providerProject ?? null, pool.providerAccount ?? null];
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
          `${pl.samples === 0 ? "never provisioned - no measurement" : `p95 ${Math.round(pl.p95_seconds ?? 0)}s over ${pl.samples} provision${pl.samples === 1 ? "" : "s"}`}${pl.cells_in_cooldown > 0 ? `, ${pl.cells_in_cooldown} in cooldown` : ""}`,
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
        ["zone", "Zone", (f) => f.zones.join(", ") || "—", "monospace"],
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
                  "secondary",
                  ui.stopping === f.name,
                )}
            </span>
          ),
        ],
      ]),
    [initScriptClient, p.onStopFleet, patchUi, ui.initScriptFleet, ui.stopping],
  );

  const renderDiscoveredTpu = (t: T.DiscoveredTpus["tpus"][number]) => {
    const b = t.cell_state ? CELL_STATE_BADGE[t.cell_state] : null;
    return (
      <tr key={t.fleet}>
        <td className="monospace discovered-fleet" title={t.fleet}>
          {t.fleet}
        </td>
        <td>{t.project}</td>
        <td className="monospace">{t.zone}</td>
        <td>{t.name}</td>
        <td>{t.accelerator_type}</td>
        <td>{t.capacity_class.replace("_", "-")}</td>
        <td>{t.state}</td>
        <td>
          {!t.connected ? (
            S.uiBtn(
              null,
              "Connect",
              () =>
                patchUi({ attach: { target: t.name, kind: "tpu", fleet: t.fleet, project: t.project, zone: t.zone } }),
              "secondary",
              t.state !== "READY",
            )
          ) : !b ? (
            S.badge("connected", "healthy")
          ) : (
            <div>
              {S.badge(b[0], b[1])}
              {t.cell_state === "failing" && (
                <p className="panel-note">
                  {t.last_error ?? "The last capacity request failed."}
                  {t.next_attempt_at ? ` Retrying automatically after ${formatDateTime(t.next_attempt_at)}.` : ""}
                </p>
              )}
            </div>
          )}
        </td>
      </tr>
    );
  };

  const runConfirm = async () => {
    const cf = ui.confirm;
    if (!cf) return;
    if (cf.kind === "stop") {
      if (!p.onStopFleet) return;
      const [name, revBefore] = [cf.fleet, refreshRevRef.current];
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
    if (cf.kind === "drain") {
      const fl = c.occupancyScope === "fleet";
      return {
        title: `Drain ${c.name}`,
        confirmLabel: "Drain cell",
        confirmPhrase: c.name,
        busy: dialogAct.busy,
        error: dialogAct.error,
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
      title: force ? `Force delete cell ${c.name}?` : `Delete cell ${c.name}?`,
      confirmLabel: force ? "Force delete" : "Delete cell",
      destructive: true,
      busy: dialogAct.busy,
      error: dialogAct.error,
      consequence: (
        <p>
          {force ? (
            <>
              Removes cell <strong>{c.name}</strong> from fleet inventory immediately without waiting for its cell agent
              to confirm release, and discards pending release retries. Use this only when the agent is permanently gone
              or unreachable — verify no cloud instance remains billed.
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

  const renderCellCard = (cell: T.Cell, idx: number) => {
    const { name, status, state, topology, activeWorkloads, utilization } = cell;
    const [fleetScoped, multiHost, force] = [
      cell.occupancyScope === "fleet",
      (cell.observedHosts ?? 1) > 1,
      state === "deleting",
    ];
    const hasHb = Number.isFinite(Date.parse(cell.lastHeartbeat)) && Date.parse(cell.lastHeartbeat) > 0;
    const subtitle = [
      cell.backend,
      cell.providerAccount,
      cell.zone,
      [cell.acceleratorType, multiHost && `${cell.observedHosts} hosts`].filter(Boolean).join(" · "),
    ]
      .filter(Boolean)
      .join(" · ");
    const detail = cell.unavailableDetail ?? "";
    const longOrNoisy = detail.length > 160 || detail.includes("\n") || /@type|error_info_id/i.test(detail);
    const deletable =
      Boolean(p.onDeleteCell) &&
      status !== "healthy" &&
      status !== "starting" &&
      (status === "maintenance" || status === "degraded" || state === "draining");
    return (
      <article key={cell.id} className="cell-card">
        <div className="cell-card-heading">
          <div>
            <h3 title={name}>
              <span className="cell-number" aria-hidden="true">
                c.{String(idx + 1).padStart(2, "0")}{" "}
              </span>
              {name}
            </h3>
            <p title={subtitle}>{subtitle}</p>
          </div>
          <div className="cell-card-badges">
            {cell.capacityClass && S.badge(cell.capacityClass, cell.capacityClass, false, false)}
            {S.badge(status, status)}
          </div>
        </div>
        <div className="cell-stat-row">
          <span>
            {S.ico(Ic.Network, 15)}
            <small>Topology</small>
            <strong title={topology}>{topology}</strong>
          </span>
          <span>
            {S.ico(Ic.Cpu, 15)}
            <small>{fleetScoped ? "Fleet workloads" : "Selected-project workloads"}</small>
            <strong>{activeWorkloads} active</strong>
          </span>
        </div>
        {cell.activeProjects && cell.activeProjects.length > 0 && (
          <div className="cell-projects-row">
            <span className="parsed-block-meta">In use by</span>
            {cell.activeProjects.map((proj) => (
              <span key={proj} className="cell-project-chip" title={`Active lease from ${proj}`}>
                {proj}
              </span>
            ))}
          </div>
        )}
        <div className="cell-resource-list">
          {cell.resources.map((res) => {
            const util = percent(res.used, res.total);
            return (
              <div key={res.name}>
                <div className="resource-row-heading">
                  <span>
                    {res.name}
                    {multiHost && (res.name === "CPU" || res.name === "Memory GiB") && (
                      <span className="resource-unit-hint">per host</span>
                    )}
                  </span>
                  <strong>
                    {res.used.toLocaleString()} / {res.total.toLocaleString()}
                  </strong>
                </div>
                {S.progress(util, `${name} ${res.name} utilization`, util > 85 ? "amber" : "accent")}
              </div>
            );
          })}
        </div>
        {(cell.unavailableReason || cell.unavailableDetail) &&
          (longOrNoisy ? (
            <div className="cell-card-error-wrap">
              <ErrorCard compact error={detail} title={cell.unavailableReason ?? "Cell unavailable"} />
            </div>
          ) : (
            <p className="cell-card-error" role="alert">
              {S.ico(Ic.AlertTriangle, 14)}
              <span>
                {cell.unavailableReason && <strong>{cell.unavailableReason}</strong>}
                {cell.unavailableReason && cell.unavailableDetail ? ": " : ""}
                {cell.unavailableDetail}
              </span>
            </p>
          ))}
        <div className="cell-card-footer">
          <span>
            {fleetScoped ? "Fleet utilization" : "Scoped utilization"} <strong>{utilization}%</strong>
          </span>
          <span title={hasHb ? formatDateTime(cell.lastHeartbeat) : undefined}>
            Heartbeat {hasHb ? formatRelativeTime(cell.lastHeartbeat) : "not received"}
          </span>
        </div>
        {(p.onDrainCell || p.onDeleteCell) && (
          <div className="cell-card-actions">
            {p.onDrainCell &&
              S.uiBtn(
                Ic.MinusCircle,
                status !== "maintenance" ? "Drain" : force ? "Releasing" : "Draining",
                () => openCellConfirm("drain", cell),
                "secondary",
                status === "maintenance",
              )}
            {deletable &&
              S.uiBtn(
                Ic.Trash2,
                force ? "Force delete" : "Delete cell",
                () => openCellConfirm("delete", cell),
                "secondary",
                {
                  aria: `${force ? "Force delete" : "Delete"} cell ${name}`,
                },
              )}
          </div>
        )}
      </article>
    );
  };

  const fmtProjCounts = (list: Array<{ project: string; count: number }>) =>
    list.map((e) => `${e.project} (${e.count})`).join(", ");
  const emptyCount = discoveredSummary ? discoveredSummary.counts.length - discoveredSummary.withTpus.length : 0;
  const scopeDetail = discoveredSummary
    ? discoveredSummary.compact
      ? `${discoveredSummary.withTpus.length > 0 ? `: ${fmtProjCounts(discoveredSummary.withTpus)}` : ""}${emptyCount > 0 ? `${discoveredSummary.withTpus.length > 0 ? " · " : ": "}${emptyCount} empty project${emptyCount === 1 ? "" : "s"}` : ""}.`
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

      <Panel
        className="topology-panel"
        title="Fleet topology"
        subtitle="Scheduling cells grouped by failure region"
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
                  <span>
                    {rCells.length} {rCells.length === 1 ? "cell" : "cells"}
                  </span>
                </div>
                <div className="topology-cell-row">
                  {rCells.map((c) => (
                    <button
                      className="topology-node"
                      type="button"
                      key={c.id}
                      onClick={() => {
                        setF("region")(regionName);
                        setU("tab")("cells");
                      }}
                    >
                      <span className={`topology-node-state topology-${c.status}`} aria-hidden="true" />
                      <span>
                        <strong>{c.name}</strong>
                        <small>
                          {c.backend} · {c.utilization}%
                        </small>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </Panel>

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
        <Panel className="fleet-cells-section">
          <div className="section-toolbar">
            <div>
              <h2>Scheduling cells</h2>
              <p>Backend inventory, topology, and committed resources</p>
            </div>
            <div className="filter-group">
              {cells.length > 2 && S.searchBox(filters.q, setF("q"), "Filter cell, zone, or project…", "Filter cells")}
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
            (list) => (
              <div className="cell-grid">{list.map(renderCellCard)}</div>
            ),
          )}
        </Panel>
      )}

      {ui.tab === "leases" && (
        <Panel
          className="data-panel"
          title="Capacity leases"
          subtitle={
            isFleetLeases
              ? "Fenced workload and warm-pool allocations across all projects"
              : "Fenced workload and warm-pool allocations"
          }
        >
          {effectiveLeases.length > 0 && (
            <FilterBar>
              <div className="filter-group">
                {S.searchBox(filters.lq, setF("lq"), "Filter lease, workload, project, or cell…", "Filter leases")}
                {S.check(`Active only (${activeLeases.length})`, filters.active, setF("active"), {
                  cls: "replayed-toggle",
                })}
              </div>
              <span className="table-count">
                {visibleLeases.length} of {effectiveLeases.length}
              </span>
            </FilterBar>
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
        </Panel>
      )}

      {hasDiscovery && (
        <S.RegionPanel
          ariaLabel="TPUs in your Google Cloud"
          title="TPUs in your Google Cloud"
          subtitle={
            <>
              Every TPU VM your gcloud account can see, refreshed every 5 minutes. Use a fleet name in{" "}
              <span className="monospace">init(fleet=…)</span>; an unconnected TPU connects on first use.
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
                {discovered.projects.length} project{discovered.projects.length === 1 ? "" : "s"}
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
          {discovered && discovered.tpus.length > 0 && (
            <div className="table-scroll">
              <table className="data-table discovered-table">
                <thead>
                  <tr>
                    {"Fleet,Project,Zone,TPU,Type,Class,State".split(",").map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                    <th aria-label="Connection" />
                  </tr>
                </thead>
                <tbody>{discovered.tpus.map(renderDiscoveredTpu)}</tbody>
              </table>
            </div>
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

      {p.loadPools && (
        <S.RegionPanel
          ariaLabel="Applied fleets"
          title="Applied fleets"
          subtitle="What this project may submit to, whether or not anything is running on it"
          actions={S.ico(Ic.Layers, 18)}
        >
          {poolsRes.loading && <p className="panel-note">Reading capacity pools…</p>}
          {!poolsRes.loading && !poolsRes.errorMessage && fleets.length === 0 && (
            <p className="panel-note">No fleets are applied.</p>
          )}
          {poolCredentials.length > 0 && (
            <div className="pool-credentials-bar" aria-label="Configured GCP projects and accounts">
              <span className="pool-credentials-label">{S.ico(Ic.Cloud, 13)}Cloud projects &amp; accounts</span>
              <div className="pool-credentials-list">
                {poolCredentials.map((c) => (
                  <span className="pool-credential-pill monospace" key={c.key}>
                    {credLabel(c)}
                    <span className="pool-credential-count">
                      {c.poolCount} {c.poolCount === 1 ? "pool" : "pools"}
                    </span>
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
