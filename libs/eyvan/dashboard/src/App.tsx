// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, CheckCircle2, X } from "lucide-react";
import {
  Fragment,
  Suspense,
  lazy,
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";

import { ApiError, apiClient, computeOverview, recentFailures, type EyvanApiClient } from "./api/client";
import * as Oidc from "./auth/oidc";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ErrorCard } from "./components/ErrorCard";
import * as U from "./components/ui";
import { Shell } from "./components/Shell";
import {
  SubmitWorkloadModalCore,
  type EasyDeLSubmitBridge,
  type EditingWorkflowContext,
} from "./components/SubmitWorkloadModalCore";
import { useAssistantDockState } from "./components/assistantDockState";
import { crossRegionPolicyLabel } from "./lib/crossRegionPolicy";
import { cellFailed } from "./lib/status";
import { useLiveRefresh } from "./lib/useLiveRefresh";
import { useVisibilityPolling } from "./lib/usePolledResource";
import type { AttachEvalsTarget } from "./pages/InferencePage";
import type { LogFollowHandlers } from "./pages/WorkloadDetailPage";
import { accessibleRoute, navigate, parseRoute, type Route, type Section, type SectionAvailability } from "./routing";
import type * as T from "./types";

const lazyPage = <M, K extends keyof M, P = M[K] extends ComponentType<infer Props> ? Props : never>(
  load: () => Promise<M>,
  key: K,
) => lazy(async () => ({ default: (await load())[key] as ComponentType<P> }));

const AssistantDock = lazyPage(() => import("./components/AssistantDock"), "AssistantDock");
const EasyDeLSubmitStudio = lazyPage(() => import("./components/EasyDeLSubmitStudio"), "EasyDeLSubmitStudio");
const AuditPage = lazyPage(() => import("./pages/AuditPage"), "AuditPage");
const BillingPage = lazyPage(() => import("./pages/BillingPage"), "BillingPage");
const BudgetsPage = lazyPage(() => import("./pages/BudgetsPage"), "BudgetsPage");
const CapacityPage = lazyPage(() => import("./pages/CapacityPage"), "CapacityPage");
const EvaluationsPage = lazyPage(() => import("./pages/EvaluationsPage"), "EvaluationsPage");
const ExperimentDetailPage = lazyPage(() => import("./pages/ExperimentDetailPage"), "ExperimentDetailPage");
const ExperimentsPage = lazyPage(() => import("./pages/ExperimentsPage"), "ExperimentsPage");
const FleetPage = lazyPage(() => import("./pages/FleetPage"), "FleetPage");
const InferenceDetailPage = lazyPage(() => import("./pages/InferenceDetailPage"), "InferenceDetailPage");
const InferencePage = lazyPage(() => import("./pages/InferencePage"), "InferencePage");
const OverviewPage = lazyPage(() => import("./pages/OverviewPage"), "OverviewPage");
const ResearchPage = lazyPage(() => import("./pages/ResearchPage"), "ResearchPage");
const ResearchPlanPage = lazyPage(() => import("./pages/ResearchPage"), "ResearchPlanPage");
const RunComparePage = lazyPage(() => import("./pages/RunComparePage"), "RunComparePage");
const RunDetailPage = lazyPage(() => import("./pages/RunDetailPage"), "RunDetailPage");
const RunsPage = lazyPage(() => import("./pages/RunsPage"), "RunsPage");
const SettingsPage = lazyPage(() => import("./pages/SettingsPage"), "SettingsPage");
const TeamPage = lazyPage(() => import("./pages/TeamPage"), "TeamPage");
const WorkflowDetailPage = lazyPage(() => import("./pages/WorkflowDetailPage"), "WorkflowDetailPage");
const WorkflowsPage = lazyPage(() => import("./pages/WorkflowsPage"), "WorkflowsPage");
const WorkloadDetailPage = lazyPage(() => import("./pages/WorkloadDetailPage"), "WorkloadDetailPage");
const WorkloadsPage = lazyPage(() => import("./pages/WorkloadsPage"), "WorkloadsPage");

const REFRESH_MS = 30_000;
const ACTIVE_WL = new Set(["running", "checkpointing", "provisioning", "preempting"]);
const LIVE_LEASE = new Set(["active", "revoking", "activating"]);
const FULL_AUTH = { canRead: true, canManageFleet: true };

type DashboardClient = Pick<
  EyvanApiClient,
  | "getHealth"
  | "listWorkloads"
  | "listLeases"
  | "listBudgets"
  | "listPolicies"
  | "getQueueTrend"
  | "listCells"
  | "listAuditEvents"
>;

/** Load one coherent dashboard snapshot without issuing known-forbidden reads. */
export async function loadDashboardData(
  client: DashboardClient = apiClient,
  authority: { canRead: boolean; canManageFleet: boolean } = FULL_AUTH,
  scope: Oidc.AuthScope = Oidc.configuredScope(),
  signal?: AbortSignal,
): Promise<T.DashboardData> {
  const s = { orgId: scope.orgId, projectId: scope.projectId };
  const healthP = client.getHealth(signal);
  if (!authority.canRead) {
    const health = await healthP;
    const cells = authority.canManageFleet ? await client.listCells([], s, signal) : [];
    return {
      health,
      overview: computeOverview([], cells, [], []),
      workloads: [],
      cells,
      leases: [],
      budgets: [],
      policies: [],
      auditEvents: [],
      access: { fleetInventory: authority.canManageFleet, fleetAudit: false },
    };
  }
  const [health, workloads, leases, budgets, policies, queueTrend, auditEvents] = await Promise.all([
    healthP,
    client.listWorkloads({}, s, signal),
    client.listLeases(s, signal, authority.canManageFleet),
    client.listBudgets(s, signal),
    client.listPolicies(s, signal),
    client.getQueueTrend(s, signal),
    client.listAuditEvents(s, signal),
  ]);
  const cells = authority.canManageFleet ? await client.listCells(leases, s, signal) : [];
  const activeCell = new Map<string, string>();
  for (const l of leases) {
    if (l.cell && l.workloadId && (LIVE_LEASE.has(l.state) || !activeCell.has(l.workloadId))) {
      activeCell.set(l.workloadId, l.cell);
    }
  }
  const enriched = workloads.map((w) => {
    const cell = !w.cell && ACTIVE_WL.has(w.status) ? activeCell.get(w.id) : undefined;
    return cell ? { ...w, cell } : w;
  });
  return {
    health,
    overview: computeOverview(enriched, cells, budgets, queueTrend),
    workloads: enriched,
    cells,
    leases,
    budgets,
    policies,
    auditEvents,
    access: { fleetInventory: authority.canManageFleet, fleetAudit: true },
  };
}

export const SELECTED_SCOPE_STORAGE_KEY = "eyvan.selected.scope";
const scopeKey = (s: Oidc.AuthScope) => JSON.stringify([s.orgId, s.projectId]);
const scopeSnap = (s: Oidc.AuthScope): Oidc.AuthScope => ({ orgId: s.orgId, projectId: s.projectId });
const is403 = (err: unknown) => err instanceof ApiError && err.status === 403;
/** A request with no HTTP status never got an answer; 502 and 504 are a proxy saying the same thing. */
const planeFaultOf = (err: unknown): T.ControlPlaneFault | null => {
  if (!(err instanceof ApiError)) return null;
  if (err.status === undefined || err.status === 502 || err.status === 504) return "unreachable";
  return err.status >= 500 ? "degraded" : null;
};

function readSavedScope(): Oidc.AuthScope | undefined {
  try {
    const p = JSON.parse(globalThis.localStorage?.getItem(SELECTED_SCOPE_STORAGE_KEY) || "null") as {
      orgId?: unknown;
      projectId?: unknown;
    } | null;
    if (typeof p?.orgId === "string" && p.orgId && typeof p?.projectId === "string" && p.projectId) {
      return { orgId: p.orgId, projectId: p.projectId };
    }
  } catch {
    // Ignore unavailable or corrupted storage.
  }
  return undefined;
}
function saveSelectedScope(scope: Oidc.AuthScope): void {
  try {
    globalThis.localStorage?.setItem(SELECTED_SCOPE_STORAGE_KEY, JSON.stringify(scopeSnap(scope)));
  } catch {
    // Best-effort persistence.
  }
}

const isPhantom = (s: T.EffectiveProjectScope) => !s.registered && !s.acceptsNewWork;
export function selectableScopes(
  scopes: readonly T.EffectiveProjectScope[],
  selected?: T.EffectiveProjectScope | null,
): T.EffectiveProjectScope[] {
  const real = scopes.filter((s) => !isPhantom(s));
  if (!real.length) return [...scopes];
  if (selected && isPhantom(selected)) return scopes.filter((s) => !isPhantom(s) || scopeKey(s) === scopeKey(selected));
  return real;
}

export function chooseInitialScope(
  authority: T.SessionAuthority,
  preferred: Oidc.AuthScope,
): T.EffectiveProjectScope | undefined {
  const c = selectableScopes(authority.scopes);
  return (
    c.find((s) => scopeKey(s) === scopeKey(preferred)) ??
    c.find((s) => s.permissions.includes("read")) ??
    c.find((s) => s.acceptsNewWork && s.permissions.includes("submit")) ??
    c[0]
  );
}

const findScope = (a: T.SessionAuthority | null, orgId: string, projectId: string) =>
  a?.scopes.find((s) => s.orgId === orgId && s.projectId === projectId);
const permsFor = (a: T.SessionAuthority | null, orgId: string, projectId: string): T.SessionPermission[] =>
  a ? [...new Set([...a.globalPermissions, ...(findScope(a, orgId, projectId)?.permissions ?? [])])] : [];
const capsFor = (a: T.SessionAuthority | null, orgId: string, projectId: string): Oidc.AuthCapabilities =>
  Oidc.capabilitiesForPermissions(
    permsFor(a, orgId, projectId),
    findScope(a, orgId, projectId)?.acceptsNewWork ?? false,
  );
const hasAnyRead = (a: T.SessionAuthority | null) =>
  Boolean(a?.globalPermissions.includes("read") || a?.scopes.some((s) => s.permissions.includes("read")));
const authFingerprint = (a: T.SessionAuthority) =>
  JSON.stringify([
    a.subject,
    a.globalPermissions,
    a.scopes.map((s) => [scopeKey(s), s.permissions, s.acceptsNewWork, s.enabled]),
  ]);

interface AppSnapshot {
  authority: T.SessionAuthority | null;
  selectedScope: T.EffectiveProjectScope | null;
  data: T.DashboardData | null;
}
interface DetailFailure {
  workloadId: string;
  error: Error;
}
interface SubmitInteraction {
  id: number;
  /** The project the workload is submitted to. */
  scope: Oidc.AuthScope;
  /** The project selected when the form opened; a resubmitted job can belong to another one. */
  openedIn: Oidc.AuthScope;
  epoch: number;
  initialTab?: "command" | "easydel";
  initialMode?: T.EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
  startFrom?: T.ResubmitSource | null;
}
export interface AppProps {
  client?: EyvanApiClient;
  identityProvider?: () => Oidc.AuthIdentity | undefined;
}

export default function App({ client = apiClient, identityProvider = Oidc.currentIdentity }: AppProps) {
  const dock = useAssistantDockState();
  const [route, setRoute] = useState<Route>(() => parseRoute());
  const [snapshot, setSnapshot] = useState<AppSnapshot>({ authority: null, selectedScope: null, data: null });
  const [ui, patchUi] = U.usePatch(() => ({
    auxRev: 0,
    providersRev: 0,
    selectedWorkload: null as T.WorkloadDetail | null,
    detailAuthority: null as T.SessionAuthority | null,
    loadingDetail: false,
    error: null as string | null,
    detailFailure: null as DetailFailure | null,
    evalTarget: null as AttachEvalsTarget | null,
    submit: null as SubmitInteraction | null,
    shapes: { shapes: [] as T.AvailableShape[], loading: false, error: null as string | null },
    submissionAck: null as { id: string; name: string; orgId: string; projectId: string } | null,
    mobileNavOpen: false,
    toast: null as { message: string; error?: boolean } | null,
    refreshWarning: null as string | null,
    planeFault: null as T.ControlPlaneFault | null,
    assistantMounted: dock.open,
  }));

  const bumpProviders = useCallback(() => patchUi((p) => ({ providersRev: p.providersRev + 1 })), [patchUi]);
  useEffect(() => {
    if (dock.open && !ui.assistantMounted) patchUi({ assistantMounted: true });
  }, [dock.open, patchUi, ui.assistantMounted]);
  useEffect(() => {
    if (route.section !== "assistant") return;
    dock.setOpen(true);
    navigate({ section: "overview" });
  }, [dock.setOpen, route.section]);

  const mountedRef = useRef(false);
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const desiredScopeRef = useRef<Oidc.AuthScope>(readSavedScope() ?? Oidc.configuredScope());
  const dashReqRef = useRef(0);
  const dashAbortRef = useRef<AbortController | null>(null);
  const detailReqRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);
  /** The load a "Loading" page is waiting for. A background refresh must not replace it. */
  const firstLoadRef = useRef<{ id: string; signal: AbortSignal } | null>(null);
  const scopeEpochRef = useRef(0);
  const scopeOpAbortRef = useRef<AbortController>(new AbortController());
  const detailRouteIdRef = useRef<string | undefined>(undefined);
  const detailFailureRef = useRef<DetailFailure | null>(ui.detailFailure);
  detailFailureRef.current = ui.detailFailure;
  const submitRef = useRef<SubmitInteraction | null>(ui.submit);
  submitRef.current = ui.submit;
  const submitSeqRef = useRef(0);

  const setSnap = useCallback((next: AppSnapshot) => {
    snapshotRef.current = next;
    setSnapshot(next);
  }, []);
  const patchData = useCallback((fn: (d: T.DashboardData) => T.DashboardData) => {
    setSnapshot((cur) => (snapshotRef.current = cur.data ? { ...cur, data: fn(cur.data) } : cur));
  }, []);
  const setDetailFail = useCallback(
    (detailFailure: DetailFailure | null) => {
      detailFailureRef.current = detailFailure;
      patchUi({ detailFailure });
    },
    [patchUi],
  );
  const closeSubmit = useCallback(
    (id?: number) => {
      if (id !== undefined && submitRef.current?.id !== id) return;
      submitRef.current = null;
      patchUi({ submit: null });
    },
    [patchUi],
  );
  const invalidateScopeOps = useCallback(() => {
    scopeEpochRef.current += 1;
    scopeOpAbortRef.current.abort();
    scopeOpAbortRef.current = new AbortController();
    detailAbortRef.current?.abort();
    detailReqRef.current += 1;
  }, []);
  const resetTransient = useCallback(
    (keepFail: DetailFailure | null = null, extra?: Partial<typeof ui>) => {
      detailFailureRef.current = keepFail;
      submitRef.current = null;
      patchUi({
        selectedWorkload: null,
        detailAuthority: null,
        loadingDetail: false,
        detailFailure: keepFail,
        evalTarget: null,
        submit: null,
        submissionAck: null,
        mobileNavOpen: false,
        toast: null,
        ...extra,
      });
    },
    [patchUi],
  );
  const fenceAuthority = useCallback(
    (keepFail: DetailFailure | null = null) => {
      invalidateScopeOps();
      setSnap({ authority: null, selectedScope: null, data: null });
      resetTransient(keepFail, { refreshWarning: null, error: null });
    },
    [invalidateScopeOps, resetTransient, setSnap],
  );

  const refreshDashboard = useCallback(
    async (preferred: Oidc.AuthScope = desiredScopeRef.current, background = false): Promise<boolean> => {
      const pref = scopeSnap(preferred);
      const reqId = ++dashReqRef.current;
      dashAbortRef.current?.abort();
      const ctrl = (dashAbortRef.current = new AbortController());
      const current = () => mountedRef.current && !ctrl.signal.aborted && dashReqRef.current === reqId;
      let saw403 = false;
      try {
        let session: T.SessionAuthority | undefined;
        let selected: T.EffectiveProjectScope | undefined;
        let data: T.DashboardData | undefined;
        for (let attempt = 0; attempt < 2; attempt += 1) {
          session = await client.getSessionAuthority(pref, ctrl.signal);
          if (!current()) return false;
          selected = chooseInitialScope(session, pref);
          if (!selected) {
            invalidateScopeOps();
            desiredScopeRef.current = pref;
            setSnap({ authority: session, selectedScope: null, data: null });
            resetTransient(null, { error: "This identity has no effective Eyvan project scope", refreshWarning: null });
            return false;
          }
          const perms = permsFor(session, selected.orgId, selected.projectId);
          const caps = capsFor(session, selected.orgId, selected.projectId);
          const prev = snapshotRef.current;
          const scopeChanged = !prev.selectedScope || scopeKey(prev.selectedScope) !== scopeKey(selected);
          const authChanged = !prev.authority || authFingerprint(prev.authority) !== authFingerprint(session);
          if (scopeChanged || authChanged) {
            const sameSubject = prev.authority?.subject === session.subject;
            const pf = prev.authority && !sameSubject ? null : detailFailureRef.current;
            invalidateScopeOps();
            let retained = sameSubject && !scopeChanged && perms.includes("read") ? prev.data : null;
            if (retained && !caps.manageFleet) {
              retained = {
                ...retained,
                cells: [],
                overview: computeOverview(retained.workloads, [], retained.budgets, retained.overview.queueTrend),
                access: { ...retained.access, fleetInventory: false },
              };
            }
            desiredScopeRef.current = scopeSnap(selected);
            setSnap({ authority: session, selectedScope: selected, data: retained });
            resetTransient(pf && pf.workloadId === detailRouteIdRef.current ? pf : null, {
              refreshWarning: retained ? "Refreshing dashboard data; showing the last successful snapshot." : null,
            });
          }
          try {
            data = await loadDashboardData(
              client,
              { canRead: perms.includes("read"), canManageFleet: caps.manageFleet },
              selected,
              ctrl.signal,
            );
            break;
          } catch (err) {
            if (!current()) return false;
            if (is403(err)) {
              saw403 = true;
              fenceAuthority();
            }
            if (!is403(err) || attempt === 1) throw err;
          }
        }
        if (!session || !selected || !data || !current()) return false;
        desiredScopeRef.current = scopeSnap(selected);
        setSnap({ authority: session, selectedScope: selected, data });
        patchUi((p) => ({ auxRev: p.auxRev + 1, error: null, refreshWarning: null, planeFault: null }));
        return true;
      } catch (err) {
        if (!current()) return false;
        const msg = err instanceof Error ? err.message : "Unexpected dashboard error";
        const authFail = saw403 || is403(err);
        if (authFail) fenceAuthority();
        patchUi({ planeFault: planeFaultOf(err) });
        if (background && snapshotRef.current.data && !authFail) {
          patchUi({ refreshWarning: `Live refresh failed; showing the last successful snapshot. ${msg}` });
        } else {
          patchUi({ error: msg, refreshWarning: null });
        }
        return false;
      }
    },
    [client, fenceAuthority, invalidateScopeOps, patchUi, resetTransient, setSnap],
  );

  const refreshAfter403 = useCallback(
    async (err: unknown, relevant = true) => {
      if (relevant && is403(err)) {
        fenceAuthority();
        await refreshDashboard(desiredScopeRef.current, false);
      }
    },
    [fenceAuthority, refreshDashboard],
  );

  const withAuthorityRefresh = useCallback(
    async <R,>(req: () => Promise<R>): Promise<R> => {
      const epoch = scopeEpochRef.current;
      const reqScope = snapshotRef.current.selectedScope ? scopeSnap(snapshotRef.current.selectedScope) : null;
      try {
        return await req();
      } catch (err) {
        const latest = snapshotRef.current.selectedScope;
        await refreshAfter403(
          err,
          epoch === scopeEpochRef.current &&
            reqScope !== null &&
            latest !== null &&
            scopeKey(reqScope) === scopeKey(latest),
        );
        throw err;
      }
    },
    [refreshAfter403],
  );

  const loadWorkloadDetail = useCallback(
    async (id: string, background = false) => {
      const start = snapshotRef.current;
      if (!start.selectedScope || !hasAnyRead(start.authority)) return;
      const reqScope = scopeSnap(start.selectedScope);
      const epoch = scopeEpochRef.current;
      const reqId = ++detailReqRef.current;
      detailAbortRef.current?.abort();
      const ctrl = (detailAbortRef.current = new AbortController());
      if (!background) {
        detailFailureRef.current = null;
        firstLoadRef.current = { id, signal: ctrl.signal };
        patchUi({ loadingDetail: true, detailFailure: null });
      }
      const current = () =>
        mountedRef.current &&
        !ctrl.signal.aborted &&
        detailReqRef.current === reqId &&
        scopeEpochRef.current === epoch &&
        detailRouteIdRef.current === id;
      try {
        const wl = await client.getWorkload(id, reqScope, ctrl.signal);
        if (!current()) return;
        const wlScope = { orgId: wl.org, projectId: wl.project };
        const resAuth = await client.getSessionAuthority(wlScope, ctrl.signal);
        if (!current()) return;
        if (!permsFor(resAuth, wlScope.orgId, wlScope.projectId).includes("read")) {
          throw new ApiError("Workload detail is no longer readable", 403);
        }
        detailFailureRef.current = null;
        patchUi({ detailAuthority: resAuth, selectedWorkload: wl, detailFailure: null });
      } catch (err) {
        if (!current()) return;
        const failure: DetailFailure = {
          workloadId: id,
          error: err instanceof Error ? err : new Error("Unable to load workload"),
        };
        if (is403(err)) {
          fenceAuthority(failure);
          await refreshDashboard(reqScope, false);
        } else if (!background) setDetailFail(failure);
      } finally {
        if (firstLoadRef.current?.signal === ctrl.signal) firstLoadRef.current = null;
        if (current() && !background) patchUi({ loadingDetail: false });
      }
    },
    [client, fenceAuthority, patchUi, refreshDashboard, setDetailFail],
  );

  const refreshDetailAuto = useCallback(() => {
    const id = detailRouteIdRef.current;
    const first = firstLoadRef.current;
    if (first && first.id === id && !first.signal.aborted) return;
    if (id && detailFailureRef.current?.workloadId !== id) void loadWorkloadDetail(id, true);
  }, [loadWorkloadDetail]);

  useEffect(() => {
    mountedRef.current = true;
    void refreshDashboard(readSavedScope() ?? Oidc.configuredScope());
    const onHash = () => {
      const next = parseRoute();
      if (next.section !== "evaluations" || "evaluationId" in next || "inferenceWorkflowId" in next)
        patchUi({ evalTarget: null });
      startTransition(() => setRoute(next));
    };
    globalThis.addEventListener("hashchange", onHash);
    return () => {
      mountedRef.current = false;
      dashAbortRef.current?.abort();
      detailAbortRef.current?.abort();
      scopeOpAbortRef.current.abort();
      globalThis.removeEventListener("hashchange", onHash);
    };
  }, [patchUi, refreshDashboard]);

  const { authority, selectedScope, data } = snapshot;
  const canRead = selectedScope
    ? permsFor(authority, selectedScope.orgId, selectedScope.projectId).includes("read")
    : false;
  const capabilities = selectedScope
    ? capsFor(authority, selectedScope.orgId, selectedScope.projectId)
    : Oidc.NO_AUTH_CAPABILITIES;

  useVisibilityPolling(
    () => void refreshDashboard(desiredScopeRef.current, true),
    REFRESH_MS,
    authority !== null && selectedScope !== null,
  );

  const selectedOrgId = selectedScope?.orgId;
  const selectedProjectId = selectedScope?.projectId;
  const subscribe = useCallback(
    (onEvent: () => void, signal: AbortSignal, onConnectionChange: (connected: boolean) => void) => {
      if (!selectedOrgId || !selectedProjectId || !canRead) return Promise.resolve();
      const s = { orgId: selectedOrgId, projectId: selectedProjectId };
      return client.followEvents(onEvent, signal, onConnectionChange, s).catch(async (err: unknown) => {
        const latest = snapshotRef.current.selectedScope;
        await refreshAfter403(err, !signal.aborted && latest !== null && scopeKey(latest) === scopeKey(s));
      });
    },
    [canRead, client, refreshAfter403, selectedOrgId, selectedProjectId],
  );
  const live = useLiveRefresh({
    subscribe,
    active: canRead,
    onChange: () => {
      void refreshDashboard(desiredScopeRef.current, true);
      refreshDetailAuto();
    },
  });

  const canProject = canRead || capabilities.submitWorkloads;
  const hasWatches = !client.forceDemo && typeof client.listWatches === "function";
  const sectionAvailability: SectionAvailability = {
    workloads: canProject,
    workflows: canProject,
    inference: canProject,
    evaluations: canProject,
    runs: canProject,
    experiments: canProject,
    research: canProject,
    budgets: canRead,
    fleet: capabilities.manageFleet && (data?.access.fleetInventory ?? true),
    capacity: capabilities.manageFleet,
    billing: capabilities.manageFleet,
    audit: canRead,
    team: Oidc.isTeamMode() && capabilities.manageFleet,
    settings:
      Oidc.isTeamMode() ||
      capabilities.manageFleet ||
      (capabilities.manageProject && typeof client.listWebhooks === "function") ||
      (canRead && hasWatches),
    assistant: false,
  };
  const routed = accessibleRoute(route, sectionAvailability);
  const activeRoute: Route =
    "workloadId" in routed && !hasAnyRead(authority) && ui.detailFailure?.workloadId !== routed.workloadId
      ? { section: "workloads" }
      : routed;
  const routeDetailId = "workloadId" in route ? route.workloadId : undefined;
  const detailRouteId = "workloadId" in activeRoute ? activeRoute.workloadId : undefined;
  detailRouteIdRef.current = routeDetailId;
  const scopeIdentity =
    selectedScope && authority
      ? JSON.stringify([scopeKey(selectedScope), authFingerprint(authority)])
      : "authority-pending";

  // Only the Research page needs this. A failed read stays unknown instead of claiming there is no provider.
  const assistantProviders = U.useQuery((sig) => client.listAssistantProviders(sig), [client, scopeIdentity], {
    enabled:
      activeRoute.section === "research" && authority !== null && typeof client.listAssistantProviders === "function",
    rev: ui.providersRev,
  }).data?.providers;
  const assistantConfigured = assistantProviders?.some((p) => p.enabled !== false && p.models.length > 0);

  useEffect(() => {
    if (!detailRouteId || ui.error) {
      detailAbortRef.current?.abort();
      detailReqRef.current += 1;
      patchUi({ loadingDetail: false, selectedWorkload: null, detailAuthority: null });
      if (!routeDetailId || detailFailureRef.current?.workloadId !== routeDetailId) setDetailFail(null);
      return;
    }
    if (detailFailureRef.current?.workloadId === detailRouteId) return patchUi({ loadingDetail: false });
    if (ui.selectedWorkload?.id !== detailRouteId) void loadWorkloadDetail(detailRouteId);
  }, [
    ui.detailFailure,
    detailRouteId,
    ui.error,
    loadWorkloadDetail,
    patchUi,
    routeDetailId,
    scopeIdentity,
    ui.selectedWorkload?.id,
    setDetailFail,
  ]);

  useVisibilityPolling(
    refreshDetailAuto,
    REFRESH_MS,
    detailRouteId !== undefined && ui.error === null && hasAnyRead(authority),
  );
  useEffect(() => {
    if (!ui.toast) return;
    const t = globalThis.setTimeout(() => patchUi({ toast: null }), 3200);
    return () => globalThis.clearTimeout(t);
  }, [patchUi, ui.toast]);

  const notify = useCallback((message: string) => patchUi({ toast: { message } }), [patchUi]);
  const goTo = (section: Section) => navigate({ section });
  const openProviderSettings = () => navigate({ section: "settings", settingsSection: "assistant" });
  const openWorkload = (workloadId: string) => navigate({ section: "workloads", workloadId });
  const openWorkflow = (workflowId: string) => navigate({ section: "workflows", workflowId });
  const openRun = (runId: string) => navigate({ section: "runs", runId });
  const openCompare = (compareIds: string[]) => navigate({ section: "runs", compareIds });
  const openExperiment = (experimentId: string) => navigate({ section: "experiments", experimentId });

  /** The selected project's permissions, or those read with the open workload when it belongs to another project. */
  const authorityFor = (snap: AppSnapshot, s: Oidc.AuthScope) =>
    snap.selectedScope && scopeKey(snap.selectedScope) === scopeKey(s) ? snap.authority : ui.detailAuthority;

  const openSubmit = (opts?: {
    scope?: Oidc.AuthScope;
    initialTab?: "command" | "easydel";
    initialMode?: T.EasyDeLWorkflowMode;
    editingWorkflow?: EditingWorkflowContext | null;
    startFrom?: T.ResubmitSource;
  }) => {
    const cur = snapshotRef.current;
    if (!cur.selectedScope) return;
    const s = scopeSnap(opts?.scope ?? cur.selectedScope);
    if (!capsFor(authorityFor(cur, s), s.orgId, s.projectId).submitWorkloads) return;
    const interaction: SubmitInteraction = {
      id: ++submitSeqRef.current,
      scope: s,
      openedIn: scopeSnap(cur.selectedScope),
      epoch: scopeEpochRef.current,
      initialTab: opts?.initialTab ?? "command",
      initialMode: opts?.initialMode,
      editingWorkflow: opts?.editingWorkflow ?? null,
      startFrom: opts?.startFrom ?? null,
    };
    submitRef.current = interaction;
    patchUi({ submit: interaction, shapes: { shapes: [], loading: true, error: null } });
    withAuthorityRefresh(() => client.listAvailableShapes(s, scopeOpAbortRef.current.signal))
      .then(
        (shapes) =>
          submitRef.current?.id === interaction.id && patchUi({ shapes: { shapes, loading: false, error: null } }),
      )
      .catch((err: unknown) => {
        if (submitRef.current?.id !== interaction.id) return;
        patchUi({
          shapes: {
            shapes: [],
            loading: false,
            error: err instanceof Error ? err.message : "Unable to read what this scope can run on",
          },
        });
      });
  };
  const editWorkflow = (d: T.WorkflowDetailResponse) =>
    openSubmit({ initialTab: "easydel", editingWorkflow: { workflow: d.workflow, revision: d.latest_revision } });

  const selectScope = (scope: T.EffectiveProjectScope) => {
    if (!authority || scopeKey(scope) === (selectedScope ? scopeKey(selectedScope) : "")) return;
    const s = scopeSnap(scope);
    saveSelectedScope(s);
    desiredScopeRef.current = s;
    dashAbortRef.current?.abort();
    dashReqRef.current += 1;
    invalidateScopeOps();
    setSnap({ authority, selectedScope: scope, data: null });
    resetTransient(null, { refreshWarning: null, error: null });
    navigate({ section: "overview" });
    void refreshDashboard(s);
  };

  const mutationCurrent = (epoch: number, scope: Oidc.AuthScope) =>
    mountedRef.current &&
    scopeEpochRef.current === epoch &&
    snapshotRef.current.selectedScope !== null &&
    scopeKey(snapshotRef.current.selectedScope) === scopeKey(scope);

  const fleetScope = selectedScope ? scopeSnap(selectedScope) : Oidc.configuredScope();
  const { orgId: fleetOrg, projectId: fleetProject } = fleetScope;

  const runScopedOp = async <R,>(
    epoch: number,
    scope: Oidc.AuthScope,
    fn: (sig: AbortSignal) => Promise<R>,
  ): Promise<R> => {
    try {
      return await fn(scopeOpAbortRef.current.signal);
    } catch (err) {
      await refreshAfter403(err, mutationCurrent(epoch, scope));
      throw err;
    }
  };

  const submitWorkload = async (input: T.SubmitWorkloadInput, interaction: SubmitInteraction) => {
    const cur = snapshotRef.current;
    const { openedIn } = interaction;
    const s = scopeSnap(interaction.scope);
    const target = authorityFor(cur, s);
    if (
      submitRef.current?.id !== interaction.id ||
      interaction.epoch !== scopeEpochRef.current ||
      !cur.selectedScope ||
      scopeKey(cur.selectedScope) !== scopeKey(openedIn)
    ) {
      throw new ApiError("The project scope changed; reopen the submission form", 409);
    }
    if (!capsFor(target, s.orgId, s.projectId).submitWorkloads) {
      throw new ApiError("This scope does not accept workload submissions", 403);
    }
    const wl = await runScopedOp(interaction.epoch, openedIn, (sig) => client.submitWorkload(input, s, sig));
    if (!mutationCurrent(interaction.epoch, openedIn)) return wl;
    if (permsFor(target, s.orgId, s.projectId).includes("read")) {
      if (scopeKey(s) === scopeKey(openedIn)) {
        patchData((d) => ({ ...d, workloads: [wl, ...d.workloads.filter((i) => i.id !== wl.id)] }));
      }
      patchUi({ selectedWorkload: wl, detailAuthority: target, submissionAck: null });
      openWorkload(wl.id);
    } else {
      patchUi({ submissionAck: { id: wl.id, name: wl.name, orgId: wl.org, projectId: wl.project } });
      navigate({ section: "workloads" });
    }
    notify(`${wl.name} submitted to the ${wl.priority} band`);
    return wl;
  };

  const refreshFleet = async () => {
    if (!(await refreshDashboard(desiredScopeRef.current, true)))
      throw new Error("Fleet inventory refresh did not complete");
  };
  const runFleetOp = async (fn: (sig: AbortSignal) => Promise<unknown>) => {
    if (!capsFor(snapshotRef.current.authority, fleetOrg, fleetProject).manageFleet) {
      throw new ApiError("This session may not manage fleet capacity", 403);
    }
    await withAuthorityRefresh(() => fn(scopeOpAbortRef.current.signal));
    await refreshFleet();
  };
  const runProjectOp = async <R,>(
    run: (s: Oidc.AuthScope, sig: AbortSignal) => Promise<R>,
    onOk: (r: R) => void,
  ): Promise<R> => {
    const cur = snapshotRef.current;
    if (!cur.selectedScope) throw new ApiError("No project scope is selected");
    const s = scopeSnap(cur.selectedScope);
    if (!capsFor(cur.authority, s.orgId, s.projectId).manageProject) throw new ApiError("This scope is read-only", 403);
    const epoch = scopeEpochRef.current;
    const res = await runScopedOp(epoch, s, (sig) => run(s, sig));
    if (mutationCurrent(epoch, s)) onOk(res);
    return res;
  };

  const saveBudget = (input: T.BudgetPutInput) =>
    runProjectOp(
      (s, sig) => client.putBudget({ ...input, ...s }, sig),
      (saved) => {
        patchData((d) => ({ ...d, budgets: [saved, ...d.budgets.filter((i) => i.id !== saved.id)] }));
        notify(`Budget saved for ${saved.owner}`);
      },
    );

  const updatePolicy = (policy: T.SchedulingPolicy, update: boolean | T.PolicyUpdatePatch) =>
    runProjectOp(
      (s, sig) => client.updatePolicy(policy, update, s, sig),
      (updated) => {
        patchData((d) => ({
          ...d,
          policies: d.policies.some((i) => i.id === updated.id)
            ? d.policies.map((i) => (i.id === updated.id ? updated : i))
            : [...d.policies, updated],
        }));
        notify(
          typeof update === "boolean"
            ? `${updated.name} ${updated.preemptionEnabled ? "enabled" : "disabled"}`
            : update.crossRegionTransferPolicy !== undefined
              ? `${updated.name} cross-region transfer: ${crossRegionPolicyLabel(updated.crossRegionTransferPolicy)}`
              : `${updated.name} updated`,
        );
      },
    );

  const operateWorkload = async (action: "cancel" | "checkpoint" | "retry" | "kick") => {
    const wl = ui.selectedWorkload;
    if (!wl) return;
    const s = { orgId: wl.org, projectId: wl.project };
    const selSnap = snapshotRef.current.selectedScope ? scopeSnap(snapshotRef.current.selectedScope) : s;
    if (!capsFor(ui.detailAuthority, s.orgId, s.projectId).operateWorkloads) return;
    const epoch = scopeEpochRef.current;
    try {
      const updated = await runScopedOp(epoch, selSnap, (sig) => client.workloadAction(wl.id, action, s, sig));
      if (!mutationCurrent(epoch, selSnap)) return;
      if (detailRouteIdRef.current === wl.id) patchUi({ selectedWorkload: updated });
      if (scopeKey(s) === scopeKey(selSnap)) {
        patchData((d) => ({ ...d, workloads: d.workloads.map((i) => (i.id === updated.id ? updated : i)) }));
      }
      if (detailRouteIdRef.current === wl.id) notify(`${action} requested for ${updated.name}`);
    } catch (err) {
      if (mutationCurrent(epoch, selSnap) && detailRouteIdRef.current === wl.id) {
        patchUi({
          toast: { message: err instanceof Error ? err.message : `Unable to ${action} workload`, error: true },
        });
      }
    }
  };

  // Scope-bound, prop-ready API bundles rebuilt only when client, scope, or manageFleet change.
  const api = useMemo(() => {
    const s: Oidc.AuthScope = { orgId: fleetOrg, projectId: fleetProject };
    const g = withAuthorityRefresh;
    const guard =
      <A extends unknown[], R>(fn: (...a: A) => Promise<R>) =>
      (...a: A) =>
        g(() => fn.apply(client, a));
    const s1 =
      <A, R>(fn: (a: A, scope: Oidc.AuthScope, sig?: AbortSignal) => Promise<R>) =>
      (a: A, sig?: AbortSignal) =>
        fn.call(client, a, s, sig);
    const s2 =
      <A, B, R>(fn: (a: A, b: B, scope: Oidc.AuthScope, sig?: AbortSignal) => Promise<R>) =>
      (a: A, b: B, sig?: AbortSignal) =>
        fn.call(client, a, b, s, sig);
    const gs0 =
      <R,>(fn: (scope: Oidc.AuthScope, sig?: AbortSignal) => Promise<R>) =>
      (sig?: AbortSignal) =>
        g(() => fn.call(client, s, sig));
    const gs1 =
      <A, R>(fn: (a: A, scope: Oidc.AuthScope, sig?: AbortSignal) => Promise<R>) =>
      (a: A, sig?: AbortSignal) =>
        g(() => fn.call(client, a, s, sig));
    const gs2 =
      <A, B, R>(fn: (a: A, b: B, scope: Oidc.AuthScope, sig?: AbortSignal) => Promise<R>) =>
      (a: A, b: B, sig?: AbortSignal) =>
        g(() => fn.call(client, a, b, s, sig));
    const loadShapes = gs0(client.listAvailableShapes);
    const renderEasyDeL = gs1(client.renderEasyDeLWorkflow);
    const patchWorkflow = gs2(client.updateWorkflow);
    const forkWorkflow = (id: string) => g(() => client.forkWorkflow(id, {}, s));
    const wfCommon = {
      loadWorkflows: gs1(client.listWorkflows),
      loadWorkflowDetail: gs1(client.getWorkflow),
      loadWorkflowRevisions: gs1(client.listWorkflowRevisions),
      loadWorkflowRevision: gs2(client.getWorkflowRevision),
      onLaunchWorkflow: gs2(client.launchWorkflow),
      loadShapes,
    };
    const notes = {
      loadNotes: s2(client.listNotes),
      onCreateNote: s1(client.createNote),
      onDeleteNote: s1(client.deleteNote),
    };
    const runDetail = {
      loadRun: s1(client.getRun),
      loadSeries: s2(client.getRunSeries),
      loadHistograms: s2(client.getRunHistograms),
      loadEpisodes: s2(client.listRunEpisodes),
      loadEpisodeCurve: s2(client.getEpisodeCurve),
      loadEpisodeBreakdown: s2(client.getEpisodeBreakdown),
      loadRollouts: s2(client.listRunRollouts),
      loadRollout: s2(client.getRunRollout),
      loadCompletions: s2(client.listRunCompletions),
      loadCompletion: s2(client.getRunCompletion),
      loadCompletionStats: s2(client.getCompletionStats),
      loadTable: s2(client.getRunTable),
      loadMedia: s2(client.listRunMedia),
      loadBlob: s2(client.fetchRunBlob),
    };
    const infDetail = {
      loadDetail: (id: string, sig?: AbortSignal) => g(() => client.getInferenceDeployment(id, 50, sig)),
      loadShapes,
      onUpdate: guard(client.updateInferenceDeployment),
      onScale: guard(client.scaleInferenceDeployment),
      onPause: guard(client.pauseInferenceDeployment),
      onResume: guard(client.resumeInferenceDeployment),
      onDelete: guard(client.deleteInferenceDeployment),
      onRevealKey: guard(client.revealInferenceApiKey),
      onRotateKey: guard(client.rotateInferenceApiKey),
      onDrainReplica: guard(client.drainInferenceReplica),
    };
    return {
      wfCommon,
      notes,
      runDetail,
      infDetail,
      forkWorkflow,
      loadUsage: gs0(client.getProjectUsage),
      loadPools: gs0(client.listCapacityPools),
      loadWarmth: gs0(client.getWarmth),
      loadBilling: gs0(client.getBilling),
      loadLaunchLatency: gs0(client.getLaunchLatency),
      loadFleetLeases: guard(client.listFleetLeases),
      loadQuota: (sig: AbortSignal, o?: T.QuotaLoadOptions) => g(() => client.getTpuQuota(s, sig, o)),
      loadCapacityEvents: (sig: AbortSignal) => g(() => client.listCapacityEvents(200, sig)),
      loadGovernanceSummary: (sig: AbortSignal) =>
        typeof client.getGovernanceSummary === "function" ? client.getGovernanceSummary(sig) : Promise.resolve(null),
      loadRuns: (sig: AbortSignal) => client.listRuns({}, s, sig),
      loadRunsUpTo: (limit: number, sig: AbortSignal) => client.listRuns({ limit }, s, sig),
      loadResearchRuns: (sig: AbortSignal) => client.listRuns({ limit: 200 }, s, sig),
      loadFeed: (sig: AbortSignal) => client.getCollaborationFeed(30, s, sig),
      compareRuns: s1(client.compareRuns),
      updateRunSharing: s2(client.updateRunSharing),
      loadExperiments: (sig?: AbortSignal) => client.listExperiments({}, s, sig),
      createExperiment: s1(client.createExperiment),
      updateExperiment: s2(client.updateExperiment),
      deleteExperiment: s1(client.deleteExperiment),
      loadLeaderboard: s1(client.getExperimentLeaderboard),
      wfDetail: {
        loadDetail: wfCommon.loadWorkflowDetail,
        loadRevisions: wfCommon.loadWorkflowRevisions,
        loadRevision: wfCommon.loadWorkflowRevision,
        loadLaunches: (id: string, sig: AbortSignal) => g(() => client.listWorkflowLaunches(id, 50, s, sig)),
        loadDiff: gs2(client.diffWorkflow),
        renderWorkflow: renderEasyDeL,
        onPatchWorkflow: patchWorkflow,
        onDeleteWorkflow: (id: string, hard = false) => g(() => client.deleteWorkflow(id, hard, s)),
        onForkWorkflow: forkWorkflow,
        onLaunchWorkflow: wfCommon.onLaunchWorkflow,
        loadShapes,
      },
      loadCatalog: guard(client.getEasyDeLCatalog),
      loadEvaluations: (o?: { limit?: number }, sig?: AbortSignal) => g(() => client.listEvaluations(o, s, sig)),
      loadEvaluation: gs1(client.getEvaluation),
      previewEvaluation: gs1(client.previewEvaluation),
      kickoffEvaluation: gs2(client.kickoffEvaluation),
      loadResearchPlans: (sig: AbortSignal) => g(() => client.listResearchPlans(undefined, sig)),
      loadResearchPlan: guard(client.getResearchPlan),
      approveResearchPlan: guard(client.approveResearchPlan),
      stopResearchPlan: guard(client.stopResearchPlan),
      loadInferenceDeployments: (sig?: AbortSignal) =>
        typeof client.listInferenceDeployments === "function"
          ? g(() => client.listInferenceDeployments(capabilities.manageFleet ? null : s, sig))
          : Promise.resolve([]),
      createInferenceDeployment: gs1(client.createInferenceDeployment),
      approveInferenceDeployment: gs1(client.approveInferenceDeployment),
      approveInferenceLifecycle: gs1(client.approveInferenceLifecycle),
      easydelBridge:
        typeof client.getEasyDeLCatalog === "function"
          ? ({
              getCatalog: (sig) => client.getEasyDeLCatalog(sig),
              getTrainerSchema: (id, sig) => client.getEasyDeLTrainerSchema(id, sig),
              validate: gs1(client.validateEasyDeLWorkflow),
              render: renderEasyDeL,
              listWorkflows: (sig) => client.listWorkflows({ limit: 50 }, s, sig),
              getWorkflow: wfCommon.loadWorkflowDetail,
              createWorkflow: gs1(client.createWorkflow),
              updateWorkflow: patchWorkflow,
              launchWorkflow: wfCommon.onLaunchWorkflow,
            } satisfies EasyDeLSubmitBridge)
          : undefined,
    };
  }, [capabilities.manageFleet, client, fleetOrg, fleetProject, withAuthorityRefresh]);

  const explainOrg = ui.selectedWorkload?.org ?? fleetOrg;
  const explainProject = ui.selectedWorkload?.project ?? fleetProject;
  const canSubmitTo = (s: Oidc.AuthScope) => capsFor(authorityFor(snapshot, s), s.orgId, s.projectId).submitWorkloads;
  const wlDetailApi = useMemo(() => {
    const s = { orgId: explainOrg, projectId: explainProject };
    return {
      loadExplanation: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.explainWorkload(id, s, sig)),
      loadCost: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.getWorkloadCost(id, s, sig)),
      loadWorkflowName: (id: string, sig: AbortSignal) => client.getWorkflow(id, s, sig).then((d) => d.workflow.name),
      // A workload's run is stored under the workload's own ID (`run_id_for_workload` in eyvan/track/_format.py).
      findRun: (id: string, sig: AbortSignal) =>
        client.getRun(id, s, sig).then(
          (run) => run.run_id,
          (err: unknown) => {
            if (err instanceof ApiError && err.status === 404) return null;
            throw err;
          },
        ),
    };
  }, [client, explainOrg, explainProject, withAuthorityRefresh]);

  const followedId = ui.selectedWorkload?.id;
  const followWorkloadLogs = useCallback(
    (handlers: LogFollowHandlers, signal: AbortSignal) =>
      followedId
        ? withAuthorityRefresh(() => client.followWorkloadLogs(followedId, handlers, signal))
        : Promise.resolve(),
    [client, followedId, withAuthorityRefresh],
  );

  const browserId = identityProvider();
  const baseId: Oidc.AuthIdentity | undefined =
    browserId ??
    (authority?.subject
      ? {
          displayName: authority.displayName ?? authority.subject,
          detail: "",
          mode: Oidc.isOidcConfigured() ? "oidc" : "development",
          roles: [],
          scope: Oidc.configuredScope(),
          capabilities,
        }
      : undefined);
  const identity: Oidc.AuthIdentity | undefined = baseId && {
    ...baseId,
    displayName: authority?.displayName ?? baseId.displayName ?? authority?.subject ?? "Authenticated user",
    detail: selectedScope
      ? `${selectedScope.orgId}/${selectedScope.projectId}${selectedScope.roles.length ? ` · ${selectedScope.roles.join(", ")}` : ""}`
      : "Authority pending server verification",
    roles: selectedScope?.roles ?? [],
    scope: selectedScope ?? baseId.scope,
    capabilities,
  };

  const watchAccess = (org: string, project: string, session = authority) => {
    if (!hasWatches || !session?.subject || session.subject !== authority?.subject) return undefined;
    const permissions = permsFor(session, org, project);
    if (!permissions.includes("read")) return undefined;
    return { client, subject: session.subject, canWrite: permissions.includes("submit"), guard: withAuthorityRefresh };
  };
  const detailCaps = ui.selectedWorkload
    ? capsFor(ui.detailAuthority ?? authority, ui.selectedWorkload.org, ui.selectedWorkload.project)
    : capabilities;
  const canOpenRuns = sectionAvailability.runs !== false;
  const canOpenWorkflows = sectionAvailability.workflows !== false;
  const canAdmin = capabilities.manageProject || capabilities.manageFleet;
  const attachmentClient =
    capabilities.manageFleet && (client.forceDemo || Oidc.localAttachmentsAvailable()) ? client : undefined;
  const approvalIdentity =
    (Oidc.isTeamSession() || (identity?.mode === "oidc" && Oidc.isOidcConfigured())) &&
    authority?.subject &&
    selectedScope &&
    !client.forceDemo &&
    identity?.mode !== "demo"
      ? { ...fleetScope, subject: authority.subject }
      : undefined;
  const ifFn = <V,>(k: keyof EyvanApiClient, v: V, extra = true) =>
    extra && typeof client[k] === "function" ? v : undefined;
  const fleetOp = <A extends unknown[]>(fn: (...a: A) => (sig: AbortSignal) => Promise<unknown>) =>
    capabilities.manageFleet ? (...a: A) => runFleetOp(fn(...a)) : undefined;

  const renderRouteContent = (): ReactNode => {
    if (ui.error)
      return <U.ErrorState message={ui.error} onRetry={() => void refreshDashboard(desiredScopeRef.current)} />;
    if (!data) return <U.LoadingState />;
    if ("workloadId" in activeRoute) {
      if (ui.detailFailure?.workloadId === activeRoute.workloadId) {
        return (
          <U.ErrorState
            message={ui.detailFailure.error.message}
            onRetry={() => {
              patchUi({ selectedWorkload: null });
              setDetailFail(null);
            }}
          />
        );
      }
      if (ui.loadingDetail || ui.selectedWorkload?.id !== activeRoute.workloadId) return <U.LoadingState />;
      // Run and workflow detail routes always read from the selected project, not the workload's owner.
      const inSelectedProject = explainOrg === fleetOrg && explainProject === fleetProject;
      return (
        <WorkloadDetailPage
          workload={ui.selectedWorkload}
          watchAccess={watchAccess(explainOrg, explainProject, ui.detailAuthority ?? authority)}
          onBack={() => goTo("workloads")}
          onAction={(a) => void operateWorkload(a)}
          canOperate={detailCaps.operateWorkloads}
          {...wlDetailApi}
          findRun={ifFn("getRun", wlDetailApi.findRun)}
          loadWorkflowName={ifFn("getWorkflow", wlDetailApi.loadWorkflowName)}
          onReload={() => void loadWorkloadDetail(activeRoute.workloadId, true)}
          followLogs={followWorkloadLogs}
          onOpenRun={inSelectedProject && canOpenRuns ? openRun : undefined}
          onChangeAndResubmit={
            canSubmitTo({ orgId: explainOrg, projectId: explainProject })
              ? (wl) => openSubmit({ scope: { orgId: wl.org, projectId: wl.project }, startFrom: wl.resubmit })
              : undefined
          }
          onOpenWorkflow={inSelectedProject && canOpenWorkflows ? openWorkflow : undefined}
        />
      );
    }
    const wfNav = {
      onOpenWorkflow: openWorkflow,
      onOpenWorkload: openWorkload,
      onNotify: notify,
      canSubmit: capabilities.submitWorkloads,
      refreshRevision: ui.auxRev,
    };
    const runNav = {
      onOpenRun: canOpenRuns ? openRun : undefined,
      onCompareRuns: canOpenRuns ? openCompare : undefined,
    };
    const serveSubmit = () => openSubmit({ initialTab: "easydel", initialMode: "serve" });
    switch (activeRoute.section) {
      case "runs":
        return "compareIds" in activeRoute ? (
          <RunComparePage
            runIds={activeRoute.compareIds}
            onChangeRunIds={openCompare}
            compareRuns={api.compareRuns}
            loadExperiments={ifFn("listExperiments", api.loadExperiments)}
            loadRuns={api.loadRuns}
            onBack={() => goTo("runs")}
            onOpenRun={openRun}
            refreshRevision={ui.auxRev}
          />
        ) : "runId" in activeRoute ? (
          <RunDetailPage
            key={activeRoute.runId}
            runId={activeRoute.runId}
            tab={activeRoute.tab ?? "charts"}
            onTabChange={(tab) => navigate({ section: "runs", runId: activeRoute.runId, tab })}
            {...api.runDetail}
            onBack={() => goTo("runs")}
            onOpenWorkload={openWorkload}
            currentSubject={authority?.subject}
            canAdminister={canAdmin}
            loadExperiments={ifFn("listExperiments", api.loadExperiments)}
            onUpdateRunSharing={ifFn("updateRunSharing", api.updateRunSharing)}
            onCompareWith={openCompare}
            onOpenExperiment={openExperiment}
            onOpenWorkflow={canOpenWorkflows ? openWorkflow : undefined}
            loadNotes={ifFn("listNotes", api.notes.loadNotes)}
            onCreateNote={ifFn("createNote", api.notes.onCreateNote)}
            onDeleteNote={ifFn("deleteNote", api.notes.onDeleteNote)}
            onNotify={notify}
            refreshRevision={ui.auxRev}
          />
        ) : (
          <RunsPage
            loadRuns={api.loadRuns}
            loadRunsUpTo={api.loadRunsUpTo}
            projectId={fleetProject}
            onOpenRun={openRun}
            onCompareRuns={openCompare}
            onOpenExperiment={openExperiment}
            currentSubject={authority?.subject}
            refreshRevision={ui.auxRev}
          />
        );
      case "experiments":
        return "experimentId" in activeRoute ? (
          <ExperimentDetailPage
            key={activeRoute.experimentId}
            experimentId={activeRoute.experimentId}
            loadLeaderboard={api.loadLeaderboard}
            onUpdateExperiment={api.updateExperiment}
            onDeleteExperiment={api.deleteExperiment}
            {...api.notes}
            onBack={() => goTo("experiments")}
            onOpenRun={openRun}
            onCompareRuns={openCompare}
            currentSubject={authority?.subject}
            canAdminister={canAdmin}
            onNotify={notify}
            refreshRevision={ui.auxRev}
          />
        ) : (
          <ExperimentsPage
            loadExperiments={api.loadExperiments}
            loadFeed={ifFn("getCollaborationFeed", api.loadFeed)}
            loadLeaderboard={ifFn("getExperimentLeaderboard", api.loadLeaderboard)}
            onCreateExperiment={api.createExperiment}
            onOpenExperiment={openExperiment}
            onOpenRun={openRun}
            refreshRevision={ui.auxRev}
          />
        );
      case "research":
        return "planId" in activeRoute ? (
          <ResearchPlanPage
            key={JSON.stringify([authority?.subject, scopeIdentity, activeRoute.planId])}
            planId={activeRoute.planId}
            loadPlan={api.loadResearchPlan}
            project={canRead ? { org_id: fleetScope.orgId, project_id: fleetScope.projectId } : undefined}
            loadRuns={ifFn("listRuns", api.loadResearchRuns, canOpenRuns)}
            loadEvaluations={ifFn(
              "listEvaluations",
              api.loadEvaluations,
              canOpenRuns && sectionAvailability.evaluations !== false,
            )}
            {...runNav}
            onOpenEvaluation={ifFn(
              "getEvaluation",
              (evaluationId: string) => navigate({ section: "evaluations", evaluationId }),
              sectionAvailability.evaluations !== false,
            )}
            onBack={() => goTo("research")}
            onOpenWorkload={openWorkload}
            approve={api.approveResearchPlan}
            stop={api.stopResearchPlan}
            currentSubject={authority?.subject}
            canAdminister={capabilities.manageFleet}
            refreshRevision={ui.auxRev}
          />
        ) : (
          <ResearchPage
            loadPlans={api.loadResearchPlans}
            onPlanWithAssistant={dock.open ? undefined : () => dock.setOpen(true)}
            assistantConfigured={assistantConfigured}
            onSetUpProvider={capabilities.manageFleet ? openProviderSettings : undefined}
            onOpenPlan={(planId) => navigate({ section: "research", planId })}
            refreshRevision={ui.auxRev}
          />
        );
      case "workflows":
        return "workflowId" in activeRoute ? (
          <WorkflowDetailPage
            key={activeRoute.workflowId}
            workflowId={activeRoute.workflowId}
            tab={activeRoute.tab ?? "graph"}
            initialDiffQuery={activeRoute.diffQuery}
            onTabChange={(tab, diffQuery) =>
              navigate({
                section: "workflows",
                workflowId: activeRoute.workflowId,
                tab,
                ...(diffQuery ? { diffQuery } : {}),
              })
            }
            {...api.wfDetail}
            {...wfNav}
            {...runNav}
            onBack={() => goTo("workflows")}
            onEditInGraph={editWorkflow}
          />
        ) : (
          <WorkflowsPage
            {...api.wfCommon}
            {...wfNav}
            onForkWorkflow={api.forkWorkflow}
            onDeleteWorkflow={api.wfDetail.onDeleteWorkflow}
            onPatchWorkflow={api.wfDetail.onPatchWorkflow}
            onCreateWorkflow={() => openSubmit({ initialTab: "easydel" })}
            onEditWorkflow={editWorkflow}
          />
        );
      case "inference":
        return "deploymentId" in activeRoute ? (
          <InferenceDetailPage
            key={activeRoute.deploymentId}
            deploymentId={activeRoute.deploymentId}
            {...api.infDetail}
            approvalAccess={
              approvalIdentity &&
              ifFn("approveInferenceLifecycle", { ...approvalIdentity, approve: api.approveInferenceLifecycle })
            }
            onBack={() => goTo("inference")}
            onOpenWorkload={openWorkload}
            onNotify={notify}
          />
        ) : (
          <InferencePage
            workloads={data.workloads}
            {...api.wfCommon}
            {...wfNav}
            onCreateServeWorkflow={serveSubmit}
            onEditWorkflow={editWorkflow}
            onAttachEvals={(target) => {
              // Live addresses and model names belong only to this visit, never browser history.
              patchUi({ evalTarget: target.endpointUrl ? target : null });
              navigate({ section: "evaluations", inferenceWorkflowId: target.inferenceWorkflowId });
            }}
            loadInferenceDeployments={api.loadInferenceDeployments}
            onCreateInferenceDeployment={api.createInferenceDeployment}
            approvalAccess={
              approvalIdentity &&
              ifFn("approveInferenceDeployment", { ...approvalIdentity, approve: api.approveInferenceDeployment })
            }
            onOpenInferenceDeployment={(deploymentId) => navigate({ section: "inference", deploymentId })}
          />
        );
      case "evaluations":
        return (
          <EvaluationsPage
            key={JSON.stringify([authority?.subject, activeRoute])}
            initialEvaluationId={"evaluationId" in activeRoute ? activeRoute.evaluationId : undefined}
            initialInferenceWorkflowId={
              "inferenceWorkflowId" in activeRoute ? activeRoute.inferenceWorkflowId : undefined
            }
            initialEndpointUrl={ui.evalTarget?.endpointUrl}
            initialServedModel={ui.evalTarget?.servedModel}
            loadCatalog={api.loadCatalog}
            loadWorkflows={api.wfCommon.loadWorkflows}
            loadWorkflowDetail={api.wfCommon.loadWorkflowDetail}
            loadEvaluations={api.loadEvaluations}
            loadEvaluation={api.loadEvaluation}
            loadShapes={api.wfCommon.loadShapes}
            loadExperiments={ifFn("listExperiments", api.loadExperiments)}
            onPreviewEvaluation={api.previewEvaluation}
            onKickoffEvaluation={api.kickoffEvaluation}
            onCreateServeWorkflow={serveSubmit}
            {...wfNav}
            {...runNav}
          />
        );
      case "workloads":
        return (
          <WorkloadsPage
            workloads={data.workloads}
            onOpenWorkload={openWorkload}
            onSubmit={() => openSubmit()}
            canSubmit={capabilities.submitWorkloads}
          />
        );
      case "fleet":
        return (
          <FleetPage
            cells={data.cells}
            leases={data.leases}
            onRefresh={refreshFleet}
            loadWarmth={api.loadWarmth}
            loadBilling={api.loadBilling}
            loadLaunchLatency={api.loadLaunchLatency}
            loadFleetLeases={ifFn("listFleetLeases", api.loadFleetLeases, capabilities.manageFleet)}
            onOpenWorkload={openWorkload}
            onDrainCell={fleetOp((id: string) => (s) => client.drainCell(id, s))}
            onDeleteCell={fleetOp((id: string, opts?: { force?: boolean }) => (s) => client.deleteCell(id, s, opts))}
            onStopFleet={fleetOp((n: string) => (s) => client.disableFleet(n, s))}
            attachmentClient={attachmentClient}
            initScriptClient={capabilities.manageFleet ? client : undefined}
            loadPools={api.loadPools}
            refreshRevision={ui.auxRev}
          />
        );
      case "capacity":
        return (
          <CapacityPage
            loadQuota={api.loadQuota}
            listDiscoveredTpus={attachmentClient?.listDiscoveredTpus}
            cells={data.cells}
            loadCapacityEvents={capabilities.manageFleet ? api.loadCapacityEvents : undefined}
            onNotify={notify}
          />
        );
      case "billing":
        return <BillingPage loadBilling={api.loadBilling} loadUsage={api.loadUsage} refreshRevision={ui.auxRev} />;
      case "budgets":
        return (
          <BudgetsPage
            budgets={data.budgets}
            policies={data.policies}
            onPolicyToggle={updatePolicy}
            onCrossRegionPolicyChange={(p, crossRegionTransferPolicy) => updatePolicy(p, { crossRegionTransferPolicy })}
            onPolicyUpdate={updatePolicy}
            onSaveBudget={saveBudget}
            orgId={fleetOrg}
            projectId={fleetProject}
            canManageProject={capabilities.manageProject}
          />
        );
      case "audit":
        return (
          <AuditPage events={data.auditEvents} onAction={notify} onOpenWorkload={openWorkload} onNavigate={goTo} />
        );
      case "team":
        return (
          <TeamPage
            client={client}
            canAdminister={capabilities.manageFleet}
            defaultOrg={fleetOrg}
            defaultProject={fleetProject}
            tab={"teamTab" in activeRoute ? activeRoute.teamTab : undefined}
            onTabChange={(teamTab) => navigate({ section: "team", teamTab })}
            loadReservationChoices={
              client.reservations && ((sig) => withAuthorityRefresh(() => client.reservations.choices(fleetScope, sig)))
            }
            onNotify={notify}
          />
        );
      case "settings":
        return (
          <SettingsPage
            client={client}
            section={"settingsSection" in activeRoute ? activeRoute.settingsSection : undefined}
            onSectionChange={(settingsSection) => navigate({ section: "settings", settingsSection })}
            capacityAccess={
              Oidc.isTeamSession() &&
              authority?.subject &&
              selectedScope &&
              !client.forceDemo &&
              identity?.mode !== "demo"
                ? {
                    client,
                    subject: authority.subject,
                    authorityKey: authFingerprint(authority),
                    guard: withAuthorityRefresh,
                  }
                : undefined
            }
            watchAccess={watchAccess(fleetOrg, fleetProject)}
            onOpenWorkload={openWorkload}
            teamMode={Oidc.isTeamMode()}
            canManageFleet={capabilities.manageFleet}
            canManageProject={capabilities.manageProject}
            defaultOrg={fleetOrg}
            defaultProject={fleetProject}
            onProvidersChanged={bumpProviders}
            onNotify={notify}
          />
        );
      default:
        return (
          <OverviewPage
            overview={data.overview}
            workloads={data.workloads}
            cells={data.access.fleetInventory ? data.cells : undefined}
            leases={data.leases}
            auditEvents={data.auditEvents}
            loadGovernanceSummary={ifFn("getGovernanceSummary", api.loadGovernanceSummary, capabilities.manageFleet)}
            refreshRevision={ui.auxRev}
            onOpenWorkload={openWorkload}
            onShowWorkloads={() => goTo("workloads")}
            onShowFleet={sectionAvailability.fleet ? () => goTo("fleet") : undefined}
            onShowBudgets={sectionAvailability.budgets === false ? undefined : () => goTo("budgets")}
            onShowAudit={sectionAvailability.audit === false ? undefined : () => goTo("audit")}
            fleetAvailable={data.access.fleetInventory}
          />
        );
    }
  };

  const assistantElement =
    ui.assistantMounted || dock.open ? (
      <Suspense
        fallback={
          dock.open ? (
            <aside
              className="assistant-dock"
              role="complementary"
              aria-label="Assistant panel"
              style={{ width: dock.width }}
            >
              <U.LoadingState label="Loading assistant" />
            </aside>
          ) : null
        }
      >
        <AssistantDock
          key={scopeIdentity}
          client={client}
          open={dock.open}
          width={dock.width}
          onWidthChange={dock.setWidth}
          onClose={() => dock.setOpen(false)}
          canAdminister={capabilities.manageFleet}
          teamMode={Oidc.isTeamMode()}
          onOpenSettings={sectionAvailability.settings ? openProviderSettings : undefined}
          onOpenWorkload={openWorkload}
          providersRevision={ui.providersRev}
          currentSubject={authority?.subject}
        />
      </Suspense>
    ) : null;

  return (
    <>
      <Shell
        route={activeRoute}
        mobileNavigationOpen={ui.mobileNavOpen}
        onMobileNavigationChange={(mobileNavOpen) => patchUi({ mobileNavOpen })}
        onNavigate={goTo}
        onSubmit={() => openSubmit()}
        onRefresh={() => void refreshDashboard(desiredScopeRef.current)}
        counts={
          data
            ? {
                workloads: recentFailures(data.workloads).length,
                fleet: data.access.fleetInventory ? data.cells.filter(cellFailed).length : undefined,
                budgets: data.budgets.filter((b) => b.spent > b.limit).length,
              }
            : undefined
        }
        sectionAvailability={sectionAvailability}
        health={data?.health}
        fault={ui.planeFault ?? undefined}
        live={canRead ? live : undefined}
        identity={identity}
        scopes={selectableScopes(authority?.scopes ?? [], selectedScope)}
        selectedScope={selectedScope ?? undefined}
        onScopeChange={selectScope}
        onLogout={identity?.mode === "development" && !Oidc.isTeamSession() ? undefined : () => void Oidc.logout()}
        assistantOpen={dock.open}
        assistantWidth={dock.width}
        onToggleAssistant={dock.toggle}
        assistantDock={assistantElement}
      >
        <Fragment key={scopeIdentity}>
          {ui.refreshWarning && (
            <ErrorCard
              compact
              tone="warning"
              role="status"
              title="Live refresh delayed"
              summary={ui.refreshWarning}
              error={ui.refreshWarning}
              className="app-refresh-warning"
              actions={[{ label: "Retry", onClick: () => void refreshDashboard(desiredScopeRef.current) }]}
              onDismiss={() => patchUi({ refreshWarning: null })}
              onCopied={notify}
            />
          )}
          {ui.submissionAck && (
            <div className="submission-acknowledgement" role="status" aria-live="polite">
              {U.ico(CheckCircle2, 18)}
              <span>
                <strong>Workload submitted</strong>
                {ui.submissionAck.name} ({ui.submissionAck.id}) was accepted for {ui.submissionAck.orgId}/
                {ui.submissionAck.projectId}. This role cannot read workload detail.
              </span>
              {U.btn(null, () => patchUi({ submissionAck: null }), {
                v: "i",
                cls: "icon-button-small",
                icon: X,
                size: 15,
                aria: "Dismiss submission acknowledgement",
              })}
            </div>
          )}
          <ErrorBoundary
            resetKey={`${scopeIdentity}:${JSON.stringify(activeRoute)}`}
            onGoHome={() => goTo("overview")}
            onReload={() => void refreshDashboard(desiredScopeRef.current)}
          >
            <Suspense fallback={<U.LoadingState />}>{renderRouteContent()}</Suspense>
          </ErrorBoundary>
        </Fragment>
      </Shell>
      {ui.submit &&
        canSubmitTo(ui.submit.scope) &&
        selectedScope &&
        scopeKey(selectedScope) === scopeKey(ui.submit.openedIn) && (
          <SubmitWorkloadModalCore
            key={`${scopeKey(ui.submit.scope)}:${ui.submit.id}`}
            StudioComponent={EasyDeLSubmitStudio}
            open
            project={ui.submit.scope.projectId}
            shapes={ui.shapes.shapes}
            loadingShapes={ui.shapes.loading}
            shapesError={ui.shapes.error}
            loadAvailability={ifFn("getCapacityAvailability", (sig: AbortSignal) =>
              client.getCapacityAvailability(ui.submit!.scope, sig),
            )}
            onClose={() => closeSubmit(ui.submit!.id)}
            onSubmit={(input) => submitWorkload(input, ui.submit!)}
            // The studio saves and launches in the selected project, so it is only offered there.
            easydelBridge={scopeKey(ui.submit.scope) === scopeKey(ui.submit.openedIn) ? api.easydelBridge : undefined}
            initialTab={ui.submit.initialTab}
            initialMode={ui.submit.initialMode}
            editingWorkflow={ui.submit.editingWorkflow}
            startFrom={ui.submit.startFrom}
            onWorkflowSaved={(saved, launched) => {
              patchUi((p) => ({ auxRev: p.auxRev + 1 }));
              notify(
                launched
                  ? `Saved & launched ${saved.name} (v${saved.latest_version})`
                  : `Saved workflow ${saved.name} (v${saved.latest_version})`,
              );
              if (launched) openWorkload(launched.id);
              else openWorkflow(saved.id);
            }}
          />
        )}
      {ui.toast && (
        <div className={`toast ${ui.toast.error ? "toast-error" : ""}`} role={ui.toast.error ? "alert" : "status"}>
          {U.ico(ui.toast.error ? AlertTriangle : CheckCircle2, 17)}
          <span>{ui.toast.message}</span>
          {U.btn(null, () => patchUi({ toast: null }), {
            v: "i",
            cls: "icon-button-small",
            icon: X,
            size: 15,
            aria: "Dismiss notification",
            title: "Dismiss",
          })}
        </div>
      )}
    </>
  );
}
