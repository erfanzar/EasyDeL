// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, CheckCircle2, X } from "lucide-react";
import {
  Fragment,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";

import { ApiError, apiClient, computeOverview, type EyvanApiClient } from "./api/client";
import {
  NO_AUTH_CAPABILITIES,
  capabilitiesForPermissions,
  configuredScope,
  currentIdentity,
  isOidcConfigured,
  isTeamMode,
  isTeamSession,
  localAttachmentsAvailable,
  logout,
  type AuthCapabilities,
  type AuthIdentity,
  type AuthScope,
} from "./auth/oidc";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ErrorCard } from "./components/ErrorCard";
import { ErrorState, LoadingState } from "./components/PageState";
import { Shell } from "./components/Shell";
import {
  SubmitWorkloadModalCore,
  type EasyDeLSubmitBridge,
  type EditingWorkflowContext,
} from "./components/SubmitWorkloadModalCore";
import { useAssistantDockState } from "./components/assistantDockState";
import { crossRegionPolicyLabel } from "./lib/crossRegionPolicy";
import { useLiveRefresh } from "./lib/useLiveRefresh";
import { useVisibilityPolling } from "./lib/useVisibilityPolling";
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
const WorkflowDetailPage = lazyPage(() => import("./pages/WorkflowDetailPage"), "WorkflowDetailPage");
const WorkflowsPage = lazyPage(() => import("./pages/WorkflowsPage"), "WorkflowsPage");
const WorkloadDetailPage = lazyPage(() => import("./pages/WorkloadDetailPage"), "WorkloadDetailPage");
const WorkloadsPage = lazyPage(() => import("./pages/WorkloadsPage"), "WorkloadsPage");

const REFRESH_INTERVAL_MS = 30_000;
const ACTIVE_WL_STATES = new Set(["running", "checkpointing", "provisioning", "preempting"]);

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
interface DashboardLoadAuthority {
  canRead: boolean;
  canManageFleet: boolean;
}
const FULL_DASHBOARD_AUTHORITY: DashboardLoadAuthority = { canRead: true, canManageFleet: true };

/** Load one coherent dashboard snapshot without issuing known-forbidden reads. */
export async function loadDashboardData(
  client: DashboardClient = apiClient,
  authority: DashboardLoadAuthority = FULL_DASHBOARD_AUTHORITY,
  scope: AuthScope = configuredScope(),
  signal?: AbortSignal,
): Promise<T.DashboardData> {
  const s = { orgId: scope.orgId, projectId: scope.projectId };
  const healthPromise = client.getHealth(signal);
  if (!authority.canRead) {
    const health = await healthPromise;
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
    healthPromise,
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
    if (!l.cell || !l.workloadId) continue;
    if (l.state === "active" || l.state === "revoking" || l.state === "activating" || !activeCell.has(l.workloadId)) {
      activeCell.set(l.workloadId, l.cell);
    }
  }
  const enriched = workloads.map((w) => {
    const cell = !w.cell && ACTIVE_WL_STATES.has(w.status) ? activeCell.get(w.id) : undefined;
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
const scopeKey = (s: AuthScope) => JSON.stringify([s.orgId, s.projectId]);
const scopeSnap = (s: AuthScope): AuthScope => ({ orgId: s.orgId, projectId: s.projectId });

function readSavedScope(): AuthScope | undefined {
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
function saveSelectedScope(scope: AuthScope): void {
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
  preferred: AuthScope,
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
const capsFor = (a: T.SessionAuthority | null, orgId: string, projectId: string): AuthCapabilities =>
  capabilitiesForPermissions(permsFor(a, orgId, projectId), findScope(a, orgId, projectId)?.acceptsNewWork ?? false);
const hasAnyRead = (a: T.SessionAuthority | null) =>
  Boolean(a?.globalPermissions.includes("read") || a?.scopes.some((s) => s.permissions.includes("read")));
const authFingerprint = (a: T.SessionAuthority) =>
  JSON.stringify({
    g: a.globalPermissions,
    s: a.scopes.map((s) => [scopeKey(s), s.permissions, s.acceptsNewWork, s.enabled]),
  });

interface AppSnapshot {
  authority: T.SessionAuthority | null;
  selectedScope: T.EffectiveProjectScope | null;
  data: T.DashboardData | null;
}
interface SubmissionAck {
  id: string;
  name: string;
  orgId: string;
  projectId: string;
}
interface DetailFailure {
  workloadId: string;
  error: Error;
}
interface SubmitInteraction {
  id: number;
  scope: AuthScope;
  epoch: number;
  initialTab?: "command" | "easydel";
  initialMode?: T.EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
}
export interface AppProps {
  client?: EyvanApiClient;
  identityProvider?: () => AuthIdentity | undefined;
}

export default function App({ client = apiClient, identityProvider = currentIdentity }: AppProps) {
  const [route, setRoute] = useState<Route>(() => parseRoute());
  const [snapshot, setSnapshot] = useState<AppSnapshot>({ authority: null, selectedScope: null, data: null });
  const [auxRev, setAuxRev] = useState(0);
  const [selectedWorkload, setSelectedWorkload] = useState<T.WorkloadDetail | null>(null);
  const [detailAuthority, setDetailAuthority] = useState<T.SessionAuthority | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detailFailure, setDetailFailure] = useState<DetailFailure | null>(null);
  const [submitInteraction, setSubmitInteraction] = useState<SubmitInteraction | null>(null);
  const [shapesState, setShapesState] = useState<{
    shapes: T.AvailableShape[];
    loading: boolean;
    error: string | null;
  }>({
    shapes: [],
    loading: false,
    error: null,
  });
  const [submissionAck, setSubmissionAck] = useState<SubmissionAck | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [toast, setToast] = useState<{ message: string; error?: boolean } | null>(null);
  const [refreshWarning, setRefreshWarning] = useState<string | null>(null);
  const dock = useAssistantDockState();
  const [assistantMounted, setAssistantMounted] = useState(() => dock.open);
  const [providersRev, setProvidersRev] = useState(0);
  const bumpProviders = useCallback(() => setProvidersRev((v) => v + 1), []);

  useEffect(() => {
    if (dock.open && !assistantMounted) setAssistantMounted(true);
  }, [assistantMounted, dock.open]);

  useEffect(() => {
    if (route.section !== "assistant") return;
    dock.setOpen(true);
    navigate({ section: "overview" });
  }, [dock.setOpen, route.section]);

  const mountedRef = useRef(false);
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const desiredScopeRef = useRef<AuthScope>(readSavedScope() ?? configuredScope());
  const dashReqRef = useRef(0);
  const dashAbortRef = useRef<AbortController | null>(null);
  const detailReqRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);
  const scopeEpochRef = useRef(0);
  const scopeOpAbortRef = useRef<AbortController>(new AbortController());
  const detailRouteIdRef = useRef<string | undefined>(undefined);
  const detailFailureRef = useRef<DetailFailure | null>(detailFailure);
  detailFailureRef.current = detailFailure;
  const submitRef = useRef<SubmitInteraction | null>(submitInteraction);
  submitRef.current = submitInteraction;
  const submitSeqRef = useRef(0);

  const setSnap = useCallback((next: AppSnapshot) => {
    snapshotRef.current = next;
    setSnapshot(next);
  }, []);

  const patchData = useCallback((fn: (d: T.DashboardData) => T.DashboardData) => {
    setSnapshot((cur) => {
      const next = cur.data ? { ...cur, data: fn(cur.data) } : cur;
      snapshotRef.current = next;
      return next;
    });
  }, []);

  const setDetailFail = useCallback((failure: DetailFailure | null) => {
    detailFailureRef.current = failure;
    setDetailFailure(failure);
  }, []);

  const closeSubmit = useCallback((id?: number) => {
    if (id !== undefined && submitRef.current?.id !== id) return;
    submitRef.current = null;
    setSubmitInteraction(null);
  }, []);

  const invalidateScopeOps = useCallback(() => {
    scopeEpochRef.current += 1;
    scopeOpAbortRef.current.abort();
    scopeOpAbortRef.current = new AbortController();
    detailAbortRef.current?.abort();
    detailReqRef.current += 1;
  }, []);

  const resetTransient = useCallback(
    (keepFail: DetailFailure | null = null) => {
      setSelectedWorkload(null);
      setDetailAuthority(null);
      setLoadingDetail(false);
      setDetailFail(keepFail);
      closeSubmit();
      setSubmissionAck(null);
      setMobileNavOpen(false);
      setToast(null);
    },
    [closeSubmit, setDetailFail],
  );

  const fenceAuthority = useCallback(
    (keepFail: DetailFailure | null = null) => {
      invalidateScopeOps();
      setSnap({ authority: null, selectedScope: null, data: null });
      resetTransient(keepFail);
      setRefreshWarning(null);
      setError(null);
    },
    [invalidateScopeOps, resetTransient, setSnap],
  );

  const refreshDashboard = useCallback(
    async (preferred: AuthScope = desiredScopeRef.current, background = false): Promise<boolean> => {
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
            resetTransient(null);
            setError("This identity has no effective Eyvan project scope");
            setRefreshWarning(null);
            return false;
          }
          const perms = permsFor(session, selected.orgId, selected.projectId);
          const caps = capsFor(session, selected.orgId, selected.projectId);
          const prev = snapshotRef.current;
          const scopeChanged = !prev.selectedScope || scopeKey(prev.selectedScope) !== scopeKey(selected);
          const authChanged = !prev.authority || authFingerprint(prev.authority) !== authFingerprint(session);
          if (scopeChanged || authChanged) {
            const pf = detailFailureRef.current;
            invalidateScopeOps();
            resetTransient(pf && pf.workloadId === detailRouteIdRef.current ? pf : null);
            let retained = !scopeChanged && perms.includes("read") ? prev.data : null;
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
            setRefreshWarning(retained ? "Refreshing dashboard data; showing the last successful snapshot." : null);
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
            const forbidden = err instanceof ApiError && err.status === 403;
            if (forbidden) {
              saw403 = true;
              fenceAuthority();
            }
            if (!forbidden || attempt === 1) throw err;
          }
        }
        if (!session || !selected || !data || !current()) return false;
        desiredScopeRef.current = scopeSnap(selected);
        setSnap({ authority: session, selectedScope: selected, data });
        setAuxRev((r) => r + 1);
        setError(null);
        setRefreshWarning(null);
        return true;
      } catch (err) {
        if (!current()) return false;
        const msg = err instanceof Error ? err.message : "Unexpected dashboard error";
        const authFail = saw403 || (err instanceof ApiError && err.status === 403);
        if (authFail) fenceAuthority();
        if (background && snapshotRef.current.data && !authFail) {
          setRefreshWarning(`Live refresh failed; showing the last successful snapshot. ${msg}`);
        } else {
          setError(msg);
          setRefreshWarning(null);
        }
        return false;
      }
    },
    [client, fenceAuthority, invalidateScopeOps, resetTransient, setSnap],
  );

  const refreshAfter403 = useCallback(
    async (err: unknown, relevant = true) => {
      if (relevant && err instanceof ApiError && err.status === 403) {
        fenceAuthority();
        await refreshDashboard(desiredScopeRef.current, false);
      }
    },
    [fenceAuthority, refreshDashboard],
  );

  const withAuthorityRefresh = useCallback(
    async <R,>(req: () => Promise<R>): Promise<R> => {
      const epoch = scopeEpochRef.current;
      const sel = snapshotRef.current.selectedScope;
      const reqScope = sel ? scopeSnap(sel) : null;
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
        setLoadingDetail(true);
        setDetailFail(null);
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
        setDetailAuthority(resAuth);
        setSelectedWorkload(wl);
        setDetailFail(null);
      } catch (err) {
        if (!current()) return;
        const failure: DetailFailure = {
          workloadId: id,
          error: err instanceof Error ? err : new Error("Unable to load workload"),
        };
        if (err instanceof ApiError && err.status === 403) {
          fenceAuthority(failure);
          await refreshDashboard(reqScope, false);
        } else if (!background) {
          setDetailFail(failure);
        }
      } finally {
        if (current() && !background) setLoadingDetail(false);
      }
    },
    [client, fenceAuthority, refreshDashboard, setDetailFail],
  );

  const refreshDetailAuto = useCallback(() => {
    const id = detailRouteIdRef.current;
    if (id && detailFailureRef.current?.workloadId !== id) void loadWorkloadDetail(id, true);
  }, [loadWorkloadDetail]);

  useEffect(() => {
    mountedRef.current = true;
    void refreshDashboard(readSavedScope() ?? configuredScope());
    const onHash = () => setRoute(parseRoute());
    globalThis.addEventListener("hashchange", onHash);
    return () => {
      mountedRef.current = false;
      dashAbortRef.current?.abort();
      detailAbortRef.current?.abort();
      scopeOpAbortRef.current.abort();
      globalThis.removeEventListener("hashchange", onHash);
    };
  }, [refreshDashboard]);

  const { authority, selectedScope, data } = snapshot;
  const canRead = selectedScope
    ? permsFor(authority, selectedScope.orgId, selectedScope.projectId).includes("read")
    : false;
  const capabilities = selectedScope
    ? capsFor(authority, selectedScope.orgId, selectedScope.projectId)
    : NO_AUTH_CAPABILITIES;

  useVisibilityPolling(
    () => void refreshDashboard(desiredScopeRef.current, true),
    REFRESH_INTERVAL_MS,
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
    settings: isTeamMode() || capabilities.manageFleet,
    assistant: false,
  };
  const routed = accessibleRoute(route, sectionAvailability);
  const activeRoute: Route =
    "workloadId" in routed && !hasAnyRead(authority) && detailFailure?.workloadId !== routed.workloadId
      ? { section: "workloads" }
      : routed;
  const routeDetailId = "workloadId" in route ? route.workloadId : undefined;
  const detailRouteId = "workloadId" in activeRoute ? activeRoute.workloadId : undefined;
  detailRouteIdRef.current = routeDetailId;
  const scopeIdentity = selectedScope ? scopeKey(selectedScope) : "authority-pending";

  useEffect(() => {
    if (!detailRouteId || error) {
      detailAbortRef.current?.abort();
      detailReqRef.current += 1;
      setLoadingDetail(false);
      setSelectedWorkload(null);
      setDetailAuthority(null);
      if (!routeDetailId || detailFailureRef.current?.workloadId !== routeDetailId) setDetailFail(null);
      return;
    }
    if (detailFailureRef.current?.workloadId === detailRouteId) return setLoadingDetail(false);
    if (selectedWorkload?.id !== detailRouteId) void loadWorkloadDetail(detailRouteId);
  }, [
    detailFailure,
    detailRouteId,
    error,
    loadWorkloadDetail,
    routeDetailId,
    scopeIdentity,
    selectedWorkload?.id,
    setDetailFail,
  ]);

  useVisibilityPolling(
    refreshDetailAuto,
    REFRESH_INTERVAL_MS,
    detailRouteId !== undefined && error === null && hasAnyRead(authority),
  );

  useEffect(() => {
    if (!toast) return;
    const t = globalThis.setTimeout(() => setToast(null), 3200);
    return () => globalThis.clearTimeout(t);
  }, [toast]);

  const notify = useCallback((message: string) => setToast({ message }), []);
  const goTo = (section: Section) => navigate({ section });
  const openWorkload = (id: string) => navigate({ section: "workloads", workloadId: id });
  const openWorkflow = (id: string) => navigate({ section: "workflows", workflowId: id });
  const openRun = (runId: string) => navigate({ section: "runs", runId });
  const openCompare = (compareIds: string[]) => navigate({ section: "runs", compareIds });
  const openExperiment = (experimentId: string) => navigate({ section: "experiments", experimentId });

  const openSubmit = (opts?: {
    initialTab?: "command" | "easydel";
    initialMode?: T.EasyDeLWorkflowMode;
    editingWorkflow?: EditingWorkflowContext | null;
  }) => {
    const cur = snapshotRef.current;
    if (!cur.selectedScope) return;
    const s = scopeSnap(cur.selectedScope);
    if (!capsFor(cur.authority, s.orgId, s.projectId).submitWorkloads) return;
    const interaction: SubmitInteraction = {
      id: ++submitSeqRef.current,
      scope: s,
      epoch: scopeEpochRef.current,
      initialTab: opts?.initialTab ?? "command",
      initialMode: opts?.initialMode,
      editingWorkflow: opts?.editingWorkflow ?? null,
    };
    submitRef.current = interaction;
    setSubmitInteraction(interaction);
    setShapesState({ shapes: [], loading: true, error: null });
    withAuthorityRefresh(() => client.listAvailableShapes(s, scopeOpAbortRef.current.signal))
      .then(
        (shapes) => submitRef.current?.id === interaction.id && setShapesState({ shapes, loading: false, error: null }),
      )
      .catch((err: unknown) => {
        if (submitRef.current?.id !== interaction.id) return;
        setShapesState({
          shapes: [],
          loading: false,
          error: err instanceof Error ? err.message : "Unable to read what this scope can run on",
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
    resetTransient(null);
    setRefreshWarning(null);
    setError(null);
    navigate({ section: "overview" });
    void refreshDashboard(s);
  };

  const mutationCurrent = (epoch: number, scope: AuthScope) =>
    mountedRef.current &&
    scopeEpochRef.current === epoch &&
    snapshotRef.current.selectedScope !== null &&
    scopeKey(snapshotRef.current.selectedScope) === scopeKey(scope);

  const fleetScope = selectedScope ? scopeSnap(selectedScope) : configuredScope();
  const { orgId: fleetOrg, projectId: fleetProject } = fleetScope;

  const submitWorkload = async (input: T.SubmitWorkloadInput, interaction: SubmitInteraction) => {
    const cur = snapshotRef.current;
    const s = scopeSnap(interaction.scope);
    if (
      submitRef.current?.id !== interaction.id ||
      interaction.epoch !== scopeEpochRef.current ||
      !cur.selectedScope ||
      scopeKey(cur.selectedScope) !== scopeKey(s)
    ) {
      throw new ApiError("The project scope changed; reopen the submission form", 409);
    }
    if (!capsFor(cur.authority, s.orgId, s.projectId).submitWorkloads) {
      throw new ApiError("This scope does not accept workload submissions", 403);
    }
    try {
      const wl = await client.submitWorkload(input, s, scopeOpAbortRef.current.signal);
      if (!mutationCurrent(interaction.epoch, s)) return wl;
      if (permsFor(cur.authority, s.orgId, s.projectId).includes("read")) {
        patchData((d) => ({ ...d, workloads: [wl, ...d.workloads.filter((i) => i.id !== wl.id)] }));
        setSelectedWorkload(wl);
        setDetailAuthority(cur.authority);
        setSubmissionAck(null);
        openWorkload(wl.id);
      } else {
        setSubmissionAck({ id: wl.id, name: wl.name, orgId: wl.org, projectId: wl.project });
        navigate({ section: "workloads" });
      }
      notify(`${wl.name} submitted to the ${wl.priority} band`);
      return wl;
    } catch (err) {
      await refreshAfter403(err, mutationCurrent(interaction.epoch, s));
      throw err;
    }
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
    run: (s: AuthScope, sig: AbortSignal) => Promise<R>,
    onOk: (r: R) => void,
  ): Promise<R> => {
    const cur = snapshotRef.current;
    if (!cur.selectedScope) throw new ApiError("No project scope is selected");
    const s = scopeSnap(cur.selectedScope);
    if (!capsFor(cur.authority, s.orgId, s.projectId).manageProject) throw new ApiError("This scope is read-only", 403);
    const epoch = scopeEpochRef.current;
    try {
      const res = await run(s, scopeOpAbortRef.current.signal);
      if (mutationCurrent(epoch, s)) onOk(res);
      return res;
    } catch (err) {
      await refreshAfter403(err, mutationCurrent(epoch, s));
      throw err;
    }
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
    const wl = selectedWorkload;
    if (!wl) return;
    const s = { orgId: wl.org, projectId: wl.project };
    const selSnap = snapshotRef.current.selectedScope ? scopeSnap(snapshotRef.current.selectedScope) : s;
    if (!capsFor(detailAuthority, s.orgId, s.projectId).operateWorkloads) return;
    const epoch = scopeEpochRef.current;
    try {
      const updated = await client.workloadAction(wl.id, action, s, scopeOpAbortRef.current.signal);
      if (!mutationCurrent(epoch, selSnap)) return;
      if (detailRouteIdRef.current === wl.id) setSelectedWorkload(updated);
      if (scopeKey(s) === scopeKey(selSnap)) {
        patchData((d) => ({ ...d, workloads: d.workloads.map((i) => (i.id === updated.id ? updated : i)) }));
      }
      if (detailRouteIdRef.current === wl.id) notify(`${action} requested for ${updated.name}`);
    } catch (err) {
      await refreshAfter403(err, mutationCurrent(epoch, selSnap));
      if (mutationCurrent(epoch, selSnap) && detailRouteIdRef.current === wl.id) {
        setToast({ message: err instanceof Error ? err.message : `Unable to ${action} workload`, error: true });
      }
    }
  };

  // Scope-bound, prop-ready API bundles rebuilt only when client, scope, or manageFleet change.
  const api = useMemo(() => {
    const s: AuthScope = { orgId: fleetOrg, projectId: fleetProject };
    const g = withAuthorityRefresh;
    const wfCommon = {
      loadWorkflows: (o: T.WorkflowListOptions, sig: AbortSignal) => g(() => client.listWorkflows(o, s, sig)),
      loadWorkflowDetail: (id: string, sig?: AbortSignal) => g(() => client.getWorkflow(id, s, sig)),
      loadWorkflowRevisions: (id: string, sig?: AbortSignal) => g(() => client.listWorkflowRevisions(id, s, sig)),
      loadWorkflowRevision: (id: string, v: number, sig?: AbortSignal) =>
        g(() => client.getWorkflowRevision(id, v, s, sig)),
      onLaunchWorkflow: (id: string, input: T.WorkflowLaunchRequest) => g(() => client.launchWorkflow(id, input, s)),
      loadShapes: () => g(() => client.listAvailableShapes(s)),
    };
    const notes = {
      loadNotes: (type: "run" | "experiment", id: string, sig: AbortSignal) => client.listNotes(type, id, s, sig),
      onCreateNote: (input: T.CollaborationNoteInput) => client.createNote(input, s),
      onDeleteNote: (id: string) => client.deleteNote(id, s),
    };
    const runDetail = {
      loadRun: (id: string, sig: AbortSignal) => client.getRun(id, s, sig),
      loadSeries: (id: string, o: T.RunSeriesOptions, sig: AbortSignal) => client.getRunSeries(id, o, s, sig),
      loadHistograms: (id: string, o: T.RunHistogramsOptions, sig: AbortSignal) =>
        client.getRunHistograms(id, o, s, sig),
      loadEpisodes: (id: string, o: T.RunEpisodesOptions, sig: AbortSignal) => client.listRunEpisodes(id, o, s, sig),
      loadEpisodeCurve: (id: string, o: T.EpisodeCurveOptions, sig: AbortSignal) =>
        client.getEpisodeCurve(id, o, s, sig),
      loadEpisodeBreakdown: (id: string, o: T.EpisodeBreakdownOptions, sig: AbortSignal) =>
        client.getEpisodeBreakdown(id, o, s, sig),
      loadRollouts: (id: string, o: T.RunRolloutsOptions, sig: AbortSignal) => client.listRunRollouts(id, o, s, sig),
      loadRollout: (id: string, itemId: string, sig: AbortSignal) => client.getRunRollout(id, itemId, s, sig),
      loadCompletions: (id: string, o: T.RunCompletionsOptions, sig: AbortSignal) =>
        client.listRunCompletions(id, o, s, sig),
      loadCompletion: (id: string, itemId: string, sig: AbortSignal) => client.getRunCompletion(id, itemId, s, sig),
      loadCompletionStats: (id: string, o: T.CompletionStatsOptions, sig: AbortSignal) =>
        client.getCompletionStats(id, o, s, sig),
      loadTable: (id: string, o: T.RunTableOptions, sig: AbortSignal) => client.getRunTable(id, o, s, sig),
      loadMedia: (id: string, o: T.RunMediaOptions, sig: AbortSignal) => client.listRunMedia(id, o, s, sig),
      loadBlob: (id: string, digest: string, sig: AbortSignal) => client.fetchRunBlob(id, digest, s, sig),
    };
    const infDetail = {
      loadDetail: (id: string, sig?: AbortSignal) => g(() => client.getInferenceDeployment(id, 50, sig)),
      loadShapes: wfCommon.loadShapes,
      onUpdate: (id: string, p: T.InferenceDeploymentUpdateRequest) => g(() => client.updateInferenceDeployment(id, p)),
      onScale: (id: string, input: T.InferenceDeploymentScaleRequest) =>
        g(() => client.scaleInferenceDeployment(id, input)),
      onPause: (id: string) => g(() => client.pauseInferenceDeployment(id)),
      onResume: (id: string) => g(() => client.resumeInferenceDeployment(id)),
      onDelete: (id: string) => g(() => client.deleteInferenceDeployment(id)),
      onRevealKey: (id: string) => g(() => client.revealInferenceApiKey(id)),
      onRotateKey: (id: string) => g(() => client.rotateInferenceApiKey(id)),
      onDrainReplica: (id: string, replicaId: string, reason?: string) =>
        g(() => client.drainInferenceReplica(id, replicaId, reason)),
    };
    const renderEasyDeL = (input: T.EasyDeLRenderRequest, sig?: AbortSignal) =>
      g(() => client.renderEasyDeLWorkflow(input, s, sig));
    const validateEasyDeL = (input: T.EasyDeLValidateRequest, sig?: AbortSignal) =>
      g(() => client.validateEasyDeLWorkflow(input, s, sig));
    const createWorkflow = (input: T.WorkflowCreateRequest) => g(() => client.createWorkflow(input, s));
    const patchWorkflow = (id: string, p: T.WorkflowPatchRequest) => g(() => client.updateWorkflow(id, p, s));
    return {
      wfCommon,
      notes,
      runDetail,
      infDetail,
      loadUsage: (sig: AbortSignal) => g(() => client.getProjectUsage(s, sig)),
      loadPools: (sig: AbortSignal) => g(() => client.listCapacityPools(s, sig)),
      loadWarmth: (sig: AbortSignal) => g(() => client.getWarmth(s, sig)),
      loadBilling: (sig: AbortSignal) => g(() => client.getBilling(s, sig)),
      loadLaunchLatency: (sig: AbortSignal) => g(() => client.getLaunchLatency(s, sig)),
      loadFleetLeases: (sig: AbortSignal) => g(() => client.listFleetLeases(sig)),
      loadQuota: (sig: AbortSignal, o?: { refresh?: boolean; project?: string }) =>
        g(() => client.getTpuQuota(s, sig, o)),
      loadCapacityEvents: (sig: AbortSignal) => g(() => client.listCapacityEvents(200, sig)),
      loadGovernanceSummary: (sig: AbortSignal) =>
        typeof client.getGovernanceSummary === "function" ? client.getGovernanceSummary(sig) : Promise.resolve(null),
      loadRuns: (sig: AbortSignal) => client.listRuns({}, s, sig),
      loadFeed: (sig: AbortSignal) => client.getCollaborationFeed(30, s, sig),
      compareRuns: (input: T.RunCompareInput, sig: AbortSignal) => client.compareRuns(input, s, sig),
      updateRunSharing: (runId: string, p: T.RunSharingPatch) => client.updateRunSharing(runId, p, s),
      loadExperiments: (sig?: AbortSignal) => client.listExperiments({}, s, sig),
      createExperiment: (input: T.ExperimentCreateInput) => client.createExperiment(input, s),
      updateExperiment: (id: string, p: T.ExperimentUpdatePatch) => client.updateExperiment(id, p, s),
      deleteExperiment: (id: string) => client.deleteExperiment(id, s),
      loadLeaderboard: (id: string, sig: AbortSignal) => client.getExperimentLeaderboard(id, s, sig),
      wfDetail: {
        loadDetail: wfCommon.loadWorkflowDetail,
        loadRevisions: wfCommon.loadWorkflowRevisions,
        loadRevision: wfCommon.loadWorkflowRevision,
        loadLaunches: (id: string, sig: AbortSignal) => g(() => client.listWorkflowLaunches(id, 50, s, sig)),
        loadDiff: (
          id: string,
          o: { from_version?: number; to_version?: number; against?: "fork_parent" },
          sig: AbortSignal,
        ) => g(() => client.diffWorkflow(id, o, s, sig)),
        renderWorkflow: renderEasyDeL,
        onPatchWorkflow: patchWorkflow,
        onDeleteWorkflow: (id: string, hard = false) => g(() => client.deleteWorkflow(id, hard, s)),
        onForkWorkflow: (id: string) => g(() => client.forkWorkflow(id, {}, s)),
        onLaunchWorkflow: wfCommon.onLaunchWorkflow,
        loadShapes: wfCommon.loadShapes,
      },
      forkWorkflow: (id: string) => g(() => client.forkWorkflow(id, {}, s)),
      loadCatalog: (sig?: AbortSignal) => g(() => client.getEasyDeLCatalog(sig)),
      loadEvaluations: (o?: { limit?: number }, sig?: AbortSignal) => g(() => client.listEvaluations(o, s, sig)),
      kickoffEvaluation: (input: T.EvalKickoffRequest) => g(() => client.kickoffEvaluation(input, s)),
      loadResearchPlans: (sig: AbortSignal) => g(() => client.listResearchPlans(undefined, sig)),
      loadResearchPlan: (id: string, sig: AbortSignal) => g(() => client.getResearchPlan(id, sig)),
      approveResearchPlan: (id: string) => g(() => client.approveResearchPlan(id)),
      stopResearchPlan: (id: string) => g(() => client.stopResearchPlan(id)),
      loadInferenceDeployments: (sig?: AbortSignal) =>
        typeof client.listInferenceDeployments === "function"
          ? g(() => client.listInferenceDeployments(capabilities.manageFleet ? null : s, sig))
          : Promise.resolve([]),
      createInferenceDeployment: (input: T.InferenceDeploymentCreateRequest) =>
        g(() => client.createInferenceDeployment(input, s)),
      easydelBridge:
        typeof client.getEasyDeLCatalog === "function"
          ? ({
              getCatalog: (sig) => client.getEasyDeLCatalog(sig),
              getTrainerSchema: (id, sig) => client.getEasyDeLTrainerSchema(id, sig),
              validate: validateEasyDeL,
              render: renderEasyDeL,
              listWorkflows: (sig) => client.listWorkflows({ limit: 50 }, s, sig),
              getWorkflow: wfCommon.loadWorkflowDetail,
              createWorkflow,
              updateWorkflow: patchWorkflow,
              launchWorkflow: wfCommon.onLaunchWorkflow,
            } satisfies EasyDeLSubmitBridge)
          : undefined,
    };
  }, [capabilities.manageFleet, client, fleetOrg, fleetProject, withAuthorityRefresh]);

  const explainOrg = selectedWorkload?.org ?? fleetOrg;
  const explainProject = selectedWorkload?.project ?? fleetProject;
  const wlDetailApi = useMemo(() => {
    const s = { orgId: explainOrg, projectId: explainProject };
    return {
      loadExplanation: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.explainWorkload(id, s, sig)),
      loadCost: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.getWorkloadCost(id, s, sig)),
    };
  }, [client, explainOrg, explainProject, withAuthorityRefresh]);

  const followedId = selectedWorkload?.id;
  const followWorkloadLogs = useCallback(
    (handlers: LogFollowHandlers, signal: AbortSignal) =>
      followedId
        ? withAuthorityRefresh(() => client.followWorkloadLogs(followedId, handlers, signal))
        : Promise.resolve(),
    [client, followedId, withAuthorityRefresh],
  );

  const browserId = identityProvider();
  const baseId: AuthIdentity | undefined =
    browserId ??
    (authority?.subject
      ? {
          displayName: authority.displayName ?? authority.subject,
          detail: "",
          mode: isOidcConfigured() ? "oidc" : "development",
          roles: [],
          scope: configuredScope(),
          capabilities,
        }
      : undefined);
  const identity: AuthIdentity | undefined = baseId
    ? {
        ...baseId,
        displayName: authority?.displayName ?? baseId.displayName ?? authority?.subject ?? "Authenticated user",
        detail: selectedScope
          ? `${selectedScope.orgId}/${selectedScope.projectId}${selectedScope.roles.length ? ` · ${selectedScope.roles.join(", ")}` : ""}`
          : "Authority pending server verification",
        roles: selectedScope?.roles ?? [],
        scope: selectedScope ?? baseId.scope,
        capabilities,
      }
    : undefined;

  const detailCaps = selectedWorkload
    ? capsFor(detailAuthority ?? authority, selectedWorkload.org, selectedWorkload.project)
    : capabilities;
  const canOpenRuns = sectionAvailability.runs !== false;
  const canOpenWorkflows = sectionAvailability.workflows !== false;
  const canAdmin = capabilities.manageProject || capabilities.manageFleet;
  const hasFn = (k: keyof EyvanApiClient) => typeof client[k] === "function";

  const renderRouteContent = (): ReactNode => {
    if (error) return <ErrorState message={error} onRetry={() => void refreshDashboard(desiredScopeRef.current)} />;
    if (!data) return <LoadingState />;
    if ("workloadId" in activeRoute) {
      if (detailFailure?.workloadId === activeRoute.workloadId) {
        return (
          <ErrorState
            message={detailFailure.error.message}
            onRetry={() => {
              setSelectedWorkload(null);
              setDetailFail(null);
            }}
          />
        );
      }
      if (loadingDetail || selectedWorkload?.id !== activeRoute.workloadId) return <LoadingState />;
      return (
        <WorkloadDetailPage
          workload={selectedWorkload}
          onBack={() => goTo("workloads")}
          onAction={(a: "cancel" | "checkpoint" | "retry" | "kick") => void operateWorkload(a)}
          canOperate={detailCaps.operateWorkloads}
          {...wlDetailApi}
          followLogs={followWorkloadLogs}
          onOpenRun={canOpenRuns ? openRun : undefined}
          onOpenWorkflow={canOpenWorkflows ? openWorkflow : undefined}
        />
      );
    }
    switch (activeRoute.section) {
      case "runs":
        return "compareIds" in activeRoute ? (
          <RunComparePage
            runIds={activeRoute.compareIds}
            onChangeRunIds={openCompare}
            compareRuns={api.compareRuns}
            loadRuns={api.loadRuns}
            onBack={() => goTo("runs")}
            onOpenRun={openRun}
            refreshRevision={auxRev}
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
            loadExperiments={hasFn("listExperiments") ? api.loadExperiments : undefined}
            onUpdateRunSharing={hasFn("updateRunSharing") ? api.updateRunSharing : undefined}
            onCompareWith={openCompare}
            onOpenExperiment={openExperiment}
            onOpenWorkflow={canOpenWorkflows ? openWorkflow : undefined}
            loadNotes={hasFn("listNotes") ? api.notes.loadNotes : undefined}
            onCreateNote={hasFn("createNote") ? api.notes.onCreateNote : undefined}
            onDeleteNote={hasFn("deleteNote") ? api.notes.onDeleteNote : undefined}
            onNotify={notify}
            refreshRevision={auxRev}
          />
        ) : (
          <RunsPage
            loadRuns={api.loadRuns}
            loadFeed={hasFn("getCollaborationFeed") ? api.loadFeed : undefined}
            onOpenRun={openRun}
            onCompareRuns={openCompare}
            onOpenExperiment={openExperiment}
            currentSubject={authority?.subject}
            refreshRevision={auxRev}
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
            refreshRevision={auxRev}
          />
        ) : (
          <ExperimentsPage
            loadExperiments={api.loadExperiments}
            loadFeed={hasFn("getCollaborationFeed") ? api.loadFeed : undefined}
            onCreateExperiment={api.createExperiment}
            onOpenExperiment={openExperiment}
            onOpenRun={openRun}
            refreshRevision={auxRev}
          />
        );
      case "research":
        return "planId" in activeRoute ? (
          <ResearchPlanPage
            key={activeRoute.planId}
            planId={activeRoute.planId}
            loadPlan={api.loadResearchPlan}
            onBack={() => goTo("research")}
            onOpenWorkload={openWorkload}
            approve={api.approveResearchPlan}
            stop={api.stopResearchPlan}
            currentSubject={authority?.subject}
            canAdminister={capabilities.manageFleet}
            refreshRevision={auxRev}
          />
        ) : (
          <ResearchPage
            loadPlans={api.loadResearchPlans}
            onOpenPlan={(planId) => navigate({ section: "research", planId })}
            refreshRevision={auxRev}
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
            onBack={() => goTo("workflows")}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onOpenRun={canOpenRuns ? openRun : undefined}
            onCompareRuns={canOpenRuns ? openCompare : undefined}
            onEditInGraph={editWorkflow}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxRev}
          />
        ) : (
          <WorkflowsPage
            {...api.wfCommon}
            onForkWorkflow={api.forkWorkflow}
            onOpenWorkflow={openWorkflow}
            onCreateWorkflow={() => openSubmit({ initialTab: "easydel" })}
            onEditWorkflow={editWorkflow}
            onOpenWorkload={openWorkload}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxRev}
          />
        );
      case "inference":
        return "deploymentId" in activeRoute ? (
          <InferenceDetailPage
            deploymentId={activeRoute.deploymentId}
            {...api.infDetail}
            onBack={() => goTo("inference")}
            onOpenWorkload={openWorkload}
            onNotify={notify}
          />
        ) : (
          <InferencePage
            workloads={data.workloads}
            {...api.wfCommon}
            onCreateServeWorkflow={() => openSubmit({ initialTab: "easydel", initialMode: "serve" })}
            onEditWorkflow={editWorkflow}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onAttachEvals={(target) => navigate({ section: "evaluations", ...target })}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxRev}
            loadInferenceDeployments={api.loadInferenceDeployments}
            onCreateInferenceDeployment={api.createInferenceDeployment}
            onOpenInferenceDeployment={(deploymentId) => navigate({ section: "inference", deploymentId })}
          />
        );
      case "evaluations":
        return (
          <EvaluationsPage
            initialInferenceWorkflowId={
              "inferenceWorkflowId" in activeRoute ? activeRoute.inferenceWorkflowId : undefined
            }
            initialEndpointUrl={"endpointUrl" in activeRoute ? activeRoute.endpointUrl : undefined}
            initialServedModel={"servedModel" in activeRoute ? activeRoute.servedModel : undefined}
            loadCatalog={api.loadCatalog}
            loadWorkflows={api.wfCommon.loadWorkflows}
            loadWorkflowDetail={api.wfCommon.loadWorkflowDetail}
            loadEvaluations={api.loadEvaluations}
            loadShapes={api.wfCommon.loadShapes}
            loadExperiments={hasFn("listExperiments") ? api.loadExperiments : undefined}
            onKickoffEvaluation={api.kickoffEvaluation}
            onCreateServeWorkflow={() => openSubmit({ initialTab: "easydel", initialMode: "serve" })}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onOpenRun={canOpenRuns ? openRun : undefined}
            onCompareRuns={canOpenRuns ? openCompare : undefined}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxRev}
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
            loadFleetLeases={capabilities.manageFleet && hasFn("listFleetLeases") ? api.loadFleetLeases : undefined}
            onOpenWorkload={openWorkload}
            onDrainCell={capabilities.manageFleet ? (id) => runFleetOp((s) => client.drainCell(id, s)) : undefined}
            onDeleteCell={
              capabilities.manageFleet ? (id, opts) => runFleetOp((s) => client.deleteCell(id, s, opts)) : undefined
            }
            onStopFleet={capabilities.manageFleet ? (n) => runFleetOp((s) => client.disableFleet(n, s)) : undefined}
            attachmentClient={
              capabilities.manageFleet && (client.forceDemo || localAttachmentsAvailable()) ? client : undefined
            }
            initScriptClient={capabilities.manageFleet ? client : undefined}
            loadPools={api.loadPools}
            refreshRevision={auxRev}
          />
        );
      case "capacity":
        return (
          <CapacityPage
            loadQuota={api.loadQuota}
            cells={data.cells}
            loadCapacityEvents={capabilities.manageFleet ? api.loadCapacityEvents : undefined}
            onNotify={notify}
          />
        );
      case "billing":
        return <BillingPage loadBilling={api.loadBilling} loadUsage={api.loadUsage} refreshRevision={auxRev} />;
      case "budgets":
        return (
          <BudgetsPage
            budgets={data.budgets}
            policies={data.policies}
            onPolicyToggle={(p, enabled) => updatePolicy(p, enabled)}
            onCrossRegionPolicyChange={(p, crossRegionTransferPolicy) => updatePolicy(p, { crossRegionTransferPolicy })}
            onPolicyUpdate={(p, patch) => updatePolicy(p, patch)}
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
      case "settings":
        return (
          <SettingsPage
            client={client}
            teamMode={isTeamMode()}
            canManageFleet={capabilities.manageFleet}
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
            auditEvents={data.auditEvents}
            loadGovernanceSummary={
              capabilities.manageFleet && hasFn("getGovernanceSummary") ? api.loadGovernanceSummary : undefined
            }
            refreshRevision={auxRev}
            onOpenWorkload={openWorkload}
            onShowWorkloads={() => goTo("workloads")}
            onShowAudit={sectionAvailability.audit === false ? undefined : () => goTo("audit")}
            fleetAvailable={data.access.fleetInventory}
          />
        );
    }
  };

  const assistantElement =
    assistantMounted || dock.open ? (
      <Suspense
        fallback={
          dock.open ? (
            <aside
              className="assistant-dock"
              role="complementary"
              aria-label="Assistant panel"
              style={{ width: dock.width }}
            >
              <LoadingState label="Loading assistant" />
            </aside>
          ) : null
        }
      >
        <AssistantDock
          client={client}
          open={dock.open}
          width={dock.width}
          onWidthChange={dock.setWidth}
          onClose={() => dock.setOpen(false)}
          canAdminister={capabilities.manageFleet}
          teamMode={isTeamMode()}
          onOpenSettings={sectionAvailability.settings ? () => goTo("settings") : undefined}
          onOpenWorkload={openWorkload}
          providersRevision={providersRev}
          currentSubject={authority?.subject}
        />
      </Suspense>
    ) : null;

  return (
    <>
      <Shell
        route={activeRoute}
        mobileNavigationOpen={mobileNavOpen}
        onMobileNavigationChange={setMobileNavOpen}
        onNavigate={goTo}
        onSubmit={() => openSubmit()}
        onRefresh={() => void refreshDashboard(desiredScopeRef.current)}
        counts={
          data
            ? {
                workloads: data.workloads.length,
                fleet: data.access.fleetInventory ? data.cells.length : undefined,
                audit: data.auditEvents.length,
                budgets: data.budgets.length,
              }
            : undefined
        }
        sectionAvailability={sectionAvailability}
        health={data?.health}
        live={canRead ? live : undefined}
        identity={identity}
        scopes={selectableScopes(authority?.scopes ?? [], selectedScope)}
        selectedScope={selectedScope ?? undefined}
        onScopeChange={selectScope}
        onLogout={identity?.mode === "development" && !isTeamSession() ? undefined : () => void logout()}
        assistantOpen={dock.open}
        assistantWidth={dock.width}
        onToggleAssistant={dock.toggle}
        assistantDock={assistantElement}
      >
        <Fragment key={scopeIdentity}>
          {refreshWarning && (
            <ErrorCard
              compact
              tone="warning"
              role="status"
              title="Live refresh delayed"
              summary={refreshWarning}
              error={refreshWarning}
              className="app-refresh-warning"
              actions={[{ label: "Retry", onClick: () => void refreshDashboard(desiredScopeRef.current) }]}
              onDismiss={() => setRefreshWarning(null)}
              onCopied={notify}
            />
          )}
          {submissionAck && (
            <div className="submission-acknowledgement" role="status" aria-live="polite">
              <CheckCircle2 size={18} aria-hidden="true" />
              <span>
                <strong>Workload submitted</strong>
                {submissionAck.name} ({submissionAck.id}) was accepted for {submissionAck.orgId}/
                {submissionAck.projectId}. This role cannot read workload detail.
              </span>
              <button
                className="icon-button icon-button-small"
                type="button"
                aria-label="Dismiss submission acknowledgement"
                onClick={() => setSubmissionAck(null)}
              >
                <X size={15} />
              </button>
            </div>
          )}
          <ErrorBoundary
            resetKey={`${scopeIdentity}:${JSON.stringify(activeRoute)}`}
            onGoHome={() => goTo("overview")}
            onReload={() => void refreshDashboard(desiredScopeRef.current)}
          >
            <Suspense fallback={<LoadingState />}>{renderRouteContent()}</Suspense>
          </ErrorBoundary>
        </Fragment>
      </Shell>
      {submitInteraction &&
        capabilities.submitWorkloads &&
        selectedScope &&
        scopeKey(selectedScope) === scopeKey(submitInteraction.scope) && (
          <SubmitWorkloadModalCore
            key={`${scopeKey(submitInteraction.scope)}:${submitInteraction.id}`}
            StudioComponent={EasyDeLSubmitStudio}
            open
            project={submitInteraction.scope.projectId}
            shapes={shapesState.shapes}
            loadingShapes={shapesState.loading}
            shapesError={shapesState.error}
            onClose={() => closeSubmit(submitInteraction.id)}
            onSubmit={(input) => submitWorkload(input, submitInteraction)}
            easydelBridge={api.easydelBridge}
            initialTab={submitInteraction.initialTab}
            initialMode={submitInteraction.initialMode}
            editingWorkflow={submitInteraction.editingWorkflow}
            onWorkflowSaved={(saved, launched) => {
              setAuxRev((r) => r + 1);
              if (launched) {
                notify(`Saved & launched ${saved.name} (v${saved.latest_version})`);
                openWorkload(launched.id);
              } else {
                notify(`Saved workflow ${saved.name} (v${saved.latest_version})`);
                openWorkflow(saved.id);
              }
            }}
          />
        )}
      {toast && (
        <div className={`toast ${toast.error ? "toast-error" : ""}`} role={toast.error ? "alert" : "status"}>
          {toast.error ? <AlertTriangle size={17} aria-hidden="true" /> : <CheckCircle2 size={17} aria-hidden="true" />}
          <span>{toast.message}</span>
          <button
            className="icon-button icon-button-small"
            type="button"
            aria-label="Dismiss notification"
            title="Dismiss"
            onClick={() => setToast(null)}
          >
            <X size={15} />
          </button>
        </div>
      )}
    </>
  );
}
