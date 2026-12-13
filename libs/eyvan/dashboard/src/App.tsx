// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, CheckCircle2, X } from "lucide-react";
import { Fragment, Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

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
  SubmitWorkloadModal,
  type EasyDeLSubmitBridge,
  type EditingWorkflowContext,
} from "./components/SubmitWorkloadModal";
import { useAssistantDockState } from "./components/assistantDockState";
import { crossRegionPolicyLabel } from "./lib/crossRegionPolicy";
import { useLiveRefresh } from "./lib/useLiveRefresh";
import { useVisibilityPolling } from "./lib/useVisibilityPolling";
import type { LogFollowHandlers } from "./pages/WorkloadDetailPage";
import { accessibleRoute, navigate, parseRoute, type Route, type Section, type SectionAvailability } from "./routing";
import type {
  AvailableShape,
  BudgetPutInput,
  CollaborationNoteInput,
  CompletionStatsOptions,
  DashboardData,
  EasyDeLRenderRequest,
  EasyDeLValidateRequest,
  EasyDeLWorkflowMode,
  EffectiveProjectScope,
  EpisodeBreakdownOptions,
  EpisodeCurveOptions,
  EvalKickoffRequest,
  ExperimentCreateInput,
  ExperimentUpdatePatch,
  InferenceDeploymentCreateRequest,
  InferenceDeploymentScaleRequest,
  InferenceDeploymentUpdateRequest,
  PolicyUpdatePatch,
  RunCompareInput,
  RunCompletionsOptions,
  RunEpisodesOptions,
  RunHistogramsOptions,
  RunMediaOptions,
  RunRolloutsOptions,
  RunSeriesOptions,
  RunSharingPatch,
  RunTableOptions,
  SchedulingPolicy,
  SessionAuthority,
  SessionPermission,
  SubmitWorkloadInput,
  WorkflowCreateRequest,
  WorkflowDetailResponse,
  WorkflowLaunchRequest,
  WorkflowListOptions,
  WorkflowPatchRequest,
  WorkloadDetail,
} from "./types";

const AssistantDock = lazy(() => import("./components/AssistantDock").then((m) => ({ default: m.AssistantDock })));
const AuditPage = lazy(() => import("./pages/AuditPage").then((m) => ({ default: m.AuditPage })));
const BillingPage = lazy(() => import("./pages/BillingPage").then((m) => ({ default: m.BillingPage })));
const BudgetsPage = lazy(() => import("./pages/BudgetsPage").then((m) => ({ default: m.BudgetsPage })));
const CapacityPage = lazy(() => import("./pages/CapacityPage").then((m) => ({ default: m.CapacityPage })));
const EvaluationsPage = lazy(() => import("./pages/EvaluationsPage").then((m) => ({ default: m.EvaluationsPage })));
const ExperimentDetailPage = lazy(() =>
  import("./pages/ExperimentDetailPage").then((m) => ({ default: m.ExperimentDetailPage })),
);
const ExperimentsPage = lazy(() => import("./pages/ExperimentsPage").then((m) => ({ default: m.ExperimentsPage })));
const FleetPage = lazy(() => import("./pages/FleetPage").then((m) => ({ default: m.FleetPage })));
const InferenceDetailPage = lazy(() =>
  import("./pages/InferenceDetailPage").then((m) => ({ default: m.InferenceDetailPage })),
);
const InferencePage = lazy(() => import("./pages/InferencePage").then((m) => ({ default: m.InferencePage })));
const OverviewPage = lazy(() => import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage })));
const ResearchPage = lazy(() => import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPage })));
const ResearchPlanPage = lazy(() => import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPlanPage })));
const RunComparePage = lazy(() => import("./pages/RunComparePage").then((m) => ({ default: m.RunComparePage })));
const RunDetailPage = lazy(() => import("./pages/RunDetailPage").then((m) => ({ default: m.RunDetailPage })));
const RunsPage = lazy(() => import("./pages/RunsPage").then((m) => ({ default: m.RunsPage })));
const SettingsPage = lazy(() => import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const WorkflowDetailPage = lazy(() =>
  import("./pages/WorkflowDetailPage").then((m) => ({ default: m.WorkflowDetailPage })),
);
const WorkflowsPage = lazy(() => import("./pages/WorkflowsPage").then((m) => ({ default: m.WorkflowsPage })));
const WorkloadDetailPage = lazy(() =>
  import("./pages/WorkloadDetailPage").then((m) => ({ default: m.WorkloadDetailPage })),
);
const WorkloadsPage = lazy(() => import("./pages/WorkloadsPage").then((m) => ({ default: m.WorkloadsPage })));

const REFRESH_INTERVAL_MS = 30_000;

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
): Promise<DashboardData> {
  const immutableScope = { orgId: scope.orgId, projectId: scope.projectId };
  const healthPromise = client.getHealth(signal);
  if (!authority.canRead) {
    const health = await healthPromise;
    const cells = authority.canManageFleet ? await client.listCells([], immutableScope, signal) : [];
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
    client.listWorkloads({}, immutableScope, signal),
    client.listLeases(immutableScope, signal, authority.canManageFleet),
    client.listBudgets(immutableScope, signal),
    client.listPolicies(immutableScope, signal),
    client.getQueueTrend(immutableScope, signal),
    client.listAuditEvents(immutableScope, signal),
  ]);
  const cells = authority.canManageFleet ? await client.listCells(leases, immutableScope, signal) : [];
  const activeCellByWorkload = new Map<string, string>();
  for (const lease of leases) {
    if (!lease.cell || !lease.workloadId) continue;
    if (
      lease.state === "active" ||
      lease.state === "revoking" ||
      lease.state === "activating" ||
      !activeCellByWorkload.has(lease.workloadId)
    ) {
      activeCellByWorkload.set(lease.workloadId, lease.cell);
    }
  }
  const activeStates = new Set(["running", "checkpointing", "provisioning", "preempting"]);
  const enrichedWorkloads = workloads.map((w) => {
    if (w.cell || !activeStates.has(w.status)) return w;
    const matched = activeCellByWorkload.get(w.id);
    return matched ? { ...w, cell: matched } : w;
  });
  return {
    health,
    overview: computeOverview(enrichedWorkloads, cells, budgets, queueTrend),
    workloads: enrichedWorkloads,
    cells,
    leases,
    budgets,
    policies,
    auditEvents,
    access: { fleetInventory: authority.canManageFleet, fleetAudit: true },
  };
}

export const SELECTED_SCOPE_STORAGE_KEY = "eyvan.selected.scope";

const scopeKey = (scope: AuthScope) => JSON.stringify([scope.orgId, scope.projectId]);
const scopeSnapshot = (scope: AuthScope): AuthScope => ({ orgId: scope.orgId, projectId: scope.projectId });

function readSavedScope(): AuthScope | undefined {
  try {
    const raw = globalThis.localStorage?.getItem(SELECTED_SCOPE_STORAGE_KEY);
    if (!raw) return undefined;
    const parsed = JSON.parse(raw) as { orgId?: unknown; projectId?: unknown };
    if (
      typeof parsed?.orgId === "string" &&
      parsed.orgId &&
      typeof parsed?.projectId === "string" &&
      parsed.projectId
    ) {
      return { orgId: parsed.orgId, projectId: parsed.projectId };
    }
  } catch {
    // Ignore unavailable or corrupted storage.
  }
  return undefined;
}

function saveSelectedScope(scope: AuthScope): void {
  try {
    globalThis.localStorage?.setItem(SELECTED_SCOPE_STORAGE_KEY, JSON.stringify(scopeSnapshot(scope)));
  } catch {
    // Storage persistence is best-effort.
  }
}

const isPhantomScope = (scope: EffectiveProjectScope) => !scope.registered && !scope.acceptsNewWork;

export function selectableScopes(
  scopes: readonly EffectiveProjectScope[],
  selected?: EffectiveProjectScope | null,
): EffectiveProjectScope[] {
  const real = scopes.filter((s) => !isPhantomScope(s));
  if (!real.length) return [...scopes];
  if (selected && isPhantomScope(selected)) {
    return scopes.filter((s) => !isPhantomScope(s) || scopeKey(s) === scopeKey(selected));
  }
  return real;
}

export function chooseInitialScope(
  authority: SessionAuthority,
  preferred: AuthScope,
): EffectiveProjectScope | undefined {
  const candidates = selectableScopes(authority.scopes);
  return (
    candidates.find((s) => scopeKey(s) === scopeKey(preferred)) ??
    candidates.find((s) => s.permissions.includes("read")) ??
    candidates.find((s) => s.acceptsNewWork && s.permissions.includes("submit")) ??
    candidates[0]
  );
}

const scopeForResource = (authority: SessionAuthority | null, orgId: string, projectId: string) =>
  authority?.scopes.find((s) => s.orgId === orgId && s.projectId === projectId);

function permissionsForResource(
  authority: SessionAuthority | null,
  orgId: string,
  projectId: string,
): SessionPermission[] {
  if (!authority) return [];
  const scoped = scopeForResource(authority, orgId, projectId);
  return [...new Set([...authority.globalPermissions, ...(scoped?.permissions ?? [])])];
}

function capabilitiesForResource(
  authority: SessionAuthority | null,
  orgId: string,
  projectId: string,
): AuthCapabilities {
  const scoped = scopeForResource(authority, orgId, projectId);
  return capabilitiesForPermissions(
    permissionsForResource(authority, orgId, projectId),
    scoped?.acceptsNewWork ?? false,
  );
}

const hasAnyRead = (authority: SessionAuthority | null) =>
  Boolean(
    authority?.globalPermissions.includes("read") || authority?.scopes.some((s) => s.permissions.includes("read")),
  );

const authorityFingerprint = (authority: SessionAuthority) =>
  JSON.stringify({
    global: authority.globalPermissions,
    scopes: authority.scopes.map((s) => ({
      key: scopeKey(s),
      permissions: s.permissions,
      acceptsNewWork: s.acceptsNewWork,
      enabled: s.enabled,
    })),
  });

interface AppSnapshot {
  authority: SessionAuthority | null;
  selectedScope: EffectiveProjectScope | null;
  data: DashboardData | null;
}
interface SubmissionAcknowledgement {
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
  initialMode?: EasyDeLWorkflowMode;
  editingWorkflow?: EditingWorkflowContext | null;
}

export interface AppProps {
  client?: EyvanApiClient;
  identityProvider?: () => AuthIdentity | undefined;
}

export default function App({ client = apiClient, identityProvider = currentIdentity }: AppProps) {
  const [route, setRoute] = useState<Route>(() => parseRoute());
  const [snapshot, setSnapshot] = useState<AppSnapshot>({ authority: null, selectedScope: null, data: null });
  const [auxiliaryRefreshRevision, setAuxiliaryRefreshRevision] = useState(0);
  const [selectedWorkload, setSelectedWorkload] = useState<WorkloadDetail | null>(null);
  const [detailAuthority, setDetailAuthority] = useState<SessionAuthority | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detailFailure, setDetailFailure] = useState<DetailFailure | null>(null);
  const [submitInteraction, setSubmitInteraction] = useState<SubmitInteraction | null>(null);
  const [availableShapes, setAvailableShapes] = useState<{
    shapes: AvailableShape[];
    loading: boolean;
    error: string | null;
  }>({
    shapes: [],
    loading: false,
    error: null,
  });
  const [submissionAcknowledgement, setSubmissionAcknowledgement] = useState<SubmissionAcknowledgement | null>(null);
  const [mobileNavigationOpen, setMobileNavigationOpen] = useState(false);
  const [toast, setToast] = useState<{ message: string; error?: boolean } | null>(null);
  const [refreshWarning, setRefreshWarning] = useState<string | null>(null);
  const dock = useAssistantDockState();
  const [assistantMounted, setAssistantMounted] = useState(() => dock.open);
  const [assistantProvidersRevision, setAssistantProvidersRevision] = useState(0);
  const bumpAssistantProviders = useCallback(() => setAssistantProvidersRevision((v) => v + 1), []);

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
  const dashboardRequestRef = useRef(0);
  const dashboardAbortRef = useRef<AbortController | null>(null);
  const detailRequestRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);
  const scopeEpochRef = useRef(0);
  const scopeOperationAbortRef = useRef<AbortController>(new AbortController());
  const detailRouteIdRef = useRef<string | undefined>(undefined);
  const detailFailureRef = useRef<DetailFailure | null>(detailFailure);
  detailFailureRef.current = detailFailure;
  const submitInteractionRef = useRef<SubmitInteraction | null>(submitInteraction);
  submitInteractionRef.current = submitInteraction;
  const submitInteractionSequenceRef = useRef(0);

  const updateSnapshot = useCallback((update: (current: AppSnapshot) => AppSnapshot) => {
    setSnapshot((current) => {
      const next = update(current);
      snapshotRef.current = next;
      return next;
    });
  }, []);

  const updateDetailFailure = useCallback((failure: DetailFailure | null) => {
    detailFailureRef.current = failure;
    setDetailFailure(failure);
  }, []);

  const closeSubmitInteraction = useCallback((interactionId?: number) => {
    if (interactionId !== undefined && submitInteractionRef.current?.id !== interactionId) return;
    submitInteractionRef.current = null;
    setSubmitInteraction(null);
  }, []);

  const invalidateScopeOperations = useCallback(() => {
    scopeEpochRef.current += 1;
    scopeOperationAbortRef.current.abort();
    scopeOperationAbortRef.current = new AbortController();
    detailAbortRef.current?.abort();
    detailRequestRef.current += 1;
  }, []);

  const resetTransientPresentation = useCallback(
    (preservedDetailFailure: DetailFailure | null = null) => {
      setSelectedWorkload(null);
      setDetailAuthority(null);
      setLoadingDetail(false);
      updateDetailFailure(preservedDetailFailure);
      closeSubmitInteraction();
      setSubmissionAcknowledgement(null);
      setMobileNavigationOpen(false);
      setToast(null);
    },
    [closeSubmitInteraction, updateDetailFailure],
  );

  const fencePresentationAuthority = useCallback(
    (preservedDetailFailure: DetailFailure | null = null) => {
      invalidateScopeOperations();
      const fenced: AppSnapshot = { authority: null, selectedScope: null, data: null };
      snapshotRef.current = fenced;
      setSnapshot(fenced);
      resetTransientPresentation(preservedDetailFailure);
      setRefreshWarning(null);
      setError(null);
    },
    [invalidateScopeOperations, resetTransientPresentation],
  );

  const refreshDashboard = useCallback(
    async (preferred: AuthScope = desiredScopeRef.current, background = false): Promise<boolean> => {
      const preferredScope = scopeSnapshot(preferred);
      const requestId = ++dashboardRequestRef.current;
      dashboardAbortRef.current?.abort();
      const controller = new AbortController();
      dashboardAbortRef.current = controller;
      const isCurrent = () =>
        mountedRef.current && !controller.signal.aborted && dashboardRequestRef.current === requestId;
      let sawForbidden = false;

      try {
        let session: SessionAuthority | undefined;
        let selected: EffectiveProjectScope | undefined;
        let data: DashboardData | undefined;
        for (let attempt = 0; attempt < 2; attempt += 1) {
          session = await client.getSessionAuthority(preferredScope, controller.signal);
          if (!isCurrent()) return false;
          selected = chooseInitialScope(session, preferredScope);
          if (!selected) {
            invalidateScopeOperations();
            desiredScopeRef.current = preferredScope;
            const next = { authority: session, selectedScope: null, data: null };
            snapshotRef.current = next;
            setSnapshot(next);
            resetTransientPresentation(null);
            setError("This identity has no effective Eyvan project scope");
            setRefreshWarning(null);
            return false;
          }
          const permissions = permissionsForResource(session, selected.orgId, selected.projectId);
          const capabilities = capabilitiesForResource(session, selected.orgId, selected.projectId);
          const previous = snapshotRef.current;
          const scopeChanged = !previous.selectedScope || scopeKey(previous.selectedScope) !== scopeKey(selected);
          const authorityChanged =
            !previous.authority || authorityFingerprint(previous.authority) !== authorityFingerprint(session);
          if (scopeChanged || authorityChanged) {
            const pendingFailure = detailFailureRef.current;
            const keepFailure =
              pendingFailure && pendingFailure.workloadId === detailRouteIdRef.current ? pendingFailure : null;
            invalidateScopeOperations();
            resetTransientPresentation(keepFailure);
            let retainedData = !scopeChanged && permissions.includes("read") ? previous.data : null;
            if (retainedData && !capabilities.manageFleet) {
              retainedData = {
                ...retainedData,
                cells: [],
                overview: computeOverview(
                  retainedData.workloads,
                  [],
                  retainedData.budgets,
                  retainedData.overview.queueTrend,
                ),
                access: { ...retainedData.access, fleetInventory: false },
              };
            }
            desiredScopeRef.current = scopeSnapshot(selected);
            const authoritative = { authority: session, selectedScope: selected, data: retainedData };
            snapshotRef.current = authoritative;
            setSnapshot(authoritative);
            setRefreshWarning(retainedData ? "Refreshing dashboard data; showing the last successful snapshot." : null);
          }
          try {
            data = await loadDashboardData(
              client,
              { canRead: permissions.includes("read"), canManageFleet: capabilities.manageFleet },
              selected,
              controller.signal,
            );
            break;
          } catch (loadError) {
            if (!isCurrent()) return false;
            const forbidden = loadError instanceof ApiError && loadError.status === 403;
            if (forbidden) {
              sawForbidden = true;
              fencePresentationAuthority();
            }
            if (!forbidden || attempt === 1) throw loadError;
          }
        }
        if (!session || !selected || !data || !isCurrent()) return false;
        desiredScopeRef.current = scopeSnapshot(selected);
        const next = { authority: session, selectedScope: selected, data };
        snapshotRef.current = next;
        setSnapshot(next);
        setAuxiliaryRefreshRevision((rev) => rev + 1);
        setError(null);
        setRefreshWarning(null);
        return true;
      } catch (loadError) {
        if (!isCurrent()) return false;
        const message = loadError instanceof Error ? loadError.message : "Unexpected dashboard error";
        const authFailure = sawForbidden || (loadError instanceof ApiError && loadError.status === 403);
        if (authFailure) fencePresentationAuthority();
        if (background && snapshotRef.current.data && !authFailure) {
          setRefreshWarning(`Live refresh failed; showing the last successful snapshot. ${message}`);
        } else {
          setError(message);
          setRefreshWarning(null);
        }
        return false;
      }
    },
    [client, fencePresentationAuthority, invalidateScopeOperations, resetTransientPresentation],
  );

  const refreshAuthorityAfterForbidden = useCallback(
    async (errorValue: unknown, relevant = true) => {
      if (relevant && errorValue instanceof ApiError && errorValue.status === 403) {
        fencePresentationAuthority();
        await refreshDashboard(desiredScopeRef.current, false);
      }
    },
    [fencePresentationAuthority, refreshDashboard],
  );

  const withAuthorityRefresh = useCallback(
    async <T,>(request: () => Promise<T>): Promise<T> => {
      const epoch = scopeEpochRef.current;
      const selected = snapshotRef.current.selectedScope;
      const requestScope = selected ? scopeSnapshot(selected) : null;
      try {
        return await request();
      } catch (err) {
        const latest = snapshotRef.current.selectedScope;
        const relevant =
          epoch === scopeEpochRef.current &&
          requestScope !== null &&
          latest !== null &&
          scopeKey(requestScope) === scopeKey(latest);
        await refreshAuthorityAfterForbidden(err, relevant);
        throw err;
      }
    },
    [refreshAuthorityAfterForbidden],
  );

  const loadWorkloadDetail = useCallback(
    async (id: string, background = false) => {
      const starting = snapshotRef.current;
      if (!starting.selectedScope || !hasAnyRead(starting.authority)) return;
      const requestScope = scopeSnapshot(starting.selectedScope);
      const epoch = scopeEpochRef.current;
      const requestId = ++detailRequestRef.current;
      detailAbortRef.current?.abort();
      const controller = new AbortController();
      detailAbortRef.current = controller;
      if (!background) {
        setLoadingDetail(true);
        updateDetailFailure(null);
      }
      const isCurrent = () =>
        mountedRef.current &&
        !controller.signal.aborted &&
        detailRequestRef.current === requestId &&
        scopeEpochRef.current === epoch &&
        detailRouteIdRef.current === id;
      try {
        const workload = await client.getWorkload(id, requestScope, controller.signal);
        if (!isCurrent()) return;
        const workloadScope = { orgId: workload.org, projectId: workload.project };
        const resourceAuthority = await client.getSessionAuthority(workloadScope, controller.signal);
        if (!isCurrent()) return;
        if (!permissionsForResource(resourceAuthority, workloadScope.orgId, workloadScope.projectId).includes("read")) {
          throw new ApiError("Workload detail is no longer readable", 403);
        }
        setDetailAuthority(resourceAuthority);
        setSelectedWorkload(workload);
        updateDetailFailure(null);
      } catch (loadError) {
        if (!isCurrent()) return;
        const failure: DetailFailure = {
          workloadId: id,
          error: loadError instanceof Error ? loadError : new Error("Unable to load workload"),
        };
        if (loadError instanceof ApiError && loadError.status === 403) {
          fencePresentationAuthority(failure);
          await refreshDashboard(requestScope, false);
        } else if (!background) {
          updateDetailFailure(failure);
        }
      } finally {
        if (isCurrent() && !background) setLoadingDetail(false);
      }
    },
    [client, fencePresentationAuthority, refreshDashboard, updateDetailFailure],
  );

  const refreshCurrentDetailAutomatically = useCallback(() => {
    const workloadId = detailRouteIdRef.current;
    if (!workloadId || detailFailureRef.current?.workloadId === workloadId) return;
    void loadWorkloadDetail(workloadId, true);
  }, [loadWorkloadDetail]);

  useEffect(() => {
    mountedRef.current = true;
    void refreshDashboard(readSavedScope() ?? configuredScope());
    const onHashChange = () => setRoute(parseRoute());
    globalThis.addEventListener("hashchange", onHashChange);
    return () => {
      mountedRef.current = false;
      dashboardAbortRef.current?.abort();
      detailAbortRef.current?.abort();
      scopeOperationAbortRef.current.abort();
      globalThis.removeEventListener("hashchange", onHashChange);
    };
  }, [refreshDashboard]);

  const { authority, selectedScope, data } = snapshot;
  const selectedPermissions = selectedScope
    ? permissionsForResource(authority, selectedScope.orgId, selectedScope.projectId)
    : [];
  const canReadSelectedScope = selectedPermissions.includes("read");
  const capabilities = selectedScope
    ? capabilitiesForResource(authority, selectedScope.orgId, selectedScope.projectId)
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
      if (!selectedOrgId || !selectedProjectId || !canReadSelectedScope) return Promise.resolve();
      const immutableScope = { orgId: selectedOrgId, projectId: selectedProjectId };
      return client
        .followEvents(onEvent, signal, onConnectionChange, immutableScope)
        .catch(async (streamError: unknown) => {
          const latest = snapshotRef.current.selectedScope;
          await refreshAuthorityAfterForbidden(
            streamError,
            !signal.aborted && latest !== null && scopeKey(latest) === scopeKey(immutableScope),
          );
        });
    },
    [canReadSelectedScope, client, refreshAuthorityAfterForbidden, selectedOrgId, selectedProjectId],
  );
  const live = useLiveRefresh({
    subscribe,
    active: canReadSelectedScope,
    onChange: () => {
      void refreshDashboard(desiredScopeRef.current, true);
      refreshCurrentDetailAutomatically();
    },
  });

  const canProjectReadOrSubmit = canReadSelectedScope || capabilities.submitWorkloads;
  const sectionAvailability: SectionAvailability = {
    workloads: canProjectReadOrSubmit,
    workflows: canProjectReadOrSubmit,
    inference: canProjectReadOrSubmit,
    evaluations: canProjectReadOrSubmit,
    runs: canProjectReadOrSubmit,
    experiments: canProjectReadOrSubmit,
    research: canProjectReadOrSubmit,
    budgets: canReadSelectedScope,
    fleet: capabilities.manageFleet && (data?.access.fleetInventory ?? true),
    capacity: capabilities.manageFleet,
    billing: capabilities.manageFleet,
    audit: canReadSelectedScope,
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
  const selectedScopeIdentity = selectedScope ? scopeKey(selectedScope) : "authority-pending";

  useEffect(() => {
    if (!detailRouteId || error) {
      detailAbortRef.current?.abort();
      detailRequestRef.current += 1;
      setLoadingDetail(false);
      setSelectedWorkload(null);
      setDetailAuthority(null);
      if (!routeDetailId || detailFailureRef.current?.workloadId !== routeDetailId) updateDetailFailure(null);
      return;
    }
    if (detailFailureRef.current?.workloadId === detailRouteId) {
      setLoadingDetail(false);
      return;
    }
    if (selectedWorkload?.id === detailRouteId) return;
    void loadWorkloadDetail(detailRouteId);
  }, [
    detailFailure,
    detailRouteId,
    error,
    loadWorkloadDetail,
    routeDetailId,
    selectedScopeIdentity,
    selectedWorkload?.id,
    updateDetailFailure,
  ]);

  useVisibilityPolling(
    refreshCurrentDetailAutomatically,
    REFRESH_INTERVAL_MS,
    detailRouteId !== undefined && error === null && hasAnyRead(authority),
  );

  useEffect(() => {
    if (!toast) return;
    const timeout = globalThis.setTimeout(() => setToast(null), 3200);
    return () => globalThis.clearTimeout(timeout);
  }, [toast]);

  const notify = useCallback((message: string) => setToast({ message }), []);
  const goToSection = (section: Section) => navigate({ section });
  const openWorkload = (id: string) => navigate({ section: "workloads", workloadId: id });
  const openWorkflow = (id: string) => navigate({ section: "workflows", workflowId: id });
  const openRun = (runId: string) => navigate({ section: "runs", runId });
  const openCompare = (compareIds: string[]) => navigate({ section: "runs", compareIds });
  const openExperiment = (experimentId: string) => navigate({ section: "experiments", experimentId });

  const openSubmit = (options?: {
    initialTab?: "command" | "easydel";
    initialMode?: EasyDeLWorkflowMode;
    editingWorkflow?: EditingWorkflowContext | null;
  }) => {
    const current = snapshotRef.current;
    if (!current.selectedScope) return;
    const immutableScope = scopeSnapshot(current.selectedScope);
    if (!capabilitiesForResource(current.authority, immutableScope.orgId, immutableScope.projectId).submitWorkloads)
      return;
    const interaction: SubmitInteraction = {
      id: ++submitInteractionSequenceRef.current,
      scope: immutableScope,
      epoch: scopeEpochRef.current,
      initialTab: options?.initialTab ?? "command",
      initialMode: options?.initialMode,
      editingWorkflow: options?.editingWorkflow ?? null,
    };
    submitInteractionRef.current = interaction;
    setSubmitInteraction(interaction);
    setAvailableShapes({ shapes: [], loading: true, error: null });
    withAuthorityRefresh(() => client.listAvailableShapes(immutableScope, scopeOperationAbortRef.current.signal))
      .then((shapes) => {
        if (submitInteractionRef.current?.id === interaction.id)
          setAvailableShapes({ shapes, loading: false, error: null });
      })
      .catch((shapesError: unknown) => {
        if (submitInteractionRef.current?.id !== interaction.id) return;
        setAvailableShapes({
          shapes: [],
          loading: false,
          error: shapesError instanceof Error ? shapesError.message : "Unable to read what this scope can run on",
        });
      });
  };

  const editWorkflowInStudio = (detail: WorkflowDetailResponse) =>
    openSubmit({
      initialTab: "easydel",
      editingWorkflow: { workflow: detail.workflow, revision: detail.latest_revision },
    });

  const selectScope = (scope: EffectiveProjectScope) => {
    if (!authority || scopeKey(scope) === (selectedScope ? scopeKey(selectedScope) : "")) return;
    const immutableScope = scopeSnapshot(scope);
    saveSelectedScope(immutableScope);
    desiredScopeRef.current = immutableScope;
    dashboardAbortRef.current?.abort();
    dashboardRequestRef.current += 1;
    invalidateScopeOperations();
    const next = { authority, selectedScope: scope, data: null };
    snapshotRef.current = next;
    setSnapshot(next);
    resetTransientPresentation(null);
    setRefreshWarning(null);
    setError(null);
    navigate({ section: "overview" });
    void refreshDashboard(immutableScope);
  };

  const mutationIsCurrent = (epoch: number, scope: AuthScope) =>
    mountedRef.current &&
    scopeEpochRef.current === epoch &&
    snapshotRef.current.selectedScope !== null &&
    scopeKey(snapshotRef.current.selectedScope) === scopeKey(scope);

  const fleetScope = selectedScope ? scopeSnapshot(selectedScope) : configuredScope();
  const fleetOrg = fleetScope.orgId;
  const fleetProject = fleetScope.projectId;

  const requireFleetManage = () => {
    if (!capabilitiesForResource(snapshotRef.current.authority, fleetOrg, fleetProject).manageFleet) {
      throw new ApiError("This session may not manage fleet capacity", 403);
    }
  };

  const requireProjectScope = () => {
    const current = snapshotRef.current;
    if (!current.selectedScope) throw new ApiError("No project scope is selected");
    const immutableScope = scopeSnapshot(current.selectedScope);
    if (!capabilitiesForResource(current.authority, immutableScope.orgId, immutableScope.projectId).manageProject) {
      throw new ApiError("This scope is read-only", 403);
    }
    return immutableScope;
  };

  const submitWorkload = async (input: SubmitWorkloadInput, interaction: SubmitInteraction) => {
    const current = snapshotRef.current;
    const immutableScope = scopeSnapshot(interaction.scope);
    if (
      submitInteractionRef.current?.id !== interaction.id ||
      interaction.epoch !== scopeEpochRef.current ||
      !current.selectedScope ||
      scopeKey(current.selectedScope) !== scopeKey(immutableScope)
    ) {
      throw new ApiError("The project scope changed; reopen the submission form", 409);
    }
    if (!capabilitiesForResource(current.authority, immutableScope.orgId, immutableScope.projectId).submitWorkloads) {
      throw new ApiError("This scope does not accept workload submissions", 403);
    }
    const epoch = interaction.epoch;
    try {
      const workload = await client.submitWorkload(input, immutableScope, scopeOperationAbortRef.current.signal);
      if (!mutationIsCurrent(epoch, immutableScope)) return workload;
      if (permissionsForResource(current.authority, immutableScope.orgId, immutableScope.projectId).includes("read")) {
        updateSnapshot((latest) => ({
          ...latest,
          data: latest.data
            ? { ...latest.data, workloads: [workload, ...latest.data.workloads.filter((i) => i.id !== workload.id)] }
            : latest.data,
        }));
        setSelectedWorkload(workload);
        setDetailAuthority(current.authority);
        setSubmissionAcknowledgement(null);
        openWorkload(workload.id);
      } else {
        setSubmissionAcknowledgement({
          id: workload.id,
          name: workload.name,
          orgId: workload.org,
          projectId: workload.project,
        });
        navigate({ section: "workloads" });
      }
      setToast({ message: `${workload.name} submitted to the ${workload.priority} band` });
      return workload;
    } catch (err) {
      await refreshAuthorityAfterForbidden(err, mutationIsCurrent(epoch, immutableScope));
      throw err;
    }
  };

  const refreshFleet = async () => {
    if (!(await refreshDashboard(desiredScopeRef.current, true)))
      throw new Error("Fleet inventory refresh did not complete");
  };

  const runFleetMutation = async (fn: (signal: AbortSignal) => Promise<unknown>) => {
    requireFleetManage();
    await withAuthorityRefresh(() => fn(scopeOperationAbortRef.current.signal));
    await refreshFleet();
  };

  const drainCell = (cellId: string) => runFleetMutation((s) => client.drainCell(cellId, s));
  const deleteCell = (cellId: string, options?: { force?: boolean }) =>
    runFleetMutation((s) => client.deleteCell(cellId, s, options));
  const stopFleet = (fleetName: string) => runFleetMutation((s) => client.disableFleet(fleetName, s));

  const saveBudget = async (input: BudgetPutInput) => {
    const immutableScope = requireProjectScope();
    const epoch = scopeEpochRef.current;
    try {
      const saved = await client.putBudget({ ...input, ...immutableScope }, scopeOperationAbortRef.current.signal);
      if (mutationIsCurrent(epoch, immutableScope)) {
        updateSnapshot((latest) => ({
          ...latest,
          data: latest.data
            ? { ...latest.data, budgets: [saved, ...latest.data.budgets.filter((i) => i.id !== saved.id)] }
            : latest.data,
        }));
        notify(`Budget saved for ${saved.owner}`);
      }
      return saved;
    } catch (err) {
      await refreshAuthorityAfterForbidden(err, mutationIsCurrent(epoch, immutableScope));
      throw err;
    }
  };

  const updatePolicy = async (policy: SchedulingPolicy, update: boolean | PolicyUpdatePatch) => {
    const immutableScope = requireProjectScope();
    const epoch = scopeEpochRef.current;
    try {
      const updated = await client.updatePolicy(policy, update, immutableScope, scopeOperationAbortRef.current.signal);
      if (mutationIsCurrent(epoch, immutableScope)) {
        updateSnapshot((latest) => ({
          ...latest,
          data: latest.data
            ? {
                ...latest.data,
                policies: latest.data.policies.some((i) => i.id === updated.id)
                  ? latest.data.policies.map((i) => (i.id === updated.id ? updated : i))
                  : [...latest.data.policies, updated],
              }
            : latest.data,
        }));
        notify(
          typeof update === "boolean"
            ? `${updated.name} ${updated.preemptionEnabled ? "enabled" : "disabled"}`
            : update.crossRegionTransferPolicy !== undefined
              ? `${updated.name} cross-region transfer: ${crossRegionPolicyLabel(updated.crossRegionTransferPolicy)}`
              : `${updated.name} updated`,
        );
      }
      return updated;
    } catch (err) {
      await refreshAuthorityAfterForbidden(err, mutationIsCurrent(epoch, immutableScope));
      throw err;
    }
  };

  const operateWorkload = async (action: "cancel" | "checkpoint" | "retry" | "kick") => {
    const workload = selectedWorkload;
    if (!workload) return;
    const immutableScope = { orgId: workload.org, projectId: workload.project };
    const selectedSnap = snapshotRef.current.selectedScope
      ? scopeSnapshot(snapshotRef.current.selectedScope)
      : immutableScope;
    if (!capabilitiesForResource(detailAuthority, immutableScope.orgId, immutableScope.projectId).operateWorkloads)
      return;
    const epoch = scopeEpochRef.current;
    try {
      const updated = await client.workloadAction(
        workload.id,
        action,
        immutableScope,
        scopeOperationAbortRef.current.signal,
      );
      if (!mutationIsCurrent(epoch, selectedSnap)) return;
      if (detailRouteIdRef.current === workload.id) setSelectedWorkload(updated);
      if (scopeKey(immutableScope) === scopeKey(selectedSnap)) {
        updateSnapshot((latest) => ({
          ...latest,
          data: latest.data
            ? { ...latest.data, workloads: latest.data.workloads.map((i) => (i.id === updated.id ? updated : i)) }
            : latest.data,
        }));
      }
      if (detailRouteIdRef.current === workload.id) notify(`${action} requested for ${updated.name}`);
    } catch (err) {
      await refreshAuthorityAfterForbidden(err, mutationIsCurrent(epoch, selectedSnap));
      if (mutationIsCurrent(epoch, selectedSnap) && detailRouteIdRef.current === workload.id) {
        setToast({ message: err instanceof Error ? err.message : `Unable to ${action} workload`, error: true });
      }
    }
  };

  // Stable scope-bound API handlers rebuilt only when client, scope primitives, or fleet capability change.
  const api = useMemo(() => {
    const s: AuthScope = { orgId: fleetOrg, projectId: fleetProject };
    const guard = withAuthorityRefresh;
    return {
      loadUsage: (sig: AbortSignal) => guard(() => client.getProjectUsage(s, sig)),
      loadPools: (sig: AbortSignal) => guard(() => client.listCapacityPools(s, sig)),
      loadWarmth: (sig: AbortSignal) => guard(() => client.getWarmth(s, sig)),
      loadBilling: (sig: AbortSignal) => guard(() => client.getBilling(s, sig)),
      loadLaunchLatency: (sig: AbortSignal) => guard(() => client.getLaunchLatency(s, sig)),
      loadFleetLeases: (sig: AbortSignal) => guard(() => client.listFleetLeases(sig)),
      loadQuota: (sig: AbortSignal, opts?: { refresh?: boolean; project?: string }) =>
        guard(() => client.getTpuQuota(s, sig, opts)),
      loadCapacityEvents: (sig: AbortSignal) => guard(() => client.listCapacityEvents(200, sig)),
      loadGovernanceSummary: (sig: AbortSignal) =>
        typeof client.getGovernanceSummary === "function" ? client.getGovernanceSummary(sig) : Promise.resolve(null),
      // Tracking & collaboration (keep tracking 401/403 local rather than fencing plane authority).
      loadRuns: (sig: AbortSignal) => client.listRuns({}, s, sig),
      loadCollaborationFeed: (sig: AbortSignal) => client.getCollaborationFeed(30, s, sig),
      compareRuns: (input: RunCompareInput, sig: AbortSignal) => client.compareRuns(input, s, sig),
      updateRunSharing: (runId: string, patch: RunSharingPatch) => client.updateRunSharing(runId, patch, s),
      loadExperiments: (sig?: AbortSignal) => client.listExperiments({}, s, sig),
      createExperiment: (input: ExperimentCreateInput) => client.createExperiment(input, s),
      updateExperiment: (id: string, patch: ExperimentUpdatePatch) => client.updateExperiment(id, patch, s),
      deleteExperiment: (id: string) => client.deleteExperiment(id, s),
      loadExperimentLeaderboard: (id: string, sig: AbortSignal) => client.getExperimentLeaderboard(id, s, sig),
      loadNotes: (type: "run" | "experiment", id: string, sig: AbortSignal) => client.listNotes(type, id, s, sig),
      createNote: (input: CollaborationNoteInput) => client.createNote(input, s),
      deleteNote: (id: string) => client.deleteNote(id, s),
      loadRun: (id: string, sig: AbortSignal) => client.getRun(id, s, sig),
      loadRunSeries: (id: string, opts: RunSeriesOptions, sig: AbortSignal) => client.getRunSeries(id, opts, s, sig),
      loadRunHistograms: (id: string, opts: RunHistogramsOptions, sig: AbortSignal) =>
        client.getRunHistograms(id, opts, s, sig),
      loadRunEpisodes: (id: string, opts: RunEpisodesOptions, sig: AbortSignal) =>
        client.listRunEpisodes(id, opts, s, sig),
      loadEpisodeCurve: (id: string, opts: EpisodeCurveOptions, sig: AbortSignal) =>
        client.getEpisodeCurve(id, opts, s, sig),
      loadEpisodeBreakdown: (id: string, opts: EpisodeBreakdownOptions, sig: AbortSignal) =>
        client.getEpisodeBreakdown(id, opts, s, sig),
      loadRollouts: (id: string, opts: RunRolloutsOptions, sig: AbortSignal) =>
        client.listRunRollouts(id, opts, s, sig),
      loadRollout: (id: string, itemId: string, sig: AbortSignal) => client.getRunRollout(id, itemId, s, sig),
      loadCompletions: (id: string, opts: RunCompletionsOptions, sig: AbortSignal) =>
        client.listRunCompletions(id, opts, s, sig),
      loadCompletion: (id: string, itemId: string, sig: AbortSignal) => client.getRunCompletion(id, itemId, s, sig),
      loadCompletionStats: (id: string, opts: CompletionStatsOptions, sig: AbortSignal) =>
        client.getCompletionStats(id, opts, s, sig),
      loadTable: (id: string, opts: RunTableOptions, sig: AbortSignal) => client.getRunTable(id, opts, s, sig),
      loadMedia: (id: string, opts: RunMediaOptions, sig: AbortSignal) => client.listRunMedia(id, opts, s, sig),
      loadBlob: (id: string, digest: string, sig: AbortSignal) => client.fetchRunBlob(id, digest, s, sig),
      // Workflows, EasyDeL & Evaluations.
      loadWorkflows: (opts: WorkflowListOptions, sig: AbortSignal) => guard(() => client.listWorkflows(opts, s, sig)),
      loadWorkflowDetail: (id: string, sig?: AbortSignal) => guard(() => client.getWorkflow(id, s, sig)),
      loadWorkflowRevisions: (id: string, sig?: AbortSignal) => guard(() => client.listWorkflowRevisions(id, s, sig)),
      loadWorkflowRevision: (id: string, v: number, sig?: AbortSignal) =>
        guard(() => client.getWorkflowRevision(id, v, s, sig)),
      loadWorkflowLaunches: (id: string, sig: AbortSignal) => guard(() => client.listWorkflowLaunches(id, 50, s, sig)),
      loadWorkflowDiff: (
        id: string,
        opts: { from_version?: number; to_version?: number; against?: "fork_parent" },
        sig: AbortSignal,
      ) => guard(() => client.diffWorkflow(id, opts, s, sig)),
      renderEasyDeL: (input: EasyDeLRenderRequest, sig?: AbortSignal) =>
        guard(() => client.renderEasyDeLWorkflow(input, s, sig)),
      validateEasyDeL: (input: EasyDeLValidateRequest, sig?: AbortSignal) =>
        guard(() => client.validateEasyDeLWorkflow(input, s, sig)),
      createWorkflow: (input: WorkflowCreateRequest) => guard(() => client.createWorkflow(input, s)),
      patchWorkflow: (id: string, patch: WorkflowPatchRequest) => guard(() => client.updateWorkflow(id, patch, s)),
      deleteWorkflow: (id: string, hard = false) => guard(() => client.deleteWorkflow(id, hard, s)),
      forkWorkflow: (id: string) => guard(() => client.forkWorkflow(id, {}, s)),
      launchWorkflow: (id: string, input: WorkflowLaunchRequest) => guard(() => client.launchWorkflow(id, input, s)),
      loadWorkflowShapes: () => guard(() => client.listAvailableShapes(s)),
      loadEasyDeLCatalog: (sig?: AbortSignal) => guard(() => client.getEasyDeLCatalog(sig)),
      loadEvaluations: (opts?: { limit?: number }, sig?: AbortSignal) =>
        guard(() => client.listEvaluations(opts, s, sig)),
      kickoffEvaluation: (input: EvalKickoffRequest) => guard(() => client.kickoffEvaluation(input, s)),
      // Research.
      loadResearchPlans: (sig: AbortSignal) => guard(() => client.listResearchPlans(undefined, sig)),
      loadResearchPlan: (id: string, sig: AbortSignal) => guard(() => client.getResearchPlan(id, sig)),
      approveResearchPlan: (id: string) => guard(() => client.approveResearchPlan(id)),
      stopResearchPlan: (id: string) => guard(() => client.stopResearchPlan(id)),
      // Inference deployments.
      loadInferenceDeployments: (sig?: AbortSignal) =>
        typeof client.listInferenceDeployments === "function"
          ? guard(() => client.listInferenceDeployments(capabilities.manageFleet ? null : s, sig))
          : Promise.resolve([]),
      loadInferenceDeploymentDetail: (id: string, sig?: AbortSignal) =>
        guard(() => client.getInferenceDeployment(id, 50, sig)),
      createInferenceDeployment: (input: InferenceDeploymentCreateRequest) =>
        guard(() => client.createInferenceDeployment(input, s)),
      updateInferenceDeployment: (id: string, patch: InferenceDeploymentUpdateRequest) =>
        guard(() => client.updateInferenceDeployment(id, patch)),
      scaleInferenceDeployment: (id: string, input: InferenceDeploymentScaleRequest) =>
        guard(() => client.scaleInferenceDeployment(id, input)),
      pauseInferenceDeployment: (id: string) => guard(() => client.pauseInferenceDeployment(id)),
      resumeInferenceDeployment: (id: string) => guard(() => client.resumeInferenceDeployment(id)),
      deleteInferenceDeployment: (id: string) => guard(() => client.deleteInferenceDeployment(id)),
      revealInferenceApiKey: (id: string) => guard(() => client.revealInferenceApiKey(id)),
      rotateInferenceApiKey: (id: string) => guard(() => client.rotateInferenceApiKey(id)),
      drainInferenceReplica: (id: string, replicaId: string, reason?: string) =>
        guard(() => client.drainInferenceReplica(id, replicaId, reason)),
    };
  }, [capabilities.manageFleet, client, fleetOrg, fleetProject, withAuthorityRefresh]);

  const easydelBridge = useMemo<EasyDeLSubmitBridge | undefined>(() => {
    if (typeof client.getEasyDeLCatalog !== "function") return undefined;
    const s = { orgId: fleetOrg, projectId: fleetProject };
    return {
      getCatalog: (sig) => client.getEasyDeLCatalog(sig),
      getTrainerSchema: (trainerId, sig) => client.getEasyDeLTrainerSchema(trainerId, sig),
      validate: api.validateEasyDeL,
      render: api.renderEasyDeL,
      listWorkflows: (sig) => client.listWorkflows({ limit: 50 }, s, sig),
      getWorkflow: api.loadWorkflowDetail,
      createWorkflow: api.createWorkflow,
      updateWorkflow: api.patchWorkflow,
      launchWorkflow: api.launchWorkflow,
    };
  }, [api, client, fleetOrg, fleetProject]);

  const explanationOrg = selectedWorkload?.org ?? fleetOrg;
  const explanationProject = selectedWorkload?.project ?? fleetProject;
  const workloadDetailApi = useMemo(() => {
    const s = { orgId: explanationOrg, projectId: explanationProject };
    return {
      loadExplanation: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.explainWorkload(id, s, sig)),
      loadCost: (id: string, sig: AbortSignal) => withAuthorityRefresh(() => client.getWorkloadCost(id, s, sig)),
    };
  }, [client, explanationOrg, explanationProject, withAuthorityRefresh]);

  const followedWorkloadId = selectedWorkload?.id;
  const followWorkloadLogs = useCallback(
    (handlers: LogFollowHandlers, signal: AbortSignal) =>
      followedWorkloadId
        ? withAuthorityRefresh(() => client.followWorkloadLogs(followedWorkloadId, handlers, signal))
        : Promise.resolve(),
    [client, followedWorkloadId, withAuthorityRefresh],
  );

  const browserIdentity = identityProvider();
  const serverIdentity: AuthIdentity | undefined =
    !browserIdentity && authority?.subject
      ? {
          displayName: authority.displayName ?? authority.subject,
          detail: "",
          mode: isOidcConfigured() ? "oidc" : "development",
          roles: [],
          scope: configuredScope(),
          capabilities,
        }
      : undefined;
  const resolvedIdentity = browserIdentity ?? serverIdentity;
  const identity: AuthIdentity | undefined = resolvedIdentity
    ? {
        ...resolvedIdentity,
        displayName:
          authority?.displayName ?? resolvedIdentity.displayName ?? authority?.subject ?? "Authenticated user",
        detail: selectedScope
          ? `${selectedScope.orgId}/${selectedScope.projectId}${selectedScope.roles.length ? ` · ${selectedScope.roles.join(", ")}` : ""}`
          : "Authority pending server verification",
        roles: selectedScope?.roles ?? [],
        scope: selectedScope ?? resolvedIdentity.scope,
        capabilities,
      }
    : undefined;

  const detailCapabilities = selectedWorkload
    ? capabilitiesForResource(detailAuthority ?? authority, selectedWorkload.org, selectedWorkload.project)
    : capabilities;
  const canOpenRuns = sectionAvailability.runs !== false;
  const canOpenWorkflows = sectionAvailability.workflows !== false;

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
              updateDetailFailure(null);
            }}
          />
        );
      }
      if (loadingDetail || selectedWorkload?.id !== activeRoute.workloadId) return <LoadingState />;
      return (
        <WorkloadDetailPage
          workload={selectedWorkload}
          onBack={() => goToSection("workloads")}
          onAction={(action: "cancel" | "checkpoint" | "retry" | "kick") => void operateWorkload(action)}
          canOperate={detailCapabilities.operateWorkloads}
          loadExplanation={workloadDetailApi.loadExplanation}
          loadCost={workloadDetailApi.loadCost}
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
            onBack={() => goToSection("runs")}
            onOpenRun={openRun}
            refreshRevision={auxiliaryRefreshRevision}
          />
        ) : "runId" in activeRoute ? (
          <RunDetailPage
            key={activeRoute.runId}
            runId={activeRoute.runId}
            loadRun={api.loadRun}
            loadSeries={api.loadRunSeries}
            tab={activeRoute.tab ?? "charts"}
            onTabChange={(tab: NonNullable<Extract<Route, { runId: string }>["tab"]>) =>
              navigate({ section: "runs", runId: activeRoute.runId, tab })
            }
            loadHistograms={api.loadRunHistograms}
            loadEpisodes={api.loadRunEpisodes}
            loadEpisodeCurve={api.loadEpisodeCurve}
            loadEpisodeBreakdown={api.loadEpisodeBreakdown}
            loadRollouts={api.loadRollouts}
            loadRollout={api.loadRollout}
            loadCompletions={api.loadCompletions}
            loadCompletion={api.loadCompletion}
            loadCompletionStats={api.loadCompletionStats}
            loadTable={api.loadTable}
            loadMedia={api.loadMedia}
            loadBlob={api.loadBlob}
            onBack={() => goToSection("runs")}
            onOpenWorkload={openWorkload}
            currentSubject={authority?.subject}
            canAdminister={capabilities.manageProject || capabilities.manageFleet}
            loadExperiments={typeof client.listExperiments === "function" ? api.loadExperiments : undefined}
            onUpdateRunSharing={typeof client.updateRunSharing === "function" ? api.updateRunSharing : undefined}
            onCompareWith={openCompare}
            onOpenExperiment={openExperiment}
            onOpenWorkflow={canOpenWorkflows ? openWorkflow : undefined}
            loadNotes={typeof client.listNotes === "function" ? api.loadNotes : undefined}
            onCreateNote={typeof client.createNote === "function" ? api.createNote : undefined}
            onDeleteNote={typeof client.deleteNote === "function" ? api.deleteNote : undefined}
            onNotify={notify}
            refreshRevision={auxiliaryRefreshRevision}
          />
        ) : (
          <RunsPage
            loadRuns={api.loadRuns}
            loadFeed={typeof client.getCollaborationFeed === "function" ? api.loadCollaborationFeed : undefined}
            onOpenRun={openRun}
            onCompareRuns={openCompare}
            onOpenExperiment={openExperiment}
            currentSubject={authority?.subject}
            refreshRevision={auxiliaryRefreshRevision}
          />
        );
      case "experiments":
        return "experimentId" in activeRoute ? (
          <ExperimentDetailPage
            key={activeRoute.experimentId}
            experimentId={activeRoute.experimentId}
            loadLeaderboard={api.loadExperimentLeaderboard}
            onUpdateExperiment={api.updateExperiment}
            onDeleteExperiment={api.deleteExperiment}
            loadNotes={api.loadNotes}
            onCreateNote={api.createNote}
            onDeleteNote={api.deleteNote}
            onBack={() => goToSection("experiments")}
            onOpenRun={openRun}
            onCompareRuns={openCompare}
            currentSubject={authority?.subject}
            canAdminister={capabilities.manageProject || capabilities.manageFleet}
            onNotify={notify}
            refreshRevision={auxiliaryRefreshRevision}
          />
        ) : (
          <ExperimentsPage
            loadExperiments={api.loadExperiments}
            loadFeed={typeof client.getCollaborationFeed === "function" ? api.loadCollaborationFeed : undefined}
            onCreateExperiment={api.createExperiment}
            onOpenExperiment={openExperiment}
            onOpenRun={openRun}
            refreshRevision={auxiliaryRefreshRevision}
          />
        );
      case "research":
        return "planId" in activeRoute ? (
          <ResearchPlanPage
            key={activeRoute.planId}
            planId={activeRoute.planId}
            loadPlan={api.loadResearchPlan}
            onBack={() => goToSection("research")}
            onOpenWorkload={openWorkload}
            approve={api.approveResearchPlan}
            stop={api.stopResearchPlan}
            currentSubject={authority?.subject}
            canAdminister={capabilities.manageFleet}
            refreshRevision={auxiliaryRefreshRevision}
          />
        ) : (
          <ResearchPage
            loadPlans={api.loadResearchPlans}
            onOpenPlan={(planId: string) => navigate({ section: "research", planId })}
            refreshRevision={auxiliaryRefreshRevision}
          />
        );
      case "workflows":
        return "workflowId" in activeRoute ? (
          <WorkflowDetailPage
            key={activeRoute.workflowId}
            workflowId={activeRoute.workflowId}
            tab={activeRoute.tab ?? "graph"}
            initialDiffQuery={activeRoute.diffQuery}
            onTabChange={(
              tab: NonNullable<Extract<Route, { workflowId: string }>["tab"]>,
              diffQuery?: Extract<Route, { workflowId: string }>["diffQuery"],
            ) =>
              navigate({
                section: "workflows",
                workflowId: activeRoute.workflowId,
                tab,
                ...(diffQuery ? { diffQuery } : {}),
              })
            }
            loadDetail={api.loadWorkflowDetail}
            loadRevisions={api.loadWorkflowRevisions}
            loadRevision={api.loadWorkflowRevision}
            loadLaunches={api.loadWorkflowLaunches}
            loadDiff={api.loadWorkflowDiff}
            renderWorkflow={api.renderEasyDeL}
            onPatchWorkflow={api.patchWorkflow}
            onDeleteWorkflow={api.deleteWorkflow}
            onForkWorkflow={api.forkWorkflow}
            onLaunchWorkflow={api.launchWorkflow}
            loadShapes={api.loadWorkflowShapes}
            onBack={() => goToSection("workflows")}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onOpenRun={canOpenRuns ? openRun : undefined}
            onCompareRuns={canOpenRuns ? openCompare : undefined}
            onEditInGraph={editWorkflowInStudio}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxiliaryRefreshRevision}
          />
        ) : (
          <WorkflowsPage
            loadWorkflows={api.loadWorkflows}
            loadWorkflowDetail={api.loadWorkflowDetail}
            loadWorkflowRevisions={api.loadWorkflowRevisions}
            loadWorkflowRevision={api.loadWorkflowRevision}
            onForkWorkflow={api.forkWorkflow}
            onLaunchWorkflow={api.launchWorkflow}
            loadShapes={api.loadWorkflowShapes}
            onOpenWorkflow={openWorkflow}
            onCreateWorkflow={() => openSubmit({ initialTab: "easydel" })}
            onEditWorkflow={editWorkflowInStudio}
            onOpenWorkload={openWorkload}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxiliaryRefreshRevision}
          />
        );
      case "inference":
        return "deploymentId" in activeRoute ? (
          <InferenceDetailPage
            deploymentId={activeRoute.deploymentId}
            loadDetail={api.loadInferenceDeploymentDetail}
            loadShapes={api.loadWorkflowShapes}
            onUpdate={api.updateInferenceDeployment}
            onScale={api.scaleInferenceDeployment}
            onPause={api.pauseInferenceDeployment}
            onResume={api.resumeInferenceDeployment}
            onDelete={api.deleteInferenceDeployment}
            onRevealKey={api.revealInferenceApiKey}
            onRotateKey={api.rotateInferenceApiKey}
            onDrainReplica={api.drainInferenceReplica}
            onBack={() => navigate({ section: "inference" })}
            onOpenWorkload={openWorkload}
            onNotify={notify}
          />
        ) : (
          <InferencePage
            workloads={data.workloads}
            loadWorkflows={api.loadWorkflows}
            loadWorkflowDetail={api.loadWorkflowDetail}
            loadWorkflowRevisions={api.loadWorkflowRevisions}
            loadWorkflowRevision={api.loadWorkflowRevision}
            onLaunchWorkflow={api.launchWorkflow}
            loadShapes={api.loadWorkflowShapes}
            onCreateServeWorkflow={() => openSubmit({ initialTab: "easydel", initialMode: "serve" })}
            onEditWorkflow={editWorkflowInStudio}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onAttachEvals={(target: { inferenceWorkflowId?: string; endpointUrl?: string; servedModel?: string }) =>
              navigate({ section: "evaluations", ...target })
            }
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxiliaryRefreshRevision}
            loadInferenceDeployments={api.loadInferenceDeployments}
            onCreateInferenceDeployment={api.createInferenceDeployment}
            onOpenInferenceDeployment={(deploymentId: string) => navigate({ section: "inference", deploymentId })}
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
            loadCatalog={api.loadEasyDeLCatalog}
            loadWorkflows={api.loadWorkflows}
            loadWorkflowDetail={api.loadWorkflowDetail}
            loadEvaluations={api.loadEvaluations}
            loadShapes={api.loadWorkflowShapes}
            loadExperiments={typeof client.listExperiments === "function" ? api.loadExperiments : undefined}
            onKickoffEvaluation={api.kickoffEvaluation}
            onCreateServeWorkflow={() => openSubmit({ initialTab: "easydel", initialMode: "serve" })}
            onOpenWorkflow={openWorkflow}
            onOpenWorkload={openWorkload}
            onOpenRun={canOpenRuns ? openRun : undefined}
            onCompareRuns={canOpenRuns ? openCompare : undefined}
            onNotify={notify}
            canSubmit={capabilities.submitWorkloads}
            refreshRevision={auxiliaryRefreshRevision}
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
            loadFleetLeases={
              capabilities.manageFleet && typeof client.listFleetLeases === "function" ? api.loadFleetLeases : undefined
            }
            onOpenWorkload={openWorkload}
            onDrainCell={capabilities.manageFleet ? drainCell : undefined}
            onDeleteCell={capabilities.manageFleet ? deleteCell : undefined}
            onStopFleet={capabilities.manageFleet ? stopFleet : undefined}
            attachmentClient={
              capabilities.manageFleet && (client.forceDemo || localAttachmentsAvailable()) ? client : undefined
            }
            initScriptClient={capabilities.manageFleet ? client : undefined}
            loadPools={api.loadPools}
            refreshRevision={auxiliaryRefreshRevision}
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
        return (
          <BillingPage
            loadBilling={api.loadBilling}
            loadUsage={api.loadUsage}
            refreshRevision={auxiliaryRefreshRevision}
          />
        );
      case "budgets":
        return (
          <BudgetsPage
            budgets={data.budgets}
            policies={data.policies}
            onPolicyToggle={(policy: SchedulingPolicy, enabled: boolean) => updatePolicy(policy, enabled)}
            onCrossRegionPolicyChange={(
              policy: SchedulingPolicy,
              crossRegionTransferPolicy: SchedulingPolicy["crossRegionTransferPolicy"],
            ) => updatePolicy(policy, { crossRegionTransferPolicy })}
            onPolicyUpdate={(policy: SchedulingPolicy, patch: PolicyUpdatePatch) => updatePolicy(policy, patch)}
            onSaveBudget={saveBudget}
            orgId={fleetOrg}
            projectId={fleetProject}
            canManageProject={capabilities.manageProject}
          />
        );
      case "audit":
        return (
          <AuditPage
            events={data.auditEvents}
            onAction={notify}
            onOpenWorkload={openWorkload}
            onNavigate={goToSection}
          />
        );
      case "settings":
        return (
          <SettingsPage
            client={client}
            teamMode={isTeamMode()}
            canManageFleet={capabilities.manageFleet}
            defaultOrg={selectedScope?.orgId ?? configuredScope().orgId}
            defaultProject={selectedScope?.projectId ?? configuredScope().projectId}
            onProvidersChanged={bumpAssistantProviders}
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
              capabilities.manageFleet && typeof client.getGovernanceSummary === "function"
                ? api.loadGovernanceSummary
                : undefined
            }
            refreshRevision={auxiliaryRefreshRevision}
            onOpenWorkload={openWorkload}
            onShowWorkloads={() => goToSection("workloads")}
            onShowAudit={sectionAvailability.audit === false ? undefined : () => goToSection("audit")}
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
          onOpenSettings={sectionAvailability.settings ? () => goToSection("settings") : undefined}
          onOpenWorkload={openWorkload}
          providersRevision={assistantProvidersRevision}
          currentSubject={authority?.subject}
        />
      </Suspense>
    ) : null;

  return (
    <>
      <Shell
        route={activeRoute}
        mobileNavigationOpen={mobileNavigationOpen}
        onMobileNavigationChange={setMobileNavigationOpen}
        onNavigate={goToSection}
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
        live={canReadSelectedScope ? live : undefined}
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
        <Fragment key={selectedScopeIdentity}>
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
          {submissionAcknowledgement && (
            <div className="submission-acknowledgement" role="status" aria-live="polite">
              <CheckCircle2 size={18} aria-hidden="true" />
              <span>
                <strong>Workload submitted</strong>
                {submissionAcknowledgement.name} ({submissionAcknowledgement.id}) was accepted for{" "}
                {submissionAcknowledgement.orgId}/{submissionAcknowledgement.projectId}. This role cannot read workload
                detail.
              </span>
              <button
                className="icon-button icon-button-small"
                type="button"
                aria-label="Dismiss submission acknowledgement"
                onClick={() => setSubmissionAcknowledgement(null)}
              >
                <X size={15} />
              </button>
            </div>
          )}
          <ErrorBoundary
            resetKey={`${selectedScopeIdentity}:${JSON.stringify(activeRoute)}`}
            onGoHome={() => goToSection("overview")}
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
          <SubmitWorkloadModal
            key={`${scopeKey(submitInteraction.scope)}:${submitInteraction.id}`}
            open
            project={submitInteraction.scope.projectId}
            shapes={availableShapes.shapes}
            loadingShapes={availableShapes.loading}
            shapesError={availableShapes.error}
            onClose={() => closeSubmitInteraction(submitInteraction.id)}
            onSubmit={(input: SubmitWorkloadInput) => submitWorkload(input, submitInteraction)}
            easydelBridge={easydelBridge}
            initialTab={submitInteraction.initialTab}
            initialMode={submitInteraction.initialMode}
            editingWorkflow={submitInteraction.editingWorkflow}
            onWorkflowSaved={(
              saved: { id: string; name: string; latest_version: number },
              launchedWorkload?: { id: string } | null,
            ) => {
              setAuxiliaryRefreshRevision((rev) => rev + 1);
              if (launchedWorkload) {
                notify(`Saved & launched ${saved.name} (v${saved.latest_version})`);
                openWorkload(launchedWorkload.id);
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
