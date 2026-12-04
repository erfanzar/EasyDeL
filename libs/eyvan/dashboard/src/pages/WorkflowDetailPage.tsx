// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Archive,
  ArrowLeft,
  Check,
  Code2,
  Copy,
  Download,
  GitCompareArrows,
  GitFork,
  LineChart,
  Pencil,
  Play,
  Workflow,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { workloadStatus } from "../api/client";
import { ErrorCard } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { StatusBadge } from "../components/StatusBadge";
import { WorkflowDiffView } from "../components/WorkflowDiffView";
import { WorkflowLineageGraph, type LineageSelection } from "../components/WorkflowLineageGraph";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import {
  BUILTIN_EASYDEL_CATALOG,
  EasyDeLExtensionsInspector,
  EasyDeLInfraAndRuntimeInspector,
  EasyDeLModelAndDataInspector,
  EasyDeLPipelineGraph,
  EasyDeLTrainerInspector,
  serializeYaml,
  type WorkflowNodeId,
} from "../components/easydel";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime, formatMoney } from "../lib/format";
import type { WorkflowTab } from "../routing";
import type {
  AvailableShape,
  EasyDeLRenderRequest,
  EasyDeLRenderResponse,
  WorkflowDeleteResponse,
  WorkflowDetailResponse,
  WorkflowDiffResponse,
  WorkflowForkResponse,
  WorkflowLaunchItem,
  WorkflowLaunchRequest,
  WorkflowLaunchResponse,
  WorkflowLaunchesResponse,
  WorkflowPatchRequest,
  WorkflowPatchResponse,
  WorkflowRevisionResponse,
  WorkflowRevisionsResponse,
  WorkflowVisibility,
} from "../types";
import { WorkflowVisibilityPill } from "./WorkflowsPage";

export interface WorkflowDetailPageProps {
  workflowId: string;
  tab?: WorkflowTab;
  initialDiffQuery?: { from?: number; to?: number; against?: "fork_parent" };
  onTabChange: (tab: WorkflowTab, diffQuery?: { from?: number; to?: number; against?: "fork_parent" }) => void;
  loadDetail: (workflowId: string, signal: AbortSignal) => Promise<WorkflowDetailResponse>;
  loadRevisions: (workflowId: string, signal: AbortSignal) => Promise<WorkflowRevisionsResponse>;
  loadRevision: (workflowId: string, version: number, signal?: AbortSignal) => Promise<WorkflowRevisionResponse>;
  loadLaunches: (workflowId: string, signal: AbortSignal) => Promise<WorkflowLaunchesResponse>;
  loadDiff: (
    workflowId: string,
    options: { from_version?: number; to_version?: number; against?: "fork_parent" },
    signal: AbortSignal,
  ) => Promise<WorkflowDiffResponse>;
  renderWorkflow: (input: EasyDeLRenderRequest, signal: AbortSignal) => Promise<EasyDeLRenderResponse>;
  onPatchWorkflow: (workflowId: string, patch: WorkflowPatchRequest) => Promise<WorkflowPatchResponse>;
  onDeleteWorkflow: (workflowId: string, hard?: boolean) => Promise<WorkflowDeleteResponse>;
  onForkWorkflow: (workflowId: string) => Promise<WorkflowForkResponse>;
  onLaunchWorkflow: (workflowId: string, input: WorkflowLaunchRequest) => Promise<WorkflowLaunchResponse>;
  loadShapes: () => Promise<AvailableShape[]>;
  onBack: () => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onOpenRun?: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  onEditInGraph: (detail: WorkflowDetailResponse) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

export function WorkflowDetailPage({
  workflowId,
  tab = "graph",
  initialDiffQuery,
  onTabChange,
  loadDetail,
  loadRevisions,
  loadRevision,
  loadLaunches,
  loadDiff,
  renderWorkflow,
  onPatchWorkflow,
  onDeleteWorkflow,
  onForkWorkflow,
  onLaunchWorkflow,
  loadShapes,
  onBack,
  onOpenWorkflow,
  onOpenWorkload,
  onOpenRun,
  onCompareRuns,
  onEditInGraph,
  onNotify,
  canSubmit = false,
  refreshRevision = 0,
}: WorkflowDetailPageProps) {
  const [detail, setDetail] = useState<WorkflowDetailResponse | null>(null);
  const [revisions, setRevisions] = useState<WorkflowRevisionsResponse["revisions"]>([]);
  const [launches, setLaunches] = useState<WorkflowLaunchItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedNode, setSelectedNode] = useState<WorkflowNodeId>("code");
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const [rerunOpen, setRerunOpen] = useState(false);
  const [shapes, setShapes] = useState<AvailableShape[]>([]);
  const [busy, setBusy] = useState(false);
  const [sharedWithInput, setSharedWithInput] = useState("");

  // Diff & Lineage state
  const [diffSelection, setDiffSelection] = useState<LineageSelection>(() =>
    initialDiffQuery?.against === "fork_parent"
      ? { against: "fork_parent" }
      : { fromVersion: initialDiffQuery?.from, toVersion: initialDiffQuery?.to },
  );
  const [diffData, setDiffData] = useState<WorkflowDiffResponse | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffError, setDiffError] = useState<string | null>(null);

  // Config & Generated Script tab state
  const [rendered, setRendered] = useState<EasyDeLRenderResponse | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const activeTab: WorkflowTab = tab === "diff" ? "lineage" : tab;

  const reloadAll = useCallback(
    (signal: AbortSignal) => {
      setLoading(true);
      setError(null);
      Promise.all([loadDetail(workflowId, signal), loadRevisions(workflowId, signal), loadLaunches(workflowId, signal)])
        .then(([d, r, l]) => {
          if (signal.aborted) return;
          setDetail(d);
          setRevisions(r.revisions);
          setLaunches(l.launches.length > 0 ? l.launches : d.recent_launches);
          setSharedWithInput(d.workflow.shared_with.join(", "));
          setDiffSelection((current) => {
            if (
              current.against === "fork_parent" ||
              current.fromVersion !== undefined ||
              current.toVersion !== undefined
            ) {
              return current;
            }
            if (d.workflow.latest_version > 1) {
              return { fromVersion: d.workflow.latest_version - 1, toVersion: d.workflow.latest_version };
            }
            if (d.fork_parent?.viewable) {
              return { against: "fork_parent" };
            }
            return { fromVersion: 1, toVersion: 1 };
          });
        })
        .catch((err: unknown) => {
          if (!signal.aborted) setError(err instanceof Error ? err.message : "Unable to load workflow");
        })
        .finally(() => {
          if (!signal.aborted) setLoading(false);
        });
    },
    [loadDetail, loadLaunches, loadRevisions, workflowId],
  );

  useEffect(() => {
    const controller = new AbortController();
    reloadAll(controller.signal);
    return () => controller.abort();
  }, [reloadAll, refreshRevision]);

  // Load Diff whenever Lineage/Diff tab is active
  useEffect(() => {
    if (activeTab !== "lineage" || !detail) return;
    const controller = new AbortController();
    setDiffLoading(true);
    setDiffError(null);
    loadDiff(
      workflowId,
      diffSelection.against === "fork_parent"
        ? { against: "fork_parent" }
        : {
            from_version: diffSelection.fromVersion ?? 1,
            to_version: diffSelection.toVersion ?? detail.workflow.latest_version,
          },
      controller.signal,
    )
      .then((res) => {
        if (!controller.signal.aborted) setDiffData(res);
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setDiffError(err instanceof Error ? err.message : "Unable to compute diff");
          setDiffData(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setDiffLoading(false);
      });
    return () => controller.abort();
  }, [activeTab, detail, diffSelection, loadDiff, workflowId]);

  // Load rendered YAML + Python launcher when Config tab is active
  useEffect(() => {
    if (activeTab !== "config" || !detail) return;
    const controller = new AbortController();
    const rev = detail.latest_revision;
    renderWorkflow(
      {
        elarge_config: rev.elarge_config,
        elarge_yaml: rev.elarge_yaml_raw ?? undefined,
        runtime: rev.runtime,
        hardware: rev.hardware,
        tracking: rev.tracking,
        environment: rev.environment,
        secret_mounts: rev.secret_mounts,
        resolve_refs: false,
      },
      controller.signal,
    )
      .then((res) => {
        if (!controller.signal.aborted) setRendered(res);
      })
      .catch(() => {
        // Fallback to raw YAML below
      });
    return () => controller.abort();
  }, [activeTab, detail, renderWorkflow]);

  const loadRevisionForRerun = useCallback(
    (version: number, signal?: AbortSignal) => loadRevision(workflowId, version, signal),
    [loadRevision, workflowId],
  );

  const openRerun = async () => {
    setBusy(true);
    try {
      const available = await loadShapes();
      setShapes(available);
      setRerunOpen(true);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to load fleet hardware");
    } finally {
      setBusy(false);
    }
  };

  const handleFork = async () => {
    if (!detail) return;
    setBusy(true);
    try {
      const res = await onForkWorkflow(detail.workflow.id);
      onNotify?.(`Forked to ${res.workflow.name}`);
      onOpenWorkflow(res.workflow.id);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to fork workflow");
    } finally {
      setBusy(false);
    }
  };

  const handleVisibilityChange = async (visibility: WorkflowVisibility) => {
    if (!detail) return;
    setBusy(true);
    try {
      const updated = await onPatchWorkflow(detail.workflow.id, { visibility });
      setDetail((prev) => (prev ? { ...prev, workflow: updated.workflow } : prev));
      onNotify?.(`Visibility set to ${visibility}`);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to update visibility");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSharedWith = async () => {
    if (!detail) return;
    const subjects = sharedWithInput
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    setBusy(true);
    try {
      const updated = await onPatchWorkflow(detail.workflow.id, { visibility: "shared", shared_with: subjects });
      setDetail((prev) => (prev ? { ...prev, workflow: updated.workflow } : prev));
      onNotify?.("Updated shared collaborators");
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to update collaborators");
    } finally {
      setBusy(false);
    }
  };

  const handleRestoreRevision = async (version: number) => {
    if (!detail) return;
    setBusy(true);
    try {
      const snap = await loadRevision(detail.workflow.id, version);
      const rev = snap.revision;
      const patched = await onPatchWorkflow(detail.workflow.id, {
        expected_version: detail.workflow.latest_version,
        elarge_config: rev.elarge_config,
        elarge_yaml: rev.elarge_yaml_raw ?? undefined,
        runtime: rev.runtime,
        hardware: rev.hardware,
        tracking: rev.tracking,
        environment: rev.environment,
        secret_mounts: rev.secret_mounts,
        labels: rev.labels,
        change_note: `Restored from v${version}`,
      });
      onNotify?.(`Restored v${version} as v${patched.workflow.latest_version}`);
      const controller = new AbortController();
      reloadAll(controller.signal);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to restore revision");
    } finally {
      setBusy(false);
    }
  };

  const handleArchive = async () => {
    if (!detail) return;
    setBusy(true);
    try {
      await onDeleteWorkflow(detail.workflow.id, false);
      onNotify?.(`Archived ${detail.workflow.name}`);
      onBack();
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to archive workflow");
    } finally {
      setBusy(false);
    }
  };

  const yamlText = useMemo(() => {
    if (rendered?.yaml) return rendered.yaml;
    if (!detail) return "";
    return detail.latest_revision.elarge_yaml_raw?.trim()
      ? detail.latest_revision.elarge_yaml_raw
      : `${serializeYaml(detail.latest_revision.elarge_config)}\n`;
  }, [detail, rendered?.yaml]);

  const handleDownloadYaml = () => {
    if (!detail) return;
    const blob = new Blob([yamlText], { type: "text/yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${detail.workflow.name.replace(/[^a-zA-Z0-9._-]+/g, "-")}-v${detail.workflow.latest_version}.yaml`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const copyContent = async (key: string, text: string) => {
    if (await copyTextToClipboard(text)) {
      setCopiedKey(key);
      globalThis.setTimeout(() => setCopiedKey(null), 1600);
    }
  };

  if (error && !detail) return <ErrorCard error={error} context={{ fallbackTitle: "Unable to load workflow" }} />;
  if (loading && !detail) return <LoadingState label="Loading workflow" />;
  if (!detail) return null;

  const { workflow, latest_revision: rev, can_manage: canManage, fork_parent: forkParent, forks } = detail;
  const toggleRunSelect = (runId: string) => {
    setSelectedRunIds((prev) => (prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId]));
  };

  return (
    <div className="page-stack" data-testid="workflow-detail-page">
      <div className="detail-heading">
        <div className="detail-title-row">
          <button
            type="button"
            className="icon-button icon-button-bordered"
            aria-label="Back to workflows"
            onClick={onBack}
          >
            <ArrowLeft size={15} />
          </button>
          <div>
            <div className="detail-title-with-status">
              <h2>{workflow.name}</h2>
              <span className="wf-pill wf-pill-flow">v{workflow.latest_version}</span>
              <span className="wf-pill wf-pill-model">{workflow.mode}</span>
              {workflow.trainer_type && <span className="wf-pill">{workflow.trainer_type}</span>}
              <WorkflowVisibilityPill visibility={workflow.visibility} />
            </div>
            <p className="inline-meta-row">
              <span className="monospace">{workflow.id}</span>
              <span>· owner: {workflow.owner}</span>
              {workflow.model_name && <span>· {workflow.model_name}</span>}
              <span>· {workflow.launch_count} launches</span>
            </p>
            {forkParent && (
              <div className="wf-card-lineage">
                <GitFork size={12} aria-hidden="true" />
                <span>
                  Forked from{" "}
                  {forkParent.viewable && forkParent.name ? (
                    <button type="button" className="text-button" onClick={() => onOpenWorkflow(forkParent.id)}>
                      {forkParent.owner}/{forkParent.name}@v{workflow.forked_from_version ?? 1}
                    </button>
                  ) : (
                    <span>
                      Private parent ({forkParent.id}@v{workflow.forked_from_version ?? 1})
                    </span>
                  )}
                </span>
                {forkParent.viewable && (
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => {
                      setDiffSelection({ against: "fork_parent" });
                      onTabChange("diff", { against: "fork_parent" });
                    }}
                  >
                    Diff vs parent →
                  </button>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="detail-actions">
          {canSubmit && !workflow.archived && (
            <button type="button" className="button button-primary" disabled={busy} onClick={() => void openRerun()}>
              <Play size={14} aria-hidden="true" />
              Rerun (v{workflow.latest_version})
            </button>
          )}
          {canManage && (
            <button type="button" className="button button-secondary" onClick={() => onEditInGraph(detail)}>
              <Pencil size={14} aria-hidden="true" />
              Edit Graph
            </button>
          )}
          {canSubmit && (
            <button type="button" className="button button-secondary" disabled={busy} onClick={() => void handleFork()}>
              <GitFork size={14} aria-hidden="true" />
              Fork
            </button>
          )}
          <button type="button" className="button button-secondary" onClick={handleDownloadYaml}>
            <Download size={14} aria-hidden="true" />
            YAML
          </button>
          {canManage && !workflow.archived && (
            <button
              type="button"
              className="button button-secondary button-danger-outline"
              disabled={busy}
              onClick={() => void handleArchive()}
            >
              <Archive size={14} aria-hidden="true" />
              Archive
            </button>
          )}
        </div>
      </div>

      {canManage && (
        <section className="panel collab-sharing-bar" aria-label="Workflow sharing">
          <div className="collab-sharing-items">
            <div className="collab-sharing-item">
              <span className="collab-sharing-label">Visibility</span>
              <select
                aria-label="Workflow detail visibility"
                value={workflow.visibility}
                disabled={busy}
                onChange={(e) => void handleVisibilityChange(e.target.value as WorkflowVisibility)}
              >
                <option value="private">Private</option>
                <option value="shared">Shared</option>
                <option value="team">Team</option>
              </select>
            </div>
            {workflow.visibility === "shared" && (
              <form
                className="collab-sharing-item collab-shared-with-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSaveSharedWith();
                }}
              >
                <label className="collab-inline-field">
                  <span>Shared with</span>
                  <input
                    aria-label="Workflow shared subjects"
                    value={sharedWithInput}
                    disabled={busy}
                    onChange={(e) => setSharedWithInput(e.target.value)}
                    placeholder="alice, bob"
                  />
                </label>
                <button type="submit" className="button button-secondary" disabled={busy}>
                  Save
                </button>
              </form>
            )}
          </div>
        </section>
      )}

      <div className="tabs" role="tablist" aria-label="Workflow detail tabs">
        {(
          [
            ["graph", "Visual Graph"],
            ["launches", `Launches & Runs (${launches.length})`],
            ["lineage", `Lineage & Diff (${revisions.length} rev${revisions.length === 1 ? "" : "s"})`],
            ["config", "Config & Script"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={activeTab === id}
            className={activeTab === id ? "tab-active" : ""}
            onClick={() => onTabChange(id)}
          >
            {label}
          </button>
        ))}
      </div>

      {activeTab === "graph" && (
        <div className="wf-studio wf-detail-graph-wrap">
          <div className="wf-studio-body wf-studio-graph">
            <div className="wf-studio-main">
              <EasyDeLPipelineGraph
                config={rev.elarge_config}
                runtime={rev.runtime}
                hardware={rev.hardware}
                tracking={rev.tracking}
                secretMounts={rev.secret_mounts}
                selectedNode={selectedNode}
                onSelectNode={setSelectedNode}
                readOnly
              />
            </div>
            <aside className="wf-studio-inspector" aria-label="Read-only node inspector">
              {(selectedNode === "code" || selectedNode === "hooks") && (
                <EasyDeLExtensionsInspector
                  focusSection={selectedNode}
                  runtime={rev.runtime}
                  secretMounts={rev.secret_mounts}
                  onChangeRuntime={() => {}}
                  readOnly
                />
              )}
              {(selectedNode === "model" || selectedNode === "data") && (
                <EasyDeLModelAndDataInspector
                  focusSection={selectedNode}
                  config={rev.elarge_config}
                  runtime={rev.runtime}
                  catalog={BUILTIN_EASYDEL_CATALOG}
                  onSetPath={() => {}}
                  onDeletePath={() => {}}
                  readOnly
                />
              )}
              {selectedNode === "train" && (
                <EasyDeLTrainerInspector
                  config={rev.elarge_config}
                  runtime={rev.runtime}
                  catalog={BUILTIN_EASYDEL_CATALOG}
                  onSetPath={() => {}}
                  onDeletePath={() => {}}
                  readOnly
                />
              )}
              {(selectedNode === "stage2" || selectedNode === "infra") && (
                <EasyDeLInfraAndRuntimeInspector
                  focusSection={selectedNode}
                  config={rev.elarge_config}
                  catalog={BUILTIN_EASYDEL_CATALOG}
                  shapes={shapes}
                  hardware={rev.hardware}
                  tracking={rev.tracking}
                  environment={rev.environment}
                  secretMounts={rev.secret_mounts}
                  onSetPath={() => {}}
                  onDeletePath={() => {}}
                  onChangeHardware={() => {}}
                  onChangeTracking={() => {}}
                  onChangeEnvironment={() => {}}
                  onChangeSecretMounts={() => {}}
                  readOnly
                />
              )}
            </aside>
          </div>
        </div>
      )}

      {activeTab === "launches" && (
        <section className="panel" data-testid="workflow-launches-panel">
          <div className="panel-header">
            <div>
              <h2>Launch History &amp; Linked Runs</h2>
              <p>Every launch records the exact revision, resolved commit SHA, workload, and tracked metrics run.</p>
            </div>
            {onCompareRuns && selectedRunIds.length >= 2 && (
              <button type="button" className="button button-primary" onClick={() => onCompareRuns(selectedRunIds)}>
                <GitCompareArrows size={14} aria-hidden="true" />
                Compare {selectedRunIds.length} Runs
              </button>
            )}
          </div>

          {launches.length === 0 ? (
            <p className="panel-note">No launches yet. Click Rerun to submit this workflow on a fleet pool.</p>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th aria-label="Select run" />
                    <th>Revision</th>
                    <th>Launched By</th>
                    <th>Hardware</th>
                    <th>Commit</th>
                    <th>Workload</th>
                    <th>Tracked Run</th>
                    <th>Spend</th>
                    <th>When</th>
                  </tr>
                </thead>
                <tbody>
                  {launches.map((item) => {
                    const { launch } = item;
                    const runId = item.tracker_run_id;
                    return (
                      <tr key={launch.id}>
                        <td>
                          {runId && onCompareRuns && (
                            <input
                              type="checkbox"
                              aria-label={`Select run ${runId} for comparison`}
                              checked={selectedRunIds.includes(runId)}
                              onChange={() => toggleRunSelect(runId)}
                            />
                          )}
                        </td>
                        <td>
                          <span className="wf-pill wf-pill-flow">v{launch.workflow_version}</span>
                        </td>
                        <td>{launch.launched_by}</td>
                        <td className="monospace">
                          {launch.fleet}/{launch.shape} × {launch.pods}
                        </td>
                        <td className="monospace">
                          {launch.resolved_commit ? launch.resolved_commit.slice(0, 8) : "—"}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="text-button monospace"
                            onClick={() => onOpenWorkload(launch.workload_id)}
                          >
                            {launch.workload_id}
                          </button>
                          {item.workload_state && (
                            <StatusBadge value={item.workload_state} tone={workloadStatus(item.workload_state)} chip />
                          )}
                        </td>
                        <td>
                          {runId && onOpenRun ? (
                            <button type="button" className="text-button" onClick={() => onOpenRun(runId)}>
                              <LineChart size={12} aria-hidden="true" /> {runId}
                            </button>
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </td>
                        <td>
                          {typeof item.workload_spend_usd === "number" ? formatMoney(item.workload_spend_usd) : "—"}
                        </td>
                        <td>{formatDateTime(launch.created_at)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {activeTab === "lineage" && (
        <div className="page-stack">
          <WorkflowLineageGraph
            workflow={workflow}
            revisions={revisions}
            forkParent={forkParent}
            forks={forks}
            selection={diffSelection}
            onSelectComparison={(next) => setDiffSelection(next)}
            onOpenWorkflow={onOpenWorkflow}
            onRestoreRevision={(v) => void handleRestoreRevision(v)}
            canManage={canManage}
          />

          <WorkflowDiffView
            diff={diffData}
            loading={diffLoading}
            error={diffError}
            revisions={revisions}
            hasForkParent={Boolean(forkParent?.viewable)}
            selection={diffSelection}
            onChangeSelection={(next) => setDiffSelection(next)}
          />
        </div>
      )}

      {activeTab === "config" && (
        <div className="wf-config-grid" data-testid="workflow-config-panel">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2>
                  <Workflow size={14} aria-hidden="true" /> easydel-workflow.yaml (v{rev.version})
                </h2>
                <p>Canonical eLarge YAML stored on this revision.</p>
              </div>
              <button
                type="button"
                className="button button-secondary"
                onClick={() => void copyContent("yaml", yamlText)}
              >
                {copiedKey === "yaml" ? <Check size={13} /> : <Copy size={13} />}
                {copiedKey === "yaml" ? "Copied" : "Copy YAML"}
              </button>
            </div>
            <pre className="wf-code-preview">{yamlText}</pre>
          </section>

          {rendered?.launcher_python && (
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2>
                    <Code2 size={14} aria-hidden="true" /> Generated run_easydel_workflow.py
                  </h2>
                  <p>Executes your configured Python imports &amp; callable hooks cleanly before eLarge runs.</p>
                </div>
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={() => void copyContent("python", rendered.launcher_python ?? "")}
                >
                  {copiedKey === "python" ? <Check size={13} /> : <Copy size={13} />}
                  {copiedKey === "python" ? "Copied" : "Copy Python"}
                </button>
              </div>
              <pre className="wf-code-preview">{rendered.launcher_python}</pre>
            </section>
          )}

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2>Runtime Setup &amp; Secret Mounts</h2>
                <p>Secret mount references only — secret values are never persisted or displayed.</p>
              </div>
            </div>
            <dl className="definition-grid wf-pad-dl">
              <div>
                <dt>EasyDeL</dt>
                <dd className="monospace">
                  {rev.runtime.repo}@{rev.runtime.resolved_commit?.slice(0, 10) || rev.runtime.ref}
                </dd>
              </div>
              <div>
                <dt>Extra Packages</dt>
                <dd>{rev.runtime.extra_packages.length || "None"}</dd>
              </div>
              <div>
                <dt>Secret Mounts</dt>
                <dd className="monospace">{Object.keys(rev.secret_mounts).join(", ") || "None"}</dd>
              </div>
              <div>
                <dt>Content SHA-256</dt>
                <dd className="monospace">{rev.content_sha256.slice(0, 16)}</dd>
              </div>
            </dl>
          </section>
        </div>
      )}

      {rerunOpen && (
        <WorkflowRerunDrawer
          open
          workflow={workflow}
          revision={rev}
          revisions={revisions}
          loadRevision={loadRevisionForRerun}
          shapes={shapes}
          onClose={() => setRerunOpen(false)}
          onLaunch={async (input) => {
            const res = await onLaunchWorkflow(workflow.id, input);
            onNotify?.(`Launched ${workflow.name} (v${res.launch.workflow_version})`);
            if (res.launch.workload_id) onOpenWorkload(res.launch.workload_id);
            return res;
          }}
        />
      )}
    </div>
  );
}
