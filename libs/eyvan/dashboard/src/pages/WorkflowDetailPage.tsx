// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Archive,
  ArrowLeft,
  Code2,
  Download,
  GitCompareArrows,
  GitFork,
  LineChart,
  Pencil,
  Play,
  Workflow,
} from "lucide-react";
import { useCallback, useMemo, useState } from "react";
import { ActionMenu, type ActionMenuItem } from "../components/ActionMenu";
import { WorkflowDiffView } from "../components/WorkflowDiffView";
import { WorkflowLineageGraph, type LineageSelection } from "../components/WorkflowLineageGraph";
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
import { workflowTypeLabel } from "../components/easydel/workflowModes";
import * as U from "../components/ui";
import { downloadTextFile, formatDateTime, formatMoney } from "../lib/format";
import { errorMessageOf, useAsyncAction } from "../lib/usePolledResource";
import type { WorkflowDiffQuery, WorkflowTab } from "../routing";
import type * as T from "../types";
import { LaunchState, WorkflowRerunModal, WorkflowVisibilityPill } from "./WorkflowsPage";

export interface WorkflowDetailPageProps {
  workflowId: string;
  tab?: WorkflowTab;
  initialDiffQuery?: WorkflowDiffQuery;
  onTabChange: (tab: WorkflowTab, diffQuery?: WorkflowDiffQuery) => void;
  loadDetail: (workflowId: string, signal: AbortSignal) => Promise<T.WorkflowDetailResponse>;
  loadRevisions: (workflowId: string, signal: AbortSignal) => Promise<T.WorkflowRevisionsResponse>;
  loadRevision: (workflowId: string, version: number, signal?: AbortSignal) => Promise<T.WorkflowRevisionResponse>;
  loadLaunches: (workflowId: string, signal: AbortSignal) => Promise<T.WorkflowLaunchesResponse>;
  loadDiff: (
    workflowId: string,
    opts: { from_version?: number; to_version?: number; against?: "fork_parent" },
    signal: AbortSignal,
  ) => Promise<T.WorkflowDiffResponse>;
  renderWorkflow: (input: T.EasyDeLRenderRequest, signal: AbortSignal) => Promise<T.EasyDeLRenderResponse>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onPatchWorkflow: (workflowId: string, patch: T.WorkflowPatchRequest) => Promise<T.WorkflowPatchResponse>;
  onDeleteWorkflow: (workflowId: string, hard?: boolean) => Promise<T.WorkflowDeleteResponse>;
  onForkWorkflow: (workflowId: string) => Promise<T.WorkflowForkResponse>;
  onLaunchWorkflow: (workflowId: string, input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
  onEditInGraph: (detail: T.WorkflowDetailResponse) => void;
  onBack: () => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onOpenRun?: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

const noop = () => {};
const RO_MODEL = { catalog: BUILTIN_EASYDEL_CATALOG, onSetPath: noop, onDeletePath: noop, readOnly: true as const };
const RO_INFRA = {
  ...RO_MODEL,
  onChangeHardware: noop,
  onChangeTracking: noop,
  onChangeEnvironment: noop,
  onChangeSecretMounts: noop,
};
const revPayload = (r: T.WorkflowRevisionRecord) => ({
  elarge_config: r.elarge_config,
  elarge_yaml: r.elarge_yaml_raw ?? undefined,
  runtime: r.runtime,
  hardware: r.hardware,
  tracking: r.tracking,
  environment: r.environment,
  secret_mounts: r.secret_mounts,
});

export function WorkflowDetailPage(p: WorkflowDetailPageProps) {
  const {
    workflowId,
    tab = "graph",
    loadDetail,
    loadRevisions,
    loadRevision,
    loadLaunches,
    loadDiff,
    renderWorkflow,
  } = p;
  const [st, patchSt] = U.usePatch({
    node: "code" as WorkflowNodeId,
    rerunOpen: false,
    justArchived: false,
    shapes: [] as T.AvailableShape[],
    sharedInput: "",
  });
  const [selectedRuns, setSelectedRuns] = useState<string[]>([]);
  const [diffSel, setDiffSel] = useState<LineageSelection>(() =>
    p.initialDiffQuery?.against === "fork_parent"
      ? { against: "fork_parent" }
      : { fromVersion: p.initialDiffQuery?.from, toVersion: p.initialDiffQuery?.to },
  );
  const act = useAsyncAction(),
    activeTab: WorkflowTab = tab === "diff" ? "lineage" : tab;

  const mainRes = U.useQuery(
    async (s) => {
      const [detail, r, l] = await Promise.all([
        loadDetail(workflowId, s),
        loadRevisions(workflowId, s),
        loadLaunches(workflowId, s),
      ]);
      if (!s.aborted) {
        patchSt({ sharedInput: detail.workflow.shared_with.join(", ") });
        setDiffSel((cur) =>
          cur.against === "fork_parent" || cur.fromVersion !== undefined || cur.toVersion !== undefined
            ? cur
            : detail.workflow.latest_version > 1
              ? { fromVersion: detail.workflow.latest_version - 1, toVersion: detail.workflow.latest_version }
              : detail.fork_parent?.viewable
                ? { against: "fork_parent" }
                : { fromVersion: 1, toVersion: 1 },
        );
      }
      return { detail, revisions: r.revisions, launches: l.launches.length ? l.launches : detail.recent_launches };
    },
    [loadDetail, loadLaunches, loadRevisions, workflowId],
    { rev: p.refreshRevision ?? 0 },
  );
  const detail = mainRes.data?.detail ?? null,
    revisions = mainRes.data?.revisions ?? [],
    launches = mainRes.data?.launches ?? [];

  const diffRes = U.useQuery(
    (s) =>
      loadDiff(
        workflowId,
        diffSel.against === "fork_parent"
          ? { against: "fork_parent" }
          : {
              from_version: diffSel.fromVersion ?? 1,
              to_version: diffSel.toVersion ?? detail!.workflow.latest_version,
            },
        s,
      ),
    [workflowId, diffSel.against, diffSel.fromVersion, diffSel.toVersion, detail?.workflow.latest_version, loadDiff],
    { enabled: activeTab === "lineage" && Boolean(detail), keep: false },
  );
  const renderRes = U.useQuery(
    (s) => renderWorkflow({ ...revPayload(detail!.latest_revision), resolve_refs: false }, s),
    [detail?.latest_revision, renderWorkflow],
    { enabled: activeTab === "config" && Boolean(detail) },
  );
  const rendered = renderRes.error ? null : (renderRes.data ?? null);
  const loadRevForRerun = useCallback(
    (v: number, s?: AbortSignal) => loadRevision(workflowId, v, s),
    [loadRevision, workflowId],
  );
  const runBusy = (fn: () => Promise<void>, err: string) =>
    void act.run(async () => {
      try {
        await fn();
      } catch (e) {
        p.onNotify?.(errorMessageOf(e, err));
      }
    }, err);

  const yamlText = useMemo(() => {
    if (rendered?.yaml) return rendered.yaml;
    if (!detail) return "";
    return detail.latest_revision.elarge_yaml_raw?.trim()
      ? detail.latest_revision.elarge_yaml_raw
      : `${serializeYaml(detail.latest_revision.elarge_config)}\n`;
  }, [detail, rendered?.yaml]);

  const selSet = useMemo(() => new Set(selectedRuns), [selectedRuns]);
  const launchCols = useMemo<U.DataColumn<T.WorkflowLaunchItem>[]>(
    () => [
      U.col("sel", <span className="sr-only">Select run</span>, (i) =>
        i.tracker_run_id && p.onCompareRuns
          ? U.checkBox(`Select run ${i.tracker_run_id} for comparison`, selSet.has(i.tracker_run_id), () =>
              setSelectedRuns((s) => U.toggleList(s, i.tracker_run_id!)),
            )
          : null,
      ),
      U.col("rev", "Version", ({ launch }) => <span className="wf-pill wf-pill-flow">v{launch.workflow_version}</span>),
      U.col("by", "Launched by", ({ launch }) => launch.launched_by),
      U.col("hw", "Hardware", ({ launch }) => `${launch.fleet}/${launch.shape} × ${launch.pods}`, "monospace"),
      U.col("sha", "Commit", ({ launch }) => launch.resolved_commit?.slice(0, 8) ?? "-", "monospace"),
      U.col("wl", "Workload", (i) => (
        <>
          {U.tb(i.launch.workload_id, () => p.onOpenWorkload(i.launch.workload_id), "monospace")}
          {i.workload_state && <LaunchState state={i.workload_state} />}
        </>
      )),
      U.col("run", "Tracked run", (i) =>
        i.tracker_run_id && p.onOpenRun
          ? U.tb(` ${i.tracker_run_id}`, () => p.onOpenRun!(i.tracker_run_id!), undefined, { icon: LineChart })
          : U.DASH,
      ),
      // A launch that reached a cell but has no amount ran on hardware nobody priced.
      U.col("spend", "Cost", (i) =>
        typeof i.workload_spend_usd === "number"
          ? formatMoney(i.workload_spend_usd)
          : i.workload_cell_id
            ? "No price set"
            : U.DASH,
      ),
      U.col("when", "When", ({ launch }) => formatDateTime(launch.created_at)),
    ],
    [p.onCompareRuns, p.onOpenRun, p.onOpenWorkload, selSet],
  );

  if (mainRes.errorMessage && !detail) return U.errCard(mainRes.errorMessage, "Unable to load workflow");
  if (mainRes.loading && !detail) return <U.LoadingState label="Loading workflow" />;
  if (!detail) return null;

  const { workflow: wf, latest_revision: rev, can_manage: canManage, fork_parent: forkParent, forks } = detail;
  const patchMeta = (patch: T.WorkflowPatchRequest, msg: string, err: string) =>
    runBusy(async () => {
      const u = await p.onPatchWorkflow(wf.id, patch);
      mainRes.setData((prev) => (prev ? { ...prev, detail: { ...prev.detail, workflow: u.workflow } } : prev));
      p.onNotify?.(msg);
    }, err);
  const archive = () =>
    runBusy(async () => {
      await p.onDeleteWorkflow(wf.id, false);
      mainRes.setData((prev) =>
        prev ? { ...prev, detail: { ...prev.detail, workflow: { ...prev.detail.workflow, archived: true } } } : prev,
      );
      patchSt({ justArchived: true });
    }, "Unable to archive workflow");
  const unarchive = () => {
    patchSt({ justArchived: false });
    patchMeta({ archived: false }, `Unarchived ${wf.name}`, "Unable to unarchive workflow");
  };
  const downloadYaml = () =>
    downloadTextFile(
      `${wf.name.replace(/[^a-zA-Z0-9._-]+/g, "-")}-v${wf.latest_version}.yaml`,
      yamlText,
      "text/yaml;charset=utf-8",
    );

  const menu: ActionMenuItem[] = [{ label: "Download YAML", icon: Download, onSelect: downloadYaml }];
  if (p.canSubmit)
    menu.unshift({
      label: "Fork",
      icon: GitFork,
      disabled: act.busy,
      onSelect: () =>
        runBusy(async () => {
          const r = await p.onForkWorkflow(wf.id);
          p.onNotify?.(`Forked to ${r.workflow.name}`);
          p.onOpenWorkflow(r.workflow.id);
        }, "Unable to fork workflow"),
    });
  if (canManage && !wf.archived) menu.push({ label: "Archive", icon: Archive, disabled: act.busy, onSelect: archive });

  return (
    <div className="page-stack" data-testid="workflow-detail-page">
      <div className="detail-heading">
        <div className="detail-title-row">
          {U.btn(null, p.onBack, {
            v: "i",
            cls: "icon-button-bordered",
            aria: "Back to workflows",
            icon: ArrowLeft,
            size: 15,
          })}
          <div>
            <div className="detail-title-with-status">
              <h2>{wf.name}</h2>
              <span className="wf-pill wf-pill-flow">v{wf.latest_version}</span>
              <span className="wf-pill">{workflowTypeLabel(wf)}</span>
              <WorkflowVisibilityPill visibility={wf.visibility} />
            </div>
            {wf.description && <p className="wf-detail-description">{wf.description}</p>}
            <dl className="wf-row-facts wf-detail-facts">
              <div>
                <dt>ID</dt>
                <dd className="monospace">{wf.id}</dd>
              </div>
              <div>
                <dt>Owner</dt>
                <dd>{wf.owner}</dd>
              </div>
              {wf.model_name && (
                <div>
                  <dt>Model</dt>
                  <dd>{wf.model_name}</dd>
                </div>
              )}
              <div>
                <dt>Launches</dt>
                <dd>{wf.launch_count}</dd>
              </div>
              {wf.tags.length > 0 && (
                <div>
                  <dt>Tags</dt>
                  <dd>{wf.tags.join(", ")}</dd>
                </div>
              )}
            </dl>
            {forkParent && (
              <div className="wf-card-lineage">
                <GitFork size={12} aria-hidden="true" />
                <span>
                  Forked from{" "}
                  {forkParent.viewable && forkParent.name ? (
                    U.tb(`${forkParent.owner}/${forkParent.name}@v${wf.forked_from_version ?? 1}`, () =>
                      p.onOpenWorkflow(forkParent.id),
                    )
                  ) : (
                    <span>
                      Private parent ({forkParent.id}@v{wf.forked_from_version ?? 1})
                    </span>
                  )}
                </span>
                {forkParent.viewable &&
                  U.tb("Compare with parent", () => {
                    setDiffSel({ against: "fork_parent" });
                    p.onTabChange("diff", { against: "fork_parent" });
                  })}
              </div>
            )}
          </div>
        </div>
        <div className="detail-actions">
          {p.canSubmit &&
            !wf.archived &&
            U.pb(
              `Launch v${wf.latest_version}`,
              () =>
                runBusy(
                  async () => patchSt({ shapes: await p.loadShapes(), rerunOpen: true }),
                  "Unable to load fleet hardware",
                ),
              { icon: Play, dis: act.busy },
            )}
          {canManage && U.btn("Edit", () => p.onEditInGraph(detail), { icon: Pencil, size: 14 })}
          <ActionMenu label="More workflow actions" items={menu} />
        </div>
      </div>

      {wf.archived && (
        <div className="wf-archived-note" role="status">
          <span>
            {st.justArchived ? `Archived ${wf.name}.` : "This workflow is archived."} It can&rsquo;t be launched.
          </span>
          {canManage && U.btn(st.justArchived ? "Undo" : "Unarchive", unarchive, { dis: act.busy })}
        </div>
      )}

      {canManage &&
        U.region(
          { aria: "Workflow sharing", cls: "collab-sharing-bar" },
          <div className="collab-sharing-items">
            <div className="collab-sharing-item">
              <span className="collab-sharing-label">Visibility</span>
              <select
                aria-label="Workflow detail visibility"
                value={wf.visibility}
                disabled={act.busy}
                onChange={(e) =>
                  patchMeta(
                    { visibility: e.target.value as T.WorkflowVisibility },
                    `Visibility set to ${e.target.value}`,
                    "Unable to update visibility",
                  )
                }
              >
                <option value="private">Private</option>
                <option value="shared">Shared</option>
                <option value="team">Team</option>
              </select>
            </div>
            {wf.visibility === "shared" &&
              U.sharedWithForm(
                "Workflow shared users",
                st.sharedInput,
                (sharedInput) => patchSt({ sharedInput }),
                () =>
                  patchMeta(
                    { visibility: "shared", shared_with: U.csv(st.sharedInput) },
                    "Updated shared collaborators",
                    "Unable to update collaborators",
                  ),
                act.busy,
              )}
          </div>,
        )}

      {U.segTabs(
        "Workflow detail tabs",
        activeTab,
        p.onTabChange,
        [
          { id: "graph", label: "Graph" },
          { id: "launches", label: `Launches and runs (${launches.length})` },
          { id: "lineage", label: `Lineage and diff (${U.plural(revisions.length, "revision")})` },
          { id: "config", label: "Config and script" },
        ],
        "tabs",
        "tab-active",
      )}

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
                selectedNode={st.node}
                onSelectNode={(node) => patchSt({ node })}
                readOnly
              />
            </div>
            <aside className="wf-studio-inspector" aria-label="Read-only node inspector">
              {(st.node === "code" || st.node === "hooks") && (
                <EasyDeLExtensionsInspector
                  focusSection={st.node}
                  runtime={rev.runtime}
                  secretMounts={rev.secret_mounts}
                  onChangeRuntime={noop}
                  readOnly
                />
              )}
              {(st.node === "model" || st.node === "data") && (
                <EasyDeLModelAndDataInspector
                  {...RO_MODEL}
                  focusSection={st.node}
                  config={rev.elarge_config}
                  runtime={rev.runtime}
                />
              )}
              {st.node === "train" && (
                <EasyDeLTrainerInspector {...RO_MODEL} config={rev.elarge_config} runtime={rev.runtime} />
              )}
              {(st.node === "stage2" || st.node === "infra") && (
                <EasyDeLInfraAndRuntimeInspector
                  {...RO_INFRA}
                  focusSection={st.node}
                  config={rev.elarge_config}
                  shapes={st.shapes}
                  hardware={rev.hardware}
                  tracking={rev.tracking}
                  environment={rev.environment}
                  secretMounts={rev.secret_mounts}
                />
              )}
            </aside>
          </div>
        </div>
      )}

      {activeTab === "launches" &&
        U.region(
          {
            title: "Launch history and linked runs",
            sub: "Every launch records the exact version, commit, workload and tracked run.",
            actions:
              p.onCompareRuns &&
              selectedRuns.length >= 2 &&
              U.pb(`Compare ${selectedRuns.length} runs`, () => p.onCompareRuns!(selectedRuns), {
                icon: GitCompareArrows,
              }),
            testId: "workflow-launches-panel",
          },
          launches.length ? (
            U.table(launches, launchCols, (i) => i.launch.id)
          ) : (
            <p className="panel-note">
              {p.canSubmit && !wf.archived
                ? `Never launched. Choose Launch v${wf.latest_version} to run it on a fleet.`
                : "Never launched."}
            </p>
          ),
        )}

      {activeTab === "lineage" && (
        <div className="page-stack">
          <WorkflowLineageGraph
            workflow={wf}
            revisions={revisions}
            forkParent={forkParent}
            forks={forks}
            selection={diffSel}
            onSelectComparison={setDiffSel}
            onOpenWorkflow={p.onOpenWorkflow}
            canManage={canManage}
            onRestoreRevision={(v) =>
              runBusy(async () => {
                const { revision: r } = await loadRevision(wf.id, v);
                const patched = await p.onPatchWorkflow(wf.id, {
                  expected_version: wf.latest_version,
                  ...revPayload(r),
                  labels: r.labels,
                  change_note: `Restored from v${v}`,
                });
                p.onNotify?.(`Restored v${v} as v${patched.workflow.latest_version}`);
                mainRes.reload();
              }, "Unable to restore revision")
            }
          />
          <WorkflowDiffView
            diff={diffRes.data ?? null}
            loading={diffRes.loading}
            error={diffRes.errorMessage}
            revisions={revisions}
            hasForkParent={Boolean(forkParent?.viewable)}
            selection={diffSel}
            onChangeSelection={setDiffSel}
          />
        </div>
      )}

      {activeTab === "config" && (
        <div className="wf-config-grid" data-testid="workflow-config-panel">
          <U.Panel
            title={
              <h2>
                <Workflow size={14} aria-hidden="true" /> easydel-workflow.yaml (v{rev.version})
              </h2>
            }
            subtitle="The exact config this version runs."
            actions={<U.CopyBtn text={yamlText} label="Copy YAML" btn size={13} />}
          >
            <pre className="wf-code-preview">{yamlText}</pre>
          </U.Panel>
          {rendered?.launcher_python && (
            <U.Panel
              title={
                <h2>
                  <Code2 size={14} aria-hidden="true" /> Generated run_easydel_workflow.py
                </h2>
              }
              subtitle="Runs your Python imports and hooks before the eLarge config."
              actions={<U.CopyBtn text={rendered.launcher_python} label="Copy Python" btn size={13} />}
            >
              <pre className="wf-code-preview">{rendered.launcher_python}</pre>
            </U.Panel>
          )}
          <U.Panel
            title="Runtime setup and secret mounts"
            subtitle="Only the names of secret mounts are shown. Their values are never stored here."
          >
            {U.kvGrid("definition-grid wf-pad-dl", [
              [
                "EasyDeL",
                `${rev.runtime.repo}@${rev.runtime.resolved_commit?.slice(0, 10) || rev.runtime.ref}`,
                "monospace",
              ],
              ["Extra packages", rev.runtime.extra_packages.length || "None"],
              ["Secret mounts", Object.keys(rev.secret_mounts).join(", ") || "None", "monospace"],
              ["Config fingerprint", rev.content_sha256.slice(0, 16), "monospace"],
            ])}
          </U.Panel>
        </div>
      )}

      {st.rerunOpen && (
        <WorkflowRerunModal
          workflow={wf}
          revision={rev}
          revisions={revisions}
          loadRevision={loadRevForRerun}
          shapes={st.shapes}
          onClose={() => patchSt({ rerunOpen: false })}
          onLaunchWorkflow={p.onLaunchWorkflow}
          onNotify={p.onNotify}
          onOpenWorkload={p.onOpenWorkload}
        />
      )}
    </div>
  );
}
