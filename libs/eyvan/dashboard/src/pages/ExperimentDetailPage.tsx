// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, Edit3, GitCompareArrows, Star, Trash2, Trophy } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { LoadingState } from "../components/PageState";
import { TeamNotesPanel } from "../components/TeamNotesPanel";
import { FormError, Panel, type DataColumn } from "../components/ui";
import { formatDurationSeconds } from "../lib/format";
import { formatChartValue, isTerminalRunStatus } from "../lib/metricGrouping";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { ExperimentFormModal, kindBadge } from "./ExperimentsPage";
import * as U from "../components/ui";

export interface ExperimentDetailPageProps {
  experimentId: string;
  loadLeaderboard: (expId: string, signal: AbortSignal) => Promise<T.ExperimentLeaderboardResponse>;
  onUpdateExperiment: (expId: string, patch: T.ExperimentUpdatePatch) => Promise<T.ExperimentRecord>;
  onDeleteExperiment: (expId: string) => Promise<void>;
  loadNotes: (
    targetType: "run" | "experiment",
    targetId: string,
    signal: AbortSignal,
  ) => Promise<T.CollaborationNote[]>;
  onCreateNote: (input: T.CollaborationNoteInput) => Promise<T.CollaborationNote>;
  onDeleteNote: (noteId: string) => Promise<void>;
  onBack: () => void;
  onOpenRun: (runId: string) => void;
  onCompareRuns: (runIds: string[]) => void;
  currentSubject?: string | null;
  canAdminister?: boolean;
  onNotify?: (message: string) => void;
  refreshRevision?: number;
}

export function ExperimentDetailPage(p: ExperimentDetailPageProps) {
  const { experimentId, loadLeaderboard, onUpdateExperiment, canAdminister = false, refreshRevision = 0 } = p;
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [ui, patchUi] = U.usePatch({ editing: false, confirmDel: false, pinningId: null as string | null, noteRev: 0 });
  const act = useAsyncAction(),
    delAct = useAsyncAction(),
    expIdRef = useRef(experimentId);
  expIdRef.current = experimentId;

  const res = U.useQuery((s) => loadLeaderboard(experimentId, s), [experimentId, loadLeaderboard], {
    rev: refreshRevision,
    keep: true,
  });

  useEffect(() => {
    setSelectedIds([]);
    patchUi({ editing: false, confirmDel: false, pinningId: null });
    act.clearError();
    delAct.clearError();
    res.setError(null);
  }, [experimentId]);

  const reload = useCallback(() => {
    patchUi((prev) => ({ noteRev: prev.noteRev + 1 }));
    res.reload();
  }, [patchUi, res.reload]);
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const board = res.data?.experiment.id === experimentId ? res.data : null;
  const canEdit = Boolean(board && (canAdminister || !p.currentSubject || board.experiment.owner === p.currentSubject));

  const pinBaseline = useCallback(
    async (runId: string) => {
      if (!board) return;
      const tid = board.experiment.id,
        next = board.baseline_run_id === runId ? null : runId;
      patchUi({ pinningId: runId });
      await act.run(async () => {
        await onUpdateExperiment(tid, { pinned_baseline_run_id: next });
        if (expIdRef.current !== tid) return;
        p.onNotify?.(next ? `Pinned ${runId} as experiment baseline` : "Cleared pinned baseline");
        reload();
      }, "Unable to update baseline");
      if (expIdRef.current === tid) patchUi({ pinningId: null });
    },
    [board, act, onUpdateExperiment, p.onNotify, patchUi, reload],
  );

  const columns = useMemo<DataColumn<T.ExperimentLeaderboardEntry>[]>(() => {
    if (!board) return [];
    const targetCell = (e: T.ExperimentLeaderboardEntry) => {
      if (board.target_value === null) return U.DASH;
      if (e.reached_target) {
        const t =
          e.time_to_target_s === null
            ? ""
            : e.time_to_target_s >= 600
              ? ` in ${formatDurationSeconds(e.time_to_target_s)}`
              : ` in ${Math.round(e.time_to_target_s)}s`;
        return (
          <span
            className="leaderboard-target-hit"
            title={e.time_to_target_s !== null ? formatDurationSeconds(e.time_to_target_s) : undefined}
          >
            Reached{t}
            {e.steps_to_target !== null ? ` / ${e.steps_to_target.toLocaleString()} steps` : ""}
          </span>
        );
      }
      return isTerminalRunStatus(e.status) ? (
        <span className="muted">
          {e.status === "finished" || e.status === "completed" ? "Missed target" : "Stopped"}
        </span>
      ) : (
        <span className="leaderboard-target-pending">In progress</span>
      );
    };
    return [
      U.col(
        "sel",
        <span className="sr-only">Select</span>,
        (e) =>
          U.checkBox(`Select ${e.name} for comparison`, selectedSet.has(e.run_id), () =>
            setSelectedIds((s) => U.toggleList(s, e.run_id)),
          ),
        "H:runs-select-col",
      ),
      U.col("rank", "Rank", (e) => (
        <span className={`leaderboard-rank${e.is_record ? " leaderboard-rank-gold" : ""}`}>
          {e.is_record && <Trophy size={11} aria-hidden="true" />}#{e.rank}
        </span>
      )),
      U.col(
        "run",
        "Run",
        (e) => (
          <>
            <div className="run-name-row">
              {U.tb(e.name, () => p.onOpenRun(e.run_id), "run-name")}
              {(e.is_baseline || e.run_id === board.baseline_run_id) && (
                <span className="compare-baseline-tag">baseline</span>
              )}
            </div>
            <small className="run-id">{e.run_id}</small>
          </>
        ),
        "run-name-cell",
      ),
      U.col("owner", "Researcher", (e) => U.ownerPill(e.owner)),
      U.col("status", "Status", (e) => <U.RunStatusBadge status={e.status} />),
      U.col("best", "Best", (e) => <strong>{formatChartValue(e.best_value)}</strong>, "H:numeric monospace"),
      U.col("latest", "Latest", (e) => formatChartValue(e.latest_value), "H:numeric monospace"),
      U.col(
        "delta",
        "Δ vs baseline",
        (e) => (e.delta_vs_baseline === null ? U.DASH : U.deltaBadge(e.delta_vs_baseline, board.goal === "min")),
        "H:numeric monospace",
      ),
      U.col("target", "Target progress", targetCell),
      U.col("dur", "Duration", (e) => U.fmtDur(e.duration_s), "H:numeric nowrap"),
      ...(canEdit
        ? [
            U.col<T.ExperimentLeaderboardEntry>(
              "pin",
              <span className="sr-only">Baseline</span>,
              (e) => {
                const base = Boolean(e.is_baseline || e.run_id === board.baseline_run_id);
                return U.btn(
                  <>
                    <Star size={12} fill={base ? "currentColor" : "none"} aria-hidden="true" />
                    {base ? "Baseline" : "Pin"}
                  </>,
                  () => void pinBaseline(e.run_id),
                  {
                    v: "g",
                    cls: base ? "collab-pin-active" : undefined,
                    aria: base ? `Unpin ${e.name} as baseline` : `Pin ${e.name} as baseline`,
                    dis: ui.pinningId === e.run_id,
                  },
                );
              },
              "numeric",
            ),
          ]
        : []),
    ];
  }, [board, selectedSet, canEdit, ui.pinningId, p.onOpenRun, pinBaseline]);

  if (res.error && !board)
    return U.errorPanel(res.error, "Unable to load experiment", [
      { label: "Back to experiments", onClick: p.onBack },
      { label: "Retry", onClick: reload },
    ]);
  if (!board) return <LoadingState label="Loading experiment leaderboard" />;

  const { experiment: exp } = board,
    goalOp = board.goal === "min" ? "≤" : "≥",
    topIds = board.entries.slice(0, 4).map((e) => e.run_id);

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>{exp.kind === "speedrun" ? "Speedrun" : "Experiment"}</span>
        <span className="tracking-meta-literal">{exp.id}</span>
        {board.metric_key && (
          <span className="tracking-meta-literal">
            Metric · {board.metric_key} ({board.goal}
            {board.target_value !== null ? ` ${goalOp} ${board.target_value}` : ""})
          </span>
        )}
        <span>{board.entries.length} runs</span>
        {U.refreshBtn("Refresh leaderboard", reload)}
      </div>

      <Panel className="exp-detail-header">
        <div className="exp-detail-header-top">
          <div className="exp-detail-title-block">
            {U.tb("All experiments", p.onBack, undefined, { icon: ArrowLeft })}
            <div className="exp-detail-title-row">
              {kindBadge(exp.kind, 12)}
              <h2>{exp.name}</h2>
              {exp.subject && <span className="experiment-subject-pill">{exp.subject}</span>}
            </div>
            {exp.description && <p className="exp-detail-desc">{exp.description}</p>}
            <div className="exp-detail-meta-row">
              <span>
                Owner <strong className="collab-owner-pill">{exp.owner}</strong>
              </span>
              {exp.group_filter && (
                <span>
                  Group filter <code className="monospace">{exp.group_filter}</code>
                </span>
              )}
              {U.tagList(exp.tag_filter)}
              {board.baseline_run_id && (
                <span>
                  Baseline {U.tb(board.baseline_run_id, () => p.onOpenRun(board.baseline_run_id!), "monospace")}
                  {board.baseline_value !== null ? ` (${formatChartValue(board.baseline_value)})` : ""}
                </span>
              )}
            </div>
          </div>
          <div className="exp-detail-actions">
            {canEdit ? (
              U.csel(
                "Experiment visibility",
                exp.visibility,
                (v) => {
                  const tid = exp.id;
                  void act.run(async () => {
                    const updated = await onUpdateExperiment(tid, { visibility: v as T.RunVisibility });
                    if (expIdRef.current !== tid) return;
                    res.setData((prev) =>
                      prev && prev.experiment.id === tid ? { ...prev, experiment: updated } : prev,
                    );
                    p.onNotify?.(`Experiment visibility set to ${updated.visibility}`);
                  }, "Unable to update visibility");
                },
                U.VIS_OPTS,
                act.busy,
              )
            ) : (
              <U.RunVisibilityBadge visibility={exp.visibility} sharedWith={exp.shared_with} />
            )}
            {topIds.length >= 2 &&
              U.pb("Compare top runs", () => p.onCompareRuns(topIds), { icon: GitCompareArrows, size: 13 })}
            {canEdit && (
              <>
                {U.btn("Edit", () => patchUi({ editing: true }), { icon: Edit3, size: 13 })}
                {U.btn(
                  "Delete",
                  () => {
                    delAct.clearError();
                    patchUi({ confirmDel: true });
                  },
                  { icon: Trash2, size: 13, aria: "Delete experiment" },
                )}
              </>
            )}
          </div>
        </div>
        <FormError error={act.error} />
      </Panel>

      {!board.tracker_available &&
        U.refreshWarn(
          "Live runs could not be queried from the tracker; metadata and notes remain available.",
          "Tracker unavailable",
          reload,
          { title: "Experiment tracker offline" },
        )}

      {board.researcher_breakdown.length > 0 &&
        U.region(
          { aria: "Researcher breakdown", cls: "exp-researchers-strip" },
          <>
            <div className="storage-subhead">
              <span>Researcher breakdown ({board.researcher_breakdown.length})</span>
            </div>
            <div className="exp-researcher-grid">
              {board.researcher_breakdown.map((i) => (
                <div key={i.owner} className="exp-researcher-card">
                  <div className="exp-researcher-card-head">
                    <span className="collab-owner-pill">{i.owner}</span>
                    {i.running_count > 0 && <span className="collab-researcher-live">{i.running_count} live</span>}
                  </div>
                  <div className="exp-researcher-stats">
                    <span>
                      <strong>{i.run_count}</strong> {i.run_count === 1 ? "run" : "runs"}
                    </span>
                    <span>
                      Best <strong className="monospace">{formatChartValue(i.best_value)}</strong>
                    </span>
                    {board.target_value !== null && (
                      <span>
                        <strong>{i.reached_target_count}</strong> hit target
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </>,
        )}

      {U.region(
        {
          aria: "Speedrun leaderboard",
          cls: "data-panel",
          title: exp.kind === "speedrun" ? "Speedrun leaderboard" : "Experiment runs",
          sub: board.metric_key
            ? `Ranked by ${board.target_value !== null ? `time to reach ${board.metric_key} ${goalOp} ${board.target_value}, then ` : ""}${board.goal}(${board.metric_key})`
            : "Matched runs sorted by recency",
          actions:
            selectedIds.length >= 2 &&
            U.pb(`Compare selected (${selectedIds.length})`, () => p.onCompareRuns(selectedIds), {
              icon: GitCompareArrows,
              size: 13,
            }),
        },
        U.tbl(board.entries, columns, (e) => e.run_id, {
          rowCls: (e) => (e.is_record ? "leaderboard-record-row" : undefined),
          cls: "leaderboard-table",
          empty: [
            "No matching runs yet",
            "Link runs to this experiment from Run Detail, or tag/group runs to match its filter.",
          ],
        }),
      )}

      <TeamNotesPanel
        targetType="experiment"
        targetId={exp.id}
        loadNotes={p.loadNotes}
        onCreateNote={p.onCreateNote}
        onDeleteNote={p.onDeleteNote}
        currentSubject={p.currentSubject}
        canAdminister={canAdminister}
        availableMetrics={board.metric_key ? [board.metric_key] : []}
        refreshRevision={refreshRevision + ui.noteRev}
      />

      <ExperimentFormModal
        open={ui.editing}
        initial={exp}
        onClose={() => patchUi({ editing: false })}
        onSubmit={async (input) => {
          const tid = exp.id,
            updated = await onUpdateExperiment(tid, input);
          if (expIdRef.current !== tid) return;
          res.setData((prev) => (prev && prev.experiment.id === tid ? { ...prev, experiment: updated } : prev));
          reload();
          p.onNotify?.(`Updated ${updated.name}`);
        }}
      />

      <ConfirmDialog
        open={ui.confirmDel}
        title={`Delete ${exp.name}?`}
        consequence="This removes the experiment metadata and leaderboard configuration. Individual tracked runs remain untouched."
        confirmLabel="Delete experiment"
        destructive
        busy={delAct.busy}
        error={delAct.error}
        onCancel={() => patchUi({ confirmDel: false })}
        onConfirm={() => {
          const tid = exp.id;
          void delAct.run(async () => {
            await p.onDeleteExperiment(tid);
            if (expIdRef.current !== tid) return;
            patchUi({ confirmDel: false });
            p.onNotify?.(`Deleted ${exp.name}`);
            p.onBack();
          }, "Unable to delete experiment");
        }}
      />
    </div>
  );
}
