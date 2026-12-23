// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, Edit3, GitCompareArrows, Star, StarOff, Trash2, Trophy } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { TeamNotesPanel } from "../components/TeamNotesPanel";
import { MetaItem, RunAlertDot, VisIcon, runStatusLabel } from "../components/TrackingMeta";
import * as U from "../components/ui";
import { formatChartValue } from "../lib/metricGrouping";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { ExperimentFormModal, formatTargetTime } from "./ExperimentsPage";
import "../styles/analysis.css";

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

  const columns = useMemo<U.DataColumn<T.ExperimentLeaderboardEntry>[]>(() => {
    if (!board) return [];
    const timeCell = (e: T.ExperimentLeaderboardEntry) => {
      const seconds = e.time_to_target_s;
      if (e.reached_target)
        return (
          <span
            className="leaderboard-target-hit"
            title={seconds !== null ? `${Math.round(seconds).toLocaleString()} seconds` : undefined}
          >
            {seconds !== null ? formatTargetTime(seconds) : "Reached, time not recorded"}
          </span>
        );
      if (e.status === "running") return <span className="leaderboard-target-pending">In progress</span>;
      const ended = e.status === "finished" || e.status === "completed";
      return (
        <span className="muted">
          {ended ? "Not reached" : `Not reached, ${runStatusLabel(e.status).toLowerCase()}`}
        </span>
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
      U.col(
        "rank",
        "Rank",
        (e) => (
          <span className="leaderboard-rank-num" title={e.is_record ? "Record" : undefined}>
            {e.is_record && (
              <span className="leaderboard-record-icon" role="img" aria-label="Record">
                <Trophy size={12} aria-hidden="true" />
              </span>
            )}
            {e.rank}
          </span>
        ),
        "R:numeric",
      ),
      U.col(
        "run",
        "Run",
        (e) => {
          const base = Boolean(e.is_baseline || e.run_id === board.baseline_run_id);
          return (
            <div className="run-name-row">
              <RunAlertDot status={e.status} />
              {U.tb(e.name, () => p.onOpenRun(e.run_id), "run-name", { title: `${e.name} (${e.run_id})` })}
              {base && (
                <span className="leaderboard-baseline">
                  <Star size={12} fill="currentColor" aria-hidden="true" />
                  Baseline
                </span>
              )}
            </div>
          );
        },
        "run-name-cell",
      ),
      U.col("owner", "Researcher", (e) => e.owner || U.DASH),
      ...(board.target_value !== null
        ? [
            U.col<T.ExperimentLeaderboardEntry>("target", "Time to target", timeCell),
            U.col<T.ExperimentLeaderboardEntry>(
              "steps",
              "Steps",
              (e) => (e.reached_target && e.steps_to_target !== null ? e.steps_to_target.toLocaleString() : U.DASH),
              "R:numeric",
            ),
          ]
        : []),
      U.col("best", "Best", (e) => <strong>{formatChartValue(e.best_value)}</strong>, "R:numeric leaderboard-best"),
      U.col(
        "delta",
        "Vs baseline",
        (e) => {
          const d = e.delta_vs_baseline;
          if (d === null) return U.DASH;
          const good = board.goal === "min" ? d < 0 : d > 0;
          return (
            <span className={d === 0 ? undefined : good ? "compare-delta-good" : "compare-delta-bad"}>
              {`${d > 0 ? "+" : ""}${formatChartValue(d, true)}`}
            </span>
          );
        },
        "R:numeric",
      ),
      ...(canEdit
        ? [
            U.col<T.ExperimentLeaderboardEntry>(
              "pin",
              <span className="sr-only">Baseline</span>,
              (e) => {
                const base = Boolean(e.is_baseline || e.run_id === board.baseline_run_id);
                return U.btn(null, () => void pinBaseline(e.run_id), {
                  v: "i",
                  cls: "leaderboard-pin",
                  icon: base ? StarOff : Star,
                  size: 14,
                  aria: base ? `Unpin ${e.name} as baseline` : `Pin ${e.name} as baseline`,
                  title: base ? "Unpin baseline" : "Pin as baseline",
                  dis: ui.pinningId === e.run_id,
                });
              },
              "R:leaderboard-pin-cell",
            ),
          ]
        : []),
    ];
  }, [board, selectedSet, canEdit, ui.pinningId, p.onOpenRun, pinBaseline]);

  if (res.error && !board)
    return U.errCard(res.error, "Unable to load experiment", {
      panel: true,
      actions: [
        { label: "Back to experiments", onClick: p.onBack },
        { label: "Retry", onClick: reload },
      ],
    });
  if (!board) return <U.LoadingState label="Loading experiment leaderboard" />;

  const { experiment: exp } = board,
    goalOp = board.goal === "min" ? "≤" : "≥",
    topIds = board.entries.slice(0, 4).map((e) => e.run_id),
    boardTitle = exp.kind === "speedrun" ? "Speedrun leaderboard" : "Experiment runs",
    baselineName = board.entries.find((e) => e.run_id === board.baseline_run_id)?.name;

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        {U.tb("All experiments", p.onBack, "tracking-back", { icon: ArrowLeft })}
        <MetaItem label="ID" mono>
          {exp.id}
        </MetaItem>
        {board.metric_key && (
          <MetaItem label="Metric" mono>
            {board.metric_key}
            {board.target_value !== null
              ? ` ${goalOp} ${board.target_value}`
              : board.goal === "min"
                ? " (lower is better)"
                : " (higher is better)"}
          </MetaItem>
        )}
        <MetaItem label="Runs">{board.entries.length.toLocaleString()}</MetaItem>
        {U.refreshBtn("Refresh leaderboard", reload)}
      </div>

      <U.Panel className="exp-detail-header">
        <div className="exp-detail-header-top">
          <div className="exp-detail-title-block">
            <div className="exp-detail-title-row">
              <h2>{exp.name}</h2>
              <VisIcon visibility={exp.visibility} sharedWith={exp.shared_with} />
            </div>
            {exp.description && <p className="exp-detail-desc">{exp.description}</p>}
            <div className="exp-detail-meta-row">
              {exp.kind === "speedrun" && <span>Speedrun</span>}
              {exp.subject && (
                <span>
                  Track <strong>{exp.subject}</strong>
                </span>
              )}
              <span>
                Owner <strong>{exp.owner}</strong>
              </span>
              {exp.group_filter && (
                <span>
                  Group filter <code className="monospace">{exp.group_filter}</code>
                </span>
              )}
              {U.tagList(exp.tag_filter)}
              {board.baseline_run_id && (
                <span>
                  Baseline{" "}
                  {U.tb(
                    baselineName ?? board.baseline_run_id,
                    () => p.onOpenRun(board.baseline_run_id!),
                    baselineName ? undefined : "monospace",
                  )}
                  {board.baseline_value !== null ? ` (${formatChartValue(board.baseline_value)})` : ""}
                </span>
              )}
            </div>
          </div>
          <div className="exp-detail-actions">
            {canEdit
              ? U.srSel(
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
                  { cls: "collab-compact-select", disabled: act.busy },
                )
              : null}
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
        <U.FormError error={act.error} />
      </U.Panel>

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
            <h3 className="exp-researchers-title">Researchers</h3>
            <ul className="exp-researcher-list">
              {board.researcher_breakdown.map((i) => (
                <li key={i.owner} className="exp-researcher-row">
                  <strong>{i.owner}</strong>
                  <span>
                    <strong>{i.run_count}</strong> {i.run_count === 1 ? "run" : "runs"}
                  </span>
                  {i.running_count > 0 && <span className="collab-researcher-live">{i.running_count} running</span>}
                  <span>
                    Best <strong className="monospace">{formatChartValue(i.best_value)}</strong>
                  </span>
                  {board.target_value !== null && (
                    <span>
                      <strong>{i.reached_target_count}</strong> reached target
                    </span>
                  )}
                </li>
              ))}
            </ul>
          </>,
        )}

      {U.region(
        {
          aria: boardTitle,
          cls: "data-panel",
          title: boardTitle,
          sub: board.metric_key
            ? `Ranked by ${board.target_value !== null ? `time to reach ${board.metric_key} ${goalOp} ${board.target_value}, then by ` : ""}${board.goal === "min" ? "lowest" : "highest"} ${board.metric_key}`
            : "No metric set, so the newest runs come first",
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
            "Open a run and add it to this experiment, or give runs a group or tags that match its filters.",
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
