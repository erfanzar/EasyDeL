// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { GitBranch, GitCommitHorizontal, GitFork, RotateCcw } from "lucide-react";
import { useMemo } from "react";

import { formatDateTime } from "../lib/format";
import type {
  WorkflowForkChildSummary,
  WorkflowForkParentSummary,
  WorkflowRecord,
  WorkflowRevisionSummary,
} from "../types";
import * as U from "./ui";

export interface LineageSelection {
  fromVersion?: number;
  toVersion?: number;
  against?: "fork_parent";
}

export interface WorkflowLineageGraphProps {
  workflow: WorkflowRecord;
  revisions: WorkflowRevisionSummary[];
  forkParent: WorkflowForkParentSummary | null;
  forks: WorkflowForkChildSummary[];
  selection: LineageSelection;
  onSelectComparison: (next: LineageSelection) => void;
  onOpenWorkflow?: (workflowId: string) => void;
  onRestoreRevision?: (version: number) => void;
  canManage?: boolean;
}

const COL_W = 204,
  GAP = 42,
  ROW_H = 104;

export function WorkflowLineageGraph({
  workflow,
  revisions,
  forkParent,
  forks,
  selection,
  onSelectComparison,
  onOpenWorkflow,
  onRestoreRevision,
  canManage = false,
}: WorkflowLineageGraphProps) {
  const orderedRevs = useMemo(() => [...revisions].sort((a, b) => a.version - b.version), [revisions]);

  const handleRevisionClick = (version: number) => {
    if (selection.against === "fork_parent" || selection.fromVersion === undefined) {
      return onSelectComparison({ fromVersion: version, toVersion: workflow.latest_version });
    }
    if (selection.toVersion === undefined || selection.toVersion === selection.fromVersion) {
      return onSelectComparison({
        fromVersion: Math.min(selection.fromVersion, version),
        toVersion: Math.max(selection.fromVersion, version),
      });
    }
    const nextRight = version === workflow.latest_version ? Math.max(1, version - 1) : workflow.latest_version;
    onSelectComparison({ fromVersion: Math.min(version, nextRight), toVersion: Math.max(version, nextRight) });
  };

  const startX = forkParent ? COL_W + GAP + 20 : 20,
    forksX = startX + Math.max(orderedRevs.length, 1) * (COL_W + GAP),
    canvasW = Math.max(760, forksX + (forks.length > 0 ? COL_W + 24 : 20)),
    canvasH = Math.max(180, Math.max(1, forks.length) * 86 + 32),
    centerY = Math.round(canvasH / 2),
    boxStyle = (left: number, top: number, h = ROW_H) => ({
      left: `${left}px`,
      top: `${top}px`,
      width: `${COL_W}px`,
      height: `${h}px`,
    });

  return (
    <div className="wf-lineage-shell" data-testid="workflow-lineage-graph">
      <div className="wf-lineage-header">
        <div>
          <h3>Revision &amp; Fork Lineage</h3>
          <p>Click any revision node (or the Fork Parent) to compare versions in the Semantic Diff below.</p>
        </div>
        <div className="wf-lineage-selection-pill">
          Comparing:{" "}
          <strong>
            {selection.against === "fork_parent"
              ? `Parent (${forkParent?.name ?? "upstream"}@v${workflow.forked_from_version ?? 1}) → v${workflow.latest_version}`
              : `v${selection.fromVersion ?? 1} → v${selection.toVersion ?? workflow.latest_version}`}
          </strong>
        </div>
      </div>

      <div className="wf-lineage-scroll">
        <div className="wf-lineage-canvas" style={{ width: `${canvasW}px`, height: `${canvasH}px` }}>
          <svg
            className="wf-lineage-svg"
            viewBox={`0 0 ${canvasW} ${canvasH}`}
            width={canvasW}
            height={canvasH}
            aria-hidden="true"
          >
            {forkParent && orderedRevs.length > 0 && (
              <path
                d={`M ${20 + COL_W} ${centerY} C ${20 + COL_W + GAP / 2} ${centerY}, ${startX - GAP / 2} ${centerY}, ${startX} ${centerY}`}
                fill="none"
                className={`wf-lineage-edge wf-lineage-edge-fork${selection.against === "fork_parent" ? " wf-lineage-edge-active" : ""}`}
              />
            )}
            {orderedRevs.slice(0, -1).map((rev, idx) => {
              const x1 = startX + idx * (COL_W + GAP) + COL_W,
                x2 = startX + (idx + 1) * (COL_W + GAP),
                active =
                  selection.against !== "fork_parent" &&
                  selection.fromVersion !== undefined &&
                  selection.toVersion !== undefined &&
                  rev.version >= selection.fromVersion &&
                  rev.version < selection.toVersion;
              return (
                <path
                  key={`rev-edge-${rev.version}`}
                  d={`M ${x1} ${centerY} L ${x2} ${centerY}`}
                  fill="none"
                  className={`wf-lineage-edge wf-lineage-edge-rev${active ? " wf-lineage-edge-active" : ""}`}
                />
              );
            })}
            {forks.map((child, idx) => {
              const src = orderedRevs.findIndex((r) => r.version === child.forked_from_version),
                x1 = startX + Math.max(0, src >= 0 ? src : orderedRevs.length - 1) * (COL_W + GAP) + COL_W,
                y2 = 24 + idx * 86 + 34,
                mx = (x1 + forksX) / 2;
              return (
                <path
                  key={`fork-edge-${child.id}`}
                  d={`M ${x1} ${centerY} C ${mx} ${centerY}, ${mx} ${y2}, ${forksX} ${y2}`}
                  fill="none"
                  className="wf-lineage-edge wf-lineage-edge-fork"
                />
              );
            })}
          </svg>

          {forkParent && (
            <div
              className={`wf-lineage-node wf-lineage-node-parent${selection.against === "fork_parent" ? " wf-lineage-node-selected" : ""}`}
              style={boxStyle(20, centerY - ROW_H / 2)}
            >
              <div className="wf-lineage-node-top">
                <span className="wf-pill wf-pill-model">
                  <GitFork size={11} aria-hidden="true" /> Parent @v
                  {workflow.forked_from_version ?? forkParent.version ?? 1}
                </span>
              </div>
              <strong className="wf-lineage-node-title" title={forkParent.name ?? forkParent.id}>
                {forkParent.viewable && forkParent.name ? forkParent.name : `Private parent (${forkParent.id})`}
              </strong>
              <small className="wf-lineage-node-sub">
                {forkParent.viewable && forkParent.owner ? `owner: ${forkParent.owner}` : "Access restricted"}
              </small>
              <div className="wf-lineage-node-actions">
                {forkParent.viewable && U.tb("Diff vs parent", () => onSelectComparison({ against: "fork_parent" }))}
                {forkParent.viewable && onOpenWorkflow && U.tb("Open", () => onOpenWorkflow(forkParent.id))}
              </div>
            </div>
          )}

          {orderedRevs.map((rev, idx) => {
            const isLeft = selection.against !== "fork_parent" && selection.fromVersion === rev.version,
              isRight = selection.against !== "fork_parent" && selection.toVersion === rev.version,
              isLatest = rev.version === workflow.latest_version,
              note = rev.change_note || `Revision v${rev.version}`;
            return (
              <div
                key={rev.version}
                data-testid={`lineage-rev-v${rev.version}`}
                className={`wf-lineage-node wf-lineage-node-rev${isLeft || isRight ? " wf-lineage-node-selected" : ""}`}
                style={boxStyle(startX + idx * (COL_W + GAP), centerY - ROW_H / 2)}
              >
                <div className="wf-lineage-node-top">
                  <span className="wf-pill wf-pill-flow">
                    <GitCommitHorizontal size={11} aria-hidden="true" /> v{rev.version}
                    {isLatest ? " (latest)" : ""}
                  </span>
                  {isLeft && <span className="wf-diff-tag wf-diff-tag-left">A</span>}
                  {isRight && <span className="wf-diff-tag wf-diff-tag-right">B</span>}
                </div>
                {U.rb(
                  <>
                    <strong>{note}</strong>
                    <small>
                      {rev.author} · {formatDateTime(rev.created_at)}
                    </small>
                  </>,
                  () => handleRevisionClick(rev.version),
                  "wf-lineage-node-btn",
                  { title: note },
                )}
                <div className="wf-lineage-node-actions">
                  <code className="wf-sha-chip">{rev.content_sha256.slice(0, 8)}</code>
                  {canManage &&
                    !isLatest &&
                    onRestoreRevision &&
                    U.tb("Restore", () => onRestoreRevision(rev.version), undefined, {
                      icon: RotateCcw,
                      size: 11,
                      title: `Restore v${rev.version} as a new latest revision`,
                    })}
                </div>
              </div>
            );
          })}

          {forks.map((child, idx) => (
            <div
              key={child.id}
              className="wf-lineage-node wf-lineage-node-fork"
              style={boxStyle(forksX, 24 + idx * 86, 72)}
            >
              <div className="wf-lineage-node-top">
                <span className="wf-pill wf-pill-code">
                  <GitBranch size={11} aria-hidden="true" /> Fork · v{child.latest_version}
                </span>
              </div>
              {U.rb(
                <>
                  <strong title={child.name}>{child.name}</strong>
                  <small>by {child.owner}</small>
                </>,
                () => onOpenWorkflow?.(child.id),
                "wf-lineage-node-btn",
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
