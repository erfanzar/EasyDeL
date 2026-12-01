// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { GitBranch, GitCommitHorizontal, GitFork, RotateCcw } from "lucide-react";

import { formatDateTime } from "../lib/format";
import type {
  WorkflowForkChildSummary,
  WorkflowForkParentSummary,
  WorkflowRecord,
  WorkflowRevisionSummary,
} from "../types";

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
  const orderedRevs = [...revisions].sort((a, b) => a.version - b.version);

  const handleRevisionClick = (version: number) => {
    if (selection.against === "fork_parent") {
      onSelectComparison({ fromVersion: version, toVersion: workflow.latest_version });
      return;
    }
    if (selection.fromVersion === undefined) {
      onSelectComparison({ fromVersion: version, toVersion: workflow.latest_version });
      return;
    }
    if (selection.toVersion === undefined || selection.toVersion === selection.fromVersion) {
      const low = Math.min(selection.fromVersion, version);
      const high = Math.max(selection.fromVersion, version);
      onSelectComparison({ fromVersion: low, toVersion: high });
      return;
    }
    // Start a fresh 2-node diff selection anchored on the clicked version.
    const nextRight = version === workflow.latest_version ? Math.max(1, version - 1) : workflow.latest_version;
    onSelectComparison({
      fromVersion: Math.min(version, nextRight),
      toVersion: Math.max(version, nextRight),
    });
  };

  // Compute SVG layout coordinates for horizontal lineage flow
  const colWidth = 204;
  const gap = 42;
  const hasParent = Boolean(forkParent);
  const startX = hasParent ? colWidth + gap + 20 : 20;
  const revCount = Math.max(orderedRevs.length, 1);
  const forksX = startX + revCount * (colWidth + gap);
  const canvasW = Math.max(760, forksX + (forks.length > 0 ? colWidth + 24 : 20));
  const rowH = 104;
  const forksHeight = Math.max(1, forks.length) * 86 + 32;
  const canvasH = Math.max(180, forksHeight);
  const centerY = Math.round(canvasH / 2);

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
            {/* Parent -> v1 connector */}
            {hasParent && orderedRevs.length > 0 && (
              <path
                d={`M ${20 + colWidth} ${centerY} C ${20 + colWidth + gap / 2} ${centerY}, ${startX - gap / 2} ${centerY}, ${startX} ${centerY}`}
                fill="none"
                className={`wf-lineage-edge wf-lineage-edge-fork${selection.against === "fork_parent" ? " wf-lineage-edge-active" : ""}`}
              />
            )}

            {/* v1 -> v2 -> ... -> vN connectors */}
            {orderedRevs.slice(0, -1).map((rev, idx) => {
              const x1 = startX + idx * (colWidth + gap) + colWidth;
              const x2 = startX + (idx + 1) * (colWidth + gap);
              const inDiffRange =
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
                  className={`wf-lineage-edge wf-lineage-edge-rev${inDiffRange ? " wf-lineage-edge-active" : ""}`}
                />
              );
            })}

            {/* vK -> downstream fork connectors */}
            {forks.map((child, idx) => {
              const sourceIdx = Math.max(
                0,
                orderedRevs.findIndex((r) => r.version === child.forked_from_version),
              );
              const anchorIdx = sourceIdx >= 0 ? sourceIdx : orderedRevs.length - 1;
              const x1 = startX + Math.max(0, anchorIdx) * (colWidth + gap) + colWidth;
              const y2 = 24 + idx * 86 + 34;
              const mx = (x1 + forksX) / 2;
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
              style={{ left: "20px", top: `${centerY - rowH / 2}px`, width: `${colWidth}px`, height: `${rowH}px` }}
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
                {forkParent.viewable && (
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => onSelectComparison({ against: "fork_parent" })}
                  >
                    Diff vs parent
                  </button>
                )}
                {forkParent.viewable && onOpenWorkflow && (
                  <button type="button" className="text-button" onClick={() => onOpenWorkflow(forkParent.id)}>
                    Open
                  </button>
                )}
              </div>
            </div>
          )}

          {orderedRevs.map((rev, idx) => {
            const left = startX + idx * (colWidth + gap);
            const isLeft = selection.against !== "fork_parent" && selection.fromVersion === rev.version;
            const isRight = selection.against !== "fork_parent" && selection.toVersion === rev.version;
            const isLatest = rev.version === workflow.latest_version;
            return (
              <div
                key={rev.version}
                data-testid={`lineage-rev-v${rev.version}`}
                className={`wf-lineage-node wf-lineage-node-rev${isLeft || isRight ? " wf-lineage-node-selected" : ""}`}
                style={{
                  left: `${left}px`,
                  top: `${centerY - rowH / 2}px`,
                  width: `${colWidth}px`,
                  height: `${rowH}px`,
                }}
              >
                <div className="wf-lineage-node-top">
                  <span className="wf-pill wf-pill-flow">
                    <GitCommitHorizontal size={11} aria-hidden="true" /> v{rev.version}
                    {isLatest ? " (latest)" : ""}
                  </span>
                  {isLeft && <span className="wf-diff-tag wf-diff-tag-left">A</span>}
                  {isRight && <span className="wf-diff-tag wf-diff-tag-right">B</span>}
                </div>
                <button
                  type="button"
                  className="wf-lineage-node-btn"
                  onClick={() => handleRevisionClick(rev.version)}
                  title={rev.change_note || `Revision v${rev.version}`}
                >
                  <strong>{rev.change_note || `Revision v${rev.version}`}</strong>
                  <small>
                    {rev.author} · {formatDateTime(rev.created_at)}
                  </small>
                </button>
                <div className="wf-lineage-node-actions">
                  <code className="wf-sha-chip">{rev.content_sha256.slice(0, 8)}</code>
                  {canManage && !isLatest && onRestoreRevision && (
                    <button
                      type="button"
                      className="text-button"
                      onClick={() => onRestoreRevision(rev.version)}
                      title={`Restore v${rev.version} as a new latest revision`}
                    >
                      <RotateCcw size={11} aria-hidden="true" /> Restore
                    </button>
                  )}
                </div>
              </div>
            );
          })}

          {forks.map((child, idx) => (
            <div
              key={child.id}
              className="wf-lineage-node wf-lineage-node-fork"
              style={{ left: `${forksX}px`, top: `${24 + idx * 86}px`, width: `${colWidth}px`, height: "72px" }}
            >
              <div className="wf-lineage-node-top">
                <span className="wf-pill wf-pill-code">
                  <GitBranch size={11} aria-hidden="true" /> Fork · v{child.latest_version}
                </span>
              </div>
              <button type="button" className="wf-lineage-node-btn" onClick={() => onOpenWorkflow?.(child.id)}>
                <strong title={child.name}>{child.name}</strong>
                <small>by {child.owner}</small>
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
