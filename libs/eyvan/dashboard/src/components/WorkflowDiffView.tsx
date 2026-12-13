// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Code2, GitCompareArrows, Layers, LoaderCircle, Package } from "lucide-react";
import { useMemo } from "react";

import type {
  WorkflowDiffResponse,
  WorkflowHookDiffEntry,
  WorkflowPackageDiffEntry,
  WorkflowRevisionSummary,
  WorkflowSemanticChange,
} from "../types";
import type { LineageSelection } from "./WorkflowLineageGraph";

export interface WorkflowDiffViewProps {
  diff: WorkflowDiffResponse | null;
  loading?: boolean;
  error?: string | null;
  revisions: WorkflowRevisionSummary[];
  hasForkParent: boolean;
  selection: LineageSelection;
  onChangeSelection: (next: LineageSelection) => void;
}

function fmtVal(val: unknown): string {
  if (val === undefined) return "—";
  if (val === null) return "null";
  if (typeof val === "string") return val;
  try {
    return JSON.stringify(val);
  } catch {
    return String(val);
  }
}

const repoSpec = (rec: Record<string, unknown> | null | undefined, fallback: string) =>
  rec?.repo
    ? `${String(rec.repo)}@${String(rec.resolved_commit ?? rec.ref ?? "main")}`
    : String(rec?.package_spec ?? fallback);

function normalizePackageDiffs(entries: WorkflowPackageDiffEntry[]): WorkflowSemanticChange[] {
  return entries.flatMap((pkg): WorkflowSemanticChange[] => {
    const base = pkg.label || pkg.id;
    if (pkg.kind === "added") return [{ path: base, kind: "added", after: repoSpec(pkg.after, pkg.label) }];
    if (pkg.kind === "removed") return [{ path: base, kind: "removed", before: repoSpec(pkg.before, pkg.label) }];
    if (pkg.changed_fields.length > 0) {
      return pkg.changed_fields.map((field) => ({
        path: `${base}.${field}`,
        kind: "changed",
        before: pkg.before?.[field],
        after: pkg.after?.[field],
      }));
    }
    return [{ path: base, kind: "changed", before: pkg.before, after: pkg.after }];
  });
}

function normalizeHookDiffs(entries: WorkflowHookDiffEntry[]): WorkflowSemanticChange[] {
  return entries.flatMap((hook): WorkflowSemanticChange[] => {
    const base = hook.label || hook.id;
    const named = `${base} (${hook.target ?? "hook"})`;
    if (hook.kind === "added") return [{ path: named, kind: "added", after: hook.after?.entrypoint ?? hook.after }];
    if (hook.kind === "removed") {
      return [{ path: named, kind: "removed", before: hook.before?.entrypoint ?? hook.before }];
    }
    if (hook.input_changes.length > 0) {
      return hook.input_changes.map((inp) => ({
        path: `${base}.inputs.${inp.name}`,
        kind: inp.kind,
        before: inp.before,
        after: inp.after,
      }));
    }
    return [
      {
        path: named,
        kind: "changed",
        before: hook.before?.entrypoint ?? hook.before,
        after: hook.after?.entrypoint ?? hook.after,
      },
    ];
  });
}

function ChangeGroup({
  title,
  icon,
  changes,
}: {
  title: string;
  icon: "pkg" | "hook" | "cfg";
  changes: WorkflowSemanticChange[];
}) {
  if (changes.length === 0) return null;
  const Icon = icon === "pkg" ? Package : icon === "hook" ? Code2 : Layers;
  return (
    <div className="wf-diff-group">
      <div className="wf-diff-group-title">
        <Icon size={13} aria-hidden="true" />
        <span>{title}</span>
        <span className="wf-pill">{changes.length}</span>
      </div>
      <div className="wf-diff-rows">
        {changes.map((chg, idx) => (
          <div key={`${chg.path}-${idx}`} className={`wf-diff-semantic-row wf-diff-kind-${chg.kind ?? "changed"}`}>
            <code className="wf-diff-path">{chg.path}</code>
            {chg.summary ? (
              <span className="wf-diff-summary">{chg.summary}</span>
            ) : (
              <span className="wf-diff-values">
                {chg.before !== undefined && <span className="wf-val-before">{fmtVal(chg.before)}</span>}
                {chg.before !== undefined && chg.after !== undefined && <span className="wf-val-arrow">→</span>}
                {chg.after !== undefined && <span className="wf-val-after">{fmtVal(chg.after)}</span>}
              </span>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

const udiffLineClass = (line: string) =>
  line.startsWith("+++") || line.startsWith("---")
    ? "wf-udiff-meta"
    : line.startsWith("@@")
      ? "wf-udiff-hunk"
      : line.startsWith("+")
        ? "wf-udiff-add"
        : line.startsWith("-")
          ? "wf-udiff-del"
          : "wf-udiff-ctx";

export function WorkflowDiffView({
  diff,
  loading = false,
  error = null,
  revisions,
  hasForkParent,
  selection,
  onChangeSelection,
}: WorkflowDiffViewProps) {
  const sorted = useMemo(() => [...revisions].sort((a, b) => a.version - b.version), [revisions]);
  const { packageRows, hookRows, configRows } = useMemo(
    () =>
      diff
        ? {
            packageRows: normalizePackageDiffs(diff.packages_diff),
            hookRows: normalizeHookDiffs(diff.hooks_diff),
            configRows: diff.semantic_changes.filter((c) => c.category !== "packages" && c.category !== "hooks"),
          }
        : { packageRows: [], hookRows: [], configRows: [] },
    [diff],
  );
  const totalSemantic = packageRows.length + hookRows.length + configRows.length;

  return (
    <section className="panel wf-diff-panel" data-testid="workflow-diff-view">
      <div className="panel-header wf-diff-header">
        <div className="wf-diff-title-wrap">
          <GitCompareArrows size={15} aria-hidden="true" />
          <div>
            <h2>Semantic &amp; YAML Diff</h2>
            <p>
              {diff
                ? `${diff.left_label} → ${diff.right_label}`
                : "Select two revisions or compare against fork parent"}
            </p>
          </div>
        </div>

        <div className="wf-diff-selectors">
          {hasForkParent && (
            <button
              type="button"
              className={`button button-secondary${selection.against === "fork_parent" ? " wf-btn-active" : ""}`}
              onClick={() => onChangeSelection({ against: "fork_parent" })}
            >
              Compare vs Fork Parent
            </button>
          )}
          {sorted.length > 0 && (
            <>
              <label className="wf-diff-select">
                <span>From</span>
                <select
                  aria-label="Diff from version"
                  value={selection.against === "fork_parent" ? "" : String(selection.fromVersion ?? sorted[0].version)}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) {
                      onChangeSelection({
                        fromVersion: v,
                        toVersion: selection.toVersion ?? sorted[sorted.length - 1].version,
                      });
                    }
                  }}
                >
                  {selection.against === "fork_parent" && <option value="">Fork parent</option>}
                  {sorted.map((r) => (
                    <option key={r.version} value={r.version}>
                      v{r.version}
                    </option>
                  ))}
                </select>
              </label>
              <label className="wf-diff-select">
                <span>To</span>
                <select
                  aria-label="Diff to version"
                  value={String(selection.toVersion ?? sorted[sorted.length - 1].version)}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) {
                      onChangeSelection({
                        fromVersion: selection.fromVersion ?? sorted[0].version,
                        toVersion: v,
                      });
                    }
                  }}
                >
                  {sorted.map((r) => (
                    <option key={r.version} value={r.version}>
                      v{r.version}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}
        </div>
      </div>

      {loading && (
        <div className="wf-muted-row wf-diff-pad">
          <LoaderCircle size={14} className="spin" aria-hidden="true" /> Computing diff…
        </div>
      )}
      {error && (
        <div className="form-error wf-diff-pad" role="alert">
          {error}
        </div>
      )}

      {!loading && !error && diff && (
        <div className="wf-diff-body">
          <div className="wf-diff-semantic-pane">
            <h3>Semantic Changes ({totalSemantic})</h3>
            {totalSemantic === 0 ? (
              <p className="field-hint">
                No semantic differences between {diff.left_label} and {diff.right_label}.
              </p>
            ) : (
              <>
                <ChangeGroup title="Custom Repos & Packages" icon="pkg" changes={packageRows} />
                <ChangeGroup title="Python Imports & Hook Inputs" icon="hook" changes={hookRows} />
                <ChangeGroup title="Model, Trainer, Sharding & Hardware" icon="cfg" changes={configRows} />
              </>
            )}
          </div>

          <div className="wf-diff-unified-pane">
            <h3>Unified YAML Diff</h3>
            {diff.yaml_unified_diff.trim() ? (
              <pre className="wf-unified-diff" aria-label="Unified YAML diff">
                {diff.yaml_unified_diff.split("\n").map((line, idx) => (
                  <span key={idx} className={`wf-udiff-line ${udiffLineClass(line)}`}>
                    {line}
                    {"\n"}
                  </span>
                ))}
              </pre>
            ) : (
              <p className="field-hint">YAML documents are identical.</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
