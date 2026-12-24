// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useState } from "react";

import { diagnoseError } from "../lib/errorDiagnostics";
import { useAsyncAction } from "../lib/usePolledResource";
import type { DiscoveredTpus } from "../types";
import { ErrorCard } from "./ErrorCard";
import * as S from "./ui";

// The legacy skipped map can repeat a project reported by several identities.
// Group matching reasons, without losing distinct failures or their owners.
function projectFailures({ accounts = [], skipped }: DiscoveredTpus) {
  const failures = new Map<string, { project: string; reason: string; owners: string[] }>();
  const reported = new Set<string>();
  for (const entry of accounts) {
    for (const [project, reason] of Object.entries(entry.skipped)) {
      reported.add(project);
      const key = `${project}:${reason}`;
      const failure = failures.get(key) ?? { project, reason, owners: [] };
      failure.owners.push(entry.account);
      failures.set(key, failure);
    }
  }
  for (const [project, reason] of Object.entries(skipped)) {
    if (!reported.has(project)) failures.set(project, { project, reason, owners: [] });
  }
  if (!failures.size) return null;
  const rows = (
    <div className="panel-alert-stack">
      {[...failures].map(([key, { project, reason, owners }]) => {
        const title = `${project}: skipped${owners.length ? ` for ${owners.join(", ")}` : ""}`;
        const parsed = diagnoseError(reason, { project, fallbackTitle: title });
        return parsed.hasTechnicalDetails ? (
          <ErrorCard key={key} compact tone="warning" role="status" error={parsed} title={title} />
        ) : (
          <p className="panel-note" key={key}>
            {title} ({reason})
          </p>
        );
      })}
    </div>
  );
  if (failures.size <= 3) return rows;
  return (
    <details className="discovered-projects-details">
      <summary>Show {S.plural(failures.size, "project warning")}</summary>
      {rows}
    </details>
  );
}

function projectSummary({ discovered_at, account, accounts, projects, tpus, skipped }: DiscoveredTpus) {
  if (!discovered_at || !projects.length) return null;
  const counts = new Map<string, number>();
  for (const tpu of tpus) counts.set(tpu.project, (counts.get(tpu.project) ?? 0) + 1);
  // The merged skipped map omits projects that another login could fully read.
  const listed: string[] = [];
  let empty = 0;
  let incomplete = 0;
  const all = projects.map((project) => {
    const count = counts.get(project);
    const partial = Object.hasOwn(skipped, project);
    if (count) {
      const label = `${project} (${count}${partial ? ", incomplete" : ""})`;
      listed.push(label);
      return label;
    }
    if (partial) incomplete++;
    else empty++;
    return `${project} (${partial ? "unknown" : "0"})`;
  });
  const compact = projects.length > 6;
  const summary = [
    listed.join(", "),
    empty && S.plural(empty, "empty project"),
    incomplete && S.plural(incomplete, "incomplete project"),
  ];
  return (
    <div className="discovered-scope-wrap">
      <p className="panel-note discovered-scope">
        Listed{" "}
        {account && !accounts?.length && (
          <>
            as <strong>{account}</strong>{" "}
          </>
        )}
        across {S.plural(projects.length, "project")}: {compact ? summary.filter(Boolean).join(", ") : all.join(", ")}.
      </p>
      {compact && (
        <details className="discovered-projects-details">
          <summary>Show all {projects.length} scanned projects</summary>
          <p className="discovered-projects-list">{all.join(", ")}</p>
        </details>
      )}
    </div>
  );
}

export function DiscoveryAccounts({
  data,
  apply,
  pending,
}: {
  data: DiscoveredTpus;
  apply?: (accounts: string[]) => Promise<void>;
  pending: string[] | null;
}) {
  const { accounts = [], tpus } = data;
  const [draft, setDraft] = useState<string[] | null>(null);
  const save = useAsyncAction();
  const busy = save.busy || pending !== null;
  const selected = pending ?? draft ?? accounts.filter((a) => a.enabled).map((a) => a.account);
  const changed = accounts.some((a) => a.enabled !== selected.includes(a.account));
  const counts = new Map<string, number>();
  for (const tpu of tpus) {
    for (const id of tpu.accounts ?? []) counts.set(id, (counts.get(id) ?? 0) + 1);
  }

  return (
    <>
      {accounts.length > 0 && (
        <div className="discovery-accounts" role="group" aria-label="Discovery accounts">
          <div className="discovery-account-row">
            <strong>Discovery accounts</strong>
            {apply &&
              S.btn(
                busy ? "Applying…" : "Apply accounts",
                () => {
                  void save.run(async () => {
                    await apply(accounts.filter((a) => selected.includes(a.account)).map((a) => a.account));
                    setDraft(null);
                  }, "Could not update discovery accounts");
                },
                { dis: !changed || busy },
              )}
          </div>
          {accounts.map(({ account, active, enabled, projects, error }) => (
            <div className="discovery-account-row" key={account}>
              {apply ? (
                S.check(
                  account,
                  selected.includes(account),
                  () => {
                    save.clearError();
                    setDraft(S.toggleList(selected, account));
                  },
                  { aria: `Discover as ${account}`, disabled: busy, cls: "discovery-account-choice" },
                )
              ) : (
                <span>{account}</span>
              )}
              {active && <span>Active (gcloud default)</span>}
              {!(pending?.includes(account) ?? enabled) && <span>Disabled</span>}
              <span className="muted">
                {!data.discovered_at && enabled && !projects.length && !error
                  ? "Scanning projects…"
                  : `${S.plural(counts.get(account) ?? 0, "TPU")} in ${S.plural(projects.length, "project")}`}
              </span>
              {error && <span className="discovery-account-error">{error}</span>}
            </div>
          ))}
          <S.FormError error={save.error} />
        </div>
      )}
      {projectFailures(data)}
      {projectSummary(data)}
    </>
  );
}
