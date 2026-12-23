// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type * as T from "../types";
import { zonesForOffer } from "./format";

/** The form's pair fields are one line of `key=value, key=value`, which cannot carry every stored value unchanged. */
const fitsPairText = ([key, value]: [string, string]) =>
  key !== "" &&
  key === key.trim() &&
  !/[=,\r\n]/.test(key) &&
  value.trim() !== "" &&
  value === value.trimEnd() &&
  !/[,\r\n]/.test(value);

function splitPairs(pairs: T.StrMap) {
  const entries = Object.entries(pairs);
  return {
    text: entries
      .filter(fitsPairText)
      .map(([k, v]) => `${k}=${v}`)
      .join(", "),
    kept: Object.fromEntries(entries.filter((entry) => !fitsPairText(entry))),
  };
}

/** Form values for a new submission, plus the settings the form cannot show and a name for each. */
export function startingValues({ form, hidden }: T.ResubmitSource) {
  const environment = splitPairs(form.environment);
  const labels = splitPairs(form.labels);
  const named = (what: string, names: string[] = []) => names.length > 0 && `${what} ${names.join(", ")}`;
  const keptNames = [
    named("environment", Object.keys(environment.kept)),
    named("labels", Object.keys(labels.kept)),
    named("secrets", Object.keys(hidden.secretMounts ?? {})),
    named("packages", hidden.dependencies),
    named("assets", hidden.namedAssets),
    Boolean(hidden.setup) && "setup script",
    Boolean(hidden.workspace) && "uploaded code",
    Boolean(hidden.tpuChips) && "chip selection",
    Boolean(hidden.crossRegionTransferPolicy) && "cross-region transfer policy",
    Boolean(hidden.canSubmitChildren) && "permission to submit child jobs",
    Boolean(hidden.intraBandPriority) && "priority within its band",
    "retry and interruption limits",
  ].filter((name): name is string => Boolean(name));
  return {
    form: {
      name: form.name ?? "",
      command: form.command,
      pods: form.pods,
      priority: form.priority,
      // The field steps in quarter hours; a value between steps would block the submission.
      estimatedDurationHours: Math.max(0.25, Math.ceil(form.estimatedDurationSeconds / 900) / 4),
      checkpointable: form.checkpointable,
      checkpointHook: form.checkpointHook ?? "",
      checkpointUri: form.checkpointUri ?? "",
      environment: environment.text,
      labels: labels.text,
    },
    kept: { hidden, environment: environment.kept, labels: labels.kept },
    keptNames,
  };
}

/** The zone a workload is held to, when its hardware is offered in others too. */
export function pinnedZone(poolIds: string[], offered: readonly T.AvailableShape[]): string {
  const zones = zonesForOffer(offered.filter((p) => poolIds.includes(p.pool)));
  return zones.length === 1 && zonesForOffer(offered).length > 1 ? zones[0] : "";
}
