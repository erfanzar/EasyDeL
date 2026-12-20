// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent } from "react";

import { groupShapeOffers, zonesForOffer } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { formatHookJson, JsonTextarea, parseHookJson } from "./easydel/hookJson";
import * as U from "./ui";

export interface WorkflowRerunDrawerProps {
  open: boolean;
  workflow: T.WorkflowRecord;
  revision: T.WorkflowRevisionRecord;
  revisions?: T.WorkflowRevisionSummary[];
  loadRevision?: (version: number, signal?: AbortSignal) => Promise<T.WorkflowRevisionResponse>;
  shapes: T.AvailableShape[];
  onClose: () => void;
  onLaunch: (input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
}

const parseOverrideValue = (raw: string, type: T.HookInputValueType): unknown => {
  if (type === "bool") return raw === "true" || raw === "1";
  if (type === "int") return Number.isFinite(Number.parseInt(raw, 10)) ? Number.parseInt(raw, 10) : 0;
  if (type === "float") return Number.isFinite(Number.parseFloat(raw)) ? Number.parseFloat(raw) : 0;
  if (type === "json") return parseHookJson(raw).value;
  return raw;
};
const hookBaseRaw = (h: T.WorkflowCallableHook, f: T.HookInputField) =>
  h.inputs[f.name] !== undefined ? h.inputs[f.name] : (f.default ?? "");
const fmtHookVal = (v: unknown, vt: T.HookInputValueType) =>
  vt === "json" ? formatHookJson(v) : v == null ? "" : String(v);
const buildInitialHookInputs = (rev: T.WorkflowRevisionRecord): Record<string, Record<string, string>> =>
  Object.fromEntries(
    rev.runtime.python_hooks
      .filter((h) => h.enabled && h.input_schema.length > 0)
      .map((h) => [
        h.id,
        Object.fromEntries(h.input_schema.map((f) => [f.name, fmtHookVal(hookBaseRaw(h, f), f.value_type)])),
      ]),
  );
const valuesEqual = (a: unknown, b: unknown) => {
  if (Object.is(a, b)) return true;
  if (typeof a === "object" && a && typeof b === "object" && b) {
    try {
      return JSON.stringify(a) === JSON.stringify(b);
    } catch {
      return false;
    }
  }
  return false;
};
const initialRerunForm = (rev: T.WorkflowRevisionRecord, defaultOffer = "") => ({
  offer: rev.hardware.fleet && rev.hardware.shape ? `${rev.hardware.fleet}/${rev.hardware.shape}` : defaultOffer,
  pods: rev.hardware.pods,
  zone: rev.hardware.zone ?? "",
  priority: rev.hardware.priority_band as T.PriorityBand,
  hours: Math.max(0.25, Math.round((rev.hardware.estimated_duration_seconds / 3600) * 100) / 100),
  launchName: "",
  refOverride: "",
  lrOverride: "",
  batchOverride: "",
  stepsOverride: "",
});
const PRIORITIES: readonly U.SelectOpt[] = [
  ["production", "Production"],
  ["interactive", "Interactive"],
  ["batch", "Batch"],
];

export function WorkflowRerunDrawer({
  open,
  workflow,
  revision,
  revisions = [],
  loadRevision,
  shapes,
  onClose,
  onLaunch,
}: WorkflowRerunDrawerProps) {
  const [version, setVersion] = useState(revision.version);
  const [f, patchF, setF] = U.usePatch(() => initialRerunForm(revision));
  const [hookEdits, setHookEdits] = useState<{ ver: number; vals: Record<string, Record<string, string>> }>({
    ver: -1,
    vals: {},
  });
  const launchAct = useAsyncAction();

  const needRemoteRev = Boolean(open && loadRevision && version !== revision.version);
  const revRes = U.useQuery((sig) => loadRevision!(version, sig), [loadRevision, version], {
    enabled: needRemoteRev,
  });
  const activeRevision =
    version === revision.version ? revision : revRes.data?.revision.version === version ? revRes.data.revision : null;
  const loadingRevision = needRemoteRev && revRes.loading;
  const revisionReady = !loadingRevision && activeRevision !== null && activeRevision.version === version;
  const shownRevision = activeRevision ?? revision;

  const offers = useMemo(() => groupShapeOffers(shapes), [shapes]);
  const zones = zonesForOffer(offers.find(([k]) => k === f.offer)?.[1] ?? []);
  const hooksWithSchema = useMemo(
    () =>
      revisionReady ? activeRevision.runtime.python_hooks.filter((h) => h.enabled && h.input_schema.length > 0) : [],
    [activeRevision, revisionReady],
  );
  const baseHookInputs = useMemo(
    () => (revisionReady && activeRevision ? buildInitialHookInputs(activeRevision) : {}),
    [activeRevision, revisionReady],
  );
  const hookInputs = hookEdits.ver === version ? hookEdits.vals : baseHookInputs;
  const jsonErrors: Record<string, string> = {};
  for (const hook of hooksWithSchema)
    for (const field of hook.input_schema) {
      if (field.value_type !== "json") continue;
      const err = parseHookJson(hookInputs[hook.id]?.[field.name] ?? "").error;
      if (err) jsonErrors[`${hook.id}.${field.name}`] = err;
    }
  const jsonInvalid = Object.keys(jsonErrors).length > 0;

  useEffect(() => {
    if (!open) return;
    setVersion(revision.version);
    launchAct.clearError();
    setF(initialRerunForm(revision, offers.length === 1 ? offers[0][0] : ""));
    setHookEdits({ ver: -1, vals: {} });
  }, [open, offers, revision, setF]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    launchAct.clearError();
    const [fleet, shape] = f.offer.split("/", 2);
    if (!fleet || !shape) return launchAct.setError("Choose a fleet and hardware shape to launch on.");
    const configOverrides: Record<string, unknown> = {};
    for (const [raw, key, posInt, msg] of [
      [f.lrOverride, "trainer.learning_rate", false, "Learning rate override must be a valid number."],
      [f.batchOverride, "trainer.total_batch_size", true, "Batch size override must be a positive integer."],
      [f.stepsOverride, "trainer.max_training_steps", true, "Max training steps override must be a positive integer."],
    ] as const) {
      if (!raw.trim()) continue;
      const n = posInt ? Number.parseInt(raw.trim(), 10) : Number(raw.trim());
      if (!Number.isFinite(n) || (posInt && n <= 0)) return launchAct.setError(msg);
      configOverrides[key] = n;
    }
    const hookOverrides: Record<string, Record<string, unknown>> = {};
    for (const hook of hooksWithSchema) {
      const vals = hookInputs[hook.id];
      if (!vals) continue;
      const typed: Record<string, unknown> = {};
      for (const field of hook.input_schema) {
        if (vals[field.name] === undefined) continue;
        if (field.value_type === "json") {
          if (jsonErrors[`${hook.id}.${field.name}`]) return launchAct.setError("Fix the invalid JSON hook inputs.");
          if (!vals[field.name].trim()) continue; // empty = use the revision default
        }
        const parsed = parseOverrideValue(vals[field.name], field.value_type);
        const baseRaw = hookBaseRaw(hook, field);
        const base =
          typeof baseRaw === "string" && field.value_type !== "str"
            ? parseOverrideValue(baseRaw, field.value_type)
            : baseRaw;
        if (!valuesEqual(parsed, base)) typed[field.name] = parsed;
      }
      if (Object.keys(typed).length) hookOverrides[hook.id] = typed;
    }
    const ok = await launchAct.run(
      () =>
        onLaunch({
          version,
          fleet,
          shape,
          pods: f.pods,
          zone: f.zone || undefined,
          name: f.launchName.trim() || undefined,
          priority_band: f.priority,
          estimated_duration_seconds: Math.max(60, Math.round(f.hours * 3600)),
          ...(Object.keys(configOverrides).length ? { config_overrides: configOverrides } : {}),
          ...(Object.keys(hookOverrides).length ? { hook_inputs_overrides: hookOverrides } : {}),
          ...(f.refOverride.trim() ? { ref_override: f.refOverride.trim() } : {}),
        }),
      "Unable to launch workflow.",
    );
    if (ok) onClose();
  };

  const revOpts: U.SelectOpt[] = revisions.length
    ? revisions.map((r) => [
        String(r.version),
        `v${r.version}${r.version === workflow.latest_version ? " (latest)" : ""} - ${r.change_note || r.author}`,
      ])
    : [[String(revision.version), `v${revision.version} (latest)`]];
  const offerOpts: U.SelectOpt[] = [
    ...offers.map(([key, pools]): U.SelectOpt => [key, `${key} (${U.plural(pools.length, "pool")})`]),
    ...(f.offer && !offers.some(([k]) => k === f.offer) ? [f.offer] : []),
  ];

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      busy={launchAct.busy}
      testId="workflow-rerun-drawer"
      scrimLabel="Close rerun drawer"
      closeLabel="Close rerun dialog"
      title={`Launch ${workflow.name}`}
      subtitle="Launches under your project quota and policy with an automatic Idempotency-Key. Tweak hardware or custom Python hook inputs without creating a new revision."
      onSubmit={(e) => void handleSubmit(e)}
      footer={
        <>
          {U.btn("Cancel", onClose, { dis: launchAct.busy })}
          {U.submitBtn(`Launch v${version}`, launchAct.busy, "Launching…", {
            icon: Ic.Rocket,
            busyIcon: Ic.LoaderCircle,
            sz: 15,
            disabled: launchAct.busy || loadingRevision || !f.offer || jsonInvalid,
          })}
        </>
      }
    >
      <U.FormError error={launchAct.error ?? (needRemoteRev ? revRes.errorMessage : null)} />
      <fieldset>
        <legend>Revision and hardware</legend>
        <div className="form-col">
          {U.fieldSel(
            "Workflow revision",
            String(version),
            (v) => {
              setVersion(Number(v));
              setHookEdits({ ver: -1, vals: {} });
            },
            revOpts,
            {
              aria: "Launch revision",
            },
          )}
          {U.inp("Run name (optional)", f.launchName, (launchName) => patchF({ launchName }), {
            aria: "Launch run name",
            ph: `${workflow.name}-v${version}`,
          })}
          {U.fieldSel("Hardware shape", f.offer, (offer) => patchF({ offer, zone: "" }), offerOpts, {
            aria: "Rerun hardware shape",
            empty: "Choose hardware",
            required: true,
          })}
          {U.inp("Pods", f.pods, (v) => patchF({ pods: Math.max(1, Number(v) || 1) }), {
            cls: "field field-short",
            aria: "Rerun pods",
            type: "number",
            min: 1,
            max: 256,
          })}
          {U.fieldSel(
            "Zone",
            f.zone,
            (zone) => patchF({ zone }),
            zones.map((z) => [z, `Pin to ${z}`]),
            { aria: "Rerun zone", empty: "Wherever there is capacity", cls: "field field-short" },
          )}
          {U.fieldSel("Priority band", f.priority, (v) => patchF({ priority: v as T.PriorityBand }), PRIORITIES, {
            aria: "Rerun priority",
            cls: "field field-short",
          })}
          {U.inp("Estimated duration (hours)", f.hours, (v) => patchF({ hours: Number(v) || 1 }), {
            cls: "field field-short",
            aria: "Rerun estimated hours",
            type: "number",
            min: 0.25,
            step: 0.25,
          })}
        </div>
      </fieldset>

      {loadingRevision && (
        <div className="wf-muted-row">
          {U.ico(Ic.LoaderCircle, 13, "spin")} Loading revision v{version} hooks…
        </div>
      )}

      {hooksWithSchema.length > 0 && (
        <fieldset>
          <legend>{U.ico(Ic.Code2, 13)} Python hook inputs for this launch only</legend>
          {hooksWithSchema.map((hook) => (
            <div key={hook.id} className="wf-rerun-hook-box">
              <div className="wf-item-card-title">
                <span className="wf-pill wf-pill-hook">{hook.target}</span>
                <strong>{hook.label}</strong>
                <code className="wf-item-card-sub">{hook.entrypoint}</code>
              </div>
              <div className="form-col">
                {hook.input_schema.map((field) => {
                  const rawVal = hookInputs[hook.id]?.[field.name] ?? "";
                  const onVal = (v: string) =>
                    setHookEdits((p) => {
                      const cur = p.ver === version ? p.vals : baseHookInputs;
                      return {
                        ver: version,
                        vals: { ...cur, [hook.id]: { ...(cur[hook.id] ?? {}), [field.name]: v } },
                      };
                    });
                  return (
                    <U.Field
                      key={field.name}
                      className={
                        field.value_type === "str" || field.value_type === "json" ? "field" : "field field-short"
                      }
                      label={
                        <>
                          {field.name} <small>({field.value_type})</small>
                        </>
                      }
                      hint={field.description || undefined}
                    >
                      {field.value_type === "json" ? (
                        <JsonTextarea
                          label={`${hook.label} ${field.name}`}
                          value={rawVal}
                          error={jsonErrors[`${hook.id}.${field.name}`]}
                          onChange={onVal}
                        />
                      ) : field.value_type === "bool" ? (
                        <select
                          aria-label={`${hook.label} ${field.name}`}
                          value={rawVal === "true" ? "true" : "false"}
                          onChange={(e) => onVal(e.target.value)}
                        >
                          <option value="true">true</option>
                          <option value="false">false</option>
                        </select>
                      ) : (
                        <input
                          aria-label={`${hook.label} ${field.name}`}
                          type={field.value_type === "int" || field.value_type === "float" ? "number" : "text"}
                          step={field.value_type === "float" ? "any" : undefined}
                          value={rawVal}
                          onChange={(e) => onVal(e.target.value)}
                        />
                      )}
                    </U.Field>
                  );
                })}
              </div>
            </div>
          ))}
        </fieldset>
      )}

      <fieldset>
        <legend>Overrides (optional)</legend>
        <div className="form-col">
          {(
            [
              ["trainer.learning_rate", "Override learning rate", "lrOverride", "Keep revision value"],
              ["trainer.total_batch_size", "Override batch size", "batchOverride", "Keep revision value"],
              ["trainer.max_training_steps", "Override max training steps", "stepsOverride", "Keep revision value"],
              [
                "EasyDeL Git ref override",
                "Override EasyDeL ref",
                "refOverride",
                shownRevision.runtime.resolved_commit?.slice(0, 10) || shownRevision.runtime.ref,
              ],
            ] as const
          ).map(([label, aria, key, ph]) => U.inp(label, f[key], (v) => patchF({ [key]: v }), { aria, ph }))}
        </div>
      </fieldset>
    </U.ModalShell>
  );
}
