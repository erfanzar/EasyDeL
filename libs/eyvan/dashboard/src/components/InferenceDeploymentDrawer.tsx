// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FileCode2, LoaderCircle, Plus, Rocket, ShieldCheck, Trash2, Upload } from "lucide-react";
import { useMemo, useRef, useState, type ChangeEvent, type FormEvent, type ReactNode } from "react";
import { flushSync } from "react-dom";

import { formatTokenCount, zonesForOffer } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { parseYamlDocument, serializeYaml } from "./easydel/yamlSync";
import {
  CLASS_LABEL,
  deploymentRequest,
  effectiveForm,
  formFromPrefill,
  formFromRecord,
  recordFingerprint,
  slugify,
  yamlFields,
  type DeploymentForm,
  type InferenceDeploymentDraftPrefill,
  type TextField,
} from "./inferenceDeploymentForm";
import * as U from "./ui";

export interface InferenceDeploymentDrawerProps {
  open: boolean;
  editing?: T.InferenceDeploymentRecord | null;
  prefill?: InferenceDeploymentDraftPrefill | null;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onClose: () => void;
  onCreate: (input: T.InferenceDeploymentCreateRequest) => Promise<void>;
  onUpdate?: (deploymentId: string, patch: T.InferenceDeploymentUpdateRequest) => Promise<void>;
}

const ENV_KEY_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const CC_ENV_PRESETS: ReadonlyArray<readonly [string, string]> = [
  ["+ JAX CC Dir", "JAX_COMPILATION_CACHE_DIR=gs://your-bucket/jax-cc"],
  [
    "+ JAX Persistent CC",
    "JAX_ENABLE_COMPILATION_CACHE=true|JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1|JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0|JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=all",
  ],
  [
    "+ eJKernel CC",
    "EASYDEL_CACHE_COMPILES=1|EJKERNEL_COMPILE_CACHE_DIR=/mnt/cc/ejit|EJKERNEL_PERSISTENT_CACHE_DIR=/mnt/cc/ejkernel",
  ],
  ["+ XLA_FLAGS", "XLA_FLAGS="],
  ["+ LIBTPU_INIT_ARGS", "LIBTPU_INIT_ARGS="],
  ["+ HF Cache", "HF_HOME=/mnt/hf-cache|HF_HUB_ENABLE_HF_TRANSFER=1"],
];
const ENGINE_OPTS: ReadonlyArray<readonly [T.InferenceEngineKind, string]> = [
  ["esurge", "EasyDeL eSurge"],
  ["vllm", "vLLM"],
  ["sglang", "SGLang"],
  ["custom", "Custom HTTP server"],
];
const MODEL_PLACEHOLDER = "org/model or gs://bucket/checkpoint";
const ELARGE_PLACEHOLDER = `config:\n  model:\n    name_or_path: org/model\n  sharding:\n    axis_dims: [1, 1, 1, 1, -1, 1]\n  esurge:\n    runtime:\n      max_model_len: 262144\n      max_num_seqs: 8\n    cache:\n      hbm_utilization: 0.92\nactions:\n  - serve:\n      host: 0.0.0.0\n      port: 8001`;
/** Select value that switches to typing a shape by hand. */
const TYPE_SHAPE = "__type__";
const NOT_BLANK = ".*\\S.*";

type EnvRow = { id: number; key: string; value: string };
type FoldId = "engine" | "config" | "environment" | "placement" | "autoscaling" | "endpoint";

const envRowsFrom = (environment: Record<string, string> | undefined): EnvRow[] =>
  Object.entries(environment ?? {}).map(([key, value], id) => ({ id, key, value }));

/** A closed section. Its fields stay mounted, so the browser still validates them. */
function Fold(p: {
  id: FoldId;
  title: string;
  summary: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  const bodyId = `deploy-${p.id}`;
  return (
    <section className="ei-fold" data-fold={p.id}>
      <div className="ei-fold-head">
        <h3>
          {U.accordionBtn(p.open, p.onToggle, <span>{p.title}</span>, {
            cls: "ei-disclosure ei-disclosure-strong",
            controls: bodyId,
          })}
        </h3>
        <span className="ei-sub">{p.summary}</span>
      </div>
      <div id={bodyId} className="ei-fold-body" hidden={!p.open}>
        {p.children}
      </div>
    </section>
  );
}

/** Mounts the form on open, so it is filled exactly once and later polls cannot overwrite typing. */
export function InferenceDeploymentDrawer({ open, ...form }: InferenceDeploymentDrawerProps) {
  return open ? <DeploymentFormDialog {...form} /> : null;
}

function DeploymentFormDialog({
  editing = null,
  prefill = null,
  loadShapes,
  onClose,
  onCreate,
  onUpdate,
}: Omit<InferenceDeploymentDrawerProps, "open">) {
  const isEdit = editing !== null;
  // The record the form was filled from. `editing` keeps moving with the page's poll.
  const [record, setRecord] = useState(editing);
  const [f, patchF, setF] = U.usePatch<DeploymentForm>(() =>
    record ? formFromRecord(record) : formFromPrefill(prefill),
  );
  const [envRows, setEnvRows] = useState(() =>
    envRowsFrom(record ? record.engine_spec.environment : prefill?.environment),
  );
  const [openFolds, setOpenFolds] = useState<ReadonlySet<string>>(new Set());
  const [problem, setProblem] = useState<{ name: string; message: string } | null>(null);
  const save = useAsyncAction();
  const shapesRes = U.useQuery(() => loadShapes(), [loadShapes]);
  const nextRowId = useRef(envRows.length);
  const bodyRef = useRef<HTMLDivElement>(null);
  const yamlFileRef = useRef<HTMLInputElement>(null);
  const yamlTextRef = useRef<HTMLTextAreaElement>(null);

  const changedElsewhere = editing && record && recordFingerprint(editing) !== recordFingerprint(record);
  const reloadValues = () => {
    if (!editing) return;
    const rows = envRowsFrom(editing.engine_spec.environment);
    nextRowId.current = rows.length;
    setRecord(editing);
    setF(formFromRecord(editing));
    setEnvRows(rows);
    setProblem(null);
    save.clearError();
  };

  // ---- eLarge config: its values win over the form, so the form shows them and sends them ----
  const isEsurge = f.engine === "esurge";
  const fromWorkflow = Boolean(prefill?.workflowId ?? record?.engine_spec.workflow_id);
  const startingConfig = prefill?.elargeConfig ?? record?.engine_spec.elarge_config ?? null;
  const parsed = useMemo(
    () => (isEsurge && f.elargeYamlText.trim() ? parseYamlDocument(f.elargeYamlText) : null),
    [f.elargeYamlText, isEsurge],
  );
  // The server refills a missing config from the linked workflow, so a cleared editor keeps the starting config.
  const elargeConfig = !isEsurge ? null : parsed ? parsed.value : fromWorkflow ? startingConfig : null;
  const yaml = yamlFields(elargeConfig);
  const eff = effectiveForm(f, yaml);
  const yamlSource = fromWorkflow ? "workflow config" : "eLarge config";
  const yamlError = parsed?.error ? `Line ${parsed.error.line}: ${parsed.error.message}` : null;

  // ---- Hardware the project has ----
  const shapes = shapesRes.data ?? [];
  const byShape = new Map<string, T.AvailableShape[]>();
  for (const s of shapes) byShape.set(s.shape, [...(byShape.get(s.shape) ?? []), s]);
  const offers = byShape.get(f.shape.trim()) ?? [];
  const usable = offers.filter(
    (o) =>
      (!f.fleet.trim() || o.fleet === f.fleet.trim()) &&
      (o.capacityClass === f.capacityClass ||
        (f.capacityClass === "spot" && !f.spotStrict && o.capacityClass === "on_demand")),
  );
  const classesOf = (list: T.AvailableShape[]) =>
    [...new Set(list.map((o) => CLASS_LABEL[o.capacityClass]))].sort().join(", ");
  const shapeOpts: U.SelectOpt[] = [...byShape]
    .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
    .map(([shape, list]) => [shape, `${shape} (${classesOf(list)})`] as const);
  if (f.shape && !f.shapeTyped && !byShape.has(f.shape)) shapeOpts.unshift(f.shape);
  const typeOnly = !shapesRes.loading && shapes.length === 0;
  const hardwareNote = shapesRes.errorMessage
    ? "Could not load this project's hardware. Type the shape instead."
    : typeOnly
      ? "This project lists no hardware yet. Type the shape you expect to use."
      : shapesRes.loading || !f.shape.trim() || usable.length
        ? null
        : offers.length
          ? `${f.shape.trim()} is not listed as ${CLASS_LABEL[f.capacityClass]}${f.fleet.trim() ? ` in ${f.fleet.trim()}` : " here"}. Replicas may not start.`
          : `${f.shape.trim()} is not listed for this project. Replicas may not start.`;
  const pickShape = (shape: string) => {
    const next = byShape.get(shape) ?? [];
    patchF((cur) => {
      const fleet = next.some((o) => o.fleet === cur.fleet) ? cur.fleet : "";
      const inFleet = fleet ? next.filter((o) => o.fleet === fleet) : next;
      return {
        shape,
        shapeTyped: false,
        fleet,
        zones: cur.zones.filter((z) => inFleet.some((o) => o.zone === z)),
        capacityClass: inFleet.some((o) => o.capacityClass === cur.capacityClass)
          ? cur.capacityClass
          : (inFleet[0]?.capacityClass ?? cur.capacityClass),
      };
    });
  };
  const listedZones = zonesForOffer(usable);
  const zoneOpts = [...listedZones, ...f.zones.filter((z) => !listedZones.includes(z))];
  const classOpts = (["spot", "on_demand", "reserved"] as const)
    .filter((c) => c !== "reserved" || f.capacityClass === c || shapes.some((s) => s.capacityClass === c))
    .map((c) => [c, CLASS_LABEL[c]] as const);

  // ---- Finding the field that needs attention ----
  const reveal = (el: HTMLElement | null | undefined) => {
    const fold = el?.closest<HTMLElement>("[data-fold]")?.dataset.fold;
    if (fold) flushSync(() => setOpenFolds((prev) => new Set(prev).add(fold)));
    el?.focus();
  };
  const reject = (name: string, message: string) => {
    flushSync(() => setProblem({ name, message }));
    reveal(bodyRef.current?.querySelector<HTMLElement>(`[name="${name}"]`));
  };

  const generateStarterElarge = () =>
    patchF({
      elargeYamlText: serializeYaml({
        config: {
          model: { name_or_path: eff.model.trim() },
          loader: { dtype: "bfloat16", param_dtype: "bfloat16" },
          sharding: { axis_dims: [1, 1, 1, 1, -1, 1], axis_names: ["pp", "dp", "fsdp", "ep", "tp", "sp"] },
          esurge: {
            runtime: {
              ...(eff.maxModelLen ? { max_model_len: Number(eff.maxModelLen) } : {}),
              ...(eff.maxNumSeqs ? { max_num_seqs: Number(eff.maxNumSeqs) } : {}),
              ...(eff.servedModelName.trim() ? { esurge_name: eff.servedModelName.trim() } : {}),
            },
            cache: {
              ...(eff.hbmUtilization ? { hbm_utilization: Number(eff.hbmUtilization) } : {}),
              enable_prefix_caching: true,
            },
            parsing: {
              ...(eff.reasoningParser.trim() ? { reasoning_parser: eff.reasoningParser.trim() } : {}),
              ...(eff.toolParser.trim() ? { tool_parser: eff.toolParser.trim() } : {}),
            },
          },
        },
        actions: [{ serve: { host: "0.0.0.0", port: Number(eff.port) || 8001 } }],
      }),
    });

  const uploadYaml = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) patchF({ elargeYamlText: await file.text() });
  };

  const applyEnvPreset = (spec: string) =>
    setEnvRows((prev) => {
      const existing = new Set(prev.map((r) => r.key.trim()).filter(Boolean));
      const added = spec
        .split("|")
        .map((pair) => {
          const at = pair.indexOf("=");
          return { key: pair.slice(0, at), value: pair.slice(at + 1) };
        })
        .filter(({ key }) => !existing.has(key))
        .map((row) => ({ id: nextRowId.current++, ...row }));
      return added.length ? [...prev, ...added] : prev;
    });
  const setEnv = (id: number, patchRow: Partial<{ key: string; value: string }>) =>
    setEnvRows((p) => p.map((i) => (i.id === id ? { ...i, ...patchRow } : i)));

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    save.clearError();
    setProblem(null);
    if (parsed?.error || (parsed && !parsed.value)) return reveal(yamlTextRef.current);
    const environment: Record<string, string> = {};
    for (const row of envRows) {
      const key = row.key.trim();
      if (!key && !row.value.trim()) continue;
      if (!ENV_KEY_PATTERN.test(key))
        return reject(`env-${row.id}`, "Use letters, digits and underscores, and do not start with a digit.");
      environment[key] = row.value;
    }
    const [min, target, max] = [eff.minReplicas, eff.targetReplicas, eff.maxReplicas].map(Number);
    if (min > max) return reject("minReplicas", "The minimum cannot be more than the maximum.");
    if (target < min || target > max) return reject("targetReplicas", `Use a number from ${min} to ${max}.`);
    const request = deploymentRequest(eff, { editing: record, prefill, elargeConfig, environment });
    const ok = await save.run(async () => {
      if (record) await onUpdate?.(record.id, request);
      else
        await onCreate({
          slug: f.slug.trim().toLowerCase(),
          ...request,
          ...(f.customApiKey.trim() ? { api_key: f.customApiKey.trim() } : {}),
        });
      return true;
    }, "Could not save the deployment");
    if (ok) onClose();
  };

  const fld = (key: TextField, label: string, o: NonNullable<Parameters<typeof U.inp>[3]> = {}) => {
    const message = problem?.name === key ? problem.message : null;
    return U.inp(
      label,
      eff[key],
      (v) => {
        if (message) setProblem(null);
        patchF({ [key]: v, ...(key === "targetReplicas" ? { targetEdited: true } : {}) });
      },
      {
        type: "text",
        ...o,
        name: key,
        "aria-invalid": message ? true : undefined,
        ...(key in yaml ? { readOnly: true, required: false, hint: `Set by the ${yamlSource}` } : {}),
        ...(message
          ? {
              hint: (
                <span className="ei-field-error" role="alert">
                  {message}
                </span>
              ),
            }
          : {}),
      },
    );
  };
  const optNum = (key: TextField, label: string, min: number, max: number, step?: string) =>
    fld(key, label, { type: "number", min, max, step });
  // A blank here would be sent as something the form does not show, so these are required.
  const num = (key: TextField, label: string, min: number, max: number, o?: { step?: string; hint?: string }) =>
    fld(key, label, { type: "number", min, max, required: true, ...o });
  const fold = (id: FoldId, title: string, summary: string, children: ReactNode) => (
    <Fold
      id={id}
      title={title}
      summary={summary}
      open={openFolds.has(id)}
      onToggle={() => setOpenFolds((prev) => U.toggleSet(new Set(prev), id))}
    >
      {children}
    </Fold>
  );
  const target = Number(eff.targetReplicas);

  return (
    <U.ModalShell
      open
      onClose={onClose}
      busy={save.busy}
      className="modal inf-drawer ei-drawer"
      ariaLabel={isEdit ? "Edit deployment" : "Deploy a model"}
      scrimLabel="Close deployment drawer"
      closeLabel="Close"
      title={record ? `Edit ${record.name}` : "Deploy a model"}
      subtitle={isEdit ? undefined : "Replicas share one URL and API key, and scale with load."}
      bodyClassName="modal-body inf-form ei-form"
      onSubmit={(e) => void handleSubmit(e)}
      footer={
        <>
          {U.btn("Cancel", onClose, { dis: save.busy })}
          {U.submitBtn(isEdit ? "Save changes" : "Deploy model", save.busy, "Saving…", {
            icon: Rocket,
            busyIcon: LoaderCircle,
            sz: 14,
          })}
        </>
      }
    >
      <div
        ref={bodyRef}
        className="ei-deploy"
        onInvalidCapture={(e) => {
          // Read `validity` rather than match `:invalid`, which may itself fire this event.
          const fields = bodyRef.current?.querySelectorAll<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>(
            "input, select, textarea",
          );
          const first = [...(fields ?? [])].find((el) => el.willValidate && !el.validity.valid);
          if (first && first === e.target) reveal(first);
        }}
      >
        {U.errCard(save.error, "Could not save the deployment")}
        {changedElsewhere && (
          <div className="ei-empty-inline" role="status">
            <p>This deployment changed while you were editing. Saving replaces those changes with the values here.</p>
            {U.btn("Reload values", reloadValues)}
          </div>
        )}
        <div className="ei-fields">
          {U.inp(
            "Name",
            f.name,
            (v) => patchF((cur) => ({ name: v, slug: !isEdit && !cur.slugEdited ? slugify(v) : cur.slug })),
            {
              type: "text",
              required: true,
              pattern: NOT_BLANK,
              ph: "My model",
              hint: f.slug ? `Served at /inference/${f.slug}/v1` : "Used to make the endpoint path.",
            },
          )}
          {fld("model", "Model", { required: !fromWorkflow, pattern: NOT_BLANK, ph: MODEL_PLACEHOLDER })}
          <div className="ei-pair-row">
            {!typeOnly &&
              U.fieldSel(
                "Hardware",
                f.shapeTyped ? TYPE_SHAPE : f.shape,
                (v) => (v === TYPE_SHAPE ? patchF({ shape: "", shapeTyped: true, zones: [] }) : pickShape(v)),
                [...shapeOpts, [TYPE_SHAPE, "Type another shape"]],
                {
                  aria: "Hardware",
                  required: true,
                  empty: shapesRes.loading ? "Loading hardware" : "Choose hardware",
                },
              )}
            {(typeOnly || f.shapeTyped) &&
              fld("shape", "Hardware shape", { required: true, pattern: NOT_BLANK, ph: "v6e-8" })}
            {U.fieldSel(
              "Spot or on-demand",
              f.capacityClass,
              (v) => patchF({ capacityClass: classOpts.find(([c]) => c === v)?.[0] ?? "spot" }),
              classOpts,
              { aria: "Spot or on-demand" },
            )}
          </div>
          {hardwareNote && (
            <p className="ei-note" role="status">
              {hardwareNote}
            </p>
          )}
          <div className="ei-pair-row">
            {num("minReplicas", "Minimum replicas", 0, 256, { hint: "0 scales to zero when idle." })}
            {num("maxReplicas", "Maximum replicas", 1, 256, {
              hint: isEdit ? "Use Scale to change how many run now." : `Starts with ${target}.`,
            })}
          </div>
        </div>

        {fold(
          "engine",
          "Engine and limits",
          `${ENGINE_OPTS.find(([kind]) => kind === f.engine)?.[1]}, ${eff.maxModelLen ? `${formatTokenCount(Number(eff.maxModelLen))} token context` : "default context"}`,
          <>
            {Object.keys(yaml).length > 0 && (
              <p className="ei-note">The {yamlSource} sets some of these. Change them under EasyDeL config.</p>
            )}
            {U.fieldSel(
              "Engine",
              f.engine,
              (v) => patchF({ engine: ENGINE_OPTS.find(([kind]) => kind === v)?.[0] ?? "esurge" }),
              ENGINE_OPTS,
              { aria: "Engine" },
            )}
            {f.engine === "custom" &&
              fld("commandOverride", "Custom command", {
                required: true,
                pattern: NOT_BLANK,
                ph: "python -m my_server --port 8001",
              })}
            <div className="ei-pair-row">
              {optNum("maxModelLen", "Max context length", 128, 2_097_152)}
              {optNum("maxNumSeqs", "Max concurrent sequences", 1, 4096)}
              {optNum("hbmUtilization", "HBM utilization", 0.1, 0.98, "any")}
            </div>
            <div className="ei-pair-row ei-pair-short">
              {fld("reasoningParser", "Reasoning parser", { ph: "qwen3" })}
              {fld("toolParser", "Tool call parser", { ph: "qwen3_coder" })}
            </div>
            {fld("servedModelName", "Served model name", { ph: "Defaults to the model" })}
            {fld("aliasesCsv", "Model aliases (comma-separated)", { ph: "chat, fast" })}
            {num("port", "Replica port", 1024, 65535)}
            {fld("compilationCacheUri", "Compilation cache URI (GCS)", { ph: "gs://bucket/jax_cc/model" })}
          </>,
        )}

        {isEsurge &&
          fold(
            "config",
            "EasyDeL config",
            yamlError
              ? "Has an error"
              : !f.elargeYamlText.trim()
                ? fromWorkflow
                  ? "From the workflow"
                  : "Made from this form"
                : fromWorkflow
                  ? "From the workflow"
                  : "Your own YAML",
            <>
              <p className="ei-note">
                Controls sharding, quantization and eSurge. Values set here win over the fields in this form.{" "}
                {fromWorkflow
                  ? "Leave it blank to use the config this started with."
                  : "Leave it blank to make it from this form."}{" "}
                Eyvan sets the port and API key when a replica starts.
              </p>
              <div className="ei-actions">
                {U.btn("Generate starter YAML", generateStarterElarge, {
                  cls: "button-small",
                  icon: FileCode2,
                  dis: !eff.model.trim(),
                  title: eff.model.trim() ? undefined : "Enter a model first",
                })}
                {U.btn("Upload YAML", () => yamlFileRef.current?.click(), { cls: "button-small", icon: Upload })}
                <input
                  ref={yamlFileRef}
                  type="file"
                  accept=".yaml,.yml,.json"
                  hidden
                  aria-label="eLarge YAML file"
                  onChange={(e) => void uploadYaml(e)}
                />
              </div>
              <textarea
                ref={yamlTextRef}
                className="inf-yaml-editor"
                aria-label="EasyDeL eLarge YAML Config"
                aria-invalid={yamlError ? true : undefined}
                spellCheck={false}
                value={f.elargeYamlText}
                placeholder={ELARGE_PLACEHOLDER}
                onChange={(e) => patchF({ elargeYamlText: e.target.value })}
              />
              {yamlError && (
                <div className="inf-yaml-error" role="alert">
                  {yamlError}
                </div>
              )}
            </>,
          )}

        {fold(
          "environment",
          "Environment variables",
          envRows.length ? U.plural(envRows.length, "variable") : "None",
          <>
            <p className="ei-note">
              Set on every replica, for example <code>XLA_FLAGS</code> or <code>HF_HOME</code>. These override the
              compilation cache URI.
            </p>
            <div className="ei-actions">
              {U.btn("Add variable", () => setEnvRows((p) => [...p, { id: nextRowId.current++, key: "", value: "" }]), {
                cls: "button-small",
                icon: Plus,
              })}
              {CC_ENV_PRESETS.map(([label, spec]) =>
                U.btn(label, () => applyEnvPreset(spec), { key: label, cls: "button-small" }),
              )}
            </div>
            {envRows.length > 0 && (
              <div className="inf-env-rows">
                {envRows.map((row) => {
                  const message = problem?.name === `env-${row.id}` ? problem.message : null;
                  return (
                    <div key={row.id}>
                      <div className="inf-env-row">
                        <input
                          type="text"
                          className="mono"
                          name={`env-${row.id}`}
                          aria-label="OS Flag Name"
                          aria-invalid={message ? true : undefined}
                          placeholder="JAX_COMPILATION_CACHE_DIR"
                          value={row.key}
                          onChange={(e) => {
                            if (message) setProblem(null);
                            setEnv(row.id, { key: e.target.value });
                          }}
                        />
                        <input
                          type="text"
                          className="mono"
                          aria-label="OS Flag Value"
                          placeholder="gs://bucket/jax-cc/model"
                          value={row.value}
                          onChange={(e) => setEnv(row.id, { value: e.target.value })}
                        />
                        {U.btn(null, () => setEnvRows((p) => p.filter((i) => i.id !== row.id)), {
                          v: "i",
                          icon: Trash2,
                          size: 13,
                          aria: `Remove ${row.key || "OS flag"}`,
                        })}
                      </div>
                      {message && (
                        <small className="ei-field-error" role="alert">
                          {message}
                        </small>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </>,
        )}

        {fold(
          "placement",
          "Placement and preemption",
          `${U.plural(Number(f.pods), "pod")} per replica, ${f.fleet.trim() || "any fleet"}, ${f.zones.join(", ") || "any zone"}`,
          <>
            <div className="ei-pair-row">
              {num("pods", "Pods per replica", 1, 256)}
              {fld("fleet", "Fleet (optional)", { ph: "Any matching fleet", list: "deploy-fleets" })}
            </div>
            <datalist id="deploy-fleets">
              {[...new Set((offers.length ? offers : shapes).map((o) => o.fleet))].map((fleet) => (
                <option key={fleet} value={fleet} />
              ))}
            </datalist>
            <div className="ei-option-group" role="group" aria-label="Zones">
              <span className="ei-option-label">Zones</span>
              {zoneOpts.map((zone) => (
                <div key={zone}>
                  {U.check(
                    listedZones.includes(zone) ? zone : `${zone} (not listed for this hardware)`,
                    f.zones.includes(zone),
                    () => patchF((cur) => ({ zones: U.toggleList(cur.zones, zone) })),
                    { cls: "inf-checkbox" },
                  )}
                </div>
              ))}
              <p className="ei-note">
                {f.zones.length > 1
                  ? `Tried in this order: ${f.zones.join(", ")}.`
                  : f.zones.length
                    ? "Only this zone is used."
                    : zoneOpts.length
                      ? "None chosen, so any of these can be used."
                      : "No zones are listed for this hardware. Any matching zone can be used."}
              </p>
            </div>
            {num("raceWidth", "Zones to try at once", 1, 16)}
            {f.capacityClass === "spot" &&
              U.check(
                "Spot only (never fall back to on-demand capacity)",
                f.spotStrict,
                (spotStrict) => patchF({ spotStrict }),
                { cls: "inf-checkbox" },
              )}
            <div className="ei-pair-row">
              {num("hotStandby", "Hot standby replicas", 0, 16)}
              {num("softOverlapPct", "Soft overlap (%)", 0, 90)}
              {num("maxSoftOverlapS", "Max overlap (s)", 0, 3600)}
              {num("drainTimeoutS", "Drain timeout (s)", 5, 3600)}
            </div>
          </>,
        )}

        {fold(
          "autoscaling",
          "Autoscaling",
          f.autoscaleEnabled ? "On" : "Off",
          <>
            {U.check(
              "Scale automatically on queue depth, in-flight load, KV pressure and idle time",
              f.autoscaleEnabled,
              (autoscaleEnabled) => patchF({ autoscaleEnabled }),
              { cls: "inf-checkbox" },
            )}
            {num("targetReplicas", isEdit ? "Target replicas" : "Starting replicas", 0, 256, {
              hint: isEdit ? "Use Scale to change how many run now." : "How many replicas to start with.",
            })}
            <div className="ei-pair-row">
              {num("queueThreshold", "Scale-up queue threshold", 1, 4096)}
              {num("kvScaleUp", "Scale-up KV utilization", 0.1, 0.99, { step: "any" })}
              {num("idleScaleZeroS", "Scale to zero after idle (s)", 30, 86_400)}
            </div>
          </>,
        )}

        {fold(
          "endpoint",
          isEdit ? "Endpoint" : "Endpoint and API key",
          isEdit ? f.slug : f.customApiKey.trim() ? "Your own key" : "Key generated for you",
          <>
            {U.inp("Slug (endpoint path)", f.slug, (v) => patchF({ slug: v, slugEdited: true }), {
              type: "text",
              required: true,
              pattern: NOT_BLANK,
              disabled: isEdit,
              ph: "my-model",
              hint: isEdit ? "The path cannot change after deploying." : "Made from the name until you change it.",
            })}
            {!isEdit &&
              fld("customApiKey", "Custom API key (optional, leave blank to generate one)", {
                type: "password",
                autoComplete: "new-password",
                ph: "eyv_inf_... (auto-generated and sealed at rest)",
                hint: (
                  <>
                    {U.ico(ShieldCheck, 12)} Encrypted at rest with AES-256-GCM and passed to every replica through its
                    workload token.
                  </>
                ),
              })}
          </>,
        )}
      </div>
    </U.ModalShell>
  );
}
