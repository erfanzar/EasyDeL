// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import { ApiError } from "../api/client";
import type { AuthScope } from "../auth/oidc";
import { ConfirmDialog } from "../components/ConfirmDialog";
import * as S from "../components/ui";
import { formatDateTime } from "../lib/format";
import { errorMessageOf, useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { CopyableCode, TerminalCommands } from "./TerminalCommands";

export interface StorageSettingsClient {
  getStorageStatus?: (signal?: AbortSignal) => Promise<T.StorageStatus | null>;
  updateStorageConfig?: (input: T.StorageConfigUpdateInput, signal?: AbortSignal) => Promise<T.StorageStatus>;
  listRuns?: (options?: { limit?: number }, scope?: AuthScope, signal?: AbortSignal) => Promise<T.RunSummary[]>;
  checkStorageRegion?: (input: T.StorageRegionCheckInput, signal?: AbortSignal) => Promise<T.StorageRegionCheckResult>;
  listManagedArtifacts?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.ManagedArtifact[]>;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "-";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return i === 0 ? `${v} B` : `${v.toFixed(i >= 3 ? 2 : 1)} ${units[i]}`;
}

type TrackerHealth =
  | { state: "idle" | "checking" | "unconfigured" }
  | { state: "ok"; runCount: number }
  | { state: "error"; detail: string };

type StorageConfigDraft = {
  project: string;
  autoCreate: boolean;
  monitoringBucket: string;
  monitoringLocation: string;
  monitoringPrefix: string;
};

const EMPTY_DRAFT: StorageConfigDraft = {
  project: "",
  autoCreate: false,
  monitoringBucket: "",
  monitoringLocation: "",
  monitoringPrefix: "",
};

/** Takes the newly saved value for a field, unless the person has edited that field since. */
const keepEdit = <V,>(edited: V, before: V, after: V): V => (edited === before ? after : edited);

function draftFromStatus(status: T.StorageStatus): StorageConfigDraft {
  return {
    project: status.project ?? "",
    autoCreate: status.auto_create,
    monitoringBucket: status.monitoring?.bucket ?? "",
    monitoringLocation: status.monitoring?.location ?? "",
    monitoringPrefix: status.monitoring?.prefix ?? "",
  };
}

function normalizePrefixInput(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed === "/") return "";
  return trimmed.startsWith("/") && !trimmed.startsWith("//") ? trimmed.slice(1) : trimmed;
}

const CLI_COMMANDS = [
  ["Initialize storage", "Create or link regional (eyvan_<region>) and monitoring GCS buckets", "eyvan storage init"],
  ["Live-tail remote runs", "Sync GCS tracking segments into ~/.eyvan/tracking every 5s", "eyvan track pull --watch 5"],
  ["Local tracker", "Run the local experiment tracker bound to ~/.eyvan/tracking", "eyvan track up --local"],
] as const;

const TRACKER_BADGES = {
  ok: ["tracker_online", "healthy"],
  unconfigured: ["tracker_offline", "warning"],
  error: ["tracker_unreachable", "degraded"],
  checking: ["checking", "starting"],
} as const;

const TRACKER_TEXT: Record<"ok" | "unconfigured" | "checking" | "idle", string> = {
  ok: "Connected and serving run streams",
  unconfigured: "Not configured (HTTP 503) - start with eyvan track up --local",
  checking: "Checking tracker health…",
  idle: "-",
};

const ARTIFACT_COLUMNS = S.cols<T.ManagedArtifact>([
  ["uri", "URI", (a) => <span title={a.uri}>{a.uri}</span>, "monospace"],
  ["kind", "Kind", (a) => a.kind],
  [
    "state",
    "State",
    (a) => (
      <>
        {S.badge(
          a.state,
          a.state === "active" ? "healthy" : a.state === "deleted" ? "expired" : "warning",
          false,
          false,
        )}
        {a.quarantine_reason && (
          <small className="muted" style={{ display: "block", marginTop: 2 }}>
            {a.quarantine_reason}
          </small>
        )}
      </>
    ),
  ],
  ["size", "Size", (a) => formatBytes(a.size_bytes), "numeric"],
  ["gen", "Gen", (a) => `v${a.record_generation}`, "numeric"],
  ["updated", "Updated", (a) => formatDateTime(a.updated_at), "nowrap"],
]);

export function StorageTrackingSettings({
  client,
  defaultOrg,
  defaultProject,
  onNotify,
}: {
  client: StorageSettingsClient;
  defaultOrg: string;
  defaultProject: string;
  onNotify?: (message: string) => void;
}) {
  const [revision, setRevision] = useState(0);
  const [configForm, patchConfigForm, , setConfigForm] = S.useForm<StorageConfigDraft>(EMPTY_DRAFT);
  const savedDraft = useRef(EMPTY_DRAFT);
  const [regionalForm, patchRegionalForm] = S.useForm({ region: "", bucket: "" });
  const [editingRegion, setEditingRegion] = useState<string | null>(null);
  const [removing, setRemoving] = useState<{ region: string; bucket: string } | null>(null);
  const [clearing, setClearing] = useState(false);
  const configAction = useAsyncAction();
  const regionalAction = useAsyncAction();
  const [check, patchCheckState] = S.useForm({ uri: "", region: "", strict: false });
  const [checkResult, setCheckResult] = useState<T.StorageRegionCheckResult | null>(null);
  const checkAction = useAsyncAction();
  const [artifactsOpen, setArtifactsOpen] = useState(false);

  const scope = useMemo(() => ({ orgId: defaultOrg, projectId: defaultProject }), [defaultOrg, defaultProject]);
  const mainRes = S.useQuery<{ status: T.StorageStatus | null; tracker: TrackerHealth }>(
    async (signal) => {
      const trackerP: Promise<TrackerHealth> = client.listRuns
        ? client
            .listRuns({ limit: 1 }, scope, signal)
            .then((runs): TrackerHealth => ({ state: "ok", runCount: runs.length }))
            .catch(
              (f): TrackerHealth =>
                f instanceof ApiError && f.status === 503
                  ? { state: "unconfigured" }
                  : { state: "error", detail: errorMessageOf(f, "Tracker unreachable") },
            )
        : Promise.resolve({ state: "idle" });
      const status = client.getStorageStatus ? await client.getStorageStatus(signal) : null;
      return { status, tracker: await trackerP };
    },
    [client, scope],
    { enabled: Boolean(client.getStorageStatus || client.listRuns), rev: revision, keep: false },
  );
  const artifactsRes = S.useQuery((s) => client.listManagedArtifacts!(scope, s), [client, scope], {
    enabled: Boolean(client.listManagedArtifacts) && artifactsOpen,
    rev: revision,
  });

  const status = mainRes.data?.status ?? null;
  const canEdit = Boolean(client.updateStorageConfig);

  useEffect(() => {
    if (!status) return;
    const before = savedDraft.current;
    const after = draftFromStatus(status);
    savedDraft.current = after;
    setConfigForm((form) => ({
      project: keepEdit(form.project, before.project, after.project),
      autoCreate: keepEdit(form.autoCreate, before.autoCreate, after.autoCreate),
      monitoringBucket: keepEdit(form.monitoringBucket, before.monitoringBucket, after.monitoringBucket),
      monitoringLocation: keepEdit(form.monitoringLocation, before.monitoringLocation, after.monitoringLocation),
      monitoringPrefix: keepEdit(form.monitoringPrefix, before.monitoringPrefix, after.monitoringPrefix),
    }));
  }, [status, setConfigForm]);

  const applyUpdatedStatus = useCallback(
    (updated: T.StorageStatus) => {
      mainRes.setData((prev) => ({
        status: updated,
        tracker: prev?.tracker ?? { state: "idle" },
      }));
    },
    [mainRes],
  );

  const reloadAll = useCallback(() => {
    mainRes.setError(null);
    configAction.clearError();
    regionalAction.clearError();
    setRevision((v) => v + 1);
  }, [configAction, mainRes, regionalAction]);

  const configDirty = useMemo(() => {
    if (!status) return false;
    const base = draftFromStatus(status);
    return (
      configForm.project.trim() !== base.project ||
      configForm.autoCreate !== base.autoCreate ||
      configForm.monitoringBucket.trim() !== base.monitoringBucket ||
      configForm.monitoringLocation.trim() !== base.monitoringLocation ||
      normalizePrefixInput(configForm.monitoringPrefix) !== base.monitoringPrefix
    );
  }, [configForm, status]);

  const handleSaveConfig = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.updateStorageConfig || !status) return;
    configAction.clearError();
    const base = draftFromStatus(status);
    const nextProject = configForm.project.trim();
    const nextMonBucket = configForm.monitoringBucket.trim();
    const nextMonLocation = configForm.monitoringLocation.trim();
    const nextMonPrefix = normalizePrefixInput(configForm.monitoringPrefix);

    const payload: T.StorageConfigUpdateInput = {};
    if (nextProject !== base.project) {
      if (nextProject) payload.project = nextProject;
      else payload.clear_project = true;
    }
    if (configForm.autoCreate !== base.autoCreate) {
      payload.auto_create = configForm.autoCreate;
    }

    const monChanged =
      nextMonBucket !== base.monitoringBucket ||
      nextMonLocation !== base.monitoringLocation ||
      nextMonPrefix !== base.monitoringPrefix;
    if (monChanged) {
      if (!nextMonBucket) {
        if (status.monitoring) {
          payload.clear_monitoring = true;
        } else {
          return configAction.setError("Enter a monitoring bucket name (without gs://) to configure monitoring.");
        }
      } else {
        const monitoring: T.StorageMonitoringUpdateInput = { bucket: nextMonBucket };
        if (nextMonLocation) monitoring.location = nextMonLocation;
        if (nextMonPrefix !== base.monitoringPrefix || !status.monitoring) {
          monitoring.prefix = nextMonPrefix;
        }
        payload.monitoring = monitoring;
      }
    }

    if (!Object.keys(payload).length) return;
    const updated = await configAction.run(
      () => client.updateStorageConfig!(payload),
      "Unable to save storage configuration",
    );
    if (updated) {
      applyUpdatedStatus(updated);
      setConfigForm(draftFromStatus(updated));
      onNotify?.("Storage configuration saved");
    }
  };

  const handleClearMonitoring = async () => {
    if (!client.updateStorageConfig || !status?.monitoring) return;
    configAction.clearError();
    const updated = await configAction.run(
      () => client.updateStorageConfig!({ clear_monitoring: true }),
      "Unable to clear monitoring bucket",
    );
    setClearing(false);
    if (updated) {
      applyUpdatedStatus(updated);
      onNotify?.("Monitoring bucket cleared");
    }
  };

  const handleSaveRegional = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.updateStorageConfig) return;
    regionalAction.clearError();
    const region = regionalForm.region.trim();
    const bucket = regionalForm.bucket.trim();
    if (!region || !bucket) {
      return regionalAction.setError("Both GCP region and bucket name (without gs://) are required.");
    }
    const updated = await regionalAction.run(
      () => client.updateStorageConfig!({ regional: { [region]: bucket } }),
      "Unable to save regional bucket mapping",
    );
    if (updated) {
      applyUpdatedStatus(updated);
      patchRegionalForm({ region: "", bucket: "" });
      setEditingRegion(null);
      onNotify?.(`Saved regional bucket for ${region}`);
    }
  };

  const handleRemoveRegional = async (region: string) => {
    if (!client.updateStorageConfig) return;
    regionalAction.clearError();
    const updated = await regionalAction.run(
      () => client.updateStorageConfig!({ remove_regions: [region] }),
      `Unable to remove regional bucket for ${region}`,
    );
    setRemoving(null);
    if (!updated) return;
    applyUpdatedStatus(updated);
    if (editingRegion === region) {
      setEditingRegion(null);
      patchRegionalForm({ region: "", bucket: "" });
    }
    onNotify?.(`Removed regional bucket for ${region}`);
  };

  const handleEditRegional = useCallback(
    (region: string, bucket: string) => {
      regionalAction.clearError();
      setEditingRegion(region);
      patchRegionalForm({ region, bucket });
    },
    [patchRegionalForm, regionalAction],
  );

  const handleCheckRegion = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.checkStorageRegion) return;
    const uri = check.uri.trim();
    if (!uri) return checkAction.setError("Enter a gs:// URI to check.");
    setCheckResult(null);
    const res = await checkAction.run(
      () =>
        client.checkStorageRegion!({
          uri,
          region: check.region.trim() || mainRes.data?.status?.context.region || undefined,
          strict: check.strict,
        }),
      "Unable to check storage region locality",
    );
    if (res) setCheckResult(res);
  };

  const patchCheck = (p: Partial<typeof check>) => {
    patchCheckState(p);
    setCheckResult(null);
    checkAction.clearError();
  };

  const tracker: TrackerHealth = !client.listRuns
    ? { state: "idle" }
    : mainRes.loading && !mainRes.data
      ? { state: "checking" }
      : (mainRes.data?.tracker ?? { state: "idle" });
  const unsupported = !client.getStorageStatus || (!mainRes.loading && !mainRes.error && mainRes.data?.status === null);
  const regionalEntries = useMemo(
    () => Object.entries(status?.regional ?? {}).sort(([a], [b]) => a.localeCompare(b)),
    [status?.regional],
  );
  const regionalColumns = S.cols<[string, T.StorageRegionalBucket]>([
    ["region", "Region", ([r]) => r, "monospace"],
    [
      "bucket",
      "Bucket",
      ([r, e]) => (
        <CopyableCode
          text={e.bucket}
          value={e.uri}
          aria={`Copy ${r} bucket URI`}
          copiedMessage={`Copied ${e.uri}`}
          onNotify={onNotify}
        />
      ),
    ],
    canEdit && [
      "actions",
      S.sr("Actions"),
      ([r, e]) => (
        <span className="storage-row-actions">
          {S.uiBtn(Ic.Pencil, null, () => handleEditRegional(r, e.bucket), "icon-sm", {
            disabled: regionalAction.busy,
            aria: `Edit ${r} regional bucket`,
            title: "Edit",
          })}
          {S.uiBtn(Ic.Trash2, null, () => setRemoving({ region: r, bucket: e.bucket }), "icon-sm", {
            disabled: regionalAction.busy,
            aria: `Remove ${r} regional bucket`,
            title: "Remove",
          })}
        </span>
      ),
      "numeric",
    ],
  ]);

  return (
    <S.RegionPanel
      ariaLabel="Storage and experiment tracking"
      icon={S.ico(Ic.Database, 16)}
      title="Storage and experiment tracking"
      subtitle="Regional GCS buckets (eyvan_<region>), monitoring store, and local tracker status"
      actions={S.spinBtn("Refresh", mainRes.loading, "Checking", reloadAll)}
    >
      {S.errCard(mainRes.error, "Unable to read storage status", {
        wrapCls: "storage-panel-pad",
        retry: reloadAll,
        onCopied: onNotify,
      })}
      {!mainRes.error && mainRes.loading && !status && (
        <p className="panel-note" role="status">
          Reading storage configuration and GCP context…
        </p>
      )}
      {!mainRes.error && unsupported && (
        <p className="panel-note">
          This control plane does not expose <code>/api/v1/storage/status</code> yet. Run{" "}
          <code>eyvan storage status</code> in your terminal to inspect configured GCS buckets.
        </p>
      )}

      {!mainRes.error && status && (
        <>
          <div className="storage-grid">
            <div className="storage-card">
              <div className="storage-card-head">
                <h3>GCS storage</h3>
                {S.badge(
                  status.configured ? "configured" : "uninitialized",
                  status.configured ? "healthy" : "warning",
                  true,
                )}
              </div>
              {S.kvList([
                ["Config file", status.config_path, true],
                ["Default project", status.project ?? status.context.project ?? "Not detected", true],
                [
                  "Detected region",
                  `${status.context.region ?? "-"}${status.context.zone ? ` (${status.context.zone})` : ""}`,
                  true,
                ],
                ["Context source", `${status.context.source}${status.context.on_gcp ? ", running on GCP" : ""}`, true],
                ["Auto-create", status.auto_create ? "Enabled" : "Disabled (explicit init)"],
              ])}
            </div>

            <div className="storage-card">
              <div className="storage-card-head">
                <h3>Monitoring and tracker</h3>
                {tracker.state !== "idle" &&
                  S.badge(TRACKER_BADGES[tracker.state][0], TRACKER_BADGES[tracker.state][1], true)}
              </div>
              {S.kvList([
                [
                  "Monitoring bucket",
                  status.monitoring ? (
                    <CopyableCode
                      text={status.monitoring.uri}
                      aria="Copy monitoring bucket URI"
                      copiedMessage="Monitoring URI copied to clipboard"
                      onNotify={onNotify}
                    />
                  ) : (
                    <span className="muted">Not configured - set below or run eyvan storage init</span>
                  ),
                ],
                status.monitoring && ["Location", status.monitoring.location, true],
                status.monitoring && ["Prefix", `/${(status.monitoring.prefix || "").replace(/^\/+/, "")}`, true],
                ["Experiment tracker", tracker.state === "error" ? tracker.detail : TRACKER_TEXT[tracker.state]],
              ])}
            </div>
          </div>

          {canEdit && (
            <div className="storage-config-section" aria-label="Configure storage and monitoring">
              {S.subhead(Ic.SlidersHorizontal, "Configure storage and monitoring")}
              <form className="storage-config-form form-stack" onSubmit={(e) => void handleSaveConfig(e)}>
                <S.FormError error={configAction.error} />
                <div className="storage-config-grid">
                  {S.inp(
                    "Default GCP project",
                    configForm.project,
                    (project) => {
                      configAction.clearError();
                      patchConfigForm({ project });
                    },
                    {
                      type: "text",
                      aria: "Default GCP project",
                      ph: status.context.project ?? "e.g. example-project",
                      hint: "Leave blank and save to fall back to detected GCP context.",
                      disabled: configAction.busy,
                    },
                  )}
                  {S.inp(
                    "Monitoring bucket",
                    configForm.monitoringBucket,
                    (monitoringBucket) => {
                      configAction.clearError();
                      patchConfigForm({ monitoringBucket });
                    },
                    {
                      type: "text",
                      aria: "Monitoring bucket",
                      ph: "e.g. eyvan-monitoring",
                      hint: "GCS bucket name without gs://",
                      disabled: configAction.busy,
                    },
                  )}
                  {S.inp(
                    "Monitoring location",
                    configForm.monitoringLocation,
                    (monitoringLocation) => {
                      configAction.clearError();
                      patchConfigForm({ monitoringLocation });
                    },
                    {
                      type: "text",
                      aria: "Monitoring location",
                      ph: status.context.region ?? "us-central1",
                      hint: "Region or multi-region (e.g. asia-northeast1, europe-west4, us).",
                      disabled: configAction.busy,
                    },
                  )}
                  {S.inp(
                    "Monitoring prefix",
                    configForm.monitoringPrefix,
                    (monitoringPrefix) => {
                      configAction.clearError();
                      patchConfigForm({ monitoringPrefix });
                    },
                    {
                      type: "text",
                      aria: "Monitoring prefix",
                      ph: "tracking",
                      hint: "Relative path inside the monitoring bucket.",
                      disabled: configAction.busy,
                    },
                  )}
                </div>
                {S.check(
                  "Auto-create missing regional buckets",
                  configForm.autoCreate,
                  (autoCreate) => {
                    configAction.clearError();
                    patchConfigForm({ autoCreate });
                  },
                  {
                    cls: "collab-checkbox-field",
                    disabled: configAction.busy,
                  },
                )}
                <div className="form-actions">
                  {S.submitBtn("Save storage settings", configAction.busy, "Saving…", {
                    disabled: configAction.busy || !configDirty,
                  })}
                  {configDirty &&
                    S.uiBtn(
                      null,
                      "Reset",
                      () => {
                        configAction.clearError();
                        setConfigForm(draftFromStatus(status));
                      },
                      "ghost",
                      { disabled: configAction.busy },
                    )}
                  {status.monitoring &&
                    S.uiBtn(Ic.Trash2, "Clear monitoring", () => setClearing(true), "ghost", {
                      disabled: configAction.busy,
                      aria: "Clear monitoring bucket",
                    })}
                </div>
              </form>
            </div>
          )}

          <div className="storage-regional">
            {S.subhead(Ic.HardDrive, `Regional storage buckets (${regionalEntries.length})`)}
            {!regionalEntries.length ? (
              <p className="panel-note">
                No regional bucket recorded yet. Add a mapping below or run{" "}
                <code>eyvan storage init --region &lt;region&gt;</code> to bind a region-local bucket (
                <code>eyvan_&lt;region&gt;</code>) for checkpoints and datasets.
              </p>
            ) : (
              S.tbl(regionalEntries, regionalColumns, ([r]) => r, { cls: "storage-buckets-table" })
            )}
            {canEdit && (
              <>
                <form
                  className="storage-regional-form"
                  aria-label="Add or update regional storage bucket"
                  onSubmit={(e) => void handleSaveRegional(e)}
                >
                  {S.inp(
                    "Region",
                    regionalForm.region,
                    (region) => {
                      regionalAction.clearError();
                      patchRegionalForm({ region });
                    },
                    {
                      type: "text",
                      aria: "Regional bucket region",
                      ph: status.context.region ?? "e.g. europe-west4",
                      disabled: regionalAction.busy,
                    },
                  )}
                  {S.inp(
                    "Bucket",
                    regionalForm.bucket,
                    (bucket) => {
                      regionalAction.clearError();
                      patchRegionalForm({ bucket });
                    },
                    {
                      type: "text",
                      aria: "Regional bucket name",
                      ph: "e.g. demo-eu-west4",
                      disabled: regionalAction.busy,
                    },
                  )}
                  <div className="form-actions">
                    {S.submitBtn(
                      editingRegion ? "Update bucket" : "Add bucket",
                      regionalAction.busy,
                      "Saving…",
                      "secondary",
                    )}
                    {editingRegion &&
                      S.uiBtn(
                        null,
                        "Cancel",
                        () => {
                          regionalAction.clearError();
                          setEditingRegion(null);
                          patchRegionalForm({ region: "", bucket: "" });
                        },
                        "ghost",
                        { disabled: regionalAction.busy },
                      )}
                  </div>
                </form>
                <S.FormError error={regionalAction.error} pad />
              </>
            )}
          </div>
        </>
      )}

      {client.checkStorageRegion && (
        <div className="storage-region-checker" aria-label="Cross-region URI checker">
          {S.subhead(Ic.ShieldCheck, "Cross-region URI checker")}
          <form className="storage-checker-form form-stack" onSubmit={(e) => void handleCheckRegion(e)}>
            {S.inp("GCS URI", check.uri, (uri) => patchCheck({ uri }), {
              type: "text",
              aria: "GCS URI to check",
              ph: "gs://example-bucket/checkpoints",
              cls: "field storage-checker-uri",
              disabled: checkAction.busy,
            })}
            {S.inp("Target TPU region", check.region, (region) => patchCheck({ region }), {
              type: "text",
              aria: "Target TPU region",
              ph: status?.context.region ?? "e.g. europe-west4",
              cls: "field storage-checker-region",
              disabled: checkAction.busy,
            })}
            {S.check("Strict same-region", check.strict, (strict) => patchCheck({ strict }), {
              cls: "collab-checkbox-field storage-checker-strict",
              disabled: checkAction.busy,
            })}
            <div className="form-actions">
              {S.submitBtn("Check region", checkAction.busy, "Checking…", "secondary")}
            </div>
          </form>
          <S.FormError error={checkAction.error} pad />
          {checkResult && (
            <div
              className={S.cx(
                "storage-check-verdict",
                checkResult.allowed ? "storage-check-allowed" : "storage-check-blocked",
              )}
              role="status"
            >
              <div className="storage-check-verdict-head">
                {S.badge(
                  checkResult.allowed ? "Allowed" : "Blocked",
                  checkResult.allowed ? "healthy" : "critical",
                  true,
                )}
                {checkResult.allowlisted && S.badge("Allowlisted", "info", true, false)}
                <span className="monospace">
                  {checkResult.bucket} ({checkResult.bucket_location ?? "unknown"}
                  {checkResult.location_type ? `, ${checkResult.location_type}` : ""}) → {checkResult.host_region}
                </span>
              </div>
              <p>{checkResult.reason}</p>
            </div>
          )}
        </div>
      )}

      {client.listManagedArtifacts && (
        <div className="storage-artifacts-section" aria-label="Managed artifacts">
          <div className="storage-subhead">
            {S.accordionBtn(
              artifactsOpen,
              () => setArtifactsOpen((o) => !o),
              <>
                {S.ico(Ic.Package, 13)}
                <span>Managed artifacts ({artifactsRes.data?.length ?? "click to load"})</span>
              </>,
              { size: 13 },
            )}
          </div>
          {artifactsOpen && (
            <div className="storage-artifacts-body">
              {artifactsRes.loading && (
                <p className="panel-note" role="status">
                  Loading managed artifacts…
                </p>
              )}
              <S.FormError error={artifactsRes.errorMessage} pad />
              {!artifactsRes.loading &&
                !artifactsRes.errorMessage &&
                artifactsRes.data &&
                (!artifactsRes.data.length ? (
                  <p className="panel-note">
                    No managed artifacts recorded for {defaultOrg}/{defaultProject}.
                  </p>
                ) : (
                  S.table(artifactsRes.data, ARTIFACT_COLUMNS, (a) => `${a.uri}:${a.record_generation}`)
                ))}
            </div>
          )}
        </div>
      )}

      <TerminalCommands commands={CLI_COMMANDS} onNotify={onNotify} />
      {removing && (
        <ConfirmDialog
          open
          title={`Remove the ${removing.region} bucket?`}
          consequence={
            <p>
              Eyvan stops using <span className="monospace">{removing.bucket}</span> for {removing.region}. The bucket
              and its files stay in Google Cloud, and you can add it back at any time.
            </p>
          }
          confirmLabel="Remove bucket"
          busy={regionalAction.busy}
          onConfirm={() => void handleRemoveRegional(removing.region)}
          onCancel={() => setRemoving(null)}
        />
      )}
      {clearing && status?.monitoring && (
        <ConfirmDialog
          open
          title="Clear the monitoring bucket?"
          consequence={
            <p>
              Eyvan forgets <span className="monospace">{status.monitoring.uri}</span> as its monitoring store. The
              bucket and its files stay in Google Cloud.
            </p>
          }
          confirmLabel="Clear monitoring"
          busy={configAction.busy}
          onConfirm={() => void handleClearMonitoring()}
          onCancel={() => setClearing(false)}
        />
      )}
    </S.RegionPanel>
  );
}
