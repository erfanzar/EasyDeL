// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useMemo, useState, type FormEvent } from "react";

import { ApiError } from "../api/client";
import type { AuthScope } from "../auth/oidc";
import { ErrorCard } from "../components/ErrorCard";
import { formatDateTime } from "../lib/format";
import { errorMessageOf, useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "../components/ui";

export interface StorageSettingsClient {
  getStorageStatus?: (signal?: AbortSignal) => Promise<T.StorageStatus | null>;
  listRuns?: (options?: { limit?: number }, scope?: AuthScope, signal?: AbortSignal) => Promise<T.RunSummary[]>;
  checkStorageRegion?: (input: T.StorageRegionCheckInput, signal?: AbortSignal) => Promise<T.StorageRegionCheckResult>;
  listManagedArtifacts?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.ManagedArtifact[]>;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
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

const CLI_COMMANDS = [
  [
    "storage-init",
    "Initialize storage",
    "Create or link regional (eyvan_<region>) and monitoring GCS buckets",
    "eyvan storage init",
  ],
  [
    "track-pull",
    "Live-tail remote runs",
    "Sync GCS tracking segments into ~/.eyvan/tracking every 5s",
    "eyvan track pull --watch 5",
  ],
  [
    "track-up",
    "Local tracker",
    "Run the local experiment tracker bound to ~/.eyvan/tracking",
    "eyvan track up --local",
  ],
] as const;

const TRACKER_BADGES = {
  ok: ["tracker_online", "healthy"],
  unconfigured: ["tracker_offline", "warning"],
  error: ["tracker_unreachable", "degraded"],
  checking: ["checking", "starting"],
} as const;

const TRACKER_TEXT: Record<"ok" | "unconfigured" | "checking" | "idle", string> = {
  ok: "Connected and serving run streams",
  unconfigured: "Not configured (HTTP 503) — start with eyvan track up --local",
  checking: "Checking tracker health…",
  idle: "—",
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
  const [copiedId, copy] = S.useCopied(onNotify, 1800);
  const [check, patchCheckState] = S.useForm({ uri: "", region: "", strict: false });
  const [checkResult, setCheckResult] = useState<T.StorageRegionCheckResult | null>(null);
  const checkAction = useAsyncAction();
  const [artifactsOpen, setArtifactsOpen] = useState(false);

  const scope = useMemo(() => ({ orgId: defaultOrg, projectId: defaultProject }), [defaultOrg, defaultProject]);
  const loadMain = useCallback(
    async (signal: AbortSignal): Promise<{ status: T.StorageStatus | null; tracker: TrackerHealth }> => {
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
  );
  const mainRes = usePolledResource(client.getStorageStatus || client.listRuns ? loadMain : undefined, {
    refreshRevision: revision,
    keepPreviousData: false,
  });
  const loadArtifacts = useCallback((s: AbortSignal) => client.listManagedArtifacts!(scope, s), [client, scope]);
  const artifactsRes = usePolledResource(client.listManagedArtifacts ? loadArtifacts : undefined, {
    enabled: artifactsOpen,
    refreshRevision: revision,
  });

  const reloadAll = useCallback(() => {
    mainRes.setError(null);
    setRevision((v) => v + 1);
  }, [mainRes]);

  const copyBtn = useCallback(
    (
      id: string,
      val: string,
      msg: string,
      aria: string,
      style: "ghost-sm" | "icon-sm" | "secondary",
      showText = false,
      title?: string,
    ) => {
      const copied = copiedId === id;
      return S.uiBtn(
        copied ? Ic.Check : Ic.Copy,
        showText ? (copied ? "Copied" : "Copy") : null,
        () => copy(id, val, msg),
        style,
        { aria, title },
      );
    },
    [copiedId, copy],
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

  const status = mainRes.data?.status ?? null;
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
  const regionalColumns = useMemo(
    () =>
      S.cols<[string, { bucket: string; uri: string }]>([
        ["region", "Region", ([r]) => r, "monospace"],
        ["bucket", "Bucket", ([, e]) => e.bucket, "monospace"],
        ["uri", "URI", ([, e]) => e.uri, "monospace"],
        [
          "copy",
          S.sr("Copy"),
          ([r, e]) => copyBtn(`reg-${r}`, e.uri, `Copied ${e.uri}`, `Copy ${r} bucket URI`, "ghost-sm", true),
          "numeric",
        ],
      ]),
    [copyBtn],
  );

  return (
    <S.RegionPanel
      ariaLabel="Storage and experiment tracking"
      icon={S.ico(Ic.Database, 16)}
      title="Storage & experiment tracking"
      subtitle="Regional GCS buckets (eyvan_<region>), monitoring store, and local tracker status"
      actions={S.spinBtn("Refresh", mainRes.loading, "Checking", reloadAll)}
    >
      {mainRes.error && (
        <div className="storage-panel-pad">
          <ErrorCard
            compact
            error={mainRes.error}
            context={{ fallbackTitle: "Unable to read storage status" }}
            actions={[{ label: "Retry", onClick: reloadAll }]}
            onCopied={onNotify}
          />
        </div>
      )}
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
                <h3>GCS storage config</h3>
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
                  `${status.context.region ?? "—"}${status.context.zone ? ` (${status.context.zone})` : ""}`,
                  true,
                ],
                ["Context source", `${status.context.source}${status.context.on_gcp ? " · on GCP" : ""}`, true],
                ["Auto-create", status.auto_create ? "Enabled" : "Disabled (explicit init)"],
              ])}
            </div>

            <div className="storage-card">
              <div className="storage-card-head">
                <h3>Monitoring &amp; tracker</h3>
                {tracker.state !== "idle" &&
                  S.badge(TRACKER_BADGES[tracker.state][0], TRACKER_BADGES[tracker.state][1], true)}
              </div>
              {S.kvList([
                [
                  "Monitoring bucket",
                  status.monitoring ? (
                    <span className="storage-uri-row">
                      <code className="monospace" title={status.monitoring.uri}>
                        {status.monitoring.uri}
                      </code>
                      {copyBtn(
                        "mon-uri",
                        status.monitoring.uri,
                        "Monitoring URI copied to clipboard",
                        "Copy monitoring bucket URI",
                        "icon-sm",
                        false,
                        "Copy URI",
                      )}
                    </span>
                  ) : (
                    <span className="muted">Not configured — run eyvan storage init</span>
                  ),
                ],
                status.monitoring && [
                  "Location / prefix",
                  `${status.monitoring.location} · /${(status.monitoring.prefix || "").replace(/^\/+/, "")}`,
                  true,
                ],
                ["Experiment tracker", tracker.state === "error" ? tracker.detail : TRACKER_TEXT[tracker.state]],
              ])}
            </div>
          </div>

          <div className="storage-regional">
            {S.subhead(Ic.HardDrive, `Regional storage buckets (${regionalEntries.length})`)}
            {!regionalEntries.length ? (
              <p className="panel-note">
                No regional bucket recorded yet. Run <code>eyvan storage init --region &lt;region&gt;</code> to bind a
                region-local bucket (<code>eyvan_&lt;region&gt;</code>) for checkpoints and datasets.
              </p>
            ) : (
              S.table(regionalEntries, regionalColumns, ([r]) => r)
            )}
          </div>
        </>
      )}

      {client.checkStorageRegion && (
        <div className="storage-region-checker" aria-label="Cross-region URI checker">
          {S.subhead(Ic.ShieldCheck, "Cross-region URI checker")}
          <form className="storage-checker-form" onSubmit={(e) => void handleCheckRegion(e)}>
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
            {S.submitBtn("Check region", checkAction.busy, "Checking…")}
          </form>
          {S.formErr(checkAction.error, true)}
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
                  {checkResult.location_type ? ` · ${checkResult.location_type}` : ""}) → {checkResult.host_region}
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
            <button
              type="button"
              className="metric-group-toggle"
              aria-expanded={artifactsOpen}
              onClick={() => setArtifactsOpen((o) => !o)}
            >
              {S.ico(artifactsOpen ? Ic.ChevronDown : Ic.ChevronRight, 13)}
              {S.ico(Ic.Package, 13)}
              <span>Managed artifacts ({artifactsRes.data?.length ?? "click to load"})</span>
            </button>
          </div>
          {artifactsOpen && (
            <div className="storage-artifacts-body">
              {artifactsRes.loading && (
                <p className="panel-note" role="status">
                  Loading managed artifacts…
                </p>
              )}
              {S.formErr(artifactsRes.errorMessage, true)}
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

      <div className="storage-commands">
        {S.subhead(Ic.Terminal, "CLI quick commands")}
        <div className="storage-command-list">
          {CLI_COMMANDS.map(([id, label, desc, cmd]) => (
            <div className="storage-command-row" key={id}>
              <div className="storage-command-meta">
                <strong>{label}</strong>
                <small>{desc}</small>
              </div>
              <div className="storage-command-code">
                <code className="monospace">{cmd}</code>
                {copyBtn(id, cmd, `Copied "${cmd}"`, `Copy ${cmd}`, "secondary", true)}
              </div>
            </div>
          ))}
        </div>
      </div>
    </S.RegionPanel>
  );
}
