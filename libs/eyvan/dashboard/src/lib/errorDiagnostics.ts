// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { TpuQuotaFailure } from "../types";

export type ErrorTone = "danger" | "warning" | "info";

export type DiagnosticCode =
  | "permission_denied"
  | "auth_required"
  | "api_disabled"
  | "project_not_found"
  | "timeout"
  | "gcloud_missing"
  | "tracker_unconfigured"
  | "connection_refused"
  | "not_found"
  | "conflict"
  | "server_error"
  | "demo_unavailable"
  | "quota_read_failed"
  | "unknown";

export interface DiagnosticBadge {
  label: string;
  value: string;
}

export interface ParsedError {
  code: DiagnosticCode;
  tone: ErrorTone;
  title: string;
  summary: string;
  raw: string;
  hasTechnicalDetails: boolean;
  httpStatus?: number;
  project?: string;
  account?: string;
  permission?: string;
  service?: string;
  remediation?: string;
  command?: string;
  badges: DiagnosticBadge[];
}

export interface DiagnoseContext {
  project?: string | null;
  scope?: string;
  httpStatus?: number;
  fallbackTitle?: string;
  code?: string | null;
  summary?: string | null;
  permission?: string | null;
  account?: string | null;
  remediation?: string | null;
}

export interface GroupedQuotaFailure {
  key: string;
  classes: Array<TpuQuotaFailure["capacity_class"]>;
  scopeLabel: string;
  diagnostic: ParsedError;
}

const CAPACITY_CLASS_ORDER: Record<TpuQuotaFailure["capacity_class"], number> = { spot: 0, on_demand: 1, reserved: 2 };
const CAPACITY_CLASS_LABELS: Record<TpuQuotaFailure["capacity_class"], string> = {
  spot: "Spot",
  on_demand: "On-demand",
  reserved: "Reserved",
};

const KNOWN_CODES = new Set<DiagnosticCode>([
  "permission_denied",
  "auth_required",
  "api_disabled",
  "project_not_found",
  "timeout",
  "gcloud_missing",
  "tracker_unconfigured",
  "connection_refused",
  "not_found",
  "conflict",
  "server_error",
  "demo_unavailable",
  "quota_read_failed",
]);

const GCP_DEDUPE_CODES = new Set<DiagnosticCode>([
  "permission_denied",
  "auth_required",
  "api_disabled",
  "project_not_found",
  "gcloud_missing",
]);

export const errorMessage = (error: unknown, fallback: string): string =>
  error instanceof Error ? error.message : fallback;

export function stripRawNoise(text: string): string {
  return text
    .replace(/\r\n/g, "\n")
    .trim()
    .replace(/\s*(?:-\s*)?['"]?@type['"]?\s*:\s*type\.googleapis\.com\/[\s\S]*$/i, "")
    .replace(/\berror_info_id\s*:\s*\S+/gi, "")
    .replace(/\btroubleshooter_url\s*:\s*\S+/gi, "")
    .replace(/\bhttps?:\/\/console\.cloud\.google\.com\/[^\s)\]"']+/gi, "")
    .replace(/^gcloud\s+[^:]+?\s+failed:\s*/i, "")
    .replace(/^ERROR:\s*\(gcloud\.[^)]+\)\s*/i, "")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[\s,-]+$/, "")
    .trim();
}

function firstCapture(text: string, patterns: RegExp[]): string | undefined {
  for (const re of patterns) {
    const match = re.exec(text);
    if (match?.[1]) return match[1];
  }
  return undefined;
}

const hasNoise = (raw: string) =>
  raw.length > 180 ||
  raw.includes("\n") ||
  /@type|type\.googleapis\.com|error_info_id|troubleshooter_url|Traceback \(most recent|ErrorInfo|DebugInfo/i.test(raw);

function buildBadges(parts: {
  scope?: string;
  project?: string;
  account?: string;
  permission?: string;
  service?: string;
  httpStatus?: number;
}): DiagnosticBadge[] {
  const entries: Array<[string, string | undefined]> = [
    ["Scope", parts.scope],
    ["Project", parts.project],
    ["Account", parts.account],
    ["Permission", parts.permission],
    ["API", !parts.permission ? parts.service : undefined],
    ["HTTP", parts.httpStatus !== undefined ? String(parts.httpStatus) : undefined],
  ];
  return entries.flatMap(([label, value]) => (value ? [{ label, value }] : []));
}

function detectCode(raw: string, httpStatus: number | undefined, gcp: boolean): DiagnosticCode {
  if (/unavailable in demo mode/i.test(raw)) return "demo_unavailable";
  if (/no tracker configured/i.test(raw) || (httpStatus === 503 && /tracker/i.test(raw))) return "tracker_unconfigured";
  if (/SERVICE_DISABLED|API has not been used|not enabled on project|Enable it by visiting/i.test(raw)) {
    return "api_disabled";
  }
  if (/PERMISSION_DENIED|IAM_PERMISSION_DENIED|Permission\s+['"][^'"]+['"]\s+denied/i.test(raw) || httpStatus === 403) {
    return "permission_denied";
  }
  if (
    /UNAUTHENTICATED|gcloud auth|token lookup failed|Reauthentication failed|credentials? (?:not found|expired)|not authenticated|login required/i.test(
      raw,
    ) ||
    httpStatus === 401
  ) {
    return "auth_required";
  }
  if (/gcloud.*not found|No such file or directory.*gcloud|ENOENT.*gcloud/i.test(raw)) return "gcloud_missing";
  if (/timed out|did not answer within|DEADLINE_EXCEEDED|ETIMEDOUT/i.test(raw) || httpStatus === 504) return "timeout";
  if (
    /Unable to reach|Failed to fetch|ECONNREFUSED|Connection refused|NetworkError|ERR_CONNECTION|unreachable/i.test(raw)
  ) {
    return "connection_refused";
  }
  if (gcp && /NOT_FOUND|project .* not found|does not exist/i.test(raw)) return "project_not_found";
  if (httpStatus === 404) return "not_found";
  if (httpStatus === 409) return "conflict";
  if (httpStatus !== undefined && httpStatus >= 500) return "server_error";
  return "unknown";
}

export function diagnoseError(input: unknown, context: DiagnoseContext = {}): ParsedError {
  const rawMessage =
    typeof input === "string"
      ? input
      : input instanceof Error
        ? input.message
        : input && typeof input === "object" && "message" in input
          ? String((input as { message: unknown }).message)
          : String(input ?? "Unexpected error");
  const raw = rawMessage.trim() || "Unexpected error";
  const errorStatus =
    input && typeof input === "object" && "status" in input && typeof (input as { status: unknown }).status === "number"
      ? (input as { status: number }).status
      : undefined;

  const explicitStatus = context.httpStatus ?? errorStatus;
  const httpStatus =
    typeof explicitStatus === "number" && Number.isFinite(explicitStatus)
      ? explicitStatus
      : (() => {
          const m = /\b(?:failed with|HTTP|status|answered)\s+(\d{3})\b/i.exec(raw);
          return m ? Number(m[1]) : undefined;
        })();

  const permission =
    context.permission?.trim() ||
    firstCapture(raw, [
      /Permission\s+['"]([^'"]+)['"]\s+denied/i,
      /\bpermission\s*:\s*['"]?([a-z][a-z0-9._-]+)['"]?/i,
      /\blacks?\s+([a-z_]+(?:\.[a-z_]+)*)\s+permission\b/i,
    ]);
  const account =
    context.account?.trim() ||
    firstCapture(raw, [
      /authenticated as\s+([^\s,;'"()]+)/i,
      /\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/,
    ])?.replace(/[.:]+$/, "");
  const project =
    firstCapture(raw, [
      /\/projects\/([a-z][a-z0-9-]{2,62})\b/i,
      /--project(?:=|\s+)['"]?([a-z][a-z0-9-]{2,62})['"]?/i,
      /\bproject\s+['"`]([a-z][a-z0-9-]{2,62})['"`]/i,
    ]) ||
    context.project?.trim() ||
    undefined;
  const service = firstCapture(raw, [
    /\/services\/([a-z0-9.-]+\.googleapis\.com)\b/i,
    /\bAPI\s+\[([a-z0-9.-]+\.googleapis\.com)\]/i,
    /\bdomain\s*:\s*([a-z0-9.-]+\.googleapis\.com)\b/i,
  ]);
  const gcp = Boolean(
    permission?.includes(".") ||
      service ||
      /\bgcloud\b|googleapis\.com|cloudquotas|IAM_PERMISSION_DENIED|Cloud Monitoring|Cloud Quotas/i.test(raw),
  );

  const normalizedExplicit = context.code?.trim().toLowerCase() as DiagnosticCode | undefined;
  const code: DiagnosticCode =
    normalizedExplicit && KNOWN_CODES.has(normalizedExplicit) ? normalizedExplicit : detectCode(raw, httpStatus, gcp);

  const structuredSummary = context.summary ? stripRawNoise(context.summary) : undefined;
  const cleaned = stripRawNoise(raw);
  const clipCleaned = () => (cleaned.length > 200 ? `${cleaned.slice(0, 197).trimEnd()}…` : cleaned);
  const stripApiPrefix = (status: number) =>
    raw.replace(new RegExp(`^Eyvan API request failed with ${status}:\\s*`, "i"), "");

  let tone: ErrorTone = "danger";
  let title = context.fallbackTitle ?? "Request failed";
  let summary = structuredSummary || cleaned || raw;
  let remediation = context.remediation?.trim() || undefined;
  let command = remediation
    ? (firstCapture(remediation, [/`((?:gcloud|eyvan)\s+[^`]+)`/])?.trim() ??
      firstCapture(remediation, [/\b((?:gcloud|eyvan)\s+(?:[a-z0-9._:=/"'@-]+\s*){1,14})/i])
        ?.trim()
        .replace(/[.,;]+$/, ""))
    : undefined;

  switch (code) {
    case "demo_unavailable":
      tone = "info";
      title = "Unavailable in demo mode";
      summary = structuredSummary || raw;
      break;
    case "tracker_unconfigured":
      tone = "info";
      title = "No tracker configured";
      summary =
        structuredSummary ||
        "Start a local tracker on this machine, or set EYVAN_TRACKER_URL on the control plane, then retry.";
      remediation ??= "Run the local tracking server or open the dashboard via the CLI:";
      command ??= "eyvan track up --local";
      break;
    case "permission_denied":
      tone = "warning";
      if (gcp) {
        title = "GCP IAM permission denied";
        if (!structuredSummary) {
          summary = `${account ? `Account ${account}` : "The active gcloud account"}${permission ? ` lacks ${permission}` : " does not have permission to read quotas"}${project ? ` on project ${project}` : ""}.`;
        }
        remediation ??=
          "Switch to another GCP project this account can read, switch gcloud accounts, or grant Cloud Quotas Viewer.";
        if (!command && project) {
          command = `gcloud projects add-iam-policy-binding ${project} --member="${account ? `user:${account}` : "user:<email>"}" --role="roles/cloudquotas.viewer"`;
        }
      } else {
        title = "Permission denied";
        summary = structuredSummary || stripApiPrefix(403);
        remediation ??= "Verify your project role or fleet permissions with a fleet administrator.";
      }
      break;
    case "auth_required":
      tone = "warning";
      if (gcp) {
        title = "Google Cloud authentication required";
        summary =
          structuredSummary ||
          (account
            ? `Credentials for ${account} could not be refreshed or are missing.`
            : "The server's gcloud session could not mint an access token.");
        remediation ??= "Sign in with gcloud on the control-plane host, then re-read the provider.";
        command ??= "gcloud auth login";
      } else {
        title = "Authentication required";
        summary = structuredSummary || stripApiPrefix(401);
        remediation ??= "Re-open the dashboard from your terminal to refresh the local credential.";
        command ??= "eyvan dashboard";
      }
      break;
    case "api_disabled": {
      tone = "warning";
      title = "Google Cloud API disabled";
      const apiName = service ?? "cloudquotas.googleapis.com";
      summary =
        structuredSummary ||
        (project
          ? `The ${apiName} API is not enabled on project ${project}.`
          : `The ${apiName} API is not enabled on the target GCP project.`);
      remediation ??= `Enable ${apiName} on this project, then re-read the provider.`;
      command ??= project
        ? `gcloud services enable ${apiName} --project=${project}`
        : `gcloud services enable ${apiName}`;
      break;
    }
    case "project_not_found":
      tone = "warning";
      title = "GCP project not found";
      summary =
        structuredSummary ||
        (project
          ? `Project ${project} could not be found or is inaccessible to the active account.`
          : "The requested GCP project could not be found.");
      remediation ??= "Check the project ID or switch to a project declared by this fleet.";
      break;
    case "gcloud_missing":
      tone = "warning";
      title = "gcloud CLI unavailable";
      summary =
        structuredSummary || "The control-plane host could not run the gcloud CLI needed for provider fallback.";
      remediation ??= "Install the Google Cloud SDK on the control-plane host and authenticate.";
      command ??= "gcloud auth login";
      break;
    case "timeout":
      tone = "warning";
      title = "Request timed out";
      summary =
        structuredSummary || (hasNoise(raw) ? "The upstream service did not respond before the deadline." : raw);
      remediation ??= "The provider or plane may still be finishing a cold read. Wait a moment and retry.";
      break;
    case "connection_refused":
      title = "Control plane unreachable";
      summary = structuredSummary || (hasNoise(raw) ? "Could not connect to the Eyvan API server." : raw);
      remediation ??= "Confirm the Eyvan server is running and reachable, then retry.";
      command ??= "eyvan dashboard";
      break;
    case "not_found":
      tone = "warning";
      title = "Resource not found";
      summary = structuredSummary || stripApiPrefix(404);
      break;
    case "conflict":
      tone = "warning";
      title = "State conflict";
      summary = structuredSummary || stripApiPrefix(409);
      break;
    case "server_error":
      title = httpStatus === 503 ? "Service unavailable" : "Control-plane error";
      summary = structuredSummary || (hasNoise(raw) ? `The server answered with HTTP ${httpStatus ?? 500}.` : raw);
      remediation ??= "Retry in a few seconds or inspect the control-plane logs if this persists.";
      break;
    case "quota_read_failed":
      tone = "warning";
      title = "Provider quota read failed";
      if (!structuredSummary) summary = clipCleaned();
      break;
    default:
      if (!structuredSummary && hasNoise(raw)) summary = clipCleaned();
      break;
  }

  return {
    code,
    tone,
    title,
    summary,
    raw,
    hasTechnicalDetails:
      hasNoise(raw) ||
      (raw.toLowerCase() !== summary.toLowerCase() && !summary.toLowerCase().includes(raw.toLowerCase())),
    httpStatus,
    project,
    account,
    permission,
    service,
    remediation,
    command,
    badges: buildBadges({
      scope: context.scope,
      project,
      account,
      permission,
      service,
      httpStatus: httpStatus !== undefined && !summary.includes(String(httpStatus)) ? httpStatus : undefined,
    }),
  };
}

export function formatCapacityClasses(classes: ReadonlyArray<TpuQuotaFailure["capacity_class"]>): string {
  const labels = [...new Set(classes)]
    .sort((a, b) => CAPACITY_CLASS_ORDER[a] - CAPACITY_CLASS_ORDER[b])
    .map((item) => CAPACITY_CLASS_LABELS[item] ?? item);
  if (labels.length === 0) return "Quota";
  if (labels.length === 1) return labels[0];
  return `${labels.slice(0, -1).join(", ")} & ${labels[labels.length - 1]}`;
}

export function groupQuotaFailures(
  failures: ReadonlyArray<TpuQuotaFailure>,
  options: { project?: string | null } = {},
): GroupedQuotaFailure[] {
  const groups = new Map<
    string,
    {
      classes: Array<TpuQuotaFailure["capacity_class"]>;
      first: ParsedError;
      rawByClass: Array<{ cls: TpuQuotaFailure["capacity_class"]; raw: string }>;
    }
  >();

  for (const failure of failures) {
    const parsed = diagnoseError(failure.reason, {
      project: options.project,
      code: failure.code,
      summary: failure.summary,
      permission: failure.permission,
      account: failure.account,
      remediation: failure.remediation,
      fallbackTitle: "Provider quota could not be read",
    });
    const key = GCP_DEDUPE_CODES.has(parsed.code)
      ? [
          parsed.code,
          parsed.project ?? "",
          parsed.account ?? "",
          parsed.permission ?? "",
          parsed.service ?? "",
          parsed.summary.toLowerCase(),
        ].join("|")
      : [parsed.code, parsed.summary.toLowerCase(), stripRawNoise(parsed.raw).toLowerCase()].join("|");
    const existing = groups.get(key);
    if (existing) {
      if (!existing.classes.includes(failure.capacity_class)) existing.classes.push(failure.capacity_class);
      existing.rawByClass.push({ cls: failure.capacity_class, raw: failure.reason.trim() });
    } else {
      groups.set(key, {
        classes: [failure.capacity_class],
        first: parsed,
        rawByClass: [{ cls: failure.capacity_class, raw: failure.reason.trim() }],
      });
    }
  }

  return [...groups.entries()].map(([key, group]) => {
    const sortedClasses = [...group.classes].sort((a, b) => CAPACITY_CLASS_ORDER[a] - CAPACITY_CLASS_ORDER[b]);
    const scopeLabel = formatCapacityClasses(sortedClasses);
    const uniqueRaw = [...new Set(group.rawByClass.map((e) => e.raw).filter(Boolean))];
    const combinedRaw =
      uniqueRaw.length === 1
        ? uniqueRaw[0]
        : group.rawByClass.map((e) => `[${CAPACITY_CLASS_LABELS[e.cls]}] ${e.raw}`).join("\n\n");
    const baseSummary = group.first.summary.endsWith(".") ? group.first.summary : `${group.first.summary}.`;
    const summary = baseSummary.toLowerCase().includes("quota could not be read")
      ? baseSummary
      : `${scopeLabel} quota could not be read, so no zone below reports it. ${baseSummary}`;
    return {
      key,
      classes: sortedClasses,
      scopeLabel,
      diagnostic: {
        ...group.first,
        tone: group.first.tone === "info" ? "warning" : group.first.tone,
        summary,
        raw: combinedRaw,
        hasTechnicalDetails: Boolean(combinedRaw && (group.first.hasTechnicalDetails || combinedRaw !== summary)),
        badges: buildBadges({
          scope: scopeLabel,
          project: group.first.project,
          account: group.first.account,
          permission: group.first.permission,
          service: group.first.service,
          httpStatus: group.first.httpStatus,
        }),
      },
    };
  });
}
