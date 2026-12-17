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

const CAP_ORDER: Record<TpuQuotaFailure["capacity_class"], number> = { spot: 0, on_demand: 1, reserved: 2 };
const CAP_LABELS: Record<TpuQuotaFailure["capacity_class"], string> = {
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

export const stripRawNoise = (text: string): string =>
  text
    .replace(/\r\n/g, "\n")
    .trim()
    .replace(/\s*(?:-\s*)?['"]?@type['"]?\s*:\s*type\.googleapis\.com\/[\s\S]*$/i, "")
    .replace(/\b(?:error_info_id|troubleshooter_url)\s*:\s*\S+/gi, "")
    .replace(/\bhttps?:\/\/console\.cloud\.google\.com\/[^\s)\]"']+/gi, "")
    .replace(/^(?:gcloud\s+[^:]+?\s+failed:|ERROR:\s*\(gcloud\.[^)]+\))\s*/i, "")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[\s,-]+$/, "")
    .trim();

const firstCapture = (text: string, patterns: RegExp[]) => patterns.map((re) => re.exec(text)?.[1]).find(Boolean);
const hasNoise = (raw: string) =>
  raw.length > 180 ||
  raw.includes("\n") ||
  /@type|type\.googleapis\.com|error_info_id|troubleshooter_url|Traceback \(most recent|ErrorInfo|DebugInfo/i.test(raw);

const buildBadges = (p: {
  scope?: string;
  project?: string;
  account?: string;
  permission?: string;
  service?: string;
  httpStatus?: number;
}): DiagnosticBadge[] =>
  (
    [
      ["Scope", p.scope],
      ["Project", p.project],
      ["Account", p.account],
      ["Permission", p.permission],
      ["API", !p.permission ? p.service : undefined],
      ["HTTP", p.httpStatus !== undefined ? String(p.httpStatus) : undefined],
    ] as Array<[string, string | undefined]>
  ).flatMap(([label, value]) => (value ? [{ label, value }] : []));

const CODE_RULES: Array<[DiagnosticCode, (raw: string, s?: number, gcp?: boolean) => boolean]> = [
  ["demo_unavailable", (r) => /unavailable in demo mode/i.test(r)],
  ["tracker_unconfigured", (r, s) => /no tracker configured/i.test(r) || (s === 503 && /tracker/i.test(r))],
  [
    "api_disabled",
    (r) => /SERVICE_DISABLED|API has not been used|not enabled on project|Enable it by visiting/i.test(r),
  ],
  [
    "permission_denied",
    (r, s) => /PERMISSION_DENIED|IAM_PERMISSION_DENIED|Permission\s+['"][^'"]+['"]\s+denied/i.test(r) || s === 403,
  ],
  [
    "auth_required",
    (r, s) =>
      /UNAUTHENTICATED|gcloud auth|token lookup failed|Reauthentication failed|credentials? (?:not found|expired)|not authenticated|login required/i.test(
        r,
      ) || s === 401,
  ],
  ["gcloud_missing", (r) => /gcloud.*not found|No such file or directory.*gcloud|ENOENT.*gcloud/i.test(r)],
  ["timeout", (r, s) => /timed out|did not answer within|DEADLINE_EXCEEDED|ETIMEDOUT/i.test(r) || s === 504],
  [
    "connection_refused",
    (r) =>
      /Unable to reach|Failed to fetch|ECONNREFUSED|Connection refused|NetworkError|ERR_CONNECTION|unreachable/i.test(
        r,
      ),
  ],
  ["project_not_found", (r, _s, g) => Boolean(g && /NOT_FOUND|project .* not found|does not exist/i.test(r))],
  ["not_found", (_r, s) => s === 404],
  ["conflict", (_r, s) => s === 409],
  ["server_error", (_r, s) => s !== undefined && s >= 500],
];

export function diagnoseError(input: unknown, context: DiagnoseContext = {}): ParsedError {
  const raw =
    (typeof input === "string"
      ? input
      : input instanceof Error
        ? input.message
        : input && typeof input === "object" && "message" in input
          ? String((input as { message: unknown }).message)
          : String(input ?? "Unexpected error")
    ).trim() || "Unexpected error";
  const errStatus =
    input && typeof input === "object" && "status" in input && typeof (input as { status: unknown }).status === "number"
      ? (input as { status: number }).status
      : undefined;
  const explicitStatus = context.httpStatus ?? errStatus;
  const httpStatus =
    typeof explicitStatus === "number" && Number.isFinite(explicitStatus)
      ? explicitStatus
      : Number(/\b(?:failed with|HTTP|status|answered)\s+(\d{3})\b/i.exec(raw)?.[1]) || undefined;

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
  const expCode = context.code?.trim().toLowerCase() as DiagnosticCode | undefined;
  const code: DiagnosticCode =
    expCode && KNOWN_CODES.has(expCode)
      ? expCode
      : (CODE_RULES.find(([, fn]) => fn(raw, httpStatus, gcp))?.[0] ?? "unknown");

  const structuredSummary = context.summary ? stripRawNoise(context.summary) : undefined;
  const cleaned = stripRawNoise(raw);
  const clip = () => (cleaned.length > 200 ? `${cleaned.slice(0, 197).trimEnd()}…` : cleaned);
  const stripApi = (s: number) => raw.replace(new RegExp(`^Eyvan API request failed with ${s}:\\s*`, "i"), "");
  const apiName = service ?? "cloudquotas.googleapis.com";

  let remediation = context.remediation?.trim() || undefined;
  let command = remediation
    ? (firstCapture(remediation, [/`((?:gcloud|eyvan)\s+[^`]+)`/])?.trim() ??
      firstCapture(remediation, [/\b((?:gcloud|eyvan)\s+(?:[a-z0-9._:=/"'@-]+\s*){1,14})/i])
        ?.trim()
        .replace(/[.,;]+$/, ""))
    : undefined;

  const PRESETS: Record<DiagnosticCode, () => [ErrorTone, string, string, string?, string?]> = {
    demo_unavailable: () => ["info", "Unavailable in demo mode", raw],
    tracker_unconfigured: () => [
      "info",
      "No tracker configured",
      "Start a local tracker on this machine, or set EYVAN_TRACKER_URL on the control plane, then retry.",
      "Run the local tracking server or open the dashboard via the CLI:",
      "eyvan track up --local",
    ],
    permission_denied: () =>
      gcp
        ? [
            "warning",
            "GCP IAM permission denied",
            `${account ? `Account ${account}` : "The active gcloud account"}${permission ? ` lacks ${permission}` : " does not have permission to read quotas"}${project ? ` on project ${project}` : ""}.`,
            "Switch to another GCP project this account can read, switch gcloud accounts, or grant Cloud Quotas Viewer.",
            project
              ? `gcloud projects add-iam-policy-binding ${project} --member="${account ? `user:${account}` : "user:<email>"}" --role="roles/cloudquotas.viewer"`
              : undefined,
          ]
        : [
            "warning",
            "Permission denied",
            stripApi(403),
            "Verify your project role or fleet permissions with a fleet administrator.",
          ],
    auth_required: () =>
      gcp
        ? [
            "warning",
            "Google Cloud authentication required",
            account
              ? `Credentials for ${account} could not be refreshed or are missing.`
              : "The server's gcloud session could not mint an access token.",
            "Sign in with gcloud on the control-plane host, then re-read the provider.",
            "gcloud auth login",
          ]
        : [
            "warning",
            "Authentication required",
            stripApi(401),
            "Re-open the dashboard from your terminal to refresh the local credential.",
            "eyvan dashboard",
          ],
    api_disabled: () => [
      "warning",
      "Google Cloud API disabled",
      project
        ? `The ${apiName} API is not enabled on project ${project}.`
        : `The ${apiName} API is not enabled on the target GCP project.`,
      `Enable ${apiName} on this project, then re-read the provider.`,
      project ? `gcloud services enable ${apiName} --project=${project}` : `gcloud services enable ${apiName}`,
    ],
    project_not_found: () => [
      "warning",
      "GCP project not found",
      project
        ? `Project ${project} could not be found or is inaccessible to the active account.`
        : "The requested GCP project could not be found.",
      "Check the project ID or switch to a project declared by this fleet.",
    ],
    gcloud_missing: () => [
      "warning",
      "gcloud CLI unavailable",
      "The control-plane host could not run the gcloud CLI needed for provider fallback.",
      "Install the Google Cloud SDK on the control-plane host and authenticate.",
      "gcloud auth login",
    ],
    timeout: () => [
      "warning",
      "Request timed out",
      hasNoise(raw) ? "The upstream service did not respond before the deadline." : raw,
      "The provider or plane may still be finishing a cold read. Wait a moment and retry.",
    ],
    connection_refused: () => [
      "danger",
      "Control plane unreachable",
      hasNoise(raw) ? "Could not connect to the Eyvan API server." : raw,
      "Confirm the Eyvan server is running and reachable, then retry.",
      "eyvan dashboard",
    ],
    not_found: () => ["warning", "Resource not found", stripApi(404)],
    conflict: () => ["warning", "State conflict", stripApi(409)],
    server_error: () => [
      "danger",
      httpStatus === 503 ? "Service unavailable" : "Control-plane error",
      hasNoise(raw) ? `The server answered with HTTP ${httpStatus ?? 500}.` : raw,
      "Retry in a few seconds or inspect the control-plane logs if this persists.",
    ],
    quota_read_failed: () => ["warning", "Provider quota read failed", clip()],
    unknown: () => ["danger", context.fallbackTitle ?? "Request failed", hasNoise(raw) ? clip() : cleaned || raw],
  };

  const [tone, title, defaultSummary, defaultRem, defaultCmd] = PRESETS[code]();
  const summary = structuredSummary || defaultSummary;
  remediation ??= defaultRem;
  command ??= defaultCmd;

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
  const labels = [...new Set(classes)].sort((a, b) => CAP_ORDER[a] - CAP_ORDER[b]).map((i) => CAP_LABELS[i] ?? i);
  return labels.length === 0
    ? "Quota"
    : labels.length === 1
      ? labels[0]
      : `${labels.slice(0, -1).join(", ")} & ${labels.at(-1)}`;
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
  for (const f of failures) {
    const parsed = diagnoseError(f.reason, {
      project: options.project,
      code: f.code,
      summary: f.summary,
      permission: f.permission,
      account: f.account,
      remediation: f.remediation,
      fallbackTitle: "Provider quota could not be read",
    });
    const key = (
      GCP_DEDUPE_CODES.has(parsed.code)
        ? [
            parsed.code,
            parsed.project ?? "",
            parsed.account ?? "",
            parsed.permission ?? "",
            parsed.service ?? "",
            parsed.summary.toLowerCase(),
          ]
        : [parsed.code, parsed.summary.toLowerCase(), stripRawNoise(parsed.raw).toLowerCase()]
    ).join("|");
    const g = groups.get(key);
    if (g) {
      if (!g.classes.includes(f.capacity_class)) g.classes.push(f.capacity_class);
      g.rawByClass.push({ cls: f.capacity_class, raw: f.reason.trim() });
    } else
      groups.set(key, {
        classes: [f.capacity_class],
        first: parsed,
        rawByClass: [{ cls: f.capacity_class, raw: f.reason.trim() }],
      });
  }
  return [...groups.entries()].map(([key, g]) => {
    const sortedClasses = [...g.classes].sort((a, b) => CAP_ORDER[a] - CAP_ORDER[b]);
    const scopeLabel = formatCapacityClasses(sortedClasses);
    const uniqueRaw = [...new Set(g.rawByClass.map((e) => e.raw).filter(Boolean))];
    const raw =
      uniqueRaw.length === 1 ? uniqueRaw[0] : g.rawByClass.map((e) => `[${CAP_LABELS[e.cls]}] ${e.raw}`).join("\n\n");
    const base = g.first.summary.endsWith(".") ? g.first.summary : `${g.first.summary}.`;
    const summary = base.toLowerCase().includes("quota could not be read")
      ? base
      : `${scopeLabel} quota could not be read, so no zone below reports it. ${base}`;
    return {
      key,
      classes: sortedClasses,
      scopeLabel,
      diagnostic: {
        ...g.first,
        tone: g.first.tone === "info" ? "warning" : g.first.tone,
        summary,
        raw,
        hasTechnicalDetails: Boolean(raw && (g.first.hasTechnicalDetails || raw !== summary)),
        badges: buildBadges({ ...g.first, scope: scopeLabel }),
      },
    };
  });
}
