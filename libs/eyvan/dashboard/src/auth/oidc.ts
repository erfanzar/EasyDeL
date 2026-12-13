// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { SessionPermission } from "../types";

export const LOCAL_CREDENTIAL_KEY = "eyvan.local.credential";
export const LOCAL_CREDENTIAL_FRAGMENT_PARAM = "eyvan-local-credential";
export const LOCAL_CREDENTIAL_REQUIRED_DETAIL = "local Eyvan development credential is required";
export const AUTH_CHANGED_EVENT = "eyvan:auth-changed";
export const LOGIN_PATH = "/api/v1/dashboard/auth/login";
export const LOGOUT_PATH = "/api/v1/dashboard/auth/logout";
export const CALLBACK_PATH = "/api/v1/dashboard/auth/callback";
export const TEAM_LOGOUT_PATH = "/api/v1/team/logout";

export interface AuthCapabilities {
  submitWorkloads: boolean;
  operateWorkloads: boolean;
  manageProject: boolean;
  manageFleet: boolean;
}

export interface AuthScope {
  orgId: string;
  projectId: string;
}

export interface AuthIdentity {
  displayName: string;
  detail: string;
  mode: "oidc" | "development" | "demo" | "team";
  roles: string[];
  scope: AuthScope;
  capabilities: AuthCapabilities;
}

export const NO_AUTH_CAPABILITIES: AuthCapabilities = Object.freeze({
  submitWorkloads: false,
  operateWorkloads: false,
  manageProject: false,
  manageFleet: false,
});

export function capabilitiesForPermissions(
  permissionNames: Iterable<SessionPermission>,
  acceptsNewWork = true,
): AuthCapabilities {
  const permissions = new Set(permissionNames);
  return {
    submitWorkloads: acceptsNewWork && permissions.has("submit"),
    operateWorkloads: acceptsNewWork && permissions.has("operate"),
    manageProject: acceptsNewWork && permissions.has("manage_project"),
    manageFleet: permissions.has("manage_fleet"),
  };
}

let runtimeConfig:
  | {
      issuer?: string | null;
      client_id?: string | null;
      audience?: string | null;
      development_auth?: string | null;
      local_credential_required?: boolean | null;
      local_attachments_available?: boolean;
      default_org?: string | null;
      default_project?: string | null;
    }
  | undefined;

let sessionNotice: string | undefined;
let authChangeCounter = 0;
let teamModeEnabled = false;
let teamSessionActive = false;
let teamDisplayName: string | undefined;

const safeStorage = (kind: "localStorage" | "sessionStorage"): Storage | undefined => {
  try {
    return globalThis[kind];
  } catch {
    return undefined;
  }
};

function storeCredentialValue(value: string): void {
  const persistent = safeStorage("localStorage");
  const legacy = safeStorage("sessionStorage");
  const store = persistent ?? legacy;
  store?.setItem(LOCAL_CREDENTIAL_KEY, value);
  if (store && legacy && store !== legacy) legacy.removeItem(LOCAL_CREDENTIAL_KEY);
}

export const configuredScope = (): AuthScope => ({
  orgId: import.meta.env.VITE_EYVAN_ORG || runtimeConfig?.default_org || "default",
  projectId: import.meta.env.VITE_EYVAN_PROJECT || runtimeConfig?.default_project || "default",
});

export const isDemoMode = (): boolean =>
  import.meta.env.VITE_EYVAN_DEMO === "true" ||
  new URLSearchParams(globalThis.location?.search ?? "").get("demo") === "1";

export const isDevelopmentAuthEnabled = (): boolean => import.meta.env.VITE_EYVAN_DEV_AUTH === "true";
export const planeDevelopmentAuthMode = (): string | undefined => runtimeConfig?.development_auth ?? undefined;
export const planeAllowsOwnDashboard = (): boolean => {
  const mode = planeDevelopmentAuthMode();
  return mode === "loopback_default" || mode === "explicit";
};

export function planeRequiresLocalCredential(): boolean {
  if (runtimeConfig?.local_credential_required === false) return false;
  if (runtimeConfig?.local_credential_required === true) return true;
  return planeDevelopmentAuthMode() === "loopback_default";
}

export const localAttachmentsAvailable = (): boolean => runtimeConfig?.local_attachments_available === true;

export async function loadRuntimeOidcConfig(fetchImpl: typeof fetch = fetch): Promise<void> {
  if (runtimeConfig !== undefined) return;
  try {
    const response = await fetchImpl("/api/v1/dashboard/config");
    runtimeConfig = response.ok ? await response.json() : {};
  } catch {
    runtimeConfig = {};
  }
}

export function __resetRuntimeOidcConfigForTests(): void {
  runtimeConfig = undefined;
}

export function isOidcConfigured(): boolean {
  const issuer = ((import.meta.env.VITE_EYVAN_OIDC_ISSUER || undefined) ?? runtimeConfig?.issuer ?? undefined)?.replace(
    /\/$/,
    "",
  );
  const clientId = (import.meta.env.VITE_EYVAN_OIDC_CLIENT_ID || undefined) ?? runtimeConfig?.client_id;
  return Boolean(issuer && clientId);
}

export const authRevision = (): number => authChangeCounter;

function emitAuthChanged(): void {
  authChangeCounter += 1;
  if ("dispatchEvent" in globalThis) globalThis.dispatchEvent(new Event(AUTH_CHANGED_EVENT));
}

export const isTeamMode = (): boolean => teamModeEnabled;
export const isTeamSession = (): boolean => teamSessionActive;

export function setTeamState(mode: boolean, session: boolean, displayName?: string): void {
  teamModeEnabled = mode;
  teamSessionActive = mode && session;
  teamDisplayName = teamSessionActive ? displayName : undefined;
}

interface TeamUserBody {
  subject: string;
  email: string;
  display_name: string;
}

async function teamError(response: Response, fallback: string): Promise<Error> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail) return new Error(body.detail);
    if (Array.isArray(body.detail) && body.detail.length) {
      const msg = (body.detail[0] as { msg?: unknown })?.msg;
      if (typeof msg === "string") return new Error(msg.replace(/^Value error, /, ""));
    }
  } catch {
    // Non-JSON error body.
  }
  return new Error(`${fallback} (HTTP ${response.status})`);
}

async function teamPost<T>(path: string, payload: unknown, fallback: string, fetchImpl: typeof fetch): Promise<T> {
  const response = await fetchImpl(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw await teamError(response, fallback);
  return (await response.json()) as T;
}

export async function loadTeamState(fetchImpl: typeof fetch = fetch): Promise<void> {
  try {
    const status = await fetchImpl("/api/v1/team/status");
    const body = status.ok ? ((await status.json()) as { team_mode?: boolean }) : {};
    if (!body.team_mode) return setTeamState(false, false);
    const me = await fetchImpl("/api/v1/team/me");
    const account = me.ok ? ((await me.json()) as { user?: TeamUserBody | null }).user : null;
    setTeamState(true, Boolean(account), account ? account.display_name || account.subject : undefined);
  } catch {
    setTeamState(false, false);
  }
}

function enterTeamSession(user: TeamUserBody): void {
  setTeamState(true, true, user.display_name || user.subject);
  sessionNotice = undefined;
  emitAuthChanged();
}

export async function teamLogin(email: string, password: string, fetchImpl: typeof fetch = fetch): Promise<void> {
  const { user } = await teamPost<{ user: TeamUserBody }>(
    "/api/v1/team/login",
    { email, password },
    "Sign-in failed",
    fetchImpl,
  );
  enterTeamSession(user);
}

export const previewTeamInvite = (
  token: string,
  fetchImpl: typeof fetch = fetch,
): Promise<{ email: string; subject: string; expires_at: string }> =>
  teamPost("/api/v1/team/invites/preview", { token }, "This invite could not be read", fetchImpl);

export async function acceptTeamInvite(
  token: string,
  password: string,
  displayName: string,
  fetchImpl: typeof fetch = fetch,
): Promise<void> {
  const { user } = await teamPost<{ user: TeamUserBody }>(
    "/api/v1/team/invites/accept",
    { token, password, display_name: displayName },
    "Could not accept the invite",
    fetchImpl,
  );
  enterTeamSession(user);
}

function endSession(notice: string): void {
  sessionNotice = notice;
  teamSessionActive = false;
  emitAuthChanged();
}

export function consumeSessionNotice(): string | undefined {
  const notice = sessionNotice;
  sessionNotice = undefined;
  return notice;
}

export function rejectSession(): void {
  endSession("The control plane rejected your session. Sign in again to continue.");
}

export function localDevelopmentCredential(): string | undefined {
  const persistent = safeStorage("localStorage");
  const persisted = persistent?.getItem(LOCAL_CREDENTIAL_KEY);
  if (persisted) return persisted;
  const legacy = safeStorage("sessionStorage");
  const tabScoped = legacy?.getItem(LOCAL_CREDENTIAL_KEY);
  if (tabScoped) {
    try {
      persistent?.setItem(LOCAL_CREDENTIAL_KEY, tabScoped);
      if (persistent && legacy && persistent !== legacy) legacy.removeItem(LOCAL_CREDENTIAL_KEY);
    } catch {
      // Keep reading from sessionStorage if localStorage refuses writes.
    }
    return tabScoped;
  }
  return import.meta.env.VITE_EYVAN_LOCAL_CREDENTIAL || undefined;
}

export function parseLocalCredentialInput(raw: string): string | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const hashIndex = trimmed.indexOf("#");
  if (hashIndex !== -1) {
    const fromFragment = new URLSearchParams(trimmed.slice(hashIndex + 1)).get(LOCAL_CREDENTIAL_FRAGMENT_PARAM)?.trim();
    if (fromFragment) return fromFragment;
  }
  if (trimmed.includes(`${LOCAL_CREDENTIAL_FRAGMENT_PARAM}=`)) {
    const fromParam = new URLSearchParams(trimmed.replace(/^[?#]+/, "")).get(LOCAL_CREDENTIAL_FRAGMENT_PARAM)?.trim();
    if (fromParam) return fromParam;
  }
  return /\s/.test(trimmed) || trimmed.includes("://") ? undefined : trimmed;
}

export function setLocalDevelopmentCredential(raw: string): string | undefined {
  const value = parseLocalCredentialInput(raw);
  if (!value) return undefined;
  storeCredentialValue(value);
  sessionNotice = undefined;
  emitAuthChanged();
  return value;
}

export async function verifyAndStoreLocalCredential(raw: string, fetchImpl: typeof fetch = fetch): Promise<string> {
  const candidate = parseLocalCredentialInput(raw);
  if (!candidate) {
    throw new Error(
      "Paste either the `eyvan dashboard` URL or the credential from ~/.eyvan/local-development-credential.",
    );
  }
  const response = await fetchImpl("/api/v1/session", {
    headers: { Accept: "application/json", "X-Eyvan-Local-Credential": candidate },
  });
  if (response.status === 401) throw new Error("That local credential was refused by the control plane.");
  if (!response.ok) throw new Error(`Could not verify local credential (HTTP ${response.status}).`);
  setLocalDevelopmentCredential(candidate);
  return candidate;
}

export function invalidateRefusedLocalCredential(refusalDetail: string): boolean {
  if (!refusalDetail.includes(LOCAL_CREDENTIAL_REQUIRED_DETAIL)) return false;
  let removed = false;
  for (const store of [safeStorage("localStorage"), safeStorage("sessionStorage")]) {
    if (!store?.getItem(LOCAL_CREDENTIAL_KEY)) continue;
    store.removeItem(LOCAL_CREDENTIAL_KEY);
    removed = true;
  }
  if (!removed) return false;
  emitAuthChanged();
  return true;
}

export function absorbLocalCredentialFromLocation(
  location: Pick<Location, "hash" | "pathname" | "search"> = globalThis.location,
  historyLike: Pick<History, "replaceState"> = globalThis.history,
): string | undefined {
  const hash = location?.hash ?? "";
  if (!hash.startsWith("#")) return undefined;
  const params = new URLSearchParams(hash.slice(1));
  const value = params.get(LOCAL_CREDENTIAL_FRAGMENT_PARAM);
  if (!value) return undefined;
  storeCredentialValue(value);
  sessionNotice = undefined;
  params.delete(LOCAL_CREDENTIAL_FRAGMENT_PARAM);
  const remaining = params.toString();
  historyLike?.replaceState(null, "", `${location.pathname}${location.search}${remaining ? `#${remaining}` : ""}`);
  emitAuthChanged();
  return value;
}

export function apiAuthHeaders(): Record<string, string> {
  const localCredential =
    runtimeConfig?.local_credential_required === false
      ? import.meta.env.VITE_EYVAN_LOCAL_CREDENTIAL || undefined
      : localDevelopmentCredential();
  if (!isDevelopmentAuthEnabled() && !localCredential) return {};
  const headers: Record<string, string> = {};
  if (isDevelopmentAuthEnabled()) {
    headers["X-Eyvan-User"] = import.meta.env.VITE_EYVAN_DEV_USER ?? "dashboard-dev";
    headers["X-Eyvan-Org"] = import.meta.env.VITE_EYVAN_ORG ?? "acme";
    headers["X-Eyvan-Project"] = import.meta.env.VITE_EYVAN_PROJECT ?? "research";
    headers["X-Eyvan-Roles"] = import.meta.env.VITE_EYVAN_DEV_ROLE ?? "viewer";
  }
  if (localCredential) headers["X-Eyvan-Local-Credential"] = localCredential;
  return headers;
}

export function beginLogin(): void {
  if (!isOidcConfigured()) throw new Error("OIDC client configuration is incomplete");
  globalThis.location.assign(LOGIN_PATH);
}

export async function serverIdentity(fetchImpl: typeof fetch = fetch): Promise<AuthIdentity | undefined> {
  if (!isOidcConfigured()) return undefined;
  try {
    const response = await fetchImpl("/api/v1/session", { headers: apiAuthHeaders() });
    if (!response.ok) return undefined;
    const authority = (await response.json()) as { subject?: string; display_name?: string | null };
    if (!authority.subject) return undefined;
    return {
      displayName: authority.display_name ?? authority.subject,
      detail: "OIDC session",
      mode: "oidc",
      roles: [],
      scope: configuredScope(),
      capabilities: NO_AUTH_CAPABILITIES,
    };
  } catch {
    return undefined;
  }
}

export function currentIdentity(): AuthIdentity | undefined {
  const scope = configuredScope();
  if (isDemoMode()) {
    return {
      displayName: "Demo dataset",
      detail: "Local sample data",
      mode: "demo",
      roles: ["fleet_admin"],
      scope,
      capabilities: capabilitiesForPermissions([
        "read",
        "submit",
        "operate",
        "manage_project",
        "manage_own_capacity",
        "manage_fleet",
      ]),
    };
  }
  if (isDevelopmentAuthEnabled()) {
    return {
      displayName: import.meta.env.VITE_EYVAN_DEV_USER ?? "dashboard-dev",
      detail: "Development identity; authority pending server verification",
      mode: "development",
      roles: [],
      scope,
      capabilities: NO_AUTH_CAPABILITIES,
    };
  }
  if (teamSessionActive) {
    return {
      displayName: teamDisplayName ?? "Team member",
      detail: "Team session",
      mode: "team",
      roles: [],
      scope,
      capabilities: NO_AUTH_CAPABILITIES,
    };
  }
  return undefined;
}

async function postLogout(path: string, fetchImpl: typeof fetch): Promise<boolean> {
  try {
    const response = await fetchImpl(path, { method: "POST" });
    if (!response.ok) throw new Error(`Sign-out returned ${response.status}`);
    endSession("You have been signed out.");
    return true;
  } catch {
    endSession(
      "Could not confirm sign-out. Your session may still be active; retry when the control plane is reachable.",
    );
    return false;
  }
}

export async function logout(fetchImpl: typeof fetch = fetch): Promise<void> {
  if (isDemoMode()) {
    const url = new URL(globalThis.location.href);
    url.searchParams.delete("demo");
    globalThis.location.assign(`${url.pathname}${url.search}${url.hash}`);
    return;
  }
  if (teamSessionActive) {
    if (await postLogout(TEAM_LOGOUT_PATH, fetchImpl)) globalThis.location.assign("/");
    return;
  }
  if (isOidcConfigured()) {
    if (!(await postLogout(LOGOUT_PATH, fetchImpl))) return;
  }
  emitAuthChanged();
  globalThis.location.assign("/");
}
