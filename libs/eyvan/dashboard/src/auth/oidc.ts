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
  const p = new Set(permissionNames);
  return {
    submitWorkloads: acceptsNewWork && p.has("submit"),
    operateWorkloads: acceptsNewWork && p.has("operate"),
    manageProject: acceptsNewWork && p.has("manage_project"),
    manageFleet: p.has("manage_fleet"),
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
const emitAuthChanged = () => {
  authChangeCounter += 1;
  if ("dispatchEvent" in globalThis) globalThis.dispatchEvent(new Event(AUTH_CHANGED_EVENT));
};

export const configuredScope = (): AuthScope => ({
  orgId: import.meta.env.VITE_EYVAN_ORG || runtimeConfig?.default_org || "default",
  projectId: import.meta.env.VITE_EYVAN_PROJECT || runtimeConfig?.default_project || "default",
});
export const isDemoMode = (): boolean =>
  import.meta.env.VITE_EYVAN_DEMO === "true" ||
  new URLSearchParams(globalThis.location?.search ?? "").get("demo") === "1";
export const isDevelopmentAuthEnabled = (): boolean => import.meta.env.VITE_EYVAN_DEV_AUTH === "true";
export const planeDevelopmentAuthMode = (): string | undefined => runtimeConfig?.development_auth ?? undefined;
export const planeAllowsOwnDashboard = (): boolean =>
  planeDevelopmentAuthMode() === "loopback_default" || planeDevelopmentAuthMode() === "explicit";
export const planeRequiresLocalCredential = (): boolean =>
  runtimeConfig?.local_credential_required ?? planeDevelopmentAuthMode() === "loopback_default";
export const localAttachmentsAvailable = (): boolean => runtimeConfig?.local_attachments_available === true;
export const authRevision = (): number => authChangeCounter;
export const isTeamMode = (): boolean => teamModeEnabled;
export const isTeamSession = (): boolean => teamSessionActive;
export function __resetRuntimeOidcConfigForTests(): void {
  runtimeConfig = undefined;
}

export async function loadRuntimeOidcConfig(fetchImpl: typeof fetch = fetch): Promise<void> {
  if (runtimeConfig !== undefined) return;
  try {
    const r = await fetchImpl("/api/v1/dashboard/config");
    runtimeConfig = r.ok ? await r.json() : {};
  } catch {
    runtimeConfig = {};
  }
}

export function isOidcConfigured(): boolean {
  const issuer = ((import.meta.env.VITE_EYVAN_OIDC_ISSUER || undefined) ?? runtimeConfig?.issuer ?? undefined)?.replace(
    /\/$/,
    "",
  );
  const clientId = (import.meta.env.VITE_EYVAN_OIDC_CLIENT_ID || undefined) ?? runtimeConfig?.client_id;
  return Boolean(issuer && clientId);
}

export function setTeamState(mode: boolean, session: boolean, displayName?: string): void {
  teamModeEnabled = mode;
  teamSessionActive = mode && session;
  teamDisplayName = teamSessionActive ? displayName : undefined;
}

type TeamUserBody = { subject: string; email: string; display_name: string };
async function teamPost<T>(path: string, payload: unknown, fallback: string, fetchImpl: typeof fetch): Promise<T> {
  const r = await fetchImpl(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    try {
      const { detail } = (await r.json()) as { detail?: unknown };
      if (typeof detail === "string" && detail) throw new Error(detail);
      const msg = Array.isArray(detail) ? (detail[0] as { msg?: unknown })?.msg : undefined;
      if (typeof msg === "string") throw new Error(msg.replace(/^Value error, /, ""));
    } catch (e) {
      if (e instanceof Error && e.name !== "SyntaxError") throw e;
    }
    throw new Error(`${fallback} (HTTP ${r.status})`);
  }
  return (await r.json()) as T;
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

const enterTeamSession = (user: TeamUserBody) => {
  setTeamState(true, true, user.display_name || user.subject);
  sessionNotice = undefined;
  emitAuthChanged();
};

export async function teamLogin(email: string, password: string, fetchImpl: typeof fetch = fetch): Promise<void> {
  enterTeamSession(
    (await teamPost<{ user: TeamUserBody }>("/api/v1/team/login", { email, password }, "Sign-in failed", fetchImpl))
      .user,
  );
}
export const previewTeamInvite = (token: string, fetchImpl: typeof fetch = fetch) =>
  teamPost<{ email: string; subject: string; expires_at: string }>(
    "/api/v1/team/invites/preview",
    { token },
    "This invite could not be read",
    fetchImpl,
  );
export async function acceptTeamInvite(
  token: string,
  password: string,
  displayName: string,
  fetchImpl: typeof fetch = fetch,
): Promise<void> {
  enterTeamSession(
    (
      await teamPost<{ user: TeamUserBody }>(
        "/api/v1/team/invites/accept",
        { token, password, display_name: displayName },
        "Could not accept the invite",
        fetchImpl,
      )
    ).user,
  );
}

const endSession = (notice: string) => {
  sessionNotice = notice;
  teamSessionActive = false;
  emitAuthChanged();
};
export function consumeSessionNotice(): string | undefined {
  const n = sessionNotice;
  sessionNotice = undefined;
  return n;
}
export const rejectSession = (): void =>
  endSession("The control plane rejected your session. Sign in again to continue.");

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
  const fromFrag =
    hashIndex !== -1
      ? new URLSearchParams(trimmed.slice(hashIndex + 1)).get(LOCAL_CREDENTIAL_FRAGMENT_PARAM)?.trim()
      : undefined;
  if (fromFrag) return fromFrag;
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
  const r = await fetchImpl("/api/v1/session", {
    headers: { Accept: "application/json", "X-Eyvan-Local-Credential": candidate },
  });
  if (r.status === 401) throw new Error("That local credential was refused by the control plane.");
  if (!r.ok) throw new Error(`Could not verify local credential (HTTP ${r.status}).`);
  setLocalDevelopmentCredential(candidate);
  return candidate;
}

export function invalidateRefusedLocalCredential(refusalDetail: string): boolean {
  if (!refusalDetail.includes(LOCAL_CREDENTIAL_REQUIRED_DETAIL)) return false;
  let removed = false;
  for (const store of [safeStorage("localStorage"), safeStorage("sessionStorage")]) {
    if (store?.getItem(LOCAL_CREDENTIAL_KEY)) {
      store.removeItem(LOCAL_CREDENTIAL_KEY);
      removed = true;
    }
  }
  if (removed) emitAuthChanged();
  return removed;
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
  const rem = params.toString();
  historyLike?.replaceState(null, "", `${location.pathname}${location.search}${rem ? `#${rem}` : ""}`);
  emitAuthChanged();
  return value;
}

export function apiAuthHeaders(): Record<string, string> {
  const localCredential =
    runtimeConfig?.local_credential_required === false
      ? import.meta.env.VITE_EYVAN_LOCAL_CREDENTIAL || undefined
      : localDevelopmentCredential();
  if (!isDevelopmentAuthEnabled() && !localCredential) return {};
  return {
    ...(isDevelopmentAuthEnabled()
      ? {
          "X-Eyvan-User": import.meta.env.VITE_EYVAN_DEV_USER ?? "dashboard-dev",
          "X-Eyvan-Org": import.meta.env.VITE_EYVAN_ORG ?? "acme",
          "X-Eyvan-Project": import.meta.env.VITE_EYVAN_PROJECT ?? "research",
          "X-Eyvan-Roles": import.meta.env.VITE_EYVAN_DEV_ROLE ?? "viewer",
        }
      : {}),
    ...(localCredential ? { "X-Eyvan-Local-Credential": localCredential } : {}),
  };
}

export function beginLogin(): void {
  if (!isOidcConfigured()) throw new Error("OIDC client configuration is incomplete");
  globalThis.location.assign(LOGIN_PATH);
}

const mkId = (
  displayName: string,
  detail: string,
  mode: AuthIdentity["mode"],
  roles: string[] = [],
  capabilities: AuthCapabilities = NO_AUTH_CAPABILITIES,
): AuthIdentity => ({ displayName, detail, mode, roles, scope: configuredScope(), capabilities });

export async function serverIdentity(fetchImpl: typeof fetch = fetch): Promise<AuthIdentity | undefined> {
  if (!isOidcConfigured()) return undefined;
  try {
    const r = await fetchImpl("/api/v1/session", { headers: apiAuthHeaders() });
    if (!r.ok) return undefined;
    const auth = (await r.json()) as { subject?: string; display_name?: string | null };
    return auth.subject ? mkId(auth.display_name ?? auth.subject, "OIDC session", "oidc") : undefined;
  } catch {
    return undefined;
  }
}

export function currentIdentity(): AuthIdentity | undefined {
  if (isDemoMode()) {
    return mkId(
      "Demo dataset",
      "Local sample data",
      "demo",
      ["fleet_admin"],
      capabilitiesForPermissions([
        "read",
        "submit",
        "operate",
        "manage_project",
        "manage_own_capacity",
        "manage_fleet",
      ]),
    );
  }
  if (isDevelopmentAuthEnabled()) {
    return mkId(
      import.meta.env.VITE_EYVAN_DEV_USER ?? "dashboard-dev",
      "Development identity; authority pending server verification",
      "development",
    );
  }
  return teamSessionActive ? mkId(teamDisplayName ?? "Team member", "Team session", "team") : undefined;
}

async function postLogout(path: string, fetchImpl: typeof fetch): Promise<boolean> {
  try {
    const r = await fetchImpl(path, { method: "POST" });
    if (!r.ok) throw new Error(`Sign-out returned ${r.status}`);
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
  if (isOidcConfigured() && !(await postLogout(LOGOUT_PATH, fetchImpl))) return;
  emitAuthChanged();
  globalThis.location.assign("/");
}
