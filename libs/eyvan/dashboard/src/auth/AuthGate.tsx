// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, Boxes, KeyRound, LoaderCircle, LogIn } from "lucide-react";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";

import {
  AUTH_CHANGED_EVENT,
  LOCAL_CREDENTIAL_KEY,
  absorbLocalCredentialFromLocation,
  authRevision,
  beginLogin,
  consumeSessionNotice,
  currentIdentity,
  isDemoMode,
  isDevelopmentAuthEnabled,
  isOidcConfigured,
  isTeamMode,
  isTeamSession,
  loadRuntimeOidcConfig,
  loadTeamState,
  localDevelopmentCredential,
  planeAllowsOwnDashboard,
  planeRequiresLocalCredential,
  serverIdentity,
  verifyAndStoreLocalCredential,
} from "./oidc";
import { AcceptInviteScreen, TeamLoginScreen, takeInviteTokenFromLocation } from "./TeamAuth";

export function AuthGate({ children }: { children: ReactNode }) {
  const [checking, setChecking] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [inviteToken, setInviteToken] = useState<string | undefined>(() => takeInviteTokenFromLocation());
  const [identity, setIdentity] = useState(() => currentIdentity());
  const [, setAuthRevision] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const query = new URLSearchParams(globalThis.location?.search ?? "");
    const authError = query.get("auth_error");
    if (authError) {
      query.delete("auth_error");
      const remaining = query.toString();
      globalThis.history?.replaceState(
        null,
        "",
        `${globalThis.location.pathname}${remaining ? `?${remaining}` : ""}${globalThis.location.hash}`,
      );
      if (!cancelled) setError(authError);
    }
    absorbLocalCredentialFromLocation();
    const startRevision = authRevision();
    Promise.all([loadRuntimeOidcConfig(), loadTeamState()])
      .then(() => serverIdentity())
      .then((server) => {
        const resolved = isTeamSession() ? currentIdentity() : server;
        if (!cancelled && authRevision() === startRevision) setIdentity((cur) => cur ?? resolved);
      })
      .catch((err) => !cancelled && setError(err instanceof Error ? err.message : "Unable to complete sign-in"))
      .finally(() => !cancelled && setChecking(false));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onAuthChanged = () => {
      if (isTeamSession()) setInviteToken(undefined);
      setIdentity(currentIdentity());
      setAuthRevision((r) => r + 1);
      setError(consumeSessionNotice() ?? null);
    };
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === LOCAL_CREDENTIAL_KEY) onAuthChanged();
    };
    const onHashChange = () => {
      absorbLocalCredentialFromLocation();
      const token = takeInviteTokenFromLocation();
      if (token) setInviteToken(token);
    };
    globalThis.addEventListener(AUTH_CHANGED_EVENT, onAuthChanged);
    globalThis.addEventListener("storage", onStorage);
    globalThis.addEventListener("hashchange", onHashChange);
    return () => {
      globalThis.removeEventListener(AUTH_CHANGED_EVENT, onAuthChanged);
      globalThis.removeEventListener("storage", onStorage);
      globalThis.removeEventListener("hashchange", onHashChange);
    };
  }, []);

  if (checking) {
    return <AuthState icon={<LoaderCircle className="spin" size={22} />} title="Completing secure sign-in" />;
  }

  const ownPlane = planeAllowsOwnDashboard() && !isOidcConfigured();
  const ownPlaneNeedsCredential = ownPlane && (planeRequiresLocalCredential() || isTeamMode());
  const ownPlaneAuthenticated = ownPlane && (!ownPlaneNeedsCredential || localDevelopmentCredential() !== undefined);

  if (inviteToken && isTeamMode() && !isTeamSession()) {
    return <AcceptInviteScreen token={inviteToken} onCancel={() => setInviteToken(undefined)} />;
  }
  if (identity || isDemoMode() || isDevelopmentAuthEnabled() || ownPlaneAuthenticated) return children;

  const startOidc = () => {
    setError(null);
    try {
      beginLogin();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to begin sign-in");
    }
  };

  if (isTeamMode()) {
    return <TeamLoginScreen notice={error} onOidcSignIn={isOidcConfigured() ? startOidc : undefined} />;
  }

  if (ownPlaneNeedsCredential) {
    return (
      <AuthState
        icon={<AlertTriangle size={22} />}
        title="This plane requires its local credential"
        detail="Every caller must present this machine's Eyvan development credential, and a browser cannot read the file it lives in. Run `eyvan dashboard` in your terminal to open this page with the credential attached, or paste the URL/credential once below — it stays saved in this browser for future tabs and reloads."
        isError
        action={<LocalCredentialUnlockForm />}
      />
    );
  }

  const configured = isOidcConfigured();
  return (
    <AuthState
      icon={error || !configured ? <AlertTriangle size={22} /> : <Boxes size={22} />}
      title={error ? "Sign-in failed" : configured ? "Sign in to Eyvan" : "Authentication is not configured"}
      detail={
        error ??
        (configured
          ? "Use your organization identity to access the fleet control plane."
          : "Configure VITE_EYVAN_OIDC_ISSUER and VITE_EYVAN_OIDC_CLIENT_ID, enable explicit development auth, or open ?demo=1.")
      }
      isError={Boolean(error) || !configured}
      action={
        configured ? (
          <button className="button button-primary" type="button" onClick={startOidc}>
            <LogIn size={17} /> Sign in with OIDC
          </button>
        ) : undefined
      }
    />
  );
}

function LocalCredentialUnlockForm() {
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setSubmitError(null);
    try {
      await verifyAndStoreLocalCredential(input);
    } catch (failure) {
      setSubmitError(failure instanceof Error ? failure.message : "Could not verify local credential");
      setBusy(false);
    }
  };

  return (
    <form className="team-auth-form" onSubmit={(e) => void onSubmit(e)} aria-label="Unlock local dashboard">
      {submitError && (
        <div className="form-error" role="alert">
          {submitError}
        </div>
      )}
      <label className="field">
        <span>Paste credential or dashboard URL</span>
        <input
          type="password"
          autoCapitalize="none"
          autoComplete="off"
          spellCheck={false}
          placeholder="http://127.0.0.1:8080/#eyvan-local-credential=... or token"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={busy}
        />
      </label>
      <button className="button button-primary" type="submit" disabled={busy || !input.trim()}>
        {busy ? <LoaderCircle className="spin" size={14} /> : <KeyRound size={15} />} Unlock dashboard
      </button>
    </form>
  );
}

function AuthState({
  icon,
  title,
  detail,
  isError = false,
  action,
}: {
  icon: ReactNode;
  title: string;
  detail?: string;
  isError?: boolean;
  action?: ReactNode;
}) {
  return (
    <main className="auth-screen">
      <section className="auth-panel" role={isError ? "alert" : "status"}>
        <span className="brand-mark">{icon}</span>
        <h1>{title}</h1>
        {detail && <p>{detail}</p>}
        {action}
      </section>
    </main>
  );
}
