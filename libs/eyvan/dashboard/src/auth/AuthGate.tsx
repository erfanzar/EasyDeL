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
  isDevelopmentAuthEnabled,
  isDemoMode,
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
  // Taken (and stripped from the address bar) before anything else runs.
  const [inviteToken, setInviteToken] = useState<string | undefined>(() => takeInviteTokenFromLocation());
  const [identity, setIdentity] = useState(() => currentIdentity());
  // The identity object can be identical before and after an auth change -- a
  // refused loopback credential leaves no identity at all -- so React would
  // skip the re-render and keep this gate open behind a page whose every call
  // is now refused. The counter forces the decision below to run again.
  const [, setAuthRevision] = useState(0);

  useEffect(() => {
    let cancelled = false;
    // A failed sign-in round-trips through the identity provider and comes
    // back as an auth_error parameter the server's callback put on the
    // redirect. It is shown once, then stripped so a refresh cannot resurrect
    // it.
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
    // First, before anything reads the OIDC configuration or issues an API
    // call: a credential may have arrived in this URL's fragment, and it must
    // be in session storage -- with the address bar cleaned -- before the
    // first request could otherwise leave without it.
    absorbLocalCredentialFromLocation();
    // Before anything reads the OIDC configuration. Build-time values still
    // win; this only fills the gap they leave, which is what lets one image
    // serve two identity providers.
    //
    // Then ask the server whether a dashboard session already exists. The
    // cookie is unreadable from here by design, so the authority endpoint is
    // the only witness; a 401 simply means "show the sign-in screen".
    //
    // The probe can outlive the session it asked about: any other call that
    // comes back 401 rejects the session mid-flight, and an answer captured
    // under the revoked cookie must not re-open the gate. So the auth
    // revision is read before the probe starts, and a result from a world
    // that has since changed is dropped -- same shape as `cancelled`.
    const startRevision = authRevision();
    Promise.all([loadRuntimeOidcConfig(), loadTeamState()])
      .then(() => serverIdentity())
      .then((server) => {
        // A team password session is its own identity (the HttpOnly cookie);
        // the OIDC probe answers only when there is none.
        const resolved = isTeamSession() ? currentIdentity() : server;
        if (!cancelled && authRevision() === startRevision) setIdentity((current) => current ?? resolved);
      })
      .catch((authError) => {
        if (!cancelled) setError(authError instanceof Error ? authError.message : "Unable to complete sign-in");
      })
      .finally(() => {
        if (!cancelled) setChecking(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onAuthChanged = () => {
      // An invite is single-use: once it signed someone in, a later sign-out
      // must land on the sign-in form, not re-open the spent invite.
      if (isTeamSession()) setInviteToken(undefined);
      setIdentity(currentIdentity());
      setAuthRevision((revision) => revision + 1);
      setError(consumeSessionNotice() ?? null);
    };
    const onStorage = (event: StorageEvent) => {
      if (event.key !== null && event.key !== LOCAL_CREDENTIAL_KEY) return;
      onAuthChanged();
    };
    globalThis.addEventListener(AUTH_CHANGED_EVENT, onAuthChanged);
    globalThis.addEventListener("storage", onStorage);
    return () => {
      globalThis.removeEventListener(AUTH_CHANGED_EVENT, onAuthChanged);
      globalThis.removeEventListener("storage", onStorage);
    };
  }, []);

  // An invite link or `eyvan dashboard` URL pasted into a tab that is already
  // open changes only the fragment, which does not reload the page: pick both
  // up here too.
  useEffect(() => {
    const onHashChange = () => {
      absorbLocalCredentialFromLocation();
      const token = takeInviteTokenFromLocation();
      if (token) setInviteToken(token);
    };
    globalThis.addEventListener("hashchange", onHashChange);
    return () => globalThis.removeEventListener("hashchange", onHashChange);
  }, []);

  if (checking) {
    return <AuthState icon={<LoaderCircle className="spin" size={22} />} title="Completing secure sign-in" />;
  }
  // Loopback development planes without OIDC can trust same-origin requests
  // from their own dashboard (`local_credential_required: false`) so opening
  // the URL works immediately without pasting a credential. Older or stricter
  // loopback planes (and team-mode planes) keep the local credential gate.
  const ownPlane = planeAllowsOwnDashboard() && !isOidcConfigured();
  const ownPlaneNeedsCredential = ownPlane && (planeRequiresLocalCredential() || isTeamMode());
  const ownPlaneAuthenticated = ownPlane && (!ownPlaneNeedsCredential || localDevelopmentCredential() !== undefined);
  // An invite link wins over everything else: the person holding it has no
  // account yet, and the accept screen is the only thing they can use.
  // Once accepting signs them in, the session wins and the token is ignored.
  if (inviteToken && isTeamMode() && !isTeamSession()) {
    return <AcceptInviteScreen token={inviteToken} onCancel={() => setInviteToken(undefined)} />;
  }
  if (identity || isDemoMode() || isDevelopmentAuthEnabled() || ownPlaneAuthenticated) return children;
  // A team plane: everyone who is not the machine owner signs in with the
  // email and password from their invite. When the plane also names an
  // identity provider, both ways are offered on the same screen.
  if (isTeamMode()) {
    const startOidc = () => {
      setError(null);
      try {
        beginLogin();
      } catch (authError) {
        setError(authError instanceof Error ? authError.message : "Unable to begin sign-in");
      }
    };
    return <TeamLoginScreen notice={error} onOidcSignIn={isOidcConfigured() ? startOidc : undefined} />;
  }

  // The plane's own page on a strict loopback plane, opened without the
  // credential. This is reachable and ordinary, not an error state to hide.
  if (ownPlaneNeedsCredential) {
    return (
      <AuthState
        icon={<AlertTriangle size={22} />}
        title="This plane requires its local credential"
        detail={
          "Every caller must present this machine's Eyvan development credential, and a browser cannot read the file it lives in. Run `eyvan dashboard` in your terminal to open this page with the credential attached, or paste the URL/credential once below — it stays saved in this browser for future tabs and reloads."
        }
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
          <button
            className="button button-primary"
            type="button"
            onClick={() => {
              setError(null);
              try {
                beginLogin();
              } catch (authError) {
                setError(authError instanceof Error ? authError.message : "Unable to begin sign-in");
              }
            }}
          >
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
    <form className="team-auth-form" onSubmit={(event) => void onSubmit(event)} aria-label="Unlock local dashboard">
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
          onChange={(event) => setInput(event.target.value)}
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
