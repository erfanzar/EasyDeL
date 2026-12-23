// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, Boxes, KeyRound, LoaderCircle, LogIn } from "lucide-react";
import { useEffect, type FormEvent, type ReactNode } from "react";

import * as U from "../components/ui";
import * as Oidc from "./oidc";
import { serverIdentity } from "./oidc";
import { AcceptInviteScreen, AuthState, TeamLoginScreen, takeInviteTokenFromLocation } from "./TeamAuth";

/** Until the plane has described itself, a loopback address is the only sign of a local setup. */
function isLocalSetup(planeKnown: boolean): boolean {
  if (Oidc.isOidcConfigured() || Oidc.isTeamMode()) return false;
  return planeKnown
    ? Oidc.planeAllowsOwnDashboard()
    : ["localhost", "127.0.0.1", "[::1]"].includes(globalThis.location?.hostname ?? "");
}

export function AuthGate({ children }: { children: ReactNode }) {
  const [st, patch] = U.usePatch(() => ({
    checking: true,
    planeKnown: false,
    error: null as string | null,
    inviteToken: takeInviteTokenFromLocation(),
    identity: Oidc.currentIdentity(),
    rev: 0,
  }));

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
      patch({ error: authError });
    }
    Oidc.absorbLocalCredentialFromLocation();
    const startRev = Oidc.authRevision();
    Promise.all([Oidc.loadRuntimeOidcConfig(), Oidc.loadTeamState()])
      .then(() => {
        if (!cancelled) patch({ planeKnown: true });
        return serverIdentity();
      })
      .then((server) => {
        const resolved = Oidc.isTeamSession() ? Oidc.currentIdentity() : server;
        if (!cancelled && Oidc.authRevision() === startRev) patch((c) => ({ identity: c.identity ?? resolved }));
      })
      .catch((err) => !cancelled && patch({ error: err instanceof Error ? err.message : "Unable to complete sign-in" }))
      .finally(() => !cancelled && patch({ checking: false }));
    return () => {
      cancelled = true;
    };
  }, [patch]);

  useEffect(() => {
    const onAuthChanged = () =>
      patch((c) => ({
        inviteToken: Oidc.isTeamSession() ? undefined : c.inviteToken,
        identity: Oidc.currentIdentity(),
        rev: c.rev + 1,
        error: Oidc.consumeSessionNotice() ?? null,
      }));
    const onStorage = (e: StorageEvent) => {
      if (e.key === null || e.key === Oidc.LOCAL_CREDENTIAL_KEY) onAuthChanged();
    };
    const onHash = () => {
      Oidc.absorbLocalCredentialFromLocation();
      const token = takeInviteTokenFromLocation();
      if (token) patch({ inviteToken: token });
    };
    globalThis.addEventListener(Oidc.AUTH_CHANGED_EVENT, onAuthChanged);
    globalThis.addEventListener("storage", onStorage);
    globalThis.addEventListener("hashchange", onHash);
    return () => {
      globalThis.removeEventListener(Oidc.AUTH_CHANGED_EVENT, onAuthChanged);
      globalThis.removeEventListener("storage", onStorage);
      globalThis.removeEventListener("hashchange", onHash);
    };
  }, [patch]);

  if (st.checking) {
    return (
      <AuthState
        icon={<LoaderCircle className="spin" size={22} />}
        title={isLocalSetup(st.planeKnown) ? "Connecting to Eyvan" : "Completing secure sign-in"}
      />
    );
  }

  const ownPlane = Oidc.planeAllowsOwnDashboard() && !Oidc.isOidcConfigured();
  const ownPlaneNeedsCredential = ownPlane && (Oidc.planeRequiresLocalCredential() || Oidc.isTeamMode());
  const ownPlaneAuthenticated =
    ownPlane && (!ownPlaneNeedsCredential || Oidc.localDevelopmentCredential() !== undefined);

  if (st.inviteToken && Oidc.isTeamMode() && !Oidc.isTeamSession()) {
    return <AcceptInviteScreen token={st.inviteToken} onCancel={() => patch({ inviteToken: undefined })} />;
  }
  if (st.identity || Oidc.isDemoMode() || Oidc.isDevelopmentAuthEnabled() || ownPlaneAuthenticated) return children;

  const startOidc = () => {
    patch({ error: null });
    try {
      Oidc.beginLogin();
    } catch (err) {
      patch({ error: err instanceof Error ? err.message : "Unable to begin sign-in" });
    }
  };

  if (Oidc.isTeamMode()) {
    return <TeamLoginScreen notice={st.error} onOidcSignIn={Oidc.isOidcConfigured() ? startOidc : undefined} />;
  }
  if (ownPlaneNeedsCredential) {
    return (
      <AuthState
        icon={<AlertTriangle size={22} />}
        title="This plane requires its local credential"
        detail="Every caller must present this machine's Eyvan development credential, and a browser cannot read the file it lives in. Run `eyvan dashboard` in your terminal to open this page with the credential attached, or paste the URL/credential once below - it stays saved in this browser for future tabs and reloads."
        isError
        action={<LocalCredentialUnlockForm />}
      />
    );
  }

  const configured = Oidc.isOidcConfigured();
  return (
    <AuthState
      icon={st.error || !configured ? <AlertTriangle size={22} /> : <Boxes size={22} />}
      title={st.error ? "Sign-in failed" : configured ? "Sign in to Eyvan" : "Authentication is not configured"}
      detail={
        st.error ??
        (configured
          ? "Use your organization identity to access the fleet control plane."
          : "Configure VITE_EYVAN_OIDC_ISSUER and VITE_EYVAN_OIDC_CLIENT_ID, enable explicit development auth, or open ?demo=1.")
      }
      isError={Boolean(st.error) || !configured}
      action={configured ? U.pb("Sign in with OIDC", startOidc, { icon: LogIn, size: 17 }) : undefined}
    />
  );
}

function LocalCredentialUnlockForm() {
  const [st, patch] = U.usePatch({ input: "", busy: false, error: null as string | null });
  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    patch({ busy: true, error: null });
    try {
      await Oidc.verifyAndStoreLocalCredential(st.input);
    } catch (failure) {
      patch({ error: failure instanceof Error ? failure.message : "Could not verify local credential", busy: false });
    }
  };
  return (
    <form className="team-auth-form" onSubmit={(e) => void onSubmit(e)} aria-label="Unlock local dashboard">
      <U.FormError error={st.error} />
      {U.inp("Paste credential or dashboard URL", st.input, (input) => patch({ input }), {
        type: "password",
        autoCapitalize: "none",
        autoComplete: "off",
        spellCheck: false,
        ph: "http://127.0.0.1:8080/#eyvan-local-credential=... or token",
        disabled: st.busy,
      })}
      {U.submitBtn(" Unlock dashboard", st.busy, undefined, {
        disabled: st.busy || !st.input.trim(),
        icon: KeyRound,
        busyIcon: LoaderCircle,
        sz: st.busy ? 14 : 15,
      })}
    </form>
  );
}
