// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, LoaderCircle, LogIn, UserPlus } from "lucide-react";
import { useEffect, type FormEvent, type ReactNode } from "react";

import * as U from "../components/ui";
import { errorMessage } from "../lib/errorDiagnostics";
import { acceptTeamInvite, previewTeamInvite, teamLogin } from "./oidc";

export const ACCEPT_INVITE_PREFIX = "#/accept-invite/";

export function takeInviteTokenFromLocation(): string | undefined {
  const hash = globalThis.location?.hash ?? "";
  if (!hash.startsWith(ACCEPT_INVITE_PREFIX)) return undefined;
  const token = decodeURIComponent(hash.slice(ACCEPT_INVITE_PREFIX.length)).trim();
  globalThis.history?.replaceState(null, "", `${globalThis.location.pathname}${globalThis.location.search}`);
  return token || undefined;
}

export function AuthState(p: {
  icon: ReactNode;
  title: string;
  detail?: string;
  isError?: boolean;
  action?: ReactNode;
}) {
  return (
    <main className="auth-screen">
      <section className="auth-panel" role={p.isError ? "alert" : "status"}>
        <span className="brand-mark">{p.icon}</span>
        <h1>{p.title}</h1>
        {p.detail && <p>{p.detail}</p>}
        {p.action}
      </section>
    </main>
  );
}

export function TeamLoginScreen({ notice, onOidcSignIn }: { notice?: string | null; onOidcSignIn?: () => void }) {
  const [st, patch] = U.usePatch({ email: "", password: "", busy: false, error: notice ?? null });
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    patch({ busy: true, error: null });
    try {
      await teamLogin(st.email.trim(), st.password);
    } catch (failure) {
      patch({ error: errorMessage(failure, "Sign-in failed"), busy: false });
    }
  };
  return (
    <main className="auth-screen">
      <form className="auth-panel team-auth-form" onSubmit={(e) => void submit(e)} aria-label="Sign in">
        <span className="brand-mark">
          <LogIn size={22} />
        </span>
        <h1>Sign in to Eyvan</h1>
        <p>Use your user name (or the email on your invite) and your password.</p>
        <U.FormError error={st.error} />
        {U.inp("User name or email", st.email, (email) => patch({ email }), {
          type: "text",
          autoCapitalize: "none",
          spellCheck: false,
          autoComplete: "username",
          required: true,
          disabled: st.busy,
        })}
        {U.inp("Password", st.password, (password) => patch({ password }), {
          type: "password",
          autoComplete: "current-password",
          required: true,
          disabled: st.busy,
        })}
        {U.pb("Sign in", undefined, {
          type: "submit",
          dis: st.busy || !st.email.trim() || !st.password,
          icon: st.busy ? LoaderCircle : undefined,
          iconCls: st.busy ? "spin" : undefined,
        })}
        {onOidcSignIn && (
          <>
            <p className="muted">or</p>
            {U.btn("Sign in with OIDC", onOidcSignIn, { icon: LogIn, size: 17, dis: st.busy })}
          </>
        )}
      </form>
    </main>
  );
}

export function AcceptInviteScreen({ token, onCancel }: { token: string; onCancel: () => void }) {
  const [st, patch] = U.usePatch({
    invite: null as { email: string; subject: string; expires_at: string } | null,
    loadError: null as string | null,
    displayName: "",
    password: "",
    confirm: "",
    busy: false,
    error: null as string | null,
  });

  useEffect(() => {
    let cancelled = false;
    previewTeamInvite(token)
      .then((invite) => !cancelled && patch({ invite }))
      .catch(
        (failure: unknown) =>
          !cancelled && patch({ loadError: errorMessage(failure, "This invite could not be read") }),
      );
    return () => {
      cancelled = true;
    };
  }, [patch, token]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (st.password !== st.confirm) return;
    patch({ busy: true, error: null });
    try {
      await acceptTeamInvite(token, st.password, st.displayName.trim());
    } catch (failure) {
      patch({ error: errorMessage(failure, "Could not accept the invite"), busy: false });
    }
  };

  if (st.loadError || !st.invite) {
    return (
      <AuthState
        icon={st.loadError ? <AlertTriangle size={22} /> : <LoaderCircle className="spin" size={22} />}
        title={st.loadError ? "This invite cannot be used" : "Reading your invite"}
        detail={st.loadError ? `${st.loadError}. Ask your admin for a new invite link.` : undefined}
        isError={Boolean(st.loadError)}
        action={st.loadError ? U.btn("Go to sign-in", onCancel) : undefined}
      />
    );
  }

  return (
    <main className="auth-screen">
      <form className="auth-panel team-auth-form" onSubmit={(e) => void submit(e)} aria-label="Accept invite">
        <span className="brand-mark">
          <UserPlus size={22} />
        </span>
        <h1>Join Eyvan</h1>
        <p>
          You were invited as <strong>{st.invite.subject}</strong> ({st.invite.email}). Choose a password to finish.
        </p>
        <U.FormError error={st.error} />
        {U.inp("Display name (optional)", st.displayName, (displayName) => patch({ displayName }), {
          disabled: st.busy,
        })}
        {U.inp("Password", st.password, (password) => patch({ password }), {
          type: "password",
          autoComplete: "new-password",
          minLength: 10,
          required: true,
          disabled: st.busy,
        })}
        {U.inp("Confirm password", st.confirm, (confirm) => patch({ confirm }), {
          type: "password",
          autoComplete: "new-password",
          required: true,
          disabled: st.busy,
        })}
        {st.confirm.length > 0 && st.confirm !== st.password && <p className="muted">The passwords do not match.</p>}
        <p className="muted">At least 10 characters.</p>
        {U.pb("Create account", undefined, {
          type: "submit",
          dis: st.busy || st.password.length < 10 || st.password !== st.confirm,
          icon: st.busy ? LoaderCircle : undefined,
          iconCls: st.busy ? "spin" : undefined,
        })}
      </form>
    </main>
  );
}
