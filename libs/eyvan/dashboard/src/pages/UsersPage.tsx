// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import { Fragment, useCallback, useMemo, useState, type FormEvent } from "react";

import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { percent } from "../lib/format";
import { errorMessageOf, useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { ConnectAgentPanel } from "./ConnectAgentPanel";
import { LocalGrants, type LocalGrantClient } from "./LocalGrants";
import { ReservationCalendar, type ReservationClient } from "./ReservationCalendar";

type BorrowSetting = "" | "allow" | "deny";
type RuleNumKey = (typeof RULE_NUM_FIELDS)[number][0];
type RulesForm = Record<RuleNumKey, string> & { denyAll: boolean; fleets: string; canBorrow: BorrowSetting };

const TIERS: ReadonlyArray<readonly [T.TeamTier, string]> = [
  ["admin", "Admin"],
  ["trusted", "Trusted"],
  ["user", "User"],
];
const ROLES = "project_submitter project_operator project_viewer project_admin org_admin fleet_admin"
  .split(" ")
  .map((r) => [r, r.replace("_", " ")] as const);
const USER_HEADERS = ["User", "Email", "Status", "Tier and borrowing", "TPU usage", "Rules", "Created"];
const RULE_NUM_FIELDS = [
  ["approval_tpu_threshold", "Needs approval above (TPU units)", "numeric", "Leave empty to never ask for approval."],
  ["guaranteed_tpu_units", "Guaranteed TPU units", "numeric", "Usage above this is borrowed. Leave empty for none."],
  [
    "max_tpu_units",
    "Max TPU units",
    "numeric",
    "Counts units in use or queued across all projects. Leave empty for no limit.",
  ],
  ["max_cpu_units", "Max CPU units", "decimal", "Leave empty for no limit."],
  ["max_gpu_units", "Max GPU units", "numeric", "Leave empty for no limit."],
] as const;
const BADGE_META: Record<string, readonly [string, "admin" | "borrow" | "own", string]> = {
  admin_deny: ["Borrowing denied", "own", "Fleet admin. Idle capacity borrowing is explicitly denied by rule."],
  admin: [
    "Can borrow",
    "admin",
    "Fleet admin - manages accounts, quotas, and fleets; may borrow idle TPU capacity above guaranteed units.",
  ],
  trusted_deny: [
    "Own quota only",
    "own",
    "Trusted tier, but idle capacity borrowing is explicitly denied by rule; limited to own guaranteed quota.",
  ],
  trusted: [
    "Can borrow",
    "borrow",
    "Trusted tier - may borrow idle TPU capacity above guaranteed units; borrowed jobs get a graceful checkpoint window when reclaimed.",
  ],
  user_allow: [
    "Can borrow",
    "borrow",
    "User tier with an explicit rule allowing idle TPU capacity borrowing above guaranteed units (reclaimable).",
  ],
  user: [
    "Own quota only",
    "own",
    "User tier - limited to own guaranteed TPU quota; cannot borrow idle capacity unless allowed by rule.",
  ],
};

export interface TeamClient {
  localGrants?: LocalGrantClient;
  reservations?: ReservationClient;
  listTeamUsers: (signal?: AbortSignal) => Promise<T.TeamUser[]>;
  setTeamUserDisabled: (subject: string, disabled: boolean) => Promise<T.TeamUser>;
  setTeamUserRules?: (subject: string, rules: Partial<T.TeamUserRules>) => Promise<T.TeamUser>;
  setTeamUserTier?: (
    subject: string,
    tier: T.TeamTier,
    orgId: string | null,
    projectId: string | null,
  ) => Promise<T.TeamUser>;
  getGovernanceSummary?: (signal?: AbortSignal) => Promise<T.GovernanceSummary | null>;
  listTeamInvites: (signal?: AbortSignal) => Promise<T.TeamInvite[]>;
  createTeamInvite: (input: T.TeamInviteInput) => Promise<T.TeamInviteCreated>;
  revokeTeamInvite: (inviteId: string) => Promise<T.TeamInvite>;
  listTeamTokens: (signal?: AbortSignal) => Promise<T.TeamToken[]>;
  createTeamToken: (name: string, expiresInDays: number | null) => Promise<T.TeamTokenCreated>;
  revokeTeamToken: (tokenId: string) => Promise<T.TeamToken>;
}

/** Build a single pasteable CLI onboarding command from an invite response. */
export function inviteLoginCommand(inviteUrl: string, token: string): string {
  let planeUrl = inviteUrl.split("#", 1)[0].replace(/\/+$/, "");
  try {
    const u = new URL(inviteUrl);
    planeUrl = `${u.origin}${u.pathname.replace(/\/+$/, "")}`;
  } catch {
    // keep hash-stripped fallback
  }
  return `eyvan login ${planeUrl} --invite ${token}`;
}

/** What this account may do without asking, as label/value pairs. */
export function rulesFacts(rules: T.TeamUserRules | undefined): Array<readonly [string, string]> {
  if (!rules) return [];
  const facts: Array<readonly [string, string] | false> = [
    rules.max_tpu_units != null && ["Max TPU", String(rules.max_tpu_units)],
    rules.max_cpu_units != null && ["Max CPU", String(rules.max_cpu_units)],
    rules.max_gpu_units != null && ["Max GPU", String(rules.max_gpu_units)],
    rules.allowed_fleets != null && ["Fleets", rules.allowed_fleets.join(", ") || "None"],
    rules.approval_tpu_threshold != null && ["Approval above", `${rules.approval_tpu_threshold} TPU`],
    rules.guaranteed_tpu_units != null && ["Guaranteed", `${rules.guaranteed_tpu_units} TPU`],
    rules.can_borrow != null && ["Borrowing", rules.can_borrow ? "Allowed" : "Denied"],
  ];
  return facts.filter((f): f is readonly [string, string] => Boolean(f));
}

function renderRules(rules: T.TeamUserRules | undefined) {
  const facts = rulesFacts(rules);
  if (!facts.length) return <span className="muted">No rules</span>;
  return (
    <dl className="rules-facts">
      {facts.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function tierBorrowBadge(tier: T.TeamTier | string | undefined, explicit: boolean | null | undefined) {
  if (!tier && explicit == null) return null;
  const k =
    tier === "admin" || tier === "trusted"
      ? explicit === false
        ? `${tier}_deny`
        : tier
      : explicit === true
        ? "user_allow"
        : "user";
  const [label, variant, tooltip] = BADGE_META[k];
  return { label, variant, tooltip };
}

const optionalCount = (value: string, fractional = false): number | null => {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const n = Number(trimmed);
  if (!Number.isFinite(n) || (!fractional && !Number.isInteger(n)) || n < 0 || n > 1_000_000)
    throw new Error(`"${value}" must be a ${fractional ? "number" : "whole number"} of units between 0 and 1,000,000`);
  return n;
};

const when = (v: string | null) => (v ? new Date(v).toLocaleString() : "-");
const tableOrNote = <R extends { id: string }>(rows: R[], columns: S.DataColumn<R>[], empty: string) =>
  rows.length === 0 ? <p className="panel-note">{empty}</p> : S.table(rows, columns, (r) => r.id);

function renderUsageCell(user: T.TeamUser, summary?: T.GovernanceUserSummary) {
  const guar = summary?.guaranteed_tpu_units ?? user.rules?.guaranteed_tpu_units ?? null;
  const maxCap = summary?.max_tpu_units ?? user.rules?.max_tpu_units ?? null;
  if (!summary)
    return (
      <span className="usage-cell-empty muted" data-testid={`usage-${user.subject}`}>
        {guar !== null ? `${guar} TPU guaranteed` : "-"}
      </span>
    );
  const inUse = Math.max(0, summary.in_use_tpu_units);
  const borrowed = Math.max(0, Math.min(summary.borrowed_tpu_units, inUse));
  const own = Math.max(0, inUse - borrowed);
  const scale = Math.max(inUse, guar ?? 0, maxCap ?? 0, 1);
  const ownPct = (own / scale) * 100;
  const bPct = (borrowed / scale) * 100;
  const markPct = guar !== null && guar > 0 && guar < scale ? (guar / scale) * 100 : null;
  const aria = `${user.subject} TPU usage: ${inUse} in use, ${guar !== null ? `${guar} guaranteed` : "no guarantee"}, ${borrowed} borrowed${maxCap !== null ? `, max ${maxCap}` : ""}`;
  return (
    <div className="usage-bar-cell" data-testid={`usage-${user.subject}`}>
      <div className="usage-bar-numbers">
        <span>
          <strong className="monospace">{inUse}</strong>
          <span className="muted">{guar !== null ? ` / ${guar} TPU` : " TPU"}</span>
        </span>
        {borrowed > 0 && <span className="usage-borrowed-tag">+{borrowed} borrowed</span>}
        {maxCap !== null && <span className="usage-cap-hint">Cap {maxCap}</span>}
      </div>
      <div className="usage-bar-track" role="img" aria-label={aria}>
        {own > 0 && <span className="usage-bar-own" style={{ width: `${ownPct}%` }} />}
        {borrowed > 0 && <span className="usage-bar-borrowed" style={{ left: `${ownPct}%`, width: `${bPct}%` }} />}
        {markPct !== null && (
          <span
            className="usage-bar-guarantee-mark"
            style={{ left: `${markPct}%` }}
            title={`Guaranteed quota: ${guar} TPU`}
          />
        )}
      </div>
    </div>
  );
}

function RulesEditor(p: {
  user: T.TeamUser;
  onSave: (r: Partial<T.TeamUserRules>) => Promise<void>;
  onCancel: () => void;
}) {
  const [cur] = useState(p.user.rules);
  const [initBorrow] = useState<boolean | null>(() => p.user.rules?.can_borrow ?? p.user.can_borrow ?? null);
  const [form, setForm] = useState<RulesForm>(() => ({
    denyAll: cur?.allowed_fleets?.length === 0,
    fleets: cur?.allowed_fleets?.join(", ") ?? "",
    canBorrow: (initBorrow === true ? "allow" : initBorrow === false ? "deny" : "") as BorrowSetting,
    ...(Object.fromEntries(RULE_NUM_FIELDS.map(([k]) => [k, cur?.[k]?.toString() ?? ""])) as Record<
      RuleNumKey,
      string
    >),
  }));
  const saveOp = useAsyncAction();
  const patch = <K extends keyof RulesForm>(k: K, v: RulesForm[K]) => setForm((prev) => ({ ...prev, [k]: v }));

  const save = async (event: FormEvent) => {
    event.preventDefault();
    saveOp.clearError();
    const rules: Partial<T.TeamUserRules> = {};
    try {
      const prev = cur?.allowed_fleets ?? null;
      if (form.denyAll !== (prev?.length === 0) || form.fleets !== (prev?.join(", ") ?? "")) {
        const names = [...new Set(S.csv(form.fleets))];
        const next = form.denyAll ? [] : names.length ? names : null;
        const prevSet = prev ? new Set(prev) : null;
        if (next !== prev && !(next && prevSet && next.length === prevSet.size && next.every((n) => prevSet.has(n))))
          rules.allowed_fleets = next;
      }
      for (const [key] of RULE_NUM_FIELDS) {
        const value = optionalCount(form[key], key === "max_cpu_units");
        if (value !== (cur?.[key] ?? null)) rules[key] = value;
      }
      const nextBorrow = form.canBorrow === "allow" ? true : form.canBorrow === "deny" ? false : null;
      if (nextBorrow !== initBorrow) rules.can_borrow = nextBorrow;
    } catch (failure) {
      return saveOp.setError(errorMessageOf(failure, "Check the numbers"));
    }
    if (!Object.keys(rules).length) return p.onCancel();
    await saveOp.run(() => p.onSave(rules), "Could not save rules");
  };

  const numField = ([key, label, inputMode, hint]: (typeof RULE_NUM_FIELDS)[number]) =>
    S.inp(label, form[key], (v) => patch(key, v), { inputMode, hint });

  return (
    <form className="form-stack" aria-label={`Rules for ${p.user.subject}`} onSubmit={(e) => void save(e)}>
      {S.inp("Allowed fleets", form.fleets, (v) => patch("fleets", v), {
        disabled: form.denyAll,
        hint: "Comma separated. Leave empty to allow any fleet.",
      })}
      {S.check("Deny all fleets", form.denyAll, (v) => patch("denyAll", v))}
      {RULE_NUM_FIELDS.slice(0, 2).map(numField)}
      {S.fieldSel(
        "Can borrow idle capacity",
        form.canBorrow,
        (v) => patch("canBorrow", v as BorrowSetting),
        [
          ["allow", "Allow"],
          ["deny", "Deny"],
        ],
        { empty: "Default by tier", hint: "Defaults to Allow for Admin and Trusted, and own quota only for User." },
      )}
      {RULE_NUM_FIELDS.slice(2).map(numField)}
      <S.FormError error={saveOp.error} />
      <div className="form-actions">
        {S.submitBtn("Save rules", saveOp.busy)}
        {S.uiBtn(null, "Cancel", p.onCancel)}
      </div>
    </form>
  );
}

export function UsersPage({
  client,
  canAdminister,
  defaultOrg,
  defaultProject,
  onNotify,
}: {
  client: TeamClient;
  canAdminister: boolean;
  defaultOrg: string;
  defaultProject: string;
  onNotify?: (message: string) => void;
}) {
  const [inv, patchInv, setInv] = S.useForm({ email: "", subject: "", tier: "user" as T.TeamTier, role: "" });
  const [ui, patchUi, setUi] = S.useForm({
    createdInvite: null as { url: string; token: string; subject: string } | null,
    editingRules: null as string | null,
    confirmAdmin: null as string | null,
    tokenName: "",
    newToken: null as string | null,
  });
  const [copiedId, copy] = S.useCopied(onNotify, 2000);
  const op = useAsyncAction();

  const team = S.useQuery(
    async (signal) => {
      const [tokens, users, invites, governance] = await Promise.all([
        client.listTeamTokens(signal),
        canAdminister ? client.listTeamUsers(signal) : ([] as T.TeamUser[]),
        canAdminister ? client.listTeamInvites(signal) : ([] as T.TeamInvite[]),
        canAdminister && typeof client.getGovernanceSummary === "function"
          ? client.getGovernanceSummary(signal).catch(() => null)
          : null,
      ]);
      return { tokens, users, invites, governance };
    },
    [canAdminister, client],
  );
  const { users = [], invites = [], tokens = [], governance = null } = team.data ?? {};
  const govBySubject = useMemo(() => new Map((governance?.users ?? []).map((u) => [u.subject, u])), [governance]);

  const act = useCallback(
    async (action: () => Promise<unknown>) => {
      team.setError(null);
      if (await op.run(() => action().then(() => true), "The change was not applied")) team.reload();
    },
    [op, team],
  );

  const submitInvite = async (e: FormEvent) => {
    e.preventDefault();
    team.setError(null);
    patchUi({ createdInvite: null });
    const { email, subject, tier, role } = inv;
    const base = { email: email.trim(), subject: (subject.trim() || email.split("@", 1)[0]).toLowerCase() };
    const isAdminTier = !role && tier === "admin";
    const org_id = role === "fleet_admin" || isAdminTier ? null : defaultOrg;
    const project_id = role
      ? role.startsWith("project_")
        ? defaultProject
        : null
      : isAdminTier
        ? null
        : defaultProject;
    const payload: T.TeamInviteInput = { ...base, org_id, project_id, ...(role ? { role } : { tier }) };
    const created = await op.run(() => client.createTeamInvite(payload), "Could not create the invite");
    if (!created) return;
    patchUi({
      createdInvite: { url: created.url, token: created.token, subject: created.invite.subject || base.subject },
    });
    patchInv({ email: "", subject: "" });
    team.reload();
  };

  const createToken = async (e: FormEvent) => {
    e.preventDefault();
    team.setError(null);
    patchUi({ newToken: null });
    const created = await op.run(() => client.createTeamToken(ui.tokenName.trim(), null), "Could not create the token");
    if (!created) return;
    patchUi({ newToken: created.token, tokenName: "" });
    team.reload();
  };

  const govStats = useMemo<S.StatRow[]>(() => {
    if (!governance) return [];
    const {
      enabled,
      total_guaranteed_tpu_units: guar,
      total_in_use_tpu_units: used,
      total_borrowed_tpu_units: bor,
      active_reclaims: rec,
    } = governance;
    const n = governance.users.filter((u) => (u.guaranteed_tpu_units ?? 0) > 0).length;
    return [
      [
        "Guaranteed TPUs",
        guar.toLocaleString(),
        enabled ? `reserved across ${n} member${n === 1 ? "" : "s"}` : "governance enforcement disabled",
        "accent",
      ],
      [
        "In use",
        used.toLocaleString(),
        guar > 0 ? `${percent(used, guar)}% of guaranteed pool` : "active TPU units across team",
        "positive",
      ],
      [
        "Currently borrowed",
        bor.toLocaleString(),
        bor > 0 ? "idle capacity used above member guarantees" : "all active usage within member guarantees",
        bor > 0 ? "warning" : "neutral",
        bor > 0 ? "reclaimable" : undefined,
      ],
      [
        "Active reclaims",
        rec.length.toLocaleString(),
        rec.length > 0 ? "graceful checkpoint countdowns running" : "no active reclaims",
        rec.length > 0 ? "warning" : "neutral",
      ],
    ];
  }, [governance]);

  const isOpenInvite = (i: T.TeamInvite) => !i.revoked && !i.accepted_at && new Date(i.expires_at) > new Date();
  const inviteCols = S.cols<T.TeamInvite>([
    ["email", "Email", (i) => i.email],
    ["user", "User", (i) => i.subject, "monospace"],
    ["role", "Role", (i) => i.roles.map((g) => g.role).join(", ") || "-"],
    [
      "state",
      "State",
      (i) =>
        i.accepted_at
          ? "Accepted"
          : i.revoked
            ? "Revoked"
            : isOpenInvite(i)
              ? `Open until ${when(i.expires_at)}`
              : "Expired",
    ],
    [
      "actions",
      S.sr("Actions"),
      (i) => isOpenInvite(i) && S.uiBtn(null, "Revoke", () => void act(() => client.revokeTeamInvite(i.id))),
    ],
  ]);
  const tokenCols = S.cols<T.TeamToken>([
    ["name", "Name", (t) => t.name],
    ["prefix", "Starts with", (t) => `${t.prefix}…`, "monospace"],
    ["lastUsed", "Last used", (t) => when(t.last_used_at)],
    ["state", "State", (t) => (t.revoked_at ? "Revoked" : "Active")],
    [
      "actions",
      S.sr("Actions"),
      (t) => !t.revoked_at && S.uiBtn(null, "Revoke", () => void act(() => client.revokeTeamToken(t.id))),
    ],
  ]);

  const loginCmd = ui.createdInvite ? inviteLoginCommand(ui.createdInvite.url, ui.createdInvite.token) : null;
  const setUserTier = (subj: string, next: T.TeamTier) =>
    void act(() => client.setTeamUserTier!(subj, next, defaultOrg, defaultProject));

  const renderUserRow = (u: T.TeamUser) => {
    const gov = govBySubject.get(u.subject);
    const badge = tierBorrowBadge(u.tier ?? gov?.tier, u.rules?.can_borrow ?? u.can_borrow ?? gov?.can_borrow ?? null);
    return (
      <Fragment key={u.subject}>
        <tr>
          <td data-label={USER_HEADERS[0]} className="monospace">
            {u.subject}
          </td>
          <td data-label={USER_HEADERS[1]}>{u.email}</td>
          <td data-label={USER_HEADERS[2]}>{u.disabled ? "Disabled" : "Active"}</td>
          <td data-label={USER_HEADERS[3]}>
            <div className="tier-cell">
              {client.setTeamUserTier && u.tier ? (
                <select
                  aria-label={`Tier for ${u.subject}`}
                  value={u.tier}
                  onChange={(e) => {
                    const next = e.target.value as T.TeamTier;
                    if (next === "admin") return patchUi({ confirmAdmin: u.subject });
                    patchUi({ confirmAdmin: null });
                    setUserTier(u.subject, next);
                  }}
                >
                  {TIERS.map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
              ) : (u.tier ?? gov?.tier) ? (
                <span className="tier-label">
                  {TIERS.find(([id]) => id === (u.tier ?? gov?.tier))?.[1] ?? u.tier ?? gov?.tier}
                </span>
              ) : !badge ? (
                "-"
              ) : null}
              {badge && (
                <span
                  className={`tier-borrow-badge tier-borrow-${badge.variant}`}
                  title={badge.tooltip}
                  data-testid={`tier-badge-${u.subject}`}
                >
                  {badge.label}
                </span>
              )}
            </div>
          </td>
          <td data-label={USER_HEADERS[4]}>{renderUsageCell(u, gov)}</td>
          <td data-label={USER_HEADERS[5]} data-testid={`rules-${u.subject}`}>
            {renderRules(u.rules)}
          </td>
          <td data-label={USER_HEADERS[6]}>{when(u.created_at)}</td>
          <td>
            {client.setTeamUserRules && (
              <>
                {S.uiBtn(null, "Rules", () =>
                  patchUi({ editingRules: ui.editingRules === u.subject ? null : u.subject }),
                )}{" "}
              </>
            )}
            {S.uiBtn(
              null,
              u.disabled ? "Enable" : "Disable",
              () => void act(() => client.setTeamUserDisabled(u.subject, !u.disabled)),
            )}
          </td>
        </tr>
        {ui.confirmAdmin === u.subject && (
          <tr>
            <td colSpan={8}>
              <div className="panel-note" role="alertdialog" aria-label={`Confirm admin for ${u.subject}`}>
                Make {u.subject} a fleet admin? They will be able to manage everyone and every fleet.{" "}
                {S.uiBtn(
                  null,
                  "Confirm",
                  () => {
                    patchUi({ confirmAdmin: null });
                    setUserTier(u.subject, "admin");
                  },
                  "primary",
                )}{" "}
                {S.uiBtn(null, "Cancel", () => patchUi({ confirmAdmin: null }))}
              </div>
            </td>
          </tr>
        )}
        {ui.editingRules === u.subject && client.setTeamUserRules && (
          <tr>
            <td colSpan={8}>
              <RulesEditor
                user={u}
                onCancel={() => patchUi({ editingRules: null })}
                onSave={(r) =>
                  act(async () => {
                    await client.setTeamUserRules!(u.subject, r);
                    patchUi({ editingRules: null });
                  })
                }
              />
            </td>
          </tr>
        )}
      </Fragment>
    );
  };

  const copiedCli = copiedId === "invite-cli";

  return (
    <div className="page-stack">
      {S.errCard(op.error ?? team.errorMessage, "Team action failed", {
        compact: true,
        onDismiss: () => {
          op.clearError();
          team.setError(null);
        },
      })}

      {canAdminister &&
        governance &&
        S.statGrid(govStats, "metric-grid metric-grid-four", "Team quota and borrowing summary")}

      {canAdminister && governance && governance.active_reclaims.length > 0 && (
        <S.RegionPanel
          ariaLabel="Active team reclaims"
          title="Active reclaims"
          subtitle="Borrowed workloads currently finishing checkpoints before returning guaranteed capacity"
        >
          <div className="reclaim-strip-list">
            {governance.active_reclaims.map((it) => (
              <div className="reclaim-strip-row" key={it.workload_id}>
                <div className="reclaim-strip-identity">
                  <strong className="monospace">{it.workload_id}</strong>
                  <small className="reclaim-strip-meta">
                    <span>
                      Owner <span className="monospace">{it.owner}</span>
                    </span>
                    {it.requested_by && (
                      <span>
                        Requested by <span className="monospace">{it.requested_by}</span>
                      </span>
                    )}
                  </small>
                </div>
                {it.deadline_at ? (
                  <ReclaimBadge
                    deadlineAt={it.deadline_at}
                    requestedBy={it.requested_by}
                    policy={it.policy}
                    showPolicy
                  />
                ) : (
                  <span className="muted monospace">{it.state}</span>
                )}
              </div>
            ))}
          </div>
        </S.RegionPanel>
      )}

      {canAdminister && (
        <S.RegionPanel
          ariaLabel="Invite a user"
          title="Invite a user"
          subtitle={`They open the link, choose a password and are signed in. Project roles apply to ${defaultOrg}/${defaultProject}.`}
        >
          <form className="form-stack panel-form" onSubmit={(e) => void submitInvite(e)}>
            {S.inp("Email", inv.email, setInv("email"), { type: "email", required: true })}
            {S.inp("User name (optional)", inv.subject, setInv("subject"), { ph: "From the email when empty" })}
            {S.fieldSel("Tier", inv.tier, (v) => setInv("tier")(v as T.TeamTier), TIERS, {
              aria: "Tier",
              disabled: Boolean(inv.role),
              hint: "Admin manages the plane; Trusted runs jobs freely and can borrow idle TPUs; User stays within own quota and runs @eyvan.execute once an admin sets a TPU max.",
            })}
            <details className="field">
              <summary>Advanced: custom role</summary>
              {S.fieldSel("Role", inv.role, setInv("role"), ROLES, { aria: "Role", empty: "Use the tier" })}
            </details>
            <div className="form-actions">
              {S.submitBtn(" Create invite", op.busy, undefined, {
                icon: Icon.UserPlus,
                disabled: op.busy || !inv.email.trim(),
              })}
            </div>
          </form>
          {ui.createdInvite && (
            <div className="invite-handoff-stack">
              <S.CopyOnce label="Invite link - send it privately" value={ui.createdInvite.url} />
              {loginCmd && (
                <div className="invite-cli-handoff" role="status">
                  <div className="invite-cli-meta">
                    {S.ico(Icon.Terminal, 13)}
                    <span>
                      Command for <strong className="monospace">{ui.createdInvite.subject}</strong> to redeem the invite
                      and sign in
                    </span>
                  </div>
                  <span className="storage-copy-value">
                    <code className="monospace" data-testid="invite-login-command">
                      {loginCmd}
                    </code>
                    {S.uiBtn(
                      copiedCli ? Icon.Check : Icon.Copy,
                      null,
                      () => copy("invite-cli", loginCmd, "Copied CLI login command"),
                      "icon-sm",
                      { aria: "Copy CLI command", title: copiedCli ? "Copied" : "Copy", cls: "storage-copy-btn" },
                    )}
                  </span>
                </div>
              )}
            </div>
          )}
        </S.RegionPanel>
      )}

      {canAdminister && (
        <S.RegionPanel
          ariaLabel="Users"
          title="Users"
          subtitle="Disabling an account signs it out everywhere and revokes its tokens. Rules limit fleets, hold big jobs for your approval, and set a guarantee; usage above it is borrowed and can be reclaimed."
        >
          {users.length === 0 ? (
            <p className="panel-note">No accounts yet. Invite someone above.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table responsive-table">
                <thead>
                  <tr>
                    {USER_HEADERS.map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                    <th aria-label="Actions" />
                  </tr>
                </thead>
                <tbody>{users.map(renderUserRow)}</tbody>
              </table>
            </div>
          )}
        </S.RegionPanel>
      )}

      {canAdminister && client.localGrants && (
        <LocalGrants
          key={JSON.stringify([defaultOrg, defaultProject])}
          api={client.localGrants}
          users={users}
          org={defaultOrg}
          project={defaultProject}
        />
      )}

      {canAdminister && client.reservations && (
        <ReservationCalendar
          key={JSON.stringify(["reservations", defaultOrg, defaultProject])}
          api={client.reservations}
          org={defaultOrg}
          project={defaultProject}
        />
      )}

      {canAdminister && (
        <S.RegionPanel ariaLabel="Invites" title="Invites">
          {tableOrNote(invites, inviteCols, "No invites.")}
        </S.RegionPanel>
      )}

      <S.RegionPanel
        ariaLabel="My API tokens"
        title="My API tokens"
        subtitle={
          <>
            For scripts and CI: set <span className="monospace">EYVAN_TOKEN</span>. On your own machine,{" "}
            <span className="monospace">eyvan login</span> creates one for you.
          </>
        }
      >
        <form className="form-stack panel-form" onSubmit={(e) => void createToken(e)}>
          {S.inp("Token name", ui.tokenName, setUi("tokenName"), { maxLength: 64 })}
          <div className="form-actions">
            {S.submitBtn(" Create token", op.busy, undefined, {
              icon: Icon.KeyRound,
              disabled: op.busy || !ui.tokenName.trim(),
            })}
          </div>
        </form>
        {ui.newToken && <S.CopyOnce label="New token" value={ui.newToken} />}
        {tableOrNote(tokens, tokenCols, "No personal tokens.")}
      </S.RegionPanel>

      <ConnectAgentPanel client={client} onMinted={team.reload} />
    </div>
  );
}
