// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import { Fragment, useMemo, useState, type FormEvent } from "react";

import { ConfirmDialog } from "../components/ConfirmDialog";
import { ReclaimBadge } from "../components/ReclaimBanner";
import * as S from "../components/ui";
import { percent } from "../lib/format";
import { errorMessageOf, useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { ConnectAgentPanel } from "./ConnectAgentPanel";
import { ROLE_OPTIONS, isProjectRole, roleName } from "./roles";
import { CopyableCode } from "./TerminalCommands";

type BorrowSetting = "" | "allow" | "deny";
type RuleNumKey = (typeof RULE_NUM_FIELDS)[number][0];
type RulesForm = Record<RuleNumKey, string> & { denyAll: boolean; fleets: string; canBorrow: BorrowSetting };

const TIERS: ReadonlyArray<readonly [T.TeamTier, string]> = [
  ["admin", "Admin"],
  ["trusted", "Trusted"],
  ["user", "User"],
];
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

export interface UsersClient {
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
}

export interface InviteClient {
  listTeamInvites: (signal?: AbortSignal) => Promise<T.TeamInvite[]>;
  createTeamInvite: (input: T.TeamInviteInput) => Promise<T.TeamInviteCreated>;
  revokeTeamInvite: (inviteId: string) => Promise<T.TeamInvite>;
}

export interface PersonalTokenClient {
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

/** An empty list, a list still loading and a list that failed to load must not read the same. */
export const listNote = (res: { data: unknown; error: Error | null }, what: string, none: string) =>
  res.data ? none : res.error ? `The ${what} could not be loaded.` : `Loading ${what}…`;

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

/** Runs one account change, then reloads the list it changed. */
function useTeamAction(onChanged: () => void) {
  const op = useAsyncAction();
  const act = async (action: () => Promise<unknown>) => {
    if (await op.run(() => action().then(() => true), "The change was not applied")) onChanged();
  };
  return { op, act };
}

export function UsersPage({
  client,
  users,
  governance,
  emptyText,
  onChanged,
  defaultOrg,
  defaultProject,
}: {
  client: UsersClient;
  users: T.TeamUser[];
  governance: T.GovernanceSummary | null;
  /** What to say in place of the table when there are no rows. */
  emptyText: string;
  onChanged: () => void;
  defaultOrg: string;
  defaultProject: string;
}) {
  const [ui, patchUi] = S.useForm({ editingRules: null as string | null, confirmAdmin: null as string | null });
  const [disabling, setDisabling] = useState<T.TeamUser | null>(null);
  const { op, act } = useTeamAction(onChanged);
  const govBySubject = useMemo(() => new Map((governance?.users ?? []).map((u) => [u.subject, u])), [governance]);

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
            {S.uiBtn(null, u.disabled ? "Enable" : "Disable", () =>
              u.disabled ? void act(() => client.setTeamUserDisabled(u.subject, false)) : setDisabling(u),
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

  return (
    <div className="page-stack">
      {S.errCard(op.error, "Team action failed", { compact: true, onDismiss: op.clearError })}
      {governance && S.statGrid(govStats, "metric-grid metric-grid-four", "Team quota and borrowing summary")}

      {governance && governance.active_reclaims.length > 0 && (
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

      <S.RegionPanel
        ariaLabel="Users"
        title="Users"
        subtitle="Rules limit fleets, hold big jobs for your approval, and set a guarantee. Usage above the guarantee is borrowed and can be reclaimed."
      >
        {users.length === 0 ? (
          <p className="panel-note">{emptyText}</p>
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
      {disabling && (
        <ConfirmDialog
          open
          title={`Disable ${disabling.subject}?`}
          consequence={
            <p>
              {disabling.subject} is signed out everywhere and cannot sign in. All of their API tokens are revoked, and
              enabling the account later does not bring them back.
            </p>
          }
          confirmLabel="Disable user"
          busy={op.busy}
          onConfirm={() =>
            void act(() => client.setTeamUserDisabled(disabling.subject, true)).then(() => setDisabling(null))
          }
          onCancel={() => setDisabling(null)}
        />
      )}
    </div>
  );
}

export function InvitesPanel({
  client,
  defaultOrg,
  defaultProject,
  onNotify,
}: {
  client: InviteClient;
  defaultOrg: string;
  defaultProject: string;
  onNotify?: (message: string) => void;
}) {
  const [inv, patchInv, setInv] = S.useForm({ email: "", subject: "", tier: "user" as T.TeamTier, role: "" });
  const [created, setCreated] = useState<{ url: string; token: string; subject: string } | null>(null);
  const res = S.useQuery((signal) => client.listTeamInvites(signal), [client]);
  const { op, act } = useTeamAction(res.reload);
  const invites = res.data ?? [];

  const submitInvite = async (e: FormEvent) => {
    e.preventDefault();
    setCreated(null);
    const { email, subject, tier, role } = inv;
    const base = { email: email.trim(), subject: (subject.trim() || email.split("@", 1)[0]).toLowerCase() };
    const isAdminTier = !role && tier === "admin";
    const org_id = role === "fleet_admin" || isAdminTier ? null : defaultOrg;
    const project_id = (role ? isProjectRole(role) : !isAdminTier) ? defaultProject : null;
    const payload: T.TeamInviteInput = { ...base, org_id, project_id, ...(role ? { role } : { tier }) };
    const result = await op.run(() => client.createTeamInvite(payload), "Could not create the invite");
    if (!result) return;
    setCreated({ url: result.url, token: result.token, subject: result.invite.subject || base.subject });
    patchInv({ email: "", subject: "" });
    res.reload();
  };

  const isOpenInvite = (i: T.TeamInvite) => !i.revoked && !i.accepted_at && new Date(i.expires_at) > new Date();
  const inviteCols = S.cols<T.TeamInvite>([
    ["email", "Email", (i) => i.email],
    ["user", "User name", (i) => i.subject, "monospace"],
    ["role", "Role", (i) => i.roles.map((g) => roleName(g.role)).join(", ") || "-"],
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
  return (
    <div className="page-stack">
      {S.errCard(op.error ?? res.errorMessage, "Team action failed", {
        compact: true,
        onDismiss: () => {
          op.clearError();
          res.setError(null);
        },
      })}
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
            hint: "Admin manages the plane. Trusted runs jobs freely and can borrow idle TPUs. User stays within their own quota, and can run @eyvan.execute once an admin sets a TPU maximum.",
          })}
          <details className="field">
            <summary>Use a specific role instead</summary>
            {S.fieldSel("Role", inv.role, setInv("role"), ROLE_OPTIONS, {
              aria: "Role",
              cls: "field role-field",
              empty: "Use the tier",
            })}
          </details>
          <div className="form-actions">
            {S.submitBtn("Create invite", op.busy, undefined, {
              icon: Icon.UserPlus,
              disabled: op.busy || !inv.email.trim(),
            })}
          </div>
        </form>
        {created && (
          <div className="invite-handoff-stack">
            <S.CopyOnce label="Invite link - send it privately" value={created.url} />
            <div className="invite-cli-handoff" role="status">
              <div className="invite-cli-meta">
                {S.ico(Icon.Terminal, 13)}
                <span>
                  Command for <strong className="monospace">{created.subject}</strong> to redeem the invite and sign in
                </span>
              </div>
              <CopyableCode
                text={inviteLoginCommand(created.url, created.token)}
                aria="Copy CLI command"
                copiedMessage="Copied CLI login command"
                testId="invite-login-command"
                onNotify={onNotify}
              />
            </div>
          </div>
        )}
      </S.RegionPanel>
      <S.RegionPanel ariaLabel="Invites" title="Invites">
        {tableOrNote(invites, inviteCols, listNote(res, "invites", "No invites."))}
      </S.RegionPanel>
    </div>
  );
}

/** The signed-in person's own API tokens, and the agent configs that mint one. */
export function PersonalTokens({ client }: { client: PersonalTokenClient }) {
  const [name, setName] = useState("");
  const [newToken, setNewToken] = useState<string | null>(null);
  const res = S.useQuery((signal) => client.listTeamTokens(signal), [client]);
  const { op, act } = useTeamAction(res.reload);
  const tokens = res.data ?? [];

  const createToken = async (e: FormEvent) => {
    e.preventDefault();
    setNewToken(null);
    const created = await op.run(() => client.createTeamToken(name.trim(), null), "Could not create the token");
    if (!created) return;
    setNewToken(created.token);
    setName("");
    res.reload();
  };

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

  return (
    <>
      {S.errCard(op.error ?? res.errorMessage, "Token action failed", {
        compact: true,
        onDismiss: () => {
          op.clearError();
          res.setError(null);
        },
      })}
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
          {S.inp("Token name", name, setName, { maxLength: 64 })}
          <div className="form-actions">
            {S.submitBtn("Create token", op.busy, undefined, {
              icon: Icon.KeyRound,
              disabled: op.busy || !name.trim(),
            })}
          </div>
        </form>
        {newToken && <S.CopyOnce label="New token" value={newToken} />}
        {tableOrNote(tokens, tokenCols, listNote(res, "tokens", "No personal tokens."))}
      </S.RegionPanel>
      <ConnectAgentPanel client={client} onMinted={res.reload} />
    </>
  );
}
