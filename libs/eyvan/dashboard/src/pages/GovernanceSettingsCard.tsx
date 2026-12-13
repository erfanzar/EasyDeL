// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";

import type { AuthScope } from "../auth/oidc";
import { useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";

export interface GovernanceSettingsClient {
  listWebhooks?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.WebhookSubscription[]>;
  createWebhook?: (
    input: T.WebhookCreateInput,
    scope?: AuthScope,
    signal?: AbortSignal,
  ) => Promise<T.WebhookSubscription>;
  deleteWebhook?: (webhookId: string, signal?: AbortSignal) => Promise<T.WebhookSubscription>;
  listProjects?: (orgId: string, signal?: AbortSignal) => Promise<T.ProjectRecord[]>;
  registerProject?: (input: T.ProjectRegisterInput, signal?: AbortSignal) => Promise<T.ProjectRecord>;
  listRoleGrants?: (
    options?: { subject?: string; orgId?: string },
    signal?: AbortSignal,
  ) => Promise<T.DurableRoleGrant[]>;
  issueRoleGrant?: (input: T.RoleGrantIssueInput, signal?: AbortSignal) => Promise<T.DurableRoleGrant>;
  revokeRoleGrant?: (input: T.RoleGrantRevokeInput, signal?: AbortSignal) => Promise<void>;
}

const ROLE_CHOICES = [
  "project_viewer",
  "project_submitter",
  "project_operator",
  "project_admin",
  "org_admin",
  "fleet_admin",
] as const;
const grantKeyOf = (g: T.DurableRoleGrant) =>
  `${g.subject}:${g.grant.role}:${g.grant.org_id ?? ""}:${g.grant.project_id ?? ""}`;

type FieldSpec<K extends string> = readonly [K, string, string, string?, string?];
const HOOK_FIELDS: ReadonlyArray<FieldSpec<"url" | "secret" | "entities" | "actions">> = [
  ["url", "Endpoint URL", "Webhook URL", "https://hooks.example.org/eyvan", "url"],
  ["secret", "Signing secret (≥ 16 chars)", "Webhook signing secret", "min 16 characters", "password"],
  ["entities", "Entity types (optional CSV)", "Webhook entity types", "workload, budget"],
  ["actions", "Actions (optional CSV)", "Webhook actions", "workload.failed"],
];
const PROJ_FIELDS: ReadonlyArray<FieldSpec<"id" | "display" | "owner">> = [
  ["id", "New project ID", "New project ID", "e.g. evals"],
  ["display", "Display name", "Project display name", "Evaluations"],
  ["owner", "Owner", "Project owner", "alice"],
];
const PROJECT_COLUMNS = S.cols<T.ProjectRecord>([
  ["id", "Project ID", (p) => p.id, "monospace"],
  ["name", "Display name", (p) => p.display_name || p.id],
  ["owner", "Owner", (p) => p.owner],
  [
    "status",
    "Status",
    (p) => S.badge(p.enabled ? "enabled" : "disabled", p.enabled ? "healthy" : "expired", false, false),
  ],
]);

const renderFields = <O extends Record<string, string>>(
  specs: ReadonlyArray<FieldSpec<Extract<keyof O, string>>>,
  val: O,
  patch: (p: Partial<O>) => void,
  busy: boolean,
) =>
  specs.map(([key, label, aria, ph, type = "text"]) =>
    S.inp(label, val[key], (v) => patch({ [key]: v } as Partial<O>), { type, aria, ph, disabled: busy }),
  );

export function GovernanceSettingsCard({
  client,
  defaultOrg,
  defaultProject,
  onNotify,
}: {
  client: GovernanceSettingsClient;
  defaultOrg: string;
  defaultProject: string;
  onNotify?: (message: string) => void;
}) {
  const [revision, setRevision] = useState(0);
  const [hookForm, patchHook] = S.usePatch({ url: "", secret: "", entities: "", actions: "" });
  const [projForm, patchProj] = S.usePatch({ id: "", display: "", owner: "" });
  const [grantForm, patchGrant] = S.usePatch({
    subject: "",
    role: "project_operator",
    project: defaultProject,
    reason: "",
  });
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [hookAction, projAction, grantAction] = [useAsyncAction(), useAsyncAction(), useAsyncAction()];

  useEffect(() => patchGrant({ project: defaultProject }), [defaultProject, patchGrant]);

  const scope = useMemo(() => ({ orgId: defaultOrg, projectId: defaultProject }), [defaultOrg, defaultProject]);
  const loadWebhooks = useCallback((s: AbortSignal) => client.listWebhooks!(scope, s), [client, scope]);
  const loadProjects = useCallback((s: AbortSignal) => client.listProjects!(defaultOrg, s), [client, defaultOrg]);
  const loadGrants = useCallback(
    (s: AbortSignal) =>
      client.listRoleGrants!({}, s).then((items) =>
        items.filter((g) => g.grant.org_id === null || g.grant.org_id === defaultOrg),
      ),
    [client, defaultOrg],
  );
  const webhooksRes = usePolledResource(client.listWebhooks ? loadWebhooks : undefined, {
    refreshRevision: revision,
    initialData: [],
  });
  const projectsRes = usePolledResource(client.listProjects ? loadProjects : undefined, {
    refreshRevision: revision,
    initialData: [],
  });
  const grantsRes = usePolledResource(client.listRoleGrants ? loadGrants : undefined, {
    refreshRevision: revision,
    initialData: [],
  });
  const [webhooks, projects, grants] = [webhooksRes.data ?? [], projectsRes.data ?? [], grantsRes.data ?? []];

  const onCreateWebhook = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.createWebhook) return;
    const [url, secret] = [hookForm.url.trim(), hookForm.secret.trim()];
    if (!url) return hookAction.setError("Webhook URL is required.");
    if (secret.length < 16) return hookAction.setError("Signing secret must be at least 16 characters.");
    await hookAction.run(async () => {
      const created = await client.createWebhook!(
        { url, secret, entity_types: S.csv(hookForm.entities), actions: S.csv(hookForm.actions) },
        scope,
      );
      webhooksRes.setData((prev) => [created, ...(prev ?? [])]);
      patchHook({ url: "", secret: "", entities: "", actions: "" });
      onNotify?.(`Webhook registered for ${defaultOrg}/${defaultProject}`);
    }, "Unable to register webhook");
  };

  const onDeleteWebhook = useCallback(
    async (id: string) => {
      if (!client.deleteWebhook) return;
      setBusyKey(`wh:${id}`);
      await hookAction.run(async () => {
        await client.deleteWebhook!(id);
        webhooksRes.setData((prev) => (prev ?? []).filter((h) => h.id !== id));
        onNotify?.("Webhook removed");
      }, "Unable to delete webhook");
      setBusyKey(null);
    },
    [client, hookAction, onNotify, webhooksRes],
  );

  const onRegisterProject = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.registerProject) return;
    const [id, owner] = [projForm.id.trim(), projForm.owner.trim()];
    if (!id || !owner) return projAction.setError("Project ID and owner are required.");
    await projAction.run(async () => {
      const created = await client.registerProject!({
        orgId: defaultOrg,
        projectId: id,
        displayName: projForm.display.trim() || id,
        owner,
        enabled: true,
      });
      projectsRes.setData((prev) => [created, ...(prev ?? []).filter((p) => p.id !== created.id)]);
      patchProj({ id: "", display: "", owner: "" });
      onNotify?.(`Project ${defaultOrg}/${created.id} registered`);
    }, "Unable to register project");
  };

  const onIssueGrant = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.issueRoleGrant) return;
    const subject = grantForm.subject.trim();
    if (!subject) return grantAction.setError("Subject is required.");
    const orgId = grantForm.role === "fleet_admin" ? null : defaultOrg;
    const projectId =
      grantForm.role === "fleet_admin" || grantForm.role === "org_admin"
        ? null
        : grantForm.project.trim() || defaultProject;
    await grantAction.run(async () => {
      const issued = await client.issueRoleGrant!({
        subject,
        role: grantForm.role,
        orgId,
        projectId,
        reason: grantForm.reason.trim(),
      });
      const key = grantKeyOf(issued);
      grantsRes.setData((prev) => [issued, ...(prev ?? []).filter((g) => grantKeyOf(g) !== key)]);
      patchGrant({ subject: "", reason: "" });
      onNotify?.(`Granted ${issued.grant.role} to ${issued.subject}`);
    }, "Unable to issue role grant");
  };

  const onRevokeGrant = useCallback(
    async (g: T.DurableRoleGrant) => {
      if (!client.revokeRoleGrant) return;
      const key = grantKeyOf(g);
      setBusyKey(`gr:${key}`);
      await grantAction.run(async () => {
        await client.revokeRoleGrant!({
          subject: g.subject,
          role: g.grant.role,
          orgId: g.grant.org_id ?? "",
          projectId: g.grant.project_id ?? "",
        });
        grantsRes.setData((prev) => (prev ?? []).filter((item) => grantKeyOf(item) !== key));
        onNotify?.(`Revoked ${g.grant.role} from ${g.subject}`);
      }, "Unable to revoke role grant");
      setBusyKey(null);
    },
    [client, grantAction, grantsRes, onNotify],
  );

  const webhookColumns = useMemo(
    () =>
      S.cols<T.WebhookSubscription>([
        ["url", "URL", (h) => h.url, "monospace"],
        [
          "entities",
          "Entity types",
          (h) => (h.entity_types.length ? h.entity_types.join(", ") : <span className="muted">All entities</span>),
        ],
        [
          "actions",
          "Actions",
          (h) => (h.actions.length ? h.actions.join(", ") : <span className="muted">All actions</span>),
        ],
        [
          "delete",
          S.sr("Delete"),
          (h) =>
            client.deleteWebhook &&
            S.uiBtn(Ic.Trash2, "Delete", () => void onDeleteWebhook(h.id), "ghost-sm", {
              disabled: busyKey === `wh:${h.id}`,
              aria: `Delete webhook ${h.url}`,
            }),
          "numeric",
        ],
      ]),
    [busyKey, client.deleteWebhook, onDeleteWebhook],
  );

  const grantColumns = useMemo(
    () =>
      S.cols<T.DurableRoleGrant>([
        ["subject", "Subject", (g) => g.subject, "monospace"],
        ["role", "Role", (g) => S.badge(g.grant.role, undefined, false, false)],
        [
          "scope",
          "Scope",
          (g) =>
            g.grant.org_id
              ? g.grant.project_id
                ? `${g.grant.org_id}/${g.grant.project_id}`
                : `${g.grant.org_id}/*`
              : "global",
          "monospace",
        ],
        ["reason", "Reason", (g) => g.reason || S.DASH],
        [
          "revoke",
          S.sr("Revoke"),
          (g) =>
            client.revokeRoleGrant &&
            S.uiBtn(null, "Revoke", () => void onRevokeGrant(g), "ghost-sm", {
              disabled: busyKey === `gr:${grantKeyOf(g)}`,
              aria: `Revoke ${g.grant.role} from ${g.subject}`,
            }),
          "numeric",
        ],
      ]),
    [busyKey, client.revokeRoleGrant, onRevokeGrant],
  );

  const [hasWebhooks, hasTenancy] = [
    Boolean(client.listWebhooks),
    Boolean(client.listProjects || client.listRoleGrants),
  ];
  if (!hasWebhooks && !hasTenancy) return null;

  return (
    <div className="page-stack">
      {hasWebhooks && (
        <S.RegionPanel
          ariaLabel="Webhook subscriptions"
          icon={S.ico(Ic.Webhook, 16)}
          title="Webhooks"
          subtitle={
            <>
              Signed lifecycle event deliveries for{" "}
              <span className="monospace">
                {defaultOrg}/{defaultProject}
              </span>
            </>
          }
          actions={S.spinBtn(" Refresh", webhooksRes.loading, " Refresh", () => setRevision((v) => v + 1), { sz: 13 })}
        >
          {S.errCard(webhooksRes.errorMessage, "Unable to load webhooks", { wrap: true })}
          {webhooks.length > 0
            ? S.table(webhooks, webhookColumns, (h) => h.id)
            : !webhooksRes.loading &&
              !webhooksRes.errorMessage && (
                <p className="panel-note">No webhook subscriptions configured for this project.</p>
              )}
          {client.createWebhook && (
            <form className="governance-inline-form" onSubmit={(e) => void onCreateWebhook(e)}>
              {S.subhead(Ic.Plus, "Add webhook subscription", 12)}
              {S.formErr(hookAction.error, true)}
              <div className="governance-form-grid">
                {renderFields(HOOK_FIELDS, hookForm, patchHook, hookAction.busy)}
              </div>
              <div className="governance-form-actions">{S.submitBtn("Add webhook", hookAction.busy, "Adding…")}</div>
            </form>
          )}
        </S.RegionPanel>
      )}

      {hasTenancy && (
        <S.RegionPanel
          ariaLabel="Projects and role grants"
          icon={S.ico(Ic.KeyRound, 16)}
          title="Projects & role grants"
          subtitle={
            <>
              Tenancy projects and durable RBAC grants in organization <span className="monospace">{defaultOrg}</span>
            </>
          }
        >
          {client.listProjects && (
            <div className="governance-subblock">
              {S.subhead(Ic.FolderPlus, `Projects (${projects.length})`, 12)}
              {S.formErr(projectsRes.errorMessage, true)}
              {projects.length > 0 && S.table(projects, PROJECT_COLUMNS, (p) => `${p.org_id}/${p.id}`)}
              {client.registerProject && (
                <form className="governance-compact-row" onSubmit={(e) => void onRegisterProject(e)}>
                  {projAction.error && (
                    <div className="form-error governance-row-error" role="alert">
                      {projAction.error}
                    </div>
                  )}
                  {renderFields(PROJ_FIELDS, projForm, patchProj, projAction.busy)}
                  {S.submitBtn("Register project", projAction.busy, "Saving…", "secondary")}
                </form>
              )}
            </div>
          )}

          {client.listRoleGrants && (
            <div className="governance-subblock">
              {S.subhead(Ic.KeyRound, `Durable role grants (${grants.length})`, 12)}
              {S.formErr(grantsRes.errorMessage, true)}
              {grants.length > 0 && S.table(grants, grantColumns, grantKeyOf)}
              {client.issueRoleGrant && (
                <form className="governance-compact-row" onSubmit={(e) => void onIssueGrant(e)}>
                  {grantAction.error && (
                    <div className="form-error governance-row-error" role="alert">
                      {grantAction.error}
                    </div>
                  )}
                  {renderFields(
                    [["subject", "Subject", "Grant subject", "bob"]],
                    grantForm,
                    patchGrant,
                    grantAction.busy,
                  )}
                  {S.sel("Role", grantForm.role, (role) => patchGrant({ role }), ROLE_CHOICES, {
                    aria: "Grant role",
                    disabled: grantAction.busy,
                  })}
                  {renderFields(
                    [
                      ...(grantForm.role !== "fleet_admin" && grantForm.role !== "org_admin"
                        ? ([["project", "Project", "Grant project"]] as const)
                        : []),
                      ["reason", "Reason", "Grant reason", "optional"],
                    ],
                    grantForm,
                    patchGrant,
                    grantAction.busy,
                  )}
                  {S.submitBtn("Grant role", grantAction.busy, "Granting…", "secondary")}
                </form>
              )}
            </div>
          )}
        </S.RegionPanel>
      )}
    </div>
  );
}
