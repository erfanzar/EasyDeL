// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";

import type { AuthScope } from "../auth/oidc";
import { ConfirmDialog } from "../components/ConfirmDialog";
import * as S from "../components/ui";
import { eventLabel } from "../lib/status";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { DEFAULT_ROLE, ROLE_OPTIONS, isProjectRole, roleName } from "./roles";
import { WEBHOOK_EVENT_GROUPS, isListedEvent } from "./webhookEvents";

export interface GovernanceSettingsClient {
  listWebhooks?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.WebhookSubscription[]>;
  createWebhook?: (
    input: T.WebhookCreateInput,
    scope?: AuthScope,
    signal?: AbortSignal,
  ) => Promise<T.WebhookSubscription>;
  deleteWebhook?: (webhookId: string, signal?: AbortSignal) => Promise<T.WebhookSubscription>;
  testWebhook?: (webhookId: string, signal?: AbortSignal) => Promise<T.WebhookTestResult>;
  listProjects?: (orgId: string, signal?: AbortSignal) => Promise<T.ProjectRecord[]>;
  registerProject?: (input: T.ProjectRegisterInput, signal?: AbortSignal) => Promise<T.ProjectRecord>;
  listRoleGrants?: (
    options?: { subject?: string; orgId?: string },
    signal?: AbortSignal,
  ) => Promise<T.DurableRoleGrant[]>;
  issueRoleGrant?: (input: T.RoleGrantIssueInput, signal?: AbortSignal) => Promise<T.DurableRoleGrant>;
  revokeRoleGrant?: (input: T.RoleGrantRevokeInput, signal?: AbortSignal) => Promise<void>;
}

interface GovernanceProps {
  client: GovernanceSettingsClient;
  defaultOrg: string;
  defaultProject: string;
  onNotify?: (message: string) => void;
}

const grantKeyOf = (g: T.DurableRoleGrant) =>
  `${g.subject}:${g.grant.role}:${g.grant.org_id ?? ""}:${g.grant.project_id ?? ""}`;
const grantScope = ({ grant: { org_id, project_id } }: T.DurableRoleGrant) =>
  org_id ? (project_id ? `${org_id}/${project_id}` : `${org_id}/*`) : "global";
const grantPlace = ({ grant: { org_id, project_id } }: T.DurableRoleGrant) =>
  org_id ? (project_id ? `project ${org_id}/${project_id}` : `every project in ${org_id}`) : "the whole fleet";

/** A name this page does not list may still be a real event, so it is shown exactly as saved. */
const eventName = (name: string) =>
  isListedEvent(name) ? (
    <span key={name} title={name}>
      {eventLabel(name)}
    </span>
  ) : (
    <code key={name} className="monospace">
      {name}
    </code>
  );

const PROJECT_COLUMNS = S.cols<T.ProjectRecord>([
  ["id", "Project ID", (p) => p.id, "monospace"],
  ["name", "Display name", (p) => p.display_name || p.id],
  ["owner", "Owner", (p) => p.owner],
  ["status", "Status", (p) => (p.enabled ? "Enabled" : "Disabled")],
]);

/** The plane reports only a short failure name, never the receiver's reply. */
function testProblem(error: string | null): string {
  const status = /HTTP (\d+)/.exec(error ?? "")?.[1];
  if (status) return `The address answered with HTTP ${status}.`;
  if (error === "TimeoutError") return "The address did not answer in time.";
  if (error === "ConnectError") return "Eyvan could not connect to the address.";
  if (error === "WebhookTargetRefused") return "Eyvan does not send to this address. It may be private or not resolve.";
  return "The event could not be sent.";
}

export function WebhookSettings({ client, defaultOrg, defaultProject, onNotify }: GovernanceProps) {
  const [form, patch] = S.useForm({ url: "", secret: "", all: true, events: [] as string[] });
  const [removing, setRemoving] = useState<T.WebhookSubscription | null>(null);
  const [tested, setTested] = useState<{ url: string; problem: string | null } | null>(null);
  const action = useAsyncAction();
  const scope = { orgId: defaultOrg, projectId: defaultProject };
  const res = S.useQuery((s) => client.listWebhooks!(scope, s), [client, defaultOrg, defaultProject], {
    enabled: Boolean(client.listWebhooks),
  });
  const webhooks = res.data ?? [];
  const otherNames = [...new Set(webhooks.flatMap((h) => h.actions))].filter((name) => !isListedEvent(name));
  const groups = otherNames.length
    ? [...WEBHOOK_EVENT_GROUPS, ["Other names already saved", otherNames] as const]
    : WEBHOOK_EVENT_GROUPS;

  const create = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.createWebhook) return;
    const url = form.url.trim();
    const secret = form.secret.trim();
    if (!url) return action.setError("Webhook URL is required.");
    if (secret.length < 16) return action.setError("Signing secret must be at least 16 characters.");
    if (!form.all && !form.events.length) return action.setError("Choose at least one event, or choose all events.");
    await action.run(async () => {
      // The plane requires the entity type and the action to match, so a second filter could only hide events.
      const input = { url, secret, entity_types: [], actions: form.all ? [] : form.events };
      const created = await client.createWebhook!(input, scope);
      res.setData((prev) => [created, ...(prev ?? [])]);
      patch({ url: "", secret: "", all: true, events: [] });
      onNotify?.(`Webhook registered for ${defaultOrg}/${defaultProject}`);
    }, "Unable to register webhook");
  };

  const remove = async (hook: T.WebhookSubscription) => {
    await action.run(async () => {
      await client.deleteWebhook!(hook.id);
      res.setData((prev) => (prev ?? []).filter((h) => h.id !== hook.id));
      onNotify?.("Webhook removed");
    }, "Unable to delete webhook");
    setRemoving(null);
  };

  const sendTest = async (hook: T.WebhookSubscription) => {
    setTested(null);
    await action.run(async () => {
      const { delivered, error } = await client.testWebhook!(hook.id);
      setTested({ url: hook.url, problem: delivered ? null : testProblem(error) });
    }, "Unable to send a test event");
  };

  const columns = S.cols<T.WebhookSubscription>([
    ["url", "URL", (h) => h.url, "monospace"],
    [
      "events",
      "Events",
      (h) => (
        <span className="webhook-event-names">
          {h.actions.length ? h.actions.map(eventName) : <span className="muted">All events</span>}
          {h.entity_types.length > 0 && <span className="muted">Only for {h.entity_types.join(", ")}</span>}
        </span>
      ),
    ],
    ["status", "Status", (h) => (h.enabled === false ? "Paused after failures" : "Active")],
    client.testWebhook && [
      "test",
      S.sr("Test"),
      (h) =>
        S.uiBtn(Ic.Send, "Send test event", () => void sendTest(h), "ghost-sm", {
          disabled: action.busy,
          aria: `Send test event to ${h.url}`,
        }),
      "numeric",
    ],
    client.deleteWebhook && [
      "delete",
      S.sr("Delete"),
      (h) =>
        S.uiBtn(Ic.Trash2, "Delete", () => setRemoving(h), "ghost-sm", {
          disabled: action.busy,
          aria: `Delete webhook ${h.url}`,
        }),
      "numeric",
    ],
  ]);

  return (
    <S.RegionPanel
      ariaLabel="Webhook subscriptions"
      icon={S.ico(Ic.Webhook, 16)}
      title="Webhooks"
      subtitle={`Eyvan sends signed events from ${defaultOrg}/${defaultProject} to these addresses.`}
      actions={S.spinBtn("Refresh", res.loading, "Refresh", res.reload, { sz: 13 })}
    >
      {S.errCard(res.errorMessage, "Unable to load webhooks", { wrap: true })}
      <S.FormError error={action.error} pad />
      {tested && (
        <p className="panel-note" role="status">
          {tested.problem === null ? "Test event delivered to " : "Test event failed for "}
          <span className="monospace">{tested.url}</span>. {tested.problem}
        </p>
      )}
      {webhooks.length > 0
        ? S.tbl(webhooks, columns, (h) => h.id, { cls: "settings-table" })
        : !res.loading && !res.errorMessage && <p className="panel-note">No webhooks for this project yet.</p>}
      {client.createWebhook && (
        <form className="governance-inline-form form-stack" onSubmit={(e) => void create(e)}>
          {S.subhead(Ic.Plus, "Add webhook", 12)}
          {S.inp("Endpoint URL", form.url, (url) => patch({ url }), {
            type: "url",
            aria: "Webhook URL",
            ph: "https://hooks.example.org/eyvan",
            disabled: action.busy,
          })}
          {S.inp("Signing secret", form.secret, (secret) => patch({ secret }), {
            type: "password",
            aria: "Webhook signing secret",
            ph: "At least 16 characters",
            autoComplete: "new-password",
            disabled: action.busy,
          })}
          <fieldset className="webhook-events" disabled={action.busy}>
            <legend>Events</legend>
            {S.check("All events, including ones added later", form.all, (all) => patch({ all }))}
            {!form.all &&
              groups.map(([title, events]) => (
                <div key={title} role="group" aria-label={title} className="webhook-event-group">
                  <strong>{title}</strong>
                  <div className="webhook-event-grid">
                    {events.map((name) => (
                      <label key={name} className="collab-checkbox-field">
                        <input
                          type="checkbox"
                          checked={form.events.includes(name)}
                          onChange={() => patch((f) => ({ events: S.toggleList(f.events, name) }))}
                        />
                        {eventName(name)}
                      </label>
                    ))}
                  </div>
                </div>
              ))}
          </fieldset>
          <div className="form-actions">{S.submitBtn("Add webhook", action.busy, "Adding…")}</div>
        </form>
      )}
      {removing && (
        <ConfirmDialog
          open
          title="Delete this webhook?"
          consequence={
            <p>
              <span className="monospace">{removing.url}</span> stops receiving events right away. The webhook and its
              signing secret are deleted. To start again, add it as a new webhook.
            </p>
          }
          confirmLabel="Delete webhook"
          busy={action.busy}
          onConfirm={() => void remove(removing)}
          onCancel={() => setRemoving(null)}
        />
      )}
    </S.RegionPanel>
  );
}

export function ProjectAccessSettings({ client, defaultOrg, defaultProject, onNotify }: GovernanceProps) {
  const [projForm, patchProj] = S.useForm({ id: "", display: "", owner: "" });
  const [grantForm, patchGrant] = S.useForm({ subject: "", role: DEFAULT_ROLE, project: defaultProject, reason: "" });
  const [revoking, setRevoking] = useState<T.DurableRoleGrant | null>(null);
  const projAction = useAsyncAction();
  const grantAction = useAsyncAction();

  useEffect(() => patchGrant({ project: defaultProject }), [defaultProject, patchGrant]);

  const projectsRes = S.useQuery((s) => client.listProjects!(defaultOrg, s), [client, defaultOrg], {
    enabled: Boolean(client.listProjects),
  });
  const grantsRes = S.useQuery(
    (s) =>
      client.listRoleGrants!({}, s).then((items) =>
        items.filter((g) => g.grant.org_id === null || g.grant.org_id === defaultOrg),
      ),
    [client, defaultOrg],
    { enabled: Boolean(client.listRoleGrants) },
  );
  const projects = projectsRes.data ?? [];
  const grants = grantsRes.data ?? [];

  const registerProject = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.registerProject) return;
    const id = projForm.id.trim();
    const owner = projForm.owner.trim();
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

  const issueGrant = async (e: FormEvent) => {
    e.preventDefault();
    if (!client.issueRoleGrant) return;
    const subject = grantForm.subject.trim();
    if (!subject) return grantAction.setError("Enter the user name to grant this role to.");
    const { role } = grantForm;
    await grantAction.run(async () => {
      const issued = await client.issueRoleGrant!({
        subject,
        role,
        orgId: role === "fleet_admin" ? null : defaultOrg,
        projectId: isProjectRole(role) ? grantForm.project.trim() || defaultProject : null,
        reason: grantForm.reason.trim(),
      });
      const key = grantKeyOf(issued);
      grantsRes.setData((prev) => [issued, ...(prev ?? []).filter((g) => grantKeyOf(g) !== key)]);
      patchGrant({ subject: "", role: DEFAULT_ROLE, reason: "" });
      onNotify?.(`Granted ${roleName(issued.grant.role)} to ${issued.subject}`);
    }, "Unable to issue role grant");
  };

  const revokeGrant = async (g: T.DurableRoleGrant) => {
    const key = grantKeyOf(g);
    await grantAction.run(async () => {
      await client.revokeRoleGrant!({
        subject: g.subject,
        role: g.grant.role,
        orgId: g.grant.org_id ?? "",
        projectId: g.grant.project_id ?? "",
      });
      grantsRes.setData((prev) => (prev ?? []).filter((item) => grantKeyOf(item) !== key));
      onNotify?.(`Revoked ${roleName(g.grant.role)} from ${g.subject}`);
    }, "Unable to revoke role grant");
    setRevoking(null);
  };

  const grantColumns = S.cols<T.DurableRoleGrant>([
    ["subject", "User", (g) => g.subject, "monospace"],
    ["role", "Role", (g) => <span title={g.grant.role}>{roleName(g.grant.role)}</span>],
    ["scope", "Scope", grantScope, "monospace"],
    ["reason", "Reason", (g) => g.reason || S.DASH],
    client.revokeRoleGrant && [
      "revoke",
      S.sr("Revoke"),
      (g) =>
        S.uiBtn(null, "Revoke", () => setRevoking(g), "ghost-sm", {
          disabled: grantAction.busy,
          aria: `Revoke ${roleName(g.grant.role)} from ${g.subject}`,
        }),
      "numeric",
    ],
  ]);
  const projectField = { aria: "Grant project", disabled: grantAction.busy };

  return (
    <S.RegionPanel
      ariaLabel="Projects and role grants"
      icon={S.ico(Ic.KeyRound, 16)}
      title="Projects and access"
      subtitle={`Projects in ${defaultOrg}, and who may work in them. Roles stay until you revoke them.`}
    >
      {client.listProjects && (
        <div className="governance-subblock">
          {S.subhead(Ic.FolderPlus, `Projects (${projects.length})`, 12)}
          <S.FormError error={projectsRes.errorMessage} pad />
          {projects.length > 0 &&
            S.tbl(projects, PROJECT_COLUMNS, (p) => `${p.org_id}/${p.id}`, { cls: "settings-table" })}
          {client.registerProject && (
            <form className="governance-form form-stack" onSubmit={(e) => void registerProject(e)}>
              <S.FormError error={projAction.error} />
              {S.inp("New project ID", projForm.id, (id) => patchProj({ id }), {
                ph: "e.g. evals",
                disabled: projAction.busy,
              })}
              {S.inp("Display name", projForm.display, (display) => patchProj({ display }), {
                aria: "Project display name",
                ph: "Evaluations",
                disabled: projAction.busy,
              })}
              {S.inp("Owner", projForm.owner, (owner) => patchProj({ owner }), {
                aria: "Project owner",
                ph: "alice",
                disabled: projAction.busy,
              })}
              <div className="form-actions">
                {S.submitBtn("Register project", projAction.busy, "Saving…", "secondary")}
              </div>
            </form>
          )}
        </div>
      )}

      {client.listRoleGrants && (
        <div className="governance-subblock">
          {S.subhead(Ic.KeyRound, `Role grants (${grants.length})`, 12)}
          <S.FormError error={grantsRes.errorMessage ?? grantAction.error} pad />
          {grants.length > 0 && S.tbl(grants, grantColumns, grantKeyOf, { cls: "settings-table" })}
          {client.issueRoleGrant && (
            <form className="governance-form form-stack" onSubmit={(e) => void issueGrant(e)}>
              {S.inp("User", grantForm.subject, (subject) => patchGrant({ subject }), {
                aria: "Grant user",
                ph: "bob",
                disabled: grantAction.busy,
              })}
              {S.fieldSel("Role", grantForm.role, (role) => patchGrant({ role }), ROLE_OPTIONS, {
                aria: "Grant role",
                cls: "field role-field",
                disabled: grantAction.busy,
              })}
              {isProjectRole(grantForm.role) &&
                (projects.length
                  ? S.fieldSel(
                      "Project",
                      grantForm.project,
                      (project) => patchGrant({ project }),
                      [...new Set([defaultProject, ...projects.map((p) => p.id)])],
                      projectField,
                    )
                  : S.inp("Project", grantForm.project, (project) => patchGrant({ project }), projectField))}
              {S.inp("Reason", grantForm.reason, (reason) => patchGrant({ reason }), {
                aria: "Grant reason",
                ph: "Optional",
                disabled: grantAction.busy,
              })}
              <div className="form-actions">{S.submitBtn("Grant role", grantAction.busy, "Granting…")}</div>
            </form>
          )}
        </div>
      )}
      {revoking && (
        <ConfirmDialog
          open
          title={`Revoke ${roleName(revoking.grant.role)} from ${revoking.subject}?`}
          consequence={
            <p>
              {revoking.subject} loses this role in {grantPlace(revoking)} right away. Any other roles they hold stay,
              and jobs already running are not stopped.
            </p>
          }
          confirmLabel="Revoke role"
          busy={grantAction.busy}
          onConfirm={() => void revokeGrant(revoking)}
          onCancel={() => setRevoking(null)}
        />
      )}
    </S.RegionPanel>
  );
}
