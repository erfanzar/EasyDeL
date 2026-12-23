// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useState, type ReactNode } from "react";

import type { AuthScope } from "../auth/oidc";
import * as S from "../components/ui";
import type * as T from "../types";
import { LocalGrants, type LocalGrantClient } from "./LocalGrants";
import { ReservationCalendar, type ReservationChoices, type ReservationClient } from "./ReservationCalendar";
import { InvitesPanel, UsersPage, listNote, type InviteClient, type UsersClient } from "./UsersPage";

export type TeamTab = "users" | "invites" | "grants" | "reservations";

export interface TeamPageClient extends UsersClient, InviteClient {
  localGrants?: LocalGrantClient;
  reservations?: ReservationClient;
  listAvailableShapes?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.AvailableShape[]>;
  listCapacityPools?: (scope?: AuthScope, signal?: AbortSignal) => Promise<T.CapacityPoolSummary[]>;
}

export interface TeamPageProps {
  client: TeamPageClient;
  canAdminister: boolean;
  defaultOrg: string;
  defaultProject: string;
  /** The open tab. Without `onTabChange` the page keeps track of it by itself. */
  tab?: TeamTab;
  onTabChange?: (tab: TeamTab) => void;
  /** Workloads and cells with the generation and pool a booking needs. Without it those two are typed in. */
  loadReservationChoices?: (signal: AbortSignal) => Promise<ReservationChoices>;
  onNotify?: (message: string) => void;
}

export function TeamPage(p: TeamPageProps) {
  if (!p.canAdminister)
    return (
      <p className="panel-note">Only fleet admins can manage the team. Your own tokens are in Settings, Personal.</p>
    );
  return <TeamTabs {...p} />;
}

function TeamTabs(p: TeamPageProps) {
  const { client, defaultOrg, defaultProject, onNotify } = p;
  const [localTab, setLocalTab] = useState<TeamTab>();
  const [visited, setVisited] = useState<TeamTab[]>([]);
  const team = S.useQuery(
    async (signal) => {
      const [users, governance] = await Promise.all([
        client.listTeamUsers(signal),
        client.getGovernanceSummary ? client.getGovernanceSummary(signal).catch(() => null) : null,
      ]);
      return { users, governance };
    },
    [client],
  );
  const users = team.data?.users ?? [];
  const scope = { orgId: defaultOrg, projectId: defaultProject };
  const scopeKey = JSON.stringify([defaultOrg, defaultProject]);

  const candidates: Array<[TeamTab, string, ReactNode]> = [
    [
      "users",
      "Users",
      <UsersPage
        client={client}
        users={users}
        governance={team.data?.governance ?? null}
        emptyText={listNote(team, "accounts", "No accounts yet. Invite someone from the Invites tab.")}
        onChanged={team.reload}
        defaultOrg={defaultOrg}
        defaultProject={defaultProject}
      />,
    ],
    [
      "invites",
      "Invites",
      <InvitesPanel client={client} defaultOrg={defaultOrg} defaultProject={defaultProject} onNotify={onNotify} />,
    ],
    [
      "grants",
      "Temporary grants",
      client.localGrants && (
        <LocalGrants
          key={scopeKey}
          api={client.localGrants}
          users={users}
          org={defaultOrg}
          project={defaultProject}
          loadShapes={client.listAvailableShapes && ((signal) => client.listAvailableShapes!(scope, signal))}
        />
      ),
    ],
    [
      "reservations",
      "Reservations",
      client.reservations && (
        <ReservationCalendar
          key={scopeKey}
          api={client.reservations}
          org={defaultOrg}
          project={defaultProject}
          loadPools={client.listCapacityPools && ((signal) => client.listCapacityPools!(scope, signal))}
          loadChoices={p.loadReservationChoices}
        />
      ),
    ],
  ];
  const tabs = candidates.filter(([, , node]) => Boolean(node));
  const wanted = p.tab ?? localTab;
  const active = tabs.find(([id]) => id === wanted)?.[0] ?? "users";

  // An opened tab stays mounted: it may hold a one-time invite link or a write whose outcome is still unknown.
  useEffect(() => setVisited((prev) => (prev.includes(active) ? prev : [...prev, active])), [active]);

  return (
    <div className="page-stack">
      <div className="team-tabs">
        {S.segTabs(
          "Team sections",
          active,
          p.onTabChange ?? setLocalTab,
          tabs.map(([id, label]) => ({ id, label })),
        )}
      </div>
      {S.errCard(team.errorMessage, "Unable to load the team", { compact: true, retry: team.reload })}
      {tabs.map(
        ([id, label, node]) =>
          (id === active || visited.includes(id)) && (
            <div key={id} role="tabpanel" aria-label={label} className="team-tabpanel" hidden={id !== active}>
              {node}
            </div>
          ),
      )}
    </div>
  );
}
