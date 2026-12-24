// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { ErrorCard } from "../components/ErrorCard";
import * as S from "../components/ui";
import { AssistantProvidersSettings, type AssistantSettingsClient } from "./AssistantProvidersSettings";
import { ProjectAccessSettings, WebhookSettings, type GovernanceSettingsClient } from "./GovernanceSettingsCard";
import { PersonalWatches, type WatchAccess } from "./PersonalWatches";
import { StorageTrackingSettings, type StorageSettingsClient } from "./StorageTrackingSettings";
import { TeamCapacity, type CapacityAccess } from "./TeamCapacity";
import { PersonalTokens, type PersonalTokenClient } from "./UsersPage";

export type SettingsSection = "personal" | "assistant" | "storage" | "webhooks" | "access";

export interface SettingsPageProps {
  client: PersonalTokenClient & AssistantSettingsClient & StorageSettingsClient & GovernanceSettingsClient;
  teamMode: boolean;
  canManageFleet: boolean;
  canManageProject?: boolean;
  defaultOrg: string;
  defaultProject: string;
  /** The open section. Without `onSectionChange` the page keeps track of it by itself. */
  section?: SettingsSection;
  onSectionChange?: (section: SettingsSection) => void;
  capacityAccess?: CapacityAccess;
  watchAccess?: WatchAccess;
  onOpenWorkload?: (id: string) => void;
  onProvidersChanged?: () => void;
  onNotify?: (message: string) => void;
  assignLocation?: (url: string) => void;
}

export interface SettingsNotice {
  tone: "ok" | "error";
  text: string;
}

/** Parses OpenRouter sign-in return params from `#/settings?...`. */
export function assistantHashNotice(hash: string): SettingsNotice | null {
  const query = hash.split("?")[1];
  if (!query) return null;
  const params = new URLSearchParams(query);
  if (params.get("assistant") === "openrouter-connected")
    return { tone: "ok", text: "OpenRouter is connected. Its models are now available in the assistant." };
  const code = params.get("assistant_error");
  if (code === null) return null;
  const short = code.replace(/[^\w.-]/g, "").slice(0, 64) || "unknown";
  return { tone: "error", text: `OpenRouter sign-in did not finish (${short}). Try again, or paste an API key.` };
}

export function SettingsPage(p: SettingsPageProps) {
  const [notice, setNotice] = useState<SettingsNotice | null>(null);
  const [localSection, setLocalSection] = useState<SettingsSection>();
  const [visited, setVisited] = useState<SettingsSection[]>([]);
  const { client, teamMode, canManageFleet, defaultOrg, defaultProject, onProvidersChanged, onNotify, assignLocation } =
    p;
  const openSection = p.onSectionChange ?? setLocalSection;

  useEffect(() => {
    const loc = globalThis.location;
    const found = assistantHashNotice(loc?.hash ?? "");
    if (!found) return;
    setNotice(found);
    globalThis.history?.replaceState(globalThis.history.state, "", `${loc.pathname}${loc.search}#/settings`);
    openSection("assistant");
    if (found.tone === "ok") onProvidersChanged?.();
  }, [onProvidersChanged, openSection]);

  const shared = { client, defaultOrg, defaultProject, onNotify };
  const capacity = teamMode && p.capacityAccess?.subject && !p.capacityAccess.client.forceDemo && (
    <TeamCapacity
      key={JSON.stringify([p.capacityAccess.subject, defaultOrg, defaultProject, p.capacityAccess.authorityKey])}
      {...p.capacityAccess}
    />
  );
  const watches = p.watchAccess && (
    <PersonalWatches
      {...p.watchAccess}
      orgId={defaultOrg}
      projectId={defaultProject}
      onOpenWorkload={p.onOpenWorkload}
    />
  );
  const candidates: Array<[SettingsSection, string, ReactNode]> = [
    [
      "personal",
      "Personal",
      (capacity || watches || teamMode) && (
        <div className="page-stack">
          {capacity}
          {watches}
          {teamMode && <PersonalTokens client={client} />}
        </div>
      ),
    ],
    [
      "assistant",
      "Assistant",
      canManageFleet && (
        <AssistantProvidersSettings client={client} onChanged={onProvidersChanged} assignLocation={assignLocation} />
      ),
    ],
    ["storage", "Storage", canManageFleet && client.getStorageStatus && <StorageTrackingSettings {...shared} />],
    [
      "webhooks",
      "Webhooks",
      (p.canManageProject ?? canManageFleet) && client.listWebhooks && (
        <WebhookSettings key={JSON.stringify([defaultOrg, defaultProject])} {...shared} />
      ),
    ],
    [
      "access",
      "Projects and access",
      canManageFleet && (client.listProjects || client.listRoleGrants) && <ProjectAccessSettings {...shared} />,
    ],
  ];
  const sections = candidates.filter(([, , node]) => Boolean(node));
  const wanted = p.section ?? localSection;
  const active = sections.some(([id]) => id === wanted) ? wanted : sections[0]?.[0];

  // A section stays mounted once opened, so moving between sections never discards a half-filled form.
  useEffect(() => {
    if (active) setVisited((prev) => (prev.includes(active) ? prev : [...prev, active]));
  }, [active]);

  const clear = () => setNotice(null);

  return (
    <div className={S.cx("settings-layout", sections.length > 1 && "settings-layout-nav")}>
      {sections.length > 1 && (
        <nav className="settings-nav" aria-label="Settings sections">
          {sections.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className="button button-ghost settings-nav-item"
              aria-current={id === active ? "page" : undefined}
              onClick={() => openSection(id)}
            >
              {label}
            </button>
          ))}
        </nav>
      )}
      <div className="settings-main">
        {notice &&
          (notice.tone === "ok" ? (
            <div className="inline-notice" role="status">
              {S.ico(Ic.CheckCircle2, 15)}
              <span>{notice.text}</span>
              {S.uiBtn(Ic.X, null, clear, "icon-sm", { aria: "Dismiss notice" })}
            </div>
          ) : (
            <ErrorCard
              compact
              title="Provider sign-in failed"
              error={notice.text}
              summary={notice.text}
              onDismiss={clear}
              onCopied={onNotify}
            />
          ))}
        {sections.map(
          ([id, , node]) =>
            (id === active || visited.includes(id)) && (
              <div key={id} className="settings-section" hidden={id !== active}>
                {node}
              </div>
            ),
        )}
        {!sections.length && (
          <p className="panel-note">Nothing here is configurable with your role. Ask a fleet admin for access.</p>
        )}
      </div>
    </div>
  );
}
