// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { ErrorCard } from "../components/ErrorCard";
import { AssistantProvidersSettings, type AssistantSettingsClient } from "./AssistantProvidersSettings";
import { GovernanceSettingsCard, type GovernanceSettingsClient } from "./GovernanceSettingsCard";
import * as S from "../components/ui";
import { PersonalWatches, type WatchAccess } from "./PersonalWatches";
import { StorageTrackingSettings, type StorageSettingsClient } from "./StorageTrackingSettings";
import { TeamCapacity, type CapacityAccess } from "./TeamCapacity";
import { UsersPage, type TeamClient } from "./UsersPage";

interface SettingsPageProps {
  client: TeamClient & AssistantSettingsClient & StorageSettingsClient & GovernanceSettingsClient;
  teamMode: boolean;
  canManageFleet: boolean;
  defaultOrg: string;
  defaultProject: string;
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
  const { client, teamMode, canManageFleet, defaultOrg, defaultProject, onProvidersChanged, onNotify, assignLocation } =
    p;

  useEffect(() => {
    const loc = globalThis.location;
    const found = assistantHashNotice(loc?.hash ?? "");
    if (!found) return;
    setNotice(found);
    globalThis.history?.replaceState(globalThis.history.state, "", `${loc.pathname}${loc.search}#/settings`);
    if (found.tone === "ok") onProvidersChanged?.();
  }, [onProvidersChanged]);

  const shared = { client, defaultOrg, defaultProject, onNotify };
  const sections = (
    [
      teamMode &&
        p.capacityAccess?.subject &&
        !p.capacityAccess.client.forceDemo && [
          "settings-capacity",
          "My TPU capacity",
          <TeamCapacity
            key={JSON.stringify([p.capacityAccess.subject, defaultOrg, defaultProject, p.capacityAccess.authorityKey])}
            {...p.capacityAccess}
          />,
        ],
      p.watchAccess && [
        "settings-watches",
        "My watches",
        <PersonalWatches
          {...p.watchAccess}
          orgId={defaultOrg}
          projectId={defaultProject}
          onOpenWorkload={p.onOpenWorkload}
        />,
      ],
      canManageFleet &&
        client.getStorageStatus && [
          "settings-storage",
          "Storage and tracking",
          <StorageTrackingSettings {...shared} />,
        ],
      canManageFleet && [
        "settings-assistant",
        "Assistant providers",
        <AssistantProvidersSettings client={client} onChanged={onProvidersChanged} assignLocation={assignLocation} />,
      ],
      canManageFleet &&
        (client.listWebhooks || client.listProjects || client.listRoleGrants) && [
          "settings-governance",
          "Governance and webhooks",
          <GovernanceSettingsCard {...shared} />,
        ],
      teamMode && ["settings-team", "Team and tokens", <UsersPage {...shared} canAdminister={canManageFleet} />],
    ] as Array<false | undefined | [string, string, ReactNode]>
  ).filter((x): x is [string, string, ReactNode] => Boolean(x));

  const clear = () => setNotice(null);

  return (
    <div className={S.cx("settings-layout", sections.length > 1 && "settings-layout-nav")}>
      {sections.length > 1 && (
        <nav className="settings-nav" aria-label="Settings sections">
          {sections.map(([id, label]) =>
            S.uiBtn(
              null,
              label,
              () => document.getElementById(id)?.scrollIntoView?.({ behavior: "smooth", block: "start" }),
              "ghost",
              { key: id, cls: "settings-nav-item" },
            ),
          )}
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
        {sections.map(([id, label, node]) => (
          <div key={id} id={id} className="settings-section settings-section-anchor">
            {id !== "settings-assistant" && <h2 className="settings-section-title">{label}</h2>}
            {node}
          </div>
        ))}
        {!sections.length && (
          <p className="panel-note">Nothing here is configurable with your role. Ask a fleet admin for access.</p>
        )}
      </div>
    </div>
  );
}
