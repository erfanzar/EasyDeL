// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Plug } from "lucide-react";
import { useState, type FormEvent } from "react";

import { CopyOnce } from "../components/CopyOnce";
import * as S from "../components/ui";
import { useAsyncAction } from "../lib/usePolledResource";
import type { TeamTokenCreated } from "../types";
import { AGENT_CLIENTS, EXPIRY_CHOICES, agentConfig, agentTokenName, type AgentClient } from "./agentConfigs";

export interface ConnectAgentClient {
  createTeamToken?: (name: string, expiresInDays: number | null) => Promise<TeamTokenCreated>;
}

const expiryVal = (d: number | null) => (d === null ? "never" : String(d));

export function ConnectAgentPanel({
  client,
  onMinted,
  origin,
}: {
  client: ConnectAgentClient;
  onMinted?: () => void;
  origin?: string;
}) {
  const [choice, setChoice] = useState<AgentClient>("xerxes");
  const [days, setDays] = useState<number | null>(90);
  const [shown, setShown] = useState<{ client: AgentClient; token: string; days: number | null } | null>(null);
  const action = useAsyncAction();

  const connect = async (e: FormEvent) => {
    e.preventDefault();
    setShown(null);
    await action.run(async () => {
      const created = await client.createTeamToken?.(agentTokenName(choice), days);
      if (!created) throw new Error("This plane cannot mint tokens");
      setShown({ client: choice, token: created.token, days });
      onMinted?.();
    }, "Could not create the token");
  };

  const config = shown ? agentConfig(shown.client, origin ?? window.location.origin, shown.token) : null;

  return (
    <S.RegionPanel
      ariaLabel="Connect an agent"
      title="Connect an agent"
      subtitle={
        <>
          Let Xerxes, Claude Code, Codex or Cursor use this plane as you, with your permissions. This creates a personal
          token named <span className="monospace">agent-&lt;client&gt;-&lt;date-time&gt;</span>; revoke it above at any
          time. <span className="monospace">eyvan mcp install</span> mints its own separate token, so you do not need
          both.
        </>
      }
    >
      {S.errCard(action.error, "Could not create token", { wrap: true, onDismiss: action.clearError })}
      <form className="form-grid form-grid-two panel-form" onSubmit={(e) => void connect(e)}>
        {S.fieldSel(
          "Agent",
          choice,
          (v) => setChoice(v as AgentClient),
          AGENT_CLIENTS.map((c) => [c.id, c.label]),
        )}
        {S.fieldSel(
          "Expires",
          expiryVal(days),
          (v) => setDays(v === "never" ? null : Number(v)),
          EXPIRY_CHOICES.map((c) => [expiryVal(c.days), c.label]),
        )}
        <div className="field field-action">
          <span>&nbsp;</span>
          {S.submitBtn(" Create token and show config", action.busy, undefined, { icon: Plug })}
        </div>
      </form>
      {config && (
        <>
          <p className="panel-note">
            {config.target}. Token expires: {shown?.days == null ? "never" : `in ${shown.days} days`}.
          </p>
          <CopyOnce label="Config" value={config.text} block />
          <p className="panel-note">
            Or on a machine where you are signed in: <code className="monospace">{config.cli}</code>
          </p>
        </>
      )}
    </S.RegionPanel>
  );
}
