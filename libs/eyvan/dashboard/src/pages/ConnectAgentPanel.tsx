// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Plug } from "lucide-react";
import { useLayoutEffect, useRef, useState, type FormEvent } from "react";

import * as S from "../components/ui";
import { useAsyncAction } from "../lib/usePolledResource";
import type { TeamTokenCreated } from "../types";
import {
  AGENT_CLIENTS,
  EXPIRY_CHOICES,
  agentConfig,
  agentTokenName,
  installCommand,
  type AgentClient,
  type AgentConfig,
} from "./agentConfigs";
import { TerminalCommands } from "./TerminalCommands";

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
  const [shown, setShown] = useState<{ config: AgentConfig; tokenId: string } | null>(null);
  const action = useAsyncAction();
  const mint = useRef(0);
  useLayoutEffect(
    () => () => {
      mint.current++;
    },
    [],
  );

  const connect = async (e: FormEvent) => {
    e.preventDefault();
    if (action.busy || shown) return;
    const request = ++mint.current;
    await action.run(async () => {
      const created = await client.createTeamToken?.(agentTokenName(choice), days);
      if (request !== mint.current) return;
      if (!created?.token) throw new Error("This plane cannot mint tokens");
      const config = agentConfig(choice, origin ?? window.location.origin, created.token);
      setShown({ config, tokenId: created.record.id });
      onMinted?.();
    }, "Could not create the token");
  };

  return (
    <S.RegionPanel
      ariaLabel="Connect an agent"
      title="Connect an agent"
      subtitle="Agents act with your permissions. Create a config here or install from the terminal, not both: each makes its own personal token. Revoke unused tokens above."
    >
      {S.errCard(action.error ? "Check your sign-in and token list before retrying." : null, "Could not create token", {
        wrap: true,
        onDismiss: action.clearError,
      })}
      <form className="form-stack panel-form" onSubmit={(e) => void connect(e)}>
        <div className="form-row">
          {S.fieldSel(
            "Agent",
            choice,
            (v) => {
              const selected = AGENT_CLIENTS.find((c) => c.id === v);
              if (selected) setChoice(selected.id);
              setShown(null);
            },
            AGENT_CLIENTS.map((c) => [c.id, c.label]),
            { disabled: action.busy },
          )}
          {S.fieldSel(
            "Expires",
            expiryVal(days),
            (v) => {
              setDays(v === "never" ? null : Number(v));
              setShown(null);
            },
            EXPIRY_CHOICES.map((c) => [expiryVal(c.days), c.label]),
            { disabled: action.busy },
          )}
        </div>
        {!shown && (
          <>
            {days === null && <span className="field-hint">This token stays valid until revoked.</span>}
            <div className="form-actions">
              {S.submitBtn("Create token and show config", action.busy, undefined, { icon: Plug, kind: "secondary" })}
            </div>
          </>
        )}
      </form>
      {!shown && (
        <TerminalCommands
          commands={[
            [
              "Install for this agent",
              "Creates the token and writes the agent's config file",
              installCommand(choice, days),
            ],
            ["Check the connection", "Tests your sign-in and scope without creating a token", "eyvan mcp doctor"],
          ]}
        />
      )}
      {shown && (
        <>
          <dl className="connect-agent-facts">
            <div>
              <dt>Where</dt>
              <dd>Merge into {shown.config.target}</dd>
            </div>
            <div>
              <dt>Expires</dt>
              <dd>Token expires: {days === null ? "never" : `in ${days} days`}</dd>
            </div>
          </dl>
          <p className="panel-note">Keep this file private and out of version control.</p>
          <S.CopyOnce label="Config" value={shown.config.text} block />
          {S.btn("Dismiss config", () => setShown(null))}
          <p className="panel-note">
            Restart the agent and ask it to call get_context. Dismissing does not revoke the token. Revoke it above
            {/^tok_[a-f0-9]{1,64}$/.test(shown.tokenId) && (
              <>
                {" "}
                or run <code className="monospace">eyvan tokens revoke {shown.tokenId}</code>
              </>
            )}
            .
          </p>
        </>
      )}
    </S.RegionPanel>
  );
}
