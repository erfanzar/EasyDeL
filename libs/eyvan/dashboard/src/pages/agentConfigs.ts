// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export type AgentClient = "xerxes" | "claude-code" | "codex" | "cursor";

export const AGENT_CLIENTS: { id: AgentClient; label: string }[] = [
  { id: "xerxes", label: "Xerxes" },
  { id: "claude-code", label: "Claude Code" },
  { id: "codex", label: "Codex" },
  { id: "cursor", label: "Cursor" },
];

export interface AgentConfig {
  target: string;
  text: string;
  cli: string;
}

export const EXPIRY_CHOICES: { days: number | null; label: string }[] = [
  { days: null, label: "Never" },
  { days: 30, label: "30 days" },
  { days: 90, label: "90 days" },
  { days: 365, label: "365 days" },
];

const pad = (n: number) => String(n).padStart(2, "0");
const toJson = (v: unknown) => JSON.stringify(v, null, 2);

/** Unique, recognisable token name: agent-<client>-<YYYYMMDD-HHMM> in local time (<= 64 chars). */
export function agentTokenName(client: AgentClient, now: Date = new Date()): string {
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
  return `agent-${client}-${stamp}`.slice(0, 64);
}

/** The MCP endpoint of the plane the dashboard is served from. */
export const mcpUrl = (origin: string) => `${origin.replace(/\/+$/, "")}/api/v1/mcp`;

const BUILDERS: Record<AgentClient, (url: string, headers: { Authorization: string }) => [string, string]> = {
  xerxes: (url, headers) => ["Xerxes mcp.json", toJson({ eyvan: { transport: "streamable_http", url, headers } })],
  "claude-code": (url, headers) => [
    "Merge into ~/.claude.json",
    toJson({ mcpServers: { eyvan: { type: "http", url, headers } } }),
  ],
  codex: (url, h) => [
    "~/.codex/config.toml",
    `[mcp_servers.eyvan]\nurl = ${JSON.stringify(url)}\nhttp_headers = { Authorization = ${JSON.stringify(h.Authorization)} }`,
  ],
  cursor: (url, headers) => ["~/.cursor/mcp.json", toJson({ mcpServers: { eyvan: { url, headers } } })],
};

export function agentConfig(client: AgentClient, origin: string, token: string): AgentConfig {
  const [target, text] = BUILDERS[client](mcpUrl(origin), { Authorization: `Bearer ${token}` });
  return { target, text, cli: `eyvan mcp install --client ${client}` };
}
