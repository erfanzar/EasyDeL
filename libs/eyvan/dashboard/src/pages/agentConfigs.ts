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
export function mcpUrl(origin: string): string {
  const url = new URL(origin);
  if (!/^https?:$/.test(url.protocol)) throw new Error("An HTTP(S) plane origin is required");
  return `${url.origin}/api/v1/mcp`;
}

/** Use URL's canonical literal address, never prefix-match a DNS name or resolve it. */
function needsPrivateNetwork(url: string): boolean {
  const host = new URL(url).hostname.replace(/\.$/, "");
  if (host === "localhost" || host === "localhost.localdomain") return true;
  if (host.startsWith("[")) return /^\[(?:::1?\]|f[cd]|fe[89ab]|2001:db8:)/.test(host);
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(host)) return false;
  const [a, b, c] = host.split(".").map(Number);
  return (
    [0, 10, 127].includes(a) ||
    (a === 100 && b >= 64 && b < 128) ||
    (a === 169 && b === 254) ||
    (a === 172 && b >= 16 && b < 32) ||
    (a === 192 && (b === 168 || (b === 0 && c === 2))) ||
    (a === 198 && (b === 18 || b === 19 || (b === 51 && c === 100))) ||
    (a === 203 && b === 0 && c === 113) ||
    a >= 240
  );
}

export function installCommand(client: AgentClient, days: number | null = 90): string {
  const expiry = days === null ? " --no-expiry" : days === 90 ? "" : ` --expires-in-days ${days}`;
  return `eyvan mcp install --client ${client}${expiry}`;
}

const BUILDERS: Record<AgentClient, (url: string, headers: { Authorization: string }) => [string, string]> = {
  xerxes: (url, headers) => [
    "~/.xerxes/mcp.json",
    toJson({ eyvan: { transport: "streamable_http", url, headers, allowPrivateNetwork: needsPrivateNetwork(url) } }),
  ],
  "claude-code": (url, headers) => [
    "~/.claude.json (quit Claude Code first)",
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
  return { target, text, cli: installCommand(client) };
}
