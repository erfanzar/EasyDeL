// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowRight } from "lucide-react";
import { useState } from "react";

import * as S from "../components/ui";
import type { WorkloadDetail } from "../types";

/** How the plane ships a file inside a command (`eyvan/assistant_knowledge/runtime.py`). */
const EMBEDDED_FILE = /^base64 -d <<'EOF' > (.+)\n([A-Za-z0-9+/=\n]+)\nEOF$/gm;
const SHORT_SCRIPT_LINES = 6;
const SHORT_SCRIPT_CHARS = 480;

function decodeText(body: string): string | null {
  try {
    const bytes = Uint8Array.from(atob(body.replace(/\s/g, "")), (c) => c.charCodeAt(0));
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

export interface CommandReading {
  /** What the command does, when that can be read from the workload itself. */
  summary: string | null;
  /** The command without embedded files, or null when it is too long to show inline. */
  script: string | null;
  files: Array<{ name: string; text: string }>;
}

export function readCommand(
  { command, labels }: Pick<WorkloadDetail, "command" | "labels">,
  workflowName?: string | null,
): CommandReading {
  const files: CommandReading["files"] = [];
  const script = command
    .replace(EMBEDDED_FILE, (whole, path: string, body: string) => {
      const text = decodeText(body);
      if (text === null) return whole;
      files.push({ name: path.replace(/^'|'$/g, ""), text });
      return "";
    })
    .split("\n")
    .filter((line) => line.trim() && line.trim() !== "set -euo pipefail")
    .join("\n");
  const lines = script.split("\n").length;
  const short = lines <= SHORT_SCRIPT_LINES && script.length <= SHORT_SCRIPT_CHARS;

  const workflow = labels["eyvan.workflow_id"];
  const version = labels["eyvan.workflow_version"];
  if (workflow)
    return {
      summary: `Runs workflow ${workflowName || workflow}${version ? `, version ${version}` : ""}`,
      script: short ? script : null,
      files,
    };
  if (labels.eyvan_invocation_id)
    return { summary: "Runs a Python function sent from the Eyvan SDK", script: null, files };
  const config = /easydel\.scripts\.elarge\s+--config\s+(\S+)/.exec(script)?.[1];
  if (config) return { summary: `Runs EasyDeL with ${config}`, script: short ? script : null, files };
  return {
    summary: short ? null : `Runs a script of ${S.plural(lines, "line")}`,
    script: short ? script : null,
    files,
  };
}

export function WorkloadCommand({
  workload,
  loadWorkflowName,
  onOpenWorkflow,
}: {
  workload: WorkloadDetail;
  /** The ID is shown until this answers, and stays when the workflow cannot be read. */
  loadWorkflowName?: (workflowId: string, signal: AbortSignal) => Promise<string>;
  onOpenWorkflow?: (workflowId: string) => void;
}) {
  const [open, setOpen] = useState<"config" | "command" | null>(null);
  const workflowId = workload.labels["eyvan.workflow_id"];
  const workflowName = S.useQuery((s) => loadWorkflowName!(workflowId, s), [loadWorkflowName, workflowId], {
    enabled: Boolean(loadWorkflowName && workflowId),
  });
  const { summary, script, files } = readCommand(workload, workflowName.data);
  const toggle = (part: "config" | "command") => setOpen((cur) => (cur === part ? null : part));
  return (
    <div className="workload-command">
      {summary && <p className="workload-command-summary">{summary}</p>}
      {script && <pre className="workload-code">{script}</pre>}
      <div className="workload-command-actions">
        {files.length > 0 &&
          S.btn(open === "config" ? "Hide config" : "View config", () => toggle("config"), {
            expanded: open === "config",
          })}
        {script !== workload.command &&
          S.btn(open === "command" ? "Hide full command" : "Show full command", () => toggle("command"), {
            expanded: open === "command",
          })}
        <S.CopyBtn btn size={12} text={workload.command} label="Copy full command" />
        {workflowId &&
          onOpenWorkflow &&
          S.btn("Open workflow", () => onOpenWorkflow(workflowId), { v: "g", iconR: ArrowRight })}
      </div>
      {open === "config" &&
        files.map((file) => (
          <figure className="workload-file" key={file.name}>
            <figcaption className="monospace">{file.name}</figcaption>
            <pre className="workload-code" tabIndex={0} aria-label={file.name}>
              {file.text}
            </pre>
          </figure>
        ))}
      {open === "command" && (
        <pre className="workload-code" tabIndex={0} aria-label="Full command">
          {workload.command}
        </pre>
      )}
    </div>
  );
}
