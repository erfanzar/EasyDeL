// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Check, Copy, Terminal } from "lucide-react";

import * as S from "../components/ui";

/** Short mono text with a copy button. `value` is what gets copied when it differs from what is shown. */
export function CopyableCode(p: {
  text: string;
  value?: string;
  aria: string;
  copiedMessage: string;
  testId?: string;
  onNotify?: (message: string) => void;
}) {
  const [copied, copy] = S.useCopied(p.onNotify, 2000);
  return (
    <span className="storage-copy-value">
      <code className="monospace" data-testid={p.testId}>
        {p.text}
      </code>
      {S.uiBtn(copied ? Check : Copy, null, () => copy("value", p.value ?? p.text, p.copiedMessage), "icon-sm", {
        aria: p.aria,
        title: copied ? "Copied" : "Copy",
        cls: "storage-copy-btn",
      })}
    </span>
  );
}

/** The command line way to do what a settings panel does. */
export function TerminalCommands({
  commands,
  onNotify,
}: {
  commands: ReadonlyArray<readonly [label: string, detail: string, command: string]>;
  onNotify?: (message: string) => void;
}) {
  return (
    <div className="storage-commands">
      {S.subhead(Terminal, "Use from the terminal")}
      <div className="storage-command-list">
        {commands.map(([label, detail, command]) => (
          <div className="storage-command-row" key={label}>
            <div className="storage-command-meta">
              <strong>{label}</strong>
              <small>{detail}</small>
            </div>
            <CopyableCode
              text={command}
              aria={`Copy ${command}`}
              copiedMessage={`Copied "${command}"`}
              onNotify={onNotify}
            />
          </div>
        ))}
      </div>
    </div>
  );
}
