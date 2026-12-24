// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useEffect, useId, useRef } from "react";

import * as U from "../ui";

/**
 * Asks before edited settings are replaced. It sits inside the studio dialog instead of opening a second modal,
 * because Escape in a stacked modal would also close the studio and lose the edits this prompt protects.
 */
export function ReplacePrompt(p: { source: string; onKeep: () => void; onReplace: () => void }) {
  const titleId = useId();
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const previous = document.activeElement;
    root.current?.scrollIntoView?.({ block: "nearest" });
    root.current?.querySelector("button")?.focus();
    return () => {
      if (previous instanceof HTMLElement) previous.focus();
    };
  }, []);
  return (
    <div
      ref={root}
      className="wf-replace-prompt"
      role="alertdialog"
      aria-labelledby={titleId}
      onKeyDown={(event) => {
        if (event.key !== "Escape") return;
        event.preventDefault();
        event.stopPropagation();
        p.onKeep();
      }}
    >
      <strong id={titleId}>Replace your changes with {p.source}?</strong>
      <div className="wf-inline-actions">
        {U.btn("Keep my changes", p.onKeep)}
        {U.btn("Replace my changes", p.onReplace, { v: "d" })}
      </div>
    </div>
  );
}
