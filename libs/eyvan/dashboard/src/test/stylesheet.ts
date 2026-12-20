// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// Vitest serves CSS imports empty, so tests that assert on stylesheet text read
// the files themselves. The entry stylesheet is an ordered list of @imports;
// inline them recursively so the text matches the cascade the bundler builds.
// Node's fs is imported dynamically to keep Node typings out of the
// dashboard's browser-only TypeScript configuration.
const fsModule = "node:fs";
const { readFileSync }: { readFileSync: (path: URL, encoding: "utf8") => string } = await import(
  /* @vite-ignore */ fsModule
);

const IMPORT = /@import\s+["']([^"']+)["']\s*;/g;

function inline(url: URL, seen: Set<string>): string {
  if (seen.has(url.href)) return "";
  seen.add(url.href);
  return readFileSync(url, "utf8").replace(IMPORT, (_, path: string) => inline(new URL(path, url), seen));
}

/** The entry stylesheet's full text, with every @import inlined in cascade order. */
export const stylesheet = inline(new URL("../styles.css", import.meta.url), new Set());

/**
 * The bodies of every at-rule block whose prelude is exactly `prelude` (for
 * example `@media (max-width: 900px)`), joined in cascade order. Area files
 * each carry their own copy of a breakpoint, so one text slice no longer holds
 * every rule for that breakpoint.
 */
export function blocksFor(prelude: string): string {
  const bodies: string[] = [];
  let from = 0;
  for (;;) {
    const at = stylesheet.indexOf(`${prelude} {`, from);
    if (at < 0) return bodies.join("\n");
    const open = stylesheet.indexOf("{", at);
    let depth = 1;
    let i = open + 1;
    for (; depth > 0 && i < stylesheet.length; i++) {
      if (stylesheet[i] === "{") depth++;
      else if (stylesheet[i] === "}") depth--;
    }
    bodies.push(stylesheet.slice(open + 1, i - 1));
    from = i;
  }
}
