// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Fragment, useMemo, type ReactNode } from "react";

import * as U from "./ui";

export type MarkdownBlock =
  | { kind: "paragraph"; lines: string[] }
  | { kind: "heading"; level: number; text: string }
  | { kind: "code"; language: string; code: string }
  | { kind: "list"; ordered: boolean; items: string[] }
  | { kind: "blockquote"; lines: string[] }
  | { kind: "hr" }
  | { kind: "table"; headers: string[]; rows: string[][] };

const FENCE = /^\s*(```|~~~)\s*([\w#+.-]*)\s*$/;
const BULLET = /^\s*[-*+]\s+(.*)$/;
const ORDERED = /^\s*\d{1,3}[.)]\s+(.*)$/;
const HEADING = /^(#{1,6})\s+(.*)$/;
const BLOCKQUOTE = /^\s*>\s?(.*)$/;
const HR = /^\s*(?:---+|\*\*\*+|___+)\s*$/;
const TABLE_SEP = /^\s*\|?\s*:?-{3,}:?(?:\s*\|\s*:?-{3,}:?)+\s*\|?\s*$/;
const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/;

const splitTableRow = (line: string) =>
  line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
const isTableStart = (lines: string[], i: number) =>
  i + 1 < lines.length && lines[i].includes("|") && TABLE_SEP.test(lines[i + 1]);
const startsBlock = (lines: string[], i: number) =>
  [FENCE, HEADING, BULLET, ORDERED, BLOCKQUOTE, HR].some((re) => re.test(lines[i])) || isTableStart(lines, i);

export function parseMarkdown(text: string): MarkdownBlock[] {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const blocks: MarkdownBlock[] = [];
  for (let i = 0; i < lines.length; ) {
    const line = lines[i],
      fence = FENCE.exec(line);
    if (fence) {
      const body: string[] = [];
      for (i++; i < lines.length && lines[i].trim() !== fence[1]; i++) body.push(lines[i]);
      i++;
      blocks.push({ kind: "code", language: fence[2], code: body.join("\n") });
    } else if (!line.trim()) i++;
    else if (HR.test(line)) {
      blocks.push({ kind: "hr" });
      i++;
    } else if (HEADING.test(line)) {
      const m = HEADING.exec(line)!;
      blocks.push({ kind: "heading", level: m[1].length, text: m[2].trim() });
      i++;
    } else if (isTableStart(lines, i)) {
      const headers = splitTableRow(lines[i]),
        rows: string[][] = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes("|"); i++)
        rows.push(splitTableRow(lines[i]));
      blocks.push({ kind: "table", headers, rows });
    } else if (BLOCKQUOTE.test(line)) {
      const quoted: string[] = [];
      for (let m: RegExpExecArray | null; i < lines.length && (m = BLOCKQUOTE.exec(lines[i])); i++) quoted.push(m[1]);
      blocks.push({ kind: "blockquote", lines: quoted });
    } else if (BULLET.test(line) || ORDERED.test(line)) {
      const ordered = !BULLET.test(line),
        pat = ordered ? ORDERED : BULLET,
        items: string[] = [];
      while (i < lines.length) {
        const m = pat.exec(lines[i]);
        if (m) {
          items.push(m[1]);
          i++;
        } else if (items.length && /^\s{2,}\S/.test(lines[i]) && !startsBlock(lines, i)) {
          items[items.length - 1] += ` ${lines[i++].trim()}`;
        } else break;
      }
      blocks.push({ kind: "list", ordered, items });
    } else {
      const paragraph: string[] = [];
      while (i < lines.length && lines[i].trim() && !startsBlock(lines, i)) paragraph.push(lines[i++]);
      blocks.push({ kind: "paragraph", lines: paragraph });
    }
  }
  return blocks;
}

export const renderInline = (text: string): ReactNode[] =>
  text
    .split(INLINE)
    .map((part, i) =>
      i % 2 === 0 ? (
        <Fragment key={i}>{part}</Fragment>
      ) : part.startsWith("`") ? (
        <code key={i}>{part.slice(1, -1)}</code>
      ) : (
        <strong key={i}>{part.slice(2, -2)}</strong>
      ),
    );

const renderLines = (lines: string[]) =>
  lines.map((line, i) => (
    <Fragment key={i}>
      {i > 0 && <br />}
      {renderInline(line)}
    </Fragment>
  ));

export function AssistantMarkdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  return (
    <div className="md">
      {blocks.map((b, i) => {
        if (b.kind === "code") {
          return (
            <div key={i} className="md-code">
              <div className="md-code-bar">
                <span>{b.language || "code"}</span>
                <U.CopyBtn text={b.code} cls="md-copy" aria="Copy code" title="Copy code" size={12} />
              </div>
              <pre>
                <code>{b.code}</code>
              </pre>
            </div>
          );
        }
        if (b.kind === "hr") return <hr key={i} className="md-hr" />;
        if (b.kind === "heading")
          return (
            <p key={i} className={`md-heading md-heading-${Math.min(b.level, 3)}`}>
              {renderInline(b.text)}
            </p>
          );
        if (b.kind === "blockquote")
          return (
            <blockquote key={i} className="md-quote">
              {renderLines(b.lines)}
            </blockquote>
          );
        if (b.kind === "table") {
          return (
            <div key={i} className="md-table-wrap">
              <table className="md-table">
                <thead>
                  <tr>
                    {b.headers.map((h, hi) => (
                      <th key={hi}>{renderInline(h)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {b.rows.map((row, ri) => (
                    <tr key={ri}>
                      {b.headers.map((_, ci) => (
                        <td key={ci}>{renderInline(row[ci] ?? "")}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (b.kind === "list") {
          const Tag = b.ordered ? "ol" : "ul";
          return (
            <Tag key={i}>
              {b.items.map((item, idx) => (
                <li key={idx}>{renderInline(item)}</li>
              ))}
            </Tag>
          );
        }
        return <p key={i}>{renderLines(b.lines)}</p>;
      })}
    </div>
  );
}
