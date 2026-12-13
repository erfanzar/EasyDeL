// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Check, Copy } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { copyTextToClipboard } from "../lib/clipboard";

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
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = FENCE.exec(line);
    if (fence) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && lines[i].trim() !== fence[1]) body.push(lines[i++]);
      i += 1;
      blocks.push({ kind: "code", language: fence[2], code: body.join("\n") });
    } else if (!line.trim()) {
      i += 1;
    } else if (HR.test(line)) {
      blocks.push({ kind: "hr" });
      i += 1;
    } else if (HEADING.test(line)) {
      const m = HEADING.exec(line)!;
      blocks.push({ kind: "heading", level: m[1].length, text: m[2].trim() });
      i += 1;
    } else if (isTableStart(lines, i)) {
      const headers = splitTableRow(lines[i]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) rows.push(splitTableRow(lines[i++]));
      blocks.push({ kind: "table", headers, rows });
    } else if (BLOCKQUOTE.test(line)) {
      const quoted: string[] = [];
      while (i < lines.length) {
        const m = BLOCKQUOTE.exec(lines[i]);
        if (!m) break;
        quoted.push(m[1]);
        i += 1;
      }
      blocks.push({ kind: "blockquote", lines: quoted });
    } else if (BULLET.test(line) || ORDERED.test(line)) {
      const ordered = !BULLET.test(line);
      const pat = ordered ? ORDERED : BULLET;
      const items: string[] = [];
      while (i < lines.length) {
        const item = pat.exec(lines[i]);
        if (item) {
          items.push(item[1]);
          i += 1;
        } else if (items.length && /^\s{2,}\S/.test(lines[i]) && !startsBlock(lines, i)) {
          items[items.length - 1] += ` ${lines[i++].trim()}`;
        } else {
          break;
        }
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

export function renderInline(text: string): ReactNode[] {
  return text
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
}

const renderLines = (lines: string[]) =>
  lines.map((line, i) => (
    <Fragment key={i}>
      {i > 0 && <br />}
      {renderInline(line)}
    </Fragment>
  ));

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<ReturnType<typeof globalThis.setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (timerRef.current !== null) globalThis.clearTimeout(timerRef.current);
    },
    [],
  );
  return (
    <div className="md-code">
      <div className="md-code-bar">
        <span>{language || "code"}</span>
        <button
          className="md-copy"
          type="button"
          aria-label={copied ? "Copied" : "Copy code"}
          title="Copy code"
          onClick={() => {
            void copyTextToClipboard(code).then((ok) => {
              if (!ok) return;
              setCopied(true);
              if (timerRef.current !== null) globalThis.clearTimeout(timerRef.current);
              timerRef.current = globalThis.setTimeout(() => setCopied(false), 1600);
            });
          }}
        >
          {copied ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function AssistantMarkdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  return (
    <div className="md">
      {blocks.map((block, index) => {
        switch (block.kind) {
          case "code":
            return <CodeBlock key={index} language={block.language} code={block.code} />;
          case "hr":
            return <hr key={index} className="md-hr" />;
          case "heading":
            return (
              <p key={index} className={`md-heading md-heading-${Math.min(block.level, 3)}`}>
                {renderInline(block.text)}
              </p>
            );
          case "blockquote":
            return (
              <blockquote key={index} className="md-quote">
                {renderLines(block.lines)}
              </blockquote>
            );
          case "table":
            return (
              <div key={index} className="md-table-wrap">
                <table className="md-table">
                  <thead>
                    <tr>
                      {block.headers.map((h, hi) => (
                        <th key={hi}>{renderInline(h)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {block.rows.map((row, ri) => (
                      <tr key={ri}>
                        {block.headers.map((_, ci) => (
                          <td key={ci}>{renderInline(row[ci] ?? "")}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case "list": {
            const items = block.items.map((item, idx) => <li key={idx}>{renderInline(item)}</li>);
            return block.ordered ? <ol key={index}>{items}</ol> : <ul key={index}>{items}</ul>;
          }
          default:
            return <p key={index}>{renderLines(block.lines)}</p>;
        }
      })}
    </div>
  );
}
