// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Play, Square, Terminal } from "lucide-react";
import { useEffect, useRef } from "react";

import { readNdjsonLines } from "../api/client";
import type { InferenceDeploymentRecord } from "../types";
import * as U from "./ui";

export interface InferencePlaygroundDrawerProps {
  open: boolean;
  deployment: InferenceDeploymentRecord;
  revealedApiKey?: string | null;
  onClose: () => void;
}

const PROTOCOLS: readonly U.SelectOpt[] = [
  ["openai", "OpenAI (/v1/chat/completions SSE)"],
  ["anthropic", "Anthropic (/v1/messages)"],
];

export function InferencePlaygroundDrawer({
  open,
  deployment,
  revealedApiKey = null,
  onClose,
}: InferencePlaygroundDrawerProps) {
  const [st, patch] = U.usePatch({
    apiMode: "openai" as "openai" | "anthropic",
    systemPrompt: "You are a helpful AI assistant.",
    userPrompt: "Say hello in one sentence and mention prefix caching.",
    maxTokens: "256",
    apiKeyInput: revealedApiKey ?? "",
    output: "",
    running: false,
    error: null as string | null,
    replica: null as string | null,
    prefixHit: null as string | null,
    ttftMs: null as number | null,
  });
  const abortRef = useRef<AbortController | null>(null);
  useEffect(() => () => abortRef.current?.abort(), []);

  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const servedModel = deployment.engine_spec.served_model_name || deployment.engine_spec.model;
  const effectiveKey = st.apiKeyInput.trim() || revealedApiKey || "<YOUR_DEPLOYMENT_API_KEY>";
  const unifiedBase = `${origin}/inference/v1`;
  const maxTok = Number.parseInt(st.maxTokens, 10) || 256;

  const openAiBody = {
    model: servedModel,
    stream: true,
    max_tokens: maxTok,
    messages: [
      ...(st.systemPrompt.trim() ? [{ role: "system", content: st.systemPrompt }] : []),
      { role: "user", content: st.userPrompt },
    ],
  };
  const anthropicBody = {
    model: servedModel,
    max_tokens: maxTok,
    system: st.systemPrompt,
    messages: [{ role: "user", content: st.userPrompt }],
  };
  const curlSnippet =
    st.apiMode === "openai"
      ? `curl -N ${unifiedBase}/chat/completions \\\n  -H "Authorization: Bearer ${effectiveKey}" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(
          {
            ...openAiBody,
            messages: [
              { role: "system", content: st.systemPrompt },
              { role: "user", content: st.userPrompt },
            ],
          },
        )}'`
      : `curl ${origin}/inference/${deployment.slug}/v1/messages \\\n  -H "x-api-key: ${effectiveKey}" \\\n  -H "anthropic-version: 2023-06-01" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(anthropicBody)}'`;
  const pythonSnippet = `from openai import OpenAI\n\nclient = OpenAI(\n    base_url="${unifiedBase}",\n    api_key="${effectiveKey}",\n)\nresp = client.chat.completions.create(\n    model="${servedModel}",\n    messages=[{"role": "user", "content": "Hello!"}],\n)\nprint(resp.choices[0].message.content)`;

  const handleRun = async () => {
    abortRef.current?.abort();
    const ctrl = (abortRef.current = new AbortController());
    patch({ running: true, error: null, output: "", replica: null, prefixHit: null, ttftMs: null });
    const started = performance.now();
    try {
      const key = st.apiKeyInput.trim() || revealedApiKey;
      const isOpenAI = st.apiMode === "openai";
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        ...(isOpenAI
          ? key
            ? { Authorization: `Bearer ${key}` }
            : {}
          : { ...(key ? { "x-api-key": key } : {}), "anthropic-version": "2023-06-01" }),
      };
      const resp = await fetch(
        `/inference/${encodeURIComponent(deployment.slug)}/v1/${isOpenAI ? "chat/completions" : "messages"}`,
        {
          method: "POST",
          headers,
          body: JSON.stringify(isOpenAI ? openAiBody : anthropicBody),
          signal: ctrl.signal,
        },
      );
      patch({
        replica: resp.headers.get("x-eyvan-replica-id"),
        prefixHit: resp.headers.get("x-eyvan-prefix-hit"),
        ttftMs: isOpenAI ? null : Math.round(performance.now() - started),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      if (!isOpenAI) {
        const doc = (await resp.json()) as { content?: Array<{ text?: string }> };
        return patch({ output: (doc.content ?? []).map((c) => c.text ?? "").join("") });
      }
      let firstSeen = false;
      await readNdjsonLines(resp, (line) => {
        if (!firstSeen) {
          firstSeen = true;
          patch({ ttftMs: Math.round(performance.now() - started) });
        }
        if (!line.startsWith("data:")) return;
        const data = line.slice(5).trim();
        if (!data || data === "[DONE]") return;
        try {
          const d = (
            JSON.parse(data) as { choices?: Array<{ delta?: { content?: string; reasoning_content?: string } }> }
          ).choices?.[0]?.delta;
          const piece = (d?.reasoning_content ?? "") + (d?.content ?? "");
          if (piece) patch((p) => ({ output: p.output + piece }));
        } catch {
          // Ignore keepalive frames.
        }
      });
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError")
        patch({ error: err instanceof Error ? err.message : "Request failed" });
    } finally {
      patch({ running: false });
    }
  };

  return (
    <U.ModalShell
      open={open}
      onClose={onClose}
      className="modal inf-drawer ei-drawer"
      bodyClassName="modal-body inf-form ei-form"
      ariaLabel="Live Inference Playground"
      scrimLabel="Close playground"
      closeLabel="Close"
      title={
        <>
          {U.ico(Terminal, 16)} Playground for {deployment.slug}
        </>
      }
      subtitle={<p className="muted">Send a request through the router and see which replica answered it.</p>}
    >
      <div className="ei-fields">
        <div className="ei-pair-row">
          {U.fieldSel("Protocol", st.apiMode, (v) => patch({ apiMode: v as "openai" | "anthropic" }), PROTOCOLS)}
          {U.inp("Max tokens", st.maxTokens, (maxTokens) => patch({ maxTokens }), {
            type: "number",
            min: 1,
            max: 32768,
          })}
        </div>
        {U.inp("API key (optional)", st.apiKeyInput, (apiKeyInput) => patch({ apiKeyInput }), {
          type: "password",
          ph: revealedApiKey ? "Using the revealed key" : "Bearer key",
        })}
      </div>
      <U.Field label="System prompt (prefix-cached across turns)">
        <textarea rows={2} value={st.systemPrompt} onChange={(e) => patch({ systemPrompt: e.target.value })} />
      </U.Field>
      <U.Field label="User prompt">
        <textarea rows={3} value={st.userPrompt} onChange={(e) => patch({ userPrompt: e.target.value })} />
      </U.Field>
      <div className="ei-actions ei-playground-actions">
        {st.running
          ? U.btn("Stop", () => abortRef.current?.abort(), { icon: Square, size: 13 })
          : U.pb("Send request", () => void handleRun(), { icon: Play, size: 13 })}
        {st.replica && (
          <span className="ei-pair" data-testid="routed-replica-badge">
            <span className="ei-k">Replica</span> <span className="mono">{st.replica}</span>
          </span>
        )}
        {st.prefixHit !== null && (
          <span className="ei-pair" data-testid="prefix-hit-badge">
            <span className="ei-k">Prefix hit</span>{" "}
            <span className="tabular">{Math.round(Number(st.prefixHit) * 100)}%</span>
          </span>
        )}
        {st.ttftMs !== null && (
          <span className="ei-pair">
            <span className="ei-k">TTFT</span> <span className="tabular">{st.ttftMs} ms</span>
          </span>
        )}
      </div>
      {st.error && (
        <div className="form-error" role="alert">
          {st.error}
        </div>
      )}
      <pre className="ei-code mono ei-output">
        {st.output || (st.running ? "Streaming…" : "Send a request to see the response here.")}
      </pre>
      <div className="ei-snippets">
        {[
          { id: "curl", title: "cURL", btn: "Copy cURL", code: curlSnippet },
          { id: "python", title: "Python (OpenAI SDK)", btn: "Copy Python", code: pythonSnippet },
        ].map((s) => (
          <div key={s.id}>
            <div className="ei-snippet-head">
              <h3 className="ei-subhead">{s.title}</h3>
              <U.CopyBtn text={s.code} label={s.btn} cls="text-button" size={12} />
            </div>
            <pre className="ei-code mono">{s.code}</pre>
          </div>
        ))}
      </div>
    </U.ModalShell>
  );
}
