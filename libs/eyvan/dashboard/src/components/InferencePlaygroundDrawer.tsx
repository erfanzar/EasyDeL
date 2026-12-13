// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Copy, Play, Square, Terminal, X } from "lucide-react";
import { useRef, useState } from "react";

import { copyTextToClipboard } from "../lib/clipboard";
import type { InferenceDeploymentRecord } from "../types";
import { Field } from "./ui";

export interface InferencePlaygroundDrawerProps {
  open: boolean;
  deployment: InferenceDeploymentRecord;
  revealedApiKey?: string | null;
  onClose: () => void;
}

export function InferencePlaygroundDrawer({
  open,
  deployment,
  revealedApiKey = null,
  onClose,
}: InferencePlaygroundDrawerProps) {
  const [apiMode, setApiMode] = useState<"openai" | "anthropic">("openai");
  const [systemPrompt, setSystemPrompt] = useState("You are a helpful AI assistant.");
  const [userPrompt, setUserPrompt] = useState("Say hello in one sentence and mention prefix caching.");
  const [maxTokens, setMaxTokens] = useState("256");
  const [apiKeyInput, setApiKeyInput] = useState(revealedApiKey ?? "");
  const [output, setOutput] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<{ replica: string | null; prefixHit: string | null; ttftMs: number | null }>({
    replica: null,
    prefixHit: null,
    ttftMs: null,
  });
  const [copiedSnippet, setCopiedSnippet] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  if (!open) return null;

  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const servedModel = deployment.engine_spec.served_model_name || deployment.engine_spec.model;
  const effectiveKey = apiKeyInput.trim() || revealedApiKey || "<YOUR_DEPLOYMENT_API_KEY>";
  const unifiedBase = `${origin}/inference/v1`;
  const maxTok = Number.parseInt(maxTokens, 10) || 256;

  const curlSnippet =
    apiMode === "openai"
      ? `curl -N ${unifiedBase}/chat/completions \\\n  -H "Authorization: Bearer ${effectiveKey}" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(
          {
            model: servedModel,
            stream: true,
            max_tokens: maxTok,
            messages: [
              { role: "system", content: systemPrompt },
              { role: "user", content: userPrompt },
            ],
          },
        )}'`
      : `curl ${origin}/inference/${deployment.slug}/v1/messages \\\n  -H "x-api-key: ${effectiveKey}" \\\n  -H "anthropic-version: 2023-06-01" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify({ model: servedModel, max_tokens: maxTok, system: systemPrompt, messages: [{ role: "user", content: userPrompt }] })}'`;

  const pythonSnippet = `from openai import OpenAI\n\nclient = OpenAI(\n    base_url="${unifiedBase}",\n    api_key="${effectiveKey}",\n)\nresp = client.chat.completions.create(\n    model="${servedModel}",\n    messages=[{"role": "user", "content": "Hello!"}],\n)\nprint(resp.choices[0].message.content)`;

  const handleRun = async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setRunning(true);
    setError(null);
    setOutput("");
    setMetrics({ replica: null, prefixHit: null, ttftMs: null });
    const started = performance.now();
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      const key = apiKeyInput.trim() || revealedApiKey;
      const slug = encodeURIComponent(deployment.slug);
      const isOpenAI = apiMode === "openai";
      if (isOpenAI) {
        if (key) headers.Authorization = `Bearer ${key}`;
      } else {
        if (key) headers["x-api-key"] = key;
        headers["anthropic-version"] = "2023-06-01";
      }
      const resp = await fetch(`/inference/${slug}/v1/${isOpenAI ? "chat/completions" : "messages"}`, {
        method: "POST",
        headers,
        body: JSON.stringify(
          isOpenAI
            ? {
                model: servedModel,
                stream: true,
                max_tokens: maxTok,
                messages: [
                  ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt }] : []),
                  { role: "user", content: userPrompt },
                ],
              }
            : {
                model: servedModel,
                max_tokens: maxTok,
                system: systemPrompt,
                messages: [{ role: "user", content: userPrompt }],
              },
        ),
        signal: ctrl.signal,
      });
      const replica = resp.headers.get("x-eyvan-replica-id");
      const prefixHit = resp.headers.get("x-eyvan-prefix-hit");
      setMetrics({ replica, prefixHit, ttftMs: isOpenAI ? null : Math.round(performance.now() - started) });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      if (!isOpenAI) {
        const doc = (await resp.json()) as { content?: Array<{ text?: string }> };
        setOutput((doc.content ?? []).map((c) => c.text ?? "").join(""));
        return;
      }
      const reader = resp.body?.getReader();
      if (!reader) return setOutput(await resp.text());
      const decoder = new TextDecoder();
      let buffer = "";
      let firstSeen = false;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!firstSeen) {
          firstSeen = true;
          setMetrics((m) => ({ ...m, ttftMs: Math.round(performance.now() - started) }));
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const raw of lines) {
          const line = raw.trim();
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (!data || data === "[DONE]") continue;
          try {
            const delta = (
              JSON.parse(data) as { choices?: Array<{ delta?: { content?: string; reasoning_content?: string } }> }
            ).choices?.[0]?.delta;
            const piece = (delta?.reasoning_content ?? "") + (delta?.content ?? "");
            if (piece) setOutput((prev) => prev + piece);
          } catch {
            // Ignore keepalive frames.
          }
        }
      }
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError")
        setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setRunning(false);
    }
  };

  const snippets = [
    { id: "curl", title: "cURL", btn: "Copy cURL", code: curlSnippet },
    { id: "python", title: "Python (OpenAI SDK)", btn: "Copy Python", code: pythonSnippet },
  ];

  return (
    <div className="modal-layer" role="presentation">
      <button type="button" className="modal-scrim" aria-label="Close playground" onClick={onClose} />
      <div className="modal inf-drawer" role="dialog" aria-modal="true" aria-label="Live Inference Playground">
        <div className="modal-header">
          <div>
            <h2>
              <Terminal size={16} aria-hidden="true" /> Live Router Playground — {deployment.slug}
            </h2>
            <p className="muted">
              Send requests directly through Eyvan&apos;s prefix-cache &amp; load-aware router and inspect routed
              replica headers.
            </p>
          </div>
          <button type="button" className="icon-button" aria-label="Close" onClick={onClose}>
            <X size={16} aria-hidden="true" />
          </button>
        </div>
        <div className="modal-body inf-form">
          <div className="inf-grid-3">
            <Field label="Protocol">
              <select value={apiMode} onChange={(e) => setApiMode(e.target.value as "openai" | "anthropic")}>
                <option value="openai">OpenAI (/v1/chat/completions SSE)</option>
                <option value="anthropic">Anthropic (/v1/messages)</option>
              </select>
            </Field>
            <Field label="Max Tokens">
              <input
                type="number"
                min={1}
                max={32768}
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
              />
            </Field>
            <Field label="API Key (blank uses session)">
              <input
                type="password"
                value={apiKeyInput}
                placeholder={revealedApiKey ? "Using revealed key" : "Optional Bearer key"}
                onChange={(e) => setApiKeyInput(e.target.value)}
              />
            </Field>
          </div>
          <Field label="System Prompt (prefix-cached across turns)">
            <textarea rows={2} value={systemPrompt} onChange={(e) => setSystemPrompt(e.target.value)} />
          </Field>
          <Field label="User Prompt">
            <textarea rows={3} value={userPrompt} onChange={(e) => setUserPrompt(e.target.value)} />
          </Field>
          <div className="inf-playground-actions">
            {running ? (
              <button type="button" className="button button-secondary" onClick={() => abortRef.current?.abort()}>
                <Square size={13} aria-hidden="true" /> Stop
              </button>
            ) : (
              <button type="button" className="button button-primary" onClick={() => void handleRun()}>
                <Play size={13} aria-hidden="true" /> Send Request
              </button>
            )}
            {metrics.replica && (
              <span className="wf-pill wf-pill-model mono" data-testid="routed-replica-badge">
                Replica: {metrics.replica}
              </span>
            )}
            {metrics.prefixHit !== null && (
              <span className="wf-pill wf-pill-hook mono" data-testid="prefix-hit-badge">
                Prefix Hit: {Math.round(Number(metrics.prefixHit) * 100)}%
              </span>
            )}
            {metrics.ttftMs !== null && <span className="wf-pill mono">TTFT: {metrics.ttftMs} ms</span>}
          </div>
          {error && <div className="panel-note inf-error-note">{error}</div>}
          <div className="inf-output-box">
            <pre className="monospace">{output || (running ? "Streaming…" : "Response will appear here.")}</pre>
          </div>
          <div className="inf-snippets">
            {snippets.map((s) => (
              <div key={s.id}>
                <div className="inf-snippet-head">
                  <strong>{s.title}</strong>
                  <button
                    type="button"
                    className="button button-secondary button-small"
                    onClick={() => void copyTextToClipboard(s.code).then((ok) => ok && setCopiedSnippet(s.id))}
                  >
                    <Copy size={12} aria-hidden="true" /> {copiedSnippet === s.id ? "Copied" : s.btn}
                  </button>
                </div>
                <pre className="monospace inf-code-block">{s.code}</pre>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
