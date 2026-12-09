// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Copy, Play, Square, Terminal, X } from "lucide-react";
import { useRef, useState } from "react";

import { copyTextToClipboard } from "../lib/clipboard";
import type { InferenceDeploymentRecord } from "../types";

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
  const [routedReplica, setRoutedReplica] = useState<string | null>(null);
  const [prefixHit, setPrefixHit] = useState<string | null>(null);
  const [ttftMs, setTtftMs] = useState<number | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  if (!open) return null;

  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const servedModel = deployment.engine_spec.served_model_name || deployment.engine_spec.model;
  const effectiveKey = apiKeyInput.trim() || revealedApiKey || "<YOUR_DEPLOYMENT_API_KEY>";
  const unifiedBase = `${origin}/inference/v1`;
  const scopedBase = `${origin}/inference/${deployment.slug}/v1`;

  const curlSnippet =
    apiMode === "openai"
      ? `curl -N ${unifiedBase}/chat/completions \\
  -H "Authorization: Bearer ${effectiveKey}" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({
    model: servedModel,
    stream: true,
    max_tokens: Number.parseInt(maxTokens, 10) || 256,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
  })}'`
      : `curl ${scopedBase}/messages \\
  -H "x-api-key: ${effectiveKey}" \\
  -H "anthropic-version: 2023-06-01" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({
    model: servedModel,
    max_tokens: Number.parseInt(maxTokens, 10) || 256,
    system: systemPrompt,
    messages: [{ role: "user", content: userPrompt }],
  })}'`;

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(
    base_url="${unifiedBase}",
    api_key="${effectiveKey}",
)
resp = client.chat.completions.create(
    model="${servedModel}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)`;

  const handleRun = async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setRunning(true);
    setError(null);
    setOutput("");
    setRoutedReplica(null);
    setPrefixHit(null);
    setTtftMs(null);

    const started = performance.now();
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      const key = apiKeyInput.trim() || revealedApiKey;
      if (apiMode === "openai") {
        if (key) headers.Authorization = `Bearer ${key}`;
        const resp = await fetch(`/inference/${encodeURIComponent(deployment.slug)}/v1/chat/completions`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            model: servedModel,
            stream: true,
            max_tokens: Number.parseInt(maxTokens, 10) || 256,
            messages: [
              ...(systemPrompt.trim() ? [{ role: "system", content: systemPrompt }] : []),
              { role: "user", content: userPrompt },
            ],
          }),
          signal: ctrl.signal,
        });
        setRoutedReplica(resp.headers.get("x-eyvan-replica-id"));
        setPrefixHit(resp.headers.get("x-eyvan-prefix-hit"));
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
        }
        const reader = resp.body?.getReader();
        if (!reader) {
          setOutput(await resp.text());
          return;
        }
        const decoder = new TextDecoder();
        let buffer = "";
        let firstSeen = false;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!firstSeen) {
            firstSeen = true;
            setTtftMs(Math.round(performance.now() - started));
          }
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (!data || data === "[DONE]") continue;
            try {
              const parsed = JSON.parse(data) as {
                choices?: Array<{ delta?: { content?: string; reasoning_content?: string } }>;
              };
              const delta = parsed.choices?.[0]?.delta;
              const piece = (delta?.reasoning_content ?? "") + (delta?.content ?? "");
              if (piece) setOutput((prev) => prev + piece);
            } catch {
              // Ignore non-JSON keepalive frames
            }
          }
        }
      } else {
        if (key) headers["x-api-key"] = key;
        headers["anthropic-version"] = "2023-06-01";
        const resp = await fetch(`/inference/${encodeURIComponent(deployment.slug)}/v1/messages`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            model: servedModel,
            max_tokens: Number.parseInt(maxTokens, 10) || 256,
            system: systemPrompt,
            messages: [{ role: "user", content: userPrompt }],
          }),
          signal: ctrl.signal,
        });
        setRoutedReplica(resp.headers.get("x-eyvan-replica-id"));
        setPrefixHit(resp.headers.get("x-eyvan-prefix-hit"));
        setTtftMs(Math.round(performance.now() - started));
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
        }
        const doc = (await resp.json()) as { content?: Array<{ text?: string }> };
        setOutput((doc.content ?? []).map((c) => c.text ?? "").join(""));
      }
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : "Request failed");
      }
    } finally {
      setRunning(false);
    }
  };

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
            <label className="field">
              <span>Protocol</span>
              <select value={apiMode} onChange={(e) => setApiMode(e.target.value as "openai" | "anthropic")}>
                <option value="openai">OpenAI (/v1/chat/completions SSE)</option>
                <option value="anthropic">Anthropic (/v1/messages)</option>
              </select>
            </label>
            <label className="field">
              <span>Max Tokens</span>
              <input
                type="number"
                min={1}
                max={32768}
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
              />
            </label>
            <label className="field">
              <span>API Key (blank uses session)</span>
              <input
                type="password"
                value={apiKeyInput}
                placeholder={revealedApiKey ? "Using revealed key" : "Optional Bearer key"}
                onChange={(e) => setApiKeyInput(e.target.value)}
              />
            </label>
          </div>

          <label className="field">
            <span>System Prompt (prefix-cached across turns)</span>
            <textarea rows={2} value={systemPrompt} onChange={(e) => setSystemPrompt(e.target.value)} />
          </label>

          <label className="field">
            <span>User Prompt</span>
            <textarea rows={3} value={userPrompt} onChange={(e) => setUserPrompt(e.target.value)} />
          </label>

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
            {routedReplica && (
              <span className="wf-pill wf-pill-model mono" data-testid="routed-replica-badge">
                Replica: {routedReplica}
              </span>
            )}
            {prefixHit !== null && (
              <span className="wf-pill wf-pill-hook mono" data-testid="prefix-hit-badge">
                Prefix Hit: {Math.round(Number(prefixHit) * 100)}%
              </span>
            )}
            {ttftMs !== null && <span className="wf-pill mono">TTFT: {ttftMs} ms</span>}
          </div>

          {error && <div className="panel-note inf-error-note">{error}</div>}

          <div className="inf-output-box">
            <pre className="monospace">{output || (running ? "Streaming…" : "Response will appear here.")}</pre>
          </div>

          <div className="inf-snippets">
            <div className="inf-snippet-head">
              <strong>cURL</strong>
              <button
                type="button"
                className="button button-secondary button-small"
                onClick={() => {
                  void copyTextToClipboard(curlSnippet).then((ok) => {
                    if (ok) setCopiedSnippet("curl");
                  });
                }}
              >
                <Copy size={12} aria-hidden="true" /> {copiedSnippet === "curl" ? "Copied" : "Copy cURL"}
              </button>
            </div>
            <pre className="monospace inf-code-block">{curlSnippet}</pre>

            <div className="inf-snippet-head">
              <strong>Python (OpenAI SDK)</strong>
              <button
                type="button"
                className="button button-secondary button-small"
                onClick={() => {
                  void copyTextToClipboard(pythonSnippet).then((ok) => {
                    if (ok) setCopiedSnippet("python");
                  });
                }}
              >
                <Copy size={12} aria-hidden="true" /> {copiedSnippet === "python" ? "Copied" : "Copy Python"}
              </button>
            </div>
            <pre className="monospace inf-code-block">{pythonSnippet}</pre>
          </div>
        </div>
      </div>
    </div>
  );
}
