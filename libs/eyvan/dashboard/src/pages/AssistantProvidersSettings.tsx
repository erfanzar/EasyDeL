// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";

export interface AssistantSettingsClient {
  listAssistantProviders(signal?: AbortSignal): Promise<T.AssistantProviderList>;
  listAssistantPresets(signal?: AbortSignal): Promise<T.AssistantPreset[]>;
  discoverAssistantModels(
    body: T.AssistantModelDiscoveryInput,
    signal?: AbortSignal,
  ): Promise<T.AssistantModelDiscovery>;
  createAssistantProvider(input: T.AssistantProviderInput): Promise<T.AssistantProvider>;
  updateAssistantProvider(id: string, changes: T.AssistantProviderUpdate): Promise<T.AssistantProvider>;
  deleteAssistantProvider(id: string): Promise<{ deleted: string }>;
  startOpenRouterSignIn(body: T.OpenRouterSignInInput): Promise<T.OpenRouterSignInStart>;
  getClaudeCodeStatus(signal?: AbortSignal): Promise<T.ClaudeCodeStatus>;
  startClaudeCodeLogin(): Promise<T.ClaudeCodeLoginStart>;
}

export const DISCOVERY_DEBOUNCE_MS = 500;
export const CLAUDE_CODE_POLL_MS = 3_000;
export const CLAUDE_CODE_POLL_LIMIT_MS = 180_000;

const LOCAL_PRESETS = new Set(["ollama", "lmstudio"]);
const unique = (vals: string[]) => [...new Set(vals.map((v) => v.trim()).filter(Boolean))];
const defaultAssignLocation = (url: string) => globalThis.location.assign(url);
const statusOf = (err: unknown): unknown =>
  err && typeof err === "object" && "status" in err ? (err as { status?: unknown }).status : undefined;

export function claudeCodeStatusText(status: T.ClaudeCodeStatus): string {
  if (!status.installed) return "Claude Code isn't installed on the plane host";
  if (!status.logged_in) return "Not signed in";
  const kind = status.subscription_type?.trim();
  const plan = kind ? (/^claude\b/i.test(kind) ? kind : `Claude ${kind[0].toUpperCase()}${kind.slice(1)}`) : "";
  const tail = [plan, status.auth_method?.trim() ? `via ${status.auth_method.trim()}` : ""].filter(Boolean).join(" ");
  return tail ? `Signed in · ${tail}` : "Signed in";
}

export function presetBadge(preset: T.AssistantPreset): { text: string; tone: "accent" | "ok" | "plain" } {
  if (preset.sign_in) return { text: "Sign in", tone: "accent" };
  return LOCAL_PRESETS.has(preset.id) ? { text: "Local", tone: "ok" } : { text: "Key", tone: "plain" };
}

const presetFor = (p: T.AssistantProvider, byId: Map<string, T.AssistantPreset>): T.AssistantPreset =>
  (p.preset ? byId.get(p.preset) : undefined) ?? {
    id: p.preset ?? "custom",
    label: p.preset ?? "Custom",
    base_url: p.base_url ?? "",
    editable_url: !p.preset,
    key_required: false,
    key_url: null,
    sign_in: null,
    suggested_models: [],
  };

const errBox = (msg: string | null) =>
  msg ? (
    <div className="inline-error" role="alert">
      {S.ico(Ic.AlertTriangle, 14)}
      {msg}
    </div>
  ) : null;

function ClaudeCodeCard({
  client,
  pollMs,
  onStatus,
}: {
  client: AssistantSettingsClient;
  pollMs: number;
  onStatus: (s: T.ClaudeCodeStatus) => void;
}) {
  const [login, setLogin] = useState<{
    url: string | null;
    alreadyRunning: boolean;
    until: number | null;
    timedOut: boolean;
  } | null>(null);
  const startAction = useAsyncAction();
  const onStatusRef = useRef(onStatus);
  onStatusRef.current = onStatus;

  const load = useCallback(
    async (signal: AbortSignal) => {
      const value = await client.getClaudeCodeStatus(signal);
      onStatusRef.current(value);
      if (value.logged_in) setLogin((c) => (c ? { ...c, until: null } : c));
      return value;
    },
    [client],
  );
  const res = usePolledResource(load, { pollMs: login?.until ? pollMs : undefined });

  useEffect(() => {
    if (!login?.until) return;
    const rem = login.until - Date.now();
    if (rem <= 0) return setLogin((c) => (c ? { ...c, until: null, timedOut: true } : c));
    const timer = globalThis.setTimeout(() => setLogin((c) => (c ? { ...c, until: null, timedOut: true } : c)), rem);
    return () => globalThis.clearTimeout(timer);
  }, [login?.until]);

  const signIn = () =>
    void startAction.run(async () => {
      const until = Date.now() + CLAUDE_CODE_POLL_LIMIT_MS;
      try {
        const started = await client.startClaudeCodeLogin();
        setLogin({ url: started.url ?? null, alreadyRunning: false, until, timedOut: false });
      } catch (f) {
        if (statusOf(f) === 409) {
          setLogin((c) => ({ url: c?.url ?? null, alreadyRunning: true, until, timedOut: false }));
          return;
        }
        throw new Error(errorMessage(f, "Could not start the Claude Code sign-in"));
      }
    }, "Could not start the Claude Code sign-in");

  const status = res.data ?? null;
  const error =
    startAction.error ?? (res.error ? errorMessage(res.error, "Could not ask the plane host about Claude Code") : null);
  const signedIn = Boolean(status?.logged_in);

  return (
    <div className="claude-code-card" role="group" aria-label="Claude Code">
      <div className="claude-code-status">
        {status === null ? (
          <span className="field-hint">
            {error ? "Claude Code status unknown" : "Checking Claude Code on the plane host…"}
          </span>
        ) : (
          <strong className={signedIn ? "claude-code-ok" : status.installed ? "" : "claude-code-missing"} role="status">
            {claudeCodeStatusText(status)}
          </strong>
        )}
        {status?.version && <span className="badge-tag">v{status.version}</span>}
      </div>
      {status?.detail && <span className="field-hint">{status.detail}</span>}
      {status && !signedIn && (
        <div className="provider-signin">
          {status.installed && S.uiBtn(Ic.LogIn, "Sign in with Claude", signIn, "primary", startAction.busy)}
          {S.spinBtn("Check again", res.loading, "Check again", res.reload, {
            busyIcon: Ic.LoaderCircle,
            cls: "button button-secondary",
            sz: 13,
          })}
        </div>
      )}
      {login && !signedIn && (
        <div className="claude-code-login">
          {login.url && (
            <a className="button button-secondary" href={login.url} target="_blank" rel="noopener noreferrer">
              Open sign-in page {S.ico(Ic.ExternalLink, 12)}
            </a>
          )}
          <span className="field-hint">
            {login.alreadyRunning ? "A sign-in is already running on the plane host. " : ""}The sign-in completes on the
            plane host.{" "}
            {login.until !== null
              ? "Waiting for it to finish…"
              : login.timedOut
                ? "Still not signed in. Finish the sign-in, then press Check again."
                : ""}
          </span>
        </div>
      )}
      {errBox(error)}
    </div>
  );
}

type DiscoveryState =
  | { state: "idle" | "loading" | "failed" }
  | { state: "done"; source: T.AssistantModelDiscovery["source"]; detail: string | null; count: number };

const discoveryText = (d: DiscoveryState, can: boolean, editUrl: boolean, hasUrl: boolean) =>
  d.state === "loading"
    ? "Asking the provider…"
    : d.state === "done"
      ? d.source === "live"
        ? `${d.count} models from the provider`
        : `Showing suggested models${d.detail ? ` — ${d.detail}` : ""}`
      : can
        ? ""
        : editUrl && !hasUrl
          ? "Enter the base URL to list models."
          : "Paste a key to list models.";

function ProviderForm({
  client,
  preset,
  editing,
  onSaved,
  onCancel,
  assignLocation,
  claudeCodePollMs,
}: {
  client: AssistantSettingsClient;
  preset: T.AssistantPreset;
  editing?: T.AssistantProvider;
  onSaved: (text: string) => void;
  onCancel: () => void;
  assignLocation: (url: string) => void;
  claudeCodePollMs: number;
}) {
  const extraId = useId();
  const signIn = !editing && preset.sign_in === "openrouter";
  const claudeCode = preset.sign_in === "claude-code" || preset.id === "claude-code";
  const [claudeStatus, setClaudeStatus] = useState<T.ClaudeCodeStatus | null>(null);
  const claudeReady = !claudeCode || Boolean(editing) || Boolean(claudeStatus?.logged_in);
  const keyNeeded = !editing && preset.key_required && !claudeCode;
  const [form, patch, setF] = S.usePatch({
    apiKey: "",
    clearKey: false,
    baseUrl: editing?.base_url ?? preset.base_url,
    defaultModel: editing?.default_model ?? "",
    filter: "",
    extra: "",
    name: editing?.name ?? "",
    maxSteps: editing?.max_steps ? String(editing.max_steps) : "",
    showKey: !signIn && !claudeCode,
  });
  const [models, setModels] = useState<string[]>(editing?.models ?? []);
  const [checked, setChecked] = useState<string[]>(editing?.models ?? []);
  const [discovery, setDiscovery] = useState<DiscoveryState>({ state: "idle" });
  const submitAction = useAsyncAction();
  const discoverAbort = useRef<AbortController | null>(null);
  const touched = useRef(Boolean(editing));

  const [url, key] = [form.baseUrl.trim(), form.clearKey ? "" : form.apiKey.trim()];
  const canDiscover = claudeReady && (!preset.editable_url || Boolean(url)) && (!keyNeeded || Boolean(key) || signIn);

  const discover = useCallback(
    async (curKey: string, curUrl: string) => {
      discoverAbort.current?.abort();
      const ctrl = new AbortController();
      discoverAbort.current = ctrl;
      const body: T.AssistantModelDiscoveryInput = {
        ...(editing ? { provider_id: editing.id } : { preset: preset.id }),
        ...(curKey ? { api_key: curKey } : {}),
        ...(preset.editable_url && curUrl && (!editing || curUrl !== (editing.base_url ?? ""))
          ? { base_url: curUrl }
          : {}),
      };
      setDiscovery({ state: "loading" });
      try {
        const res = await client.discoverAssistantModels(body, ctrl.signal);
        if (ctrl.signal.aborted) return;
        setDiscovery({ state: "done", source: res.source, detail: res.detail, count: res.models.length });
        setModels((cur) => unique([...res.models, ...cur]));
        if (!touched.current) {
          const found = new Set(res.models);
          const suggested = preset.suggested_models.filter((m) => found.has(m));
          const init = suggested.length ? suggested : res.models.slice(0, 10);
          setChecked(init);
          patch({ defaultModel: init.includes(form.defaultModel) ? form.defaultModel : (init[0] ?? "") });
        }
      } catch (f) {
        if (ctrl.signal.aborted) return;
        setDiscovery({ state: "failed" });
        submitAction.setError(errorMessage(f, "Could not load the provider's models"));
      }
    },
    [client, editing, form.defaultModel, patch, preset, submitAction],
  );

  useEffect(() => () => discoverAbort.current?.abort(), []);
  useEffect(() => {
    if (editing || !canDiscover) return;
    const delay = Boolean(key) || (preset.editable_url && Boolean(url)) ? DISCOVERY_DEBOUNCE_MS : 0;
    const timer = globalThis.setTimeout(() => void discover(key, url), delay);
    return () => globalThis.clearTimeout(timer);
  }, [canDiscover, discover, editing, key, preset.editable_url, url]);

  const checkedSet = useMemo(() => new Set(checked), [checked]);
  const visible = useMemo(() => {
    const q = form.filter.trim().toLowerCase();
    return q ? models.filter((m) => m.toLowerCase().includes(q)) : models;
  }, [form.filter, models]);
  const chosenDefault = checkedSet.has(form.defaultModel) ? form.defaultModel : (checked[0] ?? "");

  const addModel = () => {
    const m = form.extra.trim();
    if (!m) return;
    touched.current = true;
    setModels((c) => unique([...c, m]));
    setChecked((c) => unique([...c, m]));
    patch({ extra: "" });
  };

  const save = async (e: FormEvent) => {
    e.preventDefault();
    submitAction.clearError();
    if (preset.editable_url && !url) return submitAction.setError("Enter the provider's base URL.");
    if (keyNeeded && !key) return submitAction.setError(`Paste an API key for ${preset.label}.`);
    if (!checked.length) return submitAction.setError("Choose at least one model.");
    const steps = form.maxSteps.trim() ? Number(form.maxSteps.trim()) : undefined;
    if (steps !== undefined && (!Number.isInteger(steps) || steps < 1 || steps > 20))
      return submitAction.setError("Max steps must be a whole number from 1 to 20.");
    const trimmedName = form.name.trim();
    const extra = {
      ...(trimmedName && (!editing || trimmedName !== editing.name) ? { name: trimmedName } : {}),
      ...(preset.editable_url && (!editing || url !== (editing.base_url ?? "")) ? { base_url: url } : {}),
      ...(steps !== undefined && (!editing || steps !== editing.max_steps) ? { max_steps: steps } : {}),
      ...(editing && form.clearKey ? { clear_api_key: true as const } : key ? { api_key: key } : {}),
    };
    await submitAction.run(async () => {
      if (editing)
        await client.updateAssistantProvider(editing.id, { models: checked, default_model: chosenDefault, ...extra });
      else
        await client.createAssistantProvider({
          preset: preset.id,
          models: checked,
          default_model: chosenDefault,
          ...extra,
        });
      patch({ apiKey: "" });
      onSaved(editing ? `${trimmedName || editing.name} saved.` : `${trimmedName || preset.label} added.`);
    }, "The assistant provider was not saved");
  };

  const signInWithOpenRouter = () =>
    void submitAction.run(async () => {
      const body: T.OpenRouterSignInInput = {
        ...(checked.length ? { models: checked, default_model: chosenDefault } : {}),
        ...(form.name.trim() ? { name: form.name.trim() } : {}),
      };
      assignLocation((await client.startOpenRouterSignIn(body)).authorize_url);
    }, "Could not start the OpenRouter sign-in");

  const busy = submitAction.busy;
  const badge = presetBadge(preset);
  const keyHint = (
    <>
      {editing
        ? "Leave empty to keep the stored key."
        : `${preset.key_required ? "" : "Optional for this provider. "}Stored on the plane and never shown again.`}{" "}
      {preset.key_url && (
        <a href={preset.key_url} target="_blank" rel="noopener noreferrer">
          Get a key {S.ico(Ic.ExternalLink, 11)}
        </a>
      )}
    </>
  );

  return (
    <form
      className="provider-form"
      noValidate
      aria-label={editing ? `Edit ${editing.name}` : `Add ${preset.label}`}
      onSubmit={(e) => void save(e)}
    >
      <div className="provider-form-head">
        <strong>{editing ? `Edit ${editing.name}` : preset.label}</strong>
        <span className={`badge-tag badge-tag-${badge.tone}`}>{badge.text}</span>
      </div>

      {signIn && (
        <div className="provider-signin">
          {S.uiBtn(Ic.LogIn, "Sign in with OpenRouter", signInWithOpenRouter, "primary", busy)}
          <span className="field-hint">OpenRouter asks you to approve, then sends you back here.</span>
          {!form.showKey && S.uiBtn(null, "or paste an API key", () => patch({ showKey: true }), "text")}
        </div>
      )}

      {claudeCode && <ClaudeCodeCard client={client} pollMs={claudeCodePollMs} onStatus={setClaudeStatus} />}

      {!claudeCode && (
        <div className="form-grid form-grid-two">
          {form.showKey &&
            S.inp("API key", form.apiKey, setF("apiKey"), {
              id: `${extraId}-key`,
              type: "password",
              autoComplete: "off",
              spellCheck: false,
              ph: editing ? "Stored key is kept when left empty" : preset.key_required ? "Paste your key" : "",
              disabled: busy || form.clearKey,
              hint: keyHint,
            })}
          {S.inp("Base URL", form.baseUrl, setF("baseUrl"), {
            id: `${extraId}-url`,
            type: "url",
            required: preset.editable_url,
            readOnly: !preset.editable_url,
            ph: preset.editable_url ? "https://api.example.com/v1" : "",
            disabled: busy,
            hint: !preset.editable_url ? `Set by the ${preset.label} preset.` : undefined,
          })}
          {editing?.has_api_key &&
            S.check("Remove stored key", form.clearKey, (v) => patch({ clearKey: v, ...(v ? { apiKey: "" } : {}) }), {
              cls: "checkbox-field",
              disabled: busy,
            })}
        </div>
      )}

      {claudeReady && (
        <>
          <div className="provider-models">
            <div className="model-toolbar">
              <strong>Models</strong>
              {S.spinBtn("Load models", discovery.state === "loading", "Load models", () => void discover(key, url), {
                busyIcon: Ic.LoaderCircle,
                cls: "button button-secondary",
                sz: 13,
                disabled: busy || !canDiscover || discovery.state === "loading",
              })}
              <span className="field-hint" role="status">
                {discoveryText(discovery, canDiscover, preset.editable_url, Boolean(url))}
              </span>
              {models.length > 0 && <span className="field-hint">{checked.length} selected</span>}
            </div>
            {models.length > 8 && (
              <input
                className="model-filter"
                aria-label="Filter models"
                placeholder="Filter models"
                value={form.filter}
                onChange={(e) => setF("filter")(e.target.value)}
              />
            )}
            <div className="model-checklist" role="group" aria-label="Models">
              {visible.map((m) => (
                <label key={m} className="model-check" title={m}>
                  <input
                    type="checkbox"
                    checked={checkedSet.has(m)}
                    disabled={busy}
                    onChange={(e) => {
                      touched.current = true;
                      setChecked((c) => (e.target.checked ? unique([...c, m]) : c.filter((x) => x !== m)));
                    }}
                  />
                  <span>{m}</span>
                </label>
              ))}
              {!models.length && <span className="field-hint">No models listed yet.</span>}
              {models.length > 0 && !visible.length && <span className="field-hint">No models match.</span>}
            </div>
            <div className="form-grid form-grid-two">
              {S.sel("Default model", chosenDefault, setF("defaultModel"), checked, {
                disabled: busy || !checked.length,
              })}
              <div className="field">
                <label htmlFor={extraId}>Add model id</label>
                <span className="field-inline">
                  <input
                    id={extraId}
                    placeholder="A model the provider did not list"
                    value={form.extra}
                    disabled={busy}
                    onChange={(e) => setF("extra")(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        addModel();
                      }
                    }}
                  />
                  {S.uiBtn(Ic.Plus, "Add model", addModel, "secondary", !form.extra.trim())}
                </span>
              </div>
            </div>
          </div>

          <details className="provider-advanced">
            <summary>Advanced</summary>
            <div className="form-grid form-grid-two">
              {S.inp("Name", form.name, setF("name"), { ph: preset.label, disabled: busy })}
              {S.inp("Max steps", form.maxSteps, setF("maxSteps"), {
                type: "number",
                min: 1,
                max: 20,
                step: 1,
                ph: "8",
                disabled: busy,
              })}
            </div>
          </details>
        </>
      )}

      {errBox(submitAction.error)}
      <div className="provider-form-actions">
        {(form.showKey || (claudeCode && claudeReady)) && S.submitBtn("Save provider", busy, "Saving…")}
        {S.uiBtn(null, "Cancel", onCancel, "secondary", busy)}
      </div>
    </form>
  );
}

type Mode =
  | { kind: "list" }
  | { kind: "choose" }
  | { kind: "add"; preset: T.AssistantPreset }
  | { kind: "edit"; provider: T.AssistantProvider };

export function AssistantProvidersSettings({
  client,
  onChanged,
  assignLocation = defaultAssignLocation,
  claudeCodePollMs = CLAUDE_CODE_POLL_MS,
}: {
  client: AssistantSettingsClient;
  onChanged?: () => void;
  assignLocation?: (url: string) => void;
  claudeCodePollMs?: number;
}) {
  const [st, patchSt] = S.usePatch({
    mode: { kind: "list" } as Mode,
    notice: null as string | null,
    busyId: null as string | null,
  });
  const rowAction = useAsyncAction();
  const loadProviders = useCallback((s: AbortSignal) => client.listAssistantProviders(s), [client]);
  const loadPresets = useCallback((s: AbortSignal) => client.listAssistantPresets(s), [client]);
  const providersRes = usePolledResource(loadProviders);
  const presetsRes = usePolledResource(loadPresets);

  const list = providersRes.data ?? null;
  const presets = presetsRes.error ? [] : (presetsRes.data ?? null);
  const error =
    rowAction.error ??
    (providersRes.error ? errorMessage(providersRes.error, "Could not read assistant providers") : null) ??
    (presetsRes.error ? errorMessage(presetsRes.error, "Could not read the provider presets") : null);
  const presetById = useMemo(() => new Map((presets ?? []).map((p) => [p.id, p])), [presets]);

  const changed = (notice: string | null) => {
    providersRes.reload();
    patchSt({ notice });
    onChanged?.();
  };
  const act = async (id: string, op: () => Promise<unknown>, done: string) => {
    patchSt({ busyId: id });
    await rowAction.run(async () => {
      await op();
      changed(done);
    }, "The assistant provider was not updated");
    patchSt({ busyId: null });
  };

  const providers = list?.providers ?? [];
  const canManage = list?.can_manage !== false;

  return (
    <S.RegionPanel
      ariaLabel="Assistant providers"
      title="Assistant providers"
      subtitle="The models the fleet assistant can use. Keys stay on the plane and are never shown again."
      actions={
        st.mode.kind === "list" &&
        S.uiBtn(
          Ic.Plus,
          "Add provider",
          () => patchSt({ notice: null, mode: { kind: "choose" } }),
          "primary",
          !canManage || list === null,
        )
      }
    >
      {S.errCard(error, "Provider settings error", {
        wrap: true,
        onDismiss: () => {
          rowAction.clearError();
          providersRes.setError(null);
          presetsRes.setError(null);
        },
      })}
      {st.notice && (
        <p className="panel-note" role="status">
          {st.notice}
        </p>
      )}
      {list !== null && !canManage && (
        <p className="panel-note">Only fleet admins can change the assistant providers.</p>
      )}

      {st.mode.kind === "list" &&
        (list === null ? (
          <p className="panel-note">Reading providers…</p>
        ) : !providers.length ? (
          <p className="panel-note">No assistant provider yet. Add one: pick a provider and paste its API key.</p>
        ) : (
          <ul className="provider-list" aria-label="Configured providers">
            {providers.map((p) => {
              const enabled = p.enabled !== false;
              const disabled = !canManage || st.busyId === p.id;
              return (
                <li key={p.id} className="provider-row" aria-label={p.name}>
                  <div className="provider-row-main">
                    <span className="provider-row-title">
                      <strong>{p.name}</strong>
                      <span className="badge-tag">
                        {(p.preset ? presetById.get(p.preset)?.label : undefined) ?? p.preset ?? "Custom"}
                      </span>
                      <span className={S.cx("badge-tag", p.has_api_key && "badge-tag-ok")}>
                        {p.has_api_key ? "key set" : "no key"}
                      </span>
                    </span>
                    <span className="provider-row-meta">
                      {p.models.length} {p.models.length === 1 ? "model" : "models"} · default {p.default_model || "—"}
                    </span>
                  </div>
                  <div className="provider-row-actions">
                    {S.check(
                      enabled ? "Enabled" : "Disabled",
                      enabled,
                      () =>
                        void act(
                          p.id,
                          () => client.updateAssistantProvider(p.id, { enabled: !enabled }),
                          `${p.name} ${enabled ? "disabled" : "enabled"}.`,
                        ),
                      { cls: "toggle-field", aria: `Enable ${p.name}`, disabled },
                    )}
                    {S.uiBtn(
                      null,
                      "Edit",
                      () => patchSt({ notice: null, mode: { kind: "edit", provider: p } }),
                      "secondary",
                      disabled,
                    )}
                    {S.uiBtn(
                      null,
                      "Delete",
                      () => {
                        if (globalThis.confirm(`Delete assistant provider “${p.name}”? Its stored key is deleted too.`))
                          void act(p.id, () => client.deleteAssistantProvider(p.id), `${p.name} deleted.`);
                      },
                      "secondary",
                      disabled,
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        ))}

      {st.mode.kind === "choose" && (
        <div className="provider-choose">
          <p className="panel-note">Choose a provider. You only need its API key; the rest is filled in.</p>
          {presets === null ? (
            <p className="panel-note">Reading presets…</p>
          ) : (
            <div className="preset-grid" role="group" aria-label="Provider presets">
              {presets.map((preset) => {
                const b = presetBadge(preset);
                return (
                  <button
                    key={preset.id}
                    className="preset-card"
                    type="button"
                    aria-label={preset.label}
                    title={preset.base_url || preset.label}
                    onClick={() => patchSt({ mode: { kind: "add", preset } })}
                  >
                    <span>{preset.label}</span>
                    <span className={`badge-tag badge-tag-${b.tone}`} aria-hidden="true">
                      {b.text}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
          <div className="provider-form-actions provider-choose-actions">
            {S.uiBtn(null, "Cancel", () => patchSt({ mode: { kind: "list" } }))}
          </div>
        </div>
      )}

      {(st.mode.kind === "add" || st.mode.kind === "edit") && (
        <ProviderForm
          key={st.mode.kind === "add" ? `add-${st.mode.preset.id}` : `edit-${st.mode.provider.id}`}
          client={client}
          preset={st.mode.kind === "add" ? st.mode.preset : presetFor(st.mode.provider, presetById)}
          editing={st.mode.kind === "edit" ? st.mode.provider : undefined}
          assignLocation={assignLocation}
          claudeCodePollMs={claudeCodePollMs}
          onCancel={() => patchSt({ mode: { kind: st.mode.kind === "add" ? "choose" : "list" } })}
          onSaved={(text) => {
            patchSt({ mode: { kind: "list" } });
            changed(text);
          }}
        />
      )}
    </S.RegionPanel>
  );
}
