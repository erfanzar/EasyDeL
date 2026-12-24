// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import type * as T from "../types";
import { AssistantHistory, type AssistantHistoryClient } from "./AssistantHistory";
import { AnswerView } from "./AssistantTrace";
import { ResearchPlanCard, ResearchStopNotice } from "./ResearchPlanCard";
import { DOCK_MAX_WIDTH, DOCK_MIN_WIDTH } from "./assistantDockState";
import {
  answerFromSaved,
  applyStreamEvent,
  finishAnswer,
  streamingAnswer,
  type AssistantAnswer,
} from "./assistantStream";
import * as U from "./ui";

export interface AssistantDockClient extends AssistantHistoryClient {
  listAssistantProviders(signal?: AbortSignal): Promise<T.AssistantProviderList>;
  assistantChatStream(
    body: T.AssistantChatStreamInput,
    onEvent: (event: T.AssistantStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void>;
  getAssistantConversation(id: string, signal?: AbortSignal): Promise<T.AssistantConversation>;
  submitAssistantDraft(draft: T.AssistantDraft): Promise<{ id: string }>;
  approveResearchPlan(planId: string): Promise<T.ResearchPlan>;
  stopResearchPlan(planId: string, reason?: string): Promise<T.ResearchStopResult>;
  getResearchPlan?(planId: string, signal?: AbortSignal): Promise<T.ResearchPlan>;
  listTeamRequests(signal?: AbortSignal): Promise<T.TeamRequest[]>;
  resolveTeamRequest(
    requestId: string,
    resolution: "approved" | "declined" | "withdrawn",
    note?: string,
  ): Promise<T.TeamRequest>;
}

export interface AssistantDockProps {
  client: AssistantDockClient;
  open: boolean;
  width: number;
  onWidthChange: (width: number) => void;
  onClose: () => void;
  canAdminister: boolean;
  teamMode: boolean;
  onOpenSettings?: () => void;
  onOpenWorkload?: (workloadId: string) => void;
  providersRevision?: number;
  currentSubject?: string;
}

export const ACTIVE_CONVERSATION_KEY = "eyvan.assistant.active-conversation";
export const SELECTION_KEY = "eyvan.assistant.selection";
export const STARTERS = ["Why is my job pending?", "What's my quota?", "How much TPU do I need to SFT an 8B model?"];
const CAPABILITIES: Array<[Ic.LucideIcon, string]> = [
  [Ic.Hourglass, "Explains why a job is pending, slow or failed"],
  [Ic.Gauge, "Checks quota, budgets and free capacity across fleets"],
  [Ic.SquarePen, "Drafts workloads that run only after you confirm them"],
];

type DraftStatus = "pending" | "confirming" | "submitting" | "submitted" | "dismissed";
export type ChatItem =
  | { kind: "user"; id: string; content: string }
  | AssistantAnswer
  | { kind: "draft"; id: string; draft: T.AssistantDraft; status: DraftStatus; workloadId?: string; error?: string }
  | { kind: "request"; id: string; request: T.TeamRequest }
  | { kind: "plan"; id: string; plan: T.ResearchStopResult<T.ResearchPlanSummary>; saved?: boolean };
type Selection = { provider_id: string; model: string };
type PickerOption = { provider: T.AssistantProvider; model: string; label: string };

let sequence = 0;
const nextId = () => `${Date.now().toString(36)}-${(sequence += 1)}`;
const defaultModel = (p: T.AssistantProvider) =>
  p.models.includes(p.default_model) ? p.default_model : (p.models[0] ?? "");
const safeStore = <V,>(fn: () => V, fb: V): V => {
  try {
    return fn();
  } catch {
    return fb;
  }
};
const readActiveConv = () =>
  safeStore(() => {
    globalThis.sessionStorage?.removeItem("eyvan.assistant.conversation");
    return globalThis.localStorage?.getItem(ACTIVE_CONVERSATION_KEY) || null;
  }, null);
const writeActiveConv = (id: string | null) =>
  safeStore(
    () =>
      id
        ? globalThis.localStorage?.setItem(ACTIVE_CONVERSATION_KEY, id)
        : globalThis.localStorage?.removeItem(ACTIVE_CONVERSATION_KEY),
    undefined,
  );
const loadSelection = (): Selection | null =>
  safeStore(() => {
    const p = JSON.parse(globalThis.localStorage?.getItem(SELECTION_KEY) ?? "null") as Selection | null;
    return p && typeof p.provider_id === "string" && typeof p.model === "string" ? p : null;
  }, null);
const dockAlert = (msg: string | null) =>
  msg ? (
    <div className="dock-alert" role="alert">
      {U.ico(Ic.AlertTriangle, 14)}
      <span>{msg}</span>
    </div>
  ) : null;

export function itemsFromConversation(conversation: T.AssistantConversation): ChatItem[] {
  return conversation.messages.flatMap((s): ChatItem[] =>
    s.role === "user"
      ? [{ kind: "user", id: s.id, content: s.content }]
      : [
          answerFromSaved(s),
          ...(s.drafts ?? []).map(
            (draft, i): ChatItem => ({ kind: "draft", id: `${s.id}-draft-${i}`, draft, status: "pending" }),
          ),
          ...(s.requests ?? []).map(
            (request, i): ChatItem => ({ kind: "request", id: `${s.id}-request-${i}`, request }),
          ),
          ...(s.plans ?? []).map((plan, i): ChatItem => ({ kind: "plan", id: `${s.id}-plan-${i}`, plan, saved: true })),
        ],
  );
}

function ModelPicker({
  providers,
  current,
  onChoose,
}: {
  providers: T.AssistantProvider[];
  current: { provider: T.AssistantProvider; model: string };
  onChoose: (selection: Selection) => void;
}) {
  const [st, patch] = U.usePatch({ open: false, query: "", active: 0 });
  const rootRef = useRef<HTMLDivElement>(null),
    btnRef = useRef<HTMLButtonElement>(null),
    searchRef = useRef<HTMLInputElement>(null);
  const listId = useId();
  const options = useMemo(() => {
    const q = st.query.trim().toLowerCase();
    return providers
      .flatMap((provider) =>
        provider.models.map((model) => ({ provider, model, label: `${provider.name} · ${model}` })),
      )
      .filter((o) => !q || o.label.toLowerCase().includes(q));
  }, [providers, st.query]);
  const groups = useMemo(() => {
    const m = new Map<string, { provider: T.AssistantProvider; options: Array<PickerOption & { index: number }> }>();
    options.forEach((opt, index) => {
      const g = m.get(opt.provider.id) ?? { provider: opt.provider, options: [] };
      g.options.push({ ...opt, index });
      m.set(opt.provider.id, g);
    });
    return [...m.values()];
  }, [options]);

  useEffect(() => {
    if (!st.open) return patch({ query: "" });
    searchRef.current?.focus();
    const onDown = (e: PointerEvent) => !rootRef.current?.contains(e.target as Node) && patch({ open: false });
    globalThis.addEventListener("pointerdown", onDown);
    return () => globalThis.removeEventListener("pointerdown", onDown);
  }, [st.open, patch]);

  useEffect(() => {
    if (!st.open) return;
    const el = document.getElementById(`${listId}-${st.active}`);
    if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ block: "nearest" });
  }, [st.open, st.active, listId]);

  const close = () => {
    patch({ open: false, query: "" });
    btnRef.current?.focus();
  };
  const choose = (opt: PickerOption) => {
    onChoose({ provider_id: opt.provider.id, model: opt.model });
    close();
  };
  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      patch((p) => ({
        active: e.key === "ArrowDown" ? Math.min(options.length - 1, p.active + 1) : Math.max(0, p.active - 1),
      }));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (options[st.active]) choose(options[st.active]);
    }
  };
  const label = `${current.provider.name} · ${current.model}`;

  return (
    <div className="dock-picker" ref={rootRef}>
      <button
        ref={btnRef}
        className="dock-picker-button"
        type="button"
        aria-label="Assistant model"
        aria-haspopup="listbox"
        aria-expanded={st.open}
        title={label}
        onClick={() =>
          patch({
            active: Math.max(
              0,
              options.findIndex((o) => o.label === label),
            ),
            open: !st.open,
          })
        }
      >
        <span className="dock-picker-provider">{current.provider.name}</span>
        <span className="dock-picker-model">{current.model}</span>
        {U.ico(Ic.ChevronDown, 12)}
      </button>
      {st.open && (
        <div className="dock-picker-popover" onKeyDown={onKeyDown}>
          <label className="dock-picker-search">
            {U.ico(Ic.Search, 13)}
            <input
              ref={searchRef}
              role="combobox"
              aria-label="Search models"
              aria-controls={listId}
              aria-expanded="true"
              aria-activedescendant={options[st.active] ? `${listId}-${st.active}` : undefined}
              placeholder="Search provider or model"
              value={st.query}
              onChange={(e) => patch({ query: e.target.value, active: 0 })}
            />
          </label>
          <div className="dock-picker-list" role="listbox" id={listId} aria-label="Assistant models">
            {groups.map((g) => (
              <div key={g.provider.id} role="group" aria-label={g.provider.name}>
                <div className="dock-picker-group" aria-hidden="true">
                  {g.provider.name}
                </div>
                {g.options.map((opt) => {
                  const selected = opt.provider.id === current.provider.id && opt.model === current.model;
                  return (
                    <div
                      key={opt.label}
                      id={`${listId}-${opt.index}`}
                      role="option"
                      aria-selected={selected}
                      aria-label={opt.label}
                      className={U.cx("dock-picker-option", opt.index === st.active && "dock-picker-option-active")}
                      onMouseDown={(e) => e.preventDefault()}
                      onMouseEnter={() => patch({ active: opt.index })}
                      onClick={() => choose(opt)}
                    >
                      <span>{opt.model}</span>
                      {selected && U.ico(Ic.Check, 12)}
                    </div>
                  );
                })}
              </div>
            ))}
            {options.length === 0 && <div className="dock-picker-empty">No models match.</div>}
          </div>
        </div>
      )}
    </div>
  );
}

function DraftCard({
  item,
  onSet,
  onConfirm,
  onOpenWorkload,
}: {
  item: Extract<ChatItem, { kind: "draft" }>;
  onSet: (p: Partial<Extract<ChatItem, { kind: "draft" }>>) => void;
  onConfirm: () => void;
  onOpenWorkload?: (workloadId: string) => void;
}) {
  const { draft } = item,
    where = `${draft.org_id}/${draft.project_id}`;
  return (
    <div
      className={`dock-card dock-card-${item.status}`}
      data-testid="assistant-draft"
      role="group"
      aria-label={`Drafted workload ${draft.spec.name}`}
    >
      <div className="dock-card-title">
        <strong>{draft.spec.name}</strong>
        <span className="dock-card-meta">
          <span>
            Draft for <code>{where}</code>
          </span>
        </span>
      </div>
      <details className="dock-card-spec">
        <summary>Specification</summary>
        <pre>{JSON.stringify(draft.spec, null, 2)}</pre>
      </details>
      {item.error && (
        <p className="dock-card-error" role="alert">
          {item.error}
        </p>
      )}
      <div className="dock-card-actions">
        {item.status === "pending" && (
          <>
            {U.pb("Submit", () => onSet({ status: "confirming", error: undefined }))}
            {U.btn("Dismiss", () => onSet({ status: "dismissed" }))}
          </>
        )}
        {item.status === "confirming" && (
          <>
            <span className="dock-card-confirm">Run it in {where} under your identity?</span>
            {U.pb("Confirm submit", onConfirm)}
            {U.btn("Cancel", () => onSet({ status: "pending" }))}
          </>
        )}
        {item.status === "submitting" && <span role="status">Submitting…</span>}
        {item.status === "submitted" && (
          <>
            <span role="status">Submitted {item.workloadId}</span>
            {onOpenWorkload && item.workloadId && U.btn("Open", () => onOpenWorkload(item.workloadId!))}
          </>
        )}
        {item.status === "dismissed" && <span className="dock-card-meta">Dismissed</span>}
      </div>
    </div>
  );
}

function RequestsPanel({
  client,
  canAdminister,
  revision,
}: {
  client: AssistantDockClient;
  canAdminister: boolean;
  revision: number;
}) {
  const {
    data: requests,
    error: loadError,
    reload,
  } = U.useQuery((sig) => Promise.resolve(client.listTeamRequests(sig)), [client], { rev: revision });
  const [actionError, setActionError] = useState<string | null>(null);
  const error = actionError ?? (loadError ? errorMessage(loadError, "Could not read requests") : null);
  const resolve = async (id: string, resolution: "approved" | "declined" | "withdrawn") => {
    setActionError(null);
    try {
      await client.resolveTeamRequest(id, resolution);
      reload();
    } catch (err) {
      setActionError(errorMessage(err, "The request was not updated"));
    }
  };
  return (
    <div className="dock-requests" role="tabpanel" aria-label="Requests">
      {dockAlert(error)}
      <p className="dock-hint">
        {canAdminister
          ? "Approval does not allocate or reclaim capacity. Approving a held workload releases it for scheduling."
          : "Your capacity and approval requests. File a new request with eyvan requests file or MCP."}
      </p>
      {requests === undefined && !error && <p className="dock-hint">Reading requests…</p>}
      {requests?.length === 0 && (
        <div className="dock-empty">
          {U.ico(Ic.Inbox, 18)}
          <span>No requests.</span>
        </div>
      )}
      {requests?.map((item) => (
        <div key={item.id} className="dock-card" role="group" aria-label={`Request ${item.summary}`}>
          <div className="dock-card-title">
            <strong>{item.summary}</strong>
            <span className={`dock-state dock-state-${item.state}`}>{item.state}</span>
          </div>
          <span className="dock-card-meta">
            <span>{item.kind}</span>
            <span>
              From <code>{item.subject}</code>
            </span>
            {typeof item.details?.held_workload_id === "string" && (
              <span>
                Workload <code>{item.details.held_workload_id}</code>
              </span>
            )}
          </span>
          {item.state === "open" && typeof item.details?.held_workload_id === "string" && (
            <p className="dock-hint">Declining or withdrawing this request cancels the held workload.</p>
          )}
          {item.state === "open" && (
            <div className="dock-card-actions">
              {canAdminister ? (
                <>
                  {U.pb("Approve", () => void resolve(item.id, "approved"))}
                  {U.btn("Decline", () => void resolve(item.id, "declined"))}
                </>
              ) : (
                U.btn("Withdraw", () => void resolve(item.id, "withdrawn"))
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

const DOCK_TABS = [
  { id: "chat", label: "Chat" },
  { id: "requests", label: "Requests" },
] as const;

export function AssistantDock({
  client,
  open,
  width,
  onWidthChange,
  onClose,
  canAdminister,
  teamMode,
  onOpenSettings,
  onOpenWorkload,
  providersRevision = 0,
  currentSubject,
}: AssistantDockProps) {
  const [items, setItems] = useState<ChatItem[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(readActiveConv);
  const [selection, setSelection] = useState<Selection | null>(loadSelection);
  const [st, patch] = U.usePatch({
    view: "chat" as "chat" | "history",
    tab: "chat" as "chat" | "requests",
    historyRevision: 0,
    requestsRevision: 0,
    restoring: false,
    input: "",
    busy: false,
    error: null as string | null,
    title: null as string | null,
  });
  const hintId = useId();

  const abortRef = useRef<AbortController | null>(null),
    answerRef = useRef<string | null>(null),
    loadRef = useRef<AbortController | null>(null),
    conversationRef = useRef<string | null>(conversationId),
    restoredRef = useRef(false),
    logRef = useRef<HTMLDivElement>(null),
    textareaRef = useRef<HTMLTextAreaElement>(null),
    dockRef = useRef<HTMLElement>(null),
    pinnedRef = useRef(true),
    resizeCleanupRef = useRef<(() => void) | null>(null);

  const { data: providerList, error: provLoadErr } = U.useQuery(
    (sig) => Promise.resolve(client.listAssistantProviders(sig)),
    [client],
    { enabled: open, rev: providersRevision },
  );
  const providers = providerList?.providers ?? (provLoadErr ? [] : null);
  const providersError = provLoadErr ? errorMessage(provLoadErr, "Could not read assistant providers") : null;
  const refreshPlan = useMemo(
    () => (client.getResearchPlan ? (id: string, sig: AbortSignal) => client.getResearchPlan!(id, sig) : undefined),
    [client],
  );

  const chooseConversation = useCallback((id: string | null) => {
    conversationRef.current = id;
    setConversationId(id);
    writeActiveConv(id);
  }, []);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      loadRef.current?.abort();
      resizeCleanupRef.current?.();
    },
    [],
  );

  const openConversation = useCallback(
    async (id: string) => {
      loadRef.current?.abort();
      const ctrl = new AbortController();
      loadRef.current = ctrl;
      patch({ restoring: true, error: null });
      try {
        const conv = await client.getAssistantConversation(id, ctrl.signal);
        if (ctrl.signal.aborted) return;
        setItems(itemsFromConversation(conv));
        patch({ title: conv.title || null });
        chooseConversation(conv.id);
      } catch (err) {
        if (ctrl.signal.aborted) return;
        if (err && typeof err === "object" && (err as { status?: unknown }).status === 404) {
          setItems([]);
          chooseConversation(null);
        } else patch({ error: errorMessage(err, "Could not open the chat") });
      } finally {
        if (loadRef.current === ctrl) {
          loadRef.current = null;
          patch({ restoring: false });
        }
      }
    },
    [client, chooseConversation, patch],
  );

  useEffect(() => {
    if (!open || restoredRef.current) return;
    restoredRef.current = true;
    if (conversationRef.current) void openConversation(conversationRef.current);
  }, [open, openConversation]);

  const available = useMemo(
    () => (providers ?? []).filter((p) => p.enabled !== false && p.models.length > 0),
    [providers],
  );
  const current = useMemo(() => {
    const chosen = available.find((p) => p.id === selection?.provider_id);
    if (chosen && selection && chosen.models.includes(selection.model))
      return { provider: chosen, model: selection.model };
    const first = chosen ?? available[0];
    return first ? { provider: first, model: defaultModel(first) } : null;
  }, [available, selection]);

  const close = useCallback(() => {
    onClose();
    globalThis.document?.getElementById("assistant-dock-toggle")?.focus();
  }, [onClose]);

  const mountedOpenRef = useRef(open);
  useEffect(() => {
    if (!open) return void (mountedOpenRef.current = false);
    if (!mountedOpenRef.current) (textareaRef.current ?? dockRef.current)?.focus();
    mountedOpenRef.current = false;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented && !globalThis.document?.querySelector('[aria-modal="true"]'))
        close();
    };
    globalThis.addEventListener("keydown", onKey);
    return () => globalThis.removeEventListener("keydown", onKey);
  }, [open, close]);

  useEffect(() => {
    const log = logRef.current;
    if (!log) return;
    const onScroll = () => (pinnedRef.current = log.scrollHeight - log.scrollTop - log.clientHeight < 48);
    log.addEventListener("scroll", onScroll, { passive: true });
    return () => log.removeEventListener("scroll", onScroll);
  }, [st.view]);

  useEffect(() => {
    if (logRef.current && pinnedRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [items, st.busy, st.view]);

  useEffect(() => {
    const area = textareaRef.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, 200)}px`;
  }, [st.input]);

  const send = async (raw: string) => {
    const text = raw.trim();
    if (!text || st.busy || st.restoring || !current) return;
    pinnedRef.current = true;
    const answerId = nextId();
    setItems((ex) => [...ex, { kind: "user", id: nextId(), content: text }, streamingAnswer(answerId, current.model)]);
    patch({ input: "", busy: true, error: null });
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    answerRef.current = answerId;
    const updateAnswer = (fn: (a: AssistantAnswer) => AssistantAnswer) =>
      setItems((ex) => ex.map((i) => (i.kind === "assistant" && i.id === answerId ? fn(i) : i)));
    const append = (added: ChatItem[]) => setItems((ex) => [...ex, ...added]);
    const seen = { draft: 0, request: 0, plan: 0 };
    const onEvent = (ev: T.AssistantStreamEvent) => {
      if (ctrl.signal.aborted) return;
      if (ev.type === "start") {
        if (ev.conversation_id) chooseConversation(ev.conversation_id);
        if (ev.title) patch({ title: ev.title });
        return updateAnswer((a) => applyStreamEvent(a, ev));
      }
      if (ev.type === "draft") {
        seen.draft++;
        append([{ kind: "draft", id: nextId(), draft: ev.draft, status: "pending" }]);
        return;
      }
      if (ev.type === "request") {
        seen.request++;
        append([{ kind: "request", id: nextId(), request: ev.request }]);
        patch((p) => ({ requestsRevision: p.requestsRevision + 1 }));
        return;
      }
      if (ev.type === "plan") {
        seen.plan++;
        append([{ kind: "plan", id: nextId(), plan: ev.plan }]);
        return;
      }
      updateAnswer((a) => applyStreamEvent(a, ev));
      if (ev.type === "done") {
        const late: ChatItem[] = [
          ...(seen.draft ? [] : (ev.drafts ?? [])).map(
            (draft): ChatItem => ({ kind: "draft", id: nextId(), draft, status: "pending" }),
          ),
          ...(seen.request ? [] : (ev.requests ?? [])).map(
            (request): ChatItem => ({ kind: "request", id: nextId(), request }),
          ),
          ...(seen.plan ? [] : (ev.plans ?? [])).map((plan): ChatItem => ({ kind: "plan", id: nextId(), plan })),
        ];
        if (late.length) append(late);
        if (!seen.request && ev.requests?.length) patch((p) => ({ requestsRevision: p.requestsRevision + 1 }));
      }
    };
    try {
      await client.assistantChatStream(
        {
          message: text,
          ...(conversationRef.current ? { conversation_id: conversationRef.current } : {}),
          provider_id: current.provider.id,
          model: current.model,
        },
        onEvent,
        ctrl.signal,
      );
      if (!ctrl.signal.aborted)
        updateAnswer((a) =>
          a.status === "streaming" ? finishAnswer(a, "error", "The answer ended before the assistant finished.") : a,
        );
    } catch (err) {
      if (!ctrl.signal.aborted)
        updateAnswer((a) =>
          a.status === "streaming" ? finishAnswer(a, "error", errorMessage(err, "The assistant could not answer")) : a,
        );
    } finally {
      if (abortRef.current === ctrl) {
        abortRef.current = answerRef.current = null;
        patch({ busy: false });
      }
      patch((p) => ({ historyRevision: p.historyRevision + 1 }));
    }
  };

  const stop = () => {
    const ctrl = abortRef.current;
    const answerId = answerRef.current;
    abortRef.current = answerRef.current = null;
    ctrl?.abort();
    if (answerId)
      setItems((ex) =>
        ex.map((i) =>
          i.kind === "assistant" && i.id === answerId && i.status === "streaming" ? finishAnswer(i, "stopped") : i,
        ),
      );
    patch({ busy: false });
  };

  const resetConversation = () => {
    stop();
    loadRef.current?.abort();
    loadRef.current = null;
    setItems([]);
    chooseConversation(null);
    patch({ restoring: false, error: null, title: null });
  };

  const updateDraft = (id: string, dp: Partial<Extract<ChatItem, { kind: "draft" }>>) =>
    setItems((ex) => ex.map((i) => (i.id === id && i.kind === "draft" ? { ...i, ...dp } : i)));

  const confirmDraft = async (item: Extract<ChatItem, { kind: "draft" }>) => {
    updateDraft(item.id, { status: "submitting", error: undefined });
    try {
      const created = await client.submitAssistantDraft(item.draft);
      updateDraft(item.id, { status: "submitted", workloadId: created.id });
    } catch (err) {
      updateDraft(item.id, { status: "pending", error: errorMessage(err, "The workload was not submitted") });
    }
  };

  const startResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    resizeCleanupRef.current?.();
    const startX = event.clientX,
      maxW = Math.min(DOCK_MAX_WIDTH, Math.max(DOCK_MIN_WIDTH, Math.floor((globalThis.innerWidth || 1440) * 0.6)));
    const move = (e: PointerEvent) =>
      onWidthChange(Math.min(maxW, Math.max(DOCK_MIN_WIDTH, width + (startX - e.clientX))));
    const end = () => {
      (["pointermove", "pointerup", "pointercancel"] as const).forEach((ev) =>
        globalThis.removeEventListener(ev, ev === "pointermove" ? move : end),
      );
      globalThis.document?.body.classList.remove("dock-resizing");
      resizeCleanupRef.current = null;
    };
    resizeCleanupRef.current = end;
    globalThis.addEventListener("pointermove", move);
    globalThis.addEventListener("pointerup", end);
    globalThis.addEventListener("pointercancel", end);
    globalThis.document?.body.classList.add("dock-resizing");
  };

  const loading = providers === null,
    unconfigured = !loading && available.length === 0,
    showingHistory = st.view === "history" && st.tab === "chat",
    // Without a provider there is nothing to chat with, so only an open conversation keeps these controls.
    chatControls = current !== null || items.length > 0 || showingHistory,
    chatTitle = st.title?.trim() || (items.length ? "Untitled chat" : "New conversation");

  return (
    <aside
      className="assistant-dock"
      id="assistant-dock"
      aria-label="Assistant panel"
      hidden={!open}
      ref={dockRef}
      tabIndex={-1}
    >
      <div
        className="dock-resize"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize assistant panel"
        aria-valuemin={DOCK_MIN_WIDTH}
        aria-valuemax={DOCK_MAX_WIDTH}
        aria-valuenow={width}
        tabIndex={0}
        onPointerDown={startResize}
        onKeyDown={(e) => {
          const d: Record<string, number> = {
            ArrowLeft: width + 16,
            ArrowRight: width - 16,
            Home: DOCK_MIN_WIDTH,
            End: DOCK_MAX_WIDTH,
          };
          if (e.key in d) {
            e.preventDefault();
            onWidthChange(d[e.key]);
          }
        }}
      />
      <header className="dock-header">
        <div className="dock-header-row">
          <h2 className="dock-title">Assistant</h2>
          <span className="dock-header-actions">
            {chatControls &&
              U.btn(
                "New chat",
                () => {
                  resetConversation();
                  patch({ input: "", tab: "chat", view: "chat" });
                  textareaRef.current?.focus();
                },
                { v: "g", cls: "dock-action", icon: Ic.SquarePen, size: 14, title: "Start a new chat" },
              )}
            {U.btn(null, close, { v: "i", icon: Ic.X, size: 16, aria: "Close assistant", title: "Close (Esc)" })}
          </span>
        </div>
        {chatControls && (
          <div className="dock-header-row dock-header-tools">
            <button
              type="button"
              className="dock-conv-button"
              aria-label="Chat history"
              aria-pressed={showingHistory}
              title={showingHistory ? "Back to the conversation" : `${chatTitle}: open saved chats`}
              onClick={() => patch({ tab: "chat", view: showingHistory ? "chat" : "history" })}
            >
              {U.ico(Ic.History, 14)}
              <span className="dock-conv-title">{showingHistory ? "Saved chats" : chatTitle}</span>
              {U.ico(showingHistory ? Ic.ChevronUp : Ic.ChevronDown, 12)}
            </button>
            {current && (
              <ModelPicker
                providers={available}
                current={current}
                onChoose={(c) => {
                  setSelection(c);
                  safeStore(() => globalThis.localStorage?.setItem(SELECTION_KEY, JSON.stringify(c)), undefined);
                }}
              />
            )}
          </div>
        )}
      </header>
      {teamMode &&
        U.segTabs("Assistant views", st.tab, (tab) => patch({ tab }), DOCK_TABS, "tabs dock-tabs", "tab-active")}
      {st.tab === "requests" && teamMode ? (
        <RequestsPanel client={client} canAdminister={canAdminister} revision={st.requestsRevision} />
      ) : showingHistory ? (
        <AssistantHistory
          client={client}
          activeId={conversationId}
          revision={st.historyRevision}
          onOpen={(id) => {
            stop();
            setItems([]);
            patch({ view: "chat" });
            void openConversation(id);
          }}
          onDeleted={(id) => id === conversationRef.current && resetConversation()}
          onRenamed={(id, title) => id === conversationRef.current && patch({ title })}
        />
      ) : (
        <>
          <div className="dock-log" role="log" aria-label="Conversation" ref={logRef}>
            {loading && <p className="dock-hint">Checking whether this plane runs an assistant…</p>}
            {unconfigured && (
              <div className="dock-intro">
                <h3 className="dock-intro-title">No assistant provider is configured yet.</h3>
                <p className="dock-intro-text">
                  Once a model provider is connected, the assistant answers questions about this fleet from live plane
                  data, using your permissions.
                </p>
                <ul className="dock-capabilities">
                  {CAPABILITIES.map(([icon, text]) => (
                    <li key={text}>
                      {U.ico(icon, 14)}
                      <span>{text}</span>
                    </li>
                  ))}
                </ul>
                {providersError && <p className="dock-hint">{providersError}</p>}
                <div className="dock-intro-next">
                  {canAdminister ? (
                    onOpenSettings && U.pb("Set up a provider", onOpenSettings, { icon: Ic.Settings })
                  ) : (
                    <p className="dock-intro-text">Ask a fleet admin to add one.</p>
                  )}
                </div>
              </div>
            )}
            {st.restoring && <p className="dock-hint">Opening chat…</p>}
            {current && items.length === 0 && !st.restoring && (
              <div className="dock-intro">
                <h3 className="dock-intro-title">Ask about this plane</h3>
                <p className="dock-intro-text">
                  Answers come from this plane&apos;s live data with your permissions. The assistant can draft jobs, but
                  nothing runs until you confirm.
                </p>
                <span className="dock-intro-label">Try asking</span>
                <div className="dock-starters" role="group" aria-label="Suggestions">
                  {STARTERS.map((s) =>
                    U.rb(
                      <>
                        <span>{s}</span>
                        {U.ico(Ic.CornerDownLeft, 14)}
                      </>,
                      () => void send(s),
                      "dock-starter",
                      { key: s },
                    ),
                  )}
                </div>
              </div>
            )}
            {items.map((item) => {
              if (item.kind === "user") {
                return (
                  <div key={item.id} className="dock-message dock-message-user">
                    <span className="dock-role">You</span>
                    <div className="dock-user-text">{item.content}</div>
                  </div>
                );
              }
              if (item.kind === "assistant") return <AnswerView key={item.id} answer={item} />;
              if (item.kind === "draft") {
                return (
                  <DraftCard
                    key={item.id}
                    item={item}
                    onSet={(p) => updateDraft(item.id, p)}
                    onConfirm={() => void confirmDraft(item)}
                    onOpenWorkload={onOpenWorkload}
                  />
                );
              }
              if (item.kind === "plan") {
                if (!("budget" in item.plan)) return <ResearchStopNotice key={item.id} receipt={item.plan} dock />;
                const owner = currentSubject === undefined || item.plan.subject === currentSubject;
                return (
                  <ResearchPlanCard
                    key={item.id}
                    plan={item.plan}
                    canApprove={owner}
                    canStop={owner || canAdminister}
                    approve={(planId) => client.approveResearchPlan(planId)}
                    stop={(planId) => client.stopResearchPlan(planId)}
                    refresh={refreshPlan}
                    saved={item.saved}
                    onUpdated={(updated) =>
                      setItems((ex) =>
                        ex.map((e) => {
                          if (e.kind !== "plan" || e.plan.id !== updated.id || !("budget" in e.plan)) return e;
                          return e.id === item.id || !("budget" in updated) ? { ...e, plan: updated } : e;
                        }),
                      )
                    }
                  />
                );
              }
              return (
                <div key={item.id} className="dock-note" data-testid="assistant-request">
                  {U.ico(Ic.Inbox, 12)}
                  <span>
                    Filed a {item.request.kind} request: {item.request.summary} ({item.request.state})
                  </span>
                </div>
              );
            })}
          </div>
          {dockAlert(st.error)}
          {current && (
            <form
              className="dock-composer"
              aria-label="Ask the assistant"
              onSubmit={(e) => {
                e.preventDefault();
                void send(st.input);
              }}
            >
              <textarea
                ref={textareaRef}
                aria-label="Message the assistant"
                aria-describedby={hintId}
                rows={1}
                placeholder="Ask about jobs, quota or capacity"
                value={st.input}
                onChange={(e) => patch({ input: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    void send(st.input);
                  }
                }}
              />
              <div className="dock-composer-bar">
                <span className="dock-composer-hint" id={hintId}>
                  <kbd>Enter</kbd> to send, <kbd>Shift</kbd>+<kbd>Enter</kbd> for a new line
                </span>
                {st.busy
                  ? U.rb("Stop", stop, "dock-send dock-stop", {
                      icon: Ic.CircleStop,
                      size: 14,
                      aria: "Stop generating",
                      title: "Stop generating",
                    })
                  : U.btn("Send", undefined, {
                      v: "r",
                      type: "submit",
                      cls: "dock-send",
                      icon: Ic.ArrowUp,
                      size: 14,
                      aria: "Send message",
                      title: "Send (Enter)",
                      dis: !st.input.trim(),
                    })}
              </div>
            </form>
          )}
        </>
      )}
    </aside>
  );
}
