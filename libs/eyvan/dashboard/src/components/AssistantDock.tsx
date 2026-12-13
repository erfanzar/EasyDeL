// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  ArrowUp,
  Check,
  ChevronDown,
  CircleStop,
  History,
  Inbox,
  MessageSquarePlus,
  Search,
  Sparkles,
  X,
} from "lucide-react";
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
import { usePolledResource } from "../lib/usePolledResource";
import type {
  AssistantChatStreamInput,
  AssistantConversation,
  AssistantDraft,
  AssistantProvider,
  AssistantProviderList,
  AssistantStreamEvent,
  ResearchPlan,
  ResearchPlanSummary,
  TeamRequest,
} from "../types";
import { AssistantHistory, type AssistantHistoryClient } from "./AssistantHistory";
import { AnswerView } from "./AssistantTrace";
import { ResearchPlanCard } from "./ResearchPlanCard";
import { DOCK_MAX_WIDTH, DOCK_MIN_WIDTH } from "./assistantDockState";
import {
  answerFromSaved,
  applyStreamEvent,
  finishAnswer,
  streamingAnswer,
  type AssistantAnswer,
} from "./assistantStream";

export interface AssistantDockClient extends AssistantHistoryClient {
  listAssistantProviders(signal?: AbortSignal): Promise<AssistantProviderList>;
  assistantChatStream(
    body: AssistantChatStreamInput,
    onEvent: (event: AssistantStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void>;
  getAssistantConversation(id: string, signal?: AbortSignal): Promise<AssistantConversation>;
  submitAssistantDraft(draft: AssistantDraft): Promise<{ id: string }>;
  approveResearchPlan(planId: string): Promise<ResearchPlan>;
  stopResearchPlan(planId: string, reason?: string): Promise<ResearchPlan>;
  getResearchPlan?(planId: string, signal?: AbortSignal): Promise<ResearchPlan>;
  listTeamRequests(signal?: AbortSignal): Promise<TeamRequest[]>;
  resolveTeamRequest(
    requestId: string,
    resolution: "approved" | "declined" | "withdrawn",
    note?: string,
  ): Promise<TeamRequest>;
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
const LEGACY_CONVERSATION_KEY = "eyvan.assistant.conversation";
export const SELECTION_KEY = "eyvan.assistant.selection";

export const STARTERS = [
  "How much TPU do I need to SFT an 8B model?",
  "Why is my job pending?",
  "What's my quota?",
  "Which fleets can I use right now?",
];

type DraftStatus = "pending" | "confirming" | "submitting" | "submitted" | "dismissed";

export type ChatItem =
  | { kind: "user"; id: string; content: string }
  | AssistantAnswer
  | { kind: "draft"; id: string; draft: AssistantDraft; status: DraftStatus; workloadId?: string; error?: string }
  | { kind: "request"; id: string; request: TeamRequest }
  | { kind: "plan"; id: string; plan: ResearchPlanSummary; saved?: boolean };

type Selection = { provider_id: string; model: string };
type PickerOption = { provider: AssistantProvider; model: string; label: string };

let sequence = 0;
const nextId = () => `${Date.now().toString(36)}-${(sequence += 1)}`;
const statusOf = (err: unknown) =>
  err && typeof err === "object" && "status" in err ? (err as { status?: unknown }).status : undefined;
const defaultModel = (p: AssistantProvider) =>
  p.models.includes(p.default_model) ? p.default_model : (p.models[0] ?? "");

const safeStorage = <T,>(fn: () => T, fallback: T): T => {
  try {
    return fn();
  } catch {
    return fallback;
  }
};

const readActiveConversation = () =>
  safeStorage(() => {
    globalThis.sessionStorage?.removeItem(LEGACY_CONVERSATION_KEY);
    return globalThis.localStorage?.getItem(ACTIVE_CONVERSATION_KEY) || null;
  }, null);

const writeActiveConversation = (id: string | null) =>
  safeStorage(() => {
    if (id) globalThis.localStorage?.setItem(ACTIVE_CONVERSATION_KEY, id);
    else globalThis.localStorage?.removeItem(ACTIVE_CONVERSATION_KEY);
  }, undefined);

const loadSelection = (): Selection | null =>
  safeStorage(() => {
    const parsed = JSON.parse(globalThis.localStorage?.getItem(SELECTION_KEY) ?? "null") as Selection | null;
    return parsed && typeof parsed.provider_id === "string" && typeof parsed.model === "string" ? parsed : null;
  }, null);

const saveSelection = (sel: Selection) =>
  safeStorage(() => globalThis.localStorage?.setItem(SELECTION_KEY, JSON.stringify(sel)), undefined);

export function itemsFromConversation(conversation: AssistantConversation): ChatItem[] {
  return conversation.messages.flatMap((saved): ChatItem[] =>
    saved.role === "user"
      ? [{ kind: "user", id: saved.id, content: saved.content }]
      : [
          answerFromSaved(saved),
          ...(saved.drafts ?? []).map(
            (draft, i): ChatItem => ({ kind: "draft", id: `${saved.id}-draft-${i}`, draft, status: "pending" }),
          ),
          ...(saved.requests ?? []).map(
            (request, i): ChatItem => ({ kind: "request", id: `${saved.id}-request-${i}`, request }),
          ),
          ...(saved.plans ?? []).map(
            (plan, i): ChatItem => ({ kind: "plan", id: `${saved.id}-plan-${i}`, plan, saved: true }),
          ),
        ],
  );
}

function ModelPicker({
  providers,
  current,
  onChoose,
}: {
  providers: AssistantProvider[];
  current: { provider: AssistantProvider; model: string };
  onChoose: (selection: Selection) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listId = useId();

  const options = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return providers
      .flatMap((provider) =>
        provider.models.map((model) => ({ provider, model, label: `${provider.name} · ${model}` })),
      )
      .filter((o) => !needle || o.label.toLowerCase().includes(needle));
  }, [providers, query]);

  const groups = useMemo(() => {
    const map = new Map<string, { provider: AssistantProvider; options: Array<PickerOption & { index: number }> }>();
    options.forEach((opt, index) => {
      const g = map.get(opt.provider.id) ?? { provider: opt.provider, options: [] };
      g.options.push({ ...opt, index });
      map.set(opt.provider.id, g);
    });
    return [...map.values()];
  }, [options]);

  useEffect(() => {
    if (!open) return setQuery("");
    searchRef.current?.focus();
    const onPointerDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    globalThis.addEventListener("pointerdown", onPointerDown);
    return () => globalThis.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const el = document.getElementById(`${listId}-${active}`);
    if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ block: "nearest" });
  }, [open, active, listId]);

  const close = () => {
    setOpen(false);
    setQuery("");
    buttonRef.current?.focus();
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
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((v) => Math.min(options.length - 1, v + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((v) => Math.max(0, v - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (options[active]) choose(options[active]);
    }
  };
  const label = `${current.provider.name} · ${current.model}`;

  return (
    <div className="dock-picker" ref={rootRef}>
      <button
        ref={buttonRef}
        className="dock-picker-button"
        type="button"
        aria-label="Assistant model"
        aria-haspopup="listbox"
        aria-expanded={open}
        title={label}
        onClick={() => {
          setActive(
            Math.max(
              0,
              options.findIndex((o) => o.label === label),
            ),
          );
          setOpen((v) => !v);
        }}
      >
        <span className="dock-picker-provider">{current.provider.name}</span>
        <span className="dock-picker-sep" aria-hidden="true">
          ·
        </span>
        <span className="dock-picker-model">{current.model}</span>
        <ChevronDown size={12} aria-hidden="true" />
      </button>
      {open && (
        <div className="dock-picker-popover" onKeyDown={onKeyDown}>
          <label className="dock-picker-search">
            <Search size={13} aria-hidden="true" />
            <input
              ref={searchRef}
              role="combobox"
              aria-label="Search models"
              aria-controls={listId}
              aria-expanded="true"
              aria-activedescendant={options[active] ? `${listId}-${active}` : undefined}
              placeholder="Search provider or model"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setActive(0);
              }}
            />
          </label>
          <div className="dock-picker-list" role="listbox" id={listId} aria-label="Assistant models">
            {groups.map((group) => (
              <div key={group.provider.id} role="group" aria-label={group.provider.name}>
                <div className="dock-picker-group" aria-hidden="true">
                  {group.provider.name}
                </div>
                {group.options.map((opt) => {
                  const selected = opt.provider.id === current.provider.id && opt.model === current.model;
                  return (
                    <div
                      key={opt.label}
                      id={`${listId}-${opt.index}`}
                      role="option"
                      aria-selected={selected}
                      aria-label={opt.label}
                      className={`dock-picker-option ${opt.index === active ? "dock-picker-option-active" : ""}`}
                      onMouseDown={(e) => e.preventDefault()}
                      onMouseEnter={() => setActive(opt.index)}
                      onClick={() => choose(opt)}
                    >
                      <span>{opt.model}</span>
                      {selected && <Check size={12} aria-hidden="true" />}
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
  onRequestSubmit,
  onCancel,
  onConfirm,
  onDismiss,
  onOpenWorkload,
}: {
  item: Extract<ChatItem, { kind: "draft" }>;
  onRequestSubmit: () => void;
  onCancel: () => void;
  onConfirm: () => void;
  onDismiss: () => void;
  onOpenWorkload?: (workloadId: string) => void;
}) {
  const { draft } = item;
  const where = `${draft.org_id}/${draft.project_id}`;
  return (
    <div
      className={`dock-card dock-card-${item.status}`}
      data-testid="assistant-draft"
      role="group"
      aria-label={`Drafted workload ${draft.spec.name}`}
    >
      <div className="dock-card-title">
        <strong>{draft.spec.name}</strong>
        <span className="dock-card-meta">draft · {where}</span>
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
            <button className="button button-primary" type="button" onClick={onRequestSubmit}>
              Submit
            </button>
            <button className="button button-secondary" type="button" onClick={onDismiss}>
              Dismiss
            </button>
          </>
        )}
        {item.status === "confirming" && (
          <>
            <span className="dock-card-confirm">Run it in {where} under your identity?</span>
            <button className="button button-primary" type="button" onClick={onConfirm}>
              Confirm submit
            </button>
            <button className="button button-secondary" type="button" onClick={onCancel}>
              Cancel
            </button>
          </>
        )}
        {item.status === "submitting" && <span role="status">Submitting…</span>}
        {item.status === "submitted" && (
          <>
            <span role="status">Submitted {item.workloadId}</span>
            {onOpenWorkload && item.workloadId && (
              <button
                className="button button-secondary"
                type="button"
                onClick={() => onOpenWorkload(item.workloadId!)}
              >
                Open
              </button>
            )}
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
  const loader = useCallback((sig: AbortSignal) => Promise.resolve(client.listTeamRequests(sig)), [client]);
  const { data: requests, error: loadError, reload } = usePolledResource(loader, { refreshRevision: revision });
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
      {error && (
        <div className="dock-alert" role="alert">
          <AlertTriangle size={14} aria-hidden="true" />
          {error}
        </div>
      )}
      <p className="dock-hint">
        {canAdminister
          ? "Capacity and approval requests to the fleet admins."
          : "Your capacity and approval requests. Ask the assistant to file one."}
      </p>
      {requests === undefined && !error && <p className="dock-hint">Reading requests…</p>}
      {requests?.length === 0 && (
        <div className="dock-empty">
          <Inbox size={18} aria-hidden="true" />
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
            {item.kind} · from {item.subject}
            {typeof item.details?.held_workload_id === "string" ? ` · holds ${item.details.held_workload_id}` : ""}
          </span>
          {item.state === "open" && (
            <div className="dock-card-actions">
              {canAdminister ? (
                <>
                  <button
                    className="button button-primary"
                    type="button"
                    onClick={() => void resolve(item.id, "approved")}
                  >
                    Approve
                  </button>
                  <button
                    className="button button-secondary"
                    type="button"
                    onClick={() => void resolve(item.id, "declined")}
                  >
                    Decline
                  </button>
                </>
              ) : (
                <button
                  className="button button-secondary"
                  type="button"
                  onClick={() => void resolve(item.id, "withdrawn")}
                >
                  Withdraw
                </button>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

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
  const [conversationId, setConversationId] = useState<string | null>(readActiveConversation);
  const [view, setView] = useState<"chat" | "history">("chat");
  const [historyRevision, setHistoryRevision] = useState(0);
  const [restoring, setRestoring] = useState(false);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection | null>(loadSelection);
  const [tab, setTab] = useState<"chat" | "requests">("chat");
  const [requestsRevision, setRequestsRevision] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const answerRef = useRef<string | null>(null);
  const loadRef = useRef<AbortController | null>(null);
  const conversationRef = useRef<string | null>(conversationId);
  const restoredRef = useRef(false);
  const logRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const dockRef = useRef<HTMLElement>(null);
  const pinnedToBottomRef = useRef(true);
  const resizeCleanupRef = useRef<(() => void) | null>(null);

  const providersLoader = useCallback(
    (sig: AbortSignal) => Promise.resolve(client.listAssistantProviders(sig)),
    [client],
  );
  const { data: providerList, error: provLoadErr } = usePolledResource(providersLoader, {
    enabled: open,
    refreshRevision: providersRevision,
  });
  const providers = providerList?.providers ?? (provLoadErr ? [] : null);
  const providersError = provLoadErr ? errorMessage(provLoadErr, "Could not read assistant providers") : null;

  const refreshPlan = useMemo(
    () =>
      client.getResearchPlan ? (planId: string, sig: AbortSignal) => client.getResearchPlan!(planId, sig) : undefined,
    [client],
  );

  const chooseConversation = useCallback((id: string | null) => {
    conversationRef.current = id;
    setConversationId(id);
    writeActiveConversation(id);
  }, []);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      resizeCleanupRef.current?.();
    },
    [],
  );

  const openConversation = useCallback(
    async (id: string) => {
      loadRef.current?.abort();
      const controller = new AbortController();
      loadRef.current = controller;
      setRestoring(true);
      setError(null);
      try {
        const conversation = await client.getAssistantConversation(id, controller.signal);
        if (controller.signal.aborted) return;
        setItems(itemsFromConversation(conversation));
        chooseConversation(conversation.id);
      } catch (err) {
        if (controller.signal.aborted) return;
        if (statusOf(err) === 404) {
          setItems([]);
          chooseConversation(null);
        } else {
          setError(errorMessage(err, "Could not open the chat"));
        }
      } finally {
        if (loadRef.current === controller) {
          loadRef.current = null;
          setRestoring(false);
        }
      }
    },
    [client, chooseConversation],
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
    if (!open) {
      mountedOpenRef.current = false;
      return;
    }
    if (!mountedOpenRef.current) (textareaRef.current ?? dockRef.current)?.focus();
    mountedOpenRef.current = false;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented || globalThis.document?.querySelector('[aria-modal="true"]')) return;
      close();
    };
    globalThis.addEventListener("keydown", onKeyDown);
    return () => globalThis.removeEventListener("keydown", onKeyDown);
  }, [open, close]);

  useEffect(() => {
    const log = logRef.current;
    if (!log) return;
    const onScroll = () => {
      pinnedToBottomRef.current = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
    };
    log.addEventListener("scroll", onScroll, { passive: true });
    return () => log.removeEventListener("scroll", onScroll);
  }, [view]);

  useEffect(() => {
    if (logRef.current && pinnedToBottomRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [items, busy, view]);

  useEffect(() => {
    const area = textareaRef.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, 200)}px`;
  }, [input]);

  const send = async (raw: string) => {
    const text = raw.trim();
    if (!text || busy || restoring || !current) return;
    pinnedToBottomRef.current = true;
    const answerId = nextId();
    setItems((ex) => [...ex, { kind: "user", id: nextId(), content: text }, streamingAnswer(answerId, current.model)]);
    setInput("");
    setBusy(true);
    setError(null);
    const controller = new AbortController();
    abortRef.current = controller;
    answerRef.current = answerId;
    const updateAnswer = (change: (a: AssistantAnswer) => AssistantAnswer) =>
      setItems((ex) => ex.map((i) => (i.kind === "assistant" && i.id === answerId ? change(i) : i)));
    const append = (added: ChatItem[]) => setItems((ex) => [...ex, ...added]);
    let draftsSeen = 0;
    let requestsSeen = 0;
    let plansSeen = 0;
    const onEvent = (event: AssistantStreamEvent) => {
      if (controller.signal.aborted) return;
      if (event.type === "start") {
        if (event.conversation_id) chooseConversation(event.conversation_id);
        return updateAnswer((a) => applyStreamEvent(a, event));
      }
      if (event.type === "draft") {
        draftsSeen += 1;
        return append([{ kind: "draft", id: nextId(), draft: event.draft, status: "pending" }]);
      }
      if (event.type === "request") {
        requestsSeen += 1;
        append([{ kind: "request", id: nextId(), request: event.request }]);
        return setRequestsRevision((v) => v + 1);
      }
      if (event.type === "plan") {
        plansSeen += 1;
        return append([{ kind: "plan", id: nextId(), plan: event.plan }]);
      }
      if (event.type === "done") {
        updateAnswer((a) => applyStreamEvent(a, event));
        const late: ChatItem[] = [
          ...(draftsSeen ? [] : (event.drafts ?? [])).map(
            (draft): ChatItem => ({ kind: "draft", id: nextId(), draft, status: "pending" }),
          ),
          ...(requestsSeen ? [] : (event.requests ?? [])).map(
            (request): ChatItem => ({ kind: "request", id: nextId(), request }),
          ),
          ...(plansSeen ? [] : (event.plans ?? [])).map((plan): ChatItem => ({ kind: "plan", id: nextId(), plan })),
        ];
        if (late.length) append(late);
        if (!requestsSeen && event.requests?.length) setRequestsRevision((v) => v + 1);
        return;
      }
      updateAnswer((a) => applyStreamEvent(a, event));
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
        controller.signal,
      );
      if (!controller.signal.aborted) {
        updateAnswer((a) =>
          a.status === "streaming" ? finishAnswer(a, "error", "The answer ended before the assistant finished.") : a,
        );
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        updateAnswer((a) =>
          a.status === "streaming" ? finishAnswer(a, "error", errorMessage(err, "The assistant could not answer")) : a,
        );
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        answerRef.current = null;
        setBusy(false);
      }
      setHistoryRevision((v) => v + 1);
    }
  };

  const stop = () => {
    const controller = abortRef.current;
    const answerId = answerRef.current;
    abortRef.current = null;
    answerRef.current = null;
    controller?.abort();
    if (answerId) {
      setItems((ex) =>
        ex.map((i) =>
          i.kind === "assistant" && i.id === answerId && i.status === "streaming" ? finishAnswer(i, "stopped") : i,
        ),
      );
    }
    setBusy(false);
  };

  const resetConversation = () => {
    stop();
    loadRef.current?.abort();
    loadRef.current = null;
    setRestoring(false);
    setItems([]);
    chooseConversation(null);
    setError(null);
  };

  const updateDraft = (id: string, patch: Partial<Extract<ChatItem, { kind: "draft" }>>) =>
    setItems((ex) => ex.map((i) => (i.id === id && i.kind === "draft" ? { ...i, ...patch } : i)));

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
    const startX = event.clientX;
    const startWidth = width;
    const maxW = Math.min(DOCK_MAX_WIDTH, Math.max(DOCK_MIN_WIDTH, Math.floor((globalThis.innerWidth || 1440) * 0.6)));
    const move = (e: PointerEvent) =>
      onWidthChange(Math.min(maxW, Math.max(DOCK_MIN_WIDTH, startWidth + (startX - e.clientX))));
    const end = () => {
      globalThis.removeEventListener("pointermove", move);
      globalThis.removeEventListener("pointerup", end);
      globalThis.removeEventListener("pointercancel", end);
      globalThis.document?.body.classList.remove("dock-resizing");
      resizeCleanupRef.current = null;
    };
    resizeCleanupRef.current = end;
    globalThis.addEventListener("pointermove", move);
    globalThis.addEventListener("pointerup", end);
    globalThis.addEventListener("pointercancel", end);
    globalThis.document?.body.classList.add("dock-resizing");
  };

  const loading = providers === null;
  const unconfigured = !loading && available.length === 0;
  const showingHistory = view === "history" && tab === "chat";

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
          const delta: Record<string, number> = {
            ArrowLeft: width + 16,
            ArrowRight: width - 16,
            Home: DOCK_MIN_WIDTH,
            End: DOCK_MAX_WIDTH,
          };
          if (e.key in delta) {
            e.preventDefault();
            onWidthChange(delta[e.key]);
          }
        }}
      />
      <header className="dock-header">
        <span className="dock-title">
          <Sparkles size={14} aria-hidden="true" />
          <span>Assistant</span>
        </span>
        {current && (
          <ModelPicker
            providers={available}
            current={current}
            onChoose={(c) => {
              setSelection(c);
              saveSelection(c);
            }}
          />
        )}
        <span className="dock-header-actions">
          <button
            className={`icon-button ${showingHistory ? "icon-button-active" : ""}`}
            type="button"
            aria-label="Chat history"
            aria-pressed={showingHistory}
            title="Chat history"
            onClick={() => {
              setTab("chat");
              setView(showingHistory ? "chat" : "history");
            }}
          >
            <History size={15} aria-hidden="true" />
          </button>
          <button
            className="icon-button"
            type="button"
            aria-label="New chat"
            title="New chat"
            onClick={() => {
              resetConversation();
              setInput("");
              setTab("chat");
              setView("chat");
              textareaRef.current?.focus();
            }}
          >
            <MessageSquarePlus size={15} aria-hidden="true" />
          </button>
          <button
            className="icon-button"
            type="button"
            aria-label="Close assistant"
            title="Close (Esc)"
            onClick={close}
          >
            <X size={15} aria-hidden="true" />
          </button>
        </span>
      </header>
      {teamMode && (
        <div className="tabs dock-tabs" role="tablist" aria-label="Assistant views">
          {(["chat", "requests"] as const).map((t) => (
            <button
              key={t}
              type="button"
              role="tab"
              aria-selected={tab === t}
              className={tab === t ? "tab-active" : ""}
              onClick={() => setTab(t)}
            >
              {t === "chat" ? "Chat" : "Requests"}
            </button>
          ))}
        </div>
      )}

      {tab === "requests" && teamMode ? (
        <RequestsPanel client={client} canAdminister={canAdminister} revision={requestsRevision} />
      ) : showingHistory ? (
        <AssistantHistory
          client={client}
          activeId={conversationId}
          revision={historyRevision}
          onOpen={(id) => {
            stop();
            setItems([]);
            setView("chat");
            void openConversation(id);
          }}
          onDeleted={(id) => {
            if (id === conversationRef.current) resetConversation();
          }}
        />
      ) : (
        <>
          <div className="dock-log" role="log" aria-label="Conversation" ref={logRef}>
            {loading && <p className="dock-hint">Checking whether this plane runs an assistant…</p>}
            {unconfigured && (
              <div className="dock-empty dock-empty-setup">
                <Sparkles size={20} aria-hidden="true" />
                <strong>No assistant provider is configured yet.</strong>
                {providersError && <span className="dock-hint">{providersError}</span>}
                {canAdminister ? (
                  onOpenSettings && (
                    <button className="button button-primary" type="button" onClick={onOpenSettings}>
                      Set up a provider
                    </button>
                  )
                ) : (
                  <span>Ask a fleet admin to add one.</span>
                )}
              </div>
            )}
            {restoring && <p className="dock-hint">Opening chat…</p>}
            {current && items.length === 0 && !restoring && (
              <div className="dock-welcome">
                <Sparkles size={20} aria-hidden="true" />
                <strong>Ask about this plane</strong>
                <span className="dock-hint">
                  Answers come from this plane&apos;s data with your permissions. It drafts jobs; nothing runs until you
                  confirm.
                </span>
                <div className="dock-starters" role="group" aria-label="Suggestions">
                  {STARTERS.map((s) => (
                    <button key={s} className="dock-starter" type="button" onClick={() => void send(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {items.map((item) => {
              if (item.kind === "user") {
                return (
                  <div key={item.id} className="dock-message dock-message-user">
                    <div className="dock-bubble">{item.content}</div>
                  </div>
                );
              }
              if (item.kind === "assistant") return <AnswerView key={item.id} answer={item} />;
              if (item.kind === "draft") {
                return (
                  <DraftCard
                    key={item.id}
                    item={item}
                    onRequestSubmit={() => updateDraft(item.id, { status: "confirming", error: undefined })}
                    onCancel={() => updateDraft(item.id, { status: "pending" })}
                    onConfirm={() => void confirmDraft(item)}
                    onDismiss={() => updateDraft(item.id, { status: "dismissed" })}
                    onOpenWorkload={onOpenWorkload}
                  />
                );
              }
              if (item.kind === "plan") {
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
                        ex.map((e) => (e.id === item.id && e.kind === "plan" ? { ...e, plan: updated } : e)),
                      )
                    }
                  />
                );
              }
              return (
                <div key={item.id} className="dock-note" data-testid="assistant-request">
                  <Inbox size={12} aria-hidden="true" />
                  <span>
                    Filed a {item.request.kind} request: {item.request.summary} ({item.request.state})
                  </span>
                </div>
              );
            })}
          </div>
          {error && (
            <div className="dock-alert" role="alert">
              <AlertTriangle size={14} aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}
          {current && (
            <form
              className="dock-composer"
              aria-label="Ask the assistant"
              onSubmit={(e) => {
                e.preventDefault();
                void send(input);
              }}
            >
              <textarea
                ref={textareaRef}
                aria-label="Message the assistant"
                rows={1}
                placeholder="Ask about fleets, quota, sizing…"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    void send(input);
                  }
                }}
              />
              {busy ? (
                <button
                  className="dock-send dock-stop"
                  type="button"
                  aria-label="Stop generating"
                  title="Stop"
                  onClick={stop}
                >
                  <CircleStop size={15} aria-hidden="true" />
                </button>
              ) : (
                <button
                  className="dock-send"
                  type="submit"
                  aria-label="Send message"
                  title="Send (Enter)"
                  disabled={!input.trim()}
                >
                  <ArrowUp size={15} aria-hidden="true" />
                </button>
              )}
            </form>
          )}
        </>
      )}
    </aside>
  );
}
