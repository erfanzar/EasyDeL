// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, MessageSquare, Pencil, Trash2 } from "lucide-react";
import { useCallback, useMemo, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { usePolledResource } from "../lib/usePolledResource";
import type { AssistantConversationSummary } from "../types";

export interface AssistantHistoryClient {
  listAssistantConversations(signal?: AbortSignal): Promise<AssistantConversationSummary[]>;
  renameAssistantConversation(id: string, title: string): Promise<AssistantConversationSummary>;
  deleteAssistantConversation(id: string): Promise<{ deleted: string }>;
}

export type HistoryGroup = "Today" | "Yesterday" | "Earlier";
const GROUPS: HistoryGroup[] = ["Today", "Yesterday", "Earlier"];
const DAY_MS = 86_400_000;

export function historyGroup(iso: string, now: Date = new Date()): HistoryGroup {
  const when = Date.parse(iso);
  if (!Number.isFinite(when)) return "Earlier";
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  return when >= today ? "Today" : when >= today - DAY_MS ? "Yesterday" : "Earlier";
}

export function relativeTime(iso: string, now: Date = new Date()): string {
  const when = Date.parse(iso);
  if (!Number.isFinite(when)) return "";
  const s = Math.max(0, Math.round((now.getTime() - when) / 1000));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86_400) return `${Math.floor(s / 3600)} h ago`;
  if (s < 7 * 86_400) return `${Math.floor(s / 86_400)} d ago`;
  return new Date(when).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export const conversationTitle = (c: Pick<AssistantConversationSummary, "title">) => c.title.trim() || "Untitled chat";

export function AssistantHistory({
  client,
  activeId,
  revision,
  onOpen,
  onDeleted,
}: {
  client: AssistantHistoryClient;
  activeId: string | null;
  revision: number;
  onOpen: (id: string) => void;
  onDeleted: (id: string) => void;
}) {
  const loader = useCallback((sig: AbortSignal) => Promise.resolve(client.listAssistantConversations(sig)), [client]);
  const {
    data: conversations,
    setData: setConversations,
    error: loadError,
  } = usePolledResource(loader, {
    refreshRevision: revision,
  });
  const [actionError, setActionError] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const error = actionError ?? (loadError ? errorMessage(loadError, "Could not read your chats") : null);
  const grouped = useMemo(() => {
    const now = new Date();
    return GROUPS.map((group) => ({
      group,
      items: (conversations ?? []).filter((item) => historyGroup(item.updated_at, now) === group),
    })).filter((e) => e.items.length > 0);
  }, [conversations]);

  const rename = async () => {
    if (!renaming) return;
    const title = renaming.title.trim();
    if (!title) return setRenaming(null);
    setBusyId(renaming.id);
    setActionError(null);
    try {
      const saved = await client.renameAssistantConversation(renaming.id, title);
      setConversations((cur) => cur?.map((i) => (i.id === saved.id ? { ...i, ...saved } : i)));
      setRenaming(null);
    } catch (err) {
      setActionError(errorMessage(err, "The chat was not renamed"));
    } finally {
      setBusyId(null);
    }
  };

  const remove = async (id: string) => {
    setBusyId(id);
    setActionError(null);
    try {
      await client.deleteAssistantConversation(id);
      setConversations((cur) => cur?.filter((i) => i.id !== id));
      setConfirming(null);
      onDeleted(id);
    } catch (err) {
      setActionError(errorMessage(err, "The chat was not deleted"));
    } finally {
      setBusyId(null);
    }
  };

  const onEscape = (fn: () => void) => (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      fn();
    }
  };

  const now = new Date();
  return (
    <div className="dock-history" role="region" aria-label="Saved chats">
      {error && (
        <div className="dock-alert" role="alert">
          <AlertTriangle size={14} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}
      {conversations === undefined && !error && <p className="dock-hint">Reading your chats…</p>}
      {conversations?.length === 0 && !error && (
        <div className="dock-empty">
          <MessageSquare size={18} aria-hidden="true" />
          <span>No saved chats yet.</span>
        </div>
      )}
      {grouped.map(({ group, items }) => (
        <div key={group} className="dock-history-group" role="group" aria-label={group}>
          <span className="dock-history-heading" aria-hidden="true">
            {group}
          </span>
          <ul className="dock-history-list">
            {items.map((item) => {
              const title = conversationTitle(item);
              const busy = busyId === item.id;
              const active = item.id === activeId;
              return (
                <li
                  key={item.id}
                  className={`dock-history-item ${active ? "dock-history-item-active" : ""}`}
                  aria-label={title}
                >
                  {renaming?.id === item.id ? (
                    <form
                      className="dock-history-rename"
                      onSubmit={(e) => {
                        e.preventDefault();
                        void rename();
                      }}
                    >
                      <input
                        aria-label="Chat title"
                        autoFocus
                        maxLength={200}
                        value={renaming.title}
                        disabled={busy}
                        onChange={(e) => setRenaming({ id: item.id, title: e.target.value })}
                        onKeyDown={onEscape(() => setRenaming(null))}
                      />
                      <button className="button button-primary" type="submit" disabled={busy}>
                        Save title
                      </button>
                      <button
                        className="button button-secondary"
                        type="button"
                        disabled={busy}
                        onClick={() => setRenaming(null)}
                      >
                        Cancel rename
                      </button>
                    </form>
                  ) : confirming === item.id ? (
                    <div className="dock-history-confirm" onKeyDown={onEscape(() => setConfirming(null))}>
                      <span>Delete this chat?</span>
                      <button
                        className="button button-danger"
                        type="button"
                        disabled={busy}
                        onClick={() => void remove(item.id)}
                      >
                        Confirm delete
                      </button>
                      <button
                        className="button button-secondary"
                        type="button"
                        disabled={busy}
                        autoFocus
                        onClick={() => setConfirming(null)}
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <>
                      <button
                        className="dock-history-open"
                        type="button"
                        aria-label={`Open chat ${title}`}
                        aria-current={active ? "true" : undefined}
                        title={title}
                        onClick={() => onOpen(item.id)}
                      >
                        <span className="dock-history-title">{title}</span>
                        <time className="dock-history-time" dateTime={item.updated_at}>
                          {relativeTime(item.updated_at, now)}
                        </time>
                      </button>
                      <span className="dock-history-actions">
                        <button
                          className="icon-button icon-button-small"
                          type="button"
                          aria-label={`Rename ${title}`}
                          title="Rename"
                          onClick={() => {
                            setConfirming(null);
                            setRenaming({ id: item.id, title: item.title });
                          }}
                        >
                          <Pencil size={12} aria-hidden="true" />
                        </button>
                        <button
                          className="icon-button icon-button-small"
                          type="button"
                          aria-label={`Delete ${title}`}
                          title="Delete"
                          onClick={() => {
                            setRenaming(null);
                            setConfirming(item.id);
                          }}
                        >
                          <Trash2 size={12} aria-hidden="true" />
                        </button>
                      </span>
                    </>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}
