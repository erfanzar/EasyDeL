// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, MessageSquare, Pencil, Trash2 } from "lucide-react";
import { useMemo, type KeyboardEvent } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import type { AssistantConversationSummary } from "../types";
import * as U from "./ui";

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

const onEscape = (fn: () => void) => (e: KeyboardEvent) => {
  if (e.key === "Escape") {
    e.preventDefault();
    e.stopPropagation();
    fn();
  }
};

export function AssistantHistory({
  client,
  activeId,
  revision,
  onOpen,
  onDeleted,
  onRenamed,
}: {
  client: AssistantHistoryClient;
  activeId: string | null;
  revision: number;
  onOpen: (id: string) => void;
  onDeleted: (id: string) => void;
  onRenamed?: (id: string, title: string) => void;
}) {
  const {
    data: conversations,
    setData: setConversations,
    error: loadError,
  } = U.useQuery((sig) => Promise.resolve(client.listAssistantConversations(sig)), [client], { rev: revision });
  const [st, patch] = U.usePatch({
    actionError: null as string | null,
    renaming: null as { id: string; title: string } | null,
    confirming: null as string | null,
    busyId: null as string | null,
  });

  const error = st.actionError ?? (loadError ? errorMessage(loadError, "Could not read your chats") : null);
  const grouped = useMemo(() => {
    const now = new Date();
    return GROUPS.map((group) => ({
      group,
      items: (conversations ?? []).filter((item) => historyGroup(item.updated_at, now) === group),
    })).filter((e) => e.items.length > 0);
  }, [conversations]);

  const runOp = async (id: string, fn: () => Promise<void>, fallback: string) => {
    patch({ busyId: id, actionError: null });
    try {
      await fn();
    } catch (err) {
      patch({ actionError: errorMessage(err, fallback) });
    } finally {
      patch({ busyId: null });
    }
  };

  const rename = async () => {
    if (!st.renaming) return;
    const title = st.renaming.title.trim();
    if (!title) return patch({ renaming: null });
    const { id } = st.renaming;
    await runOp(
      id,
      async () => {
        const saved = await client.renameAssistantConversation(id, title);
        setConversations((cur) => cur?.map((i) => (i.id === saved.id ? { ...i, ...saved } : i)));
        patch({ renaming: null });
        onRenamed?.(saved.id, saved.title);
      },
      "The chat was not renamed",
    );
  };

  const remove = (id: string) =>
    runOp(
      id,
      async () => {
        await client.deleteAssistantConversation(id);
        setConversations((cur) => cur?.filter((i) => i.id !== id));
        patch({ confirming: null });
        onDeleted(id);
      },
      "The chat was not deleted",
    );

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
              const title = conversationTitle(item),
                busy = st.busyId === item.id,
                active = item.id === activeId;
              return (
                <li
                  key={item.id}
                  className={`dock-history-item ${active ? "dock-history-item-active" : ""}`}
                  aria-label={title}
                >
                  {st.renaming?.id === item.id ? (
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
                        value={st.renaming.title}
                        disabled={busy}
                        onChange={(e) => patch({ renaming: { id: item.id, title: e.target.value } })}
                        onKeyDown={onEscape(() => patch({ renaming: null }))}
                      />
                      {U.pb("Save title", undefined, { type: "submit", dis: busy })}
                      {U.btn("Cancel rename", () => patch({ renaming: null }), { dis: busy })}
                    </form>
                  ) : st.confirming === item.id ? (
                    <div className="dock-history-confirm" onKeyDown={onEscape(() => patch({ confirming: null }))}>
                      <span>Delete this chat?</span>
                      {U.btn("Confirm delete", () => void remove(item.id), { v: "d", dis: busy })}
                      <button
                        className="button button-secondary"
                        type="button"
                        disabled={busy}
                        autoFocus
                        onClick={() => patch({ confirming: null })}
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
                        {U.btn(null, () => patch({ confirming: null, renaming: { id: item.id, title: item.title } }), {
                          v: "i",
                          cls: "icon-button-small",
                          icon: Pencil,
                          aria: `Rename ${title}`,
                          title: "Rename",
                        })}
                        {U.btn(null, () => patch({ renaming: null, confirming: item.id }), {
                          v: "i",
                          cls: "icon-button-small",
                          icon: Trash2,
                          aria: `Delete ${title}`,
                          title: "Delete",
                        })}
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
