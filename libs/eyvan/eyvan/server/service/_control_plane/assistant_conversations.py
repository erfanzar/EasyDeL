# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Users' saved assistant conversations (strictly owner-scoped and bounded)."""

from __future__ import annotations

import secrets
import typing as tp

from eyvan.records import (
    MAX_CONVERSATION_MESSAGE_CHARS,
    MAX_CONVERSATION_MESSAGES,
    MAX_CONVERSATION_TRACE_ITEMS,
    AssistantConversationRecord,
    AssistantMessageRecord,
)
from eyvan.server.service._control_plane import shared as _sh

MAX_CONVERSATIONS_PER_USER = 200
_TITLE_CHARS = 80


def conversation_title(first_message: str) -> str:
    words = " ".join(first_message.split())
    if not words:
        return "New chat"
    return words if len(words) <= _TITLE_CHARS else words[: _TITLE_CHARS - 1].rstrip() + "…"


def new_message_id() -> str:
    return f"msg_{secrets.token_hex(8)}"


def new_conversation_id() -> str:
    return f"conv_{secrets.token_hex(8)}"


def clip_message(text: str) -> str:
    return text if len(text) <= MAX_CONVERSATION_MESSAGE_CHARS else text[: MAX_CONVERSATION_MESSAGE_CHARS - 1] + "…"


def clip_trace(items: tp.Sequence[dict[str, tp.Any]]) -> tuple[dict[str, tp.Any], ...]:
    return tuple(items[-MAX_CONVERSATION_TRACE_ITEMS:])


class AssistantConversationsMixin:
    """Owner-only conversation storage for the assistant."""

    async def _owned_conversation(
        self, tx: tp.Any, principal: _sh.Principal, conversation_id: str
    ) -> AssistantConversationRecord:
        record = await tx.get_assistant_conversation(conversation_id)
        if record is None or record.subject != principal.subject:
            raise _sh.NotFoundError(f"conversation {conversation_id!r} not found")
        return tp.cast(AssistantConversationRecord, record)

    async def list_assistant_conversations(self, principal: _sh.Principal) -> list[AssistantConversationRecord]:
        async with _sh.read_view(self.repository) as tx:
            return list(await tx.list_assistant_conversations(subject=principal.subject))

    async def get_assistant_conversation(
        self, principal: _sh.Principal, conversation_id: str
    ) -> AssistantConversationRecord:
        async with _sh.read_view(self.repository) as tx:
            return await self._owned_conversation(tx, principal, conversation_id)

    async def start_assistant_conversation(
        self,
        principal: _sh.Principal,
        *,
        first_message: str,
        org_id: str,
        project_id: str,
        provider_id: str | None,
        model: str | None,
        messages: tp.Sequence[AssistantMessageRecord] = (),
        conversation_id: str | None = None,
    ) -> AssistantConversationRecord:
        record = AssistantConversationRecord(
            id=conversation_id or new_conversation_id(),
            subject=principal.subject,
            title=conversation_title(first_message),
            org_id=org_id,
            project_id=project_id,
            provider_id=provider_id,
            model=model,
            messages=tuple(messages)[-MAX_CONVERSATION_MESSAGES:],
        )
        async with self.repository.transaction() as tx:
            owned = await tx.list_assistant_conversations(subject=principal.subject)
            for stale in owned[MAX_CONVERSATIONS_PER_USER - 1 :]:
                await tx.delete_assistant_conversation(stale.id)
            await tx.put_assistant_conversation(record)
        return record

    async def append_assistant_messages(
        self,
        principal: _sh.Principal,
        conversation_id: str,
        messages: tp.Sequence[AssistantMessageRecord],
        *,
        provider_id: str | None = None,
        model: str | None = None,
    ) -> AssistantConversationRecord:
        async with self.repository.transaction() as tx:
            current = await self._owned_conversation(tx, principal, conversation_id)
            update: dict[str, tp.Any] = {
                "messages": (*current.messages, *messages)[-MAX_CONVERSATION_MESSAGES:],
                "updated_at": _sh.utcnow(),
            }
            if provider_id is not None:
                update["provider_id"] = provider_id
            if model is not None:
                update["model"] = model
            updated = current.model_copy(update=update)
            AssistantConversationRecord.model_validate(updated.model_dump())
            await tx.put_assistant_conversation(updated)
            return updated

    async def rename_assistant_conversation(
        self, principal: _sh.Principal, conversation_id: str, *, title: str
    ) -> AssistantConversationRecord:
        if not (cleaned := " ".join(title.split())):
            raise _sh.InputError("a conversation title cannot be empty")
        async with self.repository.transaction() as tx:
            current = await self._owned_conversation(tx, principal, conversation_id)
            try:
                updated = AssistantConversationRecord.model_validate(
                    {**current.model_dump(), "title": cleaned[:200], "updated_at": _sh.utcnow()}
                )
            except ValueError as exc:
                raise _sh.InputError(str(exc)) from None
            await tx.put_assistant_conversation(updated)
            return updated

    async def delete_assistant_conversation(self, principal: _sh.Principal, conversation_id: str) -> None:
        async with self.repository.transaction() as tx:
            await self._owned_conversation(tx, principal, conversation_id)
            await tx.delete_assistant_conversation(conversation_id)


__all__ = (
    "MAX_CONVERSATIONS_PER_USER",
    "AssistantConversationsMixin",
    "clip_message",
    "clip_trace",
    "conversation_title",
    "new_conversation_id",
    "new_message_id",
)
