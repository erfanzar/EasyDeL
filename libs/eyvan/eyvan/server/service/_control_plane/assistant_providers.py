# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Assistant LLM providers configured by fleet admins (write-only sealed API keys)."""

from __future__ import annotations

import secrets
import typing as tp

from eyvan.identity.assistant_keys import AssistantKeyError, AssistantKeySealer, validate_api_key
from eyvan.records import AssistantProviderRecord
from eyvan.server.service._control_plane import shared as _sh

MAX_ASSISTANT_PROVIDERS = 32


def _ap_event(actor: str, provider: AssistantProviderRecord, action: str) -> _sh.AuditEvent:
    return _sh.build_audit_event(
        actor=actor,
        entity_type="assistant_provider",
        entity_id=provider.id,
        action=action,
        payload={
            "name": provider.name,
            "base_url": provider.base_url,
            "models": list(provider.models),
            "default_model": provider.default_model,
            "enabled": provider.enabled,
            "api_key_set": provider.api_key_ciphertext is not None,
        },
    )


def _clean_models(models: tp.Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name.strip() for name in models if name.strip()))


class AssistantProvidersMixin:
    """Transactional assistant-provider operations."""

    assistant_sealer: AssistantKeySealer | None = None

    def _require_provider_admin(self, principal: _sh.Principal) -> None:
        if not self.can_manage_assistant_providers(principal):
            raise _sh.AuthorizationError(f"{principal.subject!r} may not configure assistant providers")

    def can_manage_assistant_providers(self, principal: _sh.Principal) -> bool:
        return bool(self.authorizer.allows(principal, _sh.Permission.MANAGE_FLEET))

    def _sealer(self) -> AssistantKeySealer:
        if self.assistant_sealer is None:
            raise _sh.UnavailableError("this plane has no server secret to protect assistant provider keys")
        return self.assistant_sealer

    def _seal_key(self, provider_id: str, api_key: str) -> str:
        return self._sealer().seal(provider_id, validate_api_key(api_key))

    def _ap_open_key(self, provider: AssistantProviderRecord) -> str | None:
        if provider.api_key_ciphertext is None:
            return None
        try:
            return self._sealer().open(provider.id, provider.api_key_ciphertext)
        except AssistantKeyError as exc:
            raise _sh.UnavailableError(str(exc)) from None

    @staticmethod
    async def _refuse_duplicate_name(tx: _sh.RepositorySession, name: str, *, keep: str | None = None) -> None:
        for existing in await tx.list_assistant_providers():
            if existing.id != keep and existing.name.lower() == name.lower():
                raise _sh.ConflictError(f"an assistant provider named {name!r} already exists")

    async def _save_provider(
        self,
        tx: _sh.RepositorySession,
        actor: str,
        provider: AssistantProviderRecord,
        action: str,
        *,
        keep: str | None = None,
    ) -> AssistantProviderRecord:
        await self._refuse_duplicate_name(tx, provider.name, keep=keep)
        await tx.put_assistant_provider(provider)
        await tx.append_event(_ap_event(actor, provider, action))
        return provider

    async def list_assistant_providers(self, principal: _sh.Principal) -> list[AssistantProviderRecord]:
        async with _sh.read_view(self.repository) as tx:
            providers = await tx.list_assistant_providers()
        return providers if self.can_manage_assistant_providers(principal) else [p for p in providers if p.enabled]

    async def create_assistant_provider(
        self,
        principal: _sh.Principal,
        *,
        name: str,
        base_url: str,
        models: tp.Sequence[str],
        api_key: str | None = None,
        default_model: str | None = None,
        max_steps: int = 6,
        enabled: bool = True,
        preset: str | None = None,
    ) -> AssistantProviderRecord:
        self._require_provider_admin(principal)
        provider_id = f"aprv_{secrets.token_hex(8)}"
        cleaned = _clean_models(models)
        try:
            ciphertext = self._seal_key(provider_id, api_key) if api_key else None
            provider = AssistantProviderRecord(
                id=provider_id,
                name=name.strip(),
                preset=preset,
                base_url=base_url.strip().rstrip("/"),
                models=cleaned,
                default_model=(default_model or "").strip() or (cleaned[0] if cleaned else ""),
                max_steps=max_steps,
                enabled=enabled,
                api_key_ciphertext=ciphertext,
                created_by=principal.subject,
            )
        except ValueError as exc:
            raise _sh.InputError(str(exc)) from None
        async with self.repository.transaction() as tx:
            if len(await tx.list_assistant_providers()) >= MAX_ASSISTANT_PROVIDERS:
                raise _sh.ConflictError(f"at most {MAX_ASSISTANT_PROVIDERS} assistant providers may be configured")
            return await self._save_provider(tx, principal.subject, provider, "assistant_provider.created")

    async def update_assistant_provider(
        self,
        principal: _sh.Principal,
        provider_id: str,
        *,
        name: str | None = None,
        base_url: str | None = None,
        models: tp.Sequence[str] | None = None,
        default_model: str | None = None,
        max_steps: int | None = None,
        enabled: bool | None = None,
        api_key: str | None = None,
        clear_api_key: bool = False,
    ) -> AssistantProviderRecord:
        self._require_provider_admin(principal)
        if api_key and clear_api_key:
            raise _sh.InputError("send either a new api_key or clear_api_key, not both")
        async with self.repository.transaction() as tx:
            current = _sh.require_record(await tx.get_assistant_provider(provider_id), "assistant provider", provider_id)
            new_models = _clean_models(models) if models is not None else current.models
            new_default = (default_model or "").strip() or current.default_model
            if new_default not in new_models and new_models and not default_model:
                new_default = new_models[0]
            update: dict[str, tp.Any] = {
                "name": name.strip() if name is not None else current.name,
                "base_url": base_url.strip().rstrip("/") if base_url is not None else current.base_url,
                "models": new_models,
                "default_model": new_default,
                "max_steps": max_steps if max_steps is not None else current.max_steps,
                "enabled": enabled if enabled is not None else current.enabled,
                "updated_at": _sh.utcnow(),
            }
            try:
                if clear_api_key:
                    update["api_key_ciphertext"] = None
                elif api_key:
                    update["api_key_ciphertext"] = self._seal_key(provider_id, api_key)
                updated = AssistantProviderRecord.model_validate({**current.model_dump(), **update})
            except ValueError as exc:
                raise _sh.InputError(str(exc)) from None
            return await self._save_provider(
                tx, principal.subject, updated, "assistant_provider.updated", keep=provider_id
            )

    async def delete_assistant_provider(self, principal: _sh.Principal, provider_id: str) -> None:
        self._require_provider_admin(principal)
        async with self.repository.transaction() as tx:
            current = _sh.require_record(await tx.get_assistant_provider(provider_id), "assistant provider", provider_id)
            await tx.delete_assistant_provider(provider_id)
            await tx.append_event(_ap_event(principal.subject, current, "assistant_provider.deleted"))

    async def assistant_provider_key(
        self, principal: _sh.Principal, provider_id: str
    ) -> tuple[AssistantProviderRecord, str | None]:
        self._require_provider_admin(principal)
        async with _sh.read_view(self.repository) as tx:
            current = _sh.require_record(await tx.get_assistant_provider(provider_id), "assistant provider", provider_id)
        return current, self._ap_open_key(current)

    async def resolve_assistant_provider(
        self, principal: _sh.Principal, *, provider_id: str | None, model: str | None
    ) -> tuple[AssistantProviderRecord, str, str | None]:
        providers = [p for p in await self.list_assistant_providers(principal) if p.enabled]
        if provider_id is None:
            if not providers:
                raise _sh.NotFoundError("no assistant provider is configured; a fleet admin can add one")
            chosen = providers[0]
        else:
            chosen = next((p for p in providers if p.id == provider_id), None)
            if chosen is None:
                raise _sh.NotFoundError(f"assistant provider {provider_id!r} is not available")
        selected = model or chosen.default_model
        if selected not in chosen.models:
            raise _sh.InputError(f"model {selected!r} is not offered by assistant provider {chosen.name!r}")
        return chosen, selected, self._ap_open_key(chosen)


__all__ = ("MAX_ASSISTANT_PROVIDERS", "AssistantProvidersMixin")
