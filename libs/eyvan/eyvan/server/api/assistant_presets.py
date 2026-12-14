# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Built-in assistant provider presets, live model discovery and OpenRouter sign-in."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import secrets
import time
import typing as tp
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from eyvan.records import ASSISTANT_MODEL_PATTERN, CLAUDE_CODE_BASE_URL, Principal, utcnow
from eyvan.server.service.errors import EyvanServiceError

if tp.TYPE_CHECKING:
    import httpx

    from eyvan.config import EyvanSettings
    from eyvan.server.service import ControlPlaneService

logger = logging.getLogger(__name__)
_Obj: tp.TypeAlias = dict[str, tp.Any]
DISCOVERY_TIMEOUT_S, MAX_DISCOVERED_MODELS, MAX_PROVIDER_MODELS = 15.0, 1000, 32
OPENROUTER_AUTHORIZE_URL = "https://openrouter.ai/auth"
OPENROUTER_KEY_EXCHANGE_URL = "https://openrouter.ai/api/v1/auth/keys"
SIGN_IN_TTL_S, MAX_PENDING_SIGN_INS, SETTINGS_REDIRECT, CLAUDE_CODE_PRESET = 600, 64, "/#/settings", "claude-code"


@dataclass(frozen=True, slots=True)
class AssistantPreset:
    id: str
    label: str
    base_url: str
    key_required: bool = True
    editable_url: bool = False
    key_url: str | None = None
    sign_in: str | None = None
    suggested_models: tuple[str, ...] = ()

    def document(self) -> _Obj:
        return {**asdict(self), "suggested_models": list(self.suggested_models)}


_PRESET_TABLE = """
openrouter|OpenRouter|openrouter.ai/api/v1|openrouter.ai/keys|\
anthropic/claude-sonnet-4,openai/gpt-4.1,z-ai/glm-4.6,moonshotai/kimi-k2|signin=openrouter
claude-code|Claude Code||claude.com/product/claude-code|sonnet,opus,haiku|nokey,signin=claude-code
openai|OpenAI|api.openai.com/v1|platform.openai.com/api-keys|gpt-4.1,gpt-4.1-mini|
zai-coding|Z.ai GLM Coding Plan|api.z.ai/api/coding/paas/v4|z.ai/manage-apikey/apikey-list|glm-4.6,glm-4.5-air|
zai|Z.ai API|api.z.ai/api/paas/v4|z.ai/manage-apikey/apikey-list|glm-4.6,glm-4.5-air|
bigmodel-coding|BigModel GLM Coding Plan (China)|open.bigmodel.cn/api/coding/paas/v4|\
open.bigmodel.cn/usercenter/apikeys|glm-4.6,glm-4.5-air|
kimi-code|Kimi Code|api.kimi.com/coding/v1|www.kimi.com/coding|kimi-for-coding|
moonshot|Moonshot (Kimi API)|api.moonshot.ai/v1|platform.moonshot.ai/console/api-keys||
deepseek|DeepSeek|api.deepseek.com/v1|platform.deepseek.com/api_keys|deepseek-chat,deepseek-reasoner|
groq|Groq|api.groq.com/openai/v1|console.groq.com/keys||
xai|xAI (Grok)|api.x.ai/v1|console.x.ai||
gemini|Google Gemini|generativelanguage.googleapis.com/v1beta/openai|\
aistudio.google.com/apikey|gemini-2.5-pro,gemini-2.5-flash|
mistral|Mistral|api.mistral.ai/v1|console.mistral.ai/api-keys|mistral-large-latest|
together|Together AI|api.together.xyz/v1|api.together.ai/settings/api-keys||
fireworks|Fireworks|api.fireworks.ai/inference/v1|fireworks.ai/account/api-keys||
cerebras|Cerebras|api.cerebras.ai/v1|cloud.cerebras.ai||
qwen|Qwen (DashScope)|dashscope.aliyuncs.com/compatible-mode/v1|dashscope.console.aliyun.com/apiKey|qwen-plus,qwen-max|
minimax|MiniMax|api.minimax.io/v1|www.minimax.io||
ollama|Ollama|http://localhost:11434/v1|||nokey,edit
lmstudio|LM Studio|http://localhost:1234/v1|||nokey,edit
custom|Custom (OpenAI-compatible)||||nokey,edit
"""


def _parse_preset(line: str) -> AssistantPreset:
    pid, label, base, kurl, models, flags = line.split("|")
    fset = set(flags.split(",")) if flags else set()
    signin = next((f.removeprefix("signin=") for f in fset if f.startswith("signin=")), None)
    url = base if (not base or "://" in base) else f"https://{base}"
    key_url = (kurl if "://" in kurl else f"https://{kurl}") if kurl else None
    sug = tuple(models.split(",")) if models else ()
    return AssistantPreset(pid, label, url, "nokey" not in fset, "edit" in fset, key_url, signin, sug)


PRESETS: tuple[AssistantPreset, ...] = tuple(_parse_preset(line) for line in _PRESET_TABLE.strip().splitlines())
PRESETS_BY_ID: dict[str, AssistantPreset] = {p.id: p for p in PRESETS}


class ModelDiscoveryError(RuntimeError):
    """The provider's model list could not be read; the message never carries a key."""


class OpenRouterExchangeError(RuntimeError):
    """The code could not be exchanged; the message carries no code, verifier or key."""


def _bad(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, detail)


def _preset_or_400(preset_id: str | None) -> AssistantPreset | None:
    if not preset_id:
        return None
    if (preset := PRESETS_BY_ID.get(preset_id)) is None:
        raise _bad(f"unknown assistant preset {preset_id!r}")
    return preset


def resolve_base_url(preset: AssistantPreset | None, base_url: str | None) -> str:
    given = (base_url or "").strip().rstrip("/")
    if preset and preset.id == CLAUDE_CODE_PRESET:
        if given and given != CLAUDE_CODE_BASE_URL:
            raise _bad("Claude Code runs as the plane host's own CLI and takes no base URL")
        return CLAUDE_CODE_BASE_URL
    if preset and not preset.editable_url:
        if given and given != preset.base_url:
            raise _bad(f"{preset.label} has a fixed base URL; choose the custom preset for another endpoint")
        return preset.base_url
    if not (url := given or (preset.base_url if preset else "")):
        raise _bad("base_url is required for this provider")
    return url


async def _httpx_req(method: str, url: str, err_cls: type[RuntimeError], who: str, **kw: tp.Any) -> httpx.Response:
    import httpx

    transport = kw.pop("transport", None)
    try:
        async with httpx.AsyncClient(timeout=DISCOVERY_TIMEOUT_S, transport=transport) as client:
            return await client.request(method, url, **kw)
    except httpx.HTTPError as exc:
        raise err_cls(f"{who} is unreachable ({type(exc).__name__})") from None


async def discover_models(base_url: str, api_key: str | None, *, transport: tp.Any = None) -> list[str]:
    hdrs = {"Accept": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    url = f"{base_url.rstrip('/')}/models"
    resp = await _httpx_req("GET", url, ModelDiscoveryError, "the provider", headers=hdrs, transport=transport)
    if resp.status_code in {401, 403}:
        raise ModelDiscoveryError("the provider rejected the API key")
    if resp.status_code != 200:
        raise ModelDiscoveryError(f"the provider answered HTTP {resp.status_code} for its model list")
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    items = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ModelDiscoveryError("the provider returned an unreadable model list")
    raws = (item.get("id") if isinstance(item, dict) else item for item in items)
    pat = ASSISTANT_MODEL_PATTERN
    found = {mid for r in raws if isinstance(r, str) and re.fullmatch(pat, mid := r.removeprefix("models/"))}
    return sorted(found)[:MAX_DISCOVERED_MODELS]


async def _claude_code_model_list(executable: str | None) -> tuple[list[str], str, str | None]:
    from eyvan.server.api.assistant_claude_code import claude_code_models, find_claude_executable

    try:
        return (await claude_code_models(executable or find_claude_executable()))[:MAX_DISCOVERED_MODELS], "live", None
    except ModelDiscoveryError as exc:
        return list(PRESETS_BY_ID[CLAUDE_CODE_PRESET].suggested_models), "suggested", str(exc)


async def provider_creation_fields(service: ControlPlaneService, principal: Principal, **kw: tp.Any) -> _Obj:
    preset = _preset_or_400(kw.get("preset_id"))
    name, base_url, models, api_key = kw.get("name"), kw.get("base_url"), kw.get("models"), kw.get("api_key")
    transport, cc_exe = kw.get("transport"), kw.get("claude_code_executable")
    if preset is None and not (name and base_url and models):
        raise _bad("choose a preset, or give name, base_url and models")
    url, has_key = resolve_base_url(preset, base_url), bool((api_key or "").strip())
    if preset and preset.key_required and not has_key:
        raise _bad(f"{preset.label} needs an API key")
    chosen = [m.strip() for m in models or () if m.strip()]
    if preset and preset.id == CLAUDE_CODE_PRESET:
        if has_key:
            raise _bad("Claude Code uses the plane host's own sign-in and takes no API key")
        chosen = chosen or (await _claude_code_model_list(cc_exe))[0][:MAX_PROVIDER_MODELS]
    if not chosen and preset and not (chosen := list(preset.suggested_models)):
        try:
            chosen = (await discover_models(url, api_key, transport=transport))[:MAX_PROVIDER_MODELS]
        except ModelDiscoveryError as exc:
            raise _bad(f"choose the models to offer; {exc}") from None
    if not chosen:
        raise _bad("choose at least one model")
    if not name:
        taken = {i.name.lower() for i in await service.list_assistant_providers(principal)}
        base = (preset.label if preset and preset.id != "custom" else (urlsplit(url).hostname or "custom"))[:60]
        cands = (base, *(f"{base} {i}" for i in range(2, 100)))
        if (name := next((c for c in cands if c.lower() not in taken), None)) is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "choose a name for this provider")
    return {"name": name, "base_url": url, "models": chosen, "preset": preset.id if preset else None}


@dataclass(slots=True)
class PendingSignIn:
    verifier: str = field(repr=False)
    principal: Principal
    models: tuple[str, ...]
    default_model: str | None
    name: str | None
    deadline: float


class OpenRouterSignIns:
    def __init__(self, *, clock: tp.Callable[[], float] = time.monotonic, ttl_s: float = SIGN_IN_TTL_S) -> None:
        self._clock, self._ttl_s = clock, ttl_s
        self._pending: dict[str, PendingSignIn] = {}

    def __repr__(self) -> str:
        return f"OpenRouterSignIns(pending={len(self._pending)})"

    def _prune(self) -> None:
        now = self._clock()
        self._pending = {k: v for k, v in self._pending.items() if v.deadline > now}

    def begin(
        self, principal: Principal, *, models: tuple[str, ...], default_model: str | None, name: str | None
    ) -> tuple[str, str]:
        self._prune()
        if len(self._pending) >= MAX_PENDING_SIGN_INS:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many sign-ins in progress")
        state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
        ch = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode()
        dl = self._clock() + self._ttl_s
        self._pending[state] = PendingSignIn(verifier, principal, models, default_model, name, dl)
        return state, ch

    def take(self, state: str) -> PendingSignIn | None:
        self._prune()
        return self._pending.pop(state, None)


async def exchange_openrouter_code(code: str, verifier: str, *, transport: tp.Any = None) -> str:
    body = {"code": code, "code_verifier": verifier, "code_challenge_method": "S256"}
    url = OPENROUTER_KEY_EXCHANGE_URL
    resp = await _httpx_req("POST", url, OpenRouterExchangeError, "OpenRouter", json=body, transport=transport)
    if resp.status_code != 200:
        raise OpenRouterExchangeError(f"OpenRouter answered HTTP {resp.status_code}")
    try:
        key = resp.json().get("key")
    except (ValueError, AttributeError):
        key = None
    if not isinstance(key, str) or not key.strip():
        raise OpenRouterExchangeError("OpenRouter returned no key")
    return key.strip()


class DiscoverBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str | None = Field(None, max_length=64)
    base_url: str | None = Field(None, max_length=512)
    api_key: str | None = Field(None, max_length=4096)
    provider_id: str | None = Field(None, max_length=32)


class SignInBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: list[str] | None = Field(None, max_length=MAX_PROVIDER_MODELS)
    default_model: str | None = Field(None, max_length=128)
    name: str | None = Field(None, min_length=1, max_length=64)


def _require_admin(service: ControlPlaneService, principal: Principal, detail: str) -> None:
    if not service.can_manage_assistant_providers(principal):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail)


def _register_claude_code_routes(app: FastAPI, *, service: ControlPlaneService, eager_login: bool = False) -> None:
    from eyvan.server.api.auth import authenticated_principal as auth_p

    if eager_login:
        from eyvan.server.api.assistant_claude_code import ClaudeCodeLogin

        app.state.claude_code_login = ClaudeCodeLogin()
    auth, cc_msg = Depends(auth_p), "only fleet admins manage Claude Code on the plane host"

    @app.get("/api/v1/assistant/claude-code/status", tags=["assistant"])
    async def claude_code_host_status(req: Request, p: Principal = auth) -> _Obj:
        _require_admin(service, p, cc_msg)
        from eyvan.server.api.assistant_claude_code import claude_code_status, resolve_claude_code_executable

        return await claude_code_status(resolve_claude_code_executable(req))

    @app.post("/api/v1/assistant/claude-code/login", tags=["assistant"])
    async def start_claude_code_login(req: Request, p: Principal = auth) -> _Obj:
        _require_admin(service, p, cc_msg)
        from eyvan.server.api import assistant_claude_code as cc

        if not (exe := cc.resolve_claude_code_executable(req)):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, cc.NOT_INSTALLED)
        if (logins := getattr(req.app.state, "claude_code_login", None)) is None:
            logins = req.app.state.claude_code_login = cc.ClaudeCodeLogin()
        try:
            return {"started": True, "url": await asyncio.to_thread(logins.start, exe)}
        except cc.ClaudeCodeLoginInProgress as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        except cc.ClaudeCodeLoginError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None


def register_assistant_preset_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    from eyvan.server.api.auth import authenticated_principal as auth_p

    sign_ins = app.state.openrouter_sign_ins = OpenRouterSignIns()
    _register_claude_code_routes(app, service=service)
    auth, adm_msg = Depends(auth_p), "only fleet admins configure assistant providers"

    def _redir(q: str) -> RedirectResponse:
        return RedirectResponse(f"{SETTINGS_REDIRECT}?{q}", status_code=status.HTTP_303_SEE_OTHER)

    @app.get("/api/v1/assistant/presets", tags=["assistant"])
    async def list_assistant_presets(_p: Principal = auth) -> _Obj:
        return {"presets": [p.document() for p in PRESETS]}

    @app.post("/api/v1/assistant/models/discover", tags=["assistant"])
    async def discover_assistant_models(body: DiscoverBody, req: Request, p: Principal = auth) -> _Obj:
        _require_admin(service, p, adm_msg)
        if body.provider_id is not None:
            rec, stored = await service.assistant_provider_key(p, body.provider_id)
            url, key, preset = rec.base_url, body.api_key or stored, PRESETS_BY_ID.get(rec.preset or "")
        else:
            preset = _preset_or_400(body.preset)
            url, key = resolve_base_url(preset, body.base_url), body.api_key
        if (preset and preset.id == CLAUDE_CODE_PRESET) or url == CLAUDE_CODE_BASE_URL:
            ov = getattr(req.app.state, "claude_code_executable", None)
            models, source, detail = await _claude_code_model_list(str(ov) if ov else None)
            return {"models": models, "source": source, "detail": detail}
        try:
            models = await discover_models(url, key, transport=getattr(req.app.state, "assistant_transport", None))
        except ModelDiscoveryError as exc:
            return {"models": list(preset.suggested_models) if preset else [], "source": "suggested", "detail": str(exc)}
        return {"models": models, "source": "live", "detail": None if models else "the provider listed no models"}

    @app.post("/api/v1/assistant/oauth/openrouter/start", tags=["assistant"])
    async def start_openrouter_sign_in(body: SignInBody, p: Principal = auth) -> _Obj:
        _require_admin(service, p, adm_msg)
        state, ch = sign_ins.begin(p, models=tuple(body.models or ()), default_model=body.default_model, name=body.name)
        cb = f"{settings.public_url.rstrip('/')}/api/v1/assistant/oauth/openrouter/callback/{state}"
        q = urlencode({"callback_url": cb, "code_challenge": ch, "code_challenge_method": "S256"})
        exp = (utcnow() + timedelta(seconds=SIGN_IN_TTL_S)).isoformat()
        return {"authorize_url": f"{OPENROUTER_AUTHORIZE_URL}?{q}", "expires_at": exp}

    @app.get("/api/v1/assistant/oauth/openrouter/callback/{state}", include_in_schema=False)
    async def finish_openrouter_sign_in(
        state: str, req: Request, code: str | None = None, error: str | None = None
    ) -> RedirectResponse:
        if (pending := sign_ins.take(state)) is None:
            return _redir("assistant_error=expired")
        if error or not code:
            return _redir("assistant_error=denied")
        tr = getattr(req.app.state, "assistant_transport", None)
        try:
            key = await exchange_openrouter_code(code, pending.verifier, transport=tr)
        except OpenRouterExchangeError as exc:
            logger.warning("OpenRouter sign-in failed: %s", exc)
            return _redir("assistant_error=exchange_failed")
        try:
            kw = dict(preset_id="openrouter", name=pending.name, models=pending.models, api_key=key, transport=tr)
            fields = await provider_creation_fields(service, pending.principal, **kw)
            await service.create_assistant_provider(
                pending.principal, api_key=key, default_model=pending.default_model, **fields
            )
        except (HTTPException, EyvanServiceError) as exc:
            logger.warning("OpenRouter sign-in could not save the provider: %s", type(exc).__name__)
            return _redir("assistant_error=save_failed")
        return _redir("assistant=openrouter-connected")


__all__ = tuple(
    "CLAUDE_CODE_PRESET PRESETS PRESETS_BY_ID AssistantPreset ModelDiscoveryError OpenRouterSignIns "
    "discover_models exchange_openrouter_code provider_creation_fields register_assistant_preset_routes "
    "resolve_base_url".split()
)
