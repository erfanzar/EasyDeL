# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CLI agent harness RL environments and intercepting Token-in-Token-out (TITO) HTTP gateway."""

from __future__ import annotations

import collections.abc
import dataclasses
import http.server
import ipaddress
import json
import socket
import threading
import typing as tp
import urllib.parse
import uuid

import numpy as np

from ._base import ResetResult, SandboxEnvironment, StepResult, register_environment
from .runtime import (
    ContainerConfig,
    ContainerSandboxSession,
    KiriRuntime,
    SandboxInfraError,
    SandboxPool,
    SandboxSession,
)
from .swe_repo import (
    CLEAN_VERIFY_ENV,
    _capture_base_metadata,
    _grade_swe_in_fresh_session,
    _parse_python_test_command,
    _seed_repo_workspace,
    kill_agent_processes,
    neutralize_workspace_hooks,
    run_verified_test_command,
    unscorable_step,
)

if tp.TYPE_CHECKING:
    from easydel.trainers._online_rl.trajectory import OnlineRLTrajectory, TrajectorySpan

ProtocolKind = tp.Literal["openai_chat", "openai_responses", "anthropic_messages"]
SubagentTrainingMode = tp.Literal["root_only", "all_streams"]

_DEFAULT_MAX_GATEWAY_REQUEST_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_LINE_BYTES = 4096


def _format_host_for_url(host: str) -> str:
    return f"[{host}]" if ":" in host and not (host.startswith("[") and host.endswith("]")) else host


def _is_ipv6_host(host: str) -> bool:
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return isinstance(ipaddress.ip_address(bare), ipaddress.IPv6Address)
    except ValueError:
        return False


@dataclasses.dataclass(frozen=True)
class HarnessPreset:
    """Invocation and configuration template for an external CLI agent harness."""

    name: str
    protocol: ProtocolKind
    argv_template: tuple[str, ...]
    env_template: dict[str, str] = dataclasses.field(default_factory=dict)
    config_files: dict[str, str] = dataclasses.field(default_factory=dict)
    requires_git: bool = True

    def render_argv(self, **vars_: str) -> list[str]:
        return [part.format(**vars_) for part in self.argv_template]

    def render_env(self, **vars_: str) -> dict[str, str]:
        return {k: v.format(**vars_) for k, v in self.env_template.items()}

    def render_files(self, **vars_: str) -> dict[str, str]:
        return {path.format(**vars_): content.format(**vars_) for path, content in self.config_files.items()}


_OPENAI_ENV = {"OPENAI_BASE_URL": "{base_url_v1}", "OPENAI_API_KEY": "{api_key}"}

_HARNESS_PRESETS: dict[str, HarnessPreset] = {
    "xerxes": HarnessPreset(
        name="xerxes",
        protocol="openai_chat",
        argv_template=("xerxes", "{prompt}"),
        env_template={**_OPENAI_ENV, "ANTHROPIC_BASE_URL": "{base_url}", "ANTHROPIC_API_KEY": "{api_key}"},
    ),
    "claude_code": HarnessPreset(
        name="claude_code",
        protocol="anthropic_messages",
        argv_template=(
            "claude",
            "-p",
            "{prompt}",
            "--dangerously-skip-permissions",
            "--output-format",
            "json",
            "--model",
            "{model}",
        ),
        env_template={
            "ANTHROPIC_BASE_URL": "{base_url}",
            "ANTHROPIC_API_KEY": "{api_key}",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        },
    ),
    "codex": HarnessPreset(
        name="codex",
        protocol="openai_responses",
        argv_template=("codex", "--yolo", "exec", "-m", "{model}", "{prompt}"),
        env_template=dict(_OPENAI_ENV),
        requires_git=True,
    ),
    "hermes": HarnessPreset(
        name="hermes",
        protocol="openai_chat",
        argv_template=("hermes", "--provider", "openai", "-m", "{model}", "-z", "{prompt}"),
        env_template={**_OPENAI_ENV, "HERMES_INFERENCE_MODEL": "{model}", "HERMES_QUIET": "1"},
    ),
    "pi": HarnessPreset(
        name="pi",
        protocol="openai_chat",
        argv_template=(
            "pi",
            "--print",
            "--no-session",
            "--provider",
            "easydel",
            "--model",
            "{model}",
            "--api-key",
            "{api_key}",
            "--",
            "{prompt}",
        ),
        env_template={"OPENAI_API_KEY": "{api_key}", "PI_CODING_AGENT_DIR": ".pi/agent"},
        config_files={
            ".pi/agent/models.json": (
                '{{\n  "providers": {{\n    "easydel": {{\n      "baseUrl": "{base_url_v1}",\n'
                '      "api": "openai-completions",\n      "apiKey": "{api_key}",\n'
                '      "models": [{{"id": "{model}"}}]\n    }}\n  }}\n}}\n'
            )
        },
    ),
    "opencode": HarnessPreset(
        name="opencode",
        protocol="openai_chat",
        argv_template=("opencode", "run", "--model", "easydel/{model}", "{prompt}"),
        env_template=dict(_OPENAI_ENV),
        config_files={
            "opencode.json": (
                '{{\n  "$schema": "https://opencode.ai/config.json",\n  "provider": {{\n    "easydel": {{\n'
                '      "npm": "@ai-sdk/openai-compatible",\n      "options": {{"baseURL": "{base_url_v1}", "apiKey": "{api_key}"}},\n'
                '      "models": {{"{model}": {{"name": "{model}"}}}}\n    }}\n  }}\n}}\n'
            )
        },
    ),
    "aider": HarnessPreset(
        name="aider",
        protocol="openai_chat",
        argv_template=(
            "aider",
            "--yes-always",
            "--no-auto-commits",
            "--model",
            "openai/{model}",
            "--openai-api-base",
            "{base_url_v1}",
            "--openai-api-key",
            "{api_key}",
            "--message",
            "{prompt}",
        ),
        env_template={"OPENAI_API_BASE": "{base_url_v1}", "OPENAI_API_KEY": "{api_key}"},
    ),
    "goose": HarnessPreset(
        name="goose",
        protocol="openai_chat",
        argv_template=("goose", "run", "--no-session", "-t", "{prompt}"),
        env_template={
            "GOOSE_PROVIDER": "openai",
            "OPENAI_HOST": "{base_url}",
            "OPENAI_API_KEY": "{api_key}",
            "GOOSE_MODEL": "{model}",
        },
    ),
}


def register_harness(preset: HarnessPreset) -> HarnessPreset:
    """Register a custom :class:`HarnessPreset` by ``preset.name``."""
    _HARNESS_PRESETS[preset.name.lower()] = preset
    return preset


def get_harness_preset(name_or_preset: str | HarnessPreset) -> HarnessPreset:
    """Look up a registered :class:`HarnessPreset`."""
    if isinstance(name_or_preset, HarnessPreset):
        return name_or_preset
    key = name_or_preset.lower()
    if key not in _HARNESS_PRESETS:
        raise KeyError(f"Unknown harness preset {name_or_preset!r}. Available: {sorted(_HARNESS_PRESETS)}")
    return _HARNESS_PRESETS[key]


def list_harnesses() -> list[str]:
    """Return all registered CLI harness preset names."""
    return sorted(_HARNESS_PRESETS.keys())


class ContextLengthExceededError(ValueError):
    """Raised when a harness turn prompt reaches or exceeds the configured context limit."""

    def __init__(self, prompt_tokens: int, max_context_tokens: int, message: str | None = None) -> None:
        self.prompt_tokens = int(prompt_tokens)
        self.max_context_tokens = int(max_context_tokens)
        super().__init__(
            message
            or f"Prompt length ({self.prompt_tokens} tokens) exceeds context limit ({self.max_context_tokens} tokens)."
        )


@dataclasses.dataclass(frozen=True)
class GatewayTurnOutput:
    """Model generation result returned to :class:`HarnessTITOGateway`."""

    token_ids: list[int]
    text: str
    logprobs: list[float] | None = None
    tool_calls: list[dict[str, tp.Any]] | None = None
    reasoning_text: str | None = None
    policy_version: int = 0
    finish_reason: str = "stop"


GatewayGenerateFn = tp.Callable[[list[int], list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None], GatewayTurnOutput]
MessagesEncodeFn = tp.Callable[[list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None], list[int]]


@dataclasses.dataclass
class _SegmentBuilder:
    segment_id: int
    stream_id: str
    is_root: bool
    messages: list[dict[str, tp.Any]] = dataclasses.field(default_factory=list)
    token_ids: list[int] = dataclasses.field(default_factory=list)
    action_mask: list[bool] = dataclasses.field(default_factory=list)
    behavior_logps: list[float] = dataclasses.field(default_factory=list)
    has_all_logps: bool = True
    spans: list[TrajectorySpan] = dataclasses.field(default_factory=list)
    versions: list[int] = dataclasses.field(default_factory=list)

    def append_span(
        self, tokens: list[int], kind: str, *, is_action: bool = False, logprobs: list[float] | None = None
    ) -> None:
        if not tokens:
            return
        start = len(self.token_ids)
        self.token_ids.extend(tokens)
        self.action_mask.extend([is_action] * len(tokens))
        if is_action:
            if logprobs is not None and len(logprobs) == len(tokens):
                self.behavior_logps.extend(float(lp) for lp in logprobs)
            else:
                self.has_all_logps = False
                self.behavior_logps.extend([0.0] * len(tokens))
        else:
            self.behavior_logps.extend([0.0] * len(tokens))
        from easydel.trainers._online_rl.trajectory import TrajectorySpan

        self.spans.append(TrajectorySpan(start=start, stop=len(self.token_ids), kind=kind, segment_id=0))


class _EpisodeState:
    def __init__(self, episode_id: str, trajectory_id: int):
        self.episode_id = episode_id
        self.trajectory_id = trajectory_id
        self.lock = threading.Lock()
        self.stream_locks: dict[str, threading.Lock] = {}
        self.active_streams: dict[str, _SegmentBuilder] = {}
        self.sealed_segments: list[_SegmentBuilder] = []
        self.next_segment_id = 0
        self.finalized = False
        self.last_error_reason: str | None = None

    def get_stream_lock(self, stream_id: str) -> threading.Lock:
        with self.lock:
            return self.stream_locks.setdefault(stream_id, threading.Lock())

    def alloc_segment(self, stream_id: str, *, is_root: bool) -> _SegmentBuilder:
        seg = _SegmentBuilder(segment_id=self.next_segment_id, stream_id=stream_id, is_root=is_root)
        self.next_segment_id += 1
        return seg


def _canonical_json_args(raw: tp.Any) -> str:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    try:
        return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except TypeError:
        return str(raw)


def _normalize_tool_calls(
    tool_calls: tp.Any, *, id_prefix: str | None = None, canonical_args: bool = False
) -> list[dict[str, tp.Any]] | None:
    if not isinstance(tool_calls, list) or not tool_calls:
        return None
    out: list[dict[str, tp.Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        args_raw = fn.get("arguments", "{}")
        if canonical_args:
            args_str = _canonical_json_args(args_raw)
        else:
            args_str = args_raw if isinstance(args_raw, str) else json.dumps(args_raw, ensure_ascii=False)
        tc_id = str(tc.get("id") or (f"{id_prefix}_{uuid.uuid4().hex[:8]}" if id_prefix else ""))
        out.append(
            {
                "id": tc_id,
                "type": str(tc.get("type") or "function"),
                "function": {"name": str(fn.get("name", "")), "arguments": args_str},
            }
        )
    return out or None


def _normalize_openai_chat_messages(
    body: dict[str, tp.Any],
) -> tuple[list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None]:
    msgs = [dict(m) for m in body.get("messages", []) if isinstance(m, dict)]
    tools = body.get("tools")
    return msgs, (list(tools) if isinstance(tools, list) else None)


def _normalize_openai_responses_input(
    body: dict[str, tp.Any],
) -> tuple[list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None]:
    msgs: list[dict[str, tp.Any]] = []
    if isinstance(inst := body.get("instructions"), str) and inst:
        msgs.append({"role": "system", "content": inst})
    raw_input = body.get("input", "")
    if isinstance(raw_input, str):
        msgs.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call_output":
                msgs.append(
                    {"role": "tool", "tool_call_id": item.get("call_id", ""), "content": str(item.get("output", ""))}
                )
            elif itype == "function_call":
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": item.get("call_id", f"call_{uuid.uuid4().hex[:8]}"),
                                "type": "function",
                                "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
                            }
                        ],
                    }
                )
            elif itype == "reasoning":
                summary = item.get("summary")
                rtext = (
                    "\n".join(p for s in summary if isinstance(s, dict) and (p := str(s.get("text", ""))))
                    if isinstance(summary, list)
                    else str(item.get("text", ""))
                )
                if rtext:
                    msgs.append({"role": "assistant", "content": f"<think>{rtext}</think>"})
            else:
                content = item.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(p for c in content if isinstance(c, dict) and (p := str(c.get("text", ""))))
                msgs.append({"role": item.get("role", "user"), "content": str(content)})
    tools = body.get("tools")
    return msgs, (list(tools) if isinstance(tools, list) else None)


def _normalize_anthropic_messages(
    body: dict[str, tp.Any],
) -> tuple[list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None]:
    msgs: list[dict[str, tp.Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        msgs.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        if sys_txt := "\n".join(
            str(b.get("text", "")) for b in sys_val if isinstance(b, dict) and b.get("type") == "text"
        ):
            msgs.append({"role": "system", "content": sys_txt})

    for raw in body.get("messages", []):
        if not isinstance(raw, dict):
            continue
        role, content = raw.get("role", "user"), raw.get("content", "")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_parts: list[str] = []
            tool_calls: list[dict[str, tp.Any]] = []
            tool_results: list[dict[str, tp.Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    text_parts.append(f"<think>{blk.get('thinking', '')}</think>")
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": blk.get("id", f"toolu_{uuid.uuid4().hex[:8]}"),
                            "type": "function",
                            "function": {
                                "name": blk.get("name", ""),
                                "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                            },
                        }
                    )
                elif btype == "tool_result":
                    tr = blk.get("content", "")
                    if isinstance(tr, list):
                        tr = "\n".join(str(x.get("text", "")) for x in tr if isinstance(x, dict))
                    tool_results.append({"role": "tool", "tool_call_id": blk.get("tool_use_id", ""), "content": str(tr)})
            msgs.extend(tool_results)
            if text_parts or tool_calls:
                entry: dict[str, tp.Any] = {"role": role, "content": "\n".join(text_parts)}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                msgs.append(entry)

    raw_tools = body.get("tools")
    norm_tools: list[dict[str, tp.Any]] | None = None
    if isinstance(raw_tools, list):
        norm_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            if isinstance(t, dict) and "name" in t and "function" not in t
            else t
            for t in raw_tools
            if isinstance(t, dict)
        ]
    return msgs, norm_tools


def _canonical_msg(msg: dict[str, tp.Any]) -> str:
    return json.dumps(
        {
            "role": msg.get("role", ""),
            "content": "" if msg.get("content") is None else msg.get("content", ""),
            "tool_calls": _normalize_tool_calls(msg.get("tool_calls"), canonical_args=True),
            "tool_call_id": msg.get("tool_call_id"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def _is_prefix_messages(prefix: list[dict[str, tp.Any]], full: list[dict[str, tp.Any]]) -> bool:
    return (
        bool(prefix)
        and len(prefix) <= len(full)
        and all(_canonical_msg(p) == _canonical_msg(f) for p, f in zip(prefix, full[: len(prefix)], strict=True))
    )


def _build_protocol_response_and_messages(
    protocol: ProtocolKind, out: GatewayTurnOutput
) -> tuple[tp.Any, list[dict[str, tp.Any]]]:
    """Finalize tool IDs and derive wire items + normalized assistant messages for TITO stitching."""
    if protocol == "openai_chat":
        final_tcs = _normalize_tool_calls(out.tool_calls, id_prefix="call")
        msg: dict[str, tp.Any] = {"role": "assistant", "content": out.text}
        if final_tcs:
            msg["tool_calls"] = final_tcs
        return final_tcs, [msg]

    if protocol == "openai_responses":
        final_tcs = _normalize_tool_calls(out.tool_calls, id_prefix="call")
        items: list[dict[str, tp.Any]] = []
        if out.reasoning_text:
            items.append(
                {
                    "type": "reasoning",
                    "id": f"rs_{uuid.uuid4().hex[:8]}",
                    "summary": [{"type": "summary_text", "text": out.reasoning_text}],
                }
            )
        if out.text:
            items.append(
                {
                    "type": "message",
                    "id": f"msg_{uuid.uuid4().hex[:8]}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": out.text, "annotations": []}],
                }
            )
        for tc in final_tcs or ():
            fn = tc["function"]
            items.append(
                {
                    "type": "function_call",
                    "id": f"fc_{uuid.uuid4().hex[:8]}",
                    "call_id": tc["id"],
                    "name": fn["name"],
                    "arguments": fn["arguments"],
                    "status": "completed",
                }
            )
        return items, _normalize_openai_responses_input({"input": items})[0]

    final_tcs = _normalize_tool_calls(out.tool_calls, id_prefix="toolu")
    blocks: list[dict[str, tp.Any]] = []
    if out.reasoning_text:
        blocks.append({"type": "thinking", "thinking": out.reasoning_text})
    if out.text:
        blocks.append({"type": "text", "text": out.text})
    for tc in final_tcs or ():
        fn = tc["function"]
        try:
            parsed_inp = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        except json.JSONDecodeError:
            parsed_inp = {}
        blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": parsed_inp})
    return blocks, _normalize_anthropic_messages({"messages": [{"role": "assistant", "content": blocks}]})[0]


class _RequestBodyError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _read_bounded_request_body(rfile: tp.Any, headers: tp.Any, max_bytes: int) -> bytes:
    """Read an HTTP request body (Content-Length or chunked) enforcing a strict ``max_bytes`` cap."""
    if "chunked" in (headers.get("Transfer-Encoding") or "").lower():
        out = bytearray()
        while True:
            line = rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
            if not line or len(line) > _MAX_CHUNK_LINE_BYTES or not line.endswith(b"\n"):
                raise _RequestBodyError(400, "Malformed chunked transfer encoding")
            try:
                chunk_len = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError as exc:
                raise _RequestBodyError(400, "Invalid chunk size") from exc
            if chunk_len < 0:
                raise _RequestBodyError(400, "Negative chunk size")
            if chunk_len == 0:
                for _ in range(64):
                    trailer = rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            if len(out) + chunk_len > max_bytes:
                raise _RequestBodyError(413, f"Request body exceeds limit of {max_bytes} bytes")
            if len(chunk := rfile.read(chunk_len)) < chunk_len:
                raise _RequestBodyError(400, "Truncated chunked request body")
            out.extend(chunk)
            if rfile.read(2) != b"\r\n":
                raise _RequestBodyError(400, "Malformed chunk terminator")
        return bytes(out) if out else b"{}"

    if (cl_raw := headers.get("Content-Length")) is None:
        return b"{}"
    try:
        length = int(cl_raw.strip())
    except ValueError as exc:
        raise _RequestBodyError(400, "Invalid Content-Length header") from exc
    if length < 0:
        raise _RequestBodyError(400, "Negative Content-Length header")
    if length > max_bytes:
        raise _RequestBodyError(413, f"Request body exceeds limit of {max_bytes} bytes")
    if length == 0:
        return b"{}"
    if len(raw := rfile.read(length)) < length:
        raise _RequestBodyError(400, "Incomplete request body")
    return raw


class HarnessTITOGateway:
    """Thread-safe HTTP gateway intercepting CLI harness LLM calls into TITO trajectories."""

    def __init__(
        self,
        *,
        generate_fn: GatewayGenerateFn,
        encode_messages_fn: MessagesEncodeFn,
        model_name: str = "easydel-rl-policy",
        host: str = "127.0.0.1",
        port: int = 0,
        advertise_host: str | None = None,
        public_base_url: str | None = None,
        max_request_bytes: int = _DEFAULT_MAX_GATEWAY_REQUEST_BYTES,
        max_context_tokens: int | None = None,
    ):
        if int(max_request_bytes) <= 0:
            raise ValueError(f"max_request_bytes must be positive, got {max_request_bytes}")
        if max_context_tokens is not None and int(max_context_tokens) <= 0:
            raise ValueError(f"max_context_tokens must be positive or None, got {max_context_tokens}")
        self._advertise_host = advertise_host
        self._public_base_url = public_base_url.rstrip("/") if public_base_url else None
        self._max_request_bytes = int(max_request_bytes)
        self._max_context_tokens = int(max_context_tokens) if max_context_tokens is not None else None
        self._generate = generate_fn
        self._encode_messages = encode_messages_fn
        self.model_name = model_name
        self._episodes_lock = threading.Lock()
        self._episodes_by_token: dict[str, _EpisodeState] = {}
        self._next_traj_id = 0

        gateway = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: tp.Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self, status: int, content_type: str, body: bytes, extra_headers: tuple[tuple[str, str], ...] = ()
            ) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    for k, v in extra_headers:
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _send_json(self, status: int, data: dict[str, tp.Any]) -> None:
                self._send_bytes(status, "application/json", json.dumps(data, ensure_ascii=False).encode("utf-8"))

            def _send_sse(self, events: list[tuple[str | None, str]]) -> None:
                body = b"".join(
                    (f"event: {ev}\n" if ev is not None else "").encode() + f"data: {data}\n\n".encode()
                    for ev, data in events
                )
                self._send_bytes(200, "text/event-stream", body, (("Cache-Control", "no-cache"),))

            def do_GET(self) -> None:
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": gateway.model_name, "object": "model", "owned_by": "easydel"}],
                        },
                    )
                elif self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                else:
                    self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

            def do_POST(self) -> None:
                try:
                    raw = _read_bounded_request_body(self.rfile, self.headers, gateway._max_request_bytes)
                except _RequestBodyError as exc:
                    self._send_json(exc.status, {"error": {"message": exc.message}})
                    return
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": {"message": "Invalid UTF-8 or JSON request body"}})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": {"message": "Request body must be a JSON object"}})
                    return

                ep = gateway._lookup_episode(gateway._extract_token(dict(self.headers)))
                if ep is None:
                    self._send_json(401, {"error": {"message": "Unknown or closed rollout episode token"}})
                    return

                stream_id = (
                    self.headers.get("X-Agent-ID")
                    or self.headers.get("X-Xerxes-Agent-ID")
                    or self.headers.get("X-Stream-ID")
                    or "root"
                )
                clean_path = self.path.split("?", 1)[0].rstrip("/")
                stream = bool(body.get("stream", False))
                stream_opts = body.get("stream_options")
                include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage", False))

                try:
                    if clean_path.endswith("/messages/count_tokens"):
                        msgs, tools = _normalize_anthropic_messages(body)
                        toks = gateway._count_context_tokens(ep, stream_id=stream_id, messages=msgs, tools=tools)
                        self._send_json(200, {"input_tokens": int(toks)})
                    elif (
                        route := next(
                            (
                                r
                                for suffix, r in (
                                    (
                                        "/chat/completions",
                                        (
                                            _normalize_openai_chat_messages,
                                            "openai_chat",
                                            lambda t, it, p: gateway._respond_openai_chat(
                                                self,
                                                t,
                                                tool_calls=it,
                                                stream=stream,
                                                prompt_tokens=p,
                                                include_usage=include_usage,
                                            ),
                                        ),
                                    ),
                                    (
                                        "/responses",
                                        (
                                            _normalize_openai_responses_input,
                                            "openai_responses",
                                            lambda t, it, p: gateway._respond_openai_responses(
                                                self, t, output_items=it, stream=stream, prompt_tokens=p
                                            ),
                                        ),
                                    ),
                                    (
                                        "/messages",
                                        (
                                            _normalize_anthropic_messages,
                                            "anthropic_messages",
                                            lambda t, it, p: gateway._respond_anthropic_messages(
                                                self, t, blocks=it, stream=stream, prompt_tokens=p
                                            ),
                                        ),
                                    ),
                                )
                                if clean_path.endswith(suffix)
                            ),
                            None,
                        )
                    ) is not None:
                        norm_fn, proto, respond_fn = route
                        msgs, tools = norm_fn(body)
                        turn, items, ptok = gateway._step_turn(
                            ep, stream_id=stream_id, messages=msgs, tools=tools, protocol=proto
                        )
                        respond_fn(turn, items, ptok)
                    else:
                        self._send_json(404, {"error": {"message": f"Unsupported endpoint {clean_path}"}})
                except ContextLengthExceededError as exc:
                    if clean_path.endswith("/messages"):
                        err_body: dict[str, tp.Any] = {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": f"prompt is too long: {exc.prompt_tokens} tokens > {exc.max_context_tokens} maximum",
                            },
                        }
                    else:
                        err_body = {
                            "error": {
                                "type": "invalid_request_error",
                                "code": "context_length_exceeded",
                                "message": (
                                    f"This model's maximum context length is {exc.max_context_tokens} tokens. "
                                    f"However, your messages resulted in {exc.prompt_tokens} tokens."
                                ),
                            }
                        }
                    self._send_json(400, err_body)
                except Exception as exc:
                    err_name = type(exc).__name__
                    reason_map = {"TurnTimeoutError": "turn_timeout", "SessionCutoffError": "straggler_cutoff"}
                    with ep.lock:
                        if err_name in reason_map:
                            ep.last_error_reason = reason_map[err_name]
                        elif ep.last_error_reason is None:
                            ep.last_error_reason = err_name
                    self._send_json(500, {"error": {"message": f"{err_name}: {exc}"}})

        bind_host = host[1:-1] if host.startswith("[") and host.endswith("]") else host

        class _Server(http.server.ThreadingHTTPServer):
            address_family = socket.AF_INET6 if _is_ipv6_host(host) else socket.AF_INET
            request_queue_size = 512

        self._server = _Server((bind_host, port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="ed-tito-gateway", daemon=True)
        self._started = self._closed = False

    def start(self) -> HarnessTITOGateway:
        if self._closed:
            raise RuntimeError("HarnessTITOGateway is closed.")
        if not self._started:
            self._thread.start()
            self._started = True
        return self

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{_format_host_for_url(str(host))}:{port}"

    @property
    def base_url_v1(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def advertised_base_url(self) -> str:
        if self._public_base_url:
            return self._public_base_url
        if self._advertise_host:
            return f"http://{_format_host_for_url(self._advertise_host)}:{self._server.server_address[1]}"
        return self.base_url

    @property
    def advertised_base_url_v1(self) -> str:
        return f"{self.advertised_base_url}/v1"

    @property
    def advertised_is_loopback(self) -> bool:
        """Whether :attr:`advertised_base_url` only resolves on the trainer host itself."""
        host = (urllib.parse.urlsplit(self.advertised_base_url).hostname or "").lower()
        if host in {"localhost", "0.0.0.0", "::", ""}:
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return host.endswith(".localhost")

    def open_episode(self, *, trajectory_id: int | None = None) -> tuple[str, str]:
        """Register a new rollout episode and return ``(episode_id, api_key)``."""
        with self._episodes_lock:
            tid = self._next_traj_id if trajectory_id is None else int(trajectory_id)
            self._next_traj_id = max(self._next_traj_id, tid + 1)
            ep_id = uuid.uuid4().hex
            api_key = f"sk-ed-{ep_id}"
            self._episodes_by_token[api_key] = _EpisodeState(ep_id, tid)
            return ep_id, api_key

    def finalize_episode(
        self, api_key: str, *, reward: float, subagent_mode: SubagentTrainingMode = "root_only"
    ) -> tuple[list[OnlineRLTrajectory], dict[str, int]]:
        """Close ``api_key`` and convert recorded streams/compactions into trajectories."""
        with self._episodes_lock:
            ep = self._episodes_by_token.pop(api_key, None)
        if ep is None:
            return [], {"segments": 0, "oldest_policy_version": 0, "latest_policy_version": 0}

        with ep.lock:
            ep.finalized = True
            all_segs = [*ep.sealed_segments, *ep.active_streams.values()]
            ep.active_streams.clear()

        kept = [s for s in all_segs if any(s.action_mask) and (subagent_mode == "all_streams" or s.is_root)]
        if not kept and subagent_mode == "root_only":
            kept = [s for s in all_segs if any(s.action_mask)]

        from easydel.trainers._online_rl.trajectory import OnlineRLTrajectory, TrajectorySegment

        trajectories: list[OnlineRLTrajectory] = []
        all_versions: list[int] = []
        for idx, seg in enumerate(kept):
            is_last = idx == len(kept) - 1
            rewards = np.zeros(len(seg.token_ids), dtype=np.float32)
            if is_last and (act_idxs := [i for i, m in enumerate(seg.action_mask) if m]):
                rewards[act_idxs[-1]] = float(reward)
            oldest_v = min(seg.versions) if seg.versions else 0
            latest_v = max(seg.versions) if seg.versions else 0
            all_versions.extend(seg.versions)
            trajectories.append(
                OnlineRLTrajectory(
                    input_ids=np.asarray(seg.token_ids, dtype=np.int32),
                    attention_mask=np.ones(len(seg.token_ids), dtype=np.bool_),
                    action_mask=np.asarray(seg.action_mask, dtype=np.bool_),
                    rewards=rewards,
                    behavior_logps=np.asarray(seg.behavior_logps, dtype=np.float32) if seg.has_all_logps else None,
                    spans=tuple(seg.spans),
                    segments=(
                        TrajectorySegment(
                            segment_id=0, start=0, stop=len(seg.token_ids), kind="execution", is_terminal=is_last
                        ),
                    ),
                    trajectory_id=ep.trajectory_id,
                    policy_version=oldest_v,
                    metadata={
                        "episode_id": ep.episode_id,
                        "stream_id": seg.stream_id,
                        "segment_index": idx,
                        "total_segments": len(kept),
                        "oldest_policy_version": oldest_v,
                        "latest_policy_version": latest_v,
                    },
                )
            )

        meta: dict[str, tp.Any] = {
            "segments": len(trajectories),
            "oldest_policy_version": min(all_versions) if all_versions else 0,
            "latest_policy_version": max(all_versions) if all_versions else 0,
        }
        if ep.last_error_reason is not None:
            meta["error_reason"] = ep.last_error_reason
        return trajectories, meta

    @staticmethod
    def _extract_token(headers: dict[str, str]) -> str:
        lower = {k.lower(): v for k, v in headers.items()}
        auth = lower.get("authorization", "")
        return auth[7:].strip() if auth.lower().startswith("bearer ") else lower.get("x-api-key", "").strip()

    def _lookup_episode(self, token: str) -> _EpisodeState | None:
        with self._episodes_lock:
            return self._episodes_by_token.get(token)

    def _count_context_tokens(
        self,
        ep: _EpisodeState,
        *,
        stream_id: str,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
    ) -> int:
        with ep.lock:
            seg = ep.active_streams.get(stream_id)
            is_cont = seg is not None and _is_prefix_messages(seg.messages, messages)
            base_count = len(seg.token_ids) if (is_cont and seg is not None) else 0
            prev_n = len(seg.messages) if (is_cont and seg is not None) else 0
        if is_cont:
            delta_msgs = messages[prev_n:]
            return base_count + (len(self._encode_messages(delta_msgs, None)) if delta_msgs else 0)
        return len(self._encode_messages(messages, tools))

    def _step_turn(
        self,
        ep: _EpisodeState,
        *,
        stream_id: str,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
        protocol: ProtocolKind = "openai_chat",
    ) -> tuple[GatewayTurnOutput, tp.Any, int]:
        with ep.get_stream_lock(stream_id):
            with ep.lock:
                is_root = (stream_id == "root") and (
                    ("root" in ep.active_streams) or ((not ep.active_streams) and (not ep.sealed_segments))
                )
                seg = ep.active_streams.get(stream_id)
                is_cont = seg is not None and _is_prefix_messages(seg.messages, messages)
                base_tokens = list(seg.token_ids) if (is_cont and seg is not None) else []
                prev_n = len(seg.messages) if (is_cont and seg is not None) else 0

            obs_tokens: list[int] = []
            prompt_tokens: list[int] = []
            if is_cont:
                if delta_msgs := messages[prev_n:]:
                    obs_tokens = [int(t) for t in self._encode_messages(delta_msgs, None)]
                context_tokens = [*base_tokens, *obs_tokens]
            else:
                prompt_tokens = [int(t) for t in self._encode_messages(messages, tools)] or [0]
                context_tokens = list(prompt_tokens)

            prompt_token_count = len(context_tokens)
            if self._max_context_tokens is not None and prompt_token_count >= self._max_context_tokens:
                raise ContextLengthExceededError(prompt_token_count, self._max_context_tokens)

            out = self._generate(context_tokens, messages, tools)
            wire_items, assistant_msgs = _build_protocol_response_and_messages(protocol, out)
            act_ids = [int(t) for t in out.token_ids]

            with ep.lock:
                if ep.finalized:
                    return out, wire_items, prompt_token_count
                if is_cont and seg is not None:
                    seg.append_span(obs_tokens, "observation")
                else:
                    if seg is not None and any(seg.action_mask):
                        ep.sealed_segments.append(seg)
                    seg = ep.alloc_segment(stream_id, is_root=is_root or stream_id == "root")
                    ep.active_streams[stream_id] = seg
                    seg.append_span(prompt_tokens, "prompt")
                seg.append_span(act_ids, "action", is_action=True, logprobs=out.logprobs)
                seg.versions.append(int(out.policy_version))
                seg.messages = [*messages, *assistant_msgs]
            return out, wire_items, prompt_token_count

    def _respond_openai_chat(
        self,
        handler: tp.Any,
        out: GatewayTurnOutput,
        *,
        tool_calls: list[dict[str, tp.Any]] | None = None,
        stream: bool,
        prompt_tokens: int = 0,
        include_usage: bool = False,
    ) -> None:
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        effective_tcs = tool_calls if tool_calls is not None else out.tool_calls
        finish = "tool_calls" if effective_tcs else out.finish_reason
        p_tokens, c_tokens = max(0, int(prompt_tokens)), len(out.token_ids)
        usage = {"prompt_tokens": p_tokens, "completion_tokens": c_tokens, "total_tokens": p_tokens + c_tokens}
        msg: dict[str, tp.Any] = {"role": "assistant", "content": out.text}
        if out.reasoning_text:
            msg["reasoning_content"] = out.reasoning_text
        if not stream:
            if effective_tcs:
                msg["tool_calls"] = effective_tcs
            handler._send_json(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "model": self.model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage,
                },
            )
            return
        if effective_tcs:
            msg["tool_calls"] = [{**tc, "index": i} for i, tc in enumerate(effective_tcs)]
        base = {"id": cid, "object": "chat.completion.chunk", "model": self.model_name}
        events: list[tuple[str | None, str]] = [
            (None, json.dumps({**base, "choices": [{"index": 0, "delta": msg, "finish_reason": None}]}))
        ]
        chunk2 = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        if include_usage:
            events.extend([(None, json.dumps(chunk2)), (None, json.dumps({**base, "choices": [], "usage": usage}))])
        else:
            events.append((None, json.dumps({**chunk2, "usage": usage})))
        events.append((None, "[DONE]"))
        handler._send_sse(events)

    def _respond_openai_responses(
        self,
        handler: tp.Any,
        out: GatewayTurnOutput,
        *,
        output_items: list[dict[str, tp.Any]] | None = None,
        stream: bool,
        prompt_tokens: int = 0,
    ) -> None:
        if output_items is None:
            output_items, _ = _build_protocol_response_and_messages("openai_responses", out)
        p_tokens, c_tokens = max(0, int(prompt_tokens)), len(out.token_ids)
        payload = {
            "id": f"resp_{uuid.uuid4().hex[:12]}",
            "object": "response",
            "status": "completed",
            "model": self.model_name,
            "output": output_items,
            "output_text": out.text,
            "usage": {"input_tokens": p_tokens, "output_tokens": c_tokens, "total_tokens": p_tokens + c_tokens},
        }
        if not stream:
            handler._send_json(200, payload)
            return
        handler._send_sse(
            [
                (
                    "response.created",
                    json.dumps(
                        {
                            "type": "response.created",
                            "response": {**payload, "status": "in_progress", "output": [], "usage": None},
                        }
                    ),
                ),
                ("response.completed", json.dumps({"type": "response.completed", "response": payload})),
            ]
        )

    def _respond_anthropic_messages(
        self,
        handler: tp.Any,
        out: GatewayTurnOutput,
        *,
        blocks: list[dict[str, tp.Any]] | None = None,
        stream: bool,
        prompt_tokens: int = 0,
    ) -> None:
        if blocks is None:
            blocks, _ = _build_protocol_response_and_messages("anthropic_messages", out)
        stop_reason = (
            "tool_use" if any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks) else "end_turn"
        )
        p_tokens, c_tokens = max(0, int(prompt_tokens)), len(out.token_ids)
        payload = {
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "role": "assistant",
            "model": self.model_name,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": p_tokens, "output_tokens": c_tokens},
        }
        if not stream:
            handler._send_json(200, payload)
            return
        events: list[tuple[str | None, str]] = [
            (
                "message_start",
                json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            **payload,
                            "content": [],
                            "stop_reason": None,
                            "usage": {"input_tokens": p_tokens, "output_tokens": 0},
                        },
                    }
                ),
            )
        ]
        for i, blk in enumerate(blocks):
            events.append(
                ("content_block_start", json.dumps({"type": "content_block_start", "index": i, "content_block": blk}))
            )
            events.append(("content_block_stop", json.dumps({"type": "content_block_stop", "index": i})))
        events.extend(
            [
                (
                    "message_delta",
                    json.dumps(
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason},
                            "usage": {"input_tokens": p_tokens, "output_tokens": c_tokens},
                        }
                    ),
                ),
                ("message_stop", json.dumps({"type": "message_stop"})),
            ]
        )
        handler._send_sse(events)

    def close(self) -> None:
        if self._started:
            self._server.shutdown()
            self._thread.join(timeout=2.0)
            self._started = False
        if not self._closed:
            self._server.server_close()
            self._closed = True


@register_environment(["harness", "cli_harness"])
class HarnessEnvironment(SandboxEnvironment):
    """RL environment that executes an unmodified CLI agent harness inside a sandbox."""

    uses_tito_gateway: tp.ClassVar[bool] = True

    def __init__(
        self,
        prompt: str = "",
        *,
        harness: str | HarnessPreset = "xerxes",
        gateway: HarnessTITOGateway | None = None,
        files: collections.abc.Mapping[str, bytes | str] | None = None,
        repo_dir: str | None = None,
        repo_archive: str | None = None,
        repo_subdir: str | None = None,
        base_commit: str | None = None,
        bug_patch: str | None = None,
        test_patch: str | None = None,
        fail_to_pass: collections.abc.Sequence[str] = (),
        pass_to_pass: collections.abc.Sequence[str] = (),
        setup_script: str | None = None,
        verify_script: str | None = None,
        subagent_mode: SubagentTrainingMode = "root_only",
        harness_timeout: float = 300.0,
        setup_timeout: float = 60.0,
        verify_timeout: float = 60.0,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str = "kiri",
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        affinity_key: str | int | None = None,
    ):
        cfg = (
            container_config
            if container_config is not None
            else ContainerConfig(network=True, timeout=harness_timeout, use_jail="required")
        )
        super().__init__(
            runtime=runtime,
            backend=backend,
            endpoint=endpoint,
            container_config=cfg,
            max_steps=1,
            affinity_key=affinity_key,
        )
        self._prompt = prompt
        self._preset = get_harness_preset(harness)
        self._gateway = gateway
        self._initial_files = dict(files) if files is not None else None
        self._repo_dir = repo_dir
        self._repo_archive = repo_archive
        self._repo_subdir = repo_subdir
        self._base_commit = base_commit
        self._bug_patch = bug_patch
        self._test_patch = test_patch
        self._fail_to_pass = list(fail_to_pass)
        self._pass_to_pass = list(pass_to_pass)
        self._setup_script = setup_script
        self._verify_script = verify_script
        self._subagent_mode: SubagentTrainingMode = subagent_mode
        self._harness_timeout = float(harness_timeout)
        self._setup_timeout = float(setup_timeout)
        self._verify_timeout = float(verify_timeout)
        self._last_trajectories: list[OnlineRLTrajectory] = []
        self._reset_seed: int | None = None
        self._base_sha: str | None = None
        self._base_tracked_paths: set[str] | None = None
        self._cached_repo_files: dict[str, bytes] | None = None

    _infra_failure_step = staticmethod(unscorable_step)

    @property
    def last_trajectories(self) -> list[OnlineRLTrajectory]:
        """TITO trajectory segments captured during the most recent harness run."""
        return list(self._last_trajectories)

    def _seed_workspace(self, session: SandboxSession, *, needs_base: bool, capture_metadata: bool) -> str | None:
        self._cached_repo_files, err = _seed_repo_workspace(
            session,
            repo_archive=self._repo_archive,
            repo_dir=self._repo_dir,
            repo_subdir=self._repo_subdir,
            base_commit=self._base_commit,
            cached_repo_files=self._cached_repo_files,
            initial_files=self._initial_files,
            bug_patch=self._bug_patch,
            setup_script=self._setup_script,
            setup_timeout=self._setup_timeout,
            require_git=bool(self._preset.requires_git or needs_base),
            git_email="rl@easydel.local",
            git_name="EasyDeL RL",
        )
        if err is not None or not capture_metadata:
            return err
        base_sha, all_paths, err = _capture_base_metadata(session, needs_base=needs_base)
        if err is not None:
            return err
        self._base_sha = base_sha
        if needs_base:
            self._base_tracked_paths = all_paths
        return None

    def reset(self, seed: int | None = None) -> ResetResult:
        self._reset_seed = seed
        self._last_trajectories = []
        self._base_sha = self._base_tracked_paths = self._cached_repo_files = None
        needs_base = bool(self._test_patch or self._fail_to_pass or self._pass_to_pass)
        try:
            session = self._open_session(seed=seed)
            try:
                self._check_gateway_reachability(session)
            except ValueError:
                self.close()
                raise
            err = self._seed_workspace(session, needs_base=needs_base, capture_metadata=True)
        except SandboxInfraError as exc:
            err = str(exc)
        if err is not None:
            self.close()
            return ResetResult(self._prompt, info={"env_error": True, "env_error_message": err})
        return ResetResult(self._prompt, info={"harness": self._preset.name, "env_error": False})

    def _check_gateway_reachability(self, session: SandboxSession) -> None:
        if (
            self._gateway is not None
            and isinstance(session, ContainerSandboxSession)
            and self._gateway.advertised_is_loopback
        ):
            raise ValueError(
                "HarnessEnvironment: the TITO gateway advertises "
                f"{self._gateway.advertised_base_url!r}, which a container sandbox cannot reach. Bind the gateway "
                "to a reachable interface (HarnessTITOGateway(host='0.0.0.0', ...)) and pass "
                "`advertise_host=` (container-visible host/IP) or `public_base_url=`."
            )

    def _grade_workspace(self) -> tuple[float, dict[str, tp.Any], str | None]:
        agent_session = self.session
        if self._test_patch or self._fail_to_pass or self._pass_to_pass:
            verify_cb = (
                (lambda s: self._run_verify_script(s, neutralize_hooks=False))
                if self._verify_script is not None
                else None
            )
            return _grade_swe_in_fresh_session(
                self,
                agent_session,
                reset_seed=self._reset_seed,
                base_sha=self._base_sha,
                base_tracked_paths=self._base_tracked_paths,
                test_patch=self._test_patch,
                fail_to_pass=self._fail_to_pass,
                pass_to_pass=self._pass_to_pass,
                test_timeout=self._verify_timeout,
                seed_grade_session=lambda s: self._seed_workspace(s, needs_base=True, capture_metadata=False),
                verify_fn=verify_cb,
                include_swe_fields=False,
            )
        if (kill_err := kill_agent_processes(agent_session)) is not None:
            return 0.0, {}, kill_err
        if self._verify_script is not None:
            return self._run_verify_script(agent_session, neutralize_hooks=True)
        return 0.0, {"resolved": False, "f2p_passed": 0, "p2p_passed": 0}, None

    def _run_verify_script(
        self, session: SandboxSession, *, neutralize_hooks: bool
    ) -> tuple[float, dict[str, tp.Any], str | None]:
        assert self._verify_script is not None
        if neutralize_hooks:
            if (
                hook_err := neutralize_workspace_hooks(
                    session, restore_sources=(self._cached_repo_files, self._initial_files)
                )
            ) is not None:
                return 0.0, {}, hook_err
        if _parse_python_test_command(self._verify_script) is not None:
            ok, infra_err = run_verified_test_command(session, self._verify_script, timeout=self._verify_timeout)
            return (0.0, {}, infra_err) if infra_err is not None else (1.0 if ok else 0.0, {"resolved": ok}, None)
        vres = session.exec(["/bin/sh", "-c", self._verify_script], env=CLEAN_VERIFY_ENV, timeout=self._verify_timeout)
        if vres.infra_error:
            return 0.0, {}, vres.infra_error
        return (1.0 if vres.ok else 0.0), {"resolved": vres.ok, "verify_output": vres.combined_output(2048)}, None

    def step(self, action: str = "") -> StepResult:
        """Launch the configured CLI harness for ``prompt`` (or override ``action``) and grade."""
        if self._gateway is None:
            raise RuntimeError("HarnessEnvironment requires a live `gateway: HarnessTITOGateway`.")
        self._gateway.start()
        _ep_id, api_key = self._gateway.open_episode()
        finalized = False
        template_vars = {
            "prompt": action.strip() or self._prompt,
            "model": self._gateway.model_name,
            "base_url": self._gateway.advertised_base_url,
            "base_url_v1": self._gateway.advertised_base_url_v1,
            "api_key": api_key,
        }
        try:
            try:
                if cfg_files := self._preset.render_files(**template_vars):
                    self.session.write_files(cfg_files)
                run_res = self.session.exec(
                    self._preset.render_argv(**template_vars),
                    env=self._preset.render_env(**template_vars),
                    timeout=self._harness_timeout,
                )
            except SandboxInfraError as exc:
                return self._infra_failure_step(exc)
            if run_res.infra_error:
                return self._infra_failure_step(run_res.infra_error)

            try:
                reward, grade_info, infra_err = self._grade_workspace()
            except SandboxInfraError as exc:
                return self._infra_failure_step(exc)
            if infra_err is not None:
                return self._infra_failure_step(infra_err)

            trajectories, gw_meta = self._gateway.finalize_episode(
                api_key, reward=reward, subagent_mode=self._subagent_mode
            )
            finalized = True
            self._last_trajectories = trajectories
            return StepResult(
                observation=run_res.combined_output(4096),
                reward=reward,
                terminated=not run_res.timed_out,
                truncated=run_res.timed_out,
                info={
                    **grade_info,
                    **gw_meta,
                    "harness": self._preset.name,
                    "harness_returncode": run_res.returncode,
                    "harness_timed_out": run_res.timed_out,
                    "env_error": False,
                },
            )
        finally:
            if not finalized:
                self._gateway.finalize_episode(api_key, reward=0.0, subagent_mode=self._subagent_mode)


__all__ = (
    "ContextLengthExceededError",
    "GatewayTurnOutput",
    "HarnessEnvironment",
    "HarnessPreset",
    "HarnessTITOGateway",
    "get_harness_preset",
    "list_harnesses",
    "register_harness",
)
