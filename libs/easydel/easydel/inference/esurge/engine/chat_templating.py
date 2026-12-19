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

"""Stateless chat-template and stop-sequence normalizers for the eSurge engine."""

from __future__ import annotations

import copy
import json
import re
import typing
from typing import Any

from ..logger import logger

_SHAPE_KEYS = frozenset({"items", "function", "parameters", "properties", "arguments", "name"})
_TEXT_PART_TYPES = ("text", "input_text", "output_text")


def coerce_mapping_like(value: Any) -> Any:
    """Best-effort JSON-decode a string ``value``, returning the original on failure."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _coerce_dict(value: Any) -> dict[str, Any]:
    parsed = coerce_mapping_like(value)
    return parsed if isinstance(parsed, dict) else {}


def _content_to_parts(content: Any, *, structured: bool) -> Any:
    if content is None:
        return []
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                if structured and item.get("type") in _TEXT_PART_TYPES:
                    text = item.get("text", item.get("content", ""))
                    parts.append({"type": "text", "text": "" if text is None else str(text)})
                else:
                    parts.append(item if structured else copy.deepcopy(item))
            elif structured:
                parts.append({"type": "text", "text": item if isinstance(item, str) else str(item)})
            elif item is not None:
                parts.append({"type": "text", "text": str(item)})
        return parts
    if structured:
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        return [content] if isinstance(content, dict) else content
    return [{"type": "text", "text": str(content)}]


def normalize_chat_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI-style messages so HF Jinja chat templates can render them."""
    normalized_messages: list[dict[str, Any]] = []
    for message in messages:
        msg = dict(message)
        if msg.get("content") is None:
            msg["content"] = ""
        if isinstance(tool_calls := msg.get("tool_calls"), list):
            normalized_calls: list[dict[str, Any]] = []
            for raw_call in tool_calls:
                if not isinstance(raw_call, dict):
                    continue
                call = dict(raw_call)
                fn_payload = call.get("function")
                if isinstance(fn_payload, dict):
                    fn_dict = dict(fn_payload)
                    arguments = coerce_mapping_like(fn_dict.get("arguments"))
                    fn_dict["arguments"] = (
                        {}
                        if arguments is None
                        else (arguments if isinstance(arguments, dict) else {"value": str(arguments)})
                    )
                    call["function"] = fn_dict
                elif isinstance(fn_payload, str) and isinstance(coerced := coerce_mapping_like(fn_payload), dict):
                    call["function"] = coerced
                normalized_calls.append(call)
            msg["tool_calls"] = normalized_calls
        if isinstance(function_call := msg.get("function_call"), dict):
            fc = dict(function_call)
            if isinstance(arguments := coerce_mapping_like(fc.get("arguments")), dict):
                fc["arguments"] = arguments
            msg["function_call"] = fc
        normalized_messages.append(msg)
    return collapse_system_messages(normalized_messages)


def content_to_text_parts(content: Any) -> list[dict[str, Any]]:
    """Lift any message ``content`` into a deep-copied list of typed part dicts."""
    return _content_to_parts(content, structured=False)


def merge_system_content(existing: Any, new_content: Any) -> Any:
    """Combine two system-message ``content`` values while preserving part lists or plain text."""
    if isinstance(existing, list) or isinstance(new_content, list):
        return content_to_text_parts(existing) + content_to_text_parts(new_content)
    existing_text = "" if existing is None else str(existing)
    new_text = "" if new_content is None else str(new_content)
    return f"{existing_text}\n\n{new_text}" if (existing_text and new_text) else (existing_text or new_text)


def collapse_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge every ``role == "system"`` turn into a single leading system message."""
    if not messages:
        return messages
    system_indices = [idx for idx, msg in enumerate(messages) if msg.get("role") == "system"]
    if len(system_indices) <= 1 and (not system_indices or system_indices[0] == 0):
        return messages

    merged_system: dict[str, Any] | None = None
    ordered_messages: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "system":
            ordered_messages.append(message)
            continue
        msg_copy = {k: v for k, v in message.items() if k not in ("tool_calls", "function_call")}
        if merged_system is None:
            merged_system = msg_copy
        else:
            merged_system["content"] = merge_system_content(merged_system.get("content"), msg_copy.get("content"))

    if merged_system is None:
        return ordered_messages
    if system_indices != [0]:
        logger.warning(
            "Collapsing %d system messages into the first position for chat-template compatibility.", len(system_indices)
        )
    return [merged_system, *ordered_messages]


def normalize_chat_template_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Normalize tool definitions into unwrapped function-payload dicts for HF chat templates."""
    if not tools:
        return None
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        candidate = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if not isinstance(candidate, dict):
            continue
        payload = dict(candidate)
        if not isinstance(name := payload.get("name"), str) or not name.strip():
            continue
        if (description := payload.get("description")) is not None and not isinstance(description, str):
            payload["description"] = str(description)
        parameters = _coerce_dict(payload.get("parameters", {}))
        if (properties := parameters.get("properties")) is not None:
            parameters["properties"] = _coerce_dict(properties)
        required = parameters.get("required")
        if isinstance(required, str):
            parameters["required"] = [required]
        elif required is not None and not isinstance(required, list):
            parameters["required"] = []
        payload["parameters"] = parameters
        normalized.append(payload)
    return normalized or None


def normalize_wrapped_chat_template_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Normalize tools into OpenAI-style ``{"type": "function", "function": ...}`` wrappers."""
    if not (normalized := normalize_chat_template_tools(tools)):
        return None
    source_tools = [tool for tool in (tools or []) if isinstance(tool, dict)]
    return [
        {
            "type": (
                t
                if idx < len(source_tools) and isinstance(t := source_tools[idx].get("type"), str) and t
                else "function"
            ),
            "function": payload,
        }
        for idx, payload in enumerate(normalized)
    ] or None


def is_recoverable_chat_template_tool_error(exc: Exception) -> bool:
    """Return whether ``exc`` looks like a template/tool shape mismatch worth retrying."""
    if isinstance(exc, KeyError) and exc.args and isinstance(exc.args[0], str) and exc.args[0] in _SHAPE_KEYS:
        return True
    exc_text = str(exc)
    if exc_text.strip("'\"") in _SHAPE_KEYS:
        return True
    if isinstance(exc, TypeError) and re.search(r"\b(?:parameters|properties|arguments)\b", exc_text):
        return True
    return any(f"has no attribute '{key}'" in exc_text for key in _SHAPE_KEYS) or "tool_data['function']" in exc_text


def to_structured_text_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rewrite every message's ``content`` into the structured typed-parts list shape."""
    return [{**message, "content": _content_to_parts(message.get("content"), structured=True)} for message in messages]


def normalize_stop_sequences(stop: typing.Any) -> list[str]:
    """Coerce a stop-sequence input into an order-preserving deduplicated ``list[str]``."""
    if stop is None:
        return []
    candidates = list(stop) if isinstance(stop, (list, tuple, set)) else [stop]
    return list(dict.fromkeys(v for c in candidates if c is not None and (v := c if isinstance(c, str) else str(c))))


def merge_stop_sequences(existing: Any, extra: Any) -> list[str]:
    """Return an order-preserving deduplicated union of two stop-sequence inputs."""
    merged = normalize_stop_sequences(existing)
    if not (extra_stops := normalize_stop_sequences(extra)):
        return merged
    return list(dict.fromkeys([*merged, *extra_stops]))


def format_chat_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    chat_template: str | None = None,
    tools: list[dict] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    """Format chat messages into a prompt string with tool/message shape-mismatch fallbacks."""
    kwargs = dict(chat_template_kwargs) if chat_template_kwargs is not None else {}
    add_generation_prompt = kwargs.pop("add_generation_prompt", add_generation_prompt)
    chat_template = kwargs.pop("chat_template", chat_template)
    tools = kwargs.pop("tools", tools)

    normalized_messages = normalize_chat_template_messages(messages)
    normalized_tools = normalize_chat_template_tools(tools)
    normalized_wrapped_tools = normalize_wrapped_chat_template_tools(tools)

    def _render(msgs: list[dict[str, Any]], render_tools: list[dict[str, Any]] | None) -> str:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            tools=render_tools,
            add_generation_prompt=add_generation_prompt,
            chat_template=chat_template,
            **kwargs,
        )

    try:
        return _render(normalized_messages, normalized_tools)
    except Exception as exc:
        if tools is None or not is_recoverable_chat_template_tool_error(exc):
            raise
        structured_messages = to_structured_text_messages(normalized_messages)
        if len(normalized_tools or []) != len(tools or []):
            logger.warning(
                "Malformed tool entries detected in chat template tools (kept=%d dropped=%d); trying sanitized fallback.",
                len(normalized_tools or []),
                len(tools or []) - len(normalized_tools or []),
            )
        last_error: Exception = exc
        for label, retry_messages, retry_tools in (
            ("wrapped_tools", normalized_messages, normalized_wrapped_tools),
            ("structured_messages", structured_messages, normalized_tools),
            ("structured_messages+wrapped_tools", structured_messages, normalized_wrapped_tools),
            ("structured_messages_no_tools", structured_messages, None),
        ):
            try:
                prompt = _render(retry_messages, retry_tools)
                logger.warning("Recovered chat template rendering via %s fallback.", label)
                return prompt
            except Exception as retry_exc:
                if not is_recoverable_chat_template_tool_error(retry_exc):
                    raise
                last_error = retry_exc
        raise last_error from exc
