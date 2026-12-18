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

"""Chat template and ChatML conversion transforms for conversational datasets."""

from __future__ import annotations

import logging
import typing as tp

from .base import Example, Transform

logger = logging.getLogger(__name__)

DEFAULT_ROLE_MAPPING: dict[str, str] = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


def _find_first_field(example: dict, candidates: tp.Sequence[str]) -> tuple[str | None, tp.Any]:
    for key in candidates:
        if key in example:
            return key, example[key]
    return None, None


def is_conversational(example: dict) -> bool:
    """Return whether ``example`` holds a non-empty chat list under a supported messages key."""
    for key in ("messages", "conversations", "conversation"):
        value = example.get(key)
        if isinstance(value, list) and value and isinstance(value[0], dict):
            if "role" in value[0] or "from" in value[0]:
                return True
    return False


def convert_to_chatml(messages: list[dict], role_mapping: dict[str, str] | None = None) -> list[dict]:
    """Normalize ``from``/``value`` or ``role``/``content`` messages into ChatML shape."""
    mapping = DEFAULT_ROLE_MAPPING if role_mapping is None else role_mapping
    result = []
    for msg in messages:
        converted = {k: v for k, v in msg.items() if k not in ("from", "value", "role", "content")}
        role = msg.get("from", msg.get("role", "user"))
        converted["role"] = mapping.get(role, role)
        converted["content"] = msg.get("value", msg.get("content", None if converted.get("tool_calls") else ""))
        result.append(converted)
    return result


class ChatTemplateTransform(Transform):
    """Render conversational rows into text via ``tokenizer.apply_chat_template``."""

    def __init__(
        self,
        tokenizer: tp.Any,
        messages_field: str = "messages",
        output_field: str = "text",
        tools: list[dict | tp.Callable] | None = None,
        convert_from_value_format: bool = True,
        drop_messages: bool = True,
        **template_kwargs,
    ):
        self._tokenizer = tokenizer
        self._messages_field = messages_field
        self._output_field = output_field
        self._tools = tools
        self._convert_from_value = convert_from_value_format
        self._drop_messages = drop_messages
        self._template_kwargs = template_kwargs

    def __call__(self, example: Example) -> Example:
        result = example.copy()
        source_field, messages = _find_first_field(result, (self._messages_field, "conversations", "conversation"))
        if messages is None:
            return result
        if self._convert_from_value and messages:
            messages = convert_to_chatml(messages)
        try:
            formatted_text = self._tokenizer.apply_chat_template(
                messages,
                tools=self._tools,
                tokenize=False,
                **self._template_kwargs,
            )
        except Exception as e:
            import warnings

            warnings.warn(f"Chat template failed: {e}. Using simple formatting.", stacklevel=2)
            formatted_text = self._simple_format(messages)

        result[self._output_field] = formatted_text
        if self._drop_messages and source_field and source_field != self._output_field:
            result.pop(source_field, None)
        return result

    @staticmethod
    def _simple_format(messages: list[dict]) -> str:
        return "\n".join(
            f"{msg.get('role', msg.get('from', 'unknown'))}: {msg.get('content', msg.get('value', ''))}"
            for msg in messages
        )

    def __repr__(self) -> str:
        return f"ChatTemplateTransform(messages_field={self._messages_field!r}, output_field={self._output_field!r})"


class MaybeApplyChatTemplate(Transform):
    """Apply :class:`ChatTemplateTransform` only to rows satisfying :func:`is_conversational`."""

    def __init__(self, tokenizer: tp.Any, **chat_template_kwargs):
        self._tokenizer = tokenizer
        self._chat_transform = ChatTemplateTransform(tokenizer, **chat_template_kwargs)

    def __call__(self, example: Example) -> Example:
        return self._chat_transform(example) if is_conversational(example) else example

    def __repr__(self) -> str:
        return "MaybeApplyChatTemplate()"


class ConvertInputOutputToChatML(Transform):
    """Convert ``[{"input": ..., "output": ...}]`` conversation turns into ChatML messages."""

    def __init__(
        self,
        input_field: str = "conversation",
        output_field: str = "messages",
        user_role: str = "user",
        assistant_role: str = "assistant",
    ):
        self._input_field = input_field
        self._output_field = output_field
        self._user_role = user_role
        self._assistant_role = assistant_role

    def __call__(self, example: Example) -> Example:
        result = example.copy()
        source_field, conversation = _find_first_field(result, (self._input_field, "conversation", "conversations"))
        if conversation is None:
            return result

        messages = []
        for turn in conversation:
            if "input" in turn:
                messages.append({"role": self._user_role, "content": turn["input"]})
            if "output" in turn:
                messages.append({"role": self._assistant_role, "content": turn["output"]})

        if not messages:
            logger.warning(
                "ConvertInputOutputToChatML: field %r has no input/output turns; row left unchanged.",
                source_field,
            )
            return result

        if source_field and source_field != self._output_field:
            result.pop(source_field, None)
        result[self._output_field] = messages
        return result

    def __repr__(self) -> str:
        return f"ConvertInputOutputToChatML({self._input_field!r} -> {self._output_field!r})"


class ConvertToChatML(Transform):
    """Convert ShareGPT ``from``/``value`` conversations to normalized ChatML ``messages``."""

    def __init__(
        self,
        input_field: str = "conversations",
        output_field: str = "messages",
        role_mapping: dict[str, str] | None = None,
        use_default_mapping: bool = True,
    ):
        self._input_field = input_field
        self._output_field = output_field
        if use_default_mapping:
            self._role_mapping = DEFAULT_ROLE_MAPPING.copy()
            if role_mapping:
                self._role_mapping.update(role_mapping)
        else:
            self._role_mapping = role_mapping or {}

    def __call__(self, example: Example) -> Example:
        result = example.copy()
        source_field, messages = _find_first_field(result, (self._input_field, "conversations", "messages"))
        if messages is None:
            return result
        converted = convert_to_chatml(messages, role_mapping=self._role_mapping)
        if source_field and source_field != self._output_field:
            result.pop(source_field, None)
        result[self._output_field] = converted
        return result

    def __repr__(self) -> str:
        return f"ConvertToChatML({self._input_field!r} -> {self._output_field!r})"
