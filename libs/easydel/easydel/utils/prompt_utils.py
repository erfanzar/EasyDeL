# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainer-independent conversion of message dictionaries to OpenAI content parts."""

import copy
import typing as tp

InputDict = dict[str, tp.Any]
InputListDict = list[InputDict]
InputListListDict = list[list[InputDict]]
InputType = InputListListDict | InputListDict | InputDict
OpenAIMessageContentPart = dict[str, tp.Any]
OpenAIMessage = dict[str, tp.Any]
OpenAIMessageList = list[OpenAIMessage]

_CONTENT_KEYS = ("content", "text", "message")
_STANDARD_ROLES = frozenset({"user", "assistant", "system", "tool"})


def _is_typed_content_list(value: tp.Any) -> bool:
    return isinstance(value, list) and all(isinstance(part, dict) and "type" in part for part in value)


def _is_valid_openai_message_list(data: tp.Any) -> bool:
    """Return ``True`` if ``data`` is a list of messages with string roles and typed content-part lists."""
    return isinstance(data, list) and all(
        isinstance(item, dict) and isinstance(item.get("role"), str) and _is_typed_content_list(item.get("content"))
        for item in data
    )


def _convert_single_dict(source_dict: InputDict) -> OpenAIMessage | None:
    """Convert one message dict to canonical OpenAI content-part form without mutating the source."""
    if not isinstance(source_dict, dict):
        print(f"Warning: Expected a dictionary, but got {type(source_dict)}. Skipping.")
        return None

    working = copy.deepcopy(source_dict)
    role = "user"
    if (role_key := next((k for k in working if k.lower() == "role"), None)) is not None:
        role_val = working.pop(role_key)
        if isinstance(role_val, str):
            role = role_val.lower()
            if role not in _STANDARD_ROLES:
                print(f"Warning: Non-standard role '{role}' found. Using it.")
        else:
            print(f"Warning: 'role' value is not a string ({role_val}). Using default 'user'.")

    content: list[OpenAIMessageContentPart] | None = [{"type": "text", "text": ""}]
    content_found = has_null_content = False
    for priority_key in _CONTENT_KEYS:
        for key, val in working.items():
            if key.lower() != priority_key:
                continue
            if isinstance(val, str):
                content, content_found = [{"type": "text", "text": val}], True
                break
            if _is_typed_content_list(val):
                content, content_found = val, True
                break
            if val is None and priority_key == "content":
                has_null_content = True
            else:
                print(f"Warning: Content key '{key}' is not str or typed content list ({val}); trying other keys.")
        if content_found:
            break

    if not content_found and (has_null_content or "tool_calls" in working or "function_call" in working):
        content = None
    return {
        **{k: v for k, v in working.items() if k.lower() not in {"role", *_CONTENT_KEYS}},
        "role": role,
        "content": content,
    }


def convert_to_openai_format(input_data: InputType) -> OpenAIMessageList:
    """Convert message dicts or nested lists into OpenAI content-part messages (identity for valid lists)."""
    if _is_valid_openai_message_list(input_data):
        return tp.cast(OpenAIMessageList, input_data)

    if isinstance(input_data, dict):
        items: list[InputDict] = [input_data]
    elif isinstance(input_data, list):
        items = []
        for item in input_data:
            if isinstance(item, dict):
                items.append(item)
            elif isinstance(item, list):
                items.extend(sub for sub in item if isinstance(sub, dict))
    else:
        return []

    return [msg for src in items if (msg := _convert_single_dict(src))]
