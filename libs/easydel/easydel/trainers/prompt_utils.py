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
"""Prompt formatting, conversation normalization, and chat-template utilities."""

import json
import typing as tp
from collections.abc import Mapping, Sequence

import jax
import numpy as np
import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
from datasets import Dataset, DatasetDict  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.infra.utils import ProcessingClassType
from easydel.utils.prompt_utils import (
    InputDict as InputDict,
)
from easydel.utils.prompt_utils import (
    InputListDict as InputListDict,
)
from easydel.utils.prompt_utils import (
    InputListListDict as InputListListDict,
)
from easydel.utils.prompt_utils import (
    InputType as InputType,
)
from easydel.utils.prompt_utils import (
    OpenAIMessage as OpenAIMessage,
)
from easydel.utils.prompt_utils import (
    OpenAIMessageContentPart as OpenAIMessageContentPart,
)
from easydel.utils.prompt_utils import (
    OpenAIMessageList as OpenAIMessageList,
)
from easydel.utils.prompt_utils import (
    _convert_single_dict as _convert_single_dict,
)
from easydel.utils.prompt_utils import (
    _is_valid_openai_message_list as _is_valid_openai_message_list,
)
from easydel.utils.prompt_utils import (
    convert_to_openai_format as convert_to_openai_format,
)

logger = get_logger(__name__)

DatasetType = tp.TypeVar("DatasetType", Dataset, DatasetDict)
OutputDict = dict[str, str]
OutputListDict = list[OutputDict]
OutputType = OutputDict | OutputListDict | None
TListOrMapping = tp.TypeVar("TListOrMapping", list, Mapping)
DatasetLike = Dataset | DatasetDict

_CHATML_ROLE_MAPPING = {
    "human": "user",
    "gpt": "assistant",
    "system": "system",
    "user": "user",
    "assistant": "assistant",
}
_VALID_CHAT_TEMPLATE_KEYSETS = (
    {"messages"},
    {"prompt"},
    {"prompt", "completion"},
    {"prompt", "chosen", "rejected"},
    {"chosen", "rejected"},
    {"prompt", "completion", "label"},
)


def _maybe_json_load(value: str) -> tp.Any:
    """Best-effort JSON decode of a string that starts with ``{`` or ``[``."""
    stripped = value.strip()
    if not stripped or stripped[0] not in {"{", "["}:
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def normalize_message_payload(
    payload: tp.Any,
    *,
    allow_plain_text: bool = False,
) -> list[dict[str, tp.Any]] | None:
    """Normalize chat payloads (OpenAI, ChatML from/value, JSON strings) into ``[{role, content, ...}]``."""

    def _normalize_single(item: tp.Any) -> list[dict[str, tp.Any]] | None:
        if isinstance(item, str):
            parsed = _maybe_json_load(item)
            if parsed is not item:
                res = normalize_message_payload(parsed, allow_plain_text=allow_plain_text)
                if res is not None:
                    return res
            return [{"role": "user", "content": item}] if allow_plain_text else None

        if isinstance(item, dict):
            if "from" in item and "value" in item:
                normalized = dict(item)
                normalized["role"] = _CHATML_ROLE_MAPPING.get(item.get("from", "user"), item.get("from", "user"))
                normalized["content"] = item.get("value", "")
                normalized.pop("from", None)
                normalized.pop("value", None)
                return [normalized]
            if "role" in item and isinstance(item["role"], str) and ("content" in item or "tool_calls" in item):
                normalized = dict(item)
                tool_calls = normalized.get("tool_calls")
                if isinstance(tool_calls, str):
                    decoded = _maybe_json_load(tool_calls)
                    if isinstance(decoded, list):
                        normalized["tool_calls"] = tool_calls = decoded
                if normalized.get("content") is None and not tool_calls:
                    normalized["content"] = ""
                normalized.setdefault("content", "")
                return [normalized]
            if "content" in item and allow_plain_text:
                normalized = dict(item)
                if not isinstance(normalized.get("role"), str):
                    normalized["role"] = "user"
                return [normalized]
            return None

        if isinstance(item, list):
            return normalize_message_payload(item, allow_plain_text=allow_plain_text)
        return None

    if payload is None:
        return None
    if isinstance(payload, list):
        normalized: list[dict[str, tp.Any]] = []
        for item in payload:
            turns = _normalize_single(item)
            if turns is None:
                return None
            normalized.extend(turns)
        return normalized
    return _normalize_single(payload)


def normalize_tool_payload(payload: tp.Any) -> tp.Any:
    """Decode stringified JSON tool payloads into normalized dict/list form."""
    if isinstance(payload, str):
        stripped = payload.strip()
        if not stripped or stripped.lower() in {"null", "none"}:
            return None
        parsed = _maybe_json_load(stripped)
        return normalize_tool_payload(parsed) if parsed is not stripped else payload
    if isinstance(payload, list):
        normalized: list[tp.Any] = []
        for item in payload:
            parsed = normalize_tool_payload(item)
            if parsed is None:
                continue
            if isinstance(parsed, list):
                normalized.extend(parsed)
            else:
                normalized.append(parsed)
        return normalized
    if isinstance(payload, tuple):
        return normalize_tool_payload(list(payload))
    if isinstance(payload, dict):
        return dict(payload)
    return payload


def resolve_example_tools(
    example: dict[str, tp.Any],
    fallback_tools: list | None = None,
) -> list | None:
    """Return normalized per-example ``tools`` when available, otherwise ``fallback_tools``."""
    example_tools = normalize_tool_payload(example.get("tools"))
    if isinstance(example_tools, dict):
        example_tools = [example_tools]
    if example_tools is None:
        if example.get("tools") is not None:
            example["tools"] = None
        return fallback_tools
    if example.get("tools") is not example_tools:
        example["tools"] = example_tools
    return example_tools


def reverse_openai_format(
    openai_messages: OpenAIMessageList,
    content_key_name: str = "content",
) -> OutputType | None:
    """Convert OpenAI multimodal content-part messages back into simple ``{role, content}`` dicts."""
    if not isinstance(openai_messages, list):
        logger.warning("reverse_openai_format: Input must be a list, got %s.", type(openai_messages).__name__)
        return None
    if not openai_messages:
        return []

    simple_messages: OutputListDict = []
    for i, message in enumerate(openai_messages):
        if not isinstance(message, dict):
            logger.warning("reverse_openai_format: Item at index %d is not a dictionary. Skipping.", i)
            continue
        role = message.get("role")
        content_list = message.get("content")
        if not isinstance(role, str) or not role:
            logger.warning("reverse_openai_format: Message at index %d is missing or has invalid 'role'. Skipping.", i)
            continue
        if not isinstance(content_list, list):
            logger.warning(
                "reverse_openai_format: Message at index %d is missing or has invalid 'content' (must be a list). "
                "Skipping.",
                i,
            )
            continue
        text_parts = [
            part["text"]
            for part in content_list
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        ]
        if not text_parts:
            logger.warning(
                "reverse_openai_format: Message at index %d (role: %s) has no 'content' part with type 'text'. "
                "Using empty string.",
                i,
                role,
            )
        simple_messages.append({"role": role, content_key_name: "\n".join(text_parts)})

    if not simple_messages:
        logger.warning("reverse_openai_format: Input list contained messages, but none could be processed.")
        return []
    return simple_messages[0] if len(simple_messages) == 1 else simple_messages


def is_conversational(example: dict[str, tp.Any]) -> bool:
    """Return True if ``example`` carries role/content chat data in any standard field."""
    return any(
        bool(normalize_message_payload(example.get(key), allow_plain_text=(key == "messages")))
        for key in ("prompt", "chosen", "rejected", "completion", "messages", "conversations", "conversation")
    )


def _normalize_chat_suffix(value: list[dict[str, tp.Any]] | str, field_name: str) -> list[dict[str, tp.Any]]:
    normalized = normalize_message_payload(value, allow_plain_text=False)
    if normalized is not None:
        return normalized
    if isinstance(value, str):
        return [{"role": "assistant", "content": value}]
    raise TypeError(f"`{field_name}` must be a string or a list of chat messages, received {type(value)}.")


def render_prompt_with_suffix(
    prompt_messages: list[dict[str, str]],
    suffix: list[dict[str, str]] | str,
    tokenizer: ProcessingClassType,
    *,
    field_name: str,
    tools: list[dict | tp.Callable] | None = None,
    prompt_text: str | None = None,
    **template_kwargs,
) -> tuple[str, str, str]:
    """Render prompt + suffix via chat template and return ``(prompt_text, suffix_text, full_text)``."""
    if prompt_text is None:
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tools=tools, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
    full_conversation = tokenizer.apply_chat_template(
        prompt_messages + _normalize_chat_suffix(suffix, field_name),
        tools=tools,
        tokenize=False,
        **template_kwargs,
    )
    if not full_conversation.startswith(prompt_text):
        raise ValueError(
            "The chat template applied to the prompt + suffix does not start with the chat template "
            f"applied to the prompt alone for `{field_name}`."
            f"\n**Prompt**:\n{prompt_text}\n\n**Prompt + Suffix**:\n{full_conversation}"
        )
    return (
        tp.cast(str, prompt_text),
        tp.cast(str, full_conversation[len(prompt_text) :]),
        tp.cast(str, full_conversation),
    )


def apply_chat_template(
    example: dict[str, tp.Any],
    tokenizer: ProcessingClassType,
    tools: list[dict | tp.Callable] | None = None,
    **template_kwargs,
) -> dict[str, tp.Any]:
    """Apply ``tokenizer.apply_chat_template`` to conversational fields while preserving sideband keys."""
    example = maybe_convert_to_chatml(dict(example))
    tools = resolve_example_tools(example, tools)

    supported = ("prompt", "chosen", "rejected", "completion", "messages", "label")
    example_keys = {key for key in example.keys() if key in supported}
    if example_keys not in _VALID_CHAT_TEMPLATE_KEYSETS:
        raise KeyError(f"Invalid keys in the example: {example_keys}")

    rendered: dict[str, tp.Any] = {}
    if "messages" in example:
        rendered["text"] = tokenizer.apply_chat_template(
            example["messages"], tools=tools, tokenize=False, **template_kwargs
        )

    prompt_value = example.get("prompt")
    if isinstance(prompt_value, list):
        prompt = tokenizer.apply_chat_template(
            prompt_value, tools=tools, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        for field in ("chosen", "rejected", "completion"):
            if field in example:
                prompt, rendered[field], _ = render_prompt_with_suffix(
                    prompt_value,
                    example[field],
                    tokenizer,
                    field_name=field,
                    tools=tools,
                    prompt_text=prompt,
                    **template_kwargs,
                )
        rendered["prompt"] = prompt
    elif "prompt" in example:
        if any(isinstance(example.get(k), list) for k in ("chosen", "rejected", "completion")):
            raise ValueError(
                "Conversational chosen/rejected/completion values require `prompt` to be a conversational "
                "message list so the full conversation can be rendered safely."
            )
        for field in ("prompt", "chosen", "rejected", "completion"):
            if field in example:
                rendered[field] = example[field]
    else:
        for field in ("chosen", "rejected"):
            if field in example:
                val = example[field]
                rendered[field] = (
                    tokenizer.apply_chat_template(val, tools=tools, tokenize=False, **template_kwargs)
                    if isinstance(val, list)
                    else val
                )

    output = {k: v for k, v in example.items() if k not in {"messages", "prompt", "chosen", "rejected", "completion"}}
    output.update(rendered)
    if "label" in example:
        output["label"] = example["label"]
    return output


def maybe_apply_chat_template(
    example: dict[str, tp.Any],
    tokenizer: ProcessingClassType,
    tools: list[dict | tp.Callable] | None = None,
) -> dict[str, tp.Any]:
    """Apply chat template if ``example`` is conversational, else return it unchanged."""
    return apply_chat_template(example, tokenizer, tools) if is_conversational(example) else example


def maybe_convert_to_chatml(example: dict[str, list]) -> dict[str, list]:
    """Normalize ``from``/``value`` and ``conversations``/``conversation`` fields into ChatML format."""
    result = dict(example)
    for alias in ("conversations", "conversation"):
        if alias in result:
            result["messages"] = result.pop(alias)
    for key in ("prompt", "completion", "chosen", "rejected", "messages"):
        if key in result:
            normalized = normalize_message_payload(result[key], allow_plain_text=(key == "messages"))
            if normalized is not None:
                result[key] = normalized
    resolve_example_tools(result)
    return result


def remove_none_values(example: TListOrMapping) -> TListOrMapping:
    """Recursively remove entries whose value is ``None`` from a list or mapping."""
    if isinstance(example, list):
        return [remove_none_values(v) if isinstance(v, Mapping | list) else v for v in example if v is not None]  # pyright: ignore[reportReturnType]
    if isinstance(example, Mapping):
        return {
            k: remove_none_values(v) if isinstance(v, Mapping | list) else v for k, v in example.items() if v is not None
        }  # pyright: ignore[reportReturnType]
    raise TypeError("Input must be a list or a dictionary.")


def _is_array_or_primitive(value: tp.Any) -> bool:
    if isinstance(value, int | float | bool | np.number | np.bool_ | np.ndarray | jax.Array | jnp.ndarray):
        return True
    if isinstance(value, np.generic):
        dt = value.dtype
        if dt is not object and getattr(dt, "kind", None) not in ("U", "S", "M", "m", "O"):
            return bool(jax.dtypes.issubdtype(dt, np.number) or jax.dtypes.issubdtype(dt, np.bool_))
    return False


def keep_array_and_primitives(example: TListOrMapping) -> TListOrMapping:
    """Recursively keep only NumPy/JAX arrays and numeric/bool primitives."""
    if isinstance(example, list):
        out_list = []
        for value in example:
            if isinstance(value, dict | list):
                nested = keep_array_and_primitives(value)
                if nested:
                    out_list.append(nested)
            elif _is_array_or_primitive(value):
                out_list.append(value)
        return out_list  # pyright: ignore[reportReturnType]
    if isinstance(example, Mapping):
        out_dict = {}
        for key, value in example.items():
            if isinstance(value, dict | list):
                nested = keep_array_and_primitives(value)
                if nested:
                    out_dict[key] = nested
            elif _is_array_or_primitive(value):
                out_dict[key] = value
        return out_dict  # pyright: ignore[reportReturnType]
    raise TypeError("Input must be a list or a dictionary.")


def keep_arrays_map(
    example: dict[str, tp.Any],
    array_fields: list[str] | None = None,
    drop_fields: list[str] | None = None,
) -> dict[str, tp.Any]:
    """Keep only array-compatible fields and convert them to NumPy arrays."""
    array_fields = array_fields or []
    drop_fields = drop_fields or []
    results = {}
    for k, v in example.items():
        if k in drop_fields:
            continue
        if k in array_fields:
            results[k] = np.asarray(v)
        elif isinstance(v, list | np.ndarray | jax.Array):
            if isinstance(v, list) and v and isinstance(v[0], dict):
                continue
            results[k] = np.asarray(v)
    return results


def _unpair_row(examples: dict[str, list[tp.Any]]) -> dict[str, list[tp.Any]]:
    """Convert a columnar batch of paired preference rows into unpaired rows."""
    batch_size = len(examples["chosen"])
    new_rows: dict[str, list[tp.Any]] = {
        "completion": examples["chosen"] + examples["rejected"],
        "label": [True] * batch_size + [False] * batch_size,
    }
    for key, values in examples.items():
        if key not in {"chosen", "rejected", "completion", "label"}:
            new_rows[key] = values + values
    return new_rows


def unpair_preference_dataset(dataset: DatasetType, num_proc: int | None = None, desc: str | None = None) -> DatasetType:
    """Convert a paired ``chosen``/``rejected`` dataset into unpaired ``completion``/``label`` rows."""
    if isinstance(dataset, DatasetDict):
        return DatasetDict(
            {key: unpair_preference_dataset(subset, num_proc=num_proc, desc=desc) for key, subset in dataset.items()}
        )
    try:
        return dataset.map(
            _unpair_row, batched=True, remove_columns=["chosen", "rejected"], num_proc=num_proc, desc=desc
        )
    except pa.ArrowInvalid:
        extra_cols = [c for c in dataset.column_names if c not in {"chosen", "rejected", "completion", "label"}]
        data: dict[str, list[tp.Any]] = {"completion": [], "label": [], **{c: [] for c in extra_cols}}
        for example in dataset:
            for completion, label in ((example["chosen"], True), (example["rejected"], False)):
                data["completion"].append(completion)
                data["label"].append(label)
                for col in extra_cols:
                    data[col].append(example[col])
        return Dataset.from_dict(data)  # pyright: ignore[reportReturnType]


def maybe_unpair_preference_dataset(
    dataset: DatasetType,
    num_proc: int | None = None,
    desc: str | None = None,
) -> DatasetType:
    """Unpair ``dataset`` if it contains both ``chosen`` and ``rejected`` columns."""
    cols = dataset[next(iter(dataset.keys()))].column_names if isinstance(dataset, DatasetDict) else dataset.column_names
    if "chosen" in cols and "rejected" in cols:
        return unpair_preference_dataset(dataset, num_proc=num_proc, desc=desc)
    return dataset


def extract_prompt(example: dict[str, Sequence]) -> dict[str, Sequence]:
    """Extract the longest common prefix of ``chosen`` and ``rejected`` as ``prompt``."""
    idx = 0
    limit = min(len(example["chosen"]), len(example["rejected"]))
    while idx < limit and example["chosen"][idx] == example["rejected"][idx]:
        idx += 1
    if idx < limit and idx > 0 and example["chosen"][idx - 1] == " ":
        idx -= 1
    if (
        idx > 0
        and isinstance(example["chosen"][idx - 1], Mapping)
        and (
            idx == len(example["chosen"]) == len(example["rejected"])
            or (idx == limit and example["chosen"][idx - 1].get("role") == "assistant")
        )
    ):
        idx -= 1
    return {
        "prompt": example["chosen"][:idx],
        "chosen": example["chosen"][idx:],
        "rejected": example["rejected"][idx:],
    }


def maybe_extract_prompt(example: dict[str, list]) -> dict[str, list]:
    """Extract a shared prompt from ``chosen``/``rejected`` unless an explicit compatible prompt exists."""
    if "chosen" not in example or "rejected" not in example:
        return example
    if "prompt" in example:
        if is_conversational({"prompt": example["prompt"]}) or not is_conversational({"chosen": example["chosen"]}):
            return example
    return extract_prompt({"chosen": example["chosen"], "rejected": example["rejected"]})  # pyright: ignore[reportReturnType]


def is_conversational_from_value(example: dict[str, tp.Any]) -> bool:
    """Return True if ``conversations``/``conversation`` holds legacy ``from``/``value`` dicts."""
    maybe_messages = example.get("conversations")
    if maybe_messages is None:
        maybe_messages = example.get("conversation")
    if isinstance(maybe_messages, list) and maybe_messages:
        first = maybe_messages[0]
        return isinstance(first, dict) and "from" in first and "value" in first
    return False
