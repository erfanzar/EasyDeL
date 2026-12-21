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
"""Lazy preprocessing transforms for SFT, preference, reward, RL, and embedding trainers."""

from __future__ import annotations

import json
import re
import threading
import typing as tp
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext

# Re-export base classes from data_managers
from easydel.data.transforms.base import Example, ExpandTransform, Transform
from easydel.data.transforms.mixture import (
    ASSISTANT_ONLY_FIELD,
    ASSISTANT_ONLY_TOKEN_FIELD,
    DATASET_ID_FIELD,
    DATASET_ID_TOKEN_FIELD,
)

from ._assistant_tracker import assistant_tracker_lock
from ._reward_sideband import is_reward_sideband
from .prompt_utils import apply_chat_template as apply_conversational_template
from .prompt_utils import (
    is_conversational,
    maybe_apply_chat_template,
    maybe_convert_to_chatml,
    maybe_extract_prompt,
    normalize_message_payload,
    resolve_example_tools,
)

_TRUNCATION_SIDE_LOCK = threading.RLock()
_DEFAULT_SFT_PADDING = object()
_GENERATION_TAG_RE = re.compile(r"\{%-?\s*generation\s*-?%\}")
_TOKENIZED_FIELDS = {
    "input_ids",
    "attention_mask",
    "labels",
    "position_ids",
    "segment_ids",
    "token_type_ids",
    "mm_token_type_ids",
    "pixel_values",
    "pixel_attention_mask",
    "pixel_values_videos",
    "image_sizes",
    "image_grid_thw",
    "video_grid_thw",
    "image_grid_hws",
    "image_position_ids",
    "image_embeds",
    "video_embeds",
    "image_features",
    "visual_embeds",
    "image_embed_positions",
    "image_embed_mask",
    "deepstack_visual_embeds",
    "visual_pos_masks",
    "embed_n_tok",
    "embed_dim",
    "n_images",
    "n_real_embeds",
    "seq_len",
    "aspect_ratio_ids",
    "aspect_ratio_mask",
    "cross_attention_mask",
    "second_per_grid_ts",
    "rope_deltas",
    "input_features",
    "feature_attention_mask",
    "audio_values",
    "audio_attention_mask",
    "completion_mask",
    "assistant_masks",
    ASSISTANT_ONLY_FIELD,
    ASSISTANT_ONLY_TOKEN_FIELD,
    DATASET_ID_FIELD,
    DATASET_ID_TOKEN_FIELD,
    "prompt_input_ids",
    "prompt_attention_mask",
    "chosen_input_ids",
    "chosen_attention_mask",
    "rejected_input_ids",
    "rejected_attention_mask",
    "reference_input_ids",
    "reference_attention_mask",
    "chosen_labels",
    "rejected_labels",
    "reference_labels",
    "completion_input_ids",
    "completion_attention_mask",
    "completion_labels",
    "input_ids_chosen",
    "input_ids_rejected",
    "attention_mask_chosen",
    "attention_mask_rejected",
    "label",
    "embedding_input_ids",
    "embedding_attention_mask",
    "reference_logps",
    "ref_chosen_logps",
    "ref_rejected_logps",
    "reference_chosen_log_probs",
    "reference_rejected_log_probs",
}
_GRPO_CONSUMED_TEXT_FIELDS = frozenset(
    {"prompt", "chosen", "rejected", "messages", "conversations", "conversation", "completion"}
)


def _prepend_bos(ids: list[int], bos_token_id: int | None, enabled: bool) -> list[int]:
    if enabled and bos_token_id is not None and (not ids or ids[0] != bos_token_id):
        return [bos_token_id, *ids]
    return ids


def _append_eos(ids: list[int], eos_token_id: int | None) -> list[int]:
    if eos_token_id is not None and (not ids or ids[-1] != eos_token_id):
        return [*ids, eos_token_id]
    return ids


def _pad_list(seq: list[int], target_len: int | None, pad_value: int, *, left: bool = False) -> list[int]:
    if target_len and len(seq) < target_len:
        pad_seq = [pad_value] * (target_len - len(seq))
        return pad_seq + seq if left else seq + pad_seq
    return seq


def _has_non_empty_prompt(value: tp.Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, list):
        return len(value) > 0
    return True


def preprocess_dataset_with_num_proc(dataset: tp.Any, transform: tp.Callable, num_proc: int | None) -> tp.Any:
    """Preprocess datasets through the trainers' shared source boundary with optional ``num_proc``."""
    if num_proc is None or dataset is None:
        return dataset
    from types import SimpleNamespace

    from datasets import Dataset

    from easydel.data.core.protocols import ShardedDataSource
    from easydel.data.sources.hf_wrapper import HFDatasetShardedSource

    from .base_trainer import BaseTrainer

    context = SimpleNamespace(arguments=SimpleNamespace(dataset_num_proc=num_proc))
    workers = BaseTrainer._dataset_preprocess_workers(context)
    context._dataset_preprocess_workers = lambda: workers
    if isinstance(dataset, dict):
        return {key: preprocess_dataset_with_num_proc(value, transform, workers) for key, value in dataset.items()}
    source = dataset if isinstance(dataset, ShardedDataSource) else HFDatasetShardedSource(dataset)
    result = BaseTrainer._preprocess_source(context, source, transform)
    return result._dataset if isinstance(dataset, Dataset) else result


def purify_example(example: dict, keep_fields: set[str] | None = None) -> dict:
    """Keep only tokenized/JAX-compatible fields (plus ``tools`` and optional ``keep_fields``)."""
    fields_to_keep = _TOKENIZED_FIELDS | {"tools"} | (keep_fields or set())
    return {k: v for k, v in example.items() if k in fields_to_keep}


def extract_prompt_from_preference(example: dict) -> dict:
    """Extract a shared prompt prefix from chosen/rejected (or promote ``messages`` to ``prompt``)."""
    sideband = {key: value for key, value in dict(example).items() if key != "messages"}
    result = {**sideband, **maybe_extract_prompt(example)}
    if any(key in result for key in ("prompt", "chosen", "rejected")):
        result.pop("messages", None)
    if "prompt" in result:
        return result
    messages = example.get("messages")
    if isinstance(messages, list):
        out = dict(result)
        out.pop("messages", None)
        out["prompt"] = messages
        return out
    return result


def apply_chat_template_to_preference(example: dict, tokenizer: tp.Any, tools: list | None = None) -> dict:
    """Apply chat template to preference prompt/chosen/rejected fields."""
    return apply_conversational_template(example, tokenizer, tools)


class GRPOPreprocessTransform(Transform):
    """Prompt-only left-padded preprocessing transform for GRPO and online RL trainers."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_prompt_length: int | None = None,
        tools: list | None = None,
        skip_apply_chat_template: bool = False,
        pad_to_multiple_of: int | None = None,
        chat_template_kwargs: dict[str, object] | None = None,
    ):
        self._tokenizer = tokenizer
        self._max_prompt_length = max_prompt_length
        self._tools = tools
        self._skip_apply_chat_template = skip_apply_chat_template
        self._pad_to_multiple_of = pad_to_multiple_of
        self._chat_template_kwargs = dict(chat_template_kwargs or {})
        self._pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self._fallback_prompt_token_id = (
            getattr(tokenizer, "eos_token_id", None)
            or getattr(tokenizer, "bos_token_id", None)
            or getattr(tokenizer, "unk_token_id", None)
            or self._pad_token_id
        )

    def __call__(self, example: Example) -> Example:
        if "input_ids" in example:
            return example
        example = maybe_convert_to_chatml(example)
        result = (
            dict(example)
            if ("prompt" in example and _has_non_empty_prompt(example.get("prompt")))
            else extract_prompt_from_preference(example)
        )
        prompt = result["prompt"]
        if isinstance(prompt, list) and not self._skip_apply_chat_template:
            prompt = self._tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
                tools=resolve_example_tools(result, self._tools),
                **self._chat_template_kwargs,
            )

        tokenized = self._tokenizer(
            prompt, padding=False, truncation=False, add_special_tokens=False, return_attention_mask=True
        )
        input_ids = list(tokenized["input_ids"])
        attention_mask = list(tokenized["attention_mask"])

        if self._max_prompt_length is not None:
            if self._max_prompt_length <= 0:
                input_ids, attention_mask = [], []
            elif len(input_ids) > self._max_prompt_length:
                input_ids = input_ids[-self._max_prompt_length :]
                attention_mask = attention_mask[-self._max_prompt_length :]

        if not input_ids or sum(attention_mask) == 0:
            input_ids = [int(self._fallback_prompt_token_id)]
            attention_mask = [1]

        target_length = self._resolve_prompt_pad_length(len(input_ids))
        result["input_ids"] = _pad_list(input_ids, target_length, self._pad_token_id, left=True)
        result["attention_mask"] = _pad_list(attention_mask, target_length, 0, left=True)

        keep_fields = {
            key
            for key, value in result.items()
            if key == "tools" or (key not in _GRPO_CONSUMED_TEXT_FIELDS and (value is None or is_reward_sideband(value)))
        }
        return purify_example(result, keep_fields=keep_fields)

    def _resolve_prompt_pad_length(self, prompt_length: int) -> int | None:
        target = self._max_prompt_length if self._max_prompt_length is not None else prompt_length
        if self._pad_to_multiple_of is not None and target % self._pad_to_multiple_of != 0:
            target = ((target // self._pad_to_multiple_of) + 1) * self._pad_to_multiple_of
        return target

    def __repr__(self) -> str:
        return f"GRPOPreprocessTransform(max_prompt={self._max_prompt_length})"


class PPOPreprocessTransform(GRPOPreprocessTransform):
    """Prompt-only preprocessing transform for PPO training."""

    def __repr__(self) -> str:
        return f"PPOPreprocessTransform(max_prompt={self._max_prompt_length})"


class KTOPreprocessTransform(Transform):
    """Preprocessing transform for unpaired preference rows (prompt, completion, label)."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_prompt_length: int | None = None,
        max_completion_length: int | None = None,
        add_special_tokens: bool = False,
        label_pad_token_id: int = -100,
        embedding_tokenizer: tp.Any = None,
        tools: list | None = None,
    ):
        self._tokenizer = tokenizer
        self._max_prompt_length = max_prompt_length
        self._max_completion_length = max_completion_length
        self._add_special_tokens = add_special_tokens
        self._label_pad_token_id = label_pad_token_id
        self._pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self._embedding_tokenizer = embedding_tokenizer
        self._tools = tools

    def __call__(self, example: Example) -> Example:
        if "prompt_input_ids" in example:
            return example
        example = maybe_convert_to_chatml(example)
        result = maybe_apply_chat_template(dict(example), self._tokenizer, resolve_example_tools(example, self._tools))
        return self._tokenize_rendered(result)

    def _tokenize_rendered(self, result: dict) -> Example:
        result = dict(result)
        prompt, completion, label = result["prompt"], result["completion"], result["label"]
        prompt_ids = _prepend_bos(
            self._tokenizer(prompt, add_special_tokens=False)["input_ids"],
            self._tokenizer.bos_token_id,
            self._add_special_tokens,
        )
        completion_ids = _append_eos(
            self._tokenizer(completion, add_special_tokens=False)["input_ids"], self._tokenizer.eos_token_id
        )

        if self._max_prompt_length is not None:
            prompt_ids = prompt_ids[-self._max_prompt_length :] if self._max_prompt_length > 0 else []
        if self._max_completion_length is not None:
            completion_ids = completion_ids[: max(self._max_completion_length, 0)]

        full_ids = prompt_ids + completion_ids
        result.update(
            {
                "prompt_input_ids": prompt_ids,
                "prompt_attention_mask": [1] * len(prompt_ids),
                "completion_input_ids": full_ids,
                "completion_attention_mask": [1] * len(full_ids),
                "completion_labels": [self._label_pad_token_id] * len(prompt_ids) + completion_ids,
                "label": bool(label),
            }
        )
        if self._embedding_tokenizer is not None:
            emb = self._embedding_tokenizer(prompt, truncation=True, add_special_tokens=False)
            result["embedding_input_ids"] = emb["input_ids"]
            result["embedding_attention_mask"] = emb["attention_mask"]
        return purify_example(result)

    def __repr__(self) -> str:
        return (
            f"KTOPreprocessTransform(max_prompt={self._max_prompt_length}, max_completion={self._max_completion_length})"
        )


class BCOPreprocessTransform(ExpandTransform):
    """ExpandTransform converting paired or unpaired preference rows into BCO examples."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_prompt_length: int | None = None,
        max_completion_length: int | None = None,
        add_special_tokens: bool = False,
        label_pad_token_id: int = -100,
        embedding_tokenizer: tp.Any = None,
        tools: list | None = None,
    ):
        self._tokenizer = tokenizer
        self._max_prompt_length = max_prompt_length
        self._max_completion_length = max_completion_length
        self._add_special_tokens = add_special_tokens
        self._label_pad_token_id = label_pad_token_id
        self._pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self._embedding_tokenizer = embedding_tokenizer
        self._tools = tools
        self._unpaired_transform = KTOPreprocessTransform(
            tokenizer=tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            add_special_tokens=add_special_tokens,
            label_pad_token_id=label_pad_token_id,
            embedding_tokenizer=embedding_tokenizer,
            tools=tools,
        )

    def __call__(self, example: Example) -> Iterator[Example]:
        if "prompt_input_ids" in example:
            yield example
            return
        if "completion" in example and "label" in example:
            yield self._tokenize_unpaired(example)
            return

        example = extract_prompt_from_preference(maybe_convert_to_chatml(example))
        example = maybe_apply_chat_template(example, self._tokenizer, resolve_example_tools(example, self._tools))
        prompt, chosen, rejected = example["prompt"], example["chosen"], example["rejected"]
        sideband = {
            k: v
            for k, v in example.items()
            if k not in {"prompt", "chosen", "rejected", "completion", "label", "messages", "text"}
        }
        yield self._tokenize_rendered_unpaired({**sideband, "prompt": prompt, "completion": chosen, "label": True})
        yield self._tokenize_rendered_unpaired({**sideband, "prompt": prompt, "completion": rejected, "label": False})

    def _tokenize_unpaired(self, example: dict) -> dict:
        return self._unpaired_transform(example)

    def _tokenize_rendered_unpaired(self, example: dict) -> dict:
        return self._unpaired_transform._tokenize_rendered(example)

    def __repr__(self) -> str:
        return (
            f"BCOPreprocessTransform(max_prompt={self._max_prompt_length}, max_completion={self._max_completion_length})"
        )


class DPOPreprocessTransform(Transform):
    """Preprocessing transform for paired preference data (DPO/CPO/ORPO)."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_prompt_length: int | None = None,
        max_completion_length: int | None = None,
        add_special_tokens: bool = False,
        tools: list | None = None,
        label_pad_token_id: int = -100,
    ):
        self._tokenizer = tokenizer
        self._max_prompt_length = max_prompt_length
        self._max_completion_length = max_completion_length
        self._add_special_tokens = add_special_tokens
        self._tools = tools
        self._label_pad_token_id = label_pad_token_id
        self._pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

    def __call__(self, example: Example) -> Example:
        if "prompt_input_ids" in example:
            return example
        result = extract_prompt_from_preference(maybe_convert_to_chatml(example))
        result = maybe_apply_chat_template(result, self._tokenizer, resolve_example_tools(result, self._tools))
        return self._tokenize(result)

    def _tokenize(self, example: dict) -> dict:
        result = dict(example)
        prompt, chosen, rejected = example["prompt"], example["chosen"], example["rejected"]
        eos_id = self._tokenizer.eos_token_id

        prompt_ids = _prepend_bos(
            self._tokenizer(prompt, add_special_tokens=False)["input_ids"],
            self._tokenizer.bos_token_id,
            self._add_special_tokens,
        )
        chosen_ids = _append_eos(self._tokenizer(chosen, add_special_tokens=False)["input_ids"], eos_id)
        rejected_ids = _append_eos(self._tokenizer(rejected, add_special_tokens=False)["input_ids"], eos_id)

        if self._max_prompt_length is not None:
            prompt_ids = prompt_ids[-self._max_prompt_length :] if self._max_prompt_length > 0 else []
        if self._max_completion_length is not None:
            max_comp = max(self._max_completion_length, 0)
            chosen_ids = chosen_ids[:max_comp]
            rejected_ids = rejected_ids[:max_comp]

        prompt_len = len(prompt_ids)
        chosen_full = prompt_ids + chosen_ids
        rejected_full = prompt_ids + rejected_ids
        chosen_labels = [self._label_pad_token_id] * prompt_len + chosen_ids
        rejected_labels = [self._label_pad_token_id] * prompt_len + rejected_ids

        max_seq_len = (
            self._max_prompt_length + self._max_completion_length
            if (self._max_prompt_length is not None and self._max_completion_length is not None)
            else None
        )
        prompt_mask = _pad_list([1] * prompt_len, self._max_prompt_length, 0, left=True)
        prompt_ids = _pad_list(prompt_ids, self._max_prompt_length, self._pad_token_id, left=True)

        result.update(
            {
                "prompt_input_ids": prompt_ids,
                "prompt_attention_mask": prompt_mask,
                "chosen_input_ids": _pad_list(chosen_full, max_seq_len, self._pad_token_id),
                "chosen_attention_mask": _pad_list([1] * len(chosen_full), max_seq_len, 0),
                "chosen_labels": _pad_list(chosen_labels, max_seq_len, self._label_pad_token_id),
                "rejected_input_ids": _pad_list(rejected_full, max_seq_len, self._pad_token_id),
                "rejected_attention_mask": _pad_list([1] * len(rejected_full), max_seq_len, 0),
                "rejected_labels": _pad_list(rejected_labels, max_seq_len, self._label_pad_token_id),
            }
        )
        return purify_example(result)

    def __repr__(self) -> str:
        return (
            f"DPOPreprocessTransform(max_prompt={self._max_prompt_length}, max_completion={self._max_completion_length})"
        )


class ORPOPreprocessTransform(DPOPreprocessTransform):
    """DPO-compatible preprocessing transform that validates scoreable completion labels for ORPO."""

    def __call__(self, example: Example) -> Example:
        if self._max_completion_length is not None and self._max_completion_length <= 0:
            raise ValueError("ORPO requires a positive max_completion_length.")
        result = super().__call__(example)
        for branch in ("chosen", "rejected"):
            if not any(
                label != self._label_pad_token_id and bool(active)
                for label, active in zip(result[f"{branch}_labels"], result[f"{branch}_attention_mask"], strict=True)
            ):
                raise ValueError(f"ORPO {branch} sequence has no scoreable completion labels.")
        return result

    def __repr__(self) -> str:
        return f"ORPOPreprocessTransform(max_prompt={self._max_prompt_length}, max_completion={self._max_completion_length})"


CPOPreprocessTransform = DPOPreprocessTransform


class RewardPreprocessTransform(Transform):
    """Preprocessing transform tokenizing chosen/rejected pairs for RewardTrainer."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_length: int,
        truncation: bool = True,
        pad_to_multiple_of: int | None = None,
    ):
        self._tokenizer = tokenizer
        self._max_length = max_length
        self._truncation = truncation
        self._pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, example: Example) -> Example:
        if "input_ids_chosen" in example:
            return example
        example = maybe_convert_to_chatml(example)
        had_prompt = "prompt" in example
        had_conv_prompt = isinstance(example.get("prompt"), list)
        had_conv_pair = any(isinstance(example.get(k), list) for k in ("chosen", "rejected"))
        result = extract_prompt_from_preference(example)
        was_conversational = is_conversational(result)
        result = maybe_apply_chat_template(result, self._tokenizer, resolve_example_tools(result))

        chosen, rejected, prompt = result["chosen"], result["rejected"], result.get("prompt", "")
        should_prefix = ((not had_prompt) and ("prompt" in result)) or had_conv_prompt or had_conv_pair
        if prompt and (should_prefix or not (chosen.startswith(prompt) and rejected.startswith(prompt))):
            chosen, rejected = prompt + chosen, prompt + rejected

        tok_kwargs = {
            "truncation": self._truncation,
            "max_length": self._max_length,
            "padding": "max_length" if self._max_length else False,
            "pad_to_multiple_of": self._pad_to_multiple_of,
            "add_special_tokens": not was_conversational,
            "return_attention_mask": True,
        }
        chosen_tok = self._tokenizer(chosen, **tok_kwargs)
        rejected_tok = self._tokenizer(rejected, **tok_kwargs)
        result["input_ids_chosen"] = chosen_tok["input_ids"]
        result["attention_mask_chosen"] = chosen_tok["attention_mask"]
        result["input_ids_rejected"] = rejected_tok["input_ids"]
        result["attention_mask_rejected"] = rejected_tok["attention_mask"]
        return purify_example(result, keep_fields={"margin"})

    def __repr__(self) -> str:
        return f"RewardPreprocessTransform(max_length={self._max_length})"


class SFTPreprocessTransform(Transform):
    """Preprocessing transform for SFT supporting chat templates, prompt/completion, and plain text."""

    preserves_row_count = True

    def __init__(
        self,
        tokenizer: tp.Any,
        max_length: int,
        text_field: str = "text",
        messages_field: str = "messages",
        mask_prompt: bool = False,
        add_eos: bool = True,
        truncation: bool = True,
        truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_start",
        padding: bool | str | object = _DEFAULT_SFT_PADDING,
        pad_to_multiple_of: int | None = None,
        formatting_func: tp.Callable | None = None,
        packing_mode: bool = False,
    ):
        self._tokenizer = tokenizer
        self._max_length = max_length
        self._text_field = text_field
        self._messages_field = messages_field
        self._mask_prompt = mask_prompt
        self._add_eos = add_eos
        self._truncation = truncation
        self._truncation_mode = truncation_mode
        self._pad_to_multiple_of = pad_to_multiple_of
        self._formatting_func = formatting_func

        if packing_mode:
            self._padding: bool | str = False
            self._padding_explicitly_set = False
            if padding is not _DEFAULT_SFT_PADDING and padding not in (False, "do_not_pad"):
                warnings.warn(
                    "SFTPreprocessTransform: packing_mode=True overrides padding to False. "
                    f"Ignoring requested padding={padding!r}.",
                    stacklevel=2,
                )
        elif padding is _DEFAULT_SFT_PADDING:
            self._padding = "max_length"
            self._padding_explicitly_set = False
        else:
            self._padding = tp.cast(bool | str, padding)
            self._padding_explicitly_set = True
            if self._padding in ("max_length", True) and self._max_length:
                warnings.warn(
                    "SFTPreprocessTransform: padding='max_length' pads every row to max_length, "
                    "which makes downstream sequence packing inefficient. "
                    "Use packing_mode=True or pass padding=False when packing.",
                    stacklevel=2,
                )

        self._packing_mode = packing_mode
        chat_template = getattr(tokenizer, "chat_template", None)
        self._return_assistant_tokens_mask = bool(
            mask_prompt and isinstance(chat_template, str) and _GENERATION_TAG_RE.search(chat_template) is not None
        )
        if mask_prompt and not self._return_assistant_tokens_mask:
            warnings.warn(
                "SFTPreprocessTransform: mask_prompt=True was requested, but the tokenizer's "
                "chat_template lacks Jinja `{% generation %}` tags (or no chat_template is set). "
                "Conversational rows will not emit tokenizer `assistant_masks` during preprocessing; "
                "rely on downstream trainer span-masking or explicit completion masks.",
                UserWarning,
                stacklevel=2,
            )

    def _extract_sft_messages(self, result: dict) -> list[dict[str, tp.Any]] | None:
        raw = result.get(self._messages_field)
        if raw is None and self._messages_field != "messages":
            raw = result.get("messages")
        messages = normalize_message_payload(raw, allow_plain_text=True)
        if messages:
            if self._messages_field in result:
                result[self._messages_field] = messages
            elif "messages" in result:
                result["messages"] = messages
            return messages
        return self._normalize_message_list(result.get(self._text_field))

    def __call__(self, example: Example) -> Example:
        if "input_ids" in example:
            return example

        result = dict(example)
        if self._formatting_func is not None:
            formatted = self._formatting_func(example)
            if isinstance(formatted, dict):
                result = formatted
            else:
                result = dict(example)
                for k in (self._messages_field, "messages", "conversations", "conversation", "prompt", "completion"):
                    result.pop(k, None)
                result[self._text_field] = formatted if isinstance(formatted, str) else str(formatted)

        result = maybe_convert_to_chatml(result)
        messages = self._extract_sft_messages(result)
        if messages:
            return self._tokenize_conversational(result, messages)
        if "prompt" in result and "completion" in result:
            return self._tokenize_prompt_completion(result)
        if self._text_field in result:
            return self._tokenize_text(result)
        return result

    def map_batch(self, examples: list[Example]) -> list[Example]:
        """Apply SFT preprocessing to a small batch, sharing batched tokenizer calls where safe."""
        if self._formatting_func is not None or self._return_assistant_tokens_mask:
            return [self(example) for example in examples]

        outputs: list[Example | None] = [None] * len(examples)
        tokenization_jobs: dict[bool, list[tuple[int, dict, str]]] = {False: [], True: []}
        conversational_jobs: dict[str, tuple[list | None, list[tuple[int, dict, list]]]] = {}

        for index, example in enumerate(examples):
            if "input_ids" in example:
                outputs[index] = example
                continue
            result = maybe_convert_to_chatml(dict(example))
            messages = self._extract_sft_messages(result)
            if messages:
                self._prepare_batched_conversational(index, result, messages, conversational_jobs)
            elif "prompt" in result and "completion" in result:
                outputs[index] = self._tokenize_prompt_completion(result)
            elif self._text_field in result:
                tokenization_jobs[True].append((index, result, self._maybe_append_eos(result[self._text_field])))
            else:
                outputs[index] = result

        for _, (tools, jobs) in conversational_jobs.items():
            if len(jobs) == 1:
                idx, res, msgs = jobs[0]
                self._prepare_rendered_conversational(idx, res, msgs, tools, tokenization_jobs)
                continue
            try:
                with self._temporary_truncation_side():
                    tokens = self._tokenizer.apply_chat_template(
                        [msgs for _, _, msgs in jobs],
                        tools=tools,
                        tokenize=True,
                        return_dict=True,
                        return_attention_mask=True,
                        truncation=self._truncation,
                        max_length=self._max_length,
                        padding=self._tokenizer_padding(),
                        pad_to_multiple_of=self._pad_to_multiple_of,
                        return_tensors="np",
                    )
                id_rows = self._as_int32_rows(tokens["input_ids"])
                mask_rows = self._as_int32_rows(tokens["attention_mask"])
                for row_idx, (ex_idx, res, _) in enumerate(jobs):
                    outputs[ex_idx] = self._finalize_batched_row(res, id_rows[row_idx], mask_rows[row_idx])
            except Exception:
                for ex_idx, res, msgs in jobs:
                    self._prepare_rendered_conversational(ex_idx, res, msgs, tools, tokenization_jobs)

        for add_special, jobs in tokenization_jobs.items():
            if not jobs:
                continue
            with self._temporary_truncation_side():
                tokens = self._tokenizer(
                    [text for _, _, text in jobs],
                    truncation=self._truncation,
                    max_length=self._max_length,
                    padding=self._tokenizer_padding(),
                    pad_to_multiple_of=self._pad_to_multiple_of,
                    return_attention_mask=True,
                    add_special_tokens=add_special,
                    return_tensors="np",
                )
            id_rows = self._as_int32_rows(tokens["input_ids"])
            mask_rows = self._as_int32_rows(tokens["attention_mask"])
            for row_idx, (ex_idx, res, _) in enumerate(jobs):
                outputs[ex_idx] = self._finalize_batched_row(res, id_rows[row_idx], mask_rows[row_idx])

        return [tp.cast(Example, output) for output in outputs if output is not None]

    def _finalize_batched_row(self, result: dict, input_ids: tp.Any, attention_mask: tp.Any) -> Example:
        emit_zero_mask = bool(result.pop("_emit_zero_assistant_mask", False))
        if self._pad_to_multiple_of is not None:
            if not isinstance(input_ids, list):
                input_ids = [int(token) for token in input_ids]
            if not isinstance(attention_mask, list):
                attention_mask = [int(value) for value in attention_mask]
        result["input_ids"] = input_ids
        result["attention_mask"] = attention_mask
        if emit_zero_mask:
            result["assistant_masks"] = [0] * len(input_ids)
        return purify_example(self._pad_row_to_multiple(result))

    def _prepare_batched_conversational(
        self,
        index: int,
        result: dict,
        messages: list,
        conversational_jobs: dict[str, tuple[list | None, list[tuple[int, dict, list]]]],
    ) -> None:
        normalized = normalize_message_payload(messages, allow_plain_text=True)
        if normalized:
            messages = normalized
        tools = resolve_example_tools(result)
        key = self._tool_cache_key(tools)
        conversational_jobs.setdefault(key, (tools, []))[1].append((index, result, messages))

    def _prepare_rendered_conversational(
        self,
        index: int,
        result: dict,
        messages: list,
        tools: list | None,
        tokenization_jobs: dict[bool, list[tuple[int, dict, str]]],
    ) -> None:
        fallback_exc: Exception | None = None
        try:
            text = self._tokenizer.apply_chat_template(messages, tokenize=False, tools=tools)
            used_template = True
        except Exception:
            try:
                text = self._tokenizer.apply_chat_template(messages, tokenize=False)
                used_template = True
            except Exception as exc:
                fallback_exc = exc
                text = self._simple_format_messages(messages)
                used_template = False

        if not used_template:
            text = self._maybe_append_eos(text)
            if self._mask_prompt:
                warnings.warn(
                    "SFTPreprocessTransform._prepare_rendered_conversational: chat template rendering failed "
                    f"({type(fallback_exc).__name__}: {fallback_exc}); emitting all-zero `assistant_masks` "
                    "to prevent prompt tokens from leaking into loss.",
                    UserWarning,
                    stacklevel=2,
                )
                result["_emit_zero_assistant_mask"] = True
        tokenization_jobs[not used_template].append((index, result, text))

    @staticmethod
    def _tool_cache_key(tools: list | None) -> str:
        if tools is None:
            return ""
        try:
            return json.dumps(tools, ensure_ascii=False, sort_keys=True)
        except Exception:
            return repr(tools)

    @staticmethod
    def _as_int32_rows(value: tp.Any) -> tp.Any:
        try:
            import numpy as np

            return np.asarray(value, dtype=np.int32)
        except Exception:
            return value

    @staticmethod
    def _normalize_message_list(messages: tp.Any) -> list[dict[str, tp.Any]] | None:
        return normalize_message_payload(messages, allow_plain_text=False)

    def _tokenize_conversational(self, example: dict, messages: list) -> dict:
        result = dict(example)
        normalized = normalize_message_payload(messages, allow_plain_text=True)
        if normalized:
            messages = normalized
        tools = resolve_example_tools(result)

        try:
            with self._assistant_tracker_guard(), self._temporary_truncation_side():
                if self._return_assistant_tokens_mask:
                    processed = self._tokenizer.apply_chat_template(
                        messages,
                        return_dict=True,
                        return_attention_mask=True,
                        return_assistant_tokens_mask=True,
                        truncation=False,
                        padding=False,
                        tools=tools,
                    )
                    processed = self._truncate_and_pad_masked_row(processed)
                else:
                    processed = self._tokenizer.apply_chat_template(
                        messages,
                        return_dict=True,
                        return_attention_mask=True,
                        return_assistant_tokens_mask=False,
                        truncation=self._truncation,
                        max_length=self._max_length,
                        padding=self._tokenizer_padding(),
                        pad_to_multiple_of=self._pad_to_multiple_of,
                        tools=tools,
                    )
            result.update(processed)
        except Exception as primary_exc:
            recovered_masked = False
            if self._return_assistant_tokens_mask and tools:
                try:
                    with self._assistant_tracker_guard(), self._temporary_truncation_side():
                        processed = self._tokenizer.apply_chat_template(
                            messages,
                            return_dict=True,
                            return_attention_mask=True,
                            return_assistant_tokens_mask=True,
                            truncation=False,
                            padding=False,
                        )
                        processed = self._truncate_and_pad_masked_row(processed)
                    result.update(processed)
                    recovered_masked = True
                except Exception:
                    recovered_masked = False

            if not recovered_masked:
                try:
                    text = self._tokenizer.apply_chat_template(messages, tokenize=False)
                    used_template = True
                except Exception:
                    text = self._maybe_append_eos(self._simple_format_messages(messages))
                    used_template = False

                with self._temporary_truncation_side():
                    tokens = self._tokenizer(
                        text,
                        truncation=self._truncation,
                        max_length=self._max_length,
                        padding=self._tokenizer_padding(),
                        pad_to_multiple_of=self._pad_to_multiple_of,
                        add_special_tokens=not used_template,
                        return_attention_mask=True,
                    )
                result["input_ids"] = tokens["input_ids"]
                result["attention_mask"] = tokens["attention_mask"]
                if self._mask_prompt:
                    warnings.warn(
                        "SFTPreprocessTransform._tokenize_conversational: chat template masking failed "
                        f"({type(primary_exc).__name__}: {primary_exc}); emitting all-zero `assistant_masks` "
                        "to prevent prompt tokens from leaking into loss.",
                        UserWarning,
                        stacklevel=2,
                    )
                    result["assistant_masks"] = [0] * len(tokens["input_ids"])

        return purify_example(self._pad_row_to_multiple(result))

    def _assistant_tracker_guard(self) -> tp.ContextManager[tp.Any]:
        return assistant_tracker_lock() if self._return_assistant_tokens_mask else nullcontext()

    def _truncate_and_pad_masked_row(self, processed: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
        row = {key: (list(value) if isinstance(value, (list, tuple)) else value) for key, value in processed.items()}
        ids = row.get("input_ids")
        if not isinstance(ids, list):
            return row
        length = len(ids)
        per_token = [key for key, value in row.items() if isinstance(value, list) and len(value) == length]
        if self._truncation and self._max_length and length > self._max_length:
            cut = (
                slice(length - self._max_length, None)
                if self._truncation_mode == "keep_end"
                else slice(0, self._max_length)
            )
            for key in per_token:
                row[key] = row[key][cut]
        if self._tokenizer_padding() in ("max_length", True) and self._max_length:
            pad_len = self._max_length - len(row["input_ids"])
            if pad_len > 0:
                pad_id = getattr(self._tokenizer, "pad_token_id", 0) or 0
                left = getattr(self._tokenizer, "padding_side", "right") == "left"
                for key in per_token:
                    fill = [pad_id if key == "input_ids" else (-100 if key == "labels" else 0)] * pad_len
                    row[key] = fill + row[key] if left else row[key] + fill
        return row

    def _simple_format_messages(self, messages: list) -> str:
        normalized = normalize_message_payload(messages, allow_plain_text=True)
        if normalized:
            messages = normalized
        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                parts.append(f"<|user|>\n{msg}")
                continue
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "assistant" and msg.get("tool_calls"):
                tool_str = json.dumps(msg["tool_calls"], ensure_ascii=False)
                content = (
                    f"{content}\n<tool_calls>{tool_str}</tool_calls>"
                    if content
                    else f"<tool_calls>{tool_str}</tool_calls>"
                )
            if role == "tool":
                content = f'<tool_response name="{msg.get("name", "tool")}">{content}</tool_response>'
            parts.append(f"<|{role}|>\n{content}")
        return "\n".join(parts)

    @staticmethod
    def _extract_token_ids(encoded: tp.Any) -> list[int]:
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return list(encoded)

    def _maybe_append_eos(self, text: str) -> str:
        eos_token = getattr(self._tokenizer, "eos_token", None)
        if self._add_eos and eos_token and not text.endswith(eos_token):
            return text + eos_token
        return text

    def _tokenize_prompt_completion(self, example: dict) -> dict:
        raw_example = maybe_convert_to_chatml(dict(example))
        raw_prompt = raw_example.get("prompt")
        result = maybe_apply_chat_template(raw_example, self._tokenizer, resolve_example_tools(raw_example))
        prompt = result["prompt"]
        full_text = prompt + self._maybe_append_eos(result["completion"])

        with self._temporary_truncation_side():
            tokens = self._tokenizer(
                full_text,
                truncation=self._truncation,
                max_length=self._max_length,
                padding=self._tokenizer_padding(),
                pad_to_multiple_of=self._pad_to_multiple_of,
                return_attention_mask=True,
                add_special_tokens=False,
            )
        result["input_ids"] = tokens["input_ids"]
        result["attention_mask"] = tokens["attention_mask"]

        if self._mask_prompt:
            if isinstance(raw_prompt, list):
                prompt_ids = self._extract_token_ids(
                    self._tokenizer.apply_chat_template(
                        raw_prompt, tokenize=True, add_generation_prompt=True, tools=resolve_example_tools(raw_example)
                    )
                )
            else:
                prompt_ids = self._extract_token_ids(self._tokenizer(prompt, add_special_tokens=False))
            retained_length = sum(tokens["attention_mask"])
            removed_left = 0
            if self._truncation and self._truncation_mode == "keep_end":
                full_ids = self._tokenizer(full_text, add_special_tokens=False, truncation=False, padding=False)[
                    "input_ids"
                ]
                removed_left = max(len(full_ids) - retained_length, 0)
            prompt_len = max(len(prompt_ids) - removed_left, 0)
            token_index = 0
            completion_mask = []
            for active in tokens["attention_mask"]:
                completion_mask.append(int(bool(active) and token_index >= prompt_len))
                token_index += int(bool(active))
            result["completion_mask"] = completion_mask

        return purify_example(self._pad_row_to_multiple(result))

    def _tokenize_text(self, example: dict) -> dict:
        result = dict(example)
        text = self._maybe_append_eos(example[self._text_field])
        with self._temporary_truncation_side():
            tokens = self._tokenizer(
                text,
                truncation=self._truncation,
                max_length=self._max_length,
                padding=self._tokenizer_padding(),
                pad_to_multiple_of=self._pad_to_multiple_of,
                return_attention_mask=True,
            )
        result["input_ids"] = tokens["input_ids"]
        result["attention_mask"] = tokens["attention_mask"]
        return purify_example(self._pad_row_to_multiple(result))

    def __repr__(self) -> str:
        return f"SFTPreprocessTransform(max_length={self._max_length}, mask_prompt={self._mask_prompt})"

    def _tokenizer_padding(self) -> bool | str:
        return False if (self._padding == "max_length" and not self._max_length) else self._padding

    @contextmanager
    def _temporary_truncation_side(self) -> Iterator[None]:
        if not self._truncation or not hasattr(self._tokenizer, "truncation_side"):
            yield
            return
        desired_side = "left" if self._truncation_mode == "keep_end" else "right"
        with _TRUNCATION_SIDE_LOCK:
            previous_side = self._tokenizer.truncation_side
            changed = previous_side != desired_side
            if changed:
                self._tokenizer.truncation_side = desired_side
            try:
                yield
            finally:
                if changed:
                    self._tokenizer.truncation_side = previous_side

    def _pad_row_to_multiple(self, result: dict) -> dict:
        if self._pad_to_multiple_of is None or self._pad_to_multiple_of <= 1:
            return result
        input_ids = result.get("input_ids")
        if not isinstance(input_ids, list):
            return result
        remainder = len(input_ids) % self._pad_to_multiple_of
        if remainder == 0:
            return result
        pad_len = self._pad_to_multiple_of - remainder
        pad_token_id = getattr(self._tokenizer, "pad_token_id", 0)
        pad_token_id = 0 if pad_token_id is None else pad_token_id
        left = getattr(self._tokenizer, "padding_side", "right") == "left"
        padded = dict(result)
        padded["input_ids"] = _pad_list(input_ids, len(input_ids) + pad_len, pad_token_id, left=left)
        for key, pad_value in (("attention_mask", 0), ("completion_mask", 0), ("assistant_masks", 0), ("labels", -100)):
            value = padded.get(key)
            if isinstance(value, list) and len(value) == len(input_ids):
                padded[key] = _pad_list(value, len(input_ids) + pad_len, pad_value, left=left)
        return padded


class EmbeddingPreprocessTransform(Transform):
    """Transform tokenizing query/positive/(optional) negative columns for contrastive embeddings."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_length: int = 512,
        query_field: str = "query",
        positive_field: str = "positive",
        negative_field: str | None = None,
    ):
        self._tokenizer = tokenizer
        self._max_length = max_length
        self._query_field = query_field
        self._positive_field = positive_field
        self._negative_field = negative_field

    def __call__(self, example: Example) -> Example:
        if "query_input_ids" in example and "positive_input_ids" in example:
            return example
        fields = [("query", self._query_field), ("positive", self._positive_field)]
        if self._negative_field and example.get(self._negative_field) is not None:
            fields.append(("negative", self._negative_field))
        result: dict[str, tp.Any] = {}
        for prefix, field_name in fields:
            encoded = self._tokenizer(
                example[field_name],
                truncation=True,
                max_length=self._max_length,
                padding="max_length",
                return_attention_mask=True,
            )
            result[f"{prefix}_input_ids"] = encoded["input_ids"]
            result[f"{prefix}_attention_mask"] = encoded["attention_mask"]
        return result

    def __repr__(self) -> str:
        return (
            f"EmbeddingPreprocessTransform(max_length={self._max_length}, "
            f"query={self._query_field}, positive={self._positive_field}, negative={self._negative_field})"
        )
