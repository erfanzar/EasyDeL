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
"""Process reward model preprocessing transform."""

from __future__ import annotations

import typing as tp


class PRMPreprocessTransform:
    """Tokenize process-reward examples into sparse token-classification labels."""

    def __init__(
        self,
        tokenizer: tp.Any,
        *,
        step_separator: str = "\n",
        max_length: int | None = 1024,
        max_completion_length: int | None = None,
        train_on_last_step_only: bool = False,
        is_eval: bool = False,
        pad_to_multiple_of: int | None = None,
        padding: bool | str = "max_length",
    ) -> None:
        self._tokenizer = tokenizer
        self._step_separator = step_separator
        self._max_length = max_length
        self._max_completion_length = max_completion_length
        self._train_on_last_step_only = train_on_last_step_only
        self._is_eval = is_eval
        self._pad_to_multiple_of = pad_to_multiple_of
        self._padding = padding
        pad_id = getattr(tokenizer, "pad_token_id", None)
        self._pad_token_id = 0 if pad_id is None else int(pad_id)

    def __call__(self, example: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Tokenize a raw PRM example unless it already contains ``input_ids`` and ``labels``."""
        if "input_ids" in example and "labels" in example:
            return example
        return self.tokenize_row(
            example,
            tokenizer=self._tokenizer,
            step_separator=self._step_separator,
            max_length=self._max_length,
            max_completion_length=self._max_completion_length,
            train_on_last_step_only=self._train_on_last_step_only,
            is_eval=self._is_eval,
            pad_token_id=self._pad_token_id,
            pad_to_multiple_of=self._pad_to_multiple_of,
            padding=self._padding,
        )

    @staticmethod
    def tokenize_row(
        features: dict[str, tp.Any],
        *,
        tokenizer: tp.Any,
        step_separator: str,
        max_length: int | None,
        max_completion_length: int | None,
        train_on_last_step_only: bool,
        is_eval: bool,
        pad_token_id: int | None = None,
        pad_to_multiple_of: int | None = None,
        padding: bool | str = "max_length",
    ) -> dict[str, list[int]]:
        """Tokenize one PRM row into ``input_ids``, ``attention_mask``, and sparse step ``labels``."""
        prompt_ids = list(tokenizer(features["prompt"], add_special_tokens=False)["input_ids"])
        completions = list(features["completions"])
        raw_labels = list(features["labels"])
        if len(completions) != len(raw_labels):
            raise ValueError("PRM examples must have the same number of `completions` and `labels`.")
        if not completions:
            raise ValueError("PRM examples require at least one completion step.")

        step_labels = [int(label) for label in raw_labels]
        separator_ids = list(tokenizer.encode(step_separator, add_special_tokens=False))
        completion_pieces = [
            list(tokenizer(completion, add_special_tokens=False)["input_ids"]) + separator_ids
            for completion in completions
        ]

        completion_budget = max_completion_length
        if max_length is not None:
            completion_budget = max_length if completion_budget is None else min(completion_budget, max_length)

        remaining = completion_budget
        emitted_steps: list[tuple[list[int], int]] = []
        for piece, step_label in zip(completion_pieces, step_labels, strict=True):
            if remaining is not None:
                if len(piece) > remaining:
                    break
                remaining -= len(piece)
            if piece:
                emitted_steps.append((piece, step_label))
        if not emitted_steps:
            raise ValueError("PRM requires room for at least one complete step including its separator.")

        completion_ids: list[int] = []
        labels: list[int] = []
        mask_non_final = bool(train_on_last_step_only and not is_eval)
        last_idx = len(emitted_steps) - 1
        for idx, (piece, step_label) in enumerate(emitted_steps):
            completion_ids.extend(piece)
            effective_label = -100 if (mask_non_final and idx < last_idx) else step_label
            labels.extend([-100] * (len(piece) - 1) + [effective_label])

        bos_token_id = getattr(tokenizer, "bos_token_id", None)
        has_bos = bos_token_id is not None
        prompt_body = prompt_ids[1:] if (has_bos and prompt_ids and prompt_ids[0] == bos_token_id) else prompt_ids

        if max_length is not None:
            prompt_budget = max(max_length - len(completion_ids), 0)
            if has_bos:
                if prompt_budget == 0:
                    prompt_ids = []
                elif prompt_budget == 1:
                    prompt_ids = [bos_token_id]
                else:
                    prompt_ids = [bos_token_id, *prompt_body[-(prompt_budget - 1) :]]
            else:
                prompt_ids = prompt_body[-prompt_budget:] if prompt_budget > 0 else []
        else:
            prompt_ids = [bos_token_id, *prompt_body] if has_bos else prompt_body

        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + labels
        attention_mask = [1] * len(input_ids)

        if padding is not False and padding != "do_not_pad":
            target_length = max_length if padding in ("max_length", True) else None
            base_len = len(input_ids) if target_length is None else target_length
            if pad_to_multiple_of is not None and base_len % pad_to_multiple_of != 0:
                target_length = ((base_len // pad_to_multiple_of) + 1) * pad_to_multiple_of
            if target_length is not None and len(input_ids) < target_length:
                pad_id = 0 if pad_token_id is None else int(pad_token_id)
                pad_len = target_length - len(input_ids)
                input_ids = input_ids + [pad_id] * pad_len
                attention_mask = attention_mask + [0] * pad_len
                labels = labels + [-100] * pad_len

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
