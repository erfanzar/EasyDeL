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
"""Triple preference optimization preprocessing and collators."""

from __future__ import annotations

import typing as tp

import numpy as np

from ..prompt_transforms import (
    extract_prompt_from_preference,
    maybe_apply_chat_template,
    maybe_convert_to_chatml,
    purify_example,
    resolve_example_tools,
)
from ..utils import DataCollatorForPreferenceGrain, DataCollatorForPreferenceTFDS, pad, pad_single


class TPOPreprocessTransform:
    """Tokenize triple-preference rows (prompt, chosen, rejected, reference) for TPO."""

    def __init__(
        self,
        tokenizer: tp.Any,
        max_prompt_length: int | None = None,
        max_completion_length: int | None = None,
        tools: list | None = None,
        label_pad_token_id: int = -100,
    ) -> None:
        self._tokenizer = tokenizer
        self._max_prompt_length = max_prompt_length
        self._max_completion_length = max_completion_length
        self._tools = tools
        self._label_pad_token_id = label_pad_token_id
        self._pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

    def __call__(self, example: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Convert one raw triple-preference row into tokenized TPO fields."""
        if "prompt_input_ids" in example and "reference_input_ids" in example:
            return example
        if "reference" not in example:
            raise ValueError("TPO requires a `reference` (gold) completion column.")

        raw = maybe_convert_to_chatml(dict(example))
        result = extract_prompt_from_preference(raw)
        if "prompt" not in result:
            raise ValueError(
                "TPO requires an explicit `prompt` column or chosen/rejected completions with a shared prefix."
            )
        result.setdefault("reference", raw["reference"])
        if "prompt" not in raw:
            prompt, reference = result["prompt"], result["reference"]
            if isinstance(prompt, str) and isinstance(reference, str):
                if not reference.startswith(prompt):
                    raise ValueError(
                        "The `reference` completion does not start with the implicit prompt extracted from "
                        "`chosen`/`rejected`; provide an explicit `prompt` column."
                    )
                result["reference"] = reference[len(prompt) :]
            elif isinstance(prompt, list) and isinstance(reference, list):
                if reference[: len(prompt)] != prompt:
                    raise ValueError(
                        "The `reference` conversation does not start with the implicit prompt extracted from "
                        "`chosen`/`rejected`; provide an explicit `prompt` column."
                    )
                result["reference"] = reference[len(prompt) :]

        tools = resolve_example_tools(result, self._tools)
        rendered_ref = maybe_apply_chat_template(
            {"prompt": result["prompt"], "completion": result["reference"]}, self._tokenizer, tools
        )["completion"]
        result = maybe_apply_chat_template(result, self._tokenizer, tools)
        result["reference"] = rendered_ref
        return self._tokenize(result)

    def _tokenize(self, example: dict[str, tp.Any]) -> dict[str, tp.Any]:
        prompt_ids = self._tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
        branches = {
            name: self._tokenizer(example[name], add_special_tokens=False)["input_ids"]
            for name in ("chosen", "rejected", "reference")
        }
        raw_eos = getattr(self._tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple)):
            eos_set = {int(tok) for tok in raw_eos if tok is not None}
            eos_id = int(raw_eos[0]) if raw_eos and raw_eos[0] is not None else None
        elif raw_eos is not None:
            eos_id = int(raw_eos)
            eos_set = {eos_id}
        else:
            eos_id = None
            eos_set = set()
        if eos_id is not None:
            branches = {
                k: ([*v, eos_id] if (not v or int(v[-1]) not in eos_set) else list(v))
                for k, v in branches.items()
            }
        if self._max_prompt_length is not None:
            prompt_ids = prompt_ids[-self._max_prompt_length :]
        if self._max_completion_length is not None:
            branches = {k: v[: self._max_completion_length] for k, v in branches.items()}

        prompt_len = len(prompt_ids)
        result = dict(example)
        result["prompt_input_ids"] = prompt_ids
        result["prompt_attention_mask"] = [1] * prompt_len
        for name, comp_ids in branches.items():
            full_ids = prompt_ids + comp_ids
            result[f"{name}_input_ids"] = full_ids
            result[f"{name}_attention_mask"] = [1] * len(full_ids)
            result[f"{name}_labels"] = [self._label_pad_token_id] * prompt_len + comp_ids
        return purify_example(result)


class DataCollatorForTriplePreferenceTFDS(DataCollatorForPreferenceTFDS):
    """TFDS collator for TPO chosen/rejected/reference triples."""

    include_reference: bool = True

    def __init__(
        self,
        max_prompt_length: int,
        max_completion_length: int,
        pad_token_id: int = 0,
        label_pad_token_id: int = -100,
        is_encoder_decoder: bool | None = False,
        pad_to_multiple_of: int | None = None,
        include_reference: bool = True,
    ) -> None:
        super().__init__(
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            pad_token_id=pad_token_id,
            label_pad_token_id=label_pad_token_id,
            is_encoder_decoder=is_encoder_decoder,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        self.include_reference = include_reference

    def __call__(self, features: list[dict[str, tp.Any]]) -> dict[str, tp.Any]:
        output = super().__call__(features)
        if not self.include_reference:
            return output
        chosen_ids = [self._extract_completion_arrays(f, "chosen")[0] for f in features]
        rejected_ids = [self._extract_completion_arrays(f, "rejected")[0] for f in features]
        ref_arrays = [self._extract_completion_arrays(f, "reference") for f in features]
        ref_ids = [x[0] for x in ref_arrays]
        ref_masks = [x[1] for x in ref_arrays]
        pad_len = self._resolve_pad_length([*chosen_ids, *rejected_ids, *ref_ids], self.max_completion_length)
        output["reference_input_ids"] = pad(ref_ids, pad_len, padding_value=self.pad_token_id)
        output["reference_attention_mask"] = pad(ref_masks, pad_len, padding_value=0)
        return output


class DataCollatorForTriplePreferenceGrain(DataCollatorForPreferenceGrain):
    """Grain collator for TPO chosen/rejected/reference triples."""

    include_reference: bool = True

    def __init__(
        self,
        max_prompt_length: int,
        max_completion_length: int,
        pad_token_id: int = 0,
        label_pad_token_id: int = -100,
        is_encoder_decoder: bool | None = False,
        pad_to_multiple_of: int | None = None,
        include_reference: bool = True,
    ) -> None:
        super().__init__(
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            pad_token_id=pad_token_id,
            label_pad_token_id=label_pad_token_id,
            is_encoder_decoder=is_encoder_decoder,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        self.include_reference = include_reference

    def __call__(self, features: dict[str, tp.Any]) -> dict[str, tp.Any]:
        output = super().__call__(features)
        if not self.include_reference:
            return output
        chosen_ids, _ = self._extract_completion_arrays(features, "chosen")
        rejected_ids, _ = self._extract_completion_arrays(features, "rejected")
        ref_ids, ref_mask = self._extract_completion_arrays(features, "reference")
        pad_len = self._resolve_pad_length([chosen_ids, rejected_ids, ref_ids], self.max_completion_length)
        output["reference_input_ids"] = pad_single(
            np.asarray(ref_ids, dtype=np.int32), pad_len, padding_value=self.pad_token_id
        )
        output["reference_attention_mask"] = pad_single(np.asarray(ref_mask, dtype=np.int32), pad_len, padding_value=0)
        return output
