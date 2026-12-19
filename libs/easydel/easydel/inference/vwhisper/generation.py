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

"""Compiled generation and forced-decoder-ID helpers for vWhisper."""

import spectrax as spx
from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

from easydel.utils.compiling_utils import ejit


@ejit(static_argnames=["graphdef", "inference_config", "return_timestamps"])  # pyright: ignore[reportUntypedFunctionDecorator]
def _compiled_generate(  # pyright: ignore[reportUnusedFunction]
    graphdef,
    graphstate,
    inference_config,
    input_features,
    decoder_input_ids,
    return_timestamps,
):
    """JIT-compiled Whisper generation step."""
    model = spx.bind(graphdef, graphstate)
    generation_kwargs = inference_config.get_generation_kwargs()
    forced_decoder_ids = decoder_input_ids
    if forced_decoder_ids is None or (
        isinstance(forced_decoder_ids, dict | list | tuple) and len(forced_decoder_ids) == 0
    ):
        # ForceTokensLogitsProcessor treats {0: None} as a no-op and rejects an empty mapping.
        forced_decoder_ids = {0: None}
    with model.mesh:
        return model._force_generate(
            input_features=input_features,
            forced_decoder_ids=forced_decoder_ids,
            return_timestamps=return_timestamps,
            generation_config=inference_config.generation_config,
            **generation_kwargs,
        )


def get_decoder_input_ids(
    model_config,
    generation_config=None,
    task=None,
    language=None,
    return_timestamps=False,
    is_multilingual=None,
):
    """Build forced ``(position, token_id)`` tuples for language, task, and timestamp control."""
    generation_config = generation_config or model_config
    if is_multilingual is None:
        is_multilingual = getattr(generation_config, "is_multilingual", None)
        if is_multilingual is None:
            is_multilingual = getattr(model_config, "is_multilingual", None)

    decoder_input_ids: list[tuple[int, int]] = []
    if is_multilingual:
        if language is not None:
            lang = language.lower()
            if lang in generation_config.lang_to_id:
                language_token = lang
            elif lang in TO_LANGUAGE_CODE.values():
                language_token = f"<|{lang}|>"
            elif lang in TO_LANGUAGE_CODE:
                language_token = f"<|{TO_LANGUAGE_CODE[lang]}|>"
            else:
                acceptable = (
                    list(TO_LANGUAGE_CODE.values())
                    if len(lang) == 2
                    else (
                        list(generation_config.lang_to_id) if any(ch in lang for ch in "<|>") else list(TO_LANGUAGE_CODE)
                    )
                )
                raise ValueError(f"Unsupported language: {lang}. Language should be one of: {acceptable}.")
            decoder_input_ids.append((1, generation_config.lang_to_id[language_token]))
        decoder_input_ids.append((2, generation_config.task_to_id[task if task is not None else "transcribe"]))

    if not return_timestamps:
        no_ts_id = getattr(generation_config, "no_timestamps_token_id", None)
        if no_ts_id is not None and (not decoder_input_ids or decoder_input_ids[-1][1] != no_ts_id):
            decoder_input_ids.append(((decoder_input_ids[-1][0] + 1) if decoder_input_ids else 1, no_ts_id))

    return decoder_input_ids
