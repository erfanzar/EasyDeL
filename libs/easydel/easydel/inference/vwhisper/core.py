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

"""Core vWhisper inference engine for JAX/XLA Whisper transcription and translation."""

from __future__ import annotations

import copy
import dataclasses
import typing as tp

import jax
import numpy as np
import spectrax as spx
from jax import numpy as jnp

from easydel.utils import Registry

from .config import vWhisperInferenceConfig
from .generation import _compiled_generate, get_decoder_input_ids
from .utils import chunk_iter_with_batch, process_audio_input

if tp.TYPE_CHECKING:
    from transformers import WhisperProcessor, WhisperTokenizer

    from easydel.modules.whisper import WhisperForConditionalGeneration


def _resolve_batch_size(instance: tp.Any, batch_size: int | None) -> int:
    if batch_size is None:
        cfg_bs = getattr(getattr(instance, "inference_config", None), "batch_size", None)
        batch_size = 1 if cfg_bs is None else cfg_bs
    if isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


@Registry.register("serve", "vwhisper")
class vWhisperInference:
    """JAX/XLA speech-to-text inference engine for Whisper models."""

    def __init__(
        self,
        model: WhisperForConditionalGeneration,
        tokenizer: WhisperTokenizer,
        processor: WhisperProcessor,
        inference_config: vWhisperInferenceConfig | None = None,
        dtype: jax.typing.DTypeLike = jnp.float32,
    ):
        base_config = vWhisperInferenceConfig() if inference_config is None else inference_config
        self.dtype = dtype
        self.processor = processor
        self.feature_extractor = self.processor.feature_extractor
        self.tokenizer = tokenizer
        self.model = model
        self.graphdef, self.graphstate = spx.export(model)
        generation_config = base_config.generation_config or self.model.generation_config
        if dataclasses.is_dataclass(base_config):
            resolved_config = dataclasses.replace(base_config, generation_config=generation_config)
        else:
            resolved_config = copy.copy(base_config)
            resolved_config.generation_config = generation_config
        self.generation_config = generation_config
        self.max_length = resolved_config.max_length or getattr(self.generation_config, "max_length", None)
        self.inference_config = resolved_config
        self.generate_function = _compiled_generate

    def _generate(
        self,
        input_features: jax.Array,
        language: str | None = None,
        task: str | None = None,
        return_timestamps: bool = False,
    ) -> jax.Array:
        """Run compiled Whisper generation on a batch of mel features."""
        return_timestamps = bool(return_timestamps)
        forced_decoder_ids = dict(
            get_decoder_input_ids(
                model_config=self.model.config,
                generation_config=self.generation_config,
                language=language,
                task=task,
                return_timestamps=return_timestamps,
                is_multilingual=self.inference_config.is_multilingual,
            )
        ) or {0: None}
        return self.generate_function(
            graphdef=self.graphdef,
            graphstate=self.graphstate,
            inference_config=self.inference_config,
            input_features=jnp.asarray(input_features, dtype=self.dtype),
            decoder_input_ids=forced_decoder_ids,
            return_timestamps=return_timestamps,
        ).sequences

    def _process_model_inputs(
        self,
        audio_input: str | bytes | np.ndarray | dict[str, np.ndarray | int],
        chunk_length_s: float = 30.0,
        stride_length_s: float | list[float] | None = None,
        batch_size: int | None = None,
    ):
        """Decode, resample, chunk, and extract mel features from ``audio_input``."""
        audio_array, stride = process_audio_input(audio_input=audio_input, feature_extractor=self.feature_extractor)
        if chunk_length_s:
            resolved_bs = _resolve_batch_size(self, batch_size)
            stride_s = chunk_length_s / 6 if stride_length_s is None else stride_length_s
            if isinstance(stride_s, int | float):
                stride_s = [stride_s, stride_s]
            sr = self.feature_extractor.sampling_rate
            chunk_length = round(chunk_length_s * sr)
            stride_left, stride_right = round(stride_s[0] * sr), round(stride_s[1] * sr)
            if chunk_length <= stride_left + stride_right:
                raise ValueError("Chunk length must be superior to stride length")
            yield from chunk_iter_with_batch(
                audio_array=audio_array,
                chunk_length=chunk_length,
                stride_left=stride_left,
                stride_right=stride_right,
                batch_size=resolved_bs,
                feature_extractor=self.feature_extractor,
            )
        else:
            if audio_array.shape[0] == 0:
                return
            processed = self.feature_extractor(
                audio_array, sampling_rate=self.feature_extractor.sampling_rate, return_tensors="np"
            )
            if stride is not None:
                processed["stride"] = [stride]
            yield processed

    def _process_model_outputs(
        self,
        model_outputs,
        return_timestamps: bool | None = None,
        return_language: str | None = None,
    ):
        """Decode chunk token outputs via ``tokenizer._decode_asr`` into ``{"text": ..., **optional}``."""
        flat = [dict(zip(out, t, strict=False)) for out in model_outputs for t in zip(*out.values(), strict=False)]
        time_precision = self.feature_extractor.chunk_length / self.model.config.max_source_positions
        sr = self.feature_extractor.sampling_rate
        for out in flat:
            if "stride" in out:
                cl, sl, s_r = out["stride"]
                out["stride"] = (cl / sr, sl / sr, s_r / sr)
        text, optional = self.tokenizer._decode_asr(
            flat, return_timestamps=return_timestamps, return_language=return_language, time_precision=time_precision
        )
        return {"text": text, **optional}

    def _single_batch_process(
        self,
        model_inputs: dict[str, tp.Any],
        batch_size: int,
        language: str | None = None,
        task: str | None = None,
        return_timestamps: bool = False,
    ):
        """Pad an incomplete batch to ``batch_size``, run ``_generate``, and trim padding."""
        batch_size = _resolve_batch_size(self, batch_size)
        return_timestamps = bool(return_timestamps)
        input_features = model_inputs.pop("input_features")
        actual_bs = input_features.shape[0]
        if actual_bs < batch_size:
            pad = np.zeros([batch_size - actual_bs, *input_features.shape[1:]], input_features.dtype)
            input_features = np.concatenate([input_features, pad])
        tokens = np.asarray(
            self._generate(
                input_features=input_features, language=language, task=task, return_timestamps=return_timestamps
            )[:actual_bs]
        )
        output: dict[str, tp.Any] = {"tokens": tokens[:, None, :]}
        if (stride := model_inputs.pop("stride", None)) is not None:
            output["stride"] = stride
        return output

    def generate(
        self,
        audio_input: str | bytes | np.ndarray | dict[str, np.ndarray | int],
        chunk_length_s: float = 30.0,
        stride_length_s: float | list[float] | None = None,
        batch_size: int | None = None,
        language: str | None = None,
        task: str | None = None,
        return_timestamps: bool | None = None,
    ):
        """Transcribe or translate ``audio_input`` into text and optional timestamp chunks."""
        resolved_bs = _resolve_batch_size(self, batch_size)
        language = self.inference_config.language if language is None else language
        task = self.inference_config.task if task is None else task
        resolved_ts = bool(self.inference_config.return_timestamps if return_timestamps is None else return_timestamps)
        outputs = [
            self._single_batch_process(
                model_inputs=batch,
                batch_size=resolved_bs,
                language=language,
                task=task,
                return_timestamps=resolved_ts,
            )
            for batch in self._process_model_inputs(
                audio_input=audio_input,
                chunk_length_s=chunk_length_s,
                stride_length_s=stride_length_s,
                batch_size=resolved_bs,
            )
        ]
        return self._process_model_outputs(outputs, return_timestamps=resolved_ts)

    __call__ = generate
