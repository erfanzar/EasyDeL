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

"""Audio decoding, resampling, and overlapping-chunk batching utilities for vWhisper."""

import math

import numpy as np
import requests


def chunk_iter_with_batch(
    audio_array: np.ndarray,
    chunk_length: int,
    stride_left: int,
    stride_right: int,
    batch_size: int,
    feature_extractor,
):
    """Yield batched overlapping mel-feature chunks and stride metadata from a 1D audio array."""
    if batch_size is None or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if chunk_length <= 0:
        raise ValueError(f"chunk_length must be positive, got {chunk_length!r}")
    if stride_left < 0 or stride_right < 0:
        raise ValueError(f"stride_left and stride_right must be non-negative, got ({stride_left!r}, {stride_right!r})")
    step = chunk_length - stride_left - stride_right
    if step <= 0:
        raise ValueError(f"step (chunk_length - stride_left - stride_right) must be > 0, got {step}")

    inputs_len = audio_array.shape[0]
    if inputs_len == 0:
        return

    chunk_starts: list[int] = []
    start = 0
    while start < inputs_len:
        chunk_starts.append(start)
        if start + chunk_length >= inputs_len:
            break
        start += step

    all_starts = np.asarray(chunk_starts, dtype=np.int64)
    for idx in np.array_split(np.arange(len(all_starts)), math.ceil(len(all_starts) / batch_size)):
        starts = all_starts[idx]
        ends = starts + chunk_length
        chunks = [audio_array[s:e] for s, e in zip(starts, ends, strict=False)]
        processed = feature_extractor(chunks, sampling_rate=feature_extractor.sampling_rate, return_tensors="np")
        yield {
            "stride": [
                (int(c.shape[0]), 0 if int(s) == 0 else stride_left, 0 if int(e) >= inputs_len else stride_right)
                for c, s, e in zip(chunks, starts, ends, strict=False)
            ],
            **processed,
        }


def process_audio_input(
    audio_input: str | bytes | np.ndarray | dict[str, np.ndarray | int],
    feature_extractor,
    timeout: float = 30.0,
):
    """Normalize a file path, URL, bytes, array, or ``{array, sampling_rate}`` dict to 1D audio + optional stride."""
    stride = None
    if isinstance(audio_input, str):
        if audio_input.startswith(("http://", "https://")):
            resp = requests.get(audio_input, timeout=timeout)
            resp.raise_for_status()
            audio_input = resp.content
        else:
            with open(audio_input, "rb") as f:
                audio_input = f.read()

    if isinstance(audio_input, bytes):
        from transformers.pipelines.audio_utils import ffmpeg_read

        audio_input = ffmpeg_read(audio_input, feature_extractor.sampling_rate)

    ratio = 1.0
    if isinstance(audio_input, dict):
        stride = audio_input.get("stride", None)
        if not ("sampling_rate" in audio_input and "array" in audio_input):
            raise ValueError(
                "When passing a dictionary to WhisperPipline, the dict needs to contain an 'array' key "
                "containing the numpy array representing the audio, and a 'sampling_rate' key "
                "containing the sampling rate associated with the audio array."
            )
        in_sr = audio_input.get("sampling_rate")
        audio_input = audio_input.get("array", None)
        if in_sr != feature_extractor.sampling_rate:
            try:
                import librosa  # type:ignore
            except ImportError as err:
                raise ImportError(
                    "To support resampling audio files, please install 'librosa' and 'soundfile'."
                ) from err
            audio_input = librosa.resample(audio_input, orig_sr=in_sr, target_sr=feature_extractor.sampling_rate)
            ratio = feature_extractor.sampling_rate / in_sr

    if not isinstance(audio_input, np.ndarray):
        raise ValueError(f"We expect a numpy ndarray as input, got `{type(audio_input)}`")
    if len(audio_input.shape) != 1:
        raise ValueError("We expect a single channel audio input for AutomaticSpeechRecognitionPipeline")

    if stride is not None:
        if len(stride) != 2:
            raise ValueError(f"Expected stride to be a 2-tuple (left, right), got {stride!r}")
        sl, sr = round(stride[0] * ratio), round(stride[1] * ratio)
        if sl < 0 or sr < 0:
            raise ValueError("Stride values must be non-negative")
        if sl + sr > audio_input.shape[0]:
            raise ValueError("Stride is too large for input")
        stride = (audio_input.shape[0], sl, sr)

    return audio_input, stride
