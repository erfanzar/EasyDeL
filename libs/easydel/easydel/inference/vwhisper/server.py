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

"""Standalone OpenAI-compatible FastAPI server for vWhisper transcription and translation."""

import asyncio
import os
import tempfile
import threading
import typing as tp
from contextlib import asynccontextmanager
from enum import StrEnum

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from jax import numpy as jnp
from pydantic import BaseModel, Field
from transformers import WhisperProcessor, WhisperTokenizer

import easydel as ed

from .core import vWhisperInference

DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_UPLOAD_BYTES_ENV_VAR = "VWHISPER_MAX_UPLOAD_BYTES"
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def _resolve_max_upload_bytes(max_upload_bytes: int | None = None) -> int:
    """Resolve upload size cap from explicit value, ``VWHISPER_MAX_UPLOAD_BYTES``, or 100 MiB."""
    if max_upload_bytes is None:
        raw_env = os.environ.get(MAX_UPLOAD_BYTES_ENV_VAR)
        if raw_env is None or not raw_env.strip():
            return DEFAULT_MAX_UPLOAD_BYTES
        try:
            max_upload_bytes = int(raw_env)
        except ValueError as err:
            raise ValueError(f"{MAX_UPLOAD_BYTES_ENV_VAR} must be a positive integer, got {raw_env!r}") from err
    if isinstance(max_upload_bytes, bool) or max_upload_bytes <= 0:
        raise ValueError(f"max_upload_bytes must be a positive integer, got {max_upload_bytes!r}")
    return max_upload_bytes


def _cleanup_temp_file(path: str | None) -> None:
    if path is not None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


@asynccontextmanager
async def _uploaded_temp_file(file: UploadFile, max_upload_bytes: int) -> tp.AsyncIterator[str]:
    """Stream an uploaded file to disk enforcing ``max_upload_bytes`` with guaranteed cleanup."""
    suffix = os.path.splitext(os.path.basename(file.filename or ""))[1]
    temp_file = await asyncio.to_thread(tempfile.NamedTemporaryFile, delete=False, suffix=suffix)
    temp_path = temp_file.name
    try:
        total_bytes = 0
        try:
            while chunk := await file.read(_UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds maximum allowed size of {max_upload_bytes} bytes.",
                    )
                await asyncio.to_thread(temp_file.write, chunk)
        finally:
            try:
                await asyncio.to_thread(temp_file.close)
            except BaseException:
                temp_file.close()
                raise
        yield temp_path
    finally:
        try:
            await asyncio.to_thread(_cleanup_temp_file, temp_path)
        except BaseException:
            _cleanup_temp_file(temp_path)
            raise


class ResponseFormat(StrEnum):
    """Supported OpenAI Whisper response formats."""

    json = "json"
    text = "text"
    srt = "srt"
    verbose_json = "verbose_json"
    vtt = "vtt"


def _should_return_timestamps(response_format: ResponseFormat, timestamp_granularities: list[str] | None) -> bool:
    """Return True if the requested format or granularities require timestamp tokens."""
    if response_format in {ResponseFormat.srt, ResponseFormat.vtt, ResponseFormat.verbose_json}:
        return True
    if not timestamp_granularities:
        return False
    requested = {p.strip().lower() for item in timestamp_granularities for p in item.split(",") if p.strip()}
    return bool(requested & {"word", "segment"})


def _format_timestamp(seconds: float | None, *, decimal_marker: str) -> str:
    total_ms = round(max(0.0, float(seconds or 0.0)) * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_marker}{millis:03d}"


def _normalize_segments(result: dict[str, tp.Any]) -> list[dict[str, tp.Any]]:
    """Normalize vWhisper chunks into OpenAI-compatible segment dictionaries."""
    chunks = result.get("chunks")
    if not chunks:
        text = result.get("text")
        return [{"id": 0, "start": 0.0, "end": 0.0, "text": text, "timestamp": [0.0, 0.0]}] if text else []
    segments: list[dict[str, tp.Any]] = []
    for idx, chunk in enumerate(chunks):
        ts = chunk.get("timestamp")
        if isinstance(ts, list | tuple) and len(ts) >= 2:
            start = 0.0 if ts[0] is None else float(ts[0])
            end = start if ts[1] is None else float(ts[1])
        else:
            start = float(chunk.get("start", 0.0) or 0.0)
            end = float(chunk.get("end", start) or start)
        segments.append(
            {"id": idx, "start": start, "end": end, "text": chunk.get("text", ""), "timestamp": [start, end]}
        )
    return segments


def _format_srt(segments: list[dict[str, tp.Any]]) -> str:
    """Render normalized segments as SubRip (SRT) subtitles."""
    return "\n".join(
        f"{idx}\n{_format_timestamp(s['start'], decimal_marker=',')} --> "
        f"{_format_timestamp(s['end'], decimal_marker=',')}\n{s['text'].strip()}\n"
        for idx, s in enumerate(segments, start=1)
    )


def _format_vtt(segments: list[dict[str, tp.Any]]) -> str:
    """Render normalized segments as WebVTT subtitles."""
    lines = ["WEBVTT", ""]
    lines.extend(
        f"{_format_timestamp(s['start'], decimal_marker='.')} --> "
        f"{_format_timestamp(s['end'], decimal_marker='.')}\n{s['text'].strip()}\n"
        for s in segments
    )
    return "\n".join(lines)


def _format_whisper_response(
    result: dict[str, tp.Any],
    response_format: ResponseFormat,
    *,
    task: str,
    language: str | None = None,
):
    """Format raw vWhisper output according to ``response_format``."""
    text = result.get("text", "")
    if response_format == ResponseFormat.text:
        return PlainTextResponse(content=text)
    if response_format == ResponseFormat.srt:
        return PlainTextResponse(content=_format_srt(_normalize_segments(result)))
    if response_format == ResponseFormat.vtt:
        return PlainTextResponse(content=_format_vtt(_normalize_segments(result)))
    if response_format == ResponseFormat.verbose_json:
        segments = _normalize_segments(result)
        resolved_lang = (
            language
            or result.get("language")
            or next(
                (c["language"] for c in (result.get("chunks") or ()) if c.get("language")),
                "en" if task == "translate" else None,
            )
        )
        return {
            "task": task,
            "language": resolved_lang,
            "duration": max((s["end"] for s in segments), default=0.0),
            "text": text,
            "segments": segments,
        }
    response: dict[str, tp.Any] = {"text": text}
    if "chunks" in result:
        response["segments"] = result["chunks"]
    return response


class WhisperModel:
    """Thread-safe singleton wrapper holding a loaded Whisper model and ``vWhisperInference`` engine."""

    _instance: tp.ClassVar["WhisperModel | None"] = None
    _lock: tp.ClassVar[threading.RLock] = threading.RLock()

    def __new__(cls, model_name=None, dtype=jnp.bfloat16):
        with cls._lock:
            if cls._instance is not None:
                if model_name is not None and (cls._instance.model_name != model_name or cls._instance.dtype != dtype):
                    raise ValueError(
                        f"WhisperModel singleton is already initialized with "
                        f"model_name={cls._instance.model_name!r}, dtype={cls._instance.dtype!r}; "
                        f"cannot reinitialize with model_name={model_name!r}, dtype={dtype!r}. "
                        f"Call WhisperModel.reset() first to load a different model."
                    )
                return cls._instance
            if model_name is None:
                return None
            instance = super().__new__(cls)
            instance.model_name = model_name
            instance.dtype = dtype
            instance._initialize()
            cls._instance = instance
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Clear the cached singleton instance."""
        with cls._lock:
            cls._instance = None

    def _initialize(self):
        print(f"Loading model: {self.model_name}")
        self.model = ed.AutoEasyDeLModelForSpeechSeq2Seq.from_pretrained(  # pyright: ignore[reportPrivateLocalImportUsage]
            self.model_name, dtype=self.dtype, param_dtype=self.dtype
        )
        self.tokenizer = WhisperTokenizer.from_pretrained(self.model_name)
        self.processor = WhisperProcessor.from_pretrained(self.model_name)
        self.inference = vWhisperInference(
            model=self.model, tokenizer=self.tokenizer, processor=self.processor, dtype=self.dtype
        )


class TranscriptionResponse(BaseModel):
    """Pydantic schema for JSON transcription responses."""

    text: str = Field(..., description="The transcribed text")
    segments: list[dict[str, tp.Any]] | None = Field(None, description="Segments with timestamps")


def create_whisper_app(
    model_name: str = "openai/whisper-large-v3-turbo",
    dtype=jnp.bfloat16,
    max_upload_bytes: int | None = None,
):
    """Create a FastAPI app exposing OpenAI-compatible Whisper transcription and translation endpoints."""
    resolved_max_upload_bytes = _resolve_max_upload_bytes(max_upload_bytes)
    app = FastAPI(
        title="EasyDeL Whisper API", description="API for Whisper ASR model powered by EasyDeL", version="1.0.0"
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"]
    )
    model_instance = WhisperModel(model_name=model_name, dtype=dtype)

    async def _run_audio_endpoint(
        file: UploadFile,
        response_format: ResponseFormat,
        granularities: list[str] | None,
        granularities_bracket: list[str] | None,
        *,
        task: str,
        language: str | None,
        inference_kwargs: dict[str, tp.Any],
    ):
        merged = [*(granularities or ()), *(granularities_bracket or ())] or None
        return_timestamps = _should_return_timestamps(response_format, merged)
        try:
            async with _uploaded_temp_file(file, resolved_max_upload_bytes) as temp_path:
                result = await asyncio.to_thread(
                    model_instance.inference,
                    audio_input=temp_path,
                    return_timestamps=return_timestamps,
                    **inference_kwargs,
                )
            return _format_whisper_response(result, response_format, task=task, language=language)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing audio: {e!s}") from e

    @app.get("/")
    def read_root():  # pyright: ignore[reportUnusedFunction]
        return {"message": "EasyDeL Whisper API", "model": model_instance.model_name}

    @app.post("/v1/audio/transcriptions", response_model=None)
    async def create_transcription(  # pyright: ignore[reportUnusedFunction]
        file: UploadFile = File(...),  # pyright: ignore[reportCallInDefaultInitializer]
        model: str = Form(model_name),  # pyright: ignore[reportCallInDefaultInitializer]
        prompt: str | None = Form(None),  # pyright: ignore[reportCallInDefaultInitializer]
        response_format: ResponseFormat = Form(ResponseFormat.json),  # pyright: ignore[reportCallInDefaultInitializer]
        temperature: float = Form(0.0),  # pyright: ignore[reportCallInDefaultInitializer]
        language: str | None = Form(None),  # pyright: ignore[reportCallInDefaultInitializer]
        timestamp_granularities: list[str] | None = Form(None),  # pyright: ignore[reportCallInDefaultInitializer]
        timestamp_granularities_bracket: list[str] | None = Form(  # pyright: ignore[reportCallInDefaultInitializer]
            None, alias="timestamp_granularities[]"
        ),
    ):
        return await _run_audio_endpoint(
            file,
            response_format,
            timestamp_granularities,
            timestamp_granularities_bracket,
            task="transcribe",
            language=language,
            inference_kwargs={"language": language},
        )

    @app.post("/v1/audio/translations", response_model=None)
    async def create_translation(  # pyright: ignore[reportUnusedFunction]
        file: UploadFile = File(...),  # pyright: ignore[reportCallInDefaultInitializer]
        model: str = Form(model_name),  # pyright: ignore[reportCallInDefaultInitializer]
        prompt: str | None = Form(None),  # pyright: ignore[reportCallInDefaultInitializer]
        response_format: ResponseFormat = Form(ResponseFormat.json),  # pyright: ignore[reportCallInDefaultInitializer]
        temperature: float = Form(0.0),  # pyright: ignore[reportCallInDefaultInitializer]
        timestamp_granularities: list[str] | None = Form(None),  # pyright: ignore[reportCallInDefaultInitializer]
        timestamp_granularities_bracket: list[str] | None = Form(  # pyright: ignore[reportCallInDefaultInitializer]
            None, alias="timestamp_granularities[]"
        ),
    ):
        return await _run_audio_endpoint(
            file,
            response_format,
            timestamp_granularities,
            timestamp_granularities_bracket,
            task="translate",
            language="en",
            inference_kwargs={"task": "translate"},
        )

    return app


def run_server(
    model_name: str = "openai/whisper-large-v3-turbo",
    host: str = "0.0.0.0",
    port: int = 8000,
    dtype=jnp.bfloat16,
    max_upload_bytes: int | None = None,
):
    """Launch the vWhisper FastAPI server via uvicorn."""
    uvicorn.run(
        create_whisper_app(model_name=model_name, dtype=dtype, max_upload_bytes=max_upload_bytes), host=host, port=port
    )


if __name__ == "__main__":
    run_server()
