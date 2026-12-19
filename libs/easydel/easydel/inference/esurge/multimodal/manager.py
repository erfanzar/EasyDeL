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

"""Multimodal preprocessing, resolution bucketing, message parsing, and tokenization manager for eSurge."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import weakref
from collections.abc import Mapping
from typing import Any

import numpy as np
from eformer.loggings import get_logger

from .cache import VisionEncoderCache
from .types import MultiModalFeature, compute_content_hash

logger = get_logger("eSurge-MultiModalManager")

_PILImage: Any | None
try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None

_PILLOW_INSTALL_MESSAGE = (
    "Pillow is required for eSurge multimodal image processing. "
    "Install it with `pip install easydel[mm]` or `pip install pillow`."
)

CLIP_IMAGE_MEAN = np.asarray([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_IMAGE_STD = np.asarray([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
DEFAULT_RESOLUTION_BUCKETS = [(32, 32), (64, 64), (128, 128), (384, 384), (512, 512), (768, 768), (1024, 1024)]


class _ModelMetadataView:
    """Lightweight config/capability snapshot extracted from a model without pinning weights."""

    __slots__ = ("config", "esurge_flat_patch_inputs", "supports_flat_patch_inputs")

    def __init__(
        self,
        *,
        config: Any | None = None,
        esurge_flat_patch_inputs: bool | None = None,
        supports_flat_patch_inputs: bool | None = None,
    ) -> None:
        self.config = config
        self.esurge_flat_patch_inputs = esurge_flat_patch_inputs
        self.supports_flat_patch_inputs = supports_flat_patch_inputs


def _extract_model_metadata(model: Any | None) -> _ModelMetadataView | None:
    if model is None or isinstance(model, _ModelMetadataView):
        return model
    esurge_flat = getattr(model, "esurge_flat_patch_inputs", None)
    supports_flat = getattr(model, "supports_flat_patch_inputs", None)
    return _ModelMetadataView(
        config=getattr(model, "config", None),
        esurge_flat_patch_inputs=esurge_flat if isinstance(esurge_flat, bool) else None,
        supports_flat_patch_inputs=supports_flat if isinstance(supports_flat, bool) else None,
    )


def _require_pillow() -> Any:
    if _PILImage is None:
        raise ImportError(_PILLOW_INSTALL_MESSAGE)
    return _PILImage


def _decode_str_image(src: str) -> Any | None:
    """Decode a ``data:`` base64 URL or local/``file://`` path into a PIL image, else ``None``."""
    pil_image = _require_pillow()
    if src.startswith("data:"):
        _, data = src.split(",", 1)
        return pil_image.open(io.BytesIO(base64.b64decode(data)))
    path = src[len("file://") :] if src.startswith("file://") else src
    return pil_image.open(path) if os.path.exists(path) else None


class MultiModalManager:
    """Manages image/video preprocessing, resolution bucketing, message extraction, and caching for VLMs."""

    def __init__(
        self,
        processor: Any | None = None,
        model: Any | None = None,
        resolution_buckets: list[tuple[int, int]] | None = None,
        cache_capacity_mb: int = 1024,
        enable_cache: bool = True,
    ):
        self.processor = processor
        self._model_ref: weakref.ReferenceType[Any] | None = None
        self._model_metadata: _ModelMetadataView | None = None
        self.set_model(model)
        self.resolution_buckets = resolution_buckets or DEFAULT_RESOLUTION_BUCKETS
        self.cache = VisionEncoderCache(cache_capacity_mb) if enable_cache else None

    @property
    def model(self) -> Any | None:
        ref = getattr(self, "_model_ref", None)
        if ref is not None and (live := ref()) is not None:
            return live
        return getattr(self, "_model_metadata", None)

    @model.setter
    def model(self, value: Any | None) -> None:
        self.set_model(value)

    def set_model(self, model: Any | None) -> None:
        """Refresh lightweight config/capability metadata from ``model`` without pinning weights."""
        self._model_metadata = _extract_model_metadata(model)
        if model is None or isinstance(model, _ModelMetadataView):
            self._model_ref = None
            return
        try:
            self._model_ref = weakref.ref(model)
        except TypeError:
            self._model_ref = None

    def _get_model_view(self) -> Any | None:
        ref = getattr(self, "_model_ref", None)
        if ref is not None and (live := ref()) is not None:
            return live
        if (meta := getattr(self, "_model_metadata", None)) is not None:
            return meta
        return None if isinstance(self, MultiModalManager) else getattr(self, "model", None)

    def close(self) -> None:
        self.set_model(None)
        self.clear_cache()
        self.processor = None

    def resize_to_bucket(self, image: Any) -> Any:
        """Resize a PIL image to the nearest configured ``resolution_buckets`` entry."""
        return self._resize_to_buckets(image, self.resolution_buckets)

    @staticmethod
    def _media_cache_key(kind: str, media: list[Any]) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(kind.encode())
        hasher.update(str(len(media)).encode())
        for item in media:
            arr = np.asarray(item.convert("RGB")) if hasattr(item, "convert") else np.asarray(item)
            hasher.update(compute_content_hash(arr).encode())
        return hasher.hexdigest()

    def _cached_preprocess(
        self, kind: str, media: list[Any], compute: Any
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        cache = getattr(self, "cache", None)
        if cache is None:
            return compute()
        try:
            key = self._media_cache_key(kind, media)
        except Exception:
            return compute()
        if (hit := cache.get(key)) is not None:
            return hit
        result = compute()
        cache.put(key, result)
        return result

    def _call_media_processor(self, **media: Any) -> tuple[Any, Exception | None]:
        count = len(next(iter(media.values())))
        try:
            return self.processor(**media, return_tensors="np"), None
        except Exception as exc:
            if isinstance(exc, ValueError) and "either `text` or `text_target`" in str(exc):
                try:
                    return self.processor(text=[""] * count, **media, return_tensors="np"), None
                except Exception as retry_exc:
                    return None, retry_exc
            return None, exc

    @staticmethod
    def _align_dim_to_multiple(dim: int, multiple: int) -> int:
        dim, multiple = int(dim), int(multiple)
        if multiple <= 1:
            return max(1, dim)
        lower = max(multiple, (dim // multiple) * multiple)
        upper = lower + multiple if (dim // multiple) > 0 else multiple
        if (dim // multiple) == 0:
            return multiple
        return lower if (dim - lower) < (upper - dim) else upper

    def _get_resize_buckets_for_model(self) -> list[tuple[int, int]]:
        buckets = [(int(h), int(w)) for h, w in self.resolution_buckets]
        vision_cfg = self._get_vision_config()
        image_size = getattr(vision_cfg, "image_size", None) if vision_cfg is not None else None
        if isinstance(image_size, (int, float)) and int(image_size) > 0:
            sz = int(image_size)
            buckets.append((sz, sz))
        if self._supports_flat_patch_inputs() and vision_cfg is not None:
            multiple = int(getattr(vision_cfg, "patch_size", 1) or 1) * max(
                1, int(getattr(vision_cfg, "spatial_merge_size", 1) or 1)
            )
            if multiple > 1:
                buckets = [
                    (self._align_dim_to_multiple(h, multiple), self._align_dim_to_multiple(w, multiple))
                    for h, w in buckets
                ]
        return sorted(set(buckets))

    def _resize_to_buckets(self, image: Any, buckets: list[tuple[int, int]]) -> Any:
        w, h = image.size
        target_h, target_w = min(buckets, key=lambda b: abs(b[0] * b[1] - h * w))
        if (h, w) == (target_h, target_w):
            return image
        return image.resize((target_w, target_h), _require_pillow().Resampling.LANCZOS)

    def _token_str_for_id(self, tokenizer: Any, token_id: int | None) -> str | None:
        if token_id is None:
            return None
        tid = int(token_id)
        for fn, args, kwargs in (
            (getattr(tokenizer, "convert_ids_to_tokens", None), (tid,), {}),
            (getattr(tokenizer, "decode", None), ([tid],), {"skip_special_tokens": False}),
        ):
            if callable(fn):
                try:
                    tok = fn(*args, **kwargs)
                    if isinstance(tok, str) and tok:
                        return tok
                except Exception:
                    pass
        return None

    def _placeholder_text(self, cfg: Any, tokenizer: Any, kind: str) -> str | None:
        if kind not in ("image", "video"):
            return None
        token_id = getattr(cfg, f"{kind}_token_id", None)
        start_id = getattr(cfg, f"{kind}_start_token_id", None) or getattr(cfg, "vision_start_token_id", None)
        end_id = getattr(cfg, f"{kind}_end_token_id", None) or getattr(cfg, "vision_end_token_id", None)
        tok, start, end = (self._token_str_for_id(tokenizer, x) for x in (token_id, start_id, end_id))
        return f"{start}{tok}{end}" if (tok is not None and start is not None and end is not None) else None

    def _normalize_messages_for_chat_template(self, messages: list[dict], cfg: Any, tokenizer: Any) -> list[dict]:
        img_ph = self._placeholder_text(cfg, tokenizer, "image")
        vid_ph = self._placeholder_text(cfg, tokenizer, "video")
        if img_ph is None and vid_ph is None:
            return messages
        out: list[dict] = []
        for msg in messages:
            content = msg.get("content", "")
            if not isinstance(content, list):
                out.append(msg)
                continue
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    if item:
                        parts.append(item)
                elif isinstance(item, dict):
                    item_type = item.get("type", "")
                    if item_type == "text":
                        if isinstance(text := item.get("text", ""), str) and text:
                            parts.append(text)
                    elif item_type in ("image", "image_url", "input_image") or "image" in item or "image_url" in item:
                        if (
                            ("image" in item or "image_url" in item)
                            and item.get("image") is None
                            and item.get("image_url") is None
                        ):
                            continue
                        if img_ph is not None:
                            parts.append(img_ph)
                    elif item_type in ("video", "input_video") or "video" in item:
                        if "video" in item and item.get("video") is None and item.get("video_url") is None:
                            continue
                        if vid_ph is not None:
                            parts.append(vid_ph)
            out.append({**msg, "content": "".join(parts)})
        return out

    def _get_vision_config(self) -> Any | None:
        model_view = MultiModalManager._get_model_view(self)
        cfg = getattr(model_view, "config", None) if model_view is not None else None
        if cfg is None:
            return None
        if hasattr(cfg, "get_vision_config"):
            try:
                return cfg.get_vision_config()
            except Exception:
                pass
        return getattr(cfg, "vision_config", None)

    def _get_text_tokenizer(self) -> Any:
        if self.processor is None:
            raise ValueError("Processor not configured for tokenization")
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None and hasattr(tok, "apply_chat_template"):
            return tok
        if hasattr(self.processor, "apply_chat_template"):
            return self.processor
        return tok if tok is not None else self.processor

    def _supports_flat_patch_inputs(self) -> bool:
        model_view = MultiModalManager._get_model_view(self)
        if model_view is None:
            return False
        config = getattr(model_view, "config", None)
        for attr in ("esurge_flat_patch_inputs", "supports_flat_patch_inputs"):
            for owner in (model_view, config):
                if isinstance(declared := getattr(owner, attr, None), bool):
                    return declared
        return False

    def _pad_flat_patches_for_merge(
        self,
        pixel_values: np.ndarray,
        grid_thw: np.ndarray,
        *,
        spatial_merge_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pad flat-patch grids whose height/width are not divisible by ``spatial_merge_size``."""
        sms = int(spatial_merge_size or 1)
        if sms <= 1 or pixel_values.ndim != 2:
            return pixel_values, grid_thw
        grid_thw = np.asarray(grid_thw, dtype=np.int64)
        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
            return pixel_values, grid_thw
        sizes = grid_thw.prod(axis=1).astype(int)
        if (int(sizes.sum()) if sizes.size else 0) != int(pixel_values.shape[0]):
            return pixel_values, grid_thw

        patch_dim = int(pixel_values.shape[1])
        out_chunks, out_grid, offset = [], [], 0
        for (t, h, w), n in zip(grid_thw, sizes, strict=False):
            t_i, h_i, w_i, n_i = int(t), int(h), int(w), int(n)
            chunk = pixel_values[offset : offset + n_i]
            offset += n_i
            if h_i <= 0 or w_i <= 0 or t_i <= 0:
                continue
            new_h = ((h_i + sms - 1) // sms) * sms
            new_w = ((w_i + sms - 1) // sms) * sms
            if new_h == h_i and new_w == w_i:
                out_chunks.append(chunk)
                out_grid.append(np.asarray([t_i, h_i, w_i], dtype=np.int64))
                continue
            try:
                reshaped = chunk.reshape(t_i, h_i, w_i, patch_dim)
            except Exception:
                out_chunks.append(chunk)
                out_grid.append(np.asarray([t_i, h_i, w_i], dtype=np.int64))
                continue
            padded = np.pad(reshaped, ((0, 0), (0, new_h - h_i), (0, new_w - w_i), (0, 0)), mode="edge")
            merged = padded.reshape(t_i, new_h // sms, sms, new_w // sms, sms, patch_dim).transpose(0, 1, 3, 2, 4, 5)
            out_chunks.append(merged.reshape(t_i * new_h * new_w, patch_dim))
            out_grid.append(np.asarray([t_i, new_h, new_w], dtype=np.int64))
        return (
            (np.concatenate(out_chunks, axis=0), np.stack(out_grid, axis=0)) if out_chunks else (pixel_values, grid_thw)
        )

    def _patchify_spatiotemporal(
        self,
        frames: np.ndarray,
        *,
        patch_size: int,
        temporal_patch_size: int,
        spatial_merge_size: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Patchify ``[T, H, W, 3]`` RGB frames into merge-ordered flat patches and ``[t, gh, gw]`` grid."""
        if frames.ndim != 4:
            raise ValueError(f"Expected frames with shape [T,H,W,C], got {frames.shape}.")
        t_total, height, width, channels = frames.shape
        if channels != 3:
            raise ValueError(f"Expected 3-channel RGB input, got channels={channels}.")
        ps, tps, sms = int(patch_size), int(temporal_patch_size), int(spatial_merge_size or 1)
        if ps <= 0 or tps <= 0 or sms <= 0:
            raise ValueError(f"Invalid patch sizes: patch_size={ps}, temporal_patch_size={tps}.")

        t_pad, h_pad, w_pad = (-t_total) % tps, (-height) % (ps * sms), (-width) % (ps * sms)
        if t_total + t_pad <= 0 or height + h_pad <= 0 or width + w_pad <= 0:
            raise ValueError(
                f"Input too small after padding: T={t_total},H={height},W={width}, patch_size={ps}, temporal_patch_size={tps}."
            )
        if t_pad or h_pad or w_pad:
            frames = np.pad(frames, ((0, t_pad), (0, h_pad), (0, w_pad), (0, 0)), mode="edge")

        t_groups, grid_h, grid_w = frames.shape[0] // tps, frames.shape[1] // ps, frames.shape[2] // ps
        patches = (
            frames.reshape(t_groups, tps, grid_h // sms, sms, ps, grid_w // sms, sms, ps, channels)
            .transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)
            .reshape(t_groups * grid_h * grid_w, -1)
            .astype(np.float32, copy=False)
        )
        return patches, np.asarray([t_groups, grid_h, grid_w], dtype=np.int64)

    def _normalize_rgb(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.dtype != np.float32:
            rgb = rgb.astype(np.float32)
        return (rgb / 255.0 - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD

    def _preprocess_media(self, kind: str, items: list[Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Unified uncached image/video preprocessing with HF processor and flat-patch fallback."""
        is_image = kind == "image"
        vision_cfg = self._get_vision_config()
        sms = int(getattr(vision_cfg, "spatial_merge_size", 1) or 1) if vision_cfg is not None else 1
        resize_buckets = self._get_resize_buckets_for_model()
        proc_items = (
            [self._resize_to_buckets(img.convert("RGB"), resize_buckets) for img in items] if is_image else items
        )

        pv_key = "pixel_values" if is_image else "pixel_values_videos"
        grid_key = "image_grid_thw" if is_image else "video_grid_thw"
        proc_kw = "images" if is_image else "videos"

        processor_error: Exception | None = None
        if self.processor is not None:
            processed, processor_error = self._call_media_processor(**{proc_kw: proc_items})
            if isinstance(processed, Mapping):
                pv, grid = processed.get(pv_key), processed.get(grid_key)
                if pv is not None:
                    if (
                        grid is not None
                        and self._supports_flat_patch_inputs()
                        and sms > 1
                        and isinstance(pv, np.ndarray)
                    ):
                        try:
                            pv, grid = self._pad_flat_patches_for_merge(pv, grid, spatial_merge_size=sms)
                        except Exception:
                            pass
                    return pv, grid

        if not self._supports_flat_patch_inputs():
            raise ValueError(
                f"Processor {type(self.processor).__name__ if self.processor is not None else None} "
                f"does not support {kind} preprocessing, and this model does not expose a compatible "
                "flat-patch vision interface for fallback preprocessing."
                + (f" Processor error: {type(processor_error).__name__}: {processor_error}" if processor_error else "")
            ) from processor_error
        if processor_error is not None:
            logger.warning(
                "Processor %s failed on %ss (%s: %s); using the built-in flat-patch preprocessing fallback.",
                type(self.processor).__name__,
                kind,
                type(processor_error).__name__,
                processor_error,
            )
        if vision_cfg is None:
            raise ValueError(f"Vision config not available for {kind} preprocessing fallback.")

        patch_size = int(getattr(vision_cfg, "patch_size", 14))
        temporal_patch_size = int(getattr(vision_cfg, "temporal_patch_size", 2) or 1)
        pv_list: list[np.ndarray] = []
        grids: list[np.ndarray] = []

        for item in proc_items:
            if is_image:
                frames = np.repeat(
                    self._normalize_rgb(np.asarray(item.convert("RGB")))[None, ...], temporal_patch_size, axis=0
                )
            else:
                if item.ndim != 4:
                    raise ValueError(f"Video must have shape [T,H,W,C], got {item.shape}.")
                _, h, w, _ = item.shape
                target_h, target_w = min(resize_buckets, key=lambda b: abs(b[0] * b[1] - h * w))
                if (h, w) != (target_h, target_w):
                    pil_image = _require_pillow()
                    resized = np.stack(
                        [
                            np.asarray(
                                pil_image.fromarray(f)
                                .convert("RGB")
                                .resize((target_w, target_h), pil_image.Resampling.LANCZOS)
                            )
                            for f in item
                        ],
                        axis=0,
                    )
                else:
                    resized = np.asarray(item)
                frames = self._normalize_rgb(resized.astype(np.float32, copy=False))
            flat, grid = self._patchify_spatiotemporal(
                frames, patch_size=patch_size, temporal_patch_size=temporal_patch_size, spatial_merge_size=sms
            )
            pv_list.append(flat)
            grids.append(grid[None, :])

        pv = np.concatenate(pv_list, axis=0) if pv_list else None
        grid_thw = np.concatenate(grids, axis=0).astype(np.int64) if grids else None
        if pv is not None and grid_thw is not None and sms > 1:
            pv, grid_thw = self._pad_flat_patches_for_merge(pv, grid_thw, spatial_merge_size=sms)
        return pv, grid_thw

    def process_images(self, images: list[Any] | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Process PIL images with resolution bucketing and preprocessing cache."""
        if not images:
            return None, None
        return self._cached_preprocess("image", images, lambda: self._preprocess_images(images))

    def _preprocess_images(self, images: list[Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self._preprocess_media("image", images)

    def process_videos(self, videos: list[np.ndarray] | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Process ``[T, H, W, C]`` videos with spatial resolution bucketing and preprocessing cache."""
        if not videos:
            return None, None
        return self._cached_preprocess("video", videos, lambda: self._preprocess_videos(videos))

    def _preprocess_videos(self, videos: list[np.ndarray]) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self._preprocess_media("video", videos)

    def extract_media_from_messages(self, messages: list[dict]) -> tuple[list[Any], list[np.ndarray]]:
        """Extract decoded PIL images and video arrays from OpenAI-style chat messages."""
        images: list[Any] = []
        videos: list[np.ndarray] = []

        for message in messages:
            content = message.get("content", [])
            if isinstance(content, str):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type", "")
                if item_type in ("image", "input_image") or "image" in item:
                    img = item.get("image")
                    if img is not None:
                        pil_image = _require_pillow()
                        if isinstance(img, pil_image.Image):
                            images.append(img)
                        elif isinstance(img, (bytes, bytearray)):
                            images.append(pil_image.open(io.BytesIO(img)))
                        elif isinstance(img, str) and (decoded := _decode_str_image(img)) is not None:
                            images.append(decoded)
                        else:
                            raise ValueError(
                                "Unsupported image payload; use a PIL.Image, local path, file:// path, or data: URL."
                            )
                        continue
                if item_type in ("image_url", "input_image") or "image_url" in item:
                    payload = item.get("image_url")
                    url = (
                        (payload.get("url") or payload.get("image_url"))
                        if isinstance(payload, dict)
                        else (payload if isinstance(payload, str) else None)
                    )
                    if not isinstance(url, str) or not url:
                        raise ValueError("image_url must be a string or a dict with a non-empty `url` field.")
                    if (decoded := _decode_str_image(url)) is None:
                        raise ValueError(
                            "Unsupported image_url. Provide a `data:` URL (base64) or a local file path. "
                            "Remote http(s) URLs are not fetched by the server."
                        )
                    images.append(decoded)
                    continue
                if item_type in ("video", "input_video") or "video" in item:
                    if (video := item.get("video")) is not None:
                        videos.append(video)
                    continue
                if item_type in ("video_url", "input_video") or "video_url" in item:
                    raise ValueError("video_url is not supported. Provide raw video arrays via `video` or inline data.")

        return images, videos

    def tokenize_multimodal(
        self,
        messages: list[dict],
        images: list[Any] | None = None,
        videos: list[np.ndarray] | None = None,
        image_grid_thw: np.ndarray | None = None,
        video_grid_thw: np.ndarray | None = None,
        *,
        tools: list[dict] | None = None,
        chat_template: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Tokenize multimodal chat messages with grid-aligned image/video placeholder expansion."""
        from ..engine.chat_templating import format_chat_prompt

        if images is None and videos is None:
            images, videos = self.extract_media_from_messages(messages)

        text_tokenizer = self._get_text_tokenizer()
        messages_for_template = messages
        model_view = MultiModalManager._get_model_view(self)
        if model_view is not None and (cfg_t := getattr(model_view, "config", None)) is not None:
            messages_for_template = self._normalize_messages_for_chat_template(
                messages_for_template, cfg_t, text_tokenizer
            )

        def _render_template_text() -> str:
            if tools is not None or chat_template is not None or chat_template_kwargs:
                return format_chat_prompt(
                    text_tokenizer,
                    messages_for_template,
                    add_generation_prompt=add_generation_prompt,
                    chat_template=chat_template,
                    tools=tools,
                    chat_template_kwargs=chat_template_kwargs,
                )
            try:
                return format_chat_prompt(
                    text_tokenizer, messages_for_template, add_generation_prompt=add_generation_prompt
                )
            except TypeError:
                return text_tokenizer.apply_chat_template(
                    messages_for_template, tokenize=False, add_generation_prompt=add_generation_prompt
                )

        force_grid_fallback = (
            model_view is not None
            and self._supports_flat_patch_inputs()
            and (image_grid_thw is not None or video_grid_thw is not None)
        )
        cfg = getattr(model_view, "config", None) if force_grid_fallback else None
        if force_grid_fallback and cfg is None:
            raise ValueError("Tokenizer-only multimodal fallback requires model.config.")

        if cfg is None:
            try:
                text = _render_template_text()
                proc_images = None
                if images:
                    buckets = self._get_resize_buckets_for_model()
                    proc_images = (
                        [
                            self._resize_to_buckets(img.convert("RGB") if hasattr(img, "convert") else img, buckets)
                            if hasattr(img, "size")
                            else img
                            for img in images
                        ]
                        if buckets
                        else images
                    )
                inputs = self.processor(
                    text=text, images=proc_images, videos=videos or None, return_tensors="np", padding=False
                )
                if (input_ids := inputs.get("input_ids")) is not None:
                    return input_ids[0].tolist()
            except Exception:
                pass

        if model_view is None:
            raise ValueError("Tokenizer-only multimodal fallback requires `model` to be provided.")
        cfg = cfg or getattr(model_view, "config", None)
        if cfg is None:
            raise ValueError("Tokenizer-only multimodal fallback requires model.config.")

        encoded = text_tokenizer(_render_template_text(), add_special_tokens=False, return_attention_mask=False)
        ids = encoded.get("input_ids", [])
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        token_ids = [int(t) for t in ids]

        sms = int(getattr(getattr(cfg, "vision_config", None), "spatial_merge_size", 1) or 1)
        spatial_div = sms * sms

        def _counts(grid: np.ndarray | None) -> list[int]:
            if grid is None:
                return []
            arr = np.asarray(grid, dtype=np.int64)
            return [int(np.prod(row) // spatial_div) for row in arr] if (arr.ndim == 2 and arr.shape[1] == 3) else []

        patterns = [
            [
                kind,
                getattr(cfg, f"{kind}_start_token_id", None) or getattr(cfg, "vision_start_token_id", None),
                getattr(cfg, f"{kind}_token_id", None),
                getattr(cfg, f"{kind}_end_token_id", None) or getattr(cfg, "vision_end_token_id", None),
                _counts(grid),
                0,
            ]
            for kind, grid in (("image", image_grid_thw), ("video", video_grid_thw))
        ]

        out: list[int] = []
        i = 0
        while i < len(token_ids):
            matched = False
            for pat in patterns:
                _, s_id, t_id, e_id, counts, idx = pat
                if (
                    t_id is not None
                    and s_id is not None
                    and e_id is not None
                    and i + 2 < len(token_ids)
                    and token_ids[i] == int(s_id)
                    and token_ids[i + 1] == int(t_id)
                    and token_ids[i + 2] == int(e_id)
                    and idx < len(counts)
                ):
                    out.append(int(s_id))
                    out.extend([int(t_id)] * max(int(counts[idx]), 0))
                    out.append(int(e_id))
                    pat[5] = idx + 1
                    i += 3
                    matched = True
                    break
            if not matched:
                out.append(token_ids[i])
                i += 1

        for kind, _, _, _, counts, idx in patterns:
            if counts and idx != len(counts):
                raise ValueError(
                    f"Multimodal {kind} inputs provided, but the chat template did not emit the expected "
                    f"`<start> <{kind}_token> <end>` sequence for all {kind}s. "
                    f"Ensure the tokenizer/processor chat template supports {kind}s, or use a processor that "
                    "can generate multimodal `input_ids`."
                )
        return out

    def clear_cache(self) -> None:
        if self.cache is not None:
            self.cache.clear()

    def _media_to_features(
        self,
        items: list[Any] | None,
        *,
        preprocess_fn: Any,
        factory_fn: Any,
        request_idx: int = 0,
        processed: tuple[np.ndarray | None, np.ndarray | None] | None = None,
    ) -> list[MultiModalFeature]:
        if not items:
            return []
        pv, grid = processed if processed is not None else preprocess_fn(items)
        if pv is None:
            return []

        n = len(items)
        patch_offsets: list[int] | None = None
        if grid is not None and pv.ndim == 2 and grid.ndim == 2 and grid.shape[1] == 3:
            sizes = np.asarray(grid, dtype=np.int64).prod(axis=1).astype(int).tolist()
            patch_offsets = [0]
            for s in sizes[:-1]:
                patch_offsets.append(patch_offsets[-1] + int(s))

        if patch_offsets is None and n > 1 and (pv.ndim == 0 or (pv.shape[0] != n and pv.shape[0] % n != 0)):
            return [factory_fn(pixel_values=pv, grid_thw=grid, request_idx=request_idx)]

        features: list[MultiModalFeature] = []
        for i in range(n):
            if patch_offsets is not None:
                assert grid is not None
                size = int(np.asarray(grid[i]).prod())
                single_pv = pv[patch_offsets[i] : patch_offsets[i] + size]
            elif n == 1:
                single_pv = pv
            elif pv.shape[0] == n:
                single_pv = pv[i : i + 1]
            else:
                chunk = pv.shape[0] // n
                single_pv = pv[i * chunk : (i + 1) * chunk]
            single_grid = grid[i : i + 1] if (grid is not None and i < len(grid)) else None
            features.append(factory_fn(pixel_values=single_pv, grid_thw=single_grid, request_idx=request_idx))
        return features

    def process_images_to_features(
        self,
        images: list[Any] | None,
        request_idx: int = 0,
        *,
        processed: tuple[np.ndarray | None, np.ndarray | None] | None = None,
    ) -> list[MultiModalFeature]:
        """Process images into per-item ``MultiModalFeature`` objects."""
        return self._media_to_features(
            images,
            preprocess_fn=self.process_images,
            factory_fn=MultiModalFeature.from_image,
            request_idx=request_idx,
            processed=processed,
        )

    def process_videos_to_features(
        self,
        videos: list[np.ndarray] | None,
        request_idx: int = 0,
        *,
        processed: tuple[np.ndarray | None, np.ndarray | None] | None = None,
    ) -> list[MultiModalFeature]:
        """Process videos into per-item ``MultiModalFeature`` objects."""
        return self._media_to_features(
            videos,
            preprocess_fn=self.process_videos,
            factory_fn=MultiModalFeature.from_video,
            request_idx=request_idx,
            processed=processed,
        )

    def get_cache_stats(self) -> dict | None:
        return self.cache.get_stats() if self.cache is not None else None
