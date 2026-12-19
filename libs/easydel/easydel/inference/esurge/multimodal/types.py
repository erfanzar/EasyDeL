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

"""Multimodal feature, placeholder, and batched-input structures for eSurge VLMs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import jax


def compute_content_hash(array: np.ndarray) -> str:
    """Compute an exhaustive 32-hex-char BLAKE2b digest covering shape, dtype, and every byte."""
    array = np.asarray(array)
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    hasher.update(str(contiguous.dtype).encode())
    hasher.update(contiguous.reshape(-1).view(np.uint8))
    return hasher.hexdigest()


@dataclass(frozen=True)
class PlaceholderRange:
    """Immutable span ``[offset, offset + length)`` of placeholder tokens for one media item."""

    offset: int
    length: int
    modality: str = "image"

    @property
    def end(self) -> int:
        return self.offset + self.length


@dataclass
class MultiModalFeature:
    """Single image/video feature carrying pixel values, optional grid, content hash, and cached embeddings."""

    mm_hash: str
    modality: str
    pixel_values: np.ndarray | None
    grid_thw: np.ndarray | None
    placeholder_range: PlaceholderRange | None = None
    cached_embeddings: jax.Array | None = None
    request_idx: int = 0

    @classmethod
    def _from_modality(
        cls,
        modality: str,
        pixel_values: np.ndarray,
        grid_thw: np.ndarray | None = None,
        placeholder_range: PlaceholderRange | None = None,
        request_idx: int = 0,
    ) -> MultiModalFeature:
        return cls(
            mm_hash=cls._compute_hash(pixel_values, grid_thw),
            modality=modality,
            pixel_values=pixel_values,
            grid_thw=grid_thw,
            placeholder_range=placeholder_range,
            request_idx=request_idx,
        )

    @classmethod
    def from_image(
        cls,
        pixel_values: np.ndarray,
        grid_thw: np.ndarray | None = None,
        placeholder_range: PlaceholderRange | None = None,
        request_idx: int = 0,
    ) -> MultiModalFeature:
        """Create an image ``MultiModalFeature`` with content hash."""
        return cls._from_modality("image", pixel_values, grid_thw, placeholder_range, request_idx)

    @classmethod
    def from_video(
        cls,
        pixel_values: np.ndarray,
        grid_thw: np.ndarray | None = None,
        placeholder_range: PlaceholderRange | None = None,
        request_idx: int = 0,
    ) -> MultiModalFeature:
        """Create a video ``MultiModalFeature`` with content hash."""
        return cls._from_modality("video", pixel_values, grid_thw, placeholder_range, request_idx)

    @staticmethod
    def _compute_hash(pixel_values: np.ndarray, grid_thw: np.ndarray | None = None) -> str:
        """Compute a domain-separated digest covering pixels and optional normalized THW grid."""
        pixel_hash = compute_content_hash(pixel_values)
        if grid_thw is None:
            return pixel_hash
        grid = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"multimodal-grid-thw-v1\0")
        hasher.update(pixel_hash.encode("ascii"))
        hasher.update(compute_content_hash(grid).encode("ascii"))
        return hasher.hexdigest()

    @property
    def has_cached_embeddings(self) -> bool:
        return self.cached_embeddings is not None

    def set_cached_embeddings(self, embeddings: jax.Array) -> None:
        self.cached_embeddings = embeddings

    def clear_pixel_values(self) -> None:
        self.pixel_values = None
        self.grid_thw = None


def _concat_modality_features(
    feats: list[MultiModalFeature], *, unbatched_ndim: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not feats:
        return None, None
    pv_list = [
        f.pixel_values[None, ...] if f.pixel_values.ndim == unbatched_ndim else f.pixel_values
        for f in feats
        if f.pixel_values is not None
    ]
    grid_list = [np.asarray(f.grid_thw).reshape(-1, 3) for f in feats if f.grid_thw is not None]
    return (
        np.concatenate(pv_list, axis=0) if pv_list else None,
        np.concatenate(grid_list, axis=0) if grid_list else None,
    )


@dataclass
class BatchedMultiModalInputs:
    """Batched image/video pixel arrays, THW grids, and request-index mappings for VLM forward passes."""

    pixel_values: np.ndarray | None = None
    image_grid_thw: np.ndarray | None = None
    pixel_values_videos: np.ndarray | None = None
    video_grid_thw: np.ndarray | None = None
    image_features: list[MultiModalFeature] = field(default_factory=list)
    video_features: list[MultiModalFeature] = field(default_factory=list)
    request_to_image_indices: dict[int, list[int]] = field(default_factory=dict)
    request_to_video_indices: dict[int, list[int]] = field(default_factory=dict)

    @classmethod
    def from_features(cls, features: list[MultiModalFeature]) -> BatchedMultiModalInputs:
        """Group image and video features by modality and concatenate their arrays along axis 0."""
        image_features: list[MultiModalFeature] = []
        video_features: list[MultiModalFeature] = []
        req_to_img: dict[int, list[int]] = {}
        req_to_vid: dict[int, list[int]] = {}

        for feat in features:
            if feat.pixel_values is None:
                continue
            if feat.modality == "image":
                req_to_img.setdefault(feat.request_idx, []).append(len(image_features))
                image_features.append(feat)
            elif feat.modality == "video":
                req_to_vid.setdefault(feat.request_idx, []).append(len(video_features))
                video_features.append(feat)

        pixel_values, image_grid_thw = _concat_modality_features(image_features, unbatched_ndim=3)
        pixel_values_videos, video_grid_thw = _concat_modality_features(video_features, unbatched_ndim=4)
        return cls(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            image_features=image_features,
            video_features=video_features,
            request_to_image_indices=req_to_img,
            request_to_video_indices=req_to_vid,
        )

    @classmethod
    def empty(cls) -> BatchedMultiModalInputs:
        return cls()

    @property
    def has_images(self) -> bool:
        return self.pixel_values is not None

    @property
    def has_videos(self) -> bool:
        return self.pixel_values_videos is not None

    @property
    def has_vision(self) -> bool:
        return self.has_images or self.has_videos

    @property
    def num_images(self) -> int:
        return len(self.image_features)

    @property
    def num_videos(self) -> int:
        return len(self.video_features)

    def get_request_image_count(self, request_idx: int) -> int:
        return len(self.request_to_image_indices.get(request_idx, []))

    def get_request_video_count(self, request_idx: int) -> int:
        return len(self.request_to_video_indices.get(request_idx, []))
