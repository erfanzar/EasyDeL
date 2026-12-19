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

"""Per-request state tracking for eSurge inference."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
from eformer.pytree import auto_pytree, field

from ...sampling_params import SamplingParams


@auto_pytree
class CachedRequestState:
    """PyTree-compatible state for one active inference request (tokens, pages, VLM data)."""

    req_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    generator: jax.random.PRNGKey
    page_ids: tuple[list[int], ...]
    num_computed_tokens: int = field(pytree_node=False)
    output_token_ids: list[int]
    num_prompt_tokens: int = field(pytree_node=False, default=-1)
    # Vision-language model support
    pixel_values: np.ndarray | None = field(pytree_node=False, default=None)
    image_grid_thw: np.ndarray | None = field(pytree_node=False, default=None)
    pixel_values_videos: np.ndarray | None = field(pytree_node=False, default=None)
    video_grid_thw: np.ndarray | None = field(pytree_node=False, default=None)
    mm_features: list[Any] = field(pytree_node=False, default_factory=list)
    _vision_processed: bool = field(pytree_node=False, default=False)
    # Precomputed VLM prefill helpers (host-resident)
    prefill_inputs_embeds: np.ndarray | None = field(pytree_node=False, default=None)
    prefill_position_ids: np.ndarray | None = field(pytree_node=False, default=None)
    prefill_rope_deltas: np.ndarray | None = field(pytree_node=False, default=None)
    prefill_visual_pos_masks: np.ndarray | None = field(pytree_node=False, default=None)
    prefill_deepstack_visual_embeds: list[np.ndarray] | None = field(pytree_node=False, default=None)
    token_types: np.ndarray | None = field(pytree_node=False, default=None)

    def __post_init__(self):
        """Record ``num_prompt_tokens`` from ``prompt_token_ids``."""
        self.num_prompt_tokens = len(self.prompt_token_ids)

    @property
    def num_tokens(self) -> int:
        """Total tokens (prompt + generated)."""
        return self.num_prompt_tokens + len(self.output_token_ids)

    @property
    def has_vision(self) -> bool:
        """Whether the request carries image/video inputs or multimodal features."""
        return self.pixel_values is not None or self.pixel_values_videos is not None or bool(self.mm_features)

    @property
    def vision_processed(self) -> bool:
        """Whether vision embeddings have been computed for the current prefill pass."""
        return self._vision_processed

    def clear_vision_data(
        self,
        *,
        skip_feature_ids: set[int] | None = None,
        detach_features: bool = False,
    ) -> None:
        """Drop raw vision buffers to free host memory while optionally preserving ``mm_features``."""
        self.pixel_values = None
        self.image_grid_thw = None
        self.pixel_values_videos = None
        self.video_grid_thw = None
        if detach_features:
            self.mm_features = []
        else:
            for feat in self.mm_features or ():
                if skip_feature_ids is not None and id(feat) in skip_feature_ids:
                    continue
                if hasattr(feat, "clear_pixel_values"):
                    feat.clear_pixel_values()
        self._vision_processed = True

    def get_token_id(self, idx: int) -> int:
        """Return token ID at ``idx`` across prompt and generated tokens."""
        if idx < self.num_prompt_tokens:
            return self.prompt_token_ids[idx]
        return self.output_token_ids[idx - self.num_prompt_tokens]
