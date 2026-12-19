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

"""Configuration dataclass for Rotary Position Embeddings (RoPE)."""

from __future__ import annotations

import collections.abc
import typing as tp

import chex  # pyright: ignore[reportMissingTypeStubs]


@chex.dataclass
class RopeConfig:
    """Discriminated union of RoPE scaling-method configurations supported by EasyDeL."""

    rope_type: str = "default"
    factor: float | None = None
    low_freq_factor: float | None = None
    high_freq_factor: float | None = None
    original_max_position_embeddings: int | None = None
    long_factor: float | None = None
    short_factor: float | None = None
    long_mscale: float | None = None
    short_mscale: float | None = None
    extrapolation_factor: float | None = None
    attn_factor: float | None = None
    attention_factor: float | None = None
    truncate: bool | None = None
    beta_fast: int | None = None
    beta_slow: int | None = None
    mscale: float | None = None
    mscale_all_dim: float | None = None
    mrope_interleaved: bool | None = None
    mrope_section: list[int] | None = None
    repetition_style: bool | None = None

    @classmethod
    def from_dict(cls, config_dict: dict[str, tp.Any]) -> RopeConfig:
        """Construct a :class:`RopeConfig` from a HuggingFace-style dict."""
        cfg = cls()
        cfg.update(config_dict)
        if cfg.rope_type is None:
            cfg.rope_type = "default"
        return cfg

    def update(
        self,
        config_dict: collections.abc.Mapping[str, tp.Any] | RopeConfig | None = None,
        /,
        **kwargs: tp.Any,
    ) -> None:
        """Update the RopeConfig instance in-place, translating HF legacy aliases."""
        if config_dict is None:
            updates: dict[str, tp.Any] = {}
        elif isinstance(config_dict, RopeConfig):
            updates = dict(config_dict.to_dict())
        else:
            updates = dict(config_dict)
        if kwargs:
            updates.update(kwargs)

        rope_scaling = updates.get("rope_scaling")
        if isinstance(rope_scaling, dict):
            updates.pop("rope_scaling", None)
            updates = {**rope_scaling, **updates}

        if updates.get("rope_type") is None and "type" in updates:
            updates["rope_type"] = updates.pop("type")
        else:
            updates.pop("type", None)

        if updates.get("factor") is None and "scaling_factor" in updates:
            updates["factor"] = updates.pop("scaling_factor")
        else:
            updates.pop("scaling_factor", None)

        valid_keys = set(self.__dataclass_fields__)
        for key, value in updates.items():
            if key in valid_keys:
                setattr(self, key, value)

    def to_dict(self) -> dict[str, tp.Any]:
        """Convert non-None fields to a hashable dict usable as a JIT static argument."""
        from easydel.utils.compiling_utils import hash_fn

        class rope_scaling(dict):
            __hash__ = hash_fn

        return rope_scaling({k: v for k, v in self.__dict__.items() if v is not None})
