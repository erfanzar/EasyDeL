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

"""Declarative configuration for the unified sparse-attention indexer."""

from __future__ import annotations

import dataclasses

from easydel.infra.etils import INDEX_SCORING_KERNELS

__all__ = ("IndexerConfig", "IndexerKind")


class IndexerKind:
    """Selection strategies supported by :class:`~easydel.layers.indexer.SparseIndexer`."""

    TOKEN = "token"
    POOL = "pool"


@dataclasses.dataclass(frozen=True)
class IndexerConfig:
    """Declarative configuration for :class:`~easydel.layers.indexer.SparseIndexer`."""

    kind: str = IndexerKind.TOKEN
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    hidden_size: int = 4096
    q_input_dim: int = 4096
    score_activation: str = "none"
    head_reduction: str = "weighted"
    query_source: str = "q_lora"
    rope_style: str = "split_half"
    rope_dim: int | None = None
    norm_eps: float = 1e-6
    packed_state: str = "keys"
    stop_gradient: bool = False
    kpool_size: int = 1
    select_tail: bool = False
    initializer_range: float = 0.02
    scoring_kernel: str = "xla"

    def __post_init__(self):
        choices = (
            ("kind", self.kind, (IndexerKind.TOKEN, IndexerKind.POOL)),
            ("scoring_kernel", self.scoring_kernel, INDEX_SCORING_KERNELS),
            ("score_activation", self.score_activation, ("none", "relu")),
            ("head_reduction", self.head_reduction, ("weighted", "uniform")),
            ("query_source", self.query_source, ("q_lora", "hidden")),
            ("rope_style", self.rope_style, ("split_half", "interleaved", "none")),
            ("packed_state", self.packed_state, ("keys", "key_gate_valid", "none")),
        )
        for name, val, allowed in choices:
            if val not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {val!r}.")
        if self.scoring_kernel == "pallas" and self.score_activation != "relu":
            raise ValueError("scoring_kernel='pallas' fuses a per-head relu; it requires score_activation='relu'.")
        if self.kind == IndexerKind.POOL:
            if self.kpool_size < 1:
                raise ValueError(f"kpool_size must be >= 1 for pool indexers, got {self.kpool_size}.")
            if self.index_topk % self.kpool_size:
                raise ValueError(f"index_topk ({self.index_topk}) must be divisible by kpool_size ({self.kpool_size}).")
            if not self.select_tail:
                raise ValueError("kind='pool' requires select_tail=True to avoid all-masked early queries.")
            if self.packed_state != "key_gate_valid":
                raise ValueError(f"kind='pool' requires packed_state='key_gate_valid', got {self.packed_state!r}.")
        if self.rope_dim is not None:
            if self.rope_dim > self.index_head_dim:
                raise ValueError(f"rope_dim ({self.rope_dim}) must be <= index_head_dim ({self.index_head_dim}).")
            if self.rope_dim % 2:
                raise ValueError(f"rope_dim must be even for split-half/interleaved RoPE, got {self.rope_dim}.")
        if self.index_n_heads < 1 or self.index_head_dim < 1 or self.index_topk < 1:
            raise ValueError("index_n_heads, index_head_dim and index_topk must be positive.")

    def with_changes(self, **kwargs) -> IndexerConfig:
        """Return a re-validated copy with the given fields replaced."""
        return dataclasses.replace(self, **kwargs)
