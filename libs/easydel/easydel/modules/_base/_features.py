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

"""Reusable modular features for EasyDeL task-specific model wrappers."""

from typing import Any

import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Float


class LogitCapFeature:
    """Clip logits to ``[-cap_value, cap_value]`` to prevent extreme values."""

    def __init__(self, cap_value: float):
        """Initialize with a positive ``cap_value``."""
        if cap_value <= 0:
            raise ValueError(f"cap_value must be positive, got {cap_value}")
        self.cap_value = cap_value

    def apply(self, logits: Float[Array, "batch seq_len vocab"]) -> Float[Array, "batch seq_len vocab"]:
        """Clip ``logits`` to ``[-self.cap_value, self.cap_value]``."""
        return jnp.clip(logits, -self.cap_value, self.cap_value)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"LogitCapFeature(cap_value={self.cap_value})"


class TieEmbeddingsFeature:
    """Configuration hook for tying input embeddings with the output head."""

    def __init__(self, tie: bool = True):
        """Initialize embedding tying flag."""
        self.tie = tie

    def setup(self, embedding_module: spx.Module, lm_head_module: spx.Module) -> None:
        """Extension hook invoked when weight tying is enabled (realized at call site in SpectraX)."""
        if not self.tie:
            return
        pass

    def __repr__(self) -> str:
        """Return string representation."""
        return f"TieEmbeddingsFeature(tie={self.tie})"


class RouterAuxLossFeature:
    """Compute weighted auxiliary load-balancing loss across MoE layers."""

    def __init__(self, coef: float):
        """Initialize with a non-negative auxiliary loss coefficient."""
        if coef < 0:
            raise ValueError(f"coef must be non-negative, got {coef}")
        self.coef = coef

    def compute_loss(self, router_losses: list[Array] | tuple[Array, ...] | None) -> Array | None:
        """Return ``sum(router_losses) * self.coef``, or ``None`` if empty."""
        if router_losses is None or len(router_losses) == 0:
            return None

        total_loss = sum(router_losses)
        return total_loss * self.coef  # pyright: ignore[reportReturnType]

    def __repr__(self) -> str:
        """Return string representation."""
        return f"RouterAuxLossFeature(coef={self.coef})"


class GradientCheckpointingFeature:
    """Configuration container for activation/gradient checkpointing policies."""

    def __init__(
        self,
        policy: str | None = None,
        save_names: list[str] | None = None,
        exclude_names: list[str] | None = None,
    ):
        """Initialize checkpointing policy and save/exclude operation name lists."""
        self.policy = policy
        self.save_names = save_names or []
        self.exclude_names = exclude_names or []

    def should_checkpoint(self) -> bool:
        """Return True when checkpointing is active."""
        return self.policy is not None and self.policy != "nothing_saveable"

    def get_config(self) -> dict[str, Any]:
        """Return policy configuration dict for ``auto_remat``."""
        return {
            "policy": self.policy,
            "save_names": self.save_names,
            "exclude_names": self.exclude_names,
        }

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GradientCheckpointingFeature(policy={self.policy})"


class SequenceLengthPoolingFeature:
    """Pool variable-length sequence hidden states into fixed-size vectors."""

    def __init__(self, strategy: str = "last", pad_token_id: int | None = None):
        """Initialize sequence pooling with strategy in ``{last, first, mean, max, weighted_mean}``."""
        valid_strategies = {"last", "first", "mean", "max", "weighted_mean"}
        if strategy not in valid_strategies:
            raise ValueError(f"strategy must be one of {valid_strategies}, got {strategy}")

        if strategy == "last" and pad_token_id is None:
            raise ValueError("pad_token_id is required for 'last' pooling strategy")

        self.strategy = strategy
        self.pad_token_id = pad_token_id

    def pool(
        self,
        hidden_states: Float[Array, "batch seq_len hidden"],
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
    ) -> Float[Array, "batch hidden"]:
        """Pool ``hidden_states`` along the sequence axis using ``self.strategy``."""
        batch_size = hidden_states.shape[0]
        if attention_mask is not None and attention_mask.ndim > 2:
            attention_mask = MaskInfo.dynamic_init(attention_mask=attention_mask).q_segment_ids >= 0

        if self.strategy == "first":
            return hidden_states[:, 0]

        elif self.strategy == "last":
            if attention_mask is not None:
                valid = attention_mask.astype(bool)
                seq_len = valid.shape[-1]
                last = (seq_len - 1) - jnp.argmax(valid[:, ::-1], axis=-1)
                last = jnp.where(jnp.any(valid, axis=-1), last, 0)
                return hidden_states[jnp.arange(batch_size), last]

            if input_ids is None:
                return hidden_states[:, -1]

            sequence_lengths = jnp.argmax(jnp.equal(input_ids, self.pad_token_id).astype("i4"), -1) - 1
            sequence_lengths = sequence_lengths % input_ids.shape[-1]

            return hidden_states[jnp.arange(batch_size), sequence_lengths]

        elif self.strategy == "mean":
            if attention_mask is not None:
                weights = attention_mask[:, :, None].astype(hidden_states.dtype)
                return jnp.sum(hidden_states * weights, axis=1) / jnp.clip(jnp.sum(weights, axis=1), min=1e-9)
            return jnp.mean(hidden_states, axis=1)

        elif self.strategy == "weighted_mean":
            seq_len = hidden_states.shape[1]
            weights = jnp.arange(1, seq_len + 1, dtype=hidden_states.dtype)[None, :, None]
            if attention_mask is not None:
                weights = weights * attention_mask[:, :, None].astype(hidden_states.dtype)
            return jnp.sum(hidden_states * weights, axis=1) / jnp.clip(jnp.sum(weights, axis=1), min=1e-9)

        elif self.strategy == "max":
            if attention_mask is not None:
                valid = attention_mask.astype(bool)[:, :, None]
                lowest = jnp.finfo(hidden_states.dtype).min
                pooled = jnp.max(jnp.where(valid, hidden_states, lowest), axis=1)
                return jnp.where(jnp.any(valid, axis=1), pooled, jnp.zeros_like(pooled))
            return jnp.max(hidden_states, axis=1)

        else:
            raise ValueError(f"Unknown pooling strategy: {self.strategy}")

    def __repr__(self) -> str:
        """Return string representation."""
        return f"SequenceLengthPoolingFeature(strategy={self.strategy}, pad_token_id={self.pad_token_id})"
