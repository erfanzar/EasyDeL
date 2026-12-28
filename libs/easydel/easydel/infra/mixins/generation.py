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

"""Text-generation surface (cache setup, autoregressive decoding, eSurge) for EasyDeL modules."""

from __future__ import annotations

import typing as tp

import jax
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo as MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax as lax
from jax import numpy as jnp

from easydel.caching import compute_paged_cache_budget as compute_paged_cache_budget
from easydel.inference.logits_process import ForceTokensLogitsProcessor as ForceTokensLogitsProcessor

from ..base_config import EasyDeLBaseConfig
from ._gen_cache import (
    _RELATIVE_BIAS_ATTN_MECHANISMS,
    _apply_cache_shardings,
    _count_full_indexer_kv_layers,
    _count_kv_layers,
    _create_mixed_standard_ragged_page_cache_configs,
    _create_mixed_standard_unified_attention_cache_configs,
    _create_mixed_turboquant_ragged_page_cache_configs,
    _detect_chunked_local_attention,
    _detect_mla_attention_mix,
    _detect_relative_bias_attention,
    _GenCacheMixin,
    _get_cached_mixed_standard_ragged_configs,
    _has_mixed_standard_ragged_geometry,
    _is_cache_view_subclass,
    _is_kv_attention_layer_type,
    _is_shared_indexer_layer,
    _is_standard_ragged_view_class,
    _normalize_attn_mechanism_value,
    _resolve_expanded_kv_cache_geometry,
    _resolve_positive_layer_config_value,
    _resolve_recurrent_cache_dtype,
    _resolve_standard_ragged_layer_geometries,
    _resolve_standard_ragged_layer_geometry,
    _text_config_uses_mla,
    _uses_gradient_checkpointing,
)
from ._gen_decode import BeamSearchState, GreedyState, SampleState, _GenDecodeMixin
from ._gen_esurge import _GenESurgeMixin

logger = get_logger(__name__)

# Re-export references so external callers/tests can import or monkeypatch them on this module.
__all__ = (
    "_ESURGE_MAP_CACHE",
    "_RELATIVE_BIAS_ATTN_MECHANISMS",
    "BeamSearchState",
    "EasyGenerationMixin",
    "ForceTokensLogitsProcessor",
    "GreedyState",
    "MaskInfo",
    "SampleState",
    "_apply_cache_shardings",
    "_count_full_indexer_kv_layers",
    "_count_kv_layers",
    "_create_mixed_standard_ragged_page_cache_configs",
    "_create_mixed_standard_unified_attention_cache_configs",
    "_create_mixed_turboquant_ragged_page_cache_configs",
    "_detect_chunked_local_attention",
    "_detect_mla_attention_mix",
    "_detect_relative_bias_attention",
    "_get_cached_mixed_standard_ragged_configs",
    "_has_mixed_standard_ragged_geometry",
    "_is_cache_view_subclass",
    "_is_kv_attention_layer_type",
    "_is_shared_indexer_layer",
    "_is_standard_ragged_view_class",
    "_normalize_attn_mechanism_value",
    "_resolve_backend_for_esurge",
    "_resolve_expanded_kv_cache_geometry",
    "_resolve_positive_layer_config_value",
    "_resolve_recurrent_cache_dtype",
    "_resolve_standard_ragged_layer_geometries",
    "_resolve_standard_ragged_layer_geometry",
    "_text_config_uses_mla",
    "_uses_gradient_checkpointing",
    "compute_paged_cache_budget",
    "jnp",
    "lax",
    "spx",
)


def _resolve_backend_for_esurge(config: EasyDeLBaseConfig) -> str:
    """Resolve the JAX backend label for eSurge helpers, with safe fallbacks."""
    try:
        return jax.default_backend()
    except Exception as err:
        cfg_backend = getattr(config, "backend", None)
        if cfg_backend is not None:
            return cfg_backend
        logger.warning(f"Unable to resolve JAX backend ({err}); defaulting to 'cpu' for eSurge compatibility.")
        return "cpu"


class EasyGenerationMixin(_GenCacheMixin, _GenDecodeMixin, _GenESurgeMixin):
    """Mixin class providing cache setup, autoregressive decoding, and eSurge serving for EasyDeL models."""

    config_class: type[EasyDeLBaseConfig]
    config: EasyDeLBaseConfig
    base_model_prefix: str
    _model_task: str | None = None
    _model_type: str | None = None

    #: Families whose traced ``generate`` path cannot run with active gradient checkpointing opt in here.
    requires_generation_compatible_graph: bool = False
    #: Backward-compatible opt-in name; either capability enables the swap.
    needs_generation_compatible_model: bool = False


# Global cache for eSurge engine instances keyed by ``"{model_scope}-{config_hash}"``.
_ESURGE_MAP_CACHE: dict[str, tp.Any] = {}
