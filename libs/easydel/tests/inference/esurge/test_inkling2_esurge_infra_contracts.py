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

"""eSurge core infrastructure contract tests for multi-conv / relative-bias hybrid models.

Covers:
- ``_esurge_target_attention`` routing ``relative_bias_attention`` to
  ``relative_bias_ragged_page_attention`` (config and live-module discovery).
- Heterogeneous sliding/full KV geometry via ``layer_kv_shape`` / ``swa_*`` and
  looped virtual slots (``num_cache_layers`` / ``effective_layer_types``) across
  both ``generation.py`` and ``esurge/core/interface.py``.
- ``"hybrid_sliding"`` recognition in ``core_driver.py`` and ``model_executor.py``.
- ``resolve_serving_vocab_size`` precedence (``total_vocab_size`` ->
  ``unpadded_vocab_size`` -> ``vocab_size``).
- ``resolve_model_logits_dtype`` zero-compute inference for fp32 softcapped logits.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.inference.esurge.core.interface import (
    FullAttentionSpec,
    SlidingWindowSpec,
    create_kv_cache_specs_from_config,
)
from easydel.inference.esurge.engine.core_driver import runner_has_recurrent_state
from easydel.inference.esurge.runners.executors.model_executor import (
    ModelStepExecutor,
    resolve_model_logits_dtype,
    resolve_serving_vocab_size,
)
from easydel.infra.mixins.generation import (
    EasyGenerationMixin,
    _has_mixed_standard_ragged_geometry,
    _resolve_standard_ragged_layer_geometries,
    _resolve_standard_ragged_layer_geometry,
)
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.operations._base_operation import BaseOperation

pytestmark = pytest.mark.cpu_ok


class _FakeRelativeBiasOp(BaseOperation):
    """Minimal ``BaseOperation`` stub advertising ``relative_bias_attention``."""

    def __init__(self, impl_name: str = "relative_bias_attention"):
        self._impl_name = impl_name

    def get_impl_name(self):
        return self._impl_name

    def get_impl_metadata(self):
        return None

    def get_requirements(self, mode=None):
        raise NotImplementedError

    def forward_native(self, *args, **kwargs):
        raise NotImplementedError


class _RelativeBiasModelStub(spx.Module, EasyGenerationMixin):
    """Minimal ``spx.Module`` owning a relative-bias attention operation."""

    def __init__(self, attn_mechanism: str = "auto", op_name: str = "relative_bias_attention"):
        self.config = SimpleNamespace(
            attn_mechanism=attn_mechanism,
            decode_attn_mechanism=None,
            esurge_decoding_engine=None,
            num_attention_heads=16,
            get_text_config=lambda: self.config,
        )
        self.attention_op = _FakeRelativeBiasOp(op_name)


class _HeterogeneousLoopedConfig:
    """Config stub mimicking Inkling 2 Loop with heterogeneous sliding/full KV geometry."""

    def __init__(
        self,
        *,
        num_hidden_layers: int = 4,
        loop_extra_slots: int = 2,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        swa_num_key_value_heads: int = 4,
        swa_head_dim: int = 64,
        sliding_window_size: int = 1024,
        vocab_size: int = 201_024,
        unpadded_vocab_size: int = 200_058,
        total_vocab_size: int | None = None,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.num_cache_layers = num_hidden_layers + loop_extra_slots
        self.total_num_hidden_layers = self.num_cache_layers
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.swa_num_key_value_heads = swa_num_key_value_heads
        self.swa_head_dim = swa_head_dim
        self.sliding_window_size = sliding_window_size
        self.vocab_size = vocab_size
        self.unpadded_vocab_size = unpadded_vocab_size
        if total_vocab_size is not None:
            self.total_vocab_size = total_vocab_size
        # Pass-0 slots: [0:sliding, 1:sliding, 2:sliding, 3:full], extra loop slots: [4:sliding, 5:full]
        self.layer_types = ["hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid"]
        self.effective_layer_types = [*self.layer_types, "hybrid_sliding", "hybrid"][: self.num_cache_layers]

    def get_text_config(self):
        return self

    def layer_kv_shape(self, cache_layer_idx: int) -> tuple[int, int]:
        if self.effective_layer_types[cache_layer_idx] == "hybrid_sliding":
            return (self.swa_num_key_value_heads, self.swa_head_dim)
        return (self.num_key_value_heads, self.head_dim)

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        return {
            idx: (
                AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window_size)
                if lt == "hybrid_sliding"
                else AttnMaskDetail(mask_type=AttnMaskType.FULL, size=131072)
            )
            for idx, lt in enumerate(self.effective_layer_types)
        }


@pytest.mark.cpu_ok
def test_esurge_target_attention_routes_relative_bias_to_paged(monkeypatch):
    """``_esurge_target_attention`` retargets relative-bias models without mangling them into RPAv3."""
    import easydel.infra.mixins.generation as generation_mod

    monkeypatch.setattr(generation_mod, "_resolve_backend_for_esurge", lambda _cfg: "tpu")

    # Case 1: default attn_mechanism="auto", live module owns RelativeBiasAttn op.
    auto_model = _RelativeBiasModelStub(attn_mechanism="auto", op_name="relative_bias_attention")
    compatible, update_kwargs = auto_model._esurge_target_attention(None)
    assert compatible is False
    assert update_kwargs["attn_mechanism"] == "relative_bias_ragged_page_attention"
    assert update_kwargs["decode_attn_mechanism"] == "relative_bias_ragged_page_attention"
    assert update_kwargs["recursive_update"] is True

    # Case 2: config explicitly names "relative_bias_attention".
    explicit_model = SimpleNamespace(
        config=SimpleNamespace(
            attn_mechanism="relative_bias_attention",
            decode_attn_mechanism=None,
            esurge_decoding_engine=None,
            num_attention_heads=16,
            get_text_config=lambda: explicit_model.config,
        )
    )
    compatible_cfg, update_cfg = EasyGenerationMixin._esurge_target_attention(explicit_model, None)
    assert compatible_cfg is False
    assert update_cfg["attn_mechanism"] == "relative_bias_ragged_page_attention"

    # Case 3: already retargeted to paged relative-bias op.
    paged_model = _RelativeBiasModelStub(
        attn_mechanism="relative_bias_ragged_page_attention",
        op_name="relative_bias_ragged_page_attention",
    )
    compatible_paged, update_paged = paged_model._esurge_target_attention(None)
    assert compatible_paged is True
    assert update_paged["attn_mechanism"] == "relative_bias_ragged_page_attention"

    # Case 4: incompatible explicit decoding engine fails loudly.
    with pytest.raises(ValueError, match="does not support relative-bias attention"):
        auto_model._esurge_target_attention("ring")


@pytest.mark.cpu_ok
def test_heterogeneous_swa_full_geometry_and_looped_cache_groups():
    """Both ``generation.py`` and ``esurge/core/interface.py`` resolve heterogeneous SWA/full looped slots."""
    cfg = _HeterogeneousLoopedConfig(
        num_hidden_layers=4,
        loop_extra_slots=2,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_key_value_heads=4,
        swa_head_dim=64,
        sliding_window_size=1024,
    )

    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=0) == (4, 64)
    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=3) == (8, 128)
    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=4) == (4, 64)
    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=5) == (8, 128)

    geoms = _resolve_standard_ragged_layer_geometries(cfg)
    assert geoms == {0: (4, 64), 1: (4, 64), 2: (4, 64), 3: (8, 128), 4: (4, 64), 5: (8, 128)}
    assert _has_mixed_standard_ragged_geometry(cfg) is True

    specs = create_kv_cache_specs_from_config(
        cfg,
        page_size=128,
        num_kv_heads=8,
        head_size=128,
        dtype=np.float16,
    )
    assert len(specs) == 2

    by_type = {type(group.kv_cache_spec): group for group in specs}
    assert FullAttentionSpec in by_type
    assert SlidingWindowSpec in by_type

    full_group = by_type[FullAttentionSpec]
    assert full_group.kv_cache_spec.num_kv_heads == 8
    assert full_group.kv_cache_spec.head_size == 128
    assert full_group.layer_names == ["layer.3", "layer.5"]

    swa_group = by_type[SlidingWindowSpec]
    assert swa_group.kv_cache_spec.num_kv_heads == 4
    assert swa_group.kv_cache_spec.head_size == 64
    assert swa_group.kv_cache_spec.sliding_window == 1024
    assert swa_group.layer_names == ["layer.0", "layer.1", "layer.2", "layer.4"]


@pytest.mark.cpu_ok
def test_swa_geometry_fallback_without_layer_kv_shape_hook():
    """Configs exposing ``swa_num_key_value_heads`` / ``swa_head_dim`` work even without ``layer_kv_shape``."""
    cfg = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        layer_types=["hybrid_sliding", "hybrid"],
    )
    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=0) == (2, 64)
    assert _resolve_standard_ragged_layer_geometry(cfg, layer_idx=1) == (8, 128)
    assert _has_mixed_standard_ragged_geometry(cfg) is True


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    "layer_types, expected",
    [
        (["hybrid_sliding", "hybrid_sliding"], True),
        (["hybrid_sliding", "hybrid"], True),
        (["parallel_hybrid"], True),
        (["kda_linear_attention"], True),
        (["linear_attention", "full_attention"], True),
        (["full_attention", "sliding_attention"], False),
    ],
)
def test_hybrid_sliding_recognized_as_recurrent_state_layer(layer_types, expected):
    """``core_driver`` and ``ModelStepExecutor`` both classify ``hybrid_sliding`` as recurrent-state-bearing."""
    cfg = SimpleNamespace(layer_types=layer_types, get_text_config=lambda: cfg)
    runner = SimpleNamespace(model=SimpleNamespace(config=cfg))
    assert runner_has_recurrent_state(runner) is expected

    executor = SimpleNamespace(model=SimpleNamespace(config=cfg))
    assert ModelStepExecutor._model_uses_hybrid_linear_attention(executor) is expected


@pytest.mark.cpu_ok
def test_resolve_serving_vocab_size_precedence():
    """Serving vocab resolution follows ``total_vocab_size`` -> ``unpadded_vocab_size`` -> ``vocab_size``."""
    inkling_cfg = _HeterogeneousLoopedConfig(vocab_size=201_024, unpadded_vocab_size=200_058)
    assert resolve_serving_vocab_size(inkling_cfg) == 200_058

    inkling_vlm_cfg = SimpleNamespace(
        text_config=inkling_cfg,
        get_text_config=lambda: inkling_cfg,
    )
    assert resolve_serving_vocab_size(SimpleNamespace(config=inkling_vlm_cfg)) == 200_058

    joint_cfg = _HeterogeneousLoopedConfig(
        vocab_size=201_024,
        unpadded_vocab_size=200_058,
        total_vocab_size=205_000,
    )
    assert resolve_serving_vocab_size(joint_cfg) == 205_000

    plain_cfg = SimpleNamespace(vocab_size=32_000)
    assert resolve_serving_vocab_size(plain_cfg) == 32_000


@pytest.mark.cpu_ok
def test_resolve_model_logits_dtype_handles_fp32_and_bf16_postprocess():
    """``resolve_model_logits_dtype`` infers fp32 promotion via zero-compute ``jax.eval_shape``."""
    plain_model = SimpleNamespace(dtype=jnp.bfloat16)
    assert resolve_model_logits_dtype(plain_model) == jnp.dtype(jnp.bfloat16)

    # Gemma4-style softcap preserves input dtype.
    def _gemma4_softcap(logits):
        cap = jnp.array(30.0, dtype=logits.dtype)
        return cap * jnp.tanh(logits / cap)

    gemma_model = SimpleNamespace(dtype=jnp.bfloat16, get_lm_logit_postprocess=lambda: _gemma4_softcap)
    assert resolve_model_logits_dtype(gemma_model) == jnp.dtype(jnp.bfloat16)

    # Inkling 2-style softcap promotes logits to float32.
    def _inkling2_softcap(logits):
        out = logits.astype(jnp.float32)
        return jnp.tanh(out / 30.0) * 30.0

    inkling_model = SimpleNamespace(dtype=jnp.bfloat16, get_lm_logit_postprocess=lambda: _inkling2_softcap)
    assert resolve_model_logits_dtype(inkling_model) == jnp.dtype(jnp.float32)

    # Explicit override takes precedence without tracing.
    explicit_model = SimpleNamespace(dtype=jnp.bfloat16, lm_logits_dtype=jnp.float32)
    assert resolve_model_logits_dtype(explicit_model) == jnp.dtype(jnp.float32)
