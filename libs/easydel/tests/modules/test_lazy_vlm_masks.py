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

"""Lazy MaskInfo and multimodal sliding/bidirectional mask regressions (accelerator only)."""

from __future__ import annotations

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.modules.gemma3.gemma3_configuration import Gemma3TextConfig
from easydel.modules.gemma3.modeling_gemma3 import Gemma3TextModel
from easydel.modules.gemma4.gemma4_configuration import Gemma4TextConfig
from easydel.modules.gemma4.modeling_gemma4 import Gemma4TextModel
from easydel.modules.paligemma.modeling_paligemma import PaliGemmaModel
from easydel.modules.paligemma.paligemma_configuration import PaliGemmaConfig
from ejkernel.types import MaskInfo
from jax import numpy as jnp


def _gemma3_text_model():
    config = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        max_position_embeddings=32,
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    with config.mesh:
        return config, Gemma3TextModel(
            config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(11),
        )


def _gemma4_text_model():
    config = Gemma4TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        max_position_embeddings=32,
        hidden_size_per_layer_input=0,
        use_bidirectional_attention="vision",
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    with config.mesh:
        return config, Gemma4TextModel(
            config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(12),
        )


def _paligemma_model():
    common = dict(attn_mechanism="vanilla", attn_dtype=jnp.float32, sharding_axis_dims=(1, 1, 1, 1, 1, 1))
    config = PaliGemmaConfig(
        text_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=32,
            max_position_embeddings=32,
            **common,
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=16,
            patch_size=8,
            vision_use_head=False,
            **common,
        ),
        projection_dim=16,
        hidden_size=16,
        vocab_size=32,
        image_token_index=31,
        **common,
    )
    with config.mesh:
        return config, PaliGemmaModel(
            config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(13),
        )


@pytest.mark.parametrize("factory", [_gemma3_text_model, _gemma4_text_model], ids=["gemma3", "gemma4"])
@pytest.mark.parametrize("token_types_kind", ["none", "all_zero_np"])
def test_gemma_text_only_keeps_mask_info_lazy_and_unbaked(factory, token_types_kind):
    """Text-only Gemma3/Gemma4 runs keep MaskInfo lazy (no [B,1,L,L] or _causal_baked)."""
    config, model = factory()
    input_ids = jnp.asarray([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)
    tt = None if token_types_kind == "none" else np.zeros((1, 6), dtype=np.int32)
    mask_info = MaskInfo.dynamic_init(input_ids=input_ids)
    assert mask_info._attention_mask is None

    with config.mesh:
        out_tt = model(input_ids=input_ids, mask_info=mask_info, token_type_ids=tt, output_attentions=True)
        out_none = model(input_ids=input_ids, mask_info=mask_info, token_type_ids=None, output_attentions=True)

    assert mask_info._attention_mask is None
    assert not getattr(mask_info, "_causal_baked", False)
    np.testing.assert_allclose(np.asarray(out_tt.last_hidden_state), np.asarray(out_none.last_hidden_state), atol=1e-6)

    row, col = np.arange(6)[:, None], np.arange(6)[None, :]
    expected_full = col <= row
    expected_sliding = expected_full & ((row - col) < config.sliding_window)
    for layer_type, weights in zip(config.layer_types, out_tt.attentions, strict=True):
        expected = expected_sliding if layer_type == "sliding_attention" else expected_full
        np.testing.assert_array_equal(np.asarray(weights) > 0, np.broadcast_to(expected, weights.shape))


@pytest.mark.parametrize("factory", [_gemma3_text_model, _gemma4_text_model], ids=["gemma3", "gemma4"])
def test_gemma_multimodal_packed_documents_isolate_adjacent_vision_blocks(factory):
    """Adjacent vision blocks across a packed-document boundary must not leak in Gemma3/Gemma4."""
    config, model = factory()
    input_ids = jnp.asarray([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)
    # Doc 0 = {0,1,2} with vision at {1,2}; Doc 1 = {3,4,5} with vision at {3,4}.
    packed = MaskInfo.from_segments(jnp.asarray([[0, 0, 0, 1, 1, 1]], dtype=jnp.int32))
    token_types = jnp.asarray([[0, 1, 1, 1, 1, 0]], dtype=jnp.int32)

    with config.mesh:
        out = model(input_ids=input_ids, mask_info=packed, token_type_ids=token_types, output_attentions=True)

    row, col = np.arange(6)[:, None], np.arange(6)[None, :]
    same_doc = (row // 3) == (col // 3)
    doc0_vis = (row >= 1) & (row <= 2) & (col >= 1) & (col <= 2)
    doc1_vis = (row >= 3) & (row <= 4) & (col >= 3) & (col <= 4)
    expected_full = same_doc & ((col <= row) | doc0_vis | doc1_vis)
    expected_sliding = expected_full & (np.abs(row - col) < config.sliding_window)

    for layer_type, weights in zip(config.layer_types, out.attentions, strict=True):
        expected = expected_sliding if layer_type == "sliding_attention" else expected_full
        np.testing.assert_array_equal(np.asarray(weights) > 0, np.broadcast_to(expected, weights.shape))


def test_paligemma_suffix_only_keeps_mask_info_lazy_and_matches_causal():
    """Suffix-only PaliGemma batches (concrete token_type_ids == 1) stay lazy and strictly causal."""
    config, model = _paligemma_model()
    embeds = jnp.arange(6 * 16, dtype=jnp.float32).reshape(1, 6, 16) / 96.0
    mask_info = MaskInfo.dynamic_init(inputs_embeds=embeds)
    assert mask_info._attention_mask is None

    with config.mesh:
        out_suffix = model(
            inputs_embeds=embeds,
            mask_info=mask_info,
            token_type_ids=np.ones((1, 6), dtype=np.int32),
            output_attentions=True,
        )
        out_none = model(inputs_embeds=embeds, mask_info=mask_info, token_type_ids=None, output_attentions=True)

    assert mask_info._attention_mask is None
    assert not getattr(mask_info, "_causal_baked", False)
    np.testing.assert_allclose(
        np.asarray(out_suffix.last_hidden_state),
        np.asarray(out_none.last_hidden_state),
        atol=1e-6,
    )
    row, col = np.arange(6)[:, None], np.arange(6)[None, :]
    np.testing.assert_array_equal(np.asarray(out_suffix.attentions[0]) > 0, np.broadcast_to(col <= row, (1, 2, 6, 6)))
