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

"""Pure-Python / host contract tests for MTP, DraftAttention, and Kimi AttnRes (no JAX array compute)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.layers.attention import AttentionMechanisms
from easydel.modules import _drafting
from easydel.modules._drafting import DraftAttention, resolve_dense_attn_mechanisms
from easydel.modules.glm5_next.glm5_next_configuration import Glm5NextTextConfig
from easydel.modules.glm5_next.modeling_glm5_next_mtp import Glm5NextMTPHead, glm5_next_mtp_config
from easydel.modules.kimi_linear.modeling_kimi_linear import KimiAttentionResidual

pytestmark = pytest.mark.cpu_ok


@pytest.mark.parametrize(
    "mechanism",
    [
        AttentionMechanisms.AUTO,
        "auto",
        "blocksparse",
        "flash_attn2",
        "ring",
        "sdpa",
        "cudnn",
        "vanilla",
    ],
)
def test_resolve_dense_attn_mechanisms_preserves_transformer_cache_backends(mechanism):
    """Non-paged mechanisms must be preserved verbatim (never downgraded to vanilla)."""
    cfg = SimpleNamespace(attn_mechanism=mechanism, decode_attn_mechanism="autoregressive_decodeattn")
    attn_mech, decode_mech = resolve_dense_attn_mechanisms(cfg)
    assert attn_mech == mechanism
    assert decode_mech == "autoregressive_decodeattn"


@pytest.mark.parametrize(
    "paged_mechanism",
    [
        "ragged_page_attention_v3",
        "ragged_page_attention_v2",
        "multi_latent_ragged_page_attention_v1",
        "multi_latent_ragged_page_attention_v2",
        "unified_attention",
        "paged_flash_attention",
        "ring_paged",
        "dual_stream_ragged_page_attention",
    ],
)
def test_resolve_dense_attn_mechanisms_falls_back_only_for_paged_serving_ops(paged_mechanism):
    """Paged-only serving ops fall back to AUTO for uncached / TransformerCache drafters."""
    cfg = SimpleNamespace(attn_mechanism=paged_mechanism, decode_attn_mechanism=paged_mechanism)
    attn_mech, decode_mech = resolve_dense_attn_mechanisms(cfg)
    assert attn_mech == AttentionMechanisms.AUTO
    assert decode_mech is None


def test_glm5_next_mtp_config_preserves_non_paged_and_guards_paged_serving():
    """glm5_next_mtp_config preserves training mechanisms and guards paged_pool=False."""
    train_cfg = Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_mechanism="blocksparse",
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    draft_train = glm5_next_mtp_config(train_cfg, paged_pool=False)
    assert draft_train.attn_mechanism == "blocksparse"
    assert draft_train.num_hidden_layers == 1

    paged_cfg = Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_mechanism="multi_latent_ragged_page_attention_v2",
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    draft_dense = glm5_next_mtp_config(paged_cfg, paged_pool=False)
    assert draft_dense.attn_mechanism == AttentionMechanisms.AUTO
    assert draft_dense.decode_attn_mechanism is None

    draft_paged = glm5_next_mtp_config(paged_cfg, paged_pool=True)
    assert draft_paged.attn_mechanism == "multi_latent_ragged_page_attention_v2"
    assert draft_paged.decode_attn_mechanism == "multi_latent_ragged_page_attention_v2"


def test_glm5_next_mtp_head_forward_signature_accepts_mask_info_and_attention_mask():
    """Glm5NextMTPHead.forward keeps positional compatibility and exposes mask_info/attention_mask."""
    params = list(inspect.signature(Glm5NextMTPHead.forward).parameters)
    assert params[:8] == [
        "self",
        "prev_hidden_states",
        "next_token_embeds",
        "position_ids",
        "mode",
        "cache_view",
        "cache_metadata",
        "return_cache",
    ]
    assert "mask_info" in params
    assert "attention_mask" in params


def test_draft_attention_routes_explicit_mask_info_and_causal_to_performer(monkeypatch):
    """DraftAttention.forward forwards explicit mask_info/causal to attention_performer untouched."""
    monkeypatch.setattr(_drafting, "jnp", np)
    sentinel_mask = object()
    recorded: dict[str, object] = {}

    class RecordingPerformer:
        def forward(self, **kwargs):
            recorded.update(kwargs)
            return SimpleNamespace(attention_outputs=kwargs["query_states"])

    class StubDraftAttention(DraftAttention):
        def __init__(self):
            self.num_heads = 2
            self.num_kv_heads = 1
            self.num_key_value_groups = 2
            self.head_dim = 4
            self.scaling = 0.5
            self.precision = "highest"
            self.q_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 8))
            self.k_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.v_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.o_proj = lambda x: x
            self.q_norm = self.k_norm = lambda x: x
            self.attention_performer = RecordingPerformer()

    attn = StubDraftAttention()
    q = np.ones((1, 3, 4), dtype=np.float32)
    kv = np.ones((1, 5, 4), dtype=np.float32)
    out = attn.forward(q, kv, mask_info=sentinel_mask, causal=True)
    assert out.shape == (1, 3, 8)
    assert recorded["mask_info"] is sentinel_mask
    assert recorded["causal"] is True
    assert recorded["softmax_scale"] == 0.5
    assert recorded["precision"] == "highest"
    assert recorded["query_states"].shape == (1, 3, 2, 4)
    assert recorded["key_states"].shape == (1, 5, 1, 4)
    assert recorded["value_states"].shape == (1, 5, 1, 4)


def test_kimi_attention_residual_handles_empty_and_single_candidate_without_compute():
    """KimiAttentionResidual rejects empty sequences and short-circuits a single candidate."""
    mixer = object.__new__(KimiAttentionResidual)
    with pytest.raises(ValueError, match="at least one candidate"):
        KimiAttentionResidual.forward(mixer, ())
    only = np.zeros((1, 2, 4), dtype=np.float32)
    assert KimiAttentionResidual.forward(mixer, (only,)) is only


@pytest.mark.parametrize("impl_name", ["blocksparse", "flash_attn2", "ring"])
def test_draft_attention_routes_pairwise_mask_away_from_segment_only_backends(monkeypatch, impl_name):
    """Explicit pairwise masks must bypass segment-only ops (blocksparse/flash_attn2/ring) via SDPA."""
    monkeypatch.setattr(_drafting, "jnp", np)
    performer_calls: list[dict[str, object]] = []
    sdpa_calls: list[tuple[str, dict[str, object]]] = []

    class FakePerformer:
        def __init__(self):
            self.metadata = SimpleNamespace(mesh=None)
            self.impl = SimpleNamespace(get_impl_name=lambda: impl_name)

        def forward(self, **kwargs):
            performer_calls.append(kwargs)
            return SimpleNamespace(attention_outputs=kwargs["query_states"])

    def fake_create(*, impl_name: str, metadata, requires_cache: bool):
        assert metadata is attn.attention_performer.metadata
        assert requires_cache is False

        def _op(**kwargs):
            sdpa_calls.append((impl_name, kwargs))
            return SimpleNamespace(attention_outputs=kwargs["query"])

        return _op

    monkeypatch.setattr(_drafting.OperationRegistry, "create", staticmethod(fake_create))

    class StubDraftAttention(DraftAttention):
        def __init__(self):
            self.config = SimpleNamespace(mesh=None)
            self.num_heads = 2
            self.num_kv_heads = 1
            self.num_key_value_groups = 2
            self.head_dim = 4
            self.scaling = 0.5
            self.precision = None
            self.q_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 8))
            self.k_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.v_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.o_proj = lambda x: x
            self.q_norm = self.k_norm = lambda x: x
            self.attention_performer = FakePerformer()

    attn = StubDraftAttention()
    q = np.ones((1, 3, 4), dtype=np.float32)
    kv = np.ones((1, 5, 4), dtype=np.float32)

    # Pairwise mask (_attention_mask != None) must NOT hit the segment-only backend.
    pairwise_mask = SimpleNamespace(_attention_mask=np.ones((1, 1, 3, 5), dtype=bool))
    out_pairwise = attn.forward(q, kv, mask_info=pairwise_mask)
    assert out_pairwise.shape == (1, 3, 8)
    assert not performer_calls
    assert len(sdpa_calls) == 1
    assert sdpa_calls[0][0] == AttentionMechanisms.SDPA.value
    assert sdpa_calls[0][1]["mask_info"] is pairwise_mask

    # Lazy mask (_attention_mask is None) stays on the configured backend.
    lazy_mask = SimpleNamespace(_attention_mask=None)
    out_lazy = attn.forward(q, kv, mask_info=lazy_mask)
    assert out_lazy.shape == (1, 3, 8)
    assert len(performer_calls) == 1
    assert performer_calls[0]["mask_info"] is lazy_mask
    assert len(sdpa_calls) == 1


@pytest.mark.parametrize("impl_name", ["sdpa", "vanilla"])
def test_draft_attention_keeps_pairwise_capable_backends_on_performer(monkeypatch, impl_name):
    """Pairwise-capable backends (sdpa/vanilla) handle pairwise masks directly on attention_performer."""
    monkeypatch.setattr(_drafting, "jnp", np)
    performer_calls: list[dict[str, object]] = []

    class FakePerformer:
        def __init__(self):
            self.metadata = SimpleNamespace(mesh=None)
            self.impl = SimpleNamespace(get_impl_name=lambda: impl_name)

        def forward(self, **kwargs):
            performer_calls.append(kwargs)
            return SimpleNamespace(attention_outputs=kwargs["query_states"])

    def fail_create(**_kwargs):
        raise AssertionError("OperationRegistry.create should not be called for pairwise-capable backends.")

    monkeypatch.setattr(_drafting.OperationRegistry, "create", staticmethod(fail_create))

    class StubDraftAttention(DraftAttention):
        def __init__(self):
            self.config = SimpleNamespace(mesh=None)
            self.num_heads = 2
            self.num_kv_heads = 1
            self.num_key_value_groups = 2
            self.head_dim = 4
            self.scaling = 0.5
            self.precision = None
            self.q_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 8))
            self.k_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.v_proj = lambda x: np.broadcast_to(x[..., :1], (x.shape[0], x.shape[1], 4))
            self.o_proj = lambda x: x
            self.q_norm = self.k_norm = lambda x: x
            self.attention_performer = FakePerformer()

    attn = StubDraftAttention()
    q = np.ones((1, 3, 4), dtype=np.float32)
    kv = np.ones((1, 5, 4), dtype=np.float32)
    pairwise_mask = SimpleNamespace(_attention_mask=np.ones((1, 1, 3, 5), dtype=bool))
    out = attn.forward(q, kv, mask_info=pairwise_mask)
    assert out.shape == (1, 3, 8)
    assert len(performer_calls) == 1
    assert performer_calls[0]["mask_info"] is pairwise_mask
