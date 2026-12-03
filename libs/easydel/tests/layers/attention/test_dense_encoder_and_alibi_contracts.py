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

"""Pure-Python CPU-safe contract tests for dense encoder routing and ALiBi dispatch.

No JAX array computation is performed here; accelerator numerical parity tests
live in ``test_vision_code2wav_alibi_parity.py`` (without ``cpu_ok``).
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from easydel.layers.attention._flexible import AttentionMechanisms, get_optimal_config
from easydel.layers.attention._unified import (
    UnifiedAttention,
    _op_supports_alibi_slopes,
    _op_supports_bias,
    _resolve_tpu_blocksparse_alignment,
    resolve_dense_encoder_attn_mechanism,
)
from easydel.modules.falcon.modeling_falcon import FalconAttention
from easydel.modules.mosaic_mpt.modeling_mosaic import MptAttention
from easydel.modules.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionAttention,
    MuseGlimmerVisionEncoderLayer,
)
from easydel.modules.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration
from easydel.operations import OperationRegistry

pytestmark = pytest.mark.cpu_ok


@pytest.mark.parametrize(
    "mechanism",
    [
        None,
        "auto",
        AttentionMechanisms.AUTO,
        "blocksparse",
        "flash_attn2",
        "sdpa",
        "ring",
        "cudnn",
        "vanilla",
    ],
)
def test_resolve_dense_encoder_attn_mechanism_preserves_dense_ops(mechanism):
    cfg = SimpleNamespace(attn_mechanism=mechanism, attn_dtype="bfloat16")
    assert resolve_dense_encoder_attn_mechanism(cfg) is None
    assert cfg.attn_mechanism == mechanism
    assert cfg.attn_dtype == "bfloat16"


@pytest.mark.parametrize(
    "mechanism",
    [
        "ragged_page_attention_v3",
        "ragged_page_attention_v2",
        "unified_attention",
        "multi_latent_ragged_page_attention_v2",
        "multi_latent_ragged_page_attention_v1",
        "ring_paged",
        "autoregressive_decodeattn",
        AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3,
        AttentionMechanisms.REGRESSIVE_DECODE,
    ],
)
def test_resolve_dense_encoder_attn_mechanism_falls_back_from_paged_without_mutating_config(mechanism):
    cfg = SimpleNamespace(attn_mechanism=mechanism, attn_dtype="float32")
    expected = get_optimal_config()[0]
    assert resolve_dense_encoder_attn_mechanism(cfg) == expected
    assert cfg.attn_mechanism == mechanism
    assert cfg.attn_dtype == "float32"


def test_alibi_op_capability_predicates():
    assert _op_supports_alibi_slopes(OperationRegistry.get("ragged_page_attention_v3")) is True
    assert _op_supports_alibi_slopes(OperationRegistry.get("paged_attention_reference")) is True
    assert _op_supports_alibi_slopes(OperationRegistry.get("ragged_page_attention_v2")) is False
    assert _op_supports_alibi_slopes(OperationRegistry.get("blocksparse")) is False
    assert _op_supports_alibi_slopes(OperationRegistry.get("vanilla")) is False
    assert _op_supports_alibi_slopes(OperationRegistry.get("sdpa")) is False
    assert _op_supports_alibi_slopes(OperationRegistry.get("flash_attn2")) is False

    assert _op_supports_bias(OperationRegistry.get("blocksparse")) is False
    assert _op_supports_bias(OperationRegistry.get("vanilla")) is True
    assert _op_supports_bias(OperationRegistry.get("sdpa")) is True
    assert _op_supports_bias(OperationRegistry.get("flash_attn2")) is True
    assert _op_supports_bias(OperationRegistry.get("ring")) is True


def test_tpu_blocksparse_alignment_lcm():
    default_performer = SimpleNamespace(metadata=SimpleNamespace(get_operation_config=lambda _name: None))
    assert _resolve_tpu_blocksparse_alignment(default_performer) == 512

    cfg_asym = SimpleNamespace(
        fwd_params=SimpleNamespace(q_blocksize=512, kv_blocksize=1024),
        bwd_params=SimpleNamespace(q_blocksize=512, kv_blocksize=512),
    )
    asym_performer = SimpleNamespace(metadata=SimpleNamespace(get_operation_config=lambda _name: cfg_asym))
    assert _resolve_tpu_blocksparse_alignment(asym_performer) == 1024

    cfg_non_pow2 = SimpleNamespace(
        fwd_params=SimpleNamespace(q_blocksize=384, kv_blocksize=512),
        bwd_params=None,
    )
    non_pow2_performer = SimpleNamespace(metadata=SimpleNamespace(get_operation_config=lambda _name: cfg_non_pow2))
    assert _resolve_tpu_blocksparse_alignment(non_pow2_performer) == 1536


def test_qwen3_omni_moe_conditional_generation_loss_type():
    assert Qwen3OmniMoeForConditionalGeneration.loss_type == "ForCausalLM"


def test_falcon_and_mpt_alibi_hook_contracts():
    # Falcon overrides _get_alibi_slopes (native paged path) while keeping
    # UnifiedAttention._create_alibi_slopes and forward_alibi intact so direct
    # alibi=None negative controls retain unscaled UnifiedAttention slopes.
    assert FalconAttention._get_alibi_slopes is not UnifiedAttention._get_alibi_slopes
    assert FalconAttention._create_alibi_slopes is UnifiedAttention._create_alibi_slopes
    assert FalconAttention.forward_alibi is UnifiedAttention.forward_alibi

    # MPT overrides _create_alibi_slopes with MPT's alibi_bias_max schedule.
    assert MptAttention._create_alibi_slopes is not UnifiedAttention._create_alibi_slopes


def test_muse_glimmer_vision_forward_supports_legacy_bias_and_lazy_mask_info():
    for cls in (MuseGlimmerVisionAttention, MuseGlimmerVisionEncoderLayer):
        sig = inspect.signature(cls.forward)
        params = list(sig.parameters.values())
        assert [p.name for p in params[:4]] == ["self", "hidden_states", "attention_bias", "position_embeddings"]
        assert "mask_info" in sig.parameters
        assert sig.parameters["mask_info"].kind is inspect.Parameter.KEYWORD_ONLY
        assert sig.parameters["mask_info"].default is None


class _ShapeStub:
    """Minimal shape/dtype/slice stub for pure-Python dispatch contract tests."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "float32"):
        self.shape = shape
        self.dtype = dtype

    def astype(self, target_dtype):
        return _ShapeStub(self.shape, target_dtype)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 4:
            q_sl, d_sl = item[1], item[3]
            q_len = q_sl.stop if isinstance(q_sl, slice) and q_sl.stop is not None else self.shape[1]
            d_len = d_sl.stop if isinstance(d_sl, slice) and d_sl.stop is not None else self.shape[3]
            return _ShapeStub((self.shape[0], q_len, self.shape[2], d_len), self.dtype)
        return self


def test_run_dense_encoder_attention_routes_aligned_custom_dense_mask_to_vanilla(monkeypatch):
    import easydel.layers.attention._unified as unified_mod

    monkeypatch.setattr(unified_mod.jax, "default_backend", lambda: "tpu")
    captured: dict[str, object] = {}

    def _fake_create(name, metadata, requires_cache=None):
        captured["created_name"] = name

        def _vanilla_call(**kwargs):
            captured["vanilla_kwargs"] = kwargs
            return unified_mod.AttentionOutput(
                attention_outputs=kwargs["query"],
                attention_weights=None,
                cache_view=None,
            )

        return _vanilla_call

    monkeypatch.setattr(unified_mod.OperationRegistry, "create", _fake_create)

    meta = SimpleNamespace(get_operation_config=lambda _n: None, runtime_dtype="float32")
    performer = SimpleNamespace(
        impl=SimpleNamespace(get_impl_name=lambda: "blocksparse", metadata=meta),
        metadata=meta,
        dropout_prob=0.0,
        training=False,
        deterministic=True,
        softmax_scale=None,
        forward=lambda **kwargs: (_ for _ in ()).throw(AssertionError("BlockSparseAttn must not run with custom mask")),
    )
    q = _ShapeStub((1, 512, 4, 128))
    mask_info = SimpleNamespace(_attention_mask=object(), padding_only=False)

    out = unified_mod.run_dense_encoder_attention(
        performer,
        query_states=q,
        key_states=q,
        value_states=q,
        mask_info=mask_info,
        causal=False,
    )
    assert captured["created_name"] == "vanilla"
    assert captured["vanilla_kwargs"]["softmax_scale"] == pytest.approx(128**-0.5)
    assert out.attention_outputs.shape == (1, 512, 4, 128)


def test_run_dense_encoder_attention_preserves_unpadded_softmax_scale_when_none(monkeypatch):
    import easydel.layers.attention._unified as unified_mod

    monkeypatch.setattr(unified_mod.jax, "default_backend", lambda: "tpu")

    def _fake_pad(arr, pad_width, **_kwargs):
        new_shape = tuple(dim + before + after for dim, (before, after) in zip(arr.shape, pad_width, strict=True))
        return _ShapeStub(new_shape, arr.dtype)

    monkeypatch.setattr(unified_mod.jnp, "pad", _fake_pad)
    captured: dict[str, object] = {}

    def _fake_forward(**kwargs):
        captured["forward_kwargs"] = kwargs
        return unified_mod.AttentionOutput(
            attention_outputs=kwargs["query_states"],
            attention_weights=None,
            cache_view=None,
        )

    meta = SimpleNamespace(get_operation_config=lambda _n: None, runtime_dtype="float32")
    performer = SimpleNamespace(
        impl=SimpleNamespace(get_impl_name=lambda: "blocksparse", metadata=meta),
        metadata=meta,
        dropout_prob=0.0,
        training=False,
        deterministic=True,
        softmax_scale=None,
        forward=_fake_forward,
    )
    q = _ShapeStub((1, 512, 4, 72))
    out = unified_mod.run_dense_encoder_attention(
        performer,
        query_states=q,
        key_states=q,
        value_states=q,
        mask_info=None,
        causal=False,
    )
    assert captured["forward_kwargs"]["query_states"].shape == (1, 512, 4, 128)
    assert captured["forward_kwargs"]["softmax_scale"] == pytest.approx(72**-0.5)
    assert out.attention_outputs.shape == (1, 512, 4, 72)


def test_run_alibi_attention_blockwise_uses_get_alibi_slopes(monkeypatch):
    import easydel.layers.attention._unified as unified_mod

    captured: dict[str, object] = {}

    def _fake_blockwise(**kwargs):
        captured.update(kwargs)
        return kwargs["query"]

    monkeypatch.setattr(unified_mod, "_alibi_blockwise_attention", _fake_blockwise)

    meta = SimpleNamespace(runtime_dtype="float32", mesh=None)
    blocksparse_impl = SimpleNamespace(get_impl_name=lambda: "blocksparse", metadata=meta)
    stub = SimpleNamespace(
        attention_performer=SimpleNamespace(
            impl=blocksparse_impl,
            impl_decode=None,
            dropout_prob=0.0,
            softmax_scale=0.125,
            metadata=meta,
        ),
        training=False,
        config=SimpleNamespace(),
        head_dim=64,
        precision=None,
        alibi_slopes="RAW_UNSCALED_SLOPES",
        _get_alibi_slopes=lambda: "FALCON_SCALED_SLOPES",
        _resolve_alibi_positions=lambda **_kwargs: ("Q_POS", "KV_POS"),
    )
    q = _ShapeStub((1, 16, 4, 64))
    unified_mod.UnifiedAttention._run_alibi_attention(
        stub,
        query_states=q,
        key_states=q,
        value_states=q,
        mode="train",
        mask_info=None,
        position_ids=None,
        cache_view=None,
        cache_metadata=None,
        init_attention_bias=None,
        causal_for_kernel=True,
        sliding_window_for_kernel=None,
        softmax_aux=None,
        output_attentions=False,
        alibi=None,
    )
    assert captured["alibi_slopes"] == "FALCON_SCALED_SLOPES"
    assert captured["alibi_bias"] is None
