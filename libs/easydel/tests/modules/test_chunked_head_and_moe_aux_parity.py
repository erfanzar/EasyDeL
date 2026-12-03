# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Accelerator parity tests for chunked LM-head contracts and O(E) MoE aux-loss paths."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.infra.loss_utils import LossConfig, auxiliary_load_balancing_loss_func, use_loss_config
from easydel.modules.deepseek_v2 import DeepseekV2Config, DeepseekV2ForCausalLM
from easydel.modules.deepseek_v2.modeling_deepseek import DeepseekV2MoE
from easydel.modules.deepseek_v3 import DeepseekV3Config, DeepseekV3ForCausalLM
from easydel.modules.deepseek_v3.modeling_deepseek import DeepseekV3MoE
from easydel.modules.gpt_oss import GptOssConfig, GptOssForCausalLM
from easydel.modules.qwen3_5.mtp import Qwen3_5MTPMixin
from easydel.modules.roberta import RobertaConfig, RobertaForCausalLM
from easydel.modules.rwkv import RwkvConfig, RwkvForCausalLM
from easydel.modules.whisper import WhisperConfig, WhisperForConditionalGeneration
from jax import numpy as jnp


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_roberta_causal_lm_chunked_loss_and_make_lm_head_fn_parity(tie_word_embeddings):
    config = RobertaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        is_decoder=True,
        tie_word_embeddings=tie_word_embeddings,
        gradient_checkpointing="nothing_saveable",
    )
    model = RobertaForCausalLM(config, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    model.eval()
    input_ids = jnp.array([[2, 5, 9, 12, 3, 1], [2, 8, 4, 11, 3, 1]], dtype=jnp.int32)
    attention_mask = jnp.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0]], dtype=jnp.int32)

    full = model(input_ids=input_ids, attention_mask=attention_mask, apply_lm_head=True)
    headless = model(input_ids=input_ids, attention_mask=attention_mask, apply_lm_head=False)
    assert headless.logits is None
    assert headless.last_hidden_state is not None
    np.testing.assert_allclose(np.asarray(headless.last_hidden_state), np.asarray(full.last_hidden_state), atol=1e-6)

    head_fn = model.make_lm_head_fn()
    projected = jax.checkpoint(head_fn)(headless.last_hidden_state)
    np.testing.assert_allclose(np.asarray(projected), np.asarray(full.logits), rtol=1e-5, atol=1e-5)

    _, dense_metrics = model.compute_loss(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        loss_config=LossConfig(chunk_token_size=None),
    )
    _, chunked_metrics = model.compute_loss(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        loss_config=LossConfig(chunk_token_size=2),
    )
    np.testing.assert_allclose(np.asarray(chunked_metrics.loss), np.asarray(dense_metrics.loss), rtol=1e-5, atol=1e-5)


def test_rwkv_causal_lm_chunked_loss_parity():
    config = RwkvConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        attention_hidden_size=32,
        intermediate_size=64,
        context_length=32,
    )
    model = RwkvForCausalLM(config, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(1))
    input_ids = jnp.array([[1, 4, 7, 9, 2], [3, 6, 8, 5, 2]], dtype=jnp.int32)
    attention_mask = jnp.ones_like(input_ids)

    full = model(input_ids=input_ids, attention_mask=attention_mask, apply_lm_head=True)
    headless = model(input_ids=input_ids, attention_mask=attention_mask, apply_lm_head=False)
    assert headless.logits is None
    assert headless.last_hidden_state is not None
    np.testing.assert_allclose(
        np.asarray(model.compute_lm_logits(headless.last_hidden_state)),
        np.asarray(full.logits),
        rtol=1e-5,
        atol=1e-5,
    )

    _, dense_metrics = model.compute_loss(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        loss_config=LossConfig(chunk_token_size=None),
    )
    _, chunked_metrics = model.compute_loss(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids,
        loss_config=LossConfig(chunk_token_size=2),
    )
    np.testing.assert_allclose(np.asarray(chunked_metrics.loss), np.asarray(dense_metrics.loss), rtol=1e-5, atol=1e-5)


def test_whisper_conditional_generation_apply_lm_head_false_returns_last_hidden_state():
    config = WhisperConfig(
        vocab_size=64,
        num_mel_bins=16,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=8,
        max_target_positions=16,
    )
    model = WhisperForConditionalGeneration(config, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(2))
    input_features = jnp.zeros((1, 16, 16), dtype=jnp.float32)
    decoder_input_ids = jnp.array([[1, 5, 9, 2]], dtype=jnp.int32)

    full = model(input_features=input_features, decoder_input_ids=decoder_input_ids, apply_lm_head=True)
    headless = model(input_features=input_features, decoder_input_ids=decoder_input_ids, apply_lm_head=False)
    assert headless.logits is None
    assert headless.last_hidden_state is not None
    np.testing.assert_allclose(
        np.asarray(model.compute_lm_logits(headless.last_hidden_state)),
        np.asarray(full.logits),
        rtol=1e-5,
        atol=1e-5,
    )


def test_gpt_oss_causal_lm_scales_router_aux_loss_by_coef():
    cfg_scaled = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.35,
        output_router_logits=True,
    )
    model = GptOssForCausalLM(cfg_scaled, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(3))
    input_ids = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    attention_mask = jnp.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=jnp.int32)
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_router_logits=True)
    expected = (
        auxiliary_load_balancing_loss_func(
            gate_logits=out.router_logits,
            num_experts=cfg_scaled.num_local_experts,
            top_k=cfg_scaled.num_experts_per_tok,
            attention_mask=attention_mask,
        )
        * cfg_scaled.router_aux_loss_coef
    )
    np.testing.assert_allclose(np.asarray(out.aux_loss), np.asarray(expected), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seq_aux", [False, True])
def test_deepseek_v2_and_v3_aux_loss_segment_sum_matches_onehot_reference(seq_aux):
    rng = np.random.default_rng(41)
    B, S, E, K = 2, 6, 8, 2
    mask_np = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=np.float32)
    logits_layers = [rng.normal(size=(B * S, E)).astype(np.float32) for _ in range(2)]

    # DeepSeek-V2 reference vs segment_sum implementation
    v2_cfg = DeepseekV2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        n_routed_experts=E,
        num_experts_per_tok=K,
        n_group=2,
        topk_group=1,
        seq_aux=seq_aux,
        aux_loss_alpha=0.1,
    )
    v2_stub = SimpleNamespace(config=v2_cfg)
    outputs = SimpleNamespace(
        last_hidden_state=jnp.zeros((B, S, 32), dtype=jnp.float32),
        router_logits=tuple(jnp.asarray(x) for x in logits_layers),
    )
    actual_v2 = DeepseekV2ForCausalLM._compute_aux_loss(v2_stub, outputs, jnp.asarray(mask_np))

    mask_grouped = mask_np if seq_aux else mask_np.reshape(1, -1)
    token_count = np.maximum(mask_grouped.sum(axis=-1, keepdims=True), 1.0)
    ref_v2_losses = []
    for logits in logits_layers:
        probs = np.asarray(jax.nn.softmax(jnp.asarray(logits), axis=-1))
        _, sel = DeepseekV2MoE._select_hook(v2_cfg)(jnp.asarray(logits), None, K)
        counts = np.eye(E, dtype=np.float32)[np.asarray(sel)].sum(axis=-2).reshape(*mask_grouped.shape, E)
        probs = probs.reshape(*mask_grouped.shape, E)
        freq = (counts * mask_grouped[..., None]).sum(axis=1) / (token_count * K)
        mean_p = (probs * mask_grouped[..., None]).sum(axis=1) / token_count
        ref_v2_losses.append(E * float(np.mean(np.sum(freq * mean_p, axis=-1))))
    np.testing.assert_allclose(np.asarray(actual_v2), 0.1 * np.mean(ref_v2_losses), rtol=1e-5, atol=1e-6)

    # DeepSeek-V3 reference vs segment_sum implementation
    v3_cfg = DeepseekV3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=0,
        num_attention_heads=4,
        n_routed_experts=E,
        num_experts_per_tok=K,
        n_group=2,
        topk_group=1,
        seq_aux=seq_aux,
        aux_loss_alpha=0.1,
    )
    bias0 = jnp.asarray(rng.normal(size=(E,)).astype(np.float32))
    bias1 = jnp.asarray(rng.normal(size=(E,)).astype(np.float32))
    moe0 = object.__new__(DeepseekV3MoE)
    object.__setattr__(moe0, "gate", SimpleNamespace(e_score_correction_bias=SimpleNamespace(value=bias0)))
    moe1 = object.__new__(DeepseekV3MoE)
    object.__setattr__(moe1, "gate", SimpleNamespace(e_score_correction_bias=SimpleNamespace(value=bias1)))
    v3_stub = SimpleNamespace(
        config=v3_cfg,
        model=SimpleNamespace(layers=[SimpleNamespace(mlp=moe0), SimpleNamespace(mlp=moe1)]),
    )
    actual_v3 = DeepseekV3ForCausalLM._compute_aux_loss(v3_stub, outputs, jnp.asarray(mask_np))

    ref_v3_losses = []
    for logits, bias in zip(logits_layers, (bias0, bias1), strict=True):
        scores = np.asarray(jax.nn.sigmoid(jnp.asarray(logits)))
        probs = scores / np.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)
        _, sel = DeepseekV3MoE._select_hook(v3_cfg, bias)(jnp.asarray(logits), None, K)
        counts = np.eye(E, dtype=np.float32)[np.asarray(sel)].sum(axis=-2).reshape(*mask_grouped.shape, E)
        probs = probs.reshape(*mask_grouped.shape, E)
        freq = (counts * mask_grouped[..., None]).sum(axis=1) / (token_count * K)
        mean_p = (probs * mask_grouped[..., None]).sum(axis=1) / token_count
        ref_v3_losses.append(E * float(np.mean(np.sum(freq * mean_p, axis=-1))))
    np.testing.assert_allclose(np.asarray(actual_v3), 0.1 * np.mean(ref_v3_losses), rtol=1e-5, atol=1e-6)


def test_qwen35_mtp_chunked_loss_honors_caller_loss_config_compute_dtype(monkeypatch):
    from easydel.infra import loss_utils as loss_utils_module

    seen_compute_dtypes = []

    def fake_chunked_loss(*, config, **kwargs):
        seen_compute_dtypes.append(config.compute_dtype)
        return SimpleNamespace(loss=jnp.array(1.0, dtype=jnp.float32))

    monkeypatch.setattr(loss_utils_module, "causal_lm_loss_chunked_lm_head", fake_chunked_loss)

    class DummyMTPModel(Qwen3_5MTPMixin):
        def __init__(self):
            self.mtp = object()
            self.config = SimpleNamespace(vocab_size=32, mtp_loss_coef=0.5, lmhead_chunksize=4)

        def compute_mtp_outputs(self, outputs, **kwargs):
            return SimpleNamespace(last_hidden_state=outputs.last_hidden_state)

        def make_lm_head_fn(self):
            return lambda x: jnp.zeros((*x.shape[:-1], 32), dtype=x.dtype)

    model = DummyMTPModel()
    outputs = SimpleNamespace(
        last_hidden_state=jnp.zeros((1, 4, 8), dtype=jnp.bfloat16),
        aux_loss=None,
        replace=lambda **kw: SimpleNamespace(**kw),
    )
    input_ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    attn = jnp.ones((1, 4), dtype=jnp.int32)

    model._maybe_add_mtp_aux_loss(
        outputs,
        input_ids,
        attn,
        mode=None,
        apply_lm_head=False,
        loss_config=LossConfig(compute_dtype="fp32"),
    )
    with use_loss_config(LossConfig(compute_dtype="bf16")):
        model._maybe_add_mtp_aux_loss(
            outputs,
            input_ids,
            attn,
            mode=None,
            apply_lm_head=False,
        )

    assert seen_compute_dtypes == ["fp32", "bf16"]
