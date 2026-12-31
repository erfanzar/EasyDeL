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

"""Accelerator (TPU/GPU) tests for LoRA on Qwen4-MoE, whose attention and shared expert use fused projections."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.modules.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from easydel.utils.traversals import iter_module_search
from spectrax import nn

_PATTERN = (
    r"(self_attn\.(qkv_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate_up_proj|down_proj))$"
)
_IDS = np.random.default_rng(0).integers(3, 250, (2, 12))


def _make_model(*, use_fused_mlp: bool = True) -> Qwen4MoeForCausalLM:
    """A 4-layer hybrid (linear attention and QSA) model with random fp32 weights and random, non-zero adapters."""
    config = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        mamba_ssm_dtype="float32",
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=200,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        attn_mechanism="vanilla",
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        use_fused_mlp=use_fused_mlp,
    )
    config.moe_force_xla_gmm = True
    with config.mesh:
        model = Qwen4MoeForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision="highest",
            rngs=spx.Rngs(0),
        )
        model = model.apply_lora_to_layers(lora_rank=2, lora_pattern=_PATTERN, verbose=False, rngs=spx.Rngs(1))
    rng = np.random.default_rng(1)
    for _, adapter in iter_module_search(model, nn.LoRA):
        adapter.lora_b.value = jnp.asarray(0.05 * rng.standard_normal(adapter.lora_b.value.shape), jnp.float32)
    return model


def _logits(model) -> np.ndarray:
    with model.mesh, jax.default_matmul_precision("highest"):
        return np.asarray(model(input_ids=jnp.asarray(_IDS)).logits, np.float32)


@pytest.mark.parametrize("use_fused_mlp", [True, False])
def test_adapters_give_the_same_logits_as_the_merged_weights(use_fused_mlp):
    model = _make_model(use_fused_mlp=use_fused_mlp)
    names = {".".join(map(str, path[-2:])) for path, _ in iter_module_search(model, nn.LoRA)}
    assert {"self_attn.qkv_proj", "shared_expert.gate_up_proj"} <= names

    with_adapters = _logits(model)
    merged = _logits(model.unwrap_lora_to_layers(verbose=False))

    np.testing.assert_allclose(with_adapters, merged, atol=2e-4)


def test_every_adapter_gets_a_gradient():
    model = _make_model()

    def loss(m):
        return jnp.mean(jax.nn.log_softmax(m(input_ids=jnp.asarray(_IDS)).logits)[..., 0])

    with model.mesh, jax.default_matmul_precision("highest"):
        grads = spx.jit(spx.grad(loss, wrt="lora"))(model)

    leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(grads)]
    assert len(leaves) == 2 * len(list(iter_module_search(model, nn.LoRA)))
    assert all(np.isfinite(leaf).all() and leaf.any() for leaf in leaves)


def test_checkpoint_round_trip_restores_fused_adapters(tmp_path):
    model = _make_model()
    before = _logits(model)
    with model.mesh:
        model.save_pretrained(tmp_path)
        loaded = Qwen4MoeForCausalLM.from_pretrained(
            tmp_path, auto_shard_model=False, dtype=jnp.float32, param_dtype=jnp.float32, precision="highest"
        )

    assert loaded.lora_is_enabled
    np.testing.assert_allclose(_logits(loaded), before, atol=2e-4)
