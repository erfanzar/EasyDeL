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

"""Pure-Python + ``spx.eval_shape`` contract tests for ``qwen4_moe`` (zero array compute).

Covers:
1. Bidirectional HF ``transformers==5.26.0`` config defaults and roundtrip parity.
2. Exact reference Qwen4-MoE schema, derived properties, aliases, and validation.
3. ``AutoEasyDeL*`` registrations, top-level exports, and non-clobbering of
   ``transformers.AutoConfig``.
4. Zero regressions vs ``nemotron_h`` / ``ergo`` / ``qwen4_exp`` (standard
   ``_get_reform_param``, standalone non-quantizable ``TopKRouter``, shared
   ``GatedMoEExperts``/``GatedMLP``/``PLELayer``, zero eager 1M-context RoPE
   table, fp32 ``A_log``/``dt_bias`` leaves, QSA/PLE operations cache views &
   MTP exclusion, and zero bespoke ``BaseCache`` subclasses in AST).
5. Exact 1,466-tensor reference Qwen4-MoE checkpoint key & shape accounting
   across all four model classes plus uneven ``NGramEmbed`` shard splits.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import easydel as ed
import jax
import jax.numpy as jnp
import pytest
import spectrax as spx
import transformers
from easydel.caching import RaggedPagesCacheView, RecurrentCacheView
from easydel.caching.qsa import PagedQSACacheView, PLEOperationsLinearView
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, registry
from easydel.infra.utils import AttnMaskType
from easydel.layers import GatedMoEExperts, ParallelLinear, TopKRouter
from easydel.layers.embeddings import NGramEmbed, PLELayer
from easydel.layers.embeddings._ngram import find_nth_prime_after
from easydel.layers.mlp import GatedMLP
from easydel.modules.qwen4_moe import (
    QWEN4_MOE_CAUSAL_LM_KEY_RULES,
    QWEN4_MOE_FP32_PARAM_PATTERNS,
    QWEN4_MOE_MODEL_KEY_RULES,
    QWEN4_MOE_TEXT_KEY_RULES,
    QWEN4_MOE_VLM_KEY_RULES,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeModel,
    Qwen4MoeMTPHead,
    Qwen4MoeTextConfig,
    Qwen4MoeTextModel,
    Qwen4MoeVisionConfig,
    Qwen4MoeVisionModel,
)
from easydel.utils.parameters_transformation import (
    StateDictConverter,
    _fit_hf_config_dict,
    fp32_param_pattern_matches,
)

pytestmark = pytest.mark.cpu_ok

_TORCH_STUB = SimpleNamespace(dtype=object, Tensor=object)

# Full-scale Qwen4-MoE configuration payload (40 layers, 256 experts, 8 active,
# 1M context, PLE on layer 2 with 128 shards, 27-block ViT, 1 QSA MTP layer).
_REFERENCE_QWEN4_MOE_CONFIG_DICT: dict = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": (["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10),
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.26.0.dev0",
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}


def _make_reference_config() -> Qwen4MoeConfig:
    cfg = Qwen4MoeConfig.from_dict(copy.deepcopy(_REFERENCE_QWEN4_MOE_CONFIG_DICT))
    for sub in (cfg, cfg.text_config, cfg.vision_config):
        sub.sharding_axis_dims = (1, 1, 1, 1, 1, 1)
    return cfg


def _make_small_text_config(**overrides) -> Qwen4MoeTextConfig:
    kwargs = dict(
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
        linear_conv_kernel_dim=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        norm_topk_prob=True,
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    return Qwen4MoeTextConfig(**kwargs)


def _eval_shape_model(cls, cfg, *, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16):
    """Instantiate ``cls`` purely under ``spx.eval_shape`` (zero XLA compiles)."""
    return spx.eval_shape(
        lambda: cls(config=cfg, dtype=dtype, param_dtype=param_dtype, rngs=spx.Rngs(0)),
    )


def _export_param_shapes_and_dtypes(model) -> dict[str, tuple[tuple[int, ...], jnp.dtype]]:
    _, state = spx.export(model)
    return {
        path: (tuple(int(d) for d in val.shape), jnp.dtype(val.dtype))
        for coll, path, val in state.items()
        if coll == "parameters"
    }


def _enumerate_reference_qwen4_moe_hf_shapes(cfg: Qwen4MoeConfig) -> dict[str, tuple[int, ...]]:
    """Deterministically enumerate all 1,466 HF tensor keys and shapes of the reference Qwen4-MoE layout."""
    tc = cfg.text_config
    vc = cfg.vision_config
    h = tc.hidden_size
    hc = tc.hc_count
    hc_h = hc * h
    hc_lr = tc.hc_lowrank
    v = tc.vocab_size
    n_exp = tc.num_experts
    moe_i = tc.moe_intermediate_size
    sh_i = tc.shared_expert_intermediate_size
    q_dim = tc.num_attention_heads * tc.head_dim * (2 if tc.attn_output_gate else 1)
    kv_dim = tc.num_key_value_heads * tc.head_dim
    o_in = tc.num_attention_heads * tc.head_dim
    idx_qk_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim
    lin_key_dim = tc.linear_num_key_heads * tc.linear_key_head_dim
    lin_val_dim = tc.linear_num_value_heads * tc.linear_value_head_dim
    lin_conv_dim = 2 * lin_key_dim + lin_val_dim

    shapes: dict[str, tuple[int, ...]] = {}

    # 1. Top / backbone (5 tensors).
    shapes["lm_head.weight"] = (v, h)
    shapes["model.language_model.embed_tokens.weight"] = (v, h)
    shapes["model.language_model.hyper_connection_mixer.hc_norm.weight"] = (hc_h,)
    shapes["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = (hc_lr, hc_h)
    shapes["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = (hc_h, hc_lr)

    def _add_layer_tensors(prefix: str, is_full_attn: bool) -> None:
        for conn in ("attn_hyper_connection", "mlp_hyper_connection"):
            shapes[f"{prefix}.{conn}.hc_norm.weight"] = (hc_h,)
            shapes[f"{prefix}.{conn}.input_mix_weight_down.weight"] = (hc_lr, hc_h)
            shapes[f"{prefix}.{conn}.input_mix_weight_up.weight"] = (hc_h, hc_lr)
            shapes[f"{prefix}.{conn}.block_inject_weight.weight"] = (hc, hc_h)

        if is_full_attn:
            shapes[f"{prefix}.self_attn.q_proj.weight"] = (q_dim, h)
            shapes[f"{prefix}.self_attn.k_proj.weight"] = (kv_dim, h)
            shapes[f"{prefix}.self_attn.v_proj.weight"] = (kv_dim, h)
            shapes[f"{prefix}.self_attn.o_proj.weight"] = (h, o_in)
            shapes[f"{prefix}.self_attn.q_norm.weight"] = (tc.head_dim,)
            shapes[f"{prefix}.self_attn.k_norm.weight"] = (tc.head_dim,)
            shapes[f"{prefix}.self_attn.indexer.index_qk_proj.weight"] = (idx_qk_out, h)
            shapes[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = (tc.indexer_head_dim,)
            shapes[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = (tc.indexer_head_dim,)
        else:
            shapes[f"{prefix}.linear_attn.in_proj_qkv.weight"] = (lin_conv_dim, h)
            shapes[f"{prefix}.linear_attn.in_proj_z.weight"] = (lin_val_dim, h)
            shapes[f"{prefix}.linear_attn.in_proj_b.weight"] = (tc.linear_num_value_heads, h)
            shapes[f"{prefix}.linear_attn.in_proj_a.weight"] = (tc.linear_num_value_heads, h)
            shapes[f"{prefix}.linear_attn.conv1d.weight"] = (lin_conv_dim, 1, tc.linear_conv_kernel_dim)
            shapes[f"{prefix}.linear_attn.A_log"] = (tc.linear_num_value_heads,)
            shapes[f"{prefix}.linear_attn.dt_bias"] = (tc.linear_num_value_heads,)
            shapes[f"{prefix}.linear_attn.norm.weight"] = (tc.linear_value_head_dim,)
            shapes[f"{prefix}.linear_attn.out_proj.weight"] = (h, lin_val_dim)

        # MoE: 3-D pre-fused routed experts + separate shared expert + router + shared gate.
        shapes[f"{prefix}.mlp.gate.weight"] = (n_exp, h)
        shapes[f"{prefix}.mlp.experts.gate_up_proj"] = (n_exp, 2 * moe_i, h)
        shapes[f"{prefix}.mlp.experts.down_proj"] = (n_exp, h, moe_i)
        shapes[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = (sh_i, h)
        shapes[f"{prefix}.mlp.shared_expert.up_proj.weight"] = (sh_i, h)
        shapes[f"{prefix}.mlp.shared_expert.down_proj.weight"] = (h, sh_i)
        shapes[f"{prefix}.mlp.shared_expert_gate.weight"] = (1, h)

    # 2 & 3. 30 linear layers x 24 = 720; 10 QSA layers x 24 = 240.
    for i in range(tc.num_hidden_layers):
        _add_layer_tensors(f"model.language_model.layers.{i}", tc.is_full_attention_layer(i))

    # 4. PLE on layer 1 (1-indexed id 2): 6 params + 128 shards + 3 persistent buffers = 137.
    ngram_heads = (tc.ngram_size - 1) * tc.heads_per_ngram
    ngram_head_dim = tc.ple_embed_dim // ngram_heads
    total_ngram_vocab = sum(
        find_nth_prime_after(tc.ngram_vocab_size_base - 1, head_idx + 1) for head_idx in range(ngram_heads)
    )
    div = tc.make_ngram_vocab_size_divisible_by
    padded_vocab = math.ceil(total_ngram_vocab / div) * div
    shard_rows = math.ceil(padded_vocab / tc.split_ngram_parts)

    ple_prefix = "model.language_model.layers.1.ple"
    shapes[f"{ple_prefix}.key_proj.weight"] = (hc_h, tc.ple_embed_dim)
    shapes[f"{ple_prefix}.value_proj.weight"] = (h, tc.ple_embed_dim)
    shapes[f"{ple_prefix}.norm_key.weight"] = (hc_h,)
    shapes[f"{ple_prefix}.norm_query.weight"] = (hc_h,)
    shapes[f"{ple_prefix}.norm_conv.weight"] = (hc_h,)
    shapes[f"{ple_prefix}.conv1d.weight"] = (hc_h, 1, tc.ple_conv_kernel_size)
    for shard_idx, start in enumerate(range(0, padded_vocab, shard_rows)):
        rows = min(shard_rows, padded_vocab - start)
        shapes[f"{ple_prefix}.ple_embedding.ngram_embedding.shard_{shard_idx}.weight"] = (rows, ngram_head_dim)
    # 3 deterministic persistent HF buffers that checkpoint_key_rules must drop.
    shapes[f"{ple_prefix}.ple_embedding.layer_multipliers"] = (tc.ngram_size,)
    shapes[f"{ple_prefix}.ple_embedding.ngram_heads_offsets"] = (ngram_heads,)
    shapes[f"{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes"] = (ngram_heads,)

    # 5. Vision encoder (2 + 1 + 27 * 12 + 6 = 333 tensors).
    vh = vc.hidden_size
    vi = vc.intermediate_size
    vm = vh * (vc.spatial_merge_size**2)
    vp = "model.visual"
    shapes[f"{vp}.patch_embed.proj.weight"] = (vh, vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size)
    shapes[f"{vp}.patch_embed.proj.bias"] = (vh,)
    shapes[f"{vp}.pos_embed.weight"] = (vc.num_position_embeddings, vh)
    for bi in range(vc.depth):
        bp = f"{vp}.blocks.{bi}"
        shapes[f"{bp}.norm1.weight"] = (vh,)
        shapes[f"{bp}.norm1.bias"] = (vh,)
        shapes[f"{bp}.norm2.weight"] = (vh,)
        shapes[f"{bp}.norm2.bias"] = (vh,)
        shapes[f"{bp}.attn.qkv.weight"] = (3 * vh, vh)
        shapes[f"{bp}.attn.qkv.bias"] = (3 * vh,)
        shapes[f"{bp}.attn.proj.weight"] = (vh, vh)
        shapes[f"{bp}.attn.proj.bias"] = (vh,)
        shapes[f"{bp}.mlp.linear_fc1.weight"] = (vi, vh)
        shapes[f"{bp}.mlp.linear_fc1.bias"] = (vi,)
        shapes[f"{bp}.mlp.linear_fc2.weight"] = (vh, vi)
        shapes[f"{bp}.mlp.linear_fc2.bias"] = (vh,)
    shapes[f"{vp}.merger.norm.weight"] = (vh,)
    shapes[f"{vp}.merger.norm.bias"] = (vh,)
    shapes[f"{vp}.merger.linear_fc1.weight"] = (vm, vm)
    shapes[f"{vp}.merger.linear_fc1.bias"] = (vm,)
    shapes[f"{vp}.merger.linear_fc2.weight"] = (vc.out_hidden_size, vm)
    shapes[f"{vp}.merger.linear_fc2.bias"] = (vc.out_hidden_size,)

    # 6. MTP head (7 + 24 = 31 tensors).
    shapes["mtp.fc_embedding.weight"] = (h, h)
    shapes["mtp.fc_hidden.weight"] = (h, h)
    shapes["mtp.pre_fc_norm_embedding.weight"] = (h,)
    shapes["mtp.pre_fc_norm_hidden.weight"] = (hc_h,)
    shapes["mtp.hyper_connection_mixer.hc_norm.weight"] = (hc_h,)
    shapes["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = (hc_lr, hc_h)
    shapes["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = (hc_h, hc_lr)
    _add_layer_tensors("mtp.layers.0", is_full_attn=True)

    return shapes


def _propagate_hf_shapes_via_rules(
    hf_shapes: dict[str, tuple[int, ...]],
    key_rules,
    reform_param: dict[str, dict],
) -> tuple[dict[str, tuple[int, ...]], set[str], dict[str, int]]:
    """Propagate HF shapes through ``checkpoint_key_rules`` and ``_get_reform_param()``.

    Pure-Python shape evaluator (allocates zero arrays) mirroring the exact
    ``StateDictConverter`` pipeline: key normalization -> fusion rules ->
    split rules -> standard 2-D linear / 5-D Conv3d orientation.
    """
    normalized: dict[str, tuple[int, ...]] = {}
    dropped: set[str] = set()
    for raw_key, shape in hf_shapes.items():
        mapped = key_rules(raw_key)
        if mapped is None:
            dropped.add(raw_key)
        else:
            assert mapped not in normalized, f"Key collision after normalization: {raw_key} -> {mapped}"
            normalized[mapped] = shape

    # 1. Apply fusion rules (those declaring ``sources``).
    rule_hits: dict[str, int] = {"fused_gate_up_3d": 0, "down_proj_3d": 0, "qkv": 0, "shared_gate_up": 0}
    already_converted: set[str] = set()
    for target_pattern, rule in reform_param.items():
        if "sources" not in rule:
            continue
        sources = tuple(rule["sources"])
        if not all(src in normalized for src in sources):
            continue
        src_shapes = [normalized.pop(src) for src in sources]
        target_key = target_pattern[:-1] if target_pattern.endswith("$") else target_pattern
        if len(src_shapes) == 1:
            # Pre-fused 3-D MoE gate_up_proj: (E, 2*I, H) -> (E, H, 2*I).
            e, out_d, in_d = src_shapes[0]
            normalized[target_key] = (e, in_d, out_d)
            rule_hits["fused_gate_up_3d"] += 1
        else:
            # Dense Q/K/V or shared_expert gate/up: concat rows (dim 0) in HF (out, in) layout;
            # step 2 performs the standard 2-D (out, in) -> (in, out) linear transpose because
            # dense fusion rules do not set already_converted=True.
            in_dims = {s[1] for s in src_shapes}
            assert len(in_dims) == 1, f"Mismatched input dims for {target_key}: {src_shapes}"
            total_out = sum(s[0] for s in src_shapes)
            normalized[target_key] = (total_out, next(iter(in_dims)))
            if target_key.endswith(".qkv_proj.weight"):
                rule_hits["qkv"] += 1
            elif target_key.endswith(".shared_expert.gate_up_proj.weight"):
                rule_hits["shared_gate_up"] += 1
        if rule.get("already_converted", False):
            already_converted.add(target_key)

    # 2. Apply split rules (those declaring ``splits``) + standard HF->EasyDeL shape orientation.
    split_rules = [(re.compile(pattern), rule) for pattern, rule in reform_param.items() if "splits" in rule]
    ed_shapes: dict[str, tuple[int, ...]] = {}
    for key, shape in normalized.items():
        matched_split = None
        for regex, rule in split_rules:
            if regex.search(key):
                matched_split = (regex.pattern, rule)
                break

        if matched_split is not None:
            pattern_str, rule = matched_split
            splits = rule["splits"]
            assert len(splits) == 1, f"Expected 1:1 split for sharded reference layout, got {pattern_str}"
            dest = splits[0]["name"]
            if key.endswith(".experts.down_proj"):
                # (E, H, I) -> (E, I, H)
                e, out_d, in_d = shape
                ed_shapes[dest] = (e, in_d, out_d)
                rule_hits["down_proj_3d"] += 1
            elif key.endswith(".conv1d.weight"):
                # HF [C, 1, K] -> EasyDeL [K, 1, C]
                c, g, k = shape
                ed_shapes[dest] = (k, g, c)
            else:
                # Identity split (e.g. ngram_embedding.shard_i.weight -> shards.i).
                ed_shapes[dest] = shape
            continue

        if key in already_converted:
            ed_shapes[key] = shape
            continue

        # Standard EasyDeL parameter transforms matching StateDictConverter._base_huggingface_to_easydel:
        if len(shape) == 5 and key.endswith("patch_embed.proj.weight"):
            # Conv3d: (out_c, in_c, kt, kh, kw) -> (kt, kh, kw, in_c, out_c)
            oc, ic, kt, kh, kw = shape
            ed_shapes[key] = (kt, kh, kw, ic, oc)
        elif len(shape) == 2 and not (key.endswith("embed_tokens.weight") or key.endswith("pos_embed.weight")):
            # Standard 2-D nn.Linear weight (out, in) -> EasyDeL (in, out).
            ed_shapes[key] = (shape[1], shape[0])
        else:
            ed_shapes[key] = shape

    return ed_shapes, dropped, rule_hits


@pytest.fixture(scope="module")
def eval_shape_reference_models():
    """Build all four full-scale Qwen4-MoE model classes once via ``spx.eval_shape`` (zero compiles)."""
    cfg = _make_reference_config()
    return {
        "config": cfg,
        "Qwen4MoeForConditionalGeneration": _eval_shape_model(Qwen4MoeForConditionalGeneration, cfg),
        "Qwen4MoeModel": _eval_shape_model(Qwen4MoeModel, cfg),
        "Qwen4MoeForCausalLM": _eval_shape_model(Qwen4MoeForCausalLM, cfg.text_config),
        "Qwen4MoeTextModel": _eval_shape_model(Qwen4MoeTextModel, cfg.text_config),
    }


class TestHFConfigParity:
    """Bidirectional HF ``transformers==5.26.0`` config defaults and roundtrip parity."""

    def test_vision_text_and_composite_defaults_match_hf_526(self):
        hf_v = transformers.Qwen4MoeVisionConfig()
        ed_v = Qwen4MoeVisionConfig()
        assert ed_v.model_type == hf_v.model_type == "qwen4_moe_vision"
        assert ed_v.base_config_key == hf_v.base_config_key == "vision_config"
        assert ed_v.default_rope_type == hf_v.default_rope_type == "axial"
        assert ed_v.attribute_map == hf_v.attribute_map
        for field in (
            "depth",
            "hidden_size",
            "hidden_act",
            "intermediate_size",
            "num_heads",
            "in_channels",
            "patch_size",
            "spatial_merge_size",
            "temporal_patch_size",
            "out_hidden_size",
            "num_position_embeddings",
            "initializer_range",
        ):
            assert getattr(ed_v, field) == getattr(hf_v, field), f"Vision default mismatch on {field!r}"

        hf_t = transformers.Qwen4MoeTextConfig()
        ed_t = Qwen4MoeTextConfig()
        assert ed_t.model_type == hf_t.model_type == "qwen4_moe_text"
        assert ed_t.base_config_key == hf_t.base_config_key == "text_config"
        for field in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "hidden_act",
            "max_position_embeddings",
            "initializer_range",
            "rms_norm_eps",
            "use_cache",
            "tie_word_embeddings",
            "attention_bias",
            "attention_dropout",
            "linear_conv_kernel_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "num_experts_per_tok",
            "num_experts",
            "output_router_logits",
            "router_aux_loss_coef",
            "layer_types",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "hc_count",
            "hc_lowrank",
            "ple_layer_ids",
            "ple_embed_dim",
            "ple_conv_kernel_size",
            "ngram_size",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by",
            "seed",
            "split_ngram_parts",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "norm_topk_prob",
            "output_gate_type",
            "num_mtp_layers",
            "mtp_layer_types",
            "number_of_conv_states",
            "index_group_size",
        ):
            assert getattr(ed_t, field) == getattr(hf_t, field), f"Text default mismatch on {field!r}"

        hf_c = transformers.Qwen4MoeConfig()
        ed_c = Qwen4MoeConfig()
        assert ed_c.model_type == hf_c.model_type == "qwen4_moe"
        for field in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "tie_word_embeddings",
        ):
            assert getattr(ed_c, field) == getattr(hf_c, field), f"Composite default mismatch on {field!r}"

    def test_bidirectional_config_roundtrip_with_hf_526(self):
        # HF -> EasyDeL -> HF composite roundtrip with PLE + MTP + canonical "indexed_attention".
        hf_cfg = transformers.Qwen4MoeConfig(
            text_config=transformers.Qwen4MoeTextConfig(
                num_hidden_layers=4,
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                num_mtp_layers=2,
                mtp_layer_types=["full_attention", "linear_attention"],
                ple_layer_ids=[2],
                eos_token_id=248044,
                num_experts=64,
                num_experts_per_tok=4,
            ),
            vision_config=transformers.Qwen4MoeVisionConfig(depth=4, out_hidden_size=2048),
        )
        ed_cfg = Qwen4MoeConfig.from_dict(hf_cfg.to_dict())
        assert ed_cfg.text_config.layer_types == [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ]
        assert ed_cfg.text_config.mtp_layer_types == ["indexed_attention", "linear_attention"]
        assert ed_cfg.text_config.num_mtp_layers == 2
        assert ed_cfg.text_config.mtp_num_hidden_layers == 2
        assert ed_cfg.text_config.ple_layer_ids == [2]
        assert ed_cfg.text_config.number_of_conv_states == 3
        assert ed_cfg.vision_config.depth == 4
        assert ed_cfg.vision_config.out_hidden_size == 2048

        # EasyDeL -> HF via _fit_hf_config_dict (same helper ModelConverter.to_torch uses).
        exported_dict = ed_cfg.to_dict()
        _fit_hf_config_dict(transformers.Qwen4MoeConfig, exported_dict, _TORCH_STUB)
        hf_roundtrip = transformers.Qwen4MoeConfig.from_dict(exported_dict)
        assert hf_roundtrip.text_config.layer_types == ed_cfg.text_config.layer_types
        assert hf_roundtrip.text_config.mtp_layer_types == ["indexed_attention", "linear_attention"]
        assert hf_roundtrip.text_config.num_mtp_layers == 2
        assert hf_roundtrip.text_config.ple_layer_ids == [2]
        assert hf_roundtrip.text_config.num_experts == 64
        assert hf_roundtrip.text_config.num_experts_per_tok == 4
        assert hf_roundtrip.vision_config.depth == 4
        assert hf_roundtrip.vision_config.out_hidden_size == 2048

        # Standalone text config EasyDeL -> HF roundtrip.
        text_dict = ed_cfg.text_config.to_dict()
        _fit_hf_config_dict(transformers.Qwen4MoeTextConfig, text_dict, _TORCH_STUB)
        hf_text = transformers.Qwen4MoeTextConfig.from_dict(text_dict)
        assert hf_text.layer_types == ed_cfg.text_config.layer_types
        assert hf_text.mtp_layer_types == ["indexed_attention", "linear_attention"]


class TestQwen4MoeReferenceConfigSchema:
    """Full-scale Qwen4-MoE schema, derived helpers, BC aliases, and validation."""

    def test_reference_qwen4_moe_payload_and_derived_properties(self):
        cfg = _make_reference_config()
        tc = cfg.get_text_config()
        assert tc is cfg.text_config
        assert cfg.get_text_config(decoder=True) is cfg.text_config

        assert tc.max_position_embeddings == 1_048_576
        assert tc.num_hidden_layers == 40
        assert len(tc.layer_types) == 40
        assert sum(lt == "indexed_attention" for lt in tc.layer_types) == 10
        assert sum(lt == "linear_attention" for lt in tc.layer_types) == 30
        assert "full_attention" not in tc.layer_types

        assert tc.num_experts == 256
        assert tc.num_experts_per_tok == 8
        assert tc.ple_layer_ids == [2]
        assert tc.ple_layer_indices_0based == {1: 0}
        assert tc.number_of_conv_states == 3
        assert tc.split_ngram_parts == 128
        assert tc.make_ngram_vocab_size_divisible_by == 512
        assert tc.index_group_size == 4
        assert tc.qsa_enabled is True
        assert tc.rotary_dim == 64
        assert tc.linear_d_inner == 8192
        assert tc.linear_d_state == 128
        assert tc.resolved_output_gate_type == "sigmoid"
        assert tc.num_mtp_layers == 1
        assert tc.mtp_num_hidden_layers == 1
        assert tc.mtp_layer_types == ["indexed_attention"]
        assert cfg.vision_config.out_hidden_size == 2048
        assert cfg.vision_config.depth == 27

        mask_details = cfg.get_mask_details()
        assert mask_details == tc.get_mask_details()
        assert len(mask_details) == 40
        for idx in range(40):
            expected_full = (idx + 1) % 4 == 0
            assert tc.is_full_attention_layer(idx) is expected_full
            assert tc.is_moe_layer(idx) is True
            detail = mask_details[idx]
            assert detail.size == 1_048_576
            assert detail.mask_type == (AttnMaskType.FULL if expected_full else AttnMaskType.LINEAR)

        # mlp_only_layers toggles is_moe_layer per 0-based layer index.
        mixed = _make_small_text_config(mlp_only_layers=[0, 3])
        assert [mixed.is_moe_layer(i) for i in range(4)] == [False, True, True, False]

        # JSON dict roundtrip preserves normalized fields.
        reloaded = Qwen4MoeConfig.from_dict(cfg.to_dict())
        assert reloaded.text_config.layer_types == tc.layer_types
        assert reloaded.text_config.mtp_layer_types == ["indexed_attention"]
        assert reloaded.text_config.ple_layer_ids == [2]
        assert reloaded.vision_config.out_hidden_size == 2048

    def test_legacy_aliases_qsa_disablement_and_mtp_bc_sync(self):
        # Legacy checkpoint vision_config["model_type"] == "qwen4_moe" normalizes to "qwen4_moe_vision".
        legacy = Qwen4MoeConfig(
            vision_config={"model_type": "qwen4_moe", "depth": 2, "out_hidden_size": 64},
            text_config=_make_small_text_config().to_dict(),
            indexer_aux_loss_coef=0.125,
        )
        assert legacy.vision_config.model_type == "qwen4_moe_vision"
        assert legacy.text_config.indexer_aux_loss_coef == pytest.approx(0.125)

        # Both "full_attention" and "qwen_sparse_attention" normalize to "indexed_attention".
        aliased = _make_small_text_config(
            num_hidden_layers=3,
            ple_layer_ids=[],
            layer_types=["linear_attention", "full_attention", "qwen_sparse_attention"],
        )
        assert aliased.layer_types == ["linear_attention", "indexed_attention", "indexed_attention"]
        assert aliased.number_of_conv_states == 1

        # MTP BC sync across num_mtp_layers, mtp_num_hidden_layers, and mtp dict.
        from_legacy_count = _make_small_text_config(mtp_num_hidden_layers=2)
        assert from_legacy_count.num_mtp_layers == 2
        assert from_legacy_count.mtp_num_hidden_layers == 2
        assert from_legacy_count.mtp_layer_types == ["indexed_attention", "indexed_attention"]

        from_mtp_dict = _make_small_text_config(
            mtp={"num_hidden_layers": 2, "layer_types": ["full_attention", "linear_attention"]}
        )
        assert from_mtp_dict.num_mtp_layers == 2
        assert from_mtp_dict.mtp_num_hidden_layers == 2
        assert from_mtp_dict.mtp_layer_types == ["indexed_attention", "linear_attention"]

        disabled_mtp = _make_small_text_config(num_mtp_layers=None, mtp_num_hidden_layers=None, mtp=None)
        assert disabled_mtp.num_mtp_layers is None
        assert disabled_mtp.mtp_num_hidden_layers == 0
        assert disabled_mtp.mtp_layer_types is None

        # QSA disabled when all five indexer_* fields are None.
        no_qsa = _make_small_text_config(
            indexer_n_heads=None,
            indexer_kv_heads=None,
            indexer_head_dim=None,
            indexer_budget=None,
            indexer_compress_ratio=None,
        )
        assert no_qsa.qsa_enabled is False
        assert no_qsa.index_group_size is None

        # Bidirectional rope_theta / partial_rotary_factor reconciliation with rope_scaling alias.
        rope_cfg = _make_small_text_config(
            rope_parameters=None,
            rope_scaling={"type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 0.5},
        )
        assert rope_cfg.rope_theta == pytest.approx(500000.0)
        assert rope_cfg.partial_rotary_factor == pytest.approx(0.5)
        assert rope_cfg.rope_parameters["rope_theta"] == pytest.approx(500000.0)
        assert rope_cfg.rope_parameters["partial_rotary_factor"] == pytest.approx(0.5)

    def test_invalid_configs_raise_value_or_type_error(self):
        with pytest.raises(ValueError, match="full_attention_interval"):
            _make_small_text_config(full_attention_interval=0)
        with pytest.raises(ValueError, match="layer_types length"):
            _make_small_text_config(num_hidden_layers=4, layer_types=["linear_attention", "indexed_attention"])
        with pytest.raises(ValueError, match="unsupported types"):
            _make_small_text_config(num_hidden_layers=2, ple_layer_ids=[], layer_types=["linear_attention", "sliding"])
        with pytest.raises(ValueError, match="mtp_layer_types"):
            _make_small_text_config(num_mtp_layers=1, mtp_layer_types=["indexed_attention", "linear_attention"])
        with pytest.raises(ValueError, match="mtp_layer_types"):
            _make_small_text_config(num_mtp_layers=1, mtp_layer_types=["bogus_attention"])
        with pytest.raises(ValueError, match="exclusive"):
            _make_small_text_config(linear_attention_separate_proj=True, linear_attention_merged_split_proj=True)
        with pytest.raises(ValueError, match="output gate"):
            _make_small_text_config(output_gate_type="gelu")
        with pytest.raises(ValueError, match="hc_count"):
            _make_small_text_config(hc_count=1)
        with pytest.raises(ValueError, match="hc_lowrank"):
            _make_small_text_config(hc_lowrank=0)
        with pytest.raises(ValueError, match="num_experts must be > 0"):
            _make_small_text_config(num_experts=0)
        with pytest.raises(ValueError, match="num_experts_per_tok"):
            _make_small_text_config(num_experts=4, num_experts_per_tok=5)
        with pytest.raises(ValueError, match="moe_intermediate_size"):
            _make_small_text_config(moe_intermediate_size=0)
        with pytest.raises(ValueError, match="missing required fields"):
            _make_small_text_config(indexer_budget=None)
        with pytest.raises(ValueError, match="must be positive"):
            _make_small_text_config(indexer_n_heads=0)
        with pytest.raises(ValueError, match="indexer_kv_heads=1"):
            _make_small_text_config(indexer_kv_heads=2)
        with pytest.raises(ValueError, match="divisible"):
            _make_small_text_config(indexer_budget=5, indexer_compress_ratio=2)
        with pytest.raises(ValueError, match="rotary_dim"):
            _make_small_text_config(head_dim=32, indexer_head_dim=8)
        with pytest.raises(ValueError, match="ple_embed_dim"):
            _make_small_text_config(ple_embed_dim=63)
        with pytest.raises(ValueError, match="one-indexed"):
            _make_small_text_config(ple_layer_ids=[0])
        with pytest.raises(ValueError, match="linear_attention"):
            # Layer 2 (1-indexed) is index 1, which is indexed_attention for full_attention_interval=2.
            _make_small_text_config(ple_layer_ids=[2])
        with pytest.raises(ValueError, match="eos_token_id"):
            _make_small_text_config(ple_layer_ids=[1], eos_token_id=None)
        with pytest.raises(ValueError, match="ngram_sharding_axis"):
            _make_small_text_config(ngram_sharding_axis="pp")
        with pytest.raises(ValueError, match="indexer_aux_loss_coef"):
            _make_small_text_config(indexer_aux_loss_coef=-0.1)
        with pytest.raises(ValueError, match="mtp_loss_coef"):
            _make_small_text_config(mtp_loss_coef=-0.1)
        with pytest.raises(ValueError, match="num_mtp_layers"):
            _make_small_text_config(num_mtp_layers=-1)
        with pytest.raises(ValueError, match="mtp_num_hidden_layers"):
            _make_small_text_config(mtp_num_hidden_layers=-1)
        with pytest.raises(TypeError, match="mapping"):
            _make_small_text_config(mtp="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="indexer_aux_loss_coef"):
            Qwen4MoeConfig(text_config=_make_small_text_config(), indexer_aux_loss_coef=-1.0)


class TestRegistrationsAndExports:
    """Registry bindings, ``AutoEasyDeL*`` resolution, top-level exports, and HF non-clobber."""

    def test_auto_registries_and_top_level_exports(self, tmp_path: Path):
        # Config registry lookups.
        assert registry.get_config("qwen4_moe") is Qwen4MoeConfig
        assert registry.get_config("qwen4_moe_text") is Qwen4MoeTextConfig
        assert registry.get_config("qwen4_moe_vision") is Qwen4MoeVisionConfig

        # AutoEasyDeLConfig loads full-scale Qwen4-MoE config.json and binds architecture tasks.
        (tmp_path / "config.json").write_text(json.dumps(_REFERENCE_QWEN4_MOE_CONFIG_DICT), encoding="utf-8")
        loaded_cfg = ed.AutoEasyDeLConfig.from_pretrained(str(tmp_path), model_task=TaskType.IMAGE_TEXT_TO_TEXT)
        assert isinstance(loaded_cfg, Qwen4MoeConfig)
        assert loaded_cfg.text_config.num_hidden_layers == 40
        assert (
            ed.AutoEasyDeLConfig.bind_model_task(TaskType.AUTO_BIND, ["Qwen4MoeForConditionalGeneration"])
            == TaskType.IMAGE_TEXT_TO_TEXT
        )
        assert ed.AutoEasyDeLConfig.bind_model_task(TaskType.AUTO_BIND, ["Qwen4MoeForCausalLM"]) == TaskType.CAUSAL_LM

        # Task-module registry lookups (both "qwen4_moe" and "qwen4_moe_text" for CausalLM and Base).
        assert ed.get_modules_by_type("qwen4_moe", TaskType.CAUSAL_LM) == (Qwen4MoeTextConfig, Qwen4MoeForCausalLM)
        assert ed.get_modules_by_type("qwen4_moe_text", TaskType.CAUSAL_LM) == (Qwen4MoeTextConfig, Qwen4MoeForCausalLM)
        assert ed.get_modules_by_type("qwen4_moe", TaskType.IMAGE_TEXT_TO_TEXT) == (
            Qwen4MoeConfig,
            Qwen4MoeForConditionalGeneration,
        )
        assert ed.get_modules_by_type("qwen4_moe", TaskType.BASE_MODULE) == (Qwen4MoeConfig, Qwen4MoeModel)
        assert ed.get_modules_by_type("qwen4_moe_text", TaskType.BASE_MODULE) == (Qwen4MoeTextConfig, Qwen4MoeTextModel)
        assert ed.get_modules_by_type("qwen4_moe", TaskType.VISION_LM) == (Qwen4MoeConfig, Qwen4MoeModel)

        # AutoEasyDeLModel* factories resolve the exact registered classes under spx.eval_shape.
        small_text = _make_small_text_config(num_hidden_layers=2)
        small_vlm = Qwen4MoeConfig(
            text_config=small_text,
            vision_config=Qwen4MoeVisionConfig(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                out_hidden_size=64,
                num_position_embeddings=16,
                patch_size=4,
                temporal_patch_size=2,
                spatial_merge_size=2,
                sharding_axis_dims=(1, 1, 1, 1, 1, 1),
            ),
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        causal_from_text = spx.eval_shape(
            lambda: ed.AutoEasyDeLModelForCausalLM.from_config(small_text, rngs=spx.Rngs(0))
        )
        assert isinstance(causal_from_text, Qwen4MoeForCausalLM)
        causal_from_vlm = spx.eval_shape(lambda: ed.AutoEasyDeLModelForCausalLM.from_config(small_vlm, rngs=spx.Rngs(0)))
        assert isinstance(causal_from_vlm, Qwen4MoeForCausalLM)
        vlm = spx.eval_shape(lambda: ed.AutoEasyDeLModelForImageTextToText.from_config(small_vlm, rngs=spx.Rngs(0)))
        assert isinstance(vlm, Qwen4MoeForConditionalGeneration)
        base_vlm = spx.eval_shape(lambda: ed.AutoEasyDeLModel.from_config(small_vlm, rngs=spx.Rngs(0)))
        assert isinstance(base_vlm, Qwen4MoeModel)
        base_text = spx.eval_shape(lambda: ed.AutoEasyDeLModel.from_config(small_text, rngs=spx.Rngs(0)))
        assert isinstance(base_text, Qwen4MoeTextModel)

        # Top-level easydel.Qwen4Moe* exports match module definitions.
        expected_exports = {
            "Qwen4MoeConfig": Qwen4MoeConfig,
            "Qwen4MoeTextConfig": Qwen4MoeTextConfig,
            "Qwen4MoeVisionConfig": Qwen4MoeVisionConfig,
            "Qwen4MoeTextModel": Qwen4MoeTextModel,
            "Qwen4MoeForCausalLM": Qwen4MoeForCausalLM,
            "Qwen4MoeVisionModel": Qwen4MoeVisionModel,
            "Qwen4MoeModel": Qwen4MoeModel,
            "Qwen4MoeForConditionalGeneration": Qwen4MoeForConditionalGeneration,
            "Qwen4MoeMTPHead": Qwen4MoeMTPHead,
        }
        for name, target in expected_exports.items():
            assert getattr(ed, name) is target, f"easydel.{name} export mismatch"

    def test_import_does_not_clobber_transformers_auto_config(self):
        import easydel.modules.qwen4_moe  # noqa: F401

        assert type(transformers.AutoConfig.for_model("qwen4_moe")) is transformers.Qwen4MoeConfig
        assert type(transformers.AutoConfig.for_model("qwen4_moe_text")) is transformers.Qwen4MoeTextConfig
        assert type(transformers.AutoConfig.for_model("qwen4_moe_vision")) is transformers.Qwen4MoeVisionConfig


class TestArchitectureZeroRegressions:
    """Zero ``nemotron_h`` / ``ergo`` / ``qwen4_exp`` architecture regressions via ``spx.eval_shape``."""

    def test_no_custom_get_reform_param_override_on_any_model_class(self):
        for cls in (Qwen4MoeTextModel, Qwen4MoeForCausalLM, Qwen4MoeModel, Qwen4MoeForConditionalGeneration):
            assert cls._get_reform_param is EasyDeLBaseModule._get_reform_param, (
                f"{cls.__name__} must rely on standard submodule reform_param collection, not override _get_reform_param"
            )

    def test_shared_primitives_router_quant_safety_and_dense_fallback(self):
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            mlp_only_layers=[0],
            ple_layer_ids=[1],
            mtp_num_hidden_layers=1,
        )
        model = _eval_shape_model(Qwen4MoeForCausalLM, cfg)

        # Layer 0: dense fallback via mlp_only_layers + shared PLELayer.
        layer0 = model.model.layers[0]
        assert isinstance(layer0.mlp, GatedMLP)
        assert isinstance(layer0.ple, PLELayer)
        assert isinstance(layer0.ple.ple_embedding, NGramEmbed)

        # Layer 1 & MTP layer 0: standalone non-quantizable TopKRouter + fused GatedMoEExperts + shared GatedMLP.
        for moe in (model.model.layers[1].mlp, model.mtp.layers[0].mlp):
            assert isinstance(moe.gate, TopKRouter)
            assert not issubclass(type(moe.gate), ParallelLinear)
            assert not hasattr(moe.gate, "to_quantized")
            assert isinstance(moe.experts, GatedMoEExperts)
            assert moe.experts.fusion_mode == "fused"
            assert isinstance(moe.shared_expert, GatedMLP)

    def test_zero_eager_rope_table_at_1m_context(self, eval_shape_reference_models):
        text_model = eval_shape_reference_models["Qwen4MoeTextModel"]
        assert text_model.config.max_position_embeddings == 1_048_576
        assert text_model._runtime_frequencies() is None
        assert "frequencies" not in text_model.__dict__

    def test_fp32_param_patterns_and_bf16_lazy_init_dtypes(self, eval_shape_reference_models):
        assert "A_log" in QWEN4_MOE_FP32_PARAM_PATTERNS
        assert "dt_bias" in QWEN4_MOE_FP32_PARAM_PATTERNS
        for cls in (Qwen4MoeTextModel, Qwen4MoeForCausalLM, Qwen4MoeModel, Qwen4MoeForConditionalGeneration):
            assert "A_log" in cls.fp32_param_patterns
            assert "dt_bias" in cls.fp32_param_patterns

        causal = eval_shape_reference_models["Qwen4MoeForCausalLM"]
        params = _export_param_shapes_and_dtypes(causal)
        a_log_leaves = {k: dt for k, (_, dt) in params.items() if k.endswith(".linear_attn.A_log")}
        dt_bias_leaves = {k: dt for k, (_, dt) in params.items() if k.endswith(".linear_attn.dt_bias")}
        assert len(a_log_leaves) == 30
        assert len(dt_bias_leaves) == 30
        assert {jnp.dtype(dt) for dt in a_log_leaves.values()} == {jnp.dtype(jnp.float32)}
        assert {jnp.dtype(dt) for dt in dt_bias_leaves.values()} == {jnp.dtype(jnp.float32)}

        for key_path, (_, dtype) in params.items():
            key_tuple = tuple(key_path.split("."))
            if fp32_param_pattern_matches(key_tuple, QWEN4_MOE_FP32_PARAM_PATTERNS):
                assert jnp.dtype(dtype) == jnp.dtype(jnp.float32), f"Expected fp32 leaf at {key_path}, got {dtype}"
            else:
                assert jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16), f"Expected bf16 leaf at {key_path}, got {dtype}"

    def test_operations_cache_views_and_configs_and_mtp_exclusion(self):
        assert Qwen4MoeMTPHead.owns_operation_cache is True

        cfg = _make_small_text_config(
            num_hidden_layers=4,
            full_attention_interval=2,
            ple_layer_ids=[1],
            mtp_num_hidden_layers=1,
            attn_mechanism="ragged_page_attention_v3",
        )
        model = _eval_shape_model(Qwen4MoeForCausalLM, cfg)

        views = model.get_operations_cache_view()
        assert len(views) == 4  # MTP layer excluded
        assert views[0] is PLEOperationsLinearView
        assert views[1] is PagedQSACacheView
        assert views[2] is RecurrentCacheView
        assert views[3] is PagedQSACacheView

        cache_cfgs = model.init_operations_cache_config(batch_size=2, max_length=64, page_size=16)
        assert len(cache_cfgs) == 4
        assert getattr(cache_cfgs[0], "ple_enabled", False) is True
        assert cache_cfgs[0].ple_conv_dim == cfg.hidden_size * cfg.hc_count
        assert cache_cfgs[0].ple_conv_state_len == (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        assert cache_cfgs[0].ple_context_len == cfg.ngram_size - 1
        for qsa_idx in (1, 3):
            assert cache_cfgs[qsa_idx].qsa_indexer_head_dim == cfg.indexer_head_dim
            assert cache_cfgs[qsa_idx].qsa_indexer_compress_ratio == cfg.indexer_compress_ratio
        assert getattr(cache_cfgs[2], "ple_enabled", None) is None

        # With QSA disabled (all indexer_* None), attention layers use plain RaggedPagesCacheView.
        no_qsa_cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[],
            attn_mechanism="ragged_page_attention_v3",
            indexer_n_heads=None,
            indexer_kv_heads=None,
            indexer_head_dim=None,
            indexer_budget=None,
            indexer_compress_ratio=None,
        )
        no_qsa_model = _eval_shape_model(Qwen4MoeForCausalLM, no_qsa_cfg)
        no_qsa_views = no_qsa_model.get_operations_cache_view()
        assert no_qsa_views[0] is RecurrentCacheView
        assert no_qsa_views[1] is RaggedPagesCacheView

    def test_no_bespoke_base_cache_subclasses_in_modeling_ast(self):
        from easydel.caching._abstracts import BaseCache, BaseCacheView

        modeling_mod = ed.modules.qwen4_moe.modeling_qwen4_moe
        modeling_path = Path(modeling_mod.__file__)
        tree = ast.parse(modeling_path.read_text(encoding="utf-8"))
        cache_classes = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            cls_obj = getattr(modeling_mod, node.name, None)
            if isinstance(cls_obj, type) and issubclass(cls_obj, (BaseCache, BaseCacheView)):
                cache_classes.append(node.name)
        assert cache_classes == [], f"qwen4_moe must reuse easydel.caching.qsa views, found {cache_classes}"


class TestQwen4MoeReferenceCheckpointKeyAndShapeContract:
    """100% exact 1,466-tensor reference Qwen4-MoE checkpoint contract across all 4 models."""

    def test_exact_1466_tensors_key_and_shape_contract_all_four_models(self, eval_shape_reference_models):
        cfg = eval_shape_reference_models["config"]
        hf_shapes = _enumerate_reference_qwen4_moe_hf_shapes(cfg)

        # Verify exact 1,466-tensor inventory breakdown of the reference Qwen4-MoE checkpoint.
        assert len(hf_shapes) == 1466
        assert sum(k.endswith(".experts.gate_up_proj") for k in hf_shapes) == 41  # 40 decoder + 1 MTP
        assert sum(k.endswith(".experts.down_proj") for k in hf_shapes) == 41
        ple_buffers = {
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        }
        assert ple_buffers.issubset(hf_shapes)

        model_expectations = (
            ("Qwen4MoeForConditionalGeneration", QWEN4_MOE_VLM_KEY_RULES, 1400, 41, 3),
            ("Qwen4MoeModel", QWEN4_MOE_MODEL_KEY_RULES, 1371, 40, 3 + 1 + 31),
            ("Qwen4MoeForCausalLM", QWEN4_MOE_CAUSAL_LM_KEY_RULES, 1067, 41, 3 + 333),
            ("Qwen4MoeTextModel", QWEN4_MOE_TEXT_KEY_RULES, 1038, 40, 3 + 333 + 1 + 31),
        )
        for name, key_rules, expected_param_count, expected_moe_layers, expected_dropped_count in model_expectations:
            model = eval_shape_reference_models[name]
            assert type(model).checkpoint_key_rules is key_rules
            reform_param = model._get_reform_param()
            StateDictConverter.validate_reform_param_schema(reform_param)

            mapped_shapes, dropped, rule_hits = _propagate_hf_shapes_via_rules(hf_shapes, key_rules, reform_param)
            expected_shapes = {k: shape for k, (shape, _dt) in _export_param_shapes_and_dtypes(model).items()}

            assert ple_buffers.issubset(dropped), f"{name}: persistent PLE buffers must be dropped"
            assert len(dropped) == expected_dropped_count, (
                f"{name}: dropped count {len(dropped)} != {expected_dropped_count}"
            )
            assert rule_hits["fused_gate_up_3d"] == expected_moe_layers, f"{name}: 3D gate_up_proj rule hits"
            assert rule_hits["down_proj_3d"] == expected_moe_layers, f"{name}: 3D down_proj rule hits"

            missing = sorted(set(expected_shapes) - set(mapped_shapes))
            unexpected = sorted(set(mapped_shapes) - set(expected_shapes))
            assert missing == [], f"{name}: missing EasyDeL parameters: {missing[:10]}"
            assert unexpected == [], f"{name}: unexpected mapped parameters: {unexpected[:10]}"
            assert len(expected_shapes) == expected_param_count

            mismatched = [
                (k, mapped_shapes[k], expected_shapes[k])
                for k in sorted(expected_shapes)
                if mapped_shapes[k] != expected_shapes[k]
            ]
            assert mismatched == [], f"{name}: shape mismatches: {mismatched[:10]}"

    def test_ngram_embed_uneven_final_shard_shapes(self):
        # Pick split_ngram_parts=5 with make_ngram_vocab_size_divisible_by=16 so padded_vocab_size % 5 != 0.
        cfg = _make_small_text_config(
            ngram_vocab_size_base=100,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=5,
        )
        emb = spx.eval_shape(
            lambda: NGramEmbed(
                cfg,
                embedding_dim=cfg.ple_embed_dim,
                ple_layer_index=0,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
        )
        assert emb.padded_vocab_size % cfg.split_ngram_parts != 0
        assert emb.num_shards == cfg.split_ngram_parts
        assert sum(emb.shard_row_counts) == emb.padded_vocab_size
        assert emb.shard_row_counts[-1] < emb.shard_rows
        assert all(count == emb.shard_rows for count in emb.shard_row_counts[:-1])

        _, state = spx.export(emb)
        shard_shapes = {path: tuple(val.shape) for coll, path, val in state.items() if coll == "parameters"}
        assert len(shard_shapes) == emb.num_shards
        for i, expected_rows in enumerate(emb.shard_row_counts):
            assert shard_shapes[f"shards.{i}"] == (expected_rows, emb.head_dim)

        reform = emb.reform_param
        StateDictConverter.validate_reform_param_schema(reform)
        for i in range(emb.num_shards):
            assert f"ngram_embedding.shard_{i}.weight$" in reform
        flat_splits = reform["ngram_embedding.weight$"]["splits"]
        assert len(flat_splits) == emb.num_shards

    def test_auto_task_inference_preserves_multimodal_qwen4_models(self):
        from easydel.modules.auto.auto_configuration import IMAGE_TEXT_TO_TEXT_MODEL_TYPES, infer_task_from_config

        assert "qwen4_moe" in IMAGE_TEXT_TO_TEXT_MODEL_TYPES
        assert "qwen4_exp" in IMAGE_TEXT_TO_TEXT_MODEL_TYPES
        cfg = Qwen4MoeConfig(**_REFERENCE_QWEN4_MOE_CONFIG_DICT)
        assert infer_task_from_config(cfg, conditional_generation_task=TaskType.CAUSAL_LM) is TaskType.IMAGE_TEXT_TO_TEXT
        assert (
            infer_task_from_config({"model_type": "qwen4_moe"}, conditional_generation_task=TaskType.CAUSAL_LM)
            is TaskType.IMAGE_TEXT_TO_TEXT
        )

    def test_zero_xla_compiles_during_eval_shape_contract_checks(self):
        compile_events = frozenset(
            {"/jax/core/compile/backend_compile_duration", "/jax/compilation_cache/cache_retrieval_time_sec"}
        )
        observed: list[str] = []

        def _listener(event: str, duration_secs: float, **kwargs) -> None:
            del duration_secs, kwargs
            if event in compile_events:
                observed.append(event)

        jax.monitoring.register_event_duration_secs_listener(_listener)
        try:
            cfg = _make_small_text_config(
                num_hidden_layers=2,
                ple_layer_ids=[1],
                mtp_num_hidden_layers=1,
                attn_mechanism="ragged_page_attention_v3",
            )
            model = _eval_shape_model(Qwen4MoeForCausalLM, cfg)
            _ = _export_param_shapes_and_dtypes(model)
            _ = model._get_reform_param()
            _ = model.get_operations_cache_view()
            _ = model.init_operations_cache_config(batch_size=2, max_length=32, page_size=16)
        finally:
            jax.monitoring.unregister_event_duration_listener(_listener)

        assert observed == [], f"Contract checks triggered unexpected XLA compiles: {observed}"
