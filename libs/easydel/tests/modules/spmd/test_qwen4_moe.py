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

"""Accelerator (TPU/GPU) numerical parity, cache, packing, sharding, eSurge, and MPMD tests for ``qwen4_moe``."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
import transformers
from easydel.caching import (
    HybridCache,
    RaggedPagesCacheConfig,
    RaggedPagesMetadata,
)
from easydel.caching.qsa import (
    PagedQSACacheView,
    PLELinearCacheView,
    PLEOperationsLinearView,
    QSACacheView,
    QSAHybridCache,
)
from easydel.layers.layouts import retp_fused_state
from easydel.modules.qwen4_moe import (
    QWEN4_MOE_FP32_PARAM_PATTERNS,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from easydel.utils.inference_mode import set_inference_mode
from easydel.utils.parameters_transformation import _fit_hf_config_dict, fp32_param_pattern_matches
from ejkernel.types import MaskInfo
from spectrax import common_types


def _make_small_text_config(**overrides) -> Qwen4MoeTextConfig:
    """Compact 4-layer hybrid GDN/QSA + PLE + MHC + MoE config tuned for strict fp32 parity."""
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
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=200,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        output_gate_type="sigmoid",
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
        kvdtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    kwargs.update(overrides)
    cfg = Qwen4MoeTextConfig(**kwargs)
    cfg.moe_force_xla_gmm = True
    return cfg


def _make_small_vlm_config(text_config: Qwen4MoeTextConfig | None = None, **overrides) -> Qwen4MoeConfig:
    """Compact multimodal Qwen4-MoE config pairing a 2-block ViT with the hybrid text decoder."""
    tc = _make_small_text_config() if text_config is None else text_config
    vc = Qwen4MoeVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=tc.hidden_size,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
        sharding_axis_dims=tc.sharding_axis_dims,
    )
    cfg = Qwen4MoeConfig(
        text_config=tc,
        vision_config=vc,
        image_token_id=tc.vocab_size - 4,
        video_token_id=tc.vocab_size - 3,
        vision_start_token_id=tc.vocab_size - 2,
        vision_end_token_id=tc.vocab_size - 1,
        tie_word_embeddings=False,
        sharding_axis_dims=tc.sharding_axis_dims,
        **overrides,
    )
    cfg.moe_force_xla_gmm = True
    return cfg


def _to_hf_config(ed_cfg, hf_cls, torch_mod):
    """Convert an EasyDeL config into a strict ``transformers>=5.26`` config with eager/batched_mm."""
    cfg_dict = ed_cfg.to_dict()
    _fit_hf_config_dict(hf_cls, cfg_dict, torch_mod)
    hf_cfg = hf_cls.from_dict(cfg_dict)
    for sub in (hf_cfg, getattr(hf_cfg, "text_config", None), getattr(hf_cfg, "vision_config", None)):
        if sub is None:
            continue
        sub._attn_implementation = "eager"
        if hasattr(sub, "num_experts"):
            sub._experts_implementation = "batched_mm"
    return hf_cfg


def _perturb_zero_init_hf_weights(hf_model, torch_mod, seed: int = 13) -> None:
    """Populate zero-initialized PLE conv and zero-centred RMSNorm weights so parity exercises them."""
    gen = torch_mod.Generator().manual_seed(seed)
    with torch_mod.no_grad():
        for name, param in hf_model.named_parameters():
            if name.endswith("ple.conv1d.weight") or name.endswith(
                (
                    "q_norm.weight",
                    "k_norm.weight",
                    "hc_norm.weight",
                    "norm_key.weight",
                    "norm_query.weight",
                    "norm_conv.weight",
                )
            ):
                param.normal_(mean=0.0, std=0.05, generator=gen)


def _enable_nonzero_ple_conv(model, value: float = 0.125) -> None:
    """Populate zero-initialized PLE depthwise conv kernels so cache/packing leaks show up in logits."""
    text_model = getattr(model, "model", model)
    if hasattr(text_model, "language_model"):
        text_model = text_model.language_model
    for layer in text_model.layers:
        if layer.ple is not None:
            layer.ple.conv1d.value = jnp.full_like(layer.ple.conv1d.value, value)


def _make_vlm_batch(vlm_cfg: Qwen4MoeConfig, *, batch_size: int = 2, seed: int = 7):
    """Build deterministic VLM inputs with ``mm_token_type_ids`` and a 1x4x4 image grid per row."""
    rng = np.random.default_rng(seed)
    vc = vlm_cfg.vision_config
    grid_h, grid_w = 4, 4
    merged_tokens = (grid_h // vc.spatial_merge_size) * (grid_w // vc.spatial_merge_size)
    patch_features = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size
    text_low, text_high = 3, vlm_cfg.image_token_id - 1

    rows = []
    mm_rows = []
    for _ in range(batch_size):
        prefix = rng.integers(text_low, text_high, size=(3,), dtype=np.int32)
        suffix = rng.integers(text_low, text_high, size=(5,), dtype=np.int32)
        row = np.concatenate(
            [
                prefix,
                np.array([vlm_cfg.vision_start_token_id], dtype=np.int32),
                np.full((merged_tokens,), vlm_cfg.image_token_id, dtype=np.int32),
                np.array([vlm_cfg.vision_end_token_id], dtype=np.int32),
                suffix,
            ]
        )
        mm_row = np.zeros_like(row)
        mm_row[row == vlm_cfg.image_token_id] = 1
        rows.append(row)
        mm_rows.append(mm_row)

    input_ids = np.stack(rows, axis=0)
    mm_token_type_ids = np.stack(mm_rows, axis=0)
    attention_mask = np.ones_like(input_ids, dtype=np.int32)
    image_grid_thw = np.tile(np.array([[1, grid_h, grid_w]], dtype=np.int64), (batch_size, 1))
    pixel_values = rng.normal(0.0, 0.25, size=(batch_size * grid_h * grid_w, patch_features)).astype(np.float32)
    return input_ids, attention_mask, pixel_values, image_grid_thw, mm_token_type_ids


def _build_synthetic_qwen4_torch_sd(
    config: Qwen4MoeTextConfig,
    torch_mod,
    *,
    expert_layout: str,
    ple_layout: str,
    vlm_prefix: bool = False,
    seed: int = 101,
) -> dict:
    """Build deterministic asymmetric synthetic HF checkpoints for Qwen4-MoE conversion tests."""
    gen = torch_mod.Generator().manual_seed(seed)

    def _asym(*shape: int):
        t = torch_mod.empty(shape, dtype=torch_mod.float32).normal_(0.0, 0.05, generator=gen)
        if len(shape) >= 2:
            ramp = torch_mod.linspace(0.0, 0.03, shape[-2], dtype=torch_mod.float32).unsqueeze(-1)
            t = t + ramp
        return t

    h = config.hidden_size
    hc = config.hc_count
    hc_h = hc * h
    hc_lr = config.hc_lowrank
    v = config.vocab_size
    n_exp = config.num_experts
    moe_i = config.moe_intermediate_size
    sh_i = config.shared_expert_intermediate_size
    q_dim = config.num_attention_heads * config.head_dim * (2 if config.attn_output_gate else 1)
    kv_dim = config.num_key_value_heads * config.head_dim
    o_in = config.num_attention_heads * config.head_dim
    idx_qk_out = (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim
    lin_key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    lin_val_dim = config.linear_num_value_heads * config.linear_value_head_dim
    lin_conv_dim = 2 * lin_key_dim + lin_val_dim

    base_prefix = "model.language_model" if vlm_prefix else "model"
    sd: dict = {
        f"{base_prefix}.embed_tokens.weight": _asym(v, h),
        "lm_head.weight": _asym(v, h),
        f"{base_prefix}.hyper_connection_mixer.hc_norm.weight": _asym(hc_h),
        f"{base_prefix}.hyper_connection_mixer.input_mix_weight_down.weight": _asym(hc_lr, hc_h),
        f"{base_prefix}.hyper_connection_mixer.input_mix_weight_up.weight": _asym(hc_h, hc_lr),
    }

    def _populate_block(prefix: str, is_full_attn: bool) -> None:
        for conn in ("attn_hyper_connection", "mlp_hyper_connection"):
            sd[f"{prefix}.{conn}.hc_norm.weight"] = _asym(hc_h)
            sd[f"{prefix}.{conn}.input_mix_weight_down.weight"] = _asym(hc_lr, hc_h)
            sd[f"{prefix}.{conn}.input_mix_weight_up.weight"] = _asym(hc_h, hc_lr)
            sd[f"{prefix}.{conn}.block_inject_weight.weight"] = _asym(hc, hc_h)

        if is_full_attn:
            sd[f"{prefix}.self_attn.q_proj.weight"] = _asym(q_dim, h)
            sd[f"{prefix}.self_attn.k_proj.weight"] = _asym(kv_dim, h)
            sd[f"{prefix}.self_attn.v_proj.weight"] = _asym(kv_dim, h)
            sd[f"{prefix}.self_attn.o_proj.weight"] = _asym(h, o_in)
            sd[f"{prefix}.self_attn.q_norm.weight"] = _asym(config.head_dim)
            sd[f"{prefix}.self_attn.k_norm.weight"] = _asym(config.head_dim)
            sd[f"{prefix}.self_attn.indexer.index_qk_proj.weight"] = _asym(idx_qk_out, h)
            sd[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = _asym(config.indexer_head_dim)
            sd[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = _asym(config.indexer_head_dim)
        else:
            sd[f"{prefix}.linear_attn.in_proj_qkv.weight"] = _asym(lin_conv_dim, h)
            sd[f"{prefix}.linear_attn.in_proj_z.weight"] = _asym(lin_val_dim, h)
            sd[f"{prefix}.linear_attn.in_proj_b.weight"] = _asym(config.linear_num_value_heads, h)
            sd[f"{prefix}.linear_attn.in_proj_a.weight"] = _asym(config.linear_num_value_heads, h)
            sd[f"{prefix}.linear_attn.conv1d.weight"] = _asym(lin_conv_dim, 1, config.linear_conv_kernel_dim)
            sd[f"{prefix}.linear_attn.A_log"] = _asym(config.linear_num_value_heads)
            sd[f"{prefix}.linear_attn.dt_bias"] = _asym(config.linear_num_value_heads)
            sd[f"{prefix}.linear_attn.norm.weight"] = _asym(config.linear_value_head_dim)
            sd[f"{prefix}.linear_attn.out_proj.weight"] = _asym(h, lin_val_dim)

        sd[f"{prefix}.mlp.gate.weight"] = _asym(n_exp, h)
        # Generate canonical per-expert weights first so 3-D and 2-D layouts hold identical values.
        gate_list = [_asym(moe_i, h) for _ in range(n_exp)]
        up_list = [_asym(moe_i, h) for _ in range(n_exp)]
        down_list = [_asym(h, moe_i) for _ in range(n_exp)]
        if expert_layout == "3d_prefused":
            sd[f"{prefix}.mlp.experts.gate_up_proj"] = torch_mod.stack(
                [torch_mod.cat([g, u], dim=0) for g, u in zip(gate_list, up_list, strict=True)], dim=0
            )
            sd[f"{prefix}.mlp.experts.down_proj"] = torch_mod.stack(down_list, dim=0)
        elif expert_layout == "2d_per_expert":
            for e in range(n_exp):
                sd[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = gate_list[e]
                sd[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = up_list[e]
                sd[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = down_list[e]
        else:
            raise ValueError(f"Unknown expert_layout={expert_layout!r}")

        sd[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = _asym(sh_i, h)
        sd[f"{prefix}.mlp.shared_expert.up_proj.weight"] = _asym(sh_i, h)
        sd[f"{prefix}.mlp.shared_expert.down_proj.weight"] = _asym(h, sh_i)
        sd[f"{prefix}.mlp.shared_expert_gate.weight"] = _asym(1, h)

    for idx in range(config.num_hidden_layers):
        _populate_block(f"{base_prefix}.layers.{idx}", config.is_full_attention_layer(idx))

    if config.ple_layer_ids:
        from easydel.layers.embeddings import NGramEmbed

        ple_model = spx.eval_shape(
            lambda: NGramEmbed(
                config,
                embedding_dim=config.ple_embed_dim,
                ple_layer_index=0,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                rngs=spx.Rngs(0),
            )
        )
        ple_layer_0based = config.ple_layer_ids[0] - 1
        pp = f"{base_prefix}.layers.{ple_layer_0based}.ple"
        sd[f"{pp}.key_proj.weight"] = _asym(hc_h, config.ple_embed_dim)
        sd[f"{pp}.value_proj.weight"] = _asym(h, config.ple_embed_dim)
        sd[f"{pp}.norm_key.weight"] = _asym(hc_h)
        sd[f"{pp}.norm_query.weight"] = _asym(hc_h)
        sd[f"{pp}.norm_conv.weight"] = _asym(hc_h)
        sd[f"{pp}.conv1d.weight"] = _asym(hc_h, 1, config.ple_conv_kernel_size)

        flat_table = _asym(ple_model.padded_vocab_size, ple_model.head_dim)
        if ple_layout == "sharded":
            for i, (start, count) in enumerate(zip(ple_model.shard_offsets, ple_model.shard_row_counts, strict=True)):
                sd[f"{pp}.ple_embedding.ngram_embedding.shard_{i}.weight"] = flat_table[start : start + count].clone()
        elif ple_layout == "flat":
            sd[f"{pp}.ple_embedding.ngram_embedding.weight"] = flat_table
        else:
            raise ValueError(f"Unknown ple_layout={ple_layout!r}")

        # Always include the 3 persistent HF PLE buffers to verify they are cleanly dropped.
        sd[f"{pp}.ple_embedding.layer_multipliers"] = torch_mod.tensor(ple_model.layer_multipliers, dtype=torch_mod.long)
        sd[f"{pp}.ple_embedding.ngram_heads_offsets"] = torch_mod.tensor(
            ple_model.head_offsets.astype(np.int64), dtype=torch_mod.long
        )
        sd[f"{pp}.ple_embedding.ngram_heads_vocab_sizes"] = torch_mod.tensor(
            ple_model.head_vocab_sizes.astype(np.int64), dtype=torch_mod.long
        )

    if config.mtp_num_hidden_layers:
        sd["mtp.fc_embedding.weight"] = _asym(h, h)
        sd["mtp.fc_hidden.weight"] = _asym(h, h)
        sd["mtp.pre_fc_norm_embedding.weight"] = _asym(h)
        sd["mtp.pre_fc_norm_hidden.weight"] = _asym(hc_h)
        sd["mtp.hyper_connection_mixer.hc_norm.weight"] = _asym(hc_h)
        sd["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _asym(hc_lr, hc_h)
        sd["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _asym(hc_h, hc_lr)
        for mi, lt in enumerate(config.mtp_layer_types or ["indexed_attention"] * config.mtp_num_hidden_layers):
            _populate_block(f"mtp.layers.{mi}", lt == "indexed_attention")

    if vlm_prefix:
        # Extra vision weights that Qwen4MoeForCausalLM must drop cleanly.
        sd["model.visual.pos_embed.weight"] = _asym(16, 32)
        sd["model.visual.merger.linear_fc2.bias"] = _asym(h)

    return sd


def _walk_jaxpr_shapes(jaxpr) -> list[tuple[str, tuple[int, ...], jnp.dtype]]:
    """Collect ``(primitive_name, shape, dtype)`` for every equation output in ``jaxpr`` recursively."""
    out: list[tuple[str, tuple[int, ...], jnp.dtype]] = []
    for eqn in jaxpr.eqns:
        for var in eqn.outvars:
            aval = var.aval
            if hasattr(aval, "shape"):
                out.append((eqn.primitive.name, tuple(int(d) for d in aval.shape), jnp.dtype(aval.dtype)))
        for val in eqn.params.values():
            if hasattr(val, "jaxpr"):
                out.extend(_walk_jaxpr_shapes(val.jaxpr))
            elif hasattr(val, "eqns"):
                out.extend(_walk_jaxpr_shapes(val))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "jaxpr"):
                        out.extend(_walk_jaxpr_shapes(item.jaxpr))
                    elif hasattr(item, "eqns"):
                        out.extend(_walk_jaxpr_shapes(item))
    return out


class TestQwen4MoeHFParity:
    """Live HuggingFace ``transformers==5.26.0`` numerical parity tests."""

    def test_causal_lm_hf_parity_with_qsa_gdn_ple_moe(self):
        torch = pytest.importorskip("torch")

        config = _make_small_text_config(num_hidden_layers=4, full_attention_interval=2, ple_layer_ids=[1])
        hf_cfg = _to_hf_config(config, transformers.Qwen4MoeTextConfig, torch)
        torch.manual_seed(42)
        hf_model = transformers.Qwen4MoeForCausalLM(hf_cfg).eval().float()
        _perturb_zero_init_hf_weights(hf_model, torch, seed=13)
        hf_sd = hf_model.state_dict()

        with config.mesh:
            ed_model = Qwen4MoeForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            converted = ed_model.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            _, lazy_state = spx.export(ed_model)
            expected_keys = {path for coll, path, _ in lazy_state.items() if coll == "parameters"}
            converted_keys = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(converted)}
            assert converted_keys == expected_keys, (
                f"Key mismatch: missing={sorted(expected_keys - converted_keys)}, "
                f"unexpected={sorted(converted_keys - expected_keys)}"
            )
            ed_model = ed.traversals.merge_model_and_tree(ed_model, tree=converted)
            ed_model.eval()
            ed_model = ed_model.shard_model()

            # Verify bf16 load preserves fp32 A_log / dt_bias leaves (TPU v5p jnp.dtype set wrap).
            bf16_model = Qwen4MoeForCausalLM.lazy_init(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
            bf16_tree = bf16_model.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            bf16_flat = ed.traversals.flatten_dict(bf16_tree)
            pinned_dtypes = {
                jnp.dtype(v.dtype)
                for k, v in bf16_flat.items()
                if fp32_param_pattern_matches(k, QWEN4_MOE_FP32_PARAM_PATTERNS)
            }
            other_dtypes = {
                jnp.dtype(v.dtype)
                for k, v in bf16_flat.items()
                if not fp32_param_pattern_matches(k, QWEN4_MOE_FP32_PARAM_PATTERNS)
            }
            assert pinned_dtypes == {jnp.dtype(jnp.float32)}
            assert other_dtypes == {jnp.dtype(jnp.bfloat16)}

            # seq_len=12 > indexer_budget=4 so QSA sparse block top-k selection is active.
            rng = np.random.default_rng(7)
            input_ids_np = rng.integers(3, config.vocab_size, size=(2, 12), dtype=np.int32)
            with torch.no_grad():
                hf_out = hf_model(
                    input_ids=torch.from_numpy(input_ids_np).long(),
                    use_cache=False,
                )
                hf_logits = hf_out.logits.cpu().numpy()

            ed_out = ed_model(input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32))
            ed_logits = np.asarray(ed_out.logits, dtype=np.float32)

        assert ed_logits.shape == hf_logits.shape == (2, 12, config.vocab_size)
        assert np.all(np.isfinite(ed_logits))
        np.testing.assert_allclose(ed_logits, hf_logits, atol=2e-2, rtol=2e-2)

    def test_conditional_generation_vlm_hf_parity_with_mm_token_type_ids(self):
        torch = pytest.importorskip("torch")

        text_cfg = _make_small_text_config(num_hidden_layers=2, full_attention_interval=2, ple_layer_ids=[1])
        vlm_cfg = _make_small_vlm_config(text_cfg)
        hf_cfg = _to_hf_config(vlm_cfg, transformers.Qwen4MoeConfig, torch)
        torch.manual_seed(99)
        hf_model = transformers.Qwen4MoeForConditionalGeneration(hf_cfg).eval().float()
        _perturb_zero_init_hf_weights(hf_model, torch, seed=29)
        hf_sd = hf_model.state_dict()

        input_ids_np, attn_mask_np, pixel_values_np, image_grid_np, mm_types_np = _make_vlm_batch(
            vlm_cfg, batch_size=2, seed=11
        )

        with vlm_cfg.mesh:
            ed_model = Qwen4MoeForConditionalGeneration.lazy_init(
                config=vlm_cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            converted = ed_model.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            _, lazy_state = spx.export(ed_model)
            expected_keys = {path for coll, path, _ in lazy_state.items() if coll == "parameters"}
            converted_keys = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(converted)}
            assert converted_keys == expected_keys
            ed_model = ed.traversals.merge_model_and_tree(ed_model, tree=converted)
            ed_model.eval()
            ed_model = ed_model.shard_model()

            # Verify mRoPE position_ids and rope_deltas parity directly against HF.
            ed_pos, ed_deltas = ed_model.model.get_rope_index(
                input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32),
                image_grid_thw=image_grid_np,
                attention_mask=jnp.asarray(attn_mask_np, dtype=jnp.int32),
                mm_token_type_ids=jnp.asarray(mm_types_np, dtype=jnp.int32),
            )
            with torch.no_grad():
                hf_pos, hf_deltas = hf_model.model.get_rope_index(
                    input_ids=torch.from_numpy(input_ids_np).long(),
                    mm_token_type_ids=torch.from_numpy(mm_types_np).long(),
                    image_grid_thw=torch.from_numpy(image_grid_np).long(),
                    attention_mask=torch.from_numpy(attn_mask_np).long(),
                )
                hf_logits = (
                    hf_model(
                        input_ids=torch.from_numpy(input_ids_np).long(),
                        attention_mask=torch.from_numpy(attn_mask_np).long(),
                        pixel_values=torch.from_numpy(pixel_values_np),
                        image_grid_thw=torch.from_numpy(image_grid_np).long(),
                        mm_token_type_ids=torch.from_numpy(mm_types_np).long(),
                        use_cache=False,
                    )
                    .logits.cpu()
                    .numpy()
                )

            np.testing.assert_array_equal(np.asarray(ed_pos), hf_pos.cpu().numpy())
            np.testing.assert_array_equal(np.asarray(ed_deltas), hf_deltas.cpu().numpy())

            ed_out = ed_model(
                input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32),
                attention_mask=jnp.asarray(attn_mask_np, dtype=jnp.bool_),
                pixel_values=jnp.asarray(pixel_values_np, dtype=jnp.float32),
                image_grid_thw=image_grid_np,
                mm_token_type_ids=jnp.asarray(mm_types_np, dtype=jnp.int32),
            )
            ed_logits = np.asarray(ed_out.logits, dtype=np.float32)

        assert ed_logits.shape == hf_logits.shape
        assert np.all(np.isfinite(ed_logits))
        np.testing.assert_allclose(ed_logits, hf_logits, atol=2e-2, rtol=2e-2)


class TestQwen4MoeCacheAndMTP:
    """``QSAHybridCache`` prefill + decode parity across GDN, QSA, PLE, MHC, MoE, MTP, and Vision."""

    def test_qsa_hybrid_cache_views_fp32_recurrent_and_reset(self):
        cfg = _make_small_text_config(
            num_hidden_layers=4,
            full_attention_interval=2,
            ple_layer_ids=[1],
            mamba_ssm_dtype="float32",
        )
        with cfg.mesh:
            model = Qwen4MoeForCausalLM(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(3))
            cache = model.init_cache(batch_size=2, max_length=20)

        assert isinstance(cache, QSAHybridCache)
        assert len(cache.views) == 4
        assert isinstance(cache.views[0], PLELinearCacheView)
        assert isinstance(cache.views[1], QSACacheView)
        assert isinstance(cache.views[2], PLELinearCacheView)
        assert isinstance(cache.views[3], QSACacheView)

        # Layer 0 has PLE state; layer 2 is non-PLE linear attention; both recurrent states stay fp32.
        assert cache.views[0].ple_conv_state is not None
        assert cache.views[0].ple_token_context.shape == (2, cfg.ngram_size - 1)
        assert cache.views[0].ple_segment_context.shape == (2, cfg.ngram_size - 1)
        assert cache.views[2].ple_conv_state is None
        assert jnp.dtype(cache.views[0].recurrent_state.dtype) == jnp.dtype(jnp.float32)
        assert jnp.dtype(cache.views[2].recurrent_state.dtype) == jnp.dtype(jnp.float32)
        assert cache.views[1].indexer_key.shape == (2, 20, cfg.indexer_head_dim)
        assert cache.views[1].mrope_positions.shape == (2, 3, 20)

        reset = cache.reset()
        assert [type(v) for v in reset.views] == [type(v) for v in cache.views]
        assert np.all(np.asarray(reset.views[0].ple_segment_context) == -1)

    def test_qsa_only_prefill_and_decode_exact_parity(self):
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=1,
            ple_layer_ids=[],
            indexer_budget=4,
            indexer_compress_ratio=2,
        )
        batch_size, seq_len, prefill_len = 2, 14, 10
        rng = np.random.default_rng(19)
        tokens = jnp.asarray(rng.integers(3, cfg.vocab_size, size=(batch_size, seq_len)), dtype=jnp.int32)

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(5),
            )
            model.eval()
            full_logits = np.asarray(model(input_ids=tokens).logits, dtype=np.float32)

            cache = model.init_cache(batch_size=batch_size, max_length=seq_len + 4)
            prefill_out = model(input_ids=tokens[:, :prefill_len], past_key_values=cache)
            np.testing.assert_allclose(
                np.asarray(prefill_out.logits, dtype=np.float32),
                full_logits[:, :prefill_len, :],
                atol=1e-4,
                rtol=1e-4,
            )

            cache = prefill_out.past_key_values
            for step in range(prefill_len, seq_len):
                step_out = model(
                    input_ids=tokens[:, step : step + 1],
                    position_ids=jnp.full((batch_size, 1), step, dtype=jnp.int32),
                    past_key_values=cache,
                )
                cache = step_out.past_key_values
                np.testing.assert_allclose(
                    np.asarray(step_out.logits[:, 0, :], dtype=np.float32),
                    full_logits[:, step, :],
                    atol=1e-4,
                    rtol=1e-4,
                )

    def test_full_hybrid_gdn_qsa_ple_mhc_moe_prefill_and_decode_parity(self):
        cfg = _make_small_text_config(
            num_hidden_layers=4,
            full_attention_interval=2,
            ple_layer_ids=[1],
            mlp_only_layers=[2],
        )
        batch_size, seq_len, prefill_len = 2, 14, 10
        rng = np.random.default_rng(23)
        tokens = jnp.asarray(rng.integers(3, cfg.vocab_size, size=(batch_size, seq_len)), dtype=jnp.int32)

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(7),
            )
            _enable_nonzero_ple_conv(model, 0.125)
            model.eval()

            full_out = model(input_ids=tokens, output_router_logits=True)
            full_logits = np.asarray(full_out.logits, dtype=np.float32)
            assert len(full_out.router_logits) == 3  # layer 2 is dense GatedMLP via mlp_only_layers

            cache = model.init_cache(batch_size=batch_size, max_length=seq_len + 4)
            prefill_out = model(input_ids=tokens[:, :prefill_len], past_key_values=cache)
            np.testing.assert_allclose(
                np.asarray(prefill_out.logits, dtype=np.float32),
                full_logits[:, :prefill_len, :],
                atol=1e-4,
                rtol=1e-4,
            )

            cache = prefill_out.past_key_values
            for step in range(prefill_len, seq_len):
                step_out = model(
                    input_ids=tokens[:, step : step + 1],
                    position_ids=jnp.full((batch_size, 1), step, dtype=jnp.int32),
                    past_key_values=cache,
                )
                cache = step_out.past_key_values
                # GDN recurrent vs chunked scan tolerance matches upstream qwen3_next / qwen4_exp.
                np.testing.assert_allclose(
                    np.asarray(step_out.logits[:, 0, :], dtype=np.float32),
                    full_logits[:, step, :],
                    atol=5e-2,
                    rtol=5e-2,
                )

    def test_mtp_head_indexed_and_linear_cache_and_chunked_loss_parity(self):
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            num_mtp_layers=2,
            mtp_layer_types=["indexed_attention", "linear_attention"],
            mtp_loss_coef=0.3,
        )
        rng = np.random.default_rng(31)
        tokens = jnp.asarray(rng.integers(3, cfg.vocab_size, size=(2, 8)), dtype=jnp.int32)
        labels = tokens.at[:, :2].set(-100)

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(11),
            )
            model.eval()

            # Training forward: full logits vs chunked apply_lm_head=False MTP loss parity.
            full_train = model(input_ids=tokens, labels=labels, apply_lm_head=True, mode=common_types.MODE_TRAIN)
            chunked_train = model(input_ids=tokens, labels=labels, apply_lm_head=False, mode=common_types.MODE_TRAIN)
            assert full_train.mtp_logits is not None and full_train.mtp_logits.shape == (2, 8, cfg.vocab_size)
            assert chunked_train.logits is None and chunked_train.mtp_logits is None
            assert full_train.mtp_loss is not None and bool(jnp.isfinite(full_train.mtp_loss))
            np.testing.assert_allclose(float(chunked_train.mtp_loss), float(full_train.mtp_loss), atol=1e-4, rtol=1e-4)

            # MTP local hybrid cache (QSACacheView + PLELinearCacheView) prefill + decode reuse.
            mtp_cache = model.mtp.init_cache(batch_size=2, max_length=16)
            assert isinstance(mtp_cache, QSAHybridCache)
            assert isinstance(mtp_cache.views[0], QSACacheView)
            assert isinstance(mtp_cache.views[1], PLELinearCacheView)

            base_out = model.model(input_ids=tokens)
            next_ids = jnp.roll(tokens, -1, axis=-1)
            prefill = model.compute_mtp_outputs(
                last_stream_state=base_out.last_stream_state[:, :6],
                next_token_ids=next_ids[:, :6],
                position_ids=jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[None, None, :], (3, 2, 6)),
                mode=common_types.MODE_PREFILL,
                past_key_values=mtp_cache,
            )
            decode = model.compute_mtp_outputs(
                last_stream_state=base_out.last_stream_state[:, 6:7],
                next_token_ids=next_ids[:, 6:7],
                position_ids=jnp.full((3, 2, 1), 6, dtype=jnp.int32),
                mode=common_types.MODE_DECODE,
                past_key_values=prefill.past_key_values,
            )
            assert bool(jnp.isfinite(decode.last_hidden_state).all())
            assert int(decode.past_key_values.views[0].indexes[0]) == 7

    def test_vlm_multimodal_prefill_and_decode_with_mm_token_type_ids(self):
        text_cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            num_mtp_layers=1,
        )
        vlm_cfg = _make_small_vlm_config(text_cfg)
        input_ids_np, attn_mask_np, pixel_values_np, image_grid_np, mm_types_np = _make_vlm_batch(
            vlm_cfg, batch_size=2, seed=37
        )
        prompt_len = input_ids_np.shape[1]
        next_tok = np.array([[15], [27]], dtype=np.int32)
        full_ids = np.concatenate([input_ids_np, next_tok], axis=1)
        full_mm = np.concatenate([mm_types_np, np.zeros_like(next_tok)], axis=1)
        full_mask = np.ones_like(full_ids, dtype=np.int32)

        with vlm_cfg.mesh:
            model = Qwen4MoeForConditionalGeneration(
                config=vlm_cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(17),
            )
            _enable_nonzero_ple_conv(model, 0.125)
            model.eval()

            full_out = model(
                input_ids=jnp.asarray(full_ids, dtype=jnp.int32),
                attention_mask=jnp.asarray(full_mask, dtype=jnp.bool_),
                pixel_values=jnp.asarray(pixel_values_np, dtype=jnp.float32),
                image_grid_thw=image_grid_np,
                mm_token_type_ids=jnp.asarray(full_mm, dtype=jnp.int32),
            )
            cache = model.init_cache(batch_size=2, max_length=prompt_len + 4)
            prefill_out = model(
                input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32),
                attention_mask=jnp.asarray(attn_mask_np, dtype=jnp.bool_),
                pixel_values=jnp.asarray(pixel_values_np, dtype=jnp.float32),
                image_grid_thw=image_grid_np,
                mm_token_type_ids=jnp.asarray(mm_types_np, dtype=jnp.int32),
                past_key_values=cache,
            )
            assert prefill_out.rope_deltas is not None
            np.testing.assert_allclose(
                np.asarray(prefill_out.logits, dtype=np.float32),
                np.asarray(full_out.logits[:, :prompt_len, :], dtype=np.float32),
                atol=1e-4,
                rtol=1e-4,
            )

            # Decode step uses rope_deltas to keep 3-D mRoPE positions aligned with full forward.
            decode_pos = jnp.full((3, 2, 1), prompt_len, dtype=jnp.int32) + prefill_out.rope_deltas[None, :, :]
            decode_out = model(
                input_ids=jnp.asarray(next_tok, dtype=jnp.int32),
                position_ids=decode_pos,
                past_key_values=prefill_out.past_key_values,
            )
            np.testing.assert_allclose(
                np.asarray(decode_out.logits[:, 0, :], dtype=np.float32),
                np.asarray(full_out.logits[:, prompt_len, :], dtype=np.float32),
                atol=5e-2,
                rtol=5e-2,
            )

            # update_inputs_for_generation strips prompt-only mm_token_type_ids.
            gen_kwargs = model.update_inputs_for_generation(
                prefill_out,
                {
                    "mm_token_type_ids": jnp.asarray(mm_types_np),
                    "past_key_values": prefill_out.past_key_values,
                    "position_ids": jnp.broadcast_to(jnp.arange(prompt_len, dtype=jnp.int32)[None, :], (2, prompt_len)),
                },
            )
            assert "mm_token_type_ids" not in gen_kwargs


class TestQwen4MoePackingAndPLEScatterSafety:
    """Packed document isolation and packed PLE scatter safety with ``slot == -1`` / inactive rows."""

    def test_packed_sequence_isolation_across_gdn_qsa_ple_and_moe(self):
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            indexer_budget=4,
            indexer_compress_ratio=2,
        )
        doc_a = jnp.array([[5, 11, 17, 23, 29, 31]], dtype=jnp.int32)
        doc_b = jnp.array([[41, 43, 47, 53, 59, 61]], dtype=jnp.int32)
        doc_b_poisoned = jnp.array([[101, 103, 107, 109, 113, 127]], dtype=jnp.int32)
        packed_ab = jnp.concatenate([doc_a, doc_b], axis=1)
        packed_ab_poisoned = jnp.concatenate([doc_a, doc_b_poisoned], axis=1)
        segments = jnp.array([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=jnp.int32)
        pos_ab = jnp.array([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]], dtype=jnp.int32)
        packed_mask = MaskInfo.from_segments(q_segment_ids=segments, kv_segment_ids=segments)

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(41),
            )
            _enable_nonzero_ple_conv(model, 0.125)
            model.eval()

            logits_ab = np.asarray(
                model(input_ids=packed_ab, mask_info=packed_mask, position_ids=pos_ab).logits,
                dtype=np.float32,
            )
            logits_ab_poison = np.asarray(
                model(input_ids=packed_ab_poisoned, mask_info=packed_mask, position_ids=pos_ab).logits,
                dtype=np.float32,
            )
            logits_a_solo = np.asarray(model(input_ids=doc_a).logits, dtype=np.float32)
            logits_b_solo = np.asarray(model(input_ids=doc_b).logits, dtype=np.float32)

        # Doc A must be completely unaffected by mutating Doc B and match isolated execution.
        np.testing.assert_allclose(logits_ab[:, :6, :], logits_ab_poison[:, :6, :], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(logits_ab[:, :6, :], logits_a_solo, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(logits_ab[:, 6:, :], logits_b_solo, atol=1e-4, rtol=1e-4)

    def test_packed_prefill_and_decode_ple_scatter_ignores_inactive_and_neg1_slots(self):
        """Regression test: inactive/padded rows with ``slot == -1`` must never clobber live slot 0 or sentinel rows."""
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            attn_mechanism="ragged_page_attention_v3",
        )
        max_num_seqs = 4
        ragged_cfg = RaggedPagesCacheConfig(
            num_hidden_layers=1,
            max_model_length=32,
            num_kv_heads=cfg.num_key_value_heads,
            logical_num_kv_heads=cfg.num_key_value_heads,
            k_headdim=cfg.head_dim,
            v_headdim=cfg.head_dim,
            num_pages=16,
            max_num_pages_per_req=4,
            num_slices_per_kv_cache_update_page=4,
            max_num_tokens=8,
            max_num_reqs=max_num_seqs,
            page_size=4,
            _kvdtype_str="float32",
            version="v3",
        )

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(43),
            )
            _enable_nonzero_ple_conv(model, 0.125)
            model.eval()

            cache = model.init_operations_cache(
                batch_size=max_num_seqs,
                max_length=32,
                page_size=4,
                dtype=jnp.float32,
                ragged_config=ragged_cfg,
            )
            ple_view = cache.views[0]
            assert isinstance(ple_view, PLEOperationsLinearView)

            # Poison unused pool slots (1 and 3) with non-zero sentinels to verify they stay untouched.
            sentinel_tok = ple_view.ple_token_context.at[jnp.array([1, 3])].set(77)
            sentinel_seg = ple_view.ple_segment_context.at[jnp.array([1, 3])].set(55)
            sentinel_conv = ple_view.ple_conv_state.at[jnp.array([1, 3])].set(3.25)
            cache = cache.replace(
                views=[
                    ple_view.replace(
                        ple_token_context=sentinel_tok,
                        ple_segment_context=sentinel_seg,
                        ple_conv_state=sentinel_conv,
                    ),
                    cache.views[1],
                ]
            )

            # Request 0 (len 3: tokens [11, 12, 13]) -> physical slot 2.
            # Request 1 (len 2: tokens [21, 22])     -> physical slot 0.
            # Rows 2 and 3 are inactive padding with slot == -1 (would overwrite slot 0 if clipped!).
            prefill_tokens = jnp.array([[11, 12, 13, 21, 22, 99, 99, 99]], dtype=jnp.int32)
            prefill_pos = jnp.array([[0, 1, 2, 0, 1, 0, 0, 0]], dtype=jnp.int32)
            prefill_meta = RaggedPagesMetadata(
                pages_tables=jnp.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=jnp.int32),
                context_lens=jnp.array([3, 2, 0, 0], dtype=jnp.int32),
                query_start_loc=jnp.array([0, 3, 5, 5, 5], dtype=jnp.int32),
                num_seqs=jnp.array([2], dtype=jnp.int32),
                request_distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
                recurrent_state_indices=jnp.array([2, 0, -1, -1], dtype=jnp.int32),
                version="v3",
                page_size=4,
            )

            prefill_out = model(
                input_ids=prefill_tokens,
                position_ids=prefill_pos,
                past_key_values=cache,
                cache_metadata=prefill_meta,
                mode=common_types.MODE_PREFILL,
            )
            after_prefill = prefill_out.past_key_values.views[0]

            # Unused slots 1 & 3 retain exact sentinels.
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_token_context[1]), np.full((2,), 77))
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_token_context[3]), np.full((2,), 77))
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_segment_context[1]), np.full((2,), 55))
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_segment_context[3]), np.full((2,), 55))
            np.testing.assert_allclose(np.asarray(after_prefill.ple_conv_state[1]), 3.25, atol=0.0)
            np.testing.assert_allclose(np.asarray(after_prefill.ple_conv_state[3]), 3.25, atol=0.0)

            # Live slot 0 (request 1) was NOT clobbered by padded rows with slot == -1!
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_token_context[0]), np.array([21, 22]))
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_segment_context[0]), np.array([1, 1]))
            # Live slot 2 (request 0) holds request 0's trailing 2 tokens [12, 13].
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_token_context[2]), np.array([12, 13]))
            np.testing.assert_array_equal(np.asarray(after_prefill.ple_segment_context[2]), np.array([0, 0]))

            # Now run a padded packed decode step (2 active tokens + 2 padded tokens, inactive rows slot == -1).
            decode_tokens = jnp.array([[14, 23, 88, 88]], dtype=jnp.int32)
            decode_pos = jnp.array([[3, 2, 0, 0]], dtype=jnp.int32)
            decode_meta = RaggedPagesMetadata(
                pages_tables=prefill_meta.pages_tables,
                context_lens=jnp.array([4, 3, 0, 0], dtype=jnp.int32),
                query_start_loc=jnp.array([0, 1, 2, 2, 2], dtype=jnp.int32),
                num_seqs=jnp.array([2], dtype=jnp.int32),
                request_distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
                recurrent_state_indices=jnp.array([2, 0, -1, -1], dtype=jnp.int32),
                version="v3",
                page_size=4,
            )
            decode_out = model(
                input_ids=decode_tokens,
                position_ids=decode_pos,
                past_key_values=prefill_out.past_key_values,
                cache_metadata=decode_meta,
                mode=common_types.MODE_DECODE,
            )
            after_decode = decode_out.past_key_values.views[0]

            np.testing.assert_array_equal(np.asarray(after_decode.ple_token_context[1]), np.full((2,), 77))
            np.testing.assert_array_equal(np.asarray(after_decode.ple_token_context[3]), np.full((2,), 77))
            np.testing.assert_allclose(np.asarray(after_decode.ple_conv_state[1]), 3.25, atol=0.0)
            np.testing.assert_allclose(np.asarray(after_decode.ple_conv_state[3]), 3.25, atol=0.0)
            np.testing.assert_array_equal(np.asarray(after_decode.ple_token_context[0]), np.array([22, 23]))
            np.testing.assert_array_equal(np.asarray(after_decode.ple_token_context[2]), np.array([13, 14]))
            assert bool(jnp.isfinite(decode_out.logits[:, :2, :]).all())


class TestQwen4MoeLongContextMemory:
    """Zero-``O(L^2)`` intermediate memory verification at ``L=131072``."""

    def test_eval_shape_131072_zero_quadratic_intermediates(self):
        seq_len = 131_072
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            max_position_embeddings=seq_len,
            indexer_budget=64,
            indexer_compress_ratio=4,
            attn_dtype=jnp.bfloat16,
            kvdtype=jnp.bfloat16,
        )
        model = spx.eval_shape(
            lambda: Qwen4MoeForCausalLM(config=cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(0))
        )
        graphdef, graphstate, graphother = model.split_module()

        def _forward_hidden(gs, ids):
            bound = spx.bind(graphdef, gs.merge(graphother, copy=False))
            return bound(input_ids=ids, apply_lm_head=False, mode=common_types.MODE_TRAIN).last_hidden_state

        in_ids = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)
        out_struct = jax.eval_shape(_forward_hidden, graphstate, in_ids)
        assert out_struct.shape == (1, seq_len, cfg.hidden_size)

        closed_jaxpr = jax.make_jaxpr(_forward_hidden)(graphstate, in_ids)
        quadratic_limit = seq_len * seq_len
        long_axis_threshold = seq_len // 16
        for prim_name, shape, _dtype in _walk_jaxpr_shapes(closed_jaxpr.jaxpr):
            numel = 1
            for dim in shape:
                numel *= dim
            assert numel < quadratic_limit, f"O(L^2) tensor allocated by {prim_name}: shape={shape}"
            long_axes = [d for d in shape if d >= long_axis_threshold]
            assert len(long_axes) < 2, f"Quadratic 2-D sequence tensor in {prim_name}: shape={shape}"


class TestQwen4MoeSyntheticCheckpointConversion:
    """Synthetic HF conversion parity across 3-D pre-fused, 2-D per-expert, sharded/flat PLE, and VLM prefix."""

    def test_prefused_3d_and_per_expert_2d_plus_sharded_and_flat_ple_parity(self):
        torch = pytest.importorskip("torch")

        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            num_mtp_layers=1,
            mtp_layer_types=["indexed_attention"],
        )
        sd_3d_sharded = _build_synthetic_qwen4_torch_sd(
            cfg, torch, expert_layout="3d_prefused", ple_layout="sharded", vlm_prefix=False, seed=101
        )
        sd_2d_flat = _build_synthetic_qwen4_torch_sd(
            cfg, torch, expert_layout="2d_per_expert", ple_layout="flat", vlm_prefix=False, seed=101
        )
        sd_vlm_3d = _build_synthetic_qwen4_torch_sd(
            cfg, torch, expert_layout="3d_prefused", ple_layout="sharded", vlm_prefix=True, seed=101
        )

        def _load_model(state_dict):
            m = Qwen4MoeForCausalLM.lazy_init(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            _, lazy_state = spx.export(m)
            expected_keys = {path for coll, path, _ in lazy_state.items() if coll == "parameters"}
            tree = m.transform_fn({k: v.clone() for k, v in state_dict.items()})
            got_keys = {".".join(map(str, k)) for k in ed.traversals.flatten_dict(tree)}
            assert got_keys == expected_keys, (
                f"missing={sorted(expected_keys - got_keys)}, unexpected={sorted(got_keys - expected_keys)}"
            )
            m = ed.traversals.merge_model_and_tree(m, tree=tree)
            m.eval()
            return m.shard_model()

        rng = np.random.default_rng(53)
        input_ids = jnp.asarray(rng.integers(3, cfg.vocab_size, size=(2, 10)), dtype=jnp.int32)

        with cfg.mesh:
            m_3d = _load_model(sd_3d_sharded)
            m_2d = _load_model(sd_2d_flat)
            m_vlm = _load_model(sd_vlm_3d)

            # Verify independent orientation / fusion / shard contracts on converted weights.
            w_gu_3d = np.asarray(m_3d.model.layers[1].mlp.experts.gate_up_proj.weight.value)
            w_gu_2d = np.asarray(m_2d.model.layers[1].mlp.experts.gate_up_proj.weight.value)
            np.testing.assert_allclose(w_gu_3d, w_gu_2d, atol=1e-6, rtol=1e-6)

            w_dn_3d = np.asarray(m_3d.model.layers[1].mlp.experts.down_proj.weight.value)
            w_dn_2d = np.asarray(m_2d.model.layers[1].mlp.experts.down_proj.weight.value)
            np.testing.assert_allclose(w_dn_3d, w_dn_2d, atol=1e-6, rtol=1e-6)

            for i in range(4):
                s_sharded = np.asarray(m_3d.model.layers[0].ple.ple_embedding.shards[i].value)
                s_flat = np.asarray(m_2d.model.layers[0].ple.ple_embedding.shards[i].value)
                np.testing.assert_allclose(s_sharded, s_flat, atol=1e-6, rtol=1e-6)

            ple_conv_ref = sd_3d_sharded["model.layers.0.ple.conv1d.weight"].numpy().transpose(2, 1, 0)
            np.testing.assert_allclose(np.asarray(m_3d.model.layers[0].ple.conv1d.value), ple_conv_ref, atol=1e-6)

            out_3d = m_3d(input_ids=input_ids, mode=common_types.MODE_TRAIN)
            out_2d = m_2d(input_ids=input_ids, mode=common_types.MODE_TRAIN)
            out_vlm = m_vlm(input_ids=input_ids, mode=common_types.MODE_TRAIN)

        np.testing.assert_allclose(np.asarray(out_3d.logits), np.asarray(out_2d.logits), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(out_3d.logits), np.asarray(out_vlm.logits), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(out_3d.mtp_logits), np.asarray(out_2d.mtp_logits), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(out_3d.mtp_logits), np.asarray(out_vlm.mtp_logits), atol=1e-5, rtol=1e-5)


class TestQwen4MoeDistributedAndMPMD:
    """Multi-device TP/EP sharding parity, ``set_inference_mode(True)``, MPMD ``pp=2``, and gradients."""

    def test_tp_ep_sharding_and_inference_mode_parity(self):
        n_dev = jax.device_count()
        if n_dev < 2:
            pytest.skip(f"Requires >= 2 accelerator devices for TP/EP sharding parity, found {n_dev}.")

        def _cfg_for(dims):
            return _make_small_text_config(
                num_hidden_layers=2,
                full_attention_interval=2,
                ple_layer_ids=[1],
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                num_experts=8,
                num_experts_per_tok=2,
                sharding_axis_dims=dims,
            )

        cfg_ref = _cfg_for((1, 1, 1, 1, 1, 1))
        rng = np.random.default_rng(61)
        input_ids = jnp.asarray(rng.integers(3, cfg_ref.vocab_size, size=(2, 10)), dtype=jnp.int32)

        with cfg_ref.mesh:
            m_ref = Qwen4MoeForCausalLM(
                config=cfg_ref,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(67),
            )
            _enable_nonzero_ple_conv(m_ref, 0.125)
            m_ref.eval()
            logits_ref = np.asarray(m_ref(input_ids=input_ids).logits, dtype=np.float32)
            with set_inference_mode(True):
                logits_ref_infer = np.asarray(m_ref(input_ids=input_ids).logits, dtype=np.float32)
            ref_flat = {
                tuple(path.split(".")): np.asarray(val)
                for coll, path, val in spx.export(m_ref)[1].items()
                if coll == "parameters"
            }

        topologies = [
            ("tp2", (1, 1, 1, 1, 2, 1), 2, 1),
            ("ep2", (1, 1, 1, 2, 1, 1), 1, 2),
        ]
        if n_dev >= 4:
            topologies.append(("ep2_tp2", (1, 1, 1, 2, 2, 1), 2, 2))

        for label, dims, tp_dim, ep_dim in topologies:
            cfg_sh = _cfg_for(dims)
            with cfg_sh.mesh:
                m_sh = Qwen4MoeForCausalLM.lazy_init(
                    config=cfg_sh,
                    dtype=jnp.float32,
                    param_dtype=jnp.float32,
                    precision=jax.lax.Precision.HIGHEST,
                    rngs=spx.Rngs(71),
                )
                re_tped = retp_fused_state(m_sh, dict(ref_flat), saved_tp=1, target_tp=tp_dim)
                nested = ed.traversals.unflatten_dict({k: jnp.asarray(v, dtype=jnp.float32) for k, v in re_tped.items()})
                m_sh = ed.traversals.merge_model_and_tree(m_sh, tree=nested)
                m_sh.eval()
                m_sh = m_sh.shard_model()

                if tp_dim > 1:
                    assert "tp" in m_sh.model.layers[1].self_attn.qkv_proj.weight.value.sharding.spec
                    assert "tp" in m_sh.model.layers[1].self_attn.o_proj.weight.value.sharding.spec
                    assert "tp" in m_sh.model.layers[1].mlp.shared_expert.gate_up_proj.weight.value.sharding.spec
                    assert "tp" in m_sh.model.layers[1].mlp.experts.gate_up_proj.weight.value.sharding.spec
                    assert "tp" in m_sh.lm_head.weight.value.sharding.spec
                if ep_dim > 1:
                    assert "ep" in m_sh.model.layers[1].mlp.experts.gate_up_proj.weight.value.sharding.spec
                    assert "ep" in m_sh.model.layers[1].mlp.experts.down_proj.weight.value.sharding.spec

                logits_train = np.asarray(m_sh(input_ids=input_ids).logits, dtype=np.float32)
                with set_inference_mode(True):
                    logits_infer = np.asarray(m_sh(input_ids=input_ids).logits, dtype=np.float32)

            np.testing.assert_allclose(logits_train, logits_ref, atol=1e-3, rtol=1e-3, err_msg=f"{label} default")
            np.testing.assert_allclose(
                logits_infer, logits_ref_infer, atol=2e-3, rtol=2e-3, err_msg=f"{label} inference_mode sharding"
            )
            np.testing.assert_allclose(
                logits_infer, logits_ref, atol=5e-3, rtol=5e-3, err_msg=f"{label} inference_mode vs default"
            )

    def test_mpmd_pp2_vs_pp1_parity(self):
        n_dev = jax.device_count()
        if n_dev < 2:
            pytest.skip(f"Requires >= 2 accelerator devices for MPMD pp=2 parity, found {n_dev}.")

        cfg_pp1 = _make_small_text_config(
            num_hidden_layers=4,
            full_attention_interval=2,
            ple_layer_ids=[1],
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
            scan_layers=False,
        )
        cfg_pp2 = _make_small_text_config(
            num_hidden_layers=4,
            full_attention_interval=2,
            ple_layer_ids=[1],
            sharding_axis_dims=(2, 1, 1, 1, 1, 1),
            pipeline_stage_regions=True,
            scan_layers=False,
        )
        cfg_pp2.lmhead_chunksize = None
        cfg_pp2.partition_axis = None

        rng = np.random.default_rng(79)
        input_ids = jnp.asarray(rng.integers(3, cfg_pp1.vocab_size, size=(4, 12)), dtype=jnp.int32)
        attention_mask = jnp.ones_like(input_ids, dtype=jnp.bool_)

        with cfg_pp1.mesh:
            m_pp1 = Qwen4MoeForCausalLM(
                config=cfg_pp1,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(83),
            )
            _enable_nonzero_ple_conv(m_pp1, 0.125)
            m_pp1.eval()
            out_pp1, _ = m_pp1.compute_loss(input_ids=input_ids, attention_mask=attention_mask)
            loss_pp1 = float(jnp.mean(out_pp1.loss))
            ref_flat = {
                tuple(path.split(".")): np.asarray(val)
                for coll, path, val in spx.export(m_pp1)[1].items()
                if coll == "parameters"
            }

        with cfg_pp2.mesh:
            m_pp2 = Qwen4MoeForCausalLM.lazy_init(
                config=cfg_pp2,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(89),
            )
            nested = ed.traversals.unflatten_dict({k: jnp.asarray(v, dtype=jnp.float32) for k, v in ref_flat.items()})
            m_pp2 = ed.traversals.merge_model_and_tree(m_pp2, tree=nested)
            m_pp2.eval()
            m_pp2 = m_pp2.shard_model()

            graphdef, graphstate, graphother = m_pp2.split_module()

            @spx.jit(mesh=m_pp2.mesh, schedule=spx.GPipe(microbatches=2), batch_argnums=(2, 3))
            def _scheduled_loss(gs, go, ids, mask):
                bound = spx.bind(graphdef, gs.merge(go, copy=False))
                out, _ = bound.compute_loss(input_ids=ids, attention_mask=mask)
                return jnp.mean(out.loss)

            loss_pp2 = float(_scheduled_loss(graphstate, graphother, input_ids, attention_mask))

        assert np.isfinite(loss_pp1) and np.isfinite(loss_pp2)
        np.testing.assert_allclose(loss_pp2, loss_pp1, atol=1e-3, rtol=1e-3)

    def test_gradient_flow_across_gdn_qsa_ple_mhc_moe_and_mtp(self):
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            num_mtp_layers=1,
            mtp_loss_coef=0.25,
            indexer_aux_loss_coef=0.1,
        )
        rng = np.random.default_rng(97)
        input_ids = jnp.asarray(rng.integers(3, cfg.vocab_size, size=(2, 10)), dtype=jnp.int32)
        labels = jnp.roll(input_ids, shift=-1, axis=-1)

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(101),
            )
            _enable_nonzero_ple_conv(model, 0.125)
            graphdef, params, rest = model.split_module()

            def _loss_fn(p):
                bound = spx.bind(graphdef, p.merge(rest, copy=False))
                out = bound(input_ids=input_ids, labels=labels, mode=common_types.MODE_TRAIN)
                log_probs = jax.nn.log_softmax(out.logits, axis=-1)
                nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1).squeeze(-1)
                total = jnp.mean(nll)
                if out.aux_loss is not None:
                    total = total + out.aux_loss
                if out.indexer_aux_loss is not None:
                    total = total + out.indexer_aux_loss
                return total

            loss, grads = jax.value_and_grad(_loss_fn)(params)
            assert bool(jnp.isfinite(loss)), f"Non-finite training loss: {loss}"
            flat_grads = [
                (jax.tree_util.keystr(path), leaf) for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]
            ]
            for path_str, leaf in flat_grads:
                assert bool(jnp.isfinite(leaf).all()), f"Non-finite gradient at {path_str}"

            for marker in (
                "embed_tokens",
                "linear_attn",
                "self_attn",
                "indexer",
                "ple",
                "attn_hyper_connection",
                "mlp_hyper_connection",
                "experts",
                "shared_expert",
                "gate",
                "mtp",
                "lm_head",
            ):
                norms = [float(jnp.linalg.norm(g)) for path_str, g in flat_grads if marker in path_str]
                assert norms, f"Missing gradient group containing {marker!r}."
                assert any(n > 0.0 for n in norms), f"Zero gradient norm across {marker!r}."


class TestQwen4MoeESurgeSmoke:
    """eSurge ``esurge_compatible_model`` and pooled ``init_operations_cache`` smoke tests."""

    def test_esurge_compatible_model_and_operations_cache_pooled_smoke(self):
        is_tpu = jax.default_backend() == "tpu"
        cfg = _make_small_text_config(
            num_hidden_layers=2,
            full_attention_interval=2,
            ple_layer_ids=[1],
            num_mtp_layers=1,
            # On TPU esurge_compatible_model upgrades "vanilla" -> "ragged_page_attention_v3";
            # on GPU keep explicit "ragged_page_attention_v3" because QSA requires paged ragged views.
            attn_mechanism="vanilla" if is_tpu else "ragged_page_attention_v3",
        )
        max_num_seqs = 4
        ragged_cfg = RaggedPagesCacheConfig(
            num_hidden_layers=1,
            max_model_length=32,
            num_kv_heads=cfg.num_key_value_heads,
            logical_num_kv_heads=cfg.num_key_value_heads,
            k_headdim=cfg.head_dim,
            v_headdim=cfg.head_dim,
            num_pages=16,
            max_num_pages_per_req=4,
            num_slices_per_kv_cache_update_page=4,
            max_num_tokens=8,
            max_num_reqs=max_num_seqs,
            page_size=4,
            _kvdtype_str="float32",
            version="v3",
        )

        with cfg.mesh:
            model = Qwen4MoeForCausalLM(
                config=cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(107),
            )
            esurge_model = model.esurge_compatible_model
            assert esurge_model.config.attn_mechanism == "ragged_page_attention_v3"

            view_map = esurge_model.get_operations_cache_view()
            assert len(view_map) == 2  # MTP excluded
            assert view_map[0] is PLEOperationsLinearView
            assert view_map[1] is PagedQSACacheView

            cache = esurge_model.init_operations_cache(
                batch_size=max_num_seqs,
                max_length=32,
                page_size=4,
                dtype=jnp.float32,
                ragged_config=ragged_cfg,
            )
            assert isinstance(cache, HybridCache)
            assert len(cache.views) == 2
            assert isinstance(cache.views[0], PLEOperationsLinearView)
            assert isinstance(cache.views[1], PagedQSACacheView)
            assert cache.views[1].indexer_key_pages.shape == (16, 4, cfg.indexer_head_dim)
            assert cache.views[1].mrope_position_pages.shape == (16, 4, 3)
            assert cache.views[1].indexer_block_pages.shape == (
                16,
                4 // cfg.indexer_compress_ratio,
                cfg.indexer_head_dim,
            )

            structure_before = jax.tree_util.tree_structure(cache)

            # Packed prefill with pooled out-of-order recurrent_state_indices and max_num_seqs padding.
            prefill_meta = RaggedPagesMetadata(
                pages_tables=jnp.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=jnp.int32),
                context_lens=jnp.array([3, 2, 0, 0], dtype=jnp.int32),
                query_start_loc=jnp.array([0, 3, 5, 5, 5], dtype=jnp.int32),
                num_seqs=jnp.array([2], dtype=jnp.int32),
                request_distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
                recurrent_state_indices=jnp.array([3, 1, -1, -1], dtype=jnp.int32),
                version="v3",
                page_size=4,
            )
            prefill_out = esurge_model(
                input_ids=jnp.array([[10, 11, 12, 20, 21, 0, 0, 0]], dtype=jnp.int32),
                position_ids=jnp.array([[0, 1, 2, 0, 1, 0, 0, 0]], dtype=jnp.int32),
                past_key_values=cache,
                cache_metadata=prefill_meta,
                mode=common_types.MODE_PREFILL,
            )
            assert jax.tree_util.tree_structure(prefill_out.past_key_values) == structure_before
            assert bool(jnp.isfinite(prefill_out.logits[:, :5, :]).all())

            # Packed decode step continuing the same pooled slots with max_num_seqs padding.
            decode_meta = RaggedPagesMetadata(
                pages_tables=prefill_meta.pages_tables,
                context_lens=jnp.array([4, 3, 0, 0], dtype=jnp.int32),
                query_start_loc=jnp.array([0, 1, 2, 2, 2], dtype=jnp.int32),
                num_seqs=jnp.array([2], dtype=jnp.int32),
                request_distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
                recurrent_state_indices=jnp.array([3, 1, -1, -1], dtype=jnp.int32),
                version="v3",
                page_size=4,
            )
            decode_out = esurge_model(
                input_ids=jnp.array([[13, 22, 0, 0]], dtype=jnp.int32),
                position_ids=jnp.array([[3, 2, 0, 0]], dtype=jnp.int32),
                past_key_values=prefill_out.past_key_values,
                cache_metadata=decode_meta,
                mode=common_types.MODE_DECODE,
            )
            assert jax.tree_util.tree_structure(decode_out.past_key_values) == structure_before
            assert bool(jnp.isfinite(decode_out.logits[:, :2, :]).all())


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
