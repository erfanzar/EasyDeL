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

"""Tests for NVIDIA Nemotron-H (Nano-3, Super-3 LatentMoE, Lightning-3.5)."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
import torch
import transformers
from easydel.caching import HybridCache, RecurrentCacheView, TransformerCacheView
from easydel.modules.nemotron_h.modeling_nemotron_h import (
    NEMOTRON_H_BASE_KEY_RULES,
    NEMOTRON_H_CAUSAL_LM_KEY_RULES,
)

try:
    from tests.modules.test_utils import CausalLMTester
    from tests.modules.test_utils.model_factory import create_hf_model, setup_config
except ImportError:
    from tests.modules.test_utils import CausalLMTester  # pyright: ignore[reportImplicitRelativeImport]
    from tests.modules.test_utils.model_factory import (  # pyright: ignore[reportImplicitRelativeImport]
        create_hf_model,
        setup_config,
    )


def _make_nano_config(small_model_config: dict) -> ed.NemotronHConfig:
    """Compact Nemotron-3 Nano-style config (``hybrid_override_pattern`` + ungated MoE)."""
    hidden_size = small_model_config["hidden_size"]
    return ed.NemotronHConfig(
        vocab_size=small_model_config["vocab_size"],
        hidden_size=hidden_size,
        hybrid_override_pattern="ME*E",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=40,  # Intentionally decoupled from hidden_size // num_attention_heads (128 // 4 = 32)
        max_position_embeddings=small_model_config["max_position_embeddings"],
        intermediate_size=192,
        mlp_hidden_act="relu2",
        mlp_bias=False,
        mamba_num_heads=8,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        use_conv_bias=True,
        mamba_hidden_act="silu",
        mamba_ssm_cache_dtype="float32",
        n_routed_experts=8,
        n_shared_experts=1,
        moe_intermediate_size=96,
        moe_shared_expert_intermediate_size=192,
        moe_latent_size=None,
        num_experts_per_tok=2,
        routed_scaling_factor=2.5,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        layer_norm_epsilon=1e-5,
        attention_dropout=0.0,
        use_bias=False,
    )


def _make_super_latent_moe_config(small_model_config: dict) -> ed.NemotronHConfig:
    """Compact Nemotron-3 Super-style config (LatentMoE + MTP metadata)."""
    hidden_size = small_model_config["hidden_size"]
    return ed.NemotronHConfig(
        vocab_size=small_model_config["vocab_size"],
        hidden_size=hidden_size,
        hybrid_override_pattern="ME*E",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=small_model_config["max_position_embeddings"],
        intermediate_size=192,
        mlp_hidden_act="relu2",
        mlp_bias=False,
        mamba_num_heads=8,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        use_conv_bias=True,
        mamba_hidden_act="silu",
        mamba_ssm_cache_dtype="float32",
        n_routed_experts=8,
        n_shared_experts=1,
        moe_intermediate_size=96,
        moe_shared_expert_intermediate_size=192,
        moe_latent_size=48,
        num_experts_per_tok=4,
        routed_scaling_factor=5.0,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*E",
        layer_norm_epsilon=1e-5,
        attention_dropout=0.0,
        use_bias=False,
    )


def _make_lightning_all_blocks_config(small_model_config: dict) -> ed.NemotronHConfig:
    """Compact Lightning-3.5-style config exercising all 4 block types via ``layers_block_type``."""
    hidden_size = small_model_config["hidden_size"]
    return ed.NemotronHConfig(
        vocab_size=small_model_config["vocab_size"],
        hidden_size=hidden_size,
        layers_block_type=["mamba", "moe", "attention", "mlp"],
        mtp_layers_block_type=["attention", "moe"],
        num_nextn_predict_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=small_model_config["max_position_embeddings"],
        intermediate_size=192,
        mlp_hidden_act="relu2",
        mlp_bias=False,
        mamba_num_heads=8,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        use_conv_bias=True,
        mamba_hidden_act="silu",
        mamba_ssm_cache_dtype="float32",
        n_routed_experts=8,
        n_shared_experts=1,
        moe_intermediate_size=96,
        moe_shared_expert_intermediate_size=192,
        moe_latent_size=None,
        num_experts_per_tok=2,
        routed_scaling_factor=2.5,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        layer_norm_epsilon=1e-5,
        attention_dropout=0.0,
        use_bias=False,
    )


class TestNemotronHConfig:
    """Configuration, schema, and checkpoint key-rule tests for Nemotron-H."""

    def test_nano3_pattern_and_derived_properties(self):
        cfg = ed.NemotronHConfig(
            vocab_size=131072,
            hidden_size=2688,
            hybrid_override_pattern="MEMEM*EMEMEM*",
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            mamba_num_heads=64,
            mamba_head_dim=64,
            ssm_state_size=128,
            n_groups=8,
            conv_kernel=4,
            chunk_size=128,
            mlp_hidden_act="relu2",
            n_routed_experts=128,
            num_experts_per_tok=6,
            moe_intermediate_size=1856,
            moe_shared_expert_intermediate_size=3712,
            routed_scaling_factor=2.5,
            norm_eps=1e-5,
        )
        assert cfg.num_hidden_layers == 13
        assert cfg.hybrid_override_pattern == "MEMEM*EMEMEM*"
        assert cfg.layers_block_type == cfg.layer_types
        assert cfg.is_mamba_layer(0)
        assert cfg.is_moe_layer(1)
        assert cfg.is_full_attention_layer(5)
        assert cfg.mamba_intermediate_size == 4096
        assert cfg.mamba_conv_dim == 4096 + 2 * 8 * 128
        assert cfg.moe_expert_hidden_size == 2688
        assert cfg.rms_norm_eps == pytest.approx(1e-5)
        assert cfg.hidden_act == "relu2"
        assert cfg.mamba_ssm_dtype == "float32"

    def test_super3_latent_moe_and_mtp_metadata(self):
        cfg = ed.NemotronHConfig(
            vocab_size=131072,
            hidden_size=4096,
            hybrid_override_pattern="MEMEMEM*E",
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            mamba_num_heads=128,
            mamba_head_dim=64,
            ssm_state_size=128,
            n_groups=8,
            n_routed_experts=512,
            num_experts_per_tok=22,
            moe_latent_size=1024,
            moe_intermediate_size=2688,
            moe_shared_expert_intermediate_size=5376,
            routed_scaling_factor=5.0,
            num_nextn_predict_layers=1,
            mtp_hybrid_override_pattern="*E",
        )
        assert cfg.num_hidden_layers == 9
        assert cfg.moe_expert_hidden_size == 1024
        assert cfg.num_nextn_predict_layers == 1
        assert cfg.mtp_layers_block_type == ["full_attention", "moe"]
        assert cfg.mtp_hybrid_override_pattern == "*E"

    def test_lightning35_and_vl_backbone_json_roundtrip(self):
        cfg = ed.NemotronHConfig(
            vocab_size=131072,
            hidden_size=4096,
            layers_block_type=["mamba", "moe", "attention", "mlp"],
            mtp_layers_block_type=["attention", "moe"],
            num_nextn_predict_layers=1,
            time_step_limit=[0.0, {"__float__": "Infinity"}],
            eos_token_id=11,
            max_position_embeddings=1048576,
            moe_latent_size=1024,
            n_routed_experts=512,
            num_experts_per_tok=22,
        )
        assert cfg.num_hidden_layers == 4
        assert cfg.layers_block_type == ["linear_attention", "moe", "full_attention", "mlp"]
        assert cfg.hybrid_override_pattern == "ME*-"
        assert cfg.time_step_limit == (0.0, float("inf"))

        reloaded = ed.NemotronHConfig.from_dict(cfg.to_dict())
        assert reloaded.layers_block_type == cfg.layers_block_type
        assert reloaded.mtp_layers_block_type == cfg.mtp_layers_block_type
        assert reloaded.moe_latent_size == 1024
        assert reloaded.time_step_limit == (0.0, float("inf"))

        # Verify default constructor, to_diff_dict(), and JSON serialization roundtrip.
        default_cfg = ed.NemotronHConfig()
        assert default_cfg.layers_block_type == ["linear_attention", "moe", "full_attention", "mlp"]
        diff_dict = cfg.to_diff_dict()
        assert diff_dict["layers_block_type"] == cfg.layers_block_type
        json_str = cfg.to_json_string()
        assert '"layers_block_type"' in json_str

    def test_legacy_aliases_and_validation(self):
        cfg = ed.NemotronHConfig(
            hidden_size=128,
            layers_block_type=["mamba", "moe"],
            mamba_num_heads=8,
            mamba_head_dim=16,
            mamba_n_groups=4,
            mamba_d_conv=4,
            mamba_expand=2,
            mamba_dt_min=0.002,
            mamba_dt_max=0.2,
            mamba_dt_limit=(0.0, 10.0),
            mamba_dt_init_floor=1e-3,
            mamba_conv_bias=False,
            mamba_chunk_size=64,
            num_local_experts=8,
            rms_norm_eps=1e-6,
        )
        assert cfg.n_groups == 4
        assert cfg.conv_kernel == 4
        assert cfg.time_step_min == pytest.approx(0.002)
        assert cfg.time_step_limit == (0.0, 10.0)
        assert cfg.use_conv_bias is False
        assert cfg.chunk_size == 64
        assert cfg.n_routed_experts == 8
        assert cfg.layer_norm_epsilon == pytest.approx(1e-6)

        with pytest.raises(ValueError, match="invalid characters"):
            ed.NemotronHConfig(hybrid_override_pattern="MX*")
        with pytest.raises(ValueError, match="divisible by `n_groups`"):
            ed.NemotronHConfig(hybrid_override_pattern="M", mamba_num_heads=6, n_groups=4)
        with pytest.raises(ValueError, match="divisible by `n_group`"):
            ed.NemotronHConfig(hybrid_override_pattern="E", n_routed_experts=6, n_group=4)
        with pytest.raises(ValueError, match="lower bound"):
            ed.NemotronHConfig(hybrid_override_pattern="M", time_step_limit=(2.0, 1.0))

    def test_checkpoint_key_rules_all_variants(self):
        # CausalLM rules: drop mtp.*, normalize backbone.* -> model.*, fix legacy embedding.weight
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("mtp.layers.0.mixer.q_proj.weight") is None
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("mtp.norm.weight") is None
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("backbone.embeddings.weight") == "model.embeddings.weight"
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("backbone.embedding.weight") == "model.embeddings.weight"
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("backbone.norm_f.weight") == "model.norm_f.weight"
        assert (
            NEMOTRON_H_CAUSAL_LM_KEY_RULES("backbone.layers.1.mixer.experts.0.up_proj.weight")
            == "model.layers.1.mixer.experts.0.up_proj.weight"
        )
        assert (
            NEMOTRON_H_CAUSAL_LM_KEY_RULES("backbone.layers.1.mixer.fc1_latent_proj.weight")
            == "model.layers.1.mixer.fc1_latent_proj.weight"
        )
        assert (
            NEMOTRON_H_CAUSAL_LM_KEY_RULES("model.layers.1.mixer.experts.up_proj")
            == "model.layers.1.mixer.experts.up_proj"
        )
        assert NEMOTRON_H_CAUSAL_LM_KEY_RULES("lm_head.weight") == "lm_head.weight"

        # Base-module rules: strip both backbone. and model., drop mtp.* and lm_head.*
        assert NEMOTRON_H_BASE_KEY_RULES("mtp.layers.0.norm.weight") is None
        assert NEMOTRON_H_BASE_KEY_RULES("lm_head.weight") is None
        assert NEMOTRON_H_BASE_KEY_RULES("backbone.embeddings.weight") == "embeddings.weight"
        assert NEMOTRON_H_BASE_KEY_RULES("backbone.embedding.weight") == "embeddings.weight"
        assert NEMOTRON_H_BASE_KEY_RULES("model.layers.0.mixer.in_proj.weight") == "layers.0.mixer.in_proj.weight"


class TestNemotronH:
    """Accelerator numerical parity, cache, conversion, and gradient tests for Nemotron-H."""

    @pytest.fixture
    def nano_config(self, small_model_config):
        return _make_nano_config(small_model_config)

    @pytest.fixture
    def super_latent_moe_config(self, small_model_config):
        return _make_super_latent_moe_config(small_model_config)

    @pytest.fixture
    def lightning_all_blocks_config(self, small_model_config):
        return _make_lightning_all_blocks_config(small_model_config)

    def test_causal_lm_parity_nano(self, nano_config, small_model_config):
        """Verify EasyDeL vs HF transformers parity on Nano-3 architecture (Mamba-2 + NoPE GQA + MoE)."""
        tester = CausalLMTester()
        result = tester.run(
            module_name="nemotron_h",
            hf_class=transformers.NemotronHForCausalLM,
            task=ed.TaskType.CAUSAL_LM,
            config=nano_config,
            small_model_config=small_model_config,
        )
        assert result.success, f"Nemotron-H Nano CAUSAL_LM failed: {result.error_message or result.comparison.details}"

    def test_causal_lm_parity_super_latent_moe(self, super_latent_moe_config, small_model_config):
        """Verify EasyDeL vs HF transformers parity on Super-3 LatentMoE architecture."""
        tester = CausalLMTester()
        result = tester.run(
            module_name="nemotron_h",
            hf_class=transformers.NemotronHForCausalLM,
            task=ed.TaskType.CAUSAL_LM,
            config=super_latent_moe_config,
            small_model_config=small_model_config,
        )
        assert result.success, (
            f"Nemotron-H Super LatentMoE CAUSAL_LM failed: {result.error_message or result.comparison.details}"
        )

    def test_causal_lm_parity_lightning_all_blocks(self, lightning_all_blocks_config, small_model_config):
        """Verify EasyDeL vs HF transformers parity across all 4 block types (M, E, *, -)."""
        tester = CausalLMTester()
        result = tester.run(
            module_name="nemotron_h",
            hf_class=transformers.NemotronHForCausalLM,
            task=ed.TaskType.CAUSAL_LM,
            config=lightning_all_blocks_config,
            small_model_config=small_model_config,
        )
        assert result.success, (
            f"Nemotron-H Lightning all-blocks CAUSAL_LM failed: {result.error_message or result.comparison.details}"
        )

    def test_backbone_per_expert_and_mtp_checkpoint_conversion(self, super_latent_moe_config, small_model_config):
        """Verify NVIDIA on-disk ``backbone.*`` per-expert + ``mtp.*`` checkpoints convert 1:1 with HF parity."""
        config = setup_config(super_latent_moe_config, small_model_config)
        hf_model = create_hf_model(transformers.NemotronHForCausalLM, config)
        raw_sd = hf_model.state_dict()

        # Repack the HF state dict into NVIDIA's published on-disk checkpoint format:
        # - ``backbone.*`` prefix instead of ``model.*``
        # - per-expert 2D ``experts.{e}.{up_proj,down_proj}.weight`` tensors
        # - extra ``mtp.*`` tensors that must be ignored cleanly
        nvidia_sd: dict[str, torch.Tensor] = {}
        for key, tensor in raw_sd.items():
            out_key = f"backbone.{key[len('model.') :]}" if key.startswith("model.") else key
            if out_key.endswith(".experts.up_proj") or out_key.endswith(".experts.down_proj"):
                prefix, proj_name = out_key.rsplit(".", 1)
                for expert_idx in range(tensor.shape[0]):
                    nvidia_sd[f"{prefix}.{expert_idx}.{proj_name}.weight"] = tensor[expert_idx].clone()
            else:
                nvidia_sd[out_key] = tensor.clone()
        nvidia_sd["mtp.layers.0.norm.weight"] = torch.ones(config.hidden_size)
        nvidia_sd["mtp.layers.0.mixer.q_proj.weight"] = torch.zeros(
            config.num_attention_heads * config.head_dim, config.hidden_size
        )

        with config.mesh:
            ed_model = ed.NemotronHForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(0),
            )
            converted = ed_model.transform_fn(nvidia_sd)
            _, lazy_state = spx.export(ed_model)
            expected_keys = {path for coll, path, _val in lazy_state.items() if coll == "parameters"}
            converted_keys = {".".join(map(str, key)) for key in ed.traversals.flatten_dict(converted)}
            assert converted_keys == expected_keys, (
                f"Converted NVIDIA checkpoint keys mismatch: "
                f"missing={sorted(expected_keys - converted_keys)}, "
                f"unexpected={sorted(converted_keys - expected_keys)}"
            )
            ed_model = ed.traversals.merge_model_and_tree(ed_model, tree=converted)
            ed_model.eval()
            ed_model = ed_model.shard_model()

            # Verify fp32_param_patterns keeps e_score_correction_bias in float32 under bf16 loads
            bf16_model = ed.NemotronHForCausalLM.lazy_init(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
            bf16_tree = bf16_model.transform_fn(nvidia_sd)
            bf16_flat = ed.traversals.flatten_dict(bf16_tree)
            bias_leaves = [v for k, v in bf16_flat.items() if k[-1] == "e_score_correction_bias"]
            assert bias_leaves, "Expected e_score_correction_bias leaves in converted LatentMoE checkpoint."
            assert all(leaf.dtype == jnp.float32 for leaf in bias_leaves)

            # Verify numerical parity between NVIDIA-format converted EasyDeL model and HF reference
            rng = np.random.default_rng(7)
            input_ids_np = rng.integers(0, config.vocab_size, size=(2, 16), dtype=np.int32)
            with torch.no_grad():
                hf_logits = hf_model(input_ids=torch.from_numpy(input_ids_np).long()).logits.cpu().numpy()

            ed_logits = np.asarray(ed_model(input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32)).logits)
            np.testing.assert_allclose(ed_logits, hf_logits, atol=1e-2, rtol=1e-2)

            # Verify reverse EasyDeL -> HF per-expert export matches original weights & roundtrips 1:1
            from easydel.utils.parameters_transformation import StateDictConverter

            exported_sd = StateDictConverter.easydel_to_torch(
                module=ed_model,
                dtype=jnp.float32,
                reform_param=ed_model._get_reform_param(),
            )
            expected_export_sd = {
                (f"model.{k[len('backbone.') :]}" if k.startswith("backbone.") else k): v
                for k, v in nvidia_sd.items()
                if not k.startswith("mtp.")
            }
            assert set(exported_sd.keys()) == set(expected_export_sd.keys()), (
                f"Exported HF keys mismatch: "
                f"missing={sorted(set(expected_export_sd) - set(exported_sd))}, "
                f"unexpected={sorted(set(exported_sd) - set(expected_export_sd))}"
            )
            for key, ref_tensor in expected_export_sd.items():
                np.testing.assert_allclose(
                    exported_sd[key].cpu().numpy(),
                    ref_tensor.cpu().numpy(),
                    atol=1e-6,
                    rtol=1e-6,
                    err_msg=f"Exported weight mismatch at {key}",
                )

            # Verify re-importing the exported state dict + loading transformers v5 3D experts both roundtrip cleanly
            reloaded_model = ed.NemotronHForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(1),
            )
            reloaded_model = ed.traversals.merge_model_and_tree(
                reloaded_model,
                tree=reloaded_model.transform_fn({k: v.clone() for k, v in exported_sd.items()}),
            )
            reloaded_model.eval()
            reloaded_model = reloaded_model.shard_model()
            reloaded_logits = np.asarray(reloaded_model(input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32)).logits)
            np.testing.assert_allclose(reloaded_logits, ed_logits, atol=1e-5, rtol=1e-5)

            v5_model = ed.NemotronHForCausalLM.lazy_init(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(2),
            )
            v5_model = ed.traversals.merge_model_and_tree(
                v5_model,
                tree=v5_model.transform_fn({k: v.clone() for k, v in raw_sd.items()}),
            )
            v5_model.eval()
            v5_model = v5_model.shard_model()
            v5_logits = np.asarray(v5_model(input_ids=jnp.asarray(input_ids_np, dtype=jnp.int32)).logits)
            np.testing.assert_allclose(v5_logits, ed_logits, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("variant", ["nano", "super_latent_moe"])
    def test_hybrid_cache_prefill_and_decode_parity(self, variant, small_model_config):
        """Verify HybridCache structure (None for stateless MoE/MLP) and prefill+decode parity."""
        config = (
            _make_nano_config(small_model_config)
            if variant == "nano"
            else _make_super_latent_moe_config(small_model_config)
        )
        config = setup_config(config, small_model_config)
        # Keep attention compute & KV cache in fp32 to match the fp32 HIGHEST-precision parity check.
        config.attn_dtype = jnp.float32
        config.kvdtype = jnp.float32
        batch_size = 2
        seq_len = 12
        prefill_len = seq_len - 2

        with config.mesh:
            model = ed.NemotronHForCausalLM(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(11),
            )
            model.eval()

            cache = model.init_cache(batch_size=batch_size, max_length=seq_len + 4)
            assert isinstance(cache, HybridCache)
            assert len(cache.views) == config.num_hidden_layers
            for idx, block_type in enumerate(config.layers_block_type):
                view = cache.views[idx]
                if block_type == "linear_attention":
                    assert isinstance(view, RecurrentCacheView)
                    assert view.recurrent_state.dtype == jnp.float32
                    assert view.conv_state.shape == (batch_size, config.mamba_conv_dim, config.conv_kernel)
                    assert view.recurrent_state.shape == (
                        batch_size,
                        config.mamba_num_heads,
                        config.mamba_head_dim,
                        config.ssm_state_size,
                    )
                elif block_type == "full_attention":
                    assert isinstance(view, TransformerCacheView)
                else:
                    assert view is None, f"Stateless block {block_type!r} at layer {idx} must have None cache view."

            rng = np.random.default_rng(19)
            tokens = jnp.asarray(rng.integers(0, config.vocab_size, size=(batch_size, seq_len)), dtype=jnp.int32)

            full_out = model(
                input_ids=tokens,
                output_hidden_states=True,
                output_router_logits=True,
            )
            assert full_out.logits.shape == (batch_size, seq_len, config.vocab_size)
            assert len(full_out.hidden_states) == config.num_hidden_layers + 1
            assert len(full_out.router_logits) == sum(bt == "moe" for bt in config.layers_block_type)

            # Prefill first prefill_len tokens, then decode two tokens one by one
            prefill_out = model(
                input_ids=tokens[:, :prefill_len],
                past_key_values=cache,
            )
            np.testing.assert_allclose(
                np.asarray(prefill_out.logits),
                np.asarray(full_out.logits[:, :prefill_len, :]),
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
                    np.asarray(step_out.logits[:, 0, :]),
                    np.asarray(full_out.logits[:, step, :]),
                    atol=1e-4,
                    rtol=1e-4,
                )

    def test_gradient_flow_all_block_types_and_latent_moe(self, small_model_config):
        """Verify finite, non-zero gradients flow through Mamba-2, NoPE GQA, dense MLP, and LatentMoE."""
        config = _make_lightning_all_blocks_config(small_model_config)
        config.moe_latent_size = 48
        config = setup_config(config, small_model_config)

        with config.mesh:
            model = ed.NemotronHForCausalLM(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(23),
            )
            graphdef, params, rest = model.split_module()

            rng = np.random.default_rng(29)
            input_ids = jnp.asarray(rng.integers(0, config.vocab_size, size=(2, 16)), dtype=jnp.int32)
            labels = jnp.roll(input_ids, shift=-1, axis=-1)

            def loss_fn(p):
                bound = spx.bind(graphdef, p.merge(rest, copy=False))
                logits = bound(input_ids=input_ids).logits
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1).squeeze(-1)
                return jnp.mean(nll)

            loss, grads = jax.value_and_grad(loss_fn)(params)
            assert bool(jnp.isfinite(loss)), f"Non-finite training loss: {loss}"

            flat_grads = [
                (jax.tree_util.keystr(path), grad_leaf)
                for path, grad_leaf in jax.tree_util.tree_flatten_with_path(grads)[0]
            ]
            for path_str, grad_leaf in flat_grads:
                assert bool(jnp.isfinite(grad_leaf).all()), f"Non-finite gradient at {path_str}"

            required_substrings = (
                "embeddings",
                "in_proj",
                "conv1d",
                "A_log",
                "dt_bias",
                "fc1_latent_proj",
                "fc2_latent_proj",
                "experts",
                "shared_experts",
                "o_proj",
                "lm_head",
            )
            for marker in required_substrings:
                matched = [float(jnp.linalg.norm(g)) for path_str, g in flat_grads if marker in path_str]
                assert matched, f"Missing expected parameter group containing {marker!r}."
                assert any(norm > 0.0 for norm in matched), f"Zero gradient across {marker!r} parameters."

    def test_esurge_operations_cache_init(self, small_model_config):
        """Verify eSurge HybridCache initialization (Recurrent + RaggedPages + None for MoE/MLP)."""
        from easydel.caching import RaggedPagesCacheConfig, RaggedPagesCacheView

        config = _make_lightning_all_blocks_config(small_model_config)
        config.moe_latent_size = 48
        config.attn_mechanism = "ragged_page_attention_v3"
        config.sharding_axis_dims = (1, 1, 1, 1, 1, 1)

        with config.mesh:
            model = ed.NemotronHForCausalLM(
                config=config,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(31),
            )
            cache_info = model.get_operations_cache_info()
            assert cache_info.is_hybrid_model
            assert cache_info.requires_hybrid_cache
            assert cache_info.num_attention_layers == 1
            assert cache_info.num_recurrent_layers == 1

            view_map = model.get_operations_cache_view()
            assert issubclass(view_map[0], RecurrentCacheView)
            assert 1 not in view_map  # MoE is stateless
            assert issubclass(view_map[2], RaggedPagesCacheView)
            assert 3 not in view_map  # MLP is stateless

            ragged_cfg = RaggedPagesCacheConfig(
                num_hidden_layers=1,
                max_model_length=128,
                num_kv_heads=config.num_key_value_heads,
                logical_num_kv_heads=config.num_key_value_heads,
                k_headdim=config.head_dim,
                v_headdim=config.head_dim,
                page_size=16,
                num_pages=16,
                max_num_pages_per_req=8,
                version="v3",
                _kvdtype_str="bf16",
            )
            cache = model.init_operations_cache(
                batch_size=2,
                max_length=128,
                page_size=16,
                dtype=jnp.bfloat16,
                ragged_config=ragged_cfg,
            )
            assert isinstance(cache, HybridCache)
            assert len(cache.views) == config.num_hidden_layers
            assert isinstance(cache.views[0], RecurrentCacheView)
            assert cache.views[0].recurrent_state.dtype == jnp.float32
            assert cache.views[0].conv_state.shape == (2, config.mamba_conv_dim, config.conv_kernel)
            assert cache.views[0].recurrent_state.shape == (
                2,
                config.mamba_num_heads,
                config.mamba_head_dim,
                config.ssm_state_size,
            )
            assert cache.views[1] is None
            assert isinstance(cache.views[2], RaggedPagesCacheView)
            assert cache.views[3] is None

    @pytest.mark.parametrize("num_kv_heads", [4, 2])
    def test_tp4_sharding_parity(self, num_kv_heads, small_model_config):
        """Verify 4-chip TP=4 sharding parity vs TP=1 across Mamba-2, NoPE GQA, LatentMoE, and MLP."""
        if len(jax.devices()) < 4:
            pytest.skip(f"Requires >= 4 accelerator devices for tp=4 test, found {len(jax.devices())}.")

        def _build_cfg(sharding_dims):
            cfg = _make_lightning_all_blocks_config(small_model_config)
            cfg.num_attention_heads = 8
            cfg.num_key_value_heads = num_kv_heads
            cfg.head_dim = 32
            cfg.moe_latent_size = 48
            cfg.sharding_axis_dims = sharding_dims
            cfg.attn_mechanism = "vanilla"
            cfg.attn_dtype = jnp.float32
            return cfg

        cfg_tp1 = _build_cfg((1, 1, 1, 1, 1, 1))
        cfg_tp4 = _build_cfg((1, 1, 1, 1, 4, 1))

        # Load both TP=1 and TP=4 from the same HF state dict so TP-interleaved fused QKV
        # projections are constructed cleanly for each mesh topology.
        hf_model = create_hf_model(transformers.NemotronHForCausalLM, cfg_tp1)
        hf_sd = hf_model.state_dict()

        rng = np.random.default_rng(41 + num_kv_heads)
        input_ids_np = rng.integers(0, cfg_tp1.vocab_size, size=(2, 12), dtype=np.int32)
        input_ids = jnp.asarray(input_ids_np, dtype=jnp.int32)

        with cfg_tp1.mesh:
            m_tp1 = ed.NemotronHForCausalLM.lazy_init(
                config=cfg_tp1,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(37),
            )
            m_tp1 = ed.traversals.merge_model_and_tree(
                m_tp1, tree=m_tp1.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            )
            m_tp1.eval()
            m_tp1 = m_tp1.shard_model()
            logits_tp1 = np.asarray(m_tp1(input_ids=input_ids).logits)

        with cfg_tp4.mesh:
            m_tp4 = ed.NemotronHForCausalLM.lazy_init(
                config=cfg_tp4,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(99),
            )
            m_tp4 = ed.traversals.merge_model_and_tree(
                m_tp4, tree=m_tp4.transform_fn({k: v.clone() for k, v in hf_sd.items()})
            )
            m_tp4.eval()
            m_tp4 = m_tp4.shard_model()

            # Verify TP=4 actually shards weights across the 4-device tp axis
            assert "tp" in m_tp4.model.layers[0].mixer.in_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[1].mixer.fc1_latent_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[2].mixer.o_proj.weight.value.sharding.spec
            assert "tp" in m_tp4.model.layers[3].mixer.up_proj.weight.value.sharding.spec

            logits_tp4 = np.asarray(m_tp4(input_ids=input_ids).logits)

        np.testing.assert_allclose(logits_tp4, logits_tp1, atol=1e-3, rtol=1e-3)

    def test_generation(self, nano_config, small_model_config):
        """Verify autoregressive generation end-to-end with HybridCache."""
        tester = CausalLMTester()
        result = tester.test_generation(
            module_name="nemotron_h",
            hf_class=transformers.NemotronHForCausalLM,
            config=nano_config,
            small_model_config=small_model_config,
            max_new_tokens=16,
        )
        assert result.success, f"Nemotron-H generation failed: {result.error_message}"


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
