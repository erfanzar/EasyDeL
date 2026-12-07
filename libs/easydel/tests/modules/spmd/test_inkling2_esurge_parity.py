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

"""Accelerator numerical parity tests for Inkling 2 / Inkling 2 Loop eSurge serving.

Covers:
- Native ``HybridCache`` + ``ParallelHybridCacheView`` dense ``init_cache()``
  allocation and prefill/decode parity against stateless forward (flat & looped).
- Packed eSurge ``RaggedPagesMetadata`` + ``relative_bias_ragged_page_attention``
  logit parity against dense ``HybridCache`` across prefill, decode, mixed
  continuous batching, multi-request slot isolation, and heterogeneous SWA/full
  KV geometry (flat & looped).
- VLM ``image_embeds`` == ``image_features`` == ``pixel_values`` parity and
  ``Inkling2ImageExpander`` patch-grid integration.

These tests execute JAX numerics and therefore run only on an accelerator
(TPU/GPU), enforced by ``libs/easydel/tests/conftest.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.caching import (
    HybridCache,
    ParallelHybridCacheView,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheView,
    TransformerCacheView,
)
from easydel.modules.inkling2 import (
    Inkling2Config,
    Inkling2ForCausalLM,
    Inkling2ForConditionalGeneration,
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
    Inkling2VisionConfig,
)
from spectrax import common_types


def _perturb_zero_init_params(model: spx.Module, seed: int = 0) -> None:
    """Break zero-init symmetry on attention-residual queries & dynamic conv static weights."""
    rng = np.random.default_rng(seed)
    for path, var in spx.iter_variables(model):
        if not isinstance(var, spx.Parameter):
            continue
        name = ".".join(str(p) for p in path)
        if any(
            key in name
            for key in (
                "attention_input.query",
                "mlp_input.query",
                "final_input.query",
                "message_input.query",
                "static_weight",
                "e_score_correction_bias",
            )
        ):
            vals = rng.normal(0.0, 0.15, size=var.value.shape).astype(np.float32)
            var.value = jnp.asarray(vals, dtype=var.value.dtype)


def _tiny_flat_config(**overrides) -> Inkling2TextConfig:
    defaults = dict(
        vocab_size=64,
        unpadded_vocab_size=50,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=4,
        d_rel=4,
        rel_extent=4,
        log_scaling_n_floor=2,
        log_scaling_alpha=0.15,
        max_position_embeddings=64,
        conv_kernel_size=3,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        route_scale=2.0,
        n_layers_per_attn_res_block=2,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    defaults.update(overrides)
    return Inkling2TextConfig(**defaults)


def _tiny_loop_config(**overrides) -> Inkling2LoopTextConfig:
    defaults = dict(
        vocab_size=64,
        unpadded_vocab_size=50,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=4,
        d_rel=4,
        rel_extent=4,
        log_scaling_n_floor=2,
        log_scaling_alpha=0.15,
        max_position_embeddings=64,
        conv_kernel_size=3,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        route_scale=2.0,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        attn_dtype=jnp.float32,
        kvdtype=jnp.float32,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )
    defaults.update(overrides)
    return Inkling2LoopTextConfig(**defaults)


def _tiny_vision_config(text_hidden_size: int = 32) -> Inkling2VisionConfig:
    return Inkling2VisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=3,
        num_channels=3,
        patch_size=4,
        spatial_merge_size=2,
        posemb_grid_size=4,
        projection_hidden_dim=32,
        projector_bias=False,
        text_hidden_size=text_hidden_size,
        sharding_axis_dims=(1, 1, 1, 1, 1, 1),
    )


def _init_paged_hybrid_cache(
    model: Inkling2ForCausalLM,
    *,
    num_slots: int,
    num_pages: int = 16,
    page_size: int = 16,
    max_model_length: int = 64,
    dtype: jnp.dtype = jnp.float32,
) -> HybridCache:
    """Allocate a ``HybridCache`` of ``ParallelHybridCacheView(RaggedPagesCacheView, RecurrentCacheView)``."""
    cfg = model.config.get_text_config()
    views: list[ParallelHybridCacheView] = []
    with cfg.mesh:
        for slot in range(cfg.num_cache_layers):
            kv_heads, kv_dim = cfg.layer_kv_shape(slot)
            rp_cfg = RaggedPagesCacheConfig.create(
                mesh=cfg.mesh,
                runtime_sharding_resolver=cfg.runtime_sharding_resolver,
                kvdtype=dtype,
                num_hidden_layers=cfg.num_cache_layers,
                num_kv_heads=kv_heads,
                max_model_length=max_model_length,
                kv_head_dim_size=kv_dim,
                hbm_utilization=0.1,
                page_size=page_size,
                version="v3",
                max_cache_tokens=num_pages * page_size,
            )
            rp_cfg.num_pages = num_pages
            rp_view = RaggedPagesCacheView.init(
                config=rp_cfg,
                layer_index=slot,
                mesh=cfg.mesh,
                runtime_sharding_resolver=cfg.runtime_sharding_resolver,
            )
            rec_cfg = model.create_recurrent_cache_config(batch_size=num_slots, layer_idx=slot)
            rec_view = RecurrentCacheView.init(
                config=rec_cfg,
                layer_index=slot,
                dtype=jnp.float32,
            )
            views.append(ParallelHybridCacheView(transformer=rp_view, recurrent=rec_view, layer_index=slot))
    return HybridCache(views=views)


def _make_packed_metadata(
    *,
    req_lengths: list[int],
    context_lens: list[int],
    pages_tables: list[list[int]],
    positions: list[int],
    state_indices: list[int],
    max_num_reqs: int,
    max_pages_per_req: int,
    total_tokens_padded: int,
    page_size: int = 16,
) -> RaggedPagesMetadata:
    """Build single-group ``RaggedPagesMetadata`` for packed continuous-batching parity tests."""
    num_reqs = len(req_lengths)
    qsl = np.zeros((max_num_reqs + 1,), dtype=np.int32)
    cur = 0
    for i, length in enumerate(req_lengths):
        qsl[i] = cur
        cur += length
    qsl[num_reqs:] = cur

    ctx = np.zeros((max_num_reqs,), dtype=np.int32)
    ctx[:num_reqs] = context_lens

    pt = np.zeros((max_num_reqs, max_pages_per_req), dtype=np.int32)
    for i, row in enumerate(pages_tables):
        pt[i, : len(row)] = row

    pos = np.zeros((total_tokens_padded,), dtype=np.int32)
    pos[: len(positions)] = positions

    slots = np.zeros((max_num_reqs,), dtype=np.int32)
    slots[:num_reqs] = state_indices

    decode_end = sum(1 for ln in req_lengths if ln == 1)
    dist = np.array([decode_end, num_reqs, num_reqs], dtype=np.int32)

    return RaggedPagesMetadata(
        pages_tables=jnp.asarray(pt),
        context_lens=jnp.asarray(ctx),
        query_start_loc=jnp.asarray(qsl),
        num_seqs=jnp.asarray([num_reqs], dtype=jnp.int32),
        position_ids=jnp.asarray(pos),
        request_distribution=jnp.asarray(dist),
        recurrent_state_indices=jnp.asarray(slots),
        version="v3",
        page_size=page_size,
    )


class TestInkling2HybridCacheDenseParity:
    """Verify native ``HybridCache(ParallelHybridCacheView)`` allocation and prefill+decode parity."""

    @pytest.mark.parametrize(
        "model_cls,cfg_fn",
        [
            (Inkling2ForCausalLM, _tiny_flat_config),
            (Inkling2LoopForCausalLM, _tiny_loop_config),
        ],
    )
    def test_native_hybrid_cache_init_and_prefill_decode_parity(self, model_cls, cfg_fn):
        cfg = cfg_fn()
        with jax.default_matmul_precision("highest"):
            model = model_cls(
                cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(101),
            )
            _perturb_zero_init_params(model, seed=101)

            cache = model.init_cache(batch_size=1, max_length=16)
            assert isinstance(cache, HybridCache)
            assert len(cache.views) == cfg.num_cache_layers
            for slot, view in enumerate(cache.views):
                assert isinstance(view, ParallelHybridCacheView)
                assert isinstance(view.transformer, TransformerCacheView)
                assert isinstance(view.recurrent, RecurrentCacheView)
                assert view.recurrent.recurrent_state is None
                assert isinstance(view.recurrent.conv_state, tuple)
                expected_dims = cfg.layer_conv_dims(slot)
                assert len(view.recurrent.conv_state) == len(expected_dims)
                for buf, dim in zip(view.recurrent.conv_state, expected_dims, strict=True):
                    assert buf.dtype == jnp.float32
                    assert buf.shape == (1, dim, cfg.conv_kernel_size)
                assert view.recurrent.metadata.conv_slices == cfg.layer_conv_slices(slot)
                assert view.recurrent.metadata.conv_buffer_dims == expected_dims
                assert view.recurrent.metadata.conv_buffer_shard_head_axes == cfg.layer_conv_shard_head_axes(slot)

            input_ids = jnp.array([[2, 9, 4, 15, 7, 11, 3]], dtype=jnp.int32)
            full_out = model(input_ids=input_ids)
            assert full_out.logits.shape == (1, 7, cfg.unpadded_vocab_size)
            assert full_out.logits.dtype == jnp.float32

            prefill = model(input_ids=input_ids[:, :4], past_key_values=cache, mode=common_types.MODE_PREFILL)
            assert isinstance(prefill.past_key_values, HybridCache)
            np.testing.assert_allclose(
                np.asarray(prefill.logits), np.asarray(full_out.logits[:, :4]), rtol=1e-4, atol=1e-4
            )

            cur_cache = prefill.past_key_values
            for step in range(4, 7):
                step_out = model(
                    input_ids=input_ids[:, step : step + 1],
                    past_key_values=cur_cache,
                    mode=common_types.MODE_DECODE,
                )
                assert isinstance(step_out.past_key_values, HybridCache)
                cur_cache = step_out.past_key_values
                np.testing.assert_allclose(
                    np.asarray(step_out.logits),
                    np.asarray(full_out.logits[:, step : step + 1]),
                    rtol=1e-4,
                    atol=1e-4,
                )


class TestInkling2EsurgeRaggedPagedParity:
    """Verify packed eSurge ``relative_bias_ragged_page_attention`` parity against dense ``HybridCache``."""

    @pytest.mark.parametrize(
        "model_cls,cfg_fn,extra_kw",
        [
            (Inkling2ForCausalLM, _tiny_flat_config, {}),
            (
                Inkling2ForCausalLM,
                _tiny_flat_config,
                {"swa_num_key_value_heads": 1, "swa_head_dim": 16, "num_key_value_heads": 2, "head_dim": 16},
            ),
            (Inkling2LoopForCausalLM, _tiny_loop_config, {}),
        ],
    )
    def test_multi_request_packed_prefill_mixed_decode_matches_dense_reference(self, model_cls, cfg_fn, extra_kw):
        dense_cfg = cfg_fn(**extra_kw)
        paged_cfg = cfg_fn(attn_mechanism="relative_bias_ragged_page_attention", **extra_kw)

        with jax.default_matmul_precision("highest"):
            dense_model = model_cls(
                dense_cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(202),
            )
            _perturb_zero_init_params(dense_model, seed=202)

            # Share exact weights between dense and paged graphs.
            paged_model = model_cls(
                paged_cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(202),
            )
            _, dense_state = spx.export(dense_model)
            paged_gdef, _ = spx.export(paged_model)
            paged_model = spx.bind(paged_gdef, dense_state)

            # Two independent sequences with different lengths (> sliding_window_size=4) to exercise both
            # sliding-window eviction/masking and full-attention log-scaling + dynamic convs + slot isolation.
            seq_a = np.array([[3, 7, 11, 2, 19, 5, 13]], dtype=np.int32)  # len 7
            seq_b = np.array([[6, 12, 4, 18, 9, 1]], dtype=np.int32)  # len 6

            ref_a = np.asarray(dense_model(input_ids=jnp.asarray(seq_a)).logits)[0]
            ref_b = np.asarray(dense_model(input_ids=jnp.asarray(seq_b)).logits)[0]

            # Packed continuous batching across 4 pool slots (req A -> slot 2, req B -> slot 0, slots 1 & 3 idle).
            paged_cache = _init_paged_hybrid_cache(
                paged_model, num_slots=4, num_pages=16, page_size=16, max_model_length=64
            )

            # Step 1: Simultaneous packed prefill of A[:5] and B[:4] with 3 trailing pad tokens (bucket T=12).
            packed_ids_1 = np.zeros((1, 12), dtype=np.int32)
            packed_ids_1[0, 0:5] = seq_a[0, :5]
            packed_ids_1[0, 5:9] = seq_b[0, :4]
            meta_1 = _make_packed_metadata(
                req_lengths=[5, 4],
                context_lens=[5, 4],
                pages_tables=[[1], [2]],
                positions=[0, 1, 2, 3, 4, 0, 1, 2, 3],
                state_indices=[2, 0],
                max_num_reqs=4,
                max_pages_per_req=2,
                total_tokens_padded=12,
            )
            out_1 = paged_model(
                input_ids=jnp.asarray(packed_ids_1),
                position_ids=meta_1.position_ids[None, :],
                past_key_values=paged_cache,
                cache_metadata=meta_1,
            )
            assert isinstance(out_1.past_key_values, HybridCache)
            logits_1 = np.asarray(out_1.logits)[0]
            np.testing.assert_allclose(logits_1[0:5], ref_a[:5], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(logits_1[5:9], ref_b[:4], rtol=1e-3, atol=1e-3)

            # Idle recurrent conv slots (1 and 3) must remain exact zeros across all 4 buffers.
            for view in out_1.past_key_values.views:
                conv_state = view.recurrent.conv_state
                bufs = conv_state if isinstance(conv_state, tuple) else (conv_state,)
                for buf in bufs:
                    conv_np = np.asarray(buf)
                    np.testing.assert_array_equal(conv_np[1], 0.0)
                    np.testing.assert_array_equal(conv_np[3], 0.0)

            # Step 2: Mixed batch — 1-token decode for req B (pos 4) + 2-token chunked prefill for req A (pos 5..6).
            # Decode rows come first per RPAv3 request_distribution convention.
            packed_ids_2 = np.zeros((1, 8), dtype=np.int32)
            packed_ids_2[0, 0:1] = seq_b[0, 4:5]
            packed_ids_2[0, 1:3] = seq_a[0, 5:7]
            meta_2 = _make_packed_metadata(
                req_lengths=[1, 2],
                context_lens=[5, 7],
                pages_tables=[[2], [1]],
                positions=[4, 5, 6],
                state_indices=[0, 2],
                max_num_reqs=4,
                max_pages_per_req=2,
                total_tokens_padded=8,
            )
            out_2 = paged_model(
                input_ids=jnp.asarray(packed_ids_2),
                position_ids=meta_2.position_ids[None, :],
                past_key_values=out_1.past_key_values,
                cache_metadata=meta_2,
            )
            logits_2 = np.asarray(out_2.logits)[0]
            np.testing.assert_allclose(logits_2[0:1], ref_b[4:5], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(logits_2[1:3], ref_a[5:7], rtol=1e-3, atol=1e-3)

            # Step 3: Pure decode for req B (pos 5) verifying final token matches dense reference
            # under both standard mode and eSurge inference + single_token_rows fast paths.
            from easydel.infra.sharding import single_token_rows
            from easydel.utils.inference_mode import set_inference_mode

            packed_ids_3 = np.zeros((1, 4), dtype=np.int32)
            packed_ids_3[0, 0:1] = seq_b[0, 5:6]
            meta_3 = _make_packed_metadata(
                req_lengths=[1],
                context_lens=[6],
                pages_tables=[[2]],
                positions=[5],
                state_indices=[0],
                max_num_reqs=4,
                max_pages_per_req=2,
                total_tokens_padded=4,
            )
            # Copy past_key_values before running out_3 since in-place buffer aliasing donates input cache arrays.
            pkv_for_fast = jax.tree.map(
                lambda a: jnp.array(a, copy=True) if isinstance(a, jax.Array) else a,
                out_2.past_key_values,
            )
            out_3 = paged_model(
                input_ids=jnp.asarray(packed_ids_3),
                position_ids=meta_3.position_ids[None, :],
                past_key_values=out_2.past_key_values,
                cache_metadata=meta_3,
            )
            np.testing.assert_allclose(np.asarray(out_3.logits)[0, 0:1], ref_b[5:6], rtol=1e-3, atol=1e-3)

            with set_inference_mode(True), single_token_rows(True):
                out_3_fast = paged_model(
                    input_ids=jnp.asarray(packed_ids_3),
                    position_ids=meta_3.position_ids[None, :],
                    past_key_values=pkv_for_fast,
                    cache_metadata=meta_3,
                )
            np.testing.assert_allclose(
                np.asarray(out_3_fast.logits)[0, 0:1],
                np.asarray(out_3.logits)[0, 0:1],
                rtol=1e-4,
                atol=1e-4,
            )


class TestInkling2InferenceOptimizationContracts:
    """Pure-Python contract checks for Inkling 2 inference optimizations (zero array compute)."""

    @pytest.mark.cpu_ok
    def test_multi_buffer_recurrent_cache_config_and_execution_manager_roundtrip(self):
        import types

        from easydel.caching.recurrent.cache import RecurrentCacheConfig
        from easydel.inference.esurge.runners.execution_manager import (
            _reassemble_conv_state_updates,
            _recurrent_leaf_entries,
        )
        from spectrax import PartitionAxis

        cfg = Inkling2LoopTextConfig()
        assert cfg.total_vocab_size is None
        assert cfg.layer_conv_shard_head_axes(0) == (True, True, False, False)

        dims = cfg.layer_conv_dims(0)
        rcfg = RecurrentCacheConfig.create(
            num_hidden_layers=cfg.num_cache_layers,
            partition_axis=PartitionAxis(),
            batch_size=16,
            conv_dim=sum(dims),
            conv_kernel_size=cfg.conv_kernel_size,
            recurrent_state_shape=None,
            conv_shard_head_axis=False,
            conv_slices=cfg.layer_conv_slices(0),
            conv_buffer_dims=dims,
            conv_buffer_shard_head_axes=cfg.layer_conv_shard_head_axes(0),
        )
        assert rcfg.conv_buffer_dims == dims
        assert rcfg.conv_buffer_shard_head_axes == (True, True, False, False)

        tp8_mesh = types.SimpleNamespace(
            shape={"dp": 1, "fsdp": 1, "ep": 1, "tp": 8, "sp": 1},
            axis_names=("dp", "fsdp", "ep", "tp", "sp"),
        )
        monolithic = RecurrentCacheConfig.create(
            num_hidden_layers=cfg.num_cache_layers,
            partition_axis=PartitionAxis(),
            batch_size=16,
            conv_dim=sum(dims),
            conv_kernel_size=cfg.conv_kernel_size,
            recurrent_state_shape=None,
            conv_shard_head_axis=False,
            conv_slices=cfg.layer_conv_slices(0),
        )
        assert rcfg.bytes_per_device(dtype=jnp.float32, mesh=tp8_mesh) < monolithic.bytes_per_device(
            dtype=jnp.float32, mesh=tp8_mesh
        )

        # ExecutionManager expands tuple conv_state into indexed leaves and reassembles cleanly.
        bufs = tuple(types.SimpleNamespace(shape=(8, d, 4)) for d in dims)
        fake_rec = RecurrentCacheView(
            conv_state=bufs,  # type: ignore[arg-type]
            recurrent_state=None,
            positions=None,
            seqlen_offset=None,  # type: ignore[arg-type]
            metadata=rcfg,
            layer_index=0,
        )
        entries = _recurrent_leaf_entries([fake_rec])
        assert len(entries) == 1
        _idx, _rec, leaves, n_slots = entries[0]
        assert n_slots == 8
        assert [name for name, arr in leaves if arr is not None] == [
            "conv_state:0",
            "conv_state:1",
            "conv_state:2",
            "conv_state:3",
        ]
        replaced_bufs = tuple(types.SimpleNamespace(shape=(8, d, 4), tag=i) for i, d in enumerate(dims))
        updates = {f"conv_state:{i}": replaced_bufs[i] for i in range(4)}
        reassembled = _reassemble_conv_state_updates(fake_rec, updates)
        assert reassembled == {"conv_state": replaced_bufs}

    @pytest.mark.cpu_ok
    def test_spmd_dp_allowlist_and_bootstrap_relative_bias_detection(self, tmp_path, monkeypatch):
        import json
        import types

        import easydel.inference.esurge.runners.model_runner as model_runner_mod
        from easydel.inference.esurge.engine.bootstrap import _local_config_uses_relative_bias
        from easydel.inference.esurge.runners.model_runner import eSurgeRunner

        monkeypatch.setattr(model_runner_mod.jax, "default_backend", lambda: "tpu")

        # _validate_spmd_dp_support accepts relative_bias_ragged_page_attention.
        fake_runner = object.__new__(eSurgeRunner)
        fake_runner.metadata = types.SimpleNamespace(data_parallel_size=2, get_max_num_seqs=lambda: 8)
        fake_runner.pipeline_plan = types.SimpleNamespace(is_enabled=False)
        fake_runner.drafter = None
        fake_runner.max_num_reqs = 8
        fake_runner._validate_spmd_dp_support(attn_mechanism="relative_bias_ragged_page_attention")

        # Local config.json peek detects inkling2 / inkling2_loop without touching network.
        for model_type, expected in (("inkling2_loop", True), ("inkling2", True), ("llama", False)):
            model_dir = tmp_path / model_type
            model_dir.mkdir()
            (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
            assert _local_config_uses_relative_bias(str(model_dir)) is expected
        assert _local_config_uses_relative_bias("nonexistent-repo-id") is False

    def test_tp_padded_lm_head_weight_hot_swap_refreshes_graphstate(self):
        """``update_model_weights`` keeps TP-padded ``lm_head`` graphdef and graphstate in sync."""
        import types

        from easydel.inference.esurge.esurge_engine import eSurge
        from easydel.inference.esurge.runners.model_runner import eSurgeRunner

        ndevices = jax.device_count()
        if ndevices < 2:
            pytest.skip("Requires >=2 accelerator devices to test TP-padded lm_head hot-swap.")
        tp = 2
        cfg = _tiny_flat_config(
            vocab_size=64,
            unpadded_vocab_size=51,  # 51 % 2 != 0, 64 % 2 == 0 -> triggers TP lm_head padding
            sharding_axis_dims=(1, 1, -1, 1, tp, 1),
        )
        with cfg.mesh:
            model = Inkling2ForCausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(7))
            model = model.shard_model()
            assert eSurge._model_overrides_esurge_graphdef(model) is True
            assert tuple(model.lm_head.weight.value.shape) == (cfg.hidden_size, 51)

            # Simulate an unpadded weight refresh arriving as (graphdef, graphstate, graphother).
            gd_raw, gs_raw, go_raw = model.split_module()
            captured: dict[str, object] = {}

            fake_runner = object.__new__(eSurgeRunner)
            fake_runner.requests = {}
            fake_runner.vlm = None
            fake_runner.spec = None
            fake_runner._side_input_provider = None
            fake_runner._pre_async_results = None
            fake_runner._spec_carry = None
            fake_runner._spec_recorded_this_step = False
            fake_runner.executor_manager = types.SimpleNamespace(
                update_graphs=lambda **kw: captured.update(kw),
                drop_recurrent_snapshots=lambda: None,
                reset_recurrent_bases=lambda: None,
            )

            fake_runner.update_model_weights(
                graphdef=gd_raw,
                graphstate=gs_raw,
                graphother=go_raw,
                reset_state=False,
            )

            updated_model = captured["model"]
            updated_gs = captured["graphstate"]
            assert int(updated_model.config.total_vocab_size) == 64
            lm_w_leaves = [v for k, v in updated_gs.flatten().items() if k.endswith("lm_head.weight")]
            assert len(lm_w_leaves) == 1
            assert tuple(lm_w_leaves[0].shape) == (cfg.hidden_size, 64)
            # Padded tail columns must be exact zeros and masked to -inf in logits.
            np.testing.assert_array_equal(np.asarray(lm_w_leaves[0])[:, 51:], 0.0)
            batch_rows = max(1, ndevices // tp)
            logits = updated_model.compute_lm_logits(jnp.ones((batch_rows, 2, cfg.hidden_size), dtype=jnp.float32))
            assert tuple(logits.shape) == (batch_rows, 2, 64)
            assert bool(jnp.all(jnp.isneginf(logits[..., 51:])))
            assert bool(jnp.all(jnp.isfinite(logits[..., :51])))

    def test_multi_device_ep_single_token_decode_short_conv_shard_map(self):
        """Multi-device EP decode wraps Pallas ``ragged_short_conv_decode`` in ``shard_map`` without Mosaic errors."""
        from easydel.infra.sharding import single_token_rows
        from easydel.utils.inference_mode import set_inference_mode

        ndevices = jax.device_count()
        if ndevices < 2:
            pytest.skip("Requires >=2 accelerator devices to exercise multi-device EP shard_map.")

        cfg = _tiny_flat_config(
            hidden_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            swa_num_attention_heads=2,
            swa_num_key_value_heads=1,
            swa_head_dim=128,
            n_routed_experts=max(4, ndevices),
            moe_intermediate_size=128,
            num_hidden_layers=2,
            n_layers_per_attn_res_block=2,
            attn_mechanism="relative_bias_ragged_page_attention",
            attn_dtype=jnp.bfloat16,
            kvdtype=jnp.bfloat16,
            sharding_axis_dims=(1, 1, 1, -1, 1, 1),
        )
        with cfg.mesh:
            model = Inkling2ForCausalLM(cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=spx.Rngs(11))
            model = model.shard_model().esurge_compatible_model
            cache = _init_paged_hybrid_cache(
                model,
                num_slots=4,
                num_pages=8,
                page_size=16,
                max_model_length=64,
                dtype=jnp.bfloat16,
            )
            meta = _make_packed_metadata(
                req_lengths=[1, 1],
                context_lens=[4, 6],
                pages_tables=[[1], [2]],
                positions=[3, 5],
                state_indices=[0, 1],
                max_num_reqs=4,
                max_pages_per_req=2,
                total_tokens_padded=2,
                page_size=16,
            )
            ids = jnp.array([[3, 7]], dtype=jnp.int32)
            gdef, gstate, gother = model.split_module()

            def _decode_step(gs, go, tok, pkv, md):
                with set_inference_mode(True), single_token_rows(True):
                    m = spx.bind(gdef, gs.merge(go, copy=False))
                    out = m(input_ids=tok, position_ids=md.position_ids[None, :], past_key_values=pkv, cache_metadata=md)
                    return out.logits

            logits = jax.jit(_decode_step)(gstate, gother, ids, cache, meta)
            assert tuple(logits.shape) == (1, 2, cfg.unpadded_vocab_size)
            assert bool(jnp.all(jnp.isfinite(logits)))


class TestInkling2VLMEsurgeParity:
    """Verify VLM ``image_embeds`` alias and ``Inkling2ImageExpander`` parity on accelerator."""

    @pytest.mark.parametrize(
        "cfg_cls,vlm_cls,text_fn",
        [
            (Inkling2Config, Inkling2ForConditionalGeneration, _tiny_flat_config),
            (Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, _tiny_loop_config),
        ],
    )
    def test_vlm_image_embeds_and_expander_parity(self, cfg_cls, vlm_cls, text_fn):
        tcfg = text_fn()
        vcfg = _tiny_vision_config(text_hidden_size=tcfg.hidden_size)
        vlm_cfg = cfg_cls(text_config=tcfg, vision_config=vcfg, image_token_id=60)
        vlm = vlm_cls(
            vlm_cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(303),
        )
        _perturb_zero_init_params(vlm, seed=303)

        expander = vlm.esurge_image_expander_builder()
        rng = np.random.default_rng(303)
        img = rng.integers(0, 256, size=(8, 16, 3), dtype=np.uint8)  # 1x2 = 2 merged tokens
        expanded = expander.expand([1, 60, 4, 9], [img])
        feat = expanded.features[0]

        ids = jnp.asarray([expanded.token_ids], dtype=jnp.int32)
        pixels = jnp.asarray(feat.pixel_values, dtype=jnp.float32)
        grid = feat.grid_thw

        out_pixels = vlm(input_ids=ids, pixel_values=pixels, image_grid_thw=grid)
        img_feats = vlm.get_image_features(pixels, image_grid_thw=grid)
        out_features = vlm(input_ids=ids, image_features=img_feats)
        out_embeds = vlm(input_ids=ids, image_embeds=img_feats)

        np.testing.assert_allclose(np.asarray(out_embeds.logits), np.asarray(out_pixels.logits), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_embeds.logits), np.asarray(out_features.logits), rtol=1e-5, atol=1e-5)

        embeds_a = vlm.compute_embedding(ids, image_features=img_feats)
        embeds_b, info_b = vlm.compute_embedding_with_info(ids, image_embeds=img_feats)
        assert info_b is None
        np.testing.assert_allclose(np.asarray(embeds_b), np.asarray(embeds_a), rtol=1e-6, atol=1e-6)
