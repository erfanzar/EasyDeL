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

"""Accelerator hardware tests for ``InferenceShardingBridge`` and rank-major GDN DP parity.

Must run on a multi-device TPU (or GPU) accelerator — intentionally NOT marked ``cpu_ok``.
"""

from __future__ import annotations

import os
import sys

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx


def _require_min_devices(min_devices: int) -> None:
    if jax.device_count() < min_devices:
        pytest.skip(f"Need at least {min_devices} accelerator devices, found {jax.device_count()}.")


def _to_host_np(arr: jax.Array) -> np.ndarray:
    """Gather a possibly multi-host sharded JAX array to a NumPy array on every process."""
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils

        return np.asarray(multihost_utils.process_allgather(arr, tiled=True))
    return np.asarray(arr)


def test_inference_sharding_bridge_same_tp_and_retp_llama_parity():
    """Verify FSDP+TP -> DP+TP (same TP and changed TP) with fused projections preserves exact logits."""
    _require_min_devices(4)
    from easydel.infra.mixins._inference_sharding import InferenceShardingBridge, sharding_dims_match

    n_dev = jax.device_count()
    train_dims = (1, 1, -1, 1, 2, 1)
    infer_same_tp_dims = (1, -1, 1, 1, 2, 1)
    infer_retp_dims = (1, -1, 1, 1, 4, 1)

    config = ed.LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=128,
        attn_mechanism="vanilla",
        sharding_axis_dims=train_dims,
        use_fused_qkv=True,
        use_fused_mlp=True,
    )
    with config.mesh:
        train_model = ed.LlamaForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        ).shard_model()

    assert sharding_dims_match(train_model, train_dims)
    assert not sharding_dims_match(train_model, infer_same_tp_dims)
    assert not sharding_dims_match(train_model, infer_retp_dims)

    input_ids = jnp.asarray([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=jnp.int32)
    with train_model.mesh:
        ref_logits = _to_host_np(train_model(input_ids=input_ids).logits)

    orig_mesh_shape = dict(train_model.config.mesh.shape)

    for target_dims, expected_tp in ((infer_same_tp_dims, 2), (infer_retp_dims, 4)):
        bridge = InferenceShardingBridge(train_model, sharding_axis_dims=target_dims)
        assert bridge.target_tp_size == expected_tp
        assert dict(bridge.infer_mesh.shape)["dp"] == n_dev // expected_tp
        assert dict(bridge.infer_mesh.shape)["fsdp"] == 1
        assert dict(bridge.infer_mesh.shape)["tp"] == expected_tp

        infer_model = bridge.build_inference_model(train_model)
        assert dict(train_model.config.mesh.shape) == orig_mesh_shape
        for leaf in jax.tree_util.tree_leaves(train_model.graphstate):
            if isinstance(leaf, jax.Array):
                assert not leaf.is_deleted()

        eval_gdef = infer_model.new_graphdef(attn_mechanism="vanilla")
        eval_model = infer_model.merge_module(eval_gdef, infer_model.graphstate, infer_model.graphother)
        with eval_model.mesh:
            infer_logits = _to_host_np(eval_model(input_ids=input_ids).logits)
        np.testing.assert_allclose(infer_logits, ref_logits, atol=5e-4, rtol=5e-4)

        _, gs, go = train_model.split_module()
        scaled_gs = jax.tree_util.tree_map(lambda x: x * 0.5 if isinstance(x, jax.Array) else x, gs)
        updated_src = train_model.merge_module(train_model.graphdef, scaled_gs, go)
        _, new_gs, new_go = bridge.transfer_components(updated_src)
        updated_eval = infer_model.merge_module(eval_gdef, new_gs, new_go)
        with updated_src.mesh:
            updated_ref = _to_host_np(updated_src(input_ids=input_ids).logits)
        with updated_eval.mesh:
            updated_infer = _to_host_np(updated_eval(input_ids=input_ids).logits)
        np.testing.assert_allclose(updated_infer, updated_ref, atol=5e-4, rtol=5e-4)


def test_inference_sharding_bridge_qwen35_hybrid_retp_parity():
    """Verify Qwen3.5 hybrid (GDN + full attention) fused projection TP conversion preserves logits."""
    _require_min_devices(4)
    from easydel.infra.mixins._inference_sharding import InferenceShardingBridge

    train_dims = (1, 1, -1, 1, 2, 1)
    infer_dims = (1, -1, 1, 1, 4, 1)

    config = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        max_position_embeddings=128,
        attn_mechanism="vanilla",
        sharding_axis_dims=train_dims,
    )
    with config.mesh:
        train_model = ed.Qwen3_5ForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        ).shard_model()

    input_ids = jnp.asarray([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=jnp.int32)
    with train_model.mesh:
        ref_logits = _to_host_np(train_model(input_ids=input_ids).logits)

    bridge = InferenceShardingBridge(train_model, sharding_axis_dims=infer_dims)
    infer_model = bridge.build_inference_model(train_model)
    eval_gdef = infer_model.new_graphdef(attn_mechanism="vanilla")
    eval_model = infer_model.merge_module(eval_gdef, infer_model.graphstate, infer_model.graphother)
    with eval_model.mesh:
        infer_logits = _to_host_np(eval_model(input_ids=input_ids).logits)

    np.testing.assert_allclose(infer_logits, ref_logits, atol=5e-4, rtol=5e-4)


def test_qwen35_esurge_inference_sharding_dp_decode_and_prefill_parity():
    """Verify end-to-end eSurge on Qwen3.5 hybrid with FSDP+TP -> DP+TP matches dp=1 greedy tokens."""
    _require_min_devices(4)
    if jax.default_backend() != "tpu":
        pytest.skip("Rank-major SPMD DP in eSurge is TPU-only.")

    from easydel.inference.sampling_params import SamplingParams

    try:
        from tests.inference.esurge.runtime_pass._tiny_runtime_common import load_test_tokenizer
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "runtime_pass"))
        from _tiny_runtime_common import load_test_tokenizer  # pyright: ignore[reportImplicitRelativeImport]

    tokenizer = load_test_tokenizer()
    n_dev = jax.device_count()
    dp_size = max(2, n_dev // 4) if n_dev >= 8 else max(2, n_dev // 2)
    tp_size = n_dev // dp_size
    train_dims = (1, 1, -1, 1, tp_size, 1)
    infer_dp_dims = (1, -1, 1, 1, tp_size, 1)
    infer_nodp_dims = (1, 1, -1, 1, tp_size, 1)

    config = ed.Qwen3_5TextConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=max(8, tp_size * 2),
        num_key_value_heads=max(4, tp_size),
        head_dim=128,
        linear_num_key_heads=max(4, tp_size),
        linear_num_value_heads=max(8, tp_size * 2),
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        kvdtype=jnp.float32,
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        attn_mechanism="ragged_page_attention_v3",
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        sharding_axis_dims=train_dims,
    )
    with config.mesh:
        train_model = ed.Qwen3_5ForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        ).shard_model()

    prompts_sparse = [
        [10, 20, 30, 40, 50, 60],
        [15, 25, 35, 45, 55, 65, 75, 85],
        [12, 22, 32, 42],
        [18, 28, 38, 48, 58, 68, 78, 88, 98],
    ]
    prompts_dense = [[10 + ((i * 7 + j * 11) % 90) for j in range(4 + (i % 6))] for i in range(dp_size + 4)]
    sp = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
    common_kwargs = dict(
        tokenizer=tokenizer,
        max_model_len=256,
        min_input_pad=max(8, dp_size),
        max_num_seqs=max(8, dp_size * 2),
        max_num_batched_tokens=128,
        hbm_utilization=0.05,
        page_size=16,
        max_cache_tokens=max(16384, dp_size * 1024),
        enable_prefix_caching=False,
        async_scheduling=False,
        overlap_execution=False,
        silent_mode=True,
    )

    eng_ref = train_model.get_esurge(**common_kwargs, sharding_axis_dims=infer_nodp_dims)
    try:
        ref_sparse_outs = eng_ref.generate(
            prompts=[""] * len(prompts_sparse),
            prompt_token_ids=prompts_sparse,
            sampling_params=sp,
            use_tqdm=False,
        )
        ref_sparse_tokens = [list(o.outputs[0].token_ids) for o in ref_sparse_outs]
        ref_dense_outs = eng_ref.generate(
            prompts=[""] * len(prompts_dense),
            prompt_token_ids=prompts_dense,
            sampling_params=sp,
            use_tqdm=False,
        )
        ref_dense_tokens = [list(o.outputs[0].token_ids) for o in ref_dense_outs]
    finally:
        eng_ref.pause()
        eng_ref.release_model_state(clear_compiled_cache=True)
        eng_ref.terminate()

    eng_dp = train_model.get_esurge(**common_kwargs, sharding_axis_dims=infer_dp_dims, data_parallelism_axis="dp")
    try:
        assert getattr(eng_dp, "_easydel_inference_sharding_bridge", None) is not None
        assert int(eng_dp.runner.metadata.data_parallel_size) == dp_size
        dp_sparse_outs = eng_dp.generate(
            prompts=[""] * len(prompts_sparse),
            prompt_token_ids=prompts_sparse,
            sampling_params=sp,
            use_tqdm=False,
        )
        dp_sparse_tokens = [list(o.outputs[0].token_ids) for o in dp_sparse_outs]
        assert dp_sparse_tokens == ref_sparse_tokens, f"DP sparse tokens {dp_sparse_tokens} != ref {ref_sparse_tokens}"

        eng_dp.pause()
        eng_dp.release_model_state(clear_compiled_cache=False)
        eng_dp2 = train_model.get_esurge(**common_kwargs, sharding_axis_dims=infer_dp_dims, data_parallelism_axis="dp")
        assert eng_dp2 is eng_dp
        dp_dense_outs = eng_dp2.generate(
            prompts=[""] * len(prompts_dense),
            prompt_token_ids=prompts_dense,
            sampling_params=sp,
            use_tqdm=False,
        )
        dp_dense_tokens = [list(o.outputs[0].token_ids) for o in dp_dense_outs]
        assert dp_dense_tokens == ref_dense_tokens, f"DP dense tokens {dp_dense_tokens} != ref {ref_dense_tokens}"
    finally:
        eng_dp.pause()
        eng_dp.release_model_state(clear_compiled_cache=True)
        eng_dp.terminate()


def test_qwen35_dp_multiturn_decode_snapshots_and_routing_parity():
    """Verify multi-turn Qwen3.5 hybrid parity with decode_prefix_snapshots + snapshot_aware_routing under SPMD DP."""
    _require_min_devices(4)
    if jax.default_backend() != "tpu":
        pytest.skip("Rank-major SPMD DP in eSurge is TPU-only.")

    from easydel.inference.sampling_params import SamplingParams

    try:
        from tests.inference.esurge.runtime_pass._tiny_runtime_common import load_test_tokenizer
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "runtime_pass"))
        from _tiny_runtime_common import load_test_tokenizer  # pyright: ignore[reportImplicitRelativeImport]

    tokenizer = load_test_tokenizer()
    n_dev = jax.device_count()
    dp_size = max(2, n_dev // 4) if n_dev >= 8 else max(2, n_dev // 2)
    tp_size = n_dev // dp_size
    train_dims = (1, 1, -1, 1, tp_size, 1)
    infer_dp_dims = (1, -1, 1, 1, tp_size, 1)

    config = ed.Qwen3_5TextConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=max(8, tp_size * 2),
        num_key_value_heads=max(4, tp_size),
        head_dim=128,
        linear_num_key_heads=max(4, tp_size),
        linear_num_value_heads=max(8, tp_size * 2),
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        kvdtype=jnp.float32,
        attn_dtype=jnp.float32,
        attn_softmax_dtype=jnp.float32,
        attn_mechanism="ragged_page_attention_v3",
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        sharding_axis_dims=train_dims,
    )
    with config.mesh:
        train_model = ed.Qwen3_5ForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(1),
        ).shard_model()

    # Cross multiple 16-token page boundaries on Turn 1, Turn 2, and Turn 3 across all DP ranks.
    num_prompts = dp_size + 4
    turn1_prompts = [[10 + ((i * 7 + j * 13) % 85) for j in range(18 + (i % 7))] for i in range(num_prompts)]
    obs1 = [[100 + ((i * 3 + j) % 20) for j in range(10)] for i in range(num_prompts)]
    obs2 = [[120 + ((i * 5 + j) % 20) for j in range(8)] for i in range(num_prompts)]
    sp_turn = SamplingParams(max_tokens=20, temperature=0.0, ignore_eos=True)

    base_kwargs = dict(
        tokenizer=tokenizer,
        max_model_len=256,
        min_input_pad=max(8, dp_size),
        max_num_seqs=max(8, dp_size * 2),
        max_num_batched_tokens=128,
        hbm_utilization=0.05,
        page_size=16,
        max_cache_tokens=max(16384, dp_size * 1024),
        sharding_axis_dims=infer_dp_dims,
        data_parallelism_axis="dp",
        async_scheduling=True,
        overlap_execution=True,
        silent_mode=True,
    )

    def _run_three_turns(engine):
        o1 = engine.generate(
            prompts=[""] * num_prompts, prompt_token_ids=turn1_prompts, sampling_params=sp_turn, use_tqdm=False
        )
        t1 = [list(o.outputs[0].token_ids) for o in o1]
        turn2_prompts = [p + g + obs for p, g, obs in zip(turn1_prompts, t1, obs1, strict=True)]
        o2 = engine.generate(
            prompts=[""] * num_prompts, prompt_token_ids=turn2_prompts, sampling_params=sp_turn, use_tqdm=False
        )
        t2 = [list(o.outputs[0].token_ids) for o in o2]
        turn3_prompts = [p + g + obs for p, g, obs in zip(turn2_prompts, t2, obs2, strict=True)]
        o3 = engine.generate(
            prompts=[""] * num_prompts, prompt_token_ids=turn3_prompts, sampling_params=sp_turn, use_tqdm=False
        )
        t3 = [list(o.outputs[0].token_ids) for o in o3]
        return t1, t2, t3

    eng_ref = train_model.get_esurge(**base_kwargs, enable_prefix_caching=False)
    try:
        ref_t1, ref_t2, ref_t3 = _run_three_turns(eng_ref)
    finally:
        eng_ref.pause()
        eng_ref.release_model_state(clear_compiled_cache=True)
        eng_ref.terminate()

    eng_snap = train_model.get_esurge(
        **base_kwargs,
        enable_prefix_caching=True,
        recurrent_prefix_snapshots=32,
        decode_prefix_snapshots=True,
        snapshot_aware_routing=True,
    )
    try:
        assert eng_snap.cache_config.recurrent_prefix_snapshots == 32
        assert eng_snap.cache_config.decode_prefix_snapshots is True
        assert eng_snap.cache_config.snapshot_aware_routing is True
        snap_t1, snap_t2, snap_t3 = _run_three_turns(eng_snap)
        assert snap_t1 == ref_t1, f"Turn 1 mismatch: {snap_t1} != {ref_t1}"
        assert snap_t2 == ref_t2, f"Turn 2 decode-snapshot mismatch: {snap_t2} != {ref_t2}"
        assert snap_t3 == ref_t3, f"Turn 3 chained decode-snapshot mismatch: {snap_t3} != {ref_t3}"

        # Pause/release/refresh must drop snapshots cleanly and still match Turn 1.
        eng_snap.pause()
        eng_snap.release_model_state(clear_compiled_cache=False)
        eng_snap2 = train_model.get_esurge(
            **base_kwargs,
            enable_prefix_caching=True,
            recurrent_prefix_snapshots=32,
            decode_prefix_snapshots=True,
            snapshot_aware_routing=True,
        )
        assert eng_snap2 is eng_snap
        post_t1 = [
            list(o.outputs[0].token_ids)
            for o in eng_snap2.generate(
                prompts=[""] * num_prompts, prompt_token_ids=turn1_prompts, sampling_params=sp_turn, use_tqdm=False
            )
        ]
        assert post_t1 == ref_t1
    finally:
        eng_snap.pause()
        eng_snap.release_model_state(clear_compiled_cache=True)
        eng_snap.terminate()
