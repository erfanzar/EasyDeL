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

"""Accelerator parity tests for EasyDeL's RelativeBiasRaggedPageAttn operation adapter."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.caching import (
    ParallelHybridCacheView,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheConfig,
    RecurrentCacheView,
)
from easydel.infra.sharding import AxisPolicy, RuntimeShardingResolver
from easydel.operations import OperationMetadata, OperationRegistry
from easydel.operations.kernels import RelativeBiasAttn, RelativeBiasRaggedPageAttn
from ejkernel.types import MaskInfo
from jax.sharding import Mesh
from spectrax.sharding import PartitionAxis


def _make_mesh_and_resolver(tp: int = 1):
    devices = jax.devices()[:tp]
    mesh = Mesh(np.asarray(devices).reshape(1, 1, 1, 1, tp, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    paxis = PartitionAxis()
    resolver = RuntimeShardingResolver(AxisPolicy.from_partition_axis(paxis))
    return mesh, paxis, resolver


def _init_ragged_view(
    *,
    mesh: Mesh,
    resolver: RuntimeShardingResolver,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    dtype,
    layer_index: int = 0,
) -> RaggedPagesCacheView:
    kv_head_shards = int(mesh.shape.get("tp", 1)) if num_kv_heads % int(mesh.shape.get("tp", 1)) == 0 else 1
    cfg = RaggedPagesCacheConfig(
        num_hidden_layers=2,
        max_model_length=num_pages * page_size,
        num_kv_heads=num_kv_heads,
        k_headdim=head_dim,
        v_headdim=head_dim,
        kv_head_shards=kv_head_shards,
        page_size=page_size,
        num_pages=num_pages,
        max_num_pages_per_req=num_pages,
        num_slices_per_kv_cache_update_page=1,
        max_num_tokens=num_pages * page_size,
        max_num_reqs=4,
        version="v3",
        _kvdtype_str=jnp.dtype(dtype).name,
    )
    return RaggedPagesCacheView.init(
        config=cfg,
        layer_index=layer_index,
        mesh=mesh,
        runtime_sharding_resolver=resolver,
    )


@pytest.mark.parametrize("sliding_window", [None, 24])
@pytest.mark.parametrize("wrap_parallel_hybrid", [False, True])
@pytest.mark.parametrize("use_4d", [False, True])
def test_relative_bias_rpa_prefill_then_decode_matches_dense_relative_bias_attn(
    sliding_window,
    wrap_parallel_hybrid,
    use_4d,
):
    """Multi-step prefill -> decode on RelativeBiasRaggedPageAttn matches dense RelativeBiasAttn."""
    mesh, paxis, resolver = _make_mesh_and_resolver(tp=1)
    dtype = jnp.bfloat16
    num_q_heads = 12
    num_kv_heads = 2
    head_dim = 128
    d_rel = 16
    rel_extent = 48
    page_size = 16
    prefill_len = 26
    decode_steps = 4
    total_len = prefill_len + decode_steps
    scale = head_dim**-0.5

    key = jax.random.PRNGKey(404 + (sliding_window or 0) + int(wrap_parallel_hybrid) * 11 + int(use_4d) * 3)
    kq, kk, kv, krs, krp, kaux = jax.random.split(key, 6)
    q_full = jax.random.normal(kq, (1, total_len, num_q_heads, head_dim), dtype=dtype) * 0.25
    k_full = jax.random.normal(kk, (1, total_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    v_full = jax.random.normal(kv, (1, total_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    rs_full = jax.random.normal(krs, (1, total_len, num_q_heads, d_rel), dtype=dtype) * 0.25
    rp = jax.random.normal(krp, (d_rel, rel_extent), dtype=dtype) * 0.25
    aux_full = jax.random.normal(kaux, (1, total_len, num_q_heads), dtype=jnp.float32) * 0.25

    with mesh:
        meta = OperationMetadata(
            runtime_dtype=dtype,
            runtime_softmax_dtype=jnp.float32,
            partition_axis=paxis,
        )
        dense_op = RelativeBiasAttn(meta)
        paged_op = OperationRegistry.create("relative_bias_ragged_page_attention", meta)
        assert isinstance(paged_op, RelativeBiasRaggedPageAttn)

        dense_res = dense_op(
            query=q_full,
            key=k_full,
            value=v_full,
            rel_states=rs_full,
            rel_proj=rp,
            softmax_aux=aux_full,
            mask_info=MaskInfo.from_segments(jnp.zeros((1, total_len), dtype=jnp.int32)),
            softmax_scale=scale,
            causal=True,
            sliding_window=sliding_window,
            platform="xla",
        )
        ref_out = np.asarray(dense_res.attention_outputs[0], np.float32)

        kv_view = _init_ragged_view(
            mesh=mesh,
            resolver=resolver,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_pages=8,
            page_size=page_size,
            dtype=dtype,
            layer_index=0,
        )
        if wrap_parallel_hybrid:
            rec_cfg = RecurrentCacheConfig.create(
                num_hidden_layers=2,
                partition_axis=paxis,
                batch_size=2,
                conv_dim=32,
                conv_kernel_size=4,
                recurrent_state_shape=None,
                conv_shard_head_axis=False,
            )
            rec_view = RecurrentCacheView.init(config=rec_cfg, layer_index=0, dtype=jnp.float32)
            cache_view: RaggedPagesCacheView | ParallelHybridCacheView = ParallelHybridCacheView(
                transformer=kv_view,
                recurrent=rec_view,
                layer_index=0,
            )
        else:
            cache_view = kv_view

        pages_tables = jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32)

        # Step 1: Prefill [0 : prefill_len]
        prefill_meta = RaggedPagesMetadata(
            pages_tables=pages_tables,
            context_lens=jnp.asarray([prefill_len], dtype=jnp.int32),
            query_start_loc=jnp.asarray([0, prefill_len], dtype=jnp.int32),
            num_seqs=jnp.asarray([1], dtype=jnp.int32),
            num_slices_per_kv_cache_update_page=1,
            page_size=page_size,
            request_distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
            version="v3",
        )
        q_in = q_full[:, :prefill_len] if use_4d else q_full[0, :prefill_len]
        k_in = k_full[:, :prefill_len] if use_4d else k_full[0, :prefill_len]
        v_in = v_full[:, :prefill_len] if use_4d else v_full[0, :prefill_len]
        rs_in = rs_full[:, :prefill_len] if use_4d else rs_full[0, :prefill_len]
        aux_in = aux_full[:, :prefill_len] if use_4d else aux_full[0, :prefill_len]

        out_pre = paged_op(
            query=q_in,
            key=k_in,
            value=v_in,
            cache_view=cache_view,
            cache_metadata=prefill_meta,
            rel_states=rs_in,
            rel_proj=rp,
            softmax_aux=aux_in,
            softmax_scale=scale,
            sliding_window=sliding_window,
        )
        if wrap_parallel_hybrid:
            assert isinstance(out_pre.cache_view, ParallelHybridCacheView)
            assert out_pre.cache_view.recurrent is cache_view.recurrent
        cache_view = out_pre.cache_view
        pre_arr = np.asarray(out_pre.attention_outputs[0] if use_4d else out_pre.attention_outputs, np.float32)
        np.testing.assert_allclose(pre_arr, ref_out[:prefill_len], atol=2.5e-2, rtol=2.5e-2)

        # Step 2: Autoregressive decode one token at a time
        for step in range(decode_steps):
            tok = prefill_len + step
            dec_meta = RaggedPagesMetadata(
                pages_tables=pages_tables,
                context_lens=jnp.asarray([tok + 1], dtype=jnp.int32),
                query_start_loc=jnp.asarray([0, 1], dtype=jnp.int32),
                num_seqs=jnp.asarray([1], dtype=jnp.int32),
                num_slices_per_kv_cache_update_page=1,
                page_size=page_size,
                request_distribution=jnp.asarray([1, 1, 1], dtype=jnp.int32),
                version="v3",
            )
            qd = q_full[:, tok : tok + 1] if use_4d else q_full[0, tok : tok + 1]
            kd = k_full[:, tok : tok + 1] if use_4d else k_full[0, tok : tok + 1]
            vd = v_full[:, tok : tok + 1] if use_4d else v_full[0, tok : tok + 1]
            rsd = rs_full[:, tok : tok + 1] if use_4d else rs_full[0, tok : tok + 1]
            auxd = aux_full[:, tok : tok + 1] if use_4d else aux_full[0, tok : tok + 1]

            out_dec = paged_op(
                query=qd,
                key=kd,
                value=vd,
                cache_view=cache_view,
                cache_metadata=dec_meta,
                rel_states=rsd,
                rel_proj=rp,
                softmax_aux=auxd,
                softmax_scale=scale,
                sliding_window=sliding_window,
            )
            if wrap_parallel_hybrid:
                assert isinstance(out_dec.cache_view, ParallelHybridCacheView)
            cache_view = out_dec.cache_view
            dec_arr = np.asarray(out_dec.attention_outputs[0] if use_4d else out_dec.attention_outputs, np.float32)
            np.testing.assert_allclose(dec_arr, ref_out[tok : tok + 1], atol=2.5e-2, rtol=2.5e-2)


def test_relative_bias_rpa_tp_shard_map_and_layer_group_metadata():
    """Verify TP head sharding + per-layer cache_metadata.for_layer(layer_index) dispatch."""
    devices = jax.devices()
    tp = min(len(devices), 4)
    if tp < 2:
        pytest.skip("Need >= 2 accelerator devices to test TP head sharding.")

    mesh_1, paxis_1, resolver_1 = _make_mesh_and_resolver(tp=1)
    mesh_tp, paxis_tp, resolver_tp = _make_mesh_and_resolver(tp=tp)
    dtype = jnp.bfloat16
    num_q_heads = tp * 3
    num_kv_heads = tp
    head_dim = 128
    d_rel = 16
    rel_extent = 64
    page_size = 16
    seq_len = 24

    key = jax.random.PRNGKey(808)
    kq, kk, kv, krs, krp, kaux = jax.random.split(key, 6)
    q = jax.random.normal(kq, (seq_len, num_q_heads, head_dim), dtype=dtype) * 0.25
    k = jax.random.normal(kk, (seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    v = jax.random.normal(kv, (seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    rs = jax.random.normal(krs, (seq_len, num_q_heads, d_rel), dtype=dtype) * 0.25
    rp = jax.random.normal(krp, (d_rel, rel_extent), dtype=dtype) * 0.25
    aux = jax.random.normal(kaux, (seq_len, num_q_heads), dtype=jnp.float32) * 0.25

    class _GroupMetaWrapper:
        def __init__(self, per_layer: dict[int, RaggedPagesMetadata]):
            self._per_layer = per_layer

        def for_layer(self, layer_index: int) -> RaggedPagesMetadata:
            return self._per_layer[int(layer_index)]

    base_meta = RaggedPagesMetadata(
        pages_tables=jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32),
        context_lens=jnp.asarray([seq_len], dtype=jnp.int32),
        query_start_loc=jnp.asarray([0, seq_len], dtype=jnp.int32),
        num_seqs=jnp.asarray([1], dtype=jnp.int32),
        num_slices_per_kv_cache_update_page=1,
        page_size=page_size,
        request_distribution=jnp.asarray([0, 0, 1], dtype=jnp.int32),
        version="v3",
    )
    grouped_meta = _GroupMetaWrapper({1: base_meta})

    with mesh_1:
        op_1 = RelativeBiasRaggedPageAttn(OperationMetadata(runtime_dtype=dtype, partition_axis=paxis_1))
        view_1 = _init_ragged_view(
            mesh=mesh_1,
            resolver=resolver_1,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_pages=8,
            page_size=page_size,
            dtype=dtype,
            layer_index=1,
        )
        res_1 = op_1(
            query=q,
            key=k,
            value=v,
            cache_view=view_1,
            cache_metadata=grouped_meta,
            rel_states=rs,
            rel_proj=rp,
            softmax_aux=aux,
            sliding_window=16,
        )

    with mesh_tp:
        op_tp = RelativeBiasRaggedPageAttn(OperationMetadata(runtime_dtype=dtype, partition_axis=paxis_tp))
        view_tp = _init_ragged_view(
            mesh=mesh_tp,
            resolver=resolver_tp,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_pages=8,
            page_size=page_size,
            dtype=dtype,
            layer_index=1,
        )
        res_tp = op_tp(
            query=q,
            key=k,
            value=v,
            cache_view=view_tp,
            cache_metadata=grouped_meta,
            rel_states=rs,
            rel_proj=rp,
            softmax_aux=aux,
            sliding_window=16,
        )

    np.testing.assert_allclose(
        np.asarray(res_tp.attention_outputs, np.float32),
        np.asarray(res_1.attention_outputs, np.float32),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
