# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Module-operation, registry, and shard_map tests for RelativeBiasRaggedPageAttention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.ragged_page_attention_v3._xla_impl_fwd import (
    align_to,
    get_dtype_packing,
)
from ejkernel.modules import RelativeBiasRaggedPageAttention, relative_bias_ragged_page_attention
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as Ps


def _build_problem(seed: int = 0, *, head_dim: int = 128, num_q_heads: int = 12, num_kv_heads: int = 4):
    dtype = jnp.bfloat16
    page_size = 16
    seq_len = 28
    d_rel = 16
    rel_extent = 64
    key = jax.random.PRNGKey(seed)
    kq, kk, kv, krs, krp, kaux = jax.random.split(key, 6)
    q = jax.random.normal(kq, (seq_len, num_q_heads, head_dim), dtype=dtype) * 0.25
    k = jax.random.normal(kk, (seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    v = jax.random.normal(kv, (seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.25
    rel_states = jax.random.normal(krs, (seq_len, num_q_heads, d_rel), dtype=dtype) * 0.25
    rel_proj = jax.random.normal(krp, (d_rel, rel_extent), dtype=dtype) * 0.25
    softmax_aux = jax.random.normal(kaux, (seq_len, num_q_heads), dtype=jnp.float32) * 0.2

    packing = get_dtype_packing(dtype)
    head_groups = align_to(num_kv_heads * 2, packing) // packing
    hd_pad = align_to(head_dim, 128)
    kv_cache = jnp.zeros((4, page_size, head_groups, packing, hd_pad), dtype=dtype)
    lens = jnp.asarray([seq_len], dtype=jnp.int32)
    bt = jnp.asarray([1, 2], dtype=jnp.int32)
    qsl = jnp.asarray([0, seq_len], dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    return q, k, v, kv_cache, lens, bt, qsl, dist, rel_states, rel_proj, softmax_aux


def test_registry_signatures_and_structure_gate():
    """Verify registry signature compatibility, backend lookups, and shard_map wrapper structure."""
    assert "create_shard_map_wrapper" in RelativeBiasRaggedPageAttention.__dict__
    kernel_registry.validate_signatures("relative_bias_ragged_page_attention")
    xla_impl = kernel_registry.get("relative_bias_ragged_page_attention", platform=Platform.XLA, backend=Backend.ANY)
    assert callable(xla_impl)
    tpu_impl = kernel_registry.get("relative_bias_ragged_page_attention", platform=Platform.PALLAS, backend=Backend.TPU)
    assert callable(tpu_impl)


@pytest.mark.parametrize("sliding_window", [None, 16])
def test_module_relative_bias_rpa_auto_matches_xla(sliding_window):
    """Public ejkernel.modules.relative_bias_ragged_page_attention auto dispatch matches XLA."""
    q, k, v, cache, lens, bt, qsl, dist, rs, rp, aux = _build_problem(seed=17 + (sliding_window or 0))
    out_auto, c_auto = relative_bias_ragged_page_attention(
        q,
        k,
        v,
        jnp.array(cache, copy=True),
        lens,
        bt,
        qsl,
        dist,
        rs,
        rp,
        aux,
        sliding_window=sliding_window,
        platform="auto",
    )
    out_xla, c_xla = relative_bias_ragged_page_attention(
        q,
        k,
        v,
        jnp.array(cache, copy=True),
        lens,
        bt,
        qsl,
        dist,
        rs,
        rp,
        aux,
        sliding_window=sliding_window,
        platform="xla",
    )
    np.testing.assert_allclose(np.asarray(out_auto, np.float32), np.asarray(out_xla, np.float32), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(c_auto, np.float32), np.asarray(c_xla, np.float32), atol=1e-5)


def test_module_relative_bias_rpa_shard_map_matches_unsharded():
    """Head-sharded executor shard_map execution with rel_states + replicated rel_proj + per-token sinks matches ref."""
    devices = jax.devices()
    tp = min(len(devices), 4)
    if tp < 2:
        pytest.skip("Need >= 2 accelerator devices to test head-sharded shard_map.")

    q, k, v, cache, lens, bt, qsl, dist, rs, rp, aux = _build_problem(
        seed=77,
        head_dim=128,
        num_q_heads=tp * 3,
        num_kv_heads=tp,
    )
    out_ref, c_ref = relative_bias_ragged_page_attention(
        q,
        k,
        v,
        jnp.array(cache, copy=True),
        lens,
        bt,
        qsl,
        dist,
        rs,
        rp,
        aux,
        sliding_window=16,
        platform="auto",
    )

    mesh = Mesh(np.asarray(devices[:tp]), ("tp",))
    q_spec = Ps(None, "tp", None)
    kv_spec = Ps(None, "tp", None)
    pages_spec = Ps(None, None, "tp", None, None)
    rs_spec = Ps(None, "tp", None)
    aux_spec = Ps(None, "tp")

    out_sharded, c_sharded = relative_bias_ragged_page_attention(
        q,
        k,
        v,
        jnp.array(cache, copy=True),
        lens,
        bt,
        qsl,
        dist,
        rs,
        rp,
        aux,
        sliding_window=16,
        platform="auto",
        mesh=mesh,
        in_specs=(q_spec, kv_spec, kv_spec, pages_spec, Ps(), Ps(), Ps(), Ps(), rs_spec, Ps(), aux_spec),
        out_specs=(q_spec, pages_spec),
    )
    np.testing.assert_allclose(
        np.asarray(out_sharded, np.float32),
        np.asarray(out_ref, np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(np.asarray(c_sharded, np.float32), np.asarray(c_ref, np.float32), atol=1e-5)
