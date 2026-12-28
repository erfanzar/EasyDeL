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

"""CPU-safe unit tests for eSurge sub-0.3ms enqueue, v2 slab transport, readonly KV elision, and AOT fastpaths."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest
from easydel.caching import (
    HybridCache,
    HybridCacheView,
    KDACacheView,
    MLARaggedPagesCacheView,
    ParallelHybridCacheView,
    RaggedPagesMetadata,
    RecurrentCacheView,
    UnifiedAttentionCacheView,
)
from easydel.inference.esurge.runners import execution_manager as em_mod
from easydel.inference.esurge.runners import model_runner as mr_mod
from easydel.inference.esurge.runners.execution_manager import ExecutionManager
from easydel.inference.esurge.runners.execution_types import (
    BatchMetadata,
    CacheGroupInputs,
    StepI32SlabLayout,
)
from easydel.inference.esurge.runners.executors import batch_preparer as bp_mod
from easydel.inference.esurge.runners.executors import model_executor as me_mod
from easydel.inference.esurge.runners.executors.batch_preparer import BatchMetadataPreparer
from easydel.inference.esurge.runners.executors.model_executor import (
    _GPU_MAX_LEAF_PACK_BYTES,
    _GPU_MAX_PACKED_BYTES,
    ModelStepExecutor,
    _DirectAotFlatCaller,
    _FlatKVModelStepProxy,
    _partition_kv_sidecar_leaves,
    _ReadonlyKvMutatedError,
)
from easydel.inference.esurge.runners.executors.sampler_executor import (
    SamplerRuntime,
    _DirectAotSamplerCaller,
)
from easydel.inference.esurge.runners.executors.state_packing import _SLAB_ALIGN_BYTES, StatePacker
from easydel.inference.esurge.runners.model_runner import eSurgeRunner
from easydel.inference.esurge.runners.pipeline_execution_manager import RunnerExecutionManager
from jax._src.interpreters import pxla
from jax.sharding import Mesh, NamedSharding, PartitionSpec, SingleDeviceSharding

pytestmark = pytest.mark.cpu_ok


class _FakeDeviceArray:
    """Host-only array stand-in carrying shape/dtype/sharding without triggering XLA compilation."""

    def __init__(self, data: np.ndarray, sharding: object, layout: object = None):
        self.data = np.asarray(data)
        self.shape = tuple(self.data.shape)
        self.dtype = self.data.dtype
        self.sharding = sharding
        self.format = SimpleNamespace(layout=layout)
        self._deleted = False

    def is_deleted(self) -> bool:
        return self._deleted

    def delete(self) -> None:
        self._deleted = True

    def __getitem__(self, item):
        return _FakeDeviceArray(self.data[item], self.sharding, self.format.layout)

    def reshape(self, *shape):
        return _FakeDeviceArray(self.data.reshape(*shape), self.sharding, self.format.layout)


class _FakeLeaf:
    """Lightweight mock leaf carrying shape, dtype, and real JAX sharding for planning tests."""

    def __init__(self, shape: tuple[int, ...], dtype, sharding):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.sharding = sharding


def _make_config(*, version: str = "v2", max_num_seqs: int = 8, dp: int = 1, page_size: int = 16):
    return SimpleNamespace(
        version=version,
        page_size=page_size,
        num_pages=64,
        max_num_pages_per_req=8,
        data_parallel_size=dp,
        num_slices_per_kv_cache_update_page=4,
        get_max_num_seqs=lambda: max_num_seqs,
        get_padded_num_slices=lambda nt, nr: max(int(nt), int(nr)) * 2,
    )


def _sample_step_inputs(*, max_num_reqs: int = 8, num_tokens_static: int = 8, page_table_version: int = 1):
    token_ids = np.arange(max_num_reqs * 32, dtype=np.int32).reshape(max_num_reqs, 32) + 10
    scheduled = np.array([1, 1, 1, 1] + [0] * (max_num_reqs - 4), dtype=np.int32)
    active = np.array([True, True, True, True] + [False] * (max_num_reqs - 4), dtype=bool)
    computed = np.array([5, 7, 3, 9] + [0] * (max_num_reqs - 4), dtype=np.int32)
    page_table = np.arange(max_num_reqs * 8, dtype=np.int32).reshape(max_num_reqs, 8) % 16
    return dict(
        num_tokens_static=num_tokens_static,
        scheduled_full_cpu=scheduled,
        active_mask_full_cpu=active,
        input_ids_buf=np.zeros((num_tokens_static,), dtype=np.int32),
        position_ids_buf=np.zeros((num_tokens_static,), dtype=np.int32),
        token_ids_cpu=token_ids,
        num_computed_tokens_cpu=computed,
        temperature_cpu=np.full((max_num_reqs,), 0.7, dtype=np.float32),
        top_p_cpu=np.full((max_num_reqs,), 0.9, dtype=np.float32),
        top_k_cpu=np.full((max_num_reqs,), 40, dtype=np.int32),
        min_p_cpu=np.zeros((max_num_reqs,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((max_num_reqs,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((max_num_reqs,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((max_num_reqs,), dtype=np.float32),
        page_table_cpu=page_table,
        padded_num_reqs_in=4,
        window_row_indices_cpu=np.arange(max_num_reqs, dtype=np.int32),
        recurrent_slot_indices_cpu=np.arange(max_num_reqs, dtype=np.int32),
        spec_recurrent_commit_cpu=None,
        page_table_version=page_table_version,
    )


def test_state_packer_b300_target_model_leaf_reductions():
    """Verify 4 GiB GPU budget and 64 MiB leaf cap pack dense projections while leaving MoE/vocab tables passthrough."""
    assert _GPU_MAX_PACKED_BYTES == 4 * 1024**3
    assert _GPU_MAX_LEAF_PACK_BYTES == 64 * 1024**2

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())

    # 1) GLM-5-Next (12L: 9 KDA + 3 DSA + MoE): packs both <=8 MiB KDA projections AND 48 MiB DSA projections!
    glm5_leaves: list[_FakeLeaf] = [
        _FakeLeaf((151552, 6144), np.float16, repl),  # embed (>64 MiB)
        _FakeLeaf((6144, 151552), np.float16, repl),  # lm_head (>64 MiB)
        _FakeLeaf((6144,), np.float16, repl),  # final norm
    ]
    for i in range(12):
        # 2x layer norms
        glm5_leaves.extend([_FakeLeaf((6144,), np.float16, repl), _FakeLeaf((6144,), np.float16, repl)])
        if i % 4 != 3:
            # KDA layer: ~18 medium <=8 MiB leaves (~140 MiB/layer * 9 = ~1.26 GiB > old 1 GiB!)
            for _ in range(18):
                glm5_leaves.append(_FakeLeaf((6144, 640), np.float16, repl))  # 7.5 MiB each
            for _ in range(5):
                glm5_leaves.append(_FakeLeaf((4096,), np.float32, repl))
            # 2 giant >64 MiB MoE routed expert tables
            glm5_leaves.extend(
                [
                    _FakeLeaf((128, 6144, 2048), np.float16, repl),
                    _FakeLeaf((128, 2048, 6144), np.float16, repl),
                ]
            )
        else:
            # DSA layer: 4 48 MiB projections (now packed!) + 6 6 MiB projections + 2 giant MoE tables
            for _ in range(4):
                glm5_leaves.append(_FakeLeaf((6144, 4096), np.float16, repl))  # 48 MiB
            for _ in range(6):
                glm5_leaves.append(_FakeLeaf((6144, 512), np.float16, repl))  # 6 MiB
            glm5_leaves.extend(
                [
                    _FakeLeaf((128, 6144, 2048), np.float16, repl),
                    _FakeLeaf((128, 2048, 6144), np.float16, repl),
                ]
            )

    old_1g_packer = StatePacker(
        glm5_leaves,
        max_packed_bytes=1024 * 1024**2,
        max_leaf_bytes=_GPU_MAX_LEAF_PACK_BYTES,
        pack_flat_slabs=True,
    )
    new_4g_packer = StatePacker(
        glm5_leaves,
        max_packed_bytes=_GPU_MAX_PACKED_BYTES,
        max_leaf_bytes=_GPU_MAX_LEAF_PACK_BYTES,
        pack_flat_slabs=True,
    )
    # 4 GiB + 64 MiB cap packs all KDA/DSA projections into 2 slabs; only embed/lm_head + 24 MoE tables remain!
    assert old_1g_packer.packed_arg_count > new_4g_packer.packed_arg_count + 40
    assert len(new_4g_packer.flat_slabs) == 2  # f16 + f32
    assert len(new_4g_packer.passthrough_indices) == 2 + 12 * 2  # only >64 MiB leaves remain passthrough
    assert new_4g_packer.packed_arg_count == len(new_4g_packer.passthrough_indices) + 2

    # 2) Verify Qwen3-Next (16L), Nemotron-H (52L-like with 22-56 MiB projections), and GLM-MoE-DSA collapse to 2 slabs.
    for n_small_f16, n_med_f16, n_small_f32, n_giant in (
        (160, 46, 48, 24),  # nemotron35-like: 46x 22 MiB Mamba/shared projections + 24 giant MoE tables
        (140, 24, 36, 32),  # qwen3_next-like
        (120, 12, 17, 26),  # glm_moe_dsa-like
    ):
        leaves = (
            [_FakeLeaf((2048, 128 + (i % 7) * 16), np.float16, repl) for i in range(n_small_f16)]
            + [_FakeLeaf((4096, 2688), np.float16, repl) for _ in range(n_med_f16)]  # ~21 MiB dense projections
            + [_FakeLeaf((64 + (i % 5) * 16,), np.float32, repl) for i in range(n_small_f32)]
            + [_FakeLeaf((8192, 8192), np.float16, repl) for _ in range(n_giant)]  # 128 MiB > 64 MiB cap
        )
        packer = StatePacker(
            leaves,
            max_packed_bytes=_GPU_MAX_PACKED_BYTES,
            max_leaf_bytes=_GPU_MAX_LEAF_PACK_BYTES,
            pack_flat_slabs=True,
        )
        assert len(packer.flat_slabs) == 2
        assert len(packer.passthrough_indices) == n_giant
        assert packer.packed_arg_count == n_giant + 2


def test_state_packer_sharded_2d_flat_slabs_and_zero_singleton_stranding():
    """Verify multi-device TP heterogeneous sharded 2D flat slabs and singleton budget safety."""
    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("Need >= 4 host devices for TP=4 sharded flat-slab test")

    mesh4 = Mesh(np.array(devices[:4]), ("tp",))
    lead_sh = NamedSharding(mesh4, PartitionSpec("tp", None))
    lead_1d_sh = NamedSharding(mesh4, PartitionSpec("tp"))
    lead_3d_sh = NamedSharding(mesh4, PartitionSpec("tp", None, None))
    trail_sh = NamedSharding(mesh4, PartitionSpec(None, "tp"))
    trail_3d_sh = NamedSharding(mesh4, PartitionSpec(None, None, "tp"))
    repl = NamedSharding(mesh4, PartitionSpec())

    leaves = [
        # Leading-axis heterogeneous shapes (1D, 2D, 3D with different shape[0] divisible by tp=4)
        _FakeLeaf((16,), np.float32, lead_1d_sh),
        _FakeLeaf((8, 7), np.float32, lead_sh),
        _FakeLeaf((12, 3, 5), np.float32, lead_3d_sh),
        # Trailing-axis heterogeneous leading dims sharing trailing dim N=32
        _FakeLeaf((5, 32), np.float32, trail_sh),
        _FakeLeaf((3, 4, 32), np.float32, trail_3d_sh),
        # Homogeneous sharded pair (different trailing dim N=64) -> stays in stacked _Group (0 padding waste)
        _FakeLeaf((8, 64), np.float32, trail_sh),
        _FakeLeaf((8, 64), np.float32, trail_sh),
        # Replicated pair -> 1D flat slab
        _FakeLeaf((11,), np.float32, repl),
        _FakeLeaf((7, 3), np.float32, repl),
    ]
    packer = StatePacker(leaves, max_packed_bytes=64 * 1024**2, pack_flat_slabs=True)
    assert len(packer.groups) == 1
    assert len(packer.flat_slabs) == 1
    assert len(packer.sharded_flat_slabs) == 2
    assert len(packer.passthrough_indices) == 0
    assert packer.packed_arg_count == 4
    assert packer.num_packed_buffers == 4
    assert len(packer.packed_shardings([leaf.sharding for leaf in leaves])) == 4

    # Verify 256-byte per-rank alignment on every sharded slab slice and bit-for-bit NumPy roundtrip.
    rng = np.random.default_rng(42)
    raw = [rng.standard_normal(leaf.shape).astype(leaf.dtype) for leaf in leaves]
    packed_np: list[np.ndarray] = []
    for g in packer.groups:
        packed_np.append(np.stack([raw[i] for i in g.leaf_indices], axis=0))
    for s in packer.flat_slabs:
        parts = []
        for i, size, stride in zip(s.leaf_indices, s.sizes, s.strides, strict=True):
            flat = raw[i].reshape((size,))
            pad = stride - size
            parts.append(np.pad(flat, (0, pad)) if pad > 0 else flat)
        packed_np.append(np.concatenate(parts, axis=0))
    for ss in packer.sharded_flat_slabs:
        itemsize = np.dtype(ss.dtype).itemsize
        if ss.kind == "leading":
            assert ss.sharding == NamedSharding(mesh4, PartitionSpec("tp", None))
            for off in ss.offsets:
                assert (off * itemsize) % _SLAB_ALIGN_BYTES == 0
            parts = []
            for i, local_elems, stride in zip(ss.leaf_indices, ss.sizes, ss.strides, strict=True):
                flat2d = raw[i].reshape((ss.shard_factor, local_elems))
                pad = stride - local_elems
                parts.append(np.pad(flat2d, ((0, 0), (0, pad))) if pad > 0 else flat2d)
            packed_np.append(np.concatenate(parts, axis=1))
        else:
            assert ss.sharding == NamedSharding(mesh4, PartitionSpec(None, "tp"))
            local_cols = ss.trailing_dim // ss.shard_factor
            for off in ss.offsets:
                assert (off * local_cols * itemsize) % _SLAB_ALIGN_BYTES == 0
            parts = []
            for i, rows, stride_rows in zip(ss.leaf_indices, ss.sizes, ss.strides, strict=True):
                mat = raw[i].reshape((rows, ss.trailing_dim))
                pad = stride_rows - rows
                parts.append(np.pad(mat, ((0, pad), (0, 0))) if pad > 0 else mat)
            packed_np.append(np.concatenate(parts, axis=0))

    restored = packer.unpack(tuple(packed_np))
    assert len(restored) == len(raw)
    for orig, got in zip(raw, restored, strict=True):
        assert got.shape == orig.shape and got.dtype == orig.dtype
        np.testing.assert_array_equal(got, orig)

    # Singleton budget stranding check:
    # Bucket A (f32): 1 tiny leaf (256B) + 1 giant leaf (4096B) -> cannot form a pair under 1024B budget.
    # Bucket B (f16): 2 medium leaves (512B + 512B = 1024B) -> MUST fit cleanly because Bucket A's singleton
    # did not steal 256B from the 1024B budget!
    tight_leaves = [
        _FakeLeaf((4,), np.float32, repl),  # 256B aligned
        _FakeLeaf((1024,), np.float32, repl),  # 4096B aligned
        _FakeLeaf((200,), np.float16, repl),  # 512B aligned
        _FakeLeaf((200,), np.float16, repl),  # 512B aligned
    ]
    tight_packer = StatePacker(tight_leaves, max_packed_bytes=1024, pack_flat_slabs=True)
    assert len(tight_packer.flat_slabs) == 1
    assert tight_packer.flat_slabs[0].leaf_indices == (2, 3)
    assert tight_packer.packed_bytes == 1024


def test_readonly_kv_sidecar_elision_leaf_counts_multigpu_promotion_and_mutation_fallback(monkeypatch):
    """Verify readonly KV sidecar elision across Qwen3-Next, GLM-5-Next, Kimi-Linear, Nemotron-H, plus fallback."""
    devices = jax.devices()
    mesh2 = Mesh(np.array(devices[:2]), ("tp",))
    repl = NamedSharding(mesh2, PartitionSpec())
    head_sh = NamedSharding(mesh2, PartitionSpec(None, "tp", None))
    single = SingleDeviceSharding(devices[0])

    def _rec_view(i: int) -> RecurrentCacheView:
        return RecurrentCacheView(
            conv_state=_FakeDeviceArray(np.zeros((4, 8, 4), dtype=np.float32), head_sh),
            recurrent_state=_FakeDeviceArray(np.zeros((4, 8, 8), dtype=np.float32), head_sh),
            positions=_FakeDeviceArray(np.zeros((4,), dtype=np.int32), repl),
            seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), single),  # SingleDeviceSharding!
            metadata=None,
            layer_index=i,
        )

    def _kda_view(i: int) -> KDACacheView:
        return KDACacheView(
            q_conv_state=_FakeDeviceArray(np.zeros((4, 8, 4), dtype=np.float32), head_sh),
            k_conv_state=_FakeDeviceArray(np.zeros((4, 8, 4), dtype=np.float32), head_sh),
            v_conv_state=_FakeDeviceArray(np.zeros((4, 8, 4), dtype=np.float32), head_sh),
            recurrent_state=_FakeDeviceArray(np.zeros((4, 8, 8), dtype=np.float32), head_sh),
            positions=_FakeDeviceArray(np.zeros((4,), dtype=np.int32), single),
            metadata=None,
            layer_index=i,
        )

    def _ua_view(i: int) -> UnifiedAttentionCacheView:
        return UnifiedAttentionCacheView(
            metadata=None,
            layer_index=i,
            key_cache=_FakeDeviceArray(np.zeros((8, 4, 2, 4), dtype=np.float32), repl),
            value_cache=_FakeDeviceArray(np.zeros((8, 4, 2, 4), dtype=np.float32), repl),
        )

    def _mla_view(i: int, *, with_indexer: bool = False) -> MLARaggedPagesCacheView:
        return MLARaggedPagesCacheView(
            metadata=None,
            layer_index=i,
            kv_pages=_FakeDeviceArray(np.zeros((8, 4, 2, 4), dtype=np.float32), repl),
            indexer_token_pages=_FakeDeviceArray(np.zeros((8, 4, 4), dtype=np.float32), repl) if with_indexer else None,
            indexer_pool_pages=_FakeDeviceArray(np.zeros((8, 2, 4), dtype=np.float32), repl) if with_indexer else None,
        )

    # 1) Exact leaf counts across all 4 hybrid families.
    qwen3_next_cache = HybridCache(views=[_rec_view(i) if i % 4 != 3 else _ua_view(i) for i in range(16)])
    active, readonly = _partition_kv_sidecar_leaves(qwen3_next_cache)
    assert len(active) + len(readonly) == 56
    assert len(active) == 32 and len(readonly) == 24

    glm5_next_cache = HybridCache(
        views=[_kda_view(i) if i % 4 != 3 else _mla_view(i, with_indexer=True) for i in range(12)]
    )
    active, readonly = _partition_kv_sidecar_leaves(glm5_next_cache)
    assert len(active) + len(readonly) == 54
    assert len(active) == 45 and len(readonly) == 9

    kimi_linear_cache = HybridCache(views=[_kda_view(i) if i % 4 != 3 else _mla_view(i) for i in range(12)])
    active, readonly = _partition_kv_sidecar_leaves(kimi_linear_cache)
    assert len(active) + len(readonly) == 48
    assert len(active) == 39 and len(readonly) == 9

    nemotron_h_cache = HybridCache(views=[_rec_view(i) for i in range(8)] + [_ua_view(i) for i in range(4)] + [None] * 4)
    active, readonly = _partition_kv_sidecar_leaves(nemotron_h_cache)
    assert len(active) + len(readonly) == 40
    assert len(active) == 24 and len(readonly) == 16

    # 2) HybridCacheView and ParallelHybridCacheView MUST NOT have positions/seqlen_offset elided.
    non_elided_cache = HybridCache(
        views=[
            HybridCacheView(
                key=_FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), repl),
                value=_FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), repl),
                conv_state=None,
                recurrent_state=None,
                positions=_FakeDeviceArray(np.zeros((2,), dtype=np.int32), repl),
                metadata=None,
                layer_index=0,
            ),
            ParallelHybridCacheView(
                transformer=None,
                recurrent=_rec_view(1),
                positions=_FakeDeviceArray(np.zeros((2,), dtype=np.int32), repl),
                seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), single),
                layer_index=1,
            ),
        ]
    )
    assert _partition_kv_sidecar_leaves(non_elided_cache) == ((), ())

    # 3) Multi-GPU _extract_kv_leaf_shardings preserves spx-sanitized NamedShardings per leaf AND promotes
    #    SingleDeviceSharding on readonly sidecars to _empty_sharding.
    def _fake_extract_sharding(tree, mesh=None):
        del mesh
        return jax.tree_util.tree_map(
            lambda x: None if isinstance(x.sharding, SingleDeviceSharding) else x.sharding,
            tree,
        )

    monkeypatch.setattr(me_mod.spx, "extract_sharding_structure", _fake_extract_sharding)
    promoted_puts: list[object] = []
    monkeypatch.setattr(
        me_mod.jax,
        "device_put",
        lambda x, sh: (promoted_puts.append(sh), _FakeDeviceArray(x.data, sh))[1],
    )

    executor = ModelStepExecutor.__new__(ModelStepExecutor)
    executor.mesh = mesh2
    executor._empty_sharding = repl
    executor._flat_state_args = True
    executor._init_flat_kv_plan(qwen3_next_cache)
    assert executor._flat_kv_args is True
    assert len(executor._kv_active_indices) == 32
    assert len(executor._kv_readonly_indices) == 24
    if len(devices) >= 2:
        assert all(s == repl for s in executor._kv_readonly_shardings)
    else:
        assert len(executor._kv_readonly_shardings) == 24

    all_leaves = tuple(jax.tree_util.tree_leaves(qwen3_next_cache))
    active_leaves, ro_leaves = executor.split_flat_kv_leaves(all_leaves)
    assert len(active_leaves) == 32 and len(ro_leaves) == 24
    if len(devices) >= 2:
        assert len(promoted_puts) == 12  # exactly the 12 SingleDeviceSharding seqlen_offset scalars promoted once!
        assert all(leaf.sharding == repl for leaf in ro_leaves)
    else:
        assert len(promoted_puts) == 0
    merged = executor.merge_flat_kv_leaves(active_leaves, ro_leaves)
    assert len(merged) == 56

    # Verify _FlatKVModelStepProxy splits/merges transparently around a 5-arg compiled fn.
    seen_calls: list[tuple[int, int]] = []

    def _fake_5arg_compiled(gs, go, act, ro, meta):
        seen_calls.append((len(act), len(ro)))
        return tuple(_FakeDeviceArray(a.data + 1.0, a.sharding) for a in act), "h", "l", "g"

    proxy = _FlatKVModelStepProxy(
        _fake_5arg_compiled,
        executor._kv_pages_treedef,
        active_indices=executor._kv_active_indices,
        readonly_indices=executor._kv_readonly_indices,
        readonly_shardings=executor._kv_readonly_shardings,
    )
    out = proxy("gs", "go", qwen3_next_cache, "meta")
    assert seen_calls == [(32, 24)]
    assert isinstance(out.kv_pages, HybridCache)
    np.testing.assert_array_equal(out.kv_pages.views[0].conv_state.data, np.ones((4, 8, 4), dtype=np.float32))
    np.testing.assert_array_equal(out.kv_pages.views[0].positions.data, np.zeros((4,), dtype=np.int32))

    # Verify ExecutionManager.kv_pages lazy unflatten reconstructs active + readonly sidecars cleanly.
    mgr = ExecutionManager.__new__(ExecutionManager)
    mgr._kv_pages_obj = None
    mgr._kv_pages_flat = active_leaves
    mgr._kv_pages_readonly = ro_leaves
    mgr._kv_pages_active_indices = executor._kv_active_indices
    mgr._kv_pages_readonly_indices = executor._kv_readonly_indices
    mgr._kv_pages_treedef = executor._kv_pages_treedef
    rebuilt = mgr.kv_pages
    assert isinstance(rebuilt, HybridCache)
    assert len(jax.tree_util.tree_leaves(rebuilt)) == 56

    # 4) Verify compile_model_step automatic fallback when a model mutates a readonly sidecar leaf.
    rebuilt_fns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _FakeLowerable:
        def __init__(self, should_fail: bool):
            self._should_fail = should_fail

        def lower(self, *args):
            del args
            if self._should_fail:
                raise _ReadonlyKvMutatedError("mutated positions")
            return SimpleNamespace(compile=lambda: lambda *a: a)

    fb_exec = ModelStepExecutor.__new__(ModelStepExecutor)
    fb_exec.mesh = SimpleNamespace(is_mpmd=False)
    fb_exec.model = SimpleNamespace(config=None)
    fb_exec.metadata = _make_config(version="v3")
    fb_exec._empty_sharding = repl
    fb_exec.use_aot_forward = True
    fb_exec._flat_state_args = True
    fb_exec._flat_kv_args = True
    fb_exec._kv_pages_treedef = executor._kv_pages_treedef
    fb_exec._kv_active_indices = executor._kv_active_indices
    fb_exec._kv_readonly_indices = executor._kv_readonly_indices
    fb_exec._kv_readonly_shardings = executor._kv_readonly_shardings
    fb_exec._graphstate_packer = None
    fb_exec._graphother_packer = None
    fb_exec._packed_source_leaves = None
    fb_exec._graph_arg_formats = None
    fb_exec._graph_arg_formats_resolved = True
    fb_exec._single_token_pairs = set()
    fb_exec._cache = me_mod.OrderedDict()
    fb_exec._flat_cache = me_mod.OrderedDict()
    fb_exec._model_step_fn = _FakeLowerable(should_fail=True)
    fb_exec._model_step_fn_decode = _FakeLowerable(should_fail=True)

    def _fake_rebuild(**kwargs):
        del kwargs
        rebuilt_fns.append((fb_exec._kv_active_indices, fb_exec._kv_readonly_indices))
        return _FakeLowerable(should_fail=False)

    fb_exec._build_model_step_fn = _fake_rebuild
    fb_exec._graph_call_args = lambda gs, go: (gs, go)
    # Single-device cache so full-KV fallback stays flat-KV compatible.
    single_cache = HybridCache(
        views=[
            RecurrentCacheView(
                conv_state=_FakeDeviceArray(np.zeros((2, 4, 4), dtype=np.float32), single),
                recurrent_state=_FakeDeviceArray(np.zeros((2, 4, 4), dtype=np.float32), single),
                positions=_FakeDeviceArray(np.zeros((2,), dtype=np.int32), single),
                seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), single),
                metadata=None,
                layer_index=0,
            )
        ]
    )
    fb_exec._empty_sharding = single
    fb_exec._init_flat_kv_plan(single_cache)
    assert len(fb_exec._kv_readonly_indices) == 2

    fb_exec.compile_model_step(
        num_tokens=4,
        padded_num_reqs=4,
        graphdef="gd",
        graphstate=(),
        graphother=(),
        inputs=SimpleNamespace(kv_pages=single_cache, batch_metadata="meta"),
    )
    assert fb_exec._kv_readonly_indices == ()
    assert fb_exec._kv_active_indices == ()
    assert fb_exec._flat_kv_args is True
    assert len(rebuilt_fns) == 2
    assert (4, 4, "model_step", "aot") in fb_exec._cache


@pytest.mark.parametrize("async_prep", [False, True])
@pytest.mark.parametrize("with_groups", [False, True])
def test_v2_unified_attention_single_slab_packing_unpacking_and_backwards_compat(monkeypatch, async_prep, with_groups):
    """Verify v2 (unified_attention) single-slab H2D put + _build_cache_metadata unpacking parity."""
    put_log: list[tuple[int, tuple[tuple[int, ...], ...]]] = []
    monkeypatch.setattr(bp_mod.jax, "Array", _FakeDeviceArray)
    monkeypatch.setattr(bp_mod.jax, "device_put", lambda x, sharding=None, **_k: x)
    monkeypatch.setattr(bp_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)

    def _put_as_dev(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        if isinstance(payload, tuple):
            put_log.append((len(payload), tuple(tuple(np.asarray(x).shape) for x in payload)))
            return tuple(_FakeDeviceArray(np.asarray(x).copy(), sharding) for x in payload)
        put_log.append((1, (tuple(np.asarray(payload).shape),)))
        return _FakeDeviceArray(np.asarray(payload).copy(), sharding)

    monkeypatch.setattr(bp_mod, "put_host_payload", _put_as_dev)
    monkeypatch.setattr(
        BatchMetadataPreparer,
        "_get_default_handoff_zeros",
        lambda self: (
            _FakeDeviceArray(np.zeros((self.max_num_reqs,), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((self.max_num_reqs,), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((), dtype=np.int32), "replicated"),
        ),
    )

    cfg = _make_config(version="v2", max_num_seqs=8, dp=1)
    group_cfgs = (_make_config(version="v2", max_num_seqs=8, dp=1),) if with_groups else ()
    layer_map = (0, 0) if with_groups else ()

    common_kwargs = dict(
        metadata=cfg,
        empty_sharding="replicated",
        max_num_tokens=32,
        max_num_reqs=8,
        max_model_len=64,
        min_input_pad=4,
        slot_indexed_state=True,
        cache_group_configs=group_cfgs,
        layer_to_cache_group=layer_map,
    )
    legacy = BatchMetadataPreparer(**common_kwargs, pack_step_i32=True, pack_v2_step_i32=False)
    assert legacy._pack_step_i32 is False
    assert legacy._pack_v2_step_i32 is False
    assert legacy._use_step_i32_slab is False

    v2_slab = BatchMetadataPreparer(**common_kwargs, pack_step_i32=False, pack_v2_step_i32=True)
    assert v2_slab._pack_step_i32 is False
    assert v2_slab._pack_v2_step_i32 is True
    assert v2_slab._use_step_i32_slab is True

    # Build a minimal ModelStepExecutor to exercise _build_cache_metadata v2 unpacking!
    executor = ModelStepExecutor.__new__(ModelStepExecutor)
    executor.metadata = cfg
    executor.max_num_reqs = 8
    executor.max_num_tokens = 32
    executor._metadata_version = "v2"
    executor._use_slot_mapping = True
    executor._pack_step_i32 = False
    executor._pack_v2_step_i32 = True
    executor._use_step_i32_slab = True
    executor._slot_indexed_state = True
    executor.recurrent_slot_group_size = 1
    executor._empty_sharding = "replicated"
    executor._input_sharding = "replicated"
    executor.cache_group_configs = group_cfgs
    executor.layer_to_cache_group = layer_map

    for step in range(2):
        step_kwargs = _sample_step_inputs(max_num_reqs=8, num_tokens_static=8, page_table_version=1)
        step_kwargs["num_computed_tokens_cpu"] = step_kwargs["num_computed_tokens_cpu"] + step
        if with_groups:
            step_kwargs["cache_group_inputs"] = (
                CacheGroupInputs(
                    page_table_cpu=step_kwargs["page_table_cpu"] + 1,
                    page_table_version=1,
                    window_identity=tuple(range(8)),
                ),
            )
        if async_prep:
            legacy.start_async_prep(**step_kwargs)
            (ref_meta, *_), _ = legacy.get_async_prep_result()
        else:
            ref_meta, *_ = legacy.prepare_batch_metadata(**step_kwargs)

        put_log.clear()
        if async_prep:
            v2_slab.start_async_prep(**step_kwargs)
            (slab_meta, *_), _ = v2_slab.get_async_prep_result()
        else:
            slab_meta, *_ = v2_slab.prepare_batch_metadata(**step_kwargs)

        # Steady-state step 1: EXACTLY ONE H2D transfer of ONE 1D slab even on v2 unified_attention!
        if step == 1:
            assert len(put_log) == 1, f"Expected 1 put call on steady v2 decode, got {put_log}"
            assert put_log[0][0] == 1
            assert len(put_log[0][1][0]) == 1

        # Verify _last_fast_slab_leaves matches tree_leaves(slab_meta) identically!
        assert v2_slab._last_fast_slab_meta is slab_meta
        expected_leaves = jax.tree_util.tree_leaves(slab_meta)
        assert len(v2_slab._last_fast_slab_leaves) == len(expected_leaves)
        assert all(a is b for a, b in zip(v2_slab._last_fast_slab_leaves, expected_leaves, strict=True))

        # Verify _build_cache_metadata unpacks v2 slot_mapping and num_kv_update_slices bit-for-bit!
        unpacked_cache_meta = executor._build_cache_metadata(slab_meta, num_reqs_max_model_len=8)
        assert unpacked_cache_meta.slot_mapping is not None
        assert unpacked_cache_meta.num_kv_update_slices is not None
        np.testing.assert_array_equal(unpacked_cache_meta.slot_mapping.data, ref_meta.slot_mapping.data)
        np.testing.assert_array_equal(unpacked_cache_meta.num_kv_update_slices.data, ref_meta.num_kv_update_slices.data)
        np.testing.assert_array_equal(unpacked_cache_meta.context_lens.data, ref_meta.packed_qsl_seqlens.data[1, :8])
        np.testing.assert_array_equal(unpacked_cache_meta.query_start_loc.data, ref_meta.packed_qsl_seqlens.data[0, :9])

        if with_groups:
            assert len(unpacked_cache_meta.cache_groups) == 1
            ug = unpacked_cache_meta.cache_groups[0]
            rg = ref_meta.cache_groups[0]
            np.testing.assert_array_equal(ug.slot_mapping.data, rg.slot_mapping.data)
            np.testing.assert_array_equal(ug.num_kv_update_slices.data, rg.num_kv_update_slices.data)
            np.testing.assert_array_equal(ug.pages_tables.data, rg.pages_tables.data)


def test_direct_aot_flat_caller_readonly_kv_dced_kv_cache_groups_and_fast_meta_leaves():
    """Verify _DirectAotFlatCaller handles DCE'd readonly KV sidecars, non-contiguous KV, cache_groups, fast_meta_leaves."""
    sh = "replicated"
    layout = StepI32SlabLayout.build(num_tokens=4, max_num_reqs=4, includes_tokens=True, group_caps=(4,))
    pages = _FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), sh)
    g_pages = _FakeDeviceArray(np.ones((4, 2), dtype=np.int32), sh)
    slab = _FakeDeviceArray(np.full((layout.total_len,), 3, dtype=np.int32), sh)
    handoff = tuple(_FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh) for _ in range(4))
    g_meta = RaggedPagesMetadata(
        pages_tables=g_pages,
        context_lens=None,
        query_start_loc=None,
        num_seqs=None,
        position_ids=None,
        request_distribution=None,
        slot_mapping=None,
        num_kv_update_slices=None,
        spec_recurrent_commit=None,
        recurrent_state_indices=None,
        version="v3",
        page_size=16,
        num_slices_per_kv_cache_update_page=4,
    )
    sample_meta = BatchMetadata(
        pages_tables=pages,
        packed_step_i32=slab,
        step_i32_layout=layout,
        input_token_handoff_positions=handoff[0],
        input_token_handoff_ids=handoff[1],
        input_token_handoff_count=handoff[2],
        input_token_handoff_offset=handoff[3],
        cache_groups=(g_meta,),
        layer_to_cache_group=(0,),
    )
    gs = (_FakeDeviceArray(np.ones((4, 4), dtype=np.float32), sh),)
    go = ()
    active_kv = (
        _FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.ones((2, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.full((2, 4), 2.0, dtype=np.float32), sh),
    )
    ro_kv = (
        _FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((), dtype=np.int32), sh),
    )
    meta_leaves = tuple(jax.tree_util.tree_leaves(sample_meta))
    assert len(meta_leaves) == 7  # 6 base + 1 cache_group pages_tables

    # Simulate JAX DCEing active_kv[1] (non-contiguous kv_slots!) AND ALL 2 ro_kv leaves (0 ro_slots!).
    # Raw arg order: [gs(0), kv0(1), kv1(2-DCEd), kv2(3), ro0(4-DCEd), ro1(5-DCEd), meta0..6(6..12)]
    all_raw = [*gs, *active_kv, *ro_kv, *meta_leaves]
    kept_var_idx = {0, 1, 3, 6, 7, 8, 9, 10, 11, 12}
    kept_sorted = sorted(kept_var_idx)
    in_avals = [SimpleNamespace(shape=all_raw[i].shape, dtype=all_raw[i].dtype) for i in kept_sorted]
    in_shardings = [sh] * len(kept_sorted)
    in_layouts = [None] * len(kept_sorted)
    # Distinct aval instances (not == by identity, only matching shape/dtype) for out_avals!
    out_avals = [
        SimpleNamespace(shape=active_kv[0].shape, dtype=active_kv[0].dtype),
        SimpleNamespace(shape=active_kv[1].shape, dtype=active_kv[1].dtype),
        SimpleNamespace(shape=active_kv[2].shape, dtype=active_kv[2].dtype),
        SimpleNamespace(shape=(4, 8), dtype=np.float32),
        SimpleNamespace(shape=(4, 16), dtype=np.float32),
        SimpleNamespace(shape=(4,), dtype=np.int32),
    ]

    exec_calls: list[list[object]] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[1].data + 1.0, sh),
        lambda _bufs: _FakeDeviceArray(np.ones((2, 4), dtype=np.float32), sh),
        lambda bufs: _FakeDeviceArray(bufs[2].data + 2.0, sh),
        lambda _bufs: _FakeDeviceArray(np.zeros((4, 8), dtype=np.float32), sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), sh),
        lambda bufs: _FakeDeviceArray(np.full((4,), int(bufs[4].data[0]), dtype=np.int32), sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_ro_model_step",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=in_shardings, in_layouts=in_layouts),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[sh] * 6),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=kept_var_idx,
        mut=None,
        pgle_profiler=None,
    )
    in_tree = jax.tree_util.tree_structure(((gs, go, active_kv, ro_kv, sample_meta), {}))
    out_tree = jax.tree_util.tree_structure((tuple([0] * len(active_kv)), 0, 0, 0))
    fallback_calls: list[tuple] = []

    class _FakeCompiled:
        _params = SimpleNamespace(is_high=False, out_tree=out_tree, in_tree=in_tree, const_args=[])
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call, in_avals=in_avals, out_avals=out_avals, _xla_out_layouts=None
        )

        def __call__(self, *args):
            fallback_calls.append(args)
            return active_kv, "fb_h", "fb_l", "fb_g"

    caller = _DirectAotFlatCaller.try_wrap(
        _FakeCompiled(),
        n_gs=1,
        n_go=0,
        n_kv=3,
        n_ro=2,
        sample_metadata=sample_meta,
    )
    assert isinstance(caller, _DirectAotFlatCaller)
    assert caller._ro_slots == ()  # ALL readonly sidecars DCE'd!
    assert caller._kv_contiguous is False  # active_kv[1] DCE'd!
    assert caller._kv_out_matches_in is True  # STILL fast-splices non-contiguous KV leaves!
    assert caller._fast_slab_meta is True  # cache_groups supported!
    assert caller._meta_contiguous is True

    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _s, _layouts, _sem, args: list(args)
    flatten_calls = {"n": 0}
    orig_flatten = caller._dispatch_flatten

    def _counting_flatten(x):
        flatten_calls["n"] += 1
        return orig_flatten(x)

    caller._dispatch_flatten = _counting_flatten

    kv1, _h1, _l1, g1 = caller.call_fast(
        gs,
        go,
        active_kv,
        sample_meta,
        ro_kv_leaves=ro_kv,
        fast_meta_leaves=meta_leaves,
        graph_args_gen=1,
        kv_verified=True,
    )
    assert flatten_calls["n"] == 0  # fast_meta_leaves bypassed dispatch_flatten!
    assert len(fallback_calls) == 0
    assert len(exec_calls) == 1
    assert len(exec_calls[0]) == len(kept_sorted)
    np.testing.assert_array_equal(kv1[0].data, active_kv[0].data + 1.0)
    np.testing.assert_array_equal(kv1[2].data, active_kv[2].data + 2.0)
    np.testing.assert_array_equal(g1.data, np.full((4,), 3, dtype=np.int32))
    assert all(caller._bufs[i] is None for i in range(1, len(kept_sorted)))


def test_direct_aot_sampler_caller_and_contiguous_prefix_compaction():
    """Verify _DirectAotSamplerCaller pointer caching/fallback and contiguous-prefix compaction parity."""
    sh = "replicated"
    args = (
        _FakeDeviceArray(np.ones((6, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.zeros((10, 4), dtype=np.int32), sh),
        _FakeDeviceArray(np.array([4, 4], dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((4, 16), dtype=np.float32), sh),
        _FakeDeviceArray(np.array([0, 1], dtype=np.uint32), sh),
        _FakeDeviceArray(np.zeros((8, 16), dtype=np.uint32), sh),
    )
    # Simulate top_p sampler (6 in -> 3 out, token_counts_full DCE'd!)
    kept_var_idx = {0, 1, 2, 3, 4}
    in_avals = [SimpleNamespace(shape=args[i].shape, dtype=args[i].dtype) for i in range(5)]
    exec_calls: list[list[object]] = []
    raise_flag = {"boom": False}

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            if raise_flag["boom"]:
                raise RuntimeError("sampler boom")
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[4].data + 1, sh),
        lambda _bufs: _FakeDeviceArray(np.arange(4, dtype=np.int32), sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4,), dtype=np.bool_), sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_top_p",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh] * 5, in_layouts=[None] * 5),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[sh] * 3),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=kept_var_idx,
        mut=None,
        pgle_profiler=None,
    )
    fallback_calls: list[tuple] = []

    class _FakeCompiled:
        _params = SimpleNamespace(
            is_high=False,
            in_tree=jax.tree_util.tree_structure((tuple([0] * 6), {})),
            out_tree=jax.tree_util.tree_structure((0, 0, 0)),
            const_args=[],
        )
        _executable = SimpleNamespace(unsafe_call=unsafe_call, in_avals=in_avals)

        def __call__(self, *a):
            fallback_calls.append(a)
            return "fb_rng", "fb_tok", "fb_mask"

    caller = _DirectAotSamplerCaller.try_wrap(_FakeCompiled(), num_inputs=6, num_outputs=3)
    assert isinstance(caller, _DirectAotSamplerCaller)
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _s, _layouts, _sem, a: list(a)

    rng1, tok1, mask1 = caller(*args)
    assert len(exec_calls) == 1 and len(fallback_calls) == 0
    np.testing.assert_array_equal(tok1.data, np.arange(4, dtype=np.int32))
    assert mask1.data.all()
    assert all(b is None for b in caller._bufs)

    # Step 2 with fresh logits + rng1, same packed metadata -> hits _prev_leaves cache on slots 0, 1, 2!
    logits2 = _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), sh)
    rng2, _tok2, _mask2 = caller(args[0], args[1], args[2], logits2, rng1, args[5])
    assert len(exec_calls) == 2 and len(fallback_calls) == 0
    np.testing.assert_array_equal(rng2.data, np.array([2, 3], dtype=np.uint32))

    # Exception still clears bufs in finally:.
    raise_flag["boom"] = True
    with pytest.raises(RuntimeError, match="sampler boom"):
        caller(args[0], args[1], args[2], logits2, rng2, args[5])
    assert all(b is None for b in caller._bufs)
    raise_flag["boom"] = False

    # Non-ArrayImpl (e.g. typed PRNGKeyArray stand-in) falls back cleanly.
    res_fb = caller(args[0], args[1], args[2], logits2, object(), args[5])
    assert res_fb == ("fb_rng", "fb_tok", "fb_mask")
    assert len(fallback_calls) == 1

    caller.clear_bound_args()
    assert all(x is None for x in caller._prev_leaves)
    assert all(x is None for x in caller._prev_bufs)

    # Contiguous-prefix compaction parity vs sparse compaction in SamplerRuntime.
    def _mk_runtime(max_reqs: int = 8) -> SamplerRuntime:
        rt = SamplerRuntime.__new__(SamplerRuntime)
        rt.max_num_reqs = max_reqs
        rt._sampler_min_input_pad = 1
        rt._sampler_gather_positions_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_sampling_seeds_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_scatter_positions_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_window_row_indices_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_scheduled_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_seq_lens_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_active_mask_cpu = np.zeros((max_reqs,), dtype=np.bool_)
        rt._sampler_temperature_cpu = np.ones((max_reqs,), dtype=np.float32)
        rt._sampler_top_p_cpu = np.ones((max_reqs,), dtype=np.float32)
        rt._sampler_top_k_cpu = np.zeros((max_reqs,), dtype=np.int32)
        rt._sampler_min_p_cpu = np.zeros((max_reqs,), dtype=np.float32)
        rt._sampler_frequency_penalties_cpu = np.zeros((max_reqs,), dtype=np.float32)
        rt._sampler_presence_penalties_cpu = np.zeros((max_reqs,), dtype=np.float32)
        rt._sampler_repetition_penalties_cpu = np.ones((max_reqs,), dtype=np.float32)
        rt._sampler_prefix_cpu_by_reqs = {}
        return rt

    rt_fast = _mk_runtime(8)
    for sample_n in (3, 4, 8):
        sched = np.array([1] * sample_n + [0] * (8 - sample_n), dtype=np.int32)
        active = np.array([True] * sample_n + [False] * (8 - sample_n), dtype=np.bool_)
        rows = np.arange(8, dtype=np.int32) + 10
        comp = np.arange(8, dtype=np.int32) * 3 + 5
        temp = np.linspace(0.2, 1.0, 8, dtype=np.float32)
        top_p = np.full((8,), 0.9, dtype=np.float32)
        top_k = np.full((8,), 32, dtype=np.int32)
        min_p = np.full((8,), 0.05, dtype=np.float32)
        freq = np.zeros((8,), dtype=np.float32)
        pres = np.zeros((8,), dtype=np.float32)
        rep = np.ones((8,), dtype=np.float32)

        cnt, pad_n, tot = rt_fast._prepare_compact_sampler_window(
            padded_num_reqs=8,
            scheduled_full_cpu=sched,
            active_mask_full_cpu=active,
            window_row_indices_cpu=rows,
            num_computed_tokens_cpu=comp,
            temperature_cpu=temp,
            top_p_cpu=top_p,
            top_k_cpu=top_k,
            min_p_cpu=min_p,
            frequency_penalties_cpu=freq,
            presence_penalties_cpu=pres,
            repetition_penalties_cpu=rep,
        )
        assert cnt == sample_n
        assert tot == sample_n
        np.testing.assert_array_equal(rt_fast._sampler_gather_positions_cpu[:cnt], np.arange(cnt, dtype=np.int32))
        np.testing.assert_array_equal(rt_fast._sampler_window_row_indices_cpu[:cnt], rows[:cnt])
        np.testing.assert_array_equal(rt_fast._sampler_seq_lens_cpu[:cnt], comp[:cnt] + sched[:cnt])
        np.testing.assert_array_equal(rt_fast._sampler_temperature_cpu[:cnt], temp[:cnt])
        if cnt < pad_n:
            assert not rt_fast._sampler_active_mask_cpu[cnt:pad_n].any()
            np.testing.assert_array_equal(
                rt_fast._sampler_scatter_positions_cpu[cnt:pad_n],
                8 + np.arange(cnt, pad_n, dtype=np.int32),
            )


def test_model_runner_stochastic_dense_prefix_handoff_zero_h2d_and_placeholder_update(monkeypatch):
    """Verify stochastic dense-prefix token handoff issues ZERO H2D puts when sampled_len < max_num_reqs."""
    put_calls: list[object] = []

    def _fake_put(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        put_calls.append(payload)
        return _FakeDeviceArray(np.asarray(payload), sharding)

    def _fake_take(sampled, rows):
        s = sampled.data
        r = rows.data
        out = np.where((r >= 0) & (r < s.shape[0]), s[np.clip(r, 0, max(s.shape[0] - 1, 0))], 0).astype(np.int32)
        return _FakeDeviceArray(out, sampled.sharding)

    monkeypatch.setattr(mr_mod, "put_host_payload", _fake_put)
    monkeypatch.setattr(mr_mod, "_take_handoff_tokens", _fake_take)

    runner = eSurgeRunner.__new__(eSurgeRunner)
    runner.metadata = _make_config(dp=1)
    runner.num_reqs_max_model_len = 16
    runner.max_model_len = 64
    runner.executor_manager = SimpleNamespace(max_num_reqs=16, _empty_sharding="replicated")
    runner.sequence_buffer = SimpleNamespace(
        num_computed_tokens=np.array([10, 12, 8, 15] + [0] * 12, dtype=np.int32),
        num_tokens_no_spec=np.array([11, 13, 9, 16] + [0] * 12, dtype=np.int32),
        num_tokens=np.array([11, 13, 9, 16] + [0] * 12, dtype=np.int32),
    )
    runner._handoff_positions_cache = {}
    runner._handoff_scalar_cache = {}
    runner._uses_spmd_dp = lambda: False

    # Stochastic decode: padded_num_reqs=4 < max_num_reqs=16 -> sampled_token_ids has shape (4,)!
    sampled_4 = _FakeDeviceArray(np.array([101, 202, 303, 404], dtype=np.int32), "replicated")
    pre_results = SimpleNamespace(
        windows=[
            SimpleNamespace(
                req_ids=["r0", "r1", "r2", "r3"],
                row_positions=[0, 1, 2, 3],
                valid_mask=[True, True, True, True],
                sampled_token_ids=sampled_4,
                device_handoff_token_ids=None,
            )
        ]
    )
    req_ids_window = ["r0", "r1", "r2", "r3"]
    scheduled_list = [1, 1, 1, 1]
    window_rows = np.array([0, 1, 2, 3], dtype=np.int32)

    # First call populates cached positions [0..15] and scalars (4, 0).
    h1 = runner._build_device_token_handoff(
        pre_results=pre_results,
        req_ids_window=req_ids_window,
        scheduled_list=scheduled_list,
        window_row_indices=window_rows,
        num_tokens_static=4,
    )
    assert h1 is not None
    expected_tokens = np.array([101, 202, 303, 404] + [0] * 12, dtype=np.int32)
    np.testing.assert_array_equal(h1.token_ids.data, expected_tokens)
    np.testing.assert_array_equal(h1.input_positions.data, np.arange(16, dtype=np.int32))
    assert int(h1.count.data) == 4 and int(h1.offset.data) == 0

    # Steady-state second call: ZERO H2D puts!
    put_calls.clear()
    sampled_next = _FakeDeviceArray(np.array([505, 606, 707, 808], dtype=np.int32), "replicated")
    pre_results.windows[0].sampled_token_ids = sampled_next
    h2 = runner._build_device_token_handoff(
        pre_results=pre_results,
        req_ids_window=req_ids_window,
        scheduled_list=scheduled_list,
        window_row_indices=window_rows,
        num_tokens_static=4,
    )
    assert put_calls == [], f"Expected ZERO H2D puts on steady stochastic dense handoff, got {len(put_calls)}"
    np.testing.assert_array_equal(h2.token_ids.data, np.array([505, 606, 707, 808] + [0] * 12, dtype=np.int32))

    # Verify _update_placeholder with empty and non-empty discard list.
    r0 = SimpleNamespace(req_id="r0", output_token_ids=[11])
    r1 = SimpleNamespace(req_id="r1", output_token_ids=[22])
    mapping = runner._update_placeholder([], [(0, 0, r0, 11), (1, 1, r1, 13)])
    assert mapping == {"r0": 0, "r1": 1}
    assert r0.output_token_ids == [11, 0] and r1.output_token_ids == [22, 0]
    assert runner.sequence_buffer.num_tokens[0] == 12 and runner.sequence_buffer.num_tokens[1] == 14

    mapping2 = runner._update_placeholder([0], [(0, 0, r0, 12), (1, 1, r1, 14)])
    assert mapping2 == {"r1": 1}
    assert r0.output_token_ids == [11, 0] and r1.output_token_ids == [22, 0, 0]


def test_runner_execution_manager_takes_flat_spmd_fastpath_and_respects_overrides(monkeypatch):
    """Verify real RunnerExecutionManager hits _execute_model_spmd_flat while honoring overrides/monkeypatches."""
    sh = "replicated"
    layout = StepI32SlabLayout.build(num_tokens=4, max_num_reqs=4, includes_tokens=True)
    pages = _FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), sh)
    handoff = tuple(_FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh) for _ in range(4))

    def _mk_meta(step_val: int):
        slab = _FakeDeviceArray(np.full((layout.total_len,), step_val, dtype=np.int32), sh)
        meta = BatchMetadata(
            pages_tables=pages,
            packed_step_i32=slab,
            step_i32_layout=layout,
            input_token_handoff_positions=handoff[0],
            input_token_handoff_ids=handoff[1],
            input_token_handoff_count=handoff[2],
            input_token_handoff_offset=handoff[3],
        )
        leaves = (pages, slab, handoff[0], handoff[1], handoff[2], handoff[3])
        return meta, leaves

    sample_meta, sample_leaves = _mk_meta(1)
    gs = (_FakeDeviceArray(np.ones((4, 4), dtype=np.float32), sh),)
    go = ()
    kv_init = (_FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), sh),)
    kv_treedef = jax.tree_util.tree_structure(list(kv_init))

    all_raw = [*gs, *kv_init, *sample_leaves]
    kept_sorted = list(range(len(all_raw)))
    in_avals = [SimpleNamespace(shape=a.shape, dtype=a.dtype) for a in all_raw]
    out_avals = [
        SimpleNamespace(shape=kv_init[0].shape, dtype=kv_init[0].dtype),
        SimpleNamespace(shape=(4, 8), dtype=np.float32),
        SimpleNamespace(shape=(4, 16), dtype=np.float32),
        SimpleNamespace(shape=(4,), dtype=np.int32),
    ]
    exec_calls: list[int] = []
    shard_args_calls: list[int] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(len(bufs))
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[1].data + 1.0, sh),
        lambda _bufs: _FakeDeviceArray(np.zeros((4, 8), dtype=np.float32), sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), sh),
        lambda bufs: _FakeDeviceArray(np.full((4,), int(bufs[3].data[0]), dtype=np.int32), sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_runner_flat",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh] * len(all_raw), in_layouts=[None] * len(all_raw)),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[sh] * 4),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=set(kept_sorted),
        mut=None,
        pgle_profiler=None,
    )
    in_tree = jax.tree_util.tree_structure(((gs, go, kv_init, sample_meta), {}))
    out_tree = jax.tree_util.tree_structure(((0,), 0, 0, 0))
    fallback_calls: list[tuple] = []

    class _FakeCompiled:
        _params = SimpleNamespace(is_high=False, out_tree=out_tree, in_tree=in_tree, const_args=[])
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call, in_avals=in_avals, out_avals=out_avals, _xla_out_layouts=None
        )

        def __call__(self, *args):
            fallback_calls.append(args)
            return kv_init, "fb_h", "fb_l", "fb_g"

    caller = _DirectAotFlatCaller.try_wrap(_FakeCompiled(), n_gs=1, n_go=0, n_kv=1, sample_metadata=sample_meta)
    assert isinstance(caller, _DirectAotFlatCaller)
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _s, _l, _sem, args: (shard_args_calls.append(len(args)), list(args))[1]

    call_fast_seen: list[tuple[int, bool, bool]] = []
    orig_call_fast = _DirectAotFlatCaller.call_fast

    def _spy_call_fast(self, *args, **kwargs):
        if self is caller:
            call_fast_seen.append(
                (
                    int(kwargs.get("graph_args_gen", -1)),
                    bool(kwargs.get("kv_verified", False)),
                    kwargs.get("fast_meta_leaves") is not None,
                )
            )
        return orig_call_fast(self, *args, **kwargs)

    monkeypatch.setattr(_DirectAotFlatCaller, "call_fast", _spy_call_fast)

    step_counter = {"n": 0}
    preparer = SimpleNamespace(
        _last_fast_slab_meta=None,
        _last_fast_slab_leaves=None,
        last_prep_stats={"prep_host_time": 0.0, "prep_put_time": 0.0, "prep_extra_put_time": 0.0},
    )

    def _prepare_batch_metadata(**_kwargs):
        step_counter["n"] += 1
        meta, leaves = _mk_meta(step_counter["n"])
        preparer._last_fast_slab_meta = meta
        preparer._last_fast_slab_leaves = leaves
        return meta, "ids", "pos", "sched", "act"

    preparer.prepare_batch_metadata = _prepare_batch_metadata

    model_executor = SimpleNamespace(
        _flat_kv_args=True,
        _kv_pages_treedef=kv_treedef,
        _kv_active_indices=(),
        _kv_readonly_indices=(),
        _graph_args_gen=7,
        full_hidden_state_max_tokens=0,
        _uses_mpmd_mesh=lambda: False,
        has_separate_decode_model_step=lambda nt, pnr: True,
        get_compiled_flat=lambda **kwargs: (caller, (kwargs["num_tokens"], kwargs["padded_num_reqs"], "decode", "aot")),
        runtime_graph_args=lambda: (gs, go),
        last_pipeline_stats=lambda: {},
    )

    mgr = RunnerExecutionManager.__new__(RunnerExecutionManager)
    mgr.model = SimpleNamespace(mesh=SimpleNamespace(is_mpmd=False))
    mgr.graphstate = None
    mgr.graphother = None
    mgr.use_aot_forward = True
    mgr._debug_mode = False
    mgr._verbose = False
    mgr._pp_microbatch = None
    mgr._empty_sharding = sh
    mgr.host_payloads_replicated = True
    mgr.rng_key = "rng0"
    mgr.cache_group_configs = ()
    mgr._req_num_tokens_placeholder = None
    mgr._greedy_mask_cache = {}
    mgr._greedy_total_tokens_cache = {}
    mgr._kv_pages_obj = list(kv_init)
    mgr._kv_pages_flat = None
    mgr._kv_pages_readonly = None
    mgr._kv_pages_active_indices = ()
    mgr._kv_pages_readonly_indices = ()
    mgr._kv_pages_treedef = None
    mgr._kv_pages_flat_source = None
    mgr._batch_preparer = preparer
    mgr._model_executor = model_executor
    mgr.sampler_runtime = SimpleNamespace(_sampler_token_counts="counts")
    mgr._require_precompiled_variants = lambda **_kwargs: None

    monkeypatch.setattr(em_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(
        em_mod,
        "put_host_payload",
        lambda payload, sharding, **_k: _FakeDeviceArray(np.asarray(payload), sharding),
    )

    # Real RunnerExecutionManager MUST use the flat SPMD fastpath!
    assert mgr._uses_default_execute_model() is True

    exec_kwargs = dict(
        num_tokens=4,
        scheduled_full_cpu=np.array([1, 1, 1, 1], dtype=np.int32),
        req_num_tokens_full_cpu=np.array([5, 5, 5, 5], dtype=np.int32),
        active_mask_full_cpu=np.array([True, True, True, True], dtype=np.bool_),
        window_row_indices_cpu=np.array([0, 1, 2, 3], dtype=np.int32),
        input_ids_buf="ids",
        position_ids_buf="pos",
        padded_num_reqs=4,
        token_ids_cpu=np.zeros((4, 8), dtype=np.int32),
        num_computed_tokens_cpu=np.array([5, 5, 5, 5], dtype=np.int32),
        temperature_cpu=np.zeros((4,), dtype=np.float32),
        top_p_cpu=np.ones((4,), dtype=np.float32),
        top_k_cpu=np.zeros((4,), dtype=np.int32),
        min_p_cpu=np.zeros((4,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((4,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((4,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((4,), dtype=np.float32),
        page_table_cpu=np.zeros((4, 2), dtype=np.int32),
        wait_for_outputs=False,
    )

    out1, *_ = mgr.execute(**exec_kwargs)
    out2, *_ = mgr.execute(**exec_kwargs)
    assert len(fallback_calls) == 0
    assert len(exec_calls) == 2
    assert shard_args_calls == [1]  # static weights bound ONCE on step 1, ZERO times on step 2!
    assert call_fast_seen == [(7, False, True), (7, True, True)]
    assert mgr._last_model_request_bucket == 4
    np.testing.assert_array_equal(out1.data, np.full((4,), 1, dtype=np.int32))
    np.testing.assert_array_equal(out2.data, np.full((4,), 2, dtype=np.int32))
    assert mgr._kv_pages_obj is None  # stayed flat, no per-step tree_unflatten!
    np.testing.assert_array_equal(mgr._kv_pages_flat[0].data, np.full((2, 4), 2.0, dtype=np.float32))

    # Overrides & monkeypatches MUST disable the flat SPMD bypass cleanly.
    class _CustomSub(RunnerExecutionManager):
        def execute_model(self, *args, **kwargs):
            return super().execute_model(*args, **kwargs)

    assert _CustomSub.__new__(_CustomSub)._uses_default_execute_model() is False

    mgr.execute_model = lambda *a, **k: None
    assert mgr._uses_default_execute_model() is False
    del mgr.execute_model
    assert mgr._uses_default_execute_model() is True

    with monkeypatch.context() as mp:
        mp.setattr(ExecutionManager, "execute_model", lambda self, *a, **k: None)
        assert mgr._uses_default_execute_model() is False

    with monkeypatch.context() as mp:
        mp.setattr(RunnerExecutionManager, "execute_model", lambda self, *a, **k: None)
        assert mgr._uses_default_execute_model() is False


def test_model_side_inputs_consolidated_slab_put_and_direct_aot_fastpath(monkeypatch):
    """Verify model_side_inputs (DeepSeek-V4.1 Engram / Gemma-4) consolidate into 1 H2D put + AOT fast_meta_leaves."""
    put_log: list[tuple[int, tuple[tuple[int, ...], ...]]] = []
    monkeypatch.setattr(bp_mod.jax, "Array", _FakeDeviceArray)
    monkeypatch.setattr(bp_mod.jax, "device_put", lambda x, sharding=None, **_k: x)
    monkeypatch.setattr(bp_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)

    def _put_as_dev(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        if isinstance(payload, tuple):
            put_log.append((len(payload), tuple(tuple(np.asarray(x).shape) for x in payload)))
            return tuple(_FakeDeviceArray(np.asarray(x).copy(), sharding) for x in payload)
        put_log.append((1, (tuple(np.asarray(payload).shape),)))
        return _FakeDeviceArray(np.asarray(payload).copy(), sharding)

    monkeypatch.setattr(bp_mod, "put_host_payload", _put_as_dev)
    monkeypatch.setattr(
        BatchMetadataPreparer,
        "_get_default_handoff_zeros",
        lambda self: (
            _FakeDeviceArray(np.zeros((self.max_num_reqs,), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((self.max_num_reqs,), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((), dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.zeros((), dtype=np.int32), "replicated"),
        ),
    )

    cfg = _make_config(version="v3", max_num_seqs=8, dp=1)
    group_cfgs = (_make_config(version="v3", max_num_seqs=8, dp=1),)
    preparer = BatchMetadataPreparer(
        metadata=cfg,
        empty_sharding="replicated",
        max_num_tokens=32,
        max_num_reqs=8,
        max_model_len=64,
        min_input_pad=4,
        cache_group_configs=group_cfgs,
        layer_to_cache_group=(0,),
        pack_step_i32=True,
    )

    # Deliberately pass unsorted dict keys to prove sorted JAX PyTree alignment.
    for step in range(2):
        step_kwargs = _sample_step_inputs(max_num_reqs=8, num_tokens_static=8, page_table_version=1)
        step_kwargs["cache_group_inputs"] = (
            CacheGroupInputs(
                page_table_cpu=step_kwargs["page_table_cpu"] + 1,
                page_table_version=1,
                window_identity=tuple(range(8)),
            ),
        )
        step_kwargs["model_side_inputs_cpu"] = {
            "tokens_to_end": np.full((8,), 10 + step, dtype=np.int32),
            "engram_hash_ids": np.arange(8 * 4, dtype=np.int32).reshape(8, 4) + step,
        }
        put_log.clear()
        meta, *_ = preparer.prepare_batch_metadata(**step_kwargs)
        if step == 1:
            # Steady decode: ONE single consolidated put containing (slab, engram_hash_ids, tokens_to_end)!
            assert len(put_log) == 1, f"Expected 1 consolidated put with model_side_inputs, got {put_log}"
            assert put_log[0][0] == 3
            assert put_log[0][1][1] == (8, 4)
            assert put_log[0][1][2] == (8,)
            assert preparer.last_prep_stats["prep_extra_put_time"] == 0.0

        assert preparer._last_fast_slab_meta is meta
        assert preparer._last_fast_slab_leaves is not None
        expected_leaves = jax.tree_util.tree_leaves(meta)
        assert len(preparer._last_fast_slab_leaves) == len(expected_leaves) == 9  # 6 base + 2 side + 1 group
        assert all(a is b for a, b in zip(preparer._last_fast_slab_leaves, expected_leaves, strict=True))

    # Verify _DirectAotFlatCaller accepts model_side_inputs on the zero-flatten fastpath and rejects key mismatch!
    sh = "replicated"
    gs = (_FakeDeviceArray(np.ones((4, 4), dtype=np.float32), sh),)
    go = ()
    kv = (_FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), sh),)
    meta_leaves = preparer._last_fast_slab_leaves
    all_raw = [*gs, *kv, *meta_leaves]
    in_avals = [SimpleNamespace(shape=a.shape, dtype=a.dtype) for a in all_raw]
    out_avals = [
        SimpleNamespace(shape=kv[0].shape, dtype=kv[0].dtype),
        SimpleNamespace(shape=(8, 4), dtype=np.float32),
        SimpleNamespace(shape=(4, 16), dtype=np.float32),
        SimpleNamespace(shape=(4,), dtype=np.int32),
    ]
    exec_calls: list[int] = []
    fallback_calls: list[tuple] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(len(bufs))
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[1].data + 1.0, sh),
        lambda _bufs: _FakeDeviceArray(np.zeros((8, 4), dtype=np.float32), sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), sh),
        lambda bufs: _FakeDeviceArray(np.full((4,), int(bufs[8].data[0, 0]), dtype=np.int32), sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_engram_step",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh] * len(all_raw), in_layouts=[None] * len(all_raw)),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[sh] * 4),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=set(range(len(all_raw))),
        mut=None,
        pgle_profiler=None,
    )
    in_tree = jax.tree_util.tree_structure(((gs, go, kv, meta), {}))
    out_tree = jax.tree_util.tree_structure(((0,), 0, 0, 0))

    class _FakeCompiled:
        _params = SimpleNamespace(is_high=False, out_tree=out_tree, in_tree=in_tree, const_args=[])
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call, in_avals=in_avals, out_avals=out_avals, _xla_out_layouts=None
        )

        def __call__(self, *args):
            fallback_calls.append(args)
            return kv, "fb_h", "fb_l", "fb_g"

    caller = _DirectAotFlatCaller.try_wrap(_FakeCompiled(), n_gs=1, n_go=0, n_kv=1, sample_metadata=meta)
    assert isinstance(caller, _DirectAotFlatCaller)
    assert caller._fast_slab_meta is True
    assert caller._expected_side_input_keys == ("engram_hash_ids", "tokens_to_end")
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _s, _l, _sem, args: list(args)

    flatten_calls = {"n": 0}
    orig_flatten = caller._dispatch_flatten

    def _counting_flatten(x):
        flatten_calls["n"] += 1
        return orig_flatten(x)

    caller._dispatch_flatten = _counting_flatten

    _, _, _, g1 = caller.call_fast(gs, go, kv, meta, fast_meta_leaves=meta_leaves, graph_args_gen=1, kv_verified=True)
    assert flatten_calls["n"] == 0
    assert len(exec_calls) == 1 and len(fallback_calls) == 0
    np.testing.assert_array_equal(g1.data, np.full((4,), 1, dtype=np.int32))

    # Different side-input key set MUST NOT silently take fast_meta_leaves; must fall back cleanly!
    mismatched_meta = meta.replace(
        model_side_inputs={
            "engram_hash_ids": meta.model_side_inputs["engram_hash_ids"],
            "other_key": meta.model_side_inputs["tokens_to_end"],
        }
    )
    res_fb = caller.call_fast(
        gs, go, kv, mismatched_meta, fast_meta_leaves=meta_leaves, graph_args_gen=1, kv_verified=True
    )
    assert res_fb[3] == "fb_g"
    assert len(fallback_calls) == 1


def test_direct_aot_sharding_identity_cache_and_cpp_batched_put_fastpath(monkeypatch):
    """Verify per-slot sharding identity caching in AOT callers and JAX 0.11 batched_device_put fastpath."""

    class _CountingSharding:
        def __init__(self, tag: str, counter: dict[str, int]):
            self.tag = tag
            self.counter = counter

        def __eq__(self, other: object) -> bool:
            self.counter["eq"] += 1
            return isinstance(other, _CountingSharding) and self.tag == other.tag

    eq_counter = {"eq": 0}
    exp_sh = _CountingSharding("repl", eq_counter)
    # Distinct equal sharding object (models XLA canonicalizing NamedSharding into a distinct equal instance).
    leaf_sh = _CountingSharding("repl", eq_counter)
    assert leaf_sh is not exp_sh

    # 1) _DirectAotSamplerCaller sharding-identity cache: fresh logits + rng with leaf_sh only runs __eq__ ONCE!
    args1 = (
        _FakeDeviceArray(np.ones((6, 4), dtype=np.float32), leaf_sh),
        _FakeDeviceArray(np.zeros((10, 4), dtype=np.int32), leaf_sh),
        _FakeDeviceArray(np.array([4, 4], dtype=np.int32), leaf_sh),
        _FakeDeviceArray(np.zeros((4, 16), dtype=np.float32), leaf_sh),
        _FakeDeviceArray(np.array([0, 1], dtype=np.uint32), leaf_sh),
        _FakeDeviceArray(np.zeros((8, 16), dtype=np.uint32), leaf_sh),
    )
    in_avals = [SimpleNamespace(shape=args1[i].shape, dtype=args1[i].dtype) for i in range(5)]

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[4].data + 1, leaf_sh),
        lambda _bufs: _FakeDeviceArray(np.arange(4, dtype=np.int32), leaf_sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4,), dtype=np.bool_), leaf_sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_sh_cache_sampler",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[exp_sh] * 5, in_layouts=[None] * 5),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[exp_sh] * 3),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3, 4},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeSamplerCompiled:
        _params = SimpleNamespace(
            is_high=False,
            in_tree=jax.tree_util.tree_structure((tuple([0] * 6), {})),
            out_tree=jax.tree_util.tree_structure((0, 0, 0)),
            const_args=[],
        )
        _executable = SimpleNamespace(unsafe_call=unsafe_call, in_avals=in_avals)

        def __call__(self, *a):
            raise AssertionError("Should not fall back")

    sampler_caller = _DirectAotSamplerCaller.try_wrap(_FakeSamplerCompiled(), num_inputs=6, num_outputs=3)
    sampler_caller._array_impl_type = _FakeDeviceArray

    eq_counter["eq"] = 0
    rng1, _, _ = sampler_caller(*args1)
    assert eq_counter["eq"] == 5  # checked once per slot on step 1
    # Step 2 & 3 with brand new logits + rng (same leaf_sh instance): ZERO __eq__ calls!
    logits2 = _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), leaf_sh)
    rng2, _, _ = sampler_caller(args1[0], args1[1], args1[2], logits2, rng1, args1[5])
    logits3 = _FakeDeviceArray(np.full((4, 16), 2.0, dtype=np.float32), leaf_sh)
    sampler_caller(args1[0], args1[1], args1[2], logits3, rng2, args1[5])
    assert eq_counter["eq"] == 5

    sampler_caller.clear_bound_args()
    assert all(s is exp_sh for s in sampler_caller._ok_shardings)

    # 2) BatchMetadataPreparer C++ batched_device_put fastpath when use_cpp_shard_args is False (JAX 0.11 default).
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl_sh = NamedSharding(mesh1, PartitionSpec())
    fast_put_calls: list[tuple] = []
    fallback_put_calls: list[int] = []

    monkeypatch.setattr(bp_mod, "_jax_config", SimpleNamespace(use_cpp_shard_args=SimpleNamespace(value=False)))
    monkeypatch.setattr(
        bp_mod,
        "_FAST_BATCHED_DEVICE_PUT",
        lambda aval, sharding, xs, devs, committed: (
            fast_put_calls.append((aval.shape, aval.dtype, sharding, len(xs), len(devs), committed)),
            _FakeDeviceArray(xs[0], sharding),
        )[1],
    )
    # Keep put_host_payload & jax.device_put identical to their defaults so the fastpath gate opens!
    prep = BatchMetadataPreparer.__new__(BatchMetadataPreparer)
    prep._empty_sharding = repl_sh

    slab = np.arange(16, dtype=np.int32)
    out_single = prep._put_single_i32_slab(slab, put_replicated=True)
    assert isinstance(out_single, _FakeDeviceArray)
    assert len(fast_put_calls) == 1
    assert fast_put_calls[0][0] == (16,) and fast_put_calls[0][1] == np.dtype(np.int32) and fast_put_calls[0][5] is True

    # Multi-item replicated transfer (e.g. slab + engram_hash_ids) hits C++ fastpath for both arrays.
    side = np.arange(32, dtype=np.int32).reshape(8, 4)
    out_pair = prep._put_replicated_np_items([slab, side], put_replicated=True)
    assert len(out_pair) == 2
    assert len(fast_put_calls) == 3
    assert fast_put_calls[2][0] == (8, 4)

    # x64-sensitive int64 array MUST NOT bypass put_host_payload (falls back cleanly).
    monkeypatch.setattr(
        bp_mod,
        "put_host_payload",
        lambda payload, sharding, **_k: (
            fallback_put_calls.append(len(payload) if isinstance(payload, tuple) else 1),
            tuple(_FakeDeviceArray(x, sharding) for x in payload)
            if isinstance(payload, tuple)
            else _FakeDeviceArray(payload, sharding),
        )[1],
    )
    i64 = np.arange(8, dtype=np.int64)
    out_i64 = prep._put_replicated_np_items([slab, i64], put_replicated=True)
    assert len(out_i64) == 2
    assert fallback_put_calls == [2]


def test_sampler_index_cache_greedy_mask_cache_and_decode_only_fastpath(monkeypatch):
    """Verify SamplerRuntime scatter/gather caching, multi-entry greedy mask cache, and _is_decode_only_window."""
    from easydel.inference.esurge.runners.executors import sampler_executor as se_mod

    put_calls: list[tuple[int, tuple[int, ...]]] = []

    def _fake_put(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        if isinstance(payload, tuple):
            put_calls.append((len(payload), tuple(np.asarray(payload[0]).shape)))
            return tuple(_FakeDeviceArray(np.asarray(x).copy(), sharding) for x in payload)
        arr = np.asarray(payload)
        put_calls.append((1, tuple(arr.shape)))
        return _FakeDeviceArray(arr.copy(), sharding)

    broadcast_flag = {"need": False}
    monkeypatch.setattr(se_mod, "put_host_payload", _fake_put)
    monkeypatch.setattr(se_mod, "host_payload_broadcast_needed", lambda *_a, **_k: broadcast_flag["need"])
    monkeypatch.setattr(se_mod, "device_put_equality_check_redundant", lambda *_a, **_k: True)
    monkeypatch.setattr(
        se_mod, "_logit_rows_prefix", lambda logits, rows: _FakeDeviceArray(logits.data[:rows], logits.sharding)
    )
    monkeypatch.setattr(
        se_mod,
        "_logit_rows_at",
        lambda logits, pos: _FakeDeviceArray(logits.data[pos.data], logits.sharding),
    )

    def _mock_sampler(packed_f32, packed_i32, packed_misc_i32, logits, rng_key, token_counts):
        del packed_f32, packed_i32, packed_misc_i32, logits
        return (
            rng_key,
            _FakeDeviceArray(np.array([10, 20], dtype=np.int32), "replicated"),
            _FakeDeviceArray(np.array([True, True], dtype=bool), "replicated"),
            token_counts,
        )

    rt = SamplerRuntime.__new__(SamplerRuntime)
    rt.host_payloads_replicated = True
    rt.request_seeds = None
    rt._sampler_executor = SimpleNamespace(
        _logits_sharding="replicated",
        get_compiled=lambda **kwargs: _mock_sampler,
        get_top_p_compiled=lambda **kwargs: None,
    )
    rt._sampler_sharding = "replicated"
    rt._empty_sharding = "replicated"
    rt.max_num_reqs = 4
    rt._sampler_vocab_size = 16
    rt._sampler_token_counts = None
    rt._sampler_zero_token_counts = "zero_counts"
    rt._sampler_penalty_state_ready = False
    rt._sampler_packed_i32_cpu_by_reqs = {}
    rt._sampler_packed_f32_cpu_by_reqs = {}
    rt._sampler_packed_misc_i32_cpu = np.zeros((2,), dtype=np.int32)
    rt._sampler_prefix_cpu_by_reqs = {}
    rt._sampler_host_payload_cache = None
    rt._sampler_index_payload_cache = None
    rt._scatter_sampler_outputs = lambda toks, mask, pos, padded_num_reqs: (toks, mask)

    logits_4 = _FakeDeviceArray(np.zeros((4, 16), dtype=np.float32), "replicated")
    common = dict(
        sampler_padded_num_reqs=2,
        sampler_num_reqs=2,
        sampler_total_tokens=2,
        req_num_tokens_full_cpu=np.array([10, 10, 10, 10], dtype=np.int32),
        logits=logits_4,
        rng_key="rng",
        gather_positions_cpu=np.array([1, 3], dtype=np.int32),  # non-prefix -> exercises gather cache!
        sampling_seeds_cpu=np.array([1, 3], dtype=np.int32),
        scatter_positions_cpu=np.array([1, 3], dtype=np.int32),  # padded_num_reqs=4 > 2 -> exercises scatter cache!
        compact_window_row_indices_cpu=np.array([1, 3], dtype=np.int32),
        compact_scheduled_cpu=np.array([1, 1], dtype=np.int32),
        compact_seq_lens_cpu=np.array([10, 10], dtype=np.int32),
        compact_active_mask_cpu=np.array([True, True], dtype=bool),
        compact_temperature_cpu=np.array([0.8, 0.8], dtype=np.float32),
        compact_top_p_cpu=np.array([0.95, 0.95], dtype=np.float32),
        compact_top_k_cpu=np.array([40, 40], dtype=np.int32),
        compact_min_p_cpu=np.array([0.0, 0.0], dtype=np.float32),
        compact_frequency_penalties_cpu=np.zeros((2,), dtype=np.float32),
        compact_presence_penalties_cpu=np.zeros((2,), dtype=np.float32),
        compact_repetition_penalties_cpu=np.ones((2,), dtype=np.float32),
        need_penalties=False,
    )

    # Step 0 populates metadata cache (1 call), gather cache (1 call), and scatter cache (1 call).
    rt.sample_tokens(4, 4, **common)
    assert len(put_calls) == 3

    # Steps 1 & 2: ZERO H2D puts for metadata, gather_positions, OR scatter_positions!
    put_calls.clear()
    rt.sample_tokens(4, 4, **common)
    rt.sample_tokens(4, 4, **common)
    assert put_calls == [], f"Expected 0 H2D puts on steady non-prefix/scatter decode, got {put_calls}"

    # release_device_buffers clears both caches.
    rt.release_device_buffers()
    assert rt._sampler_index_payload_cache is None
    assert rt._sampler_host_payload_cache is None

    # Multi-entry _greedy_valid_mask_device cache avoids thrashing across alternating window masks.
    mask_puts: list[bytes] = []
    monkeypatch.setattr(em_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(
        em_mod,
        "put_host_payload",
        lambda payload, sharding, **_k: (
            mask_puts.append(np.asarray(payload, dtype=np.bool_).tobytes()),
            _FakeDeviceArray(np.asarray(payload, dtype=np.bool_), sharding),
        )[1],
    )
    mgr = ExecutionManager.__new__(ExecutionManager)
    mgr._empty_sharding = "replicated"
    mgr.host_payloads_replicated = True
    mgr._greedy_mask_cache = {}
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = np.array([True, True, True, True], dtype=np.bool_)
    a1 = mgr._greedy_valid_mask_device(mask_a)
    b1 = mgr._greedy_valid_mask_device(mask_b)
    a2 = mgr._greedy_valid_mask_device(mask_a)
    b2 = mgr._greedy_valid_mask_device(mask_b)
    assert a1 is a2 and b1 is b2
    assert len(mask_puts) == 2

    # _is_decode_only_window exact parity across decode, prefill, sparse tail, and edge cases.
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([1, 1, 0, 0], dtype=np.int32),
            active_mask_full_cpu=np.array([True, True, False, False], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is True
    )
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([1, 4, 0, 0], dtype=np.int32),
            active_mask_full_cpu=np.array([True, True, False, False], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is False
    )
    # Inactive row AFTER last_live having > 1 is still decode-only!
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([1, 0, 5, 0], dtype=np.int32),
            active_mask_full_cpu=np.array([True, False, False, False], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is True
    )
    # Inactive row BEFORE last_live having > 1 is NOT decode-only (packed by batch builder).
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([1, 5, 1, 0], dtype=np.int32),
            active_mask_full_cpu=np.array([True, False, True, False], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is False
    )
    # Active row past padded_num_reqs is NOT decode-only.
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([1, 1, 1, 1, 1], dtype=np.int32),
            active_mask_full_cpu=np.array([True, True, False, False, True], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is False
    )
    # All-zero scheduled is NOT decode-only.
    assert (
        ExecutionManager._is_decode_only_window(
            scheduled_full_cpu=np.array([0, 0, 0, 0], dtype=np.int32),
            active_mask_full_cpu=np.array([True, False, False, False], dtype=np.bool_),
            padded_num_reqs=4,
        )
        is False
    )


def test_direct_aot_flat_caller_kv_sharding_cache_and_fallback_diagnostics(monkeypatch):
    """Verify _DirectAotFlatCaller caches verified KV shardings, counts fallbacks, and logs try_wrap rejections."""
    eq_counter = {"eq": 0}

    class _CountingSharding:
        def __eq__(self, other):
            eq_counter["eq"] += 1
            return isinstance(other, _CountingSharding)

    exp_sh = _CountingSharding()
    leaf_sh = _CountingSharding()

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = bufs

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            return _FakeResults(list(bufs))

    # Build a minimal 1-gs, 0-go, 2-kv, 1-meta executable.
    in_avals = [
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),  # gs[0]
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),  # kv[0]
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),  # kv[1]
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.int32)),  # meta[0]
    ]
    out_avals = [
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.int32)),
    ]
    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[1].data + 1, leaf_sh),
        lambda bufs: _FakeDeviceArray(bufs[2].data + 1, leaf_sh),
        lambda bufs: _FakeDeviceArray(bufs[0].data, leaf_sh),
        lambda bufs: _FakeDeviceArray(bufs[0].data, leaf_sh),
        lambda bufs: _FakeDeviceArray(bufs[3].data, leaf_sh),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_kv_sh_cache",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[exp_sh] * 4, in_layouts=[None] * 4),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[exp_sh] * 5),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3},
        mut=None,
        pgle_profiler=None,
    )
    fallback_invocations: list[tuple] = []

    class _FakeModelCompiled:
        _params = SimpleNamespace(
            is_high=False,
            in_tree=jax.tree_util.tree_structure((((0,), (), (0, 0), 0), {})),
            out_tree=jax.tree_util.tree_structure(((0, 0), 0, 0, 0)),
            const_args=[],
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_out_layouts=None,
        )

        def __call__(self, *args):
            fallback_invocations.append(args)
            return args[2], args[0][0], args[0][0], args[3]

    caller = _DirectAotFlatCaller.try_wrap(_FakeModelCompiled(), n_gs=1, n_go=0, n_kv=2)
    assert isinstance(caller, _DirectAotFlatCaller)
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _sh, _lay, _reuse, vals: list(vals)

    gs = (_FakeDeviceArray(np.zeros((2,), dtype=np.float32), leaf_sh),)
    go = ()
    kv0 = (
        _FakeDeviceArray(np.ones((4,), dtype=np.float32), leaf_sh),
        _FakeDeviceArray(np.ones((4,), dtype=np.float32), leaf_sh),
    )
    meta = _FakeDeviceArray(np.zeros((2,), dtype=np.int32), leaf_sh)

    # First unverified call (e.g. bucket transition): checks sharding __eq__ once per KV leaf + 1 meta leaf.
    eq_counter["eq"] = 0
    kv1, _, _, _ = caller.call_fast(gs, go, kv0, meta, graph_args_gen=1, kv_verified=False)
    assert eq_counter["eq"] == 3  # 2 KV + 1 meta
    assert caller._fallback_calls == 0

    # Subsequent unverified calls with the same leaf_sh instance incur ZERO __eq__ calls!
    kv2, _, _, _ = caller.call_fast(gs, go, kv1, meta, graph_args_gen=1, kv_verified=False)
    caller.call_fast(gs, go, kv2, meta, graph_args_gen=1, kv_verified=False)
    assert eq_counter["eq"] == 3
    assert caller._fallback_calls == 0

    # Clearing bound graph args resets cached KV shardings back to expected shardings.
    caller.clear_bound_graph_args()
    assert all(s is exp_sh for s in caller._ok_kv_shardings)

    # Bad KV shape triggers tracked fallback cleanly without corrupting subsequent calls.
    bad_kv = (
        _FakeDeviceArray(np.ones((5,), dtype=np.float32), leaf_sh),
        _FakeDeviceArray(np.ones((4,), dtype=np.float32), leaf_sh),
    )
    caller.call_fast(gs, go, bad_kv, meta, graph_args_gen=1, kv_verified=False)
    assert caller._fallback_calls == 1
    assert len(fallback_invocations) == 1

    # try_wrap logs rejection reason at DEBUG when preconditions fail (e.g. ordered effects).
    unsafe_with_effects = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_effects",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[exp_sh] * 4, in_layouts=[None] * 4),
        out_handler=SimpleNamespace(handlers=handlers, out_shardings=[exp_sh] * 5),
        unordered_effects=[],
        ordered_effects=["io"],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3},
        mut=None,
        pgle_profiler=None,
    )

    class _BadCompiled(_FakeModelCompiled):
        _executable = SimpleNamespace(unsafe_call=unsafe_with_effects, in_avals=in_avals)

    bad_compiled = _BadCompiled()
    debug_msgs: list[str] = []
    monkeypatch.setattr(me_mod.logger, "debug", lambda msg, *args: debug_msgs.append(msg % args if args else str(msg)))
    wrapped = _DirectAotFlatCaller.try_wrap(bad_compiled, n_gs=1, n_go=0, n_kv=2)
    assert wrapped is bad_compiled
    assert any("effects_or_mut" in msg for msg in debug_msgs)


def test_partition_kv_sidecar_leaves_elides_ple_linear_view_subclass():
    """Verify _partition_kv_sidecar_leaves elides positions/seqlen_offset on PLEOperationsLinearView subclasses."""
    from easydel.caching import PLEOperationsLinearView

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())
    single = SingleDeviceSharding(devices[0])

    ple_view = PLEOperationsLinearView(
        conv_state=_FakeDeviceArray(np.zeros((4, 8, 3), dtype=np.float32), repl),
        recurrent_state=_FakeDeviceArray(np.zeros((4, 2, 4, 4), dtype=np.float32), repl),
        positions=_FakeDeviceArray(np.arange(4, dtype=np.int32), repl),
        seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), single),
        ple_conv_state=_FakeDeviceArray(np.zeros((4, 8, 3), dtype=np.float32), repl),
        ple_token_context=_FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), repl),
        ple_segment_context=_FakeDeviceArray(np.full((4, 2), -1, dtype=np.int32), repl),
        metadata=None,
        layer_index=0,
    )
    cache = HybridCache(views=[ple_view])
    active, readonly = _partition_kv_sidecar_leaves(cache)
    # 5 active mutated leaves (conv, rec, ple_conv, ple_tok, ple_seg), 2 readonly sidecars (positions, seqlen_offset).
    assert len(active) == 5
    assert len(readonly) == 2


def test_direct_aot_flat_caller_ro_kv_tuple_identity_fastpath():
    """Verify _DirectAotFlatCaller skips per-leaf readonly KV checks when ro_kv_leaves tuple identity is unchanged."""
    eq_counter = {"eq": 0}

    class _CountingSharding:
        def __init__(self, tag: str):
            self.tag = tag

        def __eq__(self, other: object) -> bool:
            eq_counter["eq"] += 1
            return isinstance(other, _CountingSharding) and self.tag == other.tag

    exp_sh = _CountingSharding("repl")
    leaf_sh = _CountingSharding("repl")
    exec_calls: list[list[object]] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            del handlers
            # bufs = [gs0, kv0, ro0, meta0] -> return (kv0, h, logits, greedy)
            return [self._bufs[1], self._bufs[0], self._bufs[0], self._bufs[3]]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            return _FakeResults(bufs)

    in_avals = [
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),  # gs
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),  # kv
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.int32)),  # ro (kept!)
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.int32)),  # meta
    ]
    out_avals = [
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.int32)),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_ro_model",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[exp_sh] * 4, in_layouts=[None] * 4),
        out_handler=SimpleNamespace(handlers=[lambda x: x] * 4, out_shardings=[exp_sh] * 4),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure((((0,), (), (0,), (0,), 0), {})),
            out_tree=jax.tree_util.tree_structure(((0,), 0, 0, 0)),
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_out_layouts=None,
        )

        def __call__(self, *args):
            return args[2], args[0][0], args[0][0], args[4]

    caller = _DirectAotFlatCaller.try_wrap(_FakeCompiled(), n_gs=1, n_go=0, n_kv=1, n_ro=1)
    assert isinstance(caller, _DirectAotFlatCaller)
    assert len(caller._ro_slots) == 1
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _sh, _lay, _reuse, vals: list(vals)

    gs = (_FakeDeviceArray(np.zeros((2,), dtype=np.float32), leaf_sh),)
    kv = (_FakeDeviceArray(np.ones((4,), dtype=np.float32), leaf_sh),)
    ro_tuple = (_FakeDeviceArray(np.arange(4, dtype=np.int32), leaf_sh),)
    meta = _FakeDeviceArray(np.zeros((2,), dtype=np.int32), leaf_sh)

    eq_counter["eq"] = 0
    caller.call_fast(gs, (), kv, meta, ro_kv_leaves=ro_tuple, graph_args_gen=1, kv_verified=True)
    assert eq_counter["eq"] == 2  # 1 ro + 1 meta
    assert caller._bound_ro_ref is ro_tuple

    # Steady decode step with identical ro_tuple: ZERO __eq__ calls, binds directly from _prev_ro_bufs.
    caller.call_fast(gs, (), kv, meta, ro_kv_leaves=ro_tuple, graph_args_gen=1, kv_verified=True)
    assert eq_counter["eq"] == 2
    assert len(exec_calls) == 2
    assert exec_calls[1][2] is ro_tuple[0]

    # Replacing ro_tuple (e.g. after permute_recurrent_slots) re-binds cleanly to the new leaf.
    ro_tuple_2 = (_FakeDeviceArray(np.array([3, 1, 2, 0], dtype=np.int32), leaf_sh),)
    caller.call_fast(gs, (), kv, meta, ro_kv_leaves=ro_tuple_2, graph_args_gen=1, kv_verified=True)
    assert caller._bound_ro_ref is ro_tuple_2
    assert exec_calls[2][2] is ro_tuple_2[0]

    # clear_bound_graph_args resets _bound_ro_ref.
    caller.clear_bound_graph_args()
    assert caller._bound_ro_ref is None


def test_host_sync_put_host_payload_single_host_fastpath(monkeypatch):
    """Verify host_sync.put_host_payload uses C++ single-host fastpath for contiguous canonical arrays."""
    from easydel.inference.esurge.runners import host_sync as hs_mod

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())

    batched_calls: list[tuple] = []
    shard_calls: list[int] = []
    fallback_calls: list[object] = []

    monkeypatch.setattr(hs_mod, "_jax_config", SimpleNamespace(use_cpp_shard_args=SimpleNamespace(value=False)))
    monkeypatch.setattr(
        hs_mod,
        "_FAST_BATCHED_DEVICE_PUT",
        lambda aval, sharding, xs, devs, committed: (
            batched_calls.append((aval.shape, aval.dtype, sharding, len(xs), len(devs), committed)),
            _FakeDeviceArray(xs[0], sharding),
        )[1],
    )
    monkeypatch.setattr(
        hs_mod,
        "_FAST_SHARD_ARGS",
        lambda shardings, layouts, reuse, items: (
            shard_calls.append(len(items)),
            [_FakeDeviceArray(x, s) for x, s in zip(items, shardings, strict=True)],
        )[1],
    )

    # 1) Single contiguous int32 array hits _FAST_BATCHED_DEVICE_PUT.
    a = np.arange(8, dtype=np.int32)
    b = np.ones((8,), dtype=bool)
    out_single = hs_mod.put_host_payload(a, repl)
    assert isinstance(out_single, _FakeDeviceArray)
    assert len(batched_calls) == 1
    assert batched_calls[0][0] == (8,) and batched_calls[0][1] == np.dtype(np.int32)

    # 2) Tuple of (int32, bool) hits fastpath and preserves tuple container.
    out_tup = hs_mod.put_host_payload((a, b), repl)
    assert type(out_tup) is tuple and len(out_tup) == 2
    assert len(batched_calls) == 3

    # 3) When use_cpp_shard_args is True, hits _FAST_SHARD_ARGS in one call.
    monkeypatch.setattr(hs_mod, "_jax_config", SimpleNamespace(use_cpp_shard_args=SimpleNamespace(value=True)))
    out_list = hs_mod.put_host_payload([a, b], repl)
    assert type(out_list) is list and len(out_list) == 2
    assert shard_calls == [2]

    # 4) x64-sensitive int64 array MUST fall back to jax.device_put, and monkeypatched jax.device_put also bypasses.
    orig_default = hs_mod._DEFAULT_JAX_DEVICE_PUT
    fake_dput = lambda vals, sh: (fallback_calls.append((vals, sh)), vals)[1]  # noqa: E731
    monkeypatch.setattr(hs_mod.jax, "device_put", fake_dput)
    monkeypatch.setattr(hs_mod, "_DEFAULT_JAX_DEVICE_PUT", fake_dput)
    i64 = np.arange(4, dtype=np.int64)
    hs_mod.put_host_payload(i64, repl)
    assert len(fallback_calls) == 1

    # Restoring default while jax.device_put remains patched forces fallback even for int32.
    monkeypatch.setattr(hs_mod, "_DEFAULT_JAX_DEVICE_PUT", orig_default)
    hs_mod.put_host_payload(a, repl)
    assert len(fallback_calls) == 2


def test_staggered_finish_handoff_dense_positions_and_no_penalties_fastpath(monkeypatch):
    """Verify O(1) no_penalties fastpath with sequence_buffer arrays and zero-position-put staggered handoff."""
    from easydel.inference.esurge.runners.async_types import AsyncPreResults, AsyncWindowResult
    from easydel.inference.esurge.runners.executors import sampler_executor as se_mod

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())

    # 1) _can_delay_async_result_repair O(1) no_penalties fastpath accepts sequence_buffer arrays.
    sb = SimpleNamespace(
        no_penalties=True,
        bad_words_token_ids={},
        frequency_penalties=np.zeros((8,), dtype=np.float32),
        presence_penalties=np.zeros((8,), dtype=np.float32),
        repetition_penalties=np.ones((8,), dtype=np.float32),
        num_computed_tokens=np.array([10, 10, 10, 0], dtype=np.int32),
        num_tokens_no_spec=np.array([11, 11, 11, 0], dtype=np.int32),
    )
    runner = eSurgeRunner.__new__(eSurgeRunner)
    runner.sequence_buffer = sb
    runner.drafter = None
    runner._model_has_side_inputs_cached = lambda: False
    runner._uses_spmd_dp = lambda: False
    runner.num_reqs_max_model_len = 4
    runner.metadata = SimpleNamespace(data_parallel_size=1)
    runner.executor_manager = SimpleNamespace(max_num_reqs=4, _empty_sharding=repl)
    runner._handoff_positions_cache = {}
    runner._handoff_scalar_cache = {}
    runner.host_payloads_replicated = True

    so = SimpleNamespace(
        async_scheduling=True,
        total_num_scheduled_tokens=3,
        num_scheduled_tokens={"r3": 1, "r1": 1, "r2": 1},
        pending_structured_output_tokens=False,
    )
    # Fail loudly if np.any runs when sb.no_penalties is True with sb's own arrays!
    orig_any = mr_mod.np.any
    monkeypatch.setattr(
        mr_mod.np,
        "any",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("np.any should be skipped by no_penalties fastpath")),
    )
    assert runner._can_delay_async_result_repair(
        scheduler_output=so,
        return_async_output=True,
        is_vlm_model=False,
        frequency_penalties_cpu=sb.frequency_penalties,
        presence_penalties_cpu=sb.presence_penalties,
        repetition_penalties_cpu=sb.repetition_penalties,
    )
    # Custom array with non-zero penalty still hits np.any and returns False.
    monkeypatch.setattr(mr_mod.np, "any", orig_any)
    assert not runner._can_delay_async_result_repair(
        scheduler_output=so,
        return_async_output=True,
        is_vlm_model=False,
        frequency_penalties_cpu=np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32),
        presence_penalties_cpu=sb.presence_penalties,
        repetition_penalties_cpu=sb.repetition_penalties,
    )

    # 2) Staggered-finish condense: r0 finished, r3 moved to row 0 -> req_ids_window = [r3, r1, r2], dense positions!
    put_log: list[tuple[str, tuple[int, ...]]] = []

    def _spy_put(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        if isinstance(payload, tuple):
            put_log.append(("tuple", (len(payload),)))
            return tuple(_FakeDeviceArray(np.asarray(x).copy(), sharding) for x in payload)
        arr = np.asarray(payload)
        put_log.append(("single", tuple(arr.shape)))
        return _FakeDeviceArray(arr.copy(), sharding)

    monkeypatch.setattr(mr_mod, "put_host_payload", _spy_put)
    # Pre-populate cached handoff positions and scalars so we isolate the per-step puts.
    cached_pos = runner._get_handoff_positions(4)
    runner._get_handoff_scalar(3)
    runner._get_handoff_scalar(0)
    put_log.clear()

    # Spy on gather_handoff_tokens + verify redundant jax.device_put is skipped when sharding matches.
    take_calls: list[tuple[np.ndarray, np.ndarray]] = []
    monkeypatch.setattr(
        se_mod,
        "_take_handoff_tokens",
        lambda sampled, rows: (
            take_calls.append((sampled.data.copy(), rows.data.copy())),
            _FakeDeviceArray(
                np.where(rows.data < sampled.shape[0], sampled.data[np.minimum(rows.data, sampled.shape[0] - 1)], 0),
                repl,
            ),
        )[1],
    )
    monkeypatch.setattr(
        se_mod.jax,
        "device_put",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("redundant device_put should be skipped")),
    )

    prev_sampled = _FakeDeviceArray(np.array([100, 101, 102, 103], dtype=np.int32), repl)
    pre_results = AsyncPreResults(
        request_seq_lens=[],
        windows=[
            AsyncWindowResult(
                req_ids=["r0", "r1", "r2", "r3"],
                row_positions=[0, 1, 2, 3],
                valid_mask=[True, True, True, True],
                sampled_token_ids=prev_sampled,
                device_handoff_token_ids=prev_sampled,
            )
        ],
    )
    handoff = runner._build_device_token_handoff(
        pre_results=pre_results,
        req_ids_window=["r3", "r1", "r2"],
        scheduled_list=[1, 1, 1],
        window_row_indices=np.array([0, 1, 2], dtype=np.int32),
        num_tokens_static=4,
    )
    assert handoff is not None
    assert handoff.input_positions is cached_pos  # reused cached [0,1,2,3], ZERO H2D put for input_positions!
    assert put_log == [("single", (4,))]  # ONLY 1 single rows_np array placed!
    assert len(take_calls) == 1
    np.testing.assert_array_equal(take_calls[0][1], np.array([3, 1, 2, 4], dtype=np.int32))
    np.testing.assert_array_equal(handoff.token_ids.data, np.array([103, 101, 102, 0], dtype=np.int32))


def test_direct_aot_sampler_caller_single_output_for_take_handoff():
    """Verify _DirectAotSamplerCaller supports single_output=True for single-array handoff gathers."""
    sh = "replicated"
    sampled = _FakeDeviceArray(np.array([10, 20, 30, 40], dtype=np.int32), sh)
    rows = _FakeDeviceArray(np.array([3, 1, 2, 4], dtype=np.int32), sh)

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            del handlers
            s_arr, r_arr = self._bufs
            out = np.where(r_arr.data < s_arr.shape[0], s_arr.data[np.minimum(r_arr.data, s_arr.shape[0] - 1)], 0)
            return [_FakeDeviceArray(out.astype(np.int32), sh)]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            return _FakeResults(bufs)

    in_avals = [
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.int32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.int32)),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_take_handoff",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh, sh], in_layouts=[None, None]),
        out_handler=SimpleNamespace(handlers=[lambda x: x], out_shardings=[sh]),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure(((0, 0), {})),
            out_tree=jax.tree_util.tree_structure(0),
        )
        _executable = SimpleNamespace(unsafe_call=unsafe_call, in_avals=in_avals)

        def __call__(self, *args):
            raise AssertionError("should not fall back to compiled")

    caller = _DirectAotSamplerCaller.try_wrap(_FakeCompiled(), num_inputs=2, num_outputs=1, single_output=True)
    assert isinstance(caller, _DirectAotSamplerCaller)
    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = lambda _s, _l, _r, vals: list(vals)

    result = caller(sampled, rows)
    assert isinstance(result, _FakeDeviceArray)
    np.testing.assert_array_equal(result.data, np.array([40, 20, 30, 0], dtype=np.int32))


def test_flat_kv_recurrent_slot_maintenance_preserves_flat_state_and_fuses_sidecars(monkeypatch):
    """Verify flat-KV clear/permute/snapshot paths fuse state+sidecars in one dispatch and keep _kv_pages_flat live."""
    from easydel.caching import PLEOperationsLinearView

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())

    def _row_arr(shape_tail, offset, dtype=np.float32):
        rows = [np.full(shape_tail, offset + i + 1, dtype=dtype) for i in range(4)]
        return _FakeDeviceArray(np.stack(rows, axis=0), repl)

    rec_view = RecurrentCacheView(
        conv_state=_row_arr((2, 3), 0),
        recurrent_state=_row_arr((2, 2, 2), 10),
        positions=_FakeDeviceArray(np.array([50, 51, 52, 53], dtype=np.int32), repl),
        seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), repl),
        metadata=None,
        layer_index=0,
    )
    ple_view = PLEOperationsLinearView(
        conv_state=_row_arr((2, 3), 20),
        recurrent_state=_row_arr((2, 2, 2), 30),
        positions=_FakeDeviceArray(np.array([60, 61, 62, 63], dtype=np.int32), repl),
        seqlen_offset=_FakeDeviceArray(np.zeros((), dtype=np.int32), repl),
        ple_conv_state=_row_arr((2, 3), 40),
        ple_token_context=_FakeDeviceArray(np.arange(1, 9, dtype=np.int32).reshape(4, 2), repl),
        ple_segment_context=_FakeDeviceArray(np.arange(1, 9, dtype=np.int32).reshape(4, 2), repl),
        metadata=None,
        layer_index=1,
    )
    kda_view = KDACacheView(
        q_conv_state=_row_arr((2, 3), 50),
        k_conv_state=_row_arr((2, 3), 60),
        v_conv_state=_row_arr((2, 3), 70),
        recurrent_state=_row_arr((2, 2), 80),
        positions=_FakeDeviceArray(np.array([70, 71, 72, 73], dtype=np.int32), repl),
        metadata=None,
        layer_index=2,
    )
    inner_rec = RecurrentCacheView(
        conv_state=_row_arr((2, 3), 90),
        recurrent_state=_row_arr((2, 2, 2), 100),
        positions=_FakeDeviceArray(np.array([80, 81, 82, 83], dtype=np.int32), repl),
        seqlen_offset=None,
        metadata=None,
        layer_index=3,
    )
    parallel_view = ParallelHybridCacheView(transformer=None, recurrent=inner_rec, layer_index=3)
    attn_view = UnifiedAttentionCacheView(
        key_cache=_FakeDeviceArray(np.ones((8, 4, 2, 4), dtype=np.float32), repl),
        value_cache=_FakeDeviceArray(np.ones((8, 4, 2, 4), dtype=np.float32), repl),
        metadata=None,
        layer_index=4,
    )
    cache = HybridCache(views=[rec_view, ple_view, kda_view, parallel_view, attn_view])
    all_leaves, kv_treedef = jax.tree_util.tree_flatten(cache)
    active_idx, ro_idx = _partition_kv_sidecar_leaves(cache)
    assert len(ro_idx) == 5  # rec(pos,seq) + ple(pos,seq) + kda(pos)

    plan = em_mod._build_recurrent_flat_slot_plan(cache, kv_treedef, active_idx, ro_idx)
    assert plan is not None
    assert len(plan.buckets) == 1  # ALL state + sidecar leaves fused into ONE bucket!
    bucket = plan.buckets[0]
    # 2(rec) + 2(ple state) + 4(kda) + 2(parallel) = 10 state + 1(rec pos) + 4(ple sidecars) + 1(kda pos) + 1(parallel pos) = 17
    assert len(bucket.read_locs) == 17
    assert bucket.fill_values.count(-1) == 1  # ple_segment_context uses -1!
    # ParallelHybridCacheView leaves (conv_state, recurrent_state, positions) each write to 2 flat locations (inner + mirror).
    mirror_counts = [len(wlocs) for wlocs in bucket.write_locs]
    assert mirror_counts.count(2) == 3

    # Attach flat state to an ExecutionManager and verify ZERO tree_unflatten + ONE fused donated call + flat preserved!
    mgr = ExecutionManager.__new__(ExecutionManager)
    mgr.max_num_reqs = 4
    mgr.speculative_recurrent_state_tokens = 0
    mgr.host_payloads_replicated = True
    mgr._kv_pages_obj = None
    mgr._kv_pages_flat = tuple(all_leaves[i] for i in active_idx)
    mgr._kv_pages_readonly = tuple(all_leaves[i] for i in ro_idx)
    mgr._kv_pages_active_indices = active_idx
    mgr._kv_pages_readonly_indices = ro_idx
    mgr._kv_pages_treedef = kv_treedef
    sentinel_source = object()
    mgr._kv_pages_flat_source = sentinel_source
    mgr._recurrent_flat_slot_plan = plan
    mgr._recurrent_flat_slot_plan_key = plan.key

    monkeypatch.setattr(
        em_mod,
        "_place_recurrent_host_payload",
        lambda vals, arr, **_k: (
            tuple(_FakeDeviceArray(np.asarray(v), repl) for v in vals)
            if isinstance(vals, tuple)
            else _FakeDeviceArray(np.asarray(vals), repl)
        ),
    )
    maint_calls: list[tuple[str, int, bool]] = []

    class _FakeDirectCaller:
        def __init__(self, op: str, fill_values: tuple[int, ...]):
            self.op = op
            self.fill_values = fill_values

        def call_fast(self, arrays, extra):
            if self.op == "zero":
                (keep_dev,) = extra
                keep = keep_dev.data
                out = tuple(
                    _FakeDeviceArray(
                        np.where(keep.reshape(-1, *([1] * (a.data.ndim - 1))), a.data, np.asarray(fill, dtype=a.dtype)),
                        a.sharding,
                    )
                    for a, fill in zip(arrays, self.fill_values, strict=True)
                )
            else:
                gather_dev, keep_dev = extra
                gather, keep = gather_dev.data, keep_dev.data
                out = tuple(
                    _FakeDeviceArray(
                        np.where(
                            keep.reshape(-1, *([1] * (a.data.ndim - 1))),
                            a.data[gather],
                            np.asarray(fill, dtype=a.dtype),
                        ),
                        a.sharding,
                    )
                    for a, fill in zip(arrays, self.fill_values, strict=True)
                )
            return out, True

    monkeypatch.setattr(
        em_mod,
        "_get_recurrent_maint_caller",
        lambda owner, *, op, arrays, fill_values, n_slots, donate, flat_bucket_key=None: (
            maint_calls.append((op, len(arrays), donate)),
            (_FakeDirectCaller(op, fill_values), True),
        )[1],
    )

    # 1) clear_recurrent_slots([1]): ONE fused donated call, stays flat, preserves _kv_pages_flat_source!
    mgr.clear_recurrent_slots([1])
    assert maint_calls == [("zero", 17, True)]
    assert mgr._kv_pages_obj is None  # ZERO tree_unflatten during clear!
    assert mgr._kv_pages_flat is not None
    assert mgr._kv_pages_readonly is not None
    assert mgr._kv_pages_flat_source is sentinel_source

    # 2) permute_recurrent_slots([3, 0, -1, 2]): ONE fused donated call, stays flat, preserves _kv_pages_flat_source!
    mgr.permute_recurrent_slots(np.array([3, 0, -1, 2], dtype=np.int32))
    assert maint_calls == [("zero", 17, True), ("permute", 17, True)]
    assert mgr._kv_pages_obj is None  # ZERO tree_unflatten during permute!
    assert mgr._kv_pages_flat_source is sentinel_source

    # 3) Reconstruct lazily via mgr.kv_pages and verify EVERY view (including PLE -1 fill & ParallelHybrid mirrors)!
    rebuilt = mgr.kv_pages
    assert isinstance(rebuilt, HybridCache)
    # Row 1 was cleared (0), then perm=[3,0,-1,2] -> new rows hold old [3, 0, cleared, 2]
    assert [float(rebuilt.views[0].conv_state.data[i, 0, 0]) for i in range(4)] == [4.0, 1.0, 0.0, 3.0]
    assert rebuilt.views[0].positions.data.tolist() == [53, 50, 0, 52]
    # PLE segment context clears/masks to -1!
    assert rebuilt.views[1].ple_segment_context.data[2].tolist() == [-1, -1]
    assert rebuilt.views[2].positions.data.tolist() == [73, 70, 0, 72]
    # ParallelHybridCacheView mirrors match inner recurrent leaves!
    np.testing.assert_array_equal(rebuilt.views[3].conv_state.data, rebuilt.views[3].recurrent.conv_state.data)
    np.testing.assert_array_equal(rebuilt.views[3].positions.data, rebuilt.views[3].recurrent.positions.data)
    assert rebuilt.views[3].positions.data.tolist() == [83, 80, 0, 82]

    # 4) Bare SimpleNamespace (non-flat path, e.g. test_qwen3_next_dp_distribution) runs ONE fused non-donated call!
    maint_calls.clear()
    fake_ns = SimpleNamespace(
        kv_pages=HybridCache(views=[rec_view]),
        max_num_reqs=4,
        speculative_recurrent_state_tokens=0,
    )
    ExecutionManager.clear_recurrent_slots(fake_ns, [2])
    assert maint_calls == [("zero", 3, False)]  # conv + rec + positions fused, donate=False!
    assert fake_ns.kv_pages.views[0].positions.data.tolist() == [50, 51, 0, 53]


def test_direct_aot_recurrent_maint_caller_sharding_cache_and_fallback():
    """Verify _DirectAotRecurrentMaintCaller wraps AOT recurrent maintenance, caches shardings, and falls back."""
    eq_counter = {"eq": 0}

    class _CountingSharding:
        def __init__(self, tag: str):
            self.tag = tag

        def __eq__(self, other: object) -> bool:
            eq_counter["eq"] += 1
            return isinstance(other, _CountingSharding) and self.tag == other.tag

    exp_sh = _CountingSharding("repl")
    leaf_sh = _CountingSharding("repl")
    exec_calls: list[list[object]] = []
    fallback_calls: list[tuple] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            del handlers
            # bufs = [arr0, arr1, gather, keep] -> return (arr0, arr1)
            return [self._bufs[0], self._bufs[1]]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            return _FakeResults(bufs)

    in_avals = [
        SimpleNamespace(shape=(4, 2), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.int32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.int32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.bool_)),
    ]
    out_avals = in_avals[:2]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_recurrent_permute",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[exp_sh] * 4, in_layouts=[None] * 4),
        out_handler=SimpleNamespace(handlers=[lambda x: x, lambda x: x], out_shardings=[exp_sh, exp_sh]),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure((((0, 0), 0, 0), {})),
            out_tree=jax.tree_util.tree_structure((0, 0)),
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_out_layouts=None,
        )

        def __call__(self, arrays, gather, keep):
            fallback_calls.append((arrays, gather, keep))
            return arrays

    caller = em_mod._DirectAotRecurrentMaintCaller.try_wrap(_FakeCompiled(), n_arrays=2, n_extra=2)
    assert isinstance(caller, em_mod._DirectAotRecurrentMaintCaller)
    assert caller._preserves_in_formats is True
    caller._array_impl_type = _FakeDeviceArray

    arrs = (
        _FakeDeviceArray(np.ones((4, 2), dtype=np.float32), leaf_sh),
        _FakeDeviceArray(np.arange(4, dtype=np.int32), leaf_sh),
    )
    extra = (
        _FakeDeviceArray(np.array([3, 1, 2, 0], dtype=np.int32), leaf_sh),
        _FakeDeviceArray(np.array([True, True, True, False], dtype=bool), leaf_sh),
    )

    eq_counter["eq"] = 0
    out1, formats_ok = caller.call_fast(arrs, extra)
    assert formats_ok is True
    assert len(out1) == 2
    assert eq_counter["eq"] == 4  # 2 arrays + 2 extras checked once
    assert all(b is None for b in caller._bufs)

    # Repeat call with same leaf_sh instance incurs ZERO __eq__ calls!
    _out2, formats_ok2 = caller.call_fast(out1, extra)
    assert formats_ok2 is True
    assert eq_counter["eq"] == 4
    assert len(exec_calls) == 2

    # Wrong shape falls back cleanly to compiled(...) with formats_ok=False.
    bad_arrs = (_FakeDeviceArray(np.ones((5, 2), dtype=np.float32), leaf_sh), arrs[1])
    _out3, formats_ok3 = caller.call_fast(bad_arrs, extra)
    assert formats_ok3 is False
    assert len(fallback_calls) == 1

    # Non-None _xla_out_layouts with in_layouts=[None, ...] MUST still set _preserves_in_formats=True (JAX 0.11).
    class _FakeCompiledWithOutLayouts(_FakeCompiled):
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_out_layouts=(object(), object()),
        )

    caller_layouts = em_mod._DirectAotRecurrentMaintCaller.try_wrap(_FakeCompiledWithOutLayouts(), n_arrays=2, n_extra=2)
    assert isinstance(caller_layouts, em_mod._DirectAotRecurrentMaintCaller)
    assert caller_layouts._preserves_in_formats is True

    # Flat-bucket fast cache skips per-step NamedSharding hashing/tuple rebuilds when flat_bucket_key matches.
    owner = ExecutionManager.__new__(ExecutionManager)
    owner._recurrent_flat_bucket_callers = {("permute", 123, 0, True): (caller_layouts, True)}
    cached_caller, cached_is_direct = em_mod._get_recurrent_maint_caller(
        owner,
        op="permute",
        arrays=arrs,
        fill_values=(0, 0),
        n_slots=4,
        donate=True,
        flat_bucket_key=("permute", 123, 0, True),
    )
    assert cached_caller is caller_layouts and cached_is_direct is True


def test_decode_layout_pairs_sparse_seq_buckets_and_memoized_pool_sharding():
    """Verify sparse seq_buckets keep intermediate decode twins (T=2, T=16) and _pool_replicated_sharding is memoized."""
    from easydel.inference.esurge.runners.executors.compile_orchestrator import CompileOrchestrator

    model_compile_pairs = [(1, 64), (2, 64), (4, 64), (8, 64), (16, 64), (32, 64), (64, 64), (128, 64)]
    sparse_reqs = [1, 4, 8, 32, 64]
    assert CompileOrchestrator._decode_layout_pairs(model_compile_pairs, sparse_reqs) == []
    assert CompileOrchestrator._decode_layout_pairs(
        model_compile_pairs, sparse_reqs, frozenset(model_compile_pairs)
    ) == [
        (1, 64),
        (2, 64),
        (4, 64),
        (8, 64),
        (16, 64),
        (32, 64),
        (64, 64),
    ]

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    sh = NamedSharding(mesh1, PartitionSpec("tp"))
    arr = _FakeDeviceArray(np.ones((4,), dtype=np.float32), sh)
    repl1 = em_mod._pool_replicated_sharding(arr)
    repl2 = em_mod._pool_replicated_sharding(arr)
    assert repl1 is repl2
    assert isinstance(repl1, NamedSharding) and repl1.spec == PartitionSpec()


def test_execute_async_greedy_return_valid_mask_false_skips_device_put():
    """Verify return_valid_mask=False skips dead _greedy_valid_mask_device H2D transfers on async greedy fastpath."""
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())
    fake_greedy = _FakeDeviceArray(np.array([7, 8, 9, 10], dtype=np.int32), repl)
    fake_hidden = _FakeDeviceArray(np.zeros((4, 8), dtype=np.float32), repl)
    fake_logits = _FakeDeviceArray(np.zeros((4, 16), dtype=np.float32), repl)
    fake_meta = BatchMetadata(
        pages_tables=_FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), repl),
        input_ids_buf=_FakeDeviceArray(np.zeros((4,), dtype=np.int32), repl),
    )

    mgr = ExecutionManager.__new__(ExecutionManager)
    mgr.model = SimpleNamespace(mesh=SimpleNamespace(is_mpmd=False))
    mgr._verbose = False
    mgr._debug_mode = False
    mgr._pp_microbatch = None
    mgr._slot_indexed_state = False
    mgr.cache_group_configs = ()
    mgr.recurrent_slot_group_size = 1
    mgr.host_payloads_replicated = True
    mgr._empty_sharding = repl
    mgr.rng_key = _FakeDeviceArray(np.zeros((2,), dtype=np.uint32), repl)
    mgr.sampler_runtime = SimpleNamespace(
        _sampler_token_counts=_FakeDeviceArray(np.zeros((4, 16), dtype=np.uint32), repl)
    )
    mgr._spmd_model_req_bucket_by_tokens = {4: 4}
    mgr._model_executor = SimpleNamespace(
        _uses_mpmd_mesh=lambda: False,
        _flat_kv_args=True,
        has_separate_decode_model_step=lambda _t, _r: False,
        last_pipeline_stats=lambda: {},
    )
    mgr._batch_preparer = SimpleNamespace(
        _last_fast_slab_meta=None,
        _last_fast_slab_leaves=None,
        last_prep_stats={},
    )
    mgr.prepare_batch_metadata = lambda **_k: (fake_meta, None, None, None, None)
    mgr._require_precompiled_variants = lambda **_k: None
    mgr._uses_default_execute_model = lambda: True
    mgr._execute_model_spmd_flat = lambda **_k: (fake_hidden, fake_logits, fake_greedy)
    mask_put_calls = {"n": 0}

    def _spy_mask_put(mask_cpu):
        mask_put_calls["n"] += 1
        return _FakeDeviceArray(np.asarray(mask_cpu, dtype=bool), repl)

    mgr._greedy_valid_mask_device = _spy_mask_put

    common_kwargs = dict(
        num_tokens=4,
        scheduled_full_cpu=np.array([1, 1, 1, 1], dtype=np.int32),
        req_num_tokens_full_cpu=np.array([10, 10, 10, 10], dtype=np.int32),
        active_mask_full_cpu=np.array([True, True, True, True], dtype=bool),
        window_row_indices_cpu=np.arange(4, dtype=np.int32),
        input_ids_buf=None,
        position_ids_buf=None,
        padded_num_reqs=4,
        token_ids_cpu=np.zeros((4, 16), dtype=np.int32),
        num_computed_tokens_cpu=np.array([9, 9, 9, 9], dtype=np.int32),
        temperature_cpu=np.zeros((4,), dtype=np.float32),
        top_p_cpu=np.ones((4,), dtype=np.float32),
        top_k_cpu=np.zeros((4,), dtype=np.int32),
        min_p_cpu=np.zeros((4,), dtype=np.float32),
        frequency_penalties_cpu=np.zeros((4,), dtype=np.float32),
        presence_penalties_cpu=np.zeros((4,), dtype=np.float32),
        repetition_penalties_cpu=np.ones((4,), dtype=np.float32),
        page_table_cpu=np.zeros((4, 2), dtype=np.int32),
        wait_for_outputs=False,
    )

    out_toks, valid_mask, *_rest = mgr.execute(**common_kwargs, return_valid_mask=False)
    assert out_toks is fake_greedy
    assert valid_mask is None
    assert mask_put_calls["n"] == 0

    out_toks2, valid_mask2, *_rest2 = mgr.execute(**common_kwargs, return_valid_mask=True)
    assert out_toks2 is fake_greedy
    assert isinstance(valid_mask2, _FakeDeviceArray)
    assert mask_put_calls["n"] == 1


def test_direct_aot_flat_caller_kv_sharding_layout_self_heals_via_shard_args(monkeypatch):
    """Verify KV sharding/layout mismatches rewrap via batched shard_args without falling back to compiled()."""
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]).reshape(1, 1, 1, 1, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    sh_conv_3d = NamedSharding(mesh1, PartitionSpec(("dp", "fsdp"), "tp", None))
    sh_rec_4d = NamedSharding(mesh1, PartitionSpec(("dp", "fsdp"), "tp", "sp"))
    sh_repl = NamedSharding(mesh1, PartitionSpec())
    sh_single = SingleDeviceSharding(devices[0])
    # Sanity check: these are equivalent on a 1-device mesh, yet strict `==` is False (the exact bug!).
    assert sh_repl != sh_rec_4d
    assert sh_single != sh_rec_4d
    assert sh_repl.is_equivalent_to(sh_rec_4d, 4)

    lay_default = SimpleNamespace(tag="default")
    lay_custom = SimpleNamespace(tag="custom")

    exec_calls: list[list[object]] = []
    fallback_calls: list[tuple] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            return _FakeResults(bufs)

    in_avals = [
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.float32)),  # gs[0]
        SimpleNamespace(shape=(4, 8, 4), dtype=np.dtype(np.float32)),  # kv[0]: 3D conv_state
        SimpleNamespace(shape=(4, 2, 4, 4), dtype=np.dtype(np.float32)),  # kv[1]: 4D recurrent_state
        SimpleNamespace(shape=(4, 2, 4, 4), dtype=np.dtype(np.float32)),  # kv[2]: custom-layout KV leaf
        SimpleNamespace(shape=(2,), dtype=np.dtype(np.int32)),  # meta[0]
    ]
    out_avals = [
        in_avals[1],
        in_avals[2],
        in_avals[3],
        in_avals[0],
        in_avals[0],
        in_avals[4],
    ]
    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[1].data, sh_conv_3d, lay_default),
        lambda bufs: _FakeDeviceArray(bufs[2].data, sh_rec_4d, lay_default),
        lambda bufs: _FakeDeviceArray(bufs[3].data, sh_rec_4d, lay_custom),
        lambda bufs: _FakeDeviceArray(bufs[0].data, sh_repl, lay_default),
        lambda bufs: _FakeDeviceArray(bufs[0].data, sh_repl, lay_default),
        lambda bufs: _FakeDeviceArray(bufs[4].data, sh_repl, lay_default),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="nemotron_decode_64_64",
        backend=None,
        in_handler=SimpleNamespace(
            in_shardings=[sh_repl, sh_conv_3d, sh_rec_4d, sh_rec_4d, sh_repl],
            in_layouts=[None, None, None, lay_custom, None],
        ),
        out_handler=SimpleNamespace(
            handlers=handlers,
            out_shardings=[sh_conv_3d, sh_rec_4d, sh_rec_4d, sh_repl, sh_repl, sh_repl],
        ),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3, 4},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeModelCompiled:
        _params = SimpleNamespace(
            is_high=False,
            in_tree=jax.tree_util.tree_structure((((0,), (), (0, 0, 0), 0), {})),
            out_tree=jax.tree_util.tree_structure(((0, 0, 0), 0, 0, 0)),
            const_args=[],
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_in_layouts=[lay_default, lay_default, lay_default, lay_custom, lay_default],
            _xla_out_layouts=[lay_default, lay_default, lay_custom, lay_default, lay_default, lay_default],
        )

        def __call__(self, *args):
            fallback_calls.append(args)
            return args[2], args[0][0], args[0][0], args[3]

    caller = _DirectAotFlatCaller.try_wrap(_FakeModelCompiled(), n_gs=1, n_go=0, n_kv=3)
    assert isinstance(caller, _DirectAotFlatCaller)
    assert caller._kv_out_matches_in is True
    caller._array_impl_type = _FakeDeviceArray

    shard_calls: list[tuple[list[object], list[object], int]] = []

    def _spy_shard_args(shardings, layouts, _reuse, vals):
        shard_calls.append((list(shardings), list(layouts), len(vals)))
        return [
            _FakeDeviceArray(v.data, sh, lay if lay is not None else v.format.layout)
            for v, sh, lay in zip(vals, shardings, layouts, strict=True)
        ]

    caller._shard_args = _spy_shard_args
    warn_msgs: list[str] = []
    monkeypatch.setattr(me_mod.logger, "warning", lambda msg, *args: warn_msgs.append(msg % args if args else str(msg)))

    gs = (_FakeDeviceArray(np.zeros((2,), dtype=np.float32), sh_repl, lay_default),)
    meta = _FakeDeviceArray(np.zeros((2,), dtype=np.int32), sh_repl, lay_default)
    # Reproduce exact post-_restore_recurrent_state mismatch:
    # kv[0] matches, kv[1] degraded to P(), kv[2] has SingleDeviceSharding + wrong layout.
    kv_restored = (
        _FakeDeviceArray(np.ones((4, 8, 4), dtype=np.float32), sh_conv_3d, lay_default),
        _FakeDeviceArray(np.ones((4, 2, 4, 4), dtype=np.float32), sh_repl, lay_default),
        _FakeDeviceArray(np.ones((4, 2, 4, 4), dtype=np.float32), sh_single, lay_default),
    )

    kv_out, _, _, _ = caller.call_fast(gs, (), kv_restored, meta, graph_args_gen=1, kv_verified=False)
    # Direct execution succeeded with ZERO fallbacks to compiled(); both mismatched KV leaves batched into 1 call!
    assert caller._fallback_calls == 0
    assert len(fallback_calls) == 0
    assert len(exec_calls) == 1
    assert caller._kv_reshard_calls == 1
    # shard_calls[0] is _bind_static_graph_args(gs); shard_calls[1] is the batched KV rewrap for kv[1] and kv[2].
    assert len(shard_calls) == 2
    assert shard_calls[1][0] == [sh_rec_4d, sh_rec_4d]
    assert shard_calls[1][1] == [None, lay_custom]
    assert shard_calls[1][2] == 2
    assert len(warn_msgs) == 1
    assert "nemotron_decode_64_64" in warn_msgs[0]
    assert "rewrapped 2/3 KV leaves" in warn_msgs[0]

    # Step 1+ receives kv_out with canonical shardings/layouts -> ZERO shard_args calls even when kv_verified=False!
    _kv_out2, _, _, _ = caller.call_fast(gs, (), kv_out, meta, graph_args_gen=1, kv_verified=False)
    assert len(shard_calls) == 2
    assert len(exec_calls) == 2
    assert caller._fallback_calls == 0

    # If shard_args raises, caller cleanly falls back to compiled() and increments _fallback_calls.
    def _failing_shard_args(*_args):
        raise RuntimeError("boom")

    caller._shard_args = _failing_shard_args
    caller.call_fast(gs, (), kv_restored, meta, graph_args_gen=1, kv_verified=False)
    assert caller._fallback_calls == 1
    assert len(fallback_calls) == 1

    # Also verify kv_out_matches_in catches output layout mismatch even when dispatch in_layouts[pos] is None.
    class _MismatchedOutLayoutCompiled(_FakeModelCompiled):
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=out_avals,
            _xla_in_layouts=[lay_default, lay_default, lay_default, lay_custom, lay_default],
            _xla_out_layouts=[lay_custom, lay_default, lay_custom, lay_default, lay_default, lay_default],
        )

    caller_bad_out_layout = _DirectAotFlatCaller.try_wrap(_MismatchedOutLayoutCompiled(), n_gs=1, n_go=0, n_kv=3)
    assert isinstance(caller_bad_out_layout, _DirectAotFlatCaller)
    assert caller_bad_out_layout._kv_out_matches_in is False


def test_jit_copy_arrays_pins_exact_per_leaf_out_shardings(monkeypatch):
    """Verify spec/strategy._jit_copy_arrays preserves distinct mixed-rank NamedShardings via out_shardings."""
    from easydel.inference.esurge.runners.spec import strategy as spec_strategy

    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]).reshape(1, 1, 1, 1, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    sh_conv_3d = NamedSharding(mesh1, PartitionSpec(("dp", "fsdp"), "tp", None))
    sh_rec_4d = NamedSharding(mesh1, PartitionSpec(("dp", "fsdp"), "tp", "sp"))

    captured_kwargs: list[dict[str, object]] = []

    def _fake_jit(fn, **kwargs):
        del fn
        captured_kwargs.append(dict(kwargs))
        return lambda arrays: tuple(
            _FakeDeviceArray(a.data.copy(), sh)
            for a, sh in zip(arrays, kwargs.get("out_shardings", [a.sharding for a in arrays]), strict=True)
        )

    spec_strategy._jit_copy_tuple_sharded.cache_clear()
    monkeypatch.setattr(spec_strategy.jax, "jit", _fake_jit)
    monkeypatch.setattr(spec_strategy, "_device_key", lambda _arr: (0,))
    try:
        arr_conv = _FakeDeviceArray(np.ones((4, 8, 4), dtype=np.float32), sh_conv_3d)
        arr_rec = _FakeDeviceArray(np.ones((4, 2, 4, 4), dtype=np.float32), sh_rec_4d)
        copied = spec_strategy._jit_copy_arrays([arr_conv, arr_rec])
        assert len(captured_kwargs) == 1
        assert captured_kwargs[0].get("out_shardings") == (sh_conv_3d, sh_rec_4d)
        assert copied[0].sharding == sh_conv_3d
        assert copied[1].sharding == sh_rec_4d
    finally:
        spec_strategy._jit_copy_tuple_sharded.cache_clear()


def test_direct_aot_recurrent_maint_caller_rewraps_sharding_mismatch():
    """Verify _DirectAotRecurrentMaintCaller rewraps mismatched shardings via shard_args without falling back."""
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]).reshape(1, 1, 1, 1, 1, 1), ("pp", "dp", "fsdp", "ep", "tp", "sp"))
    sh_rec_4d = NamedSharding(mesh1, PartitionSpec(("dp", "fsdp"), "tp", "sp"))
    sh_repl = NamedSharding(mesh1, PartitionSpec())

    exec_calls: list[list[object]] = []
    fallback_calls: list[tuple] = []

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            del handlers
            return [self._bufs[0]]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            exec_calls.append(list(bufs))
            return _FakeResults(bufs)

    in_avals = [
        SimpleNamespace(shape=(4, 2, 4, 4), dtype=np.dtype(np.float32)),
        SimpleNamespace(shape=(4,), dtype=np.dtype(np.bool_)),
    ]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_recurrent_zero_rewrap",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh_rec_4d, sh_repl], in_layouts=[None, None]),
        out_handler=SimpleNamespace(handlers=[lambda x: x], out_shardings=[sh_rec_4d]),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure((((0,), 0), {})),
            out_tree=jax.tree_util.tree_structure((0,)),
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=in_avals,
            out_avals=in_avals[:1],
            _xla_out_layouts=None,
        )

        def __call__(self, arrays, keep):
            fallback_calls.append((arrays, keep))
            return arrays

    caller = em_mod._DirectAotRecurrentMaintCaller.try_wrap(_FakeCompiled(), n_arrays=1, n_extra=1)
    assert isinstance(caller, em_mod._DirectAotRecurrentMaintCaller)
    caller._array_impl_type = _FakeDeviceArray

    shard_calls: list[int] = []
    caller._shard_args = lambda shs, _lays, _reuse, vals: (
        shard_calls.append(len(vals)),
        [_FakeDeviceArray(v.data, sh) for v, sh in zip(vals, shs, strict=True)],
    )[1]

    arrs = (_FakeDeviceArray(np.ones((4, 2, 4, 4), dtype=np.float32), sh_repl),)
    extra = (_FakeDeviceArray(np.ones((4,), dtype=bool), sh_repl),)
    out, formats_ok = caller.call_fast(arrs, extra)
    assert formats_ok is True
    assert len(fallback_calls) == 0
    assert len(exec_calls) == 1
    assert shard_calls == [1]
    assert out[0].sharding == sh_rec_4d


def test_direct_aot_callers_do_not_pin_ephemeral_step_buffers():
    """Verify _DirectAotFlatCaller and _DirectAotSamplerCaller do not pin per-step ephemeral device buffers."""
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    sh = NamedSharding(mesh1, PartitionSpec())

    class _FakeResults:
        def __init__(self, bufs):
            self._bufs = list(bufs)

        def consume_with_handlers(self, handlers):
            return [h(self._bufs) for h in handlers]

    class _FakeXlaExe:
        def local_devices(self):
            return []

        def execute_sharded(self, bufs):
            return _FakeResults(bufs)

    # 1) _DirectAotFlatCaller with fast slab metadata: m_idx=1 (packed_step_i32) & m_idx=3 (handoff_ids) stay unpinned!
    layout = StepI32SlabLayout.build(num_tokens=4, max_num_reqs=4, includes_tokens=True)
    pages = _FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), sh)
    slab = _FakeDeviceArray(np.zeros((layout.total_len,), dtype=np.int32), sh)
    h_pos = _FakeDeviceArray(np.arange(4, dtype=np.int32), sh)
    h_ids = _FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh)
    h_cnt = _FakeDeviceArray(np.array(4, dtype=np.int32), sh)
    h_off = _FakeDeviceArray(np.array(0, dtype=np.int32), sh)
    sample_meta = BatchMetadata(
        pages_tables=pages,
        packed_step_i32=slab,
        step_i32_layout=layout,
        input_token_handoff_positions=h_pos,
        input_token_handoff_ids=h_ids,
        input_token_handoff_count=h_cnt,
        input_token_handoff_offset=h_off,
    )
    gs = (_FakeDeviceArray(np.ones((2,), dtype=np.float32), sh),)
    kv = (_FakeDeviceArray(np.ones((4,), dtype=np.float32), sh),)
    meta_leaves = [pages, slab, h_pos, h_ids, h_cnt, h_off]
    all_avals = [SimpleNamespace(shape=a.shape, dtype=a.dtype) for a in [gs[0], kv[0], *meta_leaves]]
    out_avals = [all_avals[1], all_avals[0], all_avals[0], all_avals[5]]
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="ephemeral_meta_check",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh] * len(all_avals), in_layouts=[None] * len(all_avals)),
        out_handler=SimpleNamespace(
            handlers=[lambda b: b[1], lambda b: b[0], lambda b: b[0], lambda b: b[5]],
            out_shardings=[sh] * 4,
        ),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=set(range(len(all_avals))),
        mut=None,
        pgle_profiler=None,
    )

    class _FakeFlatCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure(((gs, (), kv, sample_meta), {})),
            out_tree=jax.tree_util.tree_structure(((0,), 0, 0, 0)),
        )
        _executable = SimpleNamespace(
            unsafe_call=unsafe_call,
            in_avals=all_avals,
            out_avals=out_avals,
            _xla_out_layouts=None,
        )

    flat_caller = _DirectAotFlatCaller.try_wrap(_FakeFlatCompiled(), n_gs=1, n_go=0, n_kv=1, sample_metadata=sample_meta)
    assert isinstance(flat_caller, _DirectAotFlatCaller)
    assert flat_caller._fast_slab_meta is True
    flat_caller._array_impl_type = _FakeDeviceArray
    flat_caller._shard_args = lambda _sh, _lay, _reuse, vals: list(vals)

    flat_caller.call_fast(
        gs, (), kv, sample_meta, fast_meta_leaves=tuple(meta_leaves), graph_args_gen=1, kv_verified=True
    )
    # Static metadata slots (pages=0, h_pos=2, h_cnt=4, h_off=5) ARE cached; ephemeral (slab=1, h_ids=3) are NOT pinned!
    assert flat_caller._prev_meta_leaves[0] is pages
    assert flat_caller._prev_meta_leaves[1] is None and flat_caller._prev_meta_bufs[1] is None
    assert flat_caller._prev_meta_leaves[2] is h_pos
    assert flat_caller._prev_meta_leaves[3] is None and flat_caller._prev_meta_bufs[3] is None
    assert flat_caller._prev_meta_leaves[4] is h_cnt
    assert flat_caller._prev_meta_leaves[5] is h_off

    # 2) _DirectAotSamplerCaller: arg 3 (logits) and arg 4 (rng_key) are NOT pinned across steps!
    s_args = (
        _FakeDeviceArray(np.zeros((6, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.zeros((10, 4), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((2,), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((4, 16), dtype=np.float32), sh),  # logits (ephemeral!)
        _FakeDeviceArray(np.zeros((2,), dtype=np.uint32), sh),  # rng_key (ephemeral!)
        _FakeDeviceArray(np.zeros((4, 16), dtype=np.uint32), sh),
    )
    s_avals = [SimpleNamespace(shape=a.shape, dtype=a.dtype) for a in s_args]
    s_unsafe = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="sampler_ephemeral_check",
        backend=None,
        in_handler=SimpleNamespace(in_shardings=[sh] * 6, in_layouts=[None] * 6),
        out_handler=SimpleNamespace(
            handlers=[lambda b: b[4], lambda b: b[2], lambda b: b[2], lambda b: b[5]],
            out_shardings=[sh] * 4,
        ),
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx={0, 1, 2, 3, 4, 5},
        mut=None,
        pgle_profiler=None,
    )

    class _FakeSamplerCompiled:
        _params = SimpleNamespace(
            is_high=False,
            const_args=(),
            in_tree=jax.tree_util.tree_structure(((0, 0, 0, 0, 0, 0), {})),
            out_tree=jax.tree_util.tree_structure((0, 0, 0, 0)),
        )
        _executable = SimpleNamespace(unsafe_call=s_unsafe, in_avals=s_avals, out_avals=s_avals[:4])

    s_caller = _DirectAotSamplerCaller.try_wrap(_FakeSamplerCompiled(), num_inputs=6, num_outputs=4)
    assert isinstance(s_caller, _DirectAotSamplerCaller)
    s_caller._array_impl_type = _FakeDeviceArray
    s_caller(*s_args)
    assert s_caller._prev_leaves[0] is s_args[0]
    assert s_caller._prev_leaves[3] is None and s_caller._prev_bufs[3] is None  # logits NOT pinned!
    assert s_caller._prev_leaves[4] is None and s_caller._prev_bufs[4] is None  # rng_key NOT pinned!
    assert s_caller._prev_leaves[5] is s_args[5]
