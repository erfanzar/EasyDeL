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

"""CPU-safe unit tests for eSurge host dispatch, H2D slab packing, and AOT fastpath."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest
from easydel.inference.esurge.runners.execution_types import (
    BatchMetadata,
    CacheGroupInputs,
    StepI32SlabLayout,
)
from easydel.inference.esurge.runners.executors import batch_preparer as bp_mod
from easydel.inference.esurge.runners.executors import sampler_executor as se_mod
from easydel.inference.esurge.runners.executors.batch_preparer import BatchMetadataPreparer
from easydel.inference.esurge.runners.executors.model_executor import ModelStepExecutor, _DirectAotFlatCaller
from easydel.inference.esurge.runners.executors.sampler_executor import SamplerRuntime
from easydel.inference.esurge.runners.executors.state_packing import _SLAB_ALIGN_BYTES, StatePacker
from easydel.inference.esurge.runners.state_sync import SequenceStateSync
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


class _FakeShardingLeaf:
    """Mock leaf carrying shape, dtype, and real JAX sharding for StatePacker planning tests."""

    def __init__(self, shape: tuple[int, ...], dtype, sharding):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.sharding = sharding


def _make_config(*, version: str = "v3", max_num_seqs: int = 8, dp: int = 1, page_size: int = 16):
    return SimpleNamespace(
        version=version,
        page_size=page_size,
        num_pages=64,
        max_num_pages_per_req=8,
        data_parallel_size=dp,
        num_slices_per_kv_cache_update_page=4,
        get_max_num_seqs=lambda: max_num_seqs,
        get_padded_num_slices=lambda nt, nr: max(nt, nr) * 2,
    )


def _patch_host_transport(monkeypatch):
    """Patch BatchMetadataPreparer host transport to stay on NumPy while counting H2D puts."""
    put_log: list[tuple[int, tuple[tuple[int, ...], ...]]] = []

    def _fake_device_put(x, sharding=None, **_kwargs):
        return x

    def _fake_put_host_payload(payload, sharding, *, host_payloads_replicated=None):
        del sharding, host_payloads_replicated
        if isinstance(payload, tuple):
            put_log.append((len(payload), tuple(tuple(np.asarray(x).shape) for x in payload)))
            return tuple(np.asarray(x).copy() for x in payload)
        put_log.append((1, (tuple(np.asarray(payload).shape),)))
        return np.asarray(payload).copy()

    monkeypatch.setattr(bp_mod.jax, "device_put", _fake_device_put)
    monkeypatch.setattr(bp_mod, "put_host_payload", _fake_put_host_payload)
    monkeypatch.setattr(bp_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(
        BatchMetadataPreparer,
        "_get_default_handoff_zeros",
        lambda self: (
            np.zeros((self.max_num_reqs,), dtype=np.int32),
            np.zeros((self.max_num_reqs,), dtype=np.int32),
            np.zeros((), dtype=np.int32),
            np.zeros((), dtype=np.int32),
        ),
    )
    return put_log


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


def _assert_layout_16b_aligned(layout: StepI32SlabLayout) -> None:
    offsets = [
        layout.qsl_off,
        layout.seq_off,
        layout.sched_off,
        layout.logits_off,
        layout.topk_off,
        layout.misc_off,
        layout.rdist_off,
        layout.total_len,
    ]
    for opt in (
        layout.ids_off,
        layout.pos_off,
        layout.dp_qsl_off,
        layout.dp_rdist_off,
        layout.dp_ctx_off,
        layout.rslot_off,
        layout.scom0_off,
        layout.scom1_off,
    ):
        if opt >= 0:
            offsets.append(opt)
    for g in layout.groups:
        offsets.extend([g.ctx_off, g.qsl_off, g.nseq_off, g.rdist_off])
        if g.pos_off >= 0:
            offsets.append(g.pos_off)
    for off in offsets:
        assert off % 4 == 0, f"int32 offset {off} is not 16-byte aligned (must be multiple of 4)"
        assert (off * 4) % 16 == 0


def test_step_i32_slab_layout_16byte_alignment_and_dp_invariance():
    for num_tokens in (1, 3, 7, 16, 33):
        for max_reqs in (1, 3, 5, 13, 64):
            layout = StepI32SlabLayout.build(
                num_tokens=num_tokens,
                max_num_reqs=max_reqs,
                includes_tokens=True,
                has_recurrent_slots=True,
                enable_spec_recurrent_commit=True,
                group_caps=(max_reqs, max(1, max_reqs - 1)),
            )
            _assert_layout_16b_aligned(layout)
            assert layout.num_tokens == num_tokens
            assert layout.ids_off >= 0 and layout.pos_off >= 0
            assert all(g.pos_off >= 0 for g in layout.groups)

    dp_layout_small = StepI32SlabLayout.build(
        num_tokens=8,
        max_num_reqs=8,
        includes_tokens=False,
        dp_size=2,
        dp_query_rows=5,
        dp_rows_per_rank=4,
        has_recurrent_slots=True,
        enable_spec_recurrent_commit=True,
        group_caps=(8, 8),
    )
    dp_layout_large = StepI32SlabLayout.build(
        num_tokens=128,
        max_num_reqs=8,
        includes_tokens=False,
        dp_size=2,
        dp_query_rows=5,
        dp_rows_per_rank=4,
        has_recurrent_slots=True,
        enable_spec_recurrent_commit=True,
        group_caps=(8, 8),
    )
    _assert_layout_16b_aligned(dp_layout_small)
    assert dp_layout_small == dp_layout_large
    assert dp_layout_small.num_tokens == 0
    assert dp_layout_small.ids_off == -1 and dp_layout_small.pos_off == -1
    assert all(g.pos_off == -1 for g in dp_layout_small.groups)


@pytest.mark.parametrize("async_prep", [False, True])
@pytest.mark.parametrize("with_groups", [False, True])
def test_batch_preparer_slab_parity_and_single_put(monkeypatch, async_prep, with_groups):
    put_log = _patch_host_transport(monkeypatch)
    # Mark cached page tables as already-device-resident using a sentinel subclass check.
    monkeypatch.setattr(bp_mod.jax, "Array", _FakeDeviceArray)

    def _put_as_dev(payload, sharding, *, host_payloads_replicated=None):
        del host_payloads_replicated
        if isinstance(payload, tuple):
            put_log.append((len(payload), tuple(tuple(np.asarray(x).shape) for x in payload)))
            return tuple(_FakeDeviceArray(np.asarray(x).copy(), sharding) for x in payload)
        put_log.append((1, (tuple(np.asarray(payload).shape),)))
        return _FakeDeviceArray(np.asarray(payload).copy(), sharding)

    monkeypatch.setattr(bp_mod, "put_host_payload", _put_as_dev)

    cfg = _make_config(max_num_seqs=8, dp=1)
    group_cfgs = (_make_config(max_num_seqs=8, dp=1), _make_config(max_num_seqs=8, dp=1)) if with_groups else ()
    layer_map = (0, 1, 0) if with_groups else ()

    common_kwargs = dict(
        metadata=cfg,
        empty_sharding="replicated",
        max_num_tokens=32,
        max_num_reqs=8,
        max_model_len=64,
        min_input_pad=4,
        slot_indexed_state=True,
        enable_spec_recurrent_commit=False,
        cache_group_configs=group_cfgs,
        layer_to_cache_group=layer_map,
    )
    legacy = BatchMetadataPreparer(**common_kwargs, pack_step_i32=False)
    slab = BatchMetadataPreparer(**common_kwargs, pack_step_i32=True)

    for step in range(2):
        step_kwargs = _sample_step_inputs(max_num_reqs=8, num_tokens_static=8, page_table_version=1)
        step_kwargs["num_computed_tokens_cpu"] = step_kwargs["num_computed_tokens_cpu"] + step
        if with_groups:
            pt = step_kwargs["page_table_cpu"]
            rebased = np.maximum(step_kwargs["num_computed_tokens_cpu"] - 2, 0).astype(np.int32)
            step_kwargs["cache_group_inputs"] = (
                CacheGroupInputs(page_table_cpu=pt, page_table_version=1, window_identity=tuple(range(8))),
                CacheGroupInputs(
                    page_table_cpu=pt + 1,
                    page_table_version=1,
                    window_identity=tuple(range(8)),
                    num_computed_tokens_cpu=rebased,
                ),
            )

        if async_prep:
            legacy.start_async_prep(**step_kwargs)
            (ref_meta, *_), _ = legacy.get_async_prep_result()
        else:
            ref_meta, *_ = legacy.prepare_batch_metadata(**step_kwargs)

        put_log.clear()
        if async_prep:
            slab.start_async_prep(**step_kwargs)
            (slab_meta, *_), _ = slab.get_async_prep_result()
        else:
            slab_meta, *_ = slab.prepare_batch_metadata(**step_kwargs)

        # Steady-state step 1 (page_table_version unchanged): EXACTLY ONE H2D transfer of ONE 1D slab!
        if step == 1:
            assert len(put_log) == 1, f"Expected 1 put_host_payload call on steady decode, got {put_log}"
            assert put_log[0][0] == 1, f"Expected 1 single array transferred, got {put_log[0]}"
            assert len(put_log[0][1][0]) == 1

        # Verify bit-for-bit parity across every BatchMetadata property on NumPy backing data.
        slab_np = slab_meta.packed_step_i32.data
        slab_view = slab_meta.replace(
            packed_step_i32=slab_np,
            pages_tables=slab_meta.pages_tables.data,
            cache_groups=tuple(g.replace(pages_tables=g.pages_tables.data) for g in slab_meta.cache_groups),
        )
        ref_view = ref_meta.replace(
            packed_qsl_seqlens=ref_meta.packed_qsl_seqlens.data,
            packed_i32_padded=ref_meta.packed_i32_padded.data,
            packed_f32_padded=ref_meta.packed_f32_padded.data,
            packed_misc_i32=ref_meta.packed_misc_i32.data,
            pages_tables=ref_meta.pages_tables.data,
            input_ids_buf=ref_meta.input_ids_buf.data,
            position_ids_buf=ref_meta.position_ids_buf.data,
            dp_recurrent_state_indices=ref_meta.dp_recurrent_state_indices.data,
            cache_groups=tuple(
                g.replace(
                    pages_tables=g.pages_tables.data,
                    context_lens=g.context_lens.data,
                    query_start_loc=g.query_start_loc.data,
                    num_seqs=g.num_seqs.data,
                    position_ids=g.position_ids.data,
                    request_distribution=g.request_distribution.data,
                    recurrent_state_indices=g.recurrent_state_indices.data,
                )
                for g in ref_meta.cache_groups
            ),
        )

        np.testing.assert_array_equal(slab_view.effective_input_ids, ref_view.effective_input_ids)
        np.testing.assert_array_equal(slab_view.effective_position_ids, ref_view.effective_position_ids)
        np.testing.assert_array_equal(slab_view.query_start_loc, ref_view.query_start_loc)
        np.testing.assert_array_equal(slab_view.seq_lens, ref_view.seq_lens)
        np.testing.assert_array_equal(slab_view.scheduled, ref_view.scheduled)
        np.testing.assert_array_equal(slab_view.logits_indices, ref_view.logits_indices)
        np.testing.assert_array_equal(slab_view.top_k, ref_view.top_k)
        assert int(slab_view.num_requests) == int(ref_view.num_requests)
        assert int(slab_view.padded_num_reqs) == int(ref_view.padded_num_reqs)
        np.testing.assert_array_equal(slab_view.request_distribution, ref_view.request_distribution)
        np.testing.assert_array_equal(slab_view.rank_recurrent_state_indices, ref_view.rank_recurrent_state_indices)
        np.testing.assert_array_equal(slab_view.pages_tables, ref_view.pages_tables)
        assert slab_view.num_token_slots == 8

        # Verify dynamic leaf count reduction vs legacy BatchMetadata.
        slab_leaves = jax.tree_util.tree_leaves(slab_meta)
        ref_leaves = jax.tree_util.tree_leaves(ref_meta)
        expected_slab_leaves = 6 + (2 if with_groups else 0)
        assert len(slab_leaves) == expected_slab_leaves
        assert len(slab_leaves) < len(ref_leaves)

        if with_groups:
            slab_groups = slab_view.effective_cache_groups
            assert len(slab_groups) == len(ref_view.cache_groups) == 2
            for sg, rg in zip(slab_groups, ref_view.cache_groups, strict=True):
                np.testing.assert_array_equal(sg.pages_tables, rg.pages_tables)
                np.testing.assert_array_equal(sg.context_lens, rg.context_lens)
                np.testing.assert_array_equal(sg.query_start_loc, rg.query_start_loc)
                np.testing.assert_array_equal(sg.num_seqs, rg.num_seqs)
                np.testing.assert_array_equal(sg.position_ids, rg.position_ids)
                np.testing.assert_array_equal(sg.request_distribution, rg.request_distribution)
                np.testing.assert_array_equal(sg.recurrent_state_indices, rg.recurrent_state_indices)


def test_batch_preparer_slab_dp_sharding_template_invariance(monkeypatch):
    _patch_host_transport(monkeypatch)
    cfg = _make_config(max_num_seqs=8, dp=2)
    group_cfgs = (_make_config(max_num_seqs=8, dp=2),)
    preparer = BatchMetadataPreparer(
        metadata=cfg,
        empty_sharding="replicated",
        input_sharding="tokens",
        max_num_tokens=32,
        max_num_reqs=8,
        max_model_len=64,
        min_input_pad=4,
        slot_indexed_state=True,
        cache_group_configs=group_cfgs,
        layer_to_cache_group=(0,),
        pack_step_i32=True,
    )
    executor = ModelStepExecutor.__new__(ModelStepExecutor)
    executor.metadata = cfg
    executor.max_num_reqs = 8
    executor._empty_sharding = "replicated"
    executor._input_sharding = "tokens"
    executor._slot_indexed_state = True
    executor._use_slot_mapping = False
    executor._pack_step_i32 = True
    executor.enable_spec_recurrent_commit = False
    executor.cache_group_configs = group_cfgs
    executor.layer_to_cache_group = (0,)

    template = executor._metadata_sharding_template()
    template_tree = jax.tree_util.tree_structure(template)

    for num_tokens in (8, 16):
        step_kwargs = _sample_step_inputs(max_num_reqs=8, num_tokens_static=num_tokens, page_table_version=1)
        step_kwargs["cache_group_inputs"] = (
            CacheGroupInputs(
                page_table_cpu=step_kwargs["page_table_cpu"],
                page_table_version=1,
                window_identity=tuple(range(8)),
            ),
        )
        meta, *_ = preparer.prepare_batch_metadata(**step_kwargs)
        assert jax.tree_util.tree_structure(meta) == template_tree
        assert meta.num_token_slots == num_tokens
        assert meta.step_i32_layout is not None and not meta.step_i32_layout.includes_tokens


def test_batch_preparer_slab_disabled_for_v2(monkeypatch):
    _patch_host_transport(monkeypatch)
    cfg_v2 = _make_config(version="v2", max_num_seqs=8, dp=1)
    preparer = BatchMetadataPreparer(
        metadata=cfg_v2,
        empty_sharding="replicated",
        max_num_tokens=32,
        max_num_reqs=8,
        max_model_len=64,
        min_input_pad=4,
        pack_step_i32=True,
    )
    assert preparer._pack_step_i32 is False


def test_state_packer_flat_slabs_collapse_and_roundtrip(monkeypatch):
    devices = jax.devices()
    mesh1 = Mesh(np.array([devices[0]]), ("tp",))
    repl = NamedSharding(mesh1, PartitionSpec())
    repl_padded = NamedSharding(mesh1, PartitionSpec(None))
    single = SingleDeviceSharding(devices[0])

    # Nemotron-3.5-like 52-layer mix:
    # - 120 large >8 MiB GEMM/MoE leaves (must stay passthrough)
    # - 260 small <=8 MiB heterogeneous bf16 + f32 leaves (norms, conv1d, A_log, D, dt_bias, routers, small projs)
    # - 1 non-packable extended dtype leaf (must stay passthrough cleanly)
    leaves: list[object] = []
    for _ in range(120):
        leaves.append(_FakeShardingLeaf((4096, 2048), np.float16, repl))  # 16 MiB > 8 MiB cap
    for _ in range(52):
        leaves.append(_FakeShardingLeaf((2688,), np.float16, repl))
        leaves.append(_FakeShardingLeaf((2688,), np.float16, repl_padded))
    for _ in range(23):
        leaves.append(_FakeShardingLeaf((4096, 4), np.float16, repl))
        leaves.append(_FakeShardingLeaf((64,), np.float32, repl))
        leaves.append(_FakeShardingLeaf((64,), np.float32, repl_padded))
        leaves.append(_FakeShardingLeaf((64,), np.float32, repl))
    for _ in range(23):
        leaves.append(_FakeShardingLeaf((2688, 128), np.float16, repl))
    for _ in range(6):
        leaves.append(_FakeShardingLeaf((128,), np.float16, repl))
        leaves.append(_FakeShardingLeaf((128,), np.float16, repl))
    # Heterogeneous singleton small leaves that old identical-shape grouping could NEVER pack.
    leaves.append(_FakeShardingLeaf((513,), np.float16, repl))
    leaves.append(_FakeShardingLeaf((17, 19), np.float32, repl))
    leaves.append(_FakeShardingLeaf((), np.float32, repl))
    leaves.append(_FakeShardingLeaf((31,), np.float16, single))
    leaves.append(_FakeShardingLeaf((47,), np.float16, single))

    old_packer = StatePacker(
        leaves,
        max_packed_bytes=1024 * 1024**2,
        max_leaf_bytes=8 * 1024**2,
        pack_flat_slabs=False,
    )
    new_packer = StatePacker(
        leaves,
        max_packed_bytes=1024 * 1024**2,
        max_leaf_bytes=8 * 1024**2,
        pack_flat_slabs=True,
    )

    # All 120 large leaves stay passthrough; ALL 236 small leaves collapse into just 3 flat slabs
    # (named repl f16, named repl f32, single f16)!
    assert len(new_packer.groups) == 0
    assert len(new_packer.flat_slabs) == 3
    assert len(new_packer.passthrough_indices) == 120
    assert new_packer.packed_arg_count == 123
    assert new_packer.packed_arg_count < old_packer.packed_arg_count
    assert new_packer.num_packed_buffers == 3
    assert len(new_packer.packed_shardings([leaf.sharding for leaf in leaves])) == new_packer.packed_arg_count

    for slab in new_packer.flat_slabs:
        itemsize = np.dtype(slab.dtype).itemsize
        for off in slab.offsets:
            assert (off * itemsize) % _SLAB_ALIGN_BYTES == 0

    # Verify numerical pack/unpack roundtrip with pure NumPy (no XLA compile).
    small_leaves = [
        _FakeShardingLeaf((13,), np.float32, repl),
        _FakeShardingLeaf((5, 7), np.float32, repl_padded),
        _FakeShardingLeaf((), np.float32, repl),
        _FakeShardingLeaf((2, 3, 4), np.float32, repl),
    ]
    packer = StatePacker(small_leaves, max_packed_bytes=1024 * 1024, pack_flat_slabs=True)
    assert len(packer.flat_slabs) == 1
    rng = np.random.default_rng(7)
    raw = [rng.standard_normal(leaf.shape).astype(leaf.dtype) for leaf in small_leaves]

    # Run flat slab packing with NumPy matching _make_flat_slab_packer semantics.
    slab = packer.flat_slabs[0]
    parts = []
    for x, size, stride in zip(raw, slab.sizes, slab.strides, strict=True):
        flat = x.reshape((size,))
        pad = stride - size
        parts.append(np.pad(flat, (0, pad)) if pad > 0 else flat)
    packed_buf = np.concatenate(parts, axis=0)
    unpacked = packer.unpack((packed_buf,))
    assert len(unpacked) == len(raw)
    for got, exp in zip(unpacked, raw, strict=True):
        assert got.shape == exp.shape
        assert got.dtype == exp.dtype
        np.testing.assert_array_equal(got, exp)

    # Verify bfloat16 packs into a flat slab while sub-byte int4 stays out of flat slabs.
    bf16_and_int4 = [
        _FakeShardingLeaf((64,), jax.numpy.bfloat16, repl),
        _FakeShardingLeaf((32, 4), jax.numpy.bfloat16, repl_padded),
        _FakeShardingLeaf((64,), jax.numpy.int4, repl),
        _FakeShardingLeaf((64,), jax.numpy.int4, repl),
    ]
    bf16_packer = StatePacker(bf16_and_int4, max_packed_bytes=1024 * 1024, pack_flat_slabs=True)
    assert len(bf16_packer.flat_slabs) == 1
    assert bf16_packer.flat_slabs[0].leaf_indices == (0, 1)
    assert len(bf16_packer.groups) == 1
    assert bf16_packer.groups[0].leaf_indices == (2, 3)

    # Verify multi-device sharded leaves use min_group=2 when pack_flat_slabs=True,
    # and SingleDeviceSharding leaves never produce a mismatched 1-device slab on a multi-device mesh.
    if len(devices) >= 2:
        mesh2 = Mesh(np.array(devices[:2]), ("tp",))
        sharded = NamedSharding(mesh2, PartitionSpec("tp", None))
        mesh2_repl = NamedSharding(mesh2, PartitionSpec())
        pair_leaves = [
            _FakeShardingLeaf((16, 8), np.float32, sharded),
            _FakeShardingLeaf((16, 8), np.float32, sharded),
        ]
        assert not StatePacker(pair_leaves, pack_flat_slabs=False).is_effective
        pair_packer = StatePacker(pair_leaves, pack_flat_slabs=True)
        assert pair_packer.is_effective
        assert len(pair_packer.groups) == 1
        assert pair_packer.packed_arg_count == 1

        mixed_leaves = [
            _FakeShardingLeaf((16, 8), np.float32, sharded),
            _FakeShardingLeaf((16, 8), np.float32, sharded),
            _FakeShardingLeaf((32,), np.float32, single),
            _FakeShardingLeaf((64,), np.float32, single),
            _FakeShardingLeaf((48,), np.float32, mesh2_repl),
        ]
        # Without replicated_sharding, 1-device leaves stay passthrough (no mismatched 1-device slab).
        no_target = StatePacker(mixed_leaves, pack_flat_slabs=True)
        assert len(no_target.flat_slabs) == 0
        # With replicated_sharding=mesh2_repl, single-device and mesh2_repl leaves merge onto mesh2_repl.
        with_target = StatePacker(mixed_leaves, pack_flat_slabs=True, replicated_sharding=mesh2_repl)
        assert len(with_target.flat_slabs) == 1
        assert with_target.flat_slabs[0].sharding == mesh2_repl
        assert with_target.flat_slabs[0].leaf_indices == (2, 3, 4)


def test_direct_aot_flat_caller_prebinds_weights_clears_bufs_and_falls_back():
    sh = "replicated"
    layout = StepI32SlabLayout.build(num_tokens=4, max_num_reqs=4, includes_tokens=True)

    def _mk_meta(step_val: int, pages_arr: _FakeDeviceArray, handoff: tuple[_FakeDeviceArray, ...]):
        slab_arr = _FakeDeviceArray(np.full((layout.total_len,), step_val, dtype=np.int32), sh)
        return BatchMetadata(
            pages_tables=pages_arr,
            packed_step_i32=slab_arr,
            step_i32_layout=layout,
            input_token_handoff_positions=handoff[0],
            input_token_handoff_ids=handoff[1],
            input_token_handoff_count=handoff[2],
            input_token_handoff_offset=handoff[3],
        )

    gs = (
        _FakeDeviceArray(np.ones((4, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.full((8,), 2.0, dtype=np.float32), sh),
    )
    go = (_FakeDeviceArray(np.zeros((2,), dtype=np.int32), sh),)
    kv = (
        _FakeDeviceArray(np.zeros((2, 4), dtype=np.float32), sh),
        _FakeDeviceArray(np.ones((2, 4), dtype=np.float32), sh),
    )
    pages_arr = _FakeDeviceArray(np.zeros((4, 2), dtype=np.int32), sh)
    handoff = (
        _FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((4,), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((), dtype=np.int32), sh),
        _FakeDeviceArray(np.zeros((), dtype=np.int32), sh),
    )
    sample_meta = _mk_meta(1, pages_arr, handoff)
    all_sample_leaves = [*gs, *go, *kv, *jax.tree_util.tree_leaves(sample_meta)]
    in_avals = [SimpleNamespace(shape=a.shape, dtype=a.dtype) for a in all_sample_leaves]
    in_shardings = [sh] * len(all_sample_leaves)
    in_layouts = [None] * len(all_sample_leaves)
    out_avals = [
        in_avals[3],
        in_avals[4],
        SimpleNamespace(shape=(4, 8), dtype=np.float32),
        SimpleNamespace(shape=(4, 16), dtype=np.float32),
        SimpleNamespace(shape=(4,), dtype=np.int32),
    ]
    out_shardings = [sh] * 5

    exec_calls: list[list[object]] = []
    raise_on_exec = {"flag": False}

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
            if raise_on_exec["flag"]:
                raise RuntimeError("boom")
            return _FakeResults(list(bufs))

    handlers = [
        lambda bufs: _FakeDeviceArray(bufs[3].data + 1.0, sh),
        lambda bufs: _FakeDeviceArray(bufs[4].data + 2.0, sh),
        lambda _bufs: _FakeDeviceArray(np.zeros((4, 8), dtype=np.float32), sh),
        lambda _bufs: _FakeDeviceArray(np.ones((4, 16), dtype=np.float32), sh),
        lambda bufs: _FakeDeviceArray(np.full((4,), int(bufs[6].data[0]), dtype=np.int32), sh),
    ]
    in_handler = SimpleNamespace(in_shardings=in_shardings, in_layouts=in_layouts)
    out_handler = SimpleNamespace(handlers=handlers, out_shardings=out_shardings)
    unsafe_call = pxla.ExecuteReplicated(
        xla_executable=_FakeXlaExe(),
        name="fake_model_step",
        backend=None,
        in_handler=in_handler,
        out_handler=out_handler,
        unordered_effects=[],
        ordered_effects=[],
        keepalive=None,
        has_host_callbacks=False,
        kept_var_idx=set(range(len(all_sample_leaves))),
        mut=None,
        pgle_profiler=None,
    )
    mesh_exe = SimpleNamespace(
        unsafe_call=unsafe_call,
        in_avals=in_avals,
        out_avals=out_avals,
        _xla_out_layouts=None,
    )
    in_tree = jax.tree_util.tree_structure(((gs, go, kv, sample_meta), {}))
    out_tree = jax.tree_util.tree_structure((tuple([0] * len(kv)), 0, 0, 0))
    fallback_calls: list[tuple] = []

    class _FakeCompiled:
        _params = SimpleNamespace(is_high=False, out_tree=out_tree, in_tree=in_tree, const_args=[])
        _executable = mesh_exe

        def __call__(self, *args):
            fallback_calls.append(args)
            return kv, "fb_hidden", "fb_logits", "fb_greedy"

        def as_text(self):
            return "HLO_TEXT"

    compiled = _FakeCompiled()
    caller = _DirectAotFlatCaller.try_wrap(
        compiled,
        n_gs=len(gs),
        n_go=len(go),
        n_kv=len(kv),
        sample_metadata=sample_meta,
    )
    assert isinstance(caller, _DirectAotFlatCaller)
    assert caller._fast_slab_meta is True
    assert caller._kv_out_matches_in is True
    assert caller.as_text() == "HLO_TEXT"

    shard_args_calls: list[int] = []

    def _fake_shard_args(shardings, layouts, semantics, args):
        shard_args_calls.append(len(args))
        return list(args)

    caller._array_impl_type = _FakeDeviceArray
    caller._shard_args = _fake_shard_args

    # Step 1: binds static gs+go once via shard_args, executes directly without fallback.
    kv1, _h1, _l1, g1 = caller.call_fast(gs, go, kv, sample_meta, graph_args_gen=1, kv_verified=False)
    assert len(shard_args_calls) == 1 and shard_args_calls[0] == 3
    assert len(exec_calls) == 1
    assert len(fallback_calls) == 0
    np.testing.assert_array_equal(g1.data, np.full((4,), 1, dtype=np.int32))
    # Dynamic KV and meta slots cleared after call; static slots stay bound.
    assert caller._bufs[0] is gs[0] and caller._bufs[1] is gs[1] and caller._bufs[2] is go[0]
    assert all(caller._bufs[i] is None for i in range(3, len(all_sample_leaves)))

    # Step 2: same graph_args_gen, kv_verified=True, new slab -> ZERO shard_args calls!
    meta2 = _mk_meta(7, pages_arr, handoff)
    kv2, _h2, _l2, g2 = caller.call_fast(gs, go, kv1, meta2, graph_args_gen=1, kv_verified=True)
    assert len(shard_args_calls) == 1
    assert len(exec_calls) == 2
    assert len(fallback_calls) == 0
    np.testing.assert_array_equal(kv2[0].data, kv[0].data + 2.0)
    np.testing.assert_array_equal(g2.data, np.full((4,), 7, dtype=np.int32))

    # Weight hot-swap bumps graph_args_gen -> rebinds static weights cleanly.
    gs_new = (
        _FakeDeviceArray(np.full((4, 4), 9.0, dtype=np.float32), sh),
        _FakeDeviceArray(np.full((8,), 3.0, dtype=np.float32), sh),
    )
    caller.call_fast(gs_new, go, kv2, meta2, graph_args_gen=2, kv_verified=True)
    assert len(shard_args_calls) == 2
    assert caller._bufs[0] is gs_new[0]

    # Exception inside execute_sharded still clears dynamic slots in finally:.
    raise_on_exec["flag"] = True
    with pytest.raises(RuntimeError, match="boom"):
        caller.call_fast(gs_new, go, kv2, meta2, graph_args_gen=2, kv_verified=True)
    assert all(caller._bufs[i] is None for i in range(3, len(all_sample_leaves)))
    raise_on_exec["flag"] = False

    # Mismatched metadata (e.g. VLM pixel_values present) falls back transparently to compiled.
    vlm_meta = meta2.replace(pixel_values=_FakeDeviceArray(np.zeros((1, 4), dtype=np.float32), sh))
    res = caller.call_fast(gs_new, go, kv2, vlm_meta, graph_args_gen=2, kv_verified=True)
    assert res[3] == "fb_greedy"
    assert len(fallback_calls) == 1

    # clear_bound_graph_args releases all static weight and cached metadata references.
    caller.clear_bound_graph_args()
    assert all(b is None for b in caller._bufs)
    assert all(x is None for x in caller._prev_meta_leaves)
    assert all(x is None for x in caller._prev_meta_bufs)


def test_sampler_runtime_unseeded_normalization_zero_h2d_and_seeded_preservation(monkeypatch):
    put_calls: list[int] = []
    seen_packed_i32: list[np.ndarray] = []

    def _fake_put(payload, sharding, *, host_payloads_replicated=None):
        del sharding, host_payloads_replicated
        if isinstance(payload, tuple):
            put_calls.append(len(payload))
            return tuple(np.asarray(x).copy() for x in payload)
        put_calls.append(1)
        return np.asarray(payload).copy()

    def _fake_device_put(x, sharding=None):
        del sharding
        put_calls.append(1)
        return np.asarray(x).copy()

    monkeypatch.setattr(se_mod, "put_host_payload", _fake_put)
    monkeypatch.setattr(se_mod, "host_payload_broadcast_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(se_mod, "device_put_equality_check_redundant", lambda *_a, **_k: True)
    monkeypatch.setattr(se_mod.jax, "device_put", _fake_device_put)

    def _mock_sampler(packed_f32, packed_i32, packed_misc_i32, logits, rng_key, token_counts):
        del packed_f32, packed_misc_i32, logits
        seen_packed_i32.append(np.asarray(packed_i32).copy())
        return rng_key, np.zeros((2,), dtype=np.int32), np.ones((2,), dtype=bool), token_counts

    sampler_exec = SimpleNamespace(
        _logits_sharding="replicated",
        get_compiled=lambda **kwargs: _mock_sampler,
        get_top_p_compiled=lambda **kwargs: None,
    )
    runtime = SamplerRuntime.__new__(SamplerRuntime)
    runtime.host_payloads_replicated = True
    runtime.request_seeds = None
    runtime._sampler_executor = sampler_exec
    runtime._sampler_sharding = "replicated"
    runtime._empty_sharding = "replicated"
    runtime.max_num_reqs = 4
    runtime._sampler_vocab_size = 16
    runtime._sampler_min_input_pad = 1
    runtime._sampler_token_counts = None
    runtime._sampler_zero_token_counts = "zero_counts"
    runtime._sampler_penalty_state_ready = False
    runtime._sampler_packed_i32_cpu_by_reqs = {}
    runtime._sampler_packed_f32_cpu_by_reqs = {}
    runtime._sampler_packed_misc_i32_cpu = np.zeros((2,), dtype=np.int32)
    runtime._sampler_prefix_cpu_by_reqs = {}
    runtime._sampler_host_payload_cache = None

    logits = _FakeDeviceArray(np.zeros((2, 16), dtype=np.float32), "replicated")
    base_kwargs = dict(
        sampler_padded_num_reqs=2,
        sampler_num_reqs=2,
        sampler_total_tokens=2,
        logits=logits,
        rng_key="rng",
        gather_positions_cpu=np.array([0, 1], dtype=np.int32),
        sampling_seeds_cpu=np.array([0, 1], dtype=np.int32),
        scatter_positions_cpu=np.array([0, 1], dtype=np.int32),
        compact_window_row_indices_cpu=np.array([0, 1], dtype=np.int32),
        compact_scheduled_cpu=np.array([1, 1], dtype=np.int32),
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

    # Unseeded steady-state decode: seq_lens and req_num_tokens increment every step.
    for step in range(3):
        runtime.sample_tokens(
            2,
            2,
            req_num_tokens_full_cpu=np.array([10 + step, 20 + step], dtype=np.int32),
            compact_seq_lens_cpu=np.array([10 + step, 20 + step], dtype=np.int32),
            **base_kwargs,
        )
    # Step 0 transfers 3 arrays in 1 batched call; steps 1 and 2 perform ZERO H2D transfers!
    assert put_calls == [3]
    np.testing.assert_array_equal(seen_packed_i32[-1][2], [1, 1])
    np.testing.assert_array_equal(seen_packed_i32[-1][6], [1, 1])

    # Prefill chunk where row 0 has seq_lens < req_num_tokens must emit row2=0 < row6=1.
    runtime.sample_tokens(
        2,
        2,
        req_num_tokens_full_cpu=np.array([50, 20], dtype=np.int32),
        compact_seq_lens_cpu=np.array([12, 20], dtype=np.int32),
        **base_kwargs,
    )
    assert seen_packed_i32[-1][2, 0] < seen_packed_i32[-1][6, 0]
    assert seen_packed_i32[-1][2, 1] >= seen_packed_i32[-1][6, 1]

    # Seeded row 0 preserves exact seq_lens/req_num_tokens; unseeded row 1 remains normalized.
    runtime.request_seeds = {0: 123456789}
    runtime.sample_tokens(
        2,
        2,
        req_num_tokens_full_cpu=np.array([42, 99], dtype=np.int32),
        compact_seq_lens_cpu=np.array([42, 99], dtype=np.int32),
        **base_kwargs,
    )
    assert seen_packed_i32[-1][9, 0] == 1 and seen_packed_i32[-1][2, 0] == 42 and seen_packed_i32[-1][6, 0] == 42
    assert seen_packed_i32[-1][9, 1] == 0 and seen_packed_i32[-1][2, 1] == 1 and seen_packed_i32[-1][6, 1] == 1


def test_state_sync_modify_prev_results_and_reorder_decode_first():
    token_ids = np.zeros((3, 8), dtype=np.int32)
    req_states = {
        "r0": SimpleNamespace(req_id="r0", num_prompt_tokens=2, output_token_ids=[0]),
        "r1": SimpleNamespace(req_id="r1", num_prompt_tokens=3, output_token_ids=[0]),
        "r2": SimpleNamespace(req_id="r2", num_prompt_tokens=5, output_token_ids=[]),
    }

    class _Buf:
        def __init__(self):
            self.token_ids = token_ids
            self.req_ids = ["r0", "r1", "r2"]
            self.num_computed_tokens = np.array([0, 4, 5], dtype=np.int32)
            self.num_reqs = 3
            self.req_id_to_index = {"r0": 0, "r1": 1, "r2": 2}
            self.swaps: list[tuple[int, int]] = []

        def swap_states(self, i: int, j: int):
            self.swaps.append((i, j))
            self.req_ids[i], self.req_ids[j] = self.req_ids[j], self.req_ids[i]
            self.num_computed_tokens[i], self.num_computed_tokens[j] = (
                self.num_computed_tokens[j],
                self.num_computed_tokens[i],
            )
            self.req_id_to_index[self.req_ids[i]] = i
            self.req_id_to_index[self.req_ids[j]] = j

    buf = _Buf()
    sync = SequenceStateSync(
        sequence_buffer=buf,
        requests=req_states,
        slot_pool=SimpleNamespace(),
        metadata=SimpleNamespace(),
        executor_manager=SimpleNamespace(),
        max_model_len=8,
        spec_decode_recurrent_candidates=False,
        spec_recurrent_commit_cpu=np.zeros((2, 3), dtype=np.int32),
        pending_spec_recurrent_commit_by_req={},
    )
    pre_results = SimpleNamespace(
        windows=[
            SimpleNamespace(
                sampled_token_ids=np.array([77, 88], dtype=np.int32),
                row_positions=[0, 1],
                valid_mask=[True, False],
            )
        ],
        request_seq_lens=[
            (0, 0, req_states["r0"], 2),
            (1, 1, req_states["r1"], 3),
        ],
    )
    sync.modify_prev_results(pre_results)
    assert token_ids[0, 2] == 77
    assert req_states["r0"].output_token_ids[-1] == 77
    assert token_ids[1, 3] == 0

    sched = SimpleNamespace(num_scheduled_tokens={"r0": 4, "r1": 1, "r2": 1})
    sync.reorder_decode_first(sched)
    assert buf.req_ids == ["r2", "r1", "r0"]
    assert buf.swaps == [(0, 2)]
