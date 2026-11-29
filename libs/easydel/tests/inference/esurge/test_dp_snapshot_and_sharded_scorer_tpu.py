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

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.caching.hybrid import HybridCache
from easydel.caching.recurrent import RecurrentCacheView
from easydel.inference.esurge.runners.execution_manager import ExecutionManager
from easydel.inference.esurge.runners.spec.sampling import (
    build_sharded_score_sampled_tokens,
    score_sampled_tokens,
)
from jax.sharding import Mesh, NamedSharding, PartitionSpec


@pytest.mark.parametrize("num_logprobs", [0, 3])
@pytest.mark.parametrize("has_greedy", [False, True])
def test_sharded_score_sampled_tokens_matches_reference(num_logprobs: int, has_greedy: bool):
    """Row-sharded shard_map scorer must match unsharded score_sampled_tokens across mesh devices."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Requires >= 2 accelerator devices")
    mesh_devices = np.array(devices[: min(4, len(devices))]).reshape(2, -1)
    mesh = Mesh(mesh_devices, ("dp", "tp"))
    n_rows = int(mesh.size) * 4
    vocab = 128

    rng = np.random.default_rng(17 + num_logprobs * 10 + int(has_greedy))
    logits_np = rng.standard_normal((n_rows, vocab)).astype(np.float32)
    logits_bf16 = jnp.asarray(logits_np, dtype=jnp.bfloat16)
    tokens_np = rng.integers(0, vocab, size=(n_rows,), dtype=np.int32)
    temp_np = np.full((n_rows,), 0.85, dtype=np.float32)
    if has_greedy:
        temp_np[::3] = 0.0
    top_p_np = np.ones((n_rows,), dtype=np.float32)
    top_k_np = np.zeros((n_rows,), dtype=np.int32)
    min_p_np = np.zeros((n_rows,), dtype=np.float32)
    freq_np = np.zeros((n_rows,), dtype=np.float32)
    pres_np = np.zeros((n_rows,), dtype=np.float32)
    rep_np = np.ones((n_rows,), dtype=np.float32)
    hist_np = np.zeros((n_rows, 1), dtype=np.int32)
    seq_lens_np = np.zeros((n_rows,), dtype=np.int32)

    replicated = NamedSharding(mesh, PartitionSpec())
    row_sharding = NamedSharding(mesh, PartitionSpec(("dp", "tp")))
    args = tuple(
        jax.device_put(x, replicated)
        for x in (
            logits_bf16,
            tokens_np,
            hist_np,
            seq_lens_np,
            temp_np,
            top_p_np,
            top_k_np,
            min_p_np,
            freq_np,
            pres_np,
            rep_np,
        )
    )

    ref_ids, ref_scores, ref_ranks = score_sampled_tokens(
        *args,
        num_logprobs=num_logprobs,
        apply_penalties=False,
        apply_topk=False,
        apply_topp=False,
        apply_minp=False,
    )
    sharded_fn = build_sharded_score_sampled_tokens(
        row_sharding,
        num_logprobs=num_logprobs,
        apply_penalties=False,
        apply_topk=False,
        apply_topp=False,
        apply_minp=False,
    )
    got_ids, got_scores, got_ranks = sharded_fn(*args)

    np.testing.assert_array_equal(np.asarray(got_ids), np.asarray(ref_ids))
    np.testing.assert_allclose(np.asarray(got_scores), np.asarray(ref_scores), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(got_ranks), np.asarray(ref_ranks))


def test_dp_sharded_recurrent_snapshot_save_and_restore_preserves_values_and_shardings():
    """Rank-local shard_map DP snapshot save/restore preserves exact per-rank recurrent state and shardings."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Requires >= 2 accelerator devices")
    dp = 2
    tp = len(devices) // dp
    mesh = Mesh(np.array(devices[: dp * tp]).reshape(dp, tp), ("dp", "tp"))

    rows_per_rank = 4
    slots_per_rank = 6
    n_rows = dp * rows_per_rank
    n_slots = dp * slots_per_rank

    conv_sh = NamedSharding(mesh, PartitionSpec("dp", "tp", None))
    rec_sh = NamedSharding(mesh, PartitionSpec("dp", "tp", None, None))
    pos_sh = NamedSharding(mesh, PartitionSpec("dp"))

    rng = np.random.default_rng(42)
    conv_init = rng.standard_normal((n_rows, tp * 2, 4)).astype(np.float32)
    rec_init = rng.standard_normal((n_rows, tp * 2, 8, 8)).astype(np.float32)
    pos_init = np.arange(100, 100 + n_rows, dtype=np.int32)

    view = RecurrentCacheView(
        conv_state=jax.device_put(conv_init, conv_sh),
        recurrent_state=jax.device_put(rec_init, rec_sh),
        positions=jax.device_put(pos_init, pos_sh),
        metadata=None,
        layer_index=0,
    )
    mgr = ExecutionManager.__new__(ExecutionManager)
    mgr.kv_pages = HybridCache(views=[view])
    mgr.max_num_reqs = n_rows
    mgr.host_payloads_replicated = True
    mgr.speculative_recurrent_state_tokens = 0
    mgr.recurrent_snapshot_slots = n_slots

    mgr._warm_recurrent_slot_programs()

    # Save rank 0 rows (1, 3) -> slots (2, 5) and rank 1 rows (5, 7) -> slots (7, 11).
    save_rows = [1, 3, 5, 7]
    save_slots = [2, 5, 7, 11]
    mgr.save_recurrent_snapshots(save_rows, save_slots)

    # Zero the saved live rows.
    mgr.clear_recurrent_slots(save_rows)
    for r in save_rows:
        np.testing.assert_array_equal(np.asarray(mgr.kv_pages.views[0].conv_state[r]), 0.0)
        np.testing.assert_array_equal(np.asarray(mgr.kv_pages.views[0].recurrent_state[r]), 0.0)

    # Restore rank 0 slot 2 -> row 0 (different row, same rank!) and rank 1 slot 11 -> row 4.
    mgr.restore_recurrent_snapshots([0, 3, 4, 7], [2, 5, 11, 7])
    out_view = mgr.kv_pages.views[0]
    assert out_view.conv_state.sharding == conv_sh
    assert out_view.recurrent_state.sharding == rec_sh
    assert out_view.positions.sharding == pos_sh

    for dst, src in ((0, 1), (3, 3), (4, 7), (7, 5)):
        np.testing.assert_array_equal(np.asarray(out_view.conv_state[dst]), conv_init[src])
        np.testing.assert_array_equal(np.asarray(out_view.recurrent_state[dst]), rec_init[src])
        np.testing.assert_array_equal(np.asarray(out_view.positions[dst]), pos_init[src])
