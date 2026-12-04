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

"""Accelerator parity tests for packed ``ragged_causal_conv1d`` + ``recurrent_state_indices`` slot pooling.

Verifies numerical parity between packed multi-request eSurge execution (with sparse
permuted ``recurrent_state_indices``, non-monotone trailing ``query_start_loc``,
multi-step prefill + decode continuation across row swaps, and both
``use_conv_bias=True`` and ``use_conv_bias=False``) and independent sequential
single-request execution across all 5 Mamba/SSM architectures:

- ``NemotronHForCausalLM`` / ``NemotronHMamba2Mixer``
- ``FalconH1ForCausalLM`` / ``FalconH1Mixer``
- ``FalconMambaForCausalLM`` / ``FalconMambaMixer``
- ``MambaForCausalLM`` / ``MambaMixer``
- ``Mamba2ForCausalLM`` / ``Mamba2Mixer``

Runs on accelerator hardware (TPU / GPU) only — intentionally NOT marked ``cpu_ok``.
"""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.caching import HybridCache, RecurrentCacheView
from easydel.inference.esurge.runners.slot_contract import resolve_recurrent_slot_contract


def _packed_meta(
    qsl: list[int],
    num_seqs: int,
    slot_indices: list[int] | None = None,
    *,
    request_distribution: list[int] | None = None,
):
    return types.SimpleNamespace(
        query_start_loc=jnp.asarray(qsl, dtype=jnp.int32),
        num_seqs=jnp.asarray([num_seqs], dtype=jnp.int32),
        request_distribution=(
            jnp.asarray(request_distribution, dtype=jnp.int32) if request_distribution is not None else None
        ),
        recurrent_state_indices=(jnp.asarray(slot_indices, dtype=jnp.int32) if slot_indices is not None else None),
    )


def _build_small_model(family: str, *, use_conv_bias: bool):
    if family == "nemotron_h":
        from easydel.modules.nemotron_h import NemotronHConfig, NemotronHForCausalLM

        cfg = NemotronHConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            hybrid_override_pattern="M-*-",
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            mamba_num_heads=4,
            mamba_head_dim=16,
            n_groups=2,
            ssm_state_size=8,
            conv_kernel=4,
            chunk_size=8,
            use_conv_bias=use_conv_bias,
            mamba_hidden_act="silu",
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        cls = NemotronHForCausalLM
    elif family == "falcon_h1":
        from easydel.modules.falcon_h1 import FalconH1Config, FalconH1ForCausalLM

        cfg = FalconH1Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            mamba_n_heads=4,
            mamba_d_head=16,
            mamba_n_groups=2,
            mamba_d_state=8,
            mamba_d_conv=4,
            mamba_d_ssm=64,
            mamba_chunk_size=8,
            mamba_conv_bias=use_conv_bias,
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        cls = FalconH1ForCausalLM
    elif family == "falcon_mamba":
        from easydel.modules.falcon_mamba import FalconMambaConfig, FalconMambaForCausalLM

        cfg = FalconMambaConfig(
            vocab_size=64,
            hidden_size=32,
            expand=2,
            num_hidden_layers=2,
            state_size=8,
            conv_kernel=4,
            time_step_rank=8,
            use_conv_bias=use_conv_bias,
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        cls = FalconMambaForCausalLM
    elif family == "mamba":
        from easydel.modules.mamba import MambaConfig, MambaForCausalLM

        cfg = MambaConfig(
            vocab_size=64,
            hidden_size=32,
            expand=2,
            num_hidden_layers=2,
            state_size=8,
            conv_kernel=4,
            time_step_rank=8,
            use_conv_bias=use_conv_bias,
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        cls = MambaForCausalLM
    elif family == "mamba2":
        from easydel.modules.mamba2 import Mamba2Config, Mamba2ForCausalLM

        cfg = Mamba2Config(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_heads=4,
            head_dim=16,
            expand=2,
            n_groups=2,
            state_size=8,
            conv_kernel=4,
            chunk_size=8,
            use_conv_bias=use_conv_bias,
            sharding_axis_dims=(1, 1, 1, 1, 1, 1),
        )
        cls = Mamba2ForCausalLM
    else:
        raise ValueError(f"Unknown family: {family}")

    with cfg.mesh:
        model = cls(
            config=cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(17),
        )
        model.eval()
    return cfg, model


def _first_mixer_and_view(family: str, model, cache):
    if family == "nemotron_h":
        mixer = model.model.layers[0].mixer
        view = cache.views[0]
    elif family == "falcon_h1":
        mixer = model.model.layers[0].mamba
        view = cache.views[0].recurrent
    elif family in ("falcon_mamba", "mamba", "mamba2"):
        mixer = model.backbone.layers[0].mixer
        view = cache.views[0]
    else:
        raise ValueError(f"Unknown family: {family}")
    return mixer, view


def _run_mixer(family: str, mixer, hidden_states, view, cache_metadata):
    if family in ("nemotron_h", "falcon_h1"):
        return mixer(hidden_states, mask_info=None, cache_view=view, cache_metadata=cache_metadata)
    if family == "mamba":
        return mixer(hidden_states, cache=view, cache_metadata=cache_metadata)
    return mixer(hidden_states, cache_params=view, cache_metadata=cache_metadata)


@pytest.mark.parametrize("family", ["nemotron_h", "falcon_h1", "falcon_mamba", "mamba", "mamba2"])
@pytest.mark.parametrize("use_conv_bias", [True, False])
def test_packed_mixer_slot_gather_scatter_parity(family: str, use_conv_bias: bool) -> None:
    """Packed mixer with permuted ``recurrent_state_indices`` + row swap matches uncached sequential runs."""
    cfg, model = _build_small_model(family, use_conv_bias=use_conv_bias)
    pool_size = 6

    with cfg.mesh:
        cache = model.init_operations_cache(batch_size=pool_size, max_length=32, dtype=jnp.float32)
        mixer, view = _first_mixer_and_view(family, model, cache)
        assert isinstance(view, RecurrentCacheView)

        # Seed untouched pool slots with distinct sentinels to verify zero clobber.
        rng = np.random.default_rng(101)
        init_conv = jnp.asarray(rng.normal(size=view.conv_state.shape), dtype=view.conv_state.dtype)
        init_ssm = jnp.asarray(rng.normal(size=view.recurrent_state.shape), dtype=view.recurrent_state.dtype)
        # Zero the two active slots (4 and 1) so they start fresh like uncached prompts.
        init_conv = init_conv.at[jnp.asarray([4, 1])].set(0.0)
        init_ssm = init_ssm.at[jnp.asarray([4, 1])].set(0.0)
        # Snapshot host copies before `_run_mixer` because `ragged_causal_conv1d` donates `conv_state`.
        init_conv_ref = np.asarray(init_conv).copy()
        init_ssm_ref = np.asarray(init_ssm).copy()
        view = view.replace(conv_state=init_conv, recurrent_state=init_ssm)

        seq_a = jnp.asarray(rng.normal(size=(1, 7, cfg.hidden_size)), dtype=jnp.float32)
        seq_b = jnp.asarray(rng.normal(size=(1, 5, cfg.hidden_size)), dtype=jnp.float32)

        # Reference uncached sequential outputs.
        ref_a, _ = _run_mixer(family, mixer, seq_a, None, None)
        ref_b, _ = _run_mixer(family, mixer, seq_b, None, None)

        # Step 1 (prefill): req A (5 tokens -> slot 4) + req B (3 tokens -> slot 1) + 4 pad tokens.
        # Non-monotone trailing qsl entry past distribution[2]=2 must be ignored cleanly.
        step1_in = jnp.concatenate(
            [seq_a[:, :5], seq_b[:, :3], jnp.ones((1, 4, cfg.hidden_size), dtype=jnp.float32) * 99.0],
            axis=1,
        )
        meta1 = _packed_meta(
            qsl=[0, 5, 8, 2, 1],
            num_seqs=2,
            slot_indices=[4, 1, -1, -1],
            request_distribution=[0, 2, 2],
        )
        out1, view1 = _run_mixer(family, mixer, step1_in, view, meta1)
        np.testing.assert_allclose(np.asarray(out1[0, :5]), np.asarray(ref_a[0, :5]), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(out1[0, 5:8]), np.asarray(ref_b[0, :3]), atol=1e-4, rtol=1e-4)

        untouched = np.asarray([0, 2, 3, 5])
        np.testing.assert_array_equal(np.asarray(view1.conv_state)[untouched], init_conv_ref[untouched])
        np.testing.assert_array_equal(np.asarray(view1.recurrent_state)[untouched], init_ssm_ref[untouched])

        # Step 2 (row swap + continuation): row 0 = req B remaining 2 tokens (slot 1),
        # row 1 = req A remaining 2 tokens (slot 4), plus 2 pad tokens.
        step2_in = jnp.concatenate(
            [seq_b[:, 3:5], seq_a[:, 5:7], jnp.ones((1, 2, cfg.hidden_size), dtype=jnp.float32) * -42.0],
            axis=1,
        )
        meta2 = _packed_meta(
            qsl=[0, 2, 4, 4],
            num_seqs=2,
            slot_indices=[1, 4, -1],
            request_distribution=[0, 2, 2],
        )
        out2, view2 = _run_mixer(family, mixer, step2_in, view1, meta2)
        np.testing.assert_allclose(np.asarray(out2[0, :2]), np.asarray(ref_b[0, 3:5]), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(out2[0, 2:4]), np.asarray(ref_a[0, 5:7]), atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(np.asarray(view2.conv_state)[untouched], init_conv_ref[untouched])
        np.testing.assert_array_equal(np.asarray(view2.recurrent_state)[untouched], init_ssm_ref[untouched])


@pytest.mark.parametrize("family", ["nemotron_h", "falcon_h1", "mamba", "mamba2", "falcon_mamba"])
def test_esurge_end_to_end_cache_and_slot_contract_resolution(family: str) -> None:
    """``init_operations_cache`` + ``resolve_recurrent_slot_contract`` + packed CausalLM forward parity."""
    from easydel.caching import ParallelHybridCacheView

    cfg, model = _build_small_model(family, use_conv_bias=True)
    pool_size = 4

    with cfg.mesh:
        cache = model.init_operations_cache(batch_size=pool_size, max_length=32, dtype=jnp.float32)
        assert isinstance(cache, HybridCache)
        assert len(cache.views) == cfg.num_hidden_layers

        if family == "nemotron_h":
            assert isinstance(cache.views[0], RecurrentCacheView)
            assert cache.views[0].recurrent_state.dtype == jnp.float32
            assert cache.views[1] is None
            assert cache.views[3] is None
            num_recurrent = 1
        elif family == "falcon_h1":
            for view in cache.views:
                assert isinstance(view, ParallelHybridCacheView)
                assert isinstance(view.recurrent, RecurrentCacheView)
            num_recurrent = cfg.num_hidden_layers
        else:
            for view in cache.views:
                assert isinstance(view, RecurrentCacheView)
            num_recurrent = cfg.num_hidden_layers

        contract = resolve_recurrent_slot_contract(model, num_recurrent_layers=num_recurrent)
        assert contract == "slots"

        if family in ("nemotron_h", "falcon_h1"):
            # Full CausalLM packed forward requires paged attention views; mixer-level parity is tested above.
            return

        rng = np.random.default_rng(7)
        tok_a = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(1, 5)), dtype=jnp.int32)
        tok_b = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(1, 4)), dtype=jnp.int32)

        ref_a = model(input_ids=tok_a).logits
        ref_b = model(input_ids=tok_b).logits

        packed_1 = jnp.concatenate([tok_a[:, :3], tok_b[:, :2], jnp.zeros((1, 3), dtype=jnp.int32)], axis=1)
        meta_1 = _packed_meta(qsl=[0, 3, 5, 5], num_seqs=2, slot_indices=[3, 1, -1])
        out_1 = model(input_ids=packed_1, past_key_values=cache, cache_metadata=meta_1)
        assert out_1.past_key_values is not None
        np.testing.assert_allclose(np.asarray(out_1.logits[0, :3]), np.asarray(ref_a[0, :3]), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(out_1.logits[0, 3:5]), np.asarray(ref_b[0, :2]), atol=1e-4, rtol=1e-4)

        packed_2 = jnp.concatenate([tok_b[:, 2:4], tok_a[:, 3:5], jnp.zeros((1, 2), dtype=jnp.int32)], axis=1)
        meta_2 = _packed_meta(qsl=[0, 2, 4, 4], num_seqs=2, slot_indices=[1, 3, -1])
        out_2 = model(input_ids=packed_2, past_key_values=out_1.past_key_values, cache_metadata=meta_2)
        np.testing.assert_allclose(np.asarray(out_2.logits[0, :2]), np.asarray(ref_b[0, 2:4]), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(out_2.logits[0, 2:4]), np.asarray(ref_a[0, 3:5]), atol=1e-4, rtol=1e-4)
