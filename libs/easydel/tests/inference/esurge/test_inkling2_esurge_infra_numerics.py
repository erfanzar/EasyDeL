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

"""Accelerator tests for eSurge unpadded-vocab + fp32-softcapped AOT sampling."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from easydel.inference.esurge.runners.executors.sampler_executor import SamplerExecutor
from jax.sharding import SingleDeviceSharding


def test_sampler_executor_aot_unpadded_vocab_and_fp32_logits_on_accelerator():
    """AOT ``SamplerExecutor`` accepts unpadded fp32 softcapped logits from a bf16 model."""
    device = jax.devices()[0]
    sharding = SingleDeviceSharding(device)

    unpadded_vocab = 250
    padded_vocab = 256
    padded_num_reqs = 4

    cfg = SimpleNamespace(
        vocab_size=padded_vocab,
        unpadded_vocab_size=unpadded_vocab,
        get_text_config=lambda: cfg,
    )

    def _fp32_softcap(logits):
        return jnp.tanh(logits.astype(jnp.float32) / 30.0) * 30.0

    model = SimpleNamespace(
        config=cfg,
        dtype=jnp.bfloat16,
        get_lm_logit_postprocess=lambda: _fp32_softcap,
    )
    executor = SamplerExecutor(
        model=model,
        max_model_len=64,
        empty_sharding=sharding,
        use_aot_forward=True,
    )
    rng_key = jax.device_put(jax.random.PRNGKey(0), sharding)
    inputs = SimpleNamespace(
        rng_key=rng_key,
        req_num_tokens_full=jnp.full((padded_num_reqs,), 16, dtype=jnp.int32, device=sharding),
    )
    executor.compile(
        num_tokens=padded_num_reqs,
        padded_num_reqs=padded_num_reqs,
        inputs=inputs,
        metadata=None,
        greedy=True,
    )
    compiled = executor.get_compiled(num_tokens=padded_num_reqs, padded_num_reqs=padded_num_reqs, greedy=True)

    raw_logits = np.zeros((padded_num_reqs, unpadded_vocab), dtype=np.float32)
    expected_tokens = [7, 42, 199, 249]
    for row, tok in enumerate(expected_tokens):
        raw_logits[row, tok] = 12.0
    logits_fp32 = _fp32_softcap(jnp.asarray(raw_logits, dtype=jnp.bfloat16, device=sharding))
    assert logits_fp32.dtype == jnp.float32
    assert logits_fp32.shape == (padded_num_reqs, unpadded_vocab)

    packed_f32 = jnp.ones((6, padded_num_reqs), dtype=jnp.float32, device=sharding)
    packed_i32 = jnp.zeros((10, padded_num_reqs), dtype=jnp.int32, device=sharding)
    # Row 1: scheduled = 1, row 2: seq_lens = 1, row 4: active_mask = 1, row 6: req_num_tokens = 1
    packed_i32 = packed_i32.at[1].set(1).at[2].set(1).at[4].set(1).at[6].set(1)
    packed_misc_i32 = jnp.array([padded_num_reqs, padded_num_reqs], dtype=jnp.int32, device=sharding)
    token_counts = jnp.zeros((padded_num_reqs, unpadded_vocab), dtype=jnp.uint32, device=sharding)

    _next_key, sampled_tokens, _valid_mask, _counts = compiled(
        packed_f32,
        packed_i32,
        packed_misc_i32,
        logits_fp32,
        rng_key,
        token_counts,
    )
    np.testing.assert_array_equal(np.asarray(sampled_tokens), np.asarray(expected_tokens, dtype=np.int32))
