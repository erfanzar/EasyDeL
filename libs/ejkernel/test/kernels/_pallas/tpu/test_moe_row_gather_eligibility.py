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

"""Pure-Python shape eligibility, packed-row tile alignment, and registry contracts for TPU MoE row gathers."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import pytest
from ejkernel.kernels._pallas.tpu.moe_row_gather._pallas_impl import (
    INDEX_BLOCK,
    LANES,
    SUBLANES,
    VMEM_BUDGET,
    gather_sum_block_tokens,
    gather_sum_packed_unsupported_reason,
    gather_sum_unsupported_reason,
    gather_unsupported_reason,
    packed_rows,
    quantized_gather_unsupported_reason,
    quantized_packed_rows,
)
from ejkernel.kernels._registry import Backend, Platform, kernel_registry

pytestmark = pytest.mark.cpu_ok

BF16, F32, I8, I32 = jnp.bfloat16, jnp.float32, jnp.int8, jnp.int32


@pytest.mark.parametrize(
    "hidden,expected_sub",
    [
        (128, 8),
        (256, 8),
        (384, 8),
        (1024, 8),
        (1152, 8),
        (1536, 8),
        (2048, 8),
        (2176, 16),
        (2304, 16),
        (2560, 16),
        (3072, 16),
        (3584, 16),
        (4096, 16),
        (4608, 24),
        (5120, 24),
        (6144, 24),
        (8192, 32),
    ],
)
def test_packed_rows_is_tile_aligned_and_preserves_2048_multiples(hidden, expected_sub):
    sub = packed_rows(hidden)
    assert sub == expected_sub
    assert sub % SUBLANES == 0
    assert sub * 2 * LANES >= hidden
    if hidden % (2 * LANES * SUBLANES) == 0:
        assert sub == hidden // (2 * LANES)


@pytest.mark.parametrize(
    "hidden,expected_sub",
    [
        (128, 8),
        (384, 8),
        (512, 8),
        (640, 8),
        (1152, 8),
        (1536, 8),
        (2048, 8),
        (2304, 8),
        (3072, 8),
        (3584, 8),
        (3712, 16),
        (4096, 16),
        (5120, 16),
    ],
)
def test_quantized_packed_rows_covers_codes_and_scale_in_whole_tiles(hidden, expected_sub):
    sub = quantized_packed_rows(hidden)
    assert sub == expected_sub
    assert sub % SUBLANES == 0
    code_rows = -(-hidden // (4 * LANES))
    assert sub >= code_rows + 1


@pytest.mark.parametrize("hidden", [128, 384, 1152, 1536, 2048, 2176, 2304, 2560, 3072, 3584, 4096, 4608])
def test_gather_and_gather_sum_accept_lane_aligned_hidden_sizes(hidden):
    assert gather_unsupported_reason((2048, hidden), BF16, 2048, has_dot=False) is None
    assert gather_unsupported_reason((2048, hidden), BF16, 2048, has_dot=True) is None
    assert gather_sum_unsupported_reason((4096, hidden), BF16, 512, 8, BF16) is None
    assert gather_sum_unsupported_reason((4096, hidden), BF16, 512, 8, F32) is None
    assert quantized_gather_unsupported_reason((2048, hidden), I8, (2048,), F32, 2048) is None


def test_5120_fits_without_dot_and_guards_vmem_with_dot():
    assert gather_unsupported_reason((2048, 5120), BF16, 2048, has_dot=False) is None
    assert gather_sum_unsupported_reason((4096, 5120), BF16, 512, 8, BF16) is None
    assert gather_sum_unsupported_reason((4096, 5120), BF16, 512, 8, F32) is None
    assert quantized_gather_unsupported_reason((2048, 5120), I8, (2048,), F32, 2048) is None
    reason = gather_unsupported_reason((2048, 5120), BF16, 2048, has_dot=True)
    assert reason is not None and "VMEM" in reason, reason


def test_vmem_budget_accounts_for_padded_tile_stride():
    # Confirm padded sub is accounted for in both gather and gather-sum VMEM estimates.
    for hidden in (2304, 3072, 4608):
        sub = packed_rows(hidden)
        need_dot = INDEX_BLOCK * sub * LANES * 4 + INDEX_BLOCK * hidden * 2 * 4
        assert (gather_unsupported_reason((2048, hidden), BF16, 2048, has_dot=True) is None) == (need_dot <= VMEM_BUDGET)
        tb = gather_sum_block_tokens(6)
        need_sum = tb * 6 * sub * LANES * 4 + 2 * tb * hidden * 4
        assert (gather_sum_unsupported_reason((tb * 6, hidden), BF16, tb, 6, F32) is None) == (need_sum <= VMEM_BUDGET)


@pytest.mark.parametrize("bad_hidden", [0, 64, 192, 320, 2368])
def test_non_lane_aligned_hidden_sizes_are_rejected(bad_hidden):
    for reason in (
        gather_unsupported_reason((2048, bad_hidden), BF16, 2048),
        gather_sum_unsupported_reason((4096, bad_hidden), BF16, 512, 8, BF16),
        quantized_gather_unsupported_reason((2048, bad_hidden), I8, (2048,), F32, 2048),
    ):
        assert reason is not None and "hidden size" in reason, reason


def test_unpadded_packed_gather_sum_still_requires_2048_multiples():
    for ok_hidden in (2048, 4096):
        packed_shape = (4096 * ok_hidden // 256, LANES)
        assert gather_sum_packed_unsupported_reason(packed_shape, I32, ok_hidden, ok_hidden, 512, 8, F32) is None
    for non_2048 in (0, 1536, 2304, 3072):
        packed_shape = (4096 * max(non_2048, 256) // 256, LANES)
        reason = gather_sum_packed_unsupported_reason(packed_shape, I32, non_2048, max(non_2048, 256), 512, 8, F32)
        assert reason is not None and "hidden size" in reason, reason


def test_registry_entries_validate_signatures():
    for name in ("moe_row_gather", "moe_row_gather_sum", "moe_row_gather_quantized", "moe_row_gather_sum_packed"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert kernel_registry.validate_signatures(name)
        assert kernel_registry.get(name, platform=Platform.PALLAS, backend=Backend.TPU) is not None
        assert kernel_registry.get(name, platform=Platform.XLA, backend=Backend.ANY) is not None
        assert kernel_registry.get(name, backend=Backend.TPU) is kernel_registry.get(
            name, platform=Platform.PALLAS, backend=Backend.TPU
        )
