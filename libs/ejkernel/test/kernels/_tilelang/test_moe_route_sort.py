# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Stable routing parity, including the sentinel in a second bucket group."""

import re

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._tilelang._chunked_delta_sm100 import is_sm100_gpu

from ._helpers import _SEED, _tl, _xla

pytestmark = pytest.mark.skipif(not is_sm100_gpu(), reason="requires Blackwell SM100/103")


@pytest.mark.parametrize(
    "experts,pairs", [(512, 40960), (512, 655360), (512, 1212417), (511, 3137), (256, 524288), (128, 786432), (64, 77)]
)
def test_stable_expert_sort_and_inverse(experts, pairs):
    # Include repeated keys, empty experts, both sentinel directions, a partial
    # last CTA, and a case requiring two consecutive 2048-key chunks per CTA.
    keys = jax.random.randint(jax.random.key(_SEED), (pairs,), -1, experts + 1)
    keys = jnp.where(keys == 1, experts - 1, keys)
    native, reference = _tl("moe_route_sort"), _xla("moe_route_sort")
    compiled = jax.jit(lambda x: native(x, experts)).lower(keys).compile()
    calls = re.findall(r'custom_call_target="ejkernel_tilelang_tvm_ffi_[^"]+"', compiled.as_text())
    assert len(calls) == 3
    expected = jax.jit(lambda x: reference(x, experts))(keys)
    for actual, wanted in zip(compiled(keys), expected, strict=True):
        assert actual.dtype == wanted.dtype == jnp.int32
        assert bool(jnp.array_equal(actual, wanted))
