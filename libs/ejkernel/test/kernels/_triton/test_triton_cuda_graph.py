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

"""GPU tests verifying CUDA-Graph-compatible ``ejk_triton_launch_ffi`` execution."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import triton
import triton.language as tl
from ejkernel.callib import cdiv, triton_call
from ejkernel.callib._triton_ffi import TRITON_FFI_TARGET_NAME
from ejkernel.kernels._triton.grouped_matmul import grouped_matmul as triton_grouped_matmul
from ejkernel.kernels._xla.grouped_matmul import grouped_matmul as xla_grouped_matmul


@triton.jit
def _scaled_add_scatter_kernel(
    x_ptr,
    scale,
    y_ptr,
    n_elem,
    out_ptr,
    zero_acc_ptr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    val = x * scale + y
    tl.store(out_ptr + offs, val, mask=mask)
    tl.atomic_add(zero_acc_ptr, tl.sum(val, axis=0))


def test_triton_call_lowers_to_cmd_buffer_ffi_and_matches_reference():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU backend")

    n = 1024
    x = jnp.linspace(-1.0, 1.0, n, dtype=jnp.float32)
    y = jnp.linspace(0.5, 2.0, n, dtype=jnp.float32)

    @jax.jit
    def _fn(a, b):
        return triton_call(
            a,
            1.75,
            b,
            n,
            kernel=_scaled_add_scatter_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((n,), jnp.float32),
                jax.ShapeDtypeStruct((1,), jnp.float32),
            ),
            grid=(cdiv(n, 128),),
            zeroed_outputs=(1,),
            BLOCK=128,
        )

    lowered_ir = _fn.lower(x, y).as_text()
    assert TRITON_FFI_TARGET_NAME in lowered_ir

    out, acc = _fn(x, y)
    jax.block_until_ready((out, acc))
    ref_out = x * 1.75 + y
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(acc), np.asarray([jnp.sum(ref_out)]), rtol=1e-4, atol=1e-4)

    # Re-run to verify steady-state cached execution and repeated zeroed_outputs clearing.
    out2, acc2 = _fn(x * 2.0, y)
    jax.block_until_ready((out2, acc2))
    ref_out2 = x * 3.5 + y
    np.testing.assert_allclose(np.asarray(out2), np.asarray(ref_out2), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(acc2), np.asarray([jnp.sum(ref_out2)]), rtol=1e-4, atol=1e-4)


def test_triton_grouped_matmul_decode_uses_cmd_buffer_ffi():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU backend")

    key = jax.random.PRNGKey(77)
    k1, k2 = jax.random.split(key, 2)
    m, k, n, num_groups = 64, 256, 256, 16
    lhs = (jax.random.normal(k1, (m, k), dtype=jnp.float32) * 0.1).astype(jnp.bfloat16)
    rhs = (jax.random.normal(k2, (num_groups, k, n), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    gs = jnp.asarray([4] * num_groups, dtype=jnp.int32)

    @jax.jit
    def _run(a, b, g):
        return triton_grouped_matmul(a, b, g, preferred_element_type=jnp.bfloat16, tiling=None)

    lowered_ir = _run.lower(lhs, rhs, gs).as_text()
    assert TRITON_FFI_TARGET_NAME in lowered_ir

    got = _run(lhs, rhs, gs)
    ref = xla_grouped_matmul(lhs, rhs, gs, preferred_element_type=jnp.bfloat16)
    jax.block_until_ready((got, ref))
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )


@triton.jit
def _inplace_scale_add_kernel(
    acc_ptr,
    delta_ptr,
    alpha,
    n_elem,
    out_ptr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    cur = tl.load(acc_ptr + offs, mask=mask, other=0.0)
    delta = tl.load(delta_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, cur + alpha * delta, mask=mask)


def test_triton_cmd_buffer_ffi_input_output_aliases():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU backend")

    n = 1024
    acc = jnp.linspace(1.0, 2.0, n, dtype=jnp.float32)
    delta = jnp.linspace(-0.5, 0.5, n, dtype=jnp.float32)

    @jax.jit
    def _step(a, d):
        return triton_call(
            a,
            d,
            0.25,
            n,
            kernel=_inplace_scale_add_kernel,
            out_shape=jax.ShapeDtypeStruct((n,), jnp.float32),
            grid=(cdiv(n, 128),),
            input_output_aliases={0: 0},
            BLOCK=128,
        )

    lowered_ir = _step.lower(acc, delta).as_text()
    assert TRITON_FFI_TARGET_NAME in lowered_ir

    got = _step(acc, delta)
    jax.block_until_ready(got)
    np.testing.assert_allclose(np.asarray(got), np.asarray(acc + 0.25 * delta), rtol=1e-5, atol=1e-5)


def test_triton_cmd_buffer_ffi_multigpu_shard_map():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU backend")
    gpus = jax.devices("gpu")
    if len(gpus) < 2:
        pytest.skip("Requires >= 2 CUDA GPUs for concurrent shard_map test")

    mesh = jax.sharding.Mesh(np.array(gpus), ("data",))
    pspec = jax.sharding.PartitionSpec("data")
    per_dev = 512
    total = per_dev * len(gpus)
    x = jnp.linspace(-1.0, 1.0, total, dtype=jnp.float32)
    y = jnp.linspace(0.5, 1.5, total, dtype=jnp.float32)

    @jax.jit
    def _sharded(a, b):
        def _local(la, lb):
            out, acc = triton_call(
                la,
                1.5,
                lb,
                per_dev,
                kernel=_scaled_add_scatter_kernel,
                out_shape=(
                    jax.ShapeDtypeStruct((per_dev,), jnp.float32),
                    jax.ShapeDtypeStruct((1,), jnp.float32),
                ),
                grid=(cdiv(per_dev, 128),),
                zeroed_outputs=(1,),
                BLOCK=128,
            )
            return out, jax.lax.psum(acc, "data")

        return jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(pspec, pspec),
            out_specs=(pspec, jax.sharding.PartitionSpec()),
        )(a, b)

    lowered_ir = _sharded.lower(x, y).as_text()
    assert TRITON_FFI_TARGET_NAME in lowered_ir

    for _ in range(3):
        out, total_acc = _sharded(x, y)
        jax.block_until_ready((out, total_acc))
        ref_out = x * 1.5 + y
        np.testing.assert_allclose(np.asarray(out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(total_acc), np.asarray([jnp.sum(ref_out)]), rtol=1e-4, atol=1e-4)
