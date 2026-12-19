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

"""SSM2 (Mamba2-style) Selective State Space operation for EasyDeL."""

import jax
import jax.numpy as jnp
from eformer.pytree import auto_pytree
from ejkernel.modules import state_space_v2  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jaxtyping import Array, Float

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from ._recurrent_common import (
    RecurrentOperationBase,
    force_native_runtime,
    segment_valid_and_reset,
    zero_or_cast_state,
)


def _single_step_ssm2_fwd(
    x: Float[Array, "batch num_heads head_dim"],
    A: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "batch n_groups ssm_state_size"],
    C: Float[Array, "batch n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "batch num_heads"],
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"],
    n_groups: int = 1,
) -> tuple[Float[Array, "batch num_heads head_dim"], Float[Array, "batch num_heads head_dim ssm_state_size"]]:
    """Single-step SSM2 (Mamba2) forward pass."""
    heads_per_group = x.shape[1] // n_groups
    dA = jnp.exp(dt[:, :, None, None] * A[None, :, None, None])
    B_exp = jnp.repeat(B, heads_per_group, axis=1)
    C_exp = jnp.repeat(C, heads_per_group, axis=1)
    dBx = x[:, :, :, None] * (dt[:, :, None, None] * B_exp[:, :, None, :])
    ssm_state_new = dA * ssm_state + dBx
    y = jnp.sum(C_exp[:, :, None, :] * ssm_state_new, axis=-1) + D[None, :, None] * x
    return y, ssm_state_new


def _scan_ssm2_fwd(
    x: Array,
    A_real: Array,
    B: Array,
    C: Array,
    D: Array,
    dt: Array,
    *,
    valid: Array,
    reset: Array | None = None,
    ssm_state: Array | None = None,
    n_groups: int = 1,
) -> tuple[Array, Array]:
    """Scan SSM2 over ``axis=1`` with validity masking and optional segment resets."""
    state0 = zero_or_cast_state(ssm_state, (x.shape[0], x.shape[2], x.shape[3], B.shape[-1]))
    seq_inputs = (x, B, C, dt, valid) if reset is None else (x, B, C, dt, valid, reset)

    def step(state, values):
        if reset is None:
            x_t, b_t, c_t, dt_t, is_valid = values
        else:
            x_t, b_t, c_t, dt_t, is_valid, is_reset = values
            state = jnp.where(is_reset[:, None, None, None], jnp.zeros_like(state), state)
        y_t, next_state = _single_step_ssm2_fwd(x_t, A_real, b_t, c_t, D, dt_t, state, n_groups)
        return (
            jnp.where(is_valid[:, None, None, None], next_state, state),
            jnp.where(is_valid[:, None, None], y_t, jnp.zeros_like(y_t)),
        )

    final_state, outputs = jax.lax.scan(step, state0, tuple(v.swapaxes(0, 1) for v in seq_inputs))
    return outputs.swapaxes(0, 1), final_state


def packed_ssm2_fwd(
    x: Float[Array, "slots width num_heads head_dim"],
    A_real: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "slots width n_groups ssm_state_size"],
    C: Float[Array, "slots width n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "slots width num_heads"],
    valid: Array,
    ssm_state: Float[Array, "slots num_heads head_dim ssm_state_size"],
    n_groups: int = 1,
) -> tuple[Float[Array, "slots width num_heads head_dim"], Float[Array, "slots num_heads head_dim ssm_state_size"]]:
    """Run SSM2 over slot-major packed grids, leaving padding states unchanged."""
    return _scan_ssm2_fwd(x, A_real, B, C, D, dt, valid=valid, ssm_state=ssm_state, n_groups=n_groups)


_packed_ssm2_fwd = packed_ssm2_fwd


def _segmented_ssm2_fwd(
    x: Float[Array, "batch seq_len num_heads head_dim"],
    A_real: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "batch seq_len n_groups ssm_state_size"],
    C: Float[Array, "batch seq_len n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "batch seq_len num_heads"],
    segment_ids: Array,
    *,
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None,
    n_groups: int = 1,
) -> tuple[Float[Array, "batch seq_len num_heads head_dim"], Float[Array, "batch num_heads head_dim ssm_state_size"]]:
    """Continue the first document's state, resetting only subsequent packed runs."""
    valid, reset = segment_valid_and_reset(segment_ids, x.shape[1])
    return _scan_ssm2_fwd(x, A_real, B, C, D, dt, valid=valid, reset=reset, ssm_state=ssm_state, n_groups=n_groups)


@auto_pytree
class SSM2Output(AttentionOutput):
    """Output container for SSM2 operation."""

    conv_state: Float[Array, "batch conv_dim d_conv"] | None = None
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None


@OperationRegistry.register
class SSM2Op(RecurrentOperationBase):
    """SSM2 (Mamba2-style) selective state space operation."""

    impl_name = ("ssm2", "mamba2")
    requirements_name = "ssm2"

    @jax.named_scope("easydel-ssm2-ejkernel")
    def forward_native(
        self,
        x: Float[Array, "batch seq_len num_heads head_dim"],
        A: Float[Array, "num_heads"],  # noqa: F821
        B: Float[Array, "batch seq_len n_groups ssm_state_size"],
        C: Float[Array, "batch seq_len n_groups ssm_state_size"],
        D: Float[Array, "num_heads"],  # noqa: F821
        dt: Float[Array, "batch seq_len num_heads"],
        gate: Float[Array, "batch seq_len intermediate_size"] | None = None,
        conv_state: Float[Array, "batch conv_dim d_conv"] | None = None,
        ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None,
        segment_ids: Array | None = None,
        n_groups: int = 1,
        use_gated_rmsnorm: bool = False,
        rmsnorm_eps: float = 1e-5,
        precision: lax.Precision | None = None,
        **kwargs,
    ) -> SSM2Output:
        """Forward pass for SSM2 operation using eJKernel."""
        dtype = x.dtype
        A_real = -jnp.exp(A.astype(jnp.float32))

        if segment_ids is not None:
            y, new_ssm_state = _segmented_ssm2_fwd(
                x, A_real, B, C, D, dt, segment_ids, ssm_state=ssm_state, n_groups=n_groups
            )
            if gate is not None:
                flat_y = y.reshape(*y.shape[:2], -1)
                if use_gated_rmsnorm:
                    flat_f32 = flat_y.astype(jnp.float32)
                    flat_y = flat_f32 * lax.rsqrt(jnp.mean(jnp.square(flat_f32), axis=-1, keepdims=True) + rmsnorm_eps)
                y = (flat_y * jax.nn.silu(gate.reshape(flat_y.shape))).reshape(y.shape)
            new_conv_state = conv_state
        else:
            y, new_ssm_state, new_conv_state = state_space_v2(
                x,
                A_real,
                B,
                C,
                D,
                dt,
                gate=gate,
                initial_state=ssm_state,
                conv_state=conv_state,
                n_groups=n_groups,
                act_fn=jax.nn.silu if gate is not None else None,
                use_gated_rmsnorm=use_gated_rmsnorm,
                rmsnorm_eps=rmsnorm_eps,
                precision=precision,
                platform="xla" if force_native_runtime() else None,
            )
        return SSM2Output(
            attention_outputs=y.astype(dtype),
            attention_weights=None,
            conv_state=new_conv_state,
            ssm_state=new_ssm_state.astype(dtype),
        )
