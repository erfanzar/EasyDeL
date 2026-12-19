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

from easydel.caching import RecurrentCacheView
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField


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

    def step(state, values):
        x_t, b_t, c_t, dt_t, is_valid = values
        y, updated = _single_step_ssm2_fwd(x_t, A_real, b_t, c_t, D, dt_t, state, n_groups)
        return jnp.where(is_valid[:, None, None, None], updated, state), jnp.where(
            is_valid[:, None, None], y, jnp.zeros_like(y)
        )

    final_state, outputs = jax.lax.scan(
        step, ssm_state.astype(jnp.float32), tuple(v.swapaxes(0, 1) for v in (x, B, C, dt, valid))
    )
    return outputs.swapaxes(0, 1), final_state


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
    batch_size, seq_len, num_heads, head_dim = x.shape
    segment_ids = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
    state0 = (
        jnp.zeros((batch_size, num_heads, head_dim, B.shape[-1]), dtype=jnp.float32)
        if ssm_state is None
        else ssm_state.astype(jnp.float32)
    )

    def _step(carry, step_inputs):
        state, prev_segment, seen = carry
        x_t, b_t, c_t, dt_t, segment_t = step_inputs
        valid = segment_t >= 0
        state = jnp.where(
            (valid & seen & (segment_t != prev_segment))[:, None, None, None], jnp.zeros_like(state), state
        )
        y_t, next_state = _single_step_ssm2_fwd(
            x=x_t, A=A_real, B=b_t, C=c_t, D=D, dt=dt_t, ssm_state=state, n_groups=n_groups
        )
        y_t = jnp.where(valid[:, None, None], y_t, jnp.zeros_like(y_t))
        next_state = jnp.where(valid[:, None, None, None], next_state, state)
        return (next_state, jnp.where(valid, segment_t, -1), seen | valid), y_t

    (final_state, _, _), outputs = jax.lax.scan(
        _step,
        (state0, jnp.full((batch_size,), -1, dtype=segment_ids.dtype), jnp.zeros((batch_size,), dtype=jnp.bool_)),
        tuple(v.swapaxes(0, 1) for v in (x, B, C, dt, segment_ids)),
    )
    return outputs.swapaxes(0, 1), final_state


@auto_pytree
class SSM2Output(AttentionOutput):
    """Output container for SSM2 operation."""

    conv_state: Float[Array, "batch conv_dim d_conv"] | None = None
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None


@OperationRegistry.register
class SSM2Op(OperationImpl):
    """SSM2 (Mamba2-style) selective state space operation."""

    impl_name = ("ssm2", "mamba2")
    requirements_name = "ssm2"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = RecurrentCacheView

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
                x=x,
                A_real=A_real,
                B=B,
                C=C,
                D=D,
                dt=dt,
                segment_ids=segment_ids,
                ssm_state=ssm_state,
                n_groups=n_groups,
            )
            if gate is not None:
                flat_y = y.reshape(*y.shape[:2], -1)
                if use_gated_rmsnorm:
                    variance = jnp.mean(jnp.square(flat_y.astype(jnp.float32)), axis=-1, keepdims=True)
                    flat_y = flat_y.astype(jnp.float32) * lax.rsqrt(variance + rmsnorm_eps)
                y = (flat_y * jax.nn.silu(gate.reshape(flat_y.shape))).reshape(y.shape)
            return SSM2Output(
                attention_outputs=y.astype(dtype),
                attention_weights=None,
                conv_state=conv_state,
                ssm_state=new_ssm_state.astype(dtype),
            )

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
            platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
        )
        return SSM2Output(
            attention_outputs=y.astype(dtype),
            attention_weights=None,
            conv_state=new_conv_state,
            ssm_state=new_ssm_state.astype(dtype),
        )
