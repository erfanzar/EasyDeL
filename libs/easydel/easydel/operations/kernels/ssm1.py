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

"""SSM1 (Mamba1-style) Selective State Space operation for EasyDeL."""

import jax
from eformer.pytree import auto_pytree
from ejkernel.modules import state_space_v1  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Float

from easydel.caching import RecurrentCacheView
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField


def _single_step_ssm1_fwd(
    hidden_states: Float[Array, "batch intermediate_size"],
    A: Float[Array, "intermediate_size ssm_state_size"],
    B: Float[Array, "batch ssm_state_size"],
    C: Float[Array, "batch ssm_state_size"],
    D: Float[Array, "intermediate_size"],  # noqa:F821
    dt: Float[Array, "batch intermediate_size"],
    ssm_state: Float[Array, "batch intermediate_size ssm_state_size"],
) -> tuple[Float[Array, "batch intermediate_size"], Float[Array, "batch intermediate_size ssm_state_size"]]:
    """Single-step SSM1 (Mamba1) forward pass."""
    dA = jnp.exp(dt[:, :, None] * A[None, :, :])
    dBx = dt[:, :, None] * B[:, None, :] * hidden_states[:, :, None]
    ssm_state_new = dA * ssm_state + dBx
    y = jnp.sum(ssm_state_new * C[:, None, :], axis=-1) + D[None, :] * hidden_states
    return y, ssm_state_new


def _reference_ssm1_fwd(
    hidden_states: Array,
    A_real: Array,
    B: Array,
    C: Array,
    D: Array,
    discrete_time_step: Array,
    *,
    ssm_state: Array | None = None,
    valid: Array | None = None,
    reset: Array | None = None,
    gate: Array | None = None,
    act_fn=None,
    use_associative_scan: bool = False,
) -> tuple[Array, Array]:
    """Run float32 affine SSM1 transitions with sequential or associative scan."""
    batch, length, intermediate = hidden_states.shape
    state0 = (
        jnp.zeros((batch, intermediate, A_real.shape[-1]), dtype=jnp.float32)
        if ssm_state is None
        else ssm_state.astype(jnp.float32)
    )
    if length == 0:
        return jnp.zeros(hidden_states.shape, dtype=jnp.float32), state0

    x, b, c, dt = (t.astype(jnp.float32) for t in (hidden_states, B, C, discrete_time_step))
    if valid is not None:
        v3 = valid[..., None]
        x, b, c, dt = (jnp.where(v3, t, 0.0) for t in (x, b, c, dt))
    transition = jnp.exp(dt[..., None] * A_real.astype(jnp.float32)[None, None, :, :])
    update = dt[..., None] * b[:, :, None, :] * x[..., None]
    if reset is not None:
        transition = jnp.where(reset[..., None, None], 0.0, transition)
    if valid is not None:
        transition = jnp.where(valid[..., None, None], transition, 1.0)
        update = jnp.where(valid[..., None, None], update, 0.0)

    if use_associative_scan:
        prefix_a, prefix_b = jax.lax.associative_scan(
            lambda left, right: (right[0] * left[0], right[0] * left[1] + right[1]),
            (transition, update),
            axis=1,
        )
        states = prefix_a * state0[:, None, :, :] + prefix_b
        final_state = states[:, -1]
        outputs = jnp.sum(states * c[:, :, None, :], axis=-1) + D.astype(jnp.float32)[None, None, :] * x
    else:

        def step(state, values):
            a_t, b_t, c_t, x_t = values
            next_state = a_t * state + b_t
            return next_state, jnp.sum(next_state * c_t[:, None, :], axis=-1) + D.astype(jnp.float32)[None, :] * x_t

        final_state, outputs = jax.lax.scan(step, state0, tuple(v.swapaxes(0, 1) for v in (transition, update, c, x)))
        outputs = outputs.swapaxes(0, 1)

    if gate is not None and act_fn is not None:
        gate = gate.astype(jnp.float32)
        if valid is not None:
            gate = jnp.where(valid[..., None], gate, 0.0)
        outputs = outputs * act_fn(gate)
    if valid is not None:
        outputs = jnp.where(valid[..., None], outputs, 0.0)
    return outputs, final_state


def packed_ssm1_fwd(
    hidden_states: Float[Array, "slots width intermediate_size"],
    A_real: Float[Array, "intermediate_size ssm_state_size"],
    B: Float[Array, "slots width ssm_state_size"],
    C: Float[Array, "slots width ssm_state_size"],
    D: Float[Array, "intermediate_size"],  # noqa:F821
    discrete_time_step: Float[Array, "slots width intermediate_size"],
    valid: Array,
    ssm_state: Float[Array, "slots intermediate_size ssm_state_size"],
    *,
    use_associative_scan: bool = False,
) -> tuple[Float[Array, "slots width intermediate_size"], Float[Array, "slots intermediate_size ssm_state_size"]]:
    """Run the SSM1 recurrence across slot-major packed grids."""
    return _reference_ssm1_fwd(
        hidden_states,
        A_real,
        B,
        C,
        D,
        discrete_time_step,
        valid=valid,
        ssm_state=ssm_state,
        use_associative_scan=use_associative_scan,
    )


_packed_ssm1_fwd = packed_ssm1_fwd


def _segmented_ssm1_fwd(
    hidden_states: Float[Array, "batch seq_len intermediate_size"],
    A_real: Float[Array, "intermediate_size ssm_state_size"],
    B: Float[Array, "batch seq_len ssm_state_size"],
    C: Float[Array, "batch seq_len ssm_state_size"],
    D: Float[Array, "intermediate_size"],  # noqa:F821
    discrete_time_step: Float[Array, "batch seq_len intermediate_size"],
    segment_ids: Array,
    *,
    gate: Float[Array, "batch seq_len intermediate_size"] | None = None,
    ssm_state: Float[Array, "batch intermediate_size ssm_state_size"] | None = None,
    act_fn=None,
    use_associative_scan: bool = False,
) -> tuple[Float[Array, "batch seq_len intermediate_size"], Float[Array, "batch intermediate_size ssm_state_size"]]:
    """Run either reference scan, resetting state between packed documents."""
    segment_ids = normalize_packed_segment_ids(segment_ids, hidden_states.shape[1], pad_from_last=False)
    valid = segment_ids >= 0
    previous = jnp.concatenate((jnp.full_like(segment_ids[:, :1], -1), segment_ids[:, :-1]), axis=1)
    seen_before = jnp.cumsum(valid.astype(jnp.int32), axis=1) - valid.astype(jnp.int32) > 0
    reset = valid & seen_before & (segment_ids != previous)
    return _reference_ssm1_fwd(
        hidden_states,
        A_real,
        B,
        C,
        D,
        discrete_time_step,
        valid=valid,
        reset=reset,
        gate=gate,
        ssm_state=ssm_state,
        act_fn=act_fn,
        use_associative_scan=use_associative_scan,
    )


@auto_pytree
class SSM1Output(AttentionOutput):
    """Output container for SSM1 operation."""

    conv_state: Float[Array, "batch intermediate_size d_conv"] | None = None
    ssm_state: Float[Array, "batch intermediate_size ssm_state_size"] | None = None


@OperationRegistry.register
class SSM1Op(OperationImpl):
    """SSM1 (Mamba1-style) selective state space operation."""

    impl_name = ("ssm1", "mamba1", "mamba")
    requirements_name = "ssm1"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = RecurrentCacheView

    @jax.named_scope("easydel-ssm1-ejkernel")
    def forward_native(
        self,
        hidden_states: Float[Array, "batch seq_len intermediate_size"],
        A: Float[Array, "intermediate_size ssm_state_size"],
        B: Float[Array, "batch seq_len ssm_state_size"],
        C: Float[Array, "batch seq_len ssm_state_size"],
        D: Float[Array, "intermediate_size"],  # noqa:F821
        discrete_time_step: Float[Array, "batch seq_len intermediate_size"],
        gate: Float[Array, "batch seq_len intermediate_size"] | None = None,
        conv_state: Float[Array, "batch intermediate_size d_conv"] | None = None,
        ssm_state: Float[Array, "batch intermediate_size ssm_state_size"] | None = None,
        segment_ids: Array | None = None,
        activation: str = "silu",
        use_associative_scan: bool | None = None,
        use_mambapy: bool = False,
        **kwargs,
    ) -> SSM1Output:
        """Forward pass for SSM1 with automatic or explicit reference scan selection."""
        from easydel.infra.utils import ACT2FN

        dtype = hidden_states.dtype
        A_real = -jnp.exp(A.astype(jnp.float32))
        act_fn = ACT2FN.get(activation, jax.nn.silu) if gate is not None else None
        associative = bool(use_associative_scan) if use_associative_scan is not None else bool(use_mambapy)

        if segment_ids is not None:
            y, new_ssm_state = _segmented_ssm1_fwd(
                hidden_states=hidden_states,
                A_real=A_real,
                B=B,
                C=C,
                D=D,
                discrete_time_step=discrete_time_step,
                segment_ids=segment_ids,
                gate=gate,
                ssm_state=ssm_state,
                act_fn=act_fn,
                use_associative_scan=associative,
            )
            return SSM1Output(
                attention_outputs=y.astype(dtype),
                attention_weights=None,
                conv_state=conv_state,
                ssm_state=new_ssm_state.astype(dtype),
            )

        if use_mambapy or hidden_states.shape[1] == 0:
            y, new_ssm_state = _reference_ssm1_fwd(
                hidden_states,
                A_real,
                B,
                C,
                D,
                discrete_time_step,
                ssm_state=ssm_state,
                gate=gate,
                act_fn=act_fn,
                use_associative_scan=associative,
            )
            return SSM1Output(
                attention_outputs=y.astype(dtype),
                attention_weights=None,
                conv_state=conv_state,
                ssm_state=new_ssm_state.astype(dtype),
            )

        y, new_ssm_state, new_conv_state = state_space_v1(
            hidden_states,
            A_real,
            B,
            C,
            D,
            discrete_time_step,
            gate=gate,
            initial_state=ssm_state,
            conv_state=conv_state,
            act_fn=act_fn,
            platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
            use_associative_scan=use_associative_scan,
        )
        return SSM1Output(
            attention_outputs=y.astype(dtype),
            attention_weights=None,
            conv_state=new_conv_state,
            ssm_state=new_ssm_state.astype(dtype),
        )
