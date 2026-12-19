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

"""Gated Delta Rule (GDR) linear attention operation adapter over eJKernel."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from eformer.pytree import auto_pytree
from ejkernel.modules import gated_delta_rule, ragged_gated_delta_rule
from ejkernel.modules.operations import (
    fused_conv_decode as _ejkernel_fused_conv_decode,
)
from ejkernel.modules.operations import (
    gated_delta_rule_grouped_decode as _ejkernel_gated_delta_rule_grouped_decode,
)
from ejkernel.modules.operations import (
    gdn_spec_window_states as _ejkernel_gdn_spec_window_states,
)
from ejkernel.modules.operations.configs import GatedDeltaRuleConfig
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float
from spectrax import with_sharding_constraint

from easydel.utils import is_inference_mode

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from ._recurrent_common import RecurrentOperationBase, force_native_runtime


@auto_pytree
class GatedDeltaRuleOutput(AttentionOutput):
    """Output container for GatedDeltaRule operation."""

    conv_state: Float[Array, "batch d_inner d_conv"] | None = None
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None


@OperationRegistry.register
class GatedDeltaRuleOp(RecurrentOperationBase):
    """Gated Delta Rule linear attention operation (registered as ``"gated_delta_rule"`` / ``"gdr"``)."""

    impl_name = ("gated_delta_rule", "gdr")
    requirements_name = "gated_delta_rule"

    def grouped_gdr_decode(
        self,
        query: Float[Array, "batch num_k_heads head_dim"],
        key: Float[Array, "batch num_k_heads head_dim"],
        value: Float[Array, "batch num_k_heads expand_ratio value_dim"],
        beta: Float[Array, "batch num_k_heads expand_ratio"],
        decay: Float[Array, "batch num_k_heads expand_ratio"] | None,
        recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
    ) -> tuple[Float[Array, "batch num_v_heads value_dim"], Float[Array, "batch num_v_heads head_dim value_dim"]]:
        """Single grouped GDR decode step delegating to eJKernel ``gated_delta_rule_grouped_decode``."""
        dt = self.metadata.runtime_dtype
        return _ejkernel_gated_delta_rule_grouped_decode(
            query.astype(dt),
            key.astype(dt),
            value.astype(dt),
            beta.astype(dt),
            decay.astype(dt) if decay is not None else None,
            recurrent_state,
            platform="xla",
        )

    @staticmethod
    def grouped_gdr_decode_jax(
        query: Float[Array, "batch num_k_heads head_dim"],
        key: Float[Array, "batch num_k_heads head_dim"],
        value: Float[Array, "batch num_k_heads expand_ratio value_dim"],
        beta: Float[Array, "batch num_k_heads expand_ratio"],
        decay: Float[Array, "batch num_k_heads expand_ratio"] | None,
        recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
    ) -> tuple[Float[Array, "batch num_v_heads value_dim"], Float[Array, "batch num_v_heads head_dim value_dim"]]:
        """Pure-JAX compatibility wrapper over eJKernel XLA ``gated_delta_rule_grouped_decode``."""
        return _ejkernel_gated_delta_rule_grouped_decode(query, key, value, beta, decay, recurrent_state, platform="xla")

    @staticmethod
    def gdn_spec_window_states(
        mixed_qkv: Float[Array, "batch num_steps qkv_dim"],
        b: Float[Array, "batch num_steps num_v_heads"],
        a: Float[Array, "batch num_steps num_v_heads"],
        A_log: Float[Array, "num_v_heads"],  # noqa: F821
        dt_bias: Float[Array, "num_v_heads"],  # noqa: F821
        step_valid: Bool[Array, "batch num_steps"],
        recurrent_state: Float[Array, "batch num_v_heads key_dim value_dim"],
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        apply_silu: bool = False,
        mesh=None,
        head_axis=None,
    ) -> Float[Array, "num_steps batch num_v_heads key_dim value_dim"]:
        """Per-prefix GDN recurrent states over a speculative verify window."""
        extra = {}
        if mesh is not None and head_axis is not None:
            hs = PartitionSpec(None, None, head_axis)
            extra = dict(
                mesh=mesh,
                in_specs=(
                    hs,
                    hs,
                    hs,
                    PartitionSpec(head_axis),
                    PartitionSpec(head_axis),
                    PartitionSpec(None, None),
                    PartitionSpec(None, head_axis, None, None),
                ),
                out_specs=PartitionSpec(None, None, head_axis, None, None),
            )
        return _ejkernel_gdn_spec_window_states(
            mixed_qkv,
            b,
            a,
            A_log,
            dt_bias,
            step_valid,
            recurrent_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            apply_silu=apply_silu,
            **extra,
        )

    @staticmethod
    def fused_conv_decode(
        conv_state: Float[Array, "num_slots conv_dim d_conv"],
        new_tokens: Float[Array, "num_slots conv_dim"],
        kernel: Float[Array, "conv_dim d_conv"],
        *,
        output_dtype: jnp.dtype,
    ) -> tuple[Float[Array, "num_slots conv_dim d_conv"], Float[Array, "num_slots conv_dim"]]:
        """Fused conv-state shift, depthwise convolution, and SiLU activation via eJKernel."""
        return _ejkernel_fused_conv_decode(conv_state, new_tokens, kernel, output_dtype=output_dtype, platform="xla")

    @staticmethod
    def fused_conv_decode_jax(
        conv_state: Float[Array, "num_slots conv_dim d_conv"],
        new_tokens: Float[Array, "num_slots conv_dim"],
        kernel: Float[Array, "conv_dim d_conv"],
        *,
        output_dtype: jnp.dtype,
        activation: Callable[[jax.Array], jax.Array] | None = jax.nn.silu,
    ) -> tuple[Float[Array, "num_slots conv_dim d_conv"], Float[Array, "num_slots conv_dim"]]:
        """Pure-JAX compatibility wrapper over eJKernel XLA ``fused_conv_decode``."""
        return _ejkernel_fused_conv_decode(
            conv_state,
            new_tokens,
            kernel,
            output_dtype=output_dtype,
            activation="none" if activation is None else activation,
            d_conv=conv_state.shape[-1],
            platform="xla",
        )

    @jax.named_scope("easydel-gated-delta-rule-native")
    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_heads head_dim"],
        key: Float[Array, "batch seq_len num_heads head_dim"],
        value: Float[Array, "batch seq_len num_heads d_state"],
        beta: Float[Array, "batch seq_len num_heads head_dim"],
        decay: Float[Array, "num_heads head_dim"] | None = None,
        conv_state: Float[Array, "batch d_inner d_conv"] | None = None,
        recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
        use_qk_l2norm: bool = True,
        **kwargs,
    ) -> GatedDeltaRuleOutput:
        """Forward pass for gated delta rule attention via eJKernel."""
        force_xla = force_native_runtime()
        seq_len = query.shape[1]
        kernel_cfg = self.metadata.get_operation_config("gated_delta_rule")
        seg_ids = kwargs.get("seg_ids", None)
        if kernel_cfg is None and seq_len != 1:
            if not force_xla and jax.default_backend() == "tpu":
                kernel_cfg = GatedDeltaRuleConfig(
                    platform="pallas",
                    backend="tpu",
                    chunk_size=256 if seq_len >= 2048 else 128,
                    use_chunked=True,
                    use_input_dtype_phase1_outputs=False,
                    use_input_dtype_state=False,
                )
            else:
                adaptive = min(max(16, seq_len), 64)
                kernel_cfg = GatedDeltaRuleConfig(
                    platform="xla", backend="any", chunk_size=1 << (adaptive.bit_length() - 1), use_chunked=True
                )
        use_chunked_gdr = bool(getattr(kernel_cfg, "use_chunked", True)) and not is_inference_mode()

        shardings_bthd = self.metadata.get_shardings(self.get_mode(query=query, BTHD=True), layout="bthd")
        dt = self.metadata.runtime_dtype
        query, key, value, beta = (x.astype(dt) for x in (query, key, value, beta))
        if beta.ndim == 4 and beta.shape[-1] == 1:
            beta = beta[..., 0]
        if decay is not None:
            decay = decay.astype(dt)
            if decay.ndim == 4 and decay.shape[-1] == 1:
                decay = decay[..., 0]

        q_s = self.create_stable_sharding(shardings_bthd.query, tensor=query, preserved_indices=[0, 1, 2])
        k_s = self.create_stable_sharding(shardings_bthd.key, tensor=key, preserved_indices=[0, 1, 2])
        v_s = self.create_stable_sharding(shardings_bthd.value, tensor=value, preserved_indices=[0, 1, 2])
        b_src = PartitionSpec(shardings_bthd.value[0], shardings_bthd.value[1], shardings_bthd.value[2])
        b_s = self.create_stable_sharding(b_src, tensor=beta, preserved_indices=[0, 1, 2])
        d_s = self.create_stable_sharding(b_src, dep=decay, tensor=decay, preserved_indices=[0, 1, 2])
        st_src = PartitionSpec(v_s[0], v_s[2], None, None) if v_s is not None else None
        st_in = self.create_stable_sharding(st_src, dep=recurrent_state, tensor=recurrent_state)
        st_out = self.create_stable_sharding(st_src, tensor=recurrent_state)
        out_s = self.create_stable_sharding(shardings_bthd.output, tensor=value, preserved_indices=[0, 1, 2])
        seg_s = self.create_stable_sharding(
            PartitionSpec(q_s[0], q_s[1]) if q_s is not None else None, dep=seg_ids, tensor=seg_ids
        )

        in_specs = out_specs = None
        mesh = self.metadata.mesh
        if mesh is not None:
            in_specs = (q_s, k_s, v_s, b_s, d_s, st_in) + ((seg_s,) if seg_ids is not None else ())
            out_specs = (out_s, st_out)

        outputs, new_recurrent_state = gated_delta_rule(
            query,
            key,
            value,
            beta,
            decay,
            seg_ids,
            recurrent_state,
            use_qk_l2norm=use_qk_l2norm,
            use_chunked=use_chunked_gdr,
            return_state=True,
            cfg=kernel_cfg,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            sequence_axis_name=self.metadata.sequence_axis_name,
            platform="xla" if force_xla else None,
        )
        if mesh is not None:
            with mesh:
                outputs = with_sharding_constraint(arr=outputs, sharding=shardings_bthd.output, mesh=mesh)
        return GatedDeltaRuleOutput(
            attention_outputs=outputs, attention_weights=None, conv_state=conv_state, recurrent_state=new_recurrent_state
        )

    def forward_ragged(
        self,
        query: Float[Array, "total_tokens num_heads qk_head_dim"],
        key: Float[Array, "total_tokens num_heads qk_head_dim"],
        value: Float[Array, "total_tokens num_heads v_head_dim"],
        beta: Float[Array, "total_tokens num_heads"],
        decay: Float[Array, "total_tokens num_heads"] | None,
        recurrent_state: Float[Array, "num_slots num_heads qk_head_dim v_head_dim"],
        query_start_loc: jax.Array,
        state_indices: jax.Array,
        use_qk_l2norm: bool = True,
        chunk_size: int = 64,
    ) -> GatedDeltaRuleOutput:
        """Ragged GDR forward for packed continuous-batching inference."""
        dt = self.metadata.runtime_dtype
        query, key, value, beta = (x.astype(dt) for x in (query, key, value, beta))
        decay = jnp.zeros_like(beta) if decay is None else decay.astype(dt)

        force_xla = force_native_runtime()
        mesh = self.metadata.mesh
        platform = "xla" if force_xla else None
        in_specs = out_specs = None
        if mesh is not None and jax.default_backend() == "tpu":
            shardings_bthd = self.metadata.get_shardings(
                self.get_mode(query=jnp.expand_dims(query, 0), BTHD=False), layout="bthd"
            )
            head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
            tok_s = PartitionSpec(None, head_axis, None)
            beta_s = PartitionSpec(None, head_axis)
            st_s = PartitionSpec(None, head_axis, None, None)
            in_specs = (tok_s, tok_s, tok_s, beta_s, beta_s, st_s, PartitionSpec(), PartitionSpec())
            out_specs = (tok_s, st_s)
            if not force_xla:
                platform = "pallas"

        output, new_state = ragged_gated_delta_rule(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            platform=platform,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
        return GatedDeltaRuleOutput(
            attention_outputs=output, attention_weights=None, conv_state=None, recurrent_state=new_state
        )
