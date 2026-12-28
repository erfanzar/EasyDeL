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

from easydel.caching import RecurrentCacheView
from easydel.utils import is_inference_mode
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField


@auto_pytree
class GatedDeltaRuleOutput(AttentionOutput):
    """Output container for GatedDeltaRule operation."""

    conv_state: Float[Array, "batch d_inner d_conv"] | None = None
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None


@OperationRegistry.register
class GatedDeltaRuleOp(OperationImpl):
    """Gated Delta Rule linear attention operation (registered as ``"gated_delta_rule"`` / ``"gdr"``)."""

    impl_name = ("gated_delta_rule", "gdr")
    requirements_name = "gated_delta_rule"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = RecurrentCacheView

    def grouped_gdr_decode(
        self,
        query: Float[Array, "batch num_k_heads head_dim"],
        key: Float[Array, "batch num_k_heads head_dim"],
        value: Float[Array, "batch num_k_heads expand_ratio value_dim"],
        beta: Float[Array, "batch num_k_heads expand_ratio"],
        decay: Float[Array, "batch num_k_heads expand_ratio"] | None,
        recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
    ) -> tuple[
        Float[Array, "batch num_v_heads value_dim"],
        Float[Array, "batch num_v_heads head_dim value_dim"],
    ]:
        """Single grouped GDR decode step delegating to eJKernel ``gated_delta_rule_grouped_decode``."""
        runtime_dtype = self.metadata.runtime_dtype
        return _ejkernel_gated_delta_rule_grouped_decode(
            query.astype(runtime_dtype),
            key.astype(runtime_dtype),
            value.astype(runtime_dtype),
            beta.astype(runtime_dtype),
            decay.astype(runtime_dtype) if decay is not None else None,
            recurrent_state,
            platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
        )

    @staticmethod
    def grouped_gdr_decode_jax(
        query: Float[Array, "batch num_k_heads head_dim"],
        key: Float[Array, "batch num_k_heads head_dim"],
        value: Float[Array, "batch num_k_heads expand_ratio value_dim"],
        beta: Float[Array, "batch num_k_heads expand_ratio"],
        decay: Float[Array, "batch num_k_heads expand_ratio"] | None,
        recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
    ) -> tuple[
        Float[Array, "batch num_v_heads value_dim"],
        Float[Array, "batch num_v_heads head_dim value_dim"],
    ]:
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
            head_spec = PartitionSpec(None, None, head_axis)
            extra = dict(
                mesh=mesh,
                in_specs=(
                    head_spec,
                    head_spec,
                    head_spec,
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
    ) -> tuple[
        Float[Array, "num_slots conv_dim d_conv"],
        Float[Array, "num_slots conv_dim"],
    ]:
        """Fused conv-state shift, depthwise convolution, and SiLU activation via eJKernel."""
        return _ejkernel_fused_conv_decode(
            conv_state,
            new_tokens,
            kernel,
            output_dtype=output_dtype,
            platform="xla" if check_bool_flag("FORCE_NATIVE_RUNTIME", False) else None,
        )

    @staticmethod
    def fused_conv_decode_jax(
        conv_state: Float[Array, "num_slots conv_dim d_conv"],
        new_tokens: Float[Array, "num_slots conv_dim"],
        kernel: Float[Array, "conv_dim d_conv"],
        *,
        output_dtype: jnp.dtype,
        activation: Callable[[jax.Array], jax.Array] | None = jax.nn.silu,
    ) -> tuple[
        Float[Array, "num_slots conv_dim d_conv"],
        Float[Array, "num_slots conv_dim"],
    ]:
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
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        seq_len = query.shape[1]
        kernel_cfg = self.metadata.get_operation_config("gated_delta_rule")
        seg_ids = kwargs.get("seg_ids", None)
        if kernel_cfg is None and seq_len != 1:
            backend = jax.default_backend()
            if not force_xla and backend == "tpu":
                kernel_cfg = GatedDeltaRuleConfig(
                    platform="pallas",
                    backend="tpu",
                    chunk_size=256 if seq_len >= 2048 else 128,
                    use_chunked=True,
                    use_input_dtype_phase1_outputs=False,
                    use_input_dtype_state=False,
                )
            elif not force_xla and backend == "gpu":
                adaptive = min(max(16, seq_len), 64)
                kernel_cfg = GatedDeltaRuleConfig(
                    platform="auto",
                    backend="gpu",
                    chunk_size=1 << (adaptive.bit_length() - 1),
                    use_chunked=True,
                )
            else:
                adaptive = min(max(16, seq_len), 64)
                kernel_cfg = GatedDeltaRuleConfig(
                    platform="xla",
                    backend="any",
                    chunk_size=1 << (adaptive.bit_length() - 1),
                    use_chunked=True,
                )
        use_chunked_gdr = bool(getattr(kernel_cfg, "use_chunked", True)) and not is_inference_mode()

        mode = self.get_mode(query=query, BTHD=True)
        shardings_bthd = self.metadata.get_shardings(mode, layout="bthd")

        runtime_dtype = self.metadata.runtime_dtype
        query, key, value, beta = (x.astype(runtime_dtype) for x in (query, key, value, beta))
        if beta.ndim == 4 and beta.shape[-1] == 1:
            beta = beta[..., 0]
        if decay is not None:
            decay = decay.astype(runtime_dtype)
            if decay.ndim == 4 and decay.shape[-1] == 1:
                decay = decay[..., 0]

        query_sharding = self.create_stable_sharding(shardings_bthd.query, tensor=query, preserved_indices=[0, 1, 2])
        key_sharding = self.create_stable_sharding(shardings_bthd.key, tensor=key, preserved_indices=[0, 1, 2])
        value_sharding = self.create_stable_sharding(shardings_bthd.value, tensor=value, preserved_indices=[0, 1, 2])
        beta_source = PartitionSpec(shardings_bthd.value[0], shardings_bthd.value[1], shardings_bthd.value[2])
        beta_sharding = self.create_stable_sharding(beta_source, tensor=beta, preserved_indices=[0, 1, 2])
        decay_sharding = self.create_stable_sharding(beta_source, dep=decay, tensor=decay, preserved_indices=[0, 1, 2])
        state_source = (
            PartitionSpec(value_sharding[0], value_sharding[2], None, None) if value_sharding is not None else None
        )
        state_in_sharding = self.create_stable_sharding(state_source, dep=recurrent_state, tensor=recurrent_state)
        state_out_sharding = self.create_stable_sharding(state_source, tensor=recurrent_state)
        output_sharding = self.create_stable_sharding(shardings_bthd.output, tensor=value, preserved_indices=[0, 1, 2])
        seg_source = PartitionSpec(query_sharding[0], query_sharding[1]) if query_sharding is not None else None
        seg_sharding = self.create_stable_sharding(seg_source, dep=seg_ids, tensor=seg_ids)

        in_specs = out_specs = None
        mesh = self.metadata.mesh
        if mesh is not None:
            in_specs = (query_sharding, key_sharding, value_sharding, beta_sharding, decay_sharding, state_in_sharding)
            if seg_ids is not None:
                in_specs = (*in_specs, seg_sharding)
            out_specs = (output_sharding, state_out_sharding)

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
            attention_outputs=outputs,
            attention_weights=None,
            conv_state=conv_state,
            recurrent_state=new_recurrent_state,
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
        runtime_dtype = self.metadata.runtime_dtype
        query, key, value, beta = (x.astype(runtime_dtype) for x in (query, key, value, beta))
        decay = jnp.zeros_like(beta) if decay is None else decay.astype(runtime_dtype)

        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        mesh = self.metadata.mesh
        platform = "xla" if force_xla else None
        in_specs = out_specs = None
        backend = jax.default_backend()
        if mesh is not None and backend in ("tpu", "gpu"):
            mode = self.get_mode(query=jnp.expand_dims(query, 0), BTHD=False)
            shardings_bthd = self.metadata.get_shardings(mode, layout="bthd")
            head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
            mesh_shape = getattr(mesh, "shape", {}) or {}
            head_shards = 1
            if head_axis is not None and hasattr(mesh_shape, "get"):
                axis_names = head_axis if isinstance(head_axis, tuple) else (head_axis,)
                for nm in axis_names:
                    if nm is not None:
                        head_shards *= int(mesh_shape.get(nm, 1))
            if backend == "tpu" or (head_axis is not None and head_shards > 1 and query.shape[1] % head_shards == 0):
                token_head_spec = PartitionSpec(None, head_axis, None)
                beta_spec = PartitionSpec(None, head_axis)
                state_spec = PartitionSpec(None, head_axis, None, None)
                in_specs = (
                    token_head_spec,
                    token_head_spec,
                    token_head_spec,
                    beta_spec,
                    beta_spec,
                    state_spec,
                    PartitionSpec(),
                    PartitionSpec(),
                )
                out_specs = (token_head_spec, state_spec)
                if backend == "tpu" and not force_xla:
                    platform = "pallas"
            elif backend == "gpu" and int(getattr(mesh, "size", 1)) > 1:
                platform = "xla"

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
