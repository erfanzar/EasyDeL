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

"""Shared stacked gated and ungated MLP expert banks for sparse MoE models."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types

from easydel.layers.layouts import (
    moe_down_projection_reform_param,
    moe_fused_gate_up_reform_param,
    moe_gate_up_fusion_reform_param,
    split_fused_gate_up_projection,
)
from easydel.layers.linears import ColumnParallelMoELinear, RowParallelMoELinear
from easydel.layers.mlp import moe_gated_expert_forward
from easydel.layers.norms import ExpertRMSNorm

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

FusionMode = tp.Literal["fused", "separate", "separate_identity_down"]

__all__ = ("GatedMoEExperts", "UngatedMoEExperts")


def _identity(tensor: tp.Any) -> tp.Any:
    return tensor


def _maybe_tag(x: Array, tag: str | None) -> Array:
    return checkpoint_name(x, name=tag) if tag is not None else x


class _StackedMoEExpertsBase(spx.Module):
    """Common config, projection builder, and sharding/remat helpers for stacked expert banks."""

    def _init_common(
        self,
        config: EasyDeLBaseConfig,
        num_experts: int,
        hidden_size: int | None,
        intermediate_size: int | None,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        activations_in_float32: bool,
        apply_logical_sharding_in_forward: bool,
        checkpoint_names: tuple[str | None, str | None, str | None, str | None] | None,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.num_experts = int(num_experts)
        self.hidden_size = int(config.hidden_size if hidden_size is None else hidden_size)
        resolved_intermediate = (
            intermediate_size
            if intermediate_size is not None
            else getattr(config, "moe_intermediate_size", None) or config.intermediate_size
        )
        self.intermediate_size = int(resolved_intermediate)
        self.activations_in_float32 = bool(activations_in_float32)
        self.apply_logical_sharding_in_forward = bool(apply_logical_sharding_in_forward)
        self.checkpoint_names = checkpoint_names

    def _make_moe_linear(
        self,
        cls: type[ColumnParallelMoELinear] | type[RowParallelMoELinear],
        in_features: int,
        out_features: int,
        *,
        kernel_init: jax.nn.initializers.Initializer,
        use_bias: bool,
        rngs: spx.Rngs,
    ):
        return cls(
            num_experts=self.num_experts,
            in_features=in_features,
            out_features=out_features,
            rngs=rngs,
            kernel_init=kernel_init,
            use_bias=use_bias,
            partition_manager=self.config.runtime_sharding_resolver,
            use_expert_tensor_mode=self.config.use_expert_tensor_mode,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )

    def _maybe_shard_hidden(self, x: Array) -> Array:
        if not self.apply_logical_sharding_in_forward:
            return x
        return apply_logical_sharding(
            x,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )


class GatedMoEExperts(_StackedMoEExpertsBase):
    """Stacked parallel gated-MLP experts with fused ``gate_up_proj`` and ``down_proj``."""

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        num_experts: int,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        kernel_init: jax.nn.initializers.Initializer | None = None,
        use_bias: bool = False,
        act_fn: tp.Callable[..., Array] | None = None,
        binary_act: bool = False,
        activations_in_float32: bool = False,
        combine_fn: tp.Callable[[Array, Array], Array] | None = None,
        fusion_mode: FusionMode = "fused",
        apply_logical_sharding_in_forward: bool = False,
        checkpoint_names: tuple[str | None, str | None, str | None, str | None] | None = None,
        gate_checkpoint_post_act: bool = False,
        rngs: spx.Rngs,
    ) -> None:
        if fusion_mode not in ("fused", "separate", "separate_identity_down"):
            raise ValueError(
                f"Invalid fusion_mode={fusion_mode!r}; expected 'fused', 'separate', or 'separate_identity_down'."
            )
        from easydel.infra.utils import ACT2FN

        self._init_common(
            config,
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            activations_in_float32=activations_in_float32,
            apply_logical_sharding_in_forward=apply_logical_sharding_in_forward,
            checkpoint_names=checkpoint_names,
        )
        self.fusion_mode: FusionMode = fusion_mode
        self.binary_act = bool(binary_act)
        self.combine_fn = combine_fn
        self.gate_checkpoint_post_act = bool(gate_checkpoint_post_act)

        init = jax.nn.initializers.normal() if kernel_init is None else kernel_init
        self.gate_up_proj = self._make_moe_linear(
            ColumnParallelMoELinear,
            self.hidden_size,
            2 * self.intermediate_size,
            kernel_init=init,
            use_bias=use_bias,
            rngs=rngs,
        )
        self.down_proj = self._make_moe_linear(
            RowParallelMoELinear,
            self.intermediate_size,
            self.hidden_size,
            kernel_init=init,
            use_bias=use_bias,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act] if act_fn is None else act_fn

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rules matching ``self.fusion_mode``."""
        if self.fusion_mode == "fused":
            return {**moe_fused_gate_up_reform_param(config=self.config), **moe_down_projection_reform_param()}
        reform = moe_gate_up_fusion_reform_param(config=self.config)
        if self.fusion_mode == "separate_identity_down":
            reform["down_proj$"] = {
                "splits": [{"name": "down_proj.weight", "spliter": _identity}],
                "inverse_spliter": _identity,
            }
        return reform

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply stacked gated expert FFN on grouped tokens (``STANDARD_MOE`` path)."""
        if not self.binary_act and not self.apply_logical_sharding_in_forward and self.checkpoint_names is None:
            return moe_gated_expert_forward(
                self,
                hidden_states,
                group_sizes,
                sorted_experts,
                activations_in_float32=self.activations_in_float32,
                combine_fn=self.combine_fn,
            )

        hidden_states = self._maybe_shard_hidden(hidden_states)
        gate_up_tag, gate_tag, down_tag, out_tag = self.checkpoint_names or (None, None, None, None)
        gate_up = _maybe_tag(self.gate_up_proj(hidden_states, group_sizes, sorted_experts), gate_up_tag)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)

        binary_combine = self.combine_fn if self.combine_fn is not None else (self.act_fn if self.binary_act else None)
        if binary_combine is not None:
            intermediate = (
                binary_combine(gate.astype(jnp.float32), up.astype(jnp.float32)).astype(self.dtype)
                if self.activations_in_float32
                else binary_combine(gate, up)
            )
        else:
            if not self.gate_checkpoint_post_act:
                gate = _maybe_tag(gate, gate_tag)
            act = self.act_fn(gate.astype(jnp.float32) if self.activations_in_float32 else gate)
            if self.gate_checkpoint_post_act:
                act = _maybe_tag(act, gate_tag)
            intermediate = (act * up.astype(jnp.float32)).astype(self.dtype) if self.activations_in_float32 else act * up

        down = _maybe_tag(self.down_proj(intermediate, group_sizes, sorted_experts), down_tag)
        return _maybe_tag(self._maybe_shard_hidden(down), out_tag)


class UngatedMoEExperts(_StackedMoEExpertsBase):
    """Stacked parallel ungated-MLP experts (``down_proj(act_fn(up_proj(x)))``)."""

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        num_experts: int,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        kernel_init: jax.nn.initializers.Initializer | None = None,
        use_bias: bool = False,
        hidden_act: str | None = None,
        act_fn: tp.Callable[[Array], Array] | None = None,
        activations_in_float32: bool = False,
        transpose_reform_weights: bool = True,
        use_post_expert_norm: bool = False,
        apply_post_expert_norm: bool | None = None,
        post_expert_norm_eps: float | None = None,
        post_expert_norm_dtype: jnp.dtype = jnp.float32,
        apply_logical_sharding_in_forward: bool = False,
        checkpoint_names: tuple[str | None, str | None, str | None, str | None] | None = (
            "mlp_up",
            "mlp_act",
            "mlp_down",
            "mlp_output",
        ),
        rngs: spx.Rngs,
    ) -> None:
        from easydel.infra.utils import ACT2FN

        self._init_common(
            config,
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            activations_in_float32=activations_in_float32,
            apply_logical_sharding_in_forward=apply_logical_sharding_in_forward,
            checkpoint_names=checkpoint_names,
        )
        self.transpose_reform_weights = bool(transpose_reform_weights)
        self._apply_post_expert_norm = (
            bool(use_post_expert_norm) if apply_post_expert_norm is None else bool(apply_post_expert_norm)
        )

        if kernel_init is None:
            init_std = getattr(config, "initializer_range", None)
            kernel_init = (
                jax.nn.initializers.normal(float(init_std)) if init_std is not None else jax.nn.initializers.normal()
            )
        self.up_proj = self._make_moe_linear(
            ColumnParallelMoELinear,
            self.hidden_size,
            self.intermediate_size,
            kernel_init=kernel_init,
            use_bias=use_bias,
            rngs=rngs,
        )
        self.down_proj = self._make_moe_linear(
            RowParallelMoELinear,
            self.intermediate_size,
            self.hidden_size,
            kernel_init=kernel_init,
            use_bias=use_bias,
            rngs=rngs,
        )
        if use_post_expert_norm:
            eps = float(getattr(config, "rms_norm_eps", 1e-6) if post_expert_norm_eps is None else post_expert_norm_eps)
            self.post_expert_norm = ExpertRMSNorm(
                num_experts=self.num_experts,
                dim=self.hidden_size,
                eps=eps,
                dtype=post_expert_norm_dtype,
                param_dtype=post_expert_norm_dtype,
                use_expert_tensor_mode=config.use_expert_tensor_mode,
                rngs=rngs,
            )
        self.act_fn = (
            act_fn if act_fn is not None else ACT2FN[hidden_act if hidden_act is not None else config.hidden_act]
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rules mapping 3-D HF ``experts.{up_proj,down_proj}`` tensors."""
        return {
            **moe_down_projection_reform_param(
                target_prefix="up_proj", source_prefix="up_proj", transpose_weight=self.transpose_reform_weights
            ),
            **moe_down_projection_reform_param(
                target_prefix="down_proj", source_prefix="down_proj", transpose_weight=self.transpose_reform_weights
            ),
        }

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply stacked ungated expert FFN on grouped tokens (``STANDARD_MOE`` path)."""
        hidden_states = self._maybe_shard_hidden(hidden_states)
        up_tag, act_tag, down_tag, out_tag = self.checkpoint_names or (None, None, None, None)
        up = _maybe_tag(self.up_proj(hidden_states, group_sizes, sorted_experts), up_tag)
        act = self.act_fn(up.astype(jnp.float32)).astype(self.dtype) if self.activations_in_float32 else self.act_fn(up)
        act = _maybe_tag(act, act_tag)
        down = _maybe_tag(self.down_proj(act, group_sizes, sorted_experts), down_tag)
        if self._apply_post_expert_norm and hasattr(self, "post_expert_norm"):
            if sorted_experts is None:
                sorted_experts = jnp.repeat(
                    jnp.arange(self.num_experts, dtype=jnp.int32), group_sizes, total_repeat_length=down.shape[0]
                )
            down = self.post_expert_norm(down, sorted_experts)
        return _maybe_tag(self._maybe_shard_hidden(down), out_tag)
