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

"""Shared stacked gated-MLP expert bank for sparse Mixture-of-Experts models.

Mirrors :class:`~easydel.layers.mlp.GatedMLP` for MoE expert stacks holding
3-D stacked kernels ``gate_up_proj`` (:class:`ColumnParallelMoELinear`) and
``down_proj`` (:class:`RowParallelMoELinear`).
"""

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
    """Pass a stacked expert tensor through without transposing."""
    return tensor


class GatedMoEExperts(spx.Module):
    """Stacked parallel gated-MLP experts with fused ``gate_up_proj`` and ``down_proj``.

    Owns ``gate_up_proj`` (:class:`ColumnParallelMoELinear`, width
    ``2 * intermediate_size``) and ``down_proj`` (:class:`RowParallelMoELinear`)
    directly under the standard parameter paths ``gate_up_proj.weight`` and
    ``down_proj.weight``.

    Supports all three HuggingFace checkpoint layouts via ``fusion_mode``:

    - ``"fused"`` (default): HF stores pre-fused 3-D ``gate_up_proj`` and
      ``down_proj`` tensors transposed into EasyDeL's ``[E, in, out]`` layout
      via :func:`moe_fused_gate_up_reform_param` and
      :func:`moe_down_projection_reform_param`.
    - ``"separate"``: HF stores separate per-expert ``gate_proj`` / ``up_proj``
      weights fused via :func:`moe_gate_up_fusion_reform_param`, with standard
      ``down_proj.weight`` handling.
    - ``"separate_identity_down"``: Same separate ``gate_proj`` / ``up_proj``
      fusion plus a non-transposing ``down_proj$`` -> ``down_proj.weight`` split
      rule (DeepSeek-V2/V3).
    """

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
        """Initialize the stacked gated-MLP expert bank.

        Args:
            config: Model configuration supplying ``hidden_size``,
                ``moe_intermediate_size`` / ``intermediate_size``,
                ``hidden_act``, ``runtime_sharding_resolver``, and
                ``use_expert_tensor_mode``.
            num_experts: Number of routed experts in the stack.
            hidden_size: Optional input/output feature width override. Defaults
                to ``config.hidden_size`` (pass narrower latent width for
                LatentMoE stacks).
            intermediate_size: Optional per-expert intermediate width override.
                Defaults to ``config.moe_intermediate_size`` when truthy, else
                ``config.intermediate_size``.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            kernel_init: Initializer for both projections. Defaults to
                ``jax.nn.initializers.normal()``.
            use_bias: Whether expert projections carry biases. Defaults to ``False``.
            act_fn: Optional activation callable. Defaults to
                ``ACT2FN[config.hidden_act]``.
            binary_act: When ``True``, ``act_fn`` takes ``(gate, up)`` directly
                (e.g. Kimi SITU) instead of computing ``act_fn(gate) * up``.
            activations_in_float32: When ``True``, promote ``gate`` and ``up`` to
                ``float32`` for the activation/combine step and cast back to
                ``dtype`` before ``down_proj``.
            combine_fn: Optional binary combine callable ``(gate, up) -> intermediate``
                overriding ``act_fn(gate) * up`` without needing ``binary_act=True``.
            fusion_mode: HF checkpoint layout mode: ``"fused"`` (default),
                ``"separate"``, or ``"separate_identity_down"``.
            apply_logical_sharding_in_forward: When ``True``, applies
                ``HiddenStateSharding`` logical sharding constraints on inputs
                and outputs in :meth:`forward` (the ``STANDARD_MOE`` path).
            checkpoint_names: Optional 4-tuple of remat checkpoint tags
                ``(gate_up_name, gate_name, down_name, output_name)`` applied in
                :meth:`forward` when any entry is non-``None``.
            gate_checkpoint_post_act: When ``True``, applies ``gate_name`` after
                ``act_fn(gate)`` (DeepSeek-V3 / Mistral4); when ``False`` (default),
                applies ``gate_name`` before ``act_fn`` (GLM-4).
            rngs: SpecTrax random number generators.

        Raises:
            ValueError: If ``fusion_mode`` is not one of ``"fused"``,
                ``"separate"``, or ``"separate_identity_down"``.
        """
        if fusion_mode not in ("fused", "separate", "separate_identity_down"):
            raise ValueError(
                f"Invalid fusion_mode={fusion_mode!r}; expected 'fused', 'separate', or 'separate_identity_down'."
            )
        from easydel.infra.utils import ACT2FN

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
        self.fusion_mode: FusionMode = fusion_mode
        self.binary_act = bool(binary_act)
        self.activations_in_float32 = bool(activations_in_float32)
        self.combine_fn = combine_fn
        self.apply_logical_sharding_in_forward = bool(apply_logical_sharding_in_forward)
        self.checkpoint_names = checkpoint_names
        self.gate_checkpoint_post_act = bool(gate_checkpoint_post_act)

        init = jax.nn.initializers.normal() if kernel_init is None else kernel_init
        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=self.num_experts,
            in_features=self.hidden_size,
            out_features=2 * self.intermediate_size,
            rngs=rngs,
            kernel_init=init,
            use_bias=use_bias,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=self.num_experts,
            in_features=self.intermediate_size,
            out_features=self.hidden_size,
            rngs=rngs,
            kernel_init=init,
            use_bias=use_bias,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.act_fn = ACT2FN[config.hidden_act] if act_fn is None else act_fn

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rules matching ``self.fusion_mode``."""
        if self.fusion_mode == "fused":
            return {
                **moe_fused_gate_up_reform_param(config=self.config),
                **moe_down_projection_reform_param(),
            }
        reform = moe_gate_up_fusion_reform_param(config=self.config)
        if self.fusion_mode == "separate_identity_down":
            reform.update(
                {
                    "down_proj$": {
                        "splits": [{"name": "down_proj.weight", "spliter": _identity}],
                        "inverse_spliter": _identity,
                    },
                }
            )
        return reform

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply stacked gated expert FFN on grouped tokens (``STANDARD_MOE`` path).

        Args:
            hidden_states: Routed token activations grouped by expert.
            group_sizes: Token count per expert.
            sorted_experts: Optional sorted expert indices.

        Returns:
            Expert output tensor with the same leading shape as ``hidden_states``.
        """
        if not self.binary_act and not self.apply_logical_sharding_in_forward and self.checkpoint_names is None:
            return moe_gated_expert_forward(
                self,
                hidden_states,
                group_sizes,
                sorted_experts,
                activations_in_float32=self.activations_in_float32,
                combine_fn=self.combine_fn,
            )

        if self.apply_logical_sharding_in_forward:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        gate_up_tag, gate_tag, down_tag, out_tag = (
            self.checkpoint_names if self.checkpoint_names is not None else (None, None, None, None)
        )
        gate_up = self.gate_up_proj(hidden_states, group_sizes, sorted_experts)
        if gate_up_tag is not None:
            gate_up = checkpoint_name(gate_up, name=gate_up_tag)

        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        binary_combine = self.combine_fn if self.combine_fn is not None else (self.act_fn if self.binary_act else None)
        if binary_combine is not None:
            if self.activations_in_float32:
                intermediate = binary_combine(gate.astype(jnp.float32), up.astype(jnp.float32)).astype(self.dtype)
            else:
                intermediate = binary_combine(gate, up)
        elif self.activations_in_float32:
            if gate_tag is not None and self.gate_checkpoint_post_act:
                act = checkpoint_name(self.act_fn(gate.astype(jnp.float32)), name=gate_tag)
            else:
                if gate_tag is not None:
                    gate = checkpoint_name(gate, name=gate_tag)
                act = self.act_fn(gate.astype(jnp.float32))
            intermediate = (act * up.astype(jnp.float32)).astype(self.dtype)
        elif gate_tag is not None and self.gate_checkpoint_post_act:
            intermediate = checkpoint_name(self.act_fn(gate), name=gate_tag) * up
        else:
            if gate_tag is not None:
                gate = checkpoint_name(gate, name=gate_tag)
            intermediate = self.act_fn(gate) * up

        down = self.down_proj(intermediate, group_sizes, sorted_experts)
        if down_tag is not None:
            down = checkpoint_name(down, name=down_tag)
        if self.apply_logical_sharding_in_forward:
            down = apply_logical_sharding(
                down,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        if out_tag is not None:
            down = checkpoint_name(down, name=out_tag)
        return down


class UngatedMoEExperts(spx.Module):
    """Stacked parallel ungated-MLP experts (``down_proj(act_fn(up_proj(x)))``).

    Clean sibling to :class:`GatedMoEExperts` and :class:`~easydel.layers.mlp.UngatedMLP`
    for architectures whose routed experts apply a single expansion projection followed by
    a pointwise activation (such as ``relu2`` / ``gelu`` in Amazon Ergo and Nemotron-H).

    Owns ``up_proj`` (:class:`ColumnParallelMoELinear`) and ``down_proj``
    (:class:`RowParallelMoELinear`) directly under ``up_proj.{weight,bias}`` and
    ``down_proj.{weight,bias}``, plus an optional per-expert ``post_expert_norm``
    (:class:`ExpertRMSNorm`).
    """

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
        """Initialize the stacked ungated-MLP expert bank.

        Args:
            config: Model configuration supplying ``hidden_size``,
                ``moe_intermediate_size`` / ``intermediate_size``,
                ``hidden_act``, ``initializer_range``, ``runtime_sharding_resolver``,
                and ``use_expert_tensor_mode``.
            num_experts: Number of routed experts in the stack.
            hidden_size: Optional input/output feature width override. Defaults
                to ``config.hidden_size`` (e.g. ``config.moe_expert_hidden_size``
                for LatentMoE).
            intermediate_size: Optional per-expert intermediate width override.
                Defaults to ``config.moe_intermediate_size`` when truthy, else
                ``config.intermediate_size``.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            kernel_init: Initializer for both projections. Defaults to
                ``normal(config.initializer_range)`` when ``initializer_range`` is
                present on ``config``, else ``normal()``.
            use_bias: Whether expert projections carry biases. Defaults to ``False``.
            hidden_act: Optional activation name override (e.g. Nemotron-H's
                ``config.mlp_hidden_act``). Ignored when ``act_fn`` is provided.
            act_fn: Optional activation callable overriding ``ACT2FN[hidden_act]``.
            activations_in_float32: When ``True``, compute ``act_fn`` in ``float32``
                and cast back to ``dtype`` before ``down_proj``.
            transpose_reform_weights: Forwarded to ``moe_down_projection_reform_param``
                for both ``up_proj`` and ``down_proj``. Set ``False`` when HF 3-D
                checkpoints are already stored in ``(E, in, out)`` layout (Ergo).
            use_post_expert_norm: When ``True``, instantiate ``self.post_expert_norm``
                as an :class:`ExpertRMSNorm` of shape ``(num_experts, hidden_size)``.
            apply_post_expert_norm: Whether :meth:`forward` applies
                ``self.post_expert_norm``; defaults to ``use_post_expert_norm``.
            post_expert_norm_eps: Epsilon for ``post_expert_norm``; defaults to
                ``getattr(config, "rms_norm_eps", 1e-6)``.
            post_expert_norm_dtype: Compute and storage dtype for ``post_expert_norm``
                (defaults to ``jnp.float32``).
            apply_logical_sharding_in_forward: When ``True``, applies
                ``HiddenStateSharding`` logical sharding constraints on input/output.
            checkpoint_names: Optional 4-tuple of remat checkpoint tags
                ``(up_name, act_name, down_name, output_name)``.
            rngs: SpecTrax random number generators.
        """
        from easydel.infra.utils import ACT2FN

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
        self.transpose_reform_weights = bool(transpose_reform_weights)
        self.apply_logical_sharding_in_forward = bool(apply_logical_sharding_in_forward)
        self.checkpoint_names = checkpoint_names
        self._apply_post_expert_norm = (
            bool(use_post_expert_norm) if apply_post_expert_norm is None else bool(apply_post_expert_norm)
        )

        if kernel_init is None:
            init_std = getattr(config, "initializer_range", None)
            kernel_init = (
                jax.nn.initializers.normal(float(init_std)) if init_std is not None else jax.nn.initializers.normal()
            )
        self.up_proj = ColumnParallelMoELinear(
            num_experts=self.num_experts,
            in_features=self.hidden_size,
            out_features=self.intermediate_size,
            rngs=rngs,
            kernel_init=kernel_init,
            use_bias=use_bias,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=self.num_experts,
            in_features=self.intermediate_size,
            out_features=self.hidden_size,
            rngs=rngs,
            kernel_init=kernel_init,
            use_bias=use_bias,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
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
        if act_fn is not None:
            self.act_fn = act_fn
        else:
            act_name = hidden_act if hidden_act is not None else config.hidden_act
            self.act_fn = ACT2FN[act_name]

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rules mapping 3-D HF ``experts.{up_proj,down_proj}`` tensors."""
        return {
            **moe_down_projection_reform_param(
                target_prefix="up_proj",
                source_prefix="up_proj",
                transpose_weight=self.transpose_reform_weights,
            ),
            **moe_down_projection_reform_param(
                target_prefix="down_proj",
                source_prefix="down_proj",
                transpose_weight=self.transpose_reform_weights,
            ),
        }

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply stacked ungated expert FFN on grouped tokens (``STANDARD_MOE`` path).

        Args:
            hidden_states: Routed token activations grouped by expert.
            group_sizes: Token count per expert.
            sorted_experts: Optional sorted expert indices.

        Returns:
            Expert output tensor with the same leading shape as ``hidden_states``.
        """
        if self.apply_logical_sharding_in_forward:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        up_tag, act_tag, down_tag, out_tag = (
            self.checkpoint_names if self.checkpoint_names is not None else (None, None, None, None)
        )
        up = self.up_proj(hidden_states, group_sizes, sorted_experts)
        if up_tag is not None:
            up = checkpoint_name(up, name=up_tag)
        if self.activations_in_float32:
            act = self.act_fn(up.astype(jnp.float32)).astype(self.dtype)
        else:
            act = self.act_fn(up)
        if act_tag is not None:
            act = checkpoint_name(act, name=act_tag)
        down = self.down_proj(act, group_sizes, sorted_experts)
        if down_tag is not None:
            down = checkpoint_name(down, name=down_tag)
        if self._apply_post_expert_norm and hasattr(self, "post_expert_norm"):
            if sorted_experts is None:
                sorted_experts = jnp.repeat(
                    jnp.arange(self.num_experts, dtype=jnp.int32),
                    group_sizes,
                    total_repeat_length=down.shape[0],
                )
            down = self.post_expert_norm(down, sorted_experts)
        if self.apply_logical_sharding_in_forward:
            down = apply_logical_sharding(
                down,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        if out_tag is not None:
            down = checkpoint_name(down, name=out_tag)
        return down
