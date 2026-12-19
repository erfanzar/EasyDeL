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

"""Declarative sparse MoE block base classes built on :class:`BaseMoeModule`.

Unifies the standard MoE block boilerplate repeated across EasyDeL's sparse
Mixture-of-Experts families: router construction, expert stack construction,
optional always-on (or sigmoid-gated) shared expert construction, grouped top-k
hook binding, expert kernel extraction (fused ``gate_up_proj``, split
``wi``/``wu``, or ungated ``up_proj``), and :meth:`BaseMoeModule.moe_call`
dispatch.

Subclasses configure exact ``spx.Module`` attribute names (``_gate_attr``,
``_experts_attr``, ``_shared_expert_attr``, ``_shared_expert_gate_attr``) and
override focused hooks so every model family preserves bit-for-bit identical
checkpoint parameter paths, ``reform_param`` rules, and forward numerics.
"""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float
from spectrax import apply_logical_sharding, common_types

from easydel.layers.linears import ColumnParallelLinear

from ._communication_utils import MoeFusedHooks, MoeLoadBalancingStrategy, MoeRoutingStrategy
from ._moe_module import BaseMoeModule
from ._routing import GroupScore, ScoreFn, moe_group_topk_select

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

__all__ = (
    "SharedExpertMoeBlock",
    "StandardSparseMoeBlock",
)


def _identity_logits(x: Array) -> Array:
    """Pass raw router logits unchanged when ``select_hook`` handles scoring."""
    return x


def _maybe_bias_value(proj: spx.Module | None) -> Array | None:
    """Return the raw bias array from a projection if present."""
    if proj is None:
        return None
    bias = getattr(proj, "bias", None)
    if bias is None:
        return None
    return getattr(bias, "value", bias)


class StandardSparseMoeBlock(BaseMoeModule):
    """Declarative sparse Mixture-of-Experts block over :class:`BaseMoeModule`.

    Subclasses set class attributes for exact submodule names, config field
    names, routing/load-balancing strategies, and expert projection layout, and
    override ``_build_*`` / ``_get_runtime_hooks`` / ``_get_extra_moe_call_kwargs``
    only where family-specific behavior is needed.
    """

    _gate_attr: str = "gate"
    _experts_attr: str = "experts"

    _num_experts_attr: str = "num_experts"
    _top_k_attr: str = "num_experts_per_tok"
    _hidden_size_attr: str = "hidden_size"
    _lbl_coef_attr: str | None = "router_aux_loss_coef"
    _rzl_coef_attr: str | None = "router_z_loss_coef"
    _initializer_range_attr: str = "initializer_range"

    _routing_strategy: MoeRoutingStrategy = MoeRoutingStrategy.TOP_K
    _routing_strategy_from_norm_topk: bool = False
    _load_balancing_strategy: MoeLoadBalancingStrategy = MoeLoadBalancingStrategy.STANDARD

    _gate_class: type[spx.Module] | None = None
    _gate_takes_layer_idx: bool = False
    _gate_use_bias: bool = False
    _gate_sharding_layout: tp.Any = None
    _gate_kernel_init_from_config: bool = True

    _experts_class: type[spx.Module] | None = None
    _experts_takes_layer_idx: bool = False
    _experts_intermediate_size_attr: str | None = None

    _gate_up_proj_attr: str | None = "gate_up_proj"
    _wi_proj_attr: str | None = None
    _wu_proj_attr: str | None = None
    _down_proj_attr: str = "down_proj"
    _gated_experts: bool = True
    _pass_expert_biases: bool = False

    _identity_normalize_gate_logits: bool = False
    _apply_output_sharding: bool = False
    _checkpoint_output_names: tuple[str | None, str | None] = ("moe_expert_output", "moe_router_logits")
    _pass_layer_idx_to_moe_call: bool = False

    _default_dtype: jnp.dtype = jnp.bfloat16
    _default_param_dtype: jnp.dtype = jnp.bfloat16
    _default_precision: jax.lax.PrecisionLike = None

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype | None = None,
        param_dtype: jnp.dtype | None = None,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize the router, expert stack, and MoE routing configuration."""
        if dtype is None:
            dtype = self._default_dtype
        if param_dtype is None:
            param_dtype = self._default_param_dtype
        if precision is None and self._default_precision is not None:
            precision = self._default_precision

        super().__init__(
            config=config,
            n_routed_experts=self._resolve_num_experts(config),
            num_experts_per_tok=self._resolve_top_k(config),
            hidden_size=self._resolve_hidden_size(config),
            lbl_coef=getattr(config, self._lbl_coef_attr, None) if self._lbl_coef_attr else None,
            rzl_coef=getattr(config, self._rzl_coef_attr, None) if self._rzl_coef_attr else None,
            routing_strategy=self._resolve_routing_strategy(config),
            load_balancing_strategy=self._resolve_load_balancing_strategy(config),
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        if layer_idx is not None:
            self.layer_idx = layer_idx

        setattr(self, self._gate_attr, self._build_gate(config, dtype, param_dtype, precision, rngs))
        setattr(self, self._experts_attr, self._build_experts(config, dtype, param_dtype, precision, rngs))

        if self._identity_normalize_gate_logits:
            self.moe_hooks = self.moe_hooks.replace(normalize_gate_logits=_identity_logits)

        self._post_init(config, dtype, param_dtype, precision, rngs)

    def _resolve_num_experts(self, config: EasyDeLBaseConfig) -> int:
        """Resolve total number of routed experts from ``config``."""
        return int(getattr(config, self._num_experts_attr))

    def _resolve_top_k(self, config: EasyDeLBaseConfig) -> int:
        """Resolve experts selected per token from ``config``."""
        return int(getattr(config, self._top_k_attr))

    def _resolve_hidden_size(self, config: EasyDeLBaseConfig) -> int:
        """Resolve model hidden width from ``config``."""
        return int(getattr(config, self._hidden_size_attr))

    def _resolve_routing_strategy(self, config: EasyDeLBaseConfig) -> MoeRoutingStrategy:
        """Resolve :class:`MoeRoutingStrategy` for ``BaseMoeModule``."""
        if self._routing_strategy_from_norm_topk:
            return (
                MoeRoutingStrategy.TOP_K if getattr(config, "norm_topk_prob", False) else MoeRoutingStrategy.TOP_K_NDIV
            )
        return self._routing_strategy

    def _resolve_load_balancing_strategy(self, config: EasyDeLBaseConfig) -> MoeLoadBalancingStrategy:
        """Resolve :class:`MoeLoadBalancingStrategy` for ``BaseMoeModule``."""
        del config
        return self._load_balancing_strategy

    def _build_gate(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the router module assigned to ``self.<_gate_attr>``."""
        if self._gate_class is not None:
            kwargs: dict[str, tp.Any] = {
                "config": config,
                "dtype": dtype,
                "param_dtype": param_dtype,
                "precision": precision,
                "rngs": rngs,
            }
            if self._gate_takes_layer_idx:
                kwargs["layer_idx"] = getattr(self, "layer_idx", None)
            return self._gate_class(**kwargs)
        init_std = getattr(config, self._initializer_range_attr, None)
        kernel_init = (
            jax.nn.initializers.normal(float(init_std))
            if self._gate_kernel_init_from_config and init_std is not None
            else jax.nn.initializers.normal()
        )
        kwargs = {
            "use_bias": self._gate_use_bias,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
            "kernel_init": kernel_init,
        }
        if self._gate_sharding_layout is not None:
            kwargs["sharding_layout"] = self._gate_sharding_layout
        return ColumnParallelLinear(self._resolve_hidden_size(config), self._resolve_num_experts(config), **kwargs)

    def _build_experts(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the expert stack assigned to ``self.<_experts_attr>``."""
        assert self._experts_class is not None, (
            f"{type(self).__name__} must set _experts_class or override _build_experts"
        )
        kwargs: dict[str, tp.Any] = {
            "config": config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        if self._experts_takes_layer_idx:
            kwargs["layer_idx"] = getattr(self, "layer_idx", None)
        if self._experts_intermediate_size_attr is not None:
            kwargs["intermediate_size"] = getattr(config, self._experts_intermediate_size_attr)
        return self._experts_class(**kwargs)

    def _post_init(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Optional hook called at the end of ``__init__``."""

    def _get_runtime_hooks(self, hidden_states: Array) -> MoeFusedHooks | None:
        """Return per-call ``MoeFusedHooks`` override (e.g. binding live bias parameters)."""
        del hidden_states
        return None

    def _make_group_topk_hooks(
        self,
        *,
        score_fn: ScoreFn = "sigmoid",
        group_score: GroupScore = "topk_sum",
        use_bias: bool = True,
        bias_attr: str = "e_score_correction_bias",
        n_group: int | None = None,
        topk_group: int | None = None,
        group_topk_k: int | None = None,
        norm_topk_prob: bool | None = None,
        routed_scaling_factor: float | None = None,
        norm_eps: float = 1e-20,
    ) -> MoeFusedHooks:
        """Build live ``MoeFusedHooks`` backed by :func:`moe_group_topk_select`.

        Reads the gate's ``e_score_correction_bias.value`` dynamically at call
        time so trained or updated load-balancing biases are never frozen.
        """
        gate = getattr(self, self._gate_attr)
        bias = None
        if use_bias and hasattr(gate, bias_attr):
            bias_param = getattr(gate, bias_attr)
            bias = getattr(bias_param, "value", bias_param)
        resolved_n_group = int(getattr(self.config, "n_group", 1)) if n_group is None else int(n_group)
        resolved_topk_group = int(getattr(self.config, "topk_group", 1)) if topk_group is None else int(topk_group)
        if group_topk_k is None:
            group_topk_k = min(2, self.n_routed_experts // max(resolved_n_group, 1))
        resolved_norm = (
            bool(getattr(self.config, "norm_topk_prob", True)) if norm_topk_prob is None else bool(norm_topk_prob)
        )
        resolved_scale = (
            float(getattr(self.config, "routed_scaling_factor", 1.0))
            if routed_scaling_factor is None
            else float(routed_scaling_factor)
        )
        return self.moe_hooks.replace(
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=self.n_routed_experts,
                score_fn=score_fn,
                e_score_correction_bias=bias,
                n_group=resolved_n_group,
                topk_group=resolved_topk_group,
                group_topk_k=group_topk_k,
                group_score=group_score,
                norm_topk_prob=resolved_norm,
                routed_scaling_factor=resolved_scale,
                norm_eps=norm_eps,
            )
        )

    def _get_ffn_activation(self) -> tp.Callable[..., Array] | None:
        """Return optional custom binary FFN activation ``(w0, w1) -> intermediate``."""
        return None

    def _get_act_fn(self, experts: spx.Module) -> tp.Callable[[Array], Array]:
        """Return pointwise activation callable forwarded to ``moe_call``."""
        return experts.act_fn

    def _get_shared_expert_callable(self) -> spx.Module | tp.Callable[[Array], Array] | None:
        """Return optional shared expert module/callable forwarded to ``moe_call``."""
        return None

    def _extract_expert_kernels(self, experts: spx.Module) -> dict[str, tp.Any]:
        """Extract kernel (and optional bias) arguments for :meth:`BaseMoeModule.moe_call`."""
        down_proj = getattr(experts, self._down_proj_attr)
        kwargs: dict[str, tp.Any] = {"wd_kernel": down_proj.kernel_view()}
        if self._pass_expert_biases:
            wd_bias = _maybe_bias_value(down_proj)
            if wd_bias is not None:
                kwargs["wd_bias"] = wd_bias

        if self._gate_up_proj_attr is not None:
            gate_up_proj = getattr(experts, self._gate_up_proj_attr)
            kwargs["gate_up_kernel"] = gate_up_proj.kernel_view()
            if self._pass_expert_biases:
                gu_bias = _maybe_bias_value(gate_up_proj)
                if gu_bias is not None:
                    kwargs["gate_up_bias"] = gu_bias
        else:
            assert self._wi_proj_attr is not None, f"{type(self).__name__} must set _gate_up_proj_attr or _wi_proj_attr"
            wi_proj = getattr(experts, self._wi_proj_attr)
            kwargs["wi_kernel"] = wi_proj.kernel_view()
            if self._pass_expert_biases:
                wi_bias = _maybe_bias_value(wi_proj)
                if wi_bias is not None:
                    kwargs["wi_bias"] = wi_bias
            if self._wu_proj_attr is not None:
                wu_proj = getattr(experts, self._wu_proj_attr)
                kwargs["wu_kernel"] = wu_proj.kernel_view()
                if self._pass_expert_biases:
                    wu_bias = _maybe_bias_value(wu_proj)
                    if wu_bias is not None:
                        kwargs["wu_bias"] = wu_bias
        return kwargs

    def _get_extra_moe_call_kwargs(self, hidden_states: Array) -> dict[str, tp.Any]:
        """Return extra keyword arguments for :meth:`BaseMoeModule.moe_call`."""
        del hidden_states
        return {}

    def _prepare_input(self, hidden_states: Array) -> Array:
        """Optional input transform prior to ``moe_call`` (e.g. jitter noise)."""
        return hidden_states

    def _postprocess_output(self, out: Array, router_logits: Array, hidden_states: Array) -> tuple[Array, Array]:
        """Optional output sharding and checkpoint tagging after ``moe_call``."""
        del hidden_states
        if self._apply_output_sharding:
            out = apply_logical_sharding(
                out,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        out_tag, router_tag = self._checkpoint_output_names
        if out_tag is not None:
            out = checkpoint_name(out, out_tag)
        if router_tag is not None:
            router_logits = checkpoint_name(router_logits, router_tag)
        return out, router_logits

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Route tokens through experts and return ``(hidden_states, router_logits)``."""
        moe_input = self._prepare_input(hidden_states)
        gate = getattr(self, self._gate_attr)
        experts = getattr(self, self._experts_attr)

        call_kwargs: dict[str, tp.Any] = {
            "hidden_state": moe_input,
            "gate_layer": gate,
            "expert_layer": experts,
            "act_fn": self._get_act_fn(experts),
            "gated": self._gated_experts,
            **self._extract_expert_kernels(experts),
        }
        ffn_act = self._get_ffn_activation()
        if ffn_act is not None:
            call_kwargs["ffn_activation"] = ffn_act
        hooks = self._get_runtime_hooks(moe_input)
        if hooks is not None:
            call_kwargs["hooks"] = hooks
        shared_expert = self._get_shared_expert_callable()
        if shared_expert is not None:
            call_kwargs["shared_expert"] = shared_expert
        if self._pass_layer_idx_to_moe_call and hasattr(self, "layer_idx"):
            call_kwargs["layer_idx"] = self.layer_idx
        extra = self._get_extra_moe_call_kwargs(moe_input)
        if extra:
            call_kwargs.update(extra)

        out, router_logits = self.moe_call(**call_kwargs)
        return self._postprocess_output(out, router_logits, hidden_states)


class SharedExpertMoeBlock(StandardSparseMoeBlock):
    """Sparse MoE block with an always-on (optionally sigmoid-gated) shared expert.

    Preserves exact submodule attribute paths via ``_shared_expert_attr`` (e.g.
    ``"shared_experts"`` or ``"shared_expert"``) and optional
    ``_shared_expert_gate_attr`` (e.g. ``"shared_expert_gate"``).
    """

    _shared_expert_attr: str = "shared_experts"
    _shared_expert_class: type[spx.Module] | None = None
    _shared_expert_intermediate_size_attr: str | None = None
    _shared_expert_count_attr: str | None = None
    _shared_expert_unit_size_attr: str = "moe_intermediate_size"
    _shared_expert_optional: bool = False

    _shared_expert_gate_attr: str | None = None
    _shared_expert_gate_use_bias: bool = False
    _shared_expert_gate_sharding_layout: tp.Any = None
    _shared_expert_gate_fp32_combine: bool = False

    def _post_init(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Construct the shared expert and optional sigmoid shared-expert gate."""
        if self._should_create_shared_expert(config):
            setattr(
                self,
                self._shared_expert_attr,
                self._build_shared_expert(config, dtype, param_dtype, precision, rngs),
            )
            if self._shared_expert_gate_attr is not None:
                setattr(
                    self,
                    self._shared_expert_gate_attr,
                    self._build_shared_expert_gate(config, dtype, param_dtype, precision, rngs),
                )

    def _should_create_shared_expert(self, config: EasyDeLBaseConfig) -> bool:
        """Return whether to instantiate the shared expert for ``config``."""
        if not self._shared_expert_optional:
            return True
        if self._shared_expert_count_attr is not None:
            count = getattr(config, self._shared_expert_count_attr, None)
            return count is not None and int(count) > 0
        if self._shared_expert_intermediate_size_attr is not None:
            size = getattr(config, self._shared_expert_intermediate_size_attr, None)
            return size is not None and int(size) > 0
        return True

    def _resolve_shared_expert_intermediate_size(self, config: EasyDeLBaseConfig) -> int | None:
        """Resolve the intermediate width of the shared expert."""
        if self._shared_expert_intermediate_size_attr is not None:
            size = getattr(config, self._shared_expert_intermediate_size_attr, None)
            return None if size is None else int(size)
        if self._shared_expert_count_attr is not None:
            count = getattr(config, self._shared_expert_count_attr, None)
            if count is not None:
                return int(getattr(config, self._shared_expert_unit_size_attr)) * int(count)
        return None

    def _build_shared_expert(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the shared expert module."""
        assert self._shared_expert_class is not None, (
            f"{type(self).__name__} must set _shared_expert_class or override _build_shared_expert"
        )
        kwargs: dict[str, tp.Any] = {
            "config": config,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
        }
        inter_size = self._resolve_shared_expert_intermediate_size(config)
        if inter_size is not None:
            kwargs["intermediate_size"] = inter_size
        return self._shared_expert_class(**kwargs)

    def _build_shared_expert_gate(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> spx.Module:
        """Construct the scalar sigmoid gate for the shared expert."""
        init_std = getattr(config, self._initializer_range_attr, None)
        kernel_init = (
            jax.nn.initializers.normal(float(init_std))
            if self._gate_kernel_init_from_config and init_std is not None
            else jax.nn.initializers.normal()
        )
        kwargs: dict[str, tp.Any] = {
            "use_bias": self._shared_expert_gate_use_bias,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "rngs": rngs,
            "kernel_init": kernel_init,
        }
        if self._shared_expert_gate_sharding_layout is not None:
            kwargs["sharding_layout"] = self._shared_expert_gate_sharding_layout
        return ColumnParallelLinear(self._resolve_hidden_size(config), 1, **kwargs)

    def _get_shared_expert_callable(self) -> spx.Module | tp.Callable[[Array], Array] | None:
        """Return the shared expert module or gated shared-expert callable for ``moe_call``."""
        shared = getattr(self, self._shared_expert_attr, None)
        if shared is None:
            return None
        if self._shared_expert_gate_attr is not None:
            gate = getattr(self, self._shared_expert_gate_attr, None)
            if gate is not None:
                return self.gated_shared_expert_call(
                    shared,
                    gate,
                    fp32_combine=self._shared_expert_gate_fp32_combine,
                )
        return shared
