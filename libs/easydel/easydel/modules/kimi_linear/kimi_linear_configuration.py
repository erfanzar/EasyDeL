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

"""
Kimi Linear configuration class for EasyDeL.

This module provides the configuration class for Kimi Linear models (moonshotai),
which combine MLA (Multi-Latent Attention) with KDA (Kernel Delta Attention)
linear attention layers and MoE (Mixture of Experts).

References:
    - Kimi Linear: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct
"""

import typing

from easydel.caching.hybrid import FULL_ATTENTION, KDA_LINEAR_ATTENTION
from easydel.infra.base_module import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.layers import RopeConfig


@register_config("kimi_linear")
class KimiLinearConfig(EasyDeLBaseConfig):
    r"""
    Configuration class for Kimi Linear models.

    Kimi Linear combines:
    - MLA (Multi-Latent Attention) for full attention layers
    - KDA (Kernel Delta Attention) for linear attention layers
    - MoE (Mixture of Experts) with shared experts

    Args:
        vocab_size (`int`, *optional*, defaults to 163840):
            Vocabulary size of the Kimi Linear model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 11008):
            Dimension of the dense MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*):
            Number of key_value heads for GQA. Defaults to `num_attention_heads`.
        head_dim (`int`, *optional*):
            Dimension of each attention head. Defaults to `hidden_size // num_attention_heads`.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function.
        max_position_embeddings (`int`, *optional*, defaults to 2048):
            Maximum sequence length.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation for weight initialization.
        rms_norm_eps (`float`, *optional*, defaults to 1e-6):
            Epsilon for RMS normalization.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether to use KV cache.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End of stream token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie weight embeddings.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            Base period of RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            RoPE scaling configuration.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use bias in attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Attention dropout probability.

        MLA Parameters:
        q_lora_rank (`int`, *optional*):
            Rank for query LoRA projection in MLA.
        kv_lora_rank (`int`, *optional*):
            Rank for KV LoRA projection in MLA.
        qk_nope_head_dim (`int`, *optional*):
            Non-positional embedding dimension for Q/K in MLA.
        qk_rope_head_dim (`int`, *optional*):
            Positional embedding dimension for Q/K in MLA.
        v_head_dim (`int`, *optional*):
            Value head dimension in MLA.
        mla_use_nope (`bool`, *optional*, defaults to `False`):
            Whether to use nope (non-positional) embeddings in MLA.

        MoE Parameters:
        moe_intermediate_size (`int`, *optional*):
            Intermediate dimension for MoE experts.
        moe_renormalize (`bool`, *optional*, defaults to `True`):
            Whether to renormalize expert weights.
        moe_router_activation_func (`str`, *optional*, defaults to `"sigmoid"`):
            Router activation function ("sigmoid" or "softmax").
        num_experts (`int`, *optional*):
            Number of routed experts.
        num_experts_per_token (`int`, *optional*):
            Number of experts selected per token.
        num_shared_experts (`int`, *optional*, defaults to 0):
            Number of shared experts.
        routed_scaling_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor for routed expert outputs.
        first_k_dense_replace (`int`, *optional*, defaults to 0):
            Number of initial dense layers before MoE layers.
        moe_layer_freq (`int`, *optional*, defaults to 1):
            Frequency of MoE layers (every Nth layer uses MoE).
        use_grouped_topk (`bool`, *optional*, defaults to `True`):
            Whether to use grouped top-k selection.
        num_expert_group (`int`, *optional*, defaults to 1):
            Number of expert groups.
        topk_group (`int`, *optional*, defaults to 1):
            Number of groups to select in top-k.

        Linear Attention Parameters:
        num_nextn_predict_layers (`int`, *optional*, defaults to 0):
            Number of next-n prediction layers.
        linear_attn_config (`dict`, *optional*):
            Configuration for linear attention with keys:
            - `kda_layers`: List of layer indices using KDA (1-indexed)
            - `full_attn_layers`: List of layer indices using MLA (1-indexed)
            - Other KDA-specific parameters

        Kimi K3 Parameters:
        attn_res_block_size (`int`, *optional*):
            Enables Attention Residuals. Every `attn_res_block_size` layers a new block starts: the running prefix
            sum is stored as a block residual, and each sublayer input becomes a softmax-weighted mix of the stored
            block residuals and the current prefix sum (scored over RMS-normed candidates). `None` keeps the plain
            residual stream.
        activation_situ_beta (`float`, *optional*):
            Gate-branch saturation scale of the `"situ"` activation.
        activation_situ_linear_beta (`float`, *optional*):
            Linear-branch saturation scale of the `"situ"` activation (`None`/`0.0` disables the squash).
        routed_expert_hidden_size (`int`, *optional*):
            Latent width the routed experts operate in (LatentMoE).
        latent_moe_use_norm (`bool`, *optional*, defaults to `False`):
            Apply an RMSNorm to the down-projected LatentMoE latent.
    """

    model_type = "kimi_linear"
    keys_to_ignore_at_inference: typing.ClassVar = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 163840,
        hidden_size: int = 4096,
        head_dim: int | None = None,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        hidden_act: str = "silu",
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
        tie_word_embeddings: bool = False,
        moe_intermediate_size: int | None = None,
        moe_renormalize: bool = True,
        moe_router_activation_func: str = "sigmoid",
        num_experts: int | None = None,
        num_experts_per_token: int | None = None,
        num_shared_experts: int | None = 0,
        routed_scaling_factor: float = 1.0,
        first_k_dense_replace: int = 0,
        moe_layer_freq: int = 1,
        use_grouped_topk: bool = True,
        num_expert_group: int = 1,
        topk_group: int = 1,
        q_lora_rank: int | None = None,
        kv_lora_rank: int | None = 512,
        qk_nope_head_dim: int | None = 128,
        qk_rope_head_dim: int | None = 64,
        v_head_dim: int | None = 128,
        mla_use_nope: bool | None = True,
        num_nextn_predict_layers: int = 0,
        linear_attn_config: dict | None = None,
        max_position_embeddings: int = 2**16,
        attn_res_block_size: int | None = None,
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
        routed_expert_hidden_size: int | None = None,
        latent_moe_use_norm: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        output_router_logits: bool = False,
        **kwargs,
    ):
        """Initialise a :class:`KimiLinearConfig`.

        See the class docstring for the full parameter table. The constructor
        validates that, if ``moe_router_activation_func`` is provided, it is
        one of ``{"softmax", "sigmoid"}``. When ``linear_attn_config`` is
        supplied it must contain ``kda_layers`` and ``full_attn_layers``.
        ``layer_types`` is auto-populated from :meth:`get_layer_types` so the
        shared :class:`HybridCache` machinery can interleave full-attention
        (MLA) and linear-attention (KDA) layers correctly.

        Args:
            output_router_logits: Whether to return per-layer MoE router logits by default. Defaults to False.
            **kwargs: Forwarded to :class:`EasyDeLBaseConfig`.
        """
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.mla_use_nope = mla_use_nope

        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.moe_renormalize = moe_renormalize
        self.num_shared_experts = num_shared_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_router_activation_func = moe_router_activation_func
        assert self.moe_router_activation_func in ("softmax", "sigmoid")
        self.moe_intermediate_size = moe_intermediate_size
        self.first_k_dense_replace = first_k_dense_replace
        self.moe_layer_freq = moe_layer_freq
        self.use_grouped_topk = use_grouped_topk
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.max_position_embeddings = max_position_embeddings
        # Attention Residuals: every `attn_res_block_size` layers the model mixes
        # the running prefix sum with that block's residual through a softmax over
        # RMS-normed candidates. ``None`` keeps the plain residual stream.
        if attn_res_block_size is not None and (
            isinstance(attn_res_block_size, bool) or not isinstance(attn_res_block_size, int) or attn_res_block_size <= 0
        ):
            raise ValueError(f"`attn_res_block_size` must be a positive integer or None; got {attn_res_block_size!r}.")
        self.attn_res_block_size = attn_res_block_size
        # MLA projection bias / attention-probability dropout (read by the shared MLA builder and attention performer).
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.output_router_logits = output_router_logits
        # SITU gated activation parameters (``hidden_act="situ"``).
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        # LatentMoE: routed experts operate in their own latent width instead of
        # ``hidden_size``, with an optional norm on the down-projected latent.
        self.routed_expert_hidden_size = routed_expert_hidden_size
        self.latent_moe_use_norm = latent_moe_use_norm
        if linear_attn_config is not None:
            if linear_attn_config.get("full_attn_layers") is None:
                raise ValueError("`linear_attn_config` must define `full_attn_layers`.")
            if linear_attn_config.get("kda_layers") is None:
                # Kimi K3 ships only the full-attention indices; every remaining
                # layer is KDA. Derive the complement so downstream layer-type
                # dispatch and HybridCache see an explicit list either way.
                full = set(int(i) for i in linear_attn_config["full_attn_layers"])
                linear_attn_config = dict(linear_attn_config)
                linear_attn_config["kda_layers"] = [i for i in range(1, num_hidden_layers + 1) if i not in full]
        self.linear_attn_config = linear_attn_config
        # Held back from ``super().__init__``: the validator inherited from
        # transformers would run its generic ALLOWED_LAYER_TYPES check against
        # these entries and reject the KDA type the hybrid cache needs. Assign
        # and validate after, the same way DeepSeek-V4 handles its own types.
        layer_types = kwargs.pop("layer_types", None)
        if layer_types is not None:
            # transformers>=5.26 emits ``"linear_attention"`` for KDA layers in KimiLinearConfig.
            layer_types = [KDA_LINEAR_ATTENTION if t == "linear_attention" else t for t in layer_types]
        derived_types = [
            KDA_LINEAR_ATTENTION if i + 1 in (linear_attn_config or {}).get("kda_layers", []) else FULL_ATTENTION
            for i in range(num_hidden_layers)
        ]
        if layer_types is None:
            layer_types = derived_types
        elif linear_attn_config is not None and list(layer_types) != derived_types:
            raise ValueError("`layer_types` and `linear_attn_config` describe different attention schedules.")
        # Retain the legacy one-indexed lists as a synchronized view of the same schedule,
        # including explicit layer_types-only configurations used by AutoModel/cache callers.
        if linear_attn_config is not None or KDA_LINEAR_ATTENTION in layer_types:
            merged_linear = {
                **(linear_attn_config or {}),
                "kda_layers": [i + 1 for i, kind in enumerate(layer_types) if kind == KDA_LINEAR_ATTENTION],
                "full_attn_layers": [i + 1 for i, kind in enumerate(layer_types) if kind == FULL_ATTENTION],
            }
            # Propagate transformers>=5.26 top-level KDA geometry fields when not already present.
            if "head_dim" not in merged_linear and kwargs.get("linear_head_dim") is not None:
                merged_linear["head_dim"] = kwargs["linear_head_dim"]
            if "num_heads" not in merged_linear and kwargs.get("linear_num_heads") is not None:
                merged_linear["num_heads"] = kwargs["linear_num_heads"]
            if "short_conv_kernel_size" not in merged_linear and kwargs.get("linear_conv_kernel_dim") is not None:
                merged_linear["short_conv_kernel_size"] = kwargs["linear_conv_kernel_dim"]
            self.linear_attn_config = merged_linear

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.layer_types = list(layer_types)
        self.validate_layer_type()

    @property
    def is_mla(self) -> bool:
        """Check if model uses Multi-Latent Attention."""
        return (
            self.q_lora_rank is not None
            or self.kv_lora_rank is not None
            or self.qk_nope_head_dim is not None
            or self.qk_rope_head_dim is not None
            or self.v_head_dim is not None
            or self.mla_use_nope is True
        )

    @property
    def is_moe(self) -> bool:
        """Check if model uses Mixture of Experts."""
        return self.num_experts is not None

    @property
    def is_linear_attn(self) -> bool:
        """Check if model uses linear attention (KDA)."""
        return KDA_LINEAR_ATTENTION in self.layer_types

    def is_kda_layer(self, layer_idx: int) -> bool:
        """Check if a layer uses KDA linear attention (1-indexed in config).

        Args:
            layer_idx: Layer index (0-indexed).

        Returns:
            True if layer uses KDA, False otherwise.
        """
        return 0 <= layer_idx < self.num_hidden_layers and self.layer_types[layer_idx] == KDA_LINEAR_ATTENTION

    def is_mla_layer(self, layer_idx: int) -> bool:
        """Check if a layer uses MLA full attention (1-indexed in config).

        Args:
            layer_idx: Layer index (0-indexed).

        Returns:
            True if layer uses MLA, False otherwise.
        """
        return 0 <= layer_idx < self.num_hidden_layers and self.layer_types[layer_idx] == FULL_ATTENTION

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Check if a layer uses MoE.

        Args:
            layer_idx: Layer index (0-indexed).

        Returns:
            True if layer uses MoE, False otherwise.
        """
        return (
            self.num_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    def validate_layer_type(self):
        """Allow the KDA layer type the hybrid cache dispatches on.

        The validator inherited from transformers only knows its generic
        ``ALLOWED_LAYER_TYPES``, which has no entry for KDA. Kimi models emit
        :data:`KDA_LINEAR_ATTENTION` -- the same string
        :mod:`easydel.caching.hybrid` keys its per-layer state on -- so without
        this override any config carrying a ``linear_attn_config`` fails to
        construct. Mapping KDA onto the generic ``linear_attention`` instead
        would lose the distinction the cache needs to give those layers
        conv + recurrent state rather than KV pages.

        Raises:
            ValueError: On a length mismatch or an unknown layer type.
        """
        num_hidden_layers = getattr(self, "num_hidden_layers", None)
        layer_types = getattr(self, "layer_types", None)
        if num_hidden_layers is None or layer_types is None:
            return
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"`num_hidden_layers` ({num_hidden_layers}) must equal `len(layer_types)` ({len(layer_types)})."
            )
        allowed = (FULL_ATTENTION, KDA_LINEAR_ATTENTION)
        bad = sorted({t for t in layer_types if t not in allowed})
        if bad:
            raise ValueError(f"`layer_types` entries must be one of {allowed} for Kimi; got {bad}.")

    def get_layer_types(self) -> tuple[str, ...]:
        """Get layer types tuple for HybridCache initialization.

        Returns:
            Tuple of layer type strings ("full_attention" or "kda_linear_attention").
        """
        return tuple(self.layer_types)

    @property
    def q_head_dim(self) -> int:
        """Get query head dimension for MLA."""
        if self.qk_nope_head_dim is not None and self.qk_rope_head_dim is not None:
            return self.qk_nope_head_dim + self.qk_rope_head_dim
        return self.head_dim

    def get_rope_config(self) -> RopeConfig:
        """Return the RoPE scaling configuration used by the rotary builders.

        Returns:
            RopeConfig: Configuration honoring ``rope_scaling`` and inherited overrides.
        """
        return super()._get_rope_config()

    def _get_rope_config(self) -> RopeConfig:
        """Delegate the rotary-builder hook to the public configuration API."""
        return self.get_rope_config()
