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

"""Configuration for Qwen3.5 text and multimodal models."""

import importlib.util
import typing
from collections.abc import Mapping

from easydel.infra.base_config import _LOOP_CONFIG_KEYS
from easydel.infra.base_module import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.modules.qwen3_next.qwen3_next_configuration import Qwen3NextConfig
from easydel.modules.qwen3_vl.qwen3_vl_configuration import Qwen3VLVisionConfig

from .rope_utils import normalize_rope_scaling_for_mrope


def _has_hf_qwen3_5_text_impl() -> bool:
    """Detect whether ``transformers`` ships native Qwen3.5 text modules.

    Returns:
        ``True`` iff ``transformers.models.qwen3_5.modeling_qwen3_5``
        can be located. Used by the registry to decide whether to
        defer to the upstream implementation or fall back to EasyDeL's
        own Qwen3-Next based class.
    """
    return importlib.util.find_spec("transformers.models.qwen3_5.modeling_qwen3_5") is not None


@register_config("qwen3_5_text")
class Qwen3_5TextConfig(Qwen3NextConfig):
    """
    Configuration objects inherit from [`Qwen3NextConfig`] and can be used to control the model outputs. Read
    the documentation from [`Qwen3NextConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 248320):
            Vocabulary size of the Qwen3.5 text model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimensionality of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimensionality of the dense MLP intermediate layer.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of decoder layers.
        num_attention_heads (`int`, *optional*, defaults to 16):
            Number of query attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 4):
            Number of key/value heads (GQA).
        head_dim (`int`, *optional*, defaults to 256):
            Dimensionality of each attention head.
        hidden_act (`str`, *optional*, defaults to ``"silu"``):
            Activation function in the MLP layers.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            Maximum sequence length the model supports.
        rms_norm_eps (`float`, *optional*, defaults to 1e-6):
            Epsilon for RMS normalisation layers.
        rope_theta (`float`, *optional*):
            Base period for rotary position embeddings. Resolved from ``rope_scaling``/``rope_parameters``
            if not set directly; falls back to 10000.0.
        partial_rotary_factor (`float`, *optional*, defaults to 0.25):
            Fraction of head dimension that uses rotary embeddings.
        layer_types (`list[str]`, *optional*):
            Per-layer attention type schedule (``"full_attention"`` or ``"linear_attention"``).
        full_attention_interval (`int`, *optional*, defaults to 4):
            Interval between full-attention layers when using hybrid attention.
        linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
            Kernel size for the convolutional component in linear attention layers.
        linear_key_head_dim (`int`, *optional*, defaults to 128):
            Key head dimension for linear attention layers.
        linear_value_head_dim (`int`, *optional*, defaults to 128):
            Value head dimension for linear attention layers.
        linear_num_key_heads (`int`, *optional*, defaults to 16):
            Number of key heads in linear attention layers.
        linear_num_value_heads (`int`, *optional*, defaults to 32):
            Number of value heads in linear attention layers.
        decoder_sparse_step (`int`, *optional*, defaults to 1):
            Sparse-step interval for MoE layers.
        moe_intermediate_size (`int`, *optional*, defaults to 512):
            Intermediate size for MoE expert MLPs.
        shared_expert_intermediate_size (`int`, *optional*, defaults to 512):
            Intermediate size for shared expert MLPs.
        num_experts_per_tok (`int`, *optional*, defaults to 8):
            Number of experts activated per token.
        num_experts (`int`, *optional*, defaults to 256):
            Total number of MoE experts.
        norm_topk_prob (`bool`, *optional*, defaults to ``True``):
            Whether to normalise top-k routing probabilities.
        output_router_logits (`bool`, *optional*, defaults to ``False``):
            Whether to output MoE router logits.
        router_aux_loss_coef (`float`, *optional*, defaults to 0.001):
            Coefficient for the MoE auxiliary load-balancing loss.
        mlp_only_layers (`list[int]`, *optional*):
            Layer indices that use dense MLPs instead of MoE. Defaults to all layers
            (Qwen3.5 text is dense).
        mtp_num_hidden_layers (`int`, *optional*, defaults to 0):
            Number of MTP decoder blocks. Qwen3.5 checkpoints ship 1 block
            per depth (DeepSeek-V3-style head). ``0`` disables the MTP head.
        mtp_use_dedicated_embeddings (`bool`, *optional*, defaults to ``False``):
            Whether the MTP head owns its own token embedding table. When
            ``False`` (the Qwen3.5 default), the MTP head reads embeddings
            from the main model's ``embed_tokens`` and projects through the
            shared LM head.
        mtp_loss_coef (`float`, *optional*, defaults to 0.3):
            Coefficient for the MTP auxiliary cross-entropy loss when
            summed with the main causal-LM loss during training.
        attn_output_gate (`bool`, *optional*, defaults to ``True``):
            Whether full-attention layers use a per-head sigmoid output
            gate (``q_proj`` outputs ``2 * num_heads * head_dim``; the
            second half drives the gate). Mirrors HF ``text_config.attn_output_gate``.
    """

    model_type = "qwen3_5_text"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        rope_theta: float | None = None,
        rope_scaling: dict | None = None,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        partial_rotary_factor: float = 0.25,
        layer_types: list[str] | None = None,
        full_attention_interval: int = 4,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        decoder_sparse_step: int = 1,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        num_experts_per_tok: int = 8,
        num_experts: int = 256,
        norm_topk_prob: bool = True,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        mlp_only_layers: list[int] | None = None,
        linear_attention_separate_proj: bool | None = None,
        linear_attention_merged_split_proj: bool = False,
        mtp_num_hidden_layers: int = 0,
        mtp_use_dedicated_embeddings: bool = False,
        mtp_loss_coef: float = 0.3,
        attn_output_gate: bool = True,
        loop_mode: str = "shared",
        loop_start_layer: int | None = None,
        loop_end_layer: int | None = None,
        loop_insert_layer: int | None = None,
        loop_core_num_layers: int | None = None,
        loop_source_start_layer: int | None = None,
        loop_core_layer_types: list[str] | None = None,
        num_loop_iterations: int = 1,
        loop_gate_type: str = "scalar",
        loop_gate_init_biases: list[float] | tuple[float, ...] | None = None,
        loop_use_iteration_embedding: bool = False,
        loop_gate_stochastic_rounding: bool = False,
        loop_kv_cache_mode: str = "separate",
        loop_kv_sliding_window: int = 128,
        loop_kv_overlap: bool = True,
        loop_zero_init_residual_proj: bool = True,
        loop_stop_gradient_prelude: bool = False,
        loop_freeze_base_trunk: bool = False,
        loop_bypass_core: bool = False,
        loop_reentry_mode: str = "none",
        loop_reentry_init_bias: float = 0.0,
        loop_aux_step_loss_weight: float = 0.0,
        **kwargs,
    ):
        """Initialize Qwen3.5 text config with hybrid attention and MoE parameters.

        See class docstring for detailed parameter descriptions.
        """
        rope_scaling = normalize_rope_scaling_for_mrope(rope_scaling or rope_parameters)
        if rope_theta is None and isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta")
        if rope_theta is None:
            rope_theta = 10000.0

        # Qwen3.5 text uses dense MLPs by default.
        if mlp_only_layers is None or len(mlp_only_layers) == 0:
            mlp_only_layers = list(range(num_hidden_layers))
        if linear_attention_separate_proj is None:
            linear_attention_separate_proj = _has_hf_qwen3_5_text_impl() and not linear_attention_merged_split_proj

        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            partial_rotary_factor=partial_rotary_factor,
            layer_types=layer_types,
            full_attention_interval=full_attention_interval,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            decoder_sparse_step=decoder_sparse_step,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            num_experts_per_tok=num_experts_per_tok,
            num_experts=num_experts,
            norm_topk_prob=norm_topk_prob,
            output_router_logits=output_router_logits,
            router_aux_loss_coef=router_aux_loss_coef,
            mlp_only_layers=mlp_only_layers,
            linear_attention_separate_proj=bool(linear_attention_separate_proj),
            linear_attention_merged_split_proj=linear_attention_merged_split_proj,
            loop_mode=loop_mode,
            loop_start_layer=loop_start_layer,
            loop_end_layer=loop_end_layer,
            loop_insert_layer=loop_insert_layer,
            loop_core_num_layers=loop_core_num_layers,
            loop_source_start_layer=loop_source_start_layer,
            loop_core_layer_types=loop_core_layer_types,
            num_loop_iterations=num_loop_iterations,
            loop_gate_type=loop_gate_type,
            loop_gate_init_biases=loop_gate_init_biases,
            loop_use_iteration_embedding=loop_use_iteration_embedding,
            loop_gate_stochastic_rounding=loop_gate_stochastic_rounding,
            loop_kv_cache_mode=loop_kv_cache_mode,
            loop_kv_sliding_window=loop_kv_sliding_window,
            loop_kv_overlap=loop_kv_overlap,
            loop_zero_init_residual_proj=loop_zero_init_residual_proj,
            loop_stop_gradient_prelude=loop_stop_gradient_prelude,
            loop_freeze_base_trunk=loop_freeze_base_trunk,
            loop_bypass_core=loop_bypass_core,
            loop_reentry_mode=loop_reentry_mode,
            loop_reentry_init_bias=loop_reentry_init_bias,
            loop_aux_step_loss_weight=loop_aux_step_loss_weight,
            **kwargs,
        )
        # Mirror HF naming for rope config interop.
        self.rope_parameters = rope_scaling

        #
        self.mtp_num_hidden_layers = int(mtp_num_hidden_layers)
        self.mtp_use_dedicated_embeddings = bool(mtp_use_dedicated_embeddings)
        self.mtp_loss_coef = float(mtp_loss_coef)
        self.attn_output_gate = bool(attn_output_gate)

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Indicate that no Qwen3.5 text decoder layer is sparse.

        The Qwen3.5 text variant is a dense Qwen3-Next derivative —
        every layer carries a standard SwiGLU MLP. Returning ``False``
        unconditionally suppresses MoE-specific code paths inherited
        from :class:`Qwen3NextConfig` (such as router auxiliary loss
        bookkeeping).

        Args:
            layer_idx: Decoder layer index (ignored).

        Returns:
            Always ``False``.
        """
        return False


@register_config("qwen3_5_vision")
class Qwen3_5VisionConfig(Qwen3VLVisionConfig):
    """
    Configuration for the Qwen3.5 vision encoder, inheriting from [`Qwen3VLVisionConfig`].

    Qwen3.5 does not use deepstack mergers, so ``deepstack_visual_indexes`` defaults to
    an empty list.  A bootstrap index of ``[0]`` is passed to the parent constructor to
    satisfy its initialisation requirements.

    Args:
        deepstack_visual_indexes (`list[int]`, *optional*):
            Indices of vision transformer layers whose outputs are used as deepstack
            embeddings.  Defaults to an empty list for Qwen3.5.
        **kwargs: Forwarded to :class:`Qwen3VLVisionConfig`.
    """

    model_type = "qwen3_5"
    base_config_key = "vision_config"

    def __init__(
        self,
        deepstack_visual_indexes: list[int] | None = None,
        **kwargs,
    ):
        """Initialize Qwen3.5 vision config with optional deepstack layer indexes.

        See class docstring for detailed parameter descriptions.
        """
        # Keep explicit empty list as empty (Qwen3.5 does not use deepstack mergers).
        requested_indexes = [] if deepstack_visual_indexes is None else list(deepstack_visual_indexes)
        bootstrap_indexes = requested_indexes if requested_indexes else [0]
        super().__init__(deepstack_visual_indexes=bootstrap_indexes, **kwargs)
        self.deepstack_visual_indexes = requested_indexes


@register_config("qwen3_5")
class Qwen3_5Config(EasyDeLBaseConfig):
    """
    Configuration for the Qwen3.5 multimodal (vision-language) model.

    Composes a :class:`Qwen3_5TextConfig` for the language backbone and a
    :class:`Qwen3_5VisionConfig` for the vision encoder.

    Args:
        text_config (`Mapping` or `Qwen3_5TextConfig`, *optional*):
            Text model sub-configuration. Instantiated from a dict if needed.
        vision_config (`Mapping` or `Qwen3_5VisionConfig`, *optional*):
            Vision encoder sub-configuration. Instantiated from a dict if needed.
        image_token_id (`int`, *optional*, defaults to 248056):
            Token id used to represent image placeholders in the input.
        video_token_id (`int`, *optional*, defaults to 248057):
            Token id used to represent video placeholders in the input.
        vision_start_token_id (`int`, *optional*, defaults to 248053):
            Token id marking the start of a vision span.
        vision_end_token_id (`int`, *optional*, defaults to 248054):
            Token id marking the end of a vision span.
        tie_word_embeddings (`bool`, *optional*, defaults to ``False``):
            Whether to tie input and output embedding weights.
    """

    model_type = "qwen3_5"
    sub_configs: typing.ClassVar = {
        "text_config": Qwen3_5TextConfig,
        "vision_config": Qwen3_5VisionConfig,
    }
    keys_to_ignore_at_inference: typing.ClassVar = ["past_key_values"]

    def __init__(
        self,
        text_config: Mapping[str, typing.Any] | Qwen3_5TextConfig | None = None,
        vision_config: Mapping[str, typing.Any] | Qwen3_5VisionConfig | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        """Initialize Qwen3.5 composite configuration with text and vision sub-configs.

        See class docstring for detailed parameter descriptions.
        """
        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**self._fix_parent_kws(text_config, kwargs))
        elif text_config is None:
            text_loop_kwargs = {k: v for k, v in kwargs.items() if k in _LOOP_CONFIG_KEYS}
            self.text_config = self.sub_configs["text_config"](**text_loop_kwargs)
        else:
            self.text_config = text_config

        if isinstance(vision_config, dict):
            vision_kwargs = {
                k: v for k, v in self._fix_parent_kws(vision_config, kwargs).items() if k not in _LOOP_CONFIG_KEYS
            }
            self.vision_config = self.sub_configs["vision_config"](**vision_kwargs)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, decoder: bool = True) -> Qwen3_5TextConfig:
        """Return the embedded text-decoder configuration.

        HuggingFace's PreTrainedConfig contract uses
        ``get_text_config`` to expose the language portion of a
        composite multimodal config. For Qwen3.5 the entire decoder
        side lives on :attr:`text_config`, so this accessor returns it
        directly. The ``decoder`` flag is accepted for protocol
        compatibility but ignored here because the model has no
        separate encoder text config.

        Args:
            decoder: Ignored — Qwen3.5 only owns a decoder text config.

        Returns:
            Qwen3_5TextConfig: ``self.text_config``.
        """
        return self.text_config  # pyright: ignore[reportReturnType]


__all__ = [
    "Qwen3_5Config",
    "Qwen3_5TextConfig",
    "Qwen3_5VisionConfig",
]
