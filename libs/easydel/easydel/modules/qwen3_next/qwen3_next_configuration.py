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

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("qwen3_next")
class Qwen3NextConfig(MoEDecoderConfig):
    """Configuration for Qwen3-Next hybrid GatedDeltaNet + full-attention MoE models."""

    model_type = "qwen3_next"
    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=5632,
        num_hidden_layers=48,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        max_position_embeddings=32768,
        partial_rotary_factor=0.25,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_attention_separate_proj=False,
        linear_attention_merged_split_proj=False,
        separate_mlp_gate_up_proj=False,
        use_tp_ring_mlp_column_matmul=False,
        use_tp_ring_full_attention_qkv_matmul=False,
        use_grouped_gdr_prefill=True,
        use_ragged_gdr=True,
        ragged_gdr_chunk_size=16,
        force_recurrent_scan_prefill=False,
        recurrent_scan_prefill_max_seq_len=64,
        force_dp_recurrent_scan_prefill=False,
        dp_recurrent_scan_prefill_max_seq_len=64,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts_per_tok=10,
        num_experts=512,
        norm_topk_prob=True,
        loop_mode="shared",
        loop_start_layer=None,
        loop_end_layer=None,
        loop_insert_layer=None,
        loop_core_num_layers=None,
        loop_source_start_layer=None,
        loop_core_layer_types=None,
        num_loop_iterations=1,
        loop_gate_type="scalar",
        loop_gate_init_biases=None,
        loop_use_iteration_embedding=False,
        loop_gate_stochastic_rounding=False,
        loop_kv_cache_mode="separate",
        loop_kv_sliding_window=128,
        loop_kv_overlap=True,
        loop_zero_init_residual_proj=True,
        loop_stop_gradient_prelude=False,
        loop_freeze_base_trunk=False,
        loop_bypass_core=False,
        loop_reentry_mode="none",
        loop_reentry_init_bias=0.0,
        loop_aux_step_loss_weight=0.0,
    )

    def _finalize_config(self) -> None:
        self._resolve_layer_types(pattern="hybrid_interval")
        if self.linear_attention_separate_proj and self.linear_attention_merged_split_proj:
            raise ValueError(
                "linear_attention_separate_proj and linear_attention_merged_split_proj are mutually exclusive"
            )
        self.separate_mlp_gate_up_proj = bool(self.separate_mlp_gate_up_proj)
        self.use_tp_ring_mlp_column_matmul = bool(self.use_tp_ring_mlp_column_matmul)
        self.use_tp_ring_full_attention_qkv_matmul = bool(self.use_tp_ring_full_attention_qkv_matmul)
        self.use_grouped_gdr_prefill = bool(self.use_grouped_gdr_prefill)
        self.mlp_only_layers = [] if self.mlp_only_layers is None else self.mlp_only_layers
        self._normalize_rope_scaling_type()

    def get_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Return loop mask details when looped execution is configured."""
        return self.get_loop_mask_details()

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return whether physical ``layer_idx`` uses standard full self-attention."""
        return self.physical_layer_type(layer_idx) == "full_attention"

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_d_inner(self) -> int:
        key_dim = self.linear_num_key_heads * self.linear_key_head_dim
        value_dim = self.linear_num_value_heads * self.linear_value_head_dim
        return key_dim * 2 + value_dim

    @property
    def linear_d_state(self) -> int:
        return self.linear_value_head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        if layer_idx >= self.num_hidden_layers:
            layer_idx = self.resolved_loop_source_start_layer + (layer_idx - self.num_hidden_layers)
        if layer_idx in self.mlp_only_layers:
            return False
        return (layer_idx + 1) % self.decoder_sparse_step == 0


__all__ = ["Qwen3NextConfig"]
