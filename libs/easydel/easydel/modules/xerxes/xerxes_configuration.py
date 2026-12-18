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

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("xerxes")
class XerxesConfig(MoEDecoderConfig):
    """Configuration for Xerxes hybrid sliding-window MoE models."""

    model_type: str = "xerxes"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "hidden_act",
            "attention_bias",
            "mlp_bias",
            "attention_dropout",
            "num_experts",
            "moe_intermediate_size",
            "router_aux_loss_coef",
            "output_router_logits",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=256128,
        intermediate_size=16384,
        num_key_value_heads=8,
        head_dim=144,
        max_position_embeddings=16384,
        swish_run=False,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        num_local_experts=4,
        xe_moe=True,
        xe_kvnorm=False,
        xe_mlpnorm=False,
        window_pattern=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
        scan_layers=False,
    )

    def _finalize_config(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if self.layer_sliding_window(layer_idx) is not None else "full_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]

    def _post_super_init(self) -> None:
        self.cache_implementation = "hybrid"

    def layer_sliding_window(self, layer_idx: int) -> int | None:
        """Return the sliding-window size for ``layer_idx`` (or ``None`` for full attention)."""
        sliding_window = None
        if not self.xe_kvnorm:
            sliding_window = 4096 if layer_idx % 2 == 0 else None
        if self.window_pattern is not None:
            sliding_window = self.sliding_window if (layer_idx + 1) % self.window_pattern else None
        return sliding_window

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer attention mask details respecting ``layer_sliding_window``."""
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx in range(self.num_hidden_layers):
                mapping[layer_idx] = AttnMaskDetail(
                    mask_type=AttnMaskType.from_hf(self.layer_types[layer_idx]),
                    size=self.layer_sliding_window(layer_idx),
                )
        details = self._apply_loop_mask_details(mapping) or {}
        if self.is_looped and self.sliding_window is None:
            for slot_idx, (phys_idx, _loop_iter) in enumerate(self.loop_layer_schedule):
                if slot_idx in details and not self.is_full_attention_layer(phys_idx) and details[slot_idx].size is None:
                    details[slot_idx] = AttnMaskDetail(
                        mask_type=details[slot_idx].mask_type,
                        size=self.layer_sliding_window(phys_idx),
                        chunks=details[slot_idx].chunks,
                    )
        return details


__all__ = ["XerxesConfig"]
