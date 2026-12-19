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

"""Configuration class for the OLMo-3 hybrid sliding/full attention language model."""

import copy
import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig, validate_rope_scaling_dict


@register_config("olmo3")
class Olmo3Config(TextDecoderConfig):
    """Configuration for OLMo-3 with per-layer-type RoPE parameters and 3:1 sliding/full schedule."""

    model_type = "olmo3"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("head_dim", "mlp_bias"),
        vocab_size=50304,
        pad_token_id=1,
        bos_token_id=None,
        eos_token_id=50279,
        rms_norm_eps=1e-5,
        sliding_window=4096,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
        rope_parameters=None,
        rope_theta_is_shared=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        self._raw_rope_scaling = params.pop("rope_scaling")
        self._raw_rope_parameters = params.pop("rope_parameters")
        self._raw_rope_theta_is_shared = params.pop("rope_theta_is_shared")

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self.head_dim = self.hidden_size // self.num_attention_heads
        rope_scaling = self._rope_scaling_validation(self._raw_rope_scaling)
        rope_parameters = self._raw_rope_parameters
        rope_theta_is_shared = self._raw_rope_theta_is_shared
        del self._raw_rope_scaling, self._raw_rope_parameters, self._raw_rope_theta_is_shared

        self._resolve_layer_types(pattern="every_n", sliding_pattern=4)
        self._validate_layer_types()

        shared_rope = rope_scaling or {"rope_type": "default", "rope_theta": self.rope_theta}
        if rope_parameters is not None and not any(
            key in rope_parameters for key in ("sliding_attention", "full_attention")
        ):
            if rope_scaling is not None:
                rope_parameters = shared_rope
        self.rope_parameters = shared_rope if rope_parameters is None else rope_parameters
        self.rope_theta_is_shared = (
            rope_parameters is None or not any(key in rope_parameters for key in ("sliding_attention", "full_attention"))
            if rope_theta_is_shared is None
            else rope_theta_is_shared
        )
        self.validate_loop_config()

    def __setattr__(self, key, value):
        if key == "rope_parameters" and hasattr(self, "rope_theta_is_shared"):
            self.rope_theta_is_shared = isinstance(value, dict) and not any(
                layer_type in value for layer_type in ("sliding_attention", "full_attention")
            )
        super().__setattr__(key, value)
        if key == "rope_theta" and getattr(self, "rope_theta_is_shared", False):
            parameters = getattr(self, "rope_parameters", None)
            if isinstance(parameters, dict):
                super().__setattr__(
                    "rope_parameters",
                    {
                        layer_type: {**layer_parameters, "rope_theta": value}
                        for layer_type, layer_parameters in parameters.items()
                    },
                )

    def to_diff_dict(self) -> dict:
        """Serialize diff dict, always retaining ``rope_theta_is_shared`` provenance."""
        result = super().to_diff_dict()
        result["rope_theta_is_shared"] = self.rope_theta_is_shared
        return result

    def _normalize_rope_assignment(self, rope_parameters: dict) -> dict:
        layer_types = {"sliding_attention", "full_attention"}
        if rope_parameters and set(rope_parameters).issubset(layer_types):
            return {
                layer_type: self._normalize_rope_parameters_dict(
                    rope_parameters.get(layer_type) or {},
                    rope_theta=getattr(self, "rope_theta", 10000.0),
                )
                for layer_type in ("sliding_attention", "full_attention")
            }
        return super()._normalize_rope_assignment(rope_parameters)

    def _backfill_rope_parameters(self) -> None:
        super()._backfill_rope_parameters()
        parameters = getattr(self, "rope_parameters", None)
        if isinstance(parameters, dict) and "rope_type" in parameters:
            sliding_parameters = {
                key: parameters[key] for key in ("rope_theta", "partial_rotary_factor") if key in parameters
            }
            sliding_parameters.update(rope_type="default", type="default")
            object.__setattr__(
                self,
                "rope_parameters",
                {"sliding_attention": sliding_parameters, "full_attention": dict(parameters)},
            )

    def get_layer_rope_config(self, layer_type: str) -> "Olmo3Config":
        """Return a detached flat RoPE config view for ``layer_type``."""
        config = copy.copy(self)
        parameters = self.rope_parameters[layer_type]
        config.__dict__.update(
            rope_theta=parameters["rope_theta"],
            rope_parameters=dict(parameters),
            rope_scaling=dict(parameters),
        )
        return config

    @staticmethod
    def _rope_scaling_validation(rope_scaling: dict | None) -> dict | None:
        return validate_rope_scaling_dict(
            rope_scaling,
            allowed_types=("linear", "dynamic", "yarn", "llama3"),
            strict_gt=True,
            default_factor=None,
            normalize_keys=True,
        )

    def _validate_layer_types(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`layer_types` must have length equal to `num_hidden_layers` ({self.num_hidden_layers}), "
                f"got {len(self.layer_types)}"
            )
        valid_types = {"sliding_attention", "full_attention"}
        for idx, layer_type in enumerate(self.layer_types):
            if layer_type not in valid_types:
                raise ValueError(f"`layer_types[{idx}]` must be one of {valid_types}, got '{layer_type}'")
