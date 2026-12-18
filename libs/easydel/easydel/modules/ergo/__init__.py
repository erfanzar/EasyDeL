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

"""Amazon Ergo: Hybrid Sliding/Global-NoPE Attention and ReLU² Sparse MoE Architecture."""

from .ergo_configuration import ErgoConfig
from .modeling_ergo import ErgoForCausalLM, ErgoModel


def _register_with_transformers() -> None:
    """Register ``model_type="ergo"`` with ``transformers.AutoConfig`` if absent.

    Allows ``AutoConfig.from_pretrained`` and checkpoint conversion against
    ``Amazon-FMR/Ergo*`` on ``transformers`` versions prior to upstream PR #51575.
    On builds that already ship ``ErgoConfig`` (or on repeat imports),
    ``AutoConfig.register`` raises and is safely ignored.
    """
    try:
        from transformers import AutoConfig

        AutoConfig.register("ergo", ErgoConfig)
    except Exception:
        pass


_register_with_transformers()

__all__ = (
    "ErgoConfig",
    "ErgoForCausalLM",
    "ErgoModel",
)
