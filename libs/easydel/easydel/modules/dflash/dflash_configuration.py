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

"""Configuration class for the DFlash block-diffusion speculative drafter."""

from __future__ import annotations

from easydel.infra.factory import register_config
from easydel.modules.dspark.dspark_configuration import DSparkConfig


@register_config("dflash")
class DFlashConfig(DSparkConfig):
    """Configuration for DFlash (DSpark configured without Markov/confidence heads)."""

    model_type = "dflash"

    def __init__(self, **kwargs):
        """Initialize :class:`DFlashConfig`."""
        kwargs.setdefault("markov_rank", 0)
        kwargs.setdefault("confidence_head_alpha", 0.0)
        kwargs.setdefault("confidence_head_with_markov", False)
        kwargs.setdefault("ce_loss_alpha", 1.0)
        kwargs.setdefault("l1_loss_alpha", 0.0)
        super().__init__(**kwargs)


__all__ = ("DFlashConfig",)
