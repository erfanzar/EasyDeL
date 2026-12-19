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
"""REINFORCE++ trainer backed by GRPO."""

from __future__ import annotations

from easydel.utils import Registry

from ..group_relative_policy_optimization import GRPOTrainer
from .reinforce_plus_plus_config import ReinforcePlusPlusConfig


@Registry.register("trainer", "reinforce_plus_plus")
class ReinforcePlusPlusTrainer(GRPOTrainer):
    """REINFORCE++ trainer with global-batch advantage standardization and ``k2`` KL (arXiv:2501.03262)."""

    arguments: ReinforcePlusPlusConfig
    _required_config = ReinforcePlusPlusConfig
