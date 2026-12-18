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

"""Sharding and platform TypedDict schemas for ELM."""

from __future__ import annotations

import collections.abc
import typing as tp
from typing import Any, NotRequired, TypedDict

from spectrax import PartitionAxis

from easydel.infra.etils import EasyDeLBackends, EasyDeLPlatforms


class ShardingCfg(TypedDict, total=False):
    """Distributed mesh and tensor-partitioning configuration."""

    axis_dims: NotRequired[collections.abc.Sequence[int]]
    dcn_axis_dims: NotRequired[collections.abc.Sequence[int]]
    axis_names: NotRequired[collections.abc.Sequence[str]]
    partition_axis: NotRequired[PartitionAxis | None]
    shard_fns: NotRequired[collections.abc.Mapping[tuple, tp.Callable[..., Any]] | dict]
    auto_shard_model: NotRequired[bool]
    use_ring_of_experts: NotRequired[bool]
    fsdp_is_ep_bound: NotRequired[bool]
    sp_is_ep_bound: NotRequired[bool]


class PlatformCfg(TypedDict, total=False):
    """Hardware backend and platform selection configuration."""

    backend: NotRequired[EasyDeLBackends | None]
    platform: NotRequired[EasyDeLPlatforms | None]
