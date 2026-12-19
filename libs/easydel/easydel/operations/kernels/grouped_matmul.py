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

"""Grouped matmul and fused MoE W8A8 operation adapters over eJKernel."""

from __future__ import annotations

from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    grouped_matmul as ejkernel_grouped_matmul,  # noqa: F401
)
from ejkernel.modules.operations import (
    grouped_matmul_channelwise as ejkernel_grouped_matmul_channelwise,  # noqa: F401
)
from ejkernel.modules.operations import (
    grouped_matmul_w8a8 as ejkernel_grouped_matmul_w8a8,  # noqa: F401
)
from ejkernel.modules.operations import (
    moe_decode_fused_w8a8 as ejkernel_moe_decode_fused_w8a8,  # noqa: F401
)
from ejkernel.modules.operations import (
    shared_expert_w8a8 as ejkernel_shared_expert_w8a8,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = (
    "GroupedMatmulChannelwiseOp",
    "GroupedMatmulOp",
    "GroupedMatmulW8A8Op",
    "MoeDecodeFusedW8A8Op",
    "SharedExpertW8A8Op",
)

GroupedMatmulOp = make_ejkernel_op(
    "GroupedMatmulOp",
    "grouped_matmul",
    "ejkernel_grouped_matmul",
    module=__name__,
    pass_mesh_specs=True,
    kw_transforms={"fuse_act_params": lambda p: tuple(float(v) for v in (p or ()))},
)
GroupedMatmulChannelwiseOp = make_ejkernel_op(
    "GroupedMatmulChannelwiseOp",
    "grouped_matmul_channelwise",
    "ejkernel_grouped_matmul_channelwise",
    module=__name__,
    pass_cfg=False,
    default_platform="xla",
    coerce_auto_to_default=True,
)
GroupedMatmulW8A8Op = make_ejkernel_op(
    "GroupedMatmulW8A8Op",
    "grouped_matmul_w8a8",
    "ejkernel_grouped_matmul_w8a8",
    module=__name__,
    pass_platform=False,
    pass_cfg=False,
)
MoeDecodeFusedW8A8Op = make_ejkernel_op(
    "MoeDecodeFusedW8A8Op",
    "moe_decode_fused_w8a8",
    "ejkernel_moe_decode_fused_w8a8",
    module=__name__,
)
SharedExpertW8A8Op = make_ejkernel_op(
    "SharedExpertW8A8Op",
    "shared_expert_w8a8",
    "ejkernel_shared_expert_w8a8",
    module=__name__,
)
