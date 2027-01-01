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

"""Dense causal depthwise 1D convolution adapter over eJKernel ``causal_conv1d``."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    causal_conv1d as ejkernel_causal_conv1d,  # noqa: F401
)
from ejkernel.modules import (
    causal_conv1d_split3 as ejkernel_causal_conv1d_split3,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = ("CausalConv1DOp", "CausalConv1DSplit3Op")

CausalConv1DOp = make_ejkernel_op(
    "CausalConv1DOp", "causal_conv1d", "ejkernel_causal_conv1d", module=__name__, pass_mesh_specs=True
)
CausalConv1DSplit3Op = make_ejkernel_op(
    "CausalConv1DSplit3Op",
    "causal_conv1d_split3",
    "ejkernel_causal_conv1d_split3",
    module=__name__,
    pass_mesh_specs=True,
)
