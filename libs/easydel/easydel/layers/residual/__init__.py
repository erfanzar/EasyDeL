# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Multi-stream residual connections (gated, manifold, block-attention, and orthogonal)."""

from ._attention import BlockAttentionResidual, LoopMessageAttentionResidual, LoopMessageGate
from ._gated import GatedResidual, expand_streams, inject_streams
from ._manifold import (
    HyperStreamSharding,
    ManifoldHyperConnection,
    ManifoldHyperConnectionConfig,
    ManifoldHyperHead,
    MeanHyperHead,
    manifold_collapse,
    manifold_residual_write,
    mean_hyper_head,
)
from ._orthogonal import OrthogonalResidualGate

__all__ = (
    "BlockAttentionResidual",
    "GatedResidual",
    "HyperStreamSharding",
    "LoopMessageAttentionResidual",
    "LoopMessageGate",
    "ManifoldHyperConnection",
    "ManifoldHyperConnectionConfig",
    "ManifoldHyperHead",
    "MeanHyperHead",
    "OrthogonalResidualGate",
    "expand_streams",
    "inject_streams",
    "manifold_collapse",
    "manifold_residual_write",
    "mean_hyper_head",
)
