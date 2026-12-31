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

"""Stateless training operation adapters over eJKernel (RMSNorm, GatedResidual, QSA, Fused CE)."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    fused_cross_entropy as ejkernel_fused_cross_entropy,  # noqa: F401
)
from ejkernel.modules import (
    gated_residual_inject as ejkernel_gated_residual_inject,  # noqa: F401
)
from ejkernel.modules import (
    gated_residual_inject_rms_norm as ejkernel_gated_residual_inject_rms_norm,  # noqa: F401
)
from ejkernel.modules import (
    gated_residual_mix_mean as ejkernel_gated_residual_mix_mean,  # noqa: F401
)
from ejkernel.modules import (
    qsa_block_sparse_attention as ejkernel_qsa_block_sparse_attention,  # noqa: F401
)
from ejkernel.modules import (
    qsa_block_topk_select as ejkernel_qsa_block_topk_select,  # noqa: F401
)
from ejkernel.modules import (
    rms_norm as ejkernel_rms_norm,  # noqa: F401
)
from ejkernel.modules import (
    rms_norm_gated as ejkernel_rms_norm_gated,  # noqa: F401
)

from ._common import make_ejkernel_op

_OP_SPECS = (
    ("FusedCrossEntropyOp", "fused_cross_entropy"),
    ("GatedResidualInjectOp", "gated_residual_inject"),
    ("GatedResidualInjectRmsNormOp", "gated_residual_inject_rms_norm"),
    ("GatedResidualMixMeanOp", "gated_residual_mix_mean"),
    ("QsaBlockSparseAttentionOp", "qsa_block_sparse_attention"),
    ("QsaBlockTopKSelectOp", "qsa_block_topk_select"),
    ("RmsNormGatedOp", "rms_norm_gated"),
    ("RmsNormOp", "rms_norm"),
)

__all__ = tuple(cls_name for cls_name, _ in _OP_SPECS)

for _cls_name, _op_name in _OP_SPECS:
    globals()[_cls_name] = make_ejkernel_op(
        _cls_name, _op_name, f"ejkernel_{_op_name}", module=__name__, pass_mesh_specs=True
    )
