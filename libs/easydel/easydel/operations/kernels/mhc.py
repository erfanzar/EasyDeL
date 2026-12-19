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

"""Manifold Hyper-Connection (mHC) and Sinkhorn-Knopp operation adapters over eJKernel."""

from __future__ import annotations

from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    mhc_coefficients as ejkernel_mhc_coefficients,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_collapse as ejkernel_mhc_collapse,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_decode_read as ejkernel_mhc_decode_read,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_decode_write as ejkernel_mhc_decode_write,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_expand as ejkernel_mhc_expand,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_prefill_project as ejkernel_mhc_prefill_project,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_prefill_read as ejkernel_mhc_prefill_read,  # noqa: F401
)
from ejkernel.modules.operations import (
    mhc_prefill_write as ejkernel_mhc_prefill_write,  # noqa: F401
)
from ejkernel.modules.operations import (
    sinkhorn_knopp as ejkernel_sinkhorn_knopp,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = (
    "MHCCoefficientsOp",
    "MHCCollapseOp",
    "MHCDecodeReadOp",
    "MHCDecodeWriteOp",
    "MHCExpandOp",
    "MHCPrefillProjectOp",
    "MHCPrefillReadOp",
    "MHCPrefillWriteOp",
    "SinkhornKnoppOp",
)

MHCCollapseOp = make_ejkernel_op(
    "MHCCollapseOp", "mhc_collapse", "ejkernel_mhc_collapse", module=__name__, pass_mesh_specs=True
)
MHCExpandOp = make_ejkernel_op("MHCExpandOp", "mhc_expand", "ejkernel_mhc_expand", module=__name__, pass_mesh_specs=True)
MHCCoefficientsOp = make_ejkernel_op(
    "MHCCoefficientsOp", "mhc_coefficients", "ejkernel_mhc_coefficients", module=__name__
)
MHCDecodeReadOp = make_ejkernel_op("MHCDecodeReadOp", "mhc_decode_read", "ejkernel_mhc_decode_read", module=__name__)
MHCDecodeWriteOp = make_ejkernel_op("MHCDecodeWriteOp", "mhc_decode_write", "ejkernel_mhc_decode_write", module=__name__)
MHCPrefillProjectOp = make_ejkernel_op(
    "MHCPrefillProjectOp", "mhc_prefill_project", "ejkernel_mhc_prefill_project", module=__name__
)
MHCPrefillReadOp = make_ejkernel_op("MHCPrefillReadOp", "mhc_prefill_read", "ejkernel_mhc_prefill_read", module=__name__)
MHCPrefillWriteOp = make_ejkernel_op(
    "MHCPrefillWriteOp", "mhc_prefill_write", "ejkernel_mhc_prefill_write", module=__name__
)
SinkhornKnoppOp = make_ejkernel_op("SinkhornKnoppOp", "sinkhorn_knopp", "ejkernel_sinkhorn_knopp", module=__name__)
