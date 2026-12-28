# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""TileLang GPU registry entry for manifold hyper-connection coefficients."""

import math

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.mhc_coefficients._interface import mhc_coefficients as _xla_mhc_coefficients
from ..._xla.mhc_coefficients._interface import validate_inputs
from ._impl import mhc_coefficients_tilelang

_MAX_REGISTER_HC = 8


@kernel_registry.register("mhc_coefficients", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_coefficients(logits, base, scale, hc_mult: int = 4, n_iters: int = 20, eps: float = 1e-6):
    """Return fp32 read gates, write gates and Sinkhorn residual mixers on NVIDIA GPU via TileLang.

    Matches the signature and numerical contract of :mod:`ejkernel.kernels._xla.mhc_coefficients`.
    Unsupported stream counts (``hc_mult > 8``), empty inputs, or missing TileLang FFI support
    fall back cleanly to the XLA reference.
    """
    validate_inputs(logits, base, scale, hc_mult, n_iters, eps)
    n_tokens = math.prod(logits.shape[:-1])
    if not (1 <= int(hc_mult) <= _MAX_REGISTER_HC and n_tokens > 0 and has_tilelang_ffi_support()):
        return _xla_mhc_coefficients(logits, base, scale, hc_mult=hc_mult, n_iters=n_iters, eps=eps)
    return mhc_coefficients_tilelang(logits, base, scale, hc_mult=int(hc_mult), n_iters=int(n_iters), eps=float(eps))


__all__ = ("mhc_coefficients",)
