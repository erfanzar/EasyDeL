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

"""EasyDeL LoRA wrapper preserving extra linear call args, fused projection layouts, and ``native_forward``."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from spectrax import nn

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

    from ._linear import FusedProjectionLayout


class eLoRA(nn.LoRA):
    """LoRA wrapper forwarding extra call args and exposing ``native_forward``.

    A fused projection (e.g. ``qkv_proj``) gets one adapter for the whole fused output. The delta is added before the
    output is split, so the columns of ``lora_b`` follow the column order of the fused weight, tensor-parallel
    interleaving included. It is the same as one adapter per projection where all of them share ``lora_a``.
    """

    dtype: jnp.dtype | None = None

    def __init__(
        self,
        d_in: int,
        rank: int,
        d_out: int | collections.abc.Sequence[int],
        *,
        base_module: tp.Callable[..., tp.Any] | None = None,
        alpha: float | None = None,
        rngs: spx.Rngs | int | None = None,
        a_init: tp.Callable | None = None,
        b_init: tp.Callable | None = None,
        dtype: jnp.dtype | None = None,
    ) -> None:
        super().__init__(
            d_in=d_in,
            rank=rank,
            d_out=sum(d_out) if isinstance(d_out, collections.abc.Sequence) else d_out,
            base_module=base_module,
            alpha=alpha,
            rngs=rngs,
            a_init=a_init,
            b_init=b_init,
            dtype=dtype,
        )
        self.dtype = dtype

    @property
    def layout(self) -> FusedProjectionLayout | None:
        """Fused projection layout of the wrapped layer, or ``None``."""
        return getattr(getattr(self, "base_module", None), "layout", None)

    def split(self, outputs: jax.Array, *, config: EasyDeLBaseConfig | None = None) -> tuple[jax.Array, ...]:
        """Split outputs with the wrapped layer's fused layout."""
        if self.layout is None:
            raise ValueError("The wrapped layer does not carry a fused projection layout.")
        return self.layout.split(outputs, config=config)

    @staticmethod
    def _maybe_cast(x: jax.Array, dtype: jnp.dtype | None) -> jax.Array:
        return x.astype(dtype) if dtype is not None else x

    def _lora_delta(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = self._maybe_cast(x, self.dtype)
        out = x @ self._maybe_cast(self.lora_a[...], self.dtype) @ self._maybe_cast(self.lora_b[...], self.dtype)
        if self.has_alpha:
            out = out * self._scale(out.dtype)
        return x, out

    def forward(self, x: jax.Array, *args, **kwargs):
        """Apply the LoRA update and forward extra args to ``self.base_module``."""
        x, out = self._lora_delta(x)
        base_module = getattr(self, "base_module", None)
        if base_module is not None:
            if not callable(base_module):
                raise ValueError("`self.base_module` must be callable.")
            out += base_module(x, *args, **kwargs)
        return out

    def native_forward(self, inputs: jax.Array, *, w: jax.Array | None = None) -> jax.Array:
        """Trace-safe LoRA projection for chunked LM-head paths."""
        inputs, out = self._lora_delta(inputs)
        base_module = getattr(self, "base_module", None)
        if base_module is not None:
            if hasattr(base_module, "native_forward"):
                out += base_module.native_forward(inputs=inputs, w=w)
            elif w is None:
                out += base_module(inputs)
            else:
                out += base_module(inputs, w=w)
        return out
