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

"""Fused gated-MLP operation adapter over eJKernel ``fused_mlp``."""

import jax
from ejkernel.modules import fused_mlp as ejkernel_fused_mlp
from jaxtyping import Array, Float

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._common import get_operation_config


@OperationRegistry.register
class FusedMlpOp(OperationImpl):
    """Fused gated-MLP block ``down(act(gate(x)) * up(x))`` registered as ``"fused_mlp"``."""

    impl_name = "fused_mlp"
    required_metadata = MetadataField.NONE
    supported_cache = CacheType.any()
    requires_cache_default = False

    @jax.named_scope("easydel-fused-mlp-native")
    def forward_native(
        self,
        hidden_states: Float[Array, "... hidden"],
        w_gate: Array | None = None,
        w_up: Array | None = None,
        w_down: Array | None = None,
        *,
        gate_up: Array | None = None,
        gate_up_layout: str = "concat",
        gate_up_segments: int = 1,
        gate_scale: Array | None = None,
        up_scale: Array | None = None,
        down_scale: Array | None = None,
        activation: str = "silu",
        act_params: tuple[float, ...] = (),
        quantize_activations: bool = False,
        packed_weights: tuple[Array, Array, Array] | None = None,
        **kwargs,
    ) -> Float[Array, "... hidden"]:
        """Compute the fused MLP block via ``ejkernel.modules.fused_mlp``."""
        runtime_dtype = getattr(self.metadata, "runtime_dtype", None)
        x = (
            hidden_states
            if (runtime_dtype is None or hidden_states.dtype == runtime_dtype)
            else hidden_states.astype(runtime_dtype)
        )
        leading = x.shape[:-1]
        x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])

        cfg = get_operation_config(self.metadata, self.get_impl_name())
        if cfg is not None:
            kwargs.setdefault("prefill_threshold", cfg.prefill_threshold)
            kwargs.setdefault("packed_tile_i", cfg.tile_i)
        resolved_platform = self.resolve_ejkernel_platform(
            cfg=cfg, explicit_platform=kwargs.pop("platform", None), use_metadata_platform=False
        )
        if resolved_platform is not None:
            kwargs["platform"] = resolved_platform

        out = ejkernel_fused_mlp(
            x2d,
            w_gate,
            w_up,
            w_down,
            gate_up=gate_up,
            gate_up_layout=gate_up_layout,
            gate_up_segments=gate_up_segments,
            gate_scale=gate_scale,
            up_scale=up_scale,
            down_scale=down_scale,
            activation=activation,
            act_params=act_params,
            quantize_activations=quantize_activations,
            packed_weights=packed_weights,
            **kwargs,
        )
        if x.ndim != 2:
            out = out.reshape(*leading, out.shape[-1])
        if runtime_dtype is not None and out.dtype != runtime_dtype:
            out = out.astype(runtime_dtype)
        return out
