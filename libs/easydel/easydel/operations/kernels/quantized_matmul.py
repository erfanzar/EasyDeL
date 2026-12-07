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

"""Quantized matrix-multiplication operation adapters over eJKernel.

Wires eJKernel's ``quantized_matmul`` and ``channelwise_quantized_matmul``
public operations into EasyDeL's ``OperationRegistry`` as stateless, cache-free
``OperationImpl`` adapters.
"""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    channelwise_quantized_matmul as ejkernel_channelwise_quantized_matmul,
)
from ejkernel.modules.operations import (
    quantized_matmul as ejkernel_quantized_matmul,
)
from jaxtyping import Array, Float

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._common import get_operation_config, resolve_platform

__all__ = ("ChannelwiseQuantizedMatmulOp", "QuantizedMatmulOp")


@OperationRegistry.register
class QuantizedMatmulOp(OperationImpl):
    """Stateless quantized matmul adapter over eJKernel ``quantized_matmul``.

    Registered under ``"quantized_matmul"``. Supports affine, NF4, MXFP4/8,
    and NVFP4/8 packed weight formats across TPU/GPU/XLA backends.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"quantized_matmul"``."""
        return "quantized_matmul"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for quantized matmul."""
        del mode
        return (
            RequirementsBuilder("quantized_matmul")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-quantized-matmul-native")
    def forward_native(
        self,
        x: Float[Array, "m k"],
        w: Array,
        scales: Array,
        zeros: Array | None = None,
        *,
        transpose: bool = False,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
        axis: str | None = None,
        gemv_mode: str = "auto",
        revsplit_k: str = "auto",
        revsplit_k_parts: int | None = None,
        fuse: bool = True,
        strict_fuse: bool | None = None,
        tpu_path: tp.Literal["packed", "hybrid", "predecode"] | None = None,
        allow_dense_fallback: bool | None = None,
        use_best_config: bool = False,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Float[Array, "m n"]:
        """Execute quantized matmul through eJKernel ``quantized_matmul``.

        Args:
            x: Activation matrix ``[m, k]``.
            w: Packed quantized weight tensor.
            scales: Quantization scale tensor.
            zeros: Optional affine zero-point tensor.
            transpose: Whether ``w`` is stored transposed.
            group_size: Elements per quantization group.
            bits: Quantization bit width.
            mode: Quantization format (``"affine"``, ``"nf4"``, ``"mxfp4"``, etc.).
            axis: Quantization axis (``"row"`` or ``"col"``).
            gemv_mode: GEMV specialization mode.
            revsplit_k: Reverse split-K mode.
            revsplit_k_parts: Number of split-K partitions.
            fuse: Whether to use fused dequant+matmul kernels.
            strict_fuse: Require fused kernel without fallback when ``True``.
            tpu_path: TPU execution path (``"packed"``, ``"hybrid"``, ``"predecode"``).
            allow_dense_fallback: Permit dense fallback if fused path is unsupported.
            use_best_config: Prefer tuned/best config when available.
            platform: Optional eJKernel platform override.
            cfg: Optional eJKernel ``QuantizedMatmulConfig`` override.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Output matrix ``[m, n]``.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg)
        return ejkernel_quantized_matmul(
            x,
            w,
            scales,
            zeros,
            transpose=transpose,
            group_size=group_size,
            bits=bits,
            mode=mode,
            axis=axis,
            gemv_mode=gemv_mode,
            revsplit_k=revsplit_k,
            revsplit_k_parts=revsplit_k_parts,
            fuse=fuse,
            strict_fuse=strict_fuse,
            tpu_path=tpu_path,
            allow_dense_fallback=allow_dense_fallback,
            use_best_config=use_best_config,
            platform=resolved_platform,
            cfg=resolved_cfg,
        )


@OperationRegistry.register
class ChannelwiseQuantizedMatmulOp(OperationImpl):
    """Stateless channelwise quantized matmul adapter over eJKernel.

    Registered under ``"channelwise_quantized_matmul"``. Wraps
    ``ejkernel.modules.operations.channelwise_quantized_matmul``.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the registered operation name ``"channelwise_quantized_matmul"``."""
        return "channelwise_quantized_matmul"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Declare stateless, cache-free requirements for channelwise quantized matmul."""
        del mode
        return (
            RequirementsBuilder("channelwise_quantized_matmul")
            .require_metadata(MetadataField.NONE)
            .support_cache(CacheType.any())
            .no_cache_required()
            .build()
        )

    @jax.named_scope("easydel-channelwise-quantized-matmul-native")
    def forward_native(
        self,
        x: Array,
        w_q: Array,
        channel_scale: Array,
        *,
        quantize_activations: bool = False,
        activation_bits: int = 8,
        prefill_threshold: int = 256,
        platform: str | None = None,
        cfg: tp.Any = None,
        **ignore,
    ) -> Array:
        """Execute channelwise quantized matmul through eJKernel.

        Args:
            x: Activation tensor.
            w_q: Integer channelwise quantized weight tensor.
            channel_scale: Per-output-channel scale tensor.
            quantize_activations: Quantize activations for int-MXU dots when ``True``.
            activation_bits: Activation quantization bit width (default ``8``).
            prefill_threshold: Token count threshold for prefill int-MXU path.
            platform: Optional eJKernel platform override (defaults to ``"xla"``).
            cfg: Optional operation config carrying ``platform``/``prefill_threshold``.
            **ignore: Additional ignored keyword arguments.

        Returns:
            Matmul output tensor.
        """
        del ignore
        resolved_cfg = cfg if cfg is not None else get_operation_config(self.metadata, self.get_impl_name())
        resolved_platform = resolve_platform(platform, cfg=resolved_cfg, default="xla")
        if resolved_platform in (None, "auto"):
            resolved_platform = "xla"
        return ejkernel_channelwise_quantized_matmul(
            x,
            w_q,
            channel_scale,
            quantize_activations=quantize_activations,
            activation_bits=activation_bits,
            prefill_threshold=prefill_threshold,
            platform=resolved_platform,
        )
