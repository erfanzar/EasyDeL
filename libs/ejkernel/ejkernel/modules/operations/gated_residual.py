# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Public operation wrappers for ``gated_residual_{mix_mean,inject,inject_rms_norm}``."""

from __future__ import annotations

from dataclasses import dataclass

from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, DTypeLike, Float

from ejkernel.callib import hash_fn

from .configs import BaseOperationConfig
from .rms_norm import PlatformName, _call, _cute_pkg_available, _CuteXlaOpBase, _dt, _is_nvidia_gpu

CUTE_MAX_HC: int = 16


@dataclass
class GatedResidualMixMeanConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualMixMeanOperation`."""

    __hash__ = hash_fn


@dataclass
class GatedResidualInjectConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualInjectOperation`."""

    __hash__ = hash_fn


@dataclass
class GatedResidualInjectRmsNormConfig(BaseOperationConfig):
    """Configuration for :class:`GatedResidualInjectRmsNormOperation`."""

    __hash__ = hash_fn


def gated_residual_cute_available() -> bool:
    """Return whether Blackwell SM100+ CuTe DSL gated-residual kernels are available on NVIDIA GPU."""
    return _cute_pkg_available("ejkernel.kernels._cute.gated_residual")


class GatedResidualMixMeanOperation(_CuteXlaOpBase):
    """Executor-driven operation wrapper for fused ``gated_residual_mix_mean``."""

    _op_id, _cfg_cls, _pkg = "gated_residual_mix_mean", GatedResidualMixMeanConfig, "gated_residual"

    def create_shard_map_wrapper(self, up_logits, normed, **kw):
        return self._smap((up_logits, normed), kw)


class GatedResidualInjectOperation(_CuteXlaOpBase):
    """Executor-driven operation wrapper for fused ``gated_residual_inject``."""

    _op_id, _cfg_cls, _pkg = "gated_residual_inject", GatedResidualInjectConfig, "gated_residual"

    def create_shard_map_wrapper(self, hyper_input, sublayer_output, injection_weights, **kw):
        return self._smap((hyper_input, sublayer_output, injection_weights), kw)


class GatedResidualInjectRmsNormOperation(_CuteXlaOpBase):
    """Executor-driven operation wrapper for fused ``gated_residual_inject_rms_norm``."""

    _op_id, _cfg_cls, _pkg = "gated_residual_inject_rms_norm", GatedResidualInjectRmsNormConfig, "gated_residual"

    def create_shard_map_wrapper(self, hyper_input, sublayer_output, injection_weights, norm_weight=None, **kw):
        return self._smap((hyper_input, sublayer_output, injection_weights, norm_weight), kw, opt=3, out_pair=True)


def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"],
    normed: Float[Array, "... hc_hidden"],
    *,
    hc_count: int = 4,
    platform: PlatformName | None = None,
    cfg: GatedResidualMixMeanConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... hidden"]:
    """Execute fused ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])``."""
    kw = {"hc_count": int(hc_count)}
    return _call(GatedResidualMixMeanOperation(), (up_logits, normed), cfg, platform, mesh, in_specs, out_specs, kw)


def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
    *,
    platform: PlatformName | None = None,
    cfg: GatedResidualInjectConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "... hc_hidden"]:
    """Execute fused ``hyper_input + flatten(sublayer_output * injection_weights)``."""
    args = (hyper_input, sublayer_output, injection_weights)
    return _call(GatedResidualInjectOperation(), args, cfg, platform, mesh, in_specs, out_specs, {})


def gated_residual_inject_rms_norm(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
    norm_weight: Float[Array, "hc_hidden"] | None = None,
    *,
    eps: float = 1e-6,
    scale_offset: float = 1.0,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
    platform: PlatformName | None = None,
    cfg: GatedResidualInjectRmsNormConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | tuple[PartitionSpec | None, PartitionSpec | None] | None = None,
) -> tuple[Float[Array, "... hc_hidden"], Float[Array, "... hc_hidden"]]:
    """Execute fused ``inject_streams`` followed by grouped ``RMSNorm``."""
    args = (hyper_input, sublayer_output, injection_weights, norm_weight)
    kw = {"eps": float(eps), "scale_offset": float(scale_offset), "fp32_scale": bool(fp32_scale)}
    kw |= {"compute_dtype": _dt(compute_dtype), "output_dtype": _dt(output_dtype)}
    return _call(GatedResidualInjectRmsNormOperation(), args, cfg, platform, mesh, in_specs, out_specs, kw)


__all__ = (
    "CUTE_MAX_HC",
    "GatedResidualInjectConfig",
    "GatedResidualInjectOperation",
    "GatedResidualInjectRmsNormConfig",
    "GatedResidualInjectRmsNormOperation",
    "GatedResidualMixMeanConfig",
    "GatedResidualMixMeanOperation",
    "_is_nvidia_gpu",
    "gated_residual_cute_available",
    "gated_residual_inject",
    "gated_residual_inject_rms_norm",
    "gated_residual_mix_mean",
)
