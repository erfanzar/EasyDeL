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

"""Declarative layouts for dense fused column-parallel projections."""

from __future__ import annotations

from dataclasses import dataclass

from ._reform import interleaved_fusion_reform_param
from ._runtime import (
    split_contiguous_segments_last_axis,
    split_interleaved_segments_last_axis,
    tensor_parallel_size,
    with_tp_last_axis_sharding,
)
from ._types import Array, EasyDeLBaseConfig, ReformParam


@dataclass(frozen=True, slots=True)
class FusedSegment:
    """One logical sub-slice inside a fused column-parallel projection."""

    name: str
    size: int
    source_prefix: str

    def tensor_name(self, suffix: str) -> str:
        """Return ``f"{self.source_prefix}.{suffix}"``."""
        return f"{self.source_prefix}.{suffix}"


@dataclass(frozen=True, slots=True)
class FusedColumnLayout:
    """Declarative layout coupling dense fused projection splitting and checkpoint reform rules."""

    segments: tuple[FusedSegment, ...]
    interleave_for_tp: bool = True
    torch_dim: int = 0
    source_is_fused: bool = False
    log_label: str | None = None
    target_prefix: str | None = None

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("FusedColumnLayout requires at least one segment")
        names = [segment.name for segment in self.segments]
        if len(set(names)) != len(names):
            raise ValueError(f"FusedColumnLayout segment names must be unique, got {names}")
        if any(int(segment.size) <= 0 for segment in self.segments):
            raise ValueError("FusedColumnLayout segment sizes must be positive")

    @property
    def segment_sizes(self) -> tuple[int, ...]:
        return tuple(int(segment.size) for segment in self.segments)

    @property
    def out_features(self) -> int:
        return sum(self.segment_sizes)

    def split(
        self,
        x: Array,
        *,
        config: EasyDeLBaseConfig | None = None,
        apply_sharding: bool = True,
    ) -> tuple[Array, ...]:
        """Split a runtime fused activation back into its logical segments."""
        if self.interleave_for_tp:
            parts = split_interleaved_segments_last_axis(
                x, self.segment_sizes, config=config, apply_sharding=apply_sharding
            )
            if parts is not None:
                return parts
            tp_size = tensor_parallel_size(config, arr=x)
            if tp_size > 1 and x.ndim >= 1 and int(x.shape[-1]) == self.out_features:
                if any(size % tp_size != 0 for size in self.segment_sizes):
                    raise ValueError(
                        "Fused TP-interleaved projection segments must be divisible by the active "
                        f"tensor-parallel size. Got segment_sizes={self.segment_sizes}, tp_size={tp_size}."
                    )
        outputs = split_contiguous_segments_last_axis(x, self.segment_sizes)
        return tuple(with_tp_last_axis_sharding(part, config) for part in outputs) if apply_sharding else outputs

    def reform_param(
        self,
        target_prefix: str | None = None,
        *,
        config: EasyDeLBaseConfig | None = None,
        include_bias: bool = False,
        weight_log_label: str | None = None,
        bias_log_label: str | None = None,
    ) -> ReformParam:
        """Build checkpoint load/export reform rules for this fused projection."""
        if target_prefix is None:
            target_prefix = self.target_prefix
        if target_prefix is None:
            raise ValueError(
                "FusedColumnLayout.reform_param needs a target_prefix (none was given and none is set on the layout)."
            )
        if self.source_is_fused:
            return self._prefused_reform_param(
                target_prefix,
                config=config,
                include_bias=include_bias,
                weight_log_label=weight_log_label,
                bias_log_label=bias_log_label,
            )
        reform = interleaved_fusion_reform_param(
            f"{target_prefix}.weight",
            tuple(s.tensor_name("weight") for s in self.segments),
            config=config,
            interleave_for_tp=self.interleave_for_tp,
            dim=self.torch_dim,
            segment_sizes=self.segment_sizes,
            log_label=weight_log_label or self.log_label or f"{target_prefix} fused weight groups",
        )
        if include_bias:
            reform.update(
                interleaved_fusion_reform_param(
                    f"{target_prefix}.bias",
                    tuple(s.tensor_name("bias") for s in self.segments),
                    config=config,
                    interleave_for_tp=self.interleave_for_tp,
                    dim=self.torch_dim,
                    segment_sizes=self.segment_sizes,
                    log_label=bias_log_label or self.log_label or f"{target_prefix} fused bias groups",
                )
            )
        return reform

    def _prefused_reform_param(
        self,
        target_prefix: str,
        *,
        config: EasyDeLBaseConfig | None = None,
        include_bias: bool = False,
        weight_log_label: str | None = None,
        bias_log_label: str | None = None,
    ) -> ReformParam:
        from ._torch_packing import torch_deinterleave_axis_segments_for_tp, torch_interleave_axis_segments_for_tp

        sizes, dim, interleave = self.segment_sizes, self.torch_dim, self.interleave_for_tp

        def _make(suffix: str, transpose: bool, log_label: str) -> ReformParam:
            name = f"{target_prefix}.{suffix}"

            def _spliter(tensor):
                import torch

                tp_size = tensor_parallel_size(config)
                if interleave and tp_size > 1:
                    tensor = torch_interleave_axis_segments_for_tp(torch, tensor, sizes, tp_size=tp_size, dim=dim)
                if transpose and tensor.ndim == 2:
                    tensor = tensor.permute(1, 0)
                return tensor.contiguous()

            def _inverse_spliter(torch, tensor):
                if transpose and tensor.ndim == 2:
                    tensor = tensor.permute(1, 0)
                tp_size = tensor_parallel_size(config)
                if interleave and tp_size > 1:
                    tensor = torch_deinterleave_axis_segments_for_tp(torch, tensor, sizes, tp_size=tp_size, dim=dim)
                return tensor.contiguous()

            return {
                f"{name}$": {
                    "splits": [{"name": name, "spliter": _spliter}],
                    "inverse_spliter": _inverse_spliter,
                    "log_label": log_label,
                }
            }

        reform = _make("weight", True, weight_log_label or self.log_label or f"{target_prefix} prefused weight")
        if include_bias:
            reform.update(_make("bias", False, bias_log_label or self.log_label or f"{target_prefix} prefused bias"))
        return reform


def dense_gate_up_layout(
    intermediate_size: int,
    *,
    gate_prefix: str = "gate_proj",
    up_prefix: str = "up_proj",
    source_is_fused: bool = False,
    target_prefix: str | None = None,
) -> FusedColumnLayout:
    """Build the canonical dense MLP ``[gate | up]`` :class:`FusedColumnLayout`."""
    return FusedColumnLayout(
        segments=(
            FusedSegment("gate", int(intermediate_size), gate_prefix),
            FusedSegment("up", int(intermediate_size), up_prefix),
        ),
        source_is_fused=source_is_fused,
        log_label="dense-MLP gate/up groups",
        target_prefix=target_prefix,
    )


def dense_qkv_layout(
    q_size: int,
    kv_size: int,
    *,
    query_prefix: str = "q_proj",
    key_prefix: str = "k_proj",
    value_prefix: str = "v_proj",
    source_is_fused: bool = False,
    target_prefix: str | None = None,
) -> FusedColumnLayout:
    """Build the canonical dense attention ``[Q | K | V]`` :class:`FusedColumnLayout`."""
    return FusedColumnLayout(
        segments=(
            FusedSegment("q", int(q_size), query_prefix),
            FusedSegment("k", int(kv_size), key_prefix),
            FusedSegment("v", int(kv_size), value_prefix),
        ),
        source_is_fused=source_is_fused,
        log_label="dense-attention Q/K/V groups",
        target_prefix=target_prefix,
    )
