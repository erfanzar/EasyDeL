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

"""Checkpoint layouts for MoE fused expert gate/up kernels."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from ._runtime import tensor_parallel_size
from ._torch_packing import (
    torch_deinterleave_axis_segments_for_tp,
    torch_deinterleave_segments_for_tp,
    torch_interleave_axis_segments_for_tp,
    torch_interleave_segments_for_tp,
)
from ._types import EasyDeLBaseConfig, ReformParam


@dataclass(frozen=True, slots=True)
class FusedExpertLayout:
    """Checkpoint layout for stacked MoE expert ``gate_up_proj`` kernels."""

    target_prefix: str = "gate_up_proj"
    gate_prefix: str = "gate_proj"
    up_prefix: str = "up_proj"
    source_prefix: str = "gate_up_proj"
    source_is_fused: bool = False
    transpose_weight: bool = True
    weight_tp_dim: int = 2
    bias_tp_dim: int = 1
    source_per_expert: int | None = None
    per_expert_template: str = "{prefix}.{index}.{name}.weight"

    def _maybe_transpose(self, tensor: tp.Any) -> tp.Any:
        return tensor.transpose(-1, -2).contiguous() if self.transpose_weight else tensor

    def reform_param(self, *, config: EasyDeLBaseConfig | None = None, include_bias: bool = False) -> ReformParam:
        """Build checkpoint load/export rules for this expert layout."""

        def _tp_size(arr: tp.Any | None = None) -> int:
            if getattr(config, "use_expert_tensor_mode", False):
                return 1
            return tensor_parallel_size(config, arr=arr)

        if self.source_per_expert is not None:
            n = int(self.source_per_expert)
            dim = self.weight_tp_dim - 1

            def _per_expert_fuser(torch: tp.Any, *tensors: tp.Any) -> tp.Any:
                fused = [
                    torch_interleave_segments_for_tp(
                        torch, (self._maybe_transpose(g), self._maybe_transpose(u)), tp_size=_tp_size(g), dim=dim
                    )
                    for g, u in zip(tensors[::2], tensors[1::2], strict=True)
                ]
                return torch.stack(fused, dim=0)

            def _per_expert_inv(torch: tp.Any, gate_up: tp.Any) -> tuple[tp.Any, ...]:
                out: list[tp.Any] = []
                tp_sz = _tp_size(gate_up)
                for idx in range(n):
                    expert = gate_up[idx]
                    half = int(expert.shape[dim]) // 2
                    g, u = torch_deinterleave_segments_for_tp(torch, expert, (half, half), tp_size=tp_sz, dim=dim)
                    out.extend((self._maybe_transpose(g), self._maybe_transpose(u)))
                return tuple(out)

            sources = tuple(
                self.per_expert_template.format(prefix=self.source_prefix, index=i, name=name)
                for i in range(n)
                for name in (self.gate_prefix, self.up_prefix)
            )
            return {
                f"{self.target_prefix}.weight$": {
                    "sources": sources,
                    "fuser": _per_expert_fuser,
                    "inverse_fuser": _per_expert_inv,
                    "already_converted": True,
                    "log_label": f"MoE per-expert gate/up weight groups ({n} experts)",
                }
            }

        if self.source_is_fused:

            def _fused_w(torch: tp.Any, gate_up: tp.Any) -> tp.Any:
                gate_up = self._maybe_transpose(gate_up)
                half = int(gate_up.shape[self.weight_tp_dim]) // 2
                return torch_interleave_axis_segments_for_tp(
                    torch, gate_up, (half, half), tp_size=_tp_size(gate_up), dim=self.weight_tp_dim
                )

            def _fused_w_inv(torch: tp.Any, gate_up: tp.Any) -> tuple[tp.Any]:
                half = int(gate_up.shape[self.weight_tp_dim]) // 2
                gate_up = torch_deinterleave_axis_segments_for_tp(
                    torch, gate_up, (half, half), tp_size=_tp_size(gate_up), dim=self.weight_tp_dim
                )
                return (self._maybe_transpose(gate_up),)

            reform: ReformParam = {
                f"{self.target_prefix}.weight$": {
                    "sources": (self.source_prefix,),
                    "fuser": _fused_w,
                    "inverse_fuser": _fused_w_inv,
                    "already_converted": True,
                    "log_label": "MoE fused gate/up weight groups",
                }
            }
            if include_bias:
                bdim = self.bias_tp_dim
                reform[f"{self.target_prefix}.bias$"] = {
                    "sources": (f"{self.source_prefix}_bias",),
                    "fuser": lambda torch, x: torch_interleave_axis_segments_for_tp(
                        torch, x, (int(x.shape[bdim]) // 2, int(x.shape[bdim]) // 2), tp_size=_tp_size(x), dim=bdim
                    ),
                    "inverse_fuser": lambda torch, x: (
                        torch_deinterleave_axis_segments_for_tp(
                            torch, x, (int(x.shape[bdim]) // 2, int(x.shape[bdim]) // 2), tp_size=_tp_size(x), dim=bdim
                        ),
                    ),
                    "already_converted": True,
                    "log_label": "MoE fused gate/up bias groups",
                }
            return reform

        def _sep_w(torch: tp.Any, gate: tp.Any, up: tp.Any) -> tp.Any:
            return torch_interleave_segments_for_tp(
                torch,
                (self._maybe_transpose(gate), self._maybe_transpose(up)),
                tp_size=_tp_size(gate),
                dim=self.weight_tp_dim,
            )

        def _sep_w_inv(torch: tp.Any, gate_up: tp.Any) -> tuple[tp.Any, tp.Any]:
            half = int(gate_up.shape[self.weight_tp_dim]) // 2
            gate, up = torch_deinterleave_segments_for_tp(
                torch, gate_up, (half, half), tp_size=_tp_size(gate_up), dim=self.weight_tp_dim
            )
            return self._maybe_transpose(gate), self._maybe_transpose(up)

        reform = {
            f"{self.target_prefix}.weight$": {
                "sources": (f"{self.gate_prefix}.weight", f"{self.up_prefix}.weight"),
                "fuser": _sep_w,
                "inverse_fuser": _sep_w_inv,
                "already_converted": True,
                "log_label": "MoE gate/up weight groups",
            }
        }
        if include_bias:
            bdim = self.bias_tp_dim
            reform[f"{self.target_prefix}.bias$"] = {
                "sources": (f"{self.gate_prefix}.bias", f"{self.up_prefix}.bias"),
                "fuser": lambda torch, g, u: torch_interleave_segments_for_tp(
                    torch, (g, u), tp_size=_tp_size(g), dim=bdim
                ),
                "inverse_fuser": lambda torch, x: torch_deinterleave_segments_for_tp(
                    torch, x, (int(x.shape[bdim]) // 2, int(x.shape[bdim]) // 2), tp_size=_tp_size(x), dim=bdim
                ),
                "already_converted": True,
                "log_label": "MoE gate/up bias groups",
            }
        return reform
