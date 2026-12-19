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

"""Checkpoint ``reform_param`` builders for dense and MoE fused projections."""

from __future__ import annotations

import typing as tp

from ._runtime import interleave_segments_last_axis, normalize_segment_sizes, tensor_parallel_size
from ._torch_packing import torch_deinterleave_segments_for_tp, torch_interleave_segments_for_tp
from ._types import EasyDeLBaseConfig


def _apply_optional_transforms(
    tensors: tuple[tp.Any, ...], transforms: tuple[tp.Callable[[tp.Any], tp.Any] | None, ...]
) -> tuple[tp.Any, ...]:
    if not transforms:
        return tensors
    return tuple(fn(t) if fn is not None else t for t, fn in zip(tensors, transforms, strict=True))


def interleaved_fusion_reform_param(
    target_name: str,
    source_names: tp.Sequence[str],
    *,
    config: EasyDeLBaseConfig | None = None,
    dim: int = 0,
    segment_sizes: tp.Sequence[int] | None = None,
    source_transforms: tp.Sequence[tp.Callable[[tp.Any], tp.Any] | None] | None = None,
    inverse_source_transforms: tp.Sequence[tp.Callable[[tp.Any], tp.Any] | None] | None = None,
    log_label: str | None = None,
    interleave_for_tp: bool = True,
) -> dict[str, dict[str, tp.Any]]:
    """Build a multi-source reform rule for TP-interleaved packing."""
    source_names = tuple(source_names)
    segment_sizes = normalize_segment_sizes(segment_sizes) if segment_sizes is not None else None
    if segment_sizes is not None and len(segment_sizes) != len(source_names):
        raise ValueError("segment_sizes must have the same length as source_names")
    transforms = tuple(source_transforms or ())
    if transforms and len(transforms) != len(source_names):
        raise ValueError("source_transforms must have the same length as source_names")
    inverse_transforms = tuple(inverse_source_transforms or ())
    if inverse_transforms and len(inverse_transforms) != len(source_names):
        raise ValueError("inverse_source_transforms must have the same length as source_names")

    def _tp_size(arr: tp.Any | None = None) -> int:
        return tensor_parallel_size(config, arr=arr) if interleave_for_tp else 1

    def _fuser(torch: tp.Any, *tensors: tp.Any) -> tp.Any:
        tensors = _apply_optional_transforms(tensors, transforms)
        return torch_interleave_segments_for_tp(
            torch, tensors, tp_size=_tp_size(tensors[0] if tensors else None), dim=dim
        )

    def _inverse_fuser(torch: tp.Any, tensor: tp.Any) -> tuple[tp.Any, ...]:
        if len(source_names) == 1:
            outputs: tuple[tp.Any, ...] = (tensor,)
        else:
            total = int(tensor.shape[dim])
            active = segment_sizes
            if active is None and total % len(source_names) == 0:
                active = (total // len(source_names),) * len(source_names)
            if active is None or sum(active) != total:
                outputs = tuple(torch.chunk(tensor, len(source_names), dim=dim))
            else:
                outputs = torch_deinterleave_segments_for_tp(torch, tensor, active, tp_size=_tp_size(tensor), dim=dim)
        return _apply_optional_transforms(outputs, inverse_transforms)

    def _native_fuser(*tensors: tp.Any) -> tp.Any:
        tensors = _apply_optional_transforms(tensors, transforms)
        return interleave_segments_last_axis(tensors, tp_size=_tp_size(tensors[0] if tensors else None))

    return {
        f"{target_name}$": {
            "sources": source_names,
            "fuser": _fuser,
            "inverse_fuser": _inverse_fuser,
            "native_fuser": _native_fuser,
            "log_label": log_label or f"{target_name} interleaved fusion groups",
        }
    }


def _dense_fusion_reform_param(
    target_prefix: str,
    prefixes: tuple[str, ...],
    *,
    config: EasyDeLBaseConfig | None,
    include_bias: bool,
    segment_sizes: tp.Sequence[int] | None,
    label: str,
) -> dict[str, dict[str, tp.Any]]:
    reform = interleaved_fusion_reform_param(
        f"{target_prefix}.weight",
        tuple(f"{p}.weight" for p in prefixes),
        config=config,
        segment_sizes=segment_sizes,
        log_label=f"{label} weight groups",
    )
    if include_bias:
        reform.update(
            interleaved_fusion_reform_param(
                f"{target_prefix}.bias",
                tuple(f"{p}.bias" for p in prefixes),
                config=config,
                segment_sizes=segment_sizes,
                log_label=f"{label} bias groups",
            )
        )
    return reform


def gate_up_fusion_reform_param(
    *,
    config: EasyDeLBaseConfig | None = None,
    include_bias: bool = False,
    target_prefix: str = "gate_up_proj",
    gate_prefix: str = "gate_proj",
    up_prefix: str = "up_proj",
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules to fuse dense MLP ``gate_proj`` / ``up_proj``."""
    return _dense_fusion_reform_param(
        target_prefix,
        (gate_prefix, up_prefix),
        config=config,
        include_bias=include_bias,
        segment_sizes=None,
        label="dense-MLP gate/up",
    )


def moe_gate_up_fusion_reform_param(
    *,
    config: EasyDeLBaseConfig | None = None,
    include_bias: bool = False,
    target_prefix: str = "gate_up_proj",
    gate_prefix: str = "gate_proj",
    up_prefix: str = "up_proj",
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules to fuse MoE expert ``gate_proj`` / ``up_proj``."""
    from ._moe import FusedExpertLayout

    return FusedExpertLayout(target_prefix=target_prefix, gate_prefix=gate_prefix, up_prefix=up_prefix).reform_param(
        config=config, include_bias=include_bias
    )


def moe_fused_gate_up_reform_param(
    *,
    config: EasyDeLBaseConfig | None = None,
    include_bias: bool = False,
    target_prefix: str = "gate_up_proj",
    source_prefix: str = "gate_up_proj",
    transpose_weight: bool = True,
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules to load a pre-fused HF MoE ``gate_up_proj``."""
    from ._moe import FusedExpertLayout

    return FusedExpertLayout(
        target_prefix=target_prefix, source_prefix=source_prefix, source_is_fused=True, transpose_weight=transpose_weight
    ).reform_param(config=config, include_bias=include_bias)


def moe_down_projection_reform_param(
    *,
    target_prefix: str = "down_proj",
    source_prefix: str = "down_proj",
    transpose_weight: bool = True,
    inverse_transpose_weight: bool | None = None,
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules for a stacked MoE down projection."""
    inv_t = transpose_weight if inverse_transpose_weight is None else inverse_transpose_weight
    return {
        f"{target_prefix}$": {
            "splits": [
                {
                    "name": f"{source_prefix}.weight",
                    "spliter": (lambda t: t.swapaxes(-1, -2)) if transpose_weight else (lambda t: t),
                }
            ],
            "inverse_spliter": (lambda t: t.swapaxes(-1, -2)) if inv_t else (lambda t: t),
        }
    }


def mixtral_moe_reform_param(*, config: EasyDeLBaseConfig | None = None) -> dict[str, dict[str, tp.Any]]:
    """Build router and expert reform rules shared by Mixtral-layout MoEs."""
    transpose = lambda t: t.swapaxes(-1, -2)  # noqa: E731
    return {
        "mlp.gate.weight$": {
            "splits": [{"name": "block_sparse_moe.gate.weight", "spliter": transpose}],
            "inverse_spliter": transpose,
        },
        **moe_down_projection_reform_param(
            target_prefix="mlp.experts.down_proj", source_prefix="block_sparse_moe.experts.w2"
        ),
        **moe_fused_gate_up_reform_param(
            config=config,
            target_prefix="block_sparse_moe.experts.gate_up_proj",
            source_prefix="mlp.experts.gate_up_proj",
        ),
    }


def moe_per_expert_down_reform_param(
    *,
    num_experts: int,
    target_prefix: str = "experts.down_proj",
    source_prefix: str = "experts",
    down_prefix: str = "down_proj",
    per_expert_template: str = "{prefix}.{index}.{name}.weight",
    transpose_weight: bool = True,
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules stacking per-expert down projections into one 3-D kernel."""
    n = int(num_experts)
    sources = tuple(per_expert_template.format(prefix=source_prefix, index=i, name=down_prefix) for i in range(n))

    def _fuser(torch: tp.Any, *tensors: tp.Any) -> tp.Any:
        if transpose_weight:
            tensors = tuple(t.transpose(-1, -2).contiguous() for t in tensors)
        return torch.stack(tensors, dim=0)

    def _inverse_fuser(torch: tp.Any, down: tp.Any) -> tuple[tp.Any, ...]:
        del torch
        experts = tuple(down[i] for i in range(n))
        return tuple(t.transpose(-1, -2).contiguous() for t in experts) if transpose_weight else experts

    return {
        f"{target_prefix}.weight$": {
            "sources": sources,
            "fuser": _fuser,
            "inverse_fuser": _inverse_fuser,
            "already_converted": True,
            "log_label": f"MoE per-expert down weight groups ({n} experts)",
        }
    }


def hf_per_expert_swiglu_reform_param(
    *,
    num_experts: int,
    router_prefix: str = "router",
    router_target_prefix: str = "router",
    experts_prefix: str = "experts",
    fused_gate_up_prefix: str = "experts.gate_up_proj",
    fused_down_prefix: str = "experts.down_proj",
    gate_prefix: str = "w1",
    up_prefix: str = "w3",
    down_prefix: str = "w2",
) -> dict[str, dict[str, tp.Any]]:
    """Build HF-style per-expert SwiGLU reform rules expanding stacked expert tensors."""

    def _merge_gate_up(torch: tp.Any, *tensors: tp.Any) -> tp.Any:
        return torch.stack(
            [
                torch.cat((g.swapaxes(-1, -2), u.swapaxes(-1, -2)), dim=0)
                for g, u in zip(tensors[::2], tensors[1::2], strict=True)
            ],
            dim=0,
        )

    def _merge_down(torch: tp.Any, *tensors: tp.Any) -> tp.Any:
        return torch.stack(tuple(t.swapaxes(-1, -2) for t in tensors), dim=0)

    gate_up_splits: list[dict[str, tp.Any]] = []
    down_splits: list[dict[str, tp.Any]] = []
    for idx in range(num_experts):
        gate_up_splits.append(
            {
                "name": f"{experts_prefix}.{idx}.{gate_prefix}.weight",
                "spliter": lambda x, i=idx: x[i, : x.shape[1] // 2, :].swapaxes(-1, -2),
            }
        )
        gate_up_splits.append(
            {
                "name": f"{experts_prefix}.{idx}.{up_prefix}.weight",
                "spliter": lambda x, i=idx: x[i, x.shape[1] // 2 :, :].swapaxes(-1, -2),
            }
        )
        down_splits.append(
            {"name": f"{experts_prefix}.{idx}.{down_prefix}.weight", "spliter": lambda x, i=idx: x[i].swapaxes(-1, -2)}
        )

    return {
        f"{router_prefix}.weight$": {
            "splits": [{"name": f"{router_target_prefix}.weight", "spliter": lambda x: x.swapaxes(-1, -2)}],
            "inverse_spliter": lambda x: x.swapaxes(-1, -2),
        },
        f"{fused_gate_up_prefix}$": {"splits": gate_up_splits, "inverse_spliter": _merge_gate_up},
        f"{fused_down_prefix}$": {"splits": down_splits, "inverse_spliter": _merge_down},
    }


def qkv_fusion_reform_param(
    *,
    config: EasyDeLBaseConfig | None = None,
    include_bias: bool = False,
    target_prefix: str = "qkv_proj",
    query_prefix: str = "q_proj",
    key_prefix: str = "k_proj",
    value_prefix: str = "v_proj",
    segment_sizes: tp.Sequence[int] | None = None,
) -> dict[str, dict[str, tp.Any]]:
    """Build reform rules to fuse dense attention ``q/k/v -> qkv``."""
    if segment_sizes is not None:
        from ._dense import FusedColumnLayout, FusedSegment

        q_size, kv_size, v_size = normalize_segment_sizes(segment_sizes)
        FusedColumnLayout(
            segments=(
                FusedSegment("q", q_size, query_prefix),
                FusedSegment("k", kv_size, key_prefix),
                FusedSegment("v", v_size, value_prefix),
            ),
            log_label="dense-attention Q/K/V groups",
        )
    return _dense_fusion_reform_param(
        target_prefix,
        (query_prefix, key_prefix, value_prefix),
        config=config,
        include_bias=include_bias,
        segment_sizes=segment_sizes,
        label="dense-attention Q/K/V",
    )


def pretransposed_weight_reform_param(
    *,
    target: str = "weight",
    source: str,
    log_label: str = "pre-transposed weight",
) -> dict[str, dict[str, tp.Any]]:
    """Build a reform rule for a 2-D vendor Hub weight already stored in ``(in, out)`` layout."""
    if not target or not source:
        raise ValueError("pretransposed_weight_reform_param requires non-empty 'target' and 'source' names.")
    if target == source:
        raise ValueError(f"pretransposed_weight_reform_param requires distinct 'target' and 'source', got {target!r}.")

    def _transpose_2d(tensor: tp.Any) -> tp.Any:
        ndim = getattr(tensor, "ndim", 2)
        if ndim != 2:
            raise ValueError(f"Expected a 2-D pre-transposed weight for {target!r} (from {source!r}), got ndim={ndim}.")
        out = tensor.swapaxes(-1, -2)
        return out.contiguous() if hasattr(out, "contiguous") else out

    return {
        f"{target}$": {
            "sources": (source,),
            "fuser": _transpose_2d,
            "inverse_fuser": lambda tensor: None,
            "log_label": log_label,
        }
    }
