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

"""Mesh-portable TP re-interleaving and checkpoint bookkeeping for fused projections."""

from __future__ import annotations

import functools
import json
import typing as tp

import jax
import numpy as np
from eformer.paths import ePath
from jax import numpy as jnp

from easydel.utils.helpers import get_logger
from easydel.utils.traversals import iter_module_search, tree_path_to_string

from ..linears._linear_moe import ParallelMoELinear
from ._runtime import tensor_parallel_size

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

logger = get_logger("easydel-layout-canonical")

FUSED_LAYOUT_MARKER = "fused_param_layout.json"
FUSED_TP_FIELD = "fused_param_tp"
CANONICAL = "canonical"

_QUANTIZED_LEAF_SUFFIXES: tp.Final = (
    ".quant_kernel",
    ".quant_scales",
    ".quant_biases",
    ".quant_kernel_packed",
)
_FUSED_LEAF_SUFFIXES: tp.Final = (".weight", ".bias", *_QUANTIZED_LEAF_SUFFIXES)


def _segment_sizes(layout: tp.Any) -> tuple[int, ...] | None:
    sizes = getattr(layout, "segment_sizes", None)
    if not sizes or not getattr(layout, "interleave_for_tp", True):
        return None
    return tuple(int(s) for s in sizes)


def _infer_out_features(sub: tp.Any) -> int | None:
    out = getattr(sub, "out_features", None)
    if out is not None:
        return int(out)
    w = getattr(sub, "weight", None)
    shape = getattr(getattr(w, "value", w), "shape", None)
    return int(shape[-1]) if shape else None


def fused_layout_param_specs(module: tp.Any) -> list[tuple[str, tuple[int, ...]]]:
    """Discover fused, TP-interleaved parameters on a module tree."""
    specs: list[tuple[str, tuple[int, ...]]] = []
    seen: set[int] = set()
    for path, sub in iter_module_search(module, object):
        if id(sub) in seen:
            continue
        seen.add(id(sub))
        dotted = ".".join(str(p) for p in path)

        layout = getattr(sub, "layout", None)
        if layout is not None and (sizes := _segment_sizes(layout)) is not None:
            specs.append((dotted, sizes))
            continue

        gdr = getattr(sub, "linear_attention_layout", None)
        if gdr is not None and getattr(sub, "uses_merged_split_proj", False):
            qkvz = getattr(gdr, "qkvz_segment_sizes", None)
            if qkvz and getattr(sub, "in_proj_qkvz", None) is not None:
                specs.append((f"{dotted}.in_proj_qkvz", tuple(int(x) for x in qkvz)))
            if getattr(sub, "conv1d", None) is not None:
                specs.append((f"{dotted}.conv1d", (int(gdr.key_dim), int(gdr.key_dim), int(gdr.value_dim))))
            in_proj_ba = getattr(sub, "in_proj_ba", None)
            if in_proj_ba is not None:
                ba = getattr(gdr, "ba_segment_sizes", None)
                if ba:
                    ba_sizes: tuple[int, ...] | None = tuple(int(x) for x in ba)
                else:
                    out = _infer_out_features(in_proj_ba)
                    ba_sizes = (out // 2, out // 2) if out and out % 2 == 0 else None
                if ba_sizes:
                    specs.append((f"{dotted}.in_proj_ba", ba_sizes))

        if (
            isinstance(sub, ParallelMoELinear)
            and dotted.endswith("gate_up_proj")
            and not getattr(sub, "use_expert_tensor_mode", False)
        ):
            out = _infer_out_features(sub)
            if out and out % 2 == 0:
                specs.append((dotted, (out // 2, out // 2)))
    return specs


def _transform_last_axis(
    x: tp.Any,
    segment_sizes: tuple[int, ...],
    tp_size: int,
    *,
    to_canonical: bool,
    allow_packed_stride: bool = False,
    leaf_name: str | None = None,
) -> tp.Any:
    """De-/re-interleave the last axis of a fused (or word-/group-packed quantized) parameter."""
    total = sum(segment_sizes)
    if tp_size <= 1 or x is None or not hasattr(x, "shape") or x.ndim < 1:
        return x
    last_dim = int(x.shape[-1])
    effective_segments = segment_sizes
    if last_dim != total:
        if not allow_packed_stride:
            return x
        if last_dim <= 0 or total % last_dim != 0:
            raise ValueError(
                f"Cannot re-interleave packed quantized fused leaf {leaf_name or '<unknown>'} "
                f"(shape={tuple(x.shape)}) for tp={tp_size}: last dim {last_dim} does not evenly "
                f"divide logical fused width {total} (segments={segment_sizes})."
            )
        stride = total // last_dim
        if any(s % (tp_size * stride) != 0 for s in segment_sizes):
            raise ValueError(
                f"Cannot re-interleave packed quantized fused leaf {leaf_name or '<unknown>'} "
                f"(shape={tuple(x.shape)}, stride={stride}) for tp={tp_size}: segment sizes "
                f"{segment_sizes} do not divide cleanly by tp*stride={tp_size * stride} "
                "(quantization words/groups straddle segment or TP boundaries; load from a dense "
                "checkpoint with apply_quantization=True or load at the saved TP size)."
            )
        effective_segments = tuple(s // stride for s in segment_sizes)
    elif any(s % tp_size for s in segment_sizes):
        if allow_packed_stride:
            raise ValueError(
                f"Cannot re-interleave quantized fused leaf {leaf_name or '<unknown>'} "
                f"(shape={tuple(x.shape)}) for tp={tp_size}: segment sizes {segment_sizes} "
                f"are not divisible by tp={tp_size}."
            )
        return x

    eff_total = sum(effective_segments)
    xp = np if isinstance(x, np.ndarray) else jnp
    locals_ = [s // tp_size for s in effective_segments]
    if to_canonical:
        ranked = xp.reshape(x, (*x.shape[:-1], tp_size, eff_total // tp_size))
        parts = xp.split(ranked, np.cumsum(locals_)[:-1].tolist(), axis=-1)
        return xp.concatenate(
            [xp.reshape(p, (*x.shape[:-1], s)) for p, s in zip(parts, effective_segments, strict=True)], axis=-1
        )
    segs = xp.split(x, np.cumsum(effective_segments)[:-1].tolist(), axis=-1)
    per_rank = [
        seg[..., r * loc : (r + 1) * loc] for r in range(tp_size) for seg, loc in zip(segs, locals_, strict=True)
    ]
    return xp.concatenate(per_rank, axis=-1)


@functools.lru_cache(maxsize=64)
def _jit_identity_reshard(sharding: tp.Any):
    return jax.jit(lambda x: x, out_shardings=sharding)


def _reshard_like_source(new_value: tp.Any, source: tp.Any) -> tp.Any:
    """Re-apply ``source``'s sharding after a shape-preserving layout transform."""
    if not isinstance(new_value, jax.Array) or isinstance(new_value, jax.core.Tracer):
        return new_value
    src_sharding = getattr(source, "sharding", None)
    new_sharding = getattr(new_value, "sharding", None)
    if src_sharding is None or new_sharding == src_sharding:
        return new_value
    if isinstance(new_sharding, jax.sharding.NamedSharding):
        try:
            return jax.device_put(new_value, src_sharding)
        except AssertionError:
            pass
    try:
        reshard_fn = _jit_identity_reshard(src_sharding)
    except TypeError:
        reshard_fn = jax.jit(lambda x: x, out_shardings=src_sharding)
    return reshard_fn(new_value)


def _key_to_string(key: tp.Any) -> str:
    return ".".join(str(part) for part in key) if isinstance(key, tuple) else str(key)


def _is_quantized_leaf(key_str: str) -> bool:
    return any(key_str.endswith(s) or key_str.endswith(f"{s}.value") for s in _QUANTIZED_LEAF_SUFFIXES)


def _fused_leaf_markers(module_path: str) -> tuple[str, ...]:
    markers = []
    for suffix in _FUSED_LEAF_SUFFIXES:
        for prefix in (module_path, f"parameters.{module_path}"):
            marker = f"{prefix}{suffix}"
            markers.extend((marker, f"{marker}.value"))
    return tuple(markers)


def _matches_fused_leaf(key_str: str, module_path: str) -> bool:
    return any(key_str == m or key_str.endswith(f".{m}") for m in _fused_leaf_markers(module_path))


def _matches_fused_optimizer_leaf(key_str: str, module_path: str) -> bool:
    return any(
        key_str == m or key_str.endswith(f".{m}") or key_str.startswith(f"{m}.") or f".{m}." in key_str
        for m in _fused_leaf_markers(module_path)
    )


def _match_keys(flat_state: dict, module_path: str) -> list[tp.Any]:
    return [key for key in flat_state if _matches_fused_leaf(_key_to_string(key), module_path)]


def _module_fused_specs(module) -> list[tuple[str, tuple[int, ...]]]:
    registry = getattr(module, "fused_params", None)
    if registry:
        return [(path, tuple(int(s) for s in sizes)) for path, sizes in registry.items()]
    return fused_layout_param_specs(module)


def _split_origin_conv1d_paths(specs: list[tuple[str, tuple[int, ...]]], flat_state: dict) -> set[str]:
    split_paths: set[str] = set()
    for module_path, _ in specs:
        if module_path.endswith(".conv1d"):
            parent = module_path[: -len(".conv1d")]
            if _match_keys(flat_state, f"{parent}.in_proj_qkv") and not _match_keys(
                flat_state, f"{parent}.in_proj_qkvz"
            ):
                split_paths.add(module_path)
    return split_paths


def _split_origin_conv1d_paths_in_tree(specs: list[tuple[str, tuple[int, ...]]], tree: tp.Any) -> set[str]:
    conv_parents = {p[: -len(".conv1d")]: p for p, _ in specs if p.endswith(".conv1d")}
    if not conv_parents:
        return set()
    seen_qkv: set[str] = set()
    seen_qkvz: set[str] = set()
    for path, _ in jax.tree_util.tree_leaves_with_path(tree):
        key_str = tree_path_to_string(path, sep=".")
        for parent in conv_parents:
            if _matches_fused_optimizer_leaf(key_str, f"{parent}.in_proj_qkv"):
                seen_qkv.add(parent)
            if _matches_fused_optimizer_leaf(key_str, f"{parent}.in_proj_qkvz"):
                seen_qkvz.add(parent)
    return {conv_parents[p] for p in (seen_qkv - seen_qkvz)}


def _apply(
    module,
    flat_state: dict,
    tp_size: int,
    *,
    to_canonical: bool,
    log_label: str,
    specs_override: list[tuple[str, tuple[int, ...]]] | None = None,
) -> dict:
    if tp_size <= 1:
        return flat_state
    specs = specs_override if specs_override is not None else _module_fused_specs(module)
    if not specs:
        return flat_state
    touched = 0
    for module_path, sizes in specs:
        for key in _match_keys(flat_state, module_path):
            key_str = _key_to_string(key)
            value = flat_state[key]
            is_param = hasattr(value, "value") and not hasattr(value, "shape")
            inner = value.value if is_param else value
            new_inner = _transform_last_axis(
                inner,
                sizes,
                tp_size,
                to_canonical=to_canonical,
                allow_packed_stride=_is_quantized_leaf(key_str),
                leaf_name=key_str,
            )
            if new_inner is not inner:
                new_inner = _reshard_like_source(new_inner, inner)
                touched += 1
                if is_param:
                    value.value = new_inner
                else:
                    flat_state[key] = new_inner
    if touched:
        logger.info(f"{log_label} {touched} fused parameter leaf/leaves for tp={tp_size}.")
    return flat_state


def _apply_pytree(
    module,
    tree: tp.Any,
    tp_size: int,
    *,
    to_canonical: bool,
    log_label: str,
    specs_override: list[tuple[str, tuple[int, ...]]] | None = None,
) -> tp.Any:
    if tree is None or tp_size <= 1:
        return tree
    specs = specs_override if specs_override is not None else _module_fused_specs(module)
    if not specs:
        return tree
    touched = 0

    def _maybe_transform(path, value):
        nonlocal touched
        key_str = tree_path_to_string(path, sep=".")
        for module_path, sizes in specs:
            if _matches_fused_optimizer_leaf(key_str, module_path):
                new_value = _transform_last_axis(
                    value,
                    sizes,
                    tp_size,
                    to_canonical=to_canonical,
                    allow_packed_stride=_is_quantized_leaf(key_str),
                    leaf_name=key_str,
                )
                if new_value is not value:
                    new_value = _reshard_like_source(new_value, value)
                    touched += 1
                return new_value
        return value

    out = jax.tree_util.tree_map_with_path(_maybe_transform, tree)
    if touched:
        logger.info(f"{log_label} {touched} fused optimizer-state leaf/leaves for tp={tp_size}.")
    return out


def canonicalize_fused_state(module, flat_state: dict, config: EasyDeLBaseConfig | None = None) -> dict:
    """Convert fused params from runtime TP-interleaved order to canonical contiguous order."""
    tp_size = tensor_parallel_size(config if config is not None else module.config)
    return _apply(module, flat_state, tp_size, to_canonical=True, log_label="Canonicalized")


def runtimeize_fused_state(module, flat_state: dict, config: EasyDeLBaseConfig | None = None) -> dict:
    """Convert fused params from canonical contiguous order to runtime TP interleave."""
    tp_size = tensor_parallel_size(config if config is not None else getattr(module, "config", None))
    return _apply(module, flat_state, tp_size, to_canonical=False, log_label="Re-interleaved")


def canonicalize_fused_optimizer_state(module, opt_state: tp.Any, config: EasyDeLBaseConfig | None = None) -> tp.Any:
    """Convert optimizer leaves for fused params to canonical order."""
    tp_size = tensor_parallel_size(config if config is not None else module.config)
    return _apply_pytree(module, opt_state, tp_size, to_canonical=True, log_label="Canonicalized")


def runtimeize_fused_optimizer_state(module, opt_state: tp.Any, config: EasyDeLBaseConfig | None = None) -> tp.Any:
    """Convert canonical optimizer leaves for fused params to runtime order."""
    tp_size = tensor_parallel_size(config if config is not None else getattr(module, "config", None))
    return _apply_pytree(module, opt_state, tp_size, to_canonical=False, log_label="Re-interleaved")


def _retp_common(module, container, *, saved_tp: int, target_tp: int, split_conv_fn, apply_fn):
    saved_tp, target_tp = int(saved_tp), int(target_tp)
    if container is None:
        return container
    specs = _module_fused_specs(module)
    if not specs:
        return container
    split_conv_paths = split_conv_fn(specs, container)
    if saved_tp == target_tp:
        if split_conv_paths and target_tp > 1:
            conv_specs = [s for s in specs if s[0] in split_conv_paths]
            return apply_fn(
                module,
                container,
                target_tp,
                to_canonical=False,
                log_label="Re-interleaved (split-origin conv1d)",
                specs_override=conv_specs,
            )
        return container
    container = apply_fn(
        module,
        container,
        saved_tp,
        to_canonical=True,
        log_label=f"De-interleaved (tp={saved_tp})",
        specs_override=[s for s in specs if s[0] not in split_conv_paths],
    )
    return apply_fn(module, container, target_tp, to_canonical=False, log_label="Re-interleaved", specs_override=specs)


def retp_fused_state(module, flat_state: dict, *, saved_tp: int, target_tp: int) -> dict:
    """Re-interleave fused params from ``saved_tp`` to ``target_tp``."""
    return _retp_common(
        module,
        flat_state,
        saved_tp=saved_tp,
        target_tp=target_tp,
        split_conv_fn=_split_origin_conv1d_paths,
        apply_fn=_apply,
    )


def retp_fused_optimizer_state(module, opt_state: tp.Any, *, saved_tp: int, target_tp: int) -> tp.Any:
    """Re-interleave fused optimizer moments from ``saved_tp`` to ``target_tp``."""
    return _retp_common(
        module,
        opt_state,
        saved_tp=saved_tp,
        target_tp=target_tp,
        split_conv_fn=_split_origin_conv1d_paths_in_tree,
        apply_fn=_apply_pytree,
    )


def _read_saved_linear_attention_flags(load_directory) -> tuple[bool | None, bool | None, bool]:
    if not load_directory:
        return None, None, False
    try:
        base = ePath(str(load_directory))
        config_path = base / "config.json"
        if not config_path.exists():
            config_path = base.parent / "config.json"
            if not config_path.exists():
                return None, None, False
        payload = json.loads(config_path.read_text())
    except Exception:  # pragma: no cover
        return None, None, False
    if not isinstance(payload, dict):
        return None, None, False
    candidates = [payload["text_config"], payload] if isinstance(payload.get("text_config"), dict) else [payload]
    saved_merged: bool | None = None
    saved_separate: bool | None = None
    for cfg in candidates:
        if saved_merged is None and "linear_attention_merged_split_proj" in cfg:
            saved_merged = bool(cfg["linear_attention_merged_split_proj"])
        if saved_separate is None and "linear_attention_separate_proj" in cfg:
            saved_separate = bool(cfg["linear_attention_separate_proj"])
    return saved_merged, saved_separate, True


def _replace_leaf_parent(key: tp.Any, old_child: str, new_child: str) -> tp.Any:
    if isinstance(key, tuple):
        if len(key) >= 2 and str(key[-2]) == old_child:
            return (*key[:-2], new_child, key[-1])
        if len(key) >= 3 and str(key[-3]) == old_child and str(key[-1]) == "value":
            return (*key[:-3], new_child, key[-2], key[-1])
        return key
    key_str = str(key)
    if key_str.startswith(f"{old_child}."):
        return f"{new_child}.{key_str[len(old_child) + 1 :]}"
    return key_str.replace(f".{old_child}.", f".{new_child}.")


def _check_linear_attention_mode_compat(
    load_directory, dotted: str, saved_merged: bool, live_merged: bool, live_split: bool, *, is_optimizer: bool
) -> None:
    prefix = "Optimizer checkpoint" if is_optimizer else "Checkpoint"
    noun = "moments" if is_optimizer else "weights"
    if saved_merged and not live_merged and not live_split:
        extra = (
            ""
            if is_optimizer
            else " Pass linear_attention_merged_split_proj=True (or linear_attention_separate_proj=True to unfuse into split projections)."
        )
        raise ValueError(
            f"{prefix} {load_directory} was saved with linear_attention_merged_split_proj=True "
            f"{'' if is_optimizer else '([Q|K|V|Z] layout) '}and cannot be loaded into default per-key-head packed mode "
            f"(layer {dotted}).{extra}"
        )
    if not saved_merged and live_merged:
        raise ValueError(
            f"{prefix} {load_directory} stores default per-key-head packed linear-attention {noun} "
            f"(linear_attention_merged_split_proj=False) and cannot be loaded with "
            f"linear_attention_merged_split_proj=True (layer {dotted})."
        )
    if not saved_merged and live_split:
        verb = "loaded into" if is_optimizer else "unfused into"
        raise ValueError(
            f"{prefix} {load_directory} stores default per-key-head packed linear-attention {noun} "
            f"and cannot be {verb} linear_attention_separate_proj=True (layer {dotted})."
        )
    if is_optimizer and saved_merged and live_split:
        raise ValueError(
            f"Optimizer checkpoint {load_directory} was saved with linear_attention_merged_split_proj=True "
            f"(merged in_proj_qkvz/in_proj_ba moments) and cannot be restored into a split-projection model "
            f"(layer {dotted}, e.g. explicit linear_attention_separate_proj=True or can_merge_tp fallback at "
            f"higher TP). Re-initialize the optimizer or resume at a TP size where "
            f"linear_attention_merged_split_proj stays active."
        )


def reconcile_linear_attention_native_layout(load_directory, module, flat_state: dict, *, saved_tp: int | None) -> int:
    """Validate and reconcile cross-mode Qwen3-Next/3.5 linear-attention native checkpoints."""
    if not flat_state:
        return 0
    saved_merged_flag, _, found_config = _read_saved_linear_attention_flags(load_directory)
    if not found_config:
        return 0
    saved_merged, eff_saved_tp = bool(saved_merged_flag), (1 if saved_tp is None else int(saved_tp))

    unfused_layers = 0
    seen: set[int] = set()
    for path, sub in iter_module_search(module, object):
        if id(sub) in seen or (gdr := getattr(sub, "linear_attention_layout", None)) is None:
            continue
        seen.add(id(sub))
        dotted = ".".join(str(p) for p in path)
        qkvz_keys = _match_keys(flat_state, f"{dotted}.in_proj_qkvz")
        if not qkvz_keys or _match_keys(flat_state, f"{dotted}.in_proj_qkv"):
            continue

        live_merged = bool(getattr(sub, "uses_merged_split_proj", False))
        live_split = bool(getattr(sub, "uses_split_proj", False))
        _check_linear_attention_mode_compat(
            load_directory, dotted, saved_merged, live_merged, live_split, is_optimizer=False
        )
        if not (saved_merged and live_split):
            continue

        ba_keys = _match_keys(flat_state, f"{dotted}.in_proj_ba")
        conv_keys = _match_keys(flat_state, f"{dotted}.conv1d")
        if any(_is_quantized_leaf(_key_to_string(k)) for k in (*qkvz_keys, *ba_keys)):
            raise ValueError(
                f"Cannot unfuse quantized linear_attention_merged_split_proj checkpoint into split "
                f"projections (layer {dotted}); load from a dense checkpoint or with a TP size where "
                f"linear_attention_merged_split_proj stays active."
            )

        qkvz_sizes = tuple(int(x) for x in gdr.qkvz_segment_sizes)
        conv_dim = int(gdr.key_dim) * 2 + int(gdr.value_dim)
        for key in list(qkvz_keys):
            raw = flat_state.pop(key)
            val = raw.value if hasattr(raw, "value") and not hasattr(raw, "shape") else raw
            canon = _transform_last_axis(val, qkvz_sizes, eff_saved_tp, to_canonical=True)
            qkv_part, z_part = (np if isinstance(canon, np.ndarray) else jnp).split(canon, [conv_dim], axis=-1)
            flat_state[_replace_leaf_parent(key, "in_proj_qkvz", "in_proj_qkv")] = qkv_part
            flat_state[_replace_leaf_parent(key, "in_proj_qkvz", "in_proj_z")] = z_part

        num_v_heads = int(getattr(sub, "num_v_heads", 0))
        for key in list(ba_keys):
            raw = flat_state.pop(key)
            val = raw.value if hasattr(raw, "value") and not hasattr(raw, "shape") else raw
            half = num_v_heads if num_v_heads > 0 else int(val.shape[-1]) // 2
            canon = _transform_last_axis(val, (half, half), eff_saved_tp, to_canonical=True)
            b_part, a_part = (np if isinstance(canon, np.ndarray) else jnp).split(canon, [half], axis=-1)
            flat_state[_replace_leaf_parent(key, "in_proj_ba", "in_proj_b")] = b_part
            flat_state[_replace_leaf_parent(key, "in_proj_ba", "in_proj_a")] = a_part

        conv_sizes = (int(gdr.key_dim), int(gdr.key_dim), int(gdr.value_dim))
        for key in list(conv_keys):
            raw = flat_state[key]
            is_param = hasattr(raw, "value") and not hasattr(raw, "shape")
            val = raw.value if is_param else raw
            canon = _transform_last_axis(val, conv_sizes, eff_saved_tp, to_canonical=True)
            if canon is not val:
                canon = _reshard_like_source(canon, val)
                if is_param:
                    raw.value = canon
                else:
                    flat_state[key] = canon
        unfused_layers += 1

    if unfused_layers:
        logger.info(
            "Unfused %d native merged-split linear-attention layer(s) (saved_tp=%d) into split projections.",
            unfused_layers,
            eff_saved_tp,
        )
    return unfused_layers


def validate_linear_attention_native_optimizer_layout(load_directory, module, opt_state: tp.Any) -> None:
    """Reject incompatible cross-mode linear-attention optimizer checkpoints."""
    if opt_state is None:
        return
    saved_merged_flag, _, found_config = _read_saved_linear_attention_flags(load_directory)
    if not found_config:
        return
    saved_merged = bool(saved_merged_flag)
    linear_subs: list[tuple[str, bool, bool]] = []
    seen: set[int] = set()
    for path, sub in iter_module_search(module, object):
        if id(sub) in seen or getattr(sub, "linear_attention_layout", None) is None:
            continue
        seen.add(id(sub))
        linear_subs.append(
            (
                ".".join(str(p) for p in path),
                bool(getattr(sub, "uses_merged_split_proj", False)),
                bool(getattr(sub, "uses_split_proj", False)),
            )
        )
    if not linear_subs:
        return
    seen_qkvz: set[str] = set()
    seen_qkv: set[str] = set()
    for path, _ in jax.tree_util.tree_leaves_with_path(opt_state):
        key_str = tree_path_to_string(path, sep=".")
        for dotted, _, _ in linear_subs:
            if _matches_fused_optimizer_leaf(key_str, f"{dotted}.in_proj_qkvz"):
                seen_qkvz.add(dotted)
            if _matches_fused_optimizer_leaf(key_str, f"{dotted}.in_proj_qkv"):
                seen_qkv.add(dotted)
    for dotted, live_merged, live_split in linear_subs:
        if dotted in seen_qkvz and dotted not in seen_qkv:
            _check_linear_attention_mode_compat(
                load_directory, dotted, saved_merged, live_merged, live_split, is_optimizer=True
            )


def write_fused_layout_marker(save_directory, tp_size: int = 1) -> None:
    """Record the tensor-parallel size whose interleave the checkpoint stores."""
    try:
        (ePath(str(save_directory)) / FUSED_LAYOUT_MARKER).write_text(json.dumps({FUSED_TP_FIELD: int(tp_size)}))
    except Exception as exc:  # pragma: no cover
        logger.warning(f"Could not write {FUSED_LAYOUT_MARKER}: {exc}")


def _tp_from_payload(payload: dict) -> int | None:
    tp_value = payload.get(FUSED_TP_FIELD)
    if tp_value is not None:
        return int(tp_value)
    return 1 if payload.get("fused_param_layout") == CANONICAL else None


def read_fused_checkpoint_tp(load_directory, config: EasyDeLBaseConfig | None = None) -> int | None:
    """Return the TP size whose interleave the checkpoint's fused params carry, or ``None``."""
    base = ePath(str(load_directory))
    for filename in (FUSED_LAYOUT_MARKER, "config.json"):
        try:
            path = base / filename
            if path.exists() and (tp_val := _tp_from_payload(json.loads(path.read_text()))) is not None:
                return tp_val
        except Exception:  # pragma: no cover
            pass
    if config is not None:
        if (tp_val := getattr(config, FUSED_TP_FIELD, None)) is not None:
            return int(tp_val)
        if getattr(config, "fused_param_layout", None) == CANONICAL:
            return 1
    return None


def _iter_sub_configs(value: tp.Any, config_cls: type) -> tp.Iterator[tp.Any]:
    if isinstance(value, config_cls):
        yield value
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_sub_configs(item, config_cls)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_sub_configs(item, config_cls)


def _walk_configs(config: EasyDeLBaseConfig, visitor: tp.Callable[[tp.Any], None]) -> None:
    from transformers import PretrainedConfig

    seen: set[int] = set()

    def _visit(cfg: tp.Any) -> None:
        if id(cfg) in seen:
            return
        seen.add(id(cfg))
        visitor(cfg)
        for value in vars(cfg).values():
            for sub in _iter_sub_configs(value, PretrainedConfig):
                _visit(sub)

    _visit(config)


def stamp_fused_tp_config(config: EasyDeLBaseConfig, tp_size: int) -> None:
    """Record ``fused_param_tp`` recursively across ``config`` and all sub-configs."""
    tp_int = int(tp_size)

    def _stamp(cfg: tp.Any) -> None:
        cfg.__dict__.pop("fused_param_layout", None)
        setattr(cfg, FUSED_TP_FIELD, tp_int)

    _walk_configs(config, _stamp)


def strip_fused_tp_config(config: EasyDeLBaseConfig) -> None:
    """Remove fused-layout bookkeeping fields recursively from ``config``."""

    def _strip(cfg: tp.Any) -> None:
        cfg.__dict__.pop("fused_param_layout", None)
        cfg.__dict__.pop(FUSED_TP_FIELD, None)

    _walk_configs(config, _strip)
