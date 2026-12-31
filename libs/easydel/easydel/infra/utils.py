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

"""Utility functions and helpers for EasyDeL infrastructure."""

from __future__ import annotations

import inspect
import math
import re
import sys
import types
import typing as tp
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache, partial, wraps

import jax
import jax.extend
import jax.tree_util
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from einops import rearrange
from jax import numpy as jnp
from jax.extend.core import jaxprs_in_params
from jaxtyping import Array, DTypeLike, PRNGKeyArray
from spectrax import nn, with_sharding_constraint
from tqdm.auto import tqdm

from easydel.layers import ParallelLinear, eLoRA
from easydel.utils.compiling_utils import hash_fn
from easydel.utils.traversals import flatten_dict, unflatten_dict

from .errors import EasyDeLBlockWiseFFNError
from .etils import GRADIENT_CHECKPOINT_TARGETS, EasyDeLGradientCheckPointers

warnings.filterwarnings("ignore", message="Primitive dynamic_update_slice was not handled by class")
logger = get_logger(__name__)

_ATTN_CHECKPOINT_NAME_PATTERN = re.compile(r"^attn_")
_LMHEAD_CHECKPOINT_NAME_PATTERN = re.compile(r"^lm_head_")
_MLP_CHECKPOINT_NAME_PATTERN = re.compile(r"^mlp_")

_SAVE_ATTN_FWD_PRIMITIVES = frozenset(
    "dot_product_attention_fwd dot_product_attention_fwd_wrapper "
    "dot_product_attention_fp8_fwd dot_product_attention_fp8_fwd_wrapper flash_attention_fwd".split()
)
_SELECTIVE_FLAG_SPECS: dict[str, tuple[str, str, str, str]] = {
    "attn": (
        "save_attn",
        "full",
        "attn_fwd_out attn_fwd_lse moe_route_meta",
        "flash_attn_fwd fa_fwd bs_fwd cwa_fwd cwa_sparse_ent_fwd dsa_sparse_fwd dsa_gather_fwd qsa_block_sparse_fwd qsa_block_topk_select_fwd",
    ),
    "attn_proj": ("save_attn_proj", "full", "attn_qkv attn_query attn_key attn_value", ""),
    "ssm": (
        "save_ssm",
        "lin",
        "ssm_fwd_out ssm_fwd_dA_cumsum ssm_fwd_prev_states ssm_fwd_chunk_gates gdr_fwd_out gdr_fwd_prev_h gdr_fwd_v_new kda_fwd_out kda_fwd_prev_h kda_fwd_v_new moe_route_meta",
        "",
    ),
    "ssm_inproj": ("save_ssm_inproj", "lin", "ssm_input_proj", ""),
    "conv": ("save_conv", "lin", "ssm_conv_out ssm_norm_out conv_fwd norm_fwd", "causal_conv1d_fwd rms_norm_gated_fwd"),
    "wy": (
        "wy_fraction",
        "lin",
        "gdr_fwd_wy kda_fwd_wy",
        "chunk_wy_prep_sm100 ssm2_chunk_cumsum_and_states",
    ),
    "gated_down": ("save_gated_down", "all", "gated_residual_down", ""),
    "mhc": (
        "save_mhc",
        "all",
        "mhc_coefficients mhc_logits",
        "mhc_coefficients_fwd mhc_expand_ mhc_collapse_ mhc_prefill_",
    ),
    "moe": ("moe_fraction", "moe", "moe_up_fwd moe_route_meta", ""),
    "route": (
        "save_moe_route",
        "moe",
        "moe_route_meta",
        "moe_group_topk_select_fwd_ moe_route_sort_block_scan moe_route_sort_block_scatter",
    ),
    "moe_shared": ("save_moe_shared", "moe", "moe_shared_up", ""),
    "moe_dispatch": ("save_moe_dispatch", "moe", "moe_dispatch", ""),
    "moe_down": ("save_moe_down", "moe", "mlp_down", ""),
}
_ALIASES = dict(proj="attn_proj", shared="moe_shared", dispatch="moe_dispatch", inproj="ssm_inproj", down="moe_down")
_FRAC_FIELDS = frozenset("moe_fraction wy_fraction save_ssm save_ssm_inproj save_moe_dispatch save_moe_down".split())
_TRUE_VALS, _FALSE_VALS = frozenset(("", "true", "yes", "on", "1")), frozenset(("false", "no", "off", "0"))


@dataclass(frozen=True)
class SelectiveRematConfig:
    """Parameterized selective-remat config (booleans or ``[0, 1]`` layer fractions)."""

    save_attn: bool = False
    save_ssm: bool | float = False
    save_attn_proj: bool = False
    save_conv: bool = False
    save_mhc: bool = False
    save_moe_shared: bool = False
    save_ssm_inproj: bool | float = False
    save_moe_dispatch: bool | float = False
    save_moe_down: bool | float = False
    moe_fraction: float = 0.0
    wy_fraction: float = 0.0
    save_moe_route: bool = False
    save_gated_down: bool = False

    def __post_init__(self) -> None:
        for f in _FRAC_FIELDS:
            v = float(getattr(self, f))
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"SelectiveRematConfig.{f} must be in [0.0, 1.0], got {v!r}.")


_SELECTIVE_BASE_PRESETS = {
    "save_attn_fwd": SelectiveRematConfig(save_attn=True),
    "save_attn_ssm_fwd": SelectiveRematConfig(save_attn=True, save_ssm=True),
    "save_attn_ssm_moe_fwd": SelectiveRematConfig(save_attn=True, save_ssm=True, moe_fraction=1.0),
    "save_attn_ssm_inproj_moe_fwd": SelectiveRematConfig(
        save_attn=True, save_attn_proj=True, save_ssm=True, save_ssm_inproj=True, moe_fraction=1.0
    ),
}
SELECTIVE_FWD_REMAT_POLICIES: frozenset[str] = frozenset(_SELECTIVE_BASE_PRESETS)


def parse_selective_remat_spec(policy: tp.Any) -> SelectiveRematConfig | None:
    """Parse a selective-remat preset, ``selective:...`` / ``<preset>:...`` spec, or config."""
    if isinstance(policy, SelectiveRematConfig):
        return policy
    raw = policy.value if hasattr(policy, "value") else policy
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if s in _SELECTIVE_BASE_PRESETS:
        return _SELECTIVE_BASE_PRESETS[s]
    prefix, sep, body = s.partition(":")
    base = prefix.strip().lower()
    cfg = (SelectiveRematConfig() if base == "selective" else _SELECTIVE_BASE_PRESETS.get(base)) if sep else None
    if cfg is None:
        return None
    updates: dict[str, tp.Any] = {}
    for tok in (t.strip() for t in body.split(",") if t.strip()):
        key, eq, vs = tok.partition("=")
        canon = _ALIASES.get(k := key.strip().lower(), k)
        if canon not in _SELECTIVE_FLAG_SPECS:
            raise ValueError(f"Unknown selective-remat option {key.strip()!r} in {policy!r}.")
        fld, v = _SELECTIVE_FLAG_SPECS[canon][0], vs.strip().lower()
        is_frac = fld in _FRAC_FIELDS
        if not eq or v in _TRUE_VALS or v in _FALSE_VALS:
            b = (not eq) or (v in _TRUE_VALS)
            updates[fld] = float(b) if is_frac else b
        elif is_frac:
            updates[fld] = float(v)
        else:
            raise ValueError(f"Invalid boolean selective-remat value: {vs!r}.")
    return replace(cfg, **updates)


def is_selective_remat_policy(policy: tp.Any) -> bool:
    try:
        return parse_selective_remat_spec(policy) is not None
    except ValueError:
        return False


def _select_by_fraction(index: int | None, fraction: bool | float, total: int | None = None) -> bool:
    frac = float(fraction)
    if frac <= 0.0 or frac >= 1.0 or index is None:
        return frac > 0.0
    idx = int(index)
    if total is not None and int(total) > 0:
        tot, tgt = int(total), min(int(total), max(0, round(frac * int(total))))
        return ((idx + 1) * tgt) // tot > (idx * tgt) // tot
    return math.floor((idx + 1) * frac + 1e-12) > math.floor(idx * frac + 1e-12)


@lru_cache(maxsize=128)
def _build_selective_policy(flags: tuple[str, ...]) -> tuple[str, tp.Callable]:
    if not flags:
        return "nothing", jax.checkpoint_policies.nothing_saveable
    save_names = frozenset(n for f in flags for n in _SELECTIVE_FLAG_SPECS[f][2].split())
    prefixes = tuple(p for f in flags for p in _SELECTIVE_FLAG_SPECS[f][3].split())
    save_attn = "attn" in flags

    def _policy(prim, *avals, **params) -> bool:
        del avals
        nm = getattr(prim, "name", "")
        if nm == "name":
            return params.get("name") in save_names
        if save_attn and nm in _SAVE_ATTN_FWD_PRIMITIVES:
            return True
        if prefixes and nm in ("ejkernel_tilelang_kernel_call", "ejkernel_cute_kernel_call"):
            pf = params.get("prim_func") if nm == "ejkernel_tilelang_kernel_call" else params.get("fn")
            return str((getattr(pf, "attrs", None) or {}).get("global_symbol", getattr(pf, "__name__", ""))).startswith(
                prefixes
            )
        return False

    _policy._easydel_selective_fwd_policy = True  # type: ignore[attr-defined]
    return "_".join(flags), _policy


def _select_checkpoint_names_by_regex(
    *,
    include_patterns: Sequence[re.Pattern[str]] | None = None,
    exclude_patterns: Sequence[re.Pattern[str]] | None = None,
) -> list[str]:
    """Filter the registry of checkpoint target names by include/exclude regex."""
    names = [str(name) for name in GRADIENT_CHECKPOINT_TARGETS]
    if include_patterns:
        names = [name for name in names if any(pattern.search(name) for pattern in include_patterns)]
    if exclude_patterns:
        names = [name for name in names if not any(pattern.search(name) for pattern in exclude_patterns)]
    if not names:
        raise ValueError("Regex-based checkpoint target selection resolved to an empty set.")
    return names


def quick_gelu(x):
    """Quick GELU activation: ``x * sigmoid(1.702 * x)``."""
    return x * jax.nn.sigmoid(1.702 * x)


def relu2(x):
    """Squared ReLU activation: ``relu(x) ** 2``."""
    return jnp.square(jax.nn.relu(x))


# Registry of activation functions by name.
#
# Maps activation function names to their implementations.
# Supports common activations used in neural networks.
ACT2FN = {
    "gelu": partial(jax.nn.gelu, approximate=False),
    "relu": jax.nn.relu,
    "relu2": relu2,
    "silu": jax.nn.silu,
    "swish": jax.nn.silu,
    "gelu_new": partial(jax.nn.gelu, approximate=True),
    "gelu_pytorch_tanh": partial(jax.nn.gelu, approximate=True),
    "tanh": jax.nn.tanh,
    "sigmoid": jax.nn.sigmoid,
    "leaky_relu": partial(jax.nn.leaky_relu, negative_slope=0.01),
    "glu": jax.nn.glu,
    "elu": jax.nn.elu,
    "softmax": jax.nn.softmax,
    "quick_gelu": quick_gelu,
}

ROPE_TYPES = tp.Literal["none", "linear", "dynamic", "yarn", "su", "llama3", "longrope"] | None


with_sharding_constraint = with_sharding_constraint


def canonicalize_dtype(
    *args,
    dtype: jax.numpy.dtype | None = None,
    inexact: bool = True,
) -> jax.numpy.dtype:
    """Canonicalize an optional dtype to a definitive JAX dtype."""
    if dtype is None:
        args_filtered = [jax.numpy.asarray(x) for x in args if x is not None]
        dtype = jax.numpy.result_type(*args_filtered)
        if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
            dtype = jax.numpy.promote_types(jax.numpy.float32, dtype)
    if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
        raise ValueError(f"Dtype must be inexact: {dtype}")
    return dtype


def get_gradient_checkpoint_policy(
    name: str | EasyDeLGradientCheckPointers | SelectiveRematConfig,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tp.Callable:
    """Get a gradient checkpointing policy by name, preset, or selective spec."""
    if (cfg := parse_selective_remat_spec(name)) is not None:
        flags = tuple(sorted(f for f, (fld, *_) in _SELECTIVE_FLAG_SPECS.items() if float(getattr(cfg, fld)) > 0.0))
        return _build_selective_policy(flags)[1]

    if isinstance(name, EasyDeLGradientCheckPointers):
        name = name.value

    if name == "save_only_these_names":
        if save_names is None:
            raise ValueError("save_names must be provided when using 'save_only_these_names' policy")
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "attn_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_ATTN_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_attn_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN, _ATTN_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(exclude_patterns=[_LMHEAD_CHECKPOINT_NAME_PATTERN])
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "attn_lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_ATTN_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name == "mlp_lmhead_notsaveable":
        save_names = _select_checkpoint_names_by_regex(
            exclude_patterns=[_MLP_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN]
        )
        return jax.checkpoint_policies.save_only_these_names(*save_names)

    elif name in ["save_anything_except_these_names", "save_any_names_but_these"]:
        if exclude_names is None:
            raise ValueError("exclude_names must be provided when using exclude-based policies")
        return jax.checkpoint_policies.save_any_names_but_these(*exclude_names)

    gradients = dict(
        everything_saveable=jax.checkpoint_policies.everything_saveable,
        nothing_saveable=jax.checkpoint_policies.nothing_saveable,
        dots_saveable=jax.checkpoint_policies.dots_saveable,
        checkpoint_dots=jax.checkpoint_policies.checkpoint_dots,
        dots_with_no_batch_dims_saveable=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
        checkpoint_dots_with_no_batch_dims=jax.checkpoint_policies.checkpoint_dots_with_no_batch_dims,
        save_from_both_policies=jax.checkpoint_policies.save_from_both_policies,
    )

    if name not in gradients:
        raise KeyError(f"Unknown checkpoint policy: {name}")

    return gradients[name]


def create_transformer_checkpoint_policy(
    save_attention: bool = True,
    save_mlp: bool = True,
    save_residuals: bool = True,
    save_layer_outputs: bool = False,
    save_embeddings: bool = False,
    custom_names: list[str] | None = None,
) -> tp.Callable:
    """Create a checkpoint policy optimized for transformer models."""
    names_to_save = []

    if save_attention:
        names_to_save.extend(["attn_query", "attn_key", "attn_value", "attn_output"])

    if save_mlp:
        names_to_save.extend(["mlp_gate", "mlp_up", "mlp_down", "mlp_output"])

    if save_residuals:
        names_to_save.extend(["residual"])

    if save_layer_outputs:
        names_to_save.extend(["layer_output"])

    if save_embeddings:
        names_to_save.extend(["embeddings", "model_output", "lm_head_output"])

    if custom_names:
        names_to_save.extend(custom_names)

    if not names_to_save:
        return jax.checkpoint_policies.nothing_saveable

    return jax.checkpoint_policies.save_only_these_names(*names_to_save)


def add_start_docstrings(*docstr):
    """Decorator factory that prepends docstring fragments to a function's ``__doc__``."""

    def docstring_decorator(fn):
        """Concatenate the captured docstring snippets onto ``fn.__doc__``."""
        fn.__doc__ = "".join(docstr) + (fn.__doc__ if fn.__doc__ is not None else "")
        return fn

    return docstring_decorator


def blockwise_ffn(remat_ffn: tp.Callable, inputs: jax.Array, chunk_size: int) -> jax.Array:
    """Apply a feed-forward network block-wise to reduce memory usage."""
    try:
        seq_len = inputs.shape[1]
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if seq_len <= chunk_size:
            return remat_ffn(inputs)
        main_len = (seq_len // chunk_size) * chunk_size
        inputs_chunked = rearrange(inputs[:, :main_len], "b (c n) d -> c b n d", n=chunk_size)
        _, outputs = jax.lax.scan(
            f=lambda carry, x: (carry, remat_ffn(x)),
            init=jnp.array(0, dtype=jnp.int32),
            xs=inputs_chunked,
            unroll=True,
        )
        outputs = rearrange(outputs, "c b n d -> b (c n) d")
        if main_len < seq_len:
            outputs = jnp.concatenate([outputs, remat_ffn(inputs[:, main_len:])], axis=1)
        return outputs
    except Exception as e:
        raise EasyDeLBlockWiseFFNError(
            "You Are using BlockWise FFN from near-infinite-context length paper and you might be passing "
            "input arguments in wrong way in case that you don't want to use this just pass "
            "`use_scan_mlp=False` in "
            "model config or in config_kwargs in AutoEasyDeLModelFor... or change `scan_mlp_chunk_size` "
            f"in configs for more information read Docs.\nOriginal Error\n{e}"
        ) from e


def is_flatten(pytree: dict):
    """Return whether *pytree* uses flat tuple-path keys instead of nested dicts."""
    mpl = next(iter(pytree.keys()))
    return isinstance(mpl, tuple)


def apply_lora_to_layers(
    model: spx.Module,
    /,
    *,
    lora_rank: int,
    lora_pattern: str | None = None,
    verbose: bool = True,
    rngs: spx.Rngs | None = None,
) -> spx.Module:
    """Wrap matching ``ParallelLinear`` modules with EasyDeL's LoRA adapter."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    if not (lora_rank > 0):
        raise ValueError("lora_rank should be a positive value and higher than `0`.")
    if lora_pattern is None:
        lora_pattern = ".*"
    if rngs is None:
        rngs = spx.Rngs(0)
    pattern = re.compile(lora_pattern)

    with tqdm(
        total=len([p[0] for p in iter_module_search(model, ParallelLinear)]),
        desc="Applying LoRA",
        disable=not verbose,
    ) as pbar:
        for path, _ in iter_module_search(model, ParallelLinear):
            if pattern.search(".".join([str(p) for p in path])):
                base_module: ParallelLinear = get_module_from_path(model=model, path=path)
                set_module_from_path(
                    model=model,
                    path=path,
                    new_value=eLoRA(
                        base_module.in_features,
                        lora_rank,
                        base_module.out_features,
                        base_module=base_module,
                        rngs=rngs,
                        dtype=base_module.dtype,
                    ),
                )
            pbar.update(1)

    return model


def split_lora_parameters(model: spx.Module) -> tp.Any:
    """Extract the ``lora_a`` / ``lora_b`` adapter weights from every LoRA layer."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search

    od = {}
    with tqdm(
        total=len([p[0] for p in iter_module_search(model, nn.LoRA)]),
        desc="Split LoRA Params",
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            od.update({path: {"lora_a": base_module.lora_a, "lora_b": base_module.lora_b}})
            pbar.update(1)
    return unflatten_dict(od)


def merge_lora_parameters(model: spx.Module, lora_tree: dict) -> spx.Module:
    """Restore LoRA adapter weights from *lora_tree* back onto *model*."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search

    if not is_flatten(lora_tree):
        lora_tree = flatten_dict(lora_tree)
    with tqdm(
        total=len([p[0] for p in iter_module_search(model, nn.LoRA)]),
        desc="Merge LoRA Params",
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            base_module.lora_b = lora_tree[(*path, "lora_b")]
            base_module.lora_a = lora_tree[(*path, "lora_a")]
            pbar.update(1)
    return model


def unwrap_lora_to_layers(
    model: spx.Module,
    /,
    *,
    verbose: bool = True,
) -> spx.Module:
    """Merge LoRA adapters into their base linear layers and drop the wrappers."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    lora_paths = [p[0] for p in iter_module_search(model, nn.LoRA)]
    with tqdm(
        total=len(lora_paths),
        desc="Unwrapping LoRA Layers",
        disable=not verbose,
    ) as pbar:
        for path, _ in iter_module_search(model, nn.LoRA):
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            with jax.default_matmul_precision("float32"):
                delta = base_module.lora_a.value @ base_module.lora_b.value
                if base_module.has_alpha:
                    # Mirror the forward pass: ``nn.LoRA``/``eLoRA`` scale the
                    # delta by ``alpha / rank``, so the merged weight must carry
                    # the same factor to remain equivalent to the wrapped module.
                    delta = delta * base_module._scale(delta.dtype)
                base_module.base_module.weight.value = base_module.base_module.weight.value + delta
            del base_module.lora_a, base_module.lora_b
            set_module_from_path(
                model=model,
                path=path,
                new_value=base_module.base_module,
            )
            pbar.update(1)

    return model


def extract_static_parameters(module):
    """Resolve ``static_argnums`` for a module's ``forward`` / ``__call__``."""

    # Predefined list of parameters to check for static status
    target_params = [
        "causal_mask",
        "frequencies",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "mode",
    ]
    obj = None
    for candidate_name in ("forward", "__call__"):
        candidate = getattr(module, candidate_name, None)
        if isinstance(candidate, (types.FunctionType, types.MethodType)):
            obj = candidate
            break
    if obj is not None:
        static_args = ()
        try:
            # Avoid inspect.unwrap() here; decorated callables can have cyclic
            # __wrapped__ chains in some runtimes (seen with remat wrappers).
            signature = inspect.signature(obj, follow_wrapped=False)
        except (TypeError, ValueError):
            return static_args
        for idx, (param_name, _param) in enumerate(signature.parameters.items()):
            if param_name in target_params:
                static_args += (idx,)
        return static_args
    return None


M = tp.TypeVar("M", bound=spx.Module)

_ACTIVE_REMAT_MODULE_REBINDER: ContextVar[tp.Callable[..., tp.Any] | None] = ContextVar(
    "easydel_active_remat_module_rebinder", default=None
)


@contextmanager
def active_remat_module_rebinder(rebinder: tp.Callable[..., tp.Any] | None):
    tok = _ACTIVE_REMAT_MODULE_REBINDER.set(rebinder)
    try:
        yield rebinder
    finally:
        _ACTIVE_REMAT_MODULE_REBINDER.reset(tok)


@tp.overload
def auto_remat(  # pyright: ignore[reportOverlappingOverload]
    module: type[M],
    /,
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M]:
    """Single-module overload: see :func:`auto_remat` for full documentation."""
    ...


@tp.overload
def auto_remat(
    module1: type[M],
    module2: type[M],
    /,
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tuple[type[M], type[M]]:
    """Two-module overload: see :func:`auto_remat` for full documentation."""
    ...


@tp.overload
def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tuple[type[M], ...]:
    """Variadic overload: see :func:`auto_remat` for full documentation."""
    ...


def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M] | tuple[type[M], ...]:
    """Apply gradient checkpointing (rematerialization) to module(s)."""
    if policy == EasyDeLGradientCheckPointers.NONE or policy in ["", "none"]:
        if len(modules) == 1:
            return modules[0]
        return modules
    if isinstance(policy, (str, EasyDeLGradientCheckPointers, SelectiveRematConfig)):
        policy = get_gradient_checkpoint_policy(policy, save_names, exclude_names)
    elif not callable(policy):
        raise ValueError(f"Invalid policy type: {type(policy)}")

    is_selective = bool(getattr(policy, "_easydel_selective_fwd_policy", False))
    outs = ()
    for module in modules:
        assert issubclass(module, spx.Module)
        if is_selective and issubclass(module, ParallelLinear):
            outs += (module,)
            continue
        if getattr(module.forward, "_easydel_auto_remat_wrapped", False):
            outs += (module,)
            continue

        static_argnums = extract_static_parameters(module=module)
        if static_argnums is None:
            static_argnums = ()

        raw_forward = module.forward
        rematted_forward = spx.remat(fn=raw_forward, prevent_cse=prevent_cse, policy=policy, mutable=["rng"])

        @wraps(raw_forward)
        def _bound_remat(self, *args, _rf=rematted_forward, _raw=raw_forward, **kwargs):
            rb = _ACTIVE_REMAT_MODULE_REBINDER.get()
            if rb is None:
                return _rf(self, *args, **kwargs)
            # A sharded rebinder needs to put the parameter all-gathers inside
            # this very checkpoint, not wrap a second checkpoint around it.
            return rb(_rf, _raw, policy, prevent_cse, self, *args, **kwargs)

        _bound_remat._easydel_auto_remat_wrapped, _bound_remat._easydel_auto_remat_raw_forward = True, raw_forward  # type: ignore[attr-defined]
        module.forward = _bound_remat

        outs += (module,)

    if len(outs) == 1:
        return outs[0]
    return outs


_REMAT_SUBCLASS_CACHE: dict[tuple[type[spx.Module], str, bool], type[spx.Module]] = {}


def resolve_hybrid_remat_layer_cls(base_cls: type[M], *, policy, is_full_attention: bool, is_moe: bool, **kw) -> type[M]:
    """Resolve a cached rematerialized layer class for a hybrid attention/SSM/MoE layer."""
    cse = bool(kw.get("prevent_cse", True))
    if (cfg := parse_selective_remat_spec(policy)) is None:
        sn, ex = kw.get("save_names"), kw.get("exclude_names")
        return auto_remat(base_cls, policy=policy, prevent_cse=cse, save_names=sn, exclude_names=ex)
    is_lin = (not is_full_attention) if kw.get("is_linear_attention") is None else bool(kw["is_linear_attention"])
    li, mi, lidx, nl = kw.get("linear_idx"), kw.get("moe_idx"), kw.get("layer_idx"), kw.get("num_layers")
    kinds = {
        "all": (True, None, None),
        "full": (is_full_attention, None, None),
        "lin": (is_lin, lidx if li is None else li, kw.get("num_linear_layers") if li is not None else nl),
        "moe": (is_moe, lidx if mi is None else mi, kw.get("num_moe_layers") if mi is not None else nl),
    }
    sel = [
        f
        for f, (fld, k, *_) in _SELECTIVE_FLAG_SPECS.items()
        if kinds[k][0] and _select_by_fraction(kinds[k][1], getattr(cfg, fld), kinds[k][2])
    ]
    key, fn = _build_selective_policy(tuple(sorted(sel)))
    if (cached := _REMAT_SUBCLASS_CACHE.get((base_cls, key, cse))) is not None:
        return tp.cast(type[M], cached)
    raw = getattr(base_cls.forward, "_easydel_auto_remat_raw_forward", base_cls.forward)
    nm = f"_{base_cls.__name__}Remat_{key}"
    sub = type(nm, (base_cls,), {"__module__": base_cls.__module__, "__qualname__": nm, "forward": raw})
    if (mod := sys.modules.get(base_cls.__module__)) is not None and not hasattr(mod, nm):
        setattr(mod, nm, sub)
    _REMAT_SUBCLASS_CACHE[(base_cls, key, cse)] = rem = auto_remat(sub, policy=fn, prevent_cse=cse)
    return tp.cast(type[M], rem)


# Main FLOP counting function
def count_flop_jaxpr(jaxpr) -> int:
    """Estimate the FLOP count of a JAX ``Jaxpr`` by traversing its equations."""

    def get_shape_size(shape) -> int:
        """Calculate total size of an array shape."""
        return int(np.prod(shape)) if shape else 1

    def compute_binary_op_flops(eqn) -> int:
        """Generic FLOP counter for binary operations with broadcasting."""
        shape0 = eqn.invars[0].aval.shape
        shape1 = eqn.invars[1].aval.shape
        output_shape = np.broadcast_shapes(shape0, shape1)
        return get_shape_size(output_shape)

    def compute_unary_op_flops(eqn) -> int:
        """FLOP counter for unary operations."""
        shape = eqn.invars[0].aval.shape
        return get_shape_size(shape)

    def compute_dot_general_flops(eqn) -> int:
        """Compute FLOPs for dot_general operation."""
        shapes = [var.aval.shape for var in eqn.invars]
        if len(shapes) != 2:
            return 0

        dimension_numbers = eqn.params.get("dimension_numbers", None)
        if not dimension_numbers:
            return 0

        (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers

        contracting_size = np.prod([shapes[0][d] for d in lhs_contract])

        batch_size = np.prod([shapes[0][d] for d in lhs_batch])
        lhs_remaining = [d for i, d in enumerate(shapes[0]) if i not in lhs_contract and i not in lhs_batch]
        rhs_remaining = [d for i, d in enumerate(shapes[1]) if i not in rhs_contract and i not in rhs_batch]
        out_size = batch_size * np.prod(lhs_remaining) * np.prod(rhs_remaining)

        # Each output element requires 2*contracting_size - 1 operations
        return int(out_size * (2 * contracting_size - 1))

    def compute_conv_flops(eqn) -> int:
        """Compute FLOPs for convolution operation."""
        rhs_shape = eqn.invars[1].aval.shape

        dimension_numbers = eqn.params.get("dimension_numbers", None)
        if not dimension_numbers:
            return 0

        # ``ConvDimensionNumbers`` stores integer dimension positions:
        # lhs_spec = (batch, feature, *spatial), rhs_spec = (out_feature, in_feature, *spatial),
        # out_spec = (batch, feature, *spatial).
        _lhs_spec, rhs_spec, out_spec = dimension_numbers
        out_shape = eqn.outvars[0].aval.shape

        batch_size = out_shape[out_spec[0]]
        out_channels = out_shape[out_spec[1]]
        # The kernel's input-feature dim is already divided by ``feature_group_count``.
        in_channels_per_group = rhs_shape[rhs_spec[1]]

        out_spatial_size = 1
        for d in out_spec[2:]:
            out_spatial_size *= out_shape[d]
        kernel_size = 1
        for d in rhs_spec[2:]:
            kernel_size *= rhs_shape[d]

        ops_per_point = 2 * kernel_size * in_channels_per_group - 1
        total_points = batch_size * out_spatial_size * out_channels

        return int(ops_per_point * total_points)

    def compute_reduce_flops(eqn) -> int:
        """Compute FLOPs for reduction operations."""
        shape = eqn.invars[0].aval.shape
        reduced_axes = eqn.params.get("axes", ())

        if not reduced_axes:
            return 0

        reduced_size = np.prod([shape[ax] for ax in reduced_axes])
        remaining_shape = [s for i, s in enumerate(shape) if i not in reduced_axes]
        remaining_size = np.prod(remaining_shape) if remaining_shape else 1

        return int(remaining_size * (reduced_size - 1))

    def compute_attention_flops(eqn) -> int:
        """Compute FLOPs for attention operation."""
        q_shape = eqn.invars[0].aval.shape
        k_shape = eqn.invars[1].aval.shape

        batch, q_len, num_heads, head_dim = q_shape
        _, kv_len, _, _ = k_shape

        qk_flops = batch * num_heads * q_len * kv_len * (2 * head_dim - 1)
        softmax_flops = batch * num_heads * q_len * (kv_len + (kv_len - 1) + 1)
        av_flops = batch * num_heads * q_len * head_dim * (2 * kv_len - 1)

        return qk_flops + softmax_flops + av_flops

    def count_scan_flops(eqn) -> int:
        """Count FLOPs in a scan operation (body FLOPs times the static trip count)."""
        scan_jaxpr = eqn.params.get("jaxpr", None)
        if scan_jaxpr is not None:
            body_flops = count_flop_jaxpr(scan_jaxpr)
            length = int(eqn.params.get("length", 1))
            return body_flops * length
        return 0

    def count_cond_flops(eqn) -> int:
        """Count FLOPs in a conditional operation (mean over the branches)."""
        branches = eqn.params.get("branches", None)
        if branches is None:
            branches = tuple(
                branch for branch in (eqn.params.get("true_jaxpr"), eqn.params.get("false_jaxpr")) if branch is not None
            )
        if not branches:
            return 0
        return sum(count_flop_jaxpr(branch) for branch in branches) // len(branches)

    def get_scatter_flops(eqn) -> int:
        """Count FLOPs in a scatter operation."""
        updates_shape = eqn.invars[2].aval.shape
        return get_shape_size(updates_shape)

    def compute_select_n_flops(eqn) -> int:
        """Compute FLOPs for select_n operation."""
        pred_shape = eqn.invars[0].aval.shape
        return get_shape_size(pred_shape)

    def compute_cumsum_flops(eqn) -> int:
        """Compute FLOPs for cumulative sum."""
        shape = eqn.invars[0].aval.shape
        axis = eqn.params.get("axis", 0)
        # Each element adds to the previous sum
        return get_shape_size(shape) - shape[axis]

    def compute_max_flops(eqn) -> int:
        """Compute FLOPs for max operation."""
        if len(eqn.invars) == 2:
            return compute_binary_op_flops(eqn)
        return compute_unary_op_flops(eqn)

    def compute_pow_flops(eqn) -> int:
        """Compute FLOPs for power operation."""
        if len(eqn.invars) == 2:
            shape0 = eqn.invars[0].aval.shape
            shape1 = eqn.invars[1].aval.shape
            output_shape = np.broadcast_shapes(shape0, shape1)
            return 8 * get_shape_size(output_shape)  # Power is expensive
        return 8 * get_shape_size(eqn.invars[0].aval.shape)

    def compute_integer_pow_flops(eqn) -> int:
        """Compute FLOPs for integer power."""
        shape = eqn.invars[0].aval.shape
        power = eqn.params.get("y", 2)
        return (power - 1) * get_shape_size(shape)

    def compute_and_flops(eqn) -> int:
        """Compute FLOPs for logical and operation."""
        return compute_binary_op_flops(eqn)

    def count_custom_vjp_flops(eqn) -> int:
        """Custom-VJP calls contribute nothing themselves; the generic sub-jaxpr recursion counts the body once."""
        return 0

    def compute_sqrt_flops(eqn) -> int:
        """Compute FLOPs for square root operation."""
        # Square root is typically more expensive than basic operations
        return 4 * compute_unary_op_flops(eqn)

    def compute_argmax_flops(eqn) -> int:
        """Compute FLOPs for argmax operation."""
        shape = eqn.invars[0].aval.shape
        axis = eqn.params.get("axes", (0,))[0]
        # For each output element, we need to compare n-1 elements where n is the size of the reduction axis
        remaining_size = get_shape_size(shape) // shape[axis]
        return remaining_size * (shape[axis] - 1)

    def compute_min_flops(eqn) -> int:
        """Compute FLOPs for min operation."""
        if len(eqn.invars) == 2:
            return compute_binary_op_flops(eqn)
        return compute_unary_op_flops(eqn)

    def compute_rem_flops(eqn) -> int:
        """Compute FLOPs for remainder operation."""
        # Remainder typically involves division and multiplication
        return 2 * compute_binary_op_flops(eqn)

    def compute_square_flops(eqn) -> int:
        """Compute FLOPs for square operation (x * x)."""
        # Square is a single multiplication of a number by itself
        shape = eqn.invars[0].aval.shape
        return get_shape_size(shape)

    def compute_triangular_solve_flops(eqn) -> int:
        """Compute FLOPs for triangular solve operation."""
        # For a triangular solve with a matrix of size n x n,
        # each row/column requires n^2/2 multiply-adds
        matrix_shape = eqn.invars[0].aval.shape
        n = matrix_shape[-1]  # Size of the last dimension
        batch_dims = matrix_shape[:-2]
        batch_size = np.prod(batch_dims) if batch_dims else 1
        return batch_size * n * (n + 1) * (2 * n + 1) // 6

    def compute_erf_inv_flops(eqn) -> int:
        """Compute FLOPs for inverse error function."""
        # erf_inv is computationally expensive, typically implemented
        # as a series expansion or numerical approximation
        return 15 * compute_unary_op_flops(eqn)

    def compute_or_flops(eqn) -> int:
        """Compute FLOPs for logical or operation."""
        return compute_binary_op_flops(eqn)

    def compute_shift_right_logical_flops(eqn) -> int:
        """Compute FLOPs for logical right shift."""
        return compute_binary_op_flops(eqn)

    # Dictionary mapping primitives to their FLOP counting functions
    primitive_flops: dict[str, tp.Callable] = {
        "mul": compute_binary_op_flops,
        "add": compute_binary_op_flops,
        "sub": compute_binary_op_flops,
        "div": compute_binary_op_flops,
        "gt": compute_binary_op_flops,
        "lt": compute_binary_op_flops,
        "ge": compute_binary_op_flops,
        "le": compute_binary_op_flops,
        "ne": compute_binary_op_flops,
        "eq": compute_binary_op_flops,
        "neg": compute_unary_op_flops,
        "sin": lambda eqn: 5 * compute_unary_op_flops(eqn),
        "cos": lambda eqn: 5 * compute_unary_op_flops(eqn),
        "exp": lambda eqn: 4 * compute_unary_op_flops(eqn),
        "log": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "log1p": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "tanh": lambda eqn: 7 * compute_unary_op_flops(eqn),
        "rsqrt": lambda eqn: 6 * compute_unary_op_flops(eqn),
        "dot_general": compute_dot_general_flops,
        "conv_general_dilated": compute_conv_flops,
        "reduce_sum": compute_reduce_flops,
        "reduce_max": compute_reduce_flops,
        "reduce_min": compute_reduce_flops,
        "scatter-add": get_scatter_flops,
        "scan": count_scan_flops,
        "cond": count_cond_flops,
        # Memory operations (0 FLOPs)
        "broadcast_in_dim": lambda eqn: 0,
        "reshape": lambda eqn: 0,
        "transpose": lambda eqn: 0,
        "slice": lambda eqn: 0,
        "gather": lambda eqn: 0,
        "concatenate": lambda eqn: 0,
        "convert_element_type": lambda eqn: 0,
        "dynamic_slice": lambda eqn: 0,
        "pad": lambda eqn: 0,
        # Parallel/Sharding operations (0 FLOPs)
        "pjit": lambda eqn: 0,
        "shard_map": lambda eqn: 0,
        "sharding_constraint": lambda eqn: 0,
        "dot_product_attention_fwd_wrapper": compute_attention_flops,
        "select_n": compute_select_n_flops,
        "cumsum": compute_cumsum_flops,
        "max": compute_max_flops,
        "iota": lambda eqn: 0,  # Memory operation, no FLOPs
        "pow": compute_pow_flops,
        "integer_pow": compute_integer_pow_flops,
        "and": compute_and_flops,
        "random_fold_in": lambda eqn: 0,  # Random number generation, no FLOPs
        "custom_vjp_call_jaxpr": count_custom_vjp_flops,
        "custom_vjp_call": count_custom_vjp_flops,
        "logistic": lambda eqn: 4 * compute_unary_op_flops(eqn),  # sigmoid function
        # No-op operations (0 FLOPs)
        "stop_gradient": lambda eqn: 0,  # Just passes through the value
        "squeeze": lambda eqn: 0,  # Reshapes data, no computation
        "copy": lambda eqn: 0,  # Memory operation only
        "split": lambda eqn: 0,
        "remat2": lambda eqn: 0,
        "random_seed": lambda eqn: 0,
        "random_unwrap": lambda eqn: 0,
        "random_wrap": lambda eqn: 0,
        "random_split": lambda eqn: 0,
        "random_bits": lambda eqn: 0,
        # Bitwise and type conversion operations
        "shift_right_logical": compute_shift_right_logical_flops,
        "or": compute_or_flops,
        "bitcast_convert_type": lambda eqn: 0,  # Type conversion, no computation
        "abs": compute_unary_op_flops,  # Single comparison/selection per element
        "erf_inv": compute_erf_inv_flops,  # Inverse error function
        "triangular_solve": compute_triangular_solve_flops,
        "square": compute_square_flops,
        "sqrt": compute_sqrt_flops,
        "argmax": compute_argmax_flops,
        "add_any": compute_binary_op_flops,  # Similar to regular add
        "min": compute_min_flops,
        "rem": compute_rem_flops,
    }

    # Primitives whose handler already accounts for their sub-jaxprs; the generic recursion below must
    # not visit those bodies again (it would double count them, and miss the scan trip count).
    self_recursing_primitives = frozenset({"scan", "cond"})

    flops = 0

    def visit_jaxpr(jaxpr):
        """Walk a jaxpr and accumulate FLOP estimates into the outer scope."""
        nonlocal flops
        for eqn in jaxpr.eqns:
            primitive_name = eqn.primitive.name
            if primitive_name in primitive_flops:
                flops += primitive_flops[primitive_name](eqn)
            else:
                warnings.warn(f"Unhandled primitive {primitive_name}", stacklevel=1)

            if primitive_name in self_recursing_primitives:
                continue
            for subjaxpr in jaxprs_in_params(eqn.params):
                visit_jaxpr(subjaxpr)

    visit_jaxpr(jaxpr)
    return flops


class CompilationTracker:
    """Tracks XLA compilation and FLOP counts across function calls."""

    def __init__(self):
        """Initialize the tracker in a not-yet-traced state."""
        self.first_time = True
        self.cached_flops = 0
        self.functions = None

    @property
    def online_flops(self):
        """Sum FLOPs across the currently tracked executables."""
        if self.functions is None:
            return 0
        cached_flops = 0
        for cm in self.functions:
            try:
                cached_flops += cm.cost_analysis()["flops"]
            except Exception:
                ...
        return cached_flops

    @contextmanager
    def trace_compilation(self):
        """Capture executables compiled inside the ``with`` block."""
        if self.first_time:
            before = set(jax.extend.backend.get_backend().live_executables())
            yield
            after = set(jax.extend.backend.get_backend().live_executables())
            new = after - before
            if new:
                cmpf = list(new)
                self.functions = cmpf
                for cm in cmpf:
                    try:
                        self.cached_flops += cm.cost_analysis()["flops"]
                    except Exception:
                        ...
            self.first_time = False
        else:
            yield


class ActivationType(StrEnum):
    """Enumeration of activation functions recognized by FLOP estimators."""

    GELU = "gelu"
    RELU = "relu"
    SILU = "silu"
    SWISH = "swish"
    GELU_NEW = "gelu_new"
    GELU_PYTORCH_TANH = "gelu_pytorch_tanh"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    LEAKY_RELU = "leaky_relu"
    GLU = "glu"
    ELU = "elu"
    SOFTMAX = "softmax"
    QUICK_GELU = "quick_gelu"


def flop_activation(activation_type: ActivationType, dim: int) -> float:
    """Estimate FLOPs for applying an activation across ``dim`` elements."""

    # FLOPs per element for different activation functions
    flops_per_element = {
        ActivationType.GELU: 8,  # Approximation with several operations
        ActivationType.GELU_NEW: 8,  # Approximation with tanh
        ActivationType.GELU_PYTORCH_TANH: 8,  # Similar to GELU_NEW
        ActivationType.RELU: 1,  # Just a max operation
        ActivationType.SILU: 4,  # x * sigmoid(x) - sigmoid + multiplication
        ActivationType.SWISH: 4,  # Same as SILU
        ActivationType.TANH: 5,  # Approximation of tanh
        ActivationType.SIGMOID: 4,  # Approximation of sigmoid
        ActivationType.LEAKY_RELU: 2,  # Comparison + multiplication for negative slope
        ActivationType.GLU: 5,  # Gated operation - sigmoid + multiplication
        ActivationType.ELU: 2,  # Comparison + exp for negative values
        ActivationType.SOFTMAX: 5,  # Similar cost as sigmoid + normalization
        ActivationType.QUICK_GELU: 2,  # Simple approximation x * sigmoid(1.702 * x)
    }
    return flops_per_element.get(activation_type, 1) * dim


class AttnMaskType(StrEnum):
    """Coarse attention-mask categories used by the eSurge scheduler."""

    FULL = "ATTN_MASK_FULL"
    SLIDING = "ATTN_MASK_SLIDING"
    CHUNK = "ATTN_MASK_CHUNK"
    LINEAR = "ATTN_MASK_LINEAR"

    @classmethod
    def from_hf(
        cls,
        hf_type: tp.Literal[
            "sliding_attention",
            "hybrid_sliding",
            "reference_sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
            "full_attention",
            "chunk_attention",
            "chunked_attention",
            "window_attention",
            "linear_attention",
            "kda_linear_attention",
            "hybrid",
            "parallel_hybrid",
            "qwen_sparse_attention",
            "indexed_attention",
            "conv",
            "moe",
        ],
    ):
        """Map a HuggingFace ``layer_types`` string to an :class:`AttnMaskType`."""
        if hf_type in (
            "sliding_attention",
            "hybrid_sliding",
            "reference_sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
        ):
            return AttnMaskType.SLIDING
        elif hf_type in (
            "full_attention",
            "linear_attention",
            "kda_linear_attention",
            "hybrid",
            "parallel_hybrid",
            "qwen_sparse_attention",
            "indexed_attention",  # transformers>=5.18 name for indexer (DSA/QSA) layers
            "conv",
            "moe",
        ):
            # eSurge cache grouping is page-table based; linear attention, conv,
            # pure MoE, and parallel hybrid layers (attention+SSM) are treated as
            # full-attention groups for scheduler compatibility.
            return AttnMaskType.FULL
        elif hf_type in ("chunk_attention", "chunked_attention", "window_attention"):
            return AttnMaskType.CHUNK
        else:
            raise ValueError(f"`hf_type` {hf_type} is not available")


@auto_pytree
class AttnMaskDetail:
    """Details for attention mask configuration."""

    mask_type: AttnMaskType
    size: int
    offset: int | None = None
    chunks: int | None = None
    bricks: int | None = None


from easydel.infra.factory import TaskType  # noqa: E402


@dataclass
class FlopCalcConfig:
    """Configuration for calculating FLOPs in transformer models."""

    # Core transformer body: for decoder-only and encoder-only models
    hidden_dim: int
    intermediate_dim: int
    num_layers: int  # number of decoder (or encoder-only) layers
    num_heads: int
    kv_heads: int
    head_dim: int
    seq_len: int  # decoder (or encoder-only) sequence length

    enc_num_layers: int = 0
    enc_seq_len: int = 0

    glu: bool = False
    num_experts: int = 1
    num_shared_experts: int = 0
    num_experts_per_tok: int = 1
    moe_intermediate_dim: int | None = None
    shared_expert_intermediate_dim: int = 0
    num_moe_layers: int | None = None
    layer_types: Sequence[str] | None = None
    sliding_window: int | None = None

    activation_type: ActivationType = ActivationType.GELU
    task: TaskType = TaskType.AUTO_BIND
    vocab_size: int = 0
    num_labels: int = 0

    # Vision tower (patch transformer)
    vision_hidden_dim: int = 0
    vision_intermediate_dim: int = 0
    vision_num_layers: int = 0
    vision_num_heads: int = 0
    vision_seq_len: int | None = 0
    vision_head_dim: int | None = None
    vision_activation_type: ActivationType = ActivationType.GELU

    include_loss: bool = False


def flop_layernorm(hidden_dim: int) -> float:
    """Estimate FLOPs for a single LayerNorm/RMSNorm over ``hidden_dim``."""
    return 8 * hidden_dim


def flop_attention(
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int | None,
    seq_len: int,
) -> float:
    """Estimate per-token FLOPs for a multi-head self-attention block."""
    if head_dim is None:
        head_dim = hidden_dim // num_heads
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    dense_proj = 2 * hidden_dim * hidden_dim
    key_query_logits = 2 * seq_len**2 * num_heads * head_dim
    mask = 3 * seq_len * seq_len * num_heads
    mask_value = 2 * seq_len * seq_len * head_dim * num_heads
    seq_flops = key_query_logits + mask + mask_value
    attn = seq_flops / seq_len
    return qkv_proj + dense_proj + attn


def flop_linear_attention(
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int | None,
    seq_len: int,
) -> float:
    """Estimate per-token FLOPs for linear-recurrent attention / state-space blocks."""
    if head_dim is None:
        head_dim = hidden_dim // num_heads
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    dense_proj = 2 * hidden_dim * hidden_dim
    recurrent_state = 4 * seq_len * num_heads * head_dim
    return qkv_proj + dense_proj + recurrent_state


def flop_cross_attention(
    hidden_dim: int,
    num_heads: int,
    enc_seq_len: int,
    dec_seq_len: int,
) -> float:
    """Estimate FLOPs for an encoder-decoder cross-attention block."""
    head_dim = hidden_dim // num_heads
    proj = 2 * hidden_dim * hidden_dim
    scores = 2 * head_dim * enc_seq_len * dec_seq_len * num_heads
    softmax = 5 * enc_seq_len * dec_seq_len * num_heads
    wsum = 2 * head_dim * enc_seq_len * dec_seq_len * num_heads
    out_proj = 2 * hidden_dim * hidden_dim
    return proj + scores + softmax + wsum + out_proj


def flop_dense_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for a dense FFN block (up + activation + down, optional gate)."""
    factor = 3 if cfg.glu else 2
    matmuls = 2 * factor * hidden_dim * intermediate_dim
    activation_flops = flop_activation(cfg.activation_type, intermediate_dim)
    return matmuls + activation_flops


def flop_moe_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for a Mixture-of-Experts FFN block."""
    expert_dim = cfg.moe_intermediate_dim or intermediate_dim
    active_expert_cost = flop_dense_mlp(cfg, hidden_dim, expert_dim) * max(cfg.num_experts_per_tok, 1)

    shared_dim = cfg.shared_expert_intermediate_dim or intermediate_dim
    shared_expert_cost = flop_dense_mlp(cfg, hidden_dim, shared_dim) * max(cfg.num_shared_experts, 0)

    router = 2 * hidden_dim * cfg.num_experts if cfg.num_experts > 1 else 0
    return active_expert_cost + shared_expert_cost + router


def _num_moe_layers(cfg: FlopCalcConfig, layers: int) -> int:
    """Return the number of MoE FFN layers contained in a trunk of ``layers`` blocks."""
    if cfg.num_experts <= 1:
        return 0
    if cfg.num_moe_layers is not None:
        return max(0, min(cfg.num_moe_layers, layers))
    return layers


def _attention_flops_for_layer(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    seq_len: int,
    layer_type: str | None,
) -> float:
    """Estimate attention FLOPs for one layer, honoring its layer-type marker."""
    layer_type = (layer_type or "").lower()
    if "sliding" in layer_type and cfg.sliding_window:
        seq_len = min(seq_len, cfg.sliding_window)
    if "linear" in layer_type or "mamba" in layer_type or "gated_delta" in layer_type:
        return flop_linear_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)
    return flop_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)


def flop_mlp(
    cfg: FlopCalcConfig,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Estimate FLOPs for an MLP / MoE FFN block."""
    if cfg.num_experts > 1:
        return flop_moe_mlp(cfg, hidden_dim, intermediate_dim)
    return flop_dense_mlp(cfg, hidden_dim, intermediate_dim)


def flop_lm_head(hidden_dim: int, vocab_size: int) -> float:
    """Estimate FLOPs for the LM head projection."""
    return 2 * hidden_dim * vocab_size + 5 * vocab_size


def flop_cls_head(hidden_dim: int, num_labels: int) -> float:
    """Estimate FLOPs for a classification head."""
    return 2 * hidden_dim * num_labels + 5 * num_labels


def flop_loss(num_classes: int) -> float:
    """Estimate FLOPs for the cross-entropy loss over ``num_classes``."""
    return 3 * num_classes + 2


def flop_transformer_body(
    layers: int,
    seq_len: int,
    hidden_dim: int,
    intermediate_dim: int,
    cfg: FlopCalcConfig,
) -> float:
    """Estimate FLOPs for the transformer trunk (attention + MLP + norms)."""
    if layers <= 0 or seq_len <= 0 or hidden_dim <= 0 or intermediate_dim <= 0 or cfg.num_heads <= 0:
        return 0.0

    ln = 2 * flop_layernorm(hidden_dim)
    layer_types = list(cfg.layer_types or ())
    if len(layer_types) < layers:
        layer_types.extend([None] * (layers - len(layer_types)))

    att = sum(
        _attention_flops_for_layer(cfg, hidden_dim, seq_len, layer_types[layer_idx]) for layer_idx in range(layers)
    )
    moe_layers = _num_moe_layers(cfg, layers)
    dense_layers = layers - moe_layers
    dense_mlp = flop_dense_mlp(cfg, hidden_dim, intermediate_dim)
    moe_mlp = flop_moe_mlp(cfg, hidden_dim, intermediate_dim) if moe_layers else 0.0
    return layers * ln + att + dense_layers * dense_mlp + moe_layers * moe_mlp


def flop_seq2seq(cfg: FlopCalcConfig) -> float:
    """Estimate FLOPs for an encoder-decoder seq2seq pass."""
    enc = flop_transformer_body(
        cfg.enc_num_layers,
        cfg.enc_seq_len,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg,
    )
    ln = 3 * flop_layernorm(cfg.hidden_dim)
    self_att = flop_attention(
        cfg.hidden_dim,
        cfg.num_heads,
        cfg.kv_heads,
        cfg.head_dim,
        cfg.seq_len,
    )
    cross_att = flop_cross_attention(
        cfg.hidden_dim,
        cfg.num_heads,
        cfg.enc_seq_len,
        cfg.seq_len,
    )
    mlp = flop_mlp(cfg, cfg.hidden_dim, cfg.intermediate_dim)
    dec = cfg.num_layers * (ln + self_att + cross_att + mlp)
    return enc + dec


def flop_vision_tower(cfg: FlopCalcConfig) -> float:
    """Estimate FLOPs for the vision tower trunk."""
    if (
        cfg.vision_num_layers <= 0
        or cfg.vision_hidden_dim <= 0
        or cfg.vision_intermediate_dim <= 0
        or cfg.vision_num_heads <= 0
        or cfg.vision_seq_len is None
        or cfg.vision_seq_len <= 0
    ):
        return 0.0

    vision_head_dim = cfg.vision_head_dim
    if vision_head_dim is None:
        vision_head_dim = cfg.vision_hidden_dim // cfg.vision_num_heads

    vision_cfg = replace(
        cfg,
        num_heads=cfg.vision_num_heads,
        kv_heads=cfg.vision_num_heads,
        head_dim=vision_head_dim,
        activation_type=cfg.vision_activation_type,
        glu=False,
        num_experts=1,
        num_shared_experts=0,
        num_experts_per_tok=1,
        moe_intermediate_dim=None,
        shared_expert_intermediate_dim=0,
        num_moe_layers=0,
        layer_types=None,
        sliding_window=None,
    )

    return flop_transformer_body(
        cfg.vision_num_layers,
        cfg.vision_seq_len,
        cfg.vision_hidden_dim,
        cfg.vision_intermediate_dim,
        vision_cfg,
    )


def flops_per_token(cfg: FlopCalcConfig) -> float:
    """Estimate task-specific FLOPs per token for the configured model."""
    body_cost = 0
    head_cost = 0
    loss_cost = 0

    if cfg.task in {
        TaskType.CAUSAL_LM,
        TaskType.DIFFUSION_LM,
    }:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task in {
        TaskType.SEQUENCE_CLASSIFICATION,
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.AUDIO_CLASSIFICATION,
    }:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)
        loss_cost = flop_loss(cfg.num_labels) if cfg.include_loss else 0

    elif cfg.task in {
        TaskType.SEQUENCE_TO_SEQUENCE,
        TaskType.SPEECH_SEQUENCE_TO_SEQUENCE,
    }:
        body_cost = flop_seq2seq(cfg)
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task == TaskType.VISION_LM:
        body_cost = flop_vision_tower(cfg)

    elif cfg.task == TaskType.IMAGE_TEXT_TO_TEXT:
        vision = flop_vision_tower(cfg)
        text = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )

        body_cost = vision + text
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0

    elif cfg.task == TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION:
        body_cost = flop_vision_tower(cfg)
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)

    elif cfg.task in {TaskType.BASE_MODULE, TaskType.BASE_VISION, TaskType.AUTO_BIND}:
        body_cost = flop_transformer_body(
            cfg.num_layers,
            cfg.seq_len,
            cfg.hidden_dim,
            cfg.intermediate_dim,
            cfg,
        )

    else:
        raise NotImplementedError(f"Unsupported task: {cfg.task}")

    return body_cost + head_cost + loss_cost


class ModuleCaches(spx.Buffer):
    """Cache container for module-level cached values."""

    def __init__(self, value, **kwargs):
        """Initialize a cache buffer holding *value*."""
        super().__init__(value, kind="cache", **kwargs)


class hashable_dict(dict):
    """Dict subclass that participates in static-hash JIT cache keys."""

    __hash__ = hash_fn


class ArrayParam(spx.Parameter):
    """Parameterized array with serializable initialization."""

    shape: Sequence[int]
    dtype: DTypeLike

    @property
    def init_method(self) -> str:
        """Initializer name retained by SpectraX graph/state round-trips."""
        return self.metadata.get("init_method", "normal")

    @init_method.setter
    def init_method(self, value: str) -> None:
        self.metadata["init_method"] = value

    @property
    def init_kwargs(self) -> hashable_dict | None:
        """Initializer arguments shared by eager and sequential initialization."""
        return self.metadata.get("init_kwargs")

    @init_kwargs.setter
    def init_kwargs(self, value: hashable_dict | None) -> None:
        self.metadata["init_kwargs"] = None if value is None else hashable_dict(value)

    def __init__(
        self,
        value: Array,
        *,
        shape: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        init_method: str = "normal",
        init_kwargs: hashable_dict | None = None,
        sharding: spx.Sharding | tuple[object | None, ...] | None = None,
        axis_names: tuple[object | None, ...] | None = None,
        **kwargs,
    ):
        """Construct a serializable, lazily-initializable parameter."""
        if init_kwargs is None:
            init_kwargs = hashable_dict()
        elif not isinstance(init_kwargs, hashable_dict):
            init_kwargs = hashable_dict(init_kwargs)
        kwargs.pop("use_ref", None)
        meta = kwargs.pop("metadata", {}) or {}
        meta.update(
            {
                "shape": tuple(shape) if shape is not None else tuple(value.shape),
                "dtype": jnp.dtype(dtype) if dtype is not None else value.dtype,
                "init_method": init_method,
                "init_kwargs": init_kwargs,
            }
        )
        super().__init__(value, metadata=meta, sharding=sharding, axis_names=axis_names, **kwargs)

    @classmethod
    def bound(
        cls,
        shape: Sequence[int],
        dtype: DTypeLike,
        init_method: str,
        init_kwargs: hashable_dict | None = None,
        *,
        key: PRNGKeyArray | None = None,
        value: Array | None = None,
        use_ref: bool | None = None,
        sharding: spx.Sharding | tuple[object | None, ...] | None = None,
        axis_names: tuple[object | None, ...] | None = None,
        **metadata,
    ):
        """Create an ArrayParam with initialized value."""
        if init_kwargs is None:
            init_kwargs = {}
        init_kwargs = hashable_dict(init_kwargs)
        # Some JAX initializers (zeros, ones) are direct functions that take (key, shape, dtype),
        # while others (normal, uniform, etc.) are factory functions that return an initializer.
        # We need to handle both cases.
        direct_initializers = {"zeros", "ones"}
        if init_method in direct_initializers:
            init_fn = getattr(jax.nn.initializers, init_method)
        else:
            init_fn = getattr(jax.nn.initializers, init_method, jax.nn.initializers.normal)(**init_kwargs)
        if value is None:
            value = init_fn(key, shape, dtype)
        return cls(
            value=value,
            shape=shape,
            dtype=dtype,
            init_method=init_method,
            init_kwargs=init_kwargs,
            use_ref=use_ref,
            sharding=sharding,
            axis_names=axis_names,
            **metadata,
        )

    def resure(self, key: PRNGKeyArray, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Reinitialize the parameter value with a new random key."""
        init_kwargs = self.init_kwargs
        if init_kwargs is None:
            init_kwargs = {}
        # Some JAX initializers (zeros, ones) are direct functions that take (key, shape, dtype),
        # while others (normal, uniform, etc.) are factory functions that return an initializer.
        direct_initializers = {"zeros", "ones"}
        if self.init_method in direct_initializers:
            init_fn = getattr(jax.nn.initializers, self.init_method)
        else:
            init_fn = getattr(jax.nn.initializers, self.init_method, jax.nn.initializers.normal)(**init_kwargs)
        val = init_fn(key, self.shape, self.dtype)

        if shard_fn is not None:
            val = shard_fn(val)

        self.value = val
        self.raw_value = val


if tp.TYPE_CHECKING:
    from transformers import BaseImageProcessor, FeatureExtractionMixin, PreTrainedTokenizerBase, ProcessorMixin

    ProcessingClassType = PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
else:
    ProcessingClassType = tp.Any


# Canonical implementations live in `easydel.infra.sharding`. These re-exports
# preserve the historical `easydel.infra.utils` import paths.
from .sharding import sanitize_partition_spec_for_shape, sanitize_partition_specs_for_shape_tree  # noqa: E402,F401


def device_put_or_shard_abstract(leaf: tp.Any, sharding: tp.Any) -> tp.Any:
    """Place concrete leaves, or attach sharding to abstract shape leaves."""
    if isinstance(leaf, jax.ShapeDtypeStruct):
        kwargs = {
            "sharding": sharding,
            "weak_type": getattr(leaf, "weak_type", False),
        }
        if hasattr(leaf, "manual_axis_type"):
            kwargs["manual_axis_type"] = leaf.manual_axis_type
        if hasattr(leaf, "is_ref"):
            kwargs["is_ref"] = leaf.is_ref
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, **kwargs)
    return jax.device_put(leaf, sharding)


def materialize_meta_leaves(tree: tp.Any, *, seed: int = 0) -> tp.Any:
    """Replace ShapeDtypeStruct placeholder leaves with concrete values."""
    import spectrax as spx

    def _materialize_rng_leaf(shape: tuple[int, ...], dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        nonlocal rng
        if not shape:
            return jnp.array(0, dtype=dtype), rng
        key_words = int(shape[-1])
        if key_words < 2:
            return jnp.zeros(shape, dtype=dtype), rng
        prefix = shape[:-1]
        count = int(np.prod(prefix, dtype=np.int64)) if prefix else 1
        keys = jax.random.split(rng, count + 1)
        rng = keys[0]
        raw_keys = jax.random.key_data(keys[1:]).reshape(count, -1)
        if key_words <= raw_keys.shape[-1]:
            packed = raw_keys[:, :key_words]
        else:
            padding = jnp.zeros((count, key_words - raw_keys.shape[-1]), dtype=raw_keys.dtype)
            packed = jnp.concatenate([raw_keys, padding], axis=-1)
        return packed.reshape(shape).astype(dtype), rng

    if isinstance(tree, spx.State):
        changed = False
        rng = jax.random.PRNGKey(seed)

        new_data: dict[str, dict[str, tp.Any]] = {}
        for collection, path, value in tree.items():
            if isinstance(value, jax.ShapeDtypeStruct):
                if collection == "rng":
                    value, rng = _materialize_rng_leaf(tuple(value.shape), value.dtype)
                else:
                    value = jnp.zeros(value.shape, dtype=value.dtype)
                changed = True
            new_data.setdefault(collection, {})[path] = value

        if not changed:
            return tree
        return spx.State(new_data)

    # Fallback for regular dict trees (legacy path).
    flat_tree = flatten_dict(tree)
    changed = False
    rng = jax.random.PRNGKey(seed)

    for leaf in flat_tree.values():
        value = getattr(leaf, "value", None)
        if not isinstance(value, jax.ShapeDtypeStruct):
            continue
        # Spectrax does not use RngCount / RngKey objects; rng leaves are
        # plain uint32 arrays in the ``rng`` collection.  If we encounter
        # a ShapeDtypeStruct in a generic dict tree, zero-fill it.
        leaf.value = jnp.zeros(value.shape, dtype=value.dtype)
        changed = True

    if not changed:
        return tree
    return unflatten_dict(flat_tree)


def jax_path_to_string(path: tuple[tp.Any, ...], sep: str = "/") -> str:
    """Render a JAX tree-key path as a forward-slash-separated string."""
    parts: list[str] = []
    for key in path:
        if isinstance(key, tuple | list):
            parts.append(jax_path_to_string(key, sep=sep))
        elif isinstance(key, jax.tree_util.SequenceKey):
            parts.append(str(key.idx))
        elif isinstance(key, jax.tree_util.DictKey):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey):
            parts.append(str(key.name))
        elif isinstance(key, jax.tree_util.FlattenedIndexKey):
            parts.append(str(key.key))
        else:
            parts.append(str(key))
    return sep.join(parts)
