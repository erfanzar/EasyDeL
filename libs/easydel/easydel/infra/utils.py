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
import re
import types
import typing as tp
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial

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

_REGEX_EXCLUDE_POLICIES: dict[str, tuple[re.Pattern[str], ...]] = {
    "mlp_notsaveable": (_MLP_CHECKPOINT_NAME_PATTERN,),
    "attn_notsaveable": (_ATTN_CHECKPOINT_NAME_PATTERN,),
    "mlp_attn_notsaveable": (_MLP_CHECKPOINT_NAME_PATTERN, _ATTN_CHECKPOINT_NAME_PATTERN),
    "lmhead_notsaveable": (_LMHEAD_CHECKPOINT_NAME_PATTERN,),
    "attn_lmhead_notsaveable": (_ATTN_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN),
    "mlp_lmhead_notsaveable": (_MLP_CHECKPOINT_NAME_PATTERN, _LMHEAD_CHECKPOINT_NAME_PATTERN),
}


def _select_checkpoint_names_by_regex(
    *,
    include_patterns: Sequence[re.Pattern[str]] | None = None,
    exclude_patterns: Sequence[re.Pattern[str]] | None = None,
) -> list[str]:
    """Filter the registry of checkpoint target names by include/exclude regex."""
    names = [str(name) for name in GRADIENT_CHECKPOINT_TARGETS]
    if include_patterns:
        names = [name for name in names if any(p.search(name) for p in include_patterns)]
    if exclude_patterns:
        names = [name for name in names if not any(p.search(name) for p in exclude_patterns)]
    if not names:
        raise ValueError("Regex-based checkpoint target selection resolved to an empty set.")
    return names


def quick_gelu(x):
    """Quick GELU activation: ``x * sigmoid(1.702 * x)``."""
    return x * jax.nn.sigmoid(1.702 * x)


def relu2(x):
    """Squared ReLU activation: ``relu(x) ** 2``."""
    return jnp.square(jax.nn.relu(x))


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
        dtype = jax.numpy.result_type(*(jax.numpy.asarray(x) for x in args if x is not None))
        if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
            dtype = jax.numpy.promote_types(jax.numpy.float32, dtype)
    if inexact and not jax.numpy.issubdtype(dtype, jax.numpy.inexact):
        raise ValueError(f"Dtype must be inexact: {dtype}")
    return dtype


def get_gradient_checkpoint_policy(
    name: str | EasyDeLGradientCheckPointers,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tp.Callable:
    """Resolve a gradient checkpointing policy by name or build a name-filtered policy."""
    if isinstance(name, EasyDeLGradientCheckPointers):
        name = name.value

    if name == "save_only_these_names":
        if save_names is None:
            raise ValueError("save_names must be provided when using 'save_only_these_names' policy")
        return jax.checkpoint_policies.save_only_these_names(*save_names)
    if name in _REGEX_EXCLUDE_POLICIES:
        return jax.checkpoint_policies.save_only_these_names(
            *_select_checkpoint_names_by_regex(exclude_patterns=_REGEX_EXCLUDE_POLICIES[name])
        )
    if name in ("save_anything_except_these_names", "save_any_names_but_these"):
        if exclude_names is None:
            raise ValueError("exclude_names must be provided when using exclude-based policies")
        return jax.checkpoint_policies.save_any_names_but_these(*exclude_names)

    gradients = {
        "everything_saveable": jax.checkpoint_policies.everything_saveable,
        "nothing_saveable": jax.checkpoint_policies.nothing_saveable,
        "dots_saveable": jax.checkpoint_policies.dots_saveable,
        "checkpoint_dots": jax.checkpoint_policies.checkpoint_dots,
        "dots_with_no_batch_dims_saveable": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
        "checkpoint_dots_with_no_batch_dims": jax.checkpoint_policies.checkpoint_dots_with_no_batch_dims,
        "save_from_both_policies": jax.checkpoint_policies.save_from_both_policies,
    }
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
    """Create a checkpoint policy saving the selected transformer activation groups."""
    names_to_save: list[str] = []
    for enabled, group in (
        (save_attention, ("attn_query", "attn_key", "attn_value", "attn_output")),
        (save_mlp, ("mlp_gate", "mlp_up", "mlp_down", "mlp_output")),
        (save_residuals, ("residual",)),
        (save_layer_outputs, ("layer_output",)),
        (save_embeddings, ("embeddings", "model_output", "lm_head_output")),
    ):
        if enabled:
            names_to_save.extend(group)
    if custom_names:
        names_to_save.extend(custom_names)
    return (
        jax.checkpoint_policies.save_only_these_names(*names_to_save)
        if names_to_save
        else jax.checkpoint_policies.nothing_saveable
    )


def add_start_docstrings(*docstr):
    """Decorator factory prepending docstring fragments to a function's ``__doc__``."""

    def docstring_decorator(fn):
        fn.__doc__ = "".join(docstr) + (fn.__doc__ or "")
        return fn

    return docstring_decorator


def blockwise_ffn(remat_ffn: tp.Callable, inputs: jax.Array, chunk_size: int) -> jax.Array:
    """Apply a feed-forward network in sequence chunks to bound peak activation memory."""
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
    """Return whether ``pytree`` uses flat tuple-path keys instead of nested dicts."""
    return isinstance(next(iter(pytree.keys())), tuple)


def apply_lora_to_layers(
    model: spx.Module,
    /,
    *,
    lora_rank: int,
    lora_pattern: str | None = None,
    verbose: bool = True,
    rngs: spx.Rngs | None = None,
) -> spx.Module:
    """Wrap matching ``ParallelLinear`` modules with EasyDeL's :class:`eLoRA` adapter."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    if not (lora_rank > 0):
        raise ValueError("lora_rank should be a positive value and higher than `0`.")
    pattern = re.compile(lora_pattern or ".*")
    rngs = spx.Rngs(0) if rngs is None else rngs
    matches = list(iter_module_search(model, ParallelLinear))

    with tqdm(total=len(matches), desc="Applying LoRA", disable=not verbose) as pbar:
        for path, _ in matches:
            if pattern.search(".".join(str(p) for p in path)):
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

    matches = list(iter_module_search(model, nn.LoRA))
    od = {}
    with tqdm(total=len(matches), desc="Split LoRA Params") as pbar:
        for path, _ in matches:
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            od[path] = {"lora_a": base_module.lora_a, "lora_b": base_module.lora_b}
            pbar.update(1)
    return unflatten_dict(od)


def merge_lora_parameters(model: spx.Module, lora_tree: dict) -> spx.Module:
    """Restore LoRA adapter weights from ``lora_tree`` back onto ``model``."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search

    if not is_flatten(lora_tree):
        lora_tree = flatten_dict(lora_tree)
    matches = list(iter_module_search(model, nn.LoRA))
    with tqdm(total=len(matches), desc="Merge LoRA Params") as pbar:
        for path, _ in matches:
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            base_module.lora_b = lora_tree[(*path, "lora_b")]
            base_module.lora_a = lora_tree[(*path, "lora_a")]
            pbar.update(1)
    return model


def unwrap_lora_to_layers(model: spx.Module, /, *, verbose: bool = True) -> spx.Module:
    """Merge LoRA adapters into their base linear layers and drop the wrappers."""
    from easydel.utils.traversals import get_module_from_path, iter_module_search, set_module_from_path

    matches = list(iter_module_search(model, nn.LoRA))
    with tqdm(total=len(matches), desc="Unwrapping LoRA Layers", disable=not verbose) as pbar:
        for path, _ in matches:
            base_module: nn.LoRA = get_module_from_path(model=model, path=path)
            with jax.default_matmul_precision("float32"):
                delta = base_module.lora_a.value @ base_module.lora_b.value
                if base_module.has_alpha:
                    delta = delta * base_module._scale(delta.dtype)
                base_module.base_module.weight.value = base_module.base_module.weight.value + delta
            del base_module.lora_a, base_module.lora_b
            set_module_from_path(model=model, path=path, new_value=base_module.base_module)
            pbar.update(1)
    return model


def extract_static_parameters(module):
    """Resolve ``static_argnums`` for a module's ``forward`` / ``__call__``."""
    target_params = {
        "causal_mask",
        "frequencies",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "mode",
    }
    obj = next(
        (
            cand
            for name in ("forward", "__call__")
            if isinstance(cand := getattr(module, name, None), (types.FunctionType, types.MethodType))
        ),
        None,
    )
    if obj is None:
        return None
    try:
        # Avoid inspect.unwrap() because remat wrappers can have cyclic __wrapped__ chains.
        signature = inspect.signature(obj, follow_wrapped=False)
    except (TypeError, ValueError):
        return ()
    return tuple(idx for idx, param_name in enumerate(signature.parameters) if param_name in target_params)


M = tp.TypeVar("M", bound=spx.Module)


@tp.overload
def auto_remat(  # pyright: ignore[reportOverlappingOverload]
    module: type[M],
    /,
    *,
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M]: ...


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
) -> tuple[type[M], type[M]]: ...


@tp.overload
def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> tuple[type[M], ...]: ...


def auto_remat(
    *modules: type[M],
    policy: EasyDeLGradientCheckPointers | str | tp.Callable = EasyDeLGradientCheckPointers.NONE,
    prevent_cse: bool = True,
    save_names: list[str] | None = None,
    exclude_names: list[str] | None = None,
) -> type[M] | tuple[type[M], ...]:
    """Apply gradient checkpointing (rematerialization) to one or more ``spx.Module`` subclasses."""
    if policy == EasyDeLGradientCheckPointers.NONE or policy in ("", "none"):
        return modules[0] if len(modules) == 1 else modules
    if isinstance(policy, (str, EasyDeLGradientCheckPointers)):
        policy = get_gradient_checkpoint_policy(policy, save_names, exclude_names)
    elif not callable(policy):
        raise ValueError(f"Invalid policy type: {type(policy)}")

    outs: list[type[M]] = []
    for module in modules:
        assert issubclass(module, spx.Module)
        if not getattr(module.forward, "_easydel_auto_remat_wrapped", False):
            extract_static_parameters(module=module)
            rematted_forward = spx.remat(fn=module.forward, prevent_cse=prevent_cse, policy=policy, mutable=["rng"])
            setattr(rematted_forward, "_easydel_auto_remat_wrapped", True)  # noqa: B010
            module.forward = rematted_forward
        outs.append(module)
    return outs[0] if len(outs) == 1 else tuple(outs)


_ZERO_FLOP_PRIMITIVES = frozenset(
    {
        "broadcast_in_dim",
        "reshape",
        "transpose",
        "slice",
        "gather",
        "concatenate",
        "convert_element_type",
        "dynamic_slice",
        "pad",
        "pjit",
        "shard_map",
        "sharding_constraint",
        "iota",
        "random_fold_in",
        "custom_vjp_call_jaxpr",
        "custom_vjp_call",
        "stop_gradient",
        "squeeze",
        "copy",
        "split",
        "remat2",
        "random_seed",
        "random_unwrap",
        "random_wrap",
        "random_split",
        "random_bits",
        "bitcast_convert_type",
    }
)
_BINARY_FLOP_MULT: dict[str, int] = {
    **dict.fromkeys(
        ("mul", "add", "sub", "div", "gt", "lt", "ge", "le", "ne", "eq", "and", "or", "shift_right_logical", "add_any"),
        1,
    ),
    "rem": 2,
}
_UNARY_FLOP_MULT: dict[str, int] = {
    "neg": 1,
    "abs": 1,
    "square": 1,
    "exp": 4,
    "logistic": 4,
    "sqrt": 4,
    "sin": 5,
    "cos": 5,
    "log": 6,
    "log1p": 6,
    "rsqrt": 6,
    "tanh": 7,
    "erf_inv": 15,
}
_UNARY_OR_BINARY_FLOP_MULT: dict[str, int] = {"max": 1, "min": 1, "pow": 8}
_SELF_RECURSING_PRIMITIVES = frozenset({"scan", "cond"})


def count_flop_jaxpr(jaxpr) -> int:
    """Estimate the FLOP count of a JAX ``Jaxpr`` by traversing its equations."""

    def _shape_size(shape) -> int:
        return int(np.prod(shape)) if shape else 1

    def _binary_flops(eqn) -> int:
        return _shape_size(np.broadcast_shapes(eqn.invars[0].aval.shape, eqn.invars[1].aval.shape))

    def _unary_flops(eqn) -> int:
        return _shape_size(eqn.invars[0].aval.shape)

    def _dot_general_flops(eqn) -> int:
        shapes = [var.aval.shape for var in eqn.invars]
        dimension_numbers = eqn.params.get("dimension_numbers")
        if len(shapes) != 2 or not dimension_numbers:
            return 0
        (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
        contracting_size = np.prod([shapes[0][d] for d in lhs_contract])
        batch_size = np.prod([shapes[0][d] for d in lhs_batch])
        lhs_rem = [d for i, d in enumerate(shapes[0]) if i not in lhs_contract and i not in lhs_batch]
        rhs_rem = [d for i, d in enumerate(shapes[1]) if i not in rhs_contract and i not in rhs_batch]
        return int(batch_size * np.prod(lhs_rem) * np.prod(rhs_rem) * (2 * contracting_size - 1))

    def _conv_flops(eqn) -> int:
        dimension_numbers = eqn.params.get("dimension_numbers")
        if not dimension_numbers:
            return 0
        rhs_shape = eqn.invars[1].aval.shape
        _lhs_spec, rhs_spec, out_spec = dimension_numbers
        out_shape = eqn.outvars[0].aval.shape
        out_spatial = int(np.prod([out_shape[d] for d in out_spec[2:]])) if out_spec[2:] else 1
        kernel_size = int(np.prod([rhs_shape[d] for d in rhs_spec[2:]])) if rhs_spec[2:] else 1
        return int(
            (2 * kernel_size * rhs_shape[rhs_spec[1]] - 1)
            * out_shape[out_spec[0]]
            * out_spatial
            * out_shape[out_spec[1]]
        )

    def _reduce_flops(eqn) -> int:
        shape = eqn.invars[0].aval.shape
        reduced_axes = eqn.params.get("axes", ())
        if not reduced_axes:
            return 0
        reduced_size = np.prod([shape[ax] for ax in reduced_axes])
        rem_shape = [s for i, s in enumerate(shape) if i not in reduced_axes]
        return int((np.prod(rem_shape) if rem_shape else 1) * (reduced_size - 1))

    def _attention_flops(eqn) -> int:
        batch, q_len, num_heads, head_dim = eqn.invars[0].aval.shape
        kv_len = eqn.invars[1].aval.shape[1]
        return (
            batch * num_heads * q_len * kv_len * (2 * head_dim - 1)
            + batch * num_heads * q_len * (2 * kv_len)
            + batch * num_heads * q_len * head_dim * (2 * kv_len - 1)
        )

    def _scan_flops(eqn) -> int:
        scan_jaxpr = eqn.params.get("jaxpr")
        return count_flop_jaxpr(scan_jaxpr) * int(eqn.params.get("length", 1)) if scan_jaxpr is not None else 0

    def _cond_flops(eqn) -> int:
        branches = eqn.params.get("branches") or tuple(
            b for b in (eqn.params.get("true_jaxpr"), eqn.params.get("false_jaxpr")) if b is not None
        )
        return sum(count_flop_jaxpr(branch) for branch in branches) // len(branches) if branches else 0

    def _argmax_flops(eqn) -> int:
        shape = eqn.invars[0].aval.shape
        axis = eqn.params.get("axes", (0,))[0]
        return (_shape_size(shape) // shape[axis]) * (shape[axis] - 1)

    def _triangular_solve_flops(eqn) -> int:
        matrix_shape = eqn.invars[0].aval.shape
        n = matrix_shape[-1]
        batch_size = np.prod(matrix_shape[:-2]) if matrix_shape[:-2] else 1
        return batch_size * n * (n + 1) * (2 * n + 1) // 6

    special_flops: dict[str, tp.Callable] = {
        "dot_general": _dot_general_flops,
        "conv_general_dilated": _conv_flops,
        "reduce_sum": _reduce_flops,
        "reduce_max": _reduce_flops,
        "reduce_min": _reduce_flops,
        "scatter-add": lambda eqn: _shape_size(eqn.invars[2].aval.shape),
        "scan": _scan_flops,
        "cond": _cond_flops,
        "dot_product_attention_fwd_wrapper": _attention_flops,
        "select_n": _unary_flops,
        "cumsum": lambda eqn: (
            _shape_size(eqn.invars[0].aval.shape) - eqn.invars[0].aval.shape[eqn.params.get("axis", 0)]
        ),
        "integer_pow": lambda eqn: (eqn.params.get("y", 2) - 1) * _unary_flops(eqn),
        "argmax": _argmax_flops,
        "triangular_solve": _triangular_solve_flops,
    }

    flops = 0

    def visit_jaxpr(sub):
        nonlocal flops
        for eqn in sub.eqns:
            name = eqn.primitive.name
            if name in _ZERO_FLOP_PRIMITIVES:
                pass
            elif name in _BINARY_FLOP_MULT:
                flops += _BINARY_FLOP_MULT[name] * _binary_flops(eqn)
            elif name in _UNARY_FLOP_MULT:
                flops += _UNARY_FLOP_MULT[name] * _unary_flops(eqn)
            elif name in _UNARY_OR_BINARY_FLOP_MULT:
                flops += _UNARY_OR_BINARY_FLOP_MULT[name] * (
                    _binary_flops(eqn) if len(eqn.invars) == 2 else _unary_flops(eqn)
                )
            elif name in special_flops:
                flops += special_flops[name](eqn)
            else:
                warnings.warn(f"Unhandled primitive {name}", stacklevel=1)

            if name not in _SELF_RECURSING_PRIMITIVES:
                for subjaxpr in jaxprs_in_params(eqn.params):
                    visit_jaxpr(subjaxpr)

    visit_jaxpr(jaxpr)
    return flops


class CompilationTracker:
    """Tracks XLA compilation and FLOP counts across function calls."""

    def __init__(self):
        self.first_time = True
        self.cached_flops = 0
        self.functions = None

    @staticmethod
    def _sum_executable_flops(executables) -> int:
        total = 0
        for cm in executables:
            try:
                total += cm.cost_analysis()["flops"]
            except Exception:
                pass
        return total

    @property
    def online_flops(self):
        """Sum FLOPs across the currently tracked executables."""
        return 0 if self.functions is None else self._sum_executable_flops(self.functions)

    @contextmanager
    def trace_compilation(self):
        """Capture executables compiled inside the ``with`` block."""
        if not self.first_time:
            yield
            return
        before = set(jax.extend.backend.get_backend().live_executables())
        yield
        new = set(jax.extend.backend.get_backend().live_executables()) - before
        if new:
            self.functions = list(new)
            self.cached_flops += self._sum_executable_flops(self.functions)
        self.first_time = False


class ActivationType(StrEnum):
    """Activation functions recognized by analytical FLOP estimators."""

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


_ACTIVATION_FLOPS_PER_ELEM: dict[ActivationType, int] = {
    ActivationType.GELU: 8,
    ActivationType.GELU_NEW: 8,
    ActivationType.GELU_PYTORCH_TANH: 8,
    ActivationType.RELU: 1,
    ActivationType.SILU: 4,
    ActivationType.SWISH: 4,
    ActivationType.TANH: 5,
    ActivationType.SIGMOID: 4,
    ActivationType.LEAKY_RELU: 2,
    ActivationType.GLU: 5,
    ActivationType.ELU: 2,
    ActivationType.SOFTMAX: 5,
    ActivationType.QUICK_GELU: 2,
}


def flop_activation(activation_type: ActivationType, dim: int) -> float:
    """Estimate FLOPs for applying an activation across ``dim`` elements."""
    return _ACTIVATION_FLOPS_PER_ELEM.get(activation_type, 1) * dim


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
        if hf_type in (
            "full_attention",
            "linear_attention",
            "kda_linear_attention",
            "hybrid",
            "parallel_hybrid",
            "qwen_sparse_attention",
            "indexed_attention",
            "conv",
            "moe",
        ):
            return AttnMaskType.FULL
        if hf_type in ("chunk_attention", "chunked_attention", "window_attention"):
            return AttnMaskType.CHUNK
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
    """Configuration for analytical FLOP estimation in transformer models."""

    hidden_dim: int
    intermediate_dim: int
    num_layers: int
    num_heads: int
    kv_heads: int
    head_dim: int
    seq_len: int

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
    head_dim = hidden_dim // num_heads if head_dim is None else head_dim
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    dense_proj = 2 * hidden_dim * hidden_dim
    seq_flops = (4 * head_dim + 3) * seq_len * seq_len * num_heads
    return qkv_proj + dense_proj + seq_flops / seq_len


def flop_linear_attention(
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int | None,
    seq_len: int,
) -> float:
    """Estimate per-token FLOPs for linear-recurrent attention / state-space blocks."""
    head_dim = hidden_dim // num_heads if head_dim is None else head_dim
    qkv_proj = 2 * hidden_dim * (num_heads * head_dim + 2 * num_kv_heads * head_dim)
    return qkv_proj + 2 * hidden_dim * hidden_dim + 4 * seq_len * num_heads * head_dim


def flop_cross_attention(hidden_dim: int, num_heads: int, enc_seq_len: int, dec_seq_len: int) -> float:
    """Estimate FLOPs for an encoder-decoder cross-attention block."""
    head_dim = hidden_dim // num_heads
    return 4 * hidden_dim * hidden_dim + (4 * head_dim + 5) * enc_seq_len * dec_seq_len * num_heads


def flop_dense_mlp(cfg: FlopCalcConfig, hidden_dim: int, intermediate_dim: int) -> float:
    """Estimate FLOPs for a dense FFN block (up + activation + down, optional gate)."""
    factor = 3 if cfg.glu else 2
    return 2 * factor * hidden_dim * intermediate_dim + flop_activation(cfg.activation_type, intermediate_dim)


def flop_moe_mlp(cfg: FlopCalcConfig, hidden_dim: int, intermediate_dim: int) -> float:
    """Estimate FLOPs for a Mixture-of-Experts FFN block."""
    active_cost = flop_dense_mlp(cfg, hidden_dim, cfg.moe_intermediate_dim or intermediate_dim) * max(
        cfg.num_experts_per_tok, 1
    )
    shared_cost = flop_dense_mlp(cfg, hidden_dim, cfg.shared_expert_intermediate_dim or intermediate_dim) * max(
        cfg.num_shared_experts, 0
    )
    router = 2 * hidden_dim * cfg.num_experts if cfg.num_experts > 1 else 0
    return active_cost + shared_cost + router


def _num_moe_layers(cfg: FlopCalcConfig, layers: int) -> int:
    if cfg.num_experts <= 1:
        return 0
    return max(0, min(cfg.num_moe_layers, layers)) if cfg.num_moe_layers is not None else layers


def _attention_flops_for_layer(cfg: FlopCalcConfig, hidden_dim: int, seq_len: int, layer_type: str | None) -> float:
    lt = (layer_type or "").lower()
    if "sliding" in lt and cfg.sliding_window:
        seq_len = min(seq_len, cfg.sliding_window)
    if "linear" in lt or "mamba" in lt or "gated_delta" in lt:
        return flop_linear_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)
    return flop_attention(hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, seq_len)


def flop_mlp(cfg: FlopCalcConfig, hidden_dim: int, intermediate_dim: int) -> float:
    """Estimate FLOPs for an MLP / MoE FFN block."""
    return (
        flop_moe_mlp(cfg, hidden_dim, intermediate_dim)
        if cfg.num_experts > 1
        else flop_dense_mlp(cfg, hidden_dim, intermediate_dim)
    )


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
    layer_types = list(cfg.layer_types or ())
    if len(layer_types) < layers:
        layer_types.extend([None] * (layers - len(layer_types)))
    att = sum(_attention_flops_for_layer(cfg, hidden_dim, seq_len, layer_types[i]) for i in range(layers))
    moe_layers = _num_moe_layers(cfg, layers)
    dense_mlp = flop_dense_mlp(cfg, hidden_dim, intermediate_dim)
    moe_mlp = flop_moe_mlp(cfg, hidden_dim, intermediate_dim) if moe_layers else 0.0
    return layers * 2 * flop_layernorm(hidden_dim) + att + (layers - moe_layers) * dense_mlp + moe_layers * moe_mlp


def flop_seq2seq(cfg: FlopCalcConfig) -> float:
    """Estimate FLOPs for an encoder-decoder seq2seq pass."""
    enc = flop_transformer_body(cfg.enc_num_layers, cfg.enc_seq_len, cfg.hidden_dim, cfg.intermediate_dim, cfg)
    dec = cfg.num_layers * (
        3 * flop_layernorm(cfg.hidden_dim)
        + flop_attention(cfg.hidden_dim, cfg.num_heads, cfg.kv_heads, cfg.head_dim, cfg.seq_len)
        + flop_cross_attention(cfg.hidden_dim, cfg.num_heads, cfg.enc_seq_len, cfg.seq_len)
        + flop_mlp(cfg, cfg.hidden_dim, cfg.intermediate_dim)
    )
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
    vision_cfg = replace(
        cfg,
        num_heads=cfg.vision_num_heads,
        kv_heads=cfg.vision_num_heads,
        head_dim=cfg.vision_head_dim or (cfg.vision_hidden_dim // cfg.vision_num_heads),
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
        cfg.vision_num_layers, cfg.vision_seq_len, cfg.vision_hidden_dim, cfg.vision_intermediate_dim, vision_cfg
    )


def flops_per_token(cfg: FlopCalcConfig) -> float:
    """Estimate task-specific FLOPs per token for the configured model."""
    text_body = lambda: flop_transformer_body(  # noqa: E731
        cfg.num_layers, cfg.seq_len, cfg.hidden_dim, cfg.intermediate_dim, cfg
    )
    head_cost = loss_cost = 0
    if cfg.task in {TaskType.CAUSAL_LM, TaskType.DIFFUSION_LM}:
        body_cost = text_body()
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0
    elif cfg.task in {TaskType.SEQUENCE_CLASSIFICATION, TaskType.IMAGE_CLASSIFICATION, TaskType.AUDIO_CLASSIFICATION}:
        body_cost = text_body()
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)
        loss_cost = flop_loss(cfg.num_labels) if cfg.include_loss else 0
    elif cfg.task in {TaskType.SEQUENCE_TO_SEQUENCE, TaskType.SPEECH_SEQUENCE_TO_SEQUENCE}:
        body_cost = flop_seq2seq(cfg)
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0
    elif cfg.task == TaskType.VISION_LM:
        body_cost = flop_vision_tower(cfg)
    elif cfg.task == TaskType.IMAGE_TEXT_TO_TEXT:
        body_cost = flop_vision_tower(cfg) + text_body()
        head_cost = flop_lm_head(cfg.hidden_dim, cfg.vocab_size)
        loss_cost = flop_loss(cfg.vocab_size) if cfg.include_loss else 0
    elif cfg.task == TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION:
        body_cost = flop_vision_tower(cfg)
        head_cost = flop_cls_head(cfg.hidden_dim, cfg.num_labels)
    elif cfg.task in {TaskType.BASE_MODULE, TaskType.BASE_VISION, TaskType.AUTO_BIND}:
        body_cost = text_body()
    else:
        raise NotImplementedError(f"Unsupported task: {cfg.task}")
    return body_cost + head_cost + loss_cost


class ModuleCaches(spx.Buffer):
    """Cache container for module-level cached values."""

    def __init__(self, value, **kwargs):
        super().__init__(value, kind="cache", **kwargs)


class hashable_dict(dict):
    """Dict subclass that participates in static-hash JIT cache keys."""

    __hash__ = hash_fn


def _resolve_jax_initializer(init_method: str, init_kwargs: dict[str, tp.Any] | None):
    if init_method in {"zeros", "ones"}:
        return getattr(jax.nn.initializers, init_method)
    return getattr(jax.nn.initializers, init_method, jax.nn.initializers.normal)(**(init_kwargs or {}))


class ArrayParam(spx.Parameter):
    """Parameterized array with serializable initialization metadata."""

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
        init_kwargs = (
            hashable_dict()
            if init_kwargs is None
            else (init_kwargs if isinstance(init_kwargs, hashable_dict) else hashable_dict(init_kwargs))
        )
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
        """Create an :class:`ArrayParam` with an initialized value."""
        init_kwargs = hashable_dict(init_kwargs or {})
        if value is None:
            value = _resolve_jax_initializer(init_method, init_kwargs)(key, shape, dtype)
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
        val = _resolve_jax_initializer(self.init_method, self.init_kwargs)(key, self.shape, self.dtype)
        if shard_fn is not None:
            val = shard_fn(val)
        self.value = val
        self.raw_value = val


if tp.TYPE_CHECKING:
    from transformers import BaseImageProcessor, FeatureExtractionMixin, PreTrainedTokenizerBase, ProcessorMixin

    ProcessingClassType = PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
else:
    ProcessingClassType = tp.Any


# Re-exports preserving historical `easydel.infra.utils` import paths.
from .sharding import sanitize_partition_spec_for_shape, sanitize_partition_specs_for_shape_tree  # noqa: E402,F401


def device_put_or_shard_abstract(leaf: tp.Any, sharding: tp.Any) -> tp.Any:
    """Place concrete leaves, or attach sharding to abstract ``ShapeDtypeStruct`` leaves."""
    if isinstance(leaf, jax.ShapeDtypeStruct):
        kwargs = {"sharding": sharding, "weak_type": getattr(leaf, "weak_type", False)}
        for attr in ("manual_axis_type", "is_ref"):
            if hasattr(leaf, attr):
                kwargs[attr] = getattr(leaf, attr)
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, **kwargs)
    return jax.device_put(leaf, sharding)


def materialize_meta_leaves(tree: tp.Any, *, seed: int = 0) -> tp.Any:
    """Replace ``ShapeDtypeStruct`` placeholder leaves with concrete arrays."""

    def _materialize_rng_leaf(shape: tuple[int, ...], dtype: jnp.dtype, rng: jax.Array) -> tuple[jax.Array, jax.Array]:
        if not shape:
            return jnp.array(0, dtype=dtype), rng
        key_words = int(shape[-1])
        if key_words < 2:
            return jnp.zeros(shape, dtype=dtype), rng
        prefix = shape[:-1]
        count = int(np.prod(prefix, dtype=np.int64)) if prefix else 1
        keys = jax.random.split(rng, count + 1)
        raw_keys = jax.random.key_data(keys[1:]).reshape(count, -1)
        if key_words <= raw_keys.shape[-1]:
            packed = raw_keys[:, :key_words]
        else:
            packed = jnp.concatenate([raw_keys, jnp.zeros((count, key_words - raw_keys.shape[-1]), raw_keys.dtype)], -1)
        return packed.reshape(shape).astype(dtype), keys[0]

    if isinstance(tree, spx.State):
        changed, rng = False, jax.random.PRNGKey(seed)
        new_data: dict[str, dict[str, tp.Any]] = {}
        for collection, path, value in tree.items():
            if isinstance(value, jax.ShapeDtypeStruct):
                if collection == "rng":
                    value, rng = _materialize_rng_leaf(tuple(value.shape), value.dtype, rng)
                else:
                    value = jnp.zeros(value.shape, dtype=value.dtype)
                changed = True
            new_data.setdefault(collection, {})[path] = value
        return spx.State(new_data) if changed else tree

    flat_tree = flatten_dict(tree)
    changed = False
    for leaf in flat_tree.values():
        value = getattr(leaf, "value", None)
        if isinstance(value, jax.ShapeDtypeStruct):
            leaf.value = jnp.zeros(value.shape, dtype=value.dtype)
            changed = True
    return unflatten_dict(flat_tree) if changed else tree


def jax_path_to_string(path: tuple[tp.Any, ...], sep: str = "/") -> str:
    """Render a JAX tree-key path as a ``sep``-joined string."""
    parts: list[str] = []
    for key in path:
        if isinstance(key, tuple | list):
            parts.append(jax_path_to_string(key, sep=sep))
        elif isinstance(key, jax.tree_util.SequenceKey):
            parts.append(str(key.idx))
        elif isinstance(key, (jax.tree_util.DictKey, jax.tree_util.FlattenedIndexKey)):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey):
            parts.append(str(key.name))
        else:
            parts.append(str(key))
    return sep.join(parts)
