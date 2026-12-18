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

"""SpectraX module navigation and backward-compatible PyTree utilities."""

import typing as tp
from collections.abc import Generator
from copy import deepcopy

import jax
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import flatten_dict as flatten_dict
from eformer.pytree import flatten_tree as flatten_tree
from eformer.pytree import int_key_to_string as int_key_to_string
from eformer.pytree import is_flatten as is_flatten
from eformer.pytree import is_iterable as is_iterable
from eformer.pytree import named_tree_map as named_tree_map
from eformer.pytree import recursive_merge as recursive_merge
from eformer.pytree import string_key_to_int as string_key_to_int
from eformer.pytree import tree_apply as tree_apply
from eformer.pytree import tree_path_to_string as tree_path_to_string
from eformer.pytree import unflatten_dict as unflatten_dict
from eformer.pytree._tree_util import MetaValueRecreator as MetaValueRecreator
from eformer.pytree._tree_util import StateValidationResult as StateValidationResult
from eformer.pytree._tree_util import empty_node as empty_node

from easydel.infra.sharding import MeshLike, specs_to_named_sharding

T = tp.TypeVar("T", bound=spx.Module)
M = tp.TypeVar("M")
ModulePath = tuple[str, ...]
PyTree = dict
FnDict = dict[tp.Any, tp.Callable[[tp.Any], tp.Any]]
TreeDict = dict[tp.Any, tp.Any]
Path = tuple[tp.Any, ...]
logger = get_logger(__name__)


def recreate_meta_values(values: spx.State | dict, seed: int | None = None) -> spx.State | dict:
    """Return SpectraX state unchanged; kept for API compatibility."""
    del seed
    return values


def merge_model_and_tree(model: M, tree: dict, *, silence: bool = False) -> M:
    """Attach parameter values from ``tree`` onto a rebound SpectraX ``model``."""
    gdef, state = spx.export(model)
    tree = string_key_to_int(tree if is_flatten(tree) else flatten_dict(tree))

    new_data: dict[str, dict[str, tp.Any]] = {}
    for coll, path, val in state.items():
        new_data.setdefault(coll, {})[path] = val

    for keys, value in tree.items():
        if not keys:
            continue
        coll, path_str, full_path = keys[0], ".".join(map(str, keys[1:])), ".".join(map(str, keys))
        if path_str in new_data.get(coll, {}):
            new_data[coll][path_str] = value
        elif (target := next((c for c in new_data if full_path in new_data[c]), None)) is not None:
            new_data[target][full_path] = value
        elif not silence:
            logger.info(f"a parameter's missing at {coll}/{path_str}, please double check.")

    bound = spx.bind(gdef, spx.State(new_data))
    object.__setattr__(bound, "_spx_opaque", dict(model._spx_opaque))
    for opaque_name in model._spx_attr_order:
        if opaque_name not in bound._spx_attr_order:
            bound._spx_attr_order.append(opaque_name)
    return tp.cast(M, bound)


def specs_to_name_sharding(tree: dict, mesh: MeshLike | None = None) -> dict:
    """Convert PartitionSpecs to NamedShardings using EasyDeL mesh handling."""
    return specs_to_named_sharding(tree, mesh)


def deepcopy_model(model):
    """Deep-copy a PyTree-registered model with independent leaf storage."""
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(model), deepcopy(jax.tree_util.tree_leaves(model)))


def iter_module_search(model: spx.Module, instance: type[T] | None = None) -> Generator[tuple[tp.Any, T], None, None]:
    """Yield ``(path_tuple, module)`` pairs for submodules of ``model``, skipping RNG containers."""
    kwargs = {"select": instance} if instance is not None else {}
    for path_str, module in spx.iter_modules(model, **kwargs):
        if not isinstance(module, spx.Rngs):
            yield tuple(path_str.split(".")), tp.cast(T, module)


def _walk_path(current: tp.Any, segments: tp.Iterable[tp.Any]) -> tp.Any:
    for item in segments:
        if isinstance(item, int):
            current = current[item]
        else:
            try:
                current = getattr(current, item)
            except AttributeError:
                current = current[int(item)]
    return current


def get_module_from_path(model: spx.Module, path: ModulePath) -> spx.Module | None:
    """Retrieve a submodule by walking attribute/index segments, or ``None`` for an empty path."""
    return None if not path else _walk_path(model, path)


def set_module_from_path(model: spx.Module, path: ModulePath, new_value: tp.Any) -> None:
    """Replace the submodule or attribute at ``path``; empty paths are a no-op."""
    if not path:
        return
    current, last = _walk_path(model, path[:-1]), path[-1]
    if isinstance(last, int):
        current[last] = new_value
    else:
        try:
            setattr(current, last, new_value)
        except (AttributeError, TypeError):
            current[int(last)] = new_value
