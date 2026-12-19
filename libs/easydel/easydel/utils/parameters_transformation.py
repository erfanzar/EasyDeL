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

"""Parameter format conversion between PyTorch/HuggingFace and EasyDeL."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import re
import typing as tp
import warnings
from collections.abc import Mapping

import jax
import ml_dtypes
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp
from tqdm.autonotebook import tqdm

from easydel.utils.helpers import check_bool_flag

from . import flags
from .traversals import unflatten_dict

if tp.TYPE_CHECKING:
    from transformers import PreTrainedModel

    from easydel.infra.base_config import EasyDeLBaseConfig
    from easydel.infra.base_module import EasyDeLBaseModule

logger = get_logger(__name__)

_WEIGHT_PERMUTE_TO_JAX: dict[int, tuple[int, ...]] = {
    2: (1, 0),
    3: (2, 1, 0),
    4: (2, 3, 1, 0),
    5: (2, 3, 4, 1, 0),
    6: (4, 5, 3, 2, 1, 0),
}
_WEIGHT_PERMUTE_TO_TORCH: dict[int, tuple[int, ...]] = {
    2: (1, 0),
    3: (2, 1, 0),
    4: (3, 2, 0, 1),
    5: (4, 3, 0, 1, 2),
    6: (5, 4, 3, 2, 0, 1),
}


def fp32_param_pattern_matches(path: str | tp.Sequence[tp.Any], patterns: tp.Sequence[str] | None) -> bool:
    """Return whether ``path`` matches any contiguous whole-segment fp32-pinned pattern."""
    if not patterns:
        return False
    segments = (
        tuple(seg for seg in re.split(r"[./\\]", path) if seg)
        if isinstance(path, str)
        else tuple(str(part) for part in path)
    )
    for pattern in patterns:
        wanted = tuple(seg for seg in str(pattern).split(".") if seg)
        width = len(wanted)
        if width and any(segments[i : i + width] == wanted for i in range(len(segments) - width + 1)):
            return True
    return False


def fp32_pinned_dtype(path: str | tp.Sequence[tp.Any], default: tp.Any, patterns: tp.Sequence[str] | None) -> tp.Any:
    """Return ``jnp.float32`` for a pinned ``path``, otherwise ``default``."""
    return jnp.float32 if fp32_param_pattern_matches(path, patterns) else default


class ExpertMergeSpec(tp.NamedTuple):
    """Per-expert checkpoint tensor merge specification (``parts`` stacked then concatenated on ``concat_dim``)."""

    parts: tuple[str, ...]
    target: str
    concat_dim: int


# transformers>=5's own MoE convention, used when it has no mapping for a model.
DEFAULT_EXPERT_MERGE_SPECS = (
    ExpertMergeSpec(("gate_proj", "up_proj"), "gate_up_proj", 1),
    ExpertMergeSpec(("down_proj",), "down_proj", 0),
)
_PER_EXPERT_KEY = re.compile(r"^(.*\.experts)\.(\d+)\.([^.]+)\.weight$")


def _extract_expert_merge_spec(ops: list[tp.Any], sources: list[str], targets: list[str]) -> ExpertMergeSpec | None:
    """Build an :class:`ExpertMergeSpec` from a ``WeightConverter``'s ops and patterns, or ``None``."""
    from transformers.core_model_loading import Concatenate, MergeModulelist

    if not ops or not isinstance(ops[0], MergeModulelist):
        return None
    if not all(isinstance(op, (MergeModulelist, Concatenate)) for op in ops):
        return None
    parts = [re.fullmatch(r".*experts\.\*\.([^.]+)\.weight", src) for src in sources]
    target = re.fullmatch(r".*experts\.([^.]+)", targets[0]) if len(targets) == 1 else None
    if target is None or not all(parts):
        return None
    concat_dim = next((op.dim for op in ops if isinstance(op, Concatenate)), 0)
    return ExpertMergeSpec(tuple(m.group(1) for m in parts), target.group(1), int(concat_dim))


@functools.cache
def hf_expert_layout(model_type: str | None) -> tuple[tuple[tp.Any, ...], tuple[ExpertMergeSpec, ...]]:
    """Return ``(renamings, specs)`` from transformers' checkpoint conversion mapping for ``model_type``."""
    renamings: list[tp.Any] = []
    specs: list[ExpertMergeSpec] = []
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming

        mapping = get_checkpoint_conversion_mapping(model_type) if model_type else None
    except Exception:
        mapping = None
    for transform in mapping or ():
        if isinstance(transform, WeightRenaming):
            renamings.append(transform)
            continue
        if not isinstance(transform, WeightConverter):
            continue
        sources = (
            [transform.source_patterns]
            if isinstance(transform.source_patterns, str)
            else list(transform.source_patterns)
        )
        targets = (
            [transform.target_patterns]
            if isinstance(transform.target_patterns, str)
            else list(transform.target_patterns)
        )
        spec = _extract_expert_merge_spec(list(transform.operations or ()), sources, targets)
        if spec is not None:
            specs.append(spec)
    return tuple(renamings), tuple(specs) or DEFAULT_EXPERT_MERGE_SPECS


def canonical_expert_leaf(spec: ExpertMergeSpec, part: int) -> str | None:
    """Map ``spec``'s ``part`` to transformers' canonical leaf name (e.g. ``w1`` -> ``gate_proj``)."""
    for default in DEFAULT_EXPERT_MERGE_SPECS:
        if default.target == spec.target and len(default.parts) == len(spec.parts):
            return default.parts[part]
    return None


class HFCheckpointKeyMapper:
    """Map checkpoint keys to transformers' in-memory names using a meta-device model skeleton."""

    def __init__(self, renamings, converters, base_model_prefix, meta_state_dict):
        self.renamings = renamings
        self.converters = converters
        self.base_model_prefix = base_model_prefix
        self.meta_state_dict = meta_state_dict
        self._specs: dict[int, ExpertMergeSpec | None] = {}

    @classmethod
    def for_config(cls, hf_config: tp.Any, trust_remote_code: bool = False) -> HFCheckpointKeyMapper | None:
        """Build a mapper for ``hf_config``, or return ``None`` if transformers cannot build its skeleton."""
        try:
            import torch
            import transformers
            from transformers.conversion_mapping import get_model_conversion_mapping
            from transformers.core_model_loading import WeightConverter, WeightRenaming
        except Exception:
            return None
        auto_map = getattr(hf_config, "auto_map", None) or {}
        for name in (
            "AutoModelForCausalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForSeq2SeqLM",
            "AutoModel",
        ):
            auto_class = getattr(transformers, name, None)
            if auto_class is None:
                continue
            try:
                if name not in auto_map and type(hf_config) not in auto_class._model_mapping:
                    continue
                with torch.device("meta"):
                    model = auto_class.from_config(hf_config, trust_remote_code=trust_remote_code)
                transforms = get_model_conversion_mapping(model)
            except Exception:
                continue
            return cls(
                [t for t in transforms if isinstance(t, WeightRenaming)],
                [t for t in transforms if isinstance(t, WeightConverter)],
                getattr(model, "base_model_prefix", None),
                dict.fromkeys(model.state_dict()),
            )
        return None

    def rename(self, key: str) -> str:
        """Apply load-time renamings to ``key`` without merging per-expert indices."""
        from transformers.core_model_loading import rename_source_key

        return rename_source_key(key, self.renamings, [], self.base_model_prefix, self.meta_state_dict)[0]

    def expert_merge(self, key: str) -> tuple[str, int, ExpertMergeSpec, int] | None:
        """Resolve per-expert merge metadata for ``key`` from this model's converters."""
        from transformers.core_model_loading import rename_source_key

        merged, pattern = rename_source_key(
            key, self.renamings, self.converters, self.base_model_prefix, self.meta_state_dict
        )
        if pattern is None:
            return None
        converter = next(c for c in self.converters if pattern in c.source_patterns)
        if id(converter) not in self._specs:
            self._specs[id(converter)] = _extract_expert_merge_spec(
                list(converter.operations or ()),
                list(converter.source_patterns),
                list(converter.target_patterns),
            )
        spec = self._specs[id(converter)]
        match = _PER_EXPERT_KEY.match(self.rename(key))
        if spec is None or match is None or match.group(3) not in spec.parts:
            return None
        return merged, int(match.group(2)), spec, spec.parts.index(match.group(3))


def hf_rename_key(key: str, model_type: str | None, mapper: HFCheckpointKeyMapper | None = None) -> str:
    """Apply transformers' load-time ``WeightRenaming`` rules for ``model_type`` to one key."""
    if mapper is not None:
        return mapper.rename(key)
    renamings, _ = hf_expert_layout(model_type)
    for renaming in renamings:
        key, _ = renaming.rename_source_key(key)
    return key


def resolve_expert_merge(
    key: str,
    model_type: str | None,
    *,
    apply_renamings: bool = True,
    mapper: HFCheckpointKeyMapper | None = None,
) -> tuple[str, int, ExpertMergeSpec, int] | None:
    """Resolve ``(merged_key, expert_index, spec, part_index)`` for a per-expert checkpoint key."""
    if mapper is not None and apply_renamings:
        return mapper.expert_merge(key)
    _, specs = hf_expert_layout(model_type)
    if apply_renamings:
        key = hf_rename_key(key, model_type)
    match = _PER_EXPERT_KEY.match(key)
    if match is None:
        return None
    for spec in specs:
        if match.group(3) in spec.parts:
            return f"{match.group(1)}.{spec.target}", int(match.group(2)), spec, spec.parts.index(match.group(3))
    return None


EASYDEL_PREFERRED_HOST_COPY_INDEX = flags.get_int(flags.EASYDEL_PREFERRED_HOST_COPY_INDEX)
_preferred_host_copy_raw = str(flags.get_str(flags.EASYDEL_PREFERRED_HOST_COPY)).lower()
EASYDEL_PREFERRED_HOST_COPY: str | None = None if _preferred_host_copy_raw == "none" else _preferred_host_copy_raw


class DtypeHandler:
    """Static helpers for parsing dtype aliases and re-casting floating-point tensors."""

    _DTYPE_MAP: tp.ClassVar[dict[str, jnp.dtype]] = {
        "bf16": jnp.bfloat16,
        "bfloat16": jnp.bfloat16,
        "fp16": jnp.float16,
        "float16": jnp.float16,
        "fp32": jnp.float32,
        "float32": jnp.float32,
        "fp64": jnp.float64,
        "float64": jnp.float64,
        "fp8": jnp.float8_e5m2,
        "nvfp8": jnp.float8_e4m3,
        "mxfp8": jnp.float8_e5m2,
        "mxfp4": jnp.float4_e2m1fn,
        "fp8_e4m3fn": jnp.float8_e4m3fn,
        "fp8_e4m3fnuz": jnp.float8_e4m3fnuz,
        "fp8_e4m3b11fnuz": jnp.float8_e4m3b11fnuz,
        "fp8_e5m2": jnp.float8_e5m2,
        "fp8_e5m2fnuz": jnp.float8_e5m2fnuz,
        "float8_e4m3fn": jnp.float8_e4m3fn,
        "float8_e4m3fnuz": jnp.float8_e4m3fnuz,
        "float8_e4m3b11fnuz": jnp.float8_e4m3b11fnuz,
        "float8_e5m2": jnp.float8_e5m2,
        "float8_e5m2fnuz": jnp.float8_e5m2fnuz,
    }

    @staticmethod
    def get_dtype(dtype: str | jnp.dtype) -> jnp.dtype:
        """Convert string dtype alias to a JAX dtype, passing ``jnp.dtype`` through."""
        return DtypeHandler._DTYPE_MAP[dtype] if isinstance(dtype, str) else dtype

    @staticmethod
    def float_tensor_to_dtype(tensor: tp.Any, dtype: str | jnp.dtype | None) -> tp.Any:
        """Cast a floating-point tensor to ``dtype``, leaving integer/bool tensors unchanged."""
        if dtype is None or dtype == "":
            return tensor
        dtype = DtypeHandler.get_dtype(dtype)
        source_dtype = getattr(tensor, "dtype", None)
        if source_dtype is None:
            return tensor
        if str(source_dtype).startswith("torch."):
            if tensor.is_floating_point():
                torch = TensorConverter.get_torch()
                return tensor.to(dtype=getattr(torch, str(jnp.dtype(dtype))))
            return tensor
        if jnp.issubdtype(source_dtype, jnp.floating):
            return tensor.astype(dtype)
        return tensor


_NUMPY_REPRESENTABLE = frozenset(
    jnp.dtype(d)
    for d in (
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "complex64",
        "complex128",
    )
)


def _torch_carrier_numpy(tensor: tp.Any, jnp_dtype: tp.Any) -> np.ndarray | None:
    """Reinterpret a non-NumPy-native torch tensor (bf16/fp8) as an integer-carrier NumPy array."""
    if jnp_dtype is None or jnp.dtype(jnp_dtype) in _NUMPY_REPRESENTABLE or not hasattr(tensor, "view"):
        return None
    torch = TensorConverter.get_torch()
    carrier = {1: torch.uint8, 2: torch.int16, 4: torch.int32}.get(jnp.dtype(jnp_dtype).itemsize)
    if carrier is None:
        return None
    t_cpu = tensor.detach().cpu()
    if hasattr(t_cpu, "is_contiguous") and not t_cpu.is_contiguous():
        t_cpu = t_cpu.contiguous()
    return t_cpu.view(carrier).numpy()


class TensorConverter:
    """Static adapters between PyTorch tensors and JAX/NumPy arrays."""

    @staticmethod
    def convert_pytorch_to_np(tensor: tp.Any, dtype: jnp.dtype | np.dtype) -> np.ndarray:
        """Convert a PyTorch tensor to a host NumPy array of ``dtype`` without touching device HBM."""
        target_np_dtype = np.dtype(jnp.dtype(dtype))
        if isinstance(tensor, np.ndarray):
            return tensor if tensor.dtype == target_np_dtype else tensor.astype(target_np_dtype)
        dtype_name = str(tensor.dtype).removeprefix("torch.")
        jnp_src = getattr(jnp, dtype_name, None)
        raw = _torch_carrier_numpy(tensor, jnp_src)
        if raw is not None:
            npv = raw.view(np.dtype(jnp_src))
            if npv.dtype == target_np_dtype:
                return npv
            try:
                return npv.astype(target_np_dtype)
            except (TypeError, ValueError):
                pass
        if "bfloat16" in dtype_name or "float8" in dtype_name.lower():
            tensor = tensor.float()
        npv = tensor.cpu().detach().numpy()
        return npv if npv.dtype == target_np_dtype else npv.astype(target_np_dtype)

    @staticmethod
    def convert_pytorch_to_jnp(tensor: tp.Any, dtype: jnp.dtype) -> jnp.ndarray:
        """Convert a PyTorch tensor to a JAX array of ``dtype`` via host-side conversion."""
        return jnp.array(TensorConverter.convert_pytorch_to_np(tensor, dtype), dtype=dtype)

    @staticmethod
    def to_np_preserving_dtype(tensor: tp.Any) -> np.ndarray:
        """Convert a tensor to a host NumPy array while preserving its exact dtype."""
        if hasattr(tensor, "detach"):
            target = getattr(jnp, str(tensor.dtype).removeprefix("torch."), None)
            raw = _torch_carrier_numpy(tensor, target)
            if raw is not None:
                return raw.view(np.dtype(target))
            return tensor.detach().cpu().numpy()
        return np.asarray(tensor)

    @staticmethod
    def to_jax_preserving_dtype(tensor: tp.Any) -> jnp.ndarray:
        """Convert a tensor to a JAX array without changing its dtype."""
        if hasattr(tensor, "detach"):
            return TensorConverter.pytorch_to_jax(tensor)
        return jnp.asarray(tensor)

    @staticmethod
    @functools.lru_cache
    def get_torch():
        """Import and return the ``torch`` module, cached across calls."""
        import torch

        return torch

    @staticmethod
    def jax_to_pytorch(x: jax.Array) -> tp.Any:
        """Convert a JAX array to a PyTorch tensor via NumPy (default) or DLPack."""
        if check_bool_flag("EASY_SAFE_TRANSFER", True):
            torch = TensorConverter.get_torch()
            arr = np.asarray(jax.device_get(x))
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            if arr.dtype == ml_dtypes.bfloat16:
                return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
            return torch.from_numpy(arr)

        from torch import cuda
        from torch.utils import dlpack as dlpack_pt

        devices = x.devices()
        platform = next(iter(devices)).platform
        force_cpu = check_bool_flag("EASYDEL_FORCE_TORCH_USE_CPU", False)
        compatible = platform == "cpu" or (platform == "gpu" and cuda.is_available() and not force_cpu)
        if len(devices) == 1 and compatible:
            return dlpack_pt.from_dlpack(x)
        host_platform = "cpu" if force_cpu or not cuda.is_available() else EASYDEL_PREFERRED_HOST_COPY
        host_array = jax.device_put(jax.device_get(x), jax.devices(host_platform)[EASYDEL_PREFERRED_HOST_COPY_INDEX])
        return dlpack_pt.from_dlpack(host_array)

    @staticmethod
    def pytorch_to_jax(x: tp.Any) -> jnp.ndarray:
        """Convert a PyTorch tensor to a JAX array preserving its dtype (including bf16/fp8)."""
        target = getattr(jnp, str(x.dtype).removeprefix("torch."), None)
        raw = _torch_carrier_numpy(x, target)
        if raw is not None:
            return jnp.asarray(raw).view(target)
        return jnp.asarray(x.detach().cpu().numpy())


_DEFAULT_CONVERT_PYTORCH_TO_JNP = TensorConverter.convert_pytorch_to_jnp
_DEFAULT_TO_JAX_PRESERVING_DTYPE = TensorConverter.to_jax_preserving_dtype
_DEFAULT_PYTORCH_TO_JAX = TensorConverter.pytorch_to_jax


def _match_reform_segment(key: str, pattern: str, *, anchor_to_end: bool | None = None) -> tuple[str, str] | None:
    """Match ``pattern`` on whole dotted segments inside ``key``, returning ``(before, after)`` or ``None``."""
    if anchor_to_end is None:
        anchor_to_end = pattern.endswith("$")
        target = pattern[:-1] if anchor_to_end else pattern
    else:
        target = pattern
    idx = key.find(target)
    if idx == -1:
        return None
    before = key[:idx]
    after = key[idx + len(target) :]
    if anchor_to_end and after:
        return None
    if (after and not after.startswith(".")) or (before and not before.endswith(".")):
        return None
    return before, after


def _call_with_optional_torch(fn: tp.Callable, *args: tp.Any, torch_names: tuple[str, ...] = ("torch", "pt")) -> tp.Any:
    """Invoke ``fn`` with ``torch`` prepended when its first positional parameter is named in ``torch_names``."""
    accepted = [
        p
        for p in inspect.signature(fn).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
    ]
    if accepted and accepted[0].name in torch_names:
        return fn(TensorConverter.get_torch(), *args)
    return fn(*args)


def _strip_readonly_properties(config_class: type, config_dict: dict[str, tp.Any]) -> None:
    """Remove keys that correspond to read-only ``@property`` attributes on ``config_class``."""
    for key in list(config_dict):
        attr = inspect.getattr_static(config_class, key, None)
        if isinstance(attr, property) and attr.fset is None:
            config_dict.pop(key)


class StateDictConverter:
    """Stateless converters between flat PyTorch ``state_dict``s and nested EasyDeL parameter trees."""

    @staticmethod
    def validate_reform_param_schema(reform_param: Mapping[str, Mapping[str, tp.Any]] | None) -> None:
        """Validate ``reform_param`` fusion and split rule contracts."""
        if not reform_param:
            return
        for key, rule in reform_param.items():
            if not isinstance(rule, Mapping):
                raise TypeError(f"reform_param[{key!r}] must be a mapping, got {type(rule).__name__}")

            fusion_fields = ("sources", "fuser", "inverse_fuser")
            if any(f in rule for f in fusion_fields):
                if not all(f in rule for f in fusion_fields):
                    raise ValueError(
                        f"reform_param[{key!r}] fusion rules must define 'sources', 'fuser', and 'inverse_fuser'"
                    )
                sources = rule["sources"]
                if not isinstance(sources, tuple | list) or not all(isinstance(s, str) for s in sources):
                    raise TypeError(f"reform_param[{key!r}]['sources'] must be a sequence of strings")
                for fname in ("fuser", "inverse_fuser"):
                    if not callable(rule[fname]):
                        raise TypeError(f"reform_param[{key!r}][{fname!r}] must be callable")

            if "splits" in rule:
                splits = rule["splits"]
                if not isinstance(splits, tuple | list):
                    raise TypeError(f"reform_param[{key!r}]['splits'] must be a sequence")
                if "inverse_spliter" not in rule:
                    raise ValueError(f"reform_param[{key!r}] split rules must define 'inverse_spliter'")
                if not callable(rule["inverse_spliter"]):
                    raise TypeError(f"reform_param[{key!r}]['inverse_spliter'] must be callable")
                for split in splits:
                    if not isinstance(split, Mapping):
                        raise TypeError(f"reform_param[{key!r}] split entries must be mappings")
                    if not isinstance(split.get("name"), str):
                        raise TypeError(f"reform_param[{key!r}] split entries must define string 'name'")
                    if not callable(split.get("spliter")):
                        raise TypeError(f"reform_param[{key!r}] split entries must define callable 'spliter'")

    @staticmethod
    def match_keywords(string: str, required: list[str], forbidden: list[str]) -> bool:
        """Return whether ``string`` contains all ``required`` and no ``forbidden`` substrings."""
        return all(t in string for t in required) and not any(n in string for n in forbidden)

    @staticmethod
    def normalize_flattened_wrapper_key(key: str, flattened_wrappers: Mapping[str, str] | None) -> str:
        """Re-insert a wrapper-module prefix flattened away by transformers >= 5.13 (idempotent)."""
        if not flattened_wrappers:
            return key
        for subtree in sorted(flattened_wrappers, key=len, reverse=True):
            wrapper = flattened_wrappers[subtree]
            prefix = f"{subtree}." if subtree else ""
            if prefix and not key.startswith(prefix):
                continue
            remainder = key[len(prefix) :]
            if not remainder:
                continue
            if remainder == wrapper or remainder.startswith(f"{wrapper}."):
                return key
            return f"{prefix}{wrapper}.{remainder}"
        return key

    @staticmethod
    def apply_checkpoint_key_normalizer(
        state_dict: Mapping[str, tp.Any],
        normalizer: tp.Callable[[str], str | None] | None,
    ) -> Mapping[str, tp.Any]:
        """Rewrite checkpoint keys through a model-declared normalizer, dropping ``None`` keys."""
        if normalizer is None:
            return state_dict
        out: dict[str, tp.Any] = {}
        origin: dict[str, str] = {}
        for key, value in state_dict.items():
            mapped = normalizer(key)
            if mapped is None:
                continue
            if mapped in out:
                raise ValueError(
                    f"checkpoint key normalizer mapped both {origin[mapped]!r} and {key!r} to {mapped!r}; "
                    "one tensor would be silently dropped."
                )
            origin[mapped] = key
            out[mapped] = value
        return out

    @staticmethod
    def normalize_flattened_wrapper_keys(
        state_dict: dict[str, tp.Any],
        flattened_wrappers: Mapping[str, str] | None,
    ) -> dict[str, tp.Any]:
        """Apply :meth:`normalize_flattened_wrapper_key` to every key in ``state_dict``."""
        if not flattened_wrappers:
            return state_dict
        renamed = {k: StateDictConverter.normalize_flattened_wrapper_key(k, flattened_wrappers) for k in state_dict}
        if all(k == nk for k, nk in renamed.items()):
            return state_dict
        return {renamed[k]: v for k, v in state_dict.items()}

    @staticmethod
    def collect_reform_param_fusion_groups(
        keys: tp.Iterable[str],
        reform_param: dict | None,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, dict[str, tp.Any]]]:
        """Find multi-source ``reform_param`` fusion groups whose sources are all present in ``keys``."""
        if not reform_param:
            return {}, {}
        StateDictConverter.validate_reform_param_schema(reform_param)
        key_set = set(keys)
        groups: dict[str, tuple[str, ...]] = {}
        rules_by_fused_key: dict[str, dict[str, tp.Any]] = {}
        for key_check, value in sorted(reform_param.items(), key=lambda x: len(x[0]), reverse=True):
            if "sources" not in value or "fuser" not in value:
                continue
            target_key = key_check.removesuffix("$")
            source_keys = tuple(value["sources"])
            if not source_keys:
                continue
            skip_substrings = tuple(value.get("skip_substrings", ()))
            if any(any(skip in sk for skip in skip_substrings) for sk in source_keys):
                continue
            if all(sk in key_set for sk in source_keys):
                groups[target_key] = source_keys
                rules_by_fused_key[target_key] = value
        return groups, rules_by_fused_key

    @staticmethod
    def merge_hf_expert_tensors(
        state_dict: dict[str, tp.Any],
        reform_param: dict | None,
        model_type: str | None = None,
    ) -> None:
        """Build transformers>=5 merged expert tensors in place where single-source rules request them."""
        import torch

        wanted = {
            rule["sources"][0]
            for rule in (reform_param or {}).values()
            if "fuser" in rule and len(rule.get("sources", ())) == 1 and ".experts." in rule["sources"][0]
        } - set(state_dict)
        if not wanted:
            return
        groups: dict[str, tuple[ExpertMergeSpec, list[dict[int, str]]]] = {}
        for key in list(state_dict):
            merge = resolve_expert_merge(key, model_type, apply_renamings=False)
            if merge is None or merge[0] not in wanted or len(merge[2].parts) < 2:
                continue
            merged_key, expert, spec, part = merge
            groups.setdefault(merged_key, (spec, [{} for _ in spec.parts]))[1][part][expert] = key
        for merged_key, (spec, parts) in groups.items():
            experts = sorted(parts[0])
            if any(sorted(part) != experts for part in parts):
                continue
            stacked = [torch.stack([state_dict.pop(part[e]) for e in experts]) for part in parts]
            state_dict[merged_key] = torch.cat(stacked, dim=spec.concat_dim)

    @staticmethod
    def unfuse_hf_expert_tensors(
        state_dict: dict[str, tp.Any],
        reform_param: dict | None,
        model_type: str | None = None,
    ) -> None:
        """Split transformers>=5 merged experts back to per-expert keys in place where rules expect them."""
        _, specs = hf_expert_layout(model_type)
        for rule in (reform_param or {}).values():
            sources = tuple(rule.get("sources", ()))
            if "fuser" not in rule or len(sources) < 2:
                continue
            leaves = [re.fullmatch(r"(.*\.experts\.)([^.]+)\.weight", source) for source in sources]
            if not all(leaves) or len({m.group(1) for m in leaves}) != 1:
                continue
            base, names = leaves[0].group(1), tuple(m.group(2) for m in leaves)
            spec = next((s for s in specs if s.parts == names), None)
            fused = state_dict.get(f"{base}{spec.target}") if spec is not None else None
            if fused is None or getattr(fused, "ndim", 0) != 3 or any(s in state_dict for s in sources):
                continue
            pieces = state_dict.pop(f"{base}{spec.target}").chunk(len(names), dim=spec.concat_dim)
            for name, piece in zip(names, pieces, strict=True):
                for index in range(piece.shape[0]):
                    state_dict[f"{base}{index}.{name}.weight"] = piece[index]
            for other in specs:
                merged = state_dict.get(f"{base}{other.target}")
                if len(other.parts) != 1 or merged is None or getattr(merged, "ndim", 0) != 3:
                    continue
                state_dict.pop(f"{base}{other.target}")
                for index in range(merged.shape[0]):
                    state_dict[f"{base}{index}.{other.parts[0]}.weight"] = merged[index]

    @staticmethod
    def fuse_reform_param_tensors(rule: dict[str, tp.Any], tensors: list[tp.Any]) -> tp.Any:
        """Apply a ``reform_param`` multi-source ``fuser`` callable."""
        return _call_with_optional_torch(rule["fuser"], *tensors)

    @staticmethod
    def inverse_fuse_reform_param_tensor(rule: dict[str, tp.Any], tensor: tp.Any) -> tp.Any:
        """Apply a ``reform_param`` ``inverse_fuser`` callable."""
        return _call_with_optional_torch(rule["inverse_fuser"], tensor)

    @staticmethod
    def apply_reform_param_fusions(
        state_dict: dict[str, tp.Any] | None,
        reform_param: dict | None,
    ) -> dict[str, int]:
        """Materialize all present ``reform_param`` fusion groups in place."""
        if state_dict is None:
            return {}
        groups, rules_by_fused_key = StateDictConverter.collect_reform_param_fusion_groups(
            state_dict.keys(), reform_param
        )
        if not groups:
            return {}
        fused_counts: dict[str, int] = {}
        source_keys_to_drop: set[str] = set()
        for fused_key, source_keys in groups.items():
            if fused_key in state_dict:
                continue
            rule = rules_by_fused_key[fused_key]
            state_dict[fused_key] = StateDictConverter.fuse_reform_param_tensors(
                rule, [state_dict[sk] for sk in source_keys]
            )
            source_keys_to_drop.update(source_keys)
            label = str(rule.get("log_label", fused_key))
            fused_counts[label] = fused_counts.get(label, 0) + 1
        for source_key in source_keys_to_drop:
            state_dict.pop(source_key, None)
        return fused_counts

    @staticmethod
    def apply_reform_param_inverse_fusions(
        state_dict: dict[str, tp.Any] | None,
        reform_param: dict | None,
    ) -> dict[str, tp.Any] | None:
        """Apply all ``sources``/``inverse_fuser`` rules to an exported state dict in place."""
        if state_dict is None or not reform_param:
            return state_dict
        StateDictConverter.validate_reform_param_schema(reform_param)

        for key_check, value_check in reform_param.items():
            if "sources" not in value_check or "inverse_fuser" not in value_check:
                continue
            match_target = key_check.removesuffix("$")
            source_names = tuple(value_check["sources"])
            if not source_names:
                continue
            additions: dict[str, tp.Any] = {}
            keys_to_remove: set[str] = set()
            for key, tensor in list(state_dict.items()):
                seg = _match_reform_segment(key, key_check)
                if seg is None:
                    continue
                before_match, after_match = seg
                outputs = StateDictConverter.inverse_fuse_reform_param_tensor(value_check, tensor)
                if outputs is None:
                    continue
                if isinstance(outputs, Mapping):
                    source_tensors = {str(name): value for name, value in outputs.items()}
                else:
                    if not isinstance(outputs, tuple | list):
                        outputs = (outputs,)
                    if len(outputs) != len(source_names):
                        raise ValueError(
                            f"inverse_fuser for {match_target} returned {len(outputs)} tensors, "
                            f"expected {len(source_names)}."
                        )
                    source_tensors = dict(zip(source_names, outputs, strict=True))
                for source_name, source_tensor in source_tensors.items():
                    additions[f"{before_match}{source_name}{after_match}"] = source_tensor
                keys_to_remove.add(key)
            for key in keys_to_remove:
                state_dict.pop(key, None)
            state_dict.update(additions)
        return state_dict

    @staticmethod
    def _reform_key_to_tuple(key: str) -> tuple[tp.Any, ...]:
        """Convert a dotted reform-param key into a native checkpoint tuple path."""
        return tuple(int(p) if p.isdigit() else p for p in key.removesuffix("$").split(".") if p)

    @staticmethod
    def _call_native_reform_fuser(rule: dict[str, tp.Any], tensors: list[tp.Any]) -> tp.Any:
        """Apply a native EasyDeL checkpoint fusion rule."""
        return rule["native_fuser"](*tensors)

    @staticmethod
    def apply_native_reform_param_fusions(
        state_dict: dict[tuple, tp.Any] | None,
        reform_param: dict | None,
        *,
        collection_prefixes: tuple[tuple[tp.Any, ...], ...] = (("parameters",), ()),
    ) -> dict[str, int]:
        """Materialize ``native_fuser`` rules against EasyDeL-native tuple-key state in place."""
        if not state_dict or not reform_param:
            return {}
        StateDictConverter.validate_reform_param_schema(reform_param)

        fused_counts: dict[str, int] = {}
        for key_check, rule in sorted(reform_param.items(), key=lambda x: len(x[0]), reverse=True):
            if "native_fuser" not in rule or "sources" not in rule:
                continue
            target_path = StateDictConverter._reform_key_to_tuple(key_check)
            source_paths = tuple(StateDictConverter._reform_key_to_tuple(s) for s in rule["sources"])
            if not source_paths:
                continue
            for prefix in collection_prefixes:
                target_key = (*prefix, *target_path)
                source_keys = tuple((*prefix, *sp) for sp in source_paths)
                if target_key in state_dict:
                    break
                if not all(sk in state_dict for sk in source_keys):
                    continue
                state_dict[target_key] = StateDictConverter._call_native_reform_fuser(
                    rule, [state_dict[sk] for sk in source_keys]
                )
                for sk in source_keys:
                    state_dict.pop(sk, None)
                label = str(rule.get("log_label", target_key))
                fused_counts[label] = fused_counts.get(label, 0) + 1
                break
        return fused_counts

    @staticmethod
    def iter_process_tensor(
        key: str,
        tensor: tp.Any,
        config: dict[str, tp.Any],
    ) -> tp.Iterator[tuple[tuple, tp.Any]]:
        """Lazily yield converted ``(key_tuple, array)`` pairs for one PyTorch tensor."""
        reform_param = config.get("reform_param")
        if reform_param:
            for key_check, value in sorted(reform_param.items(), key=lambda x: len(x[0]), reverse=True):
                if value.get("already_converted", False) and _match_reform_segment(key, key_check) is not None:
                    config = {**config, "_reform_processed": True}
                    break
                if "splits" not in value:
                    continue
                seg = _match_reform_segment(key, key_check)
                if seg is not None:
                    before_match, after_match = seg
                    new_config = {**config, "reform_param": {}, "_reform_processed": True}
                    if value.get("preserve_dtype", False):
                        new_config["_preserve_dtype"] = True
                    for split in value["splits"]:
                        yield from StateDictConverter.iter_process_tensor(
                            f"{before_match}{split['name']}{after_match}",
                            split["spliter"](tensor),
                            new_config,
                        )
                    return

        if "weight" in key and not config.get("_reform_processed", False):
            is_embedding = any(name in key for name in config.get("embedding_layer_names", ()))
            is_layernorm = any(name in key for name in config.get("layernorm_names", ()))
            is_moe_expert = key in config.get("consolidated_moe_keys", set())
            ndim = len(tensor.shape)
            if not is_embedding and not is_layernorm and not is_moe_expert:
                perm = _WEIGHT_PERMUTE_TO_JAX.get(ndim)
                if perm is not None:
                    tensor = tensor.permute(*perm)
            elif is_moe_expert and ndim == 3:
                tensor = tensor.permute(0, 2, 1)

        key_tuple = tuple(int(n) if n.isdigit() else n for n in key.split("."))
        host_shard_fns = config.get("_host_shard_fns")
        use_host_array = (
            host_shard_fns is not None
            and key_tuple in host_shard_fns
            and getattr(host_shard_fns[key_tuple], "_accepts_host_array", False)
        )

        if config.get("_preserve_dtype", False):
            if (
                use_host_array
                and TensorConverter.to_jax_preserving_dtype is _DEFAULT_TO_JAX_PRESERVING_DTYPE
                and TensorConverter.pytorch_to_jax is _DEFAULT_PYTORCH_TO_JAX
            ):
                array: tp.Any = TensorConverter.to_np_preserving_dtype(tensor)
            else:
                array = TensorConverter.to_jax_preserving_dtype(tensor)
        else:
            target_dtype = fp32_pinned_dtype(key_tuple, config["dtype"], config.get("fp32_param_patterns"))
            if use_host_array and TensorConverter.convert_pytorch_to_jnp is _DEFAULT_CONVERT_PYTORCH_TO_JNP:
                array = TensorConverter.convert_pytorch_to_np(tensor, target_dtype)
            else:
                array = TensorConverter.convert_pytorch_to_jnp(tensor, target_dtype)
        yield (key_tuple, array)

    @staticmethod
    def process_tensor(key: str, tensor: tp.Any, config: dict[str, tp.Any]) -> list[tuple[tuple, jnp.ndarray]] | None:
        """Process a single PyTorch tensor into EasyDeL ``(key_tuple, array)`` pairs."""
        return list(StateDictConverter.iter_process_tensor(key, tensor, config))

    @staticmethod
    def _base_huggingface_to_easydel(
        state_dict: dict[str, tp.Any],
        *,
        device: jax.Device | None = None,  # type:ignore
        embedding_layer_names: list[str] | None = None,
        layernorm_names: list[str] | None = None,
        moe_block_names: list[str] | None = None,
        moe_names: list[str] | None = None,
        shard_fns: Mapping[tuple, tp.Callable] | None = None,
        dtype: jnp.dtype = jnp.float16,
        verbose: bool = True,
        callback: tp.Callable[[jax.Array, tuple], jax.Array] | None = None,
        remove_state_dict: bool = False,
        lm_head_name: str | None = None,
        uses_tie_word_embedding: bool = False,
        consolidated_moe_keys: set[str] | None = None,
        reform_param: dict | None = None,
        fp32_param_patterns: tp.Sequence[str] | None = None,
        **kwargs,
    ) -> dict[str, tp.Any]:
        """Convert a flat PyTorch state dict into a nested EasyDeL parameter dict."""
        try:
            import torch

            _clear = torch.cuda.empty_cache if torch.cuda.is_available() else gc.collect
        except ModuleNotFoundError:
            _clear = gc.collect

        config = {
            "embedding_layer_names": set(embedding_layer_names or []),
            "layernorm_names": set(layernorm_names or []),
            "dtype": dtype,
            "consolidated_moe_keys": consolidated_moe_keys or set(),
            "reform_param": reform_param,
            "fp32_param_patterns": tuple(fp32_param_patterns or ()),
            "_host_shard_fns": shard_fns,
        }

        def _device_bytes() -> dict[int, int]:
            return {
                i: (stats["bytes_in_use"] if (stats := dev.memory_stats()) is not None else 0)
                for i, dev in enumerate(jax.local_devices())
            }

        with jax.default_device(device) if device is not None and shard_fns is None else contextlib.nullcontext():
            parameters_dict = {}
            with tqdm(total=len(state_dict), disable=not verbose, desc="Converting Model") as pbar:
                for key in sorted(state_dict.keys()):
                    tensor = state_dict.pop(key) if remove_state_dict else state_dict.get(key)
                    try:
                        bytes_before = _device_bytes()
                        for key_tuple, jax_array in StateDictConverter.iter_process_tensor(key, tensor, config):
                            if shard_fns and key_tuple in shard_fns:
                                jax_array = shard_fns[key_tuple](jax_array)
                            if callback is not None:
                                jax_array = callback(jax_array, key_tuple)
                            bytes_after = _device_bytes()
                            divider = 1024**3
                            change_gb = {i: round((bytes_after[i] - bytes_before[i]) / divider, 4) for i in bytes_after}
                            usage_gb = {i: round(bytes_after[i] / divider, 4) for i in bytes_after}
                            logger.debug(
                                f"Sharding {'.'.join(map(str, key_tuple))} change_gb: {change_gb} current_gb: {usage_gb}"
                            )
                            parameters_dict[key_tuple] = jax_array
                    except Exception as e:
                        e.add_note(f"While converting checkpoint parameter {key!r} to EasyDeL.")
                        raise
                    finally:
                        del tensor
                    pbar.update(1)

            if remove_state_dict:
                del state_dict
                _clear()
            return unflatten_dict(parameters_dict)

    @staticmethod
    def apply_moe_transformations(
        state_dict: dict[str, tp.Any],
        moe_block_names: list[str] | None = None,
        moe_names: list[str] | None = None,
        moe_block_path: list[str] | None = None,
        moe_path: list[str] | None = None,
        tensor_transform: tp.Callable | None = None,
        reform_param: dict | None = None,
        debug: bool = False,
    ) -> tuple[dict[str, tp.Any], set[str]]:
        """Stack separate per-expert HF MoE weights into EasyDeL stacked expert tensors."""
        if not all([moe_block_names, moe_names, moe_block_path]):
            return state_dict, set()

        import torch

        if moe_path is None:
            raise ValueError("moe_path cannot be None")
        if moe_names is None:
            raise ValueError("moe_names cannot be None")
        if moe_block_path is None:
            raise ValueError("moe_block_path cannot be None")

        expected_expert_name = moe_path[0].split(".")[-2]
        expert_prefix = f".{expected_expert_name}."
        moe_names_set = set(moe_names)
        moe_stacked_paths = {
            f"{block_path}.{expected_expert_name}.{moe_name}" for block_path in moe_block_path for moe_name in moe_names
        }
        reform_param = reform_param or {}
        reform_fusion_source_paths = {
            source.removesuffix(".weight")
            for value in reform_param.values()
            if "sources" in value
            for source in value["sources"]
            if expert_prefix in source
        }
        stackable_moe_paths = moe_stacked_paths | reform_fusion_source_paths
        if debug:
            logger.info("MoE converter stackable paths: %s", sorted(stackable_moe_paths))
            if reform_fusion_source_paths:
                logger.info("MoE converter reform source paths: %s", sorted(reform_fusion_source_paths))
        fallback_reform_keys = {
            key.removesuffix("$") for key, value in reform_param.items() if "splits" in value and expert_prefix in key
        }
        sibling_expert_parents = {path.rsplit(".", 1)[0] for path in moe_path if expert_prefix in path}
        fallback_re = re.compile(rf"^(.*\.{re.escape(expected_expert_name)})\.(\d+)\.([^.]+)\.weight$")

        new_state_dict = {}
        moe_groups: dict[str, dict[int, tp.Any]] = {path: {} for path in stackable_moe_paths}
        consolidated_moe_keys: set[str] = set()

        for key in tqdm(list(state_dict.keys()), desc="Applying MoE Transformations"):
            value = state_dict.pop(key)
            if expert_prefix not in key:
                new_state_dict[key] = value
                continue

            is_moe_expert = False
            for block_path in moe_block_path:
                block_expert_prefix = block_path + expert_prefix
                if key.startswith(block_expert_prefix):
                    expert_part, sep, moe_name_part = key[len(block_expert_prefix) :].partition(".")
                    if not sep or not expert_part.isdigit():
                        continue
                    moe_name = moe_name_part.removesuffix(".weight")
                    target_path = f"{block_path}.{expected_expert_name}.{moe_name}"
                    if moe_name in moe_names_set or target_path in stackable_moe_paths:
                        moe_groups[target_path][int(expert_part)] = value
                        is_moe_expert = True
                        break

            if not is_moe_expert:
                match = fallback_re.match(key)
                if match:
                    expert_parent, expert_idx_str, moe_name = match.groups()
                    target_path = f"{expert_parent}.{moe_name}"
                    if expert_parent in sibling_expert_parents and (
                        moe_name in moe_names_set
                        or target_path in fallback_reform_keys
                        or target_path in stackable_moe_paths
                    ):
                        moe_groups.setdefault(target_path, {})[int(expert_idx_str)] = value
                        is_moe_expert = True

            if not is_moe_expert:
                if debug:
                    logger.info("MoE converter left expert key unclaimed: %s", key)
                new_state_dict[key] = value

        for target_path, expert_dict in moe_groups.items():
            if not expert_dict:
                continue
            expert_indices = sorted(expert_dict.keys())
            first_tensor = expert_dict[expert_indices[0]]
            new_key = f"{target_path}.weight"
            try:
                if isinstance(first_tensor, torch.Tensor):
                    stacked_tensor = torch.empty(
                        (len(expert_indices), *first_tensor.shape),
                        dtype=first_tensor.dtype,
                        device=first_tensor.device,
                    )
                    for i, idx in enumerate(expert_indices):
                        stacked_tensor[i] = expert_dict[idx]
                else:
                    stacked_tensor = np.stack([expert_dict[idx] for idx in expert_indices], axis=0)
                if tensor_transform is not None:
                    stacked_tensor = tensor_transform(stacked_tensor)
                new_state_dict[new_key] = stacked_tensor
                consolidated_moe_keys.add(new_key)
            except Exception as e:
                logger.error(f"Failed to stack MoE tensors for {target_path}: {e}")
                for idx, tensor in expert_dict.items():
                    fallback_key = f"{target_path.replace(expert_prefix, f'.{expected_expert_name}.{idx}.')}.weight"
                    new_state_dict[fallback_key] = tensor

        return new_state_dict, consolidated_moe_keys

    @staticmethod
    def huggingface_to_easydel(
        state_dict: dict[str, tp.Any],
        *,
        device: jax.Device | None = None,  # type:ignore
        embedding_layer_names: list[str] | None = None,
        layernorm_names: list[str] | None = None,
        moe_block_names: list[str] | None = None,
        moe_names: list[str] | None = None,
        moe_block_path: list[str] | None = None,
        moe_path: list[str] | None = None,
        shard_fns: Mapping[tuple, tp.Callable] | None = None,
        dtype: jnp.dtype = jnp.float16,
        verbose: bool = True,
        callback: tp.Callable[[jax.Array, tuple], jax.Array] | None = None,
        remove_state_dict: bool = False,
        lm_head_name: str | None = None,
        uses_tie_word_embedding: bool = False,
        reform_param: dict | None = None,
        hf_flattened_wrappers: Mapping[str, str] | None = None,
        checkpoint_key_normalizer: tp.Callable[[str], str | None] | None = None,
        **kwargs,
    ) -> dict[str, tp.Any]:
        """Convert a PyTorch state dict to nested EasyDeL format with MoE and fusion support."""
        state_dict = StateDictConverter.apply_checkpoint_key_normalizer(state_dict, checkpoint_key_normalizer)
        state_dict = StateDictConverter.normalize_flattened_wrapper_keys(state_dict, hf_flattened_wrappers)
        hf_model_type = kwargs.pop("hf_model_type", None)
        StateDictConverter.merge_hf_expert_tensors(state_dict, reform_param, hf_model_type)
        StateDictConverter.unfuse_hf_expert_tensors(state_dict, reform_param, hf_model_type)
        consolidated_moe_keys = set()
        debug = bool(kwargs.pop("debug", False))
        if moe_block_names is not None and moe_names is not None:
            state_dict, consolidated_moe_keys = StateDictConverter.apply_moe_transformations(
                state_dict=state_dict,
                moe_names=moe_names,
                moe_path=moe_path,
                moe_block_names=moe_block_names,
                moe_block_path=moe_block_path,
                reform_param=reform_param,
                debug=debug,
            )

        fused_counts = StateDictConverter.apply_reform_param_fusions(state_dict, reform_param)
        for label, count in sorted(fused_counts.items()):
            logger.info("Fused %d reform_param %s into runtime merged weights.", count, label)

        return StateDictConverter._base_huggingface_to_easydel(
            state_dict,
            device=device,
            embedding_layer_names=embedding_layer_names,
            layernorm_names=layernorm_names,
            moe_names=moe_names,
            moe_path=moe_path,
            moe_block_names=moe_block_names,
            moe_block_path=moe_block_path,
            shard_fns=shard_fns,
            dtype=dtype,
            verbose=verbose,
            callback=callback,
            remove_state_dict=remove_state_dict,
            lm_head_name=lm_head_name,
            uses_tie_word_embedding=uses_tie_word_embedding,
            consolidated_moe_keys=consolidated_moe_keys,
            reform_param=reform_param,
            **kwargs,
        )

    @staticmethod
    def apply_moe_transformations_reverse(
        state_dict: dict[str, tp.Any],
        moe_block_names: list[str] | None = None,
        moe_names: list[str] | None = None,
        moe_block_path: list[str] | None = None,
        moe_path: list[str] | None = None,
        tensor_transform: tp.Callable | None = None,
    ) -> dict[str, tp.Any]:
        """Un-stack EasyDeL MoE expert weights back into per-expert HuggingFace keys."""
        if not all([moe_block_names, moe_names, moe_block_path]):
            return state_dict
        if moe_names is None:
            raise ValueError("moe_names cannot be None")
        if moe_block_path is None:
            raise ValueError("moe_block_path cannot be None")

        new_state_dict = {}
        expected_expert_name = moe_path[0].split(".")[-2] if moe_path else "experts"
        sibling_expert_parents = {
            path.rsplit(".", 1)[0] for path in moe_path or [] if f".{expected_expert_name}." in path
        }
        stacked_re = re.compile(rf"^(.*\.{re.escape(expected_expert_name)})\.([^.]+)\.weight$")

        def _unstack(prefix: str, moe_name: str, value: tp.Any) -> None:
            for expert_idx in range(value.shape[0]):
                expert_tensor = value[expert_idx]
                if tensor_transform is not None:
                    expert_tensor = tensor_transform(expert_tensor)
                new_state_dict[f"{prefix}.{expert_idx}.{moe_name}.weight"] = expert_tensor

        for key, value in state_dict.items():
            unstacked = False
            for block_path in moe_block_path:
                if key.startswith(block_path):
                    parts = key[len(block_path) + 1 :].split(".")
                    if (
                        len(parts) == 3
                        and parts[0] == expected_expert_name
                        and parts[1] in moe_names
                        and parts[2] == "weight"
                    ):
                        unstacked = True
                        if hasattr(value, "shape") and len(value.shape) >= 3:
                            _unstack(f"{block_path}.{expected_expert_name}", parts[1], value)
                            break
            if not unstacked:
                match = stacked_re.match(key)
                if (
                    match
                    and match.group(1) in sibling_expert_parents
                    and hasattr(value, "shape")
                    and len(value.shape) >= 3
                ):
                    _unstack(match.group(1), match.group(2), value)
                    unstacked = True
            if not unstacked:
                new_state_dict[key] = value
        return new_state_dict

    @staticmethod
    def reconcile_to_target_shapes(state_dict: dict, target_shapes: dict) -> dict:
        """Transpose unambiguous non-square 2-D weights whose transpose matches ``target_shapes``."""
        for key, tensor in list(state_dict.items()):
            tgt = target_shapes.get(key)
            if tgt is None or not hasattr(tensor, "shape"):
                continue
            cur, tgt = tuple(tensor.shape), tuple(tgt)
            if cur != tgt and tensor.ndim == 2 and cur == tgt[::-1] and cur[0] != cur[1]:
                state_dict[key] = tensor.transpose(0, 1).contiguous()
        return state_dict

    @staticmethod
    def easydel_to_torch(
        module: EasyDeLBaseModule, dtype: jnp.dtype | None = jnp.float16, **kwargs
    ) -> dict[str, tp.Any]:
        """Convert an EasyDeL module's parameters into a PyTorch state dict."""
        if dtype is None:
            dtype = module.param_dtype

        flat_state = module.parameters.flatten()
        model_parameters = {key.split("/", 1)[-1]: value for key, value in flat_state.items()}

        from easydel.layers import BaseMoeModule, Embed, ParallelMoELinear
        from easydel.layers.norms import BatchNorm, LayerNorm, RMSNorm, RMSNormGated
        from easydel.utils import traversals

        moe_path = [".".join(map(str, pa)) for pa, _ in traversals.iter_module_search(module, ParallelMoELinear)]
        moe_block_path = [".".join(map(str, pa)) for pa, _ in traversals.iter_module_search(module, BaseMoeModule)]
        embedding_paths = {".".join(map(str, pa)) for pa, _ in traversals.iter_module_search(module, Embed)}
        layernorm_paths = {
            ".".join(map(str, pa))
            for norm_type in (BatchNorm, LayerNorm, RMSNorm, RMSNormGated)
            for pa, _ in traversals.iter_module_search(module, norm_type)
        }
        layernorm_names = list(kwargs.get("layernorm_names") or [])

        moe_names = list({names.split(".")[-1] for names in moe_path}) if moe_path else None
        moe_block_names = list({names.split(".")[-1] for names in moe_block_path}) if moe_block_path else None

        stacked_moe_keys = {
            f"{bp}.experts.{mn}.weight"
            for bp in (moe_block_path or ())
            for mn in (moe_names or ())
            if moe_block_names and f"{bp}.experts.{mn}.weight" in model_parameters
        }

        inverse_raw_names: list[tuple[str, bool]] = []
        preserve_dtype_names: list[tuple[str, bool]] = []
        reform_param = kwargs.get("reform_param", None)
        for rule_key, rule in (reform_param or {}).items():
            anchored = rule_key.endswith("$")
            match_target = rule_key.removesuffix("$")
            if "splits" in rule:
                if rule.get("inverse_spliter") is not None:
                    inverse_raw_names.extend((split["name"], anchored) for split in rule["splits"])
                if rule.get("preserve_dtype", False):
                    preserve_dtype_names.extend((split["name"], anchored) for split in rule["splits"])
            elif (
                "sources" in rule
                and rule.get("inverse_fuser") is not None
                and bool(rule.get("already_converted", False))
            ):
                inverse_raw_names.append((match_target, anchored))
                if rule.get("preserve_dtype", False):
                    preserve_dtype_names.append((match_target, anchored))

        def _matches_any(key: str, patterns: list[tuple[str, bool]]) -> bool:
            return any(
                _match_reform_segment(key, name, anchor_to_end=anchored) is not None for name, anchored in patterns
            )

        reform_owned_moe_keys = {k for k in stacked_moe_keys if _matches_any(k, inverse_raw_names)}
        stacked_moe_keys -= reform_owned_moe_keys

        target_dtype = DtypeHandler.get_dtype(dtype)
        torch_state_dict = {}
        with tqdm(model_parameters.items(), desc=f"Converting {module.__class__.__name__} to torch") as pbar:
            for key, tensor in pbar:
                if tensor is None:
                    continue
                if hasattr(tensor, "materialize"):
                    tensor = tensor.materialize()
                if hasattr(tensor, "value") and hasattr(tensor.value, "materialize"):
                    tensor = tensor.value.materialize()
                if tensor.dtype != target_dtype and not _matches_any(key, preserve_dtype_names):
                    tensor = tensor.astype(target_dtype)
                tensor = TensorConverter.jax_to_pytorch(jax.block_until_ready(tensor))
                owner_path = key.rpartition(".")[0]
                is_embedding = owner_path in embedding_paths
                is_layernorm = owner_path in layernorm_paths or any(norm in key for norm in layernorm_names)

                if "weight" in key and not is_embedding and not is_layernorm:
                    if key in stacked_moe_keys:
                        if tensor.ndim == 3:
                            tensor = tensor.permute(0, 2, 1)
                    elif not _matches_any(key, inverse_raw_names):
                        perm = _WEIGHT_PERMUTE_TO_TORCH.get(tensor.ndim)
                        if perm is not None:
                            tensor = tensor.permute(*perm)
                torch_state_dict[key] = tensor

        if moe_block_names and moe_names and moe_block_path and moe_path:
            stashed_reform_moe = {
                k: torch_state_dict.pop(k) for k in list(reform_owned_moe_keys) if k in torch_state_dict
            }
            torch_state_dict = StateDictConverter.apply_moe_transformations_reverse(
                state_dict=torch_state_dict,
                moe_names=moe_names,
                moe_path=moe_path,
                moe_block_names=moe_block_names,
                moe_block_path=moe_block_path,
            )
            torch_state_dict.update(stashed_reform_moe)

        if reform_param:
            StateDictConverter.validate_reform_param_schema(reform_param)
            for key_check, value_check in reform_param.items():
                if "splits" not in value_check:
                    continue
                inverse_spliter = value_check.get("inverse_spliter")
                if not inverse_spliter:
                    continue
                anchor_to_end = key_check.endswith("$")
                match_target = key_check.removesuffix("$")
                splits = value_check["splits"]
                split_names = [s["name"] for s in splits]
                candidates: dict[tuple[str, str], dict[str, str]] = {}
                for key in torch_state_dict:
                    for split_name in split_names:
                        seg = _match_reform_segment(key, split_name, anchor_to_end=anchor_to_end)
                        if seg is None:
                            continue
                        prefix, suffix = seg
                        if f"{prefix}{match_target}{suffix}".replace(match_target, split_name) == key:
                            candidates.setdefault((prefix, suffix), {})[split_name] = key

                keys_to_remove: list[str] = []
                for (prefix, suffix), found_splits in candidates.items():
                    if len(found_splits) != len(split_names):
                        continue
                    tensors_to_merge = []
                    for split in splits:
                        key = found_splits[split["name"]]
                        tensors_to_merge.append(torch_state_dict[key])
                        keys_to_remove.append(key)
                    original_key = f"{prefix}{match_target}{suffix}"
                    torch_state_dict[original_key] = _call_with_optional_torch(
                        inverse_spliter, *tensors_to_merge, torch_names=("torch",)
                    )
                    if original_key in keys_to_remove:
                        keys_to_remove.remove(original_key)
                for key in keys_to_remove:
                    del torch_state_dict[key]

            StateDictConverter.apply_reform_param_inverse_fusions(torch_state_dict, reform_param)

        return torch_state_dict


def _fit_hf_config_dict(config_class: type, config_dict: dict, torch_module: tp.Any, nested: bool = False) -> None:
    """Adapt an EasyDeL config dict to a strict transformers>=5 config class in place."""
    if nested:
        _strip_readonly_properties(config_class, config_dict)
    try:
        hints = tp.get_type_hints(config_class, localns={"torch": torch_module})
    except Exception:
        return
    sub_configs_defaults = getattr(config_class, "sub_configs_defaults", None) or {}
    for key, value in list(config_dict.items()):
        if key == "linear_attn_config" and value is None and key not in hints:
            config_dict.pop(key, None)
            continue
        if key == "layer_types" and isinstance(value, list) and "kda_linear_attention" in value:
            config_dict[key] = ["linear_attention" if lt == "kda_linear_attention" else lt for lt in value]
            value = config_dict[key]
        if isinstance(value, dict) and key in sub_configs_defaults:
            spec = sub_configs_defaults[key]
            spec_cls = getattr(spec, "config_class", None)
            sub_cls = None
            if isinstance(spec_cls, type) and hasattr(spec_cls, "from_dict") and hasattr(spec_cls, "model_type"):
                sub_cls = spec_cls
            else:
                try:
                    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

                    sub_mt = value.get("model_type")
                    default_mt = getattr(spec, "model_type", None)
                    if sub_mt is not None and sub_mt not in CONFIG_MAPPING and default_mt in CONFIG_MAPPING:
                        value["model_type"] = default_mt
                        sub_mt = default_mt
                    resolved_mt = sub_mt or default_mt
                    if resolved_mt in CONFIG_MAPPING:
                        sub_cls = CONFIG_MAPPING[resolved_mt]
                except Exception:
                    sub_cls = None
            if sub_cls is not None:
                _fit_hf_config_dict(sub_cls, value, torch_module, nested=True)
                continue
        if key not in hints:
            continue
        hint = hints[key]
        allowed = set(tp.get_args(hint)) or {hint}
        if value is None and type(None) not in allowed and hint is not tp.Any and tp.Any not in allowed:
            config_dict.pop(key, None)
        elif type(value) is int and int not in allowed:
            if float in allowed:
                config_dict[key] = float(value)
            elif bool in allowed:
                config_dict[key] = bool(value)
        elif isinstance(value, dict):
            for sub in allowed:
                if isinstance(sub, type) and hasattr(sub, "from_dict") and sub is not dict:
                    _fit_hf_config_dict(sub, value, torch_module, nested=True)
                    break
    if nested:
        try:
            config_class.from_dict(dict(config_dict))
        except (TypeError, ValueError) as err:
            if "unknown" not in str(err).lower():
                raise
            for key in [k for k in config_dict if k not in hints]:
                config_dict.pop(key)


class ModelConverter:
    """High-level EasyDeL -> HuggingFace model exporter."""

    @staticmethod
    def easydel_to_huggingface(
        module: EasyDeLBaseModule,
        config: EasyDeLBaseConfig,
        base_huggingface_module: PreTrainedModel,
        base_huggingface_module_kwarguments: dict | None = None,
        dtype: jnp.dtype = jnp.float16,
        use_meta_torch: bool = True,
        reform_param: dict | None = None,
        **kw,
    ) -> tp.Any:
        """Convert an EasyDeL module to an instantiated HuggingFace ``PreTrainedModel``."""
        import torch

        state_dict = StateDictConverter.easydel_to_torch(module=module, dtype=dtype, reform_param=reform_param)
        config_class = base_huggingface_module.config_class
        config_dict = config.to_dict()
        if "tie_word_embeddings" not in config_dict and hasattr(config, "tie_word_embeddings"):
            config_dict["tie_word_embeddings"] = bool(config.tie_word_embeddings)
        _strip_readonly_properties(config_class, config_dict)
        _fit_hf_config_dict(config_class, config_dict, torch)
        base_config = config_class.from_dict(config_dict)

        with torch.device("meta") if use_meta_torch else contextlib.nullcontext():
            model: torch.nn.Module = base_huggingface_module(
                config=base_config, **(base_huggingface_module_kwarguments or {})
            )
            target_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items() if hasattr(v, "shape")}
            ignore_patterns = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or getattr(
                base_huggingface_module, "_keys_to_ignore_on_load_unexpected", None
            )
            if ignore_patterns:
                compiled_ignores = [re.compile(pat) for pat in ignore_patterns]
                for key in list(state_dict):
                    if key not in target_shapes and any(pat.search(key) for pat in compiled_ignores):
                        del state_dict[key]

            for target_key in target_shapes:
                if target_key in state_dict or not target_key.endswith(".ngram_embedding.weight"):
                    continue
                shard_prefix = target_key[: -len("weight")] + "shard_"
                shard_pairs = sorted(
                    (int(idx_str), key)
                    for key in state_dict
                    if key.startswith(shard_prefix)
                    and key.endswith(".weight")
                    and (idx_str := key[len(shard_prefix) : -len(".weight")]).isdigit()
                )
                if shard_pairs:
                    state_dict[target_key] = torch.cat([state_dict.pop(k) for _, k in shard_pairs], dim=0)

            import spectrax as spx

            from easydel.layers.embeddings import NGramEmbed

            for path, submod in spx.iter_modules(module, select=NGramEmbed):
                prefix = path if isinstance(path, str) else ".".join(map(str, path))
                for name, attr in (
                    ("layer_multipliers", "layer_multipliers"),
                    ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                    ("ngram_heads_offsets", "head_offsets"),
                ):
                    buf_key = f"{prefix}.{name}"
                    if buf_key in target_shapes and buf_key not in state_dict:
                        state_dict[buf_key] = torch.as_tensor(
                            np.asarray(getattr(submod, attr), dtype=np.int64), dtype=torch.int64
                        )

            state_dict = StateDictConverter.reconcile_to_target_shapes(state_dict, target_shapes)
            if len(target_shapes) != len(state_dict):
                warnings.warn(
                    f"converted state_dict has {len(state_dict)} keys, HF model expects {len(target_shapes)}.",
                    stacklevel=1,
                )
            shape_conflicts = [
                f"{key}: have {tuple(state_dict[key].shape)}, expected {shape}"
                for key, shape in target_shapes.items()
                if key in state_dict and tuple(state_dict[key].shape) != shape
            ]
            if shape_conflicts:
                raise RuntimeError(
                    "EasyDeL -> HF export produced wrong-shaped tensors (layout transform bug, "
                    "not a data problem):\n  " + "\n  ".join(shape_conflicts)
                )
            model.load_state_dict(state_dict, assign=True, strict=True)
            if hasattr(model, "tie_weights"):
                model.tie_weights()
            return model
