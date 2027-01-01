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

"""Base configuration classes for EasyDeL models.

Extends HuggingFace's ``PretrainedConfig`` with EasyDeL distributed sharding,
attention/MoE/KDA/DSA kernel controls, quantization, gradient checkpointing,
loop-transformer scheduling, and RoPE v5 compatibility.
"""

from __future__ import annotations

import collections.abc
import copy
import dataclasses
import hashlib
import inspect
import json
import os
import re
import sys
import typing as tp
import urllib.request
import warnings
from typing import Any, NotRequired
from urllib.parse import urlparse

import jax
import jax.extend
import numpy as np
import spectrax as spx
import transformers
from eformer.paths import ePath, ePathLike
from eformer.pytree import auto_pytree
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.file_download import REGEX_COMMIT_HASH
from jax import numpy as jnp
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array
from spectrax import PartitionAxis
from spectrax.common_types import DP, EP, FSDP, MODE_TRAIN, NOT_GIVEN, SP, TP
from spectrax.core.stage_assignment import current_stage_assignment, resolve_stage_rank
from transformers.configuration_utils import PretrainedConfig, recursive_diff_dict
from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint
from transformers.utils import CONFIG_NAME, cached_file
from transformers.utils.generic import is_timm_config_dict

from easydel.layers import QuantizationConfig
from easydel.utils.compiling_utils import hash_fn
from easydel.utils.helpers import check_bool_flag, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .etils import (
    AVAILABLE_ATTENTION_MECHANISMS,
    AVAILABLE_GRADIENT_CHECKPOINT_TARGETS,
    AVAILABLE_GRADIENT_CHECKPOINTS,
    AVAILABLE_MOE_METHODS,
    DEFAULT_ATTENTION_MECHANISM,
    DEFAULT_MLA_ATTENTION_MECHANISM,
    DSA_POOL_KERNELS,
    INDEX_SCORING_KERNELS,
    KDA_CHUNK_IMPLS,
    KDA_CHUNK_PRECISIONS,
    EasyDeLBackends,
    EasyDeLGradientCheckPointers,
    EasyDeLPlatforms,
)
from .layer_scan import normalize_layer_scan_options
from .sharding import AxisPolicy, LogicalAxisRules, MeshLike, PipelineStageRankResolver, RuntimeShardingResolver

if tp.TYPE_CHECKING:
    from ejkernel.modules.operations.configs import BaseOperationConfig  # pyright: ignore[reportMissingTypeStubs]

    from easydel.layers import RopeConfig
    from easydel.operations import BaseOperation, OperationMetadata

    from .utils import AttnMaskDetail, ModuleCaches


logger = get_logger(__name__)

DEFAULT_SHARDING_AXIS_DIMS: tuple[int, ...] = (1, 1, -1, 1, 1, 1)
DEFAULT_SHARDING_AXIS_NAMES: tuple[str, ...] = ("pp", "dp", "fsdp", "ep", "tp", "sp")

# Model weight / processor file-name constants retained for direct-import compatibility.
WEIGHTS_NAME = "pytorch_model.bin"
WEIGHTS_INDEX_NAME = "pytorch_model.bin.index.json"
TF2_WEIGHTS_NAME = "tf_model.h5"
TF2_WEIGHTS_INDEX_NAME = "tf_model.h5.index.json"
TF_WEIGHTS_NAME = "model.ckpt"
SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
FEATURE_EXTRACTOR_NAME = "preprocessor_config.json"
IMAGE_PROCESSOR_NAME = FEATURE_EXTRACTOR_NAME
PROCESSOR_NAME = "processor_config.json"
CHAT_TEMPLATE_NAME = "chat_template.json"
GENERATION_CONFIG_NAME = "generation_config.json"
MODEL_CARD_NAME = "modelcard.json"

DEFAULT_MOE_METHOD = "fused_moe"
EXPERT_TP_MODE = False
FSDP_IS_EP_BOUND = True
SP_IS_EP_BOUND = False
RING_EXPERTS = False

_REMOVED_BASE_CONFIG_KEYS = frozenset(
    {
        "hardware_abstraction",
        "pallas_m_block_size",
        "pallas_k_block_size",
        "pallas_n_block_size",
    }
)

# Runtime-only flag set once ``EasyDeLBaseConfig.__init__`` completes; afterwards
# late ``rope_theta`` / ``partial_rotary_factor`` assignments mirror into flat ``rope_parameters``.
_ROPE_FIELDS_SYNCED_ATTR = "_rope_fields_synced"


def is_remote_url(url_or_filename: str) -> bool:
    """Return whether ``url_or_filename`` parses as an ``http://`` or ``https://`` URL."""
    try:
        return urlparse(url_or_filename).scheme in {"http", "https"}
    except Exception:
        return False


def download_url(url: str, cache_dir: str | None = None) -> str:
    """Download ``url`` into a SHA-256 content-addressed cache and return the local path."""
    cache_dir = cache_dir or HF_HUB_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    parsed = urlparse(url)
    filename = os.path.basename(parsed.path) or "download"
    _, ext = os.path.splitext(filename)
    hashed = hashlib.sha256(url.encode("utf-8")).hexdigest()
    cached_path = os.path.join(cache_dir, f"{hashed}{ext}")
    if not os.path.exists(cached_path):
        urllib.request.urlretrieve(url, cached_path)
    return cached_path


def _compute_mpmd_axis(jax_mesh: jax.sharding.Mesh) -> str | None:
    """Return ``"pp"`` only when the resolved mesh has multiple pipeline stages."""
    if "pp" not in getattr(jax_mesh, "axis_names", ()):
        return None
    try:
        return "pp" if int(jax_mesh.shape["pp"]) > 1 else None
    except (KeyError, TypeError):
        return None


def _mesh_shape_ep(mesh, pm, fsdp_is_ep_bound, sp_is_ep_bound):
    """Derive flattened ``((dp, ep, tp), (dp_name, ep_name, tp_name))`` for expert-parallel layouts."""
    dpname, fsdpname, epname, tpname, spname = (
        _resolve_eformer_axis(DP, pm),
        _resolve_eformer_axis(FSDP, pm),
        _resolve_eformer_axis(EP, pm),
        _resolve_eformer_axis(TP, pm),
        _resolve_eformer_axis(SP, pm),
    )

    axis_sizes = mesh.shape
    assigned_axes: dict[str, str] = {}
    size_by_group = {"dp": 1, "ep": 1, "tp": 1}

    def assign_axis(axis_name: str | None, group: str) -> None:
        if axis_name is None or axis_name in assigned_axes:
            return
        assigned_axes[axis_name] = group
        size_by_group[group] *= axis_sizes.get(axis_name, 1)

    assign_axis(tpname, "tp")
    assign_axis(epname, "ep")
    assign_axis(dpname, "dp")
    assign_axis(fsdpname, "ep" if fsdp_is_ep_bound else "dp")
    assign_axis(spname, "ep" if sp_is_ep_bound else "dp")

    return (size_by_group["dp"], size_by_group["ep"], size_by_group["tp"]), (dpname, epname, tpname)


def _resolve_eformer_axis(axis: str | list[str], manager: RuntimeShardingResolver):
    """Resolve logical axis name(s) to concrete mesh axis names for training."""
    was_list = isinstance(axis, (list, tuple))
    out = manager.paxis.resolve_axis(axes=axis if was_list else [axis], mode=MODE_TRAIN)
    return out if was_list else out[0]


def extract_commit_hash(resolved_file: str | None, commit_hash: str | None) -> str | None:
    """Extract a 40-char git commit hash from a HuggingFace Hub snapshot path."""
    if resolved_file is None or commit_hash is not None:
        return commit_hash
    resolved_file = str(ePath(resolved_file).as_posix())
    search = re.search(r"snapshots/([^/]+)/", resolved_file)
    if search is None:
        return None
    candidate = search.groups()[0]
    return candidate if REGEX_COMMIT_HASH.match(candidate) else None


def set_attrs_smartly(self, attr_name: str, default: tp.Any, new_attr: tp.Any):
    """Initialize ``attr_name`` to ``default`` if absent, and overwrite when ``new_attr`` is not ``NOT_GIVEN``."""
    if not hasattr(self, attr_name):
        setattr(self, attr_name, default)
    if new_attr is not NOT_GIVEN:
        setattr(self, attr_name, new_attr)


def _positive_int_or_none(name: str, value: tp.Any) -> int | None:
    """Validate an optional positive integer field (``None`` passes through)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int when provided, got {type(value).__name__}: {value!r}")
    if int(value) <= 0:
        raise ValueError(f"`{name}` must be positive when provided.")
    return int(value)


def _non_negative_int_or_none(name: str, value: tp.Any) -> int | None:
    """Validate an optional non-negative integer field (``None`` passes through)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int when provided, got {type(value).__name__}: {value!r}")
    if int(value) < 0:
        raise ValueError(f"`{name}` must be non-negative when provided.")
    return int(value)


def _one_of(name: str, value: tp.Any, choices: tuple[str, ...]) -> str:
    """Validate a string field against ``choices``."""
    if value not in choices:
        raise ValueError(f"`{name}` must be one of {choices}, got {value!r}.")
    return value


def _optional_one_of(name: str, value: tp.Any, choices: tuple[str, ...]) -> str | None:
    """Validate an optional string field against ``choices`` (``None`` = automatic)."""
    return None if value is None else _one_of(name, value, choices)


def _positive_int(name: str, value: tp.Any) -> int:
    """Validate a required positive integer field."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int, got {type(value).__name__}: {value!r}")
    if int(value) <= 0:
        raise ValueError(f"`{name}` must be positive, got {value!r}.")
    return int(value)


def _optional_bool(name: str, value: tp.Any) -> bool | None:
    """Validate a tri-state boolean field (``None`` = automatic)."""
    if value is None:
        return None
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"`{name}` must be True, False or None, got {type(value).__name__}: {value!r}")
    return bool(value)


def _to_bool(_name: str, value: tp.Any) -> bool:
    return bool(value)


def _to_int(_name: str, value: tp.Any) -> int:
    return int(value)


def _to_float(_name: str, value: tp.Any) -> float:
    return float(value)


def _to_str(_name: str, value: tp.Any) -> str:
    return str(value)


def _int_or_none(_name: str, value: tp.Any) -> int | None:
    return None if value is None else int(value)


def _str_list_or_none(_name: str, value: tp.Any) -> list[str] | None:
    return [str(t) for t in value] if value is not None else None


def _float_list_or_none(_name: str, value: tp.Any) -> list[float] | None:
    return [float(v) for v in value] if value is not None else None


def _choices(allowed: tuple[str, ...], *, optional: bool = False) -> tp.Callable[[str, tp.Any], tp.Any]:
    return (lambda n, v: _optional_one_of(n, v, allowed)) if optional else (lambda n, v: _one_of(n, v, allowed))


#: Settings whose default is ``None`` (decided at read time), mapped to their historical fixed default.
_AUTOMATIC_SETTINGS: dict[str, bool | str] = {
    "moe_defer_tp_reduce": False,
    "gather_shared_projection_input": False,
    "kda_serving_ep_split": False,
    "dsa_serving_ep_split": False,
    "moe_row_gather_kernel": False,
    "kda_chunk_impl": "scan",
    "index_scoring_kernel": "xla",
    "dsa_pool_kernel": "bitmap",
    "hc_use_fused_coefficients": False,
}

#: Settings whose default changed from an earlier release: ``field -> (old_default, new_default)``.
_LEGACY_SAVED_DEFAULTS: dict[str, tuple[bool | str, bool | str]] = {
    "sp_is_ep_bound": (True, SP_IS_EP_BOUND),
}

_PIPELINE_STAGE_LAYOUTS: tuple[str, ...] = ("contiguous", "interleaved", "loop")


@auto_pytree
class EasyMethod:
    """Constants for EasyDeL execution modes (``train``, ``serve``, ``eval``, ``convert``)."""

    TRAIN: str = "train"
    SERVE: str = "serve"
    EVAL: str = "serve"
    CONVERT: str = "convert"


@dataclasses.dataclass(frozen=True, slots=True)
class _FieldSpec:
    """Single-source specification for an :class:`EasyDeLBaseConfig` field."""

    name: str
    default: tp.Any
    coerce: tp.Callable[[str, tp.Any], tp.Any] | None = None
    add_default: tp.Any = NOT_GIVEN
    is_loop: bool = False
    hide_in_repr: bool = True
    special: bool = False  # Handled by custom coupled/lazy logic in __init__ / add_basic_configurations.


_BASE_CONFIG_FIELDS: tuple[_FieldSpec, ...] = (
    # Sharding & tiling
    _FieldSpec("sharding_axis_dims", DEFAULT_SHARDING_AXIS_DIMS),
    _FieldSpec("sharding_dcn_axis_dims", None),
    _FieldSpec("sharding_axis_names", DEFAULT_SHARDING_AXIS_NAMES),
    _FieldSpec("attn_mechanism", DEFAULT_ATTENTION_MECHANISM, add_default="vanilla"),
    _FieldSpec("decode_attn_mechanism", None),
    _FieldSpec("mla_attn_mechanism", DEFAULT_MLA_ATTENTION_MECHANISM, add_default="auto"),
    _FieldSpec("mla_attn_dtype", None),
    _FieldSpec("mla_attn_softmax_dtype", None),
    _FieldSpec("blocksize_k", 512),
    _FieldSpec("blocksize_q", 512),
    _FieldSpec("blocksize_b", 1),
    _FieldSpec("moe_tiling_size_batch", 4),
    _FieldSpec("moe_tiling_size_seqlen", 128),
    _FieldSpec("moe_tiling_size_dim", 128),
    _FieldSpec("axis_policy", None, special=True),
    _FieldSpec("partition_axis", None, special=True),
    _FieldSpec("use_sharded_kv_caching", False),
    _FieldSpec("use_sharding_constraint", False),
    _FieldSpec("backend", None, add_default=None, special=True),
    _FieldSpec("platform", None, add_default="jax", special=True),
    _FieldSpec("easy_method", EasyMethod.TRAIN),
    _FieldSpec("bits", None),
    # Scanning, fusion, & pipeline parallelism
    _FieldSpec("scan_ring_attention", True),
    _FieldSpec("scan_attention_layers", False),
    _FieldSpec("scan_layers", False),
    _FieldSpec("use_fused_mlp", True, hide_in_repr=False),
    _FieldSpec("collective_matmul_impl", "auto", hide_in_repr=False),
    _FieldSpec("pipeline_stage_regions", False),
    _FieldSpec("pipeline_virtual_stages", 1),
    _FieldSpec("pipeline_stage_layout", "loop", coerce=_choices(_PIPELINE_STAGE_LAYOUTS)),
    _FieldSpec("pipeline_terminal_stage_layer_reserve", 0, coerce=lambda _n, v: max(0, int(v or 0))),
    _FieldSpec("use_scan_mlp", False),
    _FieldSpec("scan_mlp_chunk_size", 1024),
    _FieldSpec("sequence_axis_name", "sp"),
    _FieldSpec("gradient_checkpointing", EasyDeLGradientCheckPointers.NONE),
    _FieldSpec("gradient_checkpointing_targets", None),
    _FieldSpec("precompute_masks", True),
    _FieldSpec("lmhead_chunksize", None, coerce=_positive_int_or_none, hide_in_repr=False),
    # Quantization & attention dtypes
    _FieldSpec("kv_cache_quantization_config", None),
    _FieldSpec("quantization_config", None),
    _FieldSpec("use_qmm_best_config", False, coerce=_to_bool),
    _FieldSpec("qmm_platform_override", None),
    _FieldSpec("qmm_tpu_path_override", None),
    _FieldSpec("kv_cache_sharding_sequence_axis_name", "sp"),
    _FieldSpec("flash_attention_backward_pass_impl", "triton"),
    _FieldSpec("attn_dtype", jnp.bfloat16),
    _FieldSpec("kvdtype", None, add_default=jnp.bfloat16, special=True),
    _FieldSpec("attn_softmax_dtype", jnp.float32),
    _FieldSpec("fcm_max_ratio", 0.0),
    _FieldSpec("fcm_min_ratio", 0.0),
    # MoE kernel & sharding controls
    _FieldSpec("moe_method", DEFAULT_MOE_METHOD),
    _FieldSpec("moe_force_xla_gmm", False),
    _FieldSpec("use_expert_tensor_mode", EXPERT_TP_MODE),
    _FieldSpec("use_ring_of_experts", RING_EXPERTS),
    _FieldSpec("fsdp_is_ep_bound", FSDP_IS_EP_BOUND),
    _FieldSpec("sp_is_ep_bound", SP_IS_EP_BOUND),
    _FieldSpec("moe_chunk_size", None, coerce=_non_negative_int_or_none, hide_in_repr=False),
    _FieldSpec("moe_defer_tp_reduce", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("moe_row_gather_kernel", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("moe_local_expert_ffn", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_shared_expert_fused_kernel", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_prefill_bf16_ep_reduce", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_decode_matmul_combine", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_decode_fused_segment_kernel", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_local_ffn_window_rows", None, coerce=_positive_int_or_none, hide_in_repr=False),
    _FieldSpec("moe_fsdp_shard_expert_weights", False, hide_in_repr=False),
    _FieldSpec("moe_ep_carries_batch", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("moe_batch_axes_follow_resolver", False, coerce=_to_bool, hide_in_repr=False),
    # KDA / DSA / mHC / scan / operation overrides
    _FieldSpec("gather_shared_projection_input", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("kda_chunk_impl", None, coerce=_choices(KDA_CHUNK_IMPLS, optional=True), hide_in_repr=False),
    _FieldSpec("kda_chunk_precision", "highest", coerce=_choices(KDA_CHUNK_PRECISIONS), hide_in_repr=False),
    _FieldSpec("kda_serving_ep_split", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("kda_replicate_gate_low_rank", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("kda_fused_decode_kernel", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("hc_prefill_fused_kernels", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("decode_allreduce_bf16_wire", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("index_scoring_kernel", None, coerce=_choices(INDEX_SCORING_KERNELS, optional=True), hide_in_repr=False),
    _FieldSpec("dsa_sparse_training", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("dsa_pool_training", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("dsa_pool_query_chunk", 2048, coerce=_positive_int, hide_in_repr=False),
    _FieldSpec("dsa_pool_kernel", None, coerce=_choices(DSA_POOL_KERNELS, optional=True), hide_in_repr=False),
    _FieldSpec("dsa_serving_ep_split", None, coerce=_optional_bool, hide_in_repr=False),
    _FieldSpec("dsa_serving_ep_balance", False, coerce=_to_bool, hide_in_repr=False),
    _FieldSpec("layer_scan_options", None, hide_in_repr=False),
    _FieldSpec("operation_configs", None, special=True),
    # Loop Transformer controls
    _FieldSpec("loop_mode", "shared", coerce=lambda _n, v: str(v or "shared"), is_loop=True),
    _FieldSpec("loop_start_layer", None, is_loop=True),
    _FieldSpec("loop_end_layer", None, is_loop=True),
    _FieldSpec("loop_insert_layer", None, coerce=_int_or_none, is_loop=True),
    _FieldSpec("loop_core_num_layers", None, coerce=_int_or_none, is_loop=True),
    _FieldSpec("loop_source_start_layer", None, coerce=_int_or_none, is_loop=True),
    _FieldSpec("loop_core_layer_types", None, coerce=_str_list_or_none, is_loop=True),
    _FieldSpec("num_loop_iterations", 1, coerce=lambda _n, v: 1 if v is None else int(v), is_loop=True),
    _FieldSpec("loop_gate_type", "scalar", coerce=_to_str, is_loop=True),
    _FieldSpec("loop_gate_init_biases", None, coerce=_float_list_or_none, is_loop=True),
    _FieldSpec("loop_use_iteration_embedding", False, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_gate_stochastic_rounding", False, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_kv_cache_mode", "separate", coerce=_to_str, is_loop=True),
    _FieldSpec("loop_kv_sliding_window", 128, coerce=_to_int, is_loop=True),
    _FieldSpec("loop_kv_overlap", True, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_zero_init_residual_proj", True, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_stop_gradient_prelude", False, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_freeze_base_trunk", False, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_bypass_core", False, coerce=_to_bool, is_loop=True),
    _FieldSpec("loop_reentry_mode", "none", coerce=lambda _n, v: str(v or "none"), is_loop=True),
    _FieldSpec("loop_reentry_init_bias", 0.0, coerce=_to_float, is_loop=True),
    _FieldSpec("loop_aux_step_loss_weight", 0.0, coerce=_to_float, is_loop=True),
)

_LOOP_CONFIG_KEYS: frozenset[str] = frozenset(spec.name for spec in _BASE_CONFIG_FIELDS if spec.is_loop)
_NON_LOOP_BASE_SPECS: tuple[_FieldSpec, ...] = tuple(spec for spec in _BASE_CONFIG_FIELDS if not spec.is_loop)
_LOOP_BASE_SPECS: tuple[_FieldSpec, ...] = tuple(spec for spec in _BASE_CONFIG_FIELDS if spec.is_loop)
_NON_LOOP_BASE_FIELD_NAMES: tuple[str, ...] = tuple(spec.name for spec in _NON_LOOP_BASE_SPECS)

_HF_HIDDEN_REPR_ATTRS: frozenset[str] = frozenset(
    {
        "pretraining_tp",
        "return_dict",
        "output_hidden_states",
        "torchscript",
        "dtype",
        "task_specific_params",
        "problem_type",
        "tokenizer_class",
        "prefix",
        "bos_token_id",
        "pad_token_id",
        "eos_token_id",
        "sep_token_id",
        "decoder_start_token_id",
        "max_length",
        "min_length",
        "do_sample",
        "early_stopping",
        "num_beams",
        "temperature",
        "top_k",
        "top_p",
        "typical_p",
        "repetition_penalty",
        "length_penalty",
        "no_repeat_ngram_size",
        "encoder_no_repeat_ngram_size",
        "bad_words_ids",
        "num_return_sequences",
        "output_scores",
        "return_dict_in_generate",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "remove_invalid_values",
        "exponential_decay_length_penalty",
        "suppress_tokens",
        "begin_suppress_tokens",
        "num_beam_groups",
        "diversity_penalty",
        "transformers_version",
        "add_cross_attention",
        "tie_encoder_decoder",
        "architectures",
        "finetuning_task",
        "id2label",
        "label2id",
        "chunk_size_feed_forward",
        "is_encoder_decoder",
        "is_decoder",
        "cross_attention_hidden_size",
        "tie_word_embeddings",
        "output_attentions",
        "pruned_heads",
        "tf_legacy_loss",
        "use_bfloat16",
    }
)


_INIT_PARAM_NAMES: tuple[str, ...] = tuple(spec.name for spec in _BASE_CONFIG_FIELDS)
_ADD_BASIC_EXCLUDED: frozenset[str] = frozenset({"lmhead_chunksize", "fcm_max_ratio", "fcm_min_ratio"})


# Preserve exact historical parameter ordering on add_basic_configurations.
def _build_add_basic_param_names() -> tuple[str, ...]:
    names = [
        *(n for n in _INIT_PARAM_NAMES[:31] if n != "use_sharding_constraint"),
        "use_sharding_constraint",
        *(n for n in _INIT_PARAM_NAMES[31:] if n not in _ADD_BASIC_EXCLUDED),
    ]
    i, j = names.index("use_expert_tensor_mode"), names.index("use_ring_of_experts")
    names[i], names[j] = names[j], names[i]
    return tuple(names)


_ADD_BASIC_PARAM_NAMES: tuple[str, ...] = _build_add_basic_param_names()
_FIELD_SPEC_BY_NAME: dict[str, _FieldSpec] = {spec.name: spec for spec in _BASE_CONFIG_FIELDS}


def _build_base_signature(names: tuple[str, ...], *, use_not_given: bool) -> inspect.Signature:
    """Build an ``inspect.Signature`` from ``_BASE_CONFIG_FIELDS`` preserving exact names/defaults."""
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for name in names:
        default = NOT_GIVEN if use_not_given else _FIELD_SPEC_BY_NAME[name].default
        params.append(inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=default))
    params.append(inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def _extract_bound_fields(
    names: tuple[str, ...],
    args: tuple[tp.Any, ...],
    kwargs: dict[str, tp.Any],
    *,
    use_not_given: bool,
    method_name: str,
) -> dict[str, tp.Any]:
    """Bind positional and keyword base-config arguments without ``inspect.Signature.bind`` overhead."""
    if len(args) > len(names):
        raise TypeError(f"{method_name}() takes at most {len(names)} positional arguments ({len(args)} given)")
    bound: dict[str, tp.Any] = {}
    for name, val in zip(names, args, strict=False):
        if name in kwargs:
            raise TypeError(f"{method_name}() got multiple values for argument {name!r}")
        bound[name] = val
    for name in names[len(args) :]:
        if name in kwargs:
            bound[name] = kwargs.pop(name)
        else:
            bound[name] = NOT_GIVEN if use_not_given else _FIELD_SPEC_BY_NAME[name].default
    return bound


warnings.filterwarnings(
    "ignore",
    message="Passing `gradient_checkpointing` to a config initialization is deprecated",
)
warnings.filterwarnings("ignore", message="You are using a model of type")
warnings.filterwarnings("ignore", message="Some donated buffers were not usable:")


class EasyDeLBaseConfigDict(tp.TypedDict, total=False):
    """Typed dictionary mirror of :class:`EasyDeLBaseConfig` constructor overrides.

    All keys are ``NotRequired`` so callers (such as ``config_kwargs`` or
    :meth:`eLargeModel.update_module`) can specify only the fields they want to override.
    """

    sharding_axis_dims: NotRequired[collections.abc.Sequence[int]]
    sharding_dcn_axis_dims: NotRequired[collections.abc.Sequence[int] | None]
    sharding_axis_names: NotRequired[collections.abc.Sequence[str]]
    attn_mechanism: NotRequired[AVAILABLE_ATTENTION_MECHANISMS]
    decode_attn_mechanism: NotRequired[AVAILABLE_ATTENTION_MECHANISMS]
    mla_attn_mechanism: NotRequired[AVAILABLE_ATTENTION_MECHANISMS]
    mla_attn_dtype: NotRequired[jnp.dtype | str | None]
    mla_attn_softmax_dtype: NotRequired[jnp.dtype | str | None]
    blocksize_k: NotRequired[int]
    blocksize_q: NotRequired[int]
    blocksize_b: NotRequired[int]
    moe_tiling_size_batch: NotRequired[int]
    moe_tiling_size_seqlen: NotRequired[int]
    moe_tiling_size_dim: NotRequired[int]
    partition_axis: NotRequired[PartitionAxis]
    axis_policy: NotRequired[AxisPolicy]
    use_sharded_kv_caching: NotRequired[bool]
    use_sharding_constraint: NotRequired[bool]
    backend: NotRequired[EasyDeLBackends | str | None]
    platform: NotRequired[EasyDeLPlatforms | str | None]
    easy_method: NotRequired[tp.Literal["train", "serve", "convert"]]
    bits: NotRequired[int | None]
    scan_ring_attention: NotRequired[bool]
    scan_attention_layers: NotRequired[bool]
    scan_layers: NotRequired[bool]
    use_fused_mlp: NotRequired[bool]
    collective_matmul_impl: NotRequired[str]
    pipeline_stage_regions: NotRequired[bool]
    pipeline_virtual_stages: NotRequired[int]
    pipeline_stage_layout: NotRequired[tp.Literal["contiguous", "interleaved", "loop"]]
    pipeline_terminal_stage_layer_reserve: NotRequired[int]
    use_scan_mlp: NotRequired[bool]
    scan_mlp_chunk_size: NotRequired[int]
    sequence_axis_name: NotRequired[str]
    gradient_checkpointing: NotRequired[EasyDeLGradientCheckPointers | str | AVAILABLE_GRADIENT_CHECKPOINTS]
    gradient_checkpointing_targets: NotRequired[list[AVAILABLE_GRADIENT_CHECKPOINT_TARGETS] | None]
    kv_cache_quantization_config: NotRequired[QuantizationConfig | None]
    kv_cache_sharding_sequence_axis_name: NotRequired[str | tuple[str, ...]]
    use_qmm_best_config: NotRequired[bool]
    qmm_platform_override: NotRequired[str | None]
    qmm_tpu_path_override: NotRequired[str | None]
    flash_attention_backward_pass_impl: NotRequired[tp.Literal["triton", "xla"]]
    attn_dtype: NotRequired[jnp.dtype]
    kvdtype: NotRequired[jnp.dtype]
    attn_softmax_dtype: NotRequired[jnp.dtype]
    fcm_max_ratio: NotRequired[float]
    fcm_min_ratio: NotRequired[float]
    use_expert_tensor_mode: NotRequired[bool]
    moe_method: NotRequired[AVAILABLE_MOE_METHODS]
    moe_force_xla_gmm: NotRequired[bool]
    use_ring_of_experts: NotRequired[bool]
    fsdp_is_ep_bound: NotRequired[bool]
    sp_is_ep_bound: NotRequired[bool]
    moe_chunk_size: NotRequired[int | None]
    moe_defer_tp_reduce: NotRequired[bool | None]
    moe_row_gather_kernel: NotRequired[bool | None]
    moe_shared_expert_fused_kernel: NotRequired[bool]
    moe_prefill_bf16_ep_reduce: NotRequired[bool]
    moe_decode_matmul_combine: NotRequired[bool]
    moe_decode_fused_segment_kernel: NotRequired[bool]
    moe_local_expert_ffn: NotRequired[bool]
    moe_local_ffn_window_rows: NotRequired[int | None]
    moe_fsdp_shard_expert_weights: NotRequired[bool]
    moe_ep_carries_batch: NotRequired[bool]
    moe_batch_axes_follow_resolver: NotRequired[bool]
    gather_shared_projection_input: NotRequired[bool | None]
    kda_chunk_impl: NotRequired[str | None]
    kda_chunk_precision: NotRequired[str]
    kda_serving_ep_split: NotRequired[bool | None]
    kda_replicate_gate_low_rank: NotRequired[bool]
    kda_fused_decode_kernel: NotRequired[bool]
    hc_prefill_fused_kernels: NotRequired[bool]
    decode_allreduce_bf16_wire: NotRequired[bool]
    index_scoring_kernel: NotRequired[str | None]
    dsa_sparse_training: NotRequired[bool | None]
    dsa_pool_training: NotRequired[bool]
    dsa_pool_query_chunk: NotRequired[int]
    dsa_pool_kernel: NotRequired[str | None]
    dsa_serving_ep_split: NotRequired[bool | None]
    dsa_serving_ep_balance: NotRequired[bool]
    layer_scan_options: NotRequired[dict[str, tp.Any] | None]
    quantization_config: NotRequired[QuantizationConfig | None]
    operation_configs: NotRequired[dict[str, BaseOperationConfig] | None]
    mask_max_position_embeddings: NotRequired[int]
    freq_max_position_embeddings: NotRequired[int]
    precompute_masks: NotRequired[bool]
    lmhead_chunksize: NotRequired[int | None]
    loop_mode: NotRequired[tp.Literal["shared", "expanded"]]
    loop_start_layer: NotRequired[int | None]
    loop_end_layer: NotRequired[int | None]
    loop_insert_layer: NotRequired[int | None]
    loop_core_num_layers: NotRequired[int | None]
    loop_source_start_layer: NotRequired[int | None]
    loop_core_layer_types: NotRequired[list[str] | None]
    num_loop_iterations: NotRequired[int]
    loop_gate_type: NotRequired[str]
    loop_gate_init_biases: NotRequired[list[float] | tuple[float, ...] | None]
    loop_use_iteration_embedding: NotRequired[bool]
    loop_gate_stochastic_rounding: NotRequired[bool]
    loop_kv_cache_mode: NotRequired[str]
    loop_kv_sliding_window: NotRequired[int]
    loop_kv_overlap: NotRequired[bool]
    loop_zero_init_residual_proj: NotRequired[bool]
    loop_stop_gradient_prelude: NotRequired[bool]
    loop_freeze_base_trunk: NotRequired[bool]
    loop_bypass_core: NotRequired[bool]
    loop_reentry_mode: NotRequired[tp.Literal["none", "gated"]]
    loop_reentry_init_bias: NotRequired[float]
    loop_aux_step_loss_weight: NotRequired[float]


def _default_backend_name() -> str:
    """Resolve JAX's default platform name without initializing an idle accelerator backend."""
    import glob

    from jax._src import xla_bridge

    if xla_bridge.backends_are_initialized():
        return jax.default_backend()
    platforms = [p.strip() for p in str(jax.config.jax_platforms or "").split(",") if p.strip()]
    if platforms:
        return {"cuda": "gpu", "rocm": "gpu"}.get(platforms[0], platforms[0])
    if glob.glob("/dev/vfio/[0-9]*") or glob.glob("/dev/accel*"):
        return "tpu"
    return jax.default_backend()


def _transform_dict_tree(
    config_dict: dict[str, tp.Any],
    leaf_fn: tp.Callable[[dict[str, tp.Any]], dict[str, tp.Any] | None],
) -> dict[str, tp.Any]:
    """Copy-on-write bottom-up transformation over nested config dictionaries."""
    updated: dict[str, tp.Any] | None = None
    for key, value in config_dict.items():
        if isinstance(value, dict):
            nested = _transform_dict_tree(value, leaf_fn)
            if nested is not value:
                if updated is None:
                    updated = dict(config_dict)
                updated[key] = nested
    current = config_dict if updated is None else updated
    patch = leaf_fn(current)
    if patch:
        if updated is None:
            updated = dict(config_dict)
        updated.update(patch)
    return config_dict if updated is None else updated


class EasyDeLBaseConfig(PretrainedConfig):
    """Base configuration shared across all EasyDeL models.

    Extends ``transformers.PretrainedConfig`` with distributed mesh/sharding metadata,
    attention/MoE/KDA/DSA kernel selectors, quantization, gradient checkpointing,
    loop-transformer configuration, and HF v5 RoPE compatibility.
    """

    # C-level slot outside ``__dict__`` so the weakref runtime operation cache
    # ties lifetimes to this config without mutating ``__dict__`` or ``hash_fn``.
    __slots__ = ("_runtime_op_cache",)

    _show_private_attrs: bool = False
    _hidden_mesh: spx.SpxMesh | None = None
    _hidden_explicit_mesh: spx.SpxMesh | None = None
    _hidden_manual_mesh: spx.SpxMesh | None = None

    _hf_compat_defaults: tp.ClassVar[dict[str, tp.Any]] = {
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "sep_token_id": None,
        "decoder_start_token_id": None,
        "add_cross_attention": False,
        "tie_encoder_decoder": False,
        "is_decoder": False,
        "tie_word_embeddings": True,
        "cross_attention_hidden_size": None,
        "_output_attentions": False,
        "_attn_implementation_internal": None,
        "_experts_implementation_internal": None,
    }

    # Families whose HF config stores RoPE parameters per layer type set this to True.
    per_layer_rope_parameters: tp.ClassVar[bool] = False

    _rope_relevant_keys: tp.ClassVar[set[str]] = {
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "partial_rotary_factor",
        "layer_types",
    }

    _mesh_cache_names: tp.ClassVar[tuple[str, ...]] = (
        "_hidden_mesh",
        "_hidden_explicit_mesh",
        "_hidden_manual_mesh",
    )
    _mesh_input_keys: tp.ClassVar[frozenset[str]] = frozenset(
        {
            "sharding_axis_dims",
            "sharding_axis_names",
            "sharding_dcn_axis_dims",
            "backend",
            "should_sort_granules_by_key",
            "allow_split_physical_axes",
        }
    )
    _op_cache_input_keys: tp.ClassVar[frozenset[str]] = _mesh_input_keys | frozenset(
        {
            "operation_configs",
            "platform",
            "backend",
            "attn_dtype",
            "attn_softmax_dtype",
            "partition_axis",
            "axis_policy",
            "sequence_axis_name",
            "_hidden_mesh",
        }
    )

    _hidden_repr_attrs: tp.ClassVar[set[str]] = {
        spec.name for spec in _BASE_CONFIG_FIELDS if spec.hide_in_repr and not spec.is_loop
    } | set(_HF_HIDDEN_REPR_ATTRS)

    def _invalidate_operation_cache(self) -> None:
        """Invalidate this config's runtime operation cache if loaded."""
        runtime_mod = sys.modules.get("easydel.operations.runtime")
        if runtime_mod is not None:
            runtime_mod.invalidate_operation_cache(self)

    def __setattr__(self, key, value):
        """Set an attribute while maintaining mesh/op cache invalidation, MoE aliases, and HF v5 RoPE sync."""
        if key in self._mesh_input_keys and key in self.__dict__ and self.__dict__[key] != value:
            for cache_name in self._mesh_cache_names:
                if self.__dict__.get(f"{cache_name}_auto_created", False):
                    object.__setattr__(self, cache_name, None)
        if key == "_hidden_mesh":
            should_invalidate_op_cache = self.__dict__.get("_hidden_mesh") is not value
        elif key in self._op_cache_input_keys and key in self.__dict__:
            try:
                should_invalidate_op_cache = bool(self.__dict__[key] != value)
            except Exception:
                should_invalidate_op_cache = self.__dict__[key] is not value
        else:
            should_invalidate_op_cache = False

        raw_rope_parameters = None
        if key in {"rope_scaling", "rope_parameters"} and isinstance(value, dict):
            raw_rope_parameters = value
            value = self._normalize_rope_assignment(value)
        super().__setattr__(key, value)
        if should_invalidate_op_cache:
            self._invalidate_operation_cache()
        if key in {"n_routed_experts", "num_experts"}:
            super().__setattr__("num_local_experts", value)
        if self.__dict__.get(_ROPE_FIELDS_SYNCED_ATTR, False):
            if key in {"rope_theta", "partial_rotary_factor"} and value is not None:
                rope_parameters = self.__dict__.get("rope_parameters")
                if self._is_flat_rope_parameters(rope_parameters) and rope_parameters.get(key) != value:
                    super().__setattr__("rope_parameters", {**rope_parameters, key: value})
            elif raw_rope_parameters is not None:
                self._sync_rope_fields_from_parameters(raw_rope_parameters)
        if key in self._rope_relevant_keys:
            self._backfill_rope_parameters()

    def __init_subclass__(cls, **kwargs):
        """Restore ``__hash__`` on subclasses so configs remain static-hashable under JAX JIT."""
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__hash__") is None:
            cls.__hash__ = hash_fn

    @staticmethod
    def _is_flat_rope_parameters(rope_parameters: tp.Any) -> bool:
        """Return whether ``rope_parameters`` is a single flat RoPE dict (not keyed by layer type)."""
        return (
            isinstance(rope_parameters, dict)
            and bool(rope_parameters)
            and not any(isinstance(value, dict) for value in rope_parameters.values())
        )

    def _sync_rope_fields_from_parameters(self, rope_parameters: tp.Any) -> None:
        """Mirror ``rope_theta`` and declared ``partial_rotary_factor`` from a flat ``rope_parameters`` dict."""
        if not self._is_flat_rope_parameters(rope_parameters):
            return
        rope_theta = rope_parameters.get("rope_theta")
        if rope_theta is not None and getattr(self, "rope_theta", None) != rope_theta:
            super().__setattr__("rope_theta", rope_theta)
        partial_rotary_factor = rope_parameters.get("partial_rotary_factor")
        if (
            partial_rotary_factor is not None
            and hasattr(self, "partial_rotary_factor")
            and self.partial_rotary_factor != partial_rotary_factor
        ):
            super().__setattr__("partial_rotary_factor", partial_rotary_factor)

    @classmethod
    def from_dict(cls, config_dict: dict[str, tp.Any], **kwargs):
        """Instantiate a config, unpinning legacy/automatic saved defaults and syncing HF v5 RoPE fields."""
        if isinstance(config_dict, dict):
            legacy_skip_keys = frozenset(
                key
                for key, (old_default, _) in _LEGACY_SAVED_DEFAULTS.items()
                if key in kwargs
                and (
                    isinstance(kwargs[key], (bool, np.bool_)) and bool(kwargs[key]) == old_default
                    if isinstance(old_default, bool)
                    else kwargs[key] == old_default
                )
            )
            config_dict = cls._unpin_saved_legacy_defaults(
                cls._unpin_saved_automatic_settings(cls._unpin_saved_mla_dtypes(config_dict)),
                skip_keys=legacy_skip_keys,
            )
        rope_parameters = config_dict.get("rope_parameters") if isinstance(config_dict, dict) else None
        if cls._is_flat_rope_parameters(rope_parameters):
            config_dict = dict(config_dict)
            rope_parameters = dict(rope_parameters)
            init_parameters = inspect.signature(cls.__init__).parameters
            easydel_saved = any(key in config_dict for key in ("attn_mechanism", "sharding_axis_dims"))
            for key in ("rope_theta", "partial_rotary_factor"):
                if rope_parameters.get(key) is None:
                    continue
                if easydel_saved and config_dict.get(key) is not None:
                    rope_parameters[key] = config_dict[key]
                elif key == "rope_theta" or key in init_parameters or key in config_dict:
                    config_dict[key] = rope_parameters[key]
            config_dict["rope_parameters"] = rope_parameters
        return super().from_dict(config_dict, **kwargs)

    @staticmethod
    def _normalize_rope_parameters_dict(
        rope_parameters: dict[str, tp.Any],
        *,
        rope_theta: float | int | None = None,
    ) -> dict[str, tp.Any]:
        """Normalize a single flat RoPE dict to carry both ``type``/``rope_type`` and ``rope_theta``."""
        normalized = dict(rope_parameters)
        if "type" in normalized and "rope_type" not in normalized:
            normalized["rope_type"] = normalized["type"]
        normalized.setdefault("rope_type", "default")
        normalized.setdefault("type", normalized["rope_type"])
        if rope_theta is not None:
            normalized.setdefault("rope_theta", rope_theta)
        return normalized

    def _normalize_rope_assignment(self, rope_parameters: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Normalize a flat or per-layer-type ``rope_parameters``/``rope_scaling`` dict."""
        rope_theta = getattr(self, "rope_theta", None)
        partial_rotary_factor = getattr(self, "partial_rotary_factor", None)
        layer_types = getattr(self, "layer_types", None)

        layer_types_set = set(layer_types) if isinstance(layer_types, (list, tuple, set)) else None
        if layer_types_set and set(rope_parameters.keys()).issubset(layer_types_set):
            return {
                key: self._normalize_rope_parameters_dict(
                    value if isinstance(value, dict) else {},
                    rope_theta=rope_theta,
                )
                for key, value in rope_parameters.items()
            }

        normalized = self._normalize_rope_parameters_dict(rope_parameters, rope_theta=rope_theta)
        if partial_rotary_factor is not None:
            normalized.setdefault("partial_rotary_factor", partial_rotary_factor)
        return self._apply_default_rope_type(normalized)

    def _apply_default_rope_type(self, rope_parameters: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Rewrite a flat ``rope_type="default"`` dict to ``cls.default_rope_type`` when declared."""
        default_rope_type = getattr(type(self), "default_rope_type", "default")
        if default_rope_type == "default" or not isinstance(rope_parameters, dict):
            return rope_parameters
        if rope_parameters and not self._is_flat_rope_parameters(rope_parameters):
            return rope_parameters
        updated = dict(rope_parameters)
        if updated.get("rope_type", "default") == "default":
            updated["rope_type"] = default_rope_type
            updated["type"] = default_rope_type
        if updated.get("rope_theta") is None:
            updated["rope_theta"] = getattr(self, "rope_theta", None) or self.default_theta
        return updated

    def _backfill_rope_parameters(self) -> None:
        """Keep ``self.rope_parameters`` normalized in HF v5 layout after RoPE-relevant mutations."""
        rope_theta = getattr(self, "rope_theta", None)
        partial_rotary_factor = getattr(self, "partial_rotary_factor", None)
        layer_types = getattr(self, "layer_types", None)
        unique_layer_types = list(dict.fromkeys(layer_types)) if isinstance(layer_types, (list, tuple)) else None
        multi_layer_rope = bool(getattr(type(self), "per_layer_rope_parameters", False)) and bool(unique_layer_types)

        rope_parameters = getattr(self, "rope_parameters", None) if hasattr(self, "rope_parameters") else None
        if rope_parameters is None and rope_theta is None:
            return
        if rope_parameters is None:
            rope_parameters = {}
        if not isinstance(rope_parameters, dict):
            return

        normalized = self._normalize_rope_assignment(rope_parameters) if rope_parameters else {}
        if not normalized and rope_theta is not None:
            normalized = {"rope_type": "default", "rope_theta": rope_theta}
            if partial_rotary_factor is not None:
                normalized["partial_rotary_factor"] = partial_rotary_factor
            normalized = self._apply_default_rope_type(normalized)

        if (
            multi_layer_rope
            and isinstance(normalized, dict)
            and "rope_type" in normalized
            and unique_layer_types is not None
        ):
            normalized = {layer_type: dict(normalized) for layer_type in unique_layer_types}

        if (
            isinstance(normalized, dict)
            and unique_layer_types is not None
            and set(normalized.keys()).issubset(set(unique_layer_types))
        ):
            for layer_type in unique_layer_types:
                layer_params = normalized.get(layer_type, {})
                layer_params = self._normalize_rope_parameters_dict(
                    layer_params if isinstance(layer_params, dict) else {},
                    rope_theta=rope_theta,
                )
                if partial_rotary_factor is not None:
                    layer_params.setdefault("partial_rotary_factor", partial_rotary_factor)
                normalized[layer_type] = layer_params

        if isinstance(normalized, dict) and "rope_type" in normalized:
            if rope_theta is not None:
                normalized.setdefault("rope_theta", rope_theta)
            if partial_rotary_factor is not None:
                normalized.setdefault("partial_rotary_factor", partial_rotary_factor)

        super().__setattr__("rope_parameters", normalized)

    def _ensure_hf_compat_fields(self, kwargs: dict[str, tp.Any]) -> None:
        """Populate legacy HF-compatible defaults and sync MoE expert-count aliases."""
        for key, default_value in self._hf_compat_defaults.items():
            if key in kwargs:
                setattr(self, key, kwargs[key])
            elif not hasattr(self, key):
                setattr(self, key, default_value)

        if not hasattr(self, "num_local_experts"):
            if hasattr(self, "num_experts"):
                self.num_local_experts = self.num_experts
            elif hasattr(self, "n_routed_experts"):
                self.num_local_experts = self.n_routed_experts

    def _ensure_rope_context_fields(self, kwargs: dict[str, tp.Any]) -> None:
        """Ensure ``max_position_embeddings`` exists before ``PretrainedConfig.__init__`` standardizes RoPE."""
        if hasattr(self, "max_position_embeddings"):
            return
        max_pos = None
        for key in (
            "max_position_embeddings",
            "original_max_position_embeddings",
            "freq_max_position_embeddings",
            "mask_max_position_embeddings",
        ):
            max_pos = kwargs.get(key)
            if max_pos is not None:
                break
        if max_pos is None:
            rope_parameters = kwargs.get("rope_parameters", kwargs.get("rope_scaling"))
            if isinstance(rope_parameters, dict):
                max_pos = rope_parameters.get("original_max_position_embeddings")
        self.max_position_embeddings = max_pos

    def _ensure_rope_parameters(self, kwargs: dict[str, tp.Any]) -> None:
        """Bridge legacy ``rope_scaling``/``rope_theta``/``partial_rotary_factor`` into HF v5 ``rope_parameters``."""
        rope_theta = kwargs.get("rope_theta", getattr(self, "rope_theta", None))
        partial_rotary_factor = kwargs.get("partial_rotary_factor", getattr(self, "partial_rotary_factor", None))

        rope_parameters = kwargs.get("rope_parameters", getattr(self, "rope_parameters", None))
        if rope_parameters is None and "rope_scaling" in kwargs:
            rope_parameters = kwargs["rope_scaling"]
        if rope_parameters is None and hasattr(self, "rope_parameters"):
            rope_parameters = getattr(self, "rope_parameters", None)

        has_rope_signal = (
            rope_parameters is not None
            or "rope_scaling" in kwargs
            or "rope_theta" in kwargs
            or hasattr(self, "rope_theta")
            or partial_rotary_factor is not None
        )
        if not has_rope_signal and getattr(type(self), "default_rope_type", "default") == "default":
            return

        if rope_parameters is None:
            rope_parameters = {}
        if isinstance(rope_parameters, dict):
            rope_parameters = self._normalize_rope_assignment(rope_parameters)
            if rope_theta is not None and "rope_theta" not in rope_parameters and "rope_type" in rope_parameters:
                rope_parameters["rope_theta"] = rope_theta
            if partial_rotary_factor is not None and "rope_type" in rope_parameters:
                rope_parameters.setdefault("partial_rotary_factor", partial_rotary_factor)
        self.rope_parameters = rope_parameters

    def _sync_axis_policy_and_partition_axis(
        self,
        axis_policy: tp.Any,
        partition_axis: tp.Any,
        *,
        smart: bool,
    ) -> None:
        """Normalize and keep ``axis_policy`` and ``partition_axis`` mutually consistent."""
        if smart:
            if axis_policy is NOT_GIVEN:
                set_attrs_smartly(self, "axis_policy", AxisPolicy(), NOT_GIVEN)
            else:
                set_attrs_smartly(self, "axis_policy", AxisPolicy(), AxisPolicy.from_partition_axis(axis_policy))
            if partition_axis is NOT_GIVEN or partition_axis is None:
                partition_axis = self.axis_policy.to_partition_axis()
            set_attrs_smartly(self, "partition_axis", self.axis_policy.to_partition_axis(), partition_axis)
            if isinstance(self.partition_axis, dict):
                self.partition_axis = PartitionAxis(**self.partition_axis)
            self.axis_policy = AxisPolicy.from_partition_axis(self.partition_axis)
            return

        resolved_axis_policy = axis_policy if axis_policy is not None else getattr(self, "axis_policy", None)
        if isinstance(resolved_axis_policy, dict):
            resolved_axis_policy = AxisPolicy.from_dict(resolved_axis_policy)
        if resolved_axis_policy is None:
            resolved_axis_policy = AxisPolicy.from_partition_axis(partition_axis)
        self.axis_policy = getattr(self, "axis_policy", resolved_axis_policy)
        if isinstance(self.axis_policy, dict):
            self.axis_policy = AxisPolicy.from_dict(self.axis_policy)
        if not isinstance(self.axis_policy, AxisPolicy):
            self.axis_policy = AxisPolicy.from_partition_axis(self.axis_policy)

        if partition_axis is None:
            partition_axis = self.axis_policy.to_partition_axis()
        if isinstance(partition_axis, dict):
            partition_axis = PartitionAxis(**partition_axis)
        self.partition_axis = getattr(self, "partition_axis", partition_axis)
        if isinstance(self.partition_axis, dict):
            self.partition_axis = PartitionAxis(**self.partition_axis)
        self.axis_policy = AxisPolicy.from_partition_axis(self.partition_axis)

    def __init__(self, *args: tp.Any, **kwargs: tp.Any):
        """Initialize base EasyDeL config fields while preserving subclass pre-assignments."""
        provided = _extract_bound_fields(
            _INIT_PARAM_NAMES, args, kwargs, use_not_given=False, method_name="EasyDeLBaseConfig.__init__"
        )
        for key in _REMOVED_BASE_CONFIG_KEYS:
            kwargs.pop(key, None)
        kwargs.pop(_ROPE_FIELDS_SYNCED_ATTR, None)

        backend = provided["backend"]
        platform = provided["platform"]
        if backend is not None:
            resolved_backend: str = backend
        else:
            try:
                resolved_backend = _default_backend_name()
            except Exception as err:
                logger.warning(f"Unable to resolve JAX default backend ({err}); falling back to 'cpu' for config init.")
                resolved_backend = "cpu"
        self.backend = getattr(self, "backend", resolved_backend)
        self.platform = getattr(
            self,
            "platform",
            platform if platform is not None else "jax",
        )
        self._sync_axis_policy_and_partition_axis(provided["axis_policy"], provided["partition_axis"], smart=False)

        for spec in _BASE_CONFIG_FIELDS:
            if spec.special:
                continue
            val = getattr(self, spec.name, provided[spec.name])
            if spec.coerce is not None:
                val = spec.coerce(spec.name, val)
            setattr(self, spec.name, val)

        kvdtype = provided["kvdtype"]
        operation_configs = provided["operation_configs"]
        self.kvdtype = getattr(self, "kvdtype", kvdtype if kvdtype is not None else self.attn_dtype)
        self.operation_configs = (
            operation_configs if operation_configs is not None else getattr(self, "operation_configs", None)
        )
        self._coerce_runtime_dtype_fields()
        normalize_layer_scan_options(self.layer_scan_options)
        self._maybe_extend_batch_axis_for_ep()
        self.pretraining_tp = 1

        self._ensure_hf_compat_fields(kwargs)
        self._ensure_rope_context_fields(kwargs)
        self._sync_rope_fields_from_parameters(kwargs.get("rope_parameters"))
        self._ensure_rope_parameters(kwargs)

        if self.kv_cache_quantization_config is not None and self.use_sharded_kv_caching:
            use_sharded_kv_caching = self.use_sharded_kv_caching
            warnings.warn(
                f"`kv_cache_quantization_config={self.kv_cache_quantization_config}` and `{use_sharded_kv_caching=}`"
                " can't be used together at the moment.",
                stacklevel=1,
            )

        self._external_rope_config_kwargs = getattr(self, "_external_rope_config_kwargs", {})
        super().__init__(**kwargs)
        object.__setattr__(self, _ROPE_FIELDS_SYNCED_ATTR, True)
        self.validate_loop_config()

    @staticmethod
    def create_mesh(
        sharding_axis_dims: collections.abc.Sequence[int] = DEFAULT_SHARDING_AXIS_DIMS,
        sharding_axis_names: collections.abc.Sequence[str] = DEFAULT_SHARDING_AXIS_NAMES,
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        process_is_granule: bool = False,
        should_sort_granules_by_key: bool = True,
        allow_split_physical_axes: bool = True,
        backend: str | None = None,
        eformer_craft_mesh: bool | None = None,
        axis_types: (
            collections.abc.Sequence[AxisType | str] | AxisType | str | tp.Literal["auto", "explicit", "manual"] | None
        ) = None,
    ):
        """Create a SpectraX device mesh for distributed execution across ``(pp, dp, fsdp, ep, tp, sp)``."""
        if backend == "":
            backend = None
        if eformer_craft_mesh is None:
            eformer_craft_mesh = check_bool_flag("EFORMER_CREATE_MESH", True)

        axis_dims = tuple(int(v) for v in sharding_axis_dims)
        try:
            available_devices = jax.device_count(backend)
        except Exception:
            available_devices = None

        if available_devices == 1:
            known_product = 1
            for dim in axis_dims:
                if dim != -1:
                    known_product *= dim
            if known_product > 1:
                normalized_axis_dims = tuple(-1 if dim == -1 else 1 for dim in axis_dims)
                logger.warning(
                    "Single-device runtime detected with multi-device sharding axis_dims=%s; normalizing to %s.",
                    axis_dims,
                    normalized_axis_dims,
                )
                axis_dims = normalized_axis_dims

        mesh = spx.create_mesh(
            axis_dims=axis_dims,
            axis_names=sharding_axis_names,
            mpmd_axis=None,
            dcn_mesh_dims=sharding_dcn_axis_dims,
            should_sort_granules_by_key=should_sort_granules_by_key,
            allow_split_physical_axes=allow_split_physical_axes,
            backend=backend,
            use_jax=not eformer_craft_mesh,
            axis_types=axis_types,
        )
        jax_mesh = getattr(mesh, "jax_mesh", None)
        if jax_mesh is None:
            return mesh
        return spx.SpxMesh(jax_mesh=jax_mesh, mpmd_axis=_compute_mpmd_axis(jax_mesh))

    def _build_mesh(
        self,
        axis_types: (
            collections.abc.Sequence[AxisType | str] | AxisType | str | tp.Literal["auto", "explicit", "manual"] | None
        ) = None,
    ) -> spx.SpxMesh:
        """Build a SpectraX mesh from this config's sharding attributes."""

        def _seq(val):
            if val is None:
                return None
            return tuple(val.values()) if isinstance(val, dict) else tuple(val)

        return self.create_mesh(
            sharding_axis_dims=_seq(self.sharding_axis_dims),
            sharding_axis_names=_seq(self.sharding_axis_names),
            sharding_dcn_axis_dims=_seq(self.sharding_dcn_axis_dims),
            should_sort_granules_by_key=(
                self.should_sort_granules_by_key
                if getattr(self, "should_sort_granules_by_key", None) is not None
                else True
            ),
            allow_split_physical_axes=(
                self.allow_split_physical_axes if getattr(self, "allow_split_physical_axes", None) is not None else True
            ),
            backend=getattr(self, "backend", None) or "",
            axis_types=axis_types,
        )

    @property
    def mesh(self) -> spx.SpxMesh:
        """Lazily create and cache the default SpectraX device mesh."""
        if self._hidden_mesh is not None:
            return self._hidden_mesh
        mesh = self._as_spx_mesh(self._build_mesh())
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_mesh", "set_model_mesh", auto_created=True)
        return mesh

    @property
    def explicit_mesh(self) -> spx.SpxMesh:
        """Lazily create and cache the explicit-axis SpectraX device mesh."""
        if self._hidden_explicit_mesh is not None:
            return self._hidden_explicit_mesh
        mesh = self._as_spx_mesh(self._build_mesh(axis_types="explicit"))
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_explicit_mesh", "set_explicit_mesh", auto_created=True)
        return mesh

    @property
    def manual_mesh(self) -> spx.SpxMesh:
        """Lazily create and cache the manual-axis SpectraX device mesh."""
        if self._hidden_manual_mesh is not None:
            return self._hidden_manual_mesh
        mesh = self._as_spx_mesh(self._build_mesh(axis_types="manual"))
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_manual_mesh", "set_manual_mesh", auto_created=True)
        return mesh

    def _stage_spmd_devices(self) -> np.ndarray:
        """Return the SPMD device array for the active pipeline stage (or all devices when non-MPMD)."""
        parent: spx.SpxMesh = self.mesh
        if not parent.is_mpmd:
            return parent.devices.flatten()

        mpmd = parent.mpmd_mesh
        assignment = current_stage_assignment()
        stage_rank_resolver = getattr(self.runtime_sharding_resolver, "stage_rank_resolver", None)
        owner = (
            stage_rank_resolver(assignment, mpmd.mpmd_dim)
            if stage_rank_resolver is not None
            else resolve_stage_rank(assignment, mpmd.mpmd_dim)
        )
        return mpmd.submesh(0 if owner is None else owner).devices.flatten()

    def _build_expert_mesh(self, axis_types: tuple[jax.sharding.AxisType, ...]) -> spx.SpxMesh:
        """Construct the ``(dp, ep, tp)`` expert mesh on the current stage's SPMD sub-mesh."""
        (odpsize, epsize, otpsize), (dpname, epname, tpname) = _mesh_shape_ep(
            self.mesh,
            self.runtime_sharding_resolver,
            self.fsdp_is_ep_bound,
            self.sp_is_ep_bound,
        )
        stage_devices = self._stage_spmd_devices()
        return spx.SpxMesh(
            jax_mesh=jax.sharding.Mesh(
                stage_devices.reshape(odpsize, epsize, otpsize),
                axis_names=(dpname, epname, tpname),
                axis_types=axis_types,
            ),
            mpmd_axis=None,
        )

    @property
    def expert_mesh(self) -> spx.SpxMesh:
        """Explicit-axis ``(dp, ep, tp)`` mesh folded for MoE expert parallelism."""
        return self._build_expert_mesh((AxisType.Explicit, AxisType.Explicit, AxisType.Explicit))

    @property
    def expert_abstract_mesh(self) -> jax.sharding.AbstractMesh:
        """Abstract mesh descriptor matching :attr:`expert_mesh`."""
        (odpsize, epsize, otpsize), (dpname, epname, tpname) = _mesh_shape_ep(
            self.mesh,
            self.runtime_sharding_resolver,
            self.fsdp_is_ep_bound,
            self.sp_is_ep_bound,
        )
        return self.expert_mesh.abstract_mesh.update(
            axis_sizes=(odpsize, epsize, otpsize),
            axis_names=(dpname, epname, tpname),
        )

    @property
    def auto_expert_mesh(self) -> spx.SpxMesh:
        """Auto-axis ``(dp, ep, tp)`` mesh folded for MoE expert parallelism."""
        return self._build_expert_mesh((AxisType.Auto, AxisType.Auto, AxisType.Auto))

    @staticmethod
    def _as_spx_mesh(mesh: MeshLike) -> spx.SpxMesh:
        """Coerce a mesh-like value into an :class:`spx.SpxMesh`."""
        if isinstance(mesh, spx.SpxMesh):
            return mesh
        jax_mesh = spx.to_jax_mesh(mesh)
        return spx.SpxMesh(jax_mesh=jax_mesh, mpmd_axis=_compute_mpmd_axis(jax_mesh))

    def _propagate_mesh_to_sub_configs(
        self,
        mesh: MeshLike,
        attr_name_on_self: str,
        setter_method_name: str,
        *,
        auto_created: bool = False,
        _visited: set[int] | None = None,
    ):
        """Cascade a mesh assignment to ``self`` and all declared ``sub_configs``."""
        if _visited is None:
            _visited = set()
        if id(self) in _visited:
            return
        _visited.add(id(self))
        spx_mesh = self._as_spx_mesh(mesh)
        setattr(self, attr_name_on_self, spx_mesh)
        setattr(self, f"{attr_name_on_self}_auto_created", auto_created)

        sub_configs = getattr(self, "sub_configs", None)
        if not isinstance(sub_configs, dict):
            return

        for cfg_key in sub_configs.keys():
            sub_cfg = getattr(self, cfg_key, None)
            if sub_cfg is None:
                continue
            try:
                if isinstance(sub_cfg, EasyDeLBaseConfig):
                    sub_cfg._propagate_mesh_to_sub_configs(
                        spx_mesh,
                        attr_name_on_self,
                        setter_method_name,
                        auto_created=auto_created,
                        _visited=_visited,
                    )
                elif hasattr(sub_cfg, setter_method_name):
                    getattr(sub_cfg, setter_method_name)(spx_mesh)
                else:
                    setattr(sub_cfg, attr_name_on_self, spx_mesh)
            except (AttributeError, TypeError):
                try:
                    setattr(sub_cfg, attr_name_on_self, spx_mesh)
                except (AttributeError, TypeError):
                    pass

    def set_model_mesh(self, mesh: MeshLike):
        """Pin a custom device mesh on this config and its sub-configs."""
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_mesh", "set_model_mesh")

    def set_explicit_mesh(self, mesh: MeshLike):
        """Pin a custom explicit-axis mesh on this config and its sub-configs."""
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_explicit_mesh", "set_explicit_mesh")

    def set_manual_mesh(self, mesh: MeshLike):
        """Pin a custom manual-axis mesh on this config and its sub-configs."""
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_manual_mesh", "set_manual_mesh")

    def get_mesh(self) -> spx.SpxMesh:
        """Return the active device mesh (alias for :attr:`mesh`)."""
        return self.mesh

    def get_operation_metadata(
        self,
        *,
        runtime_dtype: jax.typing.DTypeLike | None = None,
        runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
        require_mesh: bool = False,
    ) -> OperationMetadata:
        """Return a cached :class:`~easydel.operations.OperationMetadata` bound to this config."""
        from easydel.operations.runtime import resolve_operation_metadata

        return resolve_operation_metadata(
            self,
            runtime_dtype=runtime_dtype,
            runtime_softmax_dtype=runtime_softmax_dtype,
            require_mesh=require_mesh,
        )

    def get_operation(
        self,
        name: str,
        *,
        runtime_dtype: jax.typing.DTypeLike | None = None,
        runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
        requires_cache: bool | None = None,
    ) -> BaseOperation:
        """Resolve and cache a registered :class:`~easydel.operations.OperationRegistry` op."""
        from easydel.operations.runtime import resolve_operation

        return resolve_operation(
            name,
            self,
            runtime_dtype=runtime_dtype,
            runtime_softmax_dtype=runtime_softmax_dtype,
            requires_cache=requires_cache,
        )

    def set_operation_config(
        self,
        name: str,
        op_config: BaseOperationConfig | dict[str, tp.Any] | None,
    ) -> EasyDeLBaseConfig:
        """Set or remove a single per-operation kernel config override and return ``self``."""
        return self.set_operation_configs({name: op_config})

    def set_operation_configs(
        self,
        configs: collections.abc.Mapping[str, BaseOperationConfig | dict[str, tp.Any] | None] | None = None,
        **kwargs: BaseOperationConfig | dict[str, tp.Any] | None,
    ) -> EasyDeLBaseConfig:
        """Update per-operation kernel config overrides, invalidate op cache, and return ``self``."""
        updated = dict(self.operation_configs) if self.operation_configs is not None else {}
        for source in (configs, kwargs):
            if source is None:
                continue
            for name, op_cfg in source.items():
                if op_cfg is None:
                    updated.pop(name, None)
                else:
                    updated[name] = op_cfg
        self.operation_configs = updated if updated else None
        self._invalidate_operation_cache()
        return self

    def jax_mesh(self):
        """Deprecated alias for :meth:`get_mesh` / :attr:`mesh`."""
        warnings.warn("`jax_mesh` is deprecated use `get_mesh` or `mesh`", DeprecationWarning, stacklevel=2)
        return self.get_mesh()

    @classmethod
    def _set_token_in_kwargs(cls, kwargs: dict[str, tp.Any], token: str | bool | None = None) -> None:
        """Normalize legacy ``use_auth_token`` / explicit ``token`` into ``kwargs['token']``."""
        if token is not None:
            kwargs["token"] = token
            return
        if "token" not in kwargs and "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")

    def get_axis_dims(self) -> collections.abc.Sequence[int]:
        """Return ``sharding_axis_dims``."""
        return self.sharding_axis_dims

    def get_axis_names(self) -> collections.abc.Sequence[str]:
        """Return ``sharding_axis_names``."""
        return self.sharding_axis_names

    def get_backend(self) -> str:
        """Return the configured JAX backend platform, or the live JAX backend if unset."""
        return self.backend if self.backend else jax.extend.backend.get_backend().platform

    def read_basics_from_config(self, config: EasyDeLBaseConfig, *, include_loop_config: bool | None = None):
        """Copy EasyDeL runtime/sharding fields from ``config`` onto ``self``.

        Args:
            config: Source configuration instance.
            include_loop_config: Whether to copy loop-transformer keys. When ``None``,
                copies them only when ``config`` has no ``sub_configs`` and ``self`` is
                not a non-text sub-config (such as ``vision_config``).
        """
        for key in _NON_LOOP_BASE_FIELD_NAMES:
            if hasattr(config, key):
                setattr(self, key, getattr(config, key))
        if include_loop_config is None:
            src_is_composite = bool(getattr(config, "sub_configs", None))
            dst_base_key = getattr(self, "base_config_key", None)
            include_loop_config = (not src_is_composite) and dst_base_key in (None, "text_config")
        if include_loop_config:
            for key in _LOOP_CONFIG_KEYS:
                if hasattr(config, key):
                    setattr(self, key, getattr(config, key))
        self._coerce_runtime_dtype_fields()

    def _static_mesh_axis_size(self, axis_name: str) -> int | None:
        """Return a statically known mesh axis size without building a mesh (``None`` if unknown/-1)."""
        mesh = getattr(self, "_hidden_mesh", None)
        if mesh is not None:
            shape = getattr(mesh, "shape", None)
            try:
                sizes = dict(shape) if shape is not None else {}
            except (TypeError, ValueError):
                sizes = {}
            if axis_name in sizes:
                return int(sizes[axis_name])
        dims = getattr(self, "sharding_axis_dims", None)
        names = getattr(self, "sharding_axis_names", None)
        if isinstance(dims, dict):
            dims = list(dims.values())
        if isinstance(names, dict):
            names = list(names.values())
        if dims is None or names is None:
            return None
        names, dims = tuple(names), tuple(dims)
        if axis_name not in names or len(names) != len(dims):
            return None
        size = int(dims[names.index(axis_name)])
        return None if size < 1 else size

    def _maybe_extend_batch_axis_for_ep(self) -> None:
        """Append the expert axis to ``partition_axis.batch_axis`` when ``moe_ep_carries_batch`` is active."""
        if not getattr(self, "moe_ep_carries_batch", False):
            return
        from easydel.layers.moe._layout_planner import ep_carries_batch_inactive_reason

        partition_axis = self.partition_axis
        ep_name = getattr(partition_axis, "expert_parallel_axis", "ep") if partition_axis is not None else "ep"
        sp_name = getattr(partition_axis, "sequence_parallel_axis", "sp") if partition_axis is not None else "sp"
        ep_size = self._static_mesh_axis_size(ep_name)
        sp_size = self._static_mesh_axis_size(sp_name)
        reason = ep_carries_batch_inactive_reason(
            ep=2 if ep_size is None else ep_size,
            sp=2 if sp_size is None else sp_size,
            fsdp_is_ep_bound=bool(getattr(self, "fsdp_is_ep_bound", FSDP_IS_EP_BOUND)),
            sp_is_ep_bound=bool(getattr(self, "sp_is_ep_bound", SP_IS_EP_BOUND)),
            use_ring_of_experts=bool(getattr(self, "use_ring_of_experts", False)),
            use_expert_tensor_mode=bool(getattr(self, "use_expert_tensor_mode", False)),
        )
        if reason is not None:
            logger.warn_once(
                f"moe_ep_carries_batch=True is inactive: {reason}; the activation batch axis keeps its "
                "(fsdp, dp) layout."
            )
            return
        if not isinstance(partition_axis, PartitionAxis):
            return
        ep_axis = getattr(partition_axis, "expert_parallel_axis", None)
        batch_axis = getattr(partition_axis, "batch_axis", None)
        if ep_axis is None or batch_axis is None:
            return
        batch_tuple = (batch_axis,) if isinstance(batch_axis, str) else tuple(batch_axis)
        ep_tuple = (ep_axis,) if isinstance(ep_axis, str) else tuple(ep_axis)
        if any(name in batch_tuple for name in ep_tuple):
            return
        self.partition_axis = dataclasses.replace(partition_axis, batch_axis=(*batch_tuple, *ep_tuple))
        self.axis_policy = AxisPolicy.from_partition_axis(self.partition_axis)

    def add_basic_configurations(self, *args: tp.Any, **kwargs: tp.Any):
        """Populate or override EasyDeL attributes on ``self`` and propagate to ``sub_configs``.

        Arguments defaulting to ``NOT_GIVEN`` preserve any existing attribute value;
        missing attributes receive their EasyDeL defaults via :func:`set_attrs_smartly`.
        """
        provided = _extract_bound_fields(
            _ADD_BASIC_PARAM_NAMES,
            args,
            kwargs,
            use_not_given=True,
            method_name="EasyDeLBaseConfig.add_basic_configurations",
        )

        self._sync_axis_policy_and_partition_axis(provided["axis_policy"], provided["partition_axis"], smart=True)
        set_attrs_smartly(self, "backend", None, provided["backend"])
        set_attrs_smartly(self, "platform", "jax", provided["platform"])

        for spec in _NON_LOOP_BASE_SPECS:
            if spec.special or spec.name not in provided:
                continue
            default = spec.default if spec.add_default is NOT_GIVEN else spec.add_default
            set_attrs_smartly(self, spec.name, default, provided[spec.name])
            if spec.coerce is not None:
                setattr(self, spec.name, spec.coerce(spec.name, getattr(self, spec.name)))

        kvdtype = provided["kvdtype"]
        set_attrs_smartly(self, "kvdtype", jnp.bfloat16, kvdtype if kvdtype is not None else self.attn_dtype)
        set_attrs_smartly(self, "operation_configs", None, provided["operation_configs"])
        self._coerce_runtime_dtype_fields()
        normalize_layer_scan_options(self.layer_scan_options)
        self._maybe_extend_batch_axis_for_ep()

        explicit_loop_overrides: dict[str, tp.Any] = {}
        for spec in _LOOP_BASE_SPECS:
            val = provided[spec.name]
            set_attrs_smartly(self, spec.name, spec.default, val)
            if val is not NOT_GIVEN:
                explicit_loop_overrides[spec.name] = getattr(self, spec.name)

        for key_, value_ in kwargs.items():
            if key_ in _REMOVED_BASE_CONFIG_KEYS:
                continue
            setattr(self, key_, value_)
            if key_ in _LOOP_CONFIG_KEYS:
                explicit_loop_overrides[key_] = value_
        if explicit_loop_overrides:
            self.validate_loop_config()

        if getattr(self, "sub_configs", None) is not None:
            text_sub = self.get_text_config() if hasattr(self, "get_text_config") else None
            for name in getattr(self, "sub_configs", {}):
                sub_cfg = getattr(self, name, None)
                if sub_cfg is None:
                    continue
                is_text_sub = (sub_cfg is text_sub) or (name == "text_config")
                sub_cfg.read_basics_from_config(self, include_loop_config=False)
                if is_text_sub and explicit_loop_overrides:
                    for lkey, lval in explicit_loop_overrides.items():
                        setattr(sub_cfg, lkey, lval)
                for key_, value_ in kwargs.items():
                    if key_ in _REMOVED_BASE_CONFIG_KEYS:
                        continue
                    if not is_text_sub and key_ in _LOOP_CONFIG_KEYS:
                        continue
                    setattr(sub_cfg, key_, value_)
                if is_text_sub and explicit_loop_overrides and hasattr(sub_cfg, "validate_loop_config"):
                    sub_cfg.validate_loop_config()

    def __repr__(self):
        """Return a multi-line summary of non-hidden public config fields."""
        lines = [f"{self.__class__.__name__}("]
        for k, v in self.__dict__.items():
            if k.startswith("_") or (not self._show_private_attrs and k in self._hidden_repr_attrs):
                continue
            try:
                repr_src = f"  {k} : " + v.__str__().replace("\n", "\n  ")
                lines.append(repr_src if len(repr_src) < 1500 else f"  {k} : {v.__class__.__name__}(...)")
            except TypeError:
                pass
        lines.append(")")
        return "\n".join(lines)

    def to_diff_dict(self) -> dict[str, Any]:
        """Serialize only attributes differing from ``PretrainedConfig`` and class defaults."""
        config_dict = self.to_dict()
        default_config_dict = PretrainedConfig().to_dict()
        if getattr(self, "has_no_defaults_at_init", False):
            class_config_dict = {}
        else:
            try:
                class_config_dict = self.__class__().to_dict()
            except TypeError:
                class_config_dict = {}

        serializable_config_dict: dict[str, Any] = {}
        for key, value in config_dict.items():
            if (
                isinstance(getattr(self, key, None), PretrainedConfig)
                and key in class_config_dict
                and isinstance(class_config_dict[key], dict)
            ) or key in self.sub_configs:
                diff = recursive_diff_dict(value, default_config_dict, config_obj=getattr(self, key, None))
                if "model_type" in value:
                    diff["model_type"] = value["model_type"]
                serializable_config_dict[key] = diff
            elif (
                key not in default_config_dict
                or key == "transformers_version"
                or key == "vocab_file"
                or value != default_config_dict[key]
                or (key in default_config_dict and value != class_config_dict.get(key, value))
            ):
                serializable_config_dict[key] = value

        self._remove_keys_not_serialized(serializable_config_dict)
        serializable_config_dict.pop("_name_or_path", None)
        self.dict_dtype_to_str(serializable_config_dict)
        return serializable_config_dict

    @staticmethod
    def _is_dtype_like(value: tp.Any) -> bool:
        """Return whether ``value`` is a NumPy/JAX/torch dtype object or scalar type class."""
        if isinstance(value, np.dtype):
            return True
        if getattr(value.__class__, "__module__", "").startswith("torch") and value.__class__.__name__ == "dtype":
            return True
        if isinstance(value, type):
            module = getattr(value, "__module__", "")
            return module.startswith(("numpy", "ml_dtypes", "jax.", "torch"))
        return False

    @staticmethod
    def _is_torch_dtype_instance(value: tp.Any) -> bool:
        """Return True for concrete ``torch.dtype`` objects without importing torch."""
        return getattr(value.__class__, "__module__", "").startswith("torch") and value.__class__.__name__ == "dtype"

    @staticmethod
    def _dtype_name(value: tp.Any) -> str:
        """Convert a framework dtype object into a canonical JSON-safe string name."""
        try:
            return np.dtype(value).name
        except TypeError:
            pass
        text = str(value).strip()
        return text.removeprefix("torch.") if text.startswith("torch.") else text

    _DTYPE_ALIASES: tp.ClassVar[dict[str, str]] = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "f16": "float16",
        "fp32": "float32",
        "f32": "float32",
        "fp64": "float64",
        "f64": "float64",
        "nvfp8": "float8_e4m3",
        "mxfp8": "float8_e5m2",
        "fp8": "float8_e5m2",
        "float8": "float8_e5m2",
        "fp8_e4m3": "float8_e4m3",
        "fp8_e4m3fn": "float8_e4m3fn",
        "fp8_e4m3fnuz": "float8_e4m3fnuz",
        "fp8_e4m3b11fnuz": "float8_e4m3b11fnuz",
        "fp8_e3m4": "float8_e3m4",
        "fp8_e8m0fnu": "float8_e8m0fnu",
        "mxfp4": "float4_e2m1fn",
        "fp4": "float4_e2m1fn",
        "float4": "float4_e2m1fn",
    }

    @classmethod
    def _coerce_dtype_spec(cls, value: tp.Any) -> tp.Any:
        """Convert persisted dtype strings or scalar classes into runtime dtype objects."""
        if value is None or cls._is_torch_dtype_instance(value):
            return value
        if cls._is_dtype_like(value):
            return jnp.dtype(cls._dtype_name(value))
        if isinstance(value, str):
            normalized = value.strip().lower().removeprefix("torch.")
            normalized = cls._DTYPE_ALIASES.get(normalized, normalized)
            try:
                return jnp.dtype(normalized)
            except TypeError:
                return value
        return value

    def _coerce_runtime_dtype_fields(self) -> None:
        """Rehydrate known serialized dtype attributes into runtime dtype objects."""
        for field_name in (
            "dtype",
            "attn_dtype",
            "kvdtype",
            "attn_softmax_dtype",
            "mla_attn_dtype",
            "mla_attn_softmax_dtype",
        ):
            if hasattr(self, field_name):
                setattr(self, field_name, self._coerce_dtype_spec(getattr(self, field_name)))

    @classmethod
    def _unpin_saved_mla_dtypes(cls, config_dict: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Clear saved MLA dtype fields that only duplicate their dense fallback dtypes."""

        def _patch(d: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
            patch: dict[str, tp.Any] = {}
            for field_name, fallback in (
                ("mla_attn_dtype", "attn_dtype"),
                ("mla_attn_softmax_dtype", "attn_softmax_dtype"),
            ):
                if d.get(field_name) is None or fallback not in d:
                    continue
                saved = cls._coerce_dtype_spec(d[field_name])
                dense = cls._coerce_dtype_spec(d[fallback])
                if isinstance(saved, np.dtype) and isinstance(dense, np.dtype) and saved == dense:
                    patch[field_name] = None
            return patch or None

        return _transform_dict_tree(config_dict, _patch)

    @classmethod
    def _unpin_saved_automatic_settings(cls, config_dict: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Load saved historical fixed defaults of ``_AUTOMATIC_SETTINGS`` back as ``None``."""

        def _patch(d: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
            patch: dict[str, tp.Any] = {}
            for field_name, old_default in _AUTOMATIC_SETTINGS.items():
                value = d.get(field_name)
                saved_old = (
                    isinstance(value, (bool, np.bool_)) and bool(value) == old_default
                    if isinstance(old_default, bool)
                    else value == old_default
                )
                if saved_old:
                    patch[field_name] = None
            return patch or None

        return _transform_dict_tree(config_dict, _patch)

    @classmethod
    def _unpin_saved_legacy_defaults(
        cls,
        config_dict: dict[str, tp.Any],
        *,
        skip_keys: frozenset[str] = frozenset(),
    ) -> dict[str, tp.Any]:
        """Reset saved legacy defaults in ``_LEGACY_SAVED_DEFAULTS`` unless explicitly overridden."""

        def _patch(d: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
            patch: dict[str, tp.Any] = {}
            for field_name, (old_default, new_default) in _LEGACY_SAVED_DEFAULTS.items():
                if field_name in skip_keys or field_name not in d:
                    continue
                value = d[field_name]
                saved_old = (
                    isinstance(value, (bool, np.bool_)) and bool(value) == old_default
                    if isinstance(old_default, bool)
                    else value == old_default
                )
                if saved_old:
                    patch[field_name] = new_default
            return patch or None

        return _transform_dict_tree(config_dict, _patch)

    @classmethod
    def _normalize_json_value(cls, value: tp.Any) -> tp.Any:
        """Recursively convert dtype-like values, configs, and NumPy scalars to JSON-safe primitives."""
        if isinstance(value, dict):
            return {k: cls._normalize_json_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._normalize_json_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cls._normalize_json_value(v) for v in value)
        if isinstance(value, (set, frozenset)):
            return [cls._normalize_json_value(v) for v in value]
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return cls._normalize_json_value(value.to_dict())
        if isinstance(value, np.generic):
            return value.item()
        if cls._is_dtype_like(value):
            return cls._dtype_name(value)
        return value

    def dict_dtype_to_str(self, d: dict[str, Any]) -> None:
        """Normalize dtype-like values in ``d`` to JSON-safe strings in-place."""
        for key, value in list(d.items()):
            d[key] = self._normalize_json_value(value)

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize config to a JSON-safe dict while temporarily detaching non-copyable meshes."""
        sd = self.__dict__
        forbidden_types = {"_ScalarMeta"}
        extracted_values: dict[str, tp.Any] = {}

        for key in list(sd.keys()):
            value = sd.get(key)
            if key in self._mesh_cache_names or value.__class__.__name__ in forbidden_types:
                extracted_values[key] = sd.pop(key)

        try:
            result = copy.deepcopy(self.__dict__)
            result.pop(_ROPE_FIELDS_SYNCED_ATTR, None)
            for cache_name in self._mesh_cache_names:
                result.pop(f"{cache_name}_auto_created", None)
            if hasattr(self.__class__, "model_type"):
                result["model_type"] = self.__class__.model_type
            result["transformers_version"] = transformers.__version__

            for key, value in result.items():
                if isinstance(value, PretrainedConfig):
                    value = value.to_dict()
                    del value["transformers_version"]
                result[key] = value

            self._remove_keys_not_serialized(result)
            self.dict_dtype_to_str(result)
            return result
        finally:
            sd.update(extracted_values)

    def __getstate__(self) -> dict[str, tp.Any]:
        """Return only ``__dict__`` state so the runtime op-cache slot is never pickled."""
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, tp.Any]) -> None:
        """Restore ``__dict__`` state without carrying stale runtime op caches."""
        self.__dict__.update(state)

    def __deepcopy__(self, memo):
        """Deep-copy the config while sharing cached runtime mesh references."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key in self._mesh_cache_names:
                object.__setattr__(result, key, value)
            else:
                object.__setattr__(result, key, copy.deepcopy(value, memo))
        return result

    def attach_custom_arguments(self, **kwargs):
        """Attach arbitrary keyword arguments as attributes on this config."""
        for k, v in kwargs.items():
            set_attrs_smartly(self, k, v, v)

    def __str__(self):
        return self.__repr__()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        **kwargs,
    ):
        """Load a configuration from a local path, GCS path, URL, or HuggingFace Hub repo."""
        kwargs["cache_dir"] = cache_dir
        kwargs["force_download"] = force_download
        kwargs["local_files_only"] = local_files_only
        kwargs["revision"] = revision
        cls._set_token_in_kwargs(kwargs, token)

        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        outer_config_dict = dict(config_dict)
        if cls.base_config_key and cls.base_config_key in config_dict:
            config_dict = config_dict[cls.base_config_key]

        if "model_type" in config_dict and hasattr(cls, "model_type") and config_dict["model_type"] != cls.model_type:
            for v in outer_config_dict.values():
                if isinstance(v, dict) and v.get("model_type") == cls.model_type:
                    config_dict = v
                    break

        if (
            config_dict is not outer_config_dict
            and "quantization_config" in outer_config_dict
            and "quantization_config" not in config_dict
        ):
            config_dict["quantization_config"] = outer_config_dict["quantization_config"]

        return cls.from_dict(config_dict, **kwargs)

    def save_pretrained(self, save_directory: str | os.PathLike | ePathLike, push_to_hub: bool = False, **kwargs):
        """Save this config as ``config.json`` to ``save_directory`` (local or cloud via ``ePath``)."""
        self._set_token_in_kwargs(kwargs)
        easy_directory = ePath(save_directory)
        if easy_directory.is_file():
            raise AssertionError(f"Provided path ({save_directory}) should be a directory, not a file")

        non_default_gen_getter = getattr(self, "_get_non_default_generation_parameters", None)
        if callable(non_default_gen_getter):
            non_default_generation_parameters = non_default_gen_getter()
        else:
            gen_getter = getattr(self, "_get_generation_parameters", None)
            non_default_generation_parameters = gen_getter() if callable(gen_getter) else {}
        if len(non_default_generation_parameters) > 0:
            warnings.warn(
                "Some non-default generation parameters are set in the model config. These should go into either a) "
                "`model.generation_config` (as opposed to `model.config`); OR b) a GenerationConfig file "
                "(https://huggingface.co/docs/transformers/generation_strategies#save-a-custom-decoding-strategy-with-your-model)."
                "This warning will become an exception in the future."
                f"\nNon-default generation parameters: {non_default_generation_parameters!s}",
                UserWarning,
                stacklevel=1,
            )

        easy_directory.mkdir(parents=True, exist_ok=True)
        commit_message: str | None = None
        repo_id: str = ""
        files_timestamps: dict[str, float] = {}
        if push_to_hub:
            commit_message = kwargs.pop("commit_message", None)
            repo_id = kwargs.pop("repo_id", None) or easy_directory.name
            create_repo = getattr(self, "_create_repo", None)
            if callable(create_repo):
                repo_id = create_repo(repo_id, **kwargs)
            else:
                from huggingface_hub import create_repo as hub_create_repo

                repo_id = hub_create_repo(
                    repo_id,
                    token=kwargs.get("token"),
                    private=kwargs.get("private"),
                    exist_ok=True,
                ).repo_id
            files_timestamps = self._get_files_timestamps(str(easy_directory))

        output_config_file = easy_directory / CONFIG_NAME
        self.to_json_file(output_config_file, use_diff=True)
        logger.debug(f"Configuration saved in {output_config_file}")

        if push_to_hub:
            self._upload_modified_files(
                str(easy_directory),
                repo_id,
                files_timestamps,
                commit_message=commit_message,
                token=kwargs.get("token"),
            )

    def to_json_file(self, json_file_path: str | os.PathLike | ePathLike, use_diff: bool = True):
        """Write this config as JSON to ``json_file_path``."""
        ePath(json_file_path).write_text(self.to_json_string(use_diff=use_diff))

    def to_json_string(self, use_diff: bool = True) -> str:
        """Serialize this config to an indented, key-sorted JSON string."""
        config_dict = self.to_diff_dict() if use_diff else self.to_dict()
        config_dict = self._encode_special_floats(config_dict)
        config_dict = self._normalize_json_value(config_dict)
        return json.dumps(config_dict, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json_file(cls, json_file: str | os.PathLike | ePathLike):
        """Instantiate a config from a JSON file via :meth:`from_dict`."""
        return cls.from_dict(cls._dict_from_json_file(json_file))

    @classmethod
    def _dict_from_json_file(cls, json_file: str | os.PathLike | ePathLike):
        """Parse a JSON config file via ``ePath`` and decode encoded special floats."""
        return cls._decode_special_floats(json.loads(ePath(json_file).read_text(encoding="utf-8")))

    @classmethod
    def _get_config_dict(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        **kwargs,
    ) -> tuple[dict[str, tp.Any] | None, dict[str, tp.Any]]:
        """Resolve and load a raw config dict from local disk, GCS, URL, GGUF, or HF Hub."""
        cache_dir = kwargs.pop("cache_dir", None)
        force_download = kwargs.pop("force_download", False)
        resume_download = kwargs.pop("resume_download", None)
        proxies = kwargs.pop("proxies", None)
        token = kwargs.pop("token", None)
        local_files_only = kwargs.pop("local_files_only", False)
        revision = kwargs.pop("revision", None)
        trust_remote_code = kwargs.pop("trust_remote_code", None)
        subfolder = kwargs.pop("subfolder", "")
        from_pipeline = kwargs.pop("_from_pipeline", None)
        from_auto_class = kwargs.pop("_from_auto", False)
        commit_hash = kwargs.pop("_commit_hash", None)
        gguf_file = kwargs.get("gguf_file", None)

        if trust_remote_code is True:
            logger.warning(
                "The argument `trust_remote_code` is to be used with Auto classes. It has no effect here and is ignored."
            )

        user_agent = {"file_type": "config", "from_auto_class": from_auto_class}
        if from_pipeline is not None:
            user_agent["using_pipeline"] = from_pipeline

        pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        configuration_file = CONFIG_NAME
        is_local = ePath(pretrained_model_name_or_path).is_dir()

        if (ePath(subfolder) / pretrained_model_name_or_path).is_file():
            resolved_config_file = pretrained_model_name_or_path
            is_local = True
        elif is_remote_url(pretrained_model_name_or_path):
            configuration_file = pretrained_model_name_or_path if gguf_file is None else gguf_file
            resolved_config_file = download_url(pretrained_model_name_or_path)
        else:
            configuration_file = kwargs.pop("_configuration_file", CONFIG_NAME) if gguf_file is None else gguf_file
            google_cloud_file = ePath(pretrained_model_name_or_path) / subfolder / configuration_file
            if not google_cloud_file.exists():
                try:
                    resolved_config_file = cached_file(
                        pretrained_model_name_or_path,
                        configuration_file,
                        cache_dir=cache_dir,
                        force_download=force_download,
                        proxies=proxies,
                        resume_download=resume_download,
                        local_files_only=local_files_only,
                        token=token,
                        user_agent=user_agent,
                        revision=revision,
                        subfolder=subfolder,
                        _commit_hash=commit_hash,
                    )
                    if resolved_config_file is None:
                        return None, kwargs
                except OSError:
                    raise
                except Exception as e:
                    raise OSError(
                        f"Can't load the configuration of '{pretrained_model_name_or_path}'. "
                        "If you were trying to load it from 'https://huggingface.co/models', "
                        "make sure you don't have a local directory with the same name. Otherwise, "
                        f"make sure '{pretrained_model_name_or_path}' is the correct path to a "
                        f"directory containing a {configuration_file} file"
                    ) from e
            else:
                resolved_config_file = google_cloud_file
            commit_hash = extract_commit_hash(resolved_config_file, commit_hash)

        try:
            if gguf_file:
                config_dict = load_gguf_checkpoint(resolved_config_file, return_tensors=False)["config"]
            else:
                config_dict = cls._dict_from_json_file(resolved_config_file)
            config_dict["_commit_hash"] = commit_hash
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise OSError(f"It looks like the config file at '{resolved_config_file}' is not a valid JSON file.") from e

        if is_local:
            logger.debug(f"loading configuration file {resolved_config_file}")
        else:
            logger.debug(f"loading configuration file {configuration_file} from cache at {resolved_config_file}")

        if "model_type" not in config_dict and is_timm_config_dict(config_dict):
            config_dict["model_type"] = "timm_wrapper"
        return config_dict, kwargs

    @property
    def granted_freq_max_position_embedding(self) -> int:
        """Maximum sequence length for RoPE frequency caches (falls back to ``max_position_embeddings``)."""
        result = getattr(self, "freq_max_position_embeddings", getattr(self, "max_position_embeddings", None))
        if result is None:
            raise ValueError("`max_position_embeddings` must be set before requesting rope cache bounds.")
        return result

    @property
    def granted_mask_max_position_embedding(self) -> int:
        """Maximum sequence length for precomputed attention masks (falls back to ``max_position_embeddings``)."""
        result = getattr(self, "mask_max_position_embeddings", getattr(self, "max_position_embeddings", None))
        if result is None:
            raise ValueError("`max_position_embeddings` must be set before requesting mask cache bounds.")
        return result

    def _get_rope_config(self) -> RopeConfig:
        """Build a :class:`RopeConfig` from ``rope_scaling`` / ``_external_rope_config_kwargs``."""
        from easydel.layers import RopeConfig

        rope_scaling = getattr(self, "rope_scaling", None)
        if isinstance(rope_scaling, dict) and rope_scaling and not self._is_flat_rope_parameters(rope_scaling):
            full_attention = rope_scaling.get("full_attention")
            rope_scaling = None
            if isinstance(full_attention, dict):
                full_rope_type = full_attention.get("rope_type", full_attention.get("type", "default"))
                if full_rope_type in {"default", "linear", "dynamic", "yarn", "deepseek_yarn", "llama3", "longrope"}:
                    rope_scaling = full_attention
        config = RopeConfig.from_dict(rope_scaling) if isinstance(rope_scaling, dict) and rope_scaling else RopeConfig()

        if config.original_max_position_embeddings is None:
            config.original_max_position_embeddings = getattr(self, "original_max_position_embeddings", None)
        if self._external_rope_config_kwargs:
            config.update(**self._external_rope_config_kwargs)
        return config

    def get_basic_rope(
        self,
        dtype: Array,
        head_size: int,
        rotary_dim: int | None = None,
        is_neox_style: bool = True,
        base: float | None = None,
        *,
        on_the_fly: bool = False,
        compute_dtype: jnp.dtype | None = None,
        rope_scaling: dict[str, tp.Any] | None = None,
    ):
        """Build a rotary position embedding callable configured for this model."""
        from easydel.layers import get_rope

        partial_rotary_factor = getattr(self, "partial_rotary_factor", 1.0)
        rotary_dim = rotary_dim or head_size
        resolved_scaling = self._get_rope_config().to_dict() if rope_scaling is None else dict(rope_scaling)
        return get_rope(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=self.granted_freq_max_position_embedding,
            base=base or self.rope_theta,
            dtype=dtype,
            is_neox_style=is_neox_style,
            rope_scaling=resolved_scaling,
            partial_rotary_factor=partial_rotary_factor,
            on_the_fly=on_the_fly,
            compute_dtype=compute_dtype,
        )

    def get_basic_inv_frequencies(
        self,
        head_size: int | None = None,
        rotary_dim: int | None = None,
        base: float | None = None,
        partial_rotary_factor: float = 1.0,
    ) -> ModuleCaches:
        """Compute RoPE inverse frequencies wrapped in :class:`ModuleCaches`."""
        from easydel.layers import get_inv_frequencies

        from .utils import ModuleCaches

        partial_rotary_factor = getattr(self, "partial_rotary_factor", partial_rotary_factor)
        head_size = head_size or self.head_dim
        rotary_dim = rotary_dim or head_size
        frequencies = get_inv_frequencies(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=self.granted_freq_max_position_embedding,
            base=base or self.rope_theta,
            rope_scaling=self._get_rope_config().to_dict(),
            partial_rotary_factor=partial_rotary_factor,
        )
        return ModuleCaches(frequencies)

    def get_basic_frequencies(
        self,
        head_size: int | None = None,
        rotary_dim: int | None = None,
        base: float | None = None,
    ) -> ModuleCaches:
        """Compute replicated float32 RoPE cos/sin tables wrapped in :class:`ModuleCaches`."""
        from easydel.layers import get_frequencies
        from easydel.layers._gpu_dispatch import ambient_manual_mesh_state

        from .utils import ModuleCaches

        partial_rotary_factor = getattr(self, "partial_rotary_factor", 1.0)
        head_size = head_size or self.head_dim
        rotary_dim = rotary_dim or head_size
        frequencies = get_frequencies(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=self.granted_freq_max_position_embedding,
            base=base or self.rope_theta,
            rope_scaling=self._get_rope_config().to_dict(),
            partial_rotary_factor=partial_rotary_factor,
        ).astype(jnp.float32)
        # Inside a fully manual shard_map this table is already local to each rank.
        # Constraining it to the outer Auto mesh makes indexing by local positions invalid.
        manual, local = ambient_manual_mesh_state()
        if not (manual and local):
            frequencies = spx.with_sharding_constraint(frequencies, Ps(), mesh=self.mesh, ignore_mpmd=True)
        return ModuleCaches(frequencies)

    @staticmethod
    def _create_causal_mask(target_length):
        """Create a ``[1, 1, target_length, target_length]`` lower-triangular boolean causal mask."""
        causal_mask_bool = jnp.zeros((target_length, target_length), dtype=jnp.bool_)
        if target_length != 1:
            row_indices = jnp.arange(target_length)[:, None]
            col_indices = jnp.arange(target_length)[None, :]
            causal_mask_bool = jnp.logical_or(causal_mask_bool, row_indices >= col_indices)
        else:
            causal_mask_bool = causal_mask_bool.at[:, 0].set(True)

        row_indices = jnp.arange(target_length)[:, None]
        col_indices = jnp.arange(target_length)[None, :]
        causal_mask_bool = jnp.logical_and(causal_mask_bool, col_indices <= row_indices)
        return causal_mask_bool[None, None, :, :].astype("b1")

    def get_loop_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Build per-cache-slot attention mask details for hybrid sliding-window looping."""
        config = self.get_text_config()
        if not getattr(config, "is_looped", False):
            return None
        if getattr(config, "loop_kv_cache_mode", "separate") != "hybrid_sliding_window":
            return None
        from easydel.infra.utils import AttnMaskDetail, AttnMaskType

        window = int(getattr(config, "loop_kv_sliding_window", 128))
        base_sw = getattr(config, "sliding_window", getattr(config, "sliding_windows", None))
        chunks = getattr(config, "attention_chunk_size", None)
        details: dict[int, AttnMaskDetail] = {}
        for slot_idx, (phys_idx, loop_iter) in enumerate(config.loop_layer_schedule):
            if not config.is_full_attention_layer(phys_idx):
                lt = config.physical_layer_type(phys_idx)
                if lt in ("sliding_attention", "sliding_window", "sliding"):
                    details[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=base_sw, chunks=chunks)
                elif lt in ("chunked_attention", "chunk"):
                    details[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.CHUNK, size=None, chunks=chunks)
                else:
                    details[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.LINEAR, size=None, chunks=chunks)
            elif loop_iter > 0:
                details[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=window)
            else:
                details[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.FULL, size=None, chunks=chunks)
        return details or None

    def _apply_loop_mask_details(
        self,
        physical_mapping: dict[int, AttnMaskDetail] | None,
    ) -> dict[int, AttnMaskDetail] | None:
        """Apply loop-transformer schedule expansion onto a physical per-layer mask mapping."""
        loop_details = self.get_loop_mask_details()
        if loop_details is not None:
            return loop_details
        config = self.get_text_config()
        if not physical_mapping or not getattr(config, "is_looped", False):
            return physical_mapping
        num_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        is_expanded = str(getattr(config, "loop_mode", "shared") or "shared") == "expanded"
        src_start = config.resolved_loop_source_start_layer if is_expanded else 0
        mapped: dict[int, AttnMaskDetail] = {}
        for slot_idx, (phys_idx, _loop_iter) in enumerate(config.loop_layer_schedule):
            lookup_idx = phys_idx
            if lookup_idx not in physical_mapping and is_expanded and lookup_idx >= num_layers:
                lookup_idx = src_start + (lookup_idx - num_layers)
            if lookup_idx in physical_mapping:
                mapped[slot_idx] = physical_mapping[lookup_idx]
        return mapped

    def get_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Return per-layer (or per-virtual-slot) :class:`AttnMaskDetail` mapping, or ``None``."""
        loop_details = self.get_loop_mask_details()
        if loop_details is not None:
            return loop_details
        config = self.get_text_config()
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None:
            return None
        from easydel.infra.utils import AttnMaskDetail, AttnMaskType

        mapping: dict[int, AttnMaskDetail] = {}
        size = getattr(config, "sliding_window", getattr(config, "sliding_windows", None))
        chunks = getattr(config, "attention_chunk_size", None)
        if getattr(config, "is_looped", False):
            for slot_idx, (phys_idx, _loop_iter) in enumerate(config.loop_layer_schedule):
                lt = config.physical_layer_type(phys_idx)
                if lt is not None:
                    mapping[slot_idx] = AttnMaskDetail(mask_type=AttnMaskType.from_hf(lt), size=size, chunks=chunks)
        else:
            for layer_idx, layer_type in enumerate(layer_types):
                mapping[layer_idx] = AttnMaskDetail(mask_type=AttnMaskType.from_hf(layer_type), size=size, chunks=chunks)
        return mapping

    def default_quantization_pattern(self, dtype: str = "w8a8") -> str:
        """Return the safe default quantization regex for this model family."""
        text_config = self.get_text_config() if hasattr(self, "get_text_config") else self
        if text_config is not None and text_config is not self:
            hook = getattr(text_config, "default_quantization_pattern", None)
            if callable(hook):
                return str(hook(dtype))
        from easydel.layers.quantization._configs import DEFAULT_QUANTIZATION_PATTERN

        return DEFAULT_QUANTIZATION_PATTERN

    def get_basic_causal_mask(self, *args, **kwargs):
        """Return a replicated precomputed causal mask in :class:`ModuleCaches`, or ``False`` if disabled."""
        from .utils import ModuleCaches

        if self.precompute_masks is False:
            return False
        mask = self._create_causal_mask(self.granted_mask_max_position_embedding)
        return ModuleCaches(spx.with_sharding_constraint(mask, Ps(), mesh=self.mesh, ignore_mpmd=True))

    def get_fcm_mask(
        self,
        batch_size: int | None = None,
        seq_length: int | None = None,
        deterministic: bool = False,
        rng: jax.Array | None = None,
        *,
        key: jax.Array | None = None,
        shape: tuple[int, int, int, int] | None = None,
        fcm_ratio: float | None = None,
    ):
        """Generate a Forgetful Causal Mask (FCM) for training, or ``None`` when disabled."""
        if deterministic or (fcm_ratio is None and self.fcm_max_ratio <= 0):
            return None
        if rng is not None and key is not None:
            raise ValueError("Specify only one of `rng` and `key`.")
        rng = key if rng is None else rng
        if rng is None:
            raise ValueError("`get_fcm_mask` requires `rng` or `key` (a JAX PRNG key) when FCM is active.")
        if shape is not None:
            if len(shape) != 4 or shape[1] != 1 or shape[2] != shape[3]:
                raise ValueError("`shape` must be (batch_size, 1, seq_length, seq_length).")
            if batch_size is not None and batch_size != shape[0]:
                raise ValueError("`batch_size` conflicts with `shape`.")
            if seq_length is not None and seq_length != shape[2]:
                raise ValueError("`seq_length` conflicts with `shape`.")
            batch_size, seq_length = shape[0], shape[2]
        if batch_size is None or seq_length is None or batch_size <= 0 or seq_length <= 0:
            raise ValueError("Positive `batch_size` and `seq_length` (or `shape`) are required.")
        if fcm_ratio is None:
            if not 0 <= self.fcm_min_ratio <= self.fcm_max_ratio <= 1:
                raise ValueError("FCM ratios must satisfy 0 <= fcm_min_ratio <= fcm_max_ratio <= 1.")
            ratio_key, mask_key = jax.random.split(rng)
            ratio = jax.random.uniform(
                ratio_key,
                shape=(batch_size, 1, 1, 1),
                minval=self.fcm_min_ratio,
                maxval=self.fcm_max_ratio,
            )
        else:
            if not 0 <= fcm_ratio <= 1:
                raise ValueError("`fcm_ratio` must be in [0, 1].")
            ratio, mask_key = fcm_ratio, rng
        mask = jax.random.uniform(mask_key, shape=(batch_size, 1, seq_length, seq_length)) >= ratio
        return mask.at[:, :, :, 0].set(True)

    def get_kv_shared_layer_mapping(self) -> dict[int, int]:
        """Return ``{shared_layer_idx: donor_layer_idx}`` for KV-sharing families (empty by default)."""
        return {}

    def _validate_expanded_loop(self, num_layers_int: int | None, interval: int) -> None:
        start = getattr(self, "loop_start_layer", None)
        end = getattr(self, "loop_end_layer", None)
        if start is not None or end is not None:
            raise ValueError(
                "loop_mode='expanded' uses loop_insert_layer and loop_core_num_layers; "
                f"do not also set loop_start_layer ({start}) or loop_end_layer ({end})."
            )
        insert = getattr(self, "loop_insert_layer", None)
        core_n = getattr(self, "loop_core_num_layers", None)
        if insert is None or core_n is None:
            raise ValueError("loop_mode='expanded' requires both loop_insert_layer and loop_core_num_layers to be set.")
        insert, core_n = int(insert), int(core_n)
        self.loop_insert_layer, self.loop_core_num_layers = insert, core_n
        if core_n <= 0:
            raise ValueError(f"loop_core_num_layers must be > 0 in expanded mode, got {core_n}.")
        if num_layers_int is not None:
            if not (0 <= insert <= num_layers_int):
                raise ValueError(
                    f"Invalid loop_insert_layer={insert} for num_hidden_layers={num_layers_int}. "
                    "Expected 0 <= loop_insert_layer <= num_hidden_layers."
                )
            if core_n > num_layers_int:
                raise ValueError(f"loop_core_num_layers ({core_n}) cannot exceed num_hidden_layers ({num_layers_int}).")
        elif insert < 0:
            raise ValueError(f"Invalid loop_insert_layer={insert}. Expected loop_insert_layer >= 0.")

        src_start = getattr(self, "loop_source_start_layer", None)
        if src_start is not None:
            src_start = int(src_start)
            self.loop_source_start_layer = src_start
            if src_start < 0:
                raise ValueError(f"loop_source_start_layer must be >= 0, got {src_start}.")
            if num_layers_int is not None and src_start + core_n > num_layers_int:
                raise ValueError(
                    f"Invalid loop_source_start_layer={src_start} with loop_core_num_layers={core_n} for "
                    f"num_hidden_layers={num_layers_int}: expected source_start + core_num_layers <= num_hidden_layers."
                )

        core_types = getattr(self, "loop_core_layer_types", None)
        if core_types is not None:
            core_types = [str(t) for t in core_types]
            if len(core_types) != core_n:
                raise ValueError(
                    f"loop_core_layer_types length ({len(core_types)}) must match loop_core_num_layers ({core_n})."
                )
            self.loop_core_layer_types = core_types

        if self.loop_stop_gradient_prelude and not self.loop_freeze_base_trunk:
            logger.warning(
                "loop_stop_gradient_prelude=True with loop_freeze_base_trunk=False will zero all gradients "
                "flowing into prelude layers [0, %d) while keeping them trainable.",
                insert,
            )

        resolved_src = self.resolved_loop_source_start_layer
        if interval > 1 and (insert % interval != 0 or core_n % interval != 0 or resolved_src % interval != 0):
            logger.warning(
                "Expanded loop core (insert=%d, core_layers=%d, source_start=%d) is not aligned to "
                "full_attention_interval=%d; hybrid linear/full attention cadence will shift.",
                insert,
                core_n,
                resolved_src,
                interval,
            )

    def _validate_shared_loop(self, num_loops: int, num_layers_int: int | None, interval: int) -> bool:
        """Validate shared-mode loop bounds; returns ``True`` when looping is inactive (early exit)."""
        start = getattr(self, "loop_start_layer", None)
        end = getattr(self, "loop_end_layer", None)
        if num_loops == 1:
            if (start is None) ^ (end is None):
                raise ValueError(
                    f"loop_start_layer ({start}) and loop_end_layer ({end}) must both be set or both be None."
                )
            return True
        if start is None or end is None:
            raise ValueError(
                f"num_loop_iterations={num_loops} > 1 requires both loop_start_layer and loop_end_layer to be set."
            )
        start, end = int(start), int(end)
        self.loop_start_layer, self.loop_end_layer = start, end
        if num_layers_int is not None:
            if not (0 <= start < end <= num_layers_int):
                raise ValueError(
                    f"Invalid loop range [{start}, {end}) for num_hidden_layers={num_layers_int}. "
                    "Expected 0 <= loop_start_layer < loop_end_layer <= num_hidden_layers."
                )
        elif not (0 <= start < end):
            raise ValueError(f"Invalid loop range [{start}, {end}). Expected 0 <= loop_start_layer < loop_end_layer.")
        if interval > 1 and (start % interval != 0 or (end - start) % interval != 0):
            logger.warning(
                "Loop block [%d, %d) is not aligned to full_attention_interval=%d; "
                "re-entering the loop will shift the hybrid linear/full attention cadence.",
                start,
                end,
                interval,
            )
        return False

    def validate_loop_config(self) -> None:
        """Validate and normalize Loop Transformer settings."""
        mode = str(getattr(self, "loop_mode", "shared") or "shared")
        if mode not in ("shared", "expanded"):
            raise ValueError(f"loop_mode must be 'shared' or 'expanded', got {mode!r}.")
        self.loop_mode = mode

        raw_num_loops = getattr(self, "num_loop_iterations", 1)
        num_loops = 1 if raw_num_loops is None else int(raw_num_loops)
        self.num_loop_iterations = num_loops
        if num_loops < 1:
            raise ValueError(f"num_loop_iterations must be >= 1, got {num_loops}.")

        self.loop_zero_init_residual_proj = bool(getattr(self, "loop_zero_init_residual_proj", True))
        self.loop_stop_gradient_prelude = bool(getattr(self, "loop_stop_gradient_prelude", False))
        self.loop_freeze_base_trunk = bool(getattr(self, "loop_freeze_base_trunk", False))
        self.loop_bypass_core = bool(getattr(self, "loop_bypass_core", False))
        reentry_mode = str(getattr(self, "loop_reentry_mode", "none") or "none")
        if reentry_mode not in ("none", "gated"):
            raise ValueError(f"loop_reentry_mode must be 'none' or 'gated', got {reentry_mode!r}.")
        self.loop_reentry_mode = reentry_mode
        self.loop_reentry_init_bias = float(getattr(self, "loop_reentry_init_bias", 0.0))
        aux_w = float(getattr(self, "loop_aux_step_loss_weight", 0.0))
        if not (0.0 <= aux_w < 1.0):
            raise ValueError(f"loop_aux_step_loss_weight must be in [0.0, 1.0), got {aux_w}.")
        self.loop_aux_step_loss_weight = aux_w

        num_layers = getattr(self, "num_hidden_layers", None)
        num_layers_int = None if num_layers is None else int(num_layers)
        interval = int(getattr(self, "full_attention_interval", 1) or 1)

        if mode == "expanded":
            self._validate_expanded_loop(num_layers_int, interval)
        elif self._validate_shared_loop(num_loops, num_layers_int, interval):
            return

        gate_type = str(getattr(self, "loop_gate_type", "scalar"))
        if gate_type not in ("scalar", "channel"):
            raise ValueError(f"loop_gate_type must be 'scalar' or 'channel', got {gate_type!r}.")
        self.loop_gate_type = gate_type

        kv_mode = str(getattr(self, "loop_kv_cache_mode", "separate"))
        if kv_mode not in ("separate", "hybrid_sliding_window"):
            raise ValueError(f"loop_kv_cache_mode must be 'separate' or 'hybrid_sliding_window', got {kv_mode!r}.")
        self.loop_kv_cache_mode = kv_mode
        kv_sw = int(getattr(self, "loop_kv_sliding_window", 128) or 0)
        if kv_mode == "hybrid_sliding_window" and kv_sw <= 0:
            raise ValueError(f"loop_kv_sliding_window must be > 0 in hybrid_sliding_window mode, got {kv_sw}.")
        self.loop_kv_sliding_window = kv_sw
        self.loop_kv_overlap = bool(getattr(self, "loop_kv_overlap", True))

        biases = getattr(self, "loop_gate_init_biases", None)
        if biases is not None:
            biases = [float(v) for v in biases]
            if len(biases) != num_loops:
                raise ValueError(
                    f"loop_gate_init_biases length ({len(biases)}) must match num_loop_iterations ({num_loops})."
                )
            self.loop_gate_init_biases = biases

    @property
    def resolved_loop_source_start_layer(self) -> int:
        """Starting base-trunk layer index cloned to initialize expanded ``loop_core_layers``."""
        explicit = getattr(self, "loop_source_start_layer", None)
        if explicit is not None:
            return int(explicit)
        insert = int(getattr(self, "loop_insert_layer", 0) or 0)
        core_n = int(getattr(self, "loop_core_num_layers", 0) or 0)
        num_layers = getattr(self, "num_hidden_layers", None)
        if num_layers is not None and core_n > 0:
            return max(0, min(insert, int(num_layers) - core_n))
        return max(0, insert)

    @property
    def resolved_loop_core_layer_types(self) -> list[str] | None:
        """Per-layer attention types for the expanded loop core (length ``loop_core_num_layers``)."""
        if str(getattr(self, "loop_mode", "shared") or "shared") != "expanded":
            return None
        core_n = getattr(self, "loop_core_num_layers", None)
        if core_n is None or int(core_n) <= 0:
            return None
        core_n = int(core_n)
        explicit = getattr(self, "loop_core_layer_types", None)
        if explicit is not None:
            return [str(t) for t in explicit]
        layer_types = getattr(self, "layer_types", None)
        if not layer_types:
            return None
        src_start = self.resolved_loop_source_start_layer
        if 0 <= src_start and src_start + core_n <= len(layer_types):
            return [str(layer_types[src_start + c]) for c in range(core_n)]
        return [str(layer_types[(src_start + c) % len(layer_types)]) for c in range(core_n)]

    def physical_layer_type(self, phys_idx: int) -> str | None:
        """Return the attention layer type for physical layer ``phys_idx`` (base or expanded core)."""
        layer_types = getattr(self, "layer_types", None)
        num_layers = int(getattr(self, "num_hidden_layers", 0) or (len(layer_types) if layer_types is not None else 0))
        if 0 <= phys_idx < num_layers:
            if layer_types is not None and phys_idx < len(layer_types):
                return str(layer_types[phys_idx])
            return None
        if str(getattr(self, "loop_mode", "shared") or "shared") == "expanded":
            core_types = self.resolved_loop_core_layer_types
            core_idx = phys_idx - num_layers
            if core_types is not None and 0 <= core_idx < len(core_types):
                return str(core_types[core_idx])
        return None

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return whether physical ``layer_idx`` uses standard full self-attention."""
        lt = self.physical_layer_type(layer_idx)
        return True if lt is None else lt == "full_attention"

    @property
    def is_looped(self) -> bool:
        """Whether this model executes a looped decoder core (shared or expanded)."""
        raw_num_loops = getattr(self, "num_loop_iterations", 1)
        num_loops = 1 if raw_num_loops is None else int(raw_num_loops)
        if str(getattr(self, "loop_mode", "shared") or "shared") == "expanded":
            core_n = getattr(self, "loop_core_num_layers", None)
            return (
                num_loops >= 1
                and getattr(self, "loop_insert_layer", None) is not None
                and core_n is not None
                and int(core_n) > 0
            )
        return (
            num_loops > 1
            and getattr(self, "loop_start_layer", None) is not None
            and getattr(self, "loop_end_layer", None) is not None
        )

    @property
    def resolved_loop_gate_init_biases(self) -> tuple[float, ...]:
        """Per-iteration initial sigmoid gate biases for shared or expanded looping."""
        raw_num_loops = getattr(self, "num_loop_iterations", 1)
        num_loops = 1 if raw_num_loops is None else int(raw_num_loops)
        biases = getattr(self, "loop_gate_init_biases", None)
        if biases is not None:
            return tuple(float(v) for v in biases)
        if str(getattr(self, "loop_mode", "shared") or "shared") == "expanded":
            return (0.0,) * num_loops if self.is_looped else ()
        if num_loops <= 1:
            return ()
        return (*([-5.0] * (num_loops - 1)), 5.0)

    @property
    def loop_layer_schedule(self) -> tuple[tuple[int, int], ...]:
        """Ordered ``(physical_layer_idx, loop_iteration)`` execution schedule."""
        num_layers = int(getattr(self, "num_hidden_layers", 0) or 0)
        if not self.is_looped:
            return tuple((idx, 0) for idx in range(num_layers))
        self.validate_loop_config()
        if str(getattr(self, "loop_mode", "shared") or "shared") == "expanded":
            insert = int(self.loop_insert_layer)  # type: ignore[arg-type]
            core_n = int(self.loop_core_num_layers)  # type: ignore[arg-type]
            schedule: list[tuple[int, int]] = [(idx, 0) for idx in range(0, insert)]
            for it in range(int(self.num_loop_iterations)):
                schedule.extend((num_layers + c, it) for c in range(core_n))
            schedule.extend((idx, 0) for idx in range(insert, num_layers))
            return tuple(schedule)
        start = int(self.loop_start_layer)  # type: ignore[arg-type]
        end = int(self.loop_end_layer)  # type: ignore[arg-type]
        schedule = [(idx, 0) for idx in range(0, start)]
        for it in range(int(self.num_loop_iterations)):
            schedule.extend((idx, it) for idx in range(start, end))
        schedule.extend((idx, 0) for idx in range(end, num_layers))
        return tuple(schedule)

    @property
    def num_cache_layers(self) -> int:
        """Number of inference KV-cache slots required (``len(loop_layer_schedule)`` when looped)."""
        return len(self.loop_layer_schedule) if self.is_looped else int(getattr(self, "num_hidden_layers", 0) or 0)

    @property
    def effective_layer_types(self) -> list[str] | None:
        """Per-cache-slot attention type schedule expanded over any looped layers."""
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None or not self.is_looped:
            return layer_types
        return [self.physical_layer_type(phys_idx) or "full_attention" for phys_idx, _ in self.loop_layer_schedule]

    @staticmethod
    def _fix_parent_kws(kw1, kw2):
        """Return a deep copy of ``kw1`` filled with any missing keys from ``kw2``."""
        result = copy.deepcopy(kw1)
        for k, v in kw2.items():
            result.setdefault(k, v)
        return result

    @property
    def runtime_sharding_resolver(self) -> RuntimeShardingResolver:
        """Build the canonical :class:`RuntimeShardingResolver` bound to this config's mesh and axis policy."""
        if not isinstance(getattr(self, "axis_policy", None), AxisPolicy):
            self.axis_policy = AxisPolicy.from_partition_axis(getattr(self, "partition_axis", None))
        if not isinstance(getattr(self, "partition_axis", None), PartitionAxis):
            self.partition_axis = self.axis_policy.to_partition_axis()
        mesh = self.mesh
        stage_rank_resolver = None
        physical_stages = int(getattr(mesh, "shape", {}).get("pp", 1))
        virtual_stages = int(getattr(self, "pipeline_virtual_stages", 1) or 1)
        if physical_stages > 1 and virtual_stages > 1:
            stage_rank_resolver = PipelineStageRankResolver(
                physical_stages=physical_stages,
                virtual_stages=virtual_stages,
                layout=str(getattr(self, "pipeline_stage_layout", "loop")),
            )
        return RuntimeShardingResolver(
            axis_policy=self.axis_policy,
            mesh=mesh,
            stage_rank_resolver=stage_rank_resolver,
        )

    def logical_axis_rules(
        self,
        *,
        mode: str | int | object = MODE_TRAIN,
        shape: tuple[int, ...] | object = NOT_GIVEN,
        overrides: LogicalAxisRules | None = None,
    ):
        """Open a SpectraX logical-axis-rules context scoped to this config's policy and mesh."""
        return self.runtime_sharding_resolver.logical_axis_rules(mode=mode, shape=shape, overrides=overrides)

    @property
    def partition_manager(self) -> RuntimeShardingResolver:
        """Compatibility alias returning :attr:`runtime_sharding_resolver`."""
        return self.runtime_sharding_resolver

    __hash__ = hash_fn


EasyDeLBaseConfig.__init__.__signature__ = _build_base_signature(_INIT_PARAM_NAMES, use_not_given=False)  # type: ignore[attr-defined]
EasyDeLBaseConfig.add_basic_configurations.__signature__ = _build_base_signature(  # type: ignore[attr-defined]
    _ADD_BASIC_PARAM_NAMES, use_not_given=True
)
EasyDeLBaseConfig.__init__.__doc__ = EasyDeLBaseConfig.__doc__
EasyDeLBaseConfigDict.__doc__ = EasyDeLBaseConfig.__init__.__doc__
