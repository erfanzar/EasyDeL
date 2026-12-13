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

This module provides the foundational configuration system for all EasyDeL models,
extending HuggingFace's PretrainedConfig with EasyDeL-specific features like
attention mechanisms, quantization, gradient checkpointing, and hardware optimization.

Classes:
    EasyDeLBaseConfig: Main configuration class with all EasyDeL features
    EasyDeLBaseConfigDict: Simplified dictionary-based configuration

Key Features:
    - Multiple attention mechanism support (flash, ring, etc.)
    - Quantization configuration
    - Gradient checkpointing policies
    - Scan and runtime sharding controls
    - RoPE (Rotary Position Embedding) configuration
    - Custom kernel support

Example:
    >>> from easydel.infra import EasyDeLBaseConfig
    >>> config = EasyDeLBaseConfig(
    ...     hidden_size=768,
    ...     num_attention_heads=12,
    ...     attention_mechanism="flash",
    ...     gradient_checkpointing_policy="",
    ...     scan_layers=True,
    ... )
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

# .venv/lib/python3.13/site-packages/transformers/configuration_utils.py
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

# Index file for sharded PyTorch model weights.
WEIGHTS_INDEX_NAME = "pytorch_model.bin.index.json"

TF2_WEIGHTS_NAME = "tf_model.h5"

# Index file for sharded TensorFlow 2 model weights.
TF2_WEIGHTS_INDEX_NAME = "tf_model.h5.index.json"

TF_WEIGHTS_NAME = "model.ckpt"

SAFE_WEIGHTS_NAME = "model.safetensors"

# Index file for sharded SafeTensors format model weights.
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"

# Configuration file for feature extractors/preprocessors.
FEATURE_EXTRACTOR_NAME = "preprocessor_config.json"

# Alias for feature extractor config (image processors use same file).
IMAGE_PROCESSOR_NAME = FEATURE_EXTRACTOR_NAME

# Configuration file for multi-modal processors.
PROCESSOR_NAME = "processor_config.json"

# Configuration file for chat templates.
CHAT_TEMPLATE_NAME = "chat_template.json"

# Configuration file for generation parameters.
GENERATION_CONFIG_NAME = "generation_config.json"

MODEL_CARD_NAME = "modelcard.json"

DEFAULT_MOE_METHOD = "fused_moe"

# Whether to treat experts as tensor-parallel by default.
EXPERT_TP_MODE = False

# Whether FSDP axis is folded into expert-parallel axis by default.
FSDP_IS_EP_BOUND = True

# Whether sequence-parallel axis is folded into expert-parallel axis by default.
SP_IS_EP_BOUND = False

# Whether to use ring topology for expert dispatch by default.
RING_EXPERTS = False

_REMOVED_BASE_CONFIG_KEYS = frozenset(
    {
        "hardware_abstraction",
        "pallas_m_block_size",
        "pallas_k_block_size",
        "pallas_n_block_size",
    }
)

_LOOP_CONFIG_KEYS = frozenset(
    {
        "loop_mode",
        "loop_start_layer",
        "loop_end_layer",
        "loop_insert_layer",
        "loop_core_num_layers",
        "loop_source_start_layer",
        "loop_core_layer_types",
        "num_loop_iterations",
        "loop_gate_type",
        "loop_gate_init_biases",
        "loop_use_iteration_embedding",
        "loop_gate_stochastic_rounding",
        "loop_kv_cache_mode",
        "loop_kv_sliding_window",
        "loop_kv_overlap",
        "loop_zero_init_residual_proj",
        "loop_stop_gradient_prelude",
        "loop_freeze_base_trunk",
        "loop_bypass_core",
        "loop_reentry_mode",
        "loop_reentry_init_bias",
        "loop_aux_step_loss_weight",
    }
)

# Instance flag set once ``EasyDeLBaseConfig.__init__`` finishes; afterwards late
# ``rope_theta`` / ``partial_rotary_factor`` assignments are mirrored into the flat
# ``rope_parameters`` dict. Runtime-only: never serialized.
_ROPE_FIELDS_SYNCED_ATTR = "_rope_fields_synced"


def is_remote_url(url_or_filename: str) -> bool:
    """Return whether the given path is an HTTP(S) URL.

    Args:
        url_or_filename: Candidate string that may be a URL or a local path.

    Returns:
        bool: ``True`` if the input parses as an ``http://`` or ``https://``
        URL, ``False`` otherwise (including when parsing fails).
    """
    try:
        return urlparse(url_or_filename).scheme in {"http", "https"}
    except Exception:
        return False


def download_url(url: str, cache_dir: str | None = None) -> str:
    """Download a URL into a content-addressed cache and return the local path.

    Uses an SHA-256 of the URL as the cache filename to avoid re-downloading.

    Args:
        url: Remote URL to fetch.
        cache_dir: Optional cache directory; defaults to the Hugging Face hub
            cache (``HF_HUB_CACHE``).

    Returns:
        str: Local filesystem path to the cached download.
    """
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
    """Derive flattened mesh shape and axis names for expert-parallel layouts.

    Args:
        mesh: JAX device mesh to extract dimensions from.
        pm: Runtime sharding resolver instance for axis name resolution.
        fsdp_is_ep_bound: Whether to fold FSDP axis into expert-parallel axis.
        sp_is_ep_bound: Whether to fold sequence-parallel axis into expert-parallel axis.

    Returns:
        Tuple of ((dp_size, ep_size, tp_size), (dp_name, ep_name, tp_name)) containing
        the flattened mesh dimensions and corresponding axis names.
    """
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
        """Bind a physical mesh axis to a logical group, multiplying its size.

        Args:
            axis_name: Physical mesh axis name (or ``None`` to skip).
            group: Target logical group, one of ``"dp"``, ``"ep"``, or
                ``"tp"``.

        Returns:
            None. ``assigned_axes`` and ``size_by_group`` from the enclosing
            scope are updated in-place.
        """
        if axis_name is None:
            return

        existing_group = assigned_axes.get(axis_name)
        if existing_group is not None:
            return

        assigned_axes[axis_name] = group
        size_by_group[group] *= axis_sizes.get(axis_name, 1)

    # Give dedicated TP/EP axes priority, then place DP and any bound axes.
    # This keeps the folded mesh shape valid when multiple semantic roles alias
    # the same physical mesh dimension.
    assign_axis(tpname, "tp")
    assign_axis(epname, "ep")
    assign_axis(dpname, "dp")
    assign_axis(fsdpname, "ep" if fsdp_is_ep_bound else "dp")
    assign_axis(spname, "ep" if sp_is_ep_bound else "dp")

    odpsize = size_by_group["dp"]
    epsize = size_by_group["ep"]
    otpsize = size_by_group["tp"]
    return (odpsize, epsize, otpsize), (dpname, epname, tpname)


def _resolve_eformer_axis(axis: str | list[str], manager: RuntimeShardingResolver):
    """Resolve logical axis name(s) to the concrete mesh axis names for training.

    Axis labels such as ``"tp"`` or ``"ep"`` are symbolic and need to be translated
    into the actual mesh axis names chosen by the runtime sharding resolver. This helper
    keeps the caller agnostic to how axes are laid out on the physical device mesh.

    Args:
        axis: Single axis name or a list/tuple of axis names to resolve (for example
            ``"tp"``, ``"ep"``, ``"dp"``, ``"fsdp"``, ``"sp"``).
        manager: Runtime sharding resolver that owns the axis resolution rules.

    Returns:
        Resolved axis name(s). A string is returned for a single input, otherwise a
        list preserving the provided order.

    Example:
        >>> _resolve_eformer_axis("tp", runtime_sharding_resolver)
        >>> _resolve_eformer_axis(["tp", "ep"], runtime_sharding_resolver)
    """
    was_list = isinstance(axis, (list, tuple))
    if not was_list:
        axis = [axis]
    out = manager.paxis.resolve_axis(axes=axis, mode=MODE_TRAIN)
    if not was_list:
        return out[0]
    return out


def extract_commit_hash(resolved_file: str | None, commit_hash: str | None) -> str | None:
    """Extracts the git commit hash from a HuggingFace cache file path.

    When models are downloaded from HuggingFace Hub, they're cached locally with paths
    containing the commit hash in the format: `.../snapshots/<commit_hash>/...`.
    This function extracts that hash for tracking model versions.

    Args:
        resolved_file: Path to the resolved cache file. If None or if commit_hash
            is already provided, returns the existing commit_hash immediately.
        commit_hash: Existing commit hash if already known. If provided, this
            function returns it without parsing the file path.

    Returns:
        The extracted commit hash string (40-character hex), or None if:
        - No file path is provided
        - The path doesn't contain a snapshots directory
        - The extracted string doesn't match git commit hash format

    Example:
        >>> path = "/cache/snapshots/abc123def456.../model.safetensors"
        >>> commit_hash = extract_commit_hash(path, None)
        >>> # commit_hash = "abc123def456..." if valid
    """
    if resolved_file is None or commit_hash is not None:
        return commit_hash
    resolved_file = str(ePath(resolved_file).as_posix())
    search = re.search(r"snapshots/([^/]+)/", resolved_file)
    if search is None:
        return None
    commit_hash = search.groups()[0]
    return commit_hash if REGEX_COMMIT_HASH.match(commit_hash) else None


def set_attrs_smartly(self, attr_name: str, default: tp.Any, new_attr: tp.Any):
    """Sets attributes intelligently with default values and optional updates.

    This helper function provides smart attribute management:
    1. If the attribute doesn't exist, sets it to the default value
    2. If new_attr is provided (not NOT_GIVEN sentinel), updates the attribute

    This pattern allows configuration classes to have default values while
    supporting explicit overrides through constructor parameters.

    Args:
        self: The object to set the attribute on.
        attr_name: Name of the attribute to set/update.
        default: Default value to use if the attribute doesn't exist yet.
        new_attr: New value to set if provided. If equal to NOT_GIVEN sentinel,
            the existing value (or default) is preserved.

    Example:
        >>> config = SomeConfig()
        >>> set_attrs_smartly(config, "hidden_size", 768, 1024)
        >>> # config.hidden_size = 1024 (updated)
        >>>
        >>> set_attrs_smartly(config, "num_layers", 12, NOT_GIVEN)
        >>> # config.num_layers = 12 (default, since NOT_GIVEN)
    """
    if not hasattr(self, attr_name):
        setattr(self, attr_name, default)
    if new_attr is not NOT_GIVEN:
        setattr(self, attr_name, new_attr)


def _positive_int_or_none(name: str, value: tp.Any) -> int | None:
    """Validate an optional positive integer config field (``None`` passes through).

    Args:
        name: Field name used in the error message.
        value: Candidate value.

    Returns:
        ``value`` as a Python ``int``, or ``None``.

    Raises:
        TypeError: If ``value`` is not an integer (``bool`` and floats are rejected rather than truncated).
        ValueError: If ``value`` is not positive.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int when provided, got {type(value).__name__}: {value!r}")
    if int(value) <= 0:
        raise ValueError(f"`{name}` must be positive when provided.")
    return int(value)


def _non_negative_int_or_none(name: str, value: tp.Any) -> int | None:
    """Validate an optional non-negative integer config field (``None`` passes through).

    Args:
        name: Field name used in the error message.
        value: Candidate value.

    Returns:
        ``value`` as a Python ``int``, or ``None``.

    Raises:
        TypeError: If ``value`` is not an integer (``bool`` and floats are rejected rather than truncated).
        ValueError: If ``value`` is negative.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int when provided, got {type(value).__name__}: {value!r}")
    if int(value) < 0:
        raise ValueError(f"`{name}` must be non-negative when provided.")
    return int(value)


def _one_of(name: str, value: tp.Any, choices: tuple[str, ...]) -> str:
    """Validate a string config field against its allowed values.

    Args:
        name: Field name used in the error message.
        value: Candidate value.
        choices: Allowed values.

    Returns:
        ``value``.

    Raises:
        ValueError: If ``value`` is not one of ``choices``.
    """
    if value not in choices:
        raise ValueError(f"`{name}` must be one of {choices}, got {value!r}.")
    return value


def _optional_one_of(name: str, value: tp.Any, choices: tuple[str, ...]) -> str | None:
    """Validate an optional string config field against its allowed values (``None`` = automatic).

    Args:
        name: Field name used in the error message.
        value: Candidate value.
        choices: Allowed values.

    Returns:
        ``value``, or ``None``.

    Raises:
        ValueError: If ``value`` is neither ``None`` nor one of ``choices``.
    """
    return None if value is None else _one_of(name, value, choices)


def _positive_int(name: str, value: tp.Any) -> int:
    """Validate a required positive integer config field.

    Args:
        name: Field name used in the error message.
        value: Candidate value.

    Returns:
        ``value`` as a Python ``int``.

    Raises:
        TypeError: If ``value`` is not an integer (``None``, ``bool`` and floats are rejected).
        ValueError: If ``value`` is not positive.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an int, got {type(value).__name__}: {value!r}")
    if int(value) <= 0:
        raise ValueError(f"`{name}` must be positive, got {value!r}.")
    return int(value)


def _optional_bool(name: str, value: tp.Any) -> bool | None:
    """Validate a tri-state config flag (``None`` = automatic).

    Args:
        name: Field name used in the error message.
        value: Candidate value.

    Returns:
        ``value`` as a Python ``bool``, or ``None``.

    Raises:
        TypeError: If ``value`` is neither ``None`` nor a boolean.
    """
    if value is None:
        return None
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"`{name}` must be True, False or None, got {type(value).__name__}: {value!r}")
    return bool(value)


#: Settings whose default is ``None`` (decided where each one is read), each with the default it had before. Configs
#: saved then store that value; ``EasyDeLBaseConfig.from_dict`` loads it as ``None``.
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

#: Settings whose default changed from an earlier release. Configs saved before
#: that change store the old default via ``to_diff_dict()``; loading them without
#: an explicit override resets those keys to the current default.
_LEGACY_SAVED_DEFAULTS: dict[str, tuple[bool | str, bool | str]] = {
    "sp_is_ep_bound": (True, SP_IS_EP_BOUND),
}


@auto_pytree
class EasyMethod:
    """Constants for EasyDeL operation modes.

    Defines the different modes in which EasyDeL models can operate.

    Attributes:
        TRAIN: Training mode for model optimization.
        SERVE: Serving mode for inference.
        EVAL: Evaluation mode (alias for serve).
        CONVERT: Conversion mode for model format changes.
    """

    TRAIN: str = "train"
    SERVE: str = "serve"
    EVAL: str = "serve"
    CONVERT: str = "convert"


warnings.filterwarnings(
    "ignore",
    message="Passing `gradient_checkpointing` to a config initialization is deprecated",  # EasyDeL will handle this
)


warnings.filterwarnings("ignore", message="You are using a model of type")
warnings.filterwarnings("ignore", message="Some donated buffers were not usable:")


class EasyDeLBaseConfigDict(tp.TypedDict, total=False):
    """Typed dictionary mirror of :class:`EasyDeLBaseConfig`'s constructor surface.

    Every field is the keyword-style override you can pass to
    ``EasyDeLBaseConfig.__init__`` (and equivalently to
    :meth:`eLargeModel.update_module` via ``Unpack[EasyDeLBaseConfigDict]``)
    to configure sharding, attention kernels, MoE kernels, RoPE caches, and
    quantization without subclassing the config. All keys are ``NotRequired``
    so callers may supply only the fields they wish to override; missing
    fields keep their constructor defaults defined on
    :class:`EasyDeLBaseConfig`.

    Attributes:
        sharding_axis_dims: Per-axis device counts for the model mesh, in the
            canonical ``(pp, dp, fsdp, ep, tp, sp)`` order. ``-1`` consumes all
            remaining devices on that axis.
        sharding_dcn_axis_dims: Optional outer (DCN-slice) mesh sizes for
            multi-host / multi-slice topologies; ``None`` keeps a single-slice
            mesh.
        sharding_axis_names: Logical names for each mesh axis. Must agree in
            length with ``sharding_axis_dims``.
        attn_mechanism: Attention implementation used during training/forward
            passes (e.g. ``"flash_attn2"``, ``"ring"``, ``"vanilla"``).
        decode_attn_mechanism: Attention implementation used during
            autoregressive decoding. ``None`` re-uses ``attn_mechanism``.
        mla_attn_mechanism: MLA-specific attention override; ``"auto"`` lets
            EasyDeL pick the best MLA kernel for the current platform.
        mla_attn_dtype: Activation dtype for MLA attention. ``None`` falls back
            to ``attn_dtype``. A saved value equal to the saved ``attn_dtype``
            loads as ``None`` (see :meth:`_unpin_saved_mla_dtypes`), so pin a
            different dtype, or pass it again when loading, to keep it fixed.
        mla_attn_softmax_dtype: Softmax accumulator dtype for MLA attention.
            ``None`` falls back to ``attn_softmax_dtype``; loads like
            ``mla_attn_dtype``.
        blocksize_k: Key-axis block size used by tiled attention kernels.
        blocksize_q: Query-axis block size used by tiled attention kernels.
        blocksize_b: Batch/block tile size used by some attention backends.
        moe_tiling_size_batch: Batch tile size used by MoE GEMM kernels.
        moe_tiling_size_seqlen: Sequence-axis tile size used by MoE GEMM
            kernels.
        moe_tiling_size_dim: Hidden-dim tile size used by MoE GEMM kernels.
        partition_axis: ``PartitionAxis`` instance describing how logical model
            tensors map onto the named mesh axes.
        axis_policy: Optional ``AxisPolicy`` (or dict that constructs one)
            controlling EasyDeL's semantic-axis sharding scope.
        use_sharded_kv_caching: When True, KV-cache tensors are sharded across
            mesh axes instead of replicated.
        use_sharding_constraint: When True, EasyDeL inserts explicit
            ``with_sharding_constraint`` calls during forward construction.
        backend: Explicit JAX backend (``"tpu"``, ``"gpu"``, ``"cpu"``).
            ``None`` defers to ``jax.default_backend()``.
        platform: Hardware/kernel platform hint (e.g. ``"triton"``, ``"pallas"``,
            ``"jax"``). ``None`` selects the platform-default.
        easy_method: Workflow context tag — one of ``"train"``, ``"serve"``,
            ``"convert"``. Some kernels and code paths branch on this.
        bits: Optional bit-width for weight quantization. ``None`` disables.
        scan_ring_attention: Use scanned ring-attention implementation when
            available.
        scan_attention_layers: Apply ``jax.lax.scan`` over attention blocks to
            trade compute for memory.
        scan_layers: Apply ``jax.lax.scan`` over identical model layers.
            Models that opt in expose a stack-of-layers pytree.
        collective_matmul_impl: Engine for explicit-collective parallel
            matmuls installed via ``wire_distributed_matmul()`` —
            ``"auto"`` (default; best measured engine, with a decline
            protocol falling back to the GSPMD einsum), ``"none"``,
            ``"xla"``, or ``"pallas_ring"``.
        pipeline_stage_regions: When True, partition the forward graph into
            pipeline regions according to declared stage boundaries.
        pipeline_virtual_stages: Number of virtual pipeline stages per
            physical stage (interleaved 1F1B / loop schedules).
        pipeline_stage_layout: Layout strategy for assigning layers to
            pipeline stages (``"contiguous"``, ``"interleaved"``, ``"loop"``).
        pipeline_terminal_stage_layer_reserve: Extra logical layer slots reserved
            for the terminal stage's non-transformer work (norm, LM head, loss)
            when assigning transformer layers to PP stages.
        use_scan_mlp: Apply ``jax.lax.scan`` over MLP rows to save memory.
        scan_mlp_chunk_size: Chunk size used when scanning MLPs.
        sequence_axis_name: Logical mesh axis name treated as the sequence /
            attention axis.
        gradient_checkpointing: Gradient-checkpointing policy enum/string used
            by SpectraX remat. ``"none"`` disables checkpointing.
        gradient_checkpointing_targets: Optional list of submodule labels to
            include or exclude from selective checkpointing.
        kv_cache_quantization_config: Quantization config applied to KV-cache
            tensors. ``None`` disables KV-cache quantization.
        kv_cache_sharding_sequence_axis_name: Mesh axis (or tuple of axes)
            used when sharding KV pages along the sequence dimension.
        use_qmm_best_config: Whether quantized matmul kernels should request
            ejkernel's tuned block configuration.
        qmm_platform_override: Force a specific quantized-matmul platform
            (``"pallas"``, ``"xla"``, ``"triton"``). ``None`` keeps the
            platform-default.
        qmm_tpu_path_override: Force a specific quantized-matmul TPU code
            path (``"hybrid"``, ``"packed"``, ``"predecode"``). ``None`` keeps
            the default.
        flash_attention_backward_pass_impl: Backend used for the flash
            attention backward kernel (``"triton"`` or ``"xla"``).
        attn_dtype: Dtype used for attention activations. Defaults to
            ``bfloat16``.
        kvdtype: Dtype used for stored KV pages. ``None`` re-uses
            ``attn_dtype``.
        attn_softmax_dtype: Dtype used for the softmax accumulator inside
            attention. Defaults to ``float32`` for numerical stability.
        fcm_max_ratio: Upper bound on the forgetful-causal-mask sampling
            ratio used during training augmentation.
        fcm_min_ratio: Lower bound on the forgetful-causal-mask sampling
            ratio used during training augmentation.
        use_expert_tensor_mode: Treat the expert axis as an additional
            tensor-parallel axis (Mixtral-style sharding).
        moe_method: Mixture-of-experts dispatch implementation (e.g.
            ``"gmm"``, ``"ragged"``).
        moe_force_xla_gmm: Force XLA grouped-matmul kernels for MoE even when
            fused Pallas/Triton kernels are available.
        use_ring_of_experts: Use ring-topology dispatch for MoE expert
            communication.
        fsdp_is_ep_bound: Fold the FSDP axis into the expert axis when
            building the per-stage expert mesh.
        sp_is_ep_bound: Fold the sequence-parallel axis into the expert axis
            when building the per-stage expert mesh (default ``False``). Keep
            disabled when using sequence parallelism (``sp > 1``) so MoE layers
            preserve sequence sharding instead of unsharding tokens over ``sp``.
        moe_chunk_size: Token chunk size of the fused-MoE dispatch pipeline. The per-shard token stream inside the
            fused MoE ``shard_map`` is processed in chunks of this many tokens under a gradient-checkpointed scan,
            capping the peak dispatch buffer at ``moe_chunk_size * num_experts_per_tok * hidden_size`` elements per
            core regardless of batch/sequence size. ``0`` keeps the single-pass dispatch. ``None`` (default) decides
            per call: on TPU outside inference mode, on the regular dispatch (not ``moe_ep_carries_batch``, not
            ``moe_local_expert_ffn``), a shard whose single-pass dispatch buffer exceeds 2 GiB runs in the fewest
            equal chunks of at most 2 GiB (:func:`easydel.layers.moe.auto_moe_chunk_size`); every other call keeps
            the single pass.
        moe_defer_tp_reduce: In the chunked fused-MoE dispatch (see ``moe_chunk_size``; tp > 1, ep == 1, no ring,
            no down-projection bias), apply the tensor-parallel ``psum_scatter`` to the combined ``[chunk, H]``
            output instead of the top-k-expanded ``[chunk * top_k, H]`` rows. The combine is linear, so only the
            summation order changes while the reduction moves ``1 / top_k`` of the bytes. Under inference mode
            only, it also switches the single-pass dispatch with tokens replicated over the expert axis
            (no ring / expert-tensor mode / ep-carries-batch, no down-projection bias) to one sort per layer, an
            expert FFN and combine over this shard's local (token, expert) rows only (in static row windows, see
            ``moe_local_ffn_window_rows``) and a single reduction of the combined ``[tokens, H]`` partial over
            (ep, tp). ``True`` applies both wherever their conditions hold and warns once where they do not;
            ``False`` keeps both off. ``None`` (default) applies the chunked one on TPU wherever its conditions hold
            and the inference-mode one wherever its conditions hold with an expert axis of more than one device (at
            ep == 1 it measured neutral), and skips both silently elsewhere. A saved ``false`` loads as ``None`` (see
            :meth:`from_dict`).
        moe_row_gather_kernel: In the fused-MoE path, run the token dispatch gather and the expert-output
            unsort + top-k combine through the ejkernel Pallas TPU row-gather kernels (``moe_row_gather`` /
            ``moe_row_gather_sum``) instead of XLA gathers. Forward dispatch is bit-identical; the combine
            accumulates in fp32 like the XLA path. Needs TPU, bfloat16 rows with a hidden width that is a multiple
            of 2048 and ``tokens * top_k`` a multiple of 1024; first-order reverse mode only. ``None`` (default)
            uses the kernels wherever they apply and the XLA path elsewhere; ``True`` also warns once where they do
            not apply; ``False`` keeps the XLA path (needed for forward-mode or higher-order derivatives). A saved
            ``false`` loads as ``None``.
        moe_shared_expert_fused_kernel: Serving only (inference mode, TPU): run the W8A8 shared expert folded into
            the inference-mode ``moe_defer_tp_reduce`` dispatch as eJKernel's ``shared_expert_w8a8`` Pallas kernel
            instead of two XLA int8 ragged dots. Opt-in (default ``False``) and APPROXIMATE: bitwise equal to the
            XLA composition in a standalone program, but not in the served graph, where XLA fuses that glue
            differently (measured on v5p: max |d| 0.08 on the shared-expert rows).
        moe_prefill_bf16_ep_reduce: Serving only (inference mode, prefill layout): the deferred MoE dispatch's
            expert-axis reduce-scatter moves activation-dtype rows (the TP reduction rounded once) instead of fp32,
            halving its cross-host bytes. Opt-in (default ``False``) and APPROXIMATE.
        moe_decode_matmul_combine: Serving only (inference mode, decode layout): when the deferred MoE dispatch
            combines through the XLA ``moe_row_gather_sum`` entry in one row window, it sums each token's weighted
            expert rows as one fp32 matmul (a ``[tokens, rows]`` weight matrix with up to ``k`` nonzeros per row,
            ``Precision.HIGHEST``) instead of a row gather, select and sum over ``k``. Opt-in (default ``False``) and
            APPROXIMATE: the fp32 summation order differs from the gather-sum's.
        moe_decode_fused_segment_kernel: Serving only (inference mode, decode layout, TPU): the deferred MoE
            dispatch runs one expert shard's whole decode segment between the router's top-k and the MoE output
            all-reduce (active-expert list, row quantization, W8A8 gate/up, combine, down, top-k weighting and the
            folded W8A8 shared expert) as one eJKernel ``moe_decode_fused_w8a8`` Pallas kernel instead of ~45 XLA
            ops. Needs int8 routed experts with 8-bit activations, no biases and a declared routed combine
            (``fused_act_name`` on the expert module). Opt-in (default ``False``) and APPROXIMATE: the expert sum
            order and in-kernel float32 lowering differ from the XLA dispatch.
        moe_local_expert_ffn: In expert tensor mode (experts sharded over tp), run each shard's own experts over
            its tp-replicated tokens through ejkernel's ``moe_local_ffn`` op: one custom VJP over dropless dynamic
            row windows (empty windows are skipped) with in-place weight gradients, then reduce-scatter the partial
            sums over tp on the hidden dim. ``moe_chunk_size`` sets its token chunk.
            The op picks its own kernels (Pallas TPU row gathers and grouped matmuls on TPU, XLA under
            ``moe_force_xla_gmm`` or elsewhere), and it always reduces the combined ``[tokens, H]`` output, so
            ``moe_row_gather_kernel``, ``moe_defer_tp_reduce`` and the ``moe_tiling_size_*`` tiles do not apply on
            this path. Warns once and keeps the regular dispatch where it cannot run (expert tensor mode off,
            quantized kernels, biases, ungated experts, ring of experts, ...). Default ``False``.
        moe_local_ffn_window_rows: Rows per ``moe_local_expert_ffn`` row window; ``None`` picks ``9/8`` of a
            chunk's expected local rows (rounded up to the kernel's 1024-row step on TPU). Also sizes the local-row
            windows of the inference-mode ``moe_defer_tp_reduce`` dispatch; there ``None`` picks ``5/4`` of one
            expert shard's expected ``tokens * top_k / ep`` local rows rounded up to 1024, and no windows when that
            covers all ``tokens * top_k`` rows. Later windows run only while local rows remain (dropless).
        moe_fsdp_shard_expert_weights: Shard the expert (leading) dimension
            of MoE expert weights over the FSDP axis at rest and all-gather
            them over FSDP inside the fused-MoE ``shard_map`` right before
            use (ZeRO-3 style). Only takes effect when the FSDP axis is not
            expert-bound (``fsdp_is_ep_bound=False``). In expert tensor mode
            the FSDP axis shards each expert kernel's second (feature)
            dimension instead (expert counts rarely divide tp * fsdp).
            Default ``False``.
        moe_ep_carries_batch: Shard the token batch over the expert axis as
            well (MaxText-style "ep carries batch"). Activations resolve the
            logical BATCH axis to ``(fsdp, dp, ep)`` instead of
            ``(fsdp, dp)``, and the fused-MoE dispatch sends each token to
            the expert shard that owns its expert via a ragged all-to-all
            (dispatch + combine) instead of replicating the batch over ep
            and computing at home. Cuts per-core MoE dispatch buffers and
            non-MoE activation memory by the ep degree at the cost of two
            ragged all-to-alls per MoE layer. Only takes effect when
            ``ep > 1``, ``use_ring_of_experts=False``,
            ``fsdp_is_ep_bound=False`` and either ``sp_is_ep_bound=False`` or
            a size-1 sp axis, on the SPMD stage-mesh path, with ``n_routed_experts`` divisible by ep
            and the batch divisible by ``dp*fsdp*ep``. Default ``False``.
        moe_batch_axes_follow_resolver: Name the fused-MoE ``shard_map`` batch
            axes in the runtime resolver's ``HiddenStateSharding`` order (fsdp
            mapped to ep when ``fsdp_is_ep_bound``) so the block-boundary specs
            match the residual stream and GSPMD emits no whole-shard
            collective-permute at MoE entry/exit. Default ``False``.
        gather_shared_projection_input: All-gather a hidden state that several column-parallel projections read
            (for example the KDA ``q/k/v``, beta and gate projections) over tensor parallelism once, so the
            rematerialized backward does not re-gather it for every projection's weight gradient (see
            :func:`easydel.layers.linears.gather_shared_input`). Projections keep their own module calls (quantized /
            LoRA layers unaffected) and parameters and checkpoints do not change; layers that do not call the helper
            ignore the flag. ``None`` (default) leaves the choice to those layers: gathered in inference mode wherever
            the input is sharded on its feature axis, not gathered in training (as with ``False``). A saved ``false``
            loads as ``None`` (see :meth:`from_dict`).
        kda_chunk_impl: Chunked (multi-token) implementation of every Kernel Delta Attention layer
            (:class:`easydel.layers.linear_attention.KernelDeltaAttention`: Kimi-Linear, GLM-5-Next):
            ``"scan"`` (XLA per-channel chunk scan) or ``"kda_chunk"`` (fused ejkernel ``kda_chunk`` kernel; Pallas
            forward + backward on TPU, its XLA implementation elsewhere). ``None`` (default) picks ``"kda_chunk"``
            where its Pallas TPU path runs (a bounded gate, 128-wide heads, a power-of-two chunk of 8 to 128 tokens)
            and ``"scan"`` elsewhere (see :func:`easydel.layers.linear_attention.resolve_kda_chunk_impl`). A saved
            ``"scan"`` loads as ``None``.
        kda_chunk_precision: Precision of the non-inverse dots of ``kda_chunk_impl="kda_chunk"``: ``"highest"`` or
            ``"default"`` (bf16 MXU passes). Default ``"highest"``.
        kda_serving_ep_split: Serving only (eSurge KDA cache views): split the heads of every Kernel Delta Attention
            layer (GLM-5-Next, Kimi-Linear) over the head (tensor-parallel) axis and the expert-parallel axis together,
            head axis major. The expert-parallel axis otherwise only replicates KDA, so every expert-parallel group
            runs the same heads; with the split each device advances ``heads / (tp * ep)`` heads and holds that share
            of the conv windows and recurrent states, the layer input is gathered over tp once and ``o_proj``'s partial
            sums are reduced over all ``tp * ep`` devices. Used only when the expert-parallel axis has more than one
            device and ``tp * ep`` divides the head count; training and non-eSurge caches never split. ``True``
            splits where it can and warns once where the heads do not divide; ``None`` (default) splits where it can,
            silently otherwise; ``False`` never splits. A saved ``false`` loads as ``None`` (see :meth:`from_dict`).
        kda_replicate_gate_low_rank: Store the two low-rank gate input projections of every Kernel Delta Attention
            layer (``f_a_proj`` and ``g_a_proj``, ``hidden_size x gate_low_rank_dim`` each) replicated instead of
            column-parallel. Every device then computes the whole low-rank inputs that ``f_b_proj`` / ``g_b_proj``
            read, so eSurge's head-split steps (``kda_serving_ep_split``) no longer all-gather the pair in every layer
            (GLM-5.3-Flash at ep8 x tp8, cc=128 decode: 34 such all-gathers per step, 0.63 ms). Each output column is
            the same dot product as before (recurrent states unchanged; layer outputs may differ by bf16 rounding
            from a different accumulation order); the cost is ``2 * hidden_size * gate_low_rank_dim`` more parameters per
            device per layer (GLM-5.3-Flash: 2 MiB per layer, 68 MiB over its 34 KDA layers). Default ``False``.
        kda_fused_decode_kernel: Serving only: run every eSurge KDA pure-decode step (conv window update, conv, SiLU,
            L2 norm, recurrence) as eJKernel's fused ``ragged_kda_conv_decode`` Pallas TPU kernel instead of the XLA conv
            glue plus the ``ragged_kda_decode`` kernel. Opt-in (default ``False``): the kernel matches the glue bit for
            bit in a standalone program, but a 16-chip serve was not bitwise (it passed the bf16 quality gate).
        hc_prefill_fused_kernels: Serving only (inference mode, TPU, more than 128 tokens per device): run each
            manifold hyper-connection site's stream projection, gates + collapse and residual write as eJKernel's
            ``mhc_prefill_project`` / ``mhc_prefill_read`` / ``mhc_prefill_write`` Pallas kernels instead of the XLA
            ops. Opt-in (default ``False``) and APPROXIMATE: the projection, its sum of squares and the write
            accumulate in another order, so outputs differ from the XLA path by bf16 rounding.
        decode_allreduce_bf16_wire: Serving only (inference mode, decode layout): the eSurge decode reductions that
            sum fp32 partials over every expert-parallel and tensor-parallel device (the deferred MoE dispatch's
            replicated output and the head-split KDA ``o_proj``) round each device's partial to the activation dtype
            before the all-reduce, so the collective moves and adds activation-dtype values. Opt-in (default
            ``False``) and APPROXIMATE: the partial sums are rounded before they are added.
        index_scoring_kernel: Dense multi-query scoring of every learned sparse-attention indexer that has a fused
            path (GLM-5-Next's pooled indexer, DeepSeek-V4's compressed and DeepSeek-V4.1's shared-key indexers):
            ``"xla"`` (per-head logits as XLA ops) or ``"pallas"`` (the fused ``indexer_scores`` operation; Pallas
            on TPU, its XLA reference elsewhere). Indexers without a fused path (GLM-MoE-DSA's token indexer, the
            block-max and block-top-k indexers) keep ``"xla"`` and warn once when ``"pallas"`` is set. ``None``
            (default) picks ``"pallas"`` on TPU and ``"xla"`` elsewhere (see
            :func:`easydel.layers.indexer.resolve_index_scoring_kernel`). A saved ``"xla"`` loads as ``None``.
        dsa_sparse_training: DeepSeek-Sparse-Attention stateless forwards: ``True`` / ``False`` force the tiled
            sparse-selected kernel / the dense masked path; ``None`` (default) picks the sparse kernel on TPU for
            sequences of at least ``AUTO_SPARSE_MIN_SEQ`` tokens and the dense path otherwise. Read by the MLA layers
            with a learned indexer (GLM-5-Next, GLM-MoE-DSA); DeepSeek-V4 / V4.1 compressed-window attention and
            models without DSA layers do not read it.
        dsa_pool_training: Run DSA layers with a pooled indexer (GLM-5-Next) through query-chunked pool selection
            and the ``dsa_pool_kernel`` attention on stateless forwards, so no ``[seq, seq]`` mask or
            ``[seq, heads, pools]`` score tensor is built. Handles any per-row padding; calls that need the dense
            path (packed documents or custom masks, shared indexers, indexer aux loss, attention outputs, dropout)
            keep it and warn once. DSA layers with a token indexer (GLM-MoE-DSA) warn once and keep the dense path.
            DeepSeek-V4 / V4.1 compressed-window attention and models without DSA layers do not read it (nor
            ``dsa_pool_query_chunk`` / ``dsa_pool_kernel``). Default ``False``.
        dsa_pool_query_chunk: Queries scored per chunk by the ``dsa_pool_training`` selection. Default ``2048``.
        dsa_pool_kernel: Attention kernel of ``dsa_pool_training``: ``"bitmap"`` (block-sparse
            ``dsa_pool_sparse_attention``; heads split over tensor parallelism) or ``"gather"`` (per-query
            ``dsa_gather_attention``; each query DMA-gathers exactly its selected pools, the query sequence split
            over tensor parallelism). Model families add their own constraints (GLM-5-Next: ``"gather"`` needs an
            even ``index_kpool``). ``None`` (default) picks ``"gather"`` on TPU where that kernel applies and
            ``"bitmap"`` otherwise (see :func:`easydel.layers.indexer.resolve_dsa_pool_kernel`). A saved ``"bitmap"``
            loads as ``None``.
        dsa_serving_ep_split: Serving only (ragged-pages MLA cache): split the sparse MLA attention of DSA layers
            (GLM-5-Next, GLM-MoE-DSA) over the expert-parallel mesh axis. That axis only replicates attention and
            the MLA pages, so without the split every expert-parallel shard attends for all of a step's query
            tokens; with it each shard attends for ``1 / ep`` of them (the step's token count is padded to a
            multiple of ``ep``), every shard still writes all tokens into its cache replica, and the attention
            output comes back token-sharded over ``ep``. Results are unchanged. No effect with ``ep == 1``, on dense
            MLA calls and in training. ``True`` applies it and warns once where it cannot (data-parallel KV pages);
            ``None`` (default) applies it wherever it can except decode steps whose per-shard window is under 4
            tokens (faster unsplit), silently otherwise; ``False`` never does. A saved ``false`` loads as ``None``
            (see :meth:`from_dict`).
        dsa_serving_ep_balance: Serving only (inference mode, default ``False``), APPROXIMATE: with ``dsa_serving_ep_split`` each
            expert-parallel shard attends one early and one late token window of a prefill step instead of one
            contiguous window, balancing causal work across shards. Not bitwise in the served program.
        layer_scan_options: Lowering options for lowered repeated-layer scans
            (``block_scan``, ``barrier``, ``prefetch_axes``, ``prefetch_exclude``,
            ``prefetch_defer_dw``, ``unroll``); top-level keys apply to every scan,
            ``"text"`` / ``"vision"`` / ``"audio"`` keys hold per-tower overrides.
            ``None`` prefetches fsdp-sharded weights in training text scans when fsdp > 1;
            ``{}`` keeps the plain lowering (see :mod:`easydel.infra.layer_scan`).
        quantization_config: Quantization config applied to linear layers.
            ``None`` disables weight quantization.
        operation_configs: Mapping from ejkernel operation name to a
            ``BaseOperationConfig`` override. Empty mapping or ``None`` keeps
            ejkernel's autotune behavior.
        mask_max_position_embeddings: Maximum sequence length for which causal
            masks are precomputed and cached on-mesh.
        freq_max_position_embeddings: Maximum sequence length for which
            RoPE frequencies are precomputed and cached on-mesh.
        precompute_masks: Whether to precompute and cache causal masks at
            module construction time.
        lmhead_chunksize: Optional chunk size for chunked LM-head projection.
            When set, the LM head materializes logits in sequence chunks
            instead of a single full-sequence matmul.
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
    """JAX's default platform name, without starting a backend that is not running yet.

    Building a config must not start the TPU: a multi-host script may still have to choose which JAX world (and which
    sub-slice) this process joins before the backend starts (dp replicas in ``build_esurge``). Once a backend runs,
    this is ``jax.default_backend()``. Before that, the first entry of ``jax_platforms`` is the platform JAX will pick
    first; with none configured, a TPU host (``/dev/vfio`` or ``/dev/accel*`` present) is ``"tpu"``; anything else
    falls back to ``jax.default_backend()`` as before.
    """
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


class EasyDeLBaseConfig(PretrainedConfig):
    """Base configuration shared across EasyDeL models.

    Extends `transformers.PretrainedConfig` with distributed sharding metadata,
    attention kernel selection, quantization knobs, RoPE helpers, and hardware
    abstraction flags used for both training and serving.

    Args:
        sharding_axis_dims: Parallelism sizes for ``(pp, dp, fsdp, ep, tp, sp)``.
            ``-1`` consumes all remaining devices. Defaults to ``(1, 1, -1, 1, 1, 1)``.
        sharding_dcn_axis_dims: Optional mesh sizes for DCN slices when running
            multi-host or multi-slice setups.
        sharding_axis_names: Logical mesh axis names, defaults to
            ``("pp", "dp", "fsdp", "ep", "tp", "sp")``.
        attn_mechanism: Attention implementation to use during training/forward passes.
        decode_attn_mechanism: Attention implementation to use during decoding
            (falls back to ``attn_mechanism`` if left as ``None``).
        mla_attn_mechanism: Attention mechanism override for MLA layers.
            Use ``"auto"`` to infer MLA-specific serving kernels (defaults to
            ``"auto"``). Non-MLA layers ignore this field.
        mla_attn_dtype: Optional MLA-specific attention activation dtype.
            Defaults to ``attn_dtype`` when unset.
        mla_attn_softmax_dtype: Optional MLA-specific attention softmax dtype.
            Defaults to ``attn_softmax_dtype`` when unset.
        blocksize_k: Key block size for attention kernels. Defaults to ``128``.
        blocksize_q: Query block size for attention kernels. Defaults to ``128``.
        blocksize_b: Batch/block size used by some attention backends. Defaults to ``1``.
        moe_tiling_size_batch: Batch tiling used by MoE kernels. Defaults to ``4``.
        moe_tiling_size_seqlen: Sequence length tiling for MoE kernels. Defaults to ``128``.
        moe_tiling_size_dim: Hidden dimension tiling for MoE kernels. Defaults to ``128``.
        partition_axis: `PartitionAxis` describing how logical axes map to the mesh.
        use_sharded_kv_caching: Whether to shard KV cache placement instead of replicating.
        use_sharding_constraint: Insert explicit sharding constraints during model build.
        backend: Explicit JAX backend (falls back to ``jax.default_backend()``).
        platform: Platform hint for kernel selection (defaults to ``"triton"`` on GPU,
            otherwise ``"jax"``).
        easy_method: Workflow context (``"train"``, ``"serve"``, or ``"convert"``).
        bits: Optional quantization bit width for weights.
        scan_ring_attention: Use scanning for ring attention implementations.
        scan_attention_layers: Apply scan to attention blocks to save memory.
        scan_layers: Apply scan to repeated model layers when the model supports it.
        collective_matmul_impl: Explicit-collective matmul engine selector
            (``"auto"``/``"none"``/``"xla"``/``"pallas_ring"``); see
            ``wire_distributed_matmul()``.
        use_scan_mlp: Apply scan to MLP blocks.
        scan_mlp_chunk_size: Chunk size when scanning MLPs. Defaults to ``1024``.
        sequence_axis_name: Name of the sequence/attention axis. Defaults to ``"sp"``.
        gradient_checkpointing: Gradient checkpointing policy enum/string.
        gradient_checkpointing_targets: Optional list of target names to include or
            exclude when using selective checkpointing policies.
        precompute_masks: Whether to precompute and cache causal masks on the mesh.
        lmhead_chunksize: Optional token chunk size for chunked LM-head projection.
            When set, models may project hidden states to logits in sequence chunks
            instead of a single full-sequence LM-head matmul.
        kv_cache_quantization_config: Quantization config for KV cache tensors. Pass ``None`` to disable.
        quantization_config: Quantization config for linear layers. Pass ``None`` to disable.
        use_qmm_best_config: Whether quantized linear kernels should request
            ejkernel tuned block configs by default. Defaults to ``True``.
        qmm_platform_override: Optional explicit quantized-matmul platform
            override (for example ``"pallas"``, ``"xla"``, ``"triton"``).
        qmm_tpu_path_override: Optional explicit quantized-matmul TPU fused
            path override (``"hybrid"``, ``"packed"``, ``"predecode"``).
        kv_cache_sharding_sequence_axis_name: Axis (or axes) used when sharding the KV cache.
        flash_attention_backward_pass_impl: Backward kernel for flash attention
            (``"triton"`` or ``"xla"``). Defaults to ``"triton"``.
        attn_dtype: Attention activation dtype. Defaults to ``jnp.bfloat16``.
        kvdtype: KV cache dtype. Defaults to ``attn_dtype`` when ``None``.
        attn_softmax_dtype: Softmax computation dtype. Defaults to ``jnp.float32``.
        fcm_max_ratio: Maximum ratio used when sampling forgetful causal masks.
        fcm_min_ratio: Minimum ratio used when sampling forgetful causal masks.
        moe_method: Mixture-of-experts implementation to use.
        moe_force_xla_gmm: Force XLA GMM kernels for MoE even when fused kernels exist.
        use_ring_of_experts: Whether to dispatch experts with a ring topology.
        use_expert_tensor_mode: Treat experts as an additional tensor-parallel axis.
        fsdp_is_ep_bound: Fold the FSDP axis into the expert axis when building expert meshes.
        sp_is_ep_bound: Fold the sequence-parallel axis into the expert axis when building expert meshes
            (default ``False``).
        moe_chunk_size: Token chunk size of the chunk-scanned fused-MoE dispatch (``0``: single pass; ``None``, the
            default: on TPU outside inference mode, chunks of at most 2 GiB per shard where one pass would need more).
        moe_defer_tp_reduce: Reduce the MoE output over TP after the top-k combine: the chunked dispatch, and the
            single-pass replicated-expert dispatch under inference mode (``None``, the default: the MoE layer
            decides; ``False``: off).
        moe_row_gather_kernel: Fused-MoE dispatch/combine row gathers via the Pallas TPU kernels (``None``, the
            default: wherever they apply; ``False``: off).
        moe_local_expert_ffn: In expert-tensor mode, run each device
        moe_shared_expert_fused_kernel: Run the folded W8A8 shared expert in eJKernel's ``shared_expert_w8a8``
            kernel under inference mode (default ``False``; approximate).'s experts through the ejkernel
            ``moe_local_ffn`` op (dropless dynamic row windows, custom VJP; default ``False``).
        moe_local_ffn_window_rows: Rows per ``moe_local_expert_ffn`` window and per local-row window of the
            inference-mode ``moe_defer_tp_reduce`` dispatch (``None``: automatic).
        moe_fsdp_shard_expert_weights: Shard MoE expert weights over FSDP at rest and gather at use.
        moe_ep_carries_batch: Shard the token batch over the expert axis and dispatch tokens to their
            expert-owning shard (MaxText-style "ep carries batch"; default ``False``).
        moe_batch_axes_follow_resolver: Order the fused-MoE batch axes like the runtime resolver's
            hidden-state spec (no block-boundary relayout; default ``False``).
        gather_shared_projection_input: All-gather a hidden state shared by several column projections over tp
            once (one gather and one reduce-scatter instead of one gather per projection; ``None``, the default:
            the layer decides, in inference mode only; ``False``: off).
        kda_chunk_impl: Chunked KDA implementation, ``"scan"`` or ``"kda_chunk"`` (``None``, the default:
            ``"kda_chunk"`` where its Pallas TPU path runs, ``"scan"`` elsewhere).
        kda_chunk_precision: Non-inverse dot precision of ``"kda_chunk"``, ``"highest"`` or ``"default"``
            (default ``"highest"``).
        kda_serving_ep_split: Split eSurge KDA heads over the head and expert-parallel axes (``None``, the default:
            wherever they divide; ``False``: never).
        kda_replicate_gate_low_rank: Replicate the KDA ``f_a_proj`` / ``g_a_proj`` weights (default ``False``).
        kda_fused_decode_kernel: Run eSurge KDA pure-decode steps in the fused ``ragged_kda_conv_decode`` kernel
            (default ``False``: the XLA conv glue plus ``ragged_kda_decode``).
        hc_prefill_fused_kernels: Run eSurge prefill mHC sites in the ``mhc_prefill_*`` Pallas kernels (default
            ``False``; approximate).
        decode_allreduce_bf16_wire: Activation-dtype wire for the eSurge decode MoE / KDA ``o_proj`` all-reduces
            (default ``False``; approximate).
        index_scoring_kernel: Indexer multi-query scoring, ``"xla"`` or ``"pallas"`` (``None``, the default:
            ``"pallas"`` on TPU, ``"xla"`` elsewhere).
        dsa_sparse_training: Force (``True``) / forbid (``False``) the sparse DSA training kernel; ``None``
            (default) picks it automatically.
        dsa_pool_training: Pool-selection DSA training path for pooled indexers (default ``False``).
        dsa_pool_query_chunk: Queries per ``dsa_pool_training`` selection chunk (default ``2048``).
        dsa_pool_kernel: ``dsa_pool_training`` attention kernel, ``"bitmap"`` or ``"gather"`` (``None``, the
            default: ``"gather"`` on TPU where that kernel applies, ``"bitmap"`` otherwise).
        dsa_serving_ep_split: Split DSA serving attention over the expert-parallel axis (``None``, the default:
            wherever it applies; ``False``: never).
        dsa_serving_ep_balance: Serving only, approximate: balance the DSA expert-parallel token windows (default ``False``).
        layer_scan_options: Per-scope ``ModuleList.scan`` lowering options (default ``None``).
        **kwargs: Forwarded to `PretrainedConfig`.

    Raises:
        UserWarning: If KV-cache quantization is requested together with sharded KV caching.
    """

    # C-level slot kept outside ``__dict__`` so the external WeakRef operation
    # cache (``easydel.operations.runtime``) can tie cached op lifetimes to this
    # config without mutating ``__dict__``, ``hash_fn``, ``__eq__``, or leaking
    # configs across GC cycles.
    __slots__ = ("_runtime_op_cache",)

    # Whether to show EasyDeL-specific attributes in repr output.
    # Set to True for debugging to see all configuration values.
    _show_private_attrs: bool = False

    # Cached SpectraX device mesh with automatic axis types.
    # Set via set_model_mesh() or lazily created on first access to `mesh` property.
    _hidden_mesh: spx.SpxMesh | None = None

    # Cached SpectraX device mesh with explicit axis types.
    # Set via set_explicit_mesh() or lazily created on first access to `explicit_mesh` property.
    _hidden_explicit_mesh: spx.SpxMesh | None = None

    # Cached SpectraX device mesh with manual axis types.
    # Set via set_manual_mesh() or lazily created on first access to `manual_mesh` property.
    _hidden_manual_mesh: spx.SpxMesh | None = None

    # Backward-compat defaults that were implicitly available in older
    # transformers.PreTrainedConfig versions.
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

    # Families whose HF config stores RoPE parameters per layer type (``{layer_type: {...}}``) set this to True.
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

    def _invalidate_operation_cache(self) -> None:
        """Invalidate this config's runtime operation cache if the runtime module is loaded."""
        runtime_mod = sys.modules.get("easydel.operations.runtime")
        if runtime_mod is not None:
            runtime_mod.invalidate_operation_cache(self)

    def __setattr__(self, key, value):
        """Set an attribute, normalizing RoPE and MoE-related fields on the fly.

        Args:
            key: Attribute name being assigned.
            value: New value for the attribute.

        Returns:
            None.
        """
        # HF v5 expects `rope_parameters` to include `rope_theta`.
        # Keep late assignments (e.g. tests mutating `config.rope_scaling`) compatible.
        if key in self._mesh_input_keys and key in self.__dict__ and self.__dict__[key] != value:
            # Explicit user meshes are pinned; only topology-derived caches
            # should be rebuilt after late overrides (including graph rebuilds).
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
        # Keep common MoE expert-count aliases in sync for late config mutations.
        # Several HF MoE implementations read `num_local_experts` directly.
        if key in {"n_routed_experts", "num_experts"}:
            super().__setattr__("num_local_experts", value)
        if self.__dict__.get(_ROPE_FIELDS_SYNCED_ATTR, False):
            # After construction the scalar fields and the flat HF v5 mapping must
            # stay one source of truth: late overrides (``from_dict(..., rope_theta=...)``,
            # ``config_kwargs``) update both, so a save/reload cannot resurrect a stale value.
            if key in {"rope_theta", "partial_rotary_factor"} and value is not None:
                rope_parameters = self.__dict__.get("rope_parameters")
                if self._is_flat_rope_parameters(rope_parameters) and rope_parameters.get(key) != value:
                    super().__setattr__("rope_parameters", {**rope_parameters, key: value})
            elif raw_rope_parameters is not None:
                self._sync_rope_fields_from_parameters(raw_rope_parameters)
        if key in self._rope_relevant_keys:
            self._backfill_rope_parameters()

    def __init_subclass__(cls, **kwargs):
        """Restore ``__hash__`` on subclasses dropped by ``PretrainedConfig``.

        Args:
            **kwargs: Forwarded to ``super().__init_subclass__``.

        Returns:
            None.
        """
        super().__init_subclass__(**kwargs)

        # PreTrainedConfig provides value-based equality, which causes Python to
        # set ``__hash__ = None`` on subclasses unless we restore it explicitly.
        # EasyDeL passes configs through static JIT paths, so config subclasses
        # must remain hashable for graph definitions to compile.
        if cls.__dict__.get("__hash__") is None:
            cls.__hash__ = hash_fn

    @staticmethod
    def _is_flat_rope_parameters(rope_parameters: tp.Any) -> bool:
        """Return whether ``rope_parameters`` is one flat RoPE dict (not keyed by layer type).

        Args:
            rope_parameters: Candidate ``rope_parameters`` / ``rope_scaling`` value.

        Returns:
            bool: ``True`` for a non-empty dict whose values are all scalars/lists.
        """
        return (
            isinstance(rope_parameters, dict)
            and bool(rope_parameters)
            and not any(isinstance(value, dict) for value in rope_parameters.values())
        )

    def _sync_rope_fields_from_parameters(self, rope_parameters: tp.Any) -> None:
        """Mirror ``rope_theta`` / ``partial_rotary_factor`` from a flat ``rope_parameters`` dict.

        transformers v5 serializes these only inside ``rope_parameters`` and gives
        that dict priority over top-level fields, while EasyDeL's rotary builders
        read ``self.rope_theta`` / ``self.partial_rotary_factor``. Without this a
        v5-saved Llama-3 (theta 5e5) silently falls back to the class default.
        ``partial_rotary_factor`` is only mirrored onto configs that declare it, so
        families that size partial RoPE themselves (e.g. GPT-NeoX ``rotary_pct``)
        are not rotated twice.

        Args:
            rope_parameters: Raw ``rope_parameters`` value; per-layer-type
                (nested) mappings are ignored.
        """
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
        """Instantiate a config, lifting v5-only RoPE fields to their legacy top-level keys.

        transformers v5 saves ``rope_theta`` (and, for some families,
        ``partial_rotary_factor``) only inside ``rope_parameters``. Constructors
        that take ``rope_theta=<default>`` would otherwise never see the saved
        value, including families that assign it after ``super().__init__``.
        When both spellings are present, a transformers-written config follows
        transformers (``rope_parameters`` wins), while an EasyDeL-saved config
        keeps the top-level value it ran with (older EasyDeL saves could leave
        a stale ``rope_parameters`` theta behind) and the dict is aligned to it.
        ``partial_rotary_factor`` is only lifted for constructors that accept it
        (or when it is already top-level). MLA dtype fields equal to the dense
        dtypes they fall back to are cleared first (see
        :meth:`_unpin_saved_mla_dtypes`), saved old defaults of the automatic
        settings load as ``None`` (see :meth:`_unpin_saved_automatic_settings`),
        and saved legacy defaults reset to their current defaults unless
        explicitly overridden in ``kwargs`` (see
        :meth:`_unpin_saved_legacy_defaults`).

        Args:
            config_dict: Serialized configuration mapping.
            **kwargs: Forwarded to :meth:`transformers.PretrainedConfig.from_dict`.

        Returns:
            The instantiated configuration (or ``(config, unused_kwargs)``
            when ``return_unused_kwargs=True``).
        """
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
        """Normalize a single RoPE parameter dictionary to HF v5-style keys.

        Bridges the historical ``type``/``rope_type`` naming and backfills
        ``rope_theta`` when supplied.

        Args:
            rope_parameters: A flat dict of RoPE parameters as read from an
                HF config (may use legacy ``type`` instead of ``rope_type``).
            rope_theta: Optional explicit RoPE base frequency to insert when
                missing.

        Returns:
            dict[str, Any]: A new dict with both ``type`` and ``rope_type``
            keys populated and ``rope_theta`` filled when provided.
        """
        normalized = dict(rope_parameters)
        if "type" in normalized and "rope_type" not in normalized:
            normalized["rope_type"] = normalized["type"]
        normalized.setdefault("rope_type", "default")
        normalized.setdefault("type", normalized["rope_type"])
        if rope_theta is not None:
            normalized.setdefault("rope_theta", rope_theta)
        return normalized

    def _normalize_rope_assignment(self, rope_parameters: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Normalize a ``rope_parameters``/``rope_scaling`` assignment.

        Detects whether the dict is a flat RoPE config or a per-layer-type
        nested mapping (when ``layer_types`` keys match) and dispatches to
        :meth:`_normalize_rope_parameters_dict` accordingly.

        Args:
            rope_parameters: Raw dict being assigned to ``rope_parameters`` or
                ``rope_scaling``.

        Returns:
            dict[str, Any]: Normalized HF v5-style RoPE config (flat or
            nested by layer-type, depending on input shape).
        """
        rope_theta = getattr(self, "rope_theta", None)
        partial_rotary_factor = getattr(self, "partial_rotary_factor", None)
        layer_types = getattr(self, "layer_types", None)

        layer_types_set = set(layer_types) if isinstance(layer_types, (list, tuple, set)) else None
        is_nested = bool(layer_types_set) and set(rope_parameters.keys()).issubset(layer_types_set)
        if is_nested:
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
        """Honor the class-level ``default_rope_type`` the way transformers' ``standardize_rope_params`` does.

        Configs whose HF counterpart declares a non-default rope type (e.g. ``"axial"`` for 2-D vision towers)
        set ``default_rope_type`` on the class; a flat ``rope_type="default"`` mapping is then rewritten to it and
        ``rope_theta`` is filled from the config (or ``default_theta``). Classes keeping ``"default"`` are untouched.

        Args:
            rope_parameters: Normalized RoPE mapping (flat or nested by layer type).

        Returns:
            dict[str, Any]: The mapping, retyped when the class declares a non-default rope type.
        """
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
        """Ensure rope parameters remain usable after late attribute mutations.

        Triggered from :meth:`__setattr__` whenever one of the rope-relevant
        attributes (``rope_parameters``, ``rope_scaling``, ``rope_theta``,
        ``partial_rotary_factor``, ``layer_types``) changes. Rebuilds and
        re-stores ``self.rope_parameters`` in HF v5 layout (flat or per
        layer-type) so downstream rope helpers stay consistent.
        """
        rope_theta = getattr(self, "rope_theta", None)
        partial_rotary_factor = getattr(self, "partial_rotary_factor", None)
        layer_types = getattr(self, "layer_types", None)
        unique_layer_types = list(dict.fromkeys(layer_types)) if isinstance(layer_types, (list, tuple)) else None
        # Only a small set of models encode RoPE parameters per layer-type in HF configs.
        # Most models (e.g. Gemma2) expect a flat `rope_parameters` mapping. Families opt in by
        # setting the ``per_layer_rope_parameters`` class attribute to True.
        declares_per_layer_rope = bool(getattr(type(self), "per_layer_rope_parameters", False))
        multi_layer_rope = declares_per_layer_rope and bool(unique_layer_types)

        rope_parameters = getattr(self, "rope_parameters", None) if hasattr(self, "rope_parameters") else None
        if rope_parameters is None and rope_theta is None:
            return

        if rope_parameters is None:
            rope_parameters = {}

        if not isinstance(rope_parameters, dict):
            return

        if rope_parameters:
            normalized = self._normalize_rope_assignment(rope_parameters)
        else:
            normalized = {}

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
                if not isinstance(layer_params, dict):
                    layer_params = {}
                layer_params = self._normalize_rope_parameters_dict(layer_params, rope_theta=rope_theta)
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
        """Populate fields commonly expected by HF model implementations.

        Reads from :attr:`_hf_compat_defaults` to ensure attributes such as
        ``pad_token_id`` / ``tie_word_embeddings`` exist on the instance, and
        keeps the various MoE expert-count aliases (``num_experts``,
        ``n_routed_experts``, ``num_local_experts``) in sync.

        Args:
            kwargs: Raw constructor kwargs; values present here override the
                compatibility defaults.
        """
        for key, default_value in self._hf_compat_defaults.items():
            if key in kwargs:
                setattr(self, key, kwargs[key])
            elif not hasattr(self, key):
                setattr(self, key, default_value)

        # Common alias used by several MoE model implementations.
        if not hasattr(self, "num_local_experts"):
            if hasattr(self, "num_experts"):
                self.num_local_experts = self.num_experts
            elif hasattr(self, "n_routed_experts"):
                self.num_local_experts = self.n_routed_experts

    def _ensure_rope_context_fields(self, kwargs: dict[str, tp.Any]) -> None:
        """Ensure fields needed by HF rope standardization exist before super().__init__.

        HF's ``PretrainedConfig.__init__`` runs early rope normalisation that
        reads ``max_position_embeddings`` directly. This method populates that
        attribute from any plausible source (kwargs, freq/mask overrides,
        rope-scaling metadata) so the upstream init path does not crash.

        Args:
            kwargs: Raw constructor kwargs inspected for length hints.
        """
        if hasattr(self, "max_position_embeddings"):
            return

        max_position_embeddings = kwargs.get("max_position_embeddings")
        if max_position_embeddings is None:
            max_position_embeddings = kwargs.get("original_max_position_embeddings")
        if max_position_embeddings is None:
            max_position_embeddings = kwargs.get("freq_max_position_embeddings")
        if max_position_embeddings is None:
            max_position_embeddings = kwargs.get("mask_max_position_embeddings")

        # HF converts rope params early inside PretrainedConfig.__init__ and expects
        # this attribute to exist whenever rope parameters are present.
        if max_position_embeddings is None:
            rope_parameters = kwargs.get("rope_parameters", kwargs.get("rope_scaling"))
            if isinstance(rope_parameters, dict):
                max_position_embeddings = rope_parameters.get("original_max_position_embeddings")

        self.max_position_embeddings = max_position_embeddings

    def _ensure_rope_parameters(self, kwargs: dict[str, tp.Any]) -> None:
        """Bridge legacy rope fields to ``rope_parameters`` expected by HF v5.

        Merges any legacy ``rope_scaling`` / ``rope_theta`` /
        ``partial_rotary_factor`` arguments into a normalized
        ``rope_parameters`` dict that downstream EasyDeL and HF code can
        rely on.

        Args:
            kwargs: Raw constructor kwargs, possibly containing the legacy
                rope field names.
        """
        rope_theta = kwargs.get("rope_theta", getattr(self, "rope_theta", None))
        partial_rotary_factor = kwargs.get("partial_rotary_factor", getattr(self, "partial_rotary_factor", None))
        _layer_types = kwargs.get("layer_types", getattr(self, "layer_types", None))

        rope_parameters = kwargs.get("rope_parameters", getattr(self, "rope_parameters", None))
        if rope_parameters is None and "rope_scaling" in kwargs:
            rope_parameters = kwargs["rope_scaling"]

        # Some configs assign `self.rope_scaling` before calling super().__init__.
        if rope_parameters is None and hasattr(self, "rope_parameters"):
            rope_parameters = getattr(self, "rope_parameters", None)

        has_rope_signal = (
            rope_parameters is not None
            or "rope_scaling" in kwargs
            or "rope_theta" in kwargs
            or hasattr(self, "rope_theta")
            or partial_rotary_factor is not None
        )
        # A class declaring a non-default rope type (2-D vision towers) always carries ``rope_parameters``: its HF
        # counterpart reads them unconditionally even when the config sets no rope field.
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

    def __init__(
        self,
        sharding_axis_dims: collections.abc.Sequence[int] = DEFAULT_SHARDING_AXIS_DIMS,
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        sharding_axis_names: collections.abc.Sequence[str] = DEFAULT_SHARDING_AXIS_NAMES,
        attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = DEFAULT_ATTENTION_MECHANISM,
        decode_attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = None,
        mla_attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = DEFAULT_MLA_ATTENTION_MECHANISM,
        mla_attn_dtype: jnp.dtype | str | None = None,
        mla_attn_softmax_dtype: jnp.dtype | str | None = None,
        blocksize_k: int = 512,
        blocksize_q: int = 512,
        blocksize_b: int = 1,
        moe_tiling_size_batch: int = 4,
        moe_tiling_size_seqlen: int = 128,
        moe_tiling_size_dim: int = 128,
        axis_policy: AxisPolicy | dict[str, tp.Any] | None = None,
        partition_axis: PartitionAxis | None = None,
        use_sharded_kv_caching: bool = False,
        use_sharding_constraint: bool = False,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        easy_method: tp.Literal["train", "serve", "convert"] = EasyMethod.TRAIN,
        bits: int | None = None,
        scan_ring_attention: bool = True,
        scan_attention_layers: bool = False,
        scan_layers: bool = False,
        use_fused_mlp: bool = True,
        collective_matmul_impl: str = "auto",
        pipeline_stage_regions: bool = False,
        pipeline_virtual_stages: int = 1,
        pipeline_stage_layout: tp.Literal["contiguous", "interleaved", "loop"] = "loop",
        pipeline_terminal_stage_layer_reserve: int = 0,
        use_scan_mlp: bool = False,
        scan_mlp_chunk_size: int = 1024,
        sequence_axis_name: str = "sp",
        gradient_checkpointing: EasyDeLGradientCheckPointers = EasyDeLGradientCheckPointers.NONE,
        gradient_checkpointing_targets: list[AVAILABLE_GRADIENT_CHECKPOINT_TARGETS] | None = None,
        precompute_masks: bool = True,
        lmhead_chunksize: int | None = None,
        kv_cache_quantization_config: QuantizationConfig | None = None,
        quantization_config: QuantizationConfig | None = None,
        use_qmm_best_config: bool = False,
        qmm_platform_override: str | None = None,
        qmm_tpu_path_override: str | None = None,
        kv_cache_sharding_sequence_axis_name: str | tuple[str, ...] = "sp",
        flash_attention_backward_pass_impl: tp.Literal["triton", "xla"] = "triton",
        attn_dtype: jnp.dtype = jnp.bfloat16,
        kvdtype: jnp.dtype | None = None,
        attn_softmax_dtype: jnp.dtype = jnp.float32,
        fcm_max_ratio: float = 0.0,
        fcm_min_ratio: float = 0.0,
        moe_method: AVAILABLE_MOE_METHODS = DEFAULT_MOE_METHOD,
        moe_force_xla_gmm: bool = False,
        use_expert_tensor_mode: bool = EXPERT_TP_MODE,
        use_ring_of_experts: bool = RING_EXPERTS,
        fsdp_is_ep_bound: bool = FSDP_IS_EP_BOUND,
        sp_is_ep_bound: bool = SP_IS_EP_BOUND,
        moe_chunk_size: int | None = None,
        moe_defer_tp_reduce: bool | None = None,
        moe_row_gather_kernel: bool | None = None,
        moe_local_expert_ffn: bool = False,
        moe_shared_expert_fused_kernel: bool = False,
        moe_prefill_bf16_ep_reduce: bool = False,
        moe_decode_matmul_combine: bool = False,
        moe_decode_fused_segment_kernel: bool = False,
        moe_local_ffn_window_rows: int | None = None,
        moe_fsdp_shard_expert_weights: bool = False,
        moe_ep_carries_batch: bool = False,
        moe_batch_axes_follow_resolver: bool = False,
        gather_shared_projection_input: bool | None = None,
        kda_chunk_impl: str | None = None,
        kda_chunk_precision: str = "highest",
        kda_serving_ep_split: bool | None = None,
        kda_replicate_gate_low_rank: bool = False,
        kda_fused_decode_kernel: bool = False,
        hc_prefill_fused_kernels: bool = False,
        decode_allreduce_bf16_wire: bool = False,
        index_scoring_kernel: str | None = None,
        dsa_sparse_training: bool | None = None,
        dsa_pool_training: bool = False,
        dsa_pool_query_chunk: int = 2048,
        dsa_pool_kernel: str | None = None,
        dsa_serving_ep_split: bool | None = None,
        dsa_serving_ep_balance: bool = False,
        layer_scan_options: dict[str, tp.Any] | None = None,
        operation_configs: dict[str, BaseOperationConfig] | None = None,
        loop_mode: tp.Literal["shared", "expanded"] = "shared",
        loop_start_layer: int | None = None,
        loop_end_layer: int | None = None,
        loop_insert_layer: int | None = None,
        loop_core_num_layers: int | None = None,
        loop_source_start_layer: int | None = None,
        loop_core_layer_types: list[str] | None = None,
        num_loop_iterations: int = 1,
        loop_gate_type: str = "scalar",
        loop_gate_init_biases: list[float] | tuple[float, ...] | None = None,
        loop_use_iteration_embedding: bool = False,
        loop_gate_stochastic_rounding: bool = False,
        loop_kv_cache_mode: str = "separate",
        loop_kv_sliding_window: int = 128,
        loop_kv_overlap: bool = True,
        loop_zero_init_residual_proj: bool = True,
        loop_stop_gradient_prelude: bool = False,
        loop_freeze_base_trunk: bool = False,
        loop_bypass_core: bool = False,
        loop_reentry_mode: tp.Literal["none", "gated"] = "none",
        loop_reentry_init_bias: float = 0.0,
        loop_aux_step_loss_weight: float = 0.0,
        **kwargs,
    ):
        """Initialize base EasyDeL config fields and honor user overrides.

        This constructor initializes all EasyDeL-specific configuration attributes
        while preserving any values already set (e.g., by subclass constructors).
        It uses `getattr` patterns to allow subclasses to set attributes before
        calling `super().__init__()`.

        See class docstring for detailed parameter descriptions.
        """
        for key in _REMOVED_BASE_CONFIG_KEYS:
            kwargs.pop(key, None)
        kwargs.pop(_ROPE_FIELDS_SYNCED_ATTR, None)

        self.sharding_axis_dims = getattr(self, "sharding_axis_dims", sharding_axis_dims)
        self.sharding_dcn_axis_dims = getattr(self, "sharding_dcn_axis_dims", sharding_dcn_axis_dims)
        self.sharding_axis_names = getattr(self, "sharding_axis_names", sharding_axis_names)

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
            platform if platform is not None else ("triton" if resolved_backend == "gpu" else "jax"),
        )

        self.easy_method = getattr(self, "easy_method", easy_method)
        self.attn_mechanism = getattr(self, "attn_mechanism", attn_mechanism)
        self.decode_attn_mechanism = getattr(self, "decode_attn_mechanism", decode_attn_mechanism)
        self.mla_attn_mechanism = getattr(self, "mla_attn_mechanism", mla_attn_mechanism)
        self.blocksize_b = getattr(self, "blocksize_b", blocksize_b)
        self.blocksize_k = getattr(self, "blocksize_k", blocksize_k)
        self.blocksize_q = getattr(self, "blocksize_q", blocksize_q)
        self.moe_tiling_size_batch = getattr(self, "moe_tiling_size_batch", moe_tiling_size_batch)
        self.moe_tiling_size_seqlen = getattr(self, "moe_tiling_size_seqlen", moe_tiling_size_seqlen)
        self.moe_tiling_size_dim = getattr(self, "moe_tiling_size_dim", moe_tiling_size_dim)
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
        self.bits = getattr(self, "bits", bits)
        self.scan_attention_layers = getattr(self, "scan_attention_layers", scan_attention_layers)
        self.scan_ring_attention = getattr(self, "scan_ring_attention", scan_ring_attention)
        self.scan_layers = getattr(self, "scan_layers", scan_layers)
        self.use_fused_mlp = getattr(self, "use_fused_mlp", use_fused_mlp)
        self.collective_matmul_impl = getattr(self, "collective_matmul_impl", collective_matmul_impl)
        self.pipeline_stage_regions = getattr(self, "pipeline_stage_regions", pipeline_stage_regions)
        self.pipeline_virtual_stages = getattr(self, "pipeline_virtual_stages", pipeline_virtual_stages)
        self.pipeline_stage_layout = getattr(self, "pipeline_stage_layout", pipeline_stage_layout)
        self.pipeline_terminal_stage_layer_reserve = max(
            0,
            int(getattr(self, "pipeline_terminal_stage_layer_reserve", pipeline_terminal_stage_layer_reserve) or 0),
        )
        if self.pipeline_stage_layout not in {"contiguous", "interleaved", "loop"}:
            raise ValueError(
                "`pipeline_stage_layout` must be one of 'contiguous', 'interleaved', or 'loop'. "
                f"Got {self.pipeline_stage_layout!r}."
            )
        self.use_sharded_kv_caching = getattr(self, "use_sharded_kv_caching", use_sharded_kv_caching)
        self.use_scan_mlp = getattr(self, "use_scan_mlp", use_scan_mlp)
        self.scan_mlp_chunk_size = getattr(self, "scan_mlp_chunk_size", scan_mlp_chunk_size)
        self.use_sharding_constraint = getattr(self, "use_sharding_constraint", use_sharding_constraint)
        self.sequence_axis_name = getattr(self, "sequence_axis_name", sequence_axis_name)
        self.kv_cache_sharding_sequence_axis_name = getattr(
            self, "kv_cache_sharding_sequence_axis_name", kv_cache_sharding_sequence_axis_name
        )
        self.gradient_checkpointing = getattr(self, "gradient_checkpointing", gradient_checkpointing)
        self.gradient_checkpointing_targets = getattr(
            self, "gradient_checkpointing_targets", gradient_checkpointing_targets
        )
        self.precompute_masks = getattr(self, "precompute_masks", precompute_masks)
        self.lmhead_chunksize = getattr(self, "lmhead_chunksize", lmhead_chunksize)
        if self.lmhead_chunksize is not None:
            if not isinstance(self.lmhead_chunksize, (int, np.integer)):
                raise TypeError(
                    "`lmhead_chunksize` must be an int when provided, got "
                    f"{type(self.lmhead_chunksize).__name__}: {self.lmhead_chunksize!r}"
                )
            self.lmhead_chunksize = int(self.lmhead_chunksize)
            if self.lmhead_chunksize <= 0:
                raise ValueError("`lmhead_chunksize` must be positive when provided.")

        self.kv_cache_quantization_config = getattr(self, "kv_cache_quantization_config", kv_cache_quantization_config)
        self.quantization_config = getattr(self, "quantization_config", quantization_config)
        self.use_qmm_best_config = getattr(self, "use_qmm_best_config", bool(use_qmm_best_config))
        self.qmm_platform_override = getattr(self, "qmm_platform_override", qmm_platform_override)
        self.qmm_tpu_path_override = getattr(self, "qmm_tpu_path_override", qmm_tpu_path_override)
        self.flash_attention_backward_pass_impl = getattr(
            self, "flash_attention_backward_pass_impl", flash_attention_backward_pass_impl
        )
        self.attn_dtype = getattr(self, "attn_dtype", attn_dtype)
        self.kvdtype = getattr(self, "kvdtype", kvdtype if kvdtype is not None else self.attn_dtype)
        self.attn_softmax_dtype = getattr(self, "attn_softmax_dtype", attn_softmax_dtype)
        # ``None`` resolves to ``attn_dtype`` / ``attn_softmax_dtype`` when the MLA attention is built, so later
        # changes to those reach MLA layers too.
        self.mla_attn_dtype = getattr(self, "mla_attn_dtype", mla_attn_dtype)
        self.mla_attn_softmax_dtype = getattr(self, "mla_attn_softmax_dtype", mla_attn_softmax_dtype)
        self._coerce_runtime_dtype_fields()
        self.fcm_max_ratio = getattr(self, "fcm_max_ratio", fcm_max_ratio)
        self.fcm_min_ratio = getattr(self, "fcm_min_ratio", fcm_min_ratio)
        self.moe_method = getattr(self, "moe_method", moe_method)
        self.moe_force_xla_gmm = getattr(self, "moe_force_xla_gmm", moe_force_xla_gmm)
        self.use_ring_of_experts = getattr(self, "use_ring_of_experts", use_ring_of_experts)
        self.use_expert_tensor_mode = getattr(self, "use_expert_tensor_mode", use_expert_tensor_mode)
        self.fsdp_is_ep_bound = getattr(self, "fsdp_is_ep_bound", fsdp_is_ep_bound)
        self.sp_is_ep_bound = getattr(self, "sp_is_ep_bound", sp_is_ep_bound)
        self.moe_chunk_size = _non_negative_int_or_none(
            "moe_chunk_size", getattr(self, "moe_chunk_size", moe_chunk_size)
        )
        self.moe_defer_tp_reduce = _optional_bool(
            "moe_defer_tp_reduce", getattr(self, "moe_defer_tp_reduce", moe_defer_tp_reduce)
        )
        self.moe_row_gather_kernel = _optional_bool(
            "moe_row_gather_kernel", getattr(self, "moe_row_gather_kernel", moe_row_gather_kernel)
        )
        self.moe_shared_expert_fused_kernel = bool(
            getattr(self, "moe_shared_expert_fused_kernel", moe_shared_expert_fused_kernel)
        )
        self.moe_prefill_bf16_ep_reduce = bool(getattr(self, "moe_prefill_bf16_ep_reduce", moe_prefill_bf16_ep_reduce))
        self.moe_decode_matmul_combine = bool(getattr(self, "moe_decode_matmul_combine", moe_decode_matmul_combine))
        self.moe_decode_fused_segment_kernel = bool(
            getattr(self, "moe_decode_fused_segment_kernel", moe_decode_fused_segment_kernel)
        )
        self.moe_local_expert_ffn = bool(getattr(self, "moe_local_expert_ffn", moe_local_expert_ffn))
        self.moe_local_ffn_window_rows = _positive_int_or_none(
            "moe_local_ffn_window_rows", getattr(self, "moe_local_ffn_window_rows", moe_local_ffn_window_rows)
        )
        self.moe_fsdp_shard_expert_weights = getattr(
            self, "moe_fsdp_shard_expert_weights", moe_fsdp_shard_expert_weights
        )
        self.moe_ep_carries_batch = bool(getattr(self, "moe_ep_carries_batch", moe_ep_carries_batch))
        self.moe_batch_axes_follow_resolver = bool(
            getattr(self, "moe_batch_axes_follow_resolver", moe_batch_axes_follow_resolver)
        )
        self.gather_shared_projection_input = _optional_bool(
            "gather_shared_projection_input",
            getattr(self, "gather_shared_projection_input", gather_shared_projection_input),
        )
        self.kda_chunk_impl = _optional_one_of(
            "kda_chunk_impl", getattr(self, "kda_chunk_impl", kda_chunk_impl), KDA_CHUNK_IMPLS
        )
        self.kda_chunk_precision = _one_of(
            "kda_chunk_precision", getattr(self, "kda_chunk_precision", kda_chunk_precision), KDA_CHUNK_PRECISIONS
        )
        self.kda_serving_ep_split = _optional_bool(
            "kda_serving_ep_split", getattr(self, "kda_serving_ep_split", kda_serving_ep_split)
        )
        self.kda_replicate_gate_low_rank = bool(
            getattr(self, "kda_replicate_gate_low_rank", kda_replicate_gate_low_rank)
        )
        self.kda_fused_decode_kernel = bool(getattr(self, "kda_fused_decode_kernel", kda_fused_decode_kernel))
        self.hc_prefill_fused_kernels = bool(getattr(self, "hc_prefill_fused_kernels", hc_prefill_fused_kernels))
        self.decode_allreduce_bf16_wire = bool(getattr(self, "decode_allreduce_bf16_wire", decode_allreduce_bf16_wire))
        self.index_scoring_kernel = _optional_one_of(
            "index_scoring_kernel", getattr(self, "index_scoring_kernel", index_scoring_kernel), INDEX_SCORING_KERNELS
        )
        self.dsa_sparse_training = _optional_bool(
            "dsa_sparse_training", getattr(self, "dsa_sparse_training", dsa_sparse_training)
        )
        self.dsa_pool_training = bool(getattr(self, "dsa_pool_training", dsa_pool_training))
        self.dsa_pool_query_chunk = _positive_int(
            "dsa_pool_query_chunk", getattr(self, "dsa_pool_query_chunk", dsa_pool_query_chunk)
        )
        self.dsa_pool_kernel = _optional_one_of(
            "dsa_pool_kernel", getattr(self, "dsa_pool_kernel", dsa_pool_kernel), DSA_POOL_KERNELS
        )
        self.dsa_serving_ep_split = _optional_bool(
            "dsa_serving_ep_split", getattr(self, "dsa_serving_ep_split", dsa_serving_ep_split)
        )
        self.dsa_serving_ep_balance = bool(getattr(self, "dsa_serving_ep_balance", dsa_serving_ep_balance))
        self.layer_scan_options = getattr(self, "layer_scan_options", layer_scan_options)
        normalize_layer_scan_options(self.layer_scan_options)
        self._maybe_extend_batch_axis_for_ep()
        self.operation_configs = (
            operation_configs if operation_configs is not None else getattr(self, "operation_configs", None)
        )
        self.loop_mode = str(getattr(self, "loop_mode", loop_mode) or "shared")
        self.loop_start_layer = getattr(self, "loop_start_layer", loop_start_layer)
        self.loop_end_layer = getattr(self, "loop_end_layer", loop_end_layer)
        _raw_insert = getattr(self, "loop_insert_layer", loop_insert_layer)
        self.loop_insert_layer = None if _raw_insert is None else int(_raw_insert)
        _raw_core_n = getattr(self, "loop_core_num_layers", loop_core_num_layers)
        self.loop_core_num_layers = None if _raw_core_n is None else int(_raw_core_n)
        _raw_src_start = getattr(self, "loop_source_start_layer", loop_source_start_layer)
        self.loop_source_start_layer = None if _raw_src_start is None else int(_raw_src_start)
        _raw_core_types = getattr(self, "loop_core_layer_types", loop_core_layer_types)
        self.loop_core_layer_types = [str(t) for t in _raw_core_types] if _raw_core_types is not None else None
        _raw_num_loops = getattr(self, "num_loop_iterations", num_loop_iterations)
        self.num_loop_iterations = 1 if _raw_num_loops is None else int(_raw_num_loops)
        self.loop_gate_type = str(getattr(self, "loop_gate_type", loop_gate_type))
        _raw_loop_biases = getattr(self, "loop_gate_init_biases", loop_gate_init_biases)
        self.loop_gate_init_biases = [float(v) for v in _raw_loop_biases] if _raw_loop_biases is not None else None
        self.loop_use_iteration_embedding = bool(
            getattr(self, "loop_use_iteration_embedding", loop_use_iteration_embedding)
        )
        self.loop_gate_stochastic_rounding = bool(
            getattr(self, "loop_gate_stochastic_rounding", loop_gate_stochastic_rounding)
        )
        self.loop_kv_cache_mode = str(getattr(self, "loop_kv_cache_mode", loop_kv_cache_mode))
        self.loop_kv_sliding_window = int(getattr(self, "loop_kv_sliding_window", loop_kv_sliding_window))
        self.loop_kv_overlap = bool(getattr(self, "loop_kv_overlap", loop_kv_overlap))
        self.loop_zero_init_residual_proj = bool(
            getattr(self, "loop_zero_init_residual_proj", loop_zero_init_residual_proj)
        )
        self.loop_stop_gradient_prelude = bool(getattr(self, "loop_stop_gradient_prelude", loop_stop_gradient_prelude))
        self.loop_freeze_base_trunk = bool(getattr(self, "loop_freeze_base_trunk", loop_freeze_base_trunk))
        self.loop_bypass_core = bool(getattr(self, "loop_bypass_core", loop_bypass_core))
        self.loop_reentry_mode = str(getattr(self, "loop_reentry_mode", loop_reentry_mode) or "none")
        self.loop_reentry_init_bias = float(getattr(self, "loop_reentry_init_bias", loop_reentry_init_bias))
        self.loop_aux_step_loss_weight = float(getattr(self, "loop_aux_step_loss_weight", loop_aux_step_loss_weight))
        self.pretraining_tp = 1  # it's for pytorch models.

        # Keep legacy HF-compatible config fields available even when subclasses
        # don't pass them explicitly to super().__init__.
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
        """Creates a JAX device mesh for distributed model execution.

        This function constructs a multi-dimensional mesh of devices that defines how
        model parameters and computations are distributed across hardware. The mesh axes
        correspond to different parallelism strategies:

        - pp (pipeline parallel): Split model stages across devices
        - dp (data parallel): Replicate model across data batches
        - fsdp (fully sharded data parallel): Shard parameters and optimizer states
        - ep (expert parallel): Distribute experts in MoE models
        - tp (tensor parallel): Partition individual weight matrices
        - sp (sequence parallel): Split sequence dimension across devices

        Args:
            sharding_axis_dims: Size of each parallelism dimension. Use -1 to automatically
                fill remaining devices. Default: (1, 1, -1, 1, 1, 1) means all remaining
                devices go to FSDP after reserving single pp and dp slots.
            sharding_axis_names: Names for each mesh axis. Must match length of
                sharding_axis_dims. Default: ("pp", "dp", "fsdp", "ep", "tp", "sp").
            sharding_dcn_axis_dims: Dimensions for data center network (DCN) sharding.
                Used for multi-host/multi-slice setups. Default: None.
            process_is_granule: Deprecated parameter, not used.
            should_sort_granules_by_key: Whether to sort device granules by key for
                deterministic ordering. Default: True.
            allow_split_physical_axes: Whether to allow splitting physical device axes
                when mapping to logical mesh axes. Default: True.
            backend: Backend platform to create mesh for ('gpu', 'tpu', etc.).
                If None or empty string, uses default backend.
            eformer_craft_mesh: If True, use eformer's mesh creation path
                (mesh_utils-based, supports multi-slice/multi-process). If False, use
                JAX's `make_mesh` path when possible. Default: reads
                `EFORMER_CREATE_MESH` (True).
            axis_types: Optional axis type(s) for mesh axes. Accepts `AxisType` values
                or "auto", "explicit", "manual" strings. A single value applies to all
                axes; a sequence must match `sharding_axis_names`. Default: "auto".

        Returns:
            A SpectraX mesh configured for distributed execution with the specified
            parallelism dimensions. The ``pp`` axis is registered as the MPMD
            pipeline axis when present.

        Example:
            >>> # Create mesh with DP=4, TP=2 on 8 GPUs
            >>> mesh = EasyDeLBaseConfig.create_mesh(
            ...     sharding_axis_dims=(1, 4, 1, 1, 2, 1),
            ...     sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
            ... )
            >>> # mesh.shape = {'pp': 1, 'dp': 4, 'fsdp': 1, 'ep': 1, 'tp': 2, 'sp': 1}
        """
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

        # Create the mesh first WITHOUT an mpmd guess so spectrax resolves
        # ``-1`` axis dims against the device count.  Then read the resolved
        # ``pp`` size from ``mesh.shape`` and re-wrap with ``mpmd_axis`` only
        # when there's a real pipeline (>1 stages).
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
        """Create a JAX mesh using the config sharding settings.

        Internal helper that normalizes sharding axis dimensions and names from
        various input formats (dict or sequence) and delegates to `create_mesh`.

        Args:
            axis_types: Optional axis type(s) for mesh axes. Accepts `AxisType` values
                or "auto", "explicit", "manual" strings. A single value applies to all
                axes; a sequence must match `sharding_axis_names`. Default: None (auto).

        Returns:
            SpectraX mesh configured with the normalized sharding parameters.
        """
        sharding_axis_dims = (
            [v for _k, v in self.sharding_axis_dims.items()]
            if isinstance(self.sharding_axis_dims, dict)
            else self.sharding_axis_dims
        )
        sharding_axis_names = (
            [v for _k, v in self.sharding_axis_names.items()]
            if isinstance(self.sharding_axis_names, dict)
            else self.sharding_axis_names
        )
        sharding_dcn_axis_dims = (
            [v for _k, v in self.sharding_dcn_axis_dims.items()]
            if isinstance(self.sharding_dcn_axis_dims, dict)
            else self.sharding_dcn_axis_dims
        )
        return self.create_mesh(
            sharding_axis_dims=tuple(sharding_axis_dims) if sharding_axis_dims is not None else sharding_axis_dims,
            sharding_axis_names=tuple(sharding_axis_names) if sharding_axis_names is not None else sharding_axis_names,
            sharding_dcn_axis_dims=(
                tuple(sharding_dcn_axis_dims) if sharding_dcn_axis_dims is not None else sharding_dcn_axis_dims
            ),
            should_sort_granules_by_key=(
                (self.should_sort_granules_by_key if self.should_sort_granules_by_key is not None else True)
                if hasattr(self, "should_sort_granules_by_key")
                else True
            ),
            allow_split_physical_axes=(
                (self.allow_split_physical_axes if self.allow_split_physical_axes is not None else True)
                if hasattr(self, "allow_split_physical_axes")
                else True
            ),
            backend=((self.backend if self.backend is not None else "") if hasattr(self, "backend") else ""),
            axis_types=axis_types,
        )

    @property
    def mesh(self) -> spx.SpxMesh:
        """Gets or creates the JAX device mesh for this configuration.

        This property lazily constructs a device mesh from the configuration's sharding
        parameters. Once created, the mesh is cached for reuse. The mesh can be explicitly
        set using `set_model_mesh()` to override the auto-generated one.

        The mesh is constructed from:
        - sharding_axis_dims: Device counts per axis
        - sharding_axis_names: Logical names for each axis
        - sharding_dcn_axis_dims: Multi-host configuration (if applicable)
        - Various granule sorting and axis splitting options

        Returns:
            JAX Mesh object defining the device topology for distributed execution.
            The mesh axes correspond to parallelism strategies (pp, dp, fsdp, ep, tp, sp).

        Note:
            If a custom mesh was set via `set_model_mesh()`, that mesh is returned
            instead of creating a new one.

        Example:
            >>> config = EasyDeLBaseConfig(
            ...     sharding_axis_dims=(1, 2, 1, 1, 4, 1),
            ...     sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
            ... )
            >>> mesh = config.mesh
            >>> # mesh.shape = {'pp': 1, 'dp': 2, 'fsdp': 1, 'ep': 1, 'tp': 4, 'sp': 1}
        """
        if self._hidden_mesh is not None:
            return self._hidden_mesh

        mesh = self._as_spx_mesh(self._build_mesh())
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_mesh", "set_model_mesh", auto_created=True)
        return mesh

    @property
    def explicit_mesh(self) -> spx.SpxMesh:
        """Gets or creates the JAX device mesh with explicit axis types.

        This property mirrors `mesh`, but requests AxisType.Explicit for all axes.
        The mesh can be overridden with `set_explicit_mesh()`.
        """
        if self._hidden_explicit_mesh is not None:
            return self._hidden_explicit_mesh

        mesh = self._as_spx_mesh(self._build_mesh(axis_types="explicit"))
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_explicit_mesh", "set_explicit_mesh", auto_created=True)
        return mesh

    @property
    def manual_mesh(self) -> spx.SpxMesh:
        """Gets or creates the JAX device mesh with manual axis types.

        This property mirrors `mesh`, but requests AxisType.Manual for all axes.
        The mesh can be overridden with `set_manual_mesh()`.
        """
        if self._hidden_manual_mesh is not None:
            return self._hidden_manual_mesh

        mesh = self._as_spx_mesh(self._build_mesh(axis_types="manual"))
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_manual_mesh", "set_manual_mesh", auto_created=True)
        return mesh

    def _stage_spmd_devices(self) -> np.ndarray:
        """Return the SPMD device array for the layer's pipeline stage.

        When ``self.mesh`` carries an MPMD axis (pp > 1), the global device
        grid spans every pipeline stage; expert parallelism lives *inside*
        a stage, so we slice down to the owning stage and let
        ``_mesh_shape_ep`` lay (dp, ep, tp) over its SPMD sub-mesh.

        ``BaseMoeModule.__init__`` evaluates ``config.auto_expert_mesh``
        and ``config.expert_mesh`` while the calling model is in a
        ``spx.assign_stage(total=num_layers, current=layer_idx)`` block
        (see e.g. ``modeling_qwen3_moe.py``). ``current_stage_assignment``
        therefore returns this layer's ``(current, total)`` hint, which
        ``resolve_stage_rank`` projects onto the live ``mpmd_dim``. Each
        layer caches its own stage's expert mesh, so per-layer
        ``shard_map`` calls see the devices their stage actually runs on.

        Outside an ``assign_stage`` scope there's no per-layer hint, and
        stage 0 is the only sensible fallback.
        """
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
        if owner is None:
            owner = 0
        return mpmd.submesh(owner).devices.flatten()

    def _build_expert_mesh(self, axis_types: tuple[jax.sharding.AxisType, ...]) -> spx.SpxMesh:
        """Construct the ``(dp, ep, tp)`` expert mesh on the current stage's sub-mesh.

        Args:
            axis_types: 3-tuple of :class:`jax.sharding.AxisType` values
                (one per axis: dp, ep, tp) describing the desired axis
                semantics (Auto / Explicit / Manual).

        Returns:
            spx.SpxMesh: An SpectraX mesh sized for the current pipeline
            stage's SPMD sub-mesh with experts folded according to
            ``fsdp_is_ep_bound`` / ``sp_is_ep_bound``.
        """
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
        """Get the mesh configuration for expert parallelism.

        Creates a mesh with expert-parallel axes folded according to the
        `fsdp_is_ep_bound` and `sp_is_ep_bound` configuration flags. This mesh
        is used for MoE (Mixture of Experts) models to distribute experts
        across devices with explicit axis types. When the parent mesh carries
        an MPMD pipeline axis, the expert mesh is built from a single stage's
        sub-mesh so (dp, ep, tp) lay over SPMD devices only.

        Returns:
            spx.SpxMesh: A mesh with explicit axis types configured for
                expert parallelism with (dp, ep, tp) axis ordering.
        """
        return self._build_expert_mesh(
            axis_types=(
                jax.sharding.AxisType.Explicit,
                jax.sharding.AxisType.Explicit,
                jax.sharding.AxisType.Explicit,
            ),
        )

    @property
    def expert_abstract_mesh(self) -> jax.sharding.AbstractMesh:
        """Get the abstract mesh descriptor for expert parallelism.

        Returns an abstract mesh that matches the `expert_mesh` axis sizes
        and names. Abstract meshes are lightweight representations used for
        sharding specification without device assignment.

        Returns:
            jax.sharding.AbstractMesh: An abstract mesh descriptor with the same
                axis configuration as `expert_mesh`.
        """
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
        """Get the mesh for expert parallelism with automatic axis types.

        Similar to `expert_mesh`, but uses `jax.sharding.AxisType.Auto` for
        all axes, allowing JAX to automatically determine the optimal sharding
        strategy based on the computation graph.

        Returns:
            spx.SpxMesh: A mesh with auto axis types configured for
                expert parallelism with (dp, ep, tp) axis ordering.
        """
        return self._build_expert_mesh(
            axis_types=(
                jax.sharding.AxisType.Auto,
                jax.sharding.AxisType.Auto,
                jax.sharding.AxisType.Auto,
            ),
        )

    @staticmethod
    def _as_spx_mesh(mesh: MeshLike) -> spx.SpxMesh:
        """Coerce any mesh-like value to an :class:`spx.SpxMesh`.

        If *mesh* is already an :class:`spx.SpxMesh`, it is returned as-is.
        Otherwise it is converted to a ``jax.sharding.Mesh`` via
        :func:`spx.to_jax_mesh` and wrapped in an ``SpxMesh`` whose
        ``mpmd_axis`` is computed by :func:`_compute_mpmd_axis`.

        Args:
            mesh: A ``jax.sharding.Mesh``, ``spx.SpxMesh``, or any value
                accepted by :func:`spx.to_jax_mesh`.

        Returns:
            spx.SpxMesh: A SpectraX mesh with MPMD axis info populated.
        """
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
        """Propagate a mesh to ``self`` and all declared sub-configurations.

        Cascades a mesh assignment through any ``sub_configs`` (e.g. text /
        vision sub-configs on multimodal models) so all parts of a composite
        config agree on the active device topology.

        Args:
            mesh: JAX device mesh (or compatible value) to propagate.
            attr_name_on_self: Hidden cache attribute to update on this
                config and its sub-configs (e.g. ``"_hidden_mesh"``).
            setter_method_name: Public setter to invoke on sub-configs when
                present (e.g. ``"set_model_mesh"``).
            auto_created: Whether topology overrides may invalidate this cache.
                False for explicit user assignments, True for lazy construction.
            _visited: Shared identity set to guard cyclic config graphs.
        """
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
        """Sets a custom mesh for the model, overriding the auto-generated one.

        Args:
            mesh: JAX device mesh to use for this model.
        """
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_mesh", "set_model_mesh")

    def set_explicit_mesh(self, mesh: MeshLike):
        """Sets a custom explicit-axis mesh for the model.

        Args:
            mesh: JAX device mesh to use for this model.
        """
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_explicit_mesh", "set_explicit_mesh")

    def set_manual_mesh(self, mesh: MeshLike):
        """Sets a custom manual-axis mesh for the model.

        Args:
            mesh: JAX device mesh to use for this model.
        """
        self._propagate_mesh_to_sub_configs(mesh, "_hidden_manual_mesh", "set_manual_mesh")

    def get_mesh(self) -> spx.SpxMesh:
        """Return the device mesh for this configuration.

        Equivalent to the :attr:`mesh` property; kept as a method for callers that prefer an explicit getter.

        Returns:
            spx.SpxMesh: The (lazily created or explicitly set) device mesh.
        """
        return self.mesh

    def get_operation_metadata(
        self,
        *,
        runtime_dtype: jax.typing.DTypeLike | None = None,
        runtime_softmax_dtype: jax.typing.DTypeLike | None = None,
        require_mesh: bool = False,
    ) -> OperationMetadata:
        """Return a cached :class:`~easydel.operations.OperationMetadata` bound to this config.

        Backed by :func:`easydel.operations.resolve_operation_metadata`, which uses
        an external identity-keyed weakref cache so ``self.__dict__``, ``hash(self)``,
        and ``self == copy.deepcopy(self)`` remain completely unchanged.

        Args:
            runtime_dtype: Optional compute dtype override (defaults to ``self.attn_dtype``).
            runtime_softmax_dtype: Optional softmax accumulator dtype override
                (defaults to ``self.attn_softmax_dtype``).
            require_mesh: When ``True``, require an active or config-bound mesh
                rather than allowing a meshless metadata instance.

        Returns:
            Cached :class:`~easydel.operations.OperationMetadata` instance.
        """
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
        """Resolve and cache any registered :class:`~easydel.operations.OperationRegistry` op.

        Backed by :func:`easydel.operations.resolve_operation`, avoiding any
        mutation of ``self.__dict__`` and returning the same cached instance on
        repeated calls until an op-cache-relevant config field or active mesh changes.

        Args:
            name: Registered operation name or alias (e.g. ``"fused_mlp"``,
                ``"flash_attn2"``, ``"gated_delta_rule"``, ``"ssm2"``).
            runtime_dtype: Optional compute dtype override (defaults to ``self.attn_dtype``).
            runtime_softmax_dtype: Optional softmax accumulator dtype override
                (defaults to ``self.attn_softmax_dtype``).
            requires_cache: Optional instance-level override for cache discovery.

        Returns:
            Cached :class:`~easydel.operations.BaseOperation` instance.
        """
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
        """Set or remove a single per-operation kernel configuration override.

        Updates ``self.operation_configs`` without mutating any previously shared
        dictionary and invalidates this config's cached operation instances.

        Args:
            name: Registered :class:`~easydel.operations.OperationRegistry` name
                or alias (or specialized config key).
            op_config: Operation config object (or dict), or ``None`` to clear
                the override for ``name``.

        Returns:
            ``self`` for method chaining.
        """
        return self.set_operation_configs({name: op_config})

    def set_operation_configs(
        self,
        configs: collections.abc.Mapping[str, BaseOperationConfig | dict[str, tp.Any] | None] | None = None,
        **kwargs: BaseOperationConfig | dict[str, tp.Any] | None,
    ) -> EasyDeLBaseConfig:
        """Update one or more per-operation kernel configuration overrides.

        Accepts any registered :class:`~easydel.operations.OperationRegistry`
        name or alias via a mapping and/or keyword arguments, updates
        ``self.operation_configs``, and invalidates this config's cached
        operation instances.

        Args:
            configs: Optional mapping from operation name to config override
                (pass ``None`` as a value to remove that override).
            **kwargs: Additional operation config overrides by name.

        Returns:
            ``self`` for method chaining.
        """
        updated = dict(self.operation_configs) if self.operation_configs is not None else {}
        if configs is not None:
            for name, op_cfg in configs.items():
                if op_cfg is None:
                    updated.pop(name, None)
                else:
                    updated[name] = op_cfg
        for name, op_cfg in kwargs.items():
            if op_cfg is None:
                updated.pop(name, None)
            else:
                updated[name] = op_cfg
        self.operation_configs = updated if updated else None
        self._invalidate_operation_cache()
        return self

    def jax_mesh(self):
        """Deprecated method for getting the JAX mesh.

        Deprecated:
            Use `mesh` property or `get_mesh()` method instead.

        Returns:
            JAX device mesh.
        """
        warnings.warn("`jax_mesh` is deprecated use `get_mesh` or `mesh`", DeprecationWarning, stacklevel=2)
        return self.get_mesh()

    @classmethod
    def _set_token_in_kwargs(cls, kwargs: dict[str, tp.Any], token: str | bool | None = None) -> None:
        """Normalize auth token arguments for Hugging Face Hub utilities.

        Args:
            kwargs: Keyword-argument dictionary that will be forwarded to a
                Hugging Face Hub call; mutated in place to hold a canonical
                ``token`` key.
            token: Optional explicit token override. When ``None``, an
                existing legacy ``use_auth_token`` entry is promoted to
                ``token`` for downstream HF compatibility.
        """
        if token is not None:
            kwargs["token"] = token
            return
        if "token" not in kwargs and "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")

    def get_axis_dims(self) -> collections.abc.Sequence[int]:
        """Returns the device mesh axis dimensions for parallelism.

        Returns:
            Sequence of integers specifying the size of each parallelism axis.
            Typically (dp_size, fsdp_size, ep_size, tp_size, sp_size).
            Value of -1 means "use all remaining devices for this axis".

        Example:
            >>> config.sharding_axis_dims = (2, 4, 1, 1, 1)
            >>> dims = config.get_axis_dims()
            >>> # dims = (2, 4, 1, 1, 1) - 2 data parallel, 4 FSDP, rest replicated
        """
        return self.sharding_axis_dims

    def get_axis_names(self) -> collections.abc.Sequence[str]:
        """Returns the logical names for each device mesh axis.

        Returns:
            Sequence of strings naming each parallelism axis.
            Typically ("pp", "dp", "fsdp", "ep", "tp", "sp") for pipeline,
            data parallel, fully sharded data parallel, expert parallel,
            tensor parallel, and sequence parallel respectively.

        Example:
            >>> names = config.get_axis_names()
            >>> # names = ('pp', 'dp', 'fsdp', 'ep', 'tp', 'sp')
        """
        return self.sharding_axis_names

    def get_backend(self) -> str:
        """Returns the JAX backend platform being used.

        Retrieves the configured backend (e.g., 'gpu', 'tpu', 'cpu'), or falls back
        to the default JAX backend if not explicitly set.

        Returns:
            Backend platform string. Common values: 'gpu', 'tpu', 'cpu'.

        Example:
            >>> config = EasyDeLBaseConfig(backend='gpu')
            >>> config.get_backend()
            'gpu'
            >>>
            >>> # With no backend set, returns JAX default
            >>> config = EasyDeLBaseConfig(backend='')
            >>> config.get_backend()  # Might return 'gpu', 'tpu', etc.
        """
        return self.backend if self.backend else jax.extend.backend.get_backend().platform

    def read_basics_from_config(self, config: EasyDeLBaseConfig, *, include_loop_config: bool | None = None):
        """Reads and applies basic configuration attributes from another config instance.

        Copies EasyDeL-specific attributes like sharding, attention mechanism,
        quantization settings, etc. from the provided config.

        Args:
            config: Source configuration to read attributes from.
            include_loop_config: Whether to also copy loop-transformer keys
                (:data:`_LOOP_CONFIG_KEYS`). When ``None``, copies them only when
                ``config`` is not a composite config with ``sub_configs`` and
                ``self`` is not a non-text sub-config (e.g. ``vision_config``),
                preventing composite defaults from overwriting saved text-config
                loop settings or leaking into vision encoders.
        """
        base_reads = [
            "sharding_axis_dims",
            "sharding_dcn_axis_dims",
            "sharding_axis_names",
            "attn_mechanism",
            "decode_attn_mechanism",
            "mla_attn_mechanism",
            "mla_attn_dtype",
            "mla_attn_softmax_dtype",
            "blocksize_k",
            "blocksize_q",
            "blocksize_b",
            "moe_tiling_size_batch",
            "moe_tiling_size_seqlen",
            "moe_tiling_size_dim",
            "axis_policy",
            "partition_axis",
            "use_sharded_kv_caching",
            "backend",
            "platform",
            "easy_method",
            "bits",
            "scan_ring_attention",
            "scan_attention_layers",
            "scan_layers",
            "pipeline_stage_regions",
            "pipeline_virtual_stages",
            "pipeline_stage_layout",
            "pipeline_terminal_stage_layer_reserve",
            "use_sharding_constraint",
            "use_scan_mlp",
            "scan_mlp_chunk_size",
            "sequence_axis_name",
            "gradient_checkpointing",
            "gradient_checkpointing_targets",
            "precompute_masks",
            "lmhead_chunksize",
            "kv_cache_quantization_config",
            "quantization_config",
            "use_qmm_best_config",
            "qmm_platform_override",
            "qmm_tpu_path_override",
            "kv_cache_sharding_sequence_axis_name",
            "flash_attention_backward_pass_impl",
            "attn_dtype",
            "kvdtype",
            "attn_softmax_dtype",
            "moe_method",
            "moe_force_xla_gmm",
            "use_ring_of_experts",
            "use_expert_tensor_mode",
            "fsdp_is_ep_bound",
            "sp_is_ep_bound",
            "moe_chunk_size",
            "moe_defer_tp_reduce",
            "moe_row_gather_kernel",
            "moe_shared_expert_fused_kernel",
            "moe_prefill_bf16_ep_reduce",
            "moe_decode_matmul_combine",
            "moe_decode_fused_segment_kernel",
            "moe_local_expert_ffn",
            "moe_local_ffn_window_rows",
            "moe_fsdp_shard_expert_weights",
            "moe_ep_carries_batch",
            "moe_batch_axes_follow_resolver",
            "gather_shared_projection_input",
            "kda_chunk_impl",
            "kda_chunk_precision",
            "kda_serving_ep_split",
            "kda_replicate_gate_low_rank",
            "kda_fused_decode_kernel",
            "hc_prefill_fused_kernels",
            "decode_allreduce_bf16_wire",
            "index_scoring_kernel",
            "dsa_sparse_training",
            "dsa_pool_training",
            "dsa_pool_query_chunk",
            "dsa_pool_kernel",
            "dsa_serving_ep_split",
            "dsa_serving_ep_balance",
            "layer_scan_options",
            "use_fused_mlp",
            "collective_matmul_impl",
            "fcm_max_ratio",
            "fcm_min_ratio",
            "operation_configs",
        ]
        for key in base_reads:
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
        """Return a mesh axis size known without building a mesh.

        Prefers an already attached mesh, otherwise reads ``sharding_axis_dims`` /
        ``sharding_axis_names``. An auto-filled (``-1``) or missing axis yields ``None``.

        Args:
            axis_name: Physical mesh axis name (for example ``"sp"``).

        Returns:
            int | None: The axis size, or ``None`` when it cannot be determined statically.
        """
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
        names = tuple(names)
        dims = tuple(dims)
        if axis_name not in names or len(names) != len(dims):
            return None
        size = int(dims[names.index(axis_name)])
        return None if size < 1 else size

    def _maybe_extend_batch_axis_for_ep(self) -> None:
        """Extend the activation batch axis with the expert axis for ep-carried batch.

        When ``moe_ep_carries_batch`` is enabled and the layout passes
        :func:`easydel.layers.moe._layout_planner.ep_carries_batch_inactive_reason`
        (fsdp not folded into the expert axis, sp folded only when sp has size
        1, no ring/expert-tensor mode), the token batch of *every*
        activation — not just the fused-MoE ``shard_map`` — should shard over
        the expert axis: non-MoE layers then hold ``B/(dp*fsdp*ep)`` tokens
        per core and the reshard at the MoE boundary disappears. Every
        activation resolves the logical ``BATCH`` axis through
        ``PartitionAxis.batch_axis``, so appending the expert axis here
        extends the layout model-wide. ``decode_batch_axis`` is deliberately
        left untouched: autoregressive decode batches are small and keep the
        historical ep-replicated placement.

        Idempotent — a batch axis that already names the expert axis is kept
        as is, so calling this from both ``__init__`` and
        ``add_basic_configurations`` is safe. When the batch does not divide
        by ``dp*fsdp*ep`` at runtime, spec sanitization drops the trailing
        axis and activations quietly fall back to ``(fsdp, dp)`` batch
        sharding (the fused MoE then reshards at its boundary).
        """
        if not getattr(self, "moe_ep_carries_batch", False):
            return
        # Lazy import: easydel.layers.moe depends on this config.
        from easydel.layers.moe._layout_planner import ep_carries_batch_inactive_reason

        partition_axis = self.partition_axis
        ep_name = getattr(partition_axis, "expert_parallel_axis", "ep") if partition_axis is not None else "ep"
        sp_name = getattr(partition_axis, "sequence_parallel_axis", "sp") if partition_axis is not None else "sp"
        ep_size = self._static_mesh_axis_size(ep_name)
        sp_size = self._static_mesh_axis_size(sp_name)
        reason = ep_carries_batch_inactive_reason(
            # Unknown sizes keep the permissive ep assumption and the conservative sp assumption.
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

    def add_basic_configurations(
        self,
        sharding_axis_dims: collections.abc.Sequence[int] = NOT_GIVEN,
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = NOT_GIVEN,
        sharding_axis_names: collections.abc.Sequence[str] = NOT_GIVEN,
        attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = NOT_GIVEN,
        decode_attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = NOT_GIVEN,
        mla_attn_mechanism: AVAILABLE_ATTENTION_MECHANISMS = NOT_GIVEN,
        mla_attn_dtype: jnp.dtype | str | None = NOT_GIVEN,
        mla_attn_softmax_dtype: jnp.dtype | str | None = NOT_GIVEN,
        blocksize_k: int = NOT_GIVEN,
        blocksize_q: int = NOT_GIVEN,
        blocksize_b: int = NOT_GIVEN,
        moe_tiling_size_batch: int = NOT_GIVEN,
        moe_tiling_size_seqlen: int = NOT_GIVEN,
        moe_tiling_size_dim: int = NOT_GIVEN,
        axis_policy: AxisPolicy | dict[str, tp.Any] = NOT_GIVEN,
        partition_axis: PartitionAxis = NOT_GIVEN,
        use_sharded_kv_caching: bool = NOT_GIVEN,
        backend: EasyDeLBackends | None = NOT_GIVEN,
        platform: EasyDeLPlatforms | None = NOT_GIVEN,
        easy_method: tp.Literal["train", "serve", "convert"] = NOT_GIVEN,
        bits: int | None = NOT_GIVEN,
        scan_ring_attention: bool = NOT_GIVEN,
        scan_attention_layers: bool = NOT_GIVEN,
        scan_layers: bool = NOT_GIVEN,
        use_fused_mlp: bool = NOT_GIVEN,
        collective_matmul_impl: str = NOT_GIVEN,
        pipeline_stage_regions: bool = NOT_GIVEN,
        pipeline_virtual_stages: int = NOT_GIVEN,
        pipeline_stage_layout: tp.Literal["contiguous", "interleaved", "loop"] = NOT_GIVEN,
        pipeline_terminal_stage_layer_reserve: int = NOT_GIVEN,
        use_sharding_constraint: bool = NOT_GIVEN,
        use_scan_mlp: bool = NOT_GIVEN,
        scan_mlp_chunk_size: int = NOT_GIVEN,
        sequence_axis_name: str = NOT_GIVEN,
        gradient_checkpointing: EasyDeLGradientCheckPointers = NOT_GIVEN,
        gradient_checkpointing_targets: list[AVAILABLE_GRADIENT_CHECKPOINT_TARGETS] | None = NOT_GIVEN,
        precompute_masks: bool = NOT_GIVEN,
        kv_cache_quantization_config: QuantizationConfig | None = NOT_GIVEN,
        quantization_config: QuantizationConfig | None = NOT_GIVEN,
        use_qmm_best_config: bool = NOT_GIVEN,
        qmm_platform_override: str | None = NOT_GIVEN,
        qmm_tpu_path_override: str | None = NOT_GIVEN,
        kv_cache_sharding_sequence_axis_name: str | tuple[str, ...] = NOT_GIVEN,
        flash_attention_backward_pass_impl: tp.Literal["triton", "xla"] = NOT_GIVEN,
        attn_dtype: jnp.dtype = NOT_GIVEN,
        kvdtype: jnp.dtype | None = NOT_GIVEN,
        attn_softmax_dtype: jnp.dtype = NOT_GIVEN,
        moe_method: AVAILABLE_MOE_METHODS = NOT_GIVEN,
        moe_force_xla_gmm: bool = NOT_GIVEN,
        use_ring_of_experts: bool = NOT_GIVEN,
        use_expert_tensor_mode: bool = NOT_GIVEN,
        fsdp_is_ep_bound: bool = NOT_GIVEN,
        sp_is_ep_bound: bool = NOT_GIVEN,
        moe_chunk_size: int | None = NOT_GIVEN,
        moe_defer_tp_reduce: bool | None = NOT_GIVEN,
        moe_row_gather_kernel: bool | None = NOT_GIVEN,
        moe_local_expert_ffn: bool = NOT_GIVEN,
        moe_shared_expert_fused_kernel: bool = NOT_GIVEN,
        moe_prefill_bf16_ep_reduce: bool = NOT_GIVEN,
        moe_decode_matmul_combine: bool = NOT_GIVEN,
        moe_decode_fused_segment_kernel: bool = NOT_GIVEN,
        moe_local_ffn_window_rows: int | None = NOT_GIVEN,
        moe_fsdp_shard_expert_weights: bool = NOT_GIVEN,
        moe_ep_carries_batch: bool = NOT_GIVEN,
        moe_batch_axes_follow_resolver: bool = NOT_GIVEN,
        gather_shared_projection_input: bool | None = NOT_GIVEN,
        kda_chunk_impl: str | None = NOT_GIVEN,
        kda_chunk_precision: str = NOT_GIVEN,
        kda_serving_ep_split: bool | None = NOT_GIVEN,
        kda_replicate_gate_low_rank: bool = NOT_GIVEN,
        kda_fused_decode_kernel: bool = NOT_GIVEN,
        hc_prefill_fused_kernels: bool = NOT_GIVEN,
        decode_allreduce_bf16_wire: bool = NOT_GIVEN,
        index_scoring_kernel: str | None = NOT_GIVEN,
        dsa_sparse_training: bool | None = NOT_GIVEN,
        dsa_pool_training: bool = NOT_GIVEN,
        dsa_pool_query_chunk: int = NOT_GIVEN,
        dsa_pool_kernel: str | None = NOT_GIVEN,
        dsa_serving_ep_split: bool | None = NOT_GIVEN,
        dsa_serving_ep_balance: bool = NOT_GIVEN,
        layer_scan_options: dict[str, tp.Any] | None = NOT_GIVEN,
        operation_configs: dict[str, BaseOperationConfig] | None = NOT_GIVEN,
        loop_mode: tp.Literal["shared", "expanded"] = NOT_GIVEN,
        loop_start_layer: int | None = NOT_GIVEN,
        loop_end_layer: int | None = NOT_GIVEN,
        loop_insert_layer: int | None = NOT_GIVEN,
        loop_core_num_layers: int | None = NOT_GIVEN,
        loop_source_start_layer: int | None = NOT_GIVEN,
        loop_core_layer_types: list[str] | None = NOT_GIVEN,
        num_loop_iterations: int = NOT_GIVEN,
        loop_gate_type: str = NOT_GIVEN,
        loop_gate_init_biases: list[float] | tuple[float, ...] | None = NOT_GIVEN,
        loop_use_iteration_embedding: bool = NOT_GIVEN,
        loop_gate_stochastic_rounding: bool = NOT_GIVEN,
        loop_kv_cache_mode: str = NOT_GIVEN,
        loop_kv_sliding_window: int = NOT_GIVEN,
        loop_kv_overlap: bool = NOT_GIVEN,
        loop_zero_init_residual_proj: bool = NOT_GIVEN,
        loop_stop_gradient_prelude: bool = NOT_GIVEN,
        loop_freeze_base_trunk: bool = NOT_GIVEN,
        loop_bypass_core: bool = NOT_GIVEN,
        loop_reentry_mode: tp.Literal["none", "gated"] = NOT_GIVEN,
        loop_reentry_init_bias: float = NOT_GIVEN,
        loop_aux_step_loss_weight: float = NOT_GIVEN,
        **kwargs,
    ):
        """
        Populate baseline EasyDeL attributes on an existing config instance.

        Each argument mirrors the constructor but is optional: passing `NOT_GIVEN`
        leaves any existing attribute untouched, while a provided value overwrites
        the current setting. If an attribute is missing entirely, a sensible default
        is applied via `set_attrs_smartly`. This helper is used by derived configs
        (and their `sub_configs`) to keep sharding/attention/quantization knobs in
        sync without re-implementing initialization logic.

        Args:
            sharding_axis_dims: Fallback mesh sizes for ``(pp, dp, fsdp, ep, tp, sp)``,
                defaulting to ``(1, 1, -1, 1, 1, 1)``.
            sharding_dcn_axis_dims: Optional DCN mesh sizes (default ``None``).
            sharding_axis_names: Mesh axis labels, default ``("pp", "dp", "fsdp", "ep", "tp", "sp")``.
            attn_mechanism: Attention mechanism to use (default ``"vanilla"``).
            decode_attn_mechanism: Optional decode-time attention mechanism.
            mla_attn_mechanism: MLA-layer-specific attention mechanism override
                (default ``"auto"``).
            mla_attn_dtype: Optional MLA-specific attention activation dtype
                (defaults to ``attn_dtype``).
            mla_attn_softmax_dtype: Optional MLA-specific softmax dtype
                (defaults to ``attn_softmax_dtype``).
            blocksize_k: Attention key block size, default ``512`` when unset.
            blocksize_q: Attention query block size, default ``512`` when unset.
            blocksize_b: Batch/block size used by attention kernels (default ``1``).
            moe_tiling_size_batch: Batch tiling for MoE kernels (default ``4``).
            moe_tiling_size_seqlen: Sequence tiling for MoE kernels (default ``128``).
            moe_tiling_size_dim: Hidden-dim tiling for MoE kernels (default ``128``).
            partition_axis: PartitionAxis describing logical mesh layout (default ``PartitionAxis()``).
            use_sharded_kv_caching: Whether to shard KV caches (default ``False``).
            backend: Backend string, default ``None`` (falls back to JAX default).
            platform: Platform hint, default ``"jax"``.
            easy_method: EasyDeL execution mode, default ``EasyMethod.TRAIN``.
            bits: Optional quantization bit width, default ``None``.
            scan_ring_attention: Enable scan for ring attention (default ``True``).
            scan_attention_layers: Enable scan for attention blocks (default ``True``).
            scan_layers: Enable scan for repeated model layers when supported.
            pipeline_stage_regions: Emit SpectraX ``sxstage_region`` markers around EasyDeL module calls.
            pipeline_virtual_stages: Logical virtual pipeline stages per physical pipeline rank.
            pipeline_stage_layout: Virtual-stage to physical PP-rank layout.
            pipeline_terminal_stage_layer_reserve: Extra logical layer slots reserved for terminal-stage norm/head/loss.
            use_sharding_constraint: Insert sharding constraints (default ``False``).
            use_scan_mlp: Enable scan for MLPs (default ``False``).
            scan_mlp_chunk_size: Chunk size for scanned MLPs (default ``1024``).
            sequence_axis_name: Label for the sequence/attention axis (default ``"sp"``).
            gradient_checkpointing: Gradient checkpointing policy (default ``EasyDeLGradientCheckPointers.NONE``).
            gradient_checkpointing_targets: Optional list of checkpoint targets to include/exclude (default ``None``).
            precompute_masks: Whether to precompute and cache masks (default ``True``).
            kv_cache_quantization_config: KV cache quantization config (default ``None`` = no quantization).
            quantization_config: Linear-layer quantization config (default ``None`` = no quantization).
            use_qmm_best_config: Whether quantized linear kernels request
                ejkernel tuned block configs by default (default ``False``).
            qmm_platform_override: Optional explicit quantized-matmul platform override.
            qmm_tpu_path_override: Optional explicit quantized-matmul TPU path override.
            kv_cache_sharding_sequence_axis_name: Axis name(s) for KV cache sharding (default ``"sp"``).
            flash_attention_backward_pass_impl: Backward kernel for flash attention (default ``"triton"``).
            attn_dtype: Attention activation dtype (default ``jnp.float32``).
            kvdtype: KV cache dtype (defaults to `attn_dtype` when unset).
            attn_softmax_dtype: Softmax computation dtype (default ``jnp.float32``).
            moe_method: MoE implementation to use (default ``DEFAULT_MOE_METHOD``).
            moe_force_xla_gmm: Force XLA GMM kernels for MoE (default ``False``).
            use_ring_of_experts: Dispatch experts with a ring topology (default ``RING_EXPERTS``).
            use_expert_tensor_mode: Treat experts as a tensor-parallel axis (default ``EXPERT_TP_MODE``).
            fsdp_is_ep_bound: Fold FSDP into the expert axis when building expert meshes.
            sp_is_ep_bound: Fold sequence-parallel into the expert axis when building expert meshes
                (default ``SP_IS_EP_BOUND``, i.e. ``False``).
            moe_chunk_size: Token chunk size of the chunk-scanned fused-MoE dispatch (``0``: single pass; ``None``,
                the default: on TPU outside inference mode, chunks of at most 2 GiB per shard where one pass needs
                more).
            moe_defer_tp_reduce: Reduce the MoE output over TP after the top-k combine (chunked dispatch;
                single-pass replicated-expert dispatch under inference mode; ``None``, the default: the MoE layer
                decides; ``False``: off).
            moe_row_gather_kernel: Run the fused-MoE dispatch/combine row gathers through the Pallas TPU
                row-gather kernels (``None``, the default: wherever they apply; ``False``: never).
            moe_local_expert_ffn: In expert-tensor mode, run each device
            moe_shared_expert_fused_kernel: Run the folded W8A8 shared expert in eJKernel's ``shared_expert_w8a8``
                kernel under inference mode (default ``False``; approximate).'s experts through the ejkernel
                ``moe_local_ffn`` op (default ``False``).
            moe_prefill_bf16_ep_reduce: bf16 expert-axis reduce-scatter in the inference prefill MoE dispatch
                (default ``False``; approximate).
            moe_decode_matmul_combine: fp32 matmul top-k combine in the inference decode MoE dispatch
                (default ``False``; approximate).
            moe_decode_fused_segment_kernel: One Pallas kernel for the decode MoE segment of each expert shard
                (default ``False``; approximate).
            moe_local_ffn_window_rows: Rows per ``moe_local_expert_ffn`` window and per local-row window of the
                inference-mode ``moe_defer_tp_reduce`` dispatch (default ``None`` = automatic).
            moe_fsdp_shard_expert_weights: Shard MoE expert weights over FSDP at rest and gather at use
                (default ``False``).
            moe_ep_carries_batch: Shard the token batch over the expert axis and dispatch tokens to
                their expert-owning shard (MaxText-style "ep carries batch"; default ``False``).
            moe_batch_axes_follow_resolver: Order the fused-MoE batch axes like the runtime resolver's
                hidden-state spec (default ``False``).
            gather_shared_projection_input: All-gather a hidden state shared by several column projections over tp
                once (``None``, the default: the layer decides, in inference mode only; ``False``: off).
            kda_chunk_impl: Chunked KDA implementation, ``"scan"`` or ``"kda_chunk"`` (``None``, the default:
                ``"kda_chunk"`` where its Pallas TPU path runs, ``"scan"`` elsewhere).
            kda_chunk_precision: Non-inverse dot precision of ``"kda_chunk"`` (default ``"highest"``).
            kda_serving_ep_split: Split eSurge KDA heads over the head and expert-parallel axes (``None``, the
                default: wherever they divide; ``False``: never).
            kda_replicate_gate_low_rank: Replicate the KDA ``f_a_proj`` / ``g_a_proj`` weights (default ``False``).
            kda_fused_decode_kernel: Run eSurge KDA pure-decode steps in the fused ``ragged_kda_conv_decode`` kernel
                (default ``False``).
            hc_prefill_fused_kernels: Run eSurge prefill mHC sites in the ``mhc_prefill_*`` Pallas kernels (default
                ``False``; approximate).
            decode_allreduce_bf16_wire: Activation-dtype wire for the eSurge decode MoE / KDA ``o_proj``
                all-reduces (default ``False``; approximate).
            index_scoring_kernel: Indexer multi-query scoring, ``"xla"`` or ``"pallas"`` (``None``, the default:
                ``"pallas"`` on TPU, ``"xla"`` elsewhere).
            dsa_sparse_training: Force / forbid the sparse DSA training kernel; ``None`` = automatic (default).
            dsa_pool_training: Pool-selection DSA training path for pooled indexers (default ``False``).
            dsa_pool_query_chunk: Queries per ``dsa_pool_training`` selection chunk (default ``2048``).
            dsa_pool_kernel: ``dsa_pool_training`` attention kernel, ``"bitmap"`` or ``"gather"`` (``None``, the
                default: ``"gather"`` on TPU where that kernel applies, ``"bitmap"`` otherwise).
            dsa_serving_ep_split: Split DSA serving attention over the expert-parallel axis (``None``, the
                default: wherever it applies; ``False``: never).
            dsa_serving_ep_balance: Serving only, approximate: balance the DSA expert-parallel token windows
                (default ``False``).
            layer_scan_options: Per-scope ``ModuleList.scan`` lowering options (default ``None``).
            operation_configs: Optional mapping from registered operation name to
                its eJKernel :class:`BaseOperationConfig` override (default ``None``).
            **kwargs: Extra attributes to attach to this config and any defined ``sub_configs``.
        """

        set_attrs_smartly(self, "sharding_axis_dims", DEFAULT_SHARDING_AXIS_DIMS, sharding_axis_dims)
        set_attrs_smartly(self, "sharding_dcn_axis_dims", None, sharding_dcn_axis_dims)
        set_attrs_smartly(self, "sharding_axis_names", DEFAULT_SHARDING_AXIS_NAMES, sharding_axis_names)
        set_attrs_smartly(self, "blocksize_q", 512, blocksize_q)
        set_attrs_smartly(self, "blocksize_k", 512, blocksize_k)
        set_attrs_smartly(self, "blocksize_b", 1, blocksize_b)
        set_attrs_smartly(self, "moe_tiling_size_batch", 4, moe_tiling_size_batch)
        set_attrs_smartly(self, "moe_tiling_size_seqlen", 128, moe_tiling_size_seqlen)
        set_attrs_smartly(self, "moe_tiling_size_dim", 128, moe_tiling_size_dim)
        if axis_policy is NOT_GIVEN:
            set_attrs_smartly(self, "axis_policy", AxisPolicy(), NOT_GIVEN)
        else:
            normalized_axis_policy = AxisPolicy.from_partition_axis(axis_policy)
            set_attrs_smartly(self, "axis_policy", AxisPolicy(), normalized_axis_policy)
        if partition_axis is NOT_GIVEN or partition_axis is None:
            partition_axis = self.axis_policy.to_partition_axis()
        set_attrs_smartly(self, "partition_axis", self.axis_policy.to_partition_axis(), partition_axis)
        if isinstance(self.partition_axis, dict):
            self.partition_axis = PartitionAxis(**self.partition_axis)
        self.axis_policy = AxisPolicy.from_partition_axis(self.partition_axis)
        set_attrs_smartly(self, "use_sharding_constraint", False, use_sharding_constraint)

        set_attrs_smartly(self, "backend", None, backend)
        set_attrs_smartly(self, "platform", "jax", platform)
        set_attrs_smartly(self, "use_sharded_kv_caching", False, use_sharded_kv_caching)
        set_attrs_smartly(self, "attn_mechanism", "vanilla", attn_mechanism)
        set_attrs_smartly(self, "mla_attn_mechanism", "auto", mla_attn_mechanism)
        set_attrs_smartly(self, "decode_attn_mechanism", None, decode_attn_mechanism)

        set_attrs_smartly(self, "easy_method", EasyMethod.TRAIN, easy_method)
        set_attrs_smartly(self, "bits", None, bits)
        set_attrs_smartly(self, "scan_attention_layers", False, scan_attention_layers)
        set_attrs_smartly(self, "scan_ring_attention", True, scan_ring_attention)
        set_attrs_smartly(self, "scan_layers", False, scan_layers)
        set_attrs_smartly(self, "use_fused_mlp", True, use_fused_mlp)
        set_attrs_smartly(self, "collective_matmul_impl", "auto", collective_matmul_impl)
        set_attrs_smartly(self, "pipeline_stage_regions", False, pipeline_stage_regions)
        set_attrs_smartly(self, "pipeline_virtual_stages", 1, pipeline_virtual_stages)
        set_attrs_smartly(self, "pipeline_stage_layout", "loop", pipeline_stage_layout)
        set_attrs_smartly(
            self,
            "pipeline_terminal_stage_layer_reserve",
            0,
            pipeline_terminal_stage_layer_reserve,
        )
        self.pipeline_terminal_stage_layer_reserve = max(0, int(self.pipeline_terminal_stage_layer_reserve or 0))
        if self.pipeline_stage_layout not in {"contiguous", "interleaved", "loop"}:
            raise ValueError(
                "`pipeline_stage_layout` must be one of 'contiguous', 'interleaved', or 'loop'. "
                f"Got {self.pipeline_stage_layout!r}."
            )
        set_attrs_smartly(self, "use_scan_mlp", False, use_scan_mlp)
        set_attrs_smartly(self, "scan_mlp_chunk_size", 1024, scan_mlp_chunk_size)
        set_attrs_smartly(self, "sequence_axis_name", "sp", sequence_axis_name)
        set_attrs_smartly(self, "kv_cache_sharding_sequence_axis_name", "sp", kv_cache_sharding_sequence_axis_name)
        set_attrs_smartly(self, "gradient_checkpointing", EasyDeLGradientCheckPointers.NONE, gradient_checkpointing)
        set_attrs_smartly(self, "gradient_checkpointing_targets", None, gradient_checkpointing_targets)
        set_attrs_smartly(self, "precompute_masks", True, precompute_masks)
        set_attrs_smartly(self, "kv_cache_quantization_config", None, kv_cache_quantization_config)
        set_attrs_smartly(self, "quantization_config", None, quantization_config)
        set_attrs_smartly(self, "use_qmm_best_config", False, use_qmm_best_config)
        set_attrs_smartly(self, "qmm_platform_override", None, qmm_platform_override)
        set_attrs_smartly(self, "qmm_tpu_path_override", None, qmm_tpu_path_override)
        set_attrs_smartly(self, "flash_attention_backward_pass_impl", "triton", flash_attention_backward_pass_impl)
        set_attrs_smartly(self, "attn_dtype", jnp.bfloat16, attn_dtype)
        set_attrs_smartly(self, "kvdtype", jnp.bfloat16, kvdtype if kvdtype is not None else self.attn_dtype)
        set_attrs_smartly(self, "attn_softmax_dtype", jnp.float32, attn_softmax_dtype)
        set_attrs_smartly(self, "mla_attn_dtype", None, mla_attn_dtype)
        set_attrs_smartly(self, "mla_attn_softmax_dtype", None, mla_attn_softmax_dtype)
        self._coerce_runtime_dtype_fields()
        set_attrs_smartly(self, "moe_method", DEFAULT_MOE_METHOD, moe_method)
        set_attrs_smartly(self, "moe_force_xla_gmm", False, moe_force_xla_gmm)
        set_attrs_smartly(self, "use_ring_of_experts", RING_EXPERTS, use_ring_of_experts)
        set_attrs_smartly(self, "use_expert_tensor_mode", EXPERT_TP_MODE, use_expert_tensor_mode)
        set_attrs_smartly(self, "fsdp_is_ep_bound", FSDP_IS_EP_BOUND, fsdp_is_ep_bound)
        set_attrs_smartly(self, "sp_is_ep_bound", SP_IS_EP_BOUND, sp_is_ep_bound)
        set_attrs_smartly(self, "moe_chunk_size", None, moe_chunk_size)
        self.moe_chunk_size = _non_negative_int_or_none("moe_chunk_size", self.moe_chunk_size)
        set_attrs_smartly(self, "moe_defer_tp_reduce", None, moe_defer_tp_reduce)
        self.moe_defer_tp_reduce = _optional_bool("moe_defer_tp_reduce", self.moe_defer_tp_reduce)
        set_attrs_smartly(self, "moe_row_gather_kernel", None, moe_row_gather_kernel)
        self.moe_row_gather_kernel = _optional_bool("moe_row_gather_kernel", self.moe_row_gather_kernel)
        set_attrs_smartly(self, "moe_shared_expert_fused_kernel", False, moe_shared_expert_fused_kernel)
        self.moe_shared_expert_fused_kernel = bool(self.moe_shared_expert_fused_kernel)
        set_attrs_smartly(self, "moe_prefill_bf16_ep_reduce", False, moe_prefill_bf16_ep_reduce)
        self.moe_prefill_bf16_ep_reduce = bool(self.moe_prefill_bf16_ep_reduce)
        set_attrs_smartly(self, "moe_decode_matmul_combine", False, moe_decode_matmul_combine)
        self.moe_decode_matmul_combine = bool(self.moe_decode_matmul_combine)
        set_attrs_smartly(self, "moe_decode_fused_segment_kernel", False, moe_decode_fused_segment_kernel)
        self.moe_decode_fused_segment_kernel = bool(self.moe_decode_fused_segment_kernel)
        set_attrs_smartly(self, "moe_local_expert_ffn", False, moe_local_expert_ffn)
        set_attrs_smartly(self, "moe_local_ffn_window_rows", None, moe_local_ffn_window_rows)
        self.moe_local_ffn_window_rows = _positive_int_or_none(
            "moe_local_ffn_window_rows", self.moe_local_ffn_window_rows
        )
        set_attrs_smartly(self, "moe_fsdp_shard_expert_weights", False, moe_fsdp_shard_expert_weights)
        set_attrs_smartly(self, "moe_ep_carries_batch", False, moe_ep_carries_batch)
        set_attrs_smartly(self, "moe_batch_axes_follow_resolver", False, moe_batch_axes_follow_resolver)
        set_attrs_smartly(self, "gather_shared_projection_input", None, gather_shared_projection_input)
        self.gather_shared_projection_input = _optional_bool(
            "gather_shared_projection_input", self.gather_shared_projection_input
        )
        set_attrs_smartly(self, "kda_chunk_impl", None, kda_chunk_impl)
        self.kda_chunk_impl = _optional_one_of("kda_chunk_impl", self.kda_chunk_impl, KDA_CHUNK_IMPLS)
        set_attrs_smartly(self, "kda_chunk_precision", "highest", kda_chunk_precision)
        self.kda_chunk_precision = _one_of("kda_chunk_precision", self.kda_chunk_precision, KDA_CHUNK_PRECISIONS)
        set_attrs_smartly(self, "kda_serving_ep_split", None, kda_serving_ep_split)
        self.kda_serving_ep_split = _optional_bool("kda_serving_ep_split", self.kda_serving_ep_split)
        set_attrs_smartly(self, "kda_replicate_gate_low_rank", False, kda_replicate_gate_low_rank)
        self.kda_replicate_gate_low_rank = bool(self.kda_replicate_gate_low_rank)
        set_attrs_smartly(self, "kda_fused_decode_kernel", False, kda_fused_decode_kernel)
        self.kda_fused_decode_kernel = bool(self.kda_fused_decode_kernel)
        set_attrs_smartly(self, "hc_prefill_fused_kernels", False, hc_prefill_fused_kernels)
        self.hc_prefill_fused_kernels = bool(self.hc_prefill_fused_kernels)
        set_attrs_smartly(self, "decode_allreduce_bf16_wire", False, decode_allreduce_bf16_wire)
        self.decode_allreduce_bf16_wire = bool(self.decode_allreduce_bf16_wire)
        set_attrs_smartly(self, "index_scoring_kernel", None, index_scoring_kernel)
        self.index_scoring_kernel = _optional_one_of(
            "index_scoring_kernel", self.index_scoring_kernel, INDEX_SCORING_KERNELS
        )
        set_attrs_smartly(self, "dsa_sparse_training", None, dsa_sparse_training)
        self.dsa_sparse_training = _optional_bool("dsa_sparse_training", self.dsa_sparse_training)
        set_attrs_smartly(self, "dsa_pool_training", False, dsa_pool_training)
        self.dsa_pool_training = bool(self.dsa_pool_training)
        set_attrs_smartly(self, "dsa_pool_query_chunk", 2048, dsa_pool_query_chunk)
        self.dsa_pool_query_chunk = _positive_int("dsa_pool_query_chunk", self.dsa_pool_query_chunk)
        set_attrs_smartly(self, "dsa_pool_kernel", None, dsa_pool_kernel)
        self.dsa_pool_kernel = _optional_one_of("dsa_pool_kernel", self.dsa_pool_kernel, DSA_POOL_KERNELS)
        set_attrs_smartly(self, "dsa_serving_ep_split", None, dsa_serving_ep_split)
        self.dsa_serving_ep_split = _optional_bool("dsa_serving_ep_split", self.dsa_serving_ep_split)
        set_attrs_smartly(self, "dsa_serving_ep_balance", False, dsa_serving_ep_balance)
        set_attrs_smartly(self, "layer_scan_options", None, layer_scan_options)
        normalize_layer_scan_options(self.layer_scan_options)
        set_attrs_smartly(self, "operation_configs", None, operation_configs)
        self._maybe_extend_batch_axis_for_ep()

        _loop_explicit_args = {
            "loop_mode": ("shared", loop_mode),
            "loop_start_layer": (None, loop_start_layer),
            "loop_end_layer": (None, loop_end_layer),
            "loop_insert_layer": (None, loop_insert_layer),
            "loop_core_num_layers": (None, loop_core_num_layers),
            "loop_source_start_layer": (None, loop_source_start_layer),
            "loop_core_layer_types": (None, loop_core_layer_types),
            "num_loop_iterations": (1, num_loop_iterations),
            "loop_gate_type": ("scalar", loop_gate_type),
            "loop_gate_init_biases": (None, loop_gate_init_biases),
            "loop_use_iteration_embedding": (False, loop_use_iteration_embedding),
            "loop_gate_stochastic_rounding": (False, loop_gate_stochastic_rounding),
            "loop_kv_cache_mode": ("separate", loop_kv_cache_mode),
            "loop_kv_sliding_window": (128, loop_kv_sliding_window),
            "loop_kv_overlap": (True, loop_kv_overlap),
            "loop_zero_init_residual_proj": (True, loop_zero_init_residual_proj),
            "loop_stop_gradient_prelude": (False, loop_stop_gradient_prelude),
            "loop_freeze_base_trunk": (False, loop_freeze_base_trunk),
            "loop_bypass_core": (False, loop_bypass_core),
            "loop_reentry_mode": ("none", loop_reentry_mode),
            "loop_reentry_init_bias": (0.0, loop_reentry_init_bias),
            "loop_aux_step_loss_weight": (0.0, loop_aux_step_loss_weight),
        }
        _explicit_loop_overrides: dict[str, tp.Any] = {}
        for _lkey, (_ldefault, _lval) in _loop_explicit_args.items():
            set_attrs_smartly(self, _lkey, _ldefault, _lval)
            if _lval is not NOT_GIVEN:
                _explicit_loop_overrides[_lkey] = getattr(self, _lkey)

        for key_, value_ in kwargs.items():
            if key_ in _REMOVED_BASE_CONFIG_KEYS:
                continue
            setattr(self, key_, value_)
            if key_ in _LOOP_CONFIG_KEYS:
                _explicit_loop_overrides[key_] = value_
        if _explicit_loop_overrides:
            self.validate_loop_config()
        if getattr(self, "sub_configs", None) is not None:
            text_sub = self.get_text_config() if hasattr(self, "get_text_config") else None
            for name, _ in getattr(self, "sub_configs", {}).items():
                sub_cfg = getattr(self, name, None)
                if sub_cfg is None:
                    continue
                is_text_sub = (sub_cfg is text_sub) or (name == "text_config")
                sub_cfg.read_basics_from_config(self, include_loop_config=False)
                if is_text_sub and _explicit_loop_overrides:
                    for _lkey, _lval in _explicit_loop_overrides.items():
                        setattr(sub_cfg, _lkey, _lval)
                for key_, value_ in kwargs.items():
                    if key_ in _REMOVED_BASE_CONFIG_KEYS:
                        continue
                    if not is_text_sub and key_ in _LOOP_CONFIG_KEYS:
                        continue
                    setattr(sub_cfg, key_, value_)
                if is_text_sub and _explicit_loop_overrides and hasattr(sub_cfg, "validate_loop_config"):
                    sub_cfg.validate_loop_config()

    # Attributes to hide from __repr__ and __str__ output.
    # These include EasyDeL-specific configuration attributes that are numerous
    # and would clutter the representation, as well as HuggingFace PretrainedConfig
    # defaults that are typically not modified by users.
    _hidden_repr_attrs: tp.ClassVar[set[str]] = {
        "sharding_axis_dims",
        "sharding_dcn_axis_dims",
        "sharding_axis_names",
        "attn_mechanism",
        "decode_attn_mechanism",
        "mla_attn_mechanism",
        "mla_attn_dtype",
        "mla_attn_softmax_dtype",
        "blocksize_k",
        "blocksize_q",
        "blocksize_b",
        "moe_tiling_size_batch",
        "moe_tiling_size_seqlen",
        "moe_tiling_size_dim",
        "axis_policy",
        "partition_axis",
        "use_sharded_kv_caching",
        "use_sharding_constraint",
        "backend",
        "platform",
        "easy_method",
        "bits",
        "scan_ring_attention",
        "scan_attention_layers",
        "scan_layers",
        "pipeline_stage_regions",
        "pipeline_virtual_stages",
        "pipeline_stage_layout",
        "pipeline_terminal_stage_layer_reserve",
        "use_scan_mlp",
        "scan_mlp_chunk_size",
        "sequence_axis_name",
        "gradient_checkpointing",
        "gradient_checkpointing_targets",
        "precompute_masks",
        "kv_cache_quantization_config",
        "quantization_config",
        "use_qmm_best_config",
        "qmm_platform_override",
        "qmm_tpu_path_override",
        "kv_cache_sharding_sequence_axis_name",
        "flash_attention_backward_pass_impl",
        "attn_dtype",
        "kvdtype",
        "attn_softmax_dtype",
        "fcm_max_ratio",
        "fcm_min_ratio",
        "moe_method",
        "moe_force_xla_gmm",
        "use_expert_tensor_mode",
        "use_ring_of_experts",
        "fsdp_is_ep_bound",
        "sp_is_ep_bound",
        "operation_configs",
        # HuggingFace PretrainedConfig default attributes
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

    def __repr__(self):
        """Return a multi-line summary of public config fields.

        Generates a human-readable representation of the configuration object,
        displaying each attribute on its own line with proper formatting.

        The output:
        - Excludes private attributes (those starting with '_')
        - Hides EasyDeL internal attributes unless `_show_private_attrs` is True
        - Truncates attribute values longer than 1500 characters
        - Replaces newlines in values with indented newlines for readability

        Returns:
            str: Multi-line string representation in the format:
                ClassName(
                    attr1 : value1
                    attr2 : value2
                    ...
                )

        Example:
            >>> config = EasyDeLBaseConfig(hidden_size=768)
            >>> print(repr(config))
            EasyDeLBaseConfig(
                hidden_size : 768
                ...
            )
        """

        string = f"{self.__class__.__name__}(\n"
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            if not self._show_private_attrs and k in self._hidden_repr_attrs:
                continue
            try:
                repr_src = f"  {k} : " + v.__str__().replace("\n", "\n  ") + "\n"
                string += repr_src if len(repr_src) < 1500 else f"  {k} : " + f"{v.__class__.__name__}(...)" + "\n"
            except TypeError:
                pass
        return string + ")"

    def to_diff_dict(self) -> dict[str, Any]:
        """Serialize config to a minimal dictionary with only non-default values.

        Removes all attributes from the configuration that correspond to the default
        config attributes for better readability, while always retaining the `config`
        attribute from the class. Useful for saving compact configuration files that
        only contain customized settings.

        The method compares against both `PretrainedConfig` defaults and the
        class-specific defaults to determine which values to include.

        Returns:
            dict[str, Any]: Dictionary containing only non-default configuration
                attributes, plus essential metadata like `model_type` for nested configs.

        Example:
            >>> config = MyConfig(hidden_size=1024)  # non-default
            >>> diff = config.to_diff_dict()
            >>> # Only contains hidden_size=1024 and other non-defaults
        """
        config_dict = self.to_dict()
        default_config_dict = PretrainedConfig().to_dict()
        # transformers>=5.26 removed ``PretrainedConfig.has_no_defaults_at_init`` in favor
        # of ``default_config_fields()``, which returns ``{}`` for non-dataclass subclasses.
        # Instantiate a default config when possible so EasyDeL class-level defaults that
        # differ from ``PretrainedConfig()`` are still preserved in diffs.
        if getattr(self, "has_no_defaults_at_init", False):
            class_config_dict = {}
        else:
            try:
                class_config_dict = self.__class__().to_dict()
            except TypeError:
                class_config_dict = {}

        serializable_config_dict = {}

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
        """Return True for JAX/NumPy dtype objects and scalar type classes.

        Args:
            value: Arbitrary value to probe.

        Returns:
            bool: ``True`` when ``value`` looks like a dtype object or a
            scalar-type class exposed by numpy/ml_dtypes/jax/torch.
        """
        if isinstance(value, np.dtype):
            return True
        value_module = getattr(value.__class__, "__module__", "")
        if value_module.startswith("torch") and value.__class__.__name__ == "dtype":
            return True
        if isinstance(value, type):
            module = getattr(value, "__module__", "")
            return (
                module.startswith("numpy")
                or module.startswith("ml_dtypes")
                or module.startswith("jax.")
                or module.startswith("torch")
            )
        return False

    @staticmethod
    def _is_torch_dtype_instance(value: tp.Any) -> bool:
        """Return True for concrete ``torch.dtype`` objects without importing torch eagerly.

        Args:
            value: Arbitrary value to probe.

        Returns:
            bool: ``True`` when ``value`` is a torch dtype instance.
        """
        value_module = getattr(value.__class__, "__module__", "")
        return value_module.startswith("torch") and value.__class__.__name__ == "dtype"

    @staticmethod
    def _dtype_name(value: tp.Any) -> str:
        """Convert framework-specific dtype objects into a stable string name.

        Args:
            value: Any dtype-like value (NumPy / JAX dtype, torch.dtype,
                or string).

        Returns:
            str: Canonical name (e.g. ``"bfloat16"``, ``"float32"``) suitable
            for round-tripping through JSON.
        """
        try:
            return np.dtype(value).name
        except TypeError:
            pass
        text = str(value).strip()
        if text.startswith("torch."):
            text = text.removeprefix("torch.")
        return text

    @classmethod
    def _coerce_dtype_spec(cls, value: tp.Any) -> tp.Any:
        """Convert persisted dtype strings back into runtime dtype objects.

        Accepts JSON-serialised dtype names (``"bf16"``, ``"float32"``,
        ``"fp8_e4m3"`` etc.) plus their aliases and converts them back into
        :class:`jnp.dtype` instances. Native torch/NumPy dtype objects are
        passed through unchanged.

        Args:
            value: Persisted dtype representation.

        Returns:
            Any: A runtime dtype object when ``value`` resolves to a known
            spec, otherwise the original ``value``.
        """
        if value is None:
            return None
        if cls._is_torch_dtype_instance(value):
            # HF configs expose `torch_dtype` through the `dtype` property. Preserve
            # concrete torch dtypes so downstream HF model init keeps working.
            return value
        if cls._is_dtype_like(value):
            return jnp.dtype(cls._dtype_name(value))
        if isinstance(value, str):
            aliases = {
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
            normalized = value.strip().lower()
            if normalized.startswith("torch."):
                normalized = normalized.removeprefix("torch.")
            normalized = aliases.get(normalized, normalized)
            try:
                return jnp.dtype(normalized)
            except TypeError:
                return value
        return value

    def _coerce_runtime_dtype_fields(self) -> None:
        """Rehydrate known dtype config fields after loading from serialized JSON.

        Iterates over the canonical dtype attributes
        (``dtype``, ``attn_dtype``, ``kvdtype``, ``attn_softmax_dtype``,
        ``mla_attn_dtype``, ``mla_attn_softmax_dtype``) and replaces any
        serialised string with the corresponding runtime dtype object.
        """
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
        """Clear saved MLA dtype fields that only repeat the dense dtype they fall back to.

        Saved configs can carry ``mla_attn_dtype == attn_dtype`` and
        ``mla_attn_softmax_dtype == attn_softmax_dtype`` as filled-in copies rather
        than explicit overrides. ``None`` resolves
        to the same dtype when the attention is built, and keeps following
        ``attn_dtype`` / ``attn_softmax_dtype`` when those change after loading.
        A field that differs from its fallback is an explicit override and is
        kept. Nested sub-config mappings (e.g. ``text_config``) are handled too.

        Args:
            config_dict: Serialized configuration mapping; not modified.

        Returns:
            The mapping with redundant MLA dtype fields set to ``None`` (a copy
            when anything changed, else ``config_dict`` itself).
        """
        updated: dict[str, tp.Any] | None = None
        for key, value in config_dict.items():
            if isinstance(value, dict):
                nested = cls._unpin_saved_mla_dtypes(value)
                if nested is not value:
                    if updated is None:
                        updated = dict(config_dict)
                    updated[key] = nested
        for field_name, fallback in (("mla_attn_dtype", "attn_dtype"), ("mla_attn_softmax_dtype", "attn_softmax_dtype")):
            if config_dict.get(field_name) is None or fallback not in config_dict:
                continue
            saved = cls._coerce_dtype_spec(config_dict[field_name])
            dense = cls._coerce_dtype_spec(config_dict[fallback])
            if isinstance(saved, np.dtype) and isinstance(dense, np.dtype) and saved == dense:
                if updated is None:
                    updated = dict(config_dict)
                updated[field_name] = None
        return config_dict if updated is None else updated

    @classmethod
    def _unpin_saved_automatic_settings(cls, config_dict: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Read saved old defaults of the automatic settings as ``None``.

        The settings in :data:`_AUTOMATIC_SETTINGS` default to ``None``: the code that reads each one decides. Each
        had a fixed default before (``False``, ``"scan"``, ``"xla"`` or ``"bitmap"``), and configs saved then store
        it, which would otherwise load as an explicit choice. A saved old default therefore loads as ``None``. To keep
        a setting at that value, pass it when loading (``config_kwargs``, or a keyword argument of
        ``from_pretrained``); that is applied after this step. Nested sub-config mappings (e.g. ``text_config``) are
        handled too.

        Args:
            config_dict: Serialized configuration mapping; not modified.

        Returns:
            The mapping with those values set to ``None`` (a copy when anything changed, else ``config_dict``
            itself).
        """
        updated: dict[str, tp.Any] | None = None
        for key, value in config_dict.items():
            if isinstance(value, dict):
                nested = cls._unpin_saved_automatic_settings(value)
                if nested is not value:
                    if updated is None:
                        updated = dict(config_dict)
                    updated[key] = nested
        for field_name, old_default in _AUTOMATIC_SETTINGS.items():
            value = config_dict.get(field_name)
            if isinstance(old_default, bool):
                saved_old = isinstance(value, (bool, np.bool_)) and bool(value) == old_default
            else:
                saved_old = value == old_default
            if saved_old:
                if updated is None:
                    updated = dict(config_dict)
                updated[field_name] = None
        return config_dict if updated is None else updated

    @classmethod
    def _unpin_saved_legacy_defaults(
        cls,
        config_dict: dict[str, tp.Any],
        *,
        skip_keys: frozenset[str] = frozenset(),
    ) -> dict[str, tp.Any]:
        """Reset saved legacy defaults to their current defaults on load.

        The settings in :data:`_LEGACY_SAVED_DEFAULTS` previously defaulted to a
        different value that :meth:`to_diff_dict` wrote into every saved
        ``config.json``. When loaded without an explicit override in ``kwargs``,
        a saved old default is reset to the current default so older checkpoints
        do not silently re-enable deprecated behavior (such as folding ``sp``
        into ``ep`` via ``sp_is_ep_bound=True``). To opt into the old value,
        pass it explicitly when loading (``config_kwargs`` or a keyword argument
        to ``from_pretrained`` / ``from_dict``). Nested sub-config mappings
        (e.g. ``text_config``) are handled recursively.

        Args:
            config_dict: Serialized configuration mapping; not modified.
            skip_keys: Top-level keys explicitly supplied by the caller that
                must not be reset.

        Returns:
            The mapping with legacy defaults reset (a copy when anything
            changed, else ``config_dict`` itself).
        """
        updated: dict[str, tp.Any] | None = None
        for key, value in config_dict.items():
            if isinstance(value, dict):
                nested = cls._unpin_saved_legacy_defaults(value, skip_keys=skip_keys)
                if nested is not value:
                    if updated is None:
                        updated = dict(config_dict)
                    updated[key] = nested
        for field_name, (old_default, new_default) in _LEGACY_SAVED_DEFAULTS.items():
            if field_name in skip_keys or field_name not in config_dict:
                continue
            value = config_dict[field_name]
            if isinstance(old_default, bool):
                saved_old = isinstance(value, (bool, np.bool_)) and bool(value) == old_default
            else:
                saved_old = value == old_default
            if saved_old:
                if updated is None:
                    updated = dict(config_dict)
                updated[field_name] = new_default
        return config_dict if updated is None else updated

    @classmethod
    def _normalize_json_value(cls, value: tp.Any) -> tp.Any:
        """Recursively normalize dtype-like values into JSON-safe primitives.

        Args:
            value: Arbitrary nested Python object pulled from
                :meth:`to_dict` / :meth:`to_diff_dict`.

        Returns:
            Any: A structurally identical value with dtype-like leaves
            converted to canonical strings and numpy scalars unwrapped to
            Python primitives.
        """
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
        """Normalize dtype-like values anywhere in the config tree in-place.

        Args:
            d: Mutable dictionary representation of the config; mutated so
                that every leaf produced by :meth:`_normalize_json_value` is
                JSON-safe.
        """
        for key, value in list(d.items()):
            d[key] = self._normalize_json_value(value)

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize config to a dictionary while temporarily hiding forbidden types.

        Converts all configuration attributes to a Python dictionary suitable for
        JSON serialization. Handles special cases like nested PretrainedConfig objects,
        JAX mesh objects (which cannot be deep-copied), and dtype representations.

        Returns:
            dict[str, Any]: Complete dictionary representation of the configuration,
                including model_type and transformers_version metadata.

        Note:
            EasyDeL caches the active JAX mesh on the config (``_hidden_mesh``) for
            runtime use. That object contains non-picklable JAX devices, so we must
            exclude it from any deep copies performed during serialization. The mesh
            is temporarily removed and restored after serialization.

        Example:
            >>> config = MyConfig(hidden_size=1024)
            >>> config_dict = config.to_dict()
            >>> # config_dict can be saved to JSON or used to recreate config
        """
        sd = self.__dict__
        forbidden_types = {"_ScalarMeta"}
        extracted_values: dict[str, tp.Any] = {}

        for key in list(sd.keys()):
            value = sd.get(key)
            if (
                key in {"_hidden_mesh", "_hidden_explicit_mesh", "_hidden_manual_mesh"}
                or value.__class__.__name__ in forbidden_types
            ):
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
            for key, value in extracted_values.items():
                sd[key] = value

    def __getstate__(self) -> dict[str, tp.Any]:
        """Return only ``__dict__`` state so the runtime op-cache slot is never pickled."""
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, tp.Any]) -> None:
        """Restore ``__dict__`` state without carrying stale runtime op caches."""
        self.__dict__.update(state)

    def __deepcopy__(self, memo):
        """Deep copy the config while keeping the cached runtime mesh by reference.

        Creates a deep copy of all configuration attributes except for the cached
        JAX mesh objects (`_hidden_mesh`, `_hidden_explicit_mesh`, `_hidden_manual_mesh`),
        which are copied by reference since they contain device handles that cannot
        be safely deep-copied.

        Args:
            memo: Memoization dictionary used by copy.deepcopy to track already-copied
                objects and avoid infinite recursion.

        Returns:
            New EasyDeLBaseConfig instance with deep-copied attributes and
            shared mesh references.
        """
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result

        for key, value in self.__dict__.items():
            if key in {"_hidden_mesh", "_hidden_explicit_mesh", "_hidden_manual_mesh"}:
                object.__setattr__(result, key, value)
            else:
                object.__setattr__(result, key, copy.deepcopy(value, memo))

        return result

    def attach_custom_arguments(self, **kwargs):
        """Attach custom arguments as attributes to the configuration.

        Convenience method for adding arbitrary attributes to the configuration
        at runtime. Useful for passing model-specific or experiment-specific
        parameters that aren't part of the standard configuration schema.

        Args:
            **kwargs: Arbitrary key-value pairs to attach as attributes.
                Each key becomes an attribute name and its value is set
                using `set_attrs_smartly` for proper handling.

        Example:
            >>> config = EasyDeLBaseConfig()
            >>> config.attach_custom_arguments(
            ...     custom_dropout=0.1,
            ...     experiment_name="test_run"
            ... )
            >>> config.custom_dropout
            0.1
        """
        for k, v in kwargs.items():
            set_attrs_smartly(self, k, v, v)

    def __str__(self):
        """Return a string representation of the configuration.

        Provides the same output as `__repr__`, displaying a multi-line
        summary of non-private configuration attributes.

        Returns:
            str: Human-readable configuration summary.
        """
        return self.__repr__()

    @classmethod  # From HF.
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
        r"""
        Instantiate a [`PretrainedConfig`] (or a derived class) from a pretrained model configuration.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                This can be either:

                - a string, the *model id* of a pretrained model configuration hosted inside a model repo on
                  huggingface.co.
                - a path to a *directory* containing a configuration file saved using the
                  [`~PretrainedConfig.save_pretrained`] method, e.g., `./my_model_directory/`.
                - a path or url to a saved configuration JSON *file*, e.g., `./my_model_directory/configuration.json`.
            cache_dir (`str` or `os.PathLike`, *optional*):
                Path to a directory in which a downloaded pretrained model configuration should be cached if the
                standard cache should not be used.
            force_download (`bool`, *optional*, defaults to `False`):
                Whether or not to force to (re-)download the configuration files and override the cached versions if
                they exist.
            resume_download:
                Deprecated and ignored. All downloads are now resumed by default when possible.
                Will be removed in v5 of Transformers.
            proxies (`dict[str, str]`, *optional*):
                A dictionary of proxy servers to use by protocol or endpoint, e.g., `{'http': 'foo.bar:3128',
                'http://hostname': 'foo.bar:4012'}.` The proxies are used on each request.
            token (`str` or `bool`, *optional*):
                The token to use as HTTP bearer authorization for remote files. If `True`, or not specified, will use
                the token generated when running `hf auth login` (stored in `~/.huggingface`).
            revision (`str`, *optional*, defaults to `"main"`):
                The specific model version to use. It can be a branch name, a tag name, or a commit id, since we use a
                git-based system for storing models and other artifacts on huggingface.co, so `revision` can be any
                identifier allowed by git.

                <Tip>

                To test a pull request you made on the Hub, you can pass `revision="refs/pr/<pr_number>"`.

                </Tip>

            return_unused_kwargs (`bool`, *optional*, defaults to `False`):
                If `False`, then this function returns just the final configuration object.

                If `True`, then this functions returns a `Tuple(config, unused_kwargs)` where *unused_kwargs* is a
                dictionary consisting of the key/value pairs whose keys are not configuration attributes: i.e., the
                part of `kwargs` which has not been used to update `config` and is otherwise ignored.
            subfolder (`str`, *optional*, defaults to `""`):
                In case the relevant files are located inside a subfolder of the model repo on huggingface.co, you can
                specify the folder name here.
            kwargs (`dict[str, Any]`, *optional*):
                The values in kwargs of any keys which are configuration attributes will be used to override the loaded
                values. Behavior concerning key/value pairs whose keys are *not* configuration attributes is controlled
                by the `return_unused_kwargs` keyword parameter.

        Returns:
            [`PretrainedConfig`]: The configuration object instantiated from this pretrained model.

        Examples:

        ```python
        # We can't instantiate directly the base class *PretrainedConfig* so let's show the examples on a
        # derived class: BertConfig
        config = BertConfig.from_pretrained(
            "google-bert/bert-base-uncased"
        )  # Download configuration from huggingface.co and cache.
        config = BertConfig.from_pretrained(
            "./test/saved_model/"
        )  # E.g. config (or model) was saved using *save_pretrained('./test/saved_model/')*
        config = BertConfig.from_pretrained("./test/saved_model/my_configuration.json")
        config = BertConfig.from_pretrained("google-bert/bert-base-uncased", output_attentions=True, foo=False)
        assert config.output_attentions == True
        config, unused_kwargs = BertConfig.from_pretrained(
            "google-bert/bert-base-uncased", output_attentions=True, foo=False, return_unused_kwargs=True
        )
        assert config.output_attentions == True
        assert unused_kwargs == {"foo": False}
        ```"""
        kwargs["cache_dir"] = cache_dir
        kwargs["force_download"] = force_download
        kwargs["local_files_only"] = local_files_only
        kwargs["revision"] = revision

        cls._set_token_in_kwargs(kwargs, token)

        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        # Composite checkpoints (e.g. `zai-org/GLM-5.3-Flash`: a
        # `Glm5NextForConditionalGeneration` wrapper around
        # `text_config` + `vision_config`) keep the quantization recipe at the
        # OUTER level — it quantizes the language-model weights, not the
        # modality split. When resolution descends into a sub-config below,
        # carry `quantization_config` along so quantized serving finds it.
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
        """
        Save a configuration object to the directory `save_directory`, so that it can be re-loaded using the
        [`~PretrainedConfig.from_pretrained`] class method.

        Args:
            save_directory (`str` or `os.PathLike`):
                Directory where the configuration JSON file will be saved (will be created if it does not exist).
            push_to_hub (`bool`, *optional*, defaults to `False`):
                Whether or not to push your model to the Hugging Face model hub after saving it. You can specify the
                repository you want to push to with `repo_id` (will default to the name of `save_directory` in your
                namespace).
            kwargs (`Dict[str, Any]`, *optional*):
                Additional key word arguments passed along to the [`~utils.PushToHubMixin.push_to_hub`] method.
        """
        self._set_token_in_kwargs(kwargs)
        easy_directory = ePath(save_directory)
        if easy_directory.is_file():
            raise AssertionError(f"Provided path ({save_directory}) should be a directory, not a file")

        non_default_generation_parameters_getter = getattr(self, "_get_non_default_generation_parameters", None)
        if callable(non_default_generation_parameters_getter):
            non_default_generation_parameters = non_default_generation_parameters_getter()
        else:
            generation_parameters_getter = getattr(self, "_get_generation_parameters", None)
            non_default_generation_parameters = (
                generation_parameters_getter() if callable(generation_parameters_getter) else {}
            )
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
                # transformers v5 dropped ``PushToHubMixin._create_repo``; create the repo through the Hub API.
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
        """
        Save this instance to a JSON file.

        Args:
            json_file_path (`str` or `os.PathLike`):
                Path to the JSON file in which this configuration instance's parameters will be saved.
            use_diff (`bool`, *optional*, defaults to `True`):
                If set to `True`, only the difference between the config instance and the default `PretrainedConfig()`
                is serialized to JSON file.
        """
        ePath(json_file_path).write_text(self.to_json_string(use_diff=use_diff))

    def to_json_string(self, use_diff: bool = True) -> str:
        """Serialize the config to a JSON string.

        Applies dtype normalisation and float-encoding before delegating to
        :func:`json.dumps` so the output round-trips through
        :meth:`from_pretrained`.

        Args:
            use_diff: When ``True`` (default), emit only fields that differ
                from :class:`PretrainedConfig` defaults via
                :meth:`to_diff_dict`. Otherwise dump the full
                :meth:`to_dict` payload.

        Returns:
            str: A JSON document (indented, sorted keys) terminated by a
            newline.
        """
        config_dict = self.to_diff_dict() if use_diff else self.to_dict()
        config_dict = self._encode_special_floats(config_dict)
        config_dict = self._normalize_json_value(config_dict)
        return json.dumps(config_dict, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json_file(cls, json_file: str | os.PathLike | ePathLike):
        """Instantiate a configuration from a JSON file, applying the same load rules as :meth:`from_dict`.

        Args:
            json_file: Path to the JSON configuration file.

        Returns:
            The instantiated configuration.
        """
        return cls.from_dict(cls._dict_from_json_file(json_file))

    @classmethod
    def _dict_from_json_file(cls, json_file: str | os.PathLike | ePathLike):
        """Load a configuration dictionary from a JSON file.

        Internal helper for parsing JSON configuration files. Supports various
        path types including local paths, cloud storage paths (via ePath),
        and standard os.PathLike objects.

        Args:
            json_file (str | os.PathLike | ePathLike): Path to the JSON
                configuration file to load.

        Returns:
            dict[str, Any]: Dictionary containing the parsed configuration
                with all JSON fields as Python objects.

        Raises:
            json.JSONDecodeError: If the file contains invalid JSON.
            UnicodeDecodeError: If the file encoding is not UTF-8.
            FileNotFoundError: If the specified file does not exist.
        """
        # Mirror of the special-float encoding applied in to_json_string:
        # without the decode, inf/nan fields (e.g. mamba2/falcon_h1
        # time_step_limit) reload as `{"__float__": "Infinity"}` dicts.
        return cls._decode_special_floats(json.loads(ePath(json_file).read_text(encoding="utf-8")))

    @classmethod
    def _get_config_dict(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        **kwargs,
    ) -> tuple[dict[str, tp.Any] | None, dict[str, tp.Any]]:
        """Load a configuration dictionary from a local path or HuggingFace Hub.

        Internal method that handles multiple loading scenarios:
        - Local directory containing config.json
        - Local JSON file path
        - HuggingFace Hub model ID
        - Remote URL
        - GGUF checkpoint files

        The method extracts relevant kwargs for the loading process and returns
        remaining unused kwargs for downstream processing.

        Args:
            pretrained_model_name_or_path (str | os.PathLike): Either:
                - A model ID string for HuggingFace Hub (e.g., "meta-llama/Llama-2-7b")
                - A local directory path containing config.json
                - A direct path to a JSON config file
                - A remote URL to a config file
            **kwargs: Additional keyword arguments including:
                - cache_dir: Directory for caching downloaded files
                - force_download: Force re-download even if cached
                - proxies: Proxy configuration dictionary
                - token: HuggingFace authentication token
                - local_files_only: Only use local files, no downloads
                - revision: Git revision (branch, tag, or commit)
                - subfolder: Subfolder within the repo
                - gguf_file: Path to GGUF file if loading from GGUF format

        Returns:
            tuple[dict[str, Any], dict[str, Any]]: A tuple of:
                - Configuration dictionary loaded from the file
                - Remaining unused kwargs

        Raises:
            OSError: If the configuration file cannot be found or loaded.
            json.JSONDecodeError: If the config file is not valid JSON.
        """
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
        """Return the max position embedding allowed for frequency-based caches.

        This property determines the maximum sequence length for precomputing
        rotary position embedding frequencies. It allows models to specify a
        different (potentially larger) value for frequency caches than for
        attention masks.

        Returns:
            int: Maximum position embedding length for frequency computations.
                Falls back to `max_position_embeddings` if `freq_max_position_embeddings`
                is not set.
        """
        result = getattr(self, "freq_max_position_embeddings", getattr(self, "max_position_embeddings", None))
        if result is None:
            raise ValueError("`max_position_embeddings` must be set before requesting rope cache bounds.")
        return result

    @property
    def granted_mask_max_position_embedding(self) -> int:
        """Return the max position embedding allowed for mask precomputation.

        This property determines the maximum sequence length for precomputing
        causal attention masks. It allows models to specify a different
        (potentially smaller to save memory) value for mask caches.

        Returns:
            int: Maximum position embedding length for mask computations.
                Falls back to `max_position_embeddings` if `mask_max_position_embeddings`
                is not set.
        """
        result = getattr(self, "mask_max_position_embeddings", getattr(self, "max_position_embeddings", None))
        if result is None:
            raise ValueError("`max_position_embeddings` must be set before requesting mask cache bounds.")
        return result

    def _get_rope_config(self) -> RopeConfig:
        """Build a RopeConfig from the configuration fields.

        Constructs a rotary position embedding configuration by:
        1. Loading from `rope_scaling` dict if present, otherwise using defaults
        2. Filling `original_max_position_embeddings` from config if not in scaling
        3. Applying any external rope config kwargs set via `_external_rope_config_kwargs`

        This method is used internally by `get_basic_rope`, `get_basic_frequencies`,
        and `get_basic_inv_frequencies` to ensure consistent RoPE configuration.

        Returns:
            RopeConfig: Configured RoPE settings including scaling type,
                factor, and other rope-specific parameters.
        """
        from easydel.layers import RopeConfig

        rope_scaling = getattr(self, "rope_scaling", None)
        if isinstance(rope_scaling, dict) and rope_scaling and not self._is_flat_rope_parameters(rope_scaling):
            # Per-layer-type mapping (HF v5 Gemma3/OLMo3 style): the shared rotary
            # builders serve the global layers, so use the ``full_attention`` entry.
            # Local layers build their own (unscaled) tables. Types the shared
            # builders do not implement (e.g. Gemma4 ``proportional``, built by the
            # model itself) keep the previous unscaled fallback.
            full_attention = rope_scaling.get("full_attention")
            rope_scaling = None
            if isinstance(full_attention, dict):
                full_rope_type = full_attention.get("rope_type", full_attention.get("type", "default"))
                if full_rope_type in {"default", "linear", "dynamic", "yarn", "deepseek_yarn", "llama3", "longrope"}:
                    rope_scaling = full_attention
        if not isinstance(rope_scaling, dict) or not rope_scaling:
            config = RopeConfig()
        else:
            config = RopeConfig.from_dict(rope_scaling)

        if config.original_max_position_embeddings is None:
            config.original_max_position_embeddings = getattr(self, "original_max_position_embeddings", None)

        if self._external_rope_config_kwargs is not None and len(self._external_rope_config_kwargs.keys()) > 0:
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
        """Return a rotary position embedding function configured for this model.

        Creates a RoPE (Rotary Position Embedding) function that can be applied
        to query and key tensors during attention computation. The function
        incorporates all model-specific settings like rope_scaling, partial_rotary_factor,
        and max_position_embeddings.

        Args:
            dtype (Array): Target dtype for the generated embeddings (e.g., jnp.bfloat16).
            head_size (int): Attention head dimension size.
            rotary_dim (int, optional): Number of dimensions to apply rotary embeddings to.
                Defaults to `head_size` if not specified.
            is_neox_style (bool): Whether to use GPT-NeoX style rotary embeddings
                (split-half) vs GPT-J style (interleaved). Defaults to True.
            base (float, optional): Base frequency for computing position embeddings.
                Defaults to `self.rope_theta` (typically 10000.0).
            on_the_fly (bool): Compute ``(cos, sin)`` dynamically from ``position_ids``
                instead of materializing a ``[max_position_embeddings, rotary_dim]`` table.
                Defaults to False.
            compute_dtype (jnp.dtype, optional): Precision in which rotation arithmetic
                runs before casting back to ``dtype``. Defaults to None.
            rope_scaling (dict, optional): Explicit RoPE scaling mapping overriding
                ``self._get_rope_config().to_dict()`` (useful for hybrid configs with
                per-layer-type RoPE dictionaries). Defaults to None.

        Returns:
            Callable: A function that takes (query, key, positions) and returns
                rotated (query, key) tensors with position information encoded.

        Example:
            >>> rope_fn = config.get_basic_rope(
            ...     dtype=jnp.bfloat16,
            ...     head_size=64,
            ... )
            >>> rotated_q, rotated_k = rope_fn(query, key, positions)
        """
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
        """Compute inverse frequencies for rotary position embeddings.

        Generates the inverse frequency tensor used to compute rotary embeddings.
        The inverse frequencies are: 1 / (base^(2i/d)) for i in [0, d/2).
        These frequencies are then used with position indices to create the
        sinusoidal position encodings.

        Args:
            head_size (int, optional): Attention head dimension size.
                Defaults to `self.head_dim` if not specified.
            rotary_dim (int, optional): Number of dimensions for rotary embeddings.
                Defaults to `head_size` if not specified.
            base (float, optional): Base frequency value (typically 10000.0).
                Defaults to `self.rope_theta`.
            partial_rotary_factor (float): Fraction of head dimensions to apply
                rotary embeddings to. Range [0, 1]. Defaults to 1.0 (full rotation)
                or the model's `partial_rotary_factor` attribute.

        Returns:
            ModuleCaches: Container wrapping the computed inverse frequency tensor
                with shape dependent on rotary_dim and rope_scaling configuration.

        Example:
            >>> caches = config.get_basic_inv_frequencies(head_size=64)
            >>> inv_freqs = caches.data  # The actual frequency tensor
        """
        from easydel.layers import get_inv_frequencies

        from .utils import ModuleCaches

        partial_rotary_factor = getattr(self, "partial_rotary_factor", partial_rotary_factor)
        head_size = head_size or self.head_dim
        rotary_dim = rotary_dim or head_size
        rope_config = self._get_rope_config()

        frequencies = get_inv_frequencies(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=self.granted_freq_max_position_embedding,
            base=base or self.rope_theta,
            rope_scaling=rope_config.to_dict(),
            partial_rotary_factor=partial_rotary_factor,
        )

        return ModuleCaches(frequencies)

    def get_basic_frequencies(
        self,
        head_size: int | None = None,
        rotary_dim: int | None = None,
        base: float | None = None,
    ) -> ModuleCaches:
        """Compute frequencies for rotary embeddings and place on the device mesh.

        Similar to `get_basic_inv_frequencies` but computes the full frequency
        tensors (cos and sin of position * inv_freq) and places them on the
        configured device mesh with appropriate sharding.

        The frequencies are kept in float32 (a bfloat16 cos/sin table costs
        ~1e-3 relative attention error at every position past the first) and
        sharded with a replicated PartitionSpec.

        Args:
            head_size (int, optional): Attention head dimension size.
                Defaults to `self.head_dim` if not specified.
            rotary_dim (int, optional): Number of dimensions for rotary embeddings.
                Defaults to `head_size` if not specified.
            base (float, optional): Base frequency value (typically 10000.0).
                Defaults to `self.rope_theta`.

        Returns:
            ModuleCaches: Container wrapping the frequency tensor, already placed
                on the device mesh with NamedSharding for efficient distributed access.

        Note:
            The returned frequencies are float32 and replicated across all
            devices (PartitionSpec()); the rotary kernels cast their outputs back
            to the activation dtype.
        """
        from easydel.layers import get_frequencies

        from .utils import ModuleCaches

        partial_rotary_factor = getattr(self, "partial_rotary_factor", 1.0)
        head_size = head_size or self.head_dim
        rotary_dim = rotary_dim or head_size
        rope_config = self._get_rope_config()

        frequencies = get_frequencies(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=self.granted_freq_max_position_embedding,
            base=base or self.rope_theta,
            rope_scaling=rope_config.to_dict(),
            partial_rotary_factor=partial_rotary_factor,
        ).astype(jnp.float32)

        return ModuleCaches(spx.with_sharding_constraint(frequencies, Ps(), mesh=self.mesh, ignore_mpmd=True))

    @staticmethod
    def _create_causal_mask(target_length):
        """Create a causal attention mask for autoregressive models.

        Generates a lower triangular boolean mask that prevents attention
        from future tokens to past tokens, enforcing the autoregressive property
        required for language models.

        The mask is True for positions that CAN be attended to (past and current)
        and uses JAX's efficient boolean operations for construction.

        Args:
            target_length (int): The sequence length for the mask. For a sequence
                of N tokens, creates an NxN mask.

        Returns:
            jnp.ndarray: 4D boolean array with shape [1, 1, target_length, target_length].
                The leading dimensions are batch (1) and heads (1), allowing
                broadcasting during attention computation. Element [0, 0, i, j]
                is True if position i can attend to position j (i.e., j <= i).

        Example:
            >>> mask = EasyDeLBaseConfig._create_causal_mask(4)
            >>> # mask[0, 0] is:
            >>> # [[True, False, False, False],
            >>> #  [True, True,  False, False],
            >>> #  [True, True,  True,  False],
            >>> #  [True, True,  True,  True ]]
        """
        causal_mask_bool = jnp.zeros((target_length, target_length), dtype=jnp.bool_)

        if target_length != 1:
            row_indices = jnp.arange(target_length)[:, None]
            col_indices = jnp.arange(target_length)[None, :]
            lower_triangular = row_indices >= col_indices
            causal_mask_bool = jnp.logical_or(causal_mask_bool, lower_triangular)
        else:
            causal_mask_bool = causal_mask_bool.at[:, 0].set(True)

        row_indices = jnp.arange(target_length)[:, None]
        col_indices = jnp.arange(target_length)[None, :]
        cache_mask = col_indices <= row_indices
        causal_mask_bool = jnp.logical_and(causal_mask_bool, cache_mask)
        causal_mask_bool = causal_mask_bool[None, None, :, :].astype("b1")
        return causal_mask_bool

    def get_loop_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Build per-cache-slot attention mask details for hybrid sliding-window looping.

        When ``is_looped`` is ``True`` and ``loop_kv_cache_mode == "hybrid_sliding_window"``,
        Pass 2+ of looped full-attention layers receive
        ``AttnMaskDetail(SLIDING, size=loop_kv_sliding_window)`` so cache allocators
        (both ``TransformerCache`` and eSurge ``RaggedPagesCache``) provision only a
        fixed ``W``-token local ring buffer instead of duplicating the full-context KV cache.

        Returns:
            Mapping from virtual cache slot index to :class:`AttnMaskDetail`, or ``None``
            when hybrid sliding-window looping is not active.
        """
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
        """Apply hybrid sliding-window or separate loop schedule to a physical mask mapping.

        Config subclasses that override :meth:`get_mask_details` can wrap their
        physical per-layer mapping with ``return self._apply_loop_mask_details(mapping)``
        so both ``hybrid_sliding_window`` and ``separate`` loop schedules map every
        virtual cache slot accurately.
        """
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
        """Get attention mask details for each layer.

        Retrieves layer-specific attention mask configurations, which is
        particularly useful for models with heterogeneous attention patterns
        (e.g., models using different attention types per layer like sliding
        window attention in some layers and full attention in others) and for
        looped models using ``loop_kv_cache_mode="hybrid_sliding_window"``.

        Returns:
            dict[int, AttnMaskDetail] | None: A dictionary mapping layer (or virtual
                cache slot) indices to their corresponding AttnMaskDetail
                configurations, or None if the model doesn't define layer-specific
                mask types.
        """
        loop_details = self.get_loop_mask_details()
        if loop_details is not None:
            return loop_details
        config = self.get_text_config()
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None:
            from easydel.infra.utils import AttnMaskDetail, AttnMaskType

            mapping = {}
            size = getattr(config, "sliding_window", getattr(config, "sliding_windows", None))
            chunks = getattr(config, "attention_chunk_size", None)
            if getattr(config, "is_looped", False):
                for slot_idx, (phys_idx, _loop_iter) in enumerate(config.loop_layer_schedule):
                    lt = config.physical_layer_type(phys_idx)
                    if lt is not None:
                        mapping[slot_idx] = AttnMaskDetail(
                            mask_type=AttnMaskType.from_hf(lt),
                            size=size,
                            chunks=chunks,
                        )
            else:
                for layer_idx, layer_type in enumerate(layer_types):
                    mapping[layer_idx] = AttnMaskDetail(
                        mask_type=AttnMaskType.from_hf(layer_type),
                        size=size,
                        chunks=chunks,
                    )
            return mapping
        return None

    def default_quantization_pattern(self, dtype: str = "w8a8") -> str:
        """Return the safe default regex selecting quantizable layers for this model.

        Composite multimodal configs delegate to their nested text config when
        ``get_text_config()`` returns a distinct object. Subclasses with
        layer-index-specific exclusions (such as hybrid KDA/DSA models) can
        override this method; all other models inherit EasyDeL's safe
        :data:`~easydel.layers.quantization.DEFAULT_QUANTIZATION_PATTERN`.

        Args:
            dtype: Quantization dtype or matmul preset label (e.g. ``"w8a8"``,
                ``"nf4"``, ``"int8"``).

        Returns:
            A regex string suitable for :attr:`QuantizationConfig.pattern`.
        """
        text_config = self.get_text_config() if hasattr(self, "get_text_config") else self
        if text_config is not None and text_config is not self:
            hook = getattr(text_config, "default_quantization_pattern", None)
            if callable(hook):
                return hook(dtype)
        from easydel.layers.quantization._configs import DEFAULT_QUANTIZATION_PATTERN

        return DEFAULT_QUANTIZATION_PATTERN

    def get_basic_causal_mask(self, *args, **kwargs):
        """Get or create the precomputed causal attention mask.

        Creates a lower-triangular causal mask for autoregressive attention
        and places it on the device mesh. The mask prevents tokens from
        attending to future positions in the sequence.

        The mask is computed for `granted_mask_max_position_embedding` length
        and cached on the device with replicated sharding.

        Args:
            *args: Unused positional arguments (for API compatibility).
            **kwargs: Unused keyword arguments (for API compatibility).

        Returns:
            ModuleCaches | bool: If `precompute_masks` is True, returns a
                ModuleCaches containing the boolean causal mask with shape
                [1, 1, max_len, max_len]. Returns False if mask precomputation
                is disabled.

        Note:
            When `precompute_masks=False`, attention layers must generate
            causal masks dynamically, which may impact performance.
        """
        from .utils import ModuleCaches

        if self.precompute_masks is False:
            return False

        target_length = self.granted_mask_max_position_embedding

        mask = self._create_causal_mask(target_length)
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
        """Generate a Forgetful Causal Mask (FCM) for training.

        FCM randomly hides context positions during training. By default the
        dropping ratio is sampled per sequence uniformly between
        ``fcm_min_ratio`` and ``fcm_max_ratio``. The documented ``key``, ``shape``,
        ``fcm_ratio`` calling convention is also supported for a fixed ratio.

        Args:
            batch_size: Number of sequences. May be omitted when ``shape`` is given.
            seq_length: Sequence length. May be omitted when ``shape`` is given.
            deterministic: If True, return None (no FCM applied).
            rng: PRNG key used to sample the mask. Required when FCM is active.
                A config owns no RNG stream, so the caller supplies it explicitly.
            key: Alias for ``rng`` used by the shape-based calling convention.
            shape: Optional mask shape ``(batch_size, 1, seq_length, seq_length)``.
            fcm_ratio: Optional fixed dropping probability in [0, 1]. Overrides
                the configured ratio range and enables FCM even if that range is disabled.

        Returns:
            Boolean mask of shape ``[batch_size, 1, seq_length, seq_length]``
            where True means visible, or None when deterministic or when FCM is
            disabled and no fixed ratio was supplied. The first context position
            is always visible. Combine this mask with the causal attention mask.

        Raises:
            ValueError: If active FCM lacks a PRNG key, the dimensions or ratio
                are invalid, or conflicting calling conventions are supplied.
        """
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
        """Return a mapping from KV-shared layer indices to their donor indices.

        Layers beyond the ``num_kv_shared_layers`` threshold reuse K/V from
        the last non-shared layer of the same attention type (sliding or full).

        Returns:
            Dict mapping ``shared_layer_idx -> donor_layer_idx``.  Empty when
            ``num_kv_shared_layers`` is 0 or ``layer_types`` is not set.
        """
        return {}

    def validate_loop_config(self) -> None:
        """Validate Loop Transformer parameters (safe to call again after ``config_kwargs`` mutation)."""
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
                raise ValueError(
                    "loop_mode='expanded' requires both loop_insert_layer and loop_core_num_layers to be set."
                )
            insert = int(insert)
            core_n = int(core_n)
            self.loop_insert_layer = insert
            self.loop_core_num_layers = core_n
            if core_n <= 0:
                raise ValueError(f"loop_core_num_layers must be > 0 in expanded mode, got {core_n}.")
            if num_layers_int is not None:
                if not (0 <= insert <= num_layers_int):
                    raise ValueError(
                        f"Invalid loop_insert_layer={insert} for num_hidden_layers={num_layers_int}. "
                        "Expected 0 <= loop_insert_layer <= num_hidden_layers."
                    )
                if core_n > num_layers_int:
                    raise ValueError(
                        f"loop_core_num_layers ({core_n}) cannot exceed num_hidden_layers ({num_layers_int})."
                    )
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
        else:
            start = getattr(self, "loop_start_layer", None)
            end = getattr(self, "loop_end_layer", None)
            if num_loops == 1:
                if (start is None) ^ (end is None):
                    raise ValueError(
                        f"loop_start_layer ({start}) and loop_end_layer ({end}) must both be set or both be None."
                    )
                return

            if start is None or end is None:
                raise ValueError(
                    f"num_loop_iterations={num_loops} > 1 requires both loop_start_layer and loop_end_layer to be set."
                )
            start = int(start)
            end = int(end)
            self.loop_start_layer = start
            self.loop_end_layer = end

            if num_layers_int is not None:
                if not (0 <= start < end <= num_layers_int):
                    raise ValueError(
                        f"Invalid loop range [{start}, {end}) for num_hidden_layers={num_layers_int}. "
                        "Expected 0 <= loop_start_layer < loop_end_layer <= num_hidden_layers."
                    )
            elif not (0 <= start < end):
                raise ValueError(
                    f"Invalid loop range [{start}, {end}). Expected 0 <= loop_start_layer < loop_end_layer."
                )

            if interval > 1 and (start % interval != 0 or (end - start) % interval != 0):
                logger.warning(
                    "Loop block [%d, %d) is not aligned to full_attention_interval=%d; "
                    "re-entering the loop will shift the hybrid linear/full attention cadence.",
                    start,
                    end,
                    interval,
                )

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
        if layer_types is None or len(layer_types) == 0:
            return None
        src_start = self.resolved_loop_source_start_layer
        if 0 <= src_start and src_start + core_n <= len(layer_types):
            return [str(layer_types[src_start + c]) for c in range(core_n)]
        return [str(layer_types[(src_start + c) % len(layer_types)]) for c in range(core_n)]

    def physical_layer_type(self, phys_idx: int) -> str | None:
        """Return the attention layer type for physical layer ``phys_idx``.

        Indices ``0 <= phys_idx < num_hidden_layers`` map into ``self.layer_types``;
        in ``loop_mode="expanded"``, indices ``L <= phys_idx < L + M`` map into
        :attr:`resolved_loop_core_layer_types`.
        """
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
        if lt is None:
            return True
        return lt == "full_attention"

    @property
    def is_looped(self) -> bool:
        """Whether this model executes a looped decoder core (shared or expanded)."""
        raw_num_loops = getattr(self, "num_loop_iterations", 1)
        num_loops = 1 if raw_num_loops is None else int(raw_num_loops)
        mode = str(getattr(self, "loop_mode", "shared") or "shared")
        if mode == "expanded":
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
        """Per-iteration initial sigmoid gate biases.

        - ``"shared"`` mode: defaults to ``(-5.0, ..., -5.0, 5.0)`` when ``K > 1``.
        - ``"expanded"`` mode: defaults to ``(0.0,) * K`` (``beta=0.5`` with exact
          Step-0 identity from zero-initialized core residual projections).
        """
        raw_num_loops = getattr(self, "num_loop_iterations", 1)
        num_loops = 1 if raw_num_loops is None else int(raw_num_loops)
        biases = getattr(self, "loop_gate_init_biases", None)
        if biases is not None:
            return tuple(float(v) for v in biases)
        mode = str(getattr(self, "loop_mode", "shared") or "shared")
        if mode == "expanded":
            if not self.is_looped:
                return ()
            return (0.0,) * num_loops
        if num_loops <= 1:
            return ()
        return (*([-5.0] * (num_loops - 1)), 5.0)

    @property
    def loop_layer_schedule(self) -> tuple[tuple[int, int], ...]:
        """Ordered ``(physical_layer_idx, loop_iteration)`` execution schedule.

        For standard (non-looped) models this is ``((0, 0), ..., (L - 1, 0))``.
        For ``loop_mode="shared"`` it expands ``[0, start)``, ``[start, end) * K``,
        and ``[end, L)``.
        For ``loop_mode="expanded"`` it expands Prelude ``[0, insert)``, ``K``
        passes of expanded core ``[L, L + M)``, and Coda ``[insert, L)`` (total
        ``L + K * M`` virtual cache slots).
        """
        num_layers = int(getattr(self, "num_hidden_layers", 0) or 0)
        if not self.is_looped:
            return tuple((idx, 0) for idx in range(num_layers))
        self.validate_loop_config()
        mode = str(getattr(self, "loop_mode", "shared") or "shared")
        if mode == "expanded":
            insert = int(self.loop_insert_layer)  # type: ignore[arg-type]
            core_n = int(self.loop_core_num_layers)  # type: ignore[arg-type]
            schedule: list[tuple[int, int]] = [(idx, 0) for idx in range(0, insert)]
            for it in range(int(self.num_loop_iterations)):
                for c in range(core_n):
                    schedule.append((num_layers + c, it))
            schedule.extend((idx, 0) for idx in range(insert, num_layers))
            return tuple(schedule)
        start = int(self.loop_start_layer)  # type: ignore[arg-type]
        end = int(self.loop_end_layer)  # type: ignore[arg-type]
        schedule = [(idx, 0) for idx in range(0, start)]
        for it in range(int(self.num_loop_iterations)):
            for idx in range(start, end):
                schedule.append((idx, it))
        schedule.extend((idx, 0) for idx in range(end, num_layers))
        return tuple(schedule)

    @property
    def num_cache_layers(self) -> int:
        """Number of cache view slots required during inference (equals ``len(loop_layer_schedule)``)."""
        if self.is_looped:
            return len(self.loop_layer_schedule)
        return int(getattr(self, "num_hidden_layers", 0) or 0)

    @property
    def effective_layer_types(self) -> list[str] | None:
        """Per-cache-slot attention type schedule expanded over any looped layers."""
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None or not self.is_looped:
            return layer_types
        return [self.physical_layer_type(phys_idx) or "full_attention" for phys_idx, _ in self.loop_layer_schedule]

    @staticmethod
    def _fix_parent_kws(kw1, kw2):
        """Merge two keyword argument dictionaries, with kw1 taking precedence.

        Internal utility for combining configuration keyword arguments, typically
        used when inheriting or composing configurations where child config
        values should override parent defaults.

        Args:
            kw1 (dict): Primary dictionary whose values take precedence.
                This is typically the child/override configuration.
            kw2 (dict): Secondary dictionary providing default values.
                This is typically the parent/base configuration.

        Returns:
            dict: New dictionary containing all keys from both inputs.
                For keys present in both, values from `kw1` are used.

        Example:
            >>> base = {"a": 1, "b": 2}
            >>> override = {"b": 3, "c": 4}
            >>> merged = EasyDeLBaseConfig._fix_parent_kws(override, base)
            >>> # merged = {"b": 3, "c": 4, "a": 1}
        """
        result = copy.deepcopy(kw1)
        tkey = result.keys()
        for k, v in kw2.items():
            if k not in tkey:
                result[k] = v
        return result

    @property
    def runtime_sharding_resolver(self) -> RuntimeShardingResolver:
        """Build the canonical :class:`RuntimeShardingResolver` for this config.

        Synthesises a resolver from the config's :class:`AxisPolicy` and live
        mesh, including a :class:`PipelineStageRankResolver` when virtual
        pipeline stages are in play.

        Returns:
            RuntimeShardingResolver: A resolver bound to the current mesh and
            capable of mapping logical axes to mesh axes for the current
            execution mode.
        """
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
        """Open a SpectraX logical-axis-rules scope for this config's policy.

        Convenience pass-through to
        :meth:`RuntimeShardingResolver.logical_axis_rules` that scopes
        SpectraX logical-axis-rule rewrites to the current mesh and
        :class:`AxisPolicy`.

        Args:
            mode: Execution mode passed to the resolver (defaults to
                ``MODE_TRAIN``); selects between train/inference axis maps.
            shape: Tensor shape used to disambiguate axis-binding rules for
                shape-dependent policies.
            overrides: Optional ad-hoc additions or replacements to the
                resolved logical-axis rules.

        Returns:
            ContextManager: A SpectraX context manager that activates the
            resolved logical-axis-rule set for its scope.
        """
        return self.runtime_sharding_resolver.logical_axis_rules(mode=mode, shape=shape, overrides=overrides)

    @property
    def partition_manager(self) -> RuntimeShardingResolver:
        """Compatibility view returning the runtime sharding resolver.

        EasyDeL now uses ``RuntimeShardingResolver`` internally. The historical
        ``partition_manager`` property remains available so existing model and
        trainer code can keep calling ``resolve(...)`` / ``shard(...)`` while the
        rest of the stack migrates to ``axis_policy``.
        """
        return self.runtime_sharding_resolver

    __hash__ = hash_fn


EasyDeLBaseConfig.__init__.__doc__ = EasyDeLBaseConfig.__doc__
EasyDeLBaseConfigDict.__doc__ = EasyDeLBaseConfig.__init__.__doc__
EasyDeLBaseConfigDict.__annotations__ = EasyDeLBaseConfig.__annotations__
