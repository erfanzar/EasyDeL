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

"""HuggingFace bridge mixin layered onto :class:`EasyDeLBaseModule`.

Owns :class:`EasyBridgeMixin`, :class:`TorchLoadOptions`, :class:`StreamingCheckpointInfo`,
:class:`WeightSink` (:class:`RamWeightSink`, :class:`TensorStoreWeightSink`), and
:class:`StreamingHFConverter` for EasyDeL-native and PyTorch/HuggingFace weight I/O.
"""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import errno
import gc
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import typing as tp
import warnings
import weakref
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

import huggingface_hub
import huggingface_hub.constants
import huggingface_hub.errors
import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from huggingface_hub import CommitOperationAdd, create_branch, create_commit, create_repo
from huggingface_hub.utils import HfHubHTTPError
from jax import numpy as jnp
from spectrax import PartitionAxis, nn
from spectrax.serialization import Checkpointer, find_latest_checkpoint
from transformers.utils.hub import PushToHubMixin

from easydel.layers import QuantizationConfig, eLoRA
from easydel.utils.checkpoint_compat import (
    adapt_legacy_checkpoint_collections as _adapt_legacy_checkpoint_collections,
)
from easydel.utils.checkpoint_compat import (
    apply_legacy_native_config_defaults as _apply_legacy_native_config_defaults,
)
from easydel.utils.checkpoint_compat import (
    materialize_tied_lm_head_from_embeddings as _materialize_tied_lm_head_from_embeddings,
)
from easydel.utils.checkpoint_compat import (
    rename_legacy_checkpoint_leaves as _rename_legacy_checkpoint_leaves,
)
from easydel.utils.helpers import is_remote_path
from easydel.utils.instrumentation import phase_timer as _phase_timer
from easydel.utils.readme_generator import ModelInfo, ReadmeGenerator
from easydel.utils.traversals import (
    flatten_dict,
    get_module_from_path,
    is_flatten,
    iter_module_search,
    merge_model_and_tree,
    set_module_from_path,
    string_key_to_int,
    tree_path_to_string,
    unflatten_dict,
)

from ..base_config import (  # noqa: F401
    CHAT_TEMPLATE_NAME,
    FEATURE_EXTRACTOR_NAME,
    GENERATION_CONFIG_NAME,
    IMAGE_PROCESSOR_NAME,
    MODEL_CARD_NAME,
    PROCESSOR_NAME,
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    TF2_WEIGHTS_INDEX_NAME,
    TF2_WEIGHTS_NAME,
    TF_WEIGHTS_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    EasyDeLBaseConfig,
    EasyDeLBaseConfigDict,
    is_remote_url,
)
from ..base_config import download_url as _download_url
from ..etils import EasyDeLBackends, EasyDeLPlatforms
from ..sharding import MeshLike

if tp.TYPE_CHECKING:
    from ..base_module import EasyDeLBaseModule

logger = get_logger(__name__)

ED_SAFE_WEIGHTS_INDEX_NAME = "easydel-model.parameters.safetensors.index.json"
TENSORSTORE_INDEX_NAME = "tensorstore_index.json"
CONFIG_NAME = "config.json"

_QUANT_CONSUMED = object()
_QUANTIZED_LOAD_CHUNK_SIZE = 16
_STAGING_MIN_FREE_BYTES = 1 << 30
_GCS_MAX_STAGED_SHARDS = 2

CANDIDATE_FILENAMES = [
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    ED_SAFE_WEIGHTS_INDEX_NAME,
    TENSORSTORE_INDEX_NAME,
    "model_structure.json",
]
_TORCH_WEIGHT_CANDIDATES: tuple[tuple[str, tp.Literal["safetensors", "bin"], bool], ...] = (
    (SAFE_WEIGHTS_INDEX_NAME, "safetensors", True),
    (WEIGHTS_INDEX_NAME, "bin", True),
    (SAFE_WEIGHTS_NAME, "safetensors", False),
    (WEIGHTS_NAME, "bin", False),
)
_HUB_KWARG_NAMES = ("cache_dir", "revision", "token", "local_files_only", "force_download", "subfolder", "proxies")
_TRANSFORMER_OPTION_NAMES = (
    "embedding_layer_names",
    "layernorm_names",
    "moe_block_names",
    "moe_names",
    "moe_block_path",
    "moe_path",
    "reform_param",
    "hf_flattened_wrappers",
    "checkpoint_key_normalizer",
)
_TOKENIZER_ARTIFACT_NAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "tiktoken.model",
    "tekken.json",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def _str_key_to_tuple(key: str) -> tuple[tp.Any, ...]:
    """Convert a dotted parameter key into a tuple with integer segments for digits."""
    return tuple(int(part) if part.isdigit() else part for part in key.split("."))


def _is_tie_word_embeddings(config: tp.Any) -> bool:
    """Return whether ``config`` (or its nested ``text_config``) enables tied word embeddings."""
    if bool(getattr(config, "tie_word_embeddings", False)):
        return True
    text_config = getattr(config, "text_config", None)
    return bool(getattr(text_config, "tie_word_embeddings", False)) if text_config is not None else False


def _normalize_linear_attention_config_kwargs(config_kwargs: tp.Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Clear the opposite flag when only one mutually exclusive linear-attention mode flag is set."""
    normalized = dict(config_kwargs) if config_kwargs is not None else {}
    if (
        normalized.get("linear_attention_merged_split_proj") is True
        and "linear_attention_separate_proj" not in normalized
    ):
        normalized["linear_attention_separate_proj"] = False
    elif (
        normalized.get("linear_attention_separate_proj") is True
        and "linear_attention_merged_split_proj" not in normalized
    ):
        normalized["linear_attention_merged_split_proj"] = False
    return normalized


def _apply_basic_model_config(
    ed_config: tp.Any,
    *,
    sharding_axis_dims: collections.abc.Sequence[int],
    sharding_dcn_axis_dims: collections.abc.Sequence[int] | None,
    sharding_axis_names: collections.abc.Sequence[str],
    partition_axis: PartitionAxis | None,
    backend: EasyDeLBackends | None,
    platform: EasyDeLPlatforms | None,
    config_kwargs: tp.Mapping[str, tp.Any] | None,
    attach_custom: bool = False,
    normalize_bool_grad_ckpt: bool = False,
) -> None:
    """Apply basic sharding/backend/platform settings and user ``config_kwargs`` to ``ed_config``."""
    if attach_custom and hasattr(ed_config, "attach_custom_arguments"):
        ed_config.attach_custom_arguments()
    normalized = _normalize_linear_attention_config_kwargs(config_kwargs)
    overrides: dict[str, tp.Any] = {}
    if normalize_bool_grad_ckpt and isinstance(getattr(ed_config, "gradient_checkpointing", None), bool):
        from easydel.infra.etils import EasyDeLGradientCheckPointers

        overrides["gradient_checkpointing"] = (
            EasyDeLGradientCheckPointers.CHECKPOINT_DOTS
            if bool(ed_config.gradient_checkpointing)
            else EasyDeLGradientCheckPointers.NONE
        )
    basic: dict[str, tp.Any] = {
        "sharding_axis_dims": sharding_axis_dims,
        "sharding_dcn_axis_dims": sharding_dcn_axis_dims,
        "sharding_axis_names": sharding_axis_names,
        "backend": backend,
        "platform": platform,
    }
    if "partition_axis" not in normalized and (partition_axis is not None or "axis_policy" not in normalized):
        basic["partition_axis"] = partition_axis if partition_axis is not None else PartitionAxis()
    ed_config.add_basic_configurations(**{**basic, **overrides, **normalized})


def _save_config_and_fused_marker(
    config: EasyDeLBaseConfig,
    save_directory: ePathLike,
    *,
    architectures: list[str],
    generation_config: tp.Any = None,
    write_marker: bool = True,
) -> None:
    """Save a stripped config copy with fused-TP metadata and optional generation config."""
    from easydel.layers.layouts import stamp_fused_tp_config, write_fused_layout_marker
    from easydel.layers.layouts._runtime import tensor_parallel_size as _fused_tp_size

    config_to_save = deepcopy(config)
    config_to_save.__dict__.pop("attn_dtype", None)
    config_to_save.__dict__.pop("attn_softmax_dtype", None)
    config_to_save.architectures = architectures
    tp_size = _fused_tp_size(config)
    stamp_fused_tp_config(config_to_save, tp_size)
    if str(save_directory).startswith("gs://"):
        (ePath(save_directory) / CONFIG_NAME).write_text(config_to_save.to_json_string(use_diff=True))
    else:
        config_to_save.save_pretrained(str(save_directory))
    if write_marker:
        write_fused_layout_marker(save_directory, tp_size)
    if generation_config is not None:
        _save_generation_config(generation_config, save_directory)


def _resolve_quantization_config(
    quantization_config: QuantizationConfig | dict[str, tp.Any] | None,
    model_config: tp.Any,
    *,
    reason: str,
) -> QuantizationConfig:
    """Resolve an active ``QuantizationConfig`` from caller, model config, or INT8 fallback."""
    resolved = _normalize_quantization_config(quantization_config)
    if resolved is None:
        resolved = _normalize_quantization_config(getattr(model_config, "quantization_config", None), strict=False)
    if resolved is None:
        from easydel.layers import QuantizationConfig as _QConfig
        from easydel.layers import QuantizationType as _QType

        resolved = _QConfig(dtype=_QType.INT8)
        logger.warning(
            "%s but no quantization_config was provided; defaulting to INT8. "
            "Pass quantization_config to control quantization type.",
            reason,
        )
    return resolved


def _build_sharding_rule_matcher(
    sharding_rules: tp.Iterable[tuple[str, tp.Any]] | None,
    *,
    default: tp.Any = None,
) -> tp.Callable[[tuple[tp.Any, ...]], tp.Any]:
    """Build a fast path-to-sharding matcher with exact-literal unwrapping and regex fallback."""
    rules = tuple(sharding_rules or ())
    literal: dict[str, tp.Any] = {}
    prefix, suffix = r"^(?:.*/)?", r"(?:/.*)?$"
    for pat, shard in rules:
        core = pat.removeprefix(prefix).removesuffix(suffix)
        plain = re.sub(r"\\(.)", r"\1", core)
        if re.escape(plain) == core:
            literal.setdefault(plain, shard)

    def _match(key_tuple: tuple[tp.Any, ...]) -> tp.Any:
        parts = [str(p) for p in key_tuple]
        if parts and parts[0] in ("parameters", "params", "buffers"):
            parts = parts[1:]
        path = "/".join(parts)
        hit = literal.get(path)
        if hit is not None:
            return hit
        for pat, shard in rules:
            if re.fullmatch(pat, path):
                return shard
        return default

    return _match


@contextlib.contextmanager
def _open_shard(path: str, weight_format: tp.Literal["safetensors", "bin"]):
    """Open one SafeTensors or PyTorch ``.bin`` shard, yielding ``(keys, getter)``."""
    if weight_format == "safetensors":
        from safetensors.torch import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            yield f.keys(), f.get_tensor
        return
    import torch

    try:
        shard = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        shard = torch.load(path, map_location="cpu")
    try:
        yield shard.keys(), shard.__getitem__
    finally:
        del shard


def _build_quant_decoder(hf_config: tp.Any, ckpt_keys: tp.Iterable[str]):
    """Build a pre-quantized checkpoint decoder ``decode(key, tensor, fetch)``, or ``None``."""
    raw = getattr(hf_config, "quantization_config", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raw = getattr(raw, "to_dict", lambda: None)() or getattr(raw, "__dict__", None)
    if not isinstance(raw, dict):
        return None
    method = str(raw.get("quant_method", "") or "").lower()
    if not method:
        return None
    raw = dict(raw)
    for hint in ("expert_dtype",):
        value = getattr(hf_config, hint, None)
        if value is not None:
            raw.setdefault(hint, value)
    try:
        from easydel.layers.quantization.checkpoint import get_adapter
        from easydel.utils.parameters_transformation import TensorConverter

        adapter = get_adapter(method)
        parsed = adapter.parse_config(raw)
    except Exception as exc:
        logger.warning(f"No checkpoint-quantization adapter for {method!r} ({exc}); loading tensors verbatim.")
        return None

    key_set = set(ckpt_keys)

    def _source_for(key: str):
        for pattern, fmt in parsed.overrides:
            if re.search(pattern, key):
                return fmt
        return parsed.default

    weight_scales: dict[str, str] = {}
    for key in key_set:
        if not key.endswith(".weight"):
            continue
        stem = key[: -len(".weight")]
        if parsed.ignored.matches(stem):
            continue
        suffixes = (*adapter.source_suffixes(_source_for(key)), "scale", "weight_scale", "weight_scale_inv")
        scale_key = next(
            (
                f"{stem}.{suffix}"
                for suffix in suffixes
                if suffix in ("scale", "weight_scale", "weight_scale_inv") and f"{stem}.{suffix}" in key_set
            ),
            None,
        )
        if scale_key is not None:
            weight_scales[key] = scale_key
    scale_keys = set(weight_scales.values())

    def decode(key: str, tensor, fetch):
        if key in scale_keys:
            return _QUANT_CONSUMED
        scale_key = weight_scales.get(key)
        if scale_key is None:
            return None
        source = _source_for(key)
        scale = fetch(scale_key)
        if scale is None:
            return None
        import torch as _torch

        from easydel.layers.quantization.checkpoint._codecs import decode_mxfp4, decode_scaled_elements

        weight = TensorConverter.to_jax_preserving_dtype(tensor)
        scale_arr = TensorConverter.to_jax_preserving_dtype(scale)
        if source.quant_method == "mxfp4":
            if jnp.dtype(weight.dtype) == jnp.int8:
                weight = jax.lax.bitcast_convert_type(weight, jnp.uint8)
            if jnp.dtype(scale_arr.dtype) != jnp.uint8:
                scale_arr = jax.lax.bitcast_convert_type(scale_arr, jnp.uint8)
            dense = decode_mxfp4(weight, scale_arr, transpose=False, dtype=jnp.float32)
        else:
            dense = decode_scaled_elements(
                weight.astype(jnp.float32),
                scale_arr.astype(jnp.float32),
                transpose=False,
                dtype=jnp.float32,
                block_shape=source.block_shape,
            )
        return _torch.from_numpy(np.asarray(dense, dtype=np.float32))

    decode.consumed_keys = frozenset(scale_keys)
    return decode


def _is_gcs_uri(path: tp.Any) -> bool:
    """Return whether ``path`` starts with ``gs://``."""
    return str(path).startswith("gs://")


def _gcs_object_uri(source: str | os.PathLike, filename: str, subfolder: str = "") -> str:
    """Build ``<source>[/<subfolder>]/<filename>`` without duplicating a subfolder prefix."""
    effective_subfolder = str(subfolder or "").strip("/").replace("\\", "/")
    if effective_subfolder and filename.startswith(effective_subfolder + "/"):
        filename = filename[len(effective_subfolder) + 1 :]
    base = str(source).rstrip("/")
    if effective_subfolder:
        base = f"{base}/{effective_subfolder}"
    return f"{base}/{filename}"


def _ensure_staging_space(uri: str, dest_dir: str) -> None:
    """Raise ``ENOSPC`` if staging ``uri`` into ``dest_dir`` leaves less than ``_STAGING_MIN_FREE_BYTES``."""
    from google.api_core import exceptions as google_exceptions

    blob = ePath(uri).blob
    try:
        blob.reload()
    except google_exceptions.NotFound as exc:
        raise FileNotFoundError(f"No such object: {uri}") from exc
    size = int(blob.size or 0)
    free = shutil.disk_usage(dest_dir).free
    if size + _STAGING_MIN_FREE_BYTES > free:
        raise OSError(
            errno.ENOSPC,
            f"Not staging {uri} ({size / 2**30:.2f} GiB) into {dest_dir!r}: its disk has {free / 2**30:.2f} GiB "
            f"free and staging leaves at least {_STAGING_MIN_FREE_BYTES / 2**30:.0f} GiB free. Pass "
            "torch_streaming_tmp_dir= pointing at a disk with room for the staged shards (two at a time).",
        )


def _fetch_gcs_object(uri: str, local_path: str, *, use_cli: bool = True) -> None:
    """Download one ``gs://`` object to ``local_path`` via ``gcloud storage cp`` or ``ePath`` fallback."""
    from google.api_core import exceptions as google_exceptions

    if use_cli:
        _ensure_staging_space(uri, os.path.dirname(os.path.abspath(local_path)))
    try:
        if use_cli and shutil.which("gcloud") is not None:
            try:
                result = subprocess.run(["gcloud", "storage", "cp", uri, local_path], capture_output=True, check=False)
            except OSError as exc:
                logger.debug(f"gcloud storage cp could not run ({exc}); reading {uri} through ePath.")
            else:
                if result.returncode == 0 and os.path.exists(local_path):
                    return
                logger.debug(f"gcloud storage cp {uri} failed ({result.returncode}): {result.stderr[-500:]!r}")
        try:
            payload = ePath(uri).read_bytes()
        except google_exceptions.NotFound as exc:
            raise FileNotFoundError(f"No such object: {uri}") from exc
        with open(local_path, "wb") as dst:
            dst.write(payload)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            os.remove(local_path)
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            raise OSError(
                errno.ENOSPC,
                f"No space left on device while staging {uri} into {os.path.dirname(local_path)!r}. Free space "
                "there, or pass torch_streaming_tmp_dir= on a disk with room for the staged shards.",
            ) from exc
        raise


def _copy_gcs_file(
    source: str | os.PathLike,
    filename: str,
    dest_dir: str,
    *,
    subfolder: str = "",
    use_cli: bool = True,
) -> str:
    """Stage one file from a ``gs://`` checkpoint into ``dest_dir`` and return its local path."""
    os.makedirs(dest_dir, exist_ok=True)
    local_path = os.path.join(dest_dir, os.path.basename(filename))
    _fetch_gcs_object(_gcs_object_uri(source, filename, subfolder), local_path, use_cli=use_cli)
    return local_path


def _discover_weight_entry(
    probe: tp.Callable[[str, bool], str | None],
) -> tuple[tp.Literal["safetensors", "bin"] | None, str | None, str | None]:
    """Probe standard HF weight entry points in precedence order using ``probe(filename, is_index)``."""
    for filename, weight_format, is_index in _TORCH_WEIGHT_CANDIDATES:
        resolved = probe(filename, is_index)
        if resolved is not None:
            return weight_format, (resolved if is_index else None), (None if is_index else resolved)
    return None, None, None


def _discover_gcs_weight_files(
    source: str | os.PathLike,
    dest_dir: str,
    *,
    subfolder: str = "",
) -> tuple[tp.Literal["safetensors", "bin"] | None, str | None, str | None]:
    """Stage the weight entry point of a ``gs://`` checkpoint into ``dest_dir``."""

    def _probe(filename: str, is_index: bool) -> str | None:
        try:
            return _copy_gcs_file(source, filename, dest_dir, subfolder=subfolder, use_cli=not is_index)
        except FileNotFoundError:
            return None

    return _discover_weight_entry(_probe)


class _GCSShardStager:
    """Bounded local LRU staging for shards of a ``gs://`` checkpoint."""

    def __init__(
        self,
        source: str | os.PathLike,
        *,
        subfolder: str = "",
        tmp_dir: str | os.PathLike | None = None,
        max_staged: int | None = None,
    ) -> None:
        self.source = str(source)
        self.subfolder = str(subfolder or "")
        self.max_staged = max(1, int(_GCS_MAX_STAGED_SHARDS if max_staged is None else max_staged))
        if tmp_dir is not None:
            tmp_dir = os.fspath(tmp_dir)
            if os.path.isfile(tmp_dir):
                raise NotADirectoryError(f"torch_streaming_tmp_dir points to a file: {tmp_dir!r}")
            os.makedirs(tmp_dir, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix=f"easydel-gcs-shards-{os.getpid()}-", dir=tmp_dir)
        self.metadata_dir = os.path.join(self.root, "metadata")
        self._staged: collections.OrderedDict[str, tuple[str, str]] = collections.OrderedDict()
        self._open: collections.Counter[str] = collections.Counter()
        self._serial = 0
        self._cleanup = weakref.finalize(self, shutil.rmtree, self.root, ignore_errors=True)

    def acquire(self, filename: str) -> str:
        """Stage ``filename`` if absent and increment its open refcount."""
        if not self._cleanup.alive:
            raise RuntimeError(f"GCS shard stager for {self.source!r} is closed.")
        entry = self._staged.get(filename)
        if entry is not None and os.path.isfile(entry[1]):
            self._staged.move_to_end(filename)
        else:
            if entry is not None:
                self._discard(filename)
            self._evict(incoming=1)
            shard_dir = os.path.join(self.root, f"shard-{self._serial:05d}")
            self._serial += 1
            try:
                path = _copy_gcs_file(self.source, filename, shard_dir, subfolder=self.subfolder)
            except FileNotFoundError as exc:
                shutil.rmtree(shard_dir, ignore_errors=True)
                uri = _gcs_object_uri(self.source, filename, self.subfolder)
                raise FileNotFoundError(
                    f"The checkpoint index lists {filename}, but {uri} does not exist: the checkpoint is incomplete."
                ) from exc
            except BaseException:
                shutil.rmtree(shard_dir, ignore_errors=True)
                raise
            entry = (shard_dir, path)
            self._staged[filename] = entry
        self._open[filename] += 1
        return entry[1]

    def release(self, filename: str) -> None:
        """Decrement open refcount for ``filename`` and enforce the staging budget."""
        self._open[filename] -= 1
        if self._open[filename] <= 0:
            del self._open[filename]
        self._evict(incoming=0)

    @contextlib.contextmanager
    def staged(self, filename: str) -> collections.abc.Iterator[str]:
        """Hold ``filename`` staged and open for the duration of the context."""
        path = self.acquire(filename)
        try:
            yield path
        finally:
            self.release(filename)

    def resolve(self, filename: str, cache_dir_override: str | None = None) -> str:
        """Adapter for :attr:`StreamingCheckpointInfo.resolve_shard`."""
        path = self.acquire(filename)
        self.release(filename)
        return path

    def close(self) -> None:
        """Delete every staged file and remove the staging root (idempotent)."""
        self._staged.clear()
        self._open.clear()
        self._cleanup()

    def _evict(self, *, incoming: int) -> None:
        for filename in list(self._staged):
            if len(self._staged) + incoming <= self.max_staged:
                return
            if not self._open[filename]:
                self._discard(filename)

    def _discard(self, filename: str) -> None:
        shard_dir, _ = self._staged.pop(filename)
        shutil.rmtree(shard_dir, ignore_errors=True)


def stage_remote_metadata(
    pretrained_model_name_or_path: str | os.PathLike,
    *,
    subfolder: str = "",
    filenames: collections.abc.Sequence[str] = (CONFIG_NAME, GENERATION_CONFIG_NAME),
) -> tuple[str | os.PathLike, tempfile.TemporaryDirectory | None]:
    """Materialize a ``gs://`` checkpoint's small metadata files locally; pass non-GCS paths through."""
    if not _is_gcs_uri(pretrained_model_name_or_path):
        return pretrained_model_name_or_path, None

    tmp = tempfile.TemporaryDirectory()
    try:
        for index, filename in enumerate(filenames):
            try:
                _copy_gcs_file(pretrained_model_name_or_path, filename, tmp.name, subfolder=subfolder, use_cli=False)
            except FileNotFoundError as exc:
                if index == 0:
                    base = _gcs_object_uri(pretrained_model_name_or_path, "", subfolder).rstrip("/")
                    raise FileNotFoundError(f"{filename} not found under {base!r}") from exc
    except BaseException:
        tmp.cleanup()
        raise
    return tmp.name, tmp


@contextmanager
def working_or_temp_dir(working_dir: str | os.PathLike | None = None, use_temp_dir: bool = False):
    """Yield ``working_dir`` or a fresh temporary directory cleaned up on exit."""
    if use_temp_dir or working_dir is None:
        temp_dir = tempfile.mkdtemp()
        try:
            yield temp_dir
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    else:
        os.makedirs(working_dir, exist_ok=True)
        yield working_dir


def _stacked_layer_paths(model: tp.Any) -> tuple[tuple, ...]:
    """Return the module paths of every ``StackedModuleList`` in ``model``."""
    from spectrax.core.paths import str_to_path

    if not isinstance(model, spx.Module):
        return ()
    return tuple(str_to_path(path) for path, _ in spx.iter_modules(model, select=nn.StackedModuleList) if path)


def _torch_pretrained_model_class() -> type:
    from transformers import PreTrainedModel

    return PreTrainedModel


@contextlib.contextmanager
def _torch_fp32_pinned_load(patterns: tuple[str, ...]):
    """Keep checkpoint keys matching ``patterns`` in float32 during a half-precision torch load."""
    if not patterns:
        yield
        return
    import torch

    model_class = _torch_pretrained_model_class()
    original = model_class._get_dtype_plan
    extra = {rf"(?:^|\.){re.escape(pattern)}(?:\.|$)": torch.float32 for pattern in patterns}

    def _get_dtype_plan(self, dtype):
        plan = original(self, dtype)
        return {**plan, **extra} if dtype in (torch.float16, torch.bfloat16) else plan

    model_class._get_dtype_plan = _get_dtype_plan
    try:
        yield
    finally:
        model_class._get_dtype_plan = original


def _torch_from_pretrained_supports_use_kernels(loader: tp.Any, pretrained_model_cls: type) -> bool:
    """Return whether ``loader.from_pretrained`` safely accepts ``use_kernels=False``."""
    from_pretrained = getattr(loader, "from_pretrained", None)
    if from_pretrained is None:
        return False
    try:
        params = inspect.signature(from_pretrained).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None:
        if "use_kernels" in params:
            return True
        if not any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
            return False
    if hasattr(pretrained_model_cls, "set_use_kernels") or hasattr(pretrained_model_cls, "use_kernels"):
        return True
    try:
        return "use_kernels" in inspect.signature(pretrained_model_cls.from_pretrained).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _invoke_torch_from_pretrained(
    loader: tp.Any,
    pretrained_model_name_or_path: str,
    *,
    dtype: tp.Any,
    load_kwargs: dict[str, tp.Any],
    pretrained_model_cls: type,
) -> tp.Any:
    """Invoke ``loader.from_pretrained`` with ``use_kernels=False`` when supported."""
    call_kwargs = dict(load_kwargs)
    injected_use_kernels = False
    if (
        "use_kernels" not in call_kwargs
        and call_kwargs.get("kernel_config") is None
        and _torch_from_pretrained_supports_use_kernels(loader, pretrained_model_cls)
    ):
        call_kwargs["use_kernels"] = False
        injected_use_kernels = True
    try:
        return loader.from_pretrained(pretrained_model_name_or_path, dtype=dtype, **call_kwargs)
    except TypeError as exc:
        if injected_use_kernels and "use_kernels" in str(exc):
            call_kwargs.pop("use_kernels", None)
            return loader.from_pretrained(pretrained_model_name_or_path, dtype=dtype, **call_kwargs)
        raise


def _restack_layer_containers(model: tp.Any, paths: tuple[tuple, ...]) -> tp.Any:
    """Replace the ``ModuleList`` at each path in ``paths`` with its stacked equivalent."""
    for path in sorted(paths, key=len, reverse=True):
        parent = model
        for key in path[:-1]:
            parent = parent[key] if isinstance(key, int) else getattr(parent, key)
        name = path[-1]
        child = getattr(parent, name, None) if isinstance(name, str) else None
        if not isinstance(child, nn.ModuleList):
            raise TypeError(f"cannot re-stack layer container at {'.'.join(map(str, path))}: got {type(child)}")
        setattr(parent, name, child.stack())
    return model


def _checkpoint_transformer_options(transformer: tp.Any) -> tuple[tp.Any, ...]:
    """Extract conversion options from ``model.pure_transform_fn`` in ``_TRANSFORMER_OPTION_NAMES`` order."""
    return tuple(transformer.keywords.get(name) for name in _TRANSFORMER_OPTION_NAMES)


def _extract_hub_kwargs(kwargs: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """Extract HuggingFace Hub download kwargs from ``kwargs`` without mutating it."""
    return {k: kwargs[k] for k in _HUB_KWARG_NAMES if k in kwargs}


def _split_subfolder(filename: str, subfolder: str) -> tuple[str, str]:
    """Return ``(filename, effective_subfolder)`` without duplicating an existing prefix."""
    if not subfolder:
        return filename, ""
    normalized = subfolder.strip("/").replace("\\", "/")
    return (filename, "") if filename.startswith(normalized + "/") else (filename, normalized)


def _hf_download_file(
    repo_id: str,
    filename: str,
    *,
    subfolder: str,
    revision: str | None,
    cache_dir: str | None,
    force_download: bool,
    proxies: tp.Any,
    token: str | bool | None,
    local_files_only: bool,
) -> str:
    """Download one file from the HF Hub honoring ``subfolder``."""
    filename, effective_subfolder = _split_subfolder(filename, subfolder)
    return huggingface_hub.hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        subfolder=effective_subfolder,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        proxies=proxies,
        token=token,
        local_files_only=local_files_only,
    )


def _find_local_file(root: str, filename: str, subfolder: str, *, disabled: bool = False) -> str | None:
    """Locate ``filename`` under a local model directory, or return ``None``."""
    if disabled or not os.path.isdir(root):
        return None
    filename, effective_subfolder = _split_subfolder(filename, subfolder)
    if effective_subfolder:
        root = os.path.join(root, effective_subfolder)
    candidate = os.path.join(root, filename)
    return candidate if os.path.isfile(candidate) else None


def _load_json_index(path: str) -> dict[str, tp.Any]:
    """Read a JSON checkpoint index file from ``path``."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _expert_merge_for_key(k: str, nk: str, *, hf_key_mapper, hf_model_type, key_normalizer):
    """Resolve HF per-expert merge metadata for raw key ``k`` and normalized key ``nk``."""
    from easydel.utils.parameters_transformation import resolve_expert_merge

    if hf_key_mapper is not None:
        return hf_key_mapper.expert_merge(k)
    return resolve_expert_merge(nk, hf_model_type, apply_renamings=key_normalizer is not None)


def _match_moe_checkpoint_key(
    key: str,
    *,
    normalize_key: tp.Callable[[str], str | None],
    resolve_merge: tp.Callable,
    moe_block_path: tp.Sequence[str] | None,
    moe_names: tp.Collection[str],
    moe_path: tp.Sequence[str] | None,
    expert_fusion_sources: tp.Collection[str] = (),
    hf_merge_targets: tp.Collection[str] = (),
) -> tuple[str, int, tp.Any] | None:
    """Resolve an expert checkpoint key to ``(group_path, expert_index, merge_spec)`` or ``None``."""
    from easydel.utils.parameters_transformation import canonical_expert_leaf

    if not (moe_block_path and moe_names and moe_path):
        return None
    normalized = normalize_key(key)
    expert_name = moe_path[0].split(".")[-2]
    expert_prefix = f".{expert_name}."
    if normalized is None or expert_prefix not in normalized:
        return None
    merge = resolve_merge(key, normalized)
    for block_path in moe_block_path:
        prefix = block_path + expert_prefix
        if not normalized.startswith(prefix):
            continue
        expert_part, separator, leaf = normalized[len(prefix) :].partition(".")
        if not separator or not expert_part.isdigit():
            continue
        name = leaf.removesuffix(".weight")
        if merge is not None and name not in moe_names:
            _, _, spec, part = merge
            canonical = canonical_expert_leaf(spec, part)
            if canonical in moe_names:
                name = canonical
            elif len(spec.parts) == 1 and spec.target in moe_names:
                name = spec.target
        target = f"{block_path}.{expert_name}.{name}"
        if name in moe_names or target in expert_fusion_sources:
            return target, int(expert_part), None
    if merge is not None and merge[0] in hf_merge_targets:
        merged_key, expert_index, spec, part = merge
        return f"{merged_key}#part{part}", expert_index, spec
    return None


def _normalize_checkpoint_key(
    k: str, *, key_normalizer, hf_key_mapper, hf_model_type, hf_flattened_wrappers
) -> str | None:
    """Map a raw HF checkpoint key to EasyDeL naming, returning ``None`` for unowned tensors."""
    from easydel.utils.parameters_transformation import StateDictConverter, hf_rename_key

    k = key_normalizer(k) if key_normalizer is not None else hf_rename_key(k, hf_model_type, mapper=hf_key_mapper)
    if k is None:
        return None
    return StateDictConverter.normalize_flattened_wrapper_key(k, hf_flattened_wrappers)


def _checkpoint_cpu_device() -> jax.Device | None:  # pyright: ignore[reportInvalidTypeForm] #type: ignore
    """Return the first host CPU JAX device for checkpoint leaf staging, or ``None``."""
    try:
        cpu_devices = jax.devices("cpu")
    except Exception:
        return None
    return cpu_devices[0] if cpu_devices else None


def _normalize_checkpoint_leaf_to_jax(
    value: tp.Any,
    *,
    cpu_device: jax.Device | None,  # pyright: ignore[reportInvalidTypeForm]
) -> tp.Any:
    """Convert NumPy checkpoint leaves to CPU-backed JAX arrays; pass other leaves through."""
    if not isinstance(value, np.ndarray | np.generic):
        return value
    return jax.device_put(value, cpu_device) if cpu_device is not None else jnp.asarray(value)


def _collect_lora_checkpoint_paths(
    flat_state: dict[tuple[tp.Any, ...], tp.Any],
) -> dict[tuple[tp.Any, ...], dict[str, tp.Any]]:
    """Group matched ``lora_a``/``lora_b`` checkpoint leaves by parent module path."""
    lora_paths: dict[tuple[tp.Any, ...], dict[str, tp.Any]] = {}
    for key, value in flat_state.items():
        if not isinstance(key, tuple) or len(key) < 2:
            continue
        leaf_name = str(key[-1])
        if leaf_name in {"lora_a", "lora_b"}:
            lora_paths.setdefault(key[1:-1], {})[leaf_name] = value
    return {path: values for path, values in lora_paths.items() if {"lora_a", "lora_b"} <= set(values)}


def _rebuild_lora_modules_from_checkpoint(
    model: "EasyDeLBaseModule",
    flat_state: dict[tuple[tp.Any, ...], tp.Any],
) -> "EasyDeLBaseModule":
    """Re-wrap target modules with :class:`eLoRA` when a loaded checkpoint carries LoRA leaves."""
    lora_paths = _collect_lora_checkpoint_paths(flat_state)
    if not lora_paths:
        return model
    rebuilt = 0
    for path in sorted(lora_paths, key=len):
        module = get_module_from_path(model=model, path=path)
        if module is None or isinstance(module, nn.LoRA):
            continue
        shape = getattr(lora_paths[path]["lora_a"], "shape", None)
        if shape is None or len(shape) < 2:
            logger.warning(
                "Skipping LoRA checkpoint path %s because lora_a has an unexpected shape %s.",
                ".".join(map(str, path)),
                shape,
            )
            continue
        rank = shape[-1]
        in_features = getattr(module, "in_features", None)
        out_features = getattr(module, "out_features", None)
        if rank is None or in_features is None or out_features is None:
            logger.warning(
                "Skipping LoRA checkpoint path %s because the target module does not expose linear dimensions.",
                ".".join(map(str, path)),
            )
            continue
        set_module_from_path(
            model=model,
            path=path,
            new_value=eLoRA(
                int(in_features),
                int(rank),
                int(out_features),
                base_module=module,
                rngs=spx.Rngs(0),
                dtype=getattr(module, "dtype", None),
            ),
        )
        rebuilt += 1
    if rebuilt:
        logger.info("Detected LoRA checkpoint; rebuilt %d LoRA wrapper(s) before parameter merge.", rebuilt)
    return model


@dataclass
class TorchLoadOptions:
    """Parsed ``torch_load_mode`` options consumed by :meth:`EasyBridgeMixin._from_torch_pretrained`."""

    mode: str
    streaming_cache: str
    streaming_tmp_dir: str | None
    hub_kwargs: dict[str, tp.Any]


@dataclass
class StreamingCheckpointInfo:
    """Metadata handle bundling everything needed to stream PyTorch checkpoint shards."""

    ckpt_weight_format: tp.Literal["safetensors", "bin"]
    ckpt_key_to_filename: dict[str, str]
    ckpt_filename_to_path: dict[str, str]
    ed_config: tp.Any
    generation_config: tp.Any
    pretrained_model_name_or_path: str
    resolve_shard: tp.Callable[[str, str | None], str]
    shard_stager: _GCSShardStager | None = None


class WeightSink(tp.Protocol):
    """Output sink protocol for :class:`StreamingHFConverter` (RAM or TensorStore)."""

    incremental_experts: bool
    host_shard_fns: dict[tuple, tp.Callable] | None

    def is_required(self, key_tuple: tuple) -> bool: ...
    def is_complete(self, key_tuple: tuple) -> bool: ...
    def write_tensor(self, key_tuple: tuple, value: tp.Any) -> None: ...
    def write_expert_slice(self, key_tuple: tuple, expert_pos: int, num_experts: int, slice_value: tp.Any) -> None: ...
    def finalize_expert_group(self, key_tuple: tuple) -> None: ...
    def finalize(self) -> tp.Any: ...


class RamWeightSink:
    """In-memory :class:`WeightSink` collecting sharded JAX arrays into a flat parameter dict."""

    incremental_experts: bool = False

    def __init__(
        self,
        *,
        shard_fns: dict[tuple, tp.Callable] | None = None,
        callback: tp.Callable | None = None,
    ) -> None:
        self.host_shard_fns = shard_fns
        self._callback = callback
        self.parameters_flat: dict[tuple, tp.Any] = {}

    def is_required(self, key_tuple: tuple) -> bool:
        return True

    def is_complete(self, key_tuple: tuple) -> bool:
        return False

    def write_tensor(self, key_tuple: tuple, value: tp.Any) -> None:
        if self.host_shard_fns and key_tuple in self.host_shard_fns:
            value = self.host_shard_fns[key_tuple](value)
        if self._callback is not None:
            value = self._callback(value, key_tuple)
        self.parameters_flat[key_tuple] = value

    def write_expert_slice(self, key_tuple: tuple, expert_pos: int, num_experts: int, slice_value: tp.Any) -> None:
        raise NotImplementedError("RamWeightSink stacks experts before calling write_tensor.")

    def finalize_expert_group(self, key_tuple: tuple) -> None:
        return None

    def finalize(self) -> dict[tuple, tp.Any]:
        return self.parameters_flat


class TensorStoreWeightSink:
    """Disk-backed :class:`WeightSink` streaming tensors and MoE slices directly into TensorStore."""

    incremental_experts: bool = True
    host_shard_fns: dict[tuple, tp.Callable] | None = None

    def __init__(
        self,
        *,
        save_root: tp.Any,
        required_params: set[tuple],
        param_dtype: jnp.dtype,
        tensorstore_chunk_bytes: int = 2_147_483_648,
        resume: bool = False,
        verbose: bool = True,
    ) -> None:
        import tensorstore as ts
        from jax.experimental.array_serialization import serialization as jax_ser
        from jax.experimental.array_serialization import tensorstore_impl as ts_impl

        self._ts = ts
        self._jax_ser = jax_ser
        self._ts_impl = ts_impl
        self.save_root = save_root
        self.required_params = required_params
        self.param_dtype = param_dtype
        self.tensorstore_chunk_bytes = tensorstore_chunk_bytes
        self.array_index: list[dict[str, tp.Any]] = []
        self.resume_paths: set[str] = set()
        self._pending_expert_entries: dict[str, dict[str, tp.Any]] = {}
        self._expert_handles: dict[tuple, tuple[str, tp.Any]] = {}

        if resume:
            existing_index = save_root / TENSORSTORE_INDEX_NAME
            if existing_index.exists():
                try:
                    existing_entries = json.loads(existing_index.read_text()).get("prefixes", {}).get("model", [])
                except Exception as exc:
                    raise ValueError(
                        f"resume=True but {existing_index} is unreadable ({exc}); "
                        "delete the directory to convert from scratch."
                    ) from exc
                for entry in existing_entries:
                    path = entry.get("path")
                    if path is None or path in self.resume_paths:
                        continue
                    self.resume_paths.add(path)
                    self.array_index.append(entry)
                if verbose:
                    logger.info(
                        f"Resuming: {len(self.resume_paths)} parameters already present, skipping their sources."
                    )
            elif verbose:
                logger.info(f"resume=True but no {TENSORSTORE_INDEX_NAME} in {save_root}; converting from scratch.")

    def _ts_paths(self, key_tuple: tuple) -> tuple[str, str]:
        rel = os.path.join("model", *[str(p) for p in key_tuple])
        return os.path.join(str(self.save_root), rel), rel

    def _open_store(self, abs_path: str, global_shape: tuple[int, ...], dtype_: jnp.dtype, *, moe: bool):
        chunks = self._ts_impl._compute_chunk_shape(
            tuple(int(max(1, d)) for d in global_shape), dtype_, self.tensorstore_chunk_bytes
        )
        if moe and chunks:
            chunks = [1, *list(chunks[1:])]
        chunks = [int(max(1, d)) for d in chunks]
        spec = self._jax_ser.get_tensorstore_spec(abs_path)
        spec["metadata"] = self._ts_impl._get_tensorstore_metadata_cached(
            tuple(int(d) for d in global_shape), dtype_, tuple(chunks), driver="zarr"
        )
        spec["dtype"] = jnp.dtype(dtype_).name
        return self._ts.open(self._ts.Spec(spec), create=True, open=True).result()

    def write_index(self) -> None:
        """Persist ``tensorstore_index.json`` and ``checkpoint_metadata.json`` atomically."""
        index_path = self.save_root / TENSORSTORE_INDEX_NAME
        payload = json.dumps(
            {"format": "tensorstore", "version": "easydel", "prefixes": {"model": self.array_index}},
            indent=2,
        )
        if str(index_path).startswith("gs://"):
            index_path.write_text(payload)
        else:
            staged = self.save_root / f".{TENSORSTORE_INDEX_NAME}.{time.time_ns()}.tmp"
            staged.write_text(payload)
            staged.rename(index_path)
        (self.save_root / "checkpoint_metadata.json").write_text(
            json.dumps({"timestamp": datetime.now().isoformat(), "custom_metadata": {"step": 0}}, indent=2)
        )

    def is_required(self, key_tuple: tuple) -> bool:
        return key_tuple in self.required_params

    def is_complete(self, key_tuple: tuple) -> bool:
        return bool(self.resume_paths) and self._ts_paths(key_tuple)[1] in self.resume_paths

    def write_tensor(self, key_tuple: tuple, value: tp.Any) -> None:
        if key_tuple not in self.required_params:
            return
        abs_path, rel_path = self._ts_paths(key_tuple)
        if rel_path in self.resume_paths:
            return
        shape = tuple(int(i) for i in value.shape)
        self._open_store(abs_path, shape, value.dtype, moe=False).write(value).result()
        self.array_index.append({"path": rel_path, "shape": list(shape), "dtype": str(value.dtype)})
        self.write_index()

    def write_expert_slice(self, key_tuple: tuple, expert_pos: int, num_experts: int, slice_value: tp.Any) -> None:
        if key_tuple not in self.required_params or self.is_complete(key_tuple):
            return
        handle = self._expert_handles.get(key_tuple)
        if handle is None:
            abs_path, rel_path = self._ts_paths(key_tuple)
            global_shape = (int(num_experts), *(int(d) for d in slice_value.shape))
            ts_arr = self._open_store(abs_path, global_shape, slice_value.dtype, moe=True)
            self._pending_expert_entries[rel_path] = {
                "path": rel_path,
                "shape": list(global_shape),
                "dtype": str(jnp.dtype(slice_value.dtype)),
            }
            handle = (rel_path, ts_arr)
            self._expert_handles[key_tuple] = handle
        handle[1][expert_pos].write(slice_value).result()

    def finalize_expert_group(self, key_tuple: tuple) -> None:
        handle = self._expert_handles.pop(key_tuple, None)
        if handle is not None:
            rel_path, _ = handle
            self.array_index.append(self._pending_expert_entries.pop(rel_path))
            self.write_index()

    def finalize(self) -> int:
        self.write_index()
        return len(self.array_index)


class StreamingHFConverter:
    """Single-pass streaming HuggingFace -> EasyDeL weight converter parameterized by a :class:`WeightSink`.

    Unifies in-memory streaming loads (:class:`RamWeightSink`) and direct-to-disk sequential
    conversions (:class:`TensorStoreWeightSink`): shard resolution, quantization decoding,
    key normalization, ``reform_param`` fusion/splitting, and MoE expert stacking/slicing
    all run through one single-pass pipeline.
    """

    def __init__(
        self,
        *,
        model: tp.Any,
        ckpt_info: StreamingCheckpointInfo,
        hf_config: tp.Any,
        streaming_cache: str,
        streaming_tmp_dir: str | None,
        sink: WeightSink,
        clear_fn: tp.Callable[[], None],
        device: tp.Any | None = None,
        verbose: bool = False,
    ) -> None:
        from easydel.utils.parameters_transformation import HFCheckpointKeyMapper

        self.model = model
        self.ckpt_info = ckpt_info
        self.hf_config = hf_config
        self.streaming_cache = streaming_cache
        self.streaming_tmp_dir = streaming_tmp_dir
        self.sink = sink
        self.clear_fn = clear_fn
        self.device = device
        self.verbose = verbose
        self.fusion_counts: dict[str, int] = {}
        self._current_shard: tuple[str | None, tp.Callable | None] = (None, None)

        transformer = model.pure_transform_fn
        (
            self.embedding_layer_names,
            self.layernorm_names,
            self.moe_block_names,
            self.moe_names,
            self.moe_block_path,
            self.moe_path,
            self.reform_param,
            self.hf_flattened_wrappers,
            self._ckpt_key_normalizer,
        ) = _checkpoint_transformer_options(transformer)
        self.hf_model_type = transformer.keywords.get("hf_model_type") or getattr(hf_config, "model_type", None)
        self.hf_key_mapper = (
            HFCheckpointKeyMapper.for_config(hf_config, trust_remote_code=bool(getattr(hf_config, "auto_map", None)))
            if self._ckpt_key_normalizer is None
            else None
        )

    def _normalize_key(self, k: str) -> str | None:
        return _normalize_checkpoint_key(
            k,
            key_normalizer=self._ckpt_key_normalizer,
            hf_key_mapper=self.hf_key_mapper,
            hf_model_type=self.hf_model_type,
            hf_flattened_wrappers=self.hf_flattened_wrappers,
        )

    def _resolve_merge(self, k: str, nk: str):
        return _expert_merge_for_key(
            k,
            nk,
            hf_key_mapper=self.hf_key_mapper,
            hf_model_type=self.hf_model_type,
            key_normalizer=self._ckpt_key_normalizer,
        )

    @contextlib.contextmanager
    def _with_resolved_shard(self, fname: str):
        info = self.ckpt_info
        cached = info.ckpt_filename_to_path.get(fname)
        if cached is not None and os.path.isfile(cached):
            yield cached
            return
        if info.shard_stager is not None:
            with info.shard_stager.staged(fname) as staged_path:
                yield staged_path
            return
        if os.path.isdir(info.pretrained_model_name_or_path) or self.streaming_cache == "hf_cache":
            resolved = info.resolve_shard(fname, None)
            info.ckpt_filename_to_path[fname] = resolved
            yield resolved
            return
        if self.streaming_tmp_dir is not None:
            if os.path.isfile(self.streaming_tmp_dir):
                raise NotADirectoryError(f"torch_streaming_tmp_dir points to a file: {self.streaming_tmp_dir!r}")
            os.makedirs(self.streaming_tmp_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.streaming_tmp_dir) as tmpdir:
            yield info.resolve_shard(fname, tmpdir)

    def _fetch_scale(self, scale_key: str):
        fname = self.ckpt_info.ckpt_key_to_filename[scale_key]
        cur_fname, cur_getter = self._current_shard
        if fname == cur_fname and cur_getter is not None:
            return cur_getter(scale_key)
        with self._with_resolved_shard(fname) as path:
            with _open_shard(path, self.ckpt_info.ckpt_weight_format) as (_, getter):
                return getter(scale_key)

    def _read_source(self, key: str, getter, quant_decode):
        tensor = getter(key)
        if quant_decode is None:
            return tensor
        decoded = quant_decode(key, tensor, self._fetch_scale)
        return tensor if decoded is None else decoded

    @staticmethod
    def _clone_if_needed(tensor):
        return tensor.clone() if hasattr(tensor, "clone") else tensor.copy()

    def run(self) -> tp.Any:
        """Execute single-pass streaming conversion into ``self.sink`` and return ``sink.finalize()``."""
        import torch

        from easydel.utils.parameters_transformation import StateDictConverter, TensorConverter, fp32_pinned_dtype

        info = self.ckpt_info
        ckpt_key_to_filename = info.ckpt_key_to_filename
        if not ckpt_key_to_filename:
            filename = next(iter(info.ckpt_filename_to_path.keys()))
            with _open_shard(info.ckpt_filename_to_path[filename], info.ckpt_weight_format) as (keys, _):
                for k in keys:
                    ckpt_key_to_filename[k] = filename
            if info.ckpt_weight_format != "safetensors":
                self.clear_fn()

        quant_decode = _build_quant_decoder(self.hf_config, ckpt_key_to_filename)
        consumed_quant_keys = getattr(quant_decode, "consumed_keys", frozenset())
        normalized_to_original = {
            nk: k
            for k in ckpt_key_to_filename
            if k not in consumed_quant_keys and (nk := self._normalize_key(k)) is not None
        }

        moe_names_set = set(self.moe_names or [])
        expected_expert_name = self.moe_path[0].split(".")[-2] if self.moe_path else "experts"
        expert_prefix = f".{expected_expert_name}."
        reform_param = self.reform_param or {}

        # Non-expert direct reform_param fusions.
        raw_fusion_groups, fusion_rules = StateDictConverter.collect_reform_param_fusion_groups(
            normalized_to_original.keys(), self.reform_param
        )
        fusion_groups = {
            fused_key: tuple(normalized_to_original.get(src, src) for src in src_keys)
            for fused_key, src_keys in raw_fusion_groups.items()
            if self.sink.is_required(_str_key_to_tuple(fused_key))
        }
        fusion_source_to_targets: dict[str, list[str]] = {}
        for fused_key, src_keys in fusion_groups.items():
            for sk in src_keys:
                fusion_source_to_targets.setdefault(sk, []).append(fused_key)

        # Classify MoE per-expert keys (direct stacking, incremental per-expert fusions, or HF merges).
        merged_expert_rules = {
            rule["sources"][0]: (rule_key, rule)
            for rule_key, rule in reform_param.items()
            if "fuser" in rule and len(rule.get("sources", ())) == 1 and expert_prefix in rule["sources"][0]
        }
        by_name_targets = {
            rule_key.removesuffix("$")
            for rule_key, rule in reform_param.items()
            if "splits" in rule and expert_prefix in rule_key
        }
        if self.sink.incremental_experts:
            expert_fusion_sources: set[str] = set()
            hf_merge_targets = by_name_targets - set(normalized_to_original)
        else:
            expert_fusion_sources = {
                src.removesuffix(".weight")
                for rule in reform_param.values()
                if "sources" in rule
                for src in rule["sources"]
                if expert_prefix in src
            }
            hf_merge_targets = set(merged_expert_rules) | by_name_targets

        moe_groups: dict[str, dict[int, str]] = {}
        hf_merge_specs: dict[str, tp.Any] = {}
        for k in ckpt_key_to_filename:
            if k in consumed_quant_keys or k in fusion_source_to_targets:
                continue
            match = _match_moe_checkpoint_key(
                k,
                normalize_key=self._normalize_key,
                resolve_merge=self._resolve_merge,
                moe_block_path=self.moe_block_path,
                moe_names=moe_names_set,
                moe_path=self.moe_path,
                expert_fusion_sources=expert_fusion_sources,
                hf_merge_targets=hf_merge_targets,
            )
            if match is not None:
                target_path, expert_idx, spec = match
                if spec is not None:
                    hf_merge_specs[target_path.rsplit("#part", 1)[0]] = spec
                moe_groups.setdefault(target_path, {})[expert_idx] = k

        consolidated_moe_keys = {f"{target_path}.weight" for target_path in moe_groups}
        moe_key_to_slot: dict[str, tuple[str, int, int, bool]] = {}  # key -> (target_path, pos, total, is_incremental)
        moe_remaining: dict[str, int] = {}
        for target_path, expert_by_idx in moe_groups.items():
            is_inc = self.sink.incremental_experts and "#part" not in target_path
            target_tuple = _str_key_to_tuple(f"{target_path}.weight")
            if is_inc and self.sink.is_complete(target_tuple):
                continue
            indices = sorted(expert_by_idx)
            if not indices:
                continue
            moe_remaining[target_path] = len(indices)
            for pos, ei in enumerate(indices):
                moe_key_to_slot[expert_by_idx[ei]] = (target_path, pos, len(indices), is_inc)

        # Stacked fusions (RAM sink + by-name HF merges for both sinks).
        stacked_fusion_groups: dict[str, tuple[str, ...]] = {}
        stacked_fusion_rules: dict[str, dict[str, tp.Any]] = {}
        if not self.sink.incremental_experts:
            raw_stacked, stacked_fusion_rules = StateDictConverter.collect_reform_param_fusion_groups(
                set(normalized_to_original) | consolidated_moe_keys, self.reform_param
            )
            stacked_fusion_groups = {
                fk: sks
                for fk, sks in raw_stacked.items()
                if fk not in fusion_groups and all(k in consolidated_moe_keys for k in sks)
            }
        for merged_key, spec in hf_merge_specs.items():
            part_keys = tuple(f"{merged_key}#part{p}.weight" for p in range(len(spec.parts)))
            if merged_key in normalized_to_original or not all(k in consolidated_moe_keys for k in part_keys):
                continue
            if not self.sink.incremental_experts and merged_key in merged_expert_rules:
                rule_key, rule = merged_expert_rules[merged_key]
                target_key = rule_key.removesuffix("$")

                def _merge(torch_mod, *parts, _rule=rule, _dim=spec.concat_dim):
                    return StateDictConverter.fuse_reform_param_tensors(_rule, [torch_mod.cat(parts, dim=_dim)])
            else:
                target_key = merged_key

                def _merge(torch_mod, *parts, _dim=spec.concat_dim):
                    return parts[0] if len(parts) == 1 else torch_mod.cat(parts, dim=_dim)

            stacked_fusion_groups[target_key] = part_keys
            stacked_fusion_rules[target_key] = {"fuser": _merge}
        stacked_fusion_by_source = {sk: fk for fk, sks in stacked_fusion_groups.items() for sk in sks}

        # Incremental 1-expert-deep fused parts (TensorStore sink only).
        expert_part_rules: dict[str, tuple[dict[str, tp.Any], int, int | None]] = {}
        expert_part_key_to_group: dict[str, tuple[str, int, int]] = {}
        expert_part_pos: dict[str, dict[int, int]] = {}
        expert_part_remaining: dict[str, int] = {}
        if self.sink.incremental_experts:
            separate_parts: dict[str, tuple[str, int]] = {}
            merged_sources: dict[str, tuple[str, dict[str, tp.Any]]] = {}
            source_leaf_re = re.compile(rf"^(.*\.{re.escape(expected_expert_name)}\.)([^.]+)\.weight$")
            for rule_key, rule in reform_param.items():
                sources = tuple(rule.get("sources", ()))
                if "fuser" not in rule:
                    continue
                fused_key = rule_key.removesuffix("$")
                if not self.sink.is_required(_str_key_to_tuple(fused_key)):
                    continue
                leaves = [source_leaf_re.match(src) for src in sources]
                if len(sources) >= 2 and all(leaves) and len({m.group(1) for m in leaves}) == 1:
                    expert_part_rules[fused_key] = (rule, len(sources), None)
                    for part, match in enumerate(leaves):
                        separate_parts[match.group(1) + match.group(2)] = (fused_key, part)
                elif len(sources) == 1 and expert_prefix in sources[0] and sources[0] not in normalized_to_original:
                    merged_sources[sources[0]] = (fused_key, rule)
            if expert_part_rules or merged_sources:
                per_expert_re = re.compile(rf"^(.*\.{re.escape(expected_expert_name)}\.)(\d+)\.([^.]+)\.weight$")
                expert_part_indices: dict[str, set[int]] = {}
                for k in ckpt_key_to_filename:
                    if k in consumed_quant_keys or k in fusion_source_to_targets or k in moe_key_to_slot:
                        continue
                    nk = self._normalize_key(k)
                    match = per_expert_re.match(nk) if nk is not None else None
                    if match is None:
                        continue
                    hit = separate_parts.get(match.group(1) + match.group(3))
                    if hit is None:
                        merge = self._resolve_merge(k, nk)
                        if merge is None or merge[0] not in merged_sources or len(merge[2].parts) < 2:
                            continue
                        fused_key, rule = merged_sources[merge[0]]
                        expert_part_rules.setdefault(fused_key, (rule, len(merge[2].parts), merge[2].concat_dim))
                        hit = (fused_key, merge[3])
                    expert_idx = int(match.group(2))
                    expert_part_key_to_group[k] = (hit[0], expert_idx, hit[1])
                    expert_part_indices.setdefault(hit[0], set()).add(expert_idx)
                for fused_key, indices_set in expert_part_indices.items():
                    if not self.sink.is_complete(_str_key_to_tuple(fused_key)):
                        ordered = sorted(indices_set)
                        expert_part_pos[fused_key] = {ei: pos for pos, ei in enumerate(ordered)}
                        expert_part_remaining[fused_key] = len(ordered)

        fp32_patterns = tuple(getattr(self.model, "fp32_param_patterns", ()) or ())
        converter_config = {
            "embedding_layer_names": set(self.embedding_layer_names or []),
            "layernorm_names": set(self.layernorm_names or []),
            "moe_block_names": set(self.moe_block_names or []),
            "moe_names": set(self.moe_names or []),
            "lm_head_name": None,
            "uses_tie_word_embedding": getattr(self.hf_config, "tie_word_embeddings", False),
            "dtype": self.model.param_dtype,
            "consolidated_moe_keys": consolidated_moe_keys,
            "reform_param": self.reform_param,
            "fp32_param_patterns": fp32_patterns,
            "_host_shard_fns": self.sink.host_shard_fns,
        }

        fusion_pending: dict[str, dict[str, tp.Any]] = {}
        moe_stack_state: dict[str, tp.Any] = {}
        pending_stacked: dict[str, tp.Any] = {}
        expert_part_pending: dict[str, dict[int, dict[int, tp.Any]]] = {}

        def _process_tensor(key: str, tensor, *, pre_normalized: bool = False) -> None:
            normalized = key if pre_normalized else self._normalize_key(key)
            if normalized is None:
                return
            for key_tuple, jax_array in StateDictConverter.iter_process_tensor(normalized, tensor, converter_config):
                self.sink.write_tensor(key_tuple, jax_array)

        def _emit_stacked(stacked_key: str, stacked_tensor) -> None:
            fused_key = stacked_fusion_by_source.get(stacked_key)
            if fused_key is None:
                _process_tensor(stacked_key, stacked_tensor, pre_normalized=True)
                return
            pending_stacked[stacked_key] = stacked_tensor
            source_keys = stacked_fusion_groups[fused_key]
            if all(sk in pending_stacked for sk in source_keys):
                fused_tensor = StateDictConverter.fuse_reform_param_tensors(
                    stacked_fusion_rules[fused_key],
                    [pending_stacked.pop(sk) for sk in source_keys],
                )
                _process_tensor(fused_key, fused_tensor, pre_normalized=True)
                del fused_tensor

        def _source_is_complete(key: str) -> bool:
            if key in fusion_source_to_targets:
                return all(self.sink.is_complete(_str_key_to_tuple(t)) for t in fusion_source_to_targets[key])
            if key in expert_part_key_to_group:
                return expert_part_key_to_group[key][0] not in expert_part_remaining
            if key in moe_key_to_slot:
                target_path, _, _, is_inc = moe_key_to_slot[key]
                return is_inc and target_path not in moe_remaining
            nk = self._normalize_key(key)
            return nk is None or self.sink.is_complete(_str_key_to_tuple(nk))

        resumed_moe_keys = (
            {
                k
                for target_path, expert_by_idx in moe_groups.items()
                if target_path not in moe_remaining
                for k in expert_by_idx.values()
            }
            if self.sink.incremental_experts
            else set()
        )

        file_to_keys: dict[str, list[str]] = {}
        for k, fname in ckpt_key_to_filename.items():
            file_to_keys.setdefault(fname, []).append(k)
        all_files = sorted(set(file_to_keys) | set(info.ckpt_filename_to_path))

        def _handle_key(k: str, getter) -> None:
            if k in fusion_source_to_targets:
                tensor = self._read_source(k, getter, quant_decode)
                if tensor is _QUANT_CONSUMED:
                    return
                for fused_key in fusion_source_to_targets[k]:
                    source_keys = fusion_groups[fused_key]
                    pending = fusion_pending.setdefault(fused_key, {})
                    if all(sk == k or sk in pending for sk in source_keys):
                        inputs = [tensor if sk == k else pending.pop(sk) for sk in source_keys]
                        fusion_pending.pop(fused_key, None)
                        rule = fusion_rules[fused_key]
                        fused_tensor = StateDictConverter.fuse_reform_param_tensors(rule, inputs)
                        _process_tensor(fused_key, fused_tensor, pre_normalized=True)
                        label = str(rule.get("log_label", fused_key))
                        self.fusion_counts[label] = self.fusion_counts.get(label, 0) + 1
                        del inputs, fused_tensor
                    else:
                        pending[k] = self._clone_if_needed(tensor)
                return

            if k in expert_part_key_to_group:
                fused_key, idx, part = expert_part_key_to_group[k]
                if fused_key not in expert_part_remaining:
                    return
                tensor = self._read_source(k, getter, quant_decode)
                if tensor is _QUANT_CONSUMED:
                    return
                rule, num_parts, concat_dim = expert_part_rules[fused_key]
                slot = expert_part_pending.setdefault(fused_key, {}).setdefault(idx, {})
                if len(slot) + (0 if part in slot else 1) < num_parts:
                    slot[part] = self._clone_if_needed(tensor)
                    return
                slot[part] = tensor
                parts = [slot.pop(p)[None] for p in range(num_parts)]
                del expert_part_pending[fused_key][idx]
                if not expert_part_pending[fused_key]:
                    del expert_part_pending[fused_key]
                inputs = parts if concat_dim is None else [torch.cat(parts, dim=concat_dim)]
                fused = StateDictConverter.fuse_reform_param_tensors(rule, inputs)
                key_tuple = _str_key_to_tuple(fused_key)
                target_dt = fp32_pinned_dtype(key_tuple, self.model.param_dtype, fp32_patterns)
                expert_slice = TensorConverter.convert_pytorch_to_jnp(fused[0].contiguous(), target_dt)
                pos_map = expert_part_pos[fused_key]
                self.sink.write_expert_slice(key_tuple, pos_map[idx], len(pos_map), expert_slice)
                expert_part_remaining[fused_key] -= 1
                if expert_part_remaining[fused_key] <= 0:
                    del expert_part_remaining[fused_key]
                    self.sink.finalize_expert_group(key_tuple)
                    label = str(rule.get("log_label", fused_key))
                    self.fusion_counts[label] = self.fusion_counts.get(label, 0) + 1
                return

            if k in moe_key_to_slot:
                target_path, pos, total, is_inc = moe_key_to_slot[k]
                if target_path not in moe_remaining:
                    return
                tensor = self._read_source(k, getter, quant_decode)
                if tensor is _QUANT_CONSUMED:
                    return
                if is_inc:
                    key_tuple = _str_key_to_tuple(f"{target_path}.weight")
                    if self.sink.is_required(key_tuple):
                        target_dt = fp32_pinned_dtype(key_tuple, self.model.param_dtype, fp32_patterns)
                        expert_slice = TensorConverter.convert_pytorch_to_jnp(tensor.permute(1, 0), target_dt)
                        self.sink.write_expert_slice(key_tuple, pos, total, expert_slice)
                    moe_remaining[target_path] -= 1
                    if moe_remaining[target_path] <= 0:
                        del moe_remaining[target_path]
                        self.sink.finalize_expert_group(key_tuple)
                else:
                    buf = moe_stack_state.get(target_path)
                    if buf is None:
                        buf = torch.empty((total, *tensor.shape), dtype=tensor.dtype, device=tensor.device)
                        moe_stack_state[target_path] = buf
                    buf[pos] = tensor
                    moe_remaining[target_path] -= 1
                    if moe_remaining[target_path] <= 0:
                        del moe_remaining[target_path]
                        stacked = moe_stack_state.pop(target_path)
                        _emit_stacked(f"{target_path}.weight", stacked)
                        del stacked
                del tensor
                return

            nk = self._normalize_key(k)
            if nk is None:
                return
            tensor = self._read_source(k, getter, quant_decode)
            if tensor is _QUANT_CONSUMED:
                return
            _process_tensor(nk, tensor, pre_normalized=True)

        def _run_pass() -> None:
            for fname in all_files:
                keys = sorted(
                    k
                    for k in file_to_keys.get(fname, ())
                    if k not in consumed_quant_keys and k not in resumed_moe_keys and not _source_is_complete(k)
                )
                if not keys:
                    continue
                if self.verbose:
                    logger.info(f"Converting shard: {fname} ({len(keys)} tensors)")
                with self._with_resolved_shard(fname) as resolved_path:
                    with _open_shard(resolved_path, info.ckpt_weight_format) as (_, getter):
                        self._current_shard = (fname, getter)
                        try:
                            for k in keys:
                                _handle_key(k, getter)
                        finally:
                            self._current_shard = (None, None)
                self.clear_fn()

        ctx = jax.default_device(self.device) if self.device is not None else contextlib.nullcontext()
        with ctx:
            _run_pass()

        if fusion_pending:
            missing_desc = ", ".join(
                f"{fk} missing={sorted(set(fusion_groups[fk]) - set(got))}"
                for fk, got in sorted(fusion_pending.items())[:10]
            )
            raise RuntimeError(
                f"Some reform_param fusion groups were incomplete after processing all shards: {missing_desc}"
            )
        incomplete_moe = {k: v for k, v in moe_remaining.items() if v > 0}
        incomplete_moe.update({k: v for k, v in expert_part_remaining.items() if v > 0})
        if incomplete_moe or moe_stack_state:
            names = ", ".join(f"{k} missing={v}" for k, v in sorted(incomplete_moe.items())[:10])
            raise RuntimeError(f"Some MoE expert groups were incomplete after processing all shards: {names}")
        if pending_stacked:
            raise ValueError(f"Stacked expert tensors never completed their fusion group: {sorted(pending_stacked)}")
        return self.sink.finalize()


def _save_generation_config(generation_config: tp.Any, save_directory: ePathLike) -> None:
    """Persist ``generation_config`` to ``save_directory`` via EasyDeL ePath I/O."""
    if generation_config is None:
        return
    output_path = ePath(save_directory) / GENERATION_CONFIG_NAME
    try:
        if isinstance(generation_config, dict):
            output_path.write_text(json.dumps(generation_config, indent=2, sort_keys=True))
        elif hasattr(generation_config, "to_json_string"):
            output_path.write_text(generation_config.to_json_string(use_diff=False))
        elif hasattr(generation_config, "to_dict"):
            output_path.write_text(json.dumps(generation_config.to_dict(), indent=2, sort_keys=True))
        else:
            generation_config.save_pretrained(str(save_directory))
    except Exception:
        logger.warning(
            "Failed to save generation config at %s via EasyDeL writer; trying transformers save_pretrained.",
            output_path,
            exc_info=True,
        )
        generation_config.save_pretrained(str(save_directory))


def _load_generation_config(
    pretrained_model_name_or_path: str | os.PathLike,
    *,
    subfolder: str = "",
    trust_remote_code: bool | None = None,
    log_missing: bool = False,
    **hf_kwargs,
):
    """Load a ``GenerationConfig`` via ePath first (for GCS/local), falling back to transformers."""
    from transformers import GenerationConfig

    model_path = ePath(str(pretrained_model_name_or_path))
    normalized_subfolder = str(subfolder or "").strip("/")
    candidates = [model_path / normalized_subfolder / GENERATION_CONFIG_NAME] if normalized_subfolder else []
    candidates.append(model_path / GENERATION_CONFIG_NAME)

    for candidate in candidates:
        try:
            if not candidate.exists():
                continue
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return GenerationConfig.from_dict(payload)
            logger.warning("Invalid generation config payload at %s (expected JSON object).", candidate)
        except Exception:
            logger.warning(
                "Failed to load generation config from %s; falling back to transformers loader.",
                candidate,
                exc_info=True,
            )

    loader_kwargs = dict(hf_kwargs)
    if normalized_subfolder:
        loader_kwargs["subfolder"] = normalized_subfolder
    else:
        loader_kwargs.pop("subfolder", None)
    if trust_remote_code is not None:
        loader_kwargs["trust_remote_code"] = trust_remote_code
    try:
        return GenerationConfig.from_pretrained(str(pretrained_model_name_or_path), **loader_kwargs)
    except OSError:
        if log_missing:
            logger.warning(
                "generation_config.json not found for '%s'; falling back to model-config defaults.",
                pretrained_model_name_or_path,
            )
        return None


def _parse_torch_load_options(kwargs: dict[str, tp.Any]) -> TorchLoadOptions:
    """Pop ``torch_load_mode``/``torch_streaming_*`` kwargs into a :class:`TorchLoadOptions`."""
    torch_load_mode = str(kwargs.pop("torch_load_mode", "full")).lower()
    if torch_load_mode not in {"full", "streaming"}:
        warnings.warn(
            f"Unknown torch_load_mode={torch_load_mode!r}; falling back to 'streaming'. Expected: 'full'|'streaming'.",
            stacklevel=2,
        )
        torch_load_mode = "streaming"

    torch_streaming_cache = str(kwargs.pop("torch_streaming_cache", "hf_cache")).lower()
    torch_streaming_tmp_dir = kwargs.pop("torch_streaming_tmp_dir", None)
    if torch_load_mode == "streaming" and torch_streaming_cache not in {"hf_cache", "temp"}:
        warnings.warn(
            f"Unknown torch_streaming_cache={torch_streaming_cache!r}; falling back to 'hf_cache'. "
            "Expected: 'hf_cache'|'temp'.",
            stacklevel=2,
        )
        torch_streaming_cache = "hf_cache"

    return TorchLoadOptions(
        mode=torch_load_mode,
        streaming_cache=torch_streaming_cache,
        streaming_tmp_dir=torch_streaming_tmp_dir,
        hub_kwargs=_extract_hub_kwargs(kwargs),
    )


def _normalize_quantization_config(
    quantization_config: QuantizationConfig | dict[str, tp.Any] | None,
    *,
    strict: bool = True,
) -> QuantizationConfig | None:
    """Coerce a quantization config dict into a :class:`QuantizationConfig`."""
    if isinstance(quantization_config, dict):
        return QuantizationConfig.coerce(quantization_config, strict=strict)
    return quantization_config


def _strip_trailing_separators(path: str) -> str:
    """Drop trailing ``/`` and ``\\`` separators from ``path``."""
    return path.rstrip("/\\")


def _path_to_str(path: tp.Any) -> str:
    """Return the string form of a local path, ``os.PathLike``, or remote ``ePath``."""
    try:
        return os.fspath(path)
    except TypeError:
        return str(path)


def _stage_checkpoint_artifact(
    source: str,
    filename: str,
    staging_dir: str,
    *,
    subfolder: str,
    hub_kwargs: collections.abc.Mapping[str, tp.Any],
) -> str | None:
    """Return a local path for one small checkpoint file, or ``None`` if absent."""
    if _is_gcs_uri(source):
        try:
            return _copy_gcs_file(source, filename, staging_dir, subfolder=subfolder, use_cli=False)
        except FileNotFoundError:
            return None
    if os.path.isdir(source):
        return _find_local_file(source, filename, subfolder)
    try:
        return _hf_download_file(
            source,
            filename,
            subfolder=subfolder,
            revision=hub_kwargs.get("revision"),
            cache_dir=hub_kwargs.get("cache_dir"),
            force_download=bool(hub_kwargs.get("force_download", False)),
            proxies=hub_kwargs.get("proxies"),
            token=hub_kwargs.get("token"),
            local_files_only=bool(hub_kwargs.get("local_files_only", False)),
        )
    except huggingface_hub.errors.LocalEntryNotFoundError:
        if hub_kwargs.get("local_files_only") or huggingface_hub.constants.HF_HUB_OFFLINE:
            return None
        raise
    except (FileNotFoundError, huggingface_hub.errors.EntryNotFoundError):
        return None


def _copy_tokenizer_artifacts(
    source: str | os.PathLike,
    destination: str | os.PathLike,
    *,
    subfolder: str = "",
    hub_kwargs: collections.abc.Mapping[str, tp.Any] | None = None,
) -> list[str]:
    """Copy tokenizer, processor, and chat-template files present at ``source`` into ``destination``."""
    source_str = _path_to_str(source)
    destination_root = ePath(_path_to_str(destination))
    hub_kwargs = hub_kwargs or {}
    copied: list[str] = []
    with tempfile.TemporaryDirectory() as staging_dir:
        for filename in _TOKENIZER_ARTIFACT_NAMES:
            try:
                local_path = _stage_checkpoint_artifact(
                    source_str, filename, staging_dir, subfolder=subfolder, hub_kwargs=hub_kwargs
                )
            except Exception as exc:
                logger.warning(f"Not copying {filename}: reading it from {source_str!r} failed ({exc}).")
                continue
            if local_path is None:
                continue
            with open(local_path, "rb") as handle:
                payload = handle.read()
            try:
                (destination_root / filename).write_bytes(payload)
            except Exception as exc:
                logger.warning(f"Not copying {filename}: writing it to {destination_root} failed ({exc}).")
                continue
            copied.append(filename)
    return copied


def _save_converted_checkpoint(
    model: tp.Any,
    save_directory: str,
    *,
    source: str | os.PathLike,
    subfolder: str = "",
    hub_kwargs: collections.abc.Mapping[str, tp.Any] | None = None,
) -> None:
    """Save a freshly converted model as a native EasyDeL checkpoint and copy tokenizer artifacts."""
    logger.info(f"Saving the converted EasyDeL checkpoint to {save_directory}")
    model.save_pretrained(save_directory)
    if jax.process_index() != 0:
        return
    copied = _copy_tokenizer_artifacts(source, save_directory, subfolder=subfolder, hub_kwargs=hub_kwargs)
    logger.info(f"Copied {len(copied)} tokenizer/processor file(s) to {save_directory}: {', '.join(copied) or '-'}")


_COMMIT_MESSAGE_HINTS = (
    ("Model", "Upload model"),
    ("Config", "Upload config"),
    ("Tokenizer", "Upload tokenizer"),
    ("FeatureExtractor", "Upload feature extractor"),
    ("Processor", "Upload processor"),
)


class EasyBridgeMixin(PushToHubMixin):
    """Persistence, PyTorch/HF conversion, and Hub-publishing mixin for :class:`EasyDeLBaseModule`."""

    config: EasyDeLBaseConfig
    hf_torch_auto_loader: tp.Any | None = None
    config_class: type[EasyDeLBaseConfig] | None = None
    base_model_prefix: str | None = None
    _model_task: str | None = None
    _model_type: str | None = None

    def _model_card(self, name: str, repo_id: str) -> str:
        """Generate a README.md model card for this model."""
        from easydel import __version__

        attn_mechanism = getattr(self.config, "attn_mechanism", "vanilla")
        if not isinstance(attn_mechanism, str):
            attn_mechanism = getattr(attn_mechanism, "value", str(attn_mechanism).split(".")[-1].lower())
        return ReadmeGenerator().generate_readme(
            ModelInfo(
                name=name,
                type=self.__class__.__name__,
                repo_id=repo_id,
                model_type=self._model_type,
                model_task=self._model_task or "CausalLM",
                attn_mechanism=attn_mechanism,
                version=__version__,
            )
        )

    def _save_model_files(
        self,
        save_directory: ePathLike,
        float_dtype=None,
        *,
        step: int | None = None,
    ):
        """Save model configuration, weights, fused-TP marker, and optional generation config."""
        write_meta = not is_remote_path(save_directory) or jax.process_index() == 0
        if write_meta:
            save_directory.mkdir(parents=True, exist_ok=True)
            gen_cfg = self.generation_config if self.can_generate() and hasattr(self, "generation_config") else None
            _save_config_and_fused_marker(
                self.config,
                save_directory,
                architectures=[self.__class__.__name__],
                generation_config=gen_cfg,
                write_marker=False,
            )

        state_dict = spx.export(self)[1].raw()
        if write_meta:
            from easydel.layers.layouts import write_fused_layout_marker
            from easydel.layers.layouts._runtime import tensor_parallel_size as _fused_tp_size

            write_fused_layout_marker(save_directory, _fused_tp_size(self.config))

        cpu_device = _checkpoint_cpu_device()
        numpy_leaf_paths: list[str] = []

        def _normalize_leaf(path, x):
            if isinstance(x, np.ndarray | np.generic):
                numpy_leaf_paths.append(tree_path_to_string(path, sep="."))
                return _normalize_checkpoint_leaf_to_jax(x, cpu_device=cpu_device)
            return x

        state_dict = jax.tree_util.tree_map_with_path(_normalize_leaf, state_dict)
        if numpy_leaf_paths:
            preview = ", ".join(numpy_leaf_paths[:32])
            remainder = len(numpy_leaf_paths) - 32
            suffix = f" ... (+{remainder} more)" if remainder > 0 else ""
            logger.info(
                f"Normalizing {len(numpy_leaf_paths)} NumPy checkpoint leaves to CPU-backed JAX arrays before save: {preview}{suffix}"
            )

        checkpoint_options = {"step": int(step), "destination": "."} if step is not None else {}
        fp32_patterns = tuple(getattr(self, "fp32_param_patterns", ()) or ())
        if float_dtype is not None and fp32_patterns:
            from easydel.utils.parameters_transformation import fp32_pinned_dtype

            def _cast_unpinned(path, x):
                if not hasattr(x, "dtype") or not jnp.issubdtype(x.dtype, jnp.floating):
                    return x
                return x.astype(fp32_pinned_dtype(tree_path_to_string(path, sep="."), float_dtype, fp32_patterns))

            state_dict = jax.tree_util.tree_map_with_path(_cast_unpinned, state_dict)
            float_dtype = None

        output_model_file = Checkpointer(
            base_path=str(save_directory), save_interval=None, step_policies=[]
        ).save_pytree(
            tree=state_dict,
            prefix="model",
            mesh=self.mesh,
            dtype=float_dtype,
            **checkpoint_options,
        )
        logger.info(f"Model weights saved in {output_model_file}")

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        push_to_hub: bool = False,
        token: str | bool | None = None,
        float_dtype: jnp.dtype | None = None,
        step: int | None = None,
        upload_num_threads: int | None = None,
        versioned: bool = True,
        mismatch_allowed: bool = True,
        **kwargs,
    ):
        """Save model weights, configuration, README card, and optionally push to the HF Hub."""
        easy_directory = ePath(save_directory)
        if easy_directory.is_file():
            logger.error(f"Provided path ({easy_directory}) should be a directory, not a file")
            return
        repo_id = kwargs.pop("repo_id", easy_directory.name)
        if step is not None and versioned and easy_directory.name != f"run-{int(step)}":
            easy_directory = easy_directory / f"run-{int(step)}"
        if not mismatch_allowed:
            self.assert_parameters_materialized(context="saving checkpoint (mismatch_allowed=False)")

        commit_message: str | None = None
        files_timestamps: dict[str, float] = {}
        if push_to_hub:
            commit_message = kwargs.pop("commit_message", None)
            repo_id = self._create_repo(repo_id, **kwargs)
            files_timestamps = self._get_files_timestamps(easy_directory)

        self._save_model_files(save_directory=easy_directory, float_dtype=float_dtype, step=step)
        if not is_remote_path(easy_directory) or jax.process_index() == 0:
            readme_path = easy_directory / "README.md"
            if not readme_path.exists():
                readme_path.write_text(self._model_card(repo_id, repo_id))

        if push_to_hub and jax.process_index() == 0:
            self._upload_modified_files(
                str(easy_directory),
                repo_id,
                files_timestamps,
                commit_message=commit_message,
                token=token,
                upload_num_threads=upload_num_threads,
            )

    def push_to_hub(
        self,
        repo_id: str,
        use_temp_dir: bool | None = None,
        commit_message: str | None = None,
        private: bool | None = None,
        token: bool | str | None = None,
        create_pr: bool = False,
        float_dtype: jnp.dtype | None = None,
        verbose: bool = True,
        mismatch_allowed: bool = True,
        revision: str | None = None,
        commit_description: str | None = None,
        upload_num_threads: int | None = None,
    ) -> tp.Any:
        """Save and upload the model checkpoint to the Hugging Face Hub."""
        if not mismatch_allowed:
            self.assert_parameters_materialized(context="pushing checkpoint (mismatch_allowed=False)")
        working_dir = ePath(repo_id.split("/")[-1])
        if verbose:
            logger.info("Uploading model checkpoint to %s", repo_id)

        repo_id = create_repo(repo_id, private=private, token=token, exist_ok=True).repo_id
        if use_temp_dir is None:
            use_temp_dir = not working_dir.is_dir()

        with working_or_temp_dir(working_dir=str(working_dir), use_temp_dir=use_temp_dir) as work_dir:
            files_timestamps = self._get_files_timestamps(work_dir)
            self.save_pretrained(
                save_directory=work_dir,
                push_to_hub=False,
                token=token,
                float_dtype=float_dtype,
                verbose=verbose,
                mismatch_allowed=mismatch_allowed,
                repo_id=repo_id,
            )
            return self._upload_modified_files(
                str(work_dir),
                repo_id,
                files_timestamps,
                commit_message=commit_message,
                token=token,
                create_pr=create_pr,
                revision=revision,
                commit_description=commit_description,
                upload_num_threads=upload_num_threads,
            )

    @classmethod
    def can_generate(cls) -> bool:
        """Return whether this model supports sequence generation."""
        return True

    def _upload_modified_files(
        self,
        working_dir: str | os.PathLike,
        repo_id: str,
        files_timestamps: dict[str, float],
        commit_message: str | None = None,
        token: bool | str | None = None,
        create_pr: bool = False,
        revision: str | None = None,
        commit_description: str | None = None,
        upload_num_threads: int | None = None,
    ):
        """Commit all files under ``working_dir`` newer than ``files_timestamps`` to ``repo_id``."""
        if commit_message is None:
            cls_name = self.__class__.__name__
            commit_message = next(
                (msg for tag, msg in _COMMIT_MESSAGE_HINTS if tag in cls_name),
                f"Upload {cls_name}",
            )

        operations = []
        for root, dirs, files in os.walk(working_dir):
            if ".git" in dirs:
                dirs.remove(".git")
            for name in files:
                src = os.path.join(root, name)
                rel_posix = os.path.relpath(src, working_dir).replace(os.sep, "/")
                mtime = os.path.getmtime(src)
                last = files_timestamps.get(rel_posix)
                if last is None:
                    top_last = files_timestamps.get(rel_posix.split("/", 1)[0])
                    if top_last is not None and mtime <= top_last:
                        continue
                elif mtime <= last:
                    continue
                operations.append(CommitOperationAdd(path_or_fileobj=src, path_in_repo=rel_posix))

        if not operations:
            logger.info("No modified files found in %s; nothing to upload.", working_dir)
            return None

        upload_num_threads = self._resolve_upload_num_threads(
            upload_num_threads=upload_num_threads, operation_count=len(operations)
        )
        if revision is not None and not revision.startswith("refs/pr"):
            try:
                create_branch(repo_id=repo_id, branch=revision, token=token, exist_ok=True)
            except HfHubHTTPError as e:
                if not (e.response.status_code == 403 and create_pr):
                    raise

        logger.info(f"Uploading the files to {repo_id}")
        commit_kwargs = dict(
            repo_id=repo_id,
            operations=operations,
            commit_message=commit_message,
            commit_description=commit_description,
            token=token,
            create_pr=create_pr,
            revision=revision,
        )
        if upload_num_threads is not None:
            commit_kwargs["num_threads"] = upload_num_threads
        return create_commit(**commit_kwargs)

    @staticmethod
    def _resolve_upload_num_threads(upload_num_threads: int | None, operation_count: int) -> int:
        """Resolve Hub upload thread concurrency, capped at ``min(cpu_count, 16, operation_count)``."""
        if upload_num_threads is not None:
            return max(int(upload_num_threads), 1)
        cpu_count = int(os.cpu_count() or 1)
        auto_threads = max(1, min(cpu_count, 16, max(int(operation_count), 1)))
        logger.info(
            "Auto-selected upload_num_threads=%s (operations=%s, os.cpu_count()=%s).",
            auto_threads,
            int(operation_count),
            cpu_count,
        )
        return auto_threads

    @classmethod
    def _load_model_weights(
        cls,
        resolved_archive_file: str | None,
        model: EasyDeLBaseModule,
        param_dtype: jnp.dtype,
        mesh: MeshLike,
        shard_fns: dict[str, tp.Callable] | None,
        quantization_config: QuantizationConfig | None,
        apply_quantization: bool,
        verbose: bool,
        checkpoint_load_chunk_size: int | None = None,
        checkpoint_load_concurrent_gb: int = 128,
        checkpoint_load_tensorstore_io_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_copy_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_cache_gb: int | None = 128,
        checkpoint_load_tensorstore_assume_metadata: bool = True,
        checkpoint_load_tensorstore_metadata_workers: int = 256,
        checkpoint_load_progress: bool | None = None,
        mismatch_allowed: bool = True,
    ) -> EasyDeLBaseModule:
        """Load EasyDeL-native checkpoint weights into ``model`` with optional in-stream quantization."""
        if not resolved_archive_file:
            return model

        quantized_checkpoint = False
        modules_quantized_on_load = False
        kernel_map: dict[tuple, tuple[tuple, tuple, tuple]] = {}
        streamed_quant: dict[tuple, dict[str, tp.Any]] = {}
        quantization_config = _normalize_quantization_config(quantization_config)

        extraargs: dict[str, tp.Any] = {}
        itwas_tensorstore = False
        native_marker = next(
            (
                name
                for name in (TENSORSTORE_INDEX_NAME, "model_structure.json")
                if str(resolved_archive_file).endswith(name)
            ),
            None,
        )
        if native_marker is not None:
            resolved_archive_file = _strip_trailing_separators(str(resolved_archive_file)[: -len(native_marker)])
            itwas_tensorstore = True
            extraargs.update(
                chunk_size=checkpoint_load_chunk_size,
                concurrent_gb=checkpoint_load_concurrent_gb,
                tensorstore_io_concurrency=checkpoint_load_tensorstore_io_concurrency,
                tensorstore_copy_concurrency=checkpoint_load_tensorstore_copy_concurrency,
                tensorstore_cache_gb=checkpoint_load_tensorstore_cache_gb,
                tensorstore_assume_metadata=checkpoint_load_tensorstore_assume_metadata,
                tensorstore_metadata_workers=checkpoint_load_tensorstore_metadata_workers,
                show_progress=verbose if checkpoint_load_progress is None else checkpoint_load_progress,
            )

        quantizer_for_modules = None
        if itwas_tensorstore and apply_quantization:
            quantization_config = _resolve_quantization_config(
                quantization_config, model.config, reason="apply_quantization was requested"
            )
            from easydel.layers.quantization._quants import EasyQuantizer

            quantizer_for_modules = EasyQuantizer(quantization_config=quantization_config)
            pattern_str = quantizer_for_modules.resolve_pattern(model)
            pattern = re.compile(pattern_str) if pattern_str else None
            unsupported: dict[str, int] = {}
            for path, module in iter_module_search(model, spx.Module):
                if not callable(getattr(module, "to_quantized", None)):
                    continue
                if pattern is not None and not pattern.search(".".join(map(str, path))):
                    continue
                supported_fn = getattr(module, "quantization_supported", None)
                if callable(supported_fn) and not supported_fn(quantization_config):
                    unsupported[type(module).__name__] = unsupported.get(type(module).__name__, 0) + 1
                    continue
                path = tuple(int(p) if isinstance(p, str) and p.isdigit() else p for p in path)
                kernel_map[(*path, "weight")] = (
                    (*path, "quant_kernel"),
                    (*path, "quant_scales"),
                    (*path, "quant_biases"),
                )
            logger.info(
                f"apply_quantization: {len(kernel_map)} layer(s) selected for "
                f"{quantization_config.dtype} (bits={quantization_config.bits})."
            )
            if kernel_map and extraargs.get("chunk_size") is None:
                extraargs["chunk_size"] = _QUANTIZED_LOAD_CHUNK_SIZE
                logger.info(
                    f"Loading in chunks of {_QUANTIZED_LOAD_CHUNK_SIZE} arrays so weights are quantized as they "
                    "stream in (pass checkpoint_load_chunk_size to override)."
                )
            if unsupported:
                detail = ", ".join(f"{n}x{c}" for c, n in sorted(unsupported.items()))
                logger.warning(
                    f"{sum(unsupported.values())} layer(s) do not support "
                    f"{quantization_config.dtype} (bits={quantization_config.bits}) and keep DENSE weights: {detail}. "
                    f"{len(kernel_map)} layer(s) will be quantized."
                )

        fused_defer_paths: set[tuple] = set()
        if kernel_map:
            try:
                from easydel.layers.layouts import fused_layout_param_specs, read_fused_checkpoint_tp
                from easydel.layers.layouts._runtime import tensor_parallel_size as _fq_tp_size

                cfg = getattr(model, "config", None)
                live_tp = int(_fq_tp_size(cfg))
                saved_tp = read_fused_checkpoint_tp(resolved_archive_file, cfg)
                saved_tp = 1 if saved_tp is None else int(saved_tp)
                if saved_tp != live_tp:
                    registry = getattr(model, "fused_params", None) or dict(fused_layout_param_specs(model))
                    for fq_path in registry:
                        fused_defer_paths.add(
                            tuple(int(seg) if seg.isdigit() else seg for seg in str(fq_path).split(".") if seg)
                        )
                    if fused_defer_paths:
                        logger.info(
                            f"Deferring in-stream quantization for {len(fused_defer_paths)} fused projection(s): "
                            f"they must be re-interleaved from tp={saved_tp} to tp={live_tp} first."
                        )
            except Exception as exc:  # pragma: no cover
                logger.warning(f"Could not determine fused-projection re-interleave state ({exc}).")

        def _canonical_kernel_path(p) -> tuple | None:
            if not kernel_map:
                return None
            key = tuple(p.split(".")) if isinstance(p, str) else tuple(p)
            key = tuple(int(k) if isinstance(k, str) and k.isdigit() else k for k in key)
            for candidate in (
                key,
                key[1:] if len(key) > 1 else (),
                key[2:] if len(key) > 2 and key[:2] in (("model", "parameters"), ("model", "params")) else (),
            ):
                if candidate in kernel_map:
                    return candidate
            return None

        def _quantize_kernel(kernel_value) -> dict[str, tp.Any]:
            from easydel.layers.linears._linear_quantized import _effective_ejkernel_group_size
            from easydel.layers.quantization._configs import resolve_ejkernel_quant_params

            mode, group_size, bits, needs_biases = resolve_ejkernel_quant_params(quantization_config)
            if mode == "channelwise":
                from easydel.layers.linears._linear_quantized import (
                    channelwise_quantize_array,
                    should_pack_int4_companion,
                )

                qk, qs, qb = channelwise_quantize_array(
                    jnp.asarray(kernel_value),
                    bits,
                    expert_chunk=getattr(getattr(model, "config", None), "quantize_expert_chunk", None),
                )
                out = {"kernel": qk, "scales": qs, "biases": qb}
                if bits == 4 and qk.ndim == 2 and should_pack_int4_companion(*qk.shape):
                    from ejkernel.modules import pack_int4_adjacent

                    out["packed"] = pack_int4_adjacent(qk)
                return out

            from ejkernel.callib import ejit  # pyright: ignore[reportMissingTypeStubs]
            from ejkernel.quantization import prepack_quantized_weights  # pyright: ignore[reportMissingTypeStubs]

            prepack = ejit(prepack_quantized_weights, static_argnames=["group_size", "bits", "mode", "transpose"])
            group_size = _effective_ejkernel_group_size(mode, group_size, tuple(kernel_value.shape))
            packed = prepack(kernel_value, group_size=group_size, bits=bits, mode=mode, transpose=False)
            if needs_biases:
                qk, qs, qb = packed
            else:
                qk, qs = packed
                qb = None
            return {"kernel": qk, "scales": qs, "biases": qb}

        def callback(x, p):
            if shard_fns is not None:
                callable_fn = shard_fns.get(tuple(p.split(".")) if isinstance(p, str) else p)
                if callable_fn is not None:
                    x = callable_fn(x)
            lookup = _canonical_kernel_path(p)
            if (
                lookup is None
                or lookup in streamed_quant
                or (fused_defer_paths and tuple(lookup[:-1]) in fused_defer_paths)
            ):
                return x
            try:
                pieces = _quantize_kernel(x)
            except Exception as exc:
                logger.warning(f"in-stream quantization failed for {lookup} ({exc}); deferring to post-load pass.")
                return x
            streamed_quant[lookup] = pieces
            return pieces["kernel"]

        extraargs["callback"] = callback
        resolve_shardings = getattr(model, "resolve_shardings_regex", None)
        sharding_rules = resolve_shardings() if callable(resolve_shardings) else None
        load_pytree_params = inspect.signature(Checkpointer.load_pytree).parameters
        load_pytree_extraargs = {k: v for k, v in extraargs.items() if k in load_pytree_params}

        from easydel.utils.parameters_transformation import StateDictConverter, fp32_pinned_dtype

        fp32_patterns = tuple(getattr(model, "fp32_param_patterns", ()) or ())
        load_dtype = (lambda key: fp32_pinned_dtype(key, param_dtype, fp32_patterns)) if fp32_patterns else param_dtype

        with _phase_timer("  load: Checkpointer.load_pytree"):
            state, _ = Checkpointer(
                base_path=str(resolved_archive_file), save_interval=None, step_policies=[]
            ).load_pytree(
                mesh=mesh,
                dtype=load_dtype,
                sharding_rules=sharding_rules,
                prefix="model",
                discover_latest=False,
                load_treedef=False,
                can_skip_structure=True,
                **load_pytree_extraargs,
            )

        rule_sharding_for = _build_sharding_rule_matcher(sharding_rules)

        with _phase_timer("  load: flatten + legacy rename + lora rebuild"):
            if isinstance(state, spx.State):
                state = state.raw()
            if (
                isinstance(state, dict)
                and state
                and isinstance(next(iter(state.keys())), str)
                and not any(isinstance(v, dict) for v in state.values())
            ):
                state = {tuple(k.split(".")): v for k, v in state.items()}
            if any(isinstance(v, dict) for v in state.values()):
                state = flatten_dict(state)
            state = string_key_to_int(state)

            declared_leaf_keys: set[tuple[tp.Any, ...]] = set()
            declared_leaf_shapes: dict[tuple[tp.Any, ...], tuple] = {}
            try:
                for c, d in spx.export(model)[1].raw().items():
                    for path, value in flatten_dict(d).items():
                        declared_leaf_keys.update((tuple(path), (c, *path)))
                        if hasattr(value, "shape"):
                            declared_leaf_shapes[tuple(path)] = value.shape
                            declared_leaf_shapes[(c, *path)] = value.shape
            except Exception as exc:
                logger.debug(f"Could not enumerate model leaves for legacy-rename guard ({exc}).")
            state = _rename_legacy_checkpoint_leaves(state, known_keys=declared_leaf_keys)

            rng_state_keys = [
                k for k in state if isinstance(k, tuple) and any(str(part) in ("rng", "rngs") for part in k)
            ]
            for k in rng_state_keys:
                del state[k]
            if rng_state_keys:
                logger.info(
                    "Skipping %d saved RNG-state leaf(s) during load; using freshly-seeded uint32 rngs instead.",
                    len(rng_state_keys),
                )

            remap_keys = getattr(model, "_remap_legacy_native_keys", None)
            remapped_native_keys = False
            if callable(remap_keys):
                expected_pre = {
                    (c, *pt): lf for c, d in spx.export(model)[1].raw().items() for pt, lf in flatten_dict(d).items()
                }
                state = _adapt_legacy_checkpoint_collections(state, set(expected_pre))
                before_keys = set(state)
                state = remap_keys(state, expected_pre)
                remapped_native_keys = set(state) != before_keys
                if remapped_native_keys:
                    logger.info(
                        "Pre-remapped %d nested native checkpoint leaf/leaves before fused-layout re-interleaving.",
                        len(set(state) - before_keys),
                    )

            from easydel.layers.layouts import (
                fused_layout_param_specs,
                read_fused_checkpoint_tp,
                retp_fused_state,
                stamp_fused_tp_config,
            )
            from easydel.layers.layouts._canonical import reconcile_linear_attention_native_layout
            from easydel.layers.layouts._runtime import tensor_parallel_size as _cf_tp_size

            cf_saved_tp = read_fused_checkpoint_tp(resolved_archive_file, getattr(model, "config", None))
            cf_live_tp = _cf_tp_size(getattr(model, "config", None))
            if cf_saved_tp is None and (getattr(model, "fused_params", None) or fused_layout_param_specs(model)):
                cf_saved_tp = 1
                if cf_live_tp > 1:
                    logger.warning(
                        "Native checkpoint has no recorded fused-param tp; assuming canonical tp=1 "
                        f"and re-interleaving fused projections for tp={cf_live_tp}. If this "
                        "checkpoint was actually saved under a different tensor-parallel size, "
                        "stamp its real `fused_param_tp` into the checkpoint's config.json "
                        "(metadata only, no weight rewrite)."
                    )
            native_unfused_count = reconcile_linear_attention_native_layout(
                resolved_archive_file, model, state, saved_tp=cf_saved_tp
            )
            if cf_saved_tp is not None:
                state = retp_fused_state(model, state, saved_tp=cf_saved_tp, target_tp=cf_live_tp)
                if hasattr(model, "config"):
                    stamp_fused_tp_config(model.config, cf_live_tp)

            model = _rebuild_lora_modules_from_checkpoint(model=model, flat_state=state)
            pure_transform_fn = getattr(model, "pure_transform_fn", None)
            native_fused_counts = StateDictConverter.apply_native_reform_param_fusions(
                state, getattr(pure_transform_fn, "keywords", {}).get("reform_param")
            )
            for label, count in native_fused_counts.items():
                logger.info("Fused %d native checkpoint %s into runtime merged weights.", count, label)

            if native_fused_counts or native_unfused_count or cf_saved_tp is not None or remapped_native_keys:
                replaced = 0
                for key, leaf in list(state.items()):
                    if not hasattr(leaf, "sharding") or getattr(leaf.sharding, "memory_kind", None) == "pinned_host":
                        continue
                    target = rule_sharding_for(key)
                    if target is None or leaf.sharding == target:
                        continue
                    if (
                        not mismatch_allowed
                        and key in declared_leaf_shapes
                        and _canonical_kernel_path(key) not in streamed_quant
                        and leaf.shape != declared_leaf_shapes[key]
                    ):
                        raise ValueError(
                            f"Checkpoint is incompatible (mismatch_allowed=False): "
                            f"{'.'.join(map(str, key))} has shape {leaf.shape}, expected {declared_leaf_shapes[key]}"
                        )
                    state[key] = jax.device_put(leaf, target)
                    replaced += 1
                if replaced:
                    logger.info(
                        "Re-placed %d post-load synthesized leaves onto their live variable shardings.", replaced
                    )

        has_quantized_keys = any(isinstance(k, tuple) and k and str(k[-1]).startswith("quant_") for k in state)
        if has_quantized_keys:
            quantized_checkpoint = True
            quantization_config = _resolve_quantization_config(
                quantization_config, model.config, reason="Quantized checkpoint detected"
            )
            model = model.quantize(
                quantization_config=quantization_config, apply_quantization=True, verbose=verbose, raise_error=False
            )
        elif itwas_tensorstore and not apply_quantization and quantization_config is not None:
            logger.warning(
                "quantization_config was provided but apply_quantization=False; weights stay "
                "unquantized on this native-checkpoint load. Pass apply_quantization=True to quantize at load."
            )
        elif itwas_tensorstore and apply_quantization:
            quantization_config = _resolve_quantization_config(
                quantization_config, model.config, reason="apply_quantization was requested"
            )
            if kernel_map:
                if quantizer_for_modules is None:
                    from easydel.layers.quantization._quants import EasyQuantizer

                    quantizer_for_modules = EasyQuantizer(quantization_config=quantization_config)
                model = quantizer_for_modules.apply_quantization(model, verbose=verbose)
                modules_quantized_on_load = True
                prefix_by_suffix: dict[tuple, tuple] = {}
                for sk in state:
                    if isinstance(sk, tuple) and len(sk) > 1:
                        prefix_by_suffix.setdefault(sk[1:], sk[:1])
                quantized_on_load_count = 0
                for kernel_key, (qk_key, qs_key, qb_key) in kernel_map.items():
                    prefix: tuple = ()
                    source_key = kernel_key
                    if source_key not in state:
                        found = prefix_by_suffix.get(kernel_key)
                        if found is None:
                            continue
                        prefix = tuple(found)
                        source_key = (*prefix, *kernel_key)
                    kernel_value = state.pop(source_key)
                    pieces = streamed_quant.pop(kernel_key, None) or _quantize_kernel(kernel_value)
                    qk = pieces["kernel"]
                    state[(*prefix, *qk_key)] = qk
                    state[(*prefix, *qs_key)] = pieces["scales"]
                    state[(*prefix, *qb_key)] = pieces["biases"]
                    if "packed" in pieces:
                        state[(*prefix, *qk_key[:-1], "quant_kernel_packed")] = pieces["packed"]
                    quantized_on_load_count += 1
                    if hasattr(qk, "block_until_ready"):
                        qk.block_until_ready()
                    del kernel_value
                if quantized_on_load_count == 0:
                    logger.warning(
                        "apply_quantization was requested and %d modules were converted, but no "
                        "matching checkpoint kernels were found to prepack; the load will fail "
                        "with abstract quantized leaves.",
                        len(kernel_map),
                    )
                else:
                    logger.info(
                        "Quantized %d/%d checkpoint kernels on load (%s).",
                        quantized_on_load_count,
                        len(kernel_map),
                        quantization_config.dtype,
                    )

        with _phase_timer("  load: build required_params (spx.export)"):
            required_param_leaves = {
                (c, *pt): leaf for c, d in spx.export(model)[1].raw().items() for pt, leaf in flatten_dict(d).items()
            }
            required_params = set(required_param_leaves)

        with _phase_timer("  load: adapt legacy collections + drop unexpected"):
            state = _adapt_legacy_checkpoint_collections(state, required_params)
            pre_upgrade_keys = set(state)
            upgrade_legacy = getattr(model, "_upgrade_legacy_native_state", None)
            if callable(upgrade_legacy):
                state = upgrade_legacy(state, required_param_leaves)
            upgraded_keys = {
                k for k in set(state) - pre_upgrade_keys if isinstance(state.get(k), np.ndarray | np.generic | jax.Array)
            }
            if upgraded_keys and mesh is not None:
                replicated = jax.sharding.NamedSharding(getattr(mesh, "jax_mesh", mesh), jax.sharding.PartitionSpec())
                for ukey in upgraded_keys:
                    raw_val = state[ukey]
                    target_dt = fp32_pinned_dtype(ukey, param_dtype, fp32_patterns)
                    target_sh = rule_sharding_for(ukey) or replicated
                    if isinstance(raw_val, jax.Array):
                        arr = (
                            raw_val.astype(target_dt)
                            if (jnp.issubdtype(raw_val.dtype, jnp.inexact) and raw_val.dtype != target_dt)
                            else raw_val
                        )
                        if getattr(arr, "sharding", None) != target_sh:
                            arr = jax.jit(lambda x: x, out_shardings=target_sh)(arr)
                        state[ukey] = arr
                    else:
                        uval = np.asarray(raw_val)
                        cast_dt = (
                            np.dtype(target_dt)
                            if jnp.issubdtype(jnp.dtype(uval.dtype), jnp.inexact) and jnp.dtype(uval.dtype) != target_dt
                            else None
                        )
                        state[ukey] = jax.make_array_from_callback(
                            uval.shape,
                            target_sh,
                            (lambda idx, _a=uval, _dt=cast_dt: np.asarray(_a[idx], dtype=_dt))
                            if cast_dt is not None
                            else (lambda idx, _a=uval: _a[idx]),
                        )

            lm_head_names = tuple(dict.fromkeys(("lm_head", str(getattr(model, "_lm_head_name", "lm_head")))))
            state = _materialize_tied_lm_head_from_embeddings(
                state,
                required_param_leaves,
                tie_word_embeddings=_is_tie_word_embeddings(getattr(model, "config", None)),
                lm_head_names=lm_head_names,
            )
            unexpected_keys = set(state) - required_params
            if unexpected_keys and not mismatch_allowed:
                preview = ", ".join(sorted(".".join(map(str, k)) for k in list(unexpected_keys)[:8]))
                more = f", ... +{len(unexpected_keys) - 8} more" if len(unexpected_keys) > 8 else ""
                raise ValueError(
                    f"Checkpoint {resolved_archive_file} has {len(unexpected_keys)} leaf/leaves the model does "
                    f"not declare (mismatch_allowed=False): {preview}{more}"
                )
            if not mismatch_allowed:
                missing = {
                    k
                    for k in required_params - state.keys()
                    if k and k[0] == "parameters" and hasattr(required_param_leaves[k], "shape")
                }
                mismatched = {
                    k
                    for k in required_params & state.keys()
                    if hasattr(required_param_leaves[k], "shape")
                    and getattr(state[k], "shape", None) != required_param_leaves[k].shape
                }
                if missing or mismatched:
                    details = ", ".join(sorted(".".join(map(str, k)) for k in missing | mismatched)[:8])
                    raise ValueError(
                        f"Checkpoint {resolved_archive_file} is incompatible (mismatch_allowed=False): "
                        f"{len(missing)} missing and {len(mismatched)} shape-mismatched leaves: {details}"
                    )
            for unexpected_key in unexpected_keys:
                del state[unexpected_key]

        cpu_device = _checkpoint_cpu_device()

        def _convert(x, target_dtype=param_dtype):
            x = _normalize_checkpoint_leaf_to_jax(x, cpu_device=cpu_device)
            dtype_ = getattr(x, "dtype", None)
            if (
                hasattr(x, "astype")
                and dtype_ is not None
                and jnp.issubdtype(dtype_, jnp.inexact)
                and dtype_ != target_dtype
            ):
                return x.astype(target_dtype)
            return x

        with _phase_timer("  load: dtype-cast leaves"):
            if isinstance(state, dict):
                for k in list(state.keys()):
                    v = state[k]
                    new_v = (
                        v
                        if (isinstance(k, tuple) and k and str(k[-1]) == "quant_kernel")
                        else _convert(v, fp32_pinned_dtype(k, param_dtype, fp32_patterns))
                    )
                    state[k] = new_v
                    if new_v is not v and hasattr(new_v, "block_until_ready"):
                        new_v.block_until_ready()
                    del v
            else:
                state = jax.tree_util.tree_map(_convert, state)

        with _phase_timer("  load: merge_model_and_tree"):
            model = merge_model_and_tree(
                model=model, tree=unflatten_dict(state), silence=quantized_checkpoint or modules_quantized_on_load
            )
        with _phase_timer("  load: assert_parameters_materialized"):
            model.assert_parameters_materialized(
                selector="parameters", context=f"loading weights from {resolved_archive_file}"
            )
        return model.materialize_meta_state()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike | None,
        sharding_axis_dims: collections.abc.Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        sharding_axis_names: collections.abc.Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        config_kwargs: dict[str, tp.Any] | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = "jax",
        shard_fns: dict[str, tp.Callable] | None = None,
        auto_shard_model: bool = True,
        verbose: bool = True,
        mismatch_allowed: bool = True,
        checkpoint_load_chunk_size: int | None = None,
        checkpoint_load_concurrent_gb: int = 128,
        checkpoint_load_tensorstore_io_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_copy_concurrency: int | None = 1024,
        checkpoint_load_tensorstore_cache_gb: int | None = 128,
        checkpoint_load_tensorstore_assume_metadata: bool = True,
        checkpoint_load_tensorstore_metadata_workers: int = 256,
        checkpoint_load_progress: bool | None = None,
        *model_args,
        config: EasyDeLBaseConfig | str | os.PathLike | None = None,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        quantization_config: QuantizationConfig | None = None,
        apply_quantization: bool = False,
        **kwargs,
    ):
        """Load an EasyDeL model from a local, remote, or Hub native checkpoint."""
        from huggingface_hub import HfApi
        from transformers import GenerationConfig

        try:
            from transformers.utils import is_offline_mode as _is_offline_mode
        except ImportError:
            from transformers.utils.hub import is_offline_mode as _is_offline_mode

        from easydel.modules.auto.auto_configuration import (
            AutoEasyDeLConfig,
            AutoShardAndGatherFunctions,
            get_modules_by_type,
        )

        caller_partition_axis = partition_axis
        if partition_axis is None:
            partition_axis = PartitionAxis()
        if precision is None:
            precision = jax.lax.Precision("fastest")

        api = HfApi(token=token)
        proxies = kwargs.pop("proxies", None)
        trust_remote_code = kwargs.pop("trust_remote_code", None)
        from_pipeline = kwargs.pop("_from_pipeline", None)
        from_auto_class = kwargs.pop("_from_auto", False)
        subfolder = kwargs.pop("subfolder", "")
        commit_hash = kwargs.pop("_commit_hash", None)
        snapshot_max_workers = kwargs.pop("max_workers", None)
        snapshot_max_workers = (
            max(1, min(int(os.cpu_count() or 1), 16))
            if snapshot_max_workers is None
            else max(int(snapshot_max_workers), 1)
        )
        kwargs.pop("adapter_kwargs", None)

        if trust_remote_code is True:
            logger.warning(
                "The argument `trust_remote_code` is to be used with Auto classes. It has no effect here and is ignored."
            )
        if _is_offline_mode() and not local_files_only:
            logger.info("Offline mode: forcing local_files_only=True")
            local_files_only = True

        if pretrained_model_name_or_path is not None:
            checkpoint_root = ePath(pretrained_model_name_or_path) / subfolder
            if checkpoint_root.is_dir() and not any((checkpoint_root / name).is_file() for name in CANDIDATE_FILENAMES):
                latest = find_latest_checkpoint(str(checkpoint_root))
                if latest is not None:
                    pretrained_model_name_or_path = str(latest)
                    subfolder = ""

        config_path = config if config is not None else pretrained_model_name_or_path
        config_loading_kwargs = dict(
            subfolder=subfolder,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            proxies=proxies,
        )

        timings: dict[str, float] = {}
        total_start = time.perf_counter()

        with _phase_timer("AutoEasyDeLConfig.from_pretrained", accumulator=timings):
            config = AutoEasyDeLConfig.from_pretrained(
                config_path,
                sharding_axis_dims=sharding_axis_dims,
                sharding_dcn_axis_dims=sharding_dcn_axis_dims,
                sharding_axis_names=sharding_axis_names,
                partition_axis=partition_axis,
                from_torch=False,
                backend=backend,
                platform=platform,
                model_task=cls._model_task,
                **config_loading_kwargs,
            )
            for credential_name in ("token", "use_auth_token", "proxies"):
                config.__dict__.pop(credential_name, None)
            try:
                metadata_root = ePath(config_path)
                metadata_path = config_path
                if metadata_root.is_dir():
                    metadata_path = metadata_root / subfolder / CONFIG_NAME
                elif not metadata_root.is_file() and not is_remote_url(str(config_path)):
                    metadata_path = api.hf_hub_download(
                        repo_id=str(config_path),
                        filename=CONFIG_NAME,
                        **{
                            **config_loading_kwargs,
                            "revision": commit_hash or getattr(config, "_commit_hash", None) or revision,
                        },
                    )
                _apply_legacy_native_config_defaults(config, str(metadata_path))
            except Exception as exc:
                logger.debug("Could not read selected config for legacy defaults (%s).", exc)

        _apply_basic_model_config(
            config,
            sharding_axis_dims=sharding_axis_dims,
            sharding_dcn_axis_dims=sharding_dcn_axis_dims,
            sharding_axis_names=sharding_axis_names,
            partition_axis=caller_partition_axis,
            backend=backend,
            platform=platform,
            config_kwargs=config_kwargs,
        )
        quantization_config = (
            _normalize_quantization_config(getattr(config, "quantization_config", None), strict=False)
            if quantization_config is None
            else _normalize_quantization_config(quantization_config)
        )
        if commit_hash is None:
            commit_hash = getattr(config, "_commit_hash", None)

        resolved_archive_file = None
        archive_file: ePath | None = None  # pyright: ignore[reportInvalidTypeForm]
        filename: str | None = None
        with _phase_timer("resolve+download checkpoint files", accumulator=timings):
            if pretrained_model_name_or_path:
                pretrained_model_name_or_path = str(pretrained_model_name_or_path)
                is_local = ePath(pretrained_model_name_or_path).is_dir()

                def _pick_first_existing(dir_path):
                    for cand in CANDIDATE_FILENAMES:
                        p = dir_path / cand
                        if p.is_file():
                            return p, cand
                    return None, None

                if is_local:
                    root = ePath(pretrained_model_name_or_path) / subfolder
                    archive_file, _ = _pick_first_existing(root)
                    if not archive_file:
                        latest = find_latest_checkpoint(str(root))
                        if latest is not None:
                            archive_file, _ = _pick_first_existing(ePath(latest))
                    if not archive_file:
                        raise FileNotFoundError(
                            f"No model weights found in '{root}'. Tried: {', '.join(CANDIDATE_FILENAMES)} "
                            "we also tried to find latest checkpoint but there was nothing ;/"
                        )
                else:
                    alt_root = ePath(subfolder) / pretrained_model_name_or_path
                    if alt_root.is_dir():
                        archive_file, _ = _pick_first_existing(alt_root)
                        is_local = archive_file is not None
                    if not is_local:
                        if is_remote_url(pretrained_model_name_or_path):
                            filename = pretrained_model_name_or_path
                            resolved_archive_file = _download_url(pretrained_model_name_or_path)
                        else:
                            for cand in CANDIDATE_FILENAMES:
                                try:
                                    resolved_archive_file = api.hf_hub_download(
                                        repo_id=pretrained_model_name_or_path,
                                        filename=cand,
                                        **config_loading_kwargs,
                                    )
                                    filename = cand
                                    break
                                except (FileNotFoundError, huggingface_hub.errors.EntryNotFoundError):
                                    continue
                            if resolved_archive_file is None:
                                raise OSError(
                                    f"Can't load the model for '{pretrained_model_name_or_path}'. "
                                    f"Tried to download one of: {', '.join(CANDIDATE_FILENAMES)}. "
                                    "If you're loading from https://huggingface.co/models, make sure the repo exists and "
                                    "contains one of the expected files, or provide a local directory."
                                )
                            if filename == SAFE_WEIGHTS_INDEX_NAME:
                                try:
                                    index_data = _load_json_index(resolved_archive_file)
                                    for shard_name in sorted(set(index_data.get("weight_map", {}).values())):
                                        api.hf_hub_download(
                                            repo_id=pretrained_model_name_or_path,
                                            filename=shard_name,
                                            **config_loading_kwargs,
                                        )
                                except Exception as e:
                                    raise RuntimeError(
                                        f"Downloaded sharded index but failed to fetch shards: {e}"
                                    ) from e

                if not local_files_only and not is_local:
                    api.snapshot_download(
                        repo_id=pretrained_model_name_or_path,
                        revision=revision,
                        cache_dir=cache_dir,
                        force_download=force_download,
                        proxies=proxies,
                        token=token,
                        local_files_only=local_files_only,
                        max_workers=snapshot_max_workers,
                    )
                if is_local:
                    logger.debug(f"loading weights file {archive_file}")
                    resolved_archive_file = str(archive_file)
                    filename = os.path.basename(resolved_archive_file)
                else:
                    logger.debug(f"loading weights file {filename} from cache at {resolved_archive_file}")

        archive_name = filename or os.path.basename(str(resolved_archive_file or ""))
        resolved_archive_str = str(resolved_archive_file or "")
        is_tensorstore_checkpoint = any(
            archive_name == name or resolved_archive_str.rstrip("/").endswith(name)
            for name in (TENSORSTORE_INDEX_NAME, "model_structure.json")
        )
        if auto_shard_model and shard_fns is None and not is_tensorstore_checkpoint:
            with _phase_timer("AutoShardAndGatherFunctions.from_config", accumulator=timings):
                shard_fns, _ = AutoShardAndGatherFunctions.from_config(
                    config=config, flatten=False, model_task=cls._model_task
                )
                shard_fns = {"parameters": shard_fns, **shard_fns}

        cls = get_modules_by_type(config.model_type, cls._model_task)[1]
        with _phase_timer("cls.lazy_init", accumulator=timings):
            model = cls.lazy_init(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=spx.Rngs(0)
            )
        with _phase_timer("cls._load_model_weights", accumulator=timings):
            model = cls._load_model_weights(
                resolved_archive_file,
                model,
                param_dtype,
                model.mesh,
                shard_fns,
                quantization_config,
                apply_quantization,
                verbose,
                checkpoint_load_chunk_size,
                checkpoint_load_concurrent_gb,
                checkpoint_load_tensorstore_io_concurrency,
                checkpoint_load_tensorstore_copy_concurrency,
                checkpoint_load_tensorstore_cache_gb,
                checkpoint_load_tensorstore_assume_metadata,
                checkpoint_load_tensorstore_metadata_workers,
                checkpoint_load_progress,
                mismatch_allowed=mismatch_allowed,
            )
        with _phase_timer("model.quantize", accumulator=timings):
            model = model.quantize(
                quantization_config=quantization_config,
                apply_quantization=apply_quantization,
                verbose=verbose,
                raise_error=False,
            )
        if model.can_generate():
            with _phase_timer("_load_generation_config", accumulator=timings):
                model.generation_config = _load_generation_config(
                    pretrained_model_name_or_path,
                    _from_auto=from_auto_class,
                    _from_pipeline=from_pipeline,
                    log_missing=True,
                    **config_loading_kwargs,
                    **kwargs,
                )
                if model.generation_config is None:
                    try:
                        model.generation_config = GenerationConfig.from_model_config(model.config)
                    except Exception:
                        logger.debug("Failed to build fallback generation config from model.config", exc_info=True)
        if auto_shard_model:
            model.assert_parameters_materialized(context="before shard_model in from_pretrained")
            with _phase_timer("model.shard_model", accumulator=timings):
                model = model.shard_model()

        model = model.wire_distributed_matmul()
        breakdown = ", ".join(f"{k}={v:.2f}s" for k, v in sorted(timings.items(), key=lambda kv: -kv[1]))
        logger.debug(f"[from_pretrained] TOTAL={time.perf_counter() - total_start:.2f}s  ({breakdown})")
        return model.eval()

    @classmethod
    def _from_torch_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        device: jax.Device | None = None,  # type:ignore
        dtype: jax.numpy.dtype = jax.numpy.float32,
        param_dtype: jax.numpy.dtype = jax.numpy.float32,
        precision: jax.lax.Precision | None = None,
        sharding_axis_dims: collections.abc.Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        sharding_axis_names: collections.abc.Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        shard_fns: collections.abc.Mapping[tuple, tp.Callable] | dict | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        config_kwargs: EasyDeLBaseConfigDict | None = None,
        auto_shard_model: bool = True,
        quantization_config: QuantizationConfig | None = None,
        apply_quantization: bool = False,
        verbose: bool = True,
        converted_save_directory: str | os.PathLike | None = None,
        **kwargs,
    ):
        """Load an EasyDeL model from a PyTorch/HF checkpoint (full or streaming mode)."""
        from transformers import AutoConfig

        from easydel.modules.auto.auto_configuration import AutoShardAndGatherFunctions, get_modules_by_type

        quantization_config = _normalize_quantization_config(quantization_config)
        try:
            import torch

            def _clear():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
        except ModuleNotFoundError as er:
            raise ModuleNotFoundError(
                "in order to load model from torch you should install torch first run `pip install torch`"
            ) from er

        if converted_save_directory is not None:
            converted_save_directory = _path_to_str(converted_save_directory)
            if ePath(converted_save_directory).is_file():
                raise ValueError(
                    f"converted_save_directory must be a directory, got the file {converted_save_directory!r}."
                )

        requested_load_mode = kwargs.get("torch_load_mode")
        load_options = _parse_torch_load_options(kwargs)
        if _is_gcs_uri(pretrained_model_name_or_path) and load_options.mode != "streaming":
            if requested_load_mode is not None:
                warnings.warn(
                    f"torch_load_mode={requested_load_mode!r} cannot read the gs:// checkpoint "
                    f"{pretrained_model_name_or_path!r}; using torch_load_mode='streaming' instead.",
                    stacklevel=2,
                )
            load_options.mode = "streaming"

        allow_missing_mtp_init = bool(kwargs.pop("allow_missing_mtp_init", False))
        trust_remote_code = kwargs.get("trust_remote_code", False)

        config_source, staged_meta = stage_remote_metadata(
            pretrained_model_name_or_path, subfolder=str(kwargs.get("subfolder", "") or "")
        )
        try:
            config_hub_kwargs = (
                {k: v for k, v in load_options.hub_kwargs.items() if k != "subfolder"}
                if staged_meta is not None
                else load_options.hub_kwargs
            )
            hf_config = AutoConfig.from_pretrained(
                config_source, trust_remote_code=trust_remote_code, **config_hub_kwargs
            )
        finally:
            if staged_meta is not None:
                staged_meta.cleanup()
        config_class, module = get_modules_by_type(hf_config.model_type, task_type=cls._model_task)

        state_dict = None
        ckpt_info: StreamingCheckpointInfo | None = None
        if load_options.mode == "full":
            ed_config, generation_config, state_dict = cls._load_full_torch_checkpoint(
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                config_class=config_class,
                hub_kwargs=load_options.hub_kwargs,
                torch_loader=cls.get_torch_loader(),
                clear_fn=_clear,
                kwargs=kwargs,
                param_dtype=param_dtype,
                fp32_param_patterns=tuple(getattr(module, "fp32_param_patterns", ()) or ()),
            )
        else:
            ckpt_info = cls._resolve_streaming_checkpoint(
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                config_class=config_class,
                hub_kwargs=load_options.hub_kwargs,
                kwargs=kwargs,
                streaming_tmp_dir=load_options.streaming_tmp_dir,
            )
            ed_config = ckpt_info.ed_config
            generation_config = ckpt_info.generation_config

        _apply_basic_model_config(
            ed_config,
            sharding_axis_dims=sharding_axis_dims,
            sharding_dcn_axis_dims=sharding_dcn_axis_dims,
            sharding_axis_names=sharding_axis_names,
            partition_axis=partition_axis,
            backend=backend,
            platform=platform,
            config_kwargs=config_kwargs,
            attach_custom=True,
        )

        model = module.lazy_init(
            config=ed_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=spx.Rngs(0)
        )
        stacked_layer_paths = _stacked_layer_paths(model)
        if stacked_layer_paths:
            ed_config.scan_layers = False
            try:
                model = module.lazy_init(
                    config=ed_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=spx.Rngs(0)
                )
            finally:
                ed_config.scan_layers = True
        model.generation_config = generation_config
        _clear()

        if shard_fns is not None:
            if auto_shard_model:
                warnings.warn(
                    "`auto_shard_model` will be ignored since you are passing custom sharding functions",
                    stacklevel=1,
                )
            if not is_flatten(shard_fns):
                shard_fns = flatten_dict(shard_fns)
        elif auto_shard_model:
            if getattr(model, "trainable_selector", "parameters") != "parameters":
                from easydel.modules.auto.auto_configuration import (
                    _add_parameter_collection_aliases,
                    _shard_gather_fns_from_named_shardings,
                )

                full_named_shardings = model.resolve_sharding_for_tree(model.parameters_shape).raw()
                shard_fns, _ = _shard_gather_fns_from_named_shardings(full_named_shardings, model.mesh)
                if not is_flatten(shard_fns):
                    shard_fns = _add_parameter_collection_aliases(flatten_dict(shard_fns))
            else:
                shard_fns, _ = AutoShardAndGatherFunctions.from_model(model)

        if load_options.mode == "full":
            cls._maybe_restore_mtp_tensors_to_full_state_dict(
                state_dict=state_dict,
                model=model,
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                config_class=config_class,
                hub_kwargs=load_options.hub_kwargs,
                kwargs=kwargs,
                clear_fn=_clear,
            )
            params = model.pure_transform_fn(
                state_dict,
                config=hf_config,
                device=device,
                shard_fns=shard_fns,
                params_pattern_selection=None,
                remove_state_dict=True,
                uses_tie_word_embedding=getattr(hf_config, "tie_word_embeddings", False),
                callback=None,
            )
            del state_dict
            _clear()
        else:
            if ckpt_info is None:
                raise RuntimeError("torch_load_mode='streaming' was selected but no checkpoint info was resolved.")
            try:
                parameters_flat = cls._convert_streaming_checkpoint_to_params(
                    model=model,
                    ckpt_info=ckpt_info,
                    hf_config=hf_config,
                    load_options=load_options,
                    shard_fns=shard_fns,
                    callback=None,
                    device=device,
                    clear_fn=_clear,
                )
            finally:
                if ckpt_info.shard_stager is not None:
                    ckpt_info.shard_stager.close()
            params = unflatten_dict(cls._fill_tied_lm_head_from_embeddings(model, parameters_flat))

        if is_flatten(params):
            logger.info("converted parameters are flatten making them unflatten.")
            params = unflatten_dict(params)

        upgrade_legacy = getattr(model, "_upgrade_legacy_native_state", None)
        if callable(upgrade_legacy):
            from easydel.utils.parameters_transformation import fp32_pinned_dtype

            params_flat = flatten_dict(params)
            expected_leaves = {
                (c, *pt): lf for c, tree in spx.export(model)[1].raw().items() for pt, lf in flatten_dict(tree).items()
            }
            has_coll = any(k and k[0] in ("parameters", "params", "buffers") for k in params_flat)
            prefixed = dict(params_flat) if has_coll else {("parameters", *k): v for k, v in params_flat.items()}
            pre_keys = set(prefixed)
            upgraded = upgrade_legacy(prefixed, expected_leaves)
            added = set(upgraded) - pre_keys
            if added:
                str_shard_fns = {tuple(map(str, k)): fn for k, fn in shard_fns.items()} if shard_fns else {}
                fp32_patterns = getattr(model, "_fp32_param_patterns", ())
                for ukey in added:
                    uval = upgraded[ukey]
                    target_dt = fp32_pinned_dtype(ukey, param_dtype, fp32_patterns)
                    bare = ukey[1:] if (ukey and ukey[0] in ("parameters", "params", "buffers")) else ukey
                    sfn = str_shard_fns.get(tuple(map(str, bare))) or str_shard_fns.get(tuple(map(str, ukey)))
                    if isinstance(uval, jax.Array):
                        if jnp.issubdtype(uval.dtype, jnp.inexact) and uval.dtype != target_dt:
                            uval = uval.astype(target_dt)
                        if sfn is not None:
                            uval = sfn(uval)
                    elif isinstance(uval, np.ndarray | np.generic):
                        uarr = np.asarray(uval)
                        if jnp.issubdtype(jnp.dtype(uarr.dtype), jnp.inexact) and jnp.dtype(uarr.dtype) != target_dt:
                            uarr = uarr.astype(np.dtype(target_dt))
                        uval = sfn(uarr) if sfn is not None else jnp.asarray(uarr)
                    upgraded[ukey] = uval
                params = unflatten_dict(
                    upgraded
                    if has_coll
                    else {(k[1:] if (k and k[0] == "parameters") else k): v for k, v in upgraded.items()}
                )

        model = merge_model_and_tree(model=model, tree=params)
        if allow_missing_mtp_init:
            model = cls._materialize_missing_mtp_parameters(model)
        model.assert_parameters_materialized(
            selector="parameters", context=f"converting torch checkpoint {pretrained_model_name_or_path}"
        )
        model = model.materialize_meta_state()
        if stacked_layer_paths:
            model = _restack_layer_containers(model, stacked_layer_paths).shard_model()

        from easydel.layers.layouts import stamp_fused_tp_config
        from easydel.layers.layouts._runtime import tensor_parallel_size as _fused_tp_size

        stamp_fused_tp_config(model.config, _fused_tp_size(model.config))

        if converted_save_directory is not None:
            _save_converted_checkpoint(
                model,
                converted_save_directory,
                source=pretrained_model_name_or_path,
                subfolder=str(kwargs.get("subfolder", "") or ""),
                hub_kwargs=load_options.hub_kwargs,
            )

        model = model.quantize(
            quantization_config=quantization_config, apply_quantization=apply_quantization, raise_error=False
        )
        return model.wire_distributed_matmul().eval()

    @staticmethod
    def _fill_tied_lm_head_from_embeddings(model, parameters_flat: dict[tuple, tp.Any]) -> dict[tuple, tp.Any]:
        """Materialize ``lm_head`` from embeddings when a tied HF checkpoint omits it."""
        if not _is_tie_word_embeddings(getattr(model, "config", None)):
            return parameters_flat
        required = {
            (c, *pt): lf for c, tree in spx.export(model)[1].raw().items() for pt, lf in flatten_dict(tree).items()
        }
        state = {("parameters", *k): v for k, v in parameters_flat.items()}
        lm_head_names = tuple(dict.fromkeys(("lm_head", str(getattr(model, "_lm_head_name", "lm_head")))))
        filled = _materialize_tied_lm_head_from_embeddings(
            state, required, tie_word_embeddings=True, lm_head_names=lm_head_names
        )
        return parameters_flat if filled is state else {k[1:]: v for k, v in filled.items()}

    @staticmethod
    def _parameter_path_to_string(path: str | tuple[tp.Any, ...]) -> str:
        """Normalize tuple and string parameter paths to dotted strings."""
        return ".".join(map(str, path)) if isinstance(path, tuple) else str(path)

    @classmethod
    def _is_mtp_parameter_path(cls, path: str | tuple[tp.Any, ...]) -> bool:
        """Return whether ``path`` belongs to the MTP head."""
        s = cls._parameter_path_to_string(path)
        return s == "mtp" or s.startswith("mtp.") or ".mtp." in s

    @classmethod
    def _materialize_missing_mtp_parameters(cls, model):
        """Initialize missing MTP-only parameters while keeping non-MTP parameters strict."""
        missing = model.abstract_parameter_leaves()
        if not missing or any(not cls._is_mtp_parameter_path(p) for _, p, _, _ in missing):
            return model

        missing_paths = {p for _, p, _, _ in missing}
        initialized: set[str] = set()
        rng = spx.Rngs(0)
        resolver = getattr(model, "runtime_sharding_resolver", None)
        mesh = getattr(model, "mesh", None)
        fallback_spec = jax.sharding.PartitionSpec()

        def _place(arr, var):
            sharding = None
            if resolver is not None and mesh is not None and var is not None and hasattr(var, "metadata"):
                sharding = resolver.named_sharding_for_variable(var, shape=tuple(arr.shape), mesh=mesh)
            if sharding is None and mesh is not None:
                sharding = spx.get_corrected_named_sharding(tuple(arr.shape), fallback_spec, raise_mesh_error=False)
            return jax.device_put(arr, sharding) if sharding is not None else arr

        def _init_array_param(param, key):
            if param.init_method in {"zeros", "ones"}:
                init_fn = getattr(jax.nn.initializers, param.init_method)
            else:
                init_fn = getattr(jax.nn.initializers, param.init_method, jax.nn.initializers.normal)(
                    **(param.init_kwargs or {})
                )
            return init_fn(key, param.value.shape, param.value.dtype)

        def _set_if_missing(path: str, var, init_fn) -> None:
            if path not in missing_paths or var is None:
                return
            value = var.value if hasattr(var, "value") else var
            if not isinstance(value, jax.ShapeDtypeStruct):
                initialized.add(path)
                return
            if not hasattr(var, "value"):
                raise TypeError(f"Cannot initialize missing MTP parameter {path!r}: leaf has no value attribute.")
            var.value = _place(init_fn(rng.parameters, value.shape, value.dtype), var)
            initialized.add(path)

        for module_path, module in iter_module_search(model, spx.Module):
            module_path = cls._parameter_path_to_string(module_path)
            if not module_path or not cls._is_mtp_parameter_path(module_path):
                continue
            weight = getattr(module, "weight", None)
            if weight is not None:
                if hasattr(module, "kernel_init"):
                    _set_if_missing(
                        f"{module_path}.weight", weight, lambda k, s, d, m=module: m.kernel_init(key=k, shape=s, dtype=d)
                    )
                elif hasattr(module, "embedding_init"):
                    _set_if_missing(
                        f"{module_path}.weight",
                        weight,
                        lambda k, s, d, m=module: m.embedding_init(key=k, shape=s, dtype=d),
                    )
                elif hasattr(module, "scale_init"):
                    _set_if_missing(f"{module_path}.weight", weight, lambda k, s, d, m=module: m.scale_init(k, s, d))
                elif hasattr(weight, "init_method"):
                    _set_if_missing(f"{module_path}.weight", weight, lambda k, _s, _d, p=weight: _init_array_param(p, k))
                else:
                    _set_if_missing(f"{module_path}.weight", weight, jax.nn.initializers.ones)

            bias = getattr(module, "bias", None)
            if bias is not None:
                if hasattr(module, "bias_init"):
                    _set_if_missing(
                        f"{module_path}.bias", bias, lambda k, s, d, m=module: m.bias_init(key=k, shape=s, dtype=d)
                    )
                elif hasattr(bias, "init_method"):
                    _set_if_missing(f"{module_path}.bias", bias, lambda k, _s, _d, p=bias: _init_array_param(p, k))
                else:
                    _set_if_missing(f"{module_path}.bias", bias, jax.nn.initializers.zeros)

        for path, var in spx.iter_variables(model, select="parameters"):
            path = cls._parameter_path_to_string(path)
            if path not in missing_paths or path in initialized:
                continue
            value = var.value if hasattr(var, "value") else var
            if not isinstance(value, jax.ShapeDtypeStruct):
                initialized.add(path)
                continue
            if hasattr(var, "init_method"):
                arr = _init_array_param(var, rng.parameters)
            elif path.endswith(".bias"):
                arr = jax.nn.initializers.zeros(rng.parameters, value.shape, value.dtype)
            elif path.endswith(".weight") and len(value.shape) == 1:
                arr = jax.nn.initializers.ones(rng.parameters, value.shape, value.dtype)
            else:
                arr = jax.nn.initializers.normal(0.02)(rng.parameters, value.shape, value.dtype)
            var.value = _place(arr, var)
            initialized.add(path)

        still_missing = sorted(missing_paths - initialized)
        if still_missing:
            preview = ", ".join(still_missing[:8])
            if len(still_missing) > 8:
                preview = f"{preview}, ... +{len(still_missing) - 8} more"
            raise ValueError(f"Unable to initialize missing MTP parameters: {preview}")

        logger.warning(
            f"Initialized {len(initialized)} missing MTP parameter leaf/leaves from module initializers; "
            "all non-MTP checkpoint parameters remain strictly required."
        )
        return model

    @classmethod
    def _resolve_gcs_streaming_checkpoint(
        cls,
        pretrained_model_name_or_path: str,
        *,
        config_class: type,
        hub_kwargs: dict[str, tp.Any],
        subfolder: str = "",
        streaming_tmp_dir: str | os.PathLike | None = None,
        trust_remote_code: bool | None = None,
    ) -> StreamingCheckpointInfo:
        """Resolve a ``gs://`` HuggingFace checkpoint with bounded local shard staging."""
        stager = _GCSShardStager(pretrained_model_name_or_path, subfolder=subfolder, tmp_dir=streaming_tmp_dir)
        try:
            ckpt_weight_format, index_file, single_file = _discover_gcs_weight_files(
                pretrained_model_name_or_path, stager.metadata_dir, subfolder=subfolder
            )
            if ckpt_weight_format is None:
                raise FileNotFoundError(
                    f"Couldn't locate a PyTorch checkpoint to convert under {pretrained_model_name_or_path!r}. "
                    f"Expected one of: {SAFE_WEIGHTS_INDEX_NAME}, {SAFE_WEIGHTS_NAME}, {WEIGHTS_INDEX_NAME}, {WEIGHTS_NAME}"
                )
            ckpt_key_to_filename: dict[str, str] = {}
            ckpt_filename_to_path: dict[str, str] = {}
            if index_file is not None:
                weight_map = _load_json_index(index_file).get("weight_map") or {}
                if not weight_map:
                    raise ValueError(f"Invalid shard index file (missing weight_map): {index_file}")
                ckpt_key_to_filename = dict(weight_map)
            else:
                single_name = SAFE_WEIGHTS_NAME if ckpt_weight_format == "safetensors" else WEIGHTS_NAME
                ckpt_filename_to_path[single_name] = single_file
            for filename in (CONFIG_NAME, GENERATION_CONFIG_NAME):
                try:
                    _copy_gcs_file(
                        pretrained_model_name_or_path, filename, stager.metadata_dir, subfolder=subfolder, use_cli=False
                    )
                except FileNotFoundError:
                    if filename == CONFIG_NAME:
                        raise
            local_kwargs = {k: v for k, v in hub_kwargs.items() if k != "subfolder"}
            if trust_remote_code is not None:
                local_kwargs["trust_remote_code"] = trust_remote_code
            ed_config = config_class.from_pretrained(stager.metadata_dir, **local_kwargs)
            generation_config = _load_generation_config(stager.metadata_dir, **local_kwargs)
        except BaseException:
            stager.close()
            raise
        return StreamingCheckpointInfo(
            ckpt_weight_format=ckpt_weight_format,
            ckpt_key_to_filename=ckpt_key_to_filename,
            ckpt_filename_to_path=ckpt_filename_to_path,
            ed_config=ed_config,
            generation_config=generation_config,
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            resolve_shard=stager.resolve,
            shard_stager=stager,
        )

    @classmethod
    def _resolve_streaming_checkpoint(
        cls,
        pretrained_model_name_or_path: str,
        config_class: type,
        hub_kwargs: dict[str, tp.Any],
        kwargs: dict[str, tp.Any],
        streaming_tmp_dir: str | os.PathLike | None = None,
        trust_remote_code: bool | None = None,
    ) -> StreamingCheckpointInfo:
        """Discover SafeTensors or ``.bin`` checkpoint shards for streaming conversion."""
        logger.debug(f"Resolving checkpoint files (streaming) for {pretrained_model_name_or_path}")
        subfolder = str(kwargs.get("subfolder", "") or "")
        if _is_gcs_uri(pretrained_model_name_or_path):
            return cls._resolve_gcs_streaming_checkpoint(
                pretrained_model_name_or_path,
                config_class=config_class,
                hub_kwargs=hub_kwargs,
                subfolder=subfolder,
                streaming_tmp_dir=streaming_tmp_dir,
                trust_remote_code=trust_remote_code,
            )

        revision = kwargs.get("revision")
        token = kwargs.get("token")
        local_files_only = bool(kwargs.get("local_files_only", False))
        force_download = bool(kwargs.get("force_download", False))
        proxies = kwargs.get("proxies")
        cache_dir = kwargs.get("cache_dir")

        def _hf_download(filename: str, *, cache_dir_override: str | None = None) -> str:
            return _hf_download_file(
                pretrained_model_name_or_path,
                filename,
                subfolder=subfolder,
                revision=revision,
                cache_dir=cache_dir_override if cache_dir_override is not None else cache_dir,
                force_download=force_download,
                proxies=proxies,
                token=token,
                local_files_only=local_files_only,
            )

        def _find_local(filename: str) -> str | None:
            return _find_local_file(pretrained_model_name_or_path, filename, subfolder)

        def _resolve_shard(fname: str, cache_dir_override: str | None = None) -> str:
            local_path = _find_local(fname)
            return local_path if local_path is not None else _hf_download(fname, cache_dir_override=cache_dir_override)

        if os.path.isdir(pretrained_model_name_or_path):
            ckpt_weight_format, resolved_index_file, resolved_single_file = _discover_weight_entry(
                lambda name, _: _find_local(name)
            )
        else:

            def _hub_probe(name: str, _: bool) -> str | None:
                try:
                    return _hf_download(name)
                except (FileNotFoundError, huggingface_hub.errors.EntryNotFoundError):
                    return None

            ckpt_weight_format, resolved_index_file, resolved_single_file = _discover_weight_entry(_hub_probe)

        if ckpt_weight_format is None or (resolved_index_file is None and resolved_single_file is None):
            raise FileNotFoundError(
                "Couldn't locate a PyTorch checkpoint to convert. Expected one of: "
                f"{SAFE_WEIGHTS_INDEX_NAME}, {SAFE_WEIGHTS_NAME}, {WEIGHTS_INDEX_NAME}, {WEIGHTS_NAME}"
            )

        ckpt_key_to_filename: dict[str, str] = {}
        ckpt_filename_to_path: dict[str, str] = {}
        if resolved_index_file is not None:
            weight_map = _load_json_index(resolved_index_file).get("weight_map") or {}
            if not weight_map:
                raise ValueError(f"Invalid shard index file (missing weight_map): {resolved_index_file}")
            ckpt_key_to_filename = dict(weight_map)
            if os.path.isdir(pretrained_model_name_or_path):
                for fname in sorted(set(weight_map.values())):
                    resolved = _find_local(fname)
                    if resolved is None:
                        raise FileNotFoundError(f"Missing shard file {fname!r} under {pretrained_model_name_or_path!r}")
                    ckpt_filename_to_path[fname] = resolved
        else:
            assert resolved_single_file is not None
            single_name = SAFE_WEIGHTS_NAME if ckpt_weight_format == "safetensors" else WEIGHTS_NAME
            ckpt_filename_to_path[single_name] = resolved_single_file

        cfg_kwargs = dict(hub_kwargs)
        if trust_remote_code is not None:
            cfg_kwargs["trust_remote_code"] = trust_remote_code
        ed_config = config_class.from_pretrained(pretrained_model_name_or_path, **cfg_kwargs)
        generation_config = _load_generation_config(pretrained_model_name_or_path, **cfg_kwargs)

        return StreamingCheckpointInfo(
            ckpt_weight_format=ckpt_weight_format,
            ckpt_key_to_filename=ckpt_key_to_filename,
            ckpt_filename_to_path=ckpt_filename_to_path,
            ed_config=ed_config,
            generation_config=generation_config,
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            resolve_shard=_resolve_shard,
        )

    @classmethod
    def _convert_streaming_checkpoint_to_params(
        cls,
        model,
        ckpt_info: StreamingCheckpointInfo,
        hf_config: tp.Any,
        load_options: TorchLoadOptions,
        shard_fns: dict[tuple, tp.Callable] | None,
        callback: tp.Callable | None,
        device: tp.Any | None,
        clear_fn: tp.Callable[[], None],
    ) -> dict[tuple, tp.Any]:
        """Stream a PyTorch checkpoint into a flattened JAX params dict via :class:`StreamingHFConverter`."""
        sink = RamWeightSink(shard_fns=shard_fns, callback=callback)
        return StreamingHFConverter(
            model=model,
            ckpt_info=ckpt_info,
            hf_config=hf_config,
            streaming_cache=load_options.streaming_cache,
            streaming_tmp_dir=load_options.streaming_tmp_dir,
            sink=sink,
            clear_fn=clear_fn,
            device=device,
        ).run()

    @classmethod
    def _maybe_restore_mtp_tensors_to_full_state_dict(
        cls,
        *,
        state_dict: dict[str, tp.Any] | None,
        model: tp.Any,
        pretrained_model_name_or_path: str,
        config_class: type,
        hub_kwargs: dict[str, tp.Any],
        kwargs: dict[str, tp.Any],
        clear_fn: tp.Callable[[], None],
    ) -> None:
        """Re-read top-level ``mtp.*`` tensors omitted by HF full-model loading."""
        if state_dict is None or any(k.startswith("mtp.") for k in state_dict):
            return
        try:
            model_has_mtp = getattr(model, "has_mtp", None)
            has_mtp = bool(model_has_mtp()) if callable(model_has_mtp) else getattr(model, "mtp", None) is not None
        except Exception:
            has_mtp = getattr(model, "mtp", None) is not None
        if not has_mtp:
            return
        try:
            ckpt_info = cls._resolve_streaming_checkpoint(
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                config_class=config_class,
                hub_kwargs=hub_kwargs,
                kwargs=kwargs,
            )
        except Exception as exc:
            logger.warning(
                "Model has an MTP head, but raw checkpoint shards could not be resolved to restore mtp.* tensors: %s",
                exc,
            )
            return

        ckpt_key_to_filename = ckpt_info.ckpt_key_to_filename
        ckpt_filename_to_path = ckpt_info.ckpt_filename_to_path
        if not ckpt_key_to_filename:
            filename = next(iter(ckpt_filename_to_path))
            with _open_shard(ckpt_filename_to_path[filename], ckpt_info.ckpt_weight_format) as (keys, _):
                for key in keys:
                    ckpt_key_to_filename[key] = filename
            if ckpt_info.ckpt_weight_format != "safetensors":
                clear_fn()

        keys_by_file: dict[str, list[str]] = {}
        for key in sorted(k for k in ckpt_key_to_filename if k.startswith("mtp.")):
            keys_by_file.setdefault(ckpt_key_to_filename[key], []).append(key)

        restored = 0
        for filename, keys in keys_by_file.items():
            resolved_path = ckpt_filename_to_path.get(filename)
            if resolved_path is None or not os.path.isfile(resolved_path):
                resolved_path = ckpt_info.resolve_shard(filename, None)
                ckpt_filename_to_path[filename] = resolved_path
            with _open_shard(resolved_path, ckpt_info.ckpt_weight_format) as (_, getter):
                for key in keys:
                    state_dict[key] = getter(key)
                    restored += 1
            if ckpt_info.ckpt_weight_format != "safetensors":
                clear_fn()
        if restored:
            logger.info("Restored %d top-level MTP tensor(s) from raw checkpoint shards.", restored)

    @classmethod
    def _load_full_torch_checkpoint(
        cls,
        pretrained_model_name_or_path: str,
        config_class: type,
        hub_kwargs: dict[str, tp.Any],
        torch_loader: tp.Any,
        clear_fn: tp.Callable[[], None],
        kwargs: dict[str, tp.Any],
        param_dtype: jnp.dtype | None = None,
        fp32_param_patterns: tuple[str, ...] = (),
    ) -> tuple[tp.Any, tp.Any, dict[str, tp.Any]]:
        """Load a full PyTorch checkpoint into memory for ``torch_load_mode='full'``."""
        import torch

        pretrained_model_cls = _torch_pretrained_model_class()
        pin_supported = hasattr(pretrained_model_cls, "_get_dtype_plan")
        if fp32_param_patterns and not pin_supported:
            param_dtype = jnp.float32
        load_kwargs = dict(kwargs)
        if "torch_dtype" not in load_kwargs:
            target = jnp.dtype(param_dtype).name if param_dtype is not None else None
            load_kwargs["torch_dtype"] = getattr(torch, target, "auto") if target else "auto"
        torch_dtype = load_kwargs.pop("torch_dtype")
        pinned = fp32_param_patterns if pin_supported else ()

        try:
            with _torch_fp32_pinned_load(pinned):
                hf_model = _invoke_torch_from_pretrained(
                    torch_loader,
                    pretrained_model_name_or_path,
                    dtype=torch_dtype,
                    load_kwargs=load_kwargs,
                    pretrained_model_cls=pretrained_model_cls,
                )
        except ValueError as err:
            if "Unrecognized configuration class" not in str(err):
                raise
            fallback = cls._auto_map_torch_loader(pretrained_model_name_or_path, hub_kwargs, load_kwargs)
            if fallback is None:
                raise
            with _torch_fp32_pinned_load(pinned):
                hf_model = _invoke_torch_from_pretrained(
                    fallback,
                    pretrained_model_name_or_path,
                    dtype=torch_dtype,
                    load_kwargs=load_kwargs,
                    pretrained_model_cls=pretrained_model_cls,
                )

        generation_config = getattr(hf_model, "generation_config", None)
        ed_config = config_class.from_pretrained(pretrained_model_name_or_path, **hub_kwargs)
        state_dict = hf_model.state_dict()
        del hf_model
        clear_fn()
        return ed_config, generation_config, state_dict

    @staticmethod
    def _auto_map_torch_loader(
        pretrained_model_name_or_path: str,
        hub_kwargs: dict[str, tp.Any],
        kwargs: dict[str, tp.Any],
    ) -> tp.Any | None:
        """Select a transformers AutoModel class compatible with ``pretrained_model_name_or_path``."""
        import transformers
        from transformers import AutoConfig

        hf_config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, trust_remote_code=kwargs.get("trust_remote_code", False), **hub_kwargs
        )
        auto_map = getattr(hf_config, "auto_map", None) or {}
        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
            "AutoModelForSeq2SeqLM",
        ):
            auto_class = getattr(transformers, name, None)
            if auto_class is None:
                continue
            if name in auto_map:
                return auto_class
            try:
                if type(hf_config) in auto_class._model_mapping:
                    return auto_class
            except Exception:
                continue
        return None

    @classmethod
    def huggingface_to_easydel_sequential(
        cls,
        pretrained_model_name_or_path: str,
        save_directory: str | os.PathLike,
        *,
        output_repo_id: str | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        sharding_axis_dims: collections.abc.Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: collections.abc.Sequence[int] | None = None,
        sharding_axis_names: collections.abc.Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        config_kwargs: EasyDeLBaseConfigDict | None = None,
        trust_remote_code: bool = False,
        torch_streaming_cache: str = "temp",
        torch_streaming_tmp_dir: str | None = None,
        tensorstore_chunk_bytes: int = 2_147_483_648,
        resume: bool = False,
        verbose: bool = True,
        **kwargs,
    ) -> str:
        """Stream a HuggingFace PyTorch checkpoint directly into an EasyDeL TensorStore checkpoint."""
        from transformers import AutoConfig

        from easydel.modules.auto.auto_configuration import get_modules_by_type

        if jax.process_count() > 1 and jax.process_index() != 0:
            logger.info("Skipping sequential conversion on non-zero process index.")
            return str(save_directory)

        torch_streaming_cache = str(torch_streaming_cache).lower().strip()
        if torch_streaming_cache not in {"hf_cache", "temp"}:
            warnings.warn(
                f"Unknown torch_streaming_cache={torch_streaming_cache!r}; falling back to 'temp'. "
                "Expected: 'hf_cache'|'temp'.",
                stacklevel=1,
            )
            torch_streaming_cache = "temp"

        save_root = ePath(save_directory)
        save_root.mkdir(parents=True, exist_ok=True)
        hub_kwargs = _extract_hub_kwargs(kwargs)
        subfolder = str(kwargs.get("subfolder", "") or "")

        config_source, staged_meta = stage_remote_metadata(pretrained_model_name_or_path, subfolder=subfolder)
        try:
            config_hub_kwargs = (
                {k: v for k, v in hub_kwargs.items() if k != "subfolder"} if staged_meta is not None else hub_kwargs
            )
            hf_config = AutoConfig.from_pretrained(
                config_source, trust_remote_code=trust_remote_code, **config_hub_kwargs
            )
        finally:
            if staged_meta is not None:
                staged_meta.cleanup()
        model_type: str = hf_config.model_type
        ed_config_cls, module = get_modules_by_type(model_type, task_type=cls._model_task)

        ckpt_info = cls._resolve_streaming_checkpoint(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            config_class=ed_config_cls,
            hub_kwargs=hub_kwargs,
            kwargs=kwargs,
            streaming_tmp_dir=torch_streaming_tmp_dir,
            trust_remote_code=trust_remote_code,
        )
        try:
            ed_config: EasyDeLBaseConfig = ckpt_info.ed_config
            _apply_basic_model_config(
                ed_config,
                sharding_axis_dims=sharding_axis_dims,
                sharding_dcn_axis_dims=sharding_dcn_axis_dims,
                sharding_axis_names=sharding_axis_names,
                partition_axis=partition_axis,
                backend=backend,
                platform=platform,
                config_kwargs=config_kwargs,
                attach_custom=True,
                normalize_bool_grad_ckpt=True,
            )
            model = module.lazy_init(
                config=ed_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=spx.Rngs(0)
            )
            parameters_shape = getattr(model, "graphtree_parameters_shape", None)
            if parameters_shape is None:
                parameters_shape = model.parameters_shape
            if not isinstance(parameters_shape, dict) and hasattr(parameters_shape, "flatten"):
                parameters_shape = parameters_shape.flatten()
            required_params: set[tuple] = set()
            for key_tuple in flatten_dict(parameters_shape):
                if len(key_tuple) == 1 and isinstance(key_tuple[0], str):
                    required_params.add(_str_key_to_tuple(key_tuple[0].removeprefix("parameters/")))
                else:
                    required_params.add(key_tuple)

            _save_config_and_fused_marker(
                ed_config,
                save_root,
                architectures=[module.__name__],
                generation_config=ckpt_info.generation_config,
            )

            sink = TensorStoreWeightSink(
                save_root=save_root,
                required_params=required_params,
                param_dtype=model.param_dtype,
                tensorstore_chunk_bytes=tensorstore_chunk_bytes,
                resume=resume,
                verbose=verbose,
            )
            if verbose:
                logger.info(f"Sequential conversion started: {pretrained_model_name_or_path} -> {save_root}")

            converter = StreamingHFConverter(
                model=model,
                ckpt_info=ckpt_info,
                hf_config=hf_config,
                streaming_cache=torch_streaming_cache,
                streaming_tmp_dir=torch_streaming_tmp_dir,
                sink=sink,
                clear_fn=gc.collect,
                device=_checkpoint_cpu_device(),
                verbose=verbose,
            )
            num_written = converter.run()
        finally:
            if ckpt_info.shard_stager is not None:
                ckpt_info.shard_stager.close()

        if verbose and converter.fusion_counts:
            for label, count in sorted(converter.fusion_counts.items()):
                logger.info("Fused %d reform_param %s during sequential conversion.", count, label)
        try:
            attn_mechanism = getattr(ed_config, "attn_mechanism", "auto")
            attn_mechanism = getattr(attn_mechanism, "value", attn_mechanism)
            model_info = ModelInfo(
                name=str(getattr(hf_config, "_name_or_path", None) or pretrained_model_name_or_path),
                type=module.__name__,
                repo_id=output_repo_id or str(save_root),
                description=f"EasyDeL checkpoint converted from {pretrained_model_name_or_path}.",
                model_type=model_type,
                model_task=cls._model_task or "CausalLM",
                attn_mechanism=str(attn_mechanism),
            )
            ReadmeGenerator().generate_readme(model_info, output_path=str(save_root / "README.md"))
        except Exception:
            logger.exception("Failed to generate README for converted checkpoint at %s", save_root)
        if verbose:
            logger.info(f"Sequential conversion finished. Wrote {num_written} tensors to {save_root}")
        return str(save_root)

    @classmethod
    def get_torch_loader(cls):
        """Return the HuggingFace AutoModel class corresponding to ``cls._model_task``."""
        import transformers

        from ..factory import TaskType

        auto_loader = getattr(cls, "hf_torch_auto_loader", None)
        if auto_loader is not None:
            return auto_loader
        loader_name = {
            TaskType.CAUSAL_LM: "AutoModelForCausalLM",
            TaskType.AUDIO_CLASSIFICATION: "AutoModelForAudioClassification",
            TaskType.SEQUENCE_TO_SEQUENCE: "AutoModelForSeq2SeqLM",
            TaskType.SPEECH_SEQUENCE_TO_SEQUENCE: "AutoModelForSpeechSeq2Seq",
            TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION: "AutoModelForZeroShotImageClassification",
            TaskType.IMAGE_TEXT_TO_TEXT: "AutoModelForImageTextToText",
            TaskType.SEQUENCE_CLASSIFICATION: "AutoModelForSequenceClassification",
            TaskType.TOKEN_CLASSIFICATION: "AutoModelForTokenClassification",
            TaskType.QUESTION_ANSWERING: "AutoModelForQuestionAnswering",
            TaskType.EMBEDDING: "AutoModelForCausalLM",
            TaskType.BASE_MODULE: "AutoModel",
            TaskType.BASE_VISION: "AutoModel",
            TaskType.ANY_TO_ANY: "AutoModelForTextToWaveform",
        }.get(cls._model_task)
        if loader_name is None:
            raise ValueError("couldn't find requested hf autoloader, you can set `hf_torch_auto_loader` to your class")
        return getattr(transformers, loader_name)
