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

"""Auto model and state factories for loading pretrained EasyDeL models."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NotRequired, Required, TypedDict, Unpack

import jax
import spectrax as spx
from eformer.paths import ePath
from jax import numpy as jnp
from spectrax import PartitionAxis

from easydel.infra.base_config import EasyDeLBaseConfig, EasyDeLBaseConfigDict, is_remote_url
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.etils import EasyDeLBackends, EasyDeLPlatforms
from easydel.infra.factory import TaskType, registry
from easydel.infra.mixins.bridge import TENSORSTORE_INDEX_NAME
from easydel.layers import QuantizationConfig
from easydel.typings import typed_config

MODEL_INDEX_NAME = "model_structure.json"


def _normalize_pretrained_loading(self) -> None:
    """Populate default precision, quantization_config, and partition_axis on ``PreTrainedLoading``."""
    if self.precision is None:
        self.precision = jax.lax.Precision("fastest")
    if isinstance(self.quantization_config, Mapping):
        self.quantization_config = QuantizationConfig.coerce(self.quantization_config, strict=True)
    if isinstance(self.partition_axis, Mapping):
        self.partition_axis = PartitionAxis(**self.partition_axis)
    if self.partition_axis is None:
        cfg_kw = self.config_kwargs or {}
        if "axis_policy" not in cfg_kw and "partition_axis" not in cfg_kw:
            self.partition_axis = PartitionAxis()


@typed_config(
    defaults={
        "tokenizer": None,
        "processor": None,
        "device": None,
        "dtype": jnp.float32,
        "param_dtype": jnp.float32,
        "precision": None,
        "sharding_axis_dims": (1, 1, -1, 1, 1, 1),
        "sharding_dcn_axis_dims": None,
        "sharding_axis_names": ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        "partition_axis": None,
        "shard_fns": None,
        "backend": None,
        "platform": None,
        "config_kwargs": None,
        "auto_shard_model": True,
        "quantization_config": None,
        "apply_quantization": False,
        "verbose": True,
        "checkpoint_load_chunk_size": None,
        "checkpoint_load_concurrent_gb": 128,
        "checkpoint_load_tensorstore_io_concurrency": 1024,
        "checkpoint_load_tensorstore_copy_concurrency": 1024,
        "checkpoint_load_tensorstore_cache_gb": 128,
        "checkpoint_load_tensorstore_assume_metadata": True,
        "checkpoint_load_tensorstore_metadata_workers": 256,
        "checkpoint_load_progress": None,
        "from_torch": None,
        "subfolder": "",
        "converted_save_directory": None,
    },
    post_init=_normalize_pretrained_loading,
)
class PreTrainedLoading(TypedDict, total=False):
    """Unified typed loading configuration for ``from_pretrained`` entry points."""

    pretrained_model_name_or_path: Required[Any]
    tokenizer: NotRequired[Any | None]
    processor: NotRequired[Any | None]
    device: NotRequired[jax.Device | None]  # type: ignore
    dtype: NotRequired[Any]
    param_dtype: NotRequired[Any]
    precision: NotRequired[jax.lax.Precision | None]
    sharding_axis_dims: NotRequired[Sequence[int]]
    sharding_dcn_axis_dims: NotRequired[Sequence[int] | None]
    sharding_axis_names: NotRequired[Sequence[str]]
    partition_axis: NotRequired[PartitionAxis | None]
    shard_fns: NotRequired[Mapping[tuple, Callable] | dict | None]
    backend: NotRequired[EasyDeLBackends | None]
    platform: NotRequired[EasyDeLPlatforms | None]
    config_kwargs: NotRequired[EasyDeLBaseConfigDict | None]
    auto_shard_model: NotRequired[bool]
    quantization_config: NotRequired[QuantizationConfig | None]
    apply_quantization: NotRequired[bool]
    verbose: NotRequired[bool]
    checkpoint_load_chunk_size: NotRequired[int | None]
    checkpoint_load_concurrent_gb: NotRequired[int]
    checkpoint_load_tensorstore_io_concurrency: NotRequired[int | None]
    checkpoint_load_tensorstore_copy_concurrency: NotRequired[int | None]
    checkpoint_load_tensorstore_cache_gb: NotRequired[int | None]
    checkpoint_load_tensorstore_assume_metadata: NotRequired[bool]
    checkpoint_load_tensorstore_metadata_workers: NotRequired[int]
    checkpoint_load_progress: NotRequired[bool | None]
    from_torch: NotRequired[bool | None]
    torch_load_mode: NotRequired[str]
    torch_streaming_cache: NotRequired[str]
    torch_streaming_tmp_dir: NotRequired[str | os.PathLike | None]
    converted_save_directory: NotRequired[str | os.PathLike | None]
    allow_missing_mtp_init: NotRequired[bool]
    trust_remote_code: NotRequired[bool]
    cache_dir: NotRequired[str | os.PathLike | None]
    force_download: NotRequired[bool]
    local_files_only: NotRequired[bool]
    token: NotRequired[str | bool | None]
    revision: NotRequired[str]
    subfolder: NotRequired[str]

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None = None,
        **kwargs: Unpack["PreTrainedLoading"],
    ) -> "PreTrainedLoading":
        """Build a :class:`PreTrainedLoading` from a mapping plus keyword overrides."""
        ...


_NO_POSITIONAL_LOCATION: Any = object()


def _with_positional_location(location: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Fold a positional checkpoint location into ``from_pretrained`` kwargs."""
    if location is _NO_POSITIONAL_LOCATION:
        return kwargs
    if "pretrained_model_name_or_path" in kwargs:
        raise TypeError(
            "from_pretrained() got the checkpoint location both positionally and as pretrained_model_name_or_path=."
        )
    return {"pretrained_model_name_or_path": location, **kwargs}


class BaseAutoEasyModel:
    """Base factory class for Auto EasyDeL model loaders."""

    model_task: TaskType

    @classmethod
    def from_config(
        cls,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs | None = None,
    ) -> EasyDeLBaseModule:
        """Instantiate a model module directly from a configuration object."""
        registration = registry.get_module_registration(cls.model_task, config.model_type)
        if rngs is None:
            rngs = spx.Rngs(42)
        model = registration.module(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        return model.wire_distributed_matmul()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Any = _NO_POSITIONAL_LOCATION,
        /,
        **kwargs: Unpack[PreTrainedLoading],
    ) -> EasyDeLBaseModule:
        """Load and shard a pretrained model into an EasyDeL module.

        Accepts options defined on :class:`PreTrainedLoading` and auto-routes between
        native EasyDeL checkpoints and PyTorch/HuggingFace checkpoints.
        """
        config = PreTrainedLoading.coerce_config(_with_positional_location(pretrained_model_name_or_path, kwargs))

        if config.from_torch is None:
            try:
                config.from_torch = not cls._is_easydel(
                    config.pretrained_model_name_or_path,
                    subfolder=config.subfolder,
                    **{
                        name: config[name]
                        for name in ("cache_dir", "force_download", "local_files_only", "token", "revision")
                        if name in config
                    },
                )
            except OSError as e:
                config.from_torch = "Error no file named easydel-model.parameters" in str(e)

        if config.from_torch:
            return cls._from_torch_pretrained(config)

        converted_save_directory = config.get("converted_save_directory")
        if converted_save_directory is not None:
            raise ValueError(
                f"converted_save_directory={converted_save_directory!r} only applies when converting a Hugging "
                f"Face checkpoint, but {config.pretrained_model_name_or_path!r} loads through the native EasyDeL "
                "loader (it is already an EasyDeL checkpoint, or from_torch=False was passed). Load it without "
                "converted_save_directory and call model.save_pretrained(...) to write a copy."
            )

        cmg = jax.default_device(config.device) if config.device is not None else contextlib.nullcontext()
        with cmg:
            return cls._from_easydel_params(config)

    _LOADER_PASSTHROUGH_DROP: tuple[str, ...] = (
        "device",
        "from_torch",
        "tokenizer",
        "processor",
    )
    _TORCH_LOADER_DROP: tuple[str, ...] = (
        "checkpoint_load_chunk_size",
        "checkpoint_load_concurrent_gb",
        "checkpoint_load_tensorstore_io_concurrency",
        "checkpoint_load_tensorstore_copy_concurrency",
        "checkpoint_load_tensorstore_cache_gb",
        "checkpoint_load_tensorstore_assume_metadata",
        "checkpoint_load_tensorstore_metadata_workers",
        "checkpoint_load_progress",
    )
    _NATIVE_LOADER_DROP: tuple[str, ...] = ("converted_save_directory",)

    @classmethod
    def _loader_kwargs(cls, config: PreTrainedLoading) -> dict[str, Any]:
        """Convert ``PreTrainedLoading`` to kwargs for the underlying model loader."""
        data = dict(config)
        for key in cls._LOADER_PASSTHROUGH_DROP:
            data.pop(key, None)
        return data

    @classmethod
    def _torch_loader_kwargs(cls, config: PreTrainedLoading) -> dict[str, Any]:
        """Convert ``PreTrainedLoading`` to kwargs accepted by the PyTorch import path."""
        data = cls._loader_kwargs(config)
        for key in cls._TORCH_LOADER_DROP:
            data.pop(key, None)
        return data

    @classmethod
    def _from_easydel_params(cls, config: PreTrainedLoading) -> EasyDeLBaseModule:
        """Load a model from EasyDeL-saved parameters using the resolved config."""

        class Base(EasyDeLBaseModule):
            _model_task = cls.model_task

        loader_kwargs = cls._loader_kwargs(config)
        for key in cls._NATIVE_LOADER_DROP:
            loader_kwargs.pop(key, None)
        return Base.from_pretrained(**loader_kwargs)

    @classmethod
    def _from_torch_pretrained(cls, config: PreTrainedLoading) -> EasyDeLBaseModule:
        """Load a model from PyTorch weights using the resolved config."""

        class Base(EasyDeLBaseModule):
            _model_task = cls.model_task

        return Base._from_torch_pretrained(**cls._torch_loader_kwargs(config))

    @classmethod
    def _is_easydel(
        cls,
        pretrained_model_name_or_path,
        SPX_WEIGHTS_NAME="easydel-model.parameters",
        MULTI_PART_NAME="easydel-model.parameters.safetensors.index.json",
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        subfolder: str = "",
    ):
        """Return whether ``pretrained_model_name_or_path`` points to a native EasyDeL checkpoint."""
        from transformers.utils import cached_file as _cached_file

        proxies = None
        commit_hash = None
        pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        epath = ePath(pretrained_model_name_or_path)
        if epath.is_dir():
            if (epath / subfolder / TENSORSTORE_INDEX_NAME).exists():
                return True
            if (epath / subfolder / MODEL_INDEX_NAME).exists():
                return True
            if (epath / subfolder / MULTI_PART_NAME).exists():
                return True
            if not (epath / subfolder / SPX_WEIGHTS_NAME).is_file():
                raise OSError(
                    f"Error no file named {SPX_WEIGHTS_NAME} found in directory {pretrained_model_name_or_path}"
                )
            if oo := (epath / subfolder).glob("run-*"):
                if len(list(oo)) != 0:
                    return True

        elif (ePath(subfolder) / epath).is_file():
            ...
        elif is_remote_url(pretrained_model_name_or_path):
            ...
        else:
            try:
                cached_file_kwargs = {
                    "cache_dir": cache_dir,
                    "force_download": force_download,
                    "proxies": proxies,
                    "local_files_only": local_files_only,
                    "token": token,
                    "user_agent": {"file_type": "model", "from_auto_class": False},
                    "revision": revision,
                    "subfolder": subfolder,
                    "_raise_exceptions_for_gated_repo": False,
                    "_raise_exceptions_for_missing_entries": False,
                    "_commit_hash": commit_hash,
                }
                resolved_archive_file = None
                for filename in [SPX_WEIGHTS_NAME, MULTI_PART_NAME, TENSORSTORE_INDEX_NAME, MODEL_INDEX_NAME]:
                    resolved_archive_file = _cached_file(pretrained_model_name_or_path, filename, **cached_file_kwargs)
                    if resolved_archive_file is not None:
                        break
                if resolved_archive_file is None:
                    resolved_archive_file = _cached_file(
                        pretrained_model_name_or_path,
                        MULTI_PART_NAME,
                        **cached_file_kwargs,
                    )
                    if resolved_archive_file is None:
                        return False
            except OSError:
                raise
            except Exception:
                return False
        return True


class BaseAutoEasyState:
    """Base factory class for Auto EasyDeL state loaders."""

    _base: BaseAutoEasyModel

    @classmethod
    def from_config(
        cls,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs | None = None,
    ) -> EasyDeLState:
        """Create an :class:`EasyDeLState` directly from a configuration object."""
        return cls._base.from_config(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        ).to_state()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Any = _NO_POSITIONAL_LOCATION,
        /,
        **kwargs: Unpack[PreTrainedLoading],
    ) -> EasyDeLState:
        """Load a pretrained model and wrap it in an :class:`EasyDeLState`."""
        model = cls._base.from_pretrained(**_with_positional_location(pretrained_model_name_or_path, kwargs))
        return EasyDeLState.create(
            model=model,
            tx=None,
            init_opt_state=False,
            step=0,
        )


class AutoEasyDeLModelForCausalLM(BaseAutoEasyModel):
    """Auto loader for causal language models (``TaskType.CAUSAL_LM``)."""

    model_task: TaskType = TaskType.CAUSAL_LM


class AutoStateForCausalLM(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForCausalLM`."""

    _base = AutoEasyDeLModelForCausalLM


class AutoEasyDeLModelForDiffusionLM(BaseAutoEasyModel):
    """Auto loader for diffusion language models (``TaskType.DIFFUSION_LM``)."""

    model_task: TaskType = TaskType.DIFFUSION_LM


class AutoStateForDiffusionLM(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForDiffusionLM`."""

    _base = AutoEasyDeLModelForDiffusionLM


class AutoEasyDeLModelForZeroShotImageClassification(BaseAutoEasyModel):
    """Auto loader for zero-shot image classification models."""

    model_task: TaskType = TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION


class AutoStateForZeroShotImageClassification(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForZeroShotImageClassification`."""

    _base = AutoEasyDeLModelForZeroShotImageClassification


class AutoEasyDeLModelForImageClassification(BaseAutoEasyModel):
    """Auto loader for image classification models (``TaskType.IMAGE_CLASSIFICATION``)."""

    model_task: TaskType = TaskType.IMAGE_CLASSIFICATION


class AutoStateForImageClassification(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForImageClassification`."""

    _base = AutoEasyDeLModelForImageClassification


class AutoEasyDeLModelForSpeechSeq2Seq(BaseAutoEasyModel):
    """Auto loader for speech sequence-to-sequence models."""

    model_task: TaskType = TaskType.SPEECH_SEQUENCE_TO_SEQUENCE


class AutoStateForSpeechSeq2Seq(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForSpeechSeq2Seq`."""

    _base = AutoEasyDeLModelForSpeechSeq2Seq


class AutoEasyDeLModelForSeq2SeqLM(BaseAutoEasyModel):
    """Auto loader for text sequence-to-sequence models."""

    model_task: TaskType = TaskType.SEQUENCE_TO_SEQUENCE


class AutoStateForSeq2SeqLM(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForSeq2SeqLM`."""

    _base = AutoEasyDeLModelForSeq2SeqLM


class AutoEasyDeLModelForImageTextToText(BaseAutoEasyModel):
    """Auto loader for image-conditioned text generation models."""

    model_task: TaskType = TaskType.IMAGE_TEXT_TO_TEXT


class AutoStateForImageTextToText(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForImageTextToText`."""

    _base = AutoEasyDeLModelForImageTextToText


class AutoEasyDeLModelForSequenceClassification(BaseAutoEasyModel):
    """Auto loader for sequence classification models."""

    model_task: TaskType = TaskType.SEQUENCE_CLASSIFICATION


class AutoStateForImageSequenceClassification(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForSequenceClassification`."""

    _base = AutoEasyDeLModelForSequenceClassification


class AutoEasyDeLModelForEmbedding(BaseAutoEasyModel):
    """Auto loader for dense sequence embedding models (``TaskType.EMBEDDING``)."""

    model_task: TaskType = TaskType.EMBEDDING


class AutoStateForEmbedding(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModelForEmbedding`."""

    _base = AutoEasyDeLModelForEmbedding


class AutoEasyDeLModel(BaseAutoEasyModel):
    """Auto loader for bare text backbone modules (``TaskType.BASE_MODULE``)."""

    model_task: TaskType = TaskType.BASE_MODULE


class AutoState(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLModel`."""

    _base = AutoEasyDeLModel


class AutoEasyDeLVisionModel(BaseAutoEasyModel):
    """Auto loader for vision-only backbone modules (``TaskType.BASE_VISION``)."""

    model_task: TaskType = TaskType.BASE_VISION


class AutoStateVisionModel(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLVisionModel`."""

    _base = AutoEasyDeLVisionModel


class AutoEasyDeLAnyToAnyModel(BaseAutoEasyModel):
    """Auto loader for any-to-any multimodal models (``TaskType.ANY_TO_ANY``)."""

    model_task: TaskType = TaskType.ANY_TO_ANY


class AutoStateAnyToAnyModel(BaseAutoEasyState):
    """Auto state factory wrapping :class:`AutoEasyDeLAnyToAnyModel`."""

    _base = AutoEasyDeLAnyToAnyModel
