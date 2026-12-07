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
"""Auto model and state factories for EasyDeL.

This module defines the unified loading config :class:`PreTrainedLoading` and
the two base factories (:class:`BaseAutoEasyModel`, :class:`BaseAutoEasyState`)
that every ``AutoEasyDeLModelFor*`` / ``AutoStateFor*`` class subclasses.

Concrete factories registered in this file (each binds a specific
:class:`TaskType`):

- :class:`AutoEasyDeLModelForCausalLM` / :class:`AutoStateForCausalLM`
- :class:`AutoEasyDeLModelForDiffusionLM` / :class:`AutoStateForDiffusionLM`
- :class:`AutoEasyDeLModelForZeroShotImageClassification` /
  :class:`AutoStateForZeroShotImageClassification`
- :class:`AutoEasyDeLModelForSpeechSeq2Seq` /
  :class:`AutoStateForSpeechSeq2Seq`
- :class:`AutoEasyDeLModelForSeq2SeqLM` / :class:`AutoStateForSeq2SeqLM`
- :class:`AutoEasyDeLModelForImageTextToText` /
  :class:`AutoStateForImageTextToText`
- :class:`AutoEasyDeLModelForSequenceClassification` /
  :class:`AutoStateForImageSequenceClassification`
- :class:`AutoEasyDeLModelForEmbedding` / :class:`AutoStateForEmbedding`
- :class:`AutoEasyDeLModel` / :class:`AutoState` (generic text)
- :class:`AutoEasyDeLVisionModel` / :class:`AutoStateVisionModel`
- :class:`AutoEasyDeLAnyToAnyModel` / :class:`AutoStateAnyToAnyModel`

All ``from_pretrained`` entry points accept ``**kwargs: Unpack[PreTrainedLoading]``
— see :class:`PreTrainedLoading` for the full set of accepted fields.
"""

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
    """Fill in defaults for unset fields on a :class:`PreTrainedLoading` instance.

    Sets ``precision`` to ``jax.lax.Precision("fastest")`` and
    ``partition_axis`` to a default :class:`PartitionAxis()` when either is
    ``None``. Used as the ``post_init`` hook for the typed config.

    Args:
        self (PreTrainedLoading): The config instance being normalized.

    Returns:
        None: Modifies ``self`` in-place.
    """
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
    """Unified loading config for pretrained EasyDeL models.

    Single source of truth for ``from_pretrained`` kwargs. Type checkers can use
    ``Unpack[PreTrainedLoading]`` to validate ``**kwargs`` at call sites; the
    runtime instance is a :class:`~easydel.typings.ConfigDict` that round-trips
    through ``from_dict`` / ``to_dict`` and supports both attribute and dict
    access.

    ``pretrained_model_name_or_path`` is the only required field — pass a
    model name/path or an already-loaded module. The field name matches
    :meth:`EasyDeLBaseModule.from_pretrained`'s positional argument so
    ``**config.to_dict()`` spreads cleanly into the underlying loader.
    ``tokenizer`` / ``processor`` are kept here for callers that bundle them
    with the loader config (e.g. eSurge); they are popped before forwarding to
    the underlying ``EasyDeLBaseModule`` loader.
    """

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
    # Where the PyTorch-import loader also writes its converted EasyDeL checkpoint.
    converted_save_directory: NotRequired[str | os.PathLike | None]
    allow_missing_mtp_init: NotRequired[bool]
    # Hugging Face Hub options forwarded to ``EasyDeLBaseModule.from_pretrained``.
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
        """Build a :class:`PreTrainedLoading` from a mapping plus overrides.

        Stub injected by ``@typed_config``; the runtime implementation lives in
        :class:`~easydel.typings.ConfigDict`. Documented here for typing
        completeness.

        Args:
            data (Mapping[str, Any] | None, optional): Initial field values.
                Defaults to ``None``.
            **kwargs: Field overrides typed via :class:`PreTrainedLoading`.

        Returns:
            PreTrainedLoading: A fully populated config instance.
        """
        ...


# Default of the positional-only location of ``from_pretrained``: ``None`` is a value the
# loaders accept, so "not passed positionally" needs its own marker.
_NO_POSITIONAL_LOCATION: Any = object()


def _with_positional_location(location: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Fold a positionally passed checkpoint location into the ``from_pretrained`` kwargs.

    Args:
        location: The positional argument, or ``_NO_POSITIONAL_LOCATION`` when none was given.
        kwargs: Keyword loading options; not mutated.

    Returns:
        dict[str, Any]: ``kwargs``, plus ``pretrained_model_name_or_path`` when a location
        was passed positionally.

    Raises:
        TypeError: If the location is given both positionally and as
            ``pretrained_model_name_or_path=``.
    """
    if location is _NO_POSITIONAL_LOCATION:
        return kwargs
    if "pretrained_model_name_or_path" in kwargs:
        raise TypeError(
            "from_pretrained() got the checkpoint location both positionally and as pretrained_model_name_or_path=."
        )
    return {"pretrained_model_name_or_path": location, **kwargs}


class BaseAutoEasyModel:
    """Base class for all Auto EasyDeL model classes.

    Provides ``from_config`` and ``from_pretrained`` class methods. The latter
    accepts kwargs typed via :class:`PreTrainedLoading` —
    ``pretrained_model_name_or_path`` is required (a model name, path, or
    pre-loaded module).

    Attributes:
        model_task: The specific task the model class is designed for
            (e.g. ``TaskType.CAUSAL_LM``).
    """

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
        """Load and shard a pretrained model into an EasyDeL-compatible module.

        Routes between the EasyDeL-native loader and the PyTorch-import loader
        based on ``from_torch`` (auto-detected when not provided), then loads
        the module under an optional JAX default-device context.

        Args:
            pretrained_model_name_or_path: Optional positional-only spelling of
                the ``pretrained_model_name_or_path`` field below, so
                ``from_pretrained("org/model", dtype=...)`` equals
                ``from_pretrained(pretrained_model_name_or_path="org/model", dtype=...)``.
            **kwargs: Loading options forwarded to :class:`PreTrainedLoading`.
                Accepted fields:

                - ``pretrained_model_name_or_path`` (Any, required): Model name,
                  local path, ``gs://`` URI, or already-loaded module. A
                  Hugging Face-format checkpoint under a ``gs://`` URI is
                  converted in streaming mode (an explicit
                  ``torch_load_mode="full"`` warns and switches to streaming):
                  its shards are staged under ``torch_streaming_tmp_dir`` (the
                  system temp dir otherwise), at most two at a time, and
                  deleted after use; every JAX process stages its own copies.
                - ``tokenizer`` (Any | None): Optional tokenizer bundled with
                  the loader; popped before forwarding to the underlying
                  loader. Defaults to ``None``.
                - ``processor`` (Any | None): Optional processor bundled with
                  the loader; popped before forwarding. Defaults to ``None``.
                - ``device`` (jax.Device | None): JAX default device used as a
                  context manager during loading. Defaults to ``None``.
                - ``dtype`` (Any): Compute dtype. Defaults to ``jnp.float32``.
                - ``param_dtype`` (Any): Parameter dtype. Defaults to
                  ``jnp.float32``.
                - ``precision`` (jax.lax.Precision | None): Matmul precision;
                  normalized to ``Precision("fastest")`` when ``None``.
                - ``sharding_axis_dims`` (Sequence[int]): Mesh shape across
                  ``(pp, dp, fsdp, ep, tp, sp)``. Defaults to
                  ``(1, 1, -1, 1, 1, 1)``.
                - ``sharding_dcn_axis_dims`` (Sequence[int] | None): Optional
                  outer DCN mesh shape. Defaults to ``None``.
                - ``sharding_axis_names`` (Sequence[str]): Mesh axis names.
                  Defaults to ``("pp", "dp", "fsdp", "ep", "tp", "sp")``.
                - ``partition_axis`` (PartitionAxis | None): Per-tensor sharding
                  policy; normalized to a default ``PartitionAxis()`` when
                  ``None``.
                - ``shard_fns`` (Mapping | dict | None): Optional pre-built
                  per-leaf shard functions. Defaults to ``None``.
                - ``backend`` (EasyDeLBackends | None): Backend for custom
                  kernels. Defaults to ``None``.
                - ``platform`` (EasyDeLPlatforms | None): Target platform.
                  Defaults to ``None``.
                - ``config_kwargs`` (EasyDeLBaseConfigDict | None): Extra
                  config overrides applied after load. Defaults to ``None``.
                - ``auto_shard_model`` (bool): Whether to shard the model
                  immediately on load. Defaults to ``True``.
                - ``quantization_config`` (QuantizationConfig | None): Optional
                  quantization spec. Defaults to ``None``.
                - ``apply_quantization`` (bool): Whether to apply quantization
                  during load. Defaults to ``False``.
                - ``verbose`` (bool): Verbose logging. Defaults to ``True``.
                - ``from_torch`` (bool | None): Force the PyTorch-import
                  loader. ``None`` triggers auto-detection. Defaults to
                  ``None``.
                - ``trust_remote_code`` (bool): Trust HF Hub remote code
                  modules during config loading.
                - ``cache_dir`` (str | os.PathLike | None): HF Hub cache dir.
                - ``force_download`` (bool): Force re-download from HF Hub.
                - ``local_files_only`` (bool): Disallow network access.
                - ``token`` (str | bool | None): HF Hub auth token.
                - ``revision`` (str): HF Hub revision/branch.
                - ``subfolder`` (str): Checkpoint subdirectory, used for format
                  detection and forwarded to either bridge loader. Defaults to ``""``.
                - ``converted_save_directory`` (str | os.PathLike | None): Only
                  for Hugging Face-format sources (local, Hub or ``gs://``).
                  When set, the converted model is also written there (local
                  path or ``gs://`` URI) with ``save_pretrained`` as a native
                  EasyDeL checkpoint, so a later
                  ``from_pretrained(pretrained_model_name_or_path=converted_save_directory)``
                  takes the native loader. The save follows conversion, merging,
                  materialization and layer re-stacking but precedes runtime
                  quantization (``quantization_config`` /
                  ``apply_quantization``), so it holds the plain converted
                  weights. Tokenizer, processor and chat-template files present
                  at the source are copied next to it. The save is collective:
                  every JAX process must make this call; only process 0 copies
                  the tokenizer files. Defaults to ``None``.

        Returns:
            EasyDeLBaseModule: The loaded EasyDeL model module.

        Raises:
            TypeError: If the location is passed both positionally and as
                ``pretrained_model_name_or_path=``.
            ValueError: If ``converted_save_directory`` is set but the source
                loads through the native EasyDeL loader (it is already an
                EasyDeL checkpoint, or ``from_torch=False`` was passed).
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

    # Fields on :class:`PreTrainedLoading` that must NOT flow into the
    # underlying ``EasyDeLBaseModule`` loader: ``device`` is consumed at this
    # layer (used as a JAX default-device context manager); ``from_torch`` is
    # a routing flag for picking between the two loaders; ``tokenizer`` /
    # ``processor`` are bundled here for callers like eSurge but aren't loader
    # arguments.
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
    # Fields only the PyTorch-import loader understands: ``converted_save_directory``
    # asks it to persist its conversion. ``from_pretrained`` rejects the field for
    # native sources, so its ``None`` default is dropped before the native loader,
    # whose residual ``**kwargs`` reach Hub/transformers helpers.
    _NATIVE_LOADER_DROP: tuple[str, ...] = ("converted_save_directory",)

    @classmethod
    def _loader_kwargs(cls, config: PreTrainedLoading) -> dict[str, Any]:
        """Convert a :class:`PreTrainedLoading` to kwargs for the underlying loader.

        Drops the auto-layer-only fields listed in
        :attr:`_LOADER_PASSTHROUGH_DROP` (``device``, ``from_torch``,
        ``tokenizer``, ``processor``) so the inner ``EasyDeLBaseModule``
        loader sees only its accepted arguments.

        Args:
            config (PreTrainedLoading): The resolved auto-loader config.

        Returns:
            dict[str, Any]: Plain dict suitable for ``**kwargs`` spreading.
        """
        data = dict(config)
        for key in cls._LOADER_PASSTHROUGH_DROP:
            data.pop(key, None)
        return data

    @classmethod
    def _torch_loader_kwargs(cls, config: PreTrainedLoading) -> dict[str, Any]:
        """Convert auto-loader config to kwargs accepted by the PyTorch import path.

        The ``checkpoint_load_*`` options tune SpectraX/TensorStore loading of
        native EasyDeL checkpoints. They are intentionally removed here because
        the torch import path forwards residual kwargs to Transformers'
        ``from_pretrained`` implementation.
        """
        data = cls._loader_kwargs(config)
        for key in cls._TORCH_LOADER_DROP:
            data.pop(key, None)
        return data

    @classmethod
    def _from_easydel_params(cls, config: PreTrainedLoading) -> EasyDeLBaseModule:
        """Load a model from EasyDeL-saved parameters using the resolved config."""

        class Base(EasyDeLBaseModule):
            """Anonymous :class:`EasyDeLBaseModule` subclass bound to ``cls.model_task``.

            Defined inside the ``classmethod`` so the inherited
            ``from_pretrained`` reads the correct ``_model_task`` when
            looking up a registered module for the auto-loader's task.
            """

            _model_task = cls.model_task

        loader_kwargs = cls._loader_kwargs(config)
        for key in cls._NATIVE_LOADER_DROP:
            loader_kwargs.pop(key, None)
        return Base.from_pretrained(**loader_kwargs)

    @classmethod
    def _from_torch_pretrained(cls, config: PreTrainedLoading) -> EasyDeLBaseModule:
        """Load a model from PyTorch weights using the resolved config."""

        class Base(EasyDeLBaseModule):
            """Anonymous :class:`EasyDeLBaseModule` subclass bound to ``cls.model_task``.

            Mirrors the helper used in :meth:`_from_easydel_params` but is
            scoped to the PyTorch-import path so
            ``Base._from_torch_pretrained`` resolves the right registered
            module for the auto-loader's task.
            """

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
        """Check whether the given path/identifier points to an EasyDeL checkpoint."""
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
    """Base class for Auto EasyDeL state classes.

    Provides ``from_config`` and ``from_pretrained`` class methods built on top
    of the corresponding :class:`BaseAutoEasyModel` subclass.

    Attributes:
        _base: The corresponding Auto EasyDeL model class.
    """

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
        """Load a pretrained model and wrap it in an :class:`EasyDeLState`.

        Forwards all kwargs to :meth:`BaseAutoEasyModel.from_pretrained`, then
        wraps the resulting module in an :class:`EasyDeLState` with no
        optimizer and ``step=0``.

        Args:
            pretrained_model_name_or_path: Optional positional-only spelling of
                the ``pretrained_model_name_or_path`` loading field.
            **kwargs: Loading options forwarded to
                :meth:`BaseAutoEasyModel.from_pretrained`. See
                :class:`PreTrainedLoading` for the full field list.

        Returns:
            EasyDeLState: A state wrapping the freshly loaded module.

        Raises:
            TypeError: If the location is passed both positionally and as
                ``pretrained_model_name_or_path=``.
        """
        model = cls._base.from_pretrained(**_with_positional_location(pretrained_model_name_or_path, kwargs))
        return EasyDeLState.create(
            model=model,
            tx=None,
            init_opt_state=False,
            step=0,
        )


class AutoEasyDeLModelForCausalLM(BaseAutoEasyModel):
    """Auto loader for causal-LM models.

    Examples:

        >>> import jax
        >>> from easydel import AutoEasyDeLModelForCausalLM

        >>> # Load on a single CPU
        >>> model = AutoEasyDeLModelForCausalLM.from_pretrained(
        ...     pretrained_model_name_or_path="gpt2", device=jax.devices("cpu")[0]
        ... )

        >>> # Load sharded across 8 devices (DP + FSDP)
        >>> model = AutoEasyDeLModelForCausalLM.from_pretrained(
        ...     pretrained_model_name_or_path="gpt2",
        ...     sharding_axis_dims=(1, 1, 8, 1, 1, 1),
        ...     sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
        ...     device=jax.devices("cpu")[0],
        ...     from_torch=True,
        ... )
    """

    model_task: TaskType = TaskType.CAUSAL_LM


class AutoStateForCausalLM(BaseAutoEasyState):
    """Auto state factory for causal-LM training/inference.

    Wraps :class:`AutoEasyDeLModelForCausalLM` and emits an
    :class:`EasyDeLState` (model + optimizer placeholder + step counter) ready
    to be threaded into a trainer or eSurge runner.
    """

    _base = AutoEasyDeLModelForCausalLM


class AutoEasyDeLModelForDiffusionLM(BaseAutoEasyModel):
    """Auto loader for diffusion-style discrete language models.

    Resolves the registered module for ``TaskType.DIFFUSION_LM``. Diffusion
    LMs (e.g. SEDD-style) replace the autoregressive decoder with a denoising
    head over masked / corrupted tokens; the factory honours the same
    ``PreTrainedLoading`` field set as the causal-LM variant.
    """

    model_task: TaskType = TaskType.DIFFUSION_LM


class AutoStateForDiffusionLM(BaseAutoEasyState):
    """Auto state factory for diffusion-LM training/inference.

    Same lifecycle as :class:`AutoStateForCausalLM` but parametrised by the
    diffusion-LM task registry.
    """

    _base = AutoEasyDeLModelForDiffusionLM


class AutoEasyDeLModelForZeroShotImageClassification(BaseAutoEasyModel):
    """Auto loader for zero-shot image-classification models (CLIP family).

    Loads modules registered under
    ``TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION``: dual-encoder vision-language
    models that score arbitrary class prompts against an image embedding
    (e.g. CLIP). The vision tower's pixel input contract and the text
    tokenizer match the upstream HF processor; pass it through
    ``processor=...`` if eSurge / inference layers need it.
    """

    model_task: TaskType = TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION


class AutoStateForZeroShotImageClassification(BaseAutoEasyState):
    """Auto state factory for zero-shot image-classification models.

    Wraps :class:`AutoEasyDeLModelForZeroShotImageClassification` to produce
    an :class:`EasyDeLState`.
    """

    _base = AutoEasyDeLModelForZeroShotImageClassification


class AutoEasyDeLModelForImageClassification(BaseAutoEasyModel):
    """Auto loader for image-classification models.

    Loads modules registered under ``TaskType.IMAGE_CLASSIFICATION`` (for
    example the CLIP and SigLIP vision towers with a classification head),
    which map pixel values to ``num_labels`` logits.
    """

    model_task: TaskType = TaskType.IMAGE_CLASSIFICATION


class AutoStateForImageClassification(BaseAutoEasyState):
    """Auto state factory for image-classification models.

    Wraps :class:`AutoEasyDeLModelForImageClassification` to produce an
    :class:`EasyDeLState`.
    """

    _base = AutoEasyDeLModelForImageClassification


class AutoEasyDeLModelForSpeechSeq2Seq(BaseAutoEasyModel):
    """Auto loader for speech sequence-to-sequence models.

    Examples:

        >>> import jax
        >>> from easydel import AutoEasyDeLModelForSpeechSeq2Seq

        >>> model = AutoEasyDeLModelForSpeechSeq2Seq.from_pretrained(
        ...     pretrained_model_name_or_path="openai/whisper-large-v3-turbo",
        ...     auto_shard_model=True,
        ... )

        >>> model = AutoEasyDeLModelForSpeechSeq2Seq.from_pretrained(
        ...     pretrained_model_name_or_path="openai/whisper-large-v3-turbo",
        ...     sharding_axis_dims=(1, 1, 8, 1, 1, 1),
        ...     sharding_axis_names=("pp", "dp", "fsdp", "ep", "tp", "sp"),
        ...     device=jax.devices("cpu")[0],
        ...     from_torch=True,
        ... )
    """

    model_task: TaskType = TaskType.SPEECH_SEQUENCE_TO_SEQUENCE


class AutoStateForSpeechSeq2Seq(BaseAutoEasyState):
    """Auto state factory for speech-to-text seq2seq models.

    Wraps :class:`AutoEasyDeLModelForSpeechSeq2Seq` and produces an
    :class:`EasyDeLState`.
    """

    _base = AutoEasyDeLModelForSpeechSeq2Seq


class AutoEasyDeLModelForSeq2SeqLM(BaseAutoEasyModel):
    """Auto loader for text-to-text seq2seq models (encoder-decoder).

    Resolves the module registered under ``TaskType.SEQUENCE_TO_SEQUENCE`` —
    architectures that take text on the encoder side and generate text on the
    decoder side (T5, BART, mT5, …). Generation entry points expect the
    standard ``input_ids`` / ``decoder_input_ids`` contract.
    """

    model_task: TaskType = TaskType.SEQUENCE_TO_SEQUENCE


class AutoStateForSeq2SeqLM(BaseAutoEasyState):
    """Auto state factory for text-to-text seq2seq models.

    Wraps :class:`AutoEasyDeLModelForSeq2SeqLM`.
    """

    _base = AutoEasyDeLModelForSeq2SeqLM


class AutoEasyDeLModelForImageTextToText(BaseAutoEasyModel):
    """Auto loader for image-conditioned text generation models.

    Resolves the module registered under ``TaskType.IMAGE_TEXT_TO_TEXT``:
    multimodal models that take pixel inputs alongside a text prompt and
    emit text (LLaVA / Aya-Vision / Idefics-style). The vision tower's pixel
    contract and the language-side tokenizer follow the upstream HF
    processor; route it via ``processor=...`` so eSurge can reuse it.
    """

    model_task: TaskType = TaskType.IMAGE_TEXT_TO_TEXT


class AutoStateForImageTextToText(BaseAutoEasyState):
    """Auto state factory for image-conditioned text-generation models."""

    _base = AutoEasyDeLModelForImageTextToText


class AutoEasyDeLModelForSequenceClassification(BaseAutoEasyModel):
    """Auto loader for sequence-classification models.

    Resolves modules registered under ``TaskType.SEQUENCE_CLASSIFICATION``:
    a transformer backbone with a pooled classification head emitting
    ``num_labels`` logits per sequence. Use ``config_kwargs={"num_labels": N}``
    to override the head width at load time.
    """

    model_task: TaskType = TaskType.SEQUENCE_CLASSIFICATION


class AutoStateForImageSequenceClassification(BaseAutoEasyState):
    """Auto state factory for the sequence-classification task family.

    Despite the historical class name, this maps onto
    :class:`AutoEasyDeLModelForSequenceClassification` and is reused for
    any sequence-level classification head (text or image-conditioned).
    """

    _base = AutoEasyDeLModelForSequenceClassification


class AutoEasyDeLModelForEmbedding(BaseAutoEasyModel):
    """Auto loader for embedding models that produce dense vector representations.

    Loads models registered under ``TaskType.EMBEDDING`` and wraps them with
    pooling and optional L2 normalization for similarity-ready embeddings.
    Compatible with models like GTE-Qwen2, E5-Mistral, BGE, and others.
    """

    model_task: TaskType = TaskType.EMBEDDING


class AutoStateForEmbedding(BaseAutoEasyState):
    """Auto state factory for embedding models.

    Wraps :class:`AutoEasyDeLModelForEmbedding`.
    """

    _base = AutoEasyDeLModelForEmbedding


class AutoEasyDeLModel(BaseAutoEasyModel):
    """Auto loader for the generic text-only ``BASE_MODULE`` task.

    Returns the bare backbone (no LM head, no classification head) registered
    under ``TaskType.BASE_MODULE`` — useful for representation extraction or
    for callers that want to attach their own task head on top.
    """

    model_task: TaskType = TaskType.BASE_MODULE


class AutoState(BaseAutoEasyState):
    """Auto state factory for the generic ``BASE_MODULE`` task.

    Wraps :class:`AutoEasyDeLModel` and produces an :class:`EasyDeLState`.
    """

    _base = AutoEasyDeLModel


class AutoEasyDeLVisionModel(BaseAutoEasyModel):
    """Auto loader for vision-only backbones.

    Resolves modules registered under ``TaskType.BASE_VISION``: ViT-style
    encoders that consume ``[batch, channels, H, W]`` pixels (or
    ``[batch, num_patches, hidden]`` patch embeddings) and produce per-patch
    or pooled visual features without a language model attached.
    """

    model_task: TaskType = TaskType.BASE_VISION


class AutoStateVisionModel(BaseAutoEasyState):
    """Auto state factory for vision-only backbones.

    Wraps :class:`AutoEasyDeLVisionModel`.
    """

    _base = AutoEasyDeLVisionModel


class AutoEasyDeLAnyToAnyModel(BaseAutoEasyModel):
    """Auto loader for the generic ``ANY_TO_ANY`` task family.

    Catch-all factory for models that don't fit a fixed input/output modality
    pair (e.g. unified multimodal generators with text + image + audio
    streams). Resolves the module registered under ``TaskType.ANY_TO_ANY``.
    """

    model_task: TaskType = TaskType.ANY_TO_ANY


class AutoStateAnyToAnyModel(BaseAutoEasyState):
    """Auto state factory for the generic ``ANY_TO_ANY`` task family.

    Wraps :class:`AutoEasyDeLAnyToAnyModel` and produces an :class:`EasyDeLState`.
    """

    _base = AutoEasyDeLAnyToAnyModel
