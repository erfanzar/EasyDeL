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
"""Auto-discovery utilities for EasyDeL configurations and shard/gather plans.

This module exposes:

- :func:`get_modules_by_type` — resolve ``(config_cls, module_cls)`` from a
  registered ``model_type`` and :class:`TaskType`.
- :func:`infer_task_from_config` — infer a :class:`TaskType` from an already-loaded
  HuggingFace configuration mapping or object.
- :func:`infer_task_from_hf_config` — read a HuggingFace ``config.json`` (local
  or hub) and infer its :class:`TaskType`.
- :func:`normalize_task` — normalize loose strings/aliases to :class:`TaskType`.
- :class:`AutoEasyDeLConfig` — load the correct ``EasyDeLBaseConfig`` subclass
  for a HuggingFace identifier or local path.
- :class:`AutoShardAndGatherFunctions` — build per-leaf shard/gather closures
  from a config, a lazy-initialized module, or raw params + mesh; used to move
  HF/PyTorch tensors onto the JAX device mesh and back.
"""

import json
import typing as tp
from collections.abc import Callable, Mapping, Sequence
from functools import partial

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.paths import ePath
from jax.sharding import PartitionSpec
from spectrax import PartitionAxis, make_shard_and_gather_fns

from easydel.infra.base_module import EasyDeLBaseConfig, EasyDeLBaseModule
from easydel.infra.etils import EasyDeLBackends, EasyDeLPlatforms
from easydel.infra.factory import TASK_ALIASES as TASK_ALIASES
from easydel.infra.factory import TaskType, registry
from easydel.infra.factory import normalize_task as normalize_task
from easydel.infra.sharding import MeshLike, replicated_named_sharding
from easydel.utils.instrumentation import phase_timer
from easydel.utils.traversals import flatten_dict, unflatten_dict

logger = get_logger(name=__name__)

# Tagged variant of the shared phase timer; preserves the prior log prefix
# (``[AutoShardAndGatherFunctions] ...``) at every existing call site.
_shardgen_phase = partial(phase_timer, tag="AutoShardAndGatherFunctions")


def get_modules_by_type(
    model_type: str,
    task_type: TaskType,
) -> tuple[type[EasyDeLBaseConfig], type[EasyDeLBaseModule] | tp.Any]:
    """Resolve a registered ``(config, module)`` pair for ``(model_type, task)``.

    Looks the registration up in :data:`easydel.infra.factory.registry`, the
    same registry populated by :func:`register_config` and
    :func:`register_module` decorators on each model file.

    Args:
        model_type (str): HuggingFace-style ``model_type`` string (e.g.
            ``"llama"``, ``"deepseek_v3"``).
        task_type (TaskType): Task slot to fetch (``CAUSAL_LM``,
            ``SEQUENCE_CLASSIFICATION``, …).

    Returns:
        tuple: ``(config_cls, module_cls)`` — for example,
        ``(LlamaConfig, LlamaForCausalLM)``.

    Raises:
        KeyError: If no registration exists for the requested pair.
    """
    registred_module = registry.get_module_registration(
        task_type=task_type,
        model_type=model_type,
    )
    return (registred_module.config, registred_module.module)


def is_flatten(pytree: dict):
    """Detect whether ``pytree`` is in the flattened-keys form used here.

    The shard/gather code paths above represent pytrees in two equivalent
    layouts: nested dicts (``{"layers": {"0": {"q_proj": ...}}}``) and
    flattened dicts whose keys are tuples of path components
    (``{("layers", "0", "q_proj"): ...}``). The check inspects the first key
    only — both flatten / unflatten in this module guarantee homogeneous keys.

    Args:
        pytree (dict): Either a nested or flattened pytree dict.

    Returns:
        bool: ``True`` if the first key is a ``tuple`` (flattened form),
        ``False`` otherwise.
    """
    mpl = next(iter(pytree.keys()))
    return True if isinstance(mpl, tuple) else False


IMAGE_TEXT_TO_TEXT_MODEL_TYPES = frozenset(
    {
        "aya_vision",
        "gemma3",
        "gemma4",
        "glm4v",
        "glm4v_moe",
        "glm46v",
        "hunyuan_vl",
        "idefics",
        "idefics2",
        "inkling2",
        "inkling2_loop",
        "internvl",
        "kimi_vl",
        "llava",
        "llama4",
        "minimax_m3_vl",
        "mistral3",
        "muse_glimmer",
        "paligemma",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen2vl",
        "qwen2_5vl",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen4_exp",
        "qwen4_moe",
    }
)


def infer_task_from_config(
    config: Mapping[str, tp.Any] | tp.Any,
    *,
    conditional_generation_task: TaskType = TaskType.IMAGE_TEXT_TO_TEXT,
) -> TaskType | None:
    """Infer a registry task from an already-loaded HuggingFace configuration.

    Examines all architectures as well as ``model_type`` and
    ``is_encoder_decoder`` without loading weights, executing remote code, or
    accessing the network. Specific multimodal/speech families take precedence
    over generic language-model architecture names and encoder-decoder flags.

    Args:
        config: A configuration mapping or an object such as ``PretrainedConfig``.
        conditional_generation_task: Task for an otherwise ambiguous
            ``ForConditionalGeneration`` architecture. Defaults to image-to-text
            for compatibility with ``infer_task_from_hf_config``. Conversion
            callers that historically treated this ambiguous name as a causal
            LM may pass ``TaskType.CAUSAL_LM``; specific families and explicit
            encoder-decoder configurations are unaffected.

    Returns:
        Inferred registry ``TaskType``, or ``None`` when no supported task can
        be identified. Callers may apply their own causal-LM fallback.
    """
    get = config.get if isinstance(config, Mapping) else lambda name, default=None: getattr(config, name, default)
    architectures = get("architectures", None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    joined = " ".join(str(architecture) for architecture in architectures).lower()
    model_type = str(get("model_type", "") or "").lower()

    # Explicit tower/task architectures must win over dual-encoder family defaults.
    if "forimageclassification" in joined:
        return TaskType.IMAGE_CLASSIFICATION
    if "cliptextmodelwithprojection" in joined:
        return TaskType.EMBEDDING
    if model_type in {"clip", "siglip"}:
        return TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION
    if "omni" in joined:
        return TaskType.ANY_TO_ANY
    if (
        any(marker in joined for marker in ("forspeechseq2seq", "whisper"))
        or model_type in {"whisper", "speech2text", "speech_to_text", "speech-to-text"}
        or ("forconditionalgeneration" in joined and any(marker in model_type for marker in ("whisper", "speech2text")))
    ):
        return TaskType.SPEECH_SEQUENCE_TO_SEQUENCE
    if (
        any(marker in joined for marker in ("forimagetexttotext", "vision2seq"))
        or model_type in IMAGE_TEXT_TO_TEXT_MODEL_TYPES
    ):
        return TaskType.IMAGE_TEXT_TO_TEXT
    if get("is_encoder_decoder", False) or "forseq2seqlm" in joined:
        return TaskType.SEQUENCE_TO_SEQUENCE
    if "zeroshotimageclassification" in joined:
        return TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION
    if "sequenceclassification" in joined:
        return TaskType.SEQUENCE_CLASSIFICATION
    if "foraudioclassification" in joined:
        return TaskType.AUDIO_CLASSIFICATION
    if "forembedding" in joined or "forsentenceembedding" in joined:
        return TaskType.EMBEDDING
    if "fordiffusionlm" in joined or "diffusion" in model_type:
        return TaskType.DIFFUSION_LM
    if "causallm" in joined:
        return TaskType.CAUSAL_LM
    if "forconditionalgeneration" in joined:
        return conditional_generation_task
    if model_type == "clip_text_model":
        return TaskType.BASE_MODULE
    if "vision" in model_type or "clip" in model_type:
        return TaskType.BASE_VISION
    return None


def infer_task_from_hf_config(model_name_or_path: str) -> TaskType | None:
    """Infer task type from HuggingFace model config without downloading the model.

    Fetches the config.json from HuggingFace Hub and determines the task type
    based on the model architecture. Supports gated models through HF authentication.

    Args:
        model_name_or_path: HuggingFace model ID or local path

    Returns:
        Inferred TaskType, or None if unable to determine (will trigger fallback to CAUSAL_LM)

    Example:
        >>> infer_task_from_hf_config("meta-llama/Llama-2-7b")
        <TaskType.CAUSAL_LM: 'causal-language-model'>
        >>> infer_task_from_hf_config("Qwen/Qwen2-VL-7B")
        <TaskType.IMAGE_TEXT_TO_TEXT: 'image-text-to-text'>
    """
    try:
        # Try loading from local path first
        local_path = ePath(model_name_or_path)
        if local_path.is_dir():
            config_file = local_path / "config.json"
            if config_file.exists():
                config = json.loads(config_file.read_text())
            else:
                logger.warning(
                    f"No config.json found in local path: {model_name_or_path}. Task type will fallback to CAUSAL_LM."
                )
                return None
        else:
            # Try using huggingface_hub first (handles authentication for gated models)
            try:
                from huggingface_hub import hf_hub_download

                config_path = hf_hub_download(
                    repo_id=model_name_or_path,
                    filename="config.json",
                    repo_type="model",
                )
                config = json.loads(ePath(config_path).read_text())
            except Exception as hf_error:
                # Fallback to requests (for non-gated models)
                try:
                    import requests
                except ImportError:
                    logger.warning(
                        f"Cannot fetch config for {model_name_or_path}: "
                        f"Neither huggingface_hub nor requests library available. "
                        f"Task type will fallback to CAUSAL_LM."
                    )
                    return None

                config_url = f"https://huggingface.co/{model_name_or_path}/raw/main/config.json"
                try:
                    response = requests.get(config_url, timeout=10)
                    response.raise_for_status()
                    config = response.json()
                except requests.exceptions.RequestException as req_error:
                    # Check if it's a gated model (401 error)
                    if "401" in str(hf_error) or "gated" in str(hf_error).lower():
                        logger.warning(
                            f"Cannot access config for {model_name_or_path}: Model is gated and requires authentication. "
                            f"Run 'huggingface-cli login' to authenticate. Task type will fallback to CAUSAL_LM."
                        )
                    else:
                        logger.warning(
                            f"Failed to fetch config for {model_name_or_path}. "
                            f"Task type will fallback to CAUSAL_LM. Error: {req_error}"
                        )
                    return None

        task = infer_task_from_config(config)
        if task is None:
            logger.warning(
                f"Could not map configuration for {model_name_or_path} to a TaskType. "
                f"Task type will fallback to CAUSAL_LM."
            )
        return task

    except Exception as e:
        logger.warning(
            f"Unexpected error inferring task for {model_name_or_path}: {e}. Task type will fallback to CAUSAL_LM."
        )
        return None


class AutoEasyDeLConfig:
    """Factory class for automatically loading EasyDeL model configurations.

    Provides ``from_pretrained`` to load a model config from a HuggingFace Hub
    identifier or local checkpoint path, automatically resolving the correct
    config class based on the model type and task. Supports auto-binding of
    task types from model architectures, sharding configuration, and
    conversion from PyTorch configs.

    Example::

        config = AutoEasyDeLConfig.from_pretrained(
            "meta-llama/Llama-2-7b",
            sharding_axis_dims=(1, 1, -1, 1, 1, 1),
        )
    """

    @staticmethod
    def bind_model_task(model_task: TaskType, architectures: list[str] | str):
        """Resolve ``TaskType.AUTO_BIND`` to the concrete task of an EasyDeL class.

        When ``model_task`` is :attr:`TaskType.AUTO_BIND`, looks up the named
        architecture in the top-level ``easydel`` namespace and returns its
        ``_model_task``. Otherwise returns ``model_task`` unchanged.

        Args:
            model_task (TaskType): Requested task. ``AUTO_BIND`` triggers lookup;
                any other value is returned as-is.
            architectures (list[str] | str): HF architecture name(s) from the
                model config. A list must contain exactly one entry.

        Returns:
            TaskType: The resolved task type.

        Raises:
            AssertionError: If ``architectures`` is a list of length != 1, or
                if the architecture name cannot be resolved on ``easydel``.
        """
        if model_task == TaskType.AUTO_BIND:
            if isinstance(architectures, list):
                assert len(architectures) == 1, "AutoBind is not supported for multi architecture loading!"
                architectures = architectures[0]
            import easydel as ed

            module_class: EasyDeLBaseModule = getattr(ed, architectures, None)
            assert module_class is not None, f"we couldn't find {architectures} in easydel collections!"
            model_task = module_class._model_task
        return model_task

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        sharding_axis_dims: Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: Sequence[int] | None = None,
        sharding_axis_names: Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        model_task: TaskType = TaskType.AUTO_BIND,
        from_torch: bool = False,
        trust_remote_code: bool | None = None,
        **kwargs,
    ) -> EasyDeLBaseConfig:
        """Load and finalize an :class:`EasyDeLBaseConfig` for a HF identifier or local path.

        Pipeline:

        1. Read the upstream HF ``config.json`` (via ``EasyDeLBaseConfig`` or
           ``transformers.AutoConfig``, depending on ``from_torch``).
        2. Cross-check against the ``trust_remote_code`` HF config in case the
           dynamic ``model_type`` differs from the static one.
        3. Resolve ``model_task`` (``AUTO_BIND`` infers it from
           ``architectures[0]``; otherwise the value is honoured as-is).
        4. Look up the registered EasyDeL config class via
           :func:`get_modules_by_type` and reload through it so
           model-specific defaults run.
        5. Apply ``add_basic_configurations`` to attach the mesh / sharding
           layout, then splat ``**kwargs`` as attribute overrides.

        Args:
            pretrained_model_name_or_path (str): HF Hub repo id or local
                directory containing a ``config.json``.
            sharding_axis_dims (Sequence[int], optional): Mesh shape across
                ``(pp, dp, fsdp, ep, tp, sp)``. Defaults to
                ``(1, 1, -1, 1, 1, 1)``.
            sharding_dcn_axis_dims (Sequence[int] | None, optional): Optional
                outer DCN mesh shape. Defaults to ``None``.
            sharding_axis_names (Sequence[str], optional): Axis names paired
                with ``sharding_axis_dims``.
            partition_axis (PartitionAxis | None, optional): Per-tensor
                sharding policy; default :class:`PartitionAxis` is used when
                ``None``.
            backend (EasyDeLBackends | None, optional): Custom-kernel backend
                hint forwarded to the config.
            platform (EasyDeLPlatforms | None, optional): Target platform
                hint forwarded to the config.
            model_task (TaskType, optional): Task slot to register against.
                ``AUTO_BIND`` triggers architecture-based inference. Defaults
                to ``TaskType.AUTO_BIND``.
            from_torch (bool, optional): Bypass the EasyDeL config registry and
                read with ``transformers.AutoConfig`` directly. Defaults to
                ``False``.
            trust_remote_code (bool | None, optional): Whether ``transformers`` may execute Python code shipped
                with the Hub repo (``auto_map``) while cross-checking the config. ``None`` is treated as
                ``False``. When given explicitly it is also recorded on the returned config. Defaults to ``None``.
            **kwargs: Additional attributes copied onto the resulting config
                via ``setattr`` (overrides any value set above). Hub options
                ``subfolder``, ``cache_dir``, ``force_download``, ``local_files_only``,
                ``token``, ``revision`` and ``proxies`` are forwarded to each
                configuration-loading stage, but are not stored as config attributes.

        Returns:
            EasyDeLBaseConfig: The fully resolved, mesh-aware model config.

        Note:
            Step 1 reads ``model_type`` and ``architectures`` off the raw JSON
            rather than instantiating the generic base config, because picking
            the concrete class only needs those two strings. Instantiating the
            base config first ran ``transformers``' generic validators against a
            model-SPECIFIC config -- DeepSeek-V4's ``mlp_layer_types`` is
            ``["hash_moe", ...]``, which the generic ``validate_layer_type``
            rejects, so EasyDeL could not read back a config it had just
            written. The class resolved in step 4 loads it properly, with the
            family's own validation.
        """
        if pretrained_model_name_or_path is not None and not isinstance(pretrained_model_name_or_path, str):
            pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        _caller_partition_axis = partition_axis
        if partition_axis is None:
            partition_axis = PartitionAxis()
        from transformers import AutoConfig

        # Every resolution stage must read the same checkpoint metadata. In
        # particular, a root config must never shadow a selected subfolder.
        config_loading_kwargs = {
            name: kwargs[name]
            for name in ("subfolder", "cache_dir", "force_download", "local_files_only", "token", "revision", "proxies")
            if name in kwargs
        }
        if from_torch:
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=bool(trust_remote_code),
                **config_loading_kwargs,
            )
            model_type: str = config.model_type
            architectures = config.architectures
        else:
            config_dict, _ = EasyDeLBaseConfig.get_config_dict(pretrained_model_name_or_path, **config_loading_kwargs)
            config = None
            model_type: str = config_dict.get("model_type", "") or ""
            architectures = config_dict.get("architectures")

        def _registered(candidate: str) -> bool:
            return bool(candidate) and any(candidate in models for models in registry.task_registry.values())

        if not _registered(model_type):
            # Generic base-class loads can lose the concrete model_type
            # (nested-config models like dbrx serialize sub-configs whose
            # model_type is empty); the raw config.json field is
            # authoritative for natively-saved checkpoints.
            try:
                from transformers import PretrainedConfig

                config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path, **config_loading_kwargs)
                raw_model_type = config_dict.get("model_type", "")
                if _registered(raw_model_type):
                    model_type = raw_model_type
            except Exception:
                ...

        try:
            hf_config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=bool(trust_remote_code),
                **config_loading_kwargs,
            )
            ovo_model_type: str = hf_config.model_type

            if model_type != ovo_model_type and not _registered(model_type):
                # Trust the transformers resolution only when the native
                # lookup would fail anyway: transformers can remap types
                # EasyDeL supports natively (e.g. v5.5 resolves a saved
                # "mistral" config to MinistralConfig/"ministral", which
                # would break the registry lookup below).
                model_type = ovo_model_type
                config = hf_config
                architectures = hf_config.architectures
        except Exception:
            ...

        if isinstance(model_task, str) and not isinstance(model_task, TaskType):
            # Accept loose task strings ("causal_lm", "seq2seq", ...) as documented by ``normalize_task``.
            try:
                model_task = TaskType(model_task)
            except ValueError:
                resolved_task = normalize_task(model_task)
                if resolved_task is None:
                    raise ValueError(f"Unknown model_task {model_task!r}.") from None
                model_task = resolved_task
        if model_task == TaskType.AUTO_BIND:
            # Infer from the metadata already resolved with the selected Hub
            # options rather than reading the checkpoint root again.
            model_task = infer_task_from_config(config if config is not None else config_dict) or TaskType.CAUSAL_LM
        config_class = get_modules_by_type(
            model_type,
            cls.bind_model_task(model_task, architectures),
        )[0]
        extra_kwargs = {k: v for k, v in kwargs.items() if k not in config_loading_kwargs}
        init_flag_kwargs = {
            k: extra_kwargs[k]
            for k in ("linear_attention_merged_split_proj", "linear_attention_separate_proj")
            if k in extra_kwargs
        }
        if init_flag_kwargs.get("linear_attention_merged_split_proj") and init_flag_kwargs.get(
            "linear_attention_separate_proj"
        ):
            raise ValueError(
                "linear_attention_separate_proj and linear_attention_merged_split_proj are mutually exclusive"
            )
        if (
            init_flag_kwargs.get("linear_attention_merged_split_proj") is True
            and "linear_attention_separate_proj" not in init_flag_kwargs
        ):
            init_flag_kwargs["linear_attention_separate_proj"] = False
        elif (
            init_flag_kwargs.get("linear_attention_separate_proj") is True
            and "linear_attention_merged_split_proj" not in init_flag_kwargs
        ):
            init_flag_kwargs["linear_attention_merged_split_proj"] = False
        is_composite_config = bool(getattr(config_class, "sub_configs", None))
        if is_composite_config:
            config = config_class.from_pretrained(pretrained_model_name_or_path, **config_loading_kwargs)
            if init_flag_kwargs:
                text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else None
                targets = [config]
                if text_cfg is not None and text_cfg is not config:
                    targets.append(text_cfg)
                for target_cfg in targets:
                    for flag_name, flag_val in init_flag_kwargs.items():
                        setattr(target_cfg, flag_name, bool(flag_val))
                    if getattr(target_cfg, "linear_attention_separate_proj", False) and getattr(
                        target_cfg, "linear_attention_merged_split_proj", False
                    ):
                        raise ValueError(
                            "linear_attention_separate_proj and linear_attention_merged_split_proj "
                            "are mutually exclusive"
                        )
        else:
            config = config_class.from_pretrained(
                pretrained_model_name_or_path, **config_loading_kwargs, **init_flag_kwargs
            )
        if hasattr(config, "attach_custom_arguments"):
            config.attach_custom_arguments()

        basic_cfg_kwargs: dict[str, tp.Any] = {
            "sharding_axis_dims": sharding_axis_dims,
            "sharding_dcn_axis_dims": sharding_dcn_axis_dims,
            "sharding_axis_names": sharding_axis_names,
            "backend": backend,
            "platform": platform,
        }
        if "partition_axis" not in extra_kwargs and (
            _caller_partition_axis is not None or "axis_policy" not in extra_kwargs
        ):
            basic_cfg_kwargs["partition_axis"] = partition_axis
        if "axis_policy" in extra_kwargs:
            basic_cfg_kwargs["axis_policy"] = extra_kwargs["axis_policy"]
        if "partition_axis" in extra_kwargs:
            basic_cfg_kwargs["partition_axis"] = extra_kwargs["partition_axis"]
        config.add_basic_configurations(**basic_cfg_kwargs)
        if trust_remote_code is not None:
            config.trust_remote_code = trust_remote_code
        for k, v in extra_kwargs.items():
            if k not in ("axis_policy", "partition_axis", *init_flag_kwargs):
                setattr(config, k, v)

        return config


def place_leaf_on_sharding(
    x: tp.Any,
    target: jax.sharding.Sharding,
    *,
    from_host: bool | None = None,
) -> jax.Array:
    """Place one checkpoint leaf on ``target``.

    On multi-process runs a leaf that is local to this process (a host array, or a device array living on one local
    device) is assembled from host memory one addressable shard at a time. ``jax.device_put`` of such a leaf onto a
    global sharding lowers to an identity program whose temporaries can exceed HBM for vocab-sized tensors
    (issue #290); building from host never puts the full tensor on any device.

    Args:
        x: Array-like leaf.
        target: Destination sharding.
        from_host: Force (``True``) or skip (``False``) the host-assembly path; ``None`` uses it exactly when the
            run spans several processes and ``x`` is not already a global array.

    Returns:
        The leaf placed on ``target``.
    """
    if from_host is None:
        is_global = isinstance(x, jax.Array) and not x.is_fully_addressable
        from_host = jax.process_count() > 1 and not is_global
    if not from_host:
        return jax.device_put(x, target)
    host = x if isinstance(x, np.ndarray) else np.asarray(jax.device_get(x))
    return jax.make_array_from_callback(host.shape, target, lambda index: host[index])


def _shard_gather_fns_from_named_shardings(
    named_shardings: tp.Any,
    mesh: MeshLike,
) -> tuple[tp.Any, tp.Any]:
    """Build per-leaf shard/gather closures from a tree of ``NamedShardings``.

    MPMD-safe analogue of :func:`spectrax.make_shard_and_gather_fns`: the
    spectrax helper rebinds every leaf to the *full* mesh inside its
    ``_named`` wrapper, which collapses per-stage submeshes.  This helper
    trusts the per-leaf NamedShardings as-is, so PP placements (where each
    leaf may live on a different submesh) survive.
    """
    replicated = replicated_named_sharding(mesh)

    def _resolve_target(ns):
        """Pick the placement to use for one leaf of the sharding tree.

        Args:
            ns: The leaf entry from the input ``named_shardings`` tree —
                typically a ``jax.sharding.NamedSharding``, ``None``, or a
                ``SingleDeviceSharding``.

        Returns:
            jax.sharding.NamedSharding: ``ns`` unchanged when it is already a
            ``NamedSharding`` (preserves any PP-stage submesh placement);
            otherwise a fully replicated sharding over ``mesh``.
        """
        # NamedSharding -> trust it (PP-stage submesh preserved).
        # None / SingleDeviceSharding / anything else -> replicate to the mesh.
        return ns if isinstance(ns, jax.sharding.NamedSharding) else replicated

    def _make_shard(ns):
        """Build a per-leaf shard closure that ``device_put``s to ``ns``.

        Args:
            ns: The leaf entry from the sharding tree, forwarded to
                :func:`_resolve_target` to derive the actual placement.

        Returns:
            Callable[[Any], Any]: A function ``_shard(x)`` that calls
            ``jax.device_put(x, target)`` when ``x`` looks like an array
            (has a ``shape`` attribute) and returns ``x`` unchanged
            otherwise.
        """
        target = _resolve_target(ns)

        def _shard(x, _ns=target):
            """Shard one parameter onto the resolved target placement.

            Args:
                x: A parameter leaf (array or anything else).
                _ns: Bound default — the resolved target NamedSharding.

            Returns:
                The array placed on ``_ns``, or ``x`` unchanged if it is
                not array-like (no ``shape`` attribute).
            """
            if not hasattr(x, "shape"):
                return x
            return place_leaf_on_sharding(x, _ns)

        # Signal to StateDictConverter that this shard closure slices host
        # NumPy arrays directly onto the target sharding without an
        # intermediate unsharded copy on device 0.
        _shard._accepts_host_array = True  # type: ignore[attr-defined]
        return _shard

    def _make_gather(ns):
        """Build a per-leaf gather closure that replicates onto the full mesh.

        Args:
            ns: The leaf entry from the sharding tree (ignored — every gather
                replicates to the full mesh).

        Returns:
            Callable[[Any], Any]: A function ``_gather(x)`` that calls
            ``jax.device_put(x, replicated)`` for array-like inputs and
            returns ``x`` unchanged otherwise.
        """
        # Always replicate to the full mesh on gather, regardless of input sharding.
        del ns

        def _gather(x, _r=replicated):
            """Gather one parameter back to the fully replicated mesh sharding.

            Args:
                x: A parameter leaf (array or anything else).
                _r: Bound default — the fully replicated NamedSharding.

            Returns:
                The array placed on ``_r``, or ``x`` unchanged if it is
                not array-like (no ``shape`` attribute).
            """
            return jax.device_put(x, _r) if hasattr(x, "shape") else x

        return _gather

    is_leaf = lambda x: isinstance(x, jax.sharding.Sharding) or x is None  # noqa: E731
    shard_fns = jax.tree_util.tree_map(_make_shard, named_shardings, is_leaf=is_leaf)
    gather_fns = jax.tree_util.tree_map(_make_gather, named_shardings, is_leaf=is_leaf)
    return shard_fns, gather_fns


def _add_parameter_collection_aliases(fns: Mapping[tp.Any, tp.Any]) -> dict[tp.Any, tp.Any]:
    """Add ``parameters``-stripped aliases for HF conversion key tuples."""
    aliased = dict(fns)
    for key, fn in tuple(fns.items()):
        if isinstance(key, tuple) and len(key) > 1 and key[0] == "parameters":
            aliased.setdefault(key[1:], fn)
    return aliased


class AutoShardAndGatherFunctions:
    """Factory of per-leaf shard / gather closures for an EasyDeL model.

    Used during checkpoint loading to move HF / PyTorch tensors onto the JAX
    device mesh (``shard_fns``) and during checkpoint saving / extraction to
    pull them back to the host (``gather_fns``). The closures are organised in
    a pytree mirroring the model's parameter pytree, optionally flattened to a
    ``{(path,): fn}`` dict via :func:`is_flatten`.

    Three entry points cover the common loading flows:

    * :meth:`from_config` — given an :class:`EasyDeLBaseConfig`, performs a
      full ``module.lazy_init`` to derive shapes/shardings (slow on large
      models but the most common path).
    * :meth:`from_model` — cheap path when a ``lazy_init`` already happened;
      resolves the intended metadata-driven ``NamedSharding`` for each
      Variable, preserving pipeline-stage submeshes (MPMD-safe).
    * :meth:`from_params` — derive from raw params + a mesh, replicating
      every leaf with a default ``PartitionSpec()``.

    See also :func:`_shard_gather_fns_from_named_shardings` for the MPMD-aware
    builder used internally.
    """

    @classmethod
    def from_config(
        cls,
        config: EasyDeLBaseConfig,
        flatten: bool = True,
        model_task: TaskType = TaskType.CAUSAL_LM,
        depth_target: list[str] | None = None,
    ):
        """
        Generates shard and gather functions based on a provided `EasyDeLBaseConfig` object.

        Args:
            config: An `EasyDeLBaseConfig` object containing the model configuration.
            flatten: Whether to flatten the shard and gather functions. Defaults to True.
                        model_task (TaskType): Task type of model load and find.
            depth_target: Pad the sharding to depth, for example make {params:tensor} with
                depth_target = ["row"] to {row:{params:tensor}}. Defaults to None.

        Returns:
            A tuple containing the shard and gather functions.

        Note:
            This performs a full ``module.lazy_init`` to derive parameter
            shapes. For large models that lazy_init dominates the cost
            (often minutes for 27B+). If you already have a lazy-initialized
            model instance, prefer :meth:`from_model` to avoid the duplicate
            traversal.
        """
        _, module = get_modules_by_type(config.model_type, model_task)
        with _shardgen_phase("from_config: module.lazy_init"):
            model = module.lazy_init(config=config, rngs=spx.Rngs(0))
        return cls.from_model(model, flatten=flatten)

    @classmethod
    def from_model(
        cls,
        model: EasyDeLBaseModule,
        flatten: bool = True,
    ):
        """Derive shard/gather functions from an already lazy-initialized model.

        This is the cheap path used by ``from_pretrained`` after it has
        already paid the lazy_init cost — it avoids running ``lazy_init`` a
        second time just to compute parameter shapes.

        Uses the MPMD-aware path: resolve the model's metadata-derived
        sharding tree instead of reading the lazy arrays' current placement.
        Lazy-initialized parameters commonly start on a single default device,
        and using that live placement would make checkpoint loading keep large
        weights unsharded.
        """
        with _shardgen_phase("from_model: resolve_sharding_for_tree"):
            named_shardings = model.resolve_sharding_for_tree(model.graphstate_shape).raw()
        with _shardgen_phase("from_model: build per-leaf shard/gather fns"):
            shard_fns, gather_fns = _shard_gather_fns_from_named_shardings(named_shardings, model.mesh)

        if flatten and not is_flatten(shard_fns):
            gather_fns = flatten_dict(gather_fns)
            shard_fns = flatten_dict(shard_fns)
            gather_fns = _add_parameter_collection_aliases(gather_fns)
            shard_fns = _add_parameter_collection_aliases(shard_fns)
        elif not flatten and is_flatten(shard_fns):
            gather_fns = unflatten_dict(gather_fns)
            shard_fns = unflatten_dict(shard_fns)

        return shard_fns, gather_fns

    @staticmethod
    def from_params(params, mesh):
        """
        Generates shard and gather functions directly from model parameters and a mesh.

        Args:
            params: The model parameters (pytree) to generate functions for.
            mesh: The JAX device mesh to use for sharding.

        Returns:
            A tuple containing the shard and gather functions.
        """
        partition_specs = jax.tree_util.tree_map(lambda x: PartitionSpec() if hasattr(x, "shape") else None, params)
        return make_shard_and_gather_fns(
            partition_specs=partition_specs,
            mesh=mesh,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        sharding_axis_dims: Sequence[int] = (1, 1, -1, 1, 1, 1),
        sharding_dcn_axis_dims: Sequence[int] | None = None,
        sharding_axis_names: Sequence[str] = ("pp", "dp", "fsdp", "ep", "tp", "sp"),
        partition_axis: PartitionAxis | None = None,
        backend: EasyDeLBackends | None = None,
        platform: EasyDeLPlatforms | None = None,
        flatten: bool = True,
        config_kwargs: Mapping[str, tp.Any] | None = None,
        model_task: TaskType = TaskType.CAUSAL_LM,
        from_torch: bool = False,
        trust_remote_code: bool = False,
    ) -> tuple[Mapping[str, Callable], Mapping[str, Callable]]:
        """
        Generates shard and gather functions based on a pretrained model name or path.

        Args:
            pretrained_model_name_or_path: The name or path of the pretrained model.
            sharding_axis_dims: The dimensions of the sharding axes. Defaults to (1, 1, -1, 1, 1, 1).
            sharding_axis_names: The names of the sharding axes. Defaults to ("pp", "dp", "fsdp",  "ep", "tp", "sp").
            partition_axis (PartitionAxis) : PartitionAxis is new module used for partitioning arrays in easydel.
            backend: The backend to use for custom kernels. Defaults to None.
            flatten: Whether to flatten the shard and gather functions. Defaults to True.
            config_kwargs: Additional keyword arguments to pass to the `AutoEasyDeLConfig` constructor. Defaults to None.
                        model_task (TaskType): Task type of model load and find.
                        from_torch: should config be loaded from torch models or not.
            trust_remote_code (bool): whenever to trust remote code loaded from HF.
        Returns:
            A tuple containing the shard and gather functions.
        """
        if pretrained_model_name_or_path is not None and not isinstance(pretrained_model_name_or_path, str):
            pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        cfg_kwargs = dict(config_kwargs) if config_kwargs is not None else {}
        if partition_axis is None and "axis_policy" not in cfg_kwargs and "partition_axis" not in cfg_kwargs:
            partition_axis = PartitionAxis()
        _explicit_keys = {
            "sharding_axis_dims",
            "sharding_dcn_axis_dims",
            "sharding_axis_names",
            "partition_axis",
            "backend",
            "platform",
            "from_torch",
            "trust_remote_code",
            "model_task",
        }
        forwarded_cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k not in _explicit_keys}
        resolved_model_task = cfg_kwargs.get("model_task", model_task)
        config = AutoEasyDeLConfig.from_pretrained(
            pretrained_model_name_or_path,
            sharding_axis_dims=cfg_kwargs.get("sharding_axis_dims", sharding_axis_dims),
            sharding_dcn_axis_dims=cfg_kwargs.get("sharding_dcn_axis_dims", sharding_dcn_axis_dims),
            sharding_axis_names=cfg_kwargs.get("sharding_axis_names", sharding_axis_names),
            partition_axis=cfg_kwargs.get("partition_axis", partition_axis),
            backend=cfg_kwargs.get("backend", backend),
            platform=cfg_kwargs.get("platform", platform),
            from_torch=cfg_kwargs.get("from_torch", from_torch),
            trust_remote_code=cfg_kwargs.get("trust_remote_code", trust_remote_code),
            model_task=resolved_model_task,
            **forwarded_cfg_kwargs,
        )
        return cls.from_config(  # pyright: ignore[reportReturnType]
            config=config,
            flatten=flatten,
            model_task=resolved_model_task,
        )
