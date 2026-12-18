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

"""Auto-discovery utilities for EasyDeL configurations and shard/gather plans."""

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
_shardgen_phase = partial(phase_timer, tag="AutoShardAndGatherFunctions")


def get_modules_by_type(
    model_type: str,
    task_type: TaskType,
) -> tuple[type[EasyDeLBaseConfig], type[EasyDeLBaseModule] | tp.Any]:
    """Resolve the registered ``(config_cls, module_cls)`` pair for ``(model_type, task_type)``."""
    registred_module = registry.get_module_registration(
        task_type=task_type,
        model_type=model_type,
    )
    return (registred_module.config, registred_module.module)


def is_flatten(pytree: dict):
    """Return True if ``pytree`` uses tuple-keyed flattened paths."""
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
    """Infer a registry ``TaskType`` from an already-loaded HuggingFace configuration."""
    get = config.get if isinstance(config, Mapping) else lambda name, default=None: getattr(config, name, default)
    architectures = get("architectures", None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    joined = " ".join(str(architecture) for architecture in architectures).lower()
    model_type = str(get("model_type", "") or "").lower()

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
    """Read ``config.json`` from a local path or HuggingFace Hub and infer its ``TaskType``."""
    try:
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
            try:
                from huggingface_hub import hf_hub_download

                config_path = hf_hub_download(
                    repo_id=model_name_or_path,
                    filename="config.json",
                    repo_type="model",
                )
                config = json.loads(ePath(config_path).read_text())
            except Exception as hf_error:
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
    """Factory for loading registered EasyDeL model configurations."""

    @staticmethod
    def bind_model_task(model_task: TaskType, architectures: list[str] | str):
        """Resolve ``TaskType.AUTO_BIND`` to the concrete task of the named EasyDeL class."""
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
        """Load and configure the registered :class:`EasyDeLBaseConfig` for a repo or path."""
        if pretrained_model_name_or_path is not None and not isinstance(pretrained_model_name_or_path, str):
            pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        _caller_partition_axis = partition_axis
        if partition_axis is None:
            partition_axis = PartitionAxis()
        from transformers import AutoConfig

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
                model_type = ovo_model_type
                config = hf_config
                architectures = hf_config.architectures
        except Exception:
            ...

        if isinstance(model_task, str) and not isinstance(model_task, TaskType):
            try:
                model_task = TaskType(model_task)
            except ValueError:
                resolved_task = normalize_task(model_task)
                if resolved_task is None:
                    raise ValueError(f"Unknown model_task {model_task!r}.") from None
                model_task = resolved_task
        if model_task == TaskType.AUTO_BIND:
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
    """Place a single checkpoint leaf onto ``target``, assembling from host on multi-process runs."""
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
    """Build MPMD-safe per-leaf shard/gather closures preserving per-stage ``NamedSharding`` submeshes."""
    replicated = replicated_named_sharding(mesh)

    def _resolve_target(ns):
        return ns if isinstance(ns, jax.sharding.NamedSharding) else replicated

    def _make_shard(ns):
        target = _resolve_target(ns)

        def _shard(x, _ns=target):
            if not hasattr(x, "shape"):
                return x
            return place_leaf_on_sharding(x, _ns)

        _shard._accepts_host_array = True  # type: ignore[attr-defined]
        return _shard

    def _make_gather(ns):
        del ns

        def _gather(x, _r=replicated):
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
    """Factory building per-leaf shard and gather closures for EasyDeL models."""

    @classmethod
    def from_config(
        cls,
        config: EasyDeLBaseConfig,
        flatten: bool = True,
        model_task: TaskType = TaskType.CAUSAL_LM,
        depth_target: list[str] | None = None,
    ):
        """Generate shard and gather functions via ``module.lazy_init`` from ``config``."""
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
        """Derive MPMD-aware shard/gather functions from an already lazy-initialized model."""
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
        """Generate replicated shard and gather functions directly from ``params`` and ``mesh``."""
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
        """Generate shard and gather functions for a pretrained model name or path."""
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
