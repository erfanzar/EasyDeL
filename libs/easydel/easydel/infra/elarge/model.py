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

"""eLargeModel - unified facade for configuring, training, serving, and evaluating EasyDeL models."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import os
import re
import socket
import threading
import time
import typing
from collections.abc import Mapping
from typing import Any, NotRequired, Unpack

from eformer.loggings import get_logger
from eformer.paths import ePath, ePathLike
from transformers import AutoTokenizer

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.factory import TaskType
from easydel.utils.instrumentation import phase_timer

from .benchmarking import (
    is_benchmark_config_like,
    normalize_benchmark_configs,
    run_lm_eval_with_esurge,
)
from .builders import (
    _extract_dataset_name,
    build_dataset,
    build_esurge,
    build_model,
    build_sharded_source,
    normalize_esurge_sections,
    to_data_mixture_kwargs,
    to_esurge_kwargs,
    to_from_pretrained_kwargs,
    to_load_state_kwargs,
)
from .processing import (
    clone_config,
    load_elm_config,
    make_serializable,
    materialize_base_config,
    normalize,
    resolve_task,
    save_elm_config,
    validate,
    write_text_atomic,
)
from .types import (
    ELARGE_ONLY_TRAINER_KEYS,
    BenchmarkConfig,
    EvalKwargs,
    eLMConfig,
    get_trainer_class,
    get_training_arguments_class,
    normalize_trainer_config,
)
from .types.training import ELARGE_ENVIRONMENT_TRAINER_KEYS, _normalize_trainer_type

if typing.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data import WriteStats
    from easydel.data.core.protocols import ShardedDataSource
    from easydel.data.transforms import ExpandTransform, Transform
    from easydel.inference import eSurge
    from easydel.inference.reasoning.abstract_reasoning import ReasoningParserName
    from easydel.inference.tools.abstract_tool import ToolParserName
    from easydel.trainers import LogWatcher, Trainer
    from easydel.trainers.prm_trainer import PRMPreprocessTransform
    from easydel.trainers.tpo_trainer import TPOPreprocessTransform
    from easydel.trainers.training_configurations import TrainingArguments

    from .types import TextDatasetInformCfg, VisualDatasetInformCfg

logger = get_logger("eLargeModel")
_ESURGE_UNSET = object()
_QUANT_UNSET = object()

_FRONTIER_EVAL_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "reasoning_effort",
        "k",
        "max_tokens",
        "concurrency",
        "agent",
        "openai_url",
        "anthropic_url",
        "api_key",
        "served_model",
        "max_retries",
        "claude_max_output_tokens",
        "output_dir",
        "overwrite",
        "code_timeout_s",
        "shard_index",
        "num_shards",
        "include_task_names",
        "exclude_task_names",
        "harbor_bin",
        "use_sudo_docker",
        "enable_docker_cleanup",
        "docker_prune_interval_s",
        "poll_interval_s",
        "gcs_backup_dir",
        "use_eyvan_track",
        "eyvan_track_name",
        "eyvan_track_experiment",
        "eyvan_track_group",
        "eyvan_track_tags",
        "eyvan_track_project",
        "eyvan_track_url",
        "eyvan_track_uri",
        "eyvan_track_owner",
        "eyvan_track_visibility",
        "eyvan_track_flush_interval_s",
    }
)

_AGENT_FLOW_SEED_KEYS: tuple[str, ...] = (
    "model_name",
    "learning_rate",
    "max_training_steps",
    "save_directory",
    "async_mode",
    "max_prompt_length",
    "max_completion_length",
    "total_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "use_eyvan_track",
    "eyvan_track_uri",
    "eyvan_track_project",
    "eyvan_track_name",
    "eyvan_track_group",
    "eyvan_track_owner",
    "eyvan_track_visibility",
    "eyvan_track_experiment",
    "eyvan_track_tags",
    "eyvan_track_flush_interval_s",
    "eyvan_report_progress",
)

_SFT_PRETOKENIZE_TRAINERS: frozenset[str] = frozenset({"sft", "gkd", "distillation", "gold", "speculative_decoding"})
_PPO_PRETOKENIZE_TRAINERS: frozenset[str] = frozenset({"compaction_rl", "ppo", "sao", "vapo"})
_PROMPT_ONLY_PRETOKENIZE_TRAINERS: frozenset[str] = frozenset(
    {
        "agent_flow",
        "agentic-moshpit",
        "async_grpo",
        "compaction_rl",
        "dppo",
        "gdpo",
        "gfpo",
        "gmpo",
        "grpo",
        "grpo_with_replay_buffer",
        "gspo",
        "gspo_token",
        "minillm",
        "nash-md",
        "nemo_gym",
        "on_policy_distillation",
        "online_dpo",
        "papo",
        "ppo",
        "reinforce_plus_plus",
        "rlvr",
        "rloo",
        "sao",
        "sdft",
        "sdpo",
        "seq_kd",
        "sparse_distillation",
        "ssd",
        "vapo",
        "xpo",
    }
)
# Trainers with environment_factory that manage their own env wiring rather than GRPO/PrimeHub auto-wiring.
_SKIP_GRPO_ENV_WIRING: frozenset[str] = frozenset({"agent_flow", "nemo_gym", "sao", "compaction_rl"})
_EXTERNAL_REFERENCE_TRAINERS: frozenset[str] = frozenset(
    {"dpo", "bema_dpo", "online_dpo", "bco", "kto", "xpo", "nash-md", "agent_flow"}
)
_OPTIONAL_JUDGE_TRAINERS: frozenset[str] = frozenset({"sdft", "minillm", "nemo_gym", "agentic-moshpit", "rlvr"})


def _safe_close(runtime: Any) -> None:
    """Close an owned environment runtime if it exposes a callable ``close()``."""
    close_fn = getattr(runtime, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


@contextlib.contextmanager
def _ephemeral_esurge_api_server(
    surge: Any,
    *,
    served_model: str | None = None,
    startup_timeout_s: float = 30.0,
) -> typing.Iterator[tuple[str, str, str]]:
    """Run an ephemeral localhost ``eSurgeApiServer`` for frontier/Harbor evaluations."""
    import uvicorn

    from easydel.inference import eSurgeApiServer

    resolved_model = (
        served_model.strip()
        if isinstance(served_model, str) and served_model.strip()
        else (getattr(surge, "esurge_name", None) or "esurge")
    )
    api_server = eSurgeApiServer(
        {resolved_model: surge},
        oai_like_processor=True,
        enable_function_calling=True,
        require_api_key=False,
        enable_audit_logging=False,
        enable_persistence=False,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = int(sock.getsockname()[1])

    uv_server = uvicorn.Server(
        uvicorn.Config(
            app=api_server.app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
    )
    uv_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    startup_error: list[BaseException] = []

    def _serve() -> None:
        try:
            uv_server.run(sockets=[sock])
        except BaseException as exc:
            startup_error.append(exc)

    thread = threading.Thread(target=_serve, name="easydel-ephemeral-eval-server", daemon=True)
    thread.start()

    deadline = time.monotonic() + float(startup_timeout_s)
    try:
        while not uv_server.started:
            if startup_error:
                raise RuntimeError(f"Ephemeral eSurgeApiServer failed to start: {startup_error[0]}") from startup_error[
                    0
                ]
            if not thread.is_alive():
                raise RuntimeError("Ephemeral eSurgeApiServer exited before becoming ready.")
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Ephemeral eSurgeApiServer did not become ready on 127.0.0.1:{port} within {startup_timeout_s}s."
                )
            time.sleep(0.05)

        anth_url = f"http://127.0.0.1:{port}"
        oai_url = f"{anth_url}/v1"
        logger.info("Ephemeral eSurgeApiServer listening on %s (model=%s).", oai_url, resolved_model)
        yield oai_url, anth_url, resolved_model
    finally:
        uv_server.should_exit = True
        thread.join(timeout=10.0)
        try:
            sock.close()
        except OSError:
            pass


class BuildTrainerKws(typing.TypedDict, total=False):
    """Optional trainer-specific runtime kwargs accepted by :meth:`eLargeModel.train` and :meth:`build_trainer`."""

    data_collator: NotRequired[typing.Callable]
    formatting_func: NotRequired[typing.Callable]
    reward_processing_classes: NotRequired[list[typing.Callable]]
    data_tokenize_fn: NotRequired[typing.Callable]
    reference_model: NotRequired[EasyDeLBaseModule | None]
    reward_model: NotRequired[EasyDeLBaseModule | None]
    target_model: NotRequired[EasyDeLBaseModule | None]
    teacher_model: NotRequired[EasyDeLBaseModule | None]
    critic_model: NotRequired[EasyDeLBaseModule | None]
    critic_state: NotRequired[EasyDeLState | None]
    critic_trainable_selector: NotRequired[Any | None]
    reward_funcs: NotRequired[Any | None]
    rollout_provider: NotRequired[typing.Callable | None]
    external_reward_funcs: NotRequired[Any | None]
    external_reward_processing_classes: NotRequired[list[typing.Callable] | None]
    external_reward_weights: NotRequired[list[float] | None]
    feedback_func: NotRequired[typing.Callable | None]
    env_factory: NotRequired[typing.Callable | None]
    environment_factory: NotRequired[typing.Callable | None]
    bema_callback: NotRequired[Any | None]
    tools: NotRequired[list | None]
    tool_guard: NotRequired[Any | None]
    compaction_controller: NotRequired[Any | None]


class eLargeModel:
    """Master facade for EasyDeL Large Model configuration, loading, training, serving, and evaluation."""

    def __init__(self, config: eLMConfig | Mapping[str, Any] | str | os.PathLike | ePathLike | None = None):
        """Initialize from an ELM mapping, JSON/YAML file path, or ``None``."""
        if config is None:
            self._config = normalize({"model": {"name_or_path": ""}})
        elif isinstance(config, (str, os.PathLike)) or hasattr(config, "__fspath__"):
            config_path = ePath(config)
            suffix = config_path.suffix.lower()
            if suffix in {".yaml", ".yml"}:
                self._config = normalize(self._load_yaml_config(config_path))
            elif suffix == ".json":
                self._config = load_elm_config(config_path)
            else:
                try:
                    self._config = load_elm_config(config_path)
                except ValueError as exc:
                    if not str(exc).startswith("Invalid JSON in config file"):
                        raise
                    self._config = normalize(self._load_yaml_config(config_path))
        else:
            self._config = normalize(config)

        self._model = None
        self._state = None
        self._tokenizer = None

    @staticmethod
    def _load_yaml_config(yaml_path: str | os.PathLike | ePathLike) -> dict[str, Any]:
        """Load a raw ELM config mapping from a flat or wrapped (``config``/``elarge_model``/``elm``) YAML file."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError("PyYAML is required for YAML configs. Install with: pip install pyyaml") from e

        yaml_path = ePath(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config file {yaml_path}: {exc}") from exc

        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise TypeError(f"YAML root must be a mapping/dict, got {type(raw).__name__}.")

        config = next((raw[k] for k in ("config", "elarge_model", "elm") if k in raw), None)
        if config is None:
            config = {k: v for k, v in raw.items() if k != "actions"}
        if not isinstance(config, Mapping):
            raise TypeError(f"Config must be a mapping/dict, got {type(config).__name__}.")
        return dict(config)

    @classmethod
    def from_json(cls, json_path: str | os.PathLike | ePathLike) -> eLargeModel:
        """Create an :class:`eLargeModel` from a JSON configuration file."""
        return cls(load_elm_config(json_path))

    @classmethod
    def from_yaml(cls, yaml_path: str | os.PathLike | ePathLike) -> eLargeModel:
        """Create an :class:`eLargeModel` from a YAML configuration file."""
        return cls(cls._load_yaml_config(yaml_path))

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        task: TaskType | str | None = None,
        **kwargs,
    ) -> eLargeModel:
        """Create an :class:`eLargeModel` from a HuggingFace repo ID or local path."""
        from easydel.modules.auto.auto_configuration import infer_task_from_hf_config

        from .processing import normalize_task

        if task is None or task == TaskType.AUTO_BIND or task == "auto-bind":
            inferred_task = infer_task_from_hf_config(model_name_or_path)
            if inferred_task is not None:
                task = inferred_task
                logger.info(f"Auto-detected task type: {task.value}")
        else:
            normalized = normalize_task(task)
            if normalized is not None:
                task = normalized

        config = {
            "model": {"name_or_path": model_name_or_path, **({"task": task} if task else {})},
            **kwargs,
        }
        return cls(config)

    @property
    def config(self) -> eLMConfig:
        """Normalized ELM configuration dictionary."""
        return self._config

    @property
    def model_name(self) -> str:
        """Primary model name or local path."""
        return self._config["model"]["name_or_path"]

    @property
    def task(self) -> TaskType:
        """Resolved :class:`TaskType` for the primary model."""
        return resolve_task(self._config)

    def _aux_model_name(self, role: str) -> str | None:
        return self._config.get(f"{role}_model", {}).get("name_or_path")

    @property
    def teacher_model_name(self) -> str | None:
        """Teacher model name or path for distillation, if configured."""
        return self._aux_model_name("teacher")

    @property
    def target_model_name(self) -> str | None:
        """Frozen target/verifier model name or path for speculative decoding, if configured."""
        return self._aux_model_name("target")

    @property
    def reference_model_name(self) -> str | None:
        """Reference model name or path for preference optimization, if configured."""
        return self._aux_model_name("reference")

    def update_config(self, updates: Mapping[str, Any]) -> eLargeModel:
        """Deep-merge *updates* into the configuration and re-normalize."""
        from .processing import deep_merge

        self._config = normalize(deep_merge(self._config, updates))
        return self

    def set_model(self, model_name_or_path: str) -> eLargeModel:
        """Set the primary model path and invalidate cached model/state/tokenizer instances."""
        self._config["model"]["name_or_path"] = model_name_or_path
        self._model = None
        self._state = None
        self._tokenizer = None
        return self

    def _set_aux_model(self, role: str, model_name_or_path: str) -> eLargeModel:
        self._config.setdefault(f"{role}_model", {})["name_or_path"] = model_name_or_path
        return self

    def set_teacher_model(self, model_name_or_path: str) -> eLargeModel:
        """Set the distillation teacher model name or path."""
        return self._set_aux_model("teacher", model_name_or_path)

    def set_target_model(self, model_name_or_path: str) -> eLargeModel:
        """Set the frozen speculative-decoding target/verifier model name or path."""
        return self._set_aux_model("target", model_name_or_path)

    def set_reference_model(self, model_name_or_path: str) -> eLargeModel:
        """Set the reference model name or path for preference/RL trainers."""
        return self._set_aux_model("reference", model_name_or_path)

    def set_dtype(self, dtype: str) -> eLargeModel:
        """Set both compute ``dtype`` and ``param_dtype`` on the loader section."""
        loader_cfg = self._config.setdefault("loader", {})
        loader_cfg["dtype"] = dtype
        loader_cfg["param_dtype"] = dtype
        return self

    def set_sharding(
        self,
        axis_dims: tuple[int, ...] | None = None,
        axis_names: tuple[str, ...] | None = None,
        **kwargs,
    ) -> eLargeModel:
        """Configure mesh sharding dimensions, axis names, and extra sharding options."""
        sharding = self._config.setdefault("sharding", {})
        if axis_dims is not None:
            sharding["axis_dims"] = axis_dims
        if axis_names is not None:
            sharding["axis_names"] = axis_names
        sharding.update(kwargs)
        return self

    def set_quantization(
        self,
        method: str | None = None,
        group_size: int | None = None,
        use_qmm_best_config: bool | None = None,
        qmm_platform_override: str | object | None = _QUANT_UNSET,
        qmm_tpu_path_override: str | object | None = _QUANT_UNSET,
        **kwargs,
    ) -> eLargeModel:
        """Configure weight/QMM quantization settings and re-normalize."""
        quant = self._config.setdefault("quantization", {})
        if method is not None:
            quant["method"] = method
            quant["apply_quantization"] = True
        if group_size is not None:
            quant["group_size"] = group_size
            quant["linear_group_size"] = group_size
        if use_qmm_best_config is not None:
            quant["use_qmm_best_config"] = bool(use_qmm_best_config)
        if qmm_platform_override is not _QUANT_UNSET:
            quant["qmm_platform_override"] = qmm_platform_override
        if qmm_tpu_path_override is not _QUANT_UNSET:
            quant["qmm_tpu_path_override"] = qmm_tpu_path_override
        quant.update(kwargs)

        if method is not None or group_size is not None or "linear_pattern" in kwargs or "linear_group_size" in kwargs:
            current = quant.get("model")
            values = current.to_dict() if hasattr(current, "to_dict") else dict(current or {})
            if method is not None:
                values["dtype"] = "int8" if method == "a8bit" else method
                values.setdefault("group_size", quant.get("group_size", 128))
            if group_size is not None:
                values["group_size"] = group_size
            if "linear_group_size" in kwargs:
                values["group_size"] = kwargs["linear_group_size"]
            if "linear_pattern" in kwargs:
                values["pattern"] = kwargs["linear_pattern"]
            quant["model"] = values

        self._config = normalize(self._config)
        return self

    def set_operation_configs(
        self,
        configs: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> eLargeModel:
        """Merge per-operation ejkernel overrides into ``base_config.operation_configs``."""
        base_cfg = self._config.setdefault("base_config", {})
        op_configs = dict(base_cfg.get("operation_configs") or {})
        if configs is not None:
            op_configs.update(configs)
        op_configs.update(kwargs)
        base_cfg["operation_configs"] = op_configs
        return self

    def set_esurge(
        self,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        hbm_utilization: float | None = None,
        enable_window_aware_runtime_cap: bool | object = _ESURGE_UNSET,
        tool_parser: ToolParserName | object | None = _ESURGE_UNSET,
        reasoning_parser: ReasoningParserName | object | None = _ESURGE_UNSET,
        **kwargs,
    ) -> eLargeModel:
        """Configure and validate eSurge inference settings (sectioned or flat kwargs)."""
        esurge = clone_config(self._config.get("esurge", {}))
        if max_model_len is not None:
            esurge["max_model_len"] = max_model_len
        if max_num_seqs is not None:
            esurge["max_num_seqs"] = max_num_seqs
        if hbm_utilization is not None:
            esurge["hbm_utilization"] = hbm_utilization
        esurge.update(kwargs)
        if enable_window_aware_runtime_cap is not _ESURGE_UNSET:
            esurge["enable_window_aware_runtime_cap"] = bool(enable_window_aware_runtime_cap)
        if tool_parser is not _ESURGE_UNSET:
            esurge["tool_parser"] = tool_parser
        if reasoning_parser is not _ESURGE_UNSET:
            esurge["reasoning_parser"] = reasoning_parser
        self._config["esurge"] = normalize_esurge_sections(esurge)
        return self

    def set_mixture(
        self,
        informs: list[TextDatasetInformCfg | VisualDatasetInformCfg] | None = None,
        batch_size: int | None = None,
        streaming: bool | None = None,
        use_fast_loader: bool | None = None,
        **kwargs,
    ) -> eLargeModel:
        """Update dataset mixture settings."""
        mixture = self._config.setdefault("mixture", {})
        if informs is not None:
            mixture["informs"] = informs
        if batch_size is not None:
            mixture["batch_size"] = batch_size
        if streaming is not None:
            mixture["streaming"] = streaming
        if use_fast_loader is not None:
            mixture["use_fast_loader"] = use_fast_loader
        mixture.update(kwargs)
        return self

    def add_dataset(
        self,
        data_files: str | list[str],
        dataset_type: str | None = None,
        content_field: str = "content",
        split: str = "train",
        **kwargs,
    ) -> eLargeModel:
        """Append a dataset inform entry to ``mixture.informs``."""
        informs = self._config.setdefault("mixture", {}).setdefault("informs", [])
        inform = {"data_files": data_files, "content_field": content_field, "split": split, **kwargs}
        if dataset_type:
            inform["type"] = dataset_type
        informs.append(inform)
        return self

    def set_eval(
        self,
        max_new_tokens: int = 8192,
        hard_max_new_tokens: bool = False,
        enable_thinking: bool = False,
        ignore_benchmark_eos_flags: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        batch_size: int | str | None = None,
        use_tqdm: bool = True,
        **kwargs: Unpack[EvalKwargs],
    ) -> eLargeModel:
        """Set default evaluation parameters (typed by :class:`EvalKwargs`)."""
        eval_cfg = self._config.setdefault("eval", {})
        eval_cfg.update(
            max_new_tokens=max_new_tokens,
            hard_max_new_tokens=hard_max_new_tokens,
            enable_thinking=enable_thinking,
            ignore_benchmark_eos_flags=ignore_benchmark_eos_flags,
            temperature=temperature,
            top_p=top_p,
            use_tqdm=use_tqdm,
        )
        if batch_size is not None:
            eval_cfg["batch_size"] = batch_size
        eval_cfg.update(kwargs)
        return self

    def validate(self) -> None:
        """Validate configuration consistency (raises ``ValueError`` on invalid settings)."""
        validate(self._config)

    def to_json(self, json_path: str | os.PathLike | ePathLike) -> None:
        """Save normalized configuration atomically to a JSON file."""
        save_elm_config(self._config, json_path)

    def to_yaml(self, yaml_path: str | os.PathLike | ePathLike) -> None:
        """Save normalized configuration atomically to a YAML file."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError("PyYAML is required for YAML configs. Install with: pip install pyyaml") from e
        payload = yaml.safe_dump(make_serializable(normalize(self._config)), sort_keys=False, allow_unicode=True)
        write_text_atomic(yaml_path, payload, encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        """Return an isolated copy of the normalized configuration dictionary."""
        return clone_config(self._config)

    def get_from_pretrained_kwargs(self) -> dict[str, Any]:
        """Return kwargs for ``AutoEasyDeLModel*.from_pretrained``."""
        return to_from_pretrained_kwargs(self._config)

    def get_load_state_kwargs(self) -> dict[str, Any]:
        """Return kwargs for :meth:`EasyDeLState.load_state`."""
        return to_load_state_kwargs(self._config)

    def get_esurge_kwargs(self) -> dict[str, Any]:
        """Return typed per-section kwargs for :class:`~easydel.inference.eSurge`."""
        return to_esurge_kwargs(self._config)

    def get_base_config(self, prefer: str = "base") -> Mapping[str, Any]:
        """Return the materialized ``EasyDeLBaseConfigDict``."""
        return materialize_base_config(self._config, prefer)

    def build_model(self, force_rebuild: bool = False) -> EasyDeLBaseModule:
        """Build and cache the primary EasyDeL model from configuration."""
        if self._model is None or force_rebuild:
            if not self.model_name:
                raise ValueError("Model name/path must be set before building")
            with phase_timer("build_model", tag="eLargeModel"):
                self._model = build_model(self._config)
                self._state = None
        return self._model

    def build_state(
        self,
        force_rebuild: bool = False,
        state_class: type[EasyDeLState] | None = None,
        **load_state_overrides: Any,
    ) -> EasyDeLState:
        """Restore and cache an :class:`EasyDeLState` from a saved EasyDeL checkpoint."""
        resolved_state_class = state_class or EasyDeLState
        if self._state is None or force_rebuild:
            if not self.model_name:
                raise ValueError("Model name/path must be set before building state")
            load_kwargs = self.get_load_state_kwargs()
            if load_state_overrides:
                load_kwargs.update(load_state_overrides)
            with phase_timer("build_state.load_state", tag="eLargeModel"):
                self._state = resolved_state_class.load_state(**load_kwargs)
                self._model = self._state.model
        return self._state

    def build_tokenizer(self, force_rebuild: bool = False) -> AutoTokenizer:
        """Load and cache the configured HuggingFace tokenizer."""
        if self._tokenizer is None or force_rebuild:
            tok_path = self._config["model"].get("tokenizer", self.model_name)
            if not tok_path:
                raise ValueError("Tokenizer path must be set")
            loader_cfg = self._config.get("loader", {})
            tokenizer_kwargs = dict(loader_cfg.get("tokenizer_kwargs", {}) or {})
            tokenizer_kwargs.setdefault("trust_remote_code", bool(loader_cfg.get("trust_remote_code", False)))
            tokenizer_kwargs.setdefault("use_fast", bool(loader_cfg.get("use_fast_tokenizer", True)))
            from easydel.utils.tokenizer_utils import load_tokenizer

            with phase_timer("build_tokenizer", tag="eLargeModel"):
                self._tokenizer = load_tokenizer(tok_path, **tokenizer_kwargs)
            logger.info(
                "Loaded tokenizer %s (fast=%s)",
                self._tokenizer.__class__.__name__,
                getattr(self._tokenizer, "is_fast", None),
            )
        return self._tokenizer

    def build_esurge(self) -> "eSurge":
        """Build an :class:`~easydel.inference.eSurge` engine (launching DP replicas when applicable)."""
        with phase_timer("build_esurge.total", tag="eLargeModel"):
            if self._model is None:
                from easydel.inference.esurge.serving.host_replicas import launch_dp_replicas

                replicas = launch_dp_replicas(self._config)
                if replicas is not None:
                    return replicas
            self.build_model()
            with phase_timer("build_esurge.engine", tag="eLargeModel"):
                return build_esurge(self._config, self._model)

    def _build_auxiliary_model(
        self,
        role: str,
        model_section: Mapping[str, Any] | None = None,
    ) -> EasyDeLBaseModule | None:
        """Build a non-primary model (teacher/target/reference/reward) with per-role section overrides.

        Raises:
            ValueError: If ``<role>_sharding`` diverges from the primary mesh's ``axis_dims``/``axis_names``.
        """
        section = model_section if model_section is not None else self._config.get(f"{role}_model")
        if section is None:
            return None

        aux_config = dict(self._config)
        aux_config["model"] = section
        for key in ("base_config", "loader"):
            if self._config.get(f"{role}_{key}"):
                aux_config[key] = self._config[f"{role}_{key}"]

        override_sharding = self._config.get(f"{role}_sharding")
        if override_sharding:
            base_sharding = self._config.get("sharding", {})
            for mesh_key in ("axis_dims", "axis_names"):
                base_val = base_sharding.get(mesh_key)
                override_val = override_sharding.get(mesh_key)
                if base_val is not None and override_val is not None and tuple(override_val) != tuple(base_val):
                    raise ValueError(
                        f"{role}_sharding.{mesh_key}={tuple(override_val)} differs from "
                        f"sharding.{mesh_key}={tuple(base_val)}. Auxiliary models run inside the primary "
                        "model's compiled step and must share its mesh; to lay the "
                        f"{role} out differently, keep the mesh and override "
                        f"{role}_sharding.partition_axis instead (e.g. PartitionAxis("
                        'fully_sharded_data_parallel_axis=None, batch_axis=("fsdp", "dp")) '
                        "replicates its weights over fsdp)."
                    )
            aux_config["sharding"] = override_sharding
        return build_model(aux_config)

    def build_teacher_model(self) -> EasyDeLBaseModule | None:
        """Build the distillation teacher model, or ``None`` if unconfigured."""
        return self._build_auxiliary_model("teacher")

    def build_target_model(self) -> EasyDeLBaseModule | None:
        """Build the speculative target model (falling back to ``teacher_model`` if absent)."""
        return self._build_auxiliary_model("target" if "target_model" in self._config else "teacher")

    def build_reference_model(self) -> EasyDeLBaseModule | None:
        """Build the reference model for preference/RL trainers, or ``None`` if unconfigured."""
        return self._build_auxiliary_model("reference")

    def build_reward_model(self) -> EasyDeLBaseModule | None:
        """Build the reward model for RLHF trainers, or ``None`` if unconfigured."""
        return self._build_auxiliary_model("reward")

    def build_dataset(self) -> "Dataset | IterableDataset | None":
        """Build a HuggingFace dataset from the ``mixture`` configuration."""
        return build_dataset(self._config)

    def build_sharded_source(self) -> "ShardedDataSource | None":
        """Build a streaming :class:`ShardedDataSource` from the ``mixture`` configuration."""
        return build_sharded_source(self._config)

    def _build_training_arguments_for_type(self, trainer_type: str | None = None):
        """Normalize trainer config and construct the matching ``TrainingArguments`` instance."""
        trainer_cfg = dict(self._config.get("trainer", {}))
        if trainer_type is not None:
            trainer_cfg["trainer_type"] = trainer_type
        trainer_cfg = normalize_trainer_config(trainer_cfg)
        args_class = get_training_arguments_class(trainer_cfg.get("trainer_type", "sft"))
        return trainer_cfg, self._instantiate_training_arguments(args_class, trainer_cfg)

    def _instantiate_training_arguments(self, args_class, trainer_cfg, explicit_keys=None):
        """Instantiate *args_class* once, filtering eLarge-only and unsupported options."""
        params = inspect.signature(args_class).parameters
        config_for_args = {
            key: value
            for key, value in trainer_cfg.items()
            if key != "trainer_type"
            and (key not in ELARGE_ONLY_TRAINER_KEYS or (key in ELARGE_ENVIRONMENT_TRAINER_KEYS and key in params))
        }
        if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
            config_for_args = {key: value for key, value in config_for_args.items() if key in params}
        return args_class(**config_for_args)

    @staticmethod
    def _agent_flow_inner_trainer_params(base_type: str) -> Mapping[str, inspect.Parameter] | None:
        """Return concrete constructor params of AgentFlow's inner trainer, or ``None`` if it takes ``**kwargs``."""
        try:
            normalized = _normalize_trainer_type(str(base_type).strip())
            params = inspect.signature(get_trainer_class(normalized)).parameters
        except (KeyError, TypeError, ValueError):
            return None
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
            return None
        return params

    def _agent_flow_base_config(self, training_args: Any, raw_trainer_cfg: Mapping[str, Any]) -> Any | None:
        """Build the inner trainer's ``TrainingArguments`` for ``agent_flow`` from the shared trainer section."""
        if getattr(training_args, "base_config", None) is not None:
            return None
        from easydel.trainers.agent_flow_trainer import AgentFlowConfig
        from easydel.trainers.training_configurations import TrainingArguments

        base_type = _normalize_trainer_type(str(training_args.base_trainer_type).strip())
        wrapper_only = (
            {f.name for f in dataclasses.fields(AgentFlowConfig)}
            - {f.name for f in dataclasses.fields(TrainingArguments)}
        ) - {"gamma", "max_prompt_length", "max_completion_length", "num_generations", "skip_apply_chat_template"}
        wrapper_only |= {"trainer_type", "trainer_prefix", *ELARGE_ONLY_TRAINER_KEYS}

        cfg: dict[str, Any] = {}
        for key in _AGENT_FLOW_SEED_KEYS:
            value = getattr(training_args, key, None)
            if value is not None:
                cfg[key] = list(value) if isinstance(value, list) else value

        normalized = normalize_trainer_config(dict(raw_trainer_cfg))
        for key in raw_trainer_cfg:
            if key not in wrapper_only and key in normalized:
                cfg[key] = normalized[key]

        args_class = get_training_arguments_class(base_type)
        params = inspect.signature(args_class).parameters
        cfg = {key: value for key, value in cfg.items() if key in params}

        if "max_new_tokens" in params and "max_new_tokens" not in raw_trainer_cfg and "max_new_tokens" not in cfg:
            if cfg.get("max_completion_length") is not None:
                cfg["max_new_tokens"] = int(cfg["max_completion_length"])
        if "max_length" in params and "max_length" not in raw_trainer_cfg and "max_length" not in cfg:
            default_ml = params["max_length"].default
            if isinstance(default_ml, int):
                eff_prompt = cfg.get("max_prompt_length")
                if (
                    eff_prompt is None
                    and "max_prompt_length" in params
                    and isinstance(params["max_prompt_length"].default, int)
                ):
                    eff_prompt = params["max_prompt_length"].default
                eff_comp = cfg.get("max_new_tokens", cfg.get("max_completion_length"))
                if eff_comp is None and "max_new_tokens" in params and isinstance(params["max_new_tokens"].default, int):
                    eff_comp = params["max_new_tokens"].default
                if eff_prompt is not None and eff_comp is not None and int(eff_prompt) + int(eff_comp) > default_ml:
                    cfg["max_length"] = int(eff_prompt) + int(eff_comp)
        return args_class(**cfg)

    def _build_pre_tokenize_transform(
        self,
        trainer_type: str | None = None,
        formatting_func: typing.Callable | None = None,
    ) -> "Transform | ExpandTransform | PRMPreprocessTransform | TPOPreprocessTransform":
        """Resolve the trainer-flavor-specific preprocessing transform for offline pre-tokenization."""
        import easydel.trainers  # noqa: F401
        from easydel.trainers.prm_trainer import PRMPreprocessTransform
        from easydel.trainers.prompt_transforms import (
            BCOPreprocessTransform,
            CPOPreprocessTransform,
            DPOPreprocessTransform,
            EmbeddingPreprocessTransform,
            GRPOPreprocessTransform,
            KTOPreprocessTransform,
            ORPOPreprocessTransform,
            PPOPreprocessTransform,
            RewardPreprocessTransform,
            SFTPreprocessTransform,
        )
        from easydel.trainers.tpo_trainer import TPOPreprocessTransform
        from easydel.trainers.training_utils import resolve_mask_prompt

        trainer_cfg, arguments = self._build_training_arguments_for_type(trainer_type)
        trainer_type = trainer_cfg.get("trainer_type", trainer_type)
        tokenizer = self.build_tokenizer()
        mixture_cfg = self._config.get("mixture", {})

        if trainer_type in _SFT_PRETOKENIZE_TRAINERS:
            text_field = getattr(arguments, "dataset_text_field", None) or mixture_cfg.get("text_target_field", "text")
            return SFTPreprocessTransform(
                tokenizer=tokenizer,
                max_length=arguments.max_length,
                text_field=text_field,
                mask_prompt=resolve_mask_prompt(arguments),
                truncation_mode=getattr(arguments, "truncation_mode", "keep_start"),
                formatting_func=formatting_func,
            )

        preference_transforms = {
            "dpo": DPOPreprocessTransform,
            "bema_dpo": DPOPreprocessTransform,
            "tpo": TPOPreprocessTransform,
            "orpo": ORPOPreprocessTransform,
            "cpo": CPOPreprocessTransform,
            "kto": KTOPreprocessTransform,
            "bco": BCOPreprocessTransform,
        }
        if trainer_type in preference_transforms:
            return preference_transforms[trainer_type](
                tokenizer=tokenizer,
                max_prompt_length=arguments.max_prompt_length,
                max_completion_length=arguments.max_completion_length,
                tools=getattr(arguments, "tools", None),
                label_pad_token_id=arguments.label_pad_token_id,
            )

        if trainer_type == "reward":
            return RewardPreprocessTransform(tokenizer=tokenizer, max_length=arguments.max_length)
        if trainer_type == "prm":
            return PRMPreprocessTransform(
                tokenizer=tokenizer,
                max_length=arguments.max_length,
                max_completion_length=arguments.max_completion_length,
                step_separator=arguments.step_separator,
                train_on_last_step_only=arguments.train_on_last_step_only,
                pad_to_multiple_of=arguments.pad_to_multiple_of,
            )
        if trainer_type == "embedding":
            return EmbeddingPreprocessTransform(
                tokenizer=tokenizer,
                max_length=arguments.max_length or 512,
                query_field=arguments.query_field,
                positive_field=arguments.positive_field,
                negative_field=getattr(arguments, "negative_field", None),
            )
        if trainer_type in _PROMPT_ONLY_PRETOKENIZE_TRAINERS:
            transform_cls = (
                PPOPreprocessTransform if trainer_type in _PPO_PRETOKENIZE_TRAINERS else GRPOPreprocessTransform
            )
            return transform_cls(
                tokenizer=tokenizer,
                max_prompt_length=arguments.max_prompt_length,
                tools=getattr(arguments, "tools", None),
                skip_apply_chat_template=getattr(arguments, "skip_apply_chat_template", False),
            )

        raise ValueError(f"pre_tokenize does not know how to build a transform for trainer_type={trainer_type!r}")

    @staticmethod
    def _sanitize_pre_tokenize_path_part(value: Any, default: str = "NA") -> str:
        """Sanitize a single path segment for deterministic pre-tokenization output folders."""
        if value is None:
            return default
        text = str(value).strip()
        if not text:
            return default
        return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-") or default

    def _build_pre_tokenize_folder_name(
        self,
        trainer_cfg: Mapping[str, Any],
        arguments: Any,
        tokenizer: Any,
        dataset_name: Any | None = None,
    ) -> str:
        """Build deterministic folder name ``{trainer}-{Tok}-MXL_{...}-PL_{...}-CL_{...}-{dataset}``."""
        if dataset_name is None:
            informs = self._config.get("mixture", {}).get("informs", [])
            names = [
                self._sanitize_pre_tokenize_path_part(_extract_dataset_name(inform, fallback_index=idx))
                for idx, inform in enumerate(informs)
            ]
            dataset_name = "_".join(names) if names else "mixture"
        else:
            dataset_name = self._sanitize_pre_tokenize_path_part(dataset_name)
        tokenizer_class = self._sanitize_pre_tokenize_path_part(tokenizer.__class__.__name__, default="Tokenizer")
        trainer_type = self._sanitize_pre_tokenize_path_part(trainer_cfg.get("trainer_type", "sft"))
        max_length = self._sanitize_pre_tokenize_path_part(getattr(arguments, "max_length", None))
        max_prompt = self._sanitize_pre_tokenize_path_part(getattr(arguments, "max_prompt_length", None))
        max_comp = self._sanitize_pre_tokenize_path_part(getattr(arguments, "max_completion_length", None))
        return f"{trainer_type}-{tokenizer_class}-MXL_{max_length}-PL_{max_prompt}-CL_{max_comp}-{dataset_name}"

    def _resolve_pre_tokenize_output_path(
        self,
        path_to_save: str | os.PathLike | ePathLike | None,
        trainer_cfg: Mapping[str, Any],
        arguments: Any,
        tokenizer: Any,
        dataset_name: Any | None = None,
    ) -> str:
        """Resolve the output directory for pre-tokenized shards."""
        folder = self._build_pre_tokenize_folder_name(trainer_cfg, arguments, tokenizer, dataset_name)
        if path_to_save is not None:
            return f"{os.fspath(path_to_save).rstrip('/')}/{folder}"
        output_path = self._config.get("mixture", {}).get("save", {}).get("output_path")
        if output_path:
            return f"{os.fspath(output_path).rstrip('/')}/{folder}"
        save_directory = self._config.get("trainer", {}).get("save_directory")
        if save_directory:
            return f"{os.fspath(save_directory).rstrip('/')}/pretokenized/{folder}"
        raise ValueError(
            "path_to_save is required for pre_tokenize when neither "
            "mixture.save.output_path nor trainer.save_directory is configured"
        )

    def pre_tokenize(
        self,
        path_to_save: str | os.PathLike | ePathLike | None = None,
        *,
        trainer_type: str | None = None,
        output_format: str | None = None,
        max_shard_size: str | int | None = None,
        num_shards: int | None = None,
        compression: str | None = None,
        num_proc: int | None = None,
        show_progress: bool = True,
        log_process: bool | int | None = None,
        transform_batch_size: int | None = None,
        transform_backend: str | None = None,
        drop_fields: typing.Iterable[str] | None = None,
        arrays_only: bool | None = None,
        formatting_func: typing.Callable | None = None,
    ) -> "WriteStats":
        """Pre-tokenize configured mixture informs using the trainer's transform and write shards."""
        from easydel.data import WriteStats, pretokenize
        from easydel.data.transforms.mixture import ASSISTANT_ONLY_FIELD, DATASET_ID_FIELD

        mixture_cfg = self._config.get("mixture", {})
        informs = list(mixture_cfg.get("informs", []) or [])
        if not informs:
            raise ValueError("mixture.informs is required for pre_tokenize")

        save_cfg = mixture_cfg.get("save", {})
        resolved_format = output_format or save_cfg.get("format", "parquet")
        if resolved_format == "json":
            resolved_format = "jsonl"

        trainer_cfg, arguments = self._build_training_arguments_for_type(trainer_type)
        tokenizer = self.build_tokenizer()
        transform = self._build_pre_tokenize_transform(trainer_type, formatting_func=formatting_func)
        resolved_drop = drop_fields if drop_fields is not None else save_cfg.get("drop_fields")
        if resolved_drop is None and trainer_cfg.get("trainer_type") in {
            "sft",
            "gkd",
            "distillation",
            "speculative_decoding",
        }:
            resolved_drop = ("tools",)
        resolved_drop = tuple(dict.fromkeys((*(resolved_drop or ()), ASSISTANT_ONLY_FIELD, DATASET_ID_FIELD)))

        common_kwargs = {
            "output_format": resolved_format,
            "max_shard_size": max_shard_size or save_cfg.get("max_shard_size", "500MB"),
            "compression": compression if compression is not None else save_cfg.get("compression", "snappy"),
            "num_shards": num_shards if num_shards is not None else save_cfg.get("num_shards"),
            "num_proc": num_proc,
            "show_progress": show_progress,
            "log_process": log_process if log_process is not None else save_cfg.get("log_process", False),
            "transform_batch_size": (
                transform_batch_size if transform_batch_size is not None else save_cfg.get("transform_batch_size", 16)
            ),
            "transform_backend": (
                transform_backend if transform_backend is not None else save_cfg.get("transform_backend", "thread")
            ),
            "drop_fields": resolved_drop,
            "arrays_only": arrays_only if arrays_only is not None else save_cfg.get("arrays_only", True),
        }

        if len(informs) == 1:
            source = self.build_sharded_source()
            if source is None:
                raise ValueError("mixture.informs is required for pre_tokenize")
            out_path = self._resolve_pre_tokenize_output_path(path_to_save, trainer_cfg, arguments, tokenizer)
            return pretokenize(source=source, transform=transform, output_path=out_path, **common_kwargs)

        aggregate = WriteStats()
        seen_names: set[str] = set()
        for index, inform in enumerate(informs):
            dataset_name = self._sanitize_pre_tokenize_path_part(_extract_dataset_name(inform, fallback_index=index))
            if dataset_name in seen_names:
                dataset_name = f"{dataset_name}-{index}"
            seen_names.add(dataset_name)

            single_cfg = {**self._config, "mixture": {**mixture_cfg, "informs": [inform]}}
            source = build_sharded_source(single_cfg)
            if source is None:
                continue
            out_path = self._resolve_pre_tokenize_output_path(
                path_to_save, trainer_cfg, arguments, tokenizer, dataset_name=dataset_name
            )
            stats = pretokenize(source=source, transform=transform, output_path=out_path, **common_kwargs)
            aggregate.num_examples += stats.num_examples
            aggregate.num_shards += stats.num_shards
            aggregate.total_bytes += stats.total_bytes
            aggregate.output_paths.extend(stats.output_paths)
        return aggregate

    def get_train_source(self) -> "ShardedDataSource | Dataset | IterableDataset | None":
        """Return a :class:`ShardedDataSource` (default) or HF dataset based on ``mixture.use_sharded_source``."""
        mixture_cfg = self._config.get("mixture", {})
        if mixture_cfg.get("use_sharded_source", True):
            if mixture_cfg.get("pack_tokens") or mixture_cfg.get("pack_on_the_fly"):
                raise ValueError(
                    "mixture sets pack_tokens/pack_on_the_fly but use_sharded_source=True (the default) routes "
                    "through build_sharded_source(), which ignores all packing settings — the trainer would "
                    "silently receive raw, unpacked rows. Set use_sharded_source=False in the mixture config "
                    "to build a packed dataset, or remove the pack keys."
                )
            return self.build_sharded_source()
        return self.build_dataset()

    def get_data_mixture_kwargs(self) -> dict[str, Any]:
        """Return kwargs for :class:`~easydel.data.DatasetMixture`."""
        return to_data_mixture_kwargs(self._config)

    def clear_cache(self) -> None:
        """Drop cached model, state, and tokenizer instances."""
        self._model = None
        self._state = None
        self._tokenizer = None

    def set_trainer(self, trainer_type: str, **kwargs) -> eLargeModel:
        """Set ``trainer_type`` and hyperparameters on the ``trainer`` config section."""
        trainer_cfg = self._config.setdefault("trainer", {})
        trainer_cfg["trainer_type"] = trainer_type
        trainer_cfg.update(kwargs)
        return self

    def set_watchers(self, *watchers: LogWatcher) -> eLargeModel:
        """Append :class:`LogWatcher` instances to ``trainer.watchers``."""
        trainer_cfg = self._config.setdefault("trainer", {})
        trainer_cfg["watchers"] = list(trainer_cfg.get("watchers", [])) + list(watchers)
        return self

    def get_trainer_config(self) -> Mapping[str, Any]:
        """Return the normalized trainer configuration dictionary."""
        return normalize_trainer_config(self._config.get("trainer", {}))

    @staticmethod
    def resolve_eyvan_storage_path(
        *parts: str,
        region: str | None = None,
        zone: str | None = None,
        create: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Resolve a regional Eyvan GCS storage path (``gs://eyvan_<region>/...``)."""
        from easydel.utils.eyvan_helpers import storage_path

        return storage_path(*parts, region=region, zone=zone, create=create, **kwargs)

    def train(
        self,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        base_state_class: type[EasyDeLState] | None = None,
        args_class: type[TrainingArguments] | None = None,
        trainer_class: type[Trainer] | None = None,
        **build_kwargs: Unpack[BuildTrainerKws],
    ):
        """Validate config, build the configured trainer, run ``trainer.train()``, and cache final state."""
        if not build_kwargs.get("do_train", self._config.get("trainer", {}).get("do_train", True)):
            raise ValueError("The train action requires do_train=True. Use the evaluation action for evaluation only.")
        self.validate()
        trainer = self.build_trainer(
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            base_state_class=base_state_class,
            args_class=args_class,
            trainer_class=trainer_class,
            **build_kwargs,
        )

        logger.info("Starting training with configuration:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Trainer type: {self._config.get('trainer', {}).get('trainer_type', 'sft')}")
        logger.info("Beginning training...")
        results = trainer.train()
        logger.info("Training completed successfully")
        self._state = getattr(results, "state", None)
        self._model = self._state.model if self._state is not None else trainer.model
        return results

    def build_training_arguments(self, args_class: TrainingArguments | None = None, **overrides):
        """Construct the ``TrainingArguments`` subclass for the configured trainer."""
        trainer_cfg = normalize_trainer_config({**self._config.get("trainer", {}), **overrides})
        if args_class is None:
            args_class = get_training_arguments_class(trainer_cfg.get("trainer_type", "sft"))
        explicit_keys = set(self._config.get("trainer", {})) | set(overrides)
        return self._instantiate_training_arguments(args_class, trainer_cfg, explicit_keys)

    @staticmethod
    def _concrete_init_params(target: Any) -> tuple[dict[str, inspect.Parameter], bool]:
        """Collect concrete named constructor parameters across *target*'s MRO and report trailing ``**kwargs``."""
        if not isinstance(target, type):
            try:
                params = inspect.signature(target).parameters
            except (TypeError, ValueError):
                return {}, False
            accepts_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
            collected = {
                name: param
                for name, param in params.items()
                if name != "self" and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            }
            return collected, accepts_var_kw

        collected: dict[str, inspect.Parameter] = {}
        accepts_var_kw = False
        for candidate in target.__mro__:
            if candidate is object:
                break
            try:
                params = inspect.signature(candidate.__init__).parameters
            except (TypeError, ValueError):
                continue
            has_var_kw = False
            for name, param in params.items():
                if name == "self":
                    continue
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    has_var_kw = True
                elif param.kind != inspect.Parameter.VAR_POSITIONAL:
                    collected.setdefault(name, param)
            if collected and not has_var_kw:
                accepts_var_kw = False
                break
            if has_var_kw:
                accepts_var_kw = True
        return collected, accepts_var_kw

    def _resolve_binding_params(self, trainer_class: Any, trainer_type: str) -> dict[str, inspect.Parameter]:
        """Return concrete constructor params for *trainer_class*, merging registered defaults on ``**kwargs``."""
        concrete, accepts_extra = self._concrete_init_params(trainer_class)
        if concrete and not accepts_extra:
            return concrete
        try:
            registered_cls = get_trainer_class(trainer_type)
        except (KeyError, TypeError, ValueError):
            return concrete
        if registered_cls is trainer_class:
            return concrete
        reg_params, _ = self._concrete_init_params(registered_cls)
        merged = dict(reg_params)
        merged.update(concrete)
        return merged

    def _build_training_buckets(self, trainer_cfg: Mapping[str, Any]):
        """Build optional ``(buckets, bucket_rule, bucket_datasets)`` from ``trainer.bucket_*`` keys."""
        bucket_cfgs = trainer_cfg.get("bucket_configs")
        if not bucket_cfgs:
            return None, None, None
        bucket_rule_dict = trainer_cfg.get("bucket_rule")
        if not bucket_rule_dict:
            raise ValueError(
                "`bucket_rule` must be set in the trainer config when `bucket_configs` is set; "
                "e.g. {'kind': 'mod', 'mod': 5, 'on_bucket': 0, 'off_bucket': 1}."
            )
        from easydel.trainers.buckets import BucketRule, TrainingBucket

        buckets = [TrainingBucket(**bc) for bc in bucket_cfgs]
        bucket_rule = BucketRule.from_dict(bucket_rule_dict)
        bucket_datasets = []
        original_mixture = self._config.get("mixture")
        for mc in trainer_cfg.get("bucket_datasets") or []:
            self._config["mixture"] = mc
            try:
                bucket_datasets.append(self.get_train_source())
            finally:
                if original_mixture is None:
                    self._config.pop("mixture", None)
                else:
                    self._config["mixture"] = original_mixture
        return buckets, bucket_rule, bucket_datasets

    def _resolve_grpo_env_and_rewards(
        self,
        *,
        train_dataset: Any,
        env_factory: Any,
        resolved_reward: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """Resolve PrimeHub or YAML ``trainer.environment`` into ``(dataset, env_factory, reward, owned_rt)``."""
        tcfg = self.config.get("trainer", {})
        env_spec = tcfg.get("environment")
        prime_hub_spec = tcfg.get("prime_hub_envs")
        owned_env_runtime = None

        if prime_hub_spec is not None or env_spec is not None:
            from easydel.environments.prime_hub import PrimeHubEnvironments, is_prime_hub_spec

            prime_source = None
            if prime_hub_spec is not None:
                prime_source = PrimeHubEnvironments.from_config(prime_hub_spec)
            elif is_prime_hub_spec(env_spec):
                prime_source = PrimeHubEnvironments.from_config(env_spec)
            if prime_source is not None:
                if train_dataset is None:
                    train_dataset = prime_source
                if env_factory is None:
                    env_factory = prime_source.as_factory()
                if resolved_reward is None:
                    resolved_reward = prime_source.as_reward_fn()

        if env_spec is not None and (env_factory is None or resolved_reward is None):
            from easydel.trainers.async_grpo_trainer import environment_reward_placeholder

            if env_factory is None:
                if callable(env_spec) and not isinstance(env_spec, type):
                    env_factory = env_spec
                else:
                    from easydel.environments import AutoEnvironment, KiriRuntime, SandboxPool

                    env_runtime = None
                    if not (isinstance(env_spec, Mapping) and env_spec.get("runtime") is not None):
                        env_backend = str(tcfg.get("environment_backend", "kiri"))
                        env_endpoints = tcfg.get("environment_endpoints")
                        env_runtime = (
                            SandboxPool(endpoints=env_endpoints, backend=env_backend)
                            if env_endpoints
                            else KiriRuntime(backend=env_backend)
                        )
                        owned_env_runtime = env_runtime
                    try:
                        env_factory = AutoEnvironment.as_factory(env_spec, runtime=env_runtime)
                    except BaseException:
                        _safe_close(owned_env_runtime)
                        owned_env_runtime = None
                        raise
            if resolved_reward is None:
                resolved_reward = environment_reward_placeholder

        return train_dataset, env_factory, resolved_reward, owned_env_runtime

    def _prepare_agent_flow_kwargs(
        self,
        *,
        training_args: Any,
        model: Any,
        train_dataset: Any,
        eval_dataset: Any,
        reference_model: Any,
        reward_model: Any,
        teacher_model: Any,
        reward_funcs: Any,
        base_state_class: type[EasyDeLState] | None,
        argument_overrides: Mapping[str, Any],
        inner_argument_overrides: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], set[str]]:
        """Assemble ``AgentFlowTrainer`` kwargs and synthesize its inner ``base_config``."""
        base_type = _normalize_trainer_type(str(getattr(training_args, "base_trainer_type", "grpo") or "grpo").strip())
        trainer_kwargs: dict[str, Any] = {
            "arguments": training_args,
            "model": model,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "processing_class": self._tokenizer,
        }
        if reward_funcs is not None or reward_model is not None:
            trainer_kwargs["reward_funcs"] = reward_funcs if reward_funcs is not None else reward_model
        elif base_type in {"ppo", "vapo"}:
            built_reward = self.build_reward_model()
            if built_reward is not None:
                trainer_kwargs["reward_funcs"] = built_reward

        base_params = self._agent_flow_inner_trainer_params(base_type)
        skipped_runtime_keys: set[str] = set()
        for key in ("reward_processing_classes", "data_tokenize_fn"):
            if kwargs.get(key) is not None:
                if base_params is None or key in base_params:
                    trainer_kwargs[key] = kwargs[key]
                else:
                    skipped_runtime_keys.add(key)

        base_config = self._agent_flow_base_config(
            training_args,
            {**dict(self._config.get("trainer", {})), **argument_overrides, **inner_argument_overrides},
        )
        if base_config is not None:
            training_args.base_config = base_config

        for role, aux_val, builder in (
            ("reference_model", reference_model, self.build_reference_model),
            ("teacher_model", teacher_model, self.build_teacher_model),
        ):
            if (base_params is None and aux_val is not None) or (base_params is not None and role in base_params):
                if aux_val is None:
                    aux_val = builder()
                if aux_val is not None and base_state_class is not None and not isinstance(aux_val, EasyDeLState):
                    aux_val = aux_val.to_state(base_state_class)
                if aux_val is not None:
                    trainer_kwargs[role] = aux_val

        if kwargs.get("environment") is not None:
            trainer_kwargs["environment"] = kwargs["environment"]
        af_env_factory = kwargs.get("environment_factory", kwargs.get("env_factory"))
        if af_env_factory is not None:
            trainer_kwargs["environment_factory"] = af_env_factory
        return trainer_kwargs, skipped_runtime_keys

    def build_trainer(
        self,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        reference_model: EasyDeLBaseModule | None = None,
        reward_model: EasyDeLBaseModule | None = None,
        target_model: EasyDeLBaseModule | None = None,
        teacher_model: EasyDeLBaseModule | None = None,
        reward_funcs: Any | None = None,
        base_state_class: type[EasyDeLState] | None = None,
        args_class: type[TrainingArguments] | None = None,
        trainer_class: type[Trainer] | None = None,
        **kwargs,
    ) -> Trainer:
        """Build the configured trainer using signature-driven parameter binding.

        Introspects the target trainer's constructor signature to bind primary/auxiliary
        models, datasets, tokenizer, rewards, environments, buckets, and runtime overrides
        so newly registered trainers work automatically.
        """
        trainer_cfg = self.get_trainer_config()
        trainer_type = trainer_cfg.get("trainer_type", "sft")

        # Only reference-aware preference trainers accept an external anchor; other
        # policies snapshot their own learner or have no reference term.
        if (reference_model is not None or self._config.get("reference_model")) and (
            trainer_type not in _EXTERNAL_REFERENCE_TRAINERS
        ):
            raise ValueError(f"{trainer_type} does not accept an external reference_model.")
        if reward_funcs is not None and reward_model is not None:
            raise ValueError("Pass either reward_funcs or reward_model, not both.")
        if trainer_type == "agent_flow" and (reference_model is not None or self._config.get("reference_model")):
            base_type = kwargs.get("base_trainer_type") or trainer_cfg.get("base_trainer_type") or "grpo"
            if _normalize_trainer_type(base_type) != "online_dpo":
                raise ValueError(f"AgentFlow base {base_type} does not accept an external reference_model.")
        if trainer_type in _OPTIONAL_JUDGE_TRAINERS and reward_funcs is None:
            reward_funcs = reward_model if reward_model is not None else self.build_reward_model()

        if self._model is None:
            self.build_model()
        if self._tokenizer is None:
            self.build_tokenizer()
        if trainer_class is None:
            with phase_timer(f"build_trainer.resolve_class.{trainer_type}", tag="eLargeModel"):
                trainer_class = get_trainer_class(trainer_type)
        if args_class is None:
            args_class = get_training_arguments_class(trainer_type)

        argument_params = inspect.signature(args_class).parameters
        constructor_params = inspect.signature(trainer_class).parameters
        arguments_accept_extra = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in argument_params.values())
        trainer_accepts_extra = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in constructor_params.values())

        argument_overrides: dict[str, Any] = {}
        inner_argument_overrides: dict[str, Any] = {}
        runtime_overrides: dict[str, Any] = {}
        af_inner_arg_params: Mapping[str, inspect.Parameter] | None = None
        af_inner_ctor_params: Mapping[str, inspect.Parameter] | None = None
        if trainer_type == "agent_flow":
            raw_base_type = kwargs.get("base_trainer_type") or trainer_cfg.get("base_trainer_type") or "grpo"
            try:
                norm_base_type = _normalize_trainer_type(str(raw_base_type).strip())
                af_inner_arg_params = inspect.signature(get_training_arguments_class(norm_base_type)).parameters
                af_inner_ctor_params = self._agent_flow_inner_trainer_params(norm_base_type)
            except (KeyError, TypeError, ValueError):
                af_inner_arg_params = af_inner_ctor_params = None

        for key, value in kwargs.items():
            if key in BuildTrainerKws.__annotations__:
                runtime_overrides[key] = value
            elif key in argument_params:
                argument_overrides[key] = value
            elif key in constructor_params:
                runtime_overrides[key] = value
            elif (
                af_inner_arg_params is not None
                and key in af_inner_arg_params
                and (af_inner_ctor_params is None or key not in af_inner_ctor_params)
            ):
                inner_argument_overrides[key] = value
            elif arguments_accept_extra:
                argument_overrides[key] = value
            elif trainer_accepts_extra:
                runtime_overrides[key] = value
            else:
                raise TypeError(f"Unsupported trainer/argument option: {key}")

        with phase_timer("build_trainer.training_arguments", tag="eLargeModel"):
            training_args = self.build_training_arguments(args_class=args_class, **argument_overrides)

        if train_dataset is None and "mixture" in self._config:
            with phase_timer("build_trainer.get_train_source", tag="eLargeModel"):
                train_dataset = self.get_train_source()

        buckets, bucket_rule, bucket_datasets = self._build_training_buckets(trainer_cfg)

        owned_env_runtime = None
        model = self._state if self._state is not None else self._model
        if base_state_class is not None and not isinstance(model, EasyDeLState):
            model = model.to_state(base_state_class)

        def _maybe_state(aux_model: Any) -> Any:
            if aux_model is not None and base_state_class is not None and not isinstance(aux_model, EasyDeLState):
                return aux_model.to_state(base_state_class)
            return aux_model

        skipped_runtime_keys: set[str] = set()
        if trainer_type == "agent_flow":
            trainer_kwargs, skipped_runtime_keys = self._prepare_agent_flow_kwargs(
                training_args=training_args,
                model=model,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                reference_model=reference_model,
                reward_model=reward_model,
                teacher_model=teacher_model,
                reward_funcs=reward_funcs,
                base_state_class=base_state_class,
                argument_overrides=argument_overrides,
                inner_argument_overrides=inner_argument_overrides,
                kwargs=kwargs,
            )
            bind_params = self._resolve_binding_params(trainer_class, trainer_type)
        else:
            bind_params = self._resolve_binding_params(trainer_class, trainer_type)
            trainer_kwargs = {"arguments": training_args}

            # Primary model / state binding
            if "model_state" in bind_params and isinstance(model, EasyDeLState):
                trainer_kwargs["model_state"] = model
            elif "drafter_model" in bind_params:
                trainer_kwargs["drafter_model"] = model
            elif "student_model" in bind_params:
                trainer_kwargs["student_model"] = model
            else:
                trainer_kwargs["model"] = model

            # Dataset & tokenizer binding
            if "dataset_train" in bind_params:
                trainer_kwargs["dataset_train"] = train_dataset
                trainer_kwargs["dataset_eval"] = eval_dataset
            else:
                trainer_kwargs["train_dataset"] = train_dataset
                trainer_kwargs["eval_dataset"] = eval_dataset
            if trainer_type != "base" and (not bind_params or "processing_class" in bind_params):
                trainer_kwargs["processing_class"] = self._tokenizer

            # Auxiliary model bindings (reference, teacher, target)
            for param_name, provided, builder, required in (
                ("reference_model", reference_model, self.build_reference_model, False),
                ("teacher_model", teacher_model, self.build_teacher_model, False),
                ("target_model", target_model, self.build_target_model, True),
            ):
                if param_name not in bind_params:
                    continue
                if param_name == "reference_model" and trainer_type not in _EXTERNAL_REFERENCE_TRAINERS:
                    continue
                resolved_aux = _maybe_state(provided if provided is not None else builder())
                if required and resolved_aux is None:
                    raise ValueError(f"{trainer_type} training requires `{param_name}` (config key or runtime kwarg).")
                trainer_kwargs[param_name] = resolved_aux

            # Agentic required env_factory binding (e.g., agentic-moshpit)
            env_factory_param = bind_params.get("env_factory")
            if env_factory_param is not None and env_factory_param.default is inspect.Parameter.empty:
                ef = kwargs.get("env_factory")
                if ef is None:
                    raise ValueError(
                        f"{trainer_type} training requires `env_factory` kwarg — "
                        "a callable that returns an AgenticEnvironment instance."
                    )
                trainer_kwargs["env_factory"] = ef

            # Reward & environment_factory resolution
            reward_param = bind_params.get("reward_funcs")
            reward_required = (
                reward_param is not None and reward_param.default is inspect.Parameter.empty
            ) or trainer_type == "async_grpo"
            resolved_reward = reward_funcs if reward_funcs is not None else reward_model
            if reward_required and resolved_reward is None:
                resolved_reward = self.build_reward_model()

            if "environment_factory" in bind_params:
                env_factory = kwargs.get("environment_factory", kwargs.get("env_factory"))
                if trainer_type not in _SKIP_GRPO_ENV_WIRING:
                    train_dataset, env_factory, resolved_reward, owned_env_runtime = self._resolve_grpo_env_and_rewards(
                        train_dataset=train_dataset,
                        env_factory=env_factory,
                        resolved_reward=resolved_reward,
                    )
                    if "dataset_train" in trainer_kwargs:
                        trainer_kwargs["dataset_train"] = train_dataset
                    else:
                        trainer_kwargs["train_dataset"] = train_dataset
                trainer_kwargs["environment_factory"] = env_factory

            if reward_required and resolved_reward is None:
                raise ValueError(
                    f"{trainer_type} training requires `reward_model` (config key) or `reward_funcs` (runtime kwarg)."
                )
            if reward_param is not None:
                trainer_kwargs["reward_funcs"] = resolved_reward

        if buckets is not None:
            trainer_kwargs["buckets"] = buckets
            trainer_kwargs["bucket_rule"] = bucket_rule
            trainer_kwargs["bucket_datasets"] = bucket_datasets

        trainer_kwargs = {k: v for k, v in trainer_kwargs.items() if v is not None}

        for key, value in runtime_overrides.items():
            if key in skipped_runtime_keys:
                continue
            if trainer_type == "sao" and key in {"tool_guard", "compaction_controller"}:
                continue
            if key == "env_factory" and (
                "environment_factory" in bind_params or "environment_factory" in trainer_kwargs
            ):
                continue
            if key not in constructor_params and not trainer_accepts_extra:
                raise TypeError(f"Unsupported trainer runtime option: {key}")
            if key not in trainer_kwargs and value is not None:
                trainer_kwargs[key] = value

        try:
            with phase_timer(f"build_trainer.init.{trainer_type}", tag="eLargeModel"):
                trainer = trainer_class(**trainer_kwargs)
        except BaseException:
            _safe_close(owned_env_runtime)
            raise

        if owned_env_runtime is not None:
            trainer._owned_env_runtime = owned_env_runtime
            orig_teardown = getattr(trainer, "_teardown_resources", None)

            def _close_elarge_env_runtime() -> None:
                rt = getattr(trainer, "_owned_env_runtime", None)
                trainer._owned_env_runtime = None
                _safe_close(rt)

            if callable(orig_teardown):

                def _wrapped_elarge_teardown() -> None:
                    try:
                        orig_teardown()
                    finally:
                        _close_elarge_env_runtime()

                trainer._teardown_resources = _wrapped_elarge_teardown
            else:
                trainer._teardown_resources = _close_elarge_env_runtime

        if getattr(trainer, "_dataset_id_names", None) is None:
            from .builders import resolve_dataset_id_names

            names = resolve_dataset_id_names(self._config.get("mixture", {}) or {})
            if names:
                trainer._dataset_id_names = dict(enumerate(names))
        return trainer

    def eval(
        self,
        tasks: str | list[str | dict[str, Any] | Any] | BenchmarkConfig | list[BenchmarkConfig],
        num_fewshot: int | None = None,
        output_path: str | None = None,
        **eval_overrides: Unpack[EvalKwargs],
    ) -> dict[str, Any]:
        """Evaluate the model on lm-eval, frontier API, or Harbor tasks (typed by :class:`EvalKwargs`).

        Args:
            tasks: Task name(s), structured task dicts, or :class:`BenchmarkConfig` mapping(s).
            num_fewshot: Optional few-shot count overriding ``eval.num_fewshot``.
            output_path: Optional JSON path to persist evaluation results atomically.
            **eval_overrides: Per-call overrides from :class:`EvalKwargs`.

        Returns:
            Evaluation results dictionary.
        """

        def _uses_removed_task_alias(task: Any) -> bool:
            if not isinstance(task, Mapping) or "tasks" in task or "task" not in task:
                return False
            task_spec_keys = {"task", "alias", "group", "dataset_path", "dataset_name"}
            return any(key not in task_spec_keys for key in task)

        if _uses_removed_task_alias(tasks) or (
            isinstance(tasks, list) and any(_uses_removed_task_alias(task) for task in tasks)
        ):
            raise TypeError("benchmark configs must use `tasks`; the `task` alias is no longer supported.")

        should_run_benchmarks = is_benchmark_config_like(tasks) or (
            isinstance(tasks, list) and tasks and all(isinstance(task, Mapping) and "tasks" in task for task in tasks)
        )
        if should_run_benchmarks:
            benchmark_overrides = dict(eval_overrides)
            if num_fewshot is not None:
                benchmark_overrides["num_fewshot"] = num_fewshot
            return self.run_benchmarks(benchmarks=tasks, output_path=output_path, **benchmark_overrides)

        task_list = [tasks] if isinstance(tasks, str) else list(tasks)
        eval_config = {**self._config.get("eval", {}), **eval_overrides}

        from easydel.inference.evaluations import create_eval_tracker_from_config

        resolved_track_model = eval_config.get("served_model") or self.model_name or None
        with create_eval_tracker_from_config(eval_config, model_name=resolved_track_model, tasks=task_list) as tracker:
            results = self._eval_task_list(
                task_list=task_list,
                eval_config=eval_config,
                num_fewshot=num_fewshot,
                engine_instance=None,
                tracker=tracker,
            )

        if output_path:
            write_text_atomic(output_path, json.dumps(make_serializable(results), indent=2, ensure_ascii=False))
            logger.info(f"eval results saved to: {output_path}")
        return results

    def _eval_task_list(
        self,
        *,
        task_list: list[Any],
        eval_config: dict[str, Any],
        num_fewshot: int | None = None,
        engine_instance: eSurge | None = None,
        tracker: Any | None = None,
    ) -> dict[str, Any]:
        """Partition and execute a flat task list across API, Harbor, and lm-eval runners."""
        from easydel.inference.evaluations import (
            ApiBenchmarkConfig,
            HarborEvalConfig,
            partition_eval_tasks,
            run_api_benchmarks,
            run_harbor_benchmarks,
        )

        api_tasks, harbor_tasks, lm_eval_tasks = partition_eval_tasks(task_list)
        lm_eval_only_config = {k: v for k, v in eval_config.items() if k not in _FRONTIER_EVAL_ONLY_KEYS}
        esurge_runtime = normalize_esurge_sections(self._config.get("esurge", {}))["runtime"]
        max_length = esurge_runtime.get("max_model_len", 8192)
        fallback_batch_size = esurge_runtime.get("max_num_seqs", 32)

        def _run_lm_eval(surge_engine: Any, *, stop_engine: bool) -> dict[str, Any]:
            if self._tokenizer is None:
                self.build_tokenizer()
            res = run_lm_eval_with_esurge(
                surge=surge_engine,
                processor=self._tokenizer,
                tasks=lm_eval_tasks,
                max_length=max_length,
                fallback_batch_size=fallback_batch_size,
                num_fewshot=num_fewshot,
                eval_config=lm_eval_only_config,
                stop_engine=stop_engine,
                summary_logger=logger,
            )
            if tracker is not None:
                tracker.log_lm_eval_results(res)
            return res

        if not api_tasks and not harbor_tasks:
            owns_engine = engine_instance is None
            return _run_lm_eval(self.build_esurge() if owns_engine else engine_instance, stop_engine=owns_engine)

        raw_oai, raw_anth = eval_config.get("openai_url"), eval_config.get("anthropic_url")
        oai_url = raw_oai.strip() if isinstance(raw_oai, str) and raw_oai.strip() else None
        anth_url = raw_anth.strip() if isinstance(raw_anth, str) and raw_anth.strip() else None

        raw_limit = eval_config.get("limit")
        int_limit: int | None = None
        if isinstance(raw_limit, int) and not isinstance(raw_limit, bool):
            int_limit = raw_limit
        elif isinstance(raw_limit, float) and raw_limit >= 1.0:
            int_limit = int(raw_limit)

        api_res: dict[str, Any] | None = None
        harbor_res: dict[str, Any] | None = None
        lm_eval_res: dict[str, Any] | None = None
        resolved_model = str(eval_config.get("served_model") or self.model_name or "default")

        def _run_remote_runners(ep_oai: str | None, ep_anth: str | None, model_id: str) -> None:
            nonlocal api_res, harbor_res
            max_retries = int(eval_config["max_retries"]) if eval_config.get("max_retries") is not None else 3
            if api_tasks:
                effective_oai = ep_oai or (f"{ep_anth.rstrip('/')}/v1" if ep_anth else "")
                api_res = run_api_benchmarks(
                    api_tasks,
                    config=ApiBenchmarkConfig(
                        openai_url=effective_oai,
                        model=model_id,
                        api_key=str(eval_config.get("api_key") or ""),
                        k=eval_config.get("k"),
                        max_tokens=eval_config.get("max_tokens"),
                        temperature=eval_config.get("temperature"),
                        top_p=eval_config.get("top_p"),
                        reasoning_effort=eval_config.get("reasoning_effort"),
                        enable_thinking=eval_config.get("enable_thinking"),
                        concurrency=int(eval_config.get("concurrency") or 64),
                        limit=int_limit,
                        max_retries=max_retries,
                        code_timeout_s=float(eval_config.get("code_timeout_s") or 6.0),
                        output_dir=eval_config.get("output_dir"),
                        overwrite=bool(eval_config.get("overwrite", False)),
                        system_prompt=eval_config.get("system_instruction"),
                    ),
                    tracker=tracker,
                )
            if harbor_tasks:
                harbor_res = run_harbor_benchmarks(
                    harbor_tasks,
                    config=HarborEvalConfig(
                        openai_url=ep_oai,
                        anthropic_url=ep_anth,
                        api_key=str(eval_config.get("api_key") or ""),
                        served_model=model_id,
                        agent=eval_config.get("agent") or "claude-code",
                        reasoning_effort=eval_config.get("reasoning_effort") or "xhigh",
                        concurrency=int(eval_config.get("concurrency") or 16),
                        n_attempts=int(eval_config.get("k") or 1),
                        max_retries=max_retries,
                        claude_max_output_tokens=(
                            int(eval_config["claude_max_output_tokens"])
                            if eval_config.get("claude_max_output_tokens") is not None
                            else 64000
                        ),
                        n_tasks=int_limit,
                        shard_index=eval_config.get("shard_index"),
                        num_shards=eval_config.get("num_shards"),
                        include_task_names=eval_config.get("include_task_names"),
                        exclude_task_names=eval_config.get("exclude_task_names"),
                        output_dir=eval_config.get("output_dir"),
                        harbor_bin=eval_config.get("harbor_bin"),
                        use_sudo_docker=bool(eval_config.get("use_sudo_docker", False)),
                        enable_docker_cleanup=bool(eval_config.get("enable_docker_cleanup", True)),
                        docker_prune_interval_s=float(eval_config.get("docker_prune_interval_s") or 300.0),
                        poll_interval_s=float(eval_config.get("poll_interval_s") or 10.0),
                        gcs_backup_dir=eval_config.get("gcs_backup_dir"),
                    ),
                    tracker=tracker,
                )

        if oai_url or anth_url:
            _run_remote_runners(oai_url, anth_url, resolved_model)
            if lm_eval_tasks:
                owns_lm = engine_instance is None
                lm_eval_res = _run_lm_eval(self.build_esurge() if owns_lm else engine_instance, stop_engine=owns_lm)
        else:
            owns_local = engine_instance is None
            surge = self.build_esurge() if owns_local else engine_instance
            try:
                with _ephemeral_esurge_api_server(
                    surge, served_model=eval_config.get("served_model") or self.model_name
                ) as (local_oai, local_anth, local_model):
                    resolved_model = local_model
                    _run_remote_runners(local_oai, local_anth, local_model)
                if lm_eval_tasks:
                    lm_eval_res = _run_lm_eval(surge, stop_engine=False)
            finally:
                if owns_local:
                    try:
                        surge.terminate()
                    except Exception:
                        pass

        combined: dict[str, Any] = {
            "results": {},
            "config": {
                "model": resolved_model,
                "tasks": [t if isinstance(t, str) else str(t) for t in task_list],
                "api_tasks": list(api_tasks),
                "harbor_tasks": list(harbor_tasks),
                "lm_eval_tasks": [t if isinstance(t, str) else str(t) for t in lm_eval_tasks],
            },
        }
        for key, part in (("api", api_res), ("harbor", harbor_res), ("lm_eval", lm_eval_res)):
            if part is not None:
                combined["results"].update(part.get("results") or {})
                combined[key] = part
        if lm_eval_res is not None and "versions" in lm_eval_res:
            combined["versions"] = lm_eval_res["versions"]
        return combined

    def run_benchmarks(
        self,
        benchmarks: BenchmarkConfig | list[BenchmarkConfig],
        output_path: str | None = None,
        engine_instance: eSurge | None = None,
        **default_eval_overrides: Unpack[EvalKwargs],
    ) -> dict[str, Any]:
        """Run one or more named benchmark suites sequentially, sharing a single eSurge engine."""
        from easydel.inference.evaluations import create_eval_tracker_from_config, partition_eval_tasks

        default_eval_config = {**self._config.get("eval", {}), **default_eval_overrides}
        resolved_benchmarks = normalize_benchmark_configs(benchmarks, default_eval_config=default_eval_config)
        if not resolved_benchmarks:
            return {"benchmarks": {}}

        def _needs_local_engine(bm: Any) -> bool:
            api_t, harbor_t, lm_t = partition_eval_tasks(bm.tasks)
            if lm_t:
                return True
            if api_t or harbor_t:
                oai, anth = bm.eval_kwargs.get("openai_url"), bm.eval_kwargs.get("anthropic_url")
                return not ((isinstance(oai, str) and oai.strip()) or (isinstance(anth, str) and anth.strip()))
            return False

        needs_local = any(_needs_local_engine(bm) for bm in resolved_benchmarks)
        if any(partition_eval_tasks(bm.tasks)[2] for bm in resolved_benchmarks) and self._tokenizer is None:
            self.build_tokenizer()

        owns_engine = engine_instance is None and needs_local
        if owns_engine:
            engine_instance = self.build_esurge()

        all_tasks = [t for bm in resolved_benchmarks for t in bm.tasks]
        resolved_track_model = default_eval_config.get("served_model") or self.model_name or None
        benchmark_results: dict[str, dict[str, Any]] = {}
        try:
            with create_eval_tracker_from_config(
                default_eval_config, model_name=resolved_track_model, tasks=all_tasks
            ) as tracker:
                for benchmark in resolved_benchmarks:
                    logger.info(f"Running benchmark {benchmark.name}: {benchmark.tasks}")
                    benchmark_results[benchmark.name] = self._eval_task_list(
                        task_list=benchmark.tasks,
                        eval_config=benchmark.eval_kwargs,
                        num_fewshot=None,
                        engine_instance=engine_instance,
                        tracker=tracker,
                    )
        finally:
            if owns_engine and engine_instance is not None:
                try:
                    engine_instance.terminate()
                except Exception:
                    pass

        results: dict[str, Any] = {"benchmarks": benchmark_results}
        if output_path:
            write_text_atomic(output_path, json.dumps(make_serializable(results), indent=2, ensure_ascii=False))
            logger.info(f"eval results saved to: {output_path}")
        return results

    def __repr__(self) -> str:
        task_str = f"TaskType.{self.task.name}" if self.task else "None"
        dtype_str = repr(self._config.get("loader", {}).get("dtype", "default"))
        quant = self._config.get("quantization", {})
        quant_str = f", quantization={quant['method']!r}" if quant.get("method") else ""
        axis_dims = self._config.get("sharding", {}).get("axis_dims")
        shard_str = f", sharding={axis_dims}" if axis_dims and axis_dims != (1, 1, 1, 1, -1, 1) else ""
        return f"eLargeModel(model={self.model_name!r}, task={task_str}, dtype={dtype_str}{quant_str}{shard_str})"

    def __str__(self) -> str:
        w = 53

        def _fmt(val: Any) -> str:
            if val is None:
                return "none"
            if hasattr(val, "value"):
                return str(val.value) if val.value else "none"
            if hasattr(val, "name"):
                return val.name.lower()
            return str(val)

        def _line(content: str) -> str:
            return f"║ {content:<{w}}║"

        sep = f"╟{'─' * (w + 1)}╢"
        lines = [
            f"╔{'═' * (w + 1)}╗",
            f"║{'eLargeModel':^{w + 1}}║",
            f"║{self.model_name or 'not set':^{w + 1}}║",
            f"╠{'═' * (w + 1)}╣",
        ]

        loader = self._config.get("loader", {})
        task_str = self.task.name.lower() if self.task else "auto"
        lines.append(_line(f"▸ dtype: {loader.get('dtype', 'default'):<12} ▸ task: {task_str}"))
        lines.append(_line(f"▸ precision: {loader.get('precision', 'default')}"))

        sharding = self._config.get("sharding", {})
        dims = sharding.get("axis_dims")
        if dims:
            auto = "auto" if sharding.get("auto_shard_model") else "manual"
            lines.append(_line(f"▸ shard: ({','.join(str(d) for d in dims)}) {auto}"))
        lines.append(sep)

        base_cfg = self._config.get("base_config", {}).get("values", {})
        for label, key in (
            ("attn", "attn_mechanism"),
            ("mla_attn", "mla_attn_mechanism"),
            ("moe", "moe_method"),
            ("grad_ckpt", "gradient_checkpointing"),
        ):
            if key in base_cfg:
                formatted = _fmt(base_cfg[key])
                if key == "gradient_checkpointing" and not formatted:
                    formatted = "disabled"
                pad = "  " if label == "moe" else " "
                lines.append(_line(f"▸ {label}:{pad}{formatted}"))

        quant = self._config.get("quantization", {})
        if quant.get("method"):
            lines.append(_line(f"▸ quant: {quant['method']} (group:{quant.get('group_size', 128)})"))

        esurge = normalize_esurge_sections(self._config.get("esurge", {}))
        runtime, cache = esurge["runtime"], esurge["cache"]
        if runtime or cache:
            lines.extend(
                [
                    sep,
                    _line("eSurge"),
                    _line(f"▸ {runtime.get('max_model_len', 0):,} context x {runtime.get('max_num_seqs', 0)} sequences"),
                ]
            )
            parts = []
            if cache.get("hbm_utilization", 0):
                parts.append(f"{cache['hbm_utilization']:.0%} HBM")
            if cache.get("page_size"):
                parts.append(f"page:{cache['page_size']}")
            if cache.get("enable_prefix_caching"):
                parts.append("prefix_cache")
            if runtime.get("min_input_pad"):
                parts.append(f"pad:{runtime['min_input_pad']}")
            if parts:
                lines.append(_line(f"▸ {' │ '.join(parts)}"))

        trainer = self._config.get("trainer", {})
        if trainer.get("trainer_type"):
            lines.extend([sep, _line(f"Training: {str(trainer['trainer_type']).upper()}")])
            parts = []
            lr = trainer.get("learning_rate")
            if isinstance(lr, (int, float)) and lr:
                parts.append(f"lr:{lr:.2e}")
            if trainer.get("num_train_epochs"):
                parts.append(f"epochs:{trainer['num_train_epochs']}")
            if trainer.get("total_batch_size"):
                parts.append(f"batch:{trainer['total_batch_size']}")
            if parts:
                lines.append(_line(f"▸ {' │ '.join(parts)}"))

        model_icon, model_status = ("●", "loaded") if self._model is not None else ("○", "not loaded")
        tok_icon, tok_status = ("●", "loaded") if self._tokenizer is not None else ("○", "not loaded")
        lines.extend(
            [
                sep,
                _line(f"{model_icon} model: {model_status}   {tok_icon} tokenizer: {tok_status}"),
                f"╚{'═' * (w + 1)}╝",
            ]
        )
        return "\n".join(lines)
