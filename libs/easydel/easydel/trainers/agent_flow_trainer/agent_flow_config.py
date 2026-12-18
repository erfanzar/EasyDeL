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
"""Configuration for :class:`AgentFlowTrainer` multi-turn agentic RL."""

from __future__ import annotations

import collections.abc
import math
import typing as tp
from dataclasses import dataclass, field

from easydel.utils import Registry
from easydel.utils.compiling_utils import hash_fn

from ..training_configurations import TrainingArguments


def _normalize_base_trainer_type(name: str) -> str:
    """Normalize a base trainer name, resolving eLarge trainer-type aliases."""
    normalized = str(name).strip().lower()
    try:
        from easydel.infra.elarge.types.training import _normalize_trainer_type

        return _normalize_trainer_type(normalized)
    except Exception:
        return normalized


def _reconstruct_base_config(cfg_cls: type, raw: collections.abc.Mapping[str, tp.Any]) -> tp.Any:
    """Reconstruct an inner trainer config from a mapping via ``from_dict``, normalizing derived fields."""
    payload = dict(raw)
    # GRPOConfig.__post_init__ derives generation_batch_size = total_batch_size * steps_per_generation
    # after rejecting both being set, so a full to_dict() snapshot carries both and would otherwise fail reload.
    gen_bs = payload.get("generation_batch_size")
    steps_per_gen = payload.get("steps_per_generation")
    total_bs = payload.get("total_batch_size")
    if (
        gen_bs is not None
        and steps_per_gen is not None
        and total_bs is not None
        and int(gen_bs) == int(total_bs) * int(steps_per_gen)
    ):
        payload.pop("generation_batch_size", None)
    if hasattr(cfg_cls, "from_dict") and callable(cfg_cls.from_dict):
        return cfg_cls.from_dict(payload)
    return cfg_cls(**payload)


def _is_json_serializable(value: tp.Any) -> bool:
    """Return whether ``value`` is a pure JSON-serializable structure (not a runtime callable/instance)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_serializable(item) for item in value)
    if isinstance(value, collections.abc.Mapping):
        return all(isinstance(k, str) and _is_json_serializable(v) for k, v in value.items())
    return False


@Registry.register("trainer-arguments", "agent_flow")
@dataclass
class AgentFlowConfig(TrainingArguments):
    """Configuration for multi-turn :class:`AgentFlowTrainer` wrapping any RL/distillation trainer.

    Args:
        base_trainer_type: Registry name of the underlying trainer algorithm
            (e.g. ``"grpo"``, ``"gmpo"``, ``"gdpo"``, ``"reinforce_plus_plus"``,
            ``"ppo"``, ``"vapo"``, ``"gkd"``, ``"on_policy_distillation"``).
        base_config: Optional pre-built ``TrainingArguments`` or dict of overrides
            used when constructing the underlying trainer.
        environment: Environment name, mapping specification, or ``None``.
        environment_backend: Sandbox backend (``"kiri"``, ``"docker"``, ``"auto"``,
            or ``"local"``).
        environment_endpoints: Optional explicit list of Kiri/Docker endpoints.
        max_turns: Maximum interaction turns per multi-turn episode.
        context_mode: Multi-turn context strategy: ``"append"`` (default),
            ``"sliding_window"``, or ``"reset_with_summary"``.
        sliding_window_turns: Number of recent turns retained when
            ``context_mode == "sliding_window"``.
        gamma: Discount factor applied when ``reward_mode == "discounted_sum"``
            and for per-turn return-to-go attribution.
        reward_mode: How multi-turn step rewards aggregate into episode reward:
            ``"sum"``, ``"terminal"``, or ``"discounted_sum"``.
        max_workers: Maximum concurrent environment rollout workers.
        group_size: Optional rollouts per prompt group (defaults to the inner
            trainer's ``num_generations`` / ``num_return_sequences`` or ``1``).
        max_prompt_length: Maximum prompt token length.
        max_completion_length: Maximum completion/trajectory token length.
        num_generations: Optional group size forwarded to the base config.
        skip_apply_chat_template: Skip chat template formatting on prompts.
    """

    trainer_prefix: str | None = field(
        default="AgentFlow",
        metadata={"help": "Default prefix for AgentFlow checkpoints and logs."},
    )
    base_trainer_type: str = field(
        default="grpo",
        metadata={"help": "Registry name of the underlying RL/distillation trainer."},
    )
    base_config: tp.Any = field(
        default=None,
        metadata={"help": "Optional pre-built base trainer config or dict of overrides."},
    )
    environment: tp.Any = field(
        default=None,
        metadata={"help": "Environment name, mapping specification, PrimeHubEnvironments, or factory."},
    )
    prime_hub_envs: tp.Any = field(
        default=None,
        metadata={
            "help": (
                "Optional Prime Intellect Environments Hub slug(s) or specs "
                "(e.g. ['primeintellect/swe-rebench-v2', ('will/wordle@0.1.3', 0.25)] or "
                "'prime_hub:owner/env1,owner/env2'). Automatically wires both the training dataset "
                "and environment factory in AgentFlowTrainer."
            )
        },
    )
    environment_backend: str = field(
        default="local",
        metadata={"help": "Sandbox backend for environment execution ('local', 'kiri', 'docker', 'auto')."},
    )
    environment_endpoints: list[str] | str | None = field(
        default=None,
        metadata={
            "help": "Optional explicit sandbox daemon endpoints, or 'shm:N' / 'pod-shm:N' to auto-boot in /dev/shm."
        },
    )
    max_turns: int = field(
        default=8,
        metadata={"help": "Maximum interaction turns per multi-turn episode."},
    )
    context_mode: str = field(
        default="append",
        metadata={"help": "Multi-turn context strategy: 'append', 'sliding_window', or 'reset_with_summary'."},
    )
    sliding_window_turns: int | None = field(
        default=None,
        metadata={"help": "Number of recent turns kept when context_mode='sliding_window'."},
    )
    gamma: float = field(
        default=1.0,
        metadata={"help": "Discount factor for multi-turn return-to-go and discounted_sum rewards."},
    )
    reward_mode: str = field(
        default="sum",
        metadata={"help": "Episode reward aggregation: 'sum', 'terminal', or 'discounted_sum'."},
    )
    max_workers: int = field(
        default=8,
        metadata={"help": "Maximum concurrent environment rollout workers."},
    )
    group_size: int | None = field(
        default=None,
        metadata={"help": "Optional explicit number of episodes per prompt group."},
    )
    max_prompt_length: int = field(
        default=1024,
        metadata={"help": "Maximum prompt length in tokens."},
    )
    max_completion_length: int = field(
        default=1024,
        metadata={"help": "Maximum completion/trajectory length in tokens."},
    )
    per_turn_max_tokens: int | None = field(
        default=None,
        metadata={"help": "Optional per-turn generation token cap passed to rollout()."},
    )
    max_obs_tokens_per_turn: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optional per-turn observation token cap. When None and per_turn_max_tokens is set, "
                "auto-caps observations so max_turns * per_turn_max_tokens + observations fit inside "
                "max_completion_length."
            )
        },
    )
    num_generations: int | None = field(
        default=None,
        metadata={"help": "Optional number of generations per prompt forwarded to base config."},
    )
    skip_apply_chat_template: bool = field(
        default=False,
        metadata={"help": "Skip chat template formatting on prompts."},
    )
    dynamic_sampling_oversample_factor: float = field(
        default=1.0,
        metadata={
            "help": (
                "Prompt-group oversampling multiplier (>= 1.0) per generation wave. When > 1.0 (e.g. 2.0), "
                "all hosts pull oversampled prompt groups in lockstep, roll them out concurrently, and keep "
                "the first target_num_groups informative groups (std(reward) > 0 when dynamic_sampling=True), "
                "immediately aborting slower straggler groups."
            )
        },
    )
    allow_harness_compaction: bool = field(
        default=True,
        metadata={
            "help": (
                "When True, configure HarnessTITOGateway with max_context_tokens=max_prompt_length+max_completion_length "
                "so CLI harnesses receive protocol-native HTTP 400 context-overflow errors instead of silent left-clipping, "
                "enabling automatic harness compaction and multi-segment TITO RL training."
            )
        },
    )
    token_efficiency_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Ordering-safe within-group token-efficiency shaping weight (>= 0.0). When > 0.0, penalizes longer "
                "correct rollouts relative to the shortest correct rollout in the same group while keeping every "
                "correct rollout strictly above every incorrect rollout (and sparing hard prompts with only 1 correct "
                "rollout)."
            )
        },
    )
    token_efficiency_pass_threshold: float = field(
        default=0.5,
        metadata={"help": "Base episode reward threshold (>=) defining a correct rollout for token-efficiency shaping."},
    )
    token_efficiency_soft_budget: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optional soft action-token budget (>= 1) above which correct rollouts incur a bounded linear "
                "overlong taper when token_efficiency_overlong_weight > 0.0."
            )
        },
    )
    token_efficiency_overlong_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Maximum overlong taper penalty (>= 0.0) applied to correct rollouts whose total action tokens "
                "(across primary and prior compaction segments) exceed token_efficiency_soft_budget."
            )
        },
    )

    def __post_init__(
        self,
        max_sequence_length: int | None,
        quantization_block: int | None,
    ) -> None:
        super().__post_init__(max_sequence_length=max_sequence_length, quantization_block=quantization_block)
        if self.max_turns <= 0:
            raise ValueError(f"`max_turns` must be positive; got {self.max_turns}.")
        if self.context_mode not in {"append", "sliding_window", "reset_with_summary"}:
            raise ValueError(
                f"`context_mode` must be 'append', 'sliding_window', or 'reset_with_summary'; got {self.context_mode!r}."
            )
        if (
            self.context_mode == "sliding_window"
            and self.sliding_window_turns is not None
            and self.sliding_window_turns <= 0
        ):
            raise ValueError(f"`sliding_window_turns` must be positive; got {self.sliding_window_turns}.")
        if self.reward_mode not in {"sum", "terminal", "discounted_sum"}:
            raise ValueError(f"`reward_mode` must be 'sum', 'terminal', or 'discounted_sum'; got {self.reward_mode!r}.")
        if not 0.0 <= float(self.gamma) <= 1.0:
            raise ValueError(f"`gamma` must be in [0, 1]; got {self.gamma}.")
        if self.max_workers <= 0:
            raise ValueError(f"`max_workers` must be positive; got {self.max_workers}.")
        if self.group_size is not None and self.group_size <= 0:
            raise ValueError(f"`group_size` must be positive; got {self.group_size}.")
        if (
            isinstance(self.dynamic_sampling_oversample_factor, bool)
            or float(self.dynamic_sampling_oversample_factor) < 1.0
        ):
            raise ValueError(
                f"`dynamic_sampling_oversample_factor` must be >= 1.0; got {self.dynamic_sampling_oversample_factor!r}."
            )
        self.dynamic_sampling_oversample_factor = float(self.dynamic_sampling_oversample_factor)
        self.allow_harness_compaction = bool(self.allow_harness_compaction)
        if (
            isinstance(self.token_efficiency_weight, bool)
            or not math.isfinite(float(self.token_efficiency_weight))
            or float(self.token_efficiency_weight) < 0.0
        ):
            raise ValueError(
                f"`token_efficiency_weight` must be finite and >= 0.0; got {self.token_efficiency_weight!r}."
            )
        self.token_efficiency_weight = float(self.token_efficiency_weight)
        if isinstance(self.token_efficiency_pass_threshold, bool) or not math.isfinite(
            float(self.token_efficiency_pass_threshold)
        ):
            raise ValueError(
                f"`token_efficiency_pass_threshold` must be finite; got {self.token_efficiency_pass_threshold!r}."
            )
        self.token_efficiency_pass_threshold = float(self.token_efficiency_pass_threshold)
        if self.token_efficiency_soft_budget is not None:
            if (
                isinstance(self.token_efficiency_soft_budget, bool)
                or not isinstance(self.token_efficiency_soft_budget, int)
                or self.token_efficiency_soft_budget < 1
            ):
                raise ValueError(
                    "`token_efficiency_soft_budget` must be an integer >= 1 or None; "
                    f"got {self.token_efficiency_soft_budget!r}."
                )
        if (
            isinstance(self.token_efficiency_overlong_weight, bool)
            or not math.isfinite(float(self.token_efficiency_overlong_weight))
            or float(self.token_efficiency_overlong_weight) < 0.0
        ):
            raise ValueError(
                "`token_efficiency_overlong_weight` must be finite and >= 0.0; "
                f"got {self.token_efficiency_overlong_weight!r}."
            )
        self.token_efficiency_overlong_weight = float(self.token_efficiency_overlong_weight)
        self.environment_backend = str(self.environment_backend).strip().lower()
        if self.environment_backend not in {"local", "kiri", "docker", "auto"}:
            raise ValueError(
                f"`environment_backend` must be 'local', 'kiri', 'docker', or 'auto'; got {self.environment_backend!r}."
            )
        self.base_trainer_type = _normalize_base_trainer_type(self.base_trainer_type)
        if self.base_trainer_type in {"agent_flow", "agent-flow"}:
            raise ValueError("`base_trainer_type` cannot be 'agent_flow' (recursive wrapping is disallowed).")
        if not _is_supported_base_trainer_type(self.base_trainer_type):
            raise ValueError(
                f"`base_trainer_type` {self.base_trainer_type!r} is not supported by AgentFlowTrainer. "
                "AgentFlow adapts episodes for the GRPO family, the PPO/VAPO family, online DPO, and the supported "
                f"distillation family; supported values: {sorted(AGENT_FLOW_BASE_TRAINER_TYPES)} "
                "(or any compatible registered subclass of those trainers)."
            )

        self.validate_inner_config(self.base_config)

    def validate_inner_config(self, config: tp.Any) -> None:
        """Reject sampling and baseline combinations the episode adapter cannot represent."""
        get = config.get if isinstance(config, collections.abc.Mapping) else lambda key: getattr(config, key, None)
        if get("divergence_type") in {"topk_tv", "topk_kl"}:
            raise ValueError(
                "AgentFlow does not collect top-k behavior distributions for DPPO. Use binary_tv or binary_kl."
            )
        if self.base_trainer_type == "rloo" or get("advantage_estimator") == "leave_one_out":
            if self.group_size is not None and self.group_size < 2:
                raise ValueError("AgentFlow RLOO requires group_size >= 2.")

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize this config, normalizing Prime Hub specs and omitting non-JSON-serializable runtime objects."""
        result = super().to_dict()
        env_val = self.environment
        if hasattr(env_val, "to_config") and callable(env_val.to_config):
            result["environment"] = env_val.to_config()
        elif hasattr(env_val, "to_dict") and callable(env_val.to_dict):
            result["environment"] = env_val.to_dict()
        elif not _is_json_serializable(env_val):
            result.pop("environment", None)

        ph_val = self.prime_hub_envs
        if hasattr(ph_val, "to_config") and callable(ph_val.to_config):
            result["prime_hub_envs"] = ph_val.to_config()
        elif isinstance(ph_val, (list, tuple)):
            serialized_list: list[tp.Any] = []
            for item in ph_val:
                if hasattr(item, "to_dict") and callable(item.to_dict):
                    serialized_list.append(item.to_dict())
                elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    serialized_list.append({"name": item[0], "weight": float(item[1])})
                elif _is_json_serializable(item):
                    serialized_list.append(item)
            result["prime_hub_envs"] = serialized_list
        elif not _is_json_serializable(ph_val):
            result.pop("prime_hub_envs", None)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, tp.Any]) -> AgentFlowConfig:
        """Deserialize an :class:`AgentFlowConfig`, reconstructing ``base_config`` via its ``from_dict``."""
        payload = dict(data)
        raw_base_cfg = payload.get("base_config")
        if isinstance(raw_base_cfg, collections.abc.Mapping):
            base_type = _normalize_base_trainer_type(payload.get("base_trainer_type", "grpo"))
            cfg_cls = Registry.get("trainer-arguments", base_type)
            if isinstance(cfg_cls, type):
                payload["base_config"] = _reconstruct_base_config(cfg_cls, raw_base_cfg)
        return super().from_dict(payload)

    __hash__ = hash_fn


# Registered trainer names whose classes ``AgentFlowTrainer._adapt_episodes_to_trainer`` knows how to feed:
# OnlineDPOTrainer (preference pairs), PPOTrainer / VAPOTrainer (returns/advantages/values), the supported
# distillation family (GKD / OnPolicyDistillation / SeqKD / SSD), and compatible GRPOTrainer subclasses
# (the default advantage layout). Offline trainers (sft, dpo, kto, ...) and custom-step trainers with
# incompatible batch contracts (sdpo, sdft, nash-md, xpo, sao, compaction_rl, agentic-moshpit) are excluded.
AGENT_FLOW_BASE_TRAINER_TYPES: frozenset[str] = frozenset(
    {
        # GRPO family (compatible with grpo_step).
        "async_grpo",
        "dppo",
        "gdpo",
        "gmpo",
        "grpo",
        "gspo",
        "gspo_token",
        "nemo_gym",
        "reinforce_plus_plus",
        "rloo",
        "rlvr",
        # PPO family (compatible with ppo_step).
        "ppo",
        "vapo",
        # Preference pairs.
        "online_dpo",
        # On-policy / sequence distillation family with implemented batch adapters.
        "gkd",
        "on_policy_distillation",
        "seq_kd",
        "ssd",
    }
)


def _unsupported_base_trainer_classes() -> tuple[type, ...]:
    """Return concrete trainer base classes whose custom steps/constructors are incompatible with AgentFlow."""
    from .._online_rl.trainer import OnlineActorCriticTrainer
    from ..agentic_moshpit import AgenticMoshPitTrainer
    from ..group_filtered_policy_optimization import GFPOTrainer
    from ..grpo_replay_buffer_trainer import GRPOWithReplayBufferTrainer
    from ..minillm_trainer import MiniLLMTrainer
    from ..nash_md_trainer import NashMDTrainer
    from ..papo_trainer import PAPOTrainer
    from ..self_distillation_policy_optimization import SDPOTrainer
    from ..xpo_trainer import XPOTrainer

    return (
        AgenticMoshPitTrainer,
        # AgentFlow replaces preprocessing, which would bypass these objectives.
        GFPOTrainer,
        GRPOWithReplayBufferTrainer,
        MiniLLMTrainer,
        PAPOTrainer,
        NashMDTrainer,
        XPOTrainer,
        SDPOTrainer,
        OnlineActorCriticTrainer,
    )


def _is_supported_base_trainer_cls(trainer_cls: type) -> bool:
    """Return whether ``trainer_cls`` is supported by :class:`AgentFlowTrainer`."""
    if issubclass(trainer_cls, _unsupported_base_trainer_classes()):
        return False
    from ..generalized_knowledge_distillation_trainer import GKDTrainer
    from ..group_relative_policy_optimization import GRPOTrainer
    from ..on_policy_distillation_trainer import OnPolicyDistillationTrainer
    from ..online_dpo_trainer import OnlineDPOTrainer
    from ..proximal_policy_optimization_trainer import PPOTrainer
    from ..seq_kd_trainer import SeqKDTrainer
    from ..ssd_trainer import SSDTrainer

    return issubclass(
        trainer_cls,
        (GRPOTrainer, PPOTrainer, OnlineDPOTrainer, GKDTrainer, OnPolicyDistillationTrainer, SeqKDTrainer, SSDTrainer),
    )


def _is_supported_base_trainer_type(name: str) -> bool:
    """Return whether AgentFlow can adapt episodes for the trainer registered as ``name``.

    Built-in names are checked against :data:`AGENT_FLOW_BASE_TRAINER_TYPES`. Any other name is accepted
    only when it is registered as a trainer whose class subclasses one of the supported families and is
    not one of the explicitly incompatible custom-step trainers, so user-registered GRPO/PPO/OnlineDPO/
    distillation variants keep working.
    """
    normalized = _normalize_base_trainer_type(name)
    if normalized in AGENT_FLOW_BASE_TRAINER_TYPES:
        return True
    trainer_cls = Registry.get("trainer", normalized)
    if not isinstance(trainer_cls, type):
        return False
    return _is_supported_base_trainer_cls(trainer_cls)


__all__ = [
    "AGENT_FLOW_BASE_TRAINER_TYPES",
    "AgentFlowConfig",
    "_is_supported_base_trainer_cls",
    "_normalize_base_trainer_type",
    "_reconstruct_base_config",
    "_unsupported_base_trainer_classes",
]
