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

"""Reinforcement learning environments, Kiri/sandbox runtimes, and async rollout collectors."""

from ._base import (
    SandboxBashTool,
    SandboxEditFileTool,
    SandboxEnvironment,
    SandboxPythonTool,
    SandboxReadFileTool,
    SandboxWriteFileTool,
    build_environment,
    list_environments,
    make_environment_factory,
    register_environment,
)
from .async_collector import (
    AsyncEnvironmentRolloutCollector,
    EpisodeRecord,
    GeneratedTurn,
    GroupRolloutBatch,
)
from .auto import AutoEnvironment, is_unscorable, make_environment_reward_fn
from .code_judge import CodeJudgeEnvironment, extract_code_block
from .harnesses import (
    ContextLengthExceededError,
    GatewayTurnOutput,
    HarnessEnvironment,
    HarnessPreset,
    HarnessTITOGateway,
    get_harness_preset,
    list_harnesses,
    register_harness,
)
from .judge import (
    JudgeClient,
    JudgeError,
    LLMJudgeEnvironment,
    PairwiseJudge,
    RequestRateLimiter,
    RubricJudge,
    make_judge_reward_fn,
    parse_judge_json,
)
from .kiri_installer import install_kiri, owned_kiri_daemons, shutdown_kiri_daemons
from .prime_hub import (
    DEFAULT_BLOCKED_EVAL_ENVS,
    PrimeHubEnvironments,
    PrimeHubEnvSpec,
    PrimeRolloutMode,
    PrimeVerifiersEnvironment,
    check_eval_contamination,
    clear_prime_environment_cache,
    install_prime_environment,
    is_prime_hub_spec,
    load_prime_environment,
    parse_prime_hub_shorthand,
)
from .python_tir import StatefulPythonEnvironment
from .rewards import (
    RewardShaper,
    StructuralValidity,
    compose_outcome_reward,
    correct_answer_floor,
    count_think_tokens,
    gate_invalid,
    lexicographic_blend,
    structural_validity,
    think_budget_penalty,
    validate_structural_config,
)
from .runtime import (
    ContainerConfig,
    ContainerSandboxSession,
    EngineSocketClient,
    ExecResult,
    KiriDaemonBudget,
    KiriRuntime,
    LocalSandboxSession,
    SandboxInfraError,
    SandboxPool,
    SandboxSession,
    discover_engine_endpoint,
)
from .swe_repo import (
    SWERepoEnvironment,
    apply_bug_patch_cleanly,
    clear_repo_archive_cache,
    seed_repo_archive_files,
)
from .synthetic import DifficultyTracker, SyntheticTaskStream, TaskSanityReport, TaskVerificationGate
from .synthetic_tool import SyntheticToolEnvironment
from .terminal import TerminalEnvironment

__all__ = (
    "DEFAULT_BLOCKED_EVAL_ENVS",
    "AsyncEnvironmentRolloutCollector",
    "AutoEnvironment",
    "CodeJudgeEnvironment",
    "ContainerConfig",
    "ContainerSandboxSession",
    "ContextLengthExceededError",
    "DifficultyTracker",
    "EngineSocketClient",
    "EpisodeRecord",
    "ExecResult",
    "GatewayTurnOutput",
    "GeneratedTurn",
    "GroupRolloutBatch",
    "HarnessEnvironment",
    "HarnessPreset",
    "HarnessTITOGateway",
    "JudgeClient",
    "JudgeError",
    "KiriDaemonBudget",
    "KiriRuntime",
    "LLMJudgeEnvironment",
    "LocalSandboxSession",
    "PairwiseJudge",
    "PrimeHubEnvSpec",
    "PrimeHubEnvironments",
    "PrimeRolloutMode",
    "PrimeVerifiersEnvironment",
    "RequestRateLimiter",
    "RewardShaper",
    "RubricJudge",
    "SWERepoEnvironment",
    "SandboxBashTool",
    "SandboxEditFileTool",
    "SandboxEnvironment",
    "SandboxInfraError",
    "SandboxPool",
    "SandboxPythonTool",
    "SandboxReadFileTool",
    "SandboxSession",
    "SandboxWriteFileTool",
    "StatefulPythonEnvironment",
    "StructuralValidity",
    "SyntheticTaskStream",
    "SyntheticToolEnvironment",
    "TaskSanityReport",
    "TaskVerificationGate",
    "TerminalEnvironment",
    "apply_bug_patch_cleanly",
    "build_environment",
    "check_eval_contamination",
    "clear_prime_environment_cache",
    "clear_repo_archive_cache",
    "compose_outcome_reward",
    "correct_answer_floor",
    "count_think_tokens",
    "discover_engine_endpoint",
    "extract_code_block",
    "gate_invalid",
    "get_harness_preset",
    "install_kiri",
    "install_prime_environment",
    "is_prime_hub_spec",
    "is_unscorable",
    "lexicographic_blend",
    "list_environments",
    "list_harnesses",
    "load_prime_environment",
    "make_environment_factory",
    "make_environment_reward_fn",
    "make_judge_reward_fn",
    "owned_kiri_daemons",
    "parse_judge_json",
    "parse_prime_hub_shorthand",
    "register_environment",
    "register_harness",
    "seed_repo_archive_files",
    "shutdown_kiri_daemons",
    "structural_validity",
    "think_budget_penalty",
    "validate_structural_config",
)
