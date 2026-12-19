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

from __future__ import annotations

import importlib
import typing as tp

_EXPORTS: dict[str, str] = {
    "_base": (
        "SandboxBashTool SandboxEditFileTool SandboxEnvironment SandboxPythonTool SandboxReadFileTool "
        "SandboxWriteFileTool build_environment list_environments make_environment_factory register_environment"
    ),
    "async_collector": "AsyncEnvironmentRolloutCollector EpisodeRecord GeneratedTurn GroupRolloutBatch",
    "auto": "AutoEnvironment is_unscorable make_environment_reward_fn",
    "code_judge": "CodeJudgeEnvironment extract_code_block",
    "harnesses": (
        "ContextLengthExceededError GatewayTurnOutput HarnessEnvironment HarnessPreset HarnessTITOGateway "
        "get_harness_preset list_harnesses register_harness"
    ),
    "judge": (
        "JudgeClient JudgeError LLMJudgeEnvironment PairwiseJudge RequestRateLimiter RubricJudge "
        "make_judge_reward_fn parse_judge_json"
    ),
    "kiri_installer": "install_kiri owned_kiri_daemons shutdown_kiri_daemons",
    "prime_hub": (
        "DEFAULT_BLOCKED_EVAL_ENVS PrimeHubEnvironments PrimeHubEnvSpec PrimeRolloutMode PrimeVerifiersEnvironment "
        "check_eval_contamination clear_prime_environment_cache install_prime_environment is_prime_hub_spec "
        "load_prime_environment parse_prime_hub_shorthand"
    ),
    "python_tir": "StatefulPythonEnvironment",
    "rewards": (
        "RewardShaper StructuralValidity compose_outcome_reward correct_answer_floor count_think_tokens "
        "gate_invalid lexicographic_blend structural_validity think_budget_penalty validate_structural_config"
    ),
    "runtime": (
        "ContainerConfig ContainerSandboxSession EngineSocketClient ExecResult KiriDaemonBudget KiriRuntime "
        "LocalSandboxSession SandboxInfraError SandboxPool SandboxSession discover_engine_endpoint"
    ),
    "swe_repo": "SWERepoEnvironment apply_bug_patch_cleanly clear_repo_archive_cache seed_repo_archive_files",
    "synthetic": "DifficultyTracker SyntheticTaskStream TaskSanityReport TaskVerificationGate",
    "synthetic_tool": "SyntheticToolEnvironment",
    "terminal": "TerminalEnvironment",
}

_SYMBOL_TO_MODULE: dict[str, str] = {sym: mod for mod, syms in _EXPORTS.items() for sym in syms.split()}

# Literal tuple required by `easydel/__init__.py` AST discovery.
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


def __getattr__(name: str) -> tp.Any:
    if (mod_name := _SYMBOL_TO_MODULE.get(name)) is not None:
        val = getattr(importlib.import_module(f".{mod_name}", __name__), name)
        globals()[name] = val
        return val
    if name in _EXPORTS:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
