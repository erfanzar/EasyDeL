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

"""Terminal-Bench style stateful Linux CLI RL environment."""

from __future__ import annotations

import collections.abc
import json
import math
import posixpath
import re
import secrets
import typing as tp

from ._base import ResetResult, SandboxEnvironment, StepResult, create_tool_call_parser, register_environment
from .runtime import ContainerConfig, ContainerSandboxSession, KiriRuntime, SandboxInfraError, SandboxPool
from .swe_repo import CLEAN_VERIFY_ENV, kill_agent_processes, neutralize_workspace_hooks, unscorable_step

_PLAIN_REWARD_RE = re.compile(r"^REWARD\s*=\s*-?\d+(?:\.\d+)?\s*$", re.MULTILINE)
_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh)\s*\n(.*?)```|<bash>\s*(.*?)\s*</bash>", re.DOTALL)


def _extract_shell_commands(action: str, parser: tp.Callable[[str], list[tuple[str, str]]]) -> list[str]:
    commands: list[str] = []
    for name, raw_args in parser(action):
        if name == "bash":
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict) and "command" in parsed:
                    commands.append(str(parsed["command"]))
            except json.JSONDecodeError:
                continue
    if commands:
        return commands
    return [cmd for g1, g2 in _BASH_BLOCK_RE.findall(action) if (cmd := (g1 or g2).strip())]


def _parse_bounded_reward(raw_text: str) -> float:
    try:
        val = float(raw_text)
    except ValueError:
        return 0.0
    return max(0.0, min(1.0, val)) if math.isfinite(val) else 0.0


@register_environment(["terminal", "bash_task"])
class TerminalEnvironment(SandboxEnvironment):
    """Stateful multi-turn shell environment graded by a post-episode verification script."""

    def __init__(
        self,
        task_prompt: str = "",
        *,
        verify_script: str = "true",
        setup_script: str | None = None,
        files: collections.abc.Mapping[str, bytes | str] | None = None,
        tool_caller: str | None = None,
        tokenizer: tp.Any | None = None,
        verify_timeout: float = 30.0,
        max_steps: int = 10,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str = "kiri",
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        affinity_key: str | int | None = None,
    ):
        cfg = (
            container_config
            if container_config is not None
            else ContainerConfig(use_jail="required", read_only_rootfs=True, workspace_tmpfs_mb=256)
        )
        super().__init__(
            runtime=runtime,
            backend=backend,
            endpoint=endpoint,
            container_config=cfg,
            max_steps=max_steps,
            affinity_key=affinity_key,
        )
        self._task_prompt = task_prompt
        self._verify_script = verify_script
        self._setup_script = setup_script
        self._initial_files = dict(files) if files is not None else None
        self._parser = create_tool_call_parser(tool_caller, tokenizer=tokenizer)
        self._verify_timeout = float(verify_timeout)

    _infra_failure_step = staticmethod(unscorable_step)

    def reset(self, seed: int | None = None) -> ResetResult:
        err: str | None = None
        try:
            session = self._open_session(seed=seed)
            if self._initial_files:
                session.write_files(self._initial_files)
            if self._setup_script:
                res = session.run_bash(self._setup_script, timeout=self._verify_timeout)
                if res.infra_error:
                    err = res.infra_error
                elif not res.ok:
                    err = f"setup_script failed: {res.combined_output(1024)}"
        except SandboxInfraError as exc:
            err = str(exc)
        if err is not None:
            self.close()
            return ResetResult(self._task_prompt, info={"env_error": True, "env_error_message": err})
        return ResetResult(self._task_prompt, info={"env_error": False})

    def _uses_legacy_reward_marker(self) -> bool:
        s = self._verify_script
        return "REWARD=" in s and "ED_REWARD_NONCE" not in s and "ED_REWARD_FILE" not in s

    def _reward_file_path(self, nonce: str) -> str:
        if isinstance(self.session, ContainerSandboxSession):
            return f"/tmp/.ed_verify_{nonce}/reward"
        return posixpath.join(self.session.workdir, f".ed_verify_{nonce}", "reward")

    def _run_verification(self, final_action: str) -> tuple[float, str, str | None]:
        """Kill agent processes, neutralize workspace hooks, and run ``verify_script``."""
        session = self.session
        if (kill_err := kill_agent_processes(session)) is not None:
            return 0.0, "", kill_err
        if (hook_err := neutralize_workspace_hooks(session, restore_sources=(self._initial_files,))) is not None:
            return 0.0, "", hook_err

        nonce = secrets.token_hex(16)
        reward_path = self._reward_file_path(nonce)
        reward_dir = posixpath.dirname(reward_path)
        prep = session.exec(["/bin/sh", "-c", 'mkdir -p "$1" && : > "$2"', "sh", reward_dir, reward_path], timeout=10.0)
        if prep.infra_error or not prep.ok:
            try:
                session.exec(["rm", "-rf", "--", reward_dir], timeout=10.0)
            except SandboxInfraError:
                pass
            if prep.infra_error:
                return 0.0, "", prep.infra_error
            return 0.0, f"could not create verifier reward file: {prep.combined_output(1024)}", None

        file_text = ""
        try:
            verify_env = {
                **CLEAN_VERIFY_ENV,
                "AGENT_FINAL_RESPONSE": final_action,
                "ED_REWARD_FILE": reward_path,
                "ED_REWARD_NONCE": nonce,
            }
            res = session.exec(["/bin/sh", "-c", self._verify_script], env=verify_env, timeout=self._verify_timeout)
            if res.infra_error:
                return 0.0, "", res.infra_error
            output = res.combined_output(2048).replace(nonce, "<nonce>")
            try:
                file_text = session.read_file(reward_path).strip()
            except Exception:
                file_text = ""
        finally:
            try:
                session.exec(["rm", "-rf", "--", reward_dir], timeout=10.0)
            except SandboxInfraError:
                pass

        if file_text:
            return _parse_bounded_reward(file_text), output, None
        matches = re.findall(rf"^REWARD\[{re.escape(nonce)}\]\s*=\s*(-?\d+(?:\.\d+)?)\s*$", res.stdout, re.MULTILINE)
        if matches:
            return _parse_bounded_reward(matches[-1]), output, None
        if self._uses_legacy_reward_marker() and _PLAIN_REWARD_RE.search(res.stdout):
            return (
                0.0,
                output,
                "verify_script printed a plain 'REWARD=<x>' line, which is no longer honoured (agent-written files "
                "can echo it). Report the score with 'echo \"REWARD[$ED_REWARD_NONCE]=<x>\"' or by writing it to "
                '"$ED_REWARD_FILE".',
            )
        return (1.0 if res.ok else 0.0), output, None

    def _run_commands(self, commands: list[str]) -> tuple[list[str], StepResult | None]:
        outputs: list[str] = []
        for cmd in commands:
            try:
                res = self.session.run_bash(cmd)
            except SandboxInfraError as exc:
                return [], self._infra_failure_step(exc)
            if res.infra_error:
                return [], self._infra_failure_step(res.infra_error)
            outputs.append(res.combined_output(4096))
        return outputs, None

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        commands = _extract_shell_commands(action, self._parser)
        if commands and self._step_count <= self._max_steps:
            outputs, err_step = self._run_commands(commands)
            if err_step is not None:
                return err_step
            if self._step_count < self._max_steps:
                return StepResult(
                    observation="\n\n".join(outputs),
                    reward=0.0,
                    terminated=False,
                    truncated=False,
                    info={"step": self._step_count, "commands_run": len(commands), "env_error": False},
                )

        try:
            reward, verify_out, infra_err = self._run_verification(action)
        except SandboxInfraError as exc:
            return self._infra_failure_step(exc)
        if infra_err is not None:
            return self._infra_failure_step(infra_err)

        truncated = bool(commands) and self._step_count >= self._max_steps and reward < 1.0
        return StepResult(
            observation=verify_out,
            reward=reward,
            terminated=not truncated,
            truncated=truncated,
            info={"step": self._step_count, "verified": reward > 0.0, "env_error": False},
        )


__all__ = ("TerminalEnvironment",)
