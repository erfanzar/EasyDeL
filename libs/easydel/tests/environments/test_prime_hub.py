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

"""CPU tests for plug-and-play Prime Intellect Environments Hub integration."""

from __future__ import annotations

import json
import types
import typing as tp

import numpy as np
import pytest
from easydel.data import MixedShardedSource
from easydel.data.core.protocols import ShardedDataSource
from easydel.environments import (
    AutoEnvironment,
    DifficultyTracker,
    GatewayTurnOutput,
    HarnessTITOGateway,
    PrimeHubEnvironments,
    PrimeHubEnvSpec,
    PrimeVerifiersEnvironment,
    check_eval_contamination,
    clear_prime_environment_cache,
    load_prime_environment,
    parse_prime_hub_shorthand,
)
from easydel.trainers.agent_flow_trainer import AgentFlowConfig, AgentFlowTrainer

pytestmark = pytest.mark.cpu_ok


# ---------------------------------------------------------------------------
# Realistic mock verifiers environments (v0 & v1 signatures)
# ---------------------------------------------------------------------------


class _MockRubric:
    def __init__(self, mode: str = "exact"):
        self._mode = mode

    async def score_rollout(self, prompt=None, completion=None, answer="", state=None, **kwargs):
        last_text = ""
        if isinstance(completion, list) and completion:
            for msg in reversed(completion):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    last_text = str(msg.get("content", ""))
                    break
        elif isinstance(completion, str):
            last_text = completion
        if self._mode == "raise":
            raise RuntimeError("rubric exploded")
        ok = str(answer).strip() in last_text.strip()
        return {"reward": 1.0 if ok else 0.0, "metrics": {"exact_match": 1.0 if ok else 0.0}}


class _MockSingleTurnVfEnv:
    max_turns = 1
    system_prompt = "Solve carefully."

    def __init__(self, rows: list[dict[str, tp.Any]], *, rubric_mode: str = "exact"):
        self._rows = rows
        self.rubric = _MockRubric(mode=rubric_mode)

    def get_dataset(self, n: int | None = None):
        return self._rows[:n] if n is not None else list(self._rows)

    async def rollout(
        self,
        *,
        input: dict[str, tp.Any],  # noqa: A002
        client: tp.Any,
        model: str,
        sampling_args: dict[str, tp.Any],
    ):
        prompt_msgs = input["prompt"]
        if isinstance(prompt_msgs, str):
            prompt_msgs = [{"role": "user", "content": prompt_msgs}]
        resp = await client.chat.completions.create(model=model, messages=prompt_msgs, **sampling_args)
        content = resp.choices[0].message.content
        comp = [{"role": "assistant", "content": content}]
        scored = await self.rubric.score_rollout(prompt=prompt_msgs, completion=comp, answer=input.get("answer", ""))
        return {"completion": comp, "reward": scored["reward"], "metrics": scored["metrics"]}


class _MockMultiTurnVfEnv:
    max_turns = 4

    def __init__(self, rows: list[dict[str, tp.Any]], *, fail_with_error: bool = False):
        self._rows = rows
        self._fail_with_error = fail_with_error
        self.rubric = _MockRubric()

    def get_dataset(self):
        return list(self._rows)

    def is_completed(self, messages, state):
        if not messages:
            return False
        last = messages[-1]
        return last.get("role") == "assistant" and "FINAL:" in str(last.get("content", ""))

    async def env_response(self, messages, state):
        turn = int(state.get("turn", 0))
        new_state = dict(state)
        new_state["feedback_turns"] = turn
        return [{"role": "user", "content": f"Tool output for turn {turn}: hint={state.get('answer', '')}"}], new_state

    async def _run_two_turn(self, client, model, prompt, answer):
        msgs = list(prompt) if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        comp = []
        r1 = await client.chat.completions.create(model=model, messages=msgs)
        a1 = {"role": "assistant", "content": r1.choices[0].message.content or ""}
        msgs.append(a1)
        comp.append(a1)
        env_msgs, state = await self.env_response(msgs, {"turn": 1, "answer": answer})
        msgs.extend(env_msgs)
        comp.extend(env_msgs)
        r2 = await client.chat.completions.create(model=model, messages=msgs)
        a2 = {"role": "assistant", "content": r2.choices[0].message.content or ""}
        comp.append(a2)
        return comp, state


class _MockV0MultiTurnVfEnv(_MockMultiTurnVfEnv):
    async def rollout(self, client, model, prompt, answer="", task="default", info=None, sampling_args=None):
        if self._fail_with_error:
            return [], {"error": "sandbox container crashed"}
        return await self._run_two_turn(client, model, prompt, answer)


class _MockV1MultiTurnVfEnv(_MockMultiTurnVfEnv):
    async def rollout(
        self,
        *,
        input: dict[str, tp.Any],  # noqa: A002
        client: tp.Any,
        model: str,
        sampling_args: dict[str, tp.Any] | None = None,
    ):
        if self._fail_with_error:
            return {"error": "sandbox container crashed"}
        comp, state = await self._run_two_turn(client, model, input["prompt"], input.get("answer", ""))
        scored = await self.rubric.score_rollout(
            prompt=input["prompt"], completion=comp, answer=input.get("answer", ""), state=state
        )
        return {"completion": comp, "reward": scored["reward"], "metrics": scored["metrics"]}


def _make_loader(registry: dict[str, tp.Any]):
    def _loader(slug: str, **env_args: tp.Any) -> tp.Any:
        if slug not in registry:
            raise ModuleNotFoundError(f"No module named {slug!r}")
        factory_or_env = registry[slug]
        return factory_or_env(**env_args) if callable(factory_or_env) else factory_or_env

    return _loader


# ---------------------------------------------------------------------------
# 1. Spec parsing, shorthand, and contamination guard
# ---------------------------------------------------------------------------


def test_prime_hub_env_spec_parsing_and_shorthand():
    s1 = PrimeHubEnvSpec.from_any("will/wordle@0.1.3")
    assert s1.name == "will/wordle"
    assert s1.version == "0.1.3"
    assert s1.full_name == "will/wordle@0.1.3"
    assert s1.weight == 1.0

    s2 = PrimeHubEnvSpec.from_any(("primeintellect/swe-rebench-v2", 0.65))
    assert s2.name == "primeintellect/swe-rebench-v2"
    assert s2.weight == 0.65

    s3 = PrimeHubEnvSpec.from_any(
        {"env_id": "primeintellect/terminal-lego-15k", "weight": 0.35, "args": {"difficulty": "hard"}, "max_turns": 12}
    )
    assert s3.name == "primeintellect/terminal-lego-15k"
    assert s3.env_args == {"difficulty": "hard"}
    assert s3.max_turns == 12
    assert PrimeHubEnvSpec.from_any(s3.to_dict()) == s3

    shorthand = parse_prime_hub_shorthand("prime_hub:primeintellect/swe-rebench-v2, will/wordle@0.1.3")
    assert shorthand is not None
    assert [s.full_name for s in shorthand] == ["primeintellect/swe-rebench-v2", "will/wordle@0.1.3"]
    assert parse_prime_hub_shorthand("swe_repo") is None

    with pytest.raises(ValueError, match="weight"):
        PrimeHubEnvSpec(name="primeintellect/reverse-text", weight=0.0)


def test_contamination_guard_blocks_eval_benchmarks_on_train_only():
    for bad_slug in (
        "primeintellect/swe-bench-verified",
        "primeintellect/swe-bench-pro",
        "primeintellect/aime2025",
        "livecodebench",
        "org/mmlu-pro",
        "gpqa-diamond",
    ):
        with pytest.raises(ValueError, match="held-out evaluation benchmark"):
            check_eval_contamination(bad_slug, split="train", block_eval_benchmarks=True)

        # Allowed on eval split or with explicit override.
        check_eval_contamination(bad_slug, split="eval", block_eval_benchmarks=True)
        check_eval_contamination(bad_slug, split="train", block_eval_benchmarks=False)

    # Genuine training envs pass cleanly.
    check_eval_contamination("primeintellect/swe-rebench-v2", split="train", block_eval_benchmarks=True)
    check_eval_contamination("primeintellect/terminal-lego-15k", split="train", block_eval_benchmarks=True)


# ---------------------------------------------------------------------------
# 2. PrimeHubEnvironments ShardedDataSource, dynamic mutators & MixedShardedSource
# ---------------------------------------------------------------------------


def test_prime_hub_environments_weighted_mixing_dynamic_mutations_and_difficulty_tracker():
    env_a = _MockSingleTurnVfEnv([{"prompt": f"A-{i}", "answer": str(i)} for i in range(6)])
    env_b = _MockSingleTurnVfEnv([{"prompt": f"B-{i}", "answer": str(i)} for i in range(6)])
    env_c = _MockSingleTurnVfEnv([{"prompt": f"C-{i}", "answer": str(i)} for i in range(4)])
    loader = _make_loader(
        {
            "primeintellect/env-a": env_a,
            "primeintellect/env-b": env_b,
            "primeintellect/env-c": env_c,
        }
    )

    tracker = DifficultyTracker(window_size=2, min_solve_rate=0.0, max_solve_rate=1.0)
    tracker.record("primeintellect/env-a:train:0", [1.0, 1.0])  # mastered -> retired!

    hub = PrimeHubEnvironments(
        envs=[
            ("primeintellect/env-a", 0.8),
            ("primeintellect/env-b", 0.2),
        ],
        seed=123,
        max_tasks=60,
        difficulty_tracker=tracker,
        env_loader=loader,
    )
    assert isinstance(hub, ShardedDataSource)
    assert hub.num_shards() == 2
    assert hub.shard_names == ("prime_hub:primeintellect/env-a", "prime_hub:primeintellect/env-b")

    rows = list(hub)
    assert len(rows) == 60
    # Mastered task_id was retired and never emitted.
    assert all(r["task_id"] != "primeintellect/env-a:train:0" for r in rows)
    count_a = sum(1 for r in rows if r["prime_env"] == "primeintellect/env-a")
    count_b = sum(1 for r in rows if r["prime_env"] == "primeintellect/env-b")
    assert count_a > count_b  # 0.8 vs 0.2 weight

    # Dynamic mutations: add_env, set_weights, remove_env.
    hub.add_env(PrimeHubEnvSpec("primeintellect/env-c", weight=5.0))
    assert "primeintellect/env-c" in hub.list_envs()
    hub.set_weights({"primeintellect/env-a": 0.1, "primeintellect/env-b": 0.1, "primeintellect/env-c": 0.8})
    assert hub.remove_env("primeintellect/env-b") is True
    assert hub.list_envs() == ["primeintellect/env-a", "primeintellect/env-c"]

    # JSON roundtrip via to_config / from_config.
    cfg_json = json.dumps(hub.to_config())
    reloaded = PrimeHubEnvironments.from_config(json.loads(cfg_json), env_loader=loader)
    assert reloaded.list_envs() == ["primeintellect/env-a", "primeintellect/env-c"]
    assert len(reloaded.preview(n=2)["primeintellect/env-c"]) == 2

    # Composes natively with EasyDeL's MixedShardedSource.
    class _LocalSource(ShardedDataSource[dict[str, tp.Any]]):
        @property
        def shard_names(self):
            return ("local_0",)

        def num_shards(self):
            return 1

        def open_shard(self, shard_name: str):
            return iter([{"task_id": f"local_{i}", "prompt": f"L-{i}", "answer": "ok"} for i in range(4)])

    mixed = MixedShardedSource(
        sources={"local": _LocalSource(), "prime": reloaded},
        weights={"local": 0.5, "prime": 0.5},
        block_size=4,
        seed=7,
        stop_strategy="first_exhausted",
    )
    mixed_rows = list(mixed.open_shard(mixed.shard_names[0]))
    assert any(r["__source__"] == "local" for r in mixed_rows)
    assert any(r["__source__"] == "prime" for r in mixed_rows)


# ---------------------------------------------------------------------------
# 3. Direct step mode (single-turn, multi-turn, AutoEnvironment & reward_fn)
# ---------------------------------------------------------------------------


def test_prime_verifiers_direct_step_single_turn_multi_turn_and_reward_fn():
    st_env = _MockSingleTurnVfEnv([{"prompt": "2+2?", "answer": "4"}])
    mt_env = _MockMultiTurnVfEnv([{"prompt": "Find secret", "answer": "XYZ"}])
    bad_env = _MockSingleTurnVfEnv([{"prompt": "boom", "answer": "1"}], rubric_mode="raise")
    loader = _make_loader(
        {
            "primeintellect/st": st_env,
            "primeintellect/mt": mt_env,
            "primeintellect/bad": bad_env,
        }
    )

    hub = PrimeHubEnvironments(
        ["primeintellect/st", "primeintellect/mt", "primeintellect/bad"],
        rollout_mode="step",
        cycle=False,
        shuffle=False,
        env_loader=loader,
    )

    # AutoEnvironment infers "prime_hub" from emitted task rows.
    sample_row = hub.preview(n=1)["primeintellect/st"][0]
    assert AutoEnvironment.infer_name(sample_row) == "prime_hub"
    env_st = AutoEnvironment.from_task(sample_row, env_loader=loader)
    assert isinstance(env_st, PrimeVerifiersEnvironment)
    r0 = env_st.reset()
    assert r0.info["env_error"] is False
    s_ok = env_st.step("The answer is 4")
    assert s_ok.terminated is True and s_ok.reward == 1.0

    # Multi-turn step loop via env_response + early completion.
    mt_row = hub.preview(n=1)["primeintellect/mt"][0]
    env_mt = hub.make_environment(mt_row)
    env_mt.reset()
    s1 = env_mt.step("Let me inspect")
    assert s1.terminated is False
    assert "hint=XYZ" in s1.observation
    s2 = env_mt.step("FINAL: XYZ")
    assert s2.terminated is True and s2.reward == 1.0

    # GRPO-compatible reward_fn grades single-turn completions and returns None for broken rubrics.
    reward_fn = hub.as_reward_fn()
    scores = reward_fn(
        prompts=["2+2?", "2+2?", "boom"],
        completions=["4", "999", "1"],
        prime_env=["primeintellect/st", "primeintellect/st", "primeintellect/bad"],
        answer=["4", "4", "1"],
    )
    assert scores == [1.0, 0.0, None]
    assert reward_fn(environment_rewards=[1.0, None, 0.5]) == [1.0, None, 0.5]


# ---------------------------------------------------------------------------
# 4. Live HarnessTITOGateway TITO bridge (verifiers v0 AND v1 rollouts)
# ---------------------------------------------------------------------------


def test_prime_verifiers_live_tito_gateway_v0_and_v1_rollouts():
    turn_counter = {"n": 0}

    def _encode_messages(messages, tools):
        # Deterministic word-level token ids for exact TITO verification.
        out = []
        for idx, m in enumerate(messages):
            out.append(10 + idx)
            out.extend([100 + (ord(c) % 50) for c in str(m.get("content", ""))[:8]])
        return out

    def _generate(context_tokens, messages, tools):
        turn_counter["n"] += 1
        if turn_counter["n"] % 2 == 1:
            return GatewayTurnOutput(
                text="inspecting workspace",
                token_ids=[501, 502, 503],
                logprobs=[-0.1, -0.2, -0.3],
            )
        return GatewayTurnOutput(
            text="FINAL: SECRET42",
            token_ids=[601, 602],
            logprobs=[-0.05, -0.04],
        )

    gw = HarnessTITOGateway(
        generate_fn=_generate,
        encode_messages_fn=_encode_messages,
        model_name="qwen38-test",
        host="127.0.0.1",
    ).start()

    try:
        for env_cls in (_MockV0MultiTurnVfEnv, _MockV1MultiTurnVfEnv):
            turn_counter["n"] = 0
            vf_env = env_cls([{"prompt": "Find secret", "answer": "SECRET42"}])
            env = PrimeVerifiersEnvironment(
                prime_env="primeintellect/mt-gateway",
                prompt="Find secret",
                answer="SECRET42",
                rollout_mode="gateway",
                gateway=gw,
                vf_env=vf_env,
            )
            assert env.uses_tito_gateway is True
            r0 = env.reset()
            assert r0.info["env_error"] is False
            res = env.step("")
            assert res.terminated is True
            assert res.info["env_error"] is False, f"unexpected env_error: {res.info}"
            assert res.reward == 1.0

            trajs = env.last_trajectories
            assert len(trajs) == 1
            traj = trajs[0]
            ids = traj.input_ids.tolist()
            amask = traj.action_mask.tolist()
            lps = traj.behavior_logps.tolist()
            rewards = traj.rewards.tolist()

            # Both generated action spans ([501, 502, 503] and [601, 602]) are action_mask=True with exact logprobs!
            act_tokens = [tok for tok, m in zip(ids, amask, strict=True) if m]
            act_lps = [lp for lp, m in zip(lps, amask, strict=True) if m]
            assert act_tokens == [501, 502, 503, 601, 602]
            assert np.allclose(act_lps, [-0.1, -0.2, -0.3, -0.05, -0.04], atol=1e-6)
            assert rewards[max(i for i, m in enumerate(amask) if m)] == pytest.approx(1.0)

        # Infrastructure failure inside verifiers rollout marks episode env_error + discard!
        err_env = PrimeVerifiersEnvironment(
            prime_env="primeintellect/mt-err",
            prompt="Find secret",
            answer="SECRET42",
            rollout_mode="gateway",
            gateway=gw,
            vf_env=_MockV1MultiTurnVfEnv([{"prompt": "x", "answer": "y"}], fail_with_error=True),
        )
        err_env.reset()
        err_res = err_env.step("")
        assert err_res.info["env_error"] is True
        assert err_res.info["discard"] is True
        assert err_res.reward == 0.0
    finally:
        gw.close()


# ---------------------------------------------------------------------------
# 5. AgentFlowConfig, AgentFlowTrainer auto-hydration, and eLarge wiring
# ---------------------------------------------------------------------------


def test_agent_flow_config_trainer_auto_hydration_and_elarge():
    st_env = _MockSingleTurnVfEnv([{"prompt": "Compute 3*7", "answer": "21"}])
    loader = _make_loader({"primeintellect/math-demo": st_env})
    hub = PrimeHubEnvironments(
        ["primeintellect/math-demo"],
        rollout_mode="gateway",
        cycle=False,
        env_loader=loader,
    )

    # AgentFlowConfig serializes PrimeHubEnvironments & prime_hub_envs cleanly.
    cfg_env = AgentFlowConfig(base_trainer_type="gspo", environment=hub)
    d_env = cfg_env.to_dict()
    assert d_env["environment"]["type"] == "prime_hub"
    assert d_env["environment"]["envs"][0]["name"] == "primeintellect/math-demo"
    re_cfg = AgentFlowConfig.from_dict(json.loads(json.dumps(d_env)))
    assert re_cfg.environment["type"] == "prime_hub"

    cfg_list = AgentFlowConfig(
        base_trainer_type="gspo",
        prime_hub_envs=[("primeintellect/math-demo", 0.7), PrimeHubEnvSpec("will/wordle@0.1.3", weight=0.3)],
    )
    d_list = cfg_list.to_dict()
    assert len(d_list["prime_hub_envs"]) == 2
    assert d_list["prime_hub_envs"][0] == {"name": "primeintellect/math-demo", "weight": 0.7}

    # AgentFlowTrainer auto-hydrates train_dataset from PrimeHubEnvironments and enables TITO gateway mode.
    captured: dict[str, tp.Any] = {}

    class _StubInner:
        arguments = AgentFlowConfig(base_trainer_type="gspo")
        processing_class = None

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

    def _fake_build(self, cfg, **kw):
        captured["train_dataset"] = kw.get("train_dataset")
        return _StubInner()

    orig_build = AgentFlowTrainer._build_inner_trainer
    try:
        AgentFlowTrainer._build_inner_trainer = _fake_build  # type: ignore[method-assign]
        af = AgentFlowTrainer(
            arguments=AgentFlowConfig(base_trainer_type="gspo", environment=hub),
            model=None,
            processing_class=None,
            # Notice: train_dataset intentionally NOT passed -> auto-hydrated from hub!
        )
        assert captured["train_dataset"] is hub
        assert af._owned_env_runtime is None  # no unnecessary Kiri/Docker daemon spawned
        assert af._is_harness_rollout_mode() is True
        inst = af._instantiate_env({"prompt": "Compute 3*7", "answer": "21", "prime_env": "primeintellect/math-demo"})
        assert isinstance(inst, PrimeVerifiersEnvironment)

        # Step-mode hub stays on the direct reset/step path (not gateway mode).
        hub_step = PrimeHubEnvironments(["primeintellect/math-demo"], rollout_mode="step", env_loader=loader)
        af_step = AgentFlowTrainer(
            arguments=AgentFlowConfig(base_trainer_type="gspo", environment=hub_step),
            model=None,
            processing_class=None,
        )
        assert af_step._is_harness_rollout_mode() is False
    finally:
        AgentFlowTrainer._build_inner_trainer = orig_build  # type: ignore[method-assign]

    # eLarge normalize_trainer_config accepts prime_hub_envs & prime_hub environment dicts cleanly.
    from easydel.infra.elarge.types.training import normalize_trainer_config

    norm = normalize_trainer_config(
        {
            "trainer_type": "agent_flow",
            "base_trainer_type": "gspo",
            "prime_hub_envs": ["primeintellect/swe-rebench-v2", {"name": "will/wordle@0.1.3", "weight": 0.2}],
        }
    )
    assert norm["prime_hub_envs"][0] == "primeintellect/swe-rebench-v2"


# ---------------------------------------------------------------------------
# 6. Auto-install behavior & missing dependency messaging
# ---------------------------------------------------------------------------


def test_auto_install_invokes_prime_cli_once_and_retries_load(monkeypatch):
    clear_prime_environment_cache()
    calls = {"load": 0, "installed": False, "cmd": None}
    fake_env = _MockSingleTurnVfEnv([{"prompt": "hi", "answer": "hi"}])

    def _fake_load_environment(env_id: str, **kwargs):
        calls["load"] += 1
        if not calls["installed"]:
            raise ModuleNotFoundError(f"No module named {env_id!r}")
        return fake_env

    fake_vf = types.SimpleNamespace(load_environment=_fake_load_environment)
    monkeypatch.setattr("easydel.environments.prime_hub._import_verifiers", lambda: fake_vf)
    monkeypatch.setattr(
        "easydel.environments.prime_hub.shutil.which", lambda name: "/usr/bin/prime" if name == "prime" else None
    )

    def _fake_run(cmd, **_kw):
        calls["cmd"] = cmd
        calls["installed"] = True
        return types.SimpleNamespace(returncode=0, stdout="installed", stderr="")

    monkeypatch.setattr("easydel.environments.prime_hub.subprocess.run", _fake_run)

    loaded = load_prime_environment("primeintellect/custom-world@0.2.0", auto_install=True)
    assert loaded is fake_env
    assert calls["cmd"] == ["/usr/bin/prime", "env", "install", "primeintellect/custom-world@0.2.0"]
    loads_after_first = calls["load"]
    # Second load hits process cache without re-invoking load_environment.
    loaded_again = load_prime_environment("primeintellect/custom-world@0.2.0", auto_install=True)
    assert loaded_again is fake_env
    assert calls["load"] == loads_after_first
    clear_prime_environment_cache()


def test_verifiers_v1_serving_and_run_episode_gateway_bridge(monkeypatch):
    """Exercise the verifiers>=0.4 (`verifiers.v1`) Env.serving() + run_episode(task, ctx) gateway bridge."""
    import contextlib

    served_counts = {"enter": 0, "exit": 0}

    class _FakeTaskData:
        def model_dump(self):
            return {"prompt": "What is 6*7?", "answer": "42"}

    class _FakeV1Task:
        key = "v1_task_0"
        data = _FakeTaskData()

    class _FakeV1Env:
        def __init__(self):
            self.taskset = [_FakeV1Task()]

        @contextlib.asynccontextmanager
        async def serving(self):
            served_counts["enter"] += 1
            try:
                yield
            finally:
                served_counts["exit"] += 1

        async def run_episode(self, task, ctx):
            # Hit our live HarnessTITOGateway using the exact EvalClientConfig base_url + Authorization header!
            from easydel.environments.prime_hub import _GatewayAsyncOpenAIClient

            auth = ctx.client.headers["Authorization"]
            api_key = auth.split(" ", 1)[1]
            client = _GatewayAsyncOpenAIClient(base_url=ctx.client.base_url, api_key=api_key)
            resp = await client.chat.completions.create(
                model=ctx.model,
                messages=[{"role": "user", "content": task.data.model_dump()["prompt"]}],
            )
            ans = resp.choices[0].message.content
            ok = "42" in ans
            trace = types.SimpleNamespace(
                trainable=True,
                reward=1.0 if ok else 0.0,
                metrics={"exact": types.SimpleNamespace(value=1.0 if ok else 0.0)},
                is_timeout=False,
            )
            return types.SimpleNamespace(ok=True, errors=[], traces=[trace], is_timeout=False)

    fake_clients = types.SimpleNamespace(
        ModelContext=lambda **kw: types.SimpleNamespace(**kw),
    )
    fake_client_cfg = types.SimpleNamespace(
        EvalClientConfig=lambda **kw: types.SimpleNamespace(**kw),
    )
    fake_sampling = types.SimpleNamespace(
        Sampling=lambda **kw: types.SimpleNamespace(**kw),
    )
    orig_import = __import__("importlib").import_module

    def _patched_import(name, *args, **kwargs):
        if name == "verifiers.v1.clients":
            return fake_clients
        if name == "verifiers.v1.configs.client":
            return fake_client_cfg
        if name == "verifiers.v1.configs.sampling":
            return fake_sampling
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("easydel.environments.prime_hub.importlib.import_module", _patched_import)

    gw = HarnessTITOGateway(
        generate_fn=lambda ctx_ids, msgs, tools: GatewayTurnOutput(
            text="The answer is 42", token_ids=[701, 702], logprobs=[-0.02, -0.01]
        ),
        encode_messages_fn=lambda msgs, tools: [1, 2, 3],
        model_name="qwen38-v1-test",
        host="127.0.0.1",
    ).start()
    try:
        v1_env = _FakeV1Env()
        hub = PrimeHubEnvironments(
            ["primeintellect/v1-demo"],
            rollout_mode="gateway",
            cycle=False,
            env_loader=_make_loader({"primeintellect/v1-demo": v1_env}),
        )
        rows = list(hub)
        assert len(rows) == 1
        assert rows[0]["task_id"] == "v1_task_0"
        assert rows[0]["_vf_v1_task"] is v1_env.taskset[0]

        env = hub.make_environment(rows[0], gateway=gw)
        env.reset()
        step_res = env.step("")
        assert step_res.info["env_error"] is False, step_res.info
        assert step_res.reward == 1.0
        assert served_counts == {"enter": 1, "exit": 1}
        assert len(env.last_trajectories) == 1
        traj = env.last_trajectories[0]
        act_toks = [t for t, m in zip(traj.input_ids.tolist(), traj.action_mask.tolist(), strict=True) if m]
        assert act_toks == [701, 702]
    finally:
        gw.close()
