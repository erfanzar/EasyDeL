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
"""Self-play environment and question generators for agentic MoshPit."""

from __future__ import annotations

import copy
import hashlib
import re
import typing as tp
from dataclasses import dataclass, field

from .environment import AgenticEnvironment, ResetResult, StepResult

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", re.DOTALL)


def _deterministic_variety(seed: int | None, index: int = 0) -> int:
    """Return a deterministic SHA-256 variety integer in ``[0, 1_000_000)``."""
    return int(hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:8], 16) % 1_000_000


def _question_user_prompt(topic: str, variety: int) -> str:
    return (
        f"Topic: {topic}\n"
        f"Variation seed: {variety}\n\n"
        "Generate a single challenging question on this topic. "
        "Output ONLY the question, nothing else."
    )


@dataclass
class GeneratedQuestion:
    """A question produced by a :class:`QuestionGenerator`."""

    question: str
    metadata: dict[str, tp.Any] = field(default_factory=dict)


class QuestionGenerator:
    """Abstract interface for self-play question generation and answer verification."""

    def generate(self, topic: str, seed: int | None = None) -> GeneratedQuestion:
        raise RuntimeError(f"{type(self).__name__}.generate() must be implemented by the question generator subclass.")

    def generate_batch(self, topics: list[str], seeds: list[int | None]) -> list[GeneratedQuestion]:
        return [self.generate(t, s) for t, s in zip(topics, seeds, strict=True)]

    def verify(self, question: str, answer: str, metadata: dict[str, tp.Any] | None = None) -> float:
        return 0.0

    def verify_batch(
        self,
        questions: list[str],
        answers: list[str],
        metadatas: list[dict[str, tp.Any] | None],
    ) -> list[float]:
        return [self.verify(q, a, m) for q, a, m in zip(questions, answers, metadatas, strict=True)]

    @property
    def last_verify_responses(self) -> list[str]:
        return list(getattr(self, "_last_verify_responses", []))

    def configure_generation(
        self,
        generate_fn: tp.Callable,
        *,
        tokenizer: tp.Any = None,
        strip_reasoning_fn: tp.Callable[[str], str] | None = None,
    ) -> None:
        self.set_generate_fn(generate_fn)

    def set_generate_fn(self, generate_fn: tp.Callable[[list[str]], list[str]]) -> None:
        pass


class LocalQuestionGenerator(QuestionGenerator):
    """Generate questions and verify answers using the trainer's local LLM ``generate_fn``."""

    def __init__(
        self,
        questioner_system_prompt: str,
        verifier_system_prompt: str | None = None,
        tokenizer: tp.Any | None = None,
        tool_schemas: list[dict[str, tp.Any]] | None = None,
        questioner_temperature: float = 0.9,
        questioner_top_p: float = 0.95,
        questioner_top_k: int | None = None,
        verifier_temperature: float = 0.1,
        verifier_top_p: float = 0.95,
        verifier_top_k: int | None = None,
        strip_reasoning_fn: tp.Callable[[str], str] | None = None,
    ):
        self._questioner_prompt = questioner_system_prompt
        self._verifier_prompt = verifier_system_prompt
        self._tokenizer = tokenizer
        self._tool_schemas = tool_schemas
        self._q_temperature = questioner_temperature
        self._q_top_p = questioner_top_p
        self._q_top_k = questioner_top_k
        self._v_temperature = verifier_temperature
        self._v_top_p = verifier_top_p
        self._v_top_k = verifier_top_k
        self._generate_fn: tp.Callable[..., list[str]] | None = None
        self._has_custom_strip_reasoning = strip_reasoning_fn is not None
        self._strip_reasoning = strip_reasoning_fn or (
            lambda text: _UNCLOSED_THINK_RE.sub("", _CLOSED_THINK_RE.sub("", text)).strip()
        )

    def set_generate_fn(self, generate_fn: tp.Callable[[list[str]], list[str]] | None) -> None:
        self._generate_fn = generate_fn

    def clear_generation(self, generate_fn: tp.Callable | None = None) -> None:
        if generate_fn is None or self._generate_fn is generate_fn:
            self._generate_fn = None

    def configure_generation(
        self,
        generate_fn: tp.Callable,
        *,
        tokenizer: tp.Any = None,
        strip_reasoning_fn: tp.Callable[[str], str] | None = None,
    ) -> None:
        self.set_generate_fn(generate_fn)
        if self._tokenizer is None:
            self._tokenizer = tokenizer
        if strip_reasoning_fn is not None and not self._has_custom_strip_reasoning:
            self._strip_reasoning = strip_reasoning_fn

    def generate(self, topic: str, seed: int | None = None) -> GeneratedQuestion:
        return self.generate_batch([topic], [seed])[0]

    def generate_batch(self, topics: list[str], seeds: list[int | None]) -> list[GeneratedQuestion]:
        if self._generate_fn is None:
            raise RuntimeError(
                "generate_fn not set. LocalQuestionGenerator must be used "
                "with SelfPlayEnvironment inside AgenticMoshPitTrainer."
            )
        varieties = [_deterministic_variety(s) for s in seeds]
        prompts = [
            self._format_prompt(self._questioner_prompt, _question_user_prompt(t, v), enable_thinking=False)
            for t, v in zip(topics, varieties, strict=True)
        ]
        responses = self._generate_fn(
            prompts,
            temperature=self._q_temperature,
            top_p=self._q_top_p,
            top_k=self._q_top_k,
            num_return_sequences=1,
            strip_thinking=True,
        )
        return [
            GeneratedQuestion(question=r.strip(), metadata={"topic": t, "seed": s, "variety": v})
            for r, t, s, v in zip(responses, topics, seeds, varieties, strict=True)
        ]

    def verify(self, question: str, answer: str, metadata: dict[str, tp.Any] | None = None) -> float:
        return self.verify_batch([question], [answer], [metadata])[0]

    def verify_batch(
        self,
        questions: list[str],
        answers: list[str],
        metadatas: list[dict[str, tp.Any] | None],
    ) -> list[float]:
        if self._generate_fn is None:
            return [0.0] * len(questions)
        sys_prompt = self._verifier_prompt or self._questioner_prompt
        prompts = []
        for question, answer in zip(questions, answers, strict=True):
            clean = self._strip_reasoning(answer)
            if len(clean) > 2000:
                clean = clean[:2000] + "\n... [truncated]"
            user_msg = (
                f"Question: {question}\n\n"
                f"Student's answer:\n{clean}\n\n"
                "Grade the student's answer. Think through whether the reasoning and "
                "final result are correct. Then output your score as an integer from "
                "0 to 10 inside <reward></reward> tags.\n"
                "Example: <reward>7</reward>"
            )
            prompts.append(self._format_prompt(sys_prompt, user_msg, enable_thinking=False))
        responses = self._generate_fn(
            prompts,
            temperature=self._v_temperature,
            top_p=self._v_top_p,
            top_k=self._v_top_k,
            num_return_sequences=1,
            strip_thinking=False,
        )
        self._last_verify_responses = responses
        return [self._parse_score(r) for r in responses]

    def _format_prompt(self, system: str, user: str, enable_thinking: bool = True) -> str:
        if self._tokenizer is None:
            raise RuntimeError(
                "LocalQuestionGenerator requires a tokenizer for chat template formatting. "
                "Either pass one explicitly or let the trainer inject it automatically."
            )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kwargs: dict[str, tp.Any] = {"tokenize": False, "add_generation_prompt": True, "tools": self._tool_schemas}
        if not enable_thinking:
            try:
                return self._tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
            except TypeError:
                pass
        return self._tokenizer.apply_chat_template(messages, **kwargs)

    @staticmethod
    def _parse_score(text: str) -> float:
        """Extract a normalized reward in ``[0, 1]`` from a verifier response."""
        if not text:
            return 0.0
        clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<think>.*", "", clean, flags=re.DOTALL | re.IGNORECASE).strip()
        if not clean:
            return 0.0

        for body in reversed(re.findall(r"<reward>\s*(.*?)\s*</reward>", clean, flags=re.DOTALL | re.IGNORECASE)):
            if m := re.search(
                r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?)\b", body, flags=re.IGNORECASE
            ):
                num, denom = float(m.group(1)), float(m.group(2))
                if denom > 0.0:
                    return min(max(num / denom, 0.0), 1.0)
            if m := re.search(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)(?![\w.])", body):
                return min(max(float(m.group(1)) / 10.0, 0.0), 1.0)

        ratios = re.findall(
            r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(?:/|out\s+of)\s*10(?:\.0+)?\b", clean, flags=re.IGNORECASE
        )
        if ratios:
            return min(max(float(ratios[-1]) / 10.0, 0.0), 1.0)
        numbers = re.findall(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)(?![\w.])", clean)
        return min(max(float(numbers[-1]) / 10.0, 0.0), 1.0) if numbers else 0.0


class OpenAIQuestionGenerator(QuestionGenerator):
    """Generate questions and verify answers via an OpenAI-compatible ``/v1/chat/completions`` API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        questioner_system_prompt: str,
        verifier_system_prompt: str | None = None,
        temperature: float = 0.8,
        max_tokens: int = 1024,
        timeout: float = 30.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._questioner_prompt = questioner_system_prompt
        self._verifier_prompt = verifier_system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    def generate(self, topic: str, seed: int | None = None) -> GeneratedQuestion:
        variety = _deterministic_variety(seed)
        resp = self._chat(self._questioner_prompt, _question_user_prompt(topic, variety))
        return GeneratedQuestion(question=resp.strip(), metadata={"topic": topic, "seed": seed, "variety": variety})

    def verify(self, question: str, answer: str, metadata: dict[str, tp.Any] | None = None) -> float:
        user_msg = (
            f"Question: {question}\n\n"
            f"Student's answer: {answer}\n\n"
            "Is this answer correct? Reply with ONLY a score from 0 to 10, "
            "where 0 is completely wrong and 10 is perfectly correct."
        )
        return LocalQuestionGenerator._parse_score(
            self._chat(self._verifier_prompt or self._questioner_prompt, user_msg)
        )

    def _chat(self, system: str, user: str) -> str:
        import json
        import urllib.request

        payload = json.dumps(
            {
                "model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read().decode())
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat-completions response must contain non-empty text.")
        return content


class CallableQuestionGenerator(QuestionGenerator):
    """Wrap plain ``(topic, seed) -> question`` and optional verify callables as a :class:`QuestionGenerator`."""

    def __init__(
        self,
        generate_fn: tp.Callable[[str, int | None], str],
        verify_fn: tp.Callable[[str, str, dict[str, tp.Any] | None], float] | None = None,
    ):
        self._gen_fn = generate_fn
        self._ver_fn = verify_fn

    def generate(self, topic: str, seed: int | None = None) -> GeneratedQuestion:
        return GeneratedQuestion(question=self._gen_fn(topic, seed))

    def verify(self, question: str, answer: str, metadata: dict[str, tp.Any] | None = None) -> float:
        return self._ver_fn(question, answer, metadata) if self._ver_fn is not None else 0.0


class SelfPlayEnvironment(AgenticEnvironment):
    """Self-play environment where a questioner generates prompts and a verifier scores solver answers."""

    def __init__(
        self,
        topic: str,
        generator: QuestionGenerator,
        verify: bool = True,
        answer_pattern: str | None = None,
        max_steps_override: int | None = None,
    ):
        self._topic = topic
        self._generator = generator
        self._verify = verify
        self._answer_pattern = answer_pattern
        self._max_steps_override = max_steps_override or 5
        self._question = ""
        self._metadata: dict[str, tp.Any] = {}
        self._solver_turns: list[str] = []
        self._step_count = 0
        self._defer_verify = False
        self._final_answer: str | None = None

    _parse_score = staticmethod(LocalQuestionGenerator._parse_score)

    def _reset_state(self, question: str, metadata: dict[str, tp.Any]) -> ResetResult:
        self._question = question
        self._metadata = metadata
        self._solver_turns = []
        self._step_count = 0
        self._final_answer = None
        return ResetResult(
            observation=self._question, info={"question": self._question, "topic": self._topic, **self._metadata}
        )

    def reset(self, seed: int | None = None) -> ResetResult:
        self._defer_verify = False
        if self._question and self._step_count == 0:
            return ResetResult(
                observation=self._question, info={"question": self._question, "topic": self._topic, **self._metadata}
            )
        result = self._generator.generate(self._topic, seed)
        return self._reset_state(result.question, result.metadata)

    def reset_with_question(self, question: GeneratedQuestion) -> ResetResult:
        return self._reset_state(question.question, copy.deepcopy(question.metadata))

    def reset_batch(self, environments: list[AgenticEnvironment], seeds: list[int | None]) -> list[ResetResult]:
        if not all(isinstance(env, SelfPlayEnvironment) for env in environments):
            return super().reset_batch(environments, seeds)
        groups: dict[int, list[tuple[int, SelfPlayEnvironment, int | None]]] = {}
        for index, (env, seed) in enumerate(zip(environments, seeds, strict=True)):
            groups.setdefault(id(env._generator), []).append((index, env, seed))
        results: list[ResetResult | None] = [None] * len(environments)
        for group in groups.values():
            generator = group[0][1]._generator
            identities = list(dict.fromkeys((env._topic, seed) for _, env, seed in group))
            questions = generator.generate_batch([t for t, _ in identities], [s for _, s in identities])
            shared = dict(zip(identities, questions, strict=True))
            for index, env, seed in group:
                env._defer_verify = True
                results[index] = env.reset_with_question(shared[(env._topic, seed)])
        return tp.cast(list[ResetResult], results)

    def finalize_batch(self, environments: list[AgenticEnvironment]) -> list[StepResult | None]:
        groups: dict[int, list[tuple[int, SelfPlayEnvironment, str]]] = {}
        results: list[StepResult | None] = [None] * len(environments)
        for index, env in enumerate(environments):
            if not isinstance(env, SelfPlayEnvironment):
                continue
            answer = env._final_answer or "\n".join(env._solver_turns)
            if not env._verify:
                env._defer_verify = False
                results[index] = StepResult("", 0.0, terminated=True, info=env._make_info(0.0, answer))
            else:
                groups.setdefault(id(env._generator), []).append((index, env, answer))
        for group in groups.values():
            generator = group[0][1]._generator
            rewards = generator.verify_batch(
                [e._question for _, e, _ in group],
                [ans for _, _, ans in group],
                [e._metadata for _, e, _ in group],
            )
            raw_resps = generator.last_verify_responses
            for offset, ((index, env, answer), reward) in enumerate(zip(group, rewards, strict=True)):
                info = env._make_info(reward, answer)
                if offset < len(raw_resps):
                    info["verifier_response"] = raw_resps[offset]
                results[index] = StepResult("", reward, terminated=True, info=info)
                env._defer_verify = False
        return results

    def configure_generation(
        self,
        generate_fn: tp.Callable,
        *,
        tokenizer: tp.Any = None,
        strip_reasoning_fn: tp.Callable[[str], str] | None = None,
    ) -> None:
        self._generator.configure_generation(generate_fn, tokenizer=tokenizer, strip_reasoning_fn=strip_reasoning_fn)

    def clear_generation(self, generate_fn: tp.Callable | None = None) -> None:
        if callable(clear_fn := getattr(self._generator, "clear_generation", None)):
            clear_fn(generate_fn)
        elif generate_fn is None or getattr(self._generator, "_generate_fn", None) is generate_fn:
            self._generator.set_generate_fn(None)

    def record_tool_turn(self, action: str, tool_result: StepResult) -> None:
        parts = [p for p in (action.strip(), tool_result.observation.strip()) if p]
        self._solver_turns.append("\n".join(parts) if parts else action)
        self._step_count += 1

    def _finish_step(self, answer: str) -> StepResult:
        self._final_answer = answer
        if self._defer_verify:
            return StepResult(observation="", reward=float("nan"), terminated=True, info={})
        reward = self._do_verify(answer)
        return StepResult(observation="", reward=reward, terminated=True, info=self._make_info(reward, answer))

    def step(self, action: str) -> StepResult:
        self._solver_turns.append(action)
        self._step_count += 1
        if not self._verify:
            if self._step_count >= self._max_steps_override:
                full_answer = "\n".join(self._solver_turns)
                self._final_answer = full_answer
                return StepResult("", 0.0, terminated=False, truncated=True, info=self._make_info(0.0, full_answer))
            return StepResult("Continue working on the problem.", 0.0, terminated=False, info={})
        if self._answer_pattern and re.search(self._answer_pattern, action):
            return self._finish_step(action)
        if self._step_count >= self._max_steps_override:
            return self._finish_step("\n".join(self._solver_turns))
        return StepResult("Continue working on the problem.", 0.0, terminated=False, info={})

    def set_generate_fn(self, generate_fn: tp.Callable[[list[str]], list[str]]) -> None:
        self._generator.set_generate_fn(generate_fn)

    def _do_verify(self, answer: str) -> float:
        return self._generator.verify(self._question, answer, self._metadata) if self._verify else 0.0

    def _make_info(self, reward: float, answer: str) -> dict[str, tp.Any]:
        return {
            "question": self._question,
            "answer": answer,
            "reward": reward,
            "topic": self._topic,
            "num_turns": len(self._solver_turns),
            "all_turns": list(self._solver_turns),
            **self._metadata,
        }

    @property
    def max_steps(self) -> int:
        return self._max_steps_override
