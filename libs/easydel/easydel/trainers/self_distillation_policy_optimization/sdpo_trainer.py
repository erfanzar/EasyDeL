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

"""Self-Distillation Policy Optimization (SDPO) trainer for EasyDeL."""

from __future__ import annotations

import re
import typing as tp

import jax
import numpy as np
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger  # pyright: ignore[reportPrivateLocalImportUsage]

from .._distillation_base import (
    compile_ref_logps_scorer,
    mask_truncated_completion_rows,
    resolve_distillation_ste,
    tokenize_with_padding_side,
)
from .._shared import copy_frozen_policy
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_reward_rows
from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..metrics import _host_mean_float, _host_scalar_float
from ..prompt_utils import apply_chat_template
from ..reward_protocol import RewardProtocol
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import _apply_completion_loss_token_skip, _sdpo_step_with_teacher_state, sdpo_step
from .sdpo_config import SDPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

FeedbackFunc = tp.Callable[[list[str], list[str], list[float]], list[str]]
RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]

_FEEDBACK_CORRECT = "Your previous attempt was correct.\n"
_FEEDBACK_TEMPLATE_SOLUTION = "Correct solution:\n{solution}\n\n"
_FEEDBACK_TEMPLATE_ENV = "The following is feedback from your unsuccessful earlier attempt:\n{feedback}\n\n"
_FEEDBACK_TEMPLATE_SOLVE = "Correctly solve the original question.\n"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _format_sdpo_template(template: str, **values: str) -> str:
    return template.format(
        prompt=values.get("prompt", ""),
        solution=values.get("solution", ""),
        feedback=values.get("feedback", ""),
        successful_previous_attempt=values.get("successful_previous_attempt", ""),
        feedback_raw=values.get("feedback_raw", ""),
    )


def _strip_thinking_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _resolve_feedback_template_kwargs(args: tp.Any) -> dict[str, tp.Any]:
    return {
        "dont_reprompt_on_self_success": bool(getattr(args, "dont_reprompt_on_self_success", False)),
        "solution_template": getattr(args, "solution_template", _FEEDBACK_TEMPLATE_SOLUTION),
        "feedback_template": getattr(args, "feedback_template", _FEEDBACK_TEMPLATE_ENV),
        "reprompt_template": getattr(args, "reprompt_template", "{solution}{feedback}" + _FEEDBACK_TEMPLATE_SOLVE),
        "remove_thinking_from_demonstration": bool(getattr(args, "remove_thinking_from_demonstration", False)),
    }


def _build_feedback_separator(
    *,
    is_successful: bool,
    env_feedback: str,
    correct_solution: str | None,
    dont_reprompt_on_self_success: bool = False,
    solution_template: str = _FEEDBACK_TEMPLATE_SOLUTION,
    feedback_template: str = _FEEDBACK_TEMPLATE_ENV,
    reprompt_template: str = "{solution}{feedback}" + _FEEDBACK_TEMPLATE_SOLVE,
    remove_thinking_from_demonstration: bool = False,
) -> str:
    """Return the text block inserted between prompt and completion for the SDPO self-teacher."""
    if is_successful:
        return "" if dont_reprompt_on_self_success else _FEEDBACK_CORRECT
    sol_text = ""
    if correct_solution is not None:
        sol = _strip_thinking_blocks(correct_solution) if remove_thinking_from_demonstration else correct_solution
        sol_text = _format_sdpo_template(solution_template, solution=sol, successful_previous_attempt=sol)
    fb_text = (
        _format_sdpo_template(feedback_template, feedback=env_feedback, feedback_raw=env_feedback)
        if env_feedback
        else ""
    )
    if not sol_text and not fb_text:
        return ""
    return _format_sdpo_template(reprompt_template, solution=sol_text, feedback=fb_text)


def _as_chat_history(prompt: str | list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)


def _prompt_to_text(prompt: tp.Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(
            (item.get("content", "") if isinstance(item.get("content", ""), str) else str(item.get("content", "")))
            if isinstance(item, dict)
            else str(item)
            for item in prompt
        )
    return str(prompt)


@Registry.register("trainer", "sdpo")
class SDPOTrainer(GRPOTrainer):
    """Self-Distillation Policy Optimization trainer."""

    arguments: SDPOConfig

    def __init__(
        self,
        arguments: SDPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc],
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType = None,
        reward_processing_classes: ProcessingClassType = None,
        data_tokenize_fn: tp.Callable | None = None,
        feedback_func: FeedbackFunc | None = None,
    ):
        if not isinstance(arguments, SDPOConfig):
            raise TypeError(f"arguments must be SDPOConfig, got {type(arguments)}")
        self.feedback_func = feedback_func
        self._effective_feedback_length = arguments.max_feedback_length
        self.teacher_prompt_length = arguments.max_prompt_length + self._effective_feedback_length
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            data_tokenize_fn=data_tokenize_fn,
        )
        self._ensure_teacher_ref_state()

    def _ensure_teacher_ref_state(self) -> None:
        needs = getattr(self.arguments, "teacher_regularization", "none") == "ema" or bool(
            getattr(self.arguments, "generate_from_teacher", False)
        )
        if needs and getattr(self, "ref_state", None) is None and getattr(self, "model_state", None) is not None:
            self.ref_state = copy_frozen_policy(self.model_state)
            if self.arguments.disable_dropout:
                (self.ref_state,) = self._disable_state_dropout(self.ref_state)

    @property
    def _uses_ema_teacher(self) -> bool:
        return (
            getattr(self.arguments, "teacher_regularization", "none") == "ema"
            and getattr(self, "ref_state", None) is not None
        )

    @property
    def _uses_ref_teacher(self) -> bool:
        return (
            self._uses_ema_teacher
            or (
                bool(getattr(self.arguments, "generate_from_teacher", False))
                and getattr(self, "ref_state", None) is not None
            )
        )

    @property
    def _train_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        return (self.ref_state,) if self._uses_ref_teacher else ()

    @property
    def _eval_shared_fn_extra_args(self) -> tuple[tp.Any, ...]:
        if not self._uses_ref_teacher:
            return ()
        gdef = getattr(self, "_eval_ref_graphdef", None)
        return (
            self.ref_state.replace(graphdef=gdef)
            if (gdef is not None and self.ref_state is not None)
            else self.ref_state,
        )

    def _configure_eval_config_override(self) -> None:
        super()._configure_eval_config_override()
        self._eval_ref_graphdef = None
        self._ensure_teacher_ref_state()
        if self._eval_graphdef is not None and getattr(self, "ref_state", None) is not None:
            try:
                self._eval_ref_graphdef = self._build_config_override_graphdef(
                    model=self.ref_state.model,
                    overrides=self.arguments.eval_config_overrides,
                    reference_graphstate=self.ref_state.graphstate,
                    trainable_selector=getattr(self.arguments, "trainable_selector", None),
                    label="eval_config_overrides (sdpo_teacher)",
                )
            except Exception:
                self._eval_ref_graphdef = None

    @staticmethod
    def _resolve_model_context_window(config: tp.Any) -> int | None:
        candidates = [
            int(v)
            for attr in (
                "granted_mask_max_position_embedding",
                "granted_freq_max_position_embedding",
                "mask_max_position_embeddings",
                "freq_max_position_embeddings",
                "max_position_embeddings",
                "max_context_length",
                "n_positions",
            )
            if isinstance((v := getattr(config, attr, None)), (int, np.integer)) and int(v) > 0
        ]
        return min(candidates) if candidates else None

    def _configure_teacher_context(self) -> None:
        max_prompt_len = int(self.arguments.max_prompt_length)
        base_len = max_prompt_len + int(self.arguments.max_completion_length)
        req_fb = min(
            int(self.arguments.max_feedback_length), max(int(self.arguments.max_reprompt_len) - max_prompt_len, 0)
        )
        req_total = base_len + req_fb
        mcfg = getattr(self.model_state.model, "config", None)
        win = self._resolve_model_context_window(mcfg) if mcfg is not None else None
        if win is None and self.arguments.max_length is not None:
            win = int(self.arguments.max_length)
        if win is not None and win < base_len:
            raise ValueError(
                f"SDPO requires context window >= prompt+completion ({base_len}), but model supports {win}."
            )
        total = req_total if win is None else min(req_total, win)
        self._effective_feedback_length = max(total - base_len, 0)
        self.teacher_prompt_length = max_prompt_len + self._effective_feedback_length
        if self._effective_feedback_length < req_fb:
            logger.warning(
                "Truncating SDPO feedback tokens from %d to %d to fit context window (prompt+completion=%d, model_context=%d).",
                req_fb,
                self._effective_feedback_length,
                base_len,
                win,
            )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile SDPO train/eval steps and optional reference-model log-prob scorer."""
        self._ensure_teacher_ref_state()
        self._configure_teacher_context()
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_distillation_ste(args, resolve_straight_through_emulator)

        shared_prefix = (
            self.teacher_prompt_length,
            args.beta,
            args.distillation_type,
            args.distillation_weight,
            args.logprob_vocab_chunk_size,
            args.max_loss_completion_tokens,
            args.completion_chunk_size,
            args.loss_config,
            self.scheduler,
            args.step_partition_spec,
        )
        shared_tail = (
            ste,
            int(getattr(args, "num_loss_tokens_to_skip", 0) or 0),
            bool(args.full_logit_distillation),
            args.distillation_topk,
            args.distillation_is_clip,
            bool(args.distillation_add_tail),
        )
        uses_ref_teacher = self._uses_ref_teacher
        step_fn = _sdpo_step_with_teacher_state if uses_ref_teacher else sdpo_step
        static_argnames = tuple(range(3, 22)) if uses_ref_teacher else tuple(range(2, 21))
        self._train_shared_fn_static_args = (
            self.num_generations,
            *shared_prefix,
            args.gradient_accumulation_steps,
            True,
            *shared_tail,
        )
        self._eval_shared_fn_static_args = (
            getattr(self, "eval_num_generations", self.num_generations),
            *shared_prefix,
            1,
            False,
            *shared_tail,
        )

        train_in = (
            (self.state_shardings, empty_sharding, self.ref_state.shardings)
            if uses_ref_teacher
            else (self.state_shardings, empty_sharding)
        )
        eval_in = (
            (self.eval_state_shardings, empty_sharding, self._eval_shared_fn_extra_args[0].shardings)
            if uses_ref_teacher
            else (self.eval_state_shardings, empty_sharding)
        )
        self._runtime_trace("train.compile_wrapper.begin")
        train_step = compile_trainer_step(
            step_fn,
            in_shardings=train_in,
            out_shardings=(self.state_shardings, empty_sharding),
            donate_argnums=(0,),
            static_argnums=static_argnames,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("train.compile_wrapper.end")
        self._runtime_trace("eval.compile_wrapper.begin")
        eval_step = compile_trainer_step(
            step_fn,
            in_shardings=eval_in,
            out_shardings=empty_sharding,
            static_argnums=static_argnames,
            mesh=mesh,
            schedule=self.arguments.mpmd_scheduler,
            arguments=self.arguments,
        )
        self._runtime_trace("eval.compile_wrapper.end")

        ref_state = getattr(self, "ref_state", None)
        self.compute_refmodel_logps = (
            compile_ref_logps_scorer(
                ref_state, arguments=args, mesh=mesh, empty_sharding=empty_sharding, compile_fn=compile_trainer_step
            )
            if (ref_state is not None and args.beta != 0.0)
            else None
        )
        train_step.static_argnums_ = eval_step.static_argnums_ = static_argnames
        args.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=train_step,
            sharded_evaluation_step_function=eval_step,
            mesh=mesh,
            checkpoint_manager=args.get_streaming_checkpointer(),
        )

    def _feedback_template_kwargs(self) -> dict[str, tp.Any]:
        return _resolve_feedback_template_kwargs(getattr(self, "arguments", None))

    def _get_self_feedback(
        self,
        completions: list[str],
        rewards: jax.Array,
        generation_factor: int,
        *,
        eligible_demo_mask: np.ndarray | None = None,
    ) -> tuple[list[str], list[str]]:
        rewards_np = np.asarray(jax.device_get(rewards), dtype=np.float64)
        elig_np = (
            np.asarray(eligible_demo_mask, dtype=bool)
            if eligible_demo_mask is not None
            else np.ones(rewards_np.shape, dtype=bool)
        )
        args = getattr(self, "arguments", None)
        threshold = float(getattr(args, "success_reward_threshold", 0.0))
        use_succ = bool(getattr(args, "use_successful_as_teacher", True))
        tpl_kw = _resolve_feedback_template_kwargs(args)
        feedback_texts: list[str] = []
        for i in range(len(completions) // generation_factor):
            sl = slice(i * generation_factor, (i + 1) * generation_factor)
            grp_c, grp_r, grp_elig = completions[sl], rewards_np[sl], elig_np[sl]
            valid_demo = grp_elig & np.isfinite(grp_r)
            sol: str | None = None
            if use_succ and np.any(valid_demo):
                masked_r = np.where(valid_demo, grp_r, -np.inf)
                best = int(np.argmax(masked_r))
                if masked_r[best] > threshold:
                    sol = grp_c[best]
            for j in range(generation_factor):
                ok = bool(valid_demo[j] and grp_r[j] > threshold)
                feedback_texts.append(
                    _build_feedback_separator(
                        is_successful=ok, env_feedback="", correct_solution=None if ok else sol, **tpl_kw
                    )
                )
        return feedback_texts, [""] * len(completions)

    @property
    def _uses_rich_feedback(self) -> bool:
        return self.feedback_func is not None

    def _get_rich_feedback(
        self,
        completion_prompts: list,
        completions: list,
        rewards: jax.Array,
        generation_factor: int | None = None,
        *,
        eligible_demo_mask: np.ndarray | None = None,
    ) -> list[str]:
        if not completions or not completion_prompts:
            return []
        rewards_np = np.asarray(jax.device_get(rewards), dtype=np.float64)
        rewards_list = [float(r) for r in rewards_np]
        elig_np = (
            np.asarray(eligible_demo_mask, dtype=bool)
            if eligible_demo_mask is not None
            else np.ones(rewards_np.shape, dtype=bool)
        )
        args = getattr(self, "arguments", None)
        threshold = float(getattr(args, "success_reward_threshold", 0.0))
        include_env = bool(getattr(args, "include_environment_feedback", True))
        fb_only_no_sol = bool(getattr(args, "environment_feedback_only_without_solution", False))
        use_succ = bool(getattr(args, "use_successful_as_teacher", True))
        tpl_kw = _resolve_feedback_template_kwargs(args)

        raw_fbs = self.feedback_func(
            prompts=[p if isinstance(p, str) else str(p) for p in completion_prompts],
            completions=[c if isinstance(c, str) else str(c) for c in completions],
            rewards=rewards_list,
        )
        group_sols: list[str | None] = [None] * len(rewards_list)
        if use_succ and generation_factor:
            g_sz = int(generation_factor)
            for start in range(0, len(rewards_list), g_sz):
                end = min(start + g_sz, len(rewards_list))
                grp_r = rewards_np[start:end]
                grp_valid = elig_np[start:end] & np.isfinite(grp_r)
                if np.any(grp_valid):
                    masked_r = np.where(grp_valid, grp_r, -np.inf)
                    best = int(np.argmax(masked_r))
                    if masked_r[best] > threshold:
                        group_sols[start:end] = [str(completions[start + best])] * (end - start)

        return [
            _build_feedback_separator(
                is_successful=(ok := bool(elig_np[idx] and np.isfinite(reward) and reward > threshold)),
                env_feedback=(raw_fb or "")
                if (include_env and not (fb_only_no_sol and (None if ok else group_sols[idx]) is not None))
                else "",
                correct_solution=None if ok else group_sols[idx],
                **tpl_kw,
            )
            for idx, (raw_fb, reward) in enumerate(zip(raw_fbs, rewards_list, strict=False))
        ]

    def _maybe_warn_diagnostics(self, feedback_texts: list[str], rewards: jax.Array) -> None:
        args = getattr(self, "arguments", None)
        interval = int(getattr(args, "diagnostics_warning_interval", 0) or 0)
        if interval <= 0 or not feedback_texts:
            return
        self._sdpo_diagnostics_calls = getattr(self, "_sdpo_diagnostics_calls", 0) + 1
        if self._sdpo_diagnostics_calls % interval != 0:
            return
        tol, threshold = (
            float(getattr(args, "diagnostics_flat_tolerance", 1e-8)),
            float(getattr(args, "success_reward_threshold", 0.0)),
        )
        if sum(1 for t in feedback_texts if t) / len(feedback_texts) <= tol:
            logger.warning(
                "SDPO diagnostics: no completion in the last batch received teacher feedback; distillation advantages will be ~0."
            )
        elif self.feedback_func is None and float(np.mean(np.asarray(jax.device_get(rewards)) > threshold)) <= tol:
            logger.warning(
                "SDPO diagnostics: no successful rollout in the last batch (success_reward_threshold=%s).", threshold
            )

    def _tokenize_feedback_separators(self, feedback_texts: list[str]) -> tuple[jax.Array, jax.Array]:
        if self._effective_feedback_length <= 0:
            empty = jnp.zeros((len(feedback_texts), 0), dtype=jnp.int32)
            return empty, empty
        ids, mask = tokenize_with_padding_side(
            self.processing_class,
            feedback_texts,
            max_length=self._effective_feedback_length,
            padding_side="left",
            add_special_tokens=False,
        )
        return jnp.asarray(ids), jnp.asarray(mask)

    def _build_teacher_prefix(
        self, prompt_ids: jax.Array, prompt_mask: jax.Array, feedback_ids: jax.Array, feedback_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        p_ids, p_mask = np.asarray(jax.device_get(prompt_ids)), np.asarray(jax.device_get(prompt_mask))
        fb_ids, fb_mask = np.asarray(jax.device_get(feedback_ids)), np.asarray(jax.device_get(feedback_mask))
        bs, target_len = int(p_ids.shape[0]), int(p_ids.shape[1]) + int(fb_ids.shape[1])
        pad_id = getattr(self, "_pad_token_id", None)
        pad_id = (
            0 if (pad_id := getattr(self, "padding_value", 0) if pad_id is None else pad_id) is None else int(pad_id)
        )

        out_ids = np.full((bs, target_len), pad_id, dtype=p_ids.dtype)
        out_mask = np.zeros((bs, target_len), dtype=p_mask.dtype)
        for row in range(bs):
            ap = p_ids[row][p_mask[row] > 0]
            afb = fb_ids[row][fb_mask[row] > 0] if fb_ids.shape[1] > 0 else np.empty((0,), dtype=p_ids.dtype)
            combined = np.concatenate([ap, afb], axis=0) if (ap.size and afb.size) else (afb if afb.size else ap)
            if combined.size > target_len:
                combined = combined[-target_len:]
            if combined.size > 0:
                out_ids[row, target_len - combined.size :] = combined
                out_mask[row, target_len - combined.size :] = 1
        from .._shared.rollout_consistency import match_array_sharding

        return match_array_sharding(prompt_ids, out_ids), match_array_sharding(prompt_mask, out_mask)

    def _ensure_non_empty_prompts(
        self, prompt_ids: jax.Array, prompt_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array, int]:
        p_mask = np.asarray(jax.device_get(prompt_mask))
        if p_mask.ndim != 2 or p_mask.shape[1] == 0:
            return prompt_ids, prompt_mask, 0
        empty_rows = np.where(p_mask.sum(axis=1) <= 0)[0]
        if empty_rows.size == 0:
            return prompt_ids, prompt_mask, 0
        p_ids, p_mask = np.asarray(jax.device_get(prompt_ids)).copy(), p_mask.copy()
        p_ids[empty_rows, -1] = int(self._eos_token_id[0] if len(self._eos_token_id) > 0 else self._pad_token_id)
        p_mask[empty_rows, -1] = 1
        return jnp.asarray(p_ids), jnp.asarray(p_mask), int(empty_rows.size)

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Generate completions, score rewards/feedback, and build SDPO student + teacher batch."""
        if is_train and not getattr(self, "_sdft_in_preprocess", False):
            if (cached := self._take_buffered_grpo_batch()) is not None:
                return cached
        batch = self._apply_user_data_collator(batch)
        reward_sidechannels = self._extract_reward_batch_sidechannels(batch)
        batch = self._purify_batch(batch)
        reward_batch = {**batch, **reward_sidechannels} if reward_sidechannels else batch

        with capture_time() as prep_t:
            prompt_ids, prompt_mask, empty_rows = self._ensure_non_empty_prompts(
                batch["input_ids"], batch["attention_mask"]
            )
            if empty_rows > 0:
                logger.warning("Detected %d empty prompt rows in SDPO batch; inserted fallback token.", empty_rows)

            group_size = (
                self.num_generations if is_train else getattr(self, "eval_num_generations", self.num_generations)
            )
            with capture_time() as gen_t:
                results = self.rollout(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                    config_overrides={"num_return_sequences": int(group_size)},
                )
                sequences, prompt_ids, prompt_mask, completion_ids, completion_prompts = (
                    results.sequences,
                    results.prompt_ids,
                    results.prompt_mask,
                    results.completion_ids,
                    results.completion_prompts,
                )
            generation_time = gen_t()
            old_logps = None
            if self.arguments.distillation_is_clip is not None:
                old_logps = getattr(results, "sampling_per_token_logps", None)
                if old_logps is None or old_logps.shape != completion_ids.shape:
                    raise ValueError(
                        "`distillation_is_clip` requires rollout log probabilities for every completion token."
                    )

            completion_mask = self._make_attn_mask(completion_ids)
            if results.completion_mask is not None:
                completion_mask = completion_mask * results.completion_mask.astype(completion_mask.dtype)
            unmasked_cmask = completion_mask
            if self.arguments.mask_truncated_completions:
                completion_mask = mask_truncated_completion_rows(
                    completion_ids, completion_mask, self._eos_token_id, getattr(results, "finish_reason", None)
                )

            gen_factor = max(completion_ids.shape[0] // max(prompt_mask.shape[0], 1), 1)
            ridmask = prompt_mask.repeat(gen_factor, 0)
            raw_texts = self._coerce_generation_texts(results.raw_text, fallback=results.text)
            comp_texts = self._coerce_generation_texts(results.text, fallback=raw_texts)
            if not raw_texts or not comp_texts:
                c_arr, cm_arr = (
                    np.asarray(jax.device_get(completion_ids), dtype=np.int64),
                    np.asarray(jax.device_get(unmasked_cmask), dtype=np.int32),
                )
                if not raw_texts:
                    raw_texts = self._decode_prompt_batch(
                        self.processing_class,
                        c_arr,
                        skip_special_tokens=False,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=cm_arr,
                    )
                if not comp_texts:
                    comp_texts = self._decode_prompt_batch(
                        self.processing_class,
                        c_arr,
                        skip_special_tokens=True,
                        pad_token_id=self._pad_token_id,
                        pop_pad_tokens=True,
                        attention_mask=cm_arr,
                    )

            is_conv = self.train_is_conversational if is_train else self.eval_is_conversational
            raw_completions = [[{"role": "assistant", "content": c}] for c in raw_texts] if is_conv else raw_texts
            completions = [[{"role": "assistant", "content": c}] for c in comp_texts] if is_conv else comp_texts
            target_len = len(comp_texts) or len(raw_texts) or int(completion_ids.shape[0])
            reasoning_records = self._coerce_optional_generation_texts(results.reasoning, target_len=target_len)
            tool_call_records = self._coerce_generation_metadata_list(results.tool_calls, target_len=target_len)
            structured = (
                self._build_structured_assistant_messages(comp_texts, tool_calls=tool_call_records)
                if is_conv
                else completions
            )

            reward_batch = self._completion_aligned_reward_batch(
                reward_batch,
                reward_sidechannels,
                prompt_count=prompt_ids.shape[0],
                completion_count=prompt_ids.shape[0] * gen_factor,
            )
            from .._shared.rollout_consistency import match_array_sharding

            rewards_per_func = match_array_sharding(
                completion_ids,
                np.full((prompt_ids.shape[0] * gen_factor, len(self.reward_funcs)), np.nan, dtype=np.float32),
            )
            with capture_time() as rew_t:
                for i, (rf, r_proc) in enumerate(zip(self.reward_funcs, self.reward_processing_classes, strict=True)):
                    if isinstance(rf, EasyDeLState):
                        texts = (
                            [
                                apply_chat_template(
                                    {"messages": _as_chat_history(p) + c},
                                    r_proc,
                                    tools=self._reward_chat_template_tools(),
                                )["text"]
                                for p, c in zip(completion_prompts, structured, strict=False)
                            ]
                            if is_conv
                            else [
                                f"{_prompt_to_text(p)}{c if isinstance(c, str) else str(c)}"
                                for p, c in zip(completion_prompts, completions, strict=False)
                            ]
                        )
                        tok = dict(
                            r_proc(
                                texts,
                                return_tensors="np",
                                padding="max_length",
                                padding_side="right",
                                add_special_tokens=False,
                                truncation=True,
                                return_attention_mask=True,
                                max_length=self.arguments.max_length,
                            )
                        )
                        rew = reward_scores(rf.apply_fn(rf.graphdef, rf.graphstate, rf.graphother, tok).logits)
                    else:
                        kw = self._build_reward_call_kwargs(
                            rf,
                            prompts=completion_prompts,
                            completions=completions,
                            raw_completions=raw_completions,
                            completion_texts=comp_texts,
                            raw_text=raw_texts,
                            reasoning=reasoning_records,
                            tool_calls=tool_call_records,
                            max_length=self.arguments.max_length,
                            batch=reward_batch,
                        )
                        rew = jnp.array([v if v is not None else jnp.nan for v in rf(**kw)], dtype="f4")
                    rew_aligned = match_array_sharding(rewards_per_func, rew.reshape(-1), dtype=jnp.float32)
                    rewards_per_func = rewards_per_func.at[:, i].set(rew_aligned)
            check_reward_rows(self, rewards_per_func)
            rewarding_time = rew_t()

            all_nan_rows = jnp.all(jnp.isnan(rewards_per_func), axis=1)
            reward_weights = match_array_sharding(rewards_per_func, self.reward_weights, dtype=jnp.float32)
            rewards = jnp.where(
                all_nan_rows,
                jnp.nan,
                jnp.nansum(rewards_per_func * reward_weights[None, :], axis=1),
            )
            if bool(jax.device_get(jnp.any(all_nan_rows))):
                all_nan_aligned = match_array_sharding(completion_mask, all_nan_rows, dtype=jnp.bool_)
                completion_mask = jnp.where(all_nan_aligned[:, None], 0, completion_mask)
            has_active_np = np.asarray(jax.device_get(jnp.sum(completion_mask > 0, axis=1) > 0), dtype=bool)
            finite_rewards_np = np.isfinite(np.asarray(jax.device_get(rewards), dtype=np.float32))
            eligible_demo_mask = has_active_np & finite_rewards_np
            feedback_texts = (
                self._get_rich_feedback(
                    completion_prompts=completion_prompts,
                    completions=comp_texts,
                    rewards=rewards,
                    generation_factor=gen_factor,
                    eligible_demo_mask=eligible_demo_mask,
                )
                if self._uses_rich_feedback
                else self._get_self_feedback(
                    completions=comp_texts,
                    rewards=rewards,
                    generation_factor=gen_factor,
                    eligible_demo_mask=eligible_demo_mask,
                )[0]
            )
            self._maybe_warn_diagnostics(feedback_texts, rewards)

            with capture_time() as tb_t:
                fb_ids, fb_mask = self._tokenize_feedback_separators(feedback_texts)
                tp_ids, tp_mask = self._build_teacher_prefix(prompt_ids.repeat(gen_factor, 0), ridmask, fb_ids, fb_mask)
                teacher_ids, teacher_mask = (
                    jnp.concatenate([tp_ids, completion_ids], axis=1),
                    jnp.concatenate([tp_mask, completion_mask], axis=1),
                )
            teacher_build_time = tb_t()

            with capture_time() as lp_t:
                if self.arguments.beta != 0.0 and self.compute_refmodel_logps is not None:
                    pc_mask, ref_plen = jnp.concatenate([ridmask, completion_mask], -1), int(prompt_ids.shape[-1])
                    ref_chunk = getattr(
                        self, "ref_logps_chunk_size", getattr(self.arguments, "ref_logps_chunk_size", None)
                    )
                    if ref_chunk is not None and int(sequences.shape[0]) > int(ref_chunk):
                        sc = int(ref_chunk)
                        ref_per_token_logps = jnp.concatenate(
                            [
                                self.compute_refmodel_logps(
                                    self.ref_state.graphstate,
                                    self.ref_state.graphother,
                                    sequences[s : min(s + sc, int(sequences.shape[0]))],
                                    pc_mask[s : min(s + sc, int(sequences.shape[0]))],
                                    prompt_length=ref_plen,
                                )
                                for s in range(0, int(sequences.shape[0]), sc)
                            ],
                            axis=0,
                        )
                    else:
                        ref_per_token_logps = self.compute_refmodel_logps(
                            self.ref_state.graphstate,
                            self.ref_state.graphother,
                            sequences,
                            pc_mask,
                            prompt_length=ref_plen,
                        )
                else:
                    ref_per_token_logps = None
            token_logps_time = lp_t()
            log_comp_len = jnp.sum(unmasked_cmask, -1)

            prompt_ids, prompt_mask = self._all_gather(prompt_ids), self._all_gather(prompt_mask)
            completion_ids, completion_mask = self._all_gather(completion_ids), self._all_gather(completion_mask)
            unmasked_cmask = self._all_gather(unmasked_cmask)
            old_logps = self._all_gather(old_logps) if old_logps is not None else None
            teacher_ids, teacher_mask = self._all_gather(teacher_ids), self._all_gather(teacher_mask)
            rewards_per_func = self._all_gather(rewards_per_func)
            gathered_all_nan = jnp.all(jnp.isnan(rewards_per_func), axis=1)
            gathered_reward_weights = match_array_sharding(rewards_per_func, self.reward_weights, dtype=jnp.float32)
            gathered_rewards = jnp.where(
                gathered_all_nan,
                jnp.nan,
                jnp.nansum(rewards_per_func * gathered_reward_weights[None, :], axis=1),
            )
            ref_per_token_logps = self._all_gather(ref_per_token_logps) if ref_per_token_logps is not None else None

        metrics_dict: dict[str, float | int | str] = {
            "reward_mean": _host_scalar_float(jnp.nanmean(gathered_rewards)),
            "reward_std": _host_scalar_float(jnp.nanstd(gathered_rewards)),
            "completion_length": _host_mean_float(jnp.sum(unmasked_cmask, -1)),
            "generation_time": generation_time,
            "rewarding_time": rewarding_time,
            "teacher_build_time": teacher_build_time,
            "token_logps_time": token_logps_time,
            "preprocessing_time": prep_t(),
            **{
                name: _host_scalar_float(jnp.nanmean(rewards_per_func[:, i]))
                for i, name in enumerate(self.reward_func_names)
            },
        }
        self._log_training_generations_to_wandb(
            state=state,
            prompts=completion_prompts,
            completions=comp_texts,
            completion_lengths=log_comp_len,
            generation_time=generation_time,
            reasoning=reasoning_records,
            tool_calls=tool_call_records,
            source="policy",
        )
        skip_tokens = int(getattr(self.arguments, "num_loss_tokens_to_skip", 0) or 0)
        out_batch: dict[str, jax.Array] = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "teacher_ids": teacher_ids,
            "teacher_mask": teacher_mask,
            "num_items_in_batch": jnp.sum(_apply_completion_loss_token_skip(completion_mask, skip_tokens)),
        }
        if ref_per_token_logps is not None:
            out_batch["ref_per_token_logps"] = ref_per_token_logps
        if old_logps is not None:
            out_batch["old_per_token_logps"] = old_logps
        if is_train and not getattr(self, "_sdft_in_preprocess", False):
            return self._store_buffered_grpo_batch(out_batch, metrics_dict)
        return out_batch, metrics_dict
