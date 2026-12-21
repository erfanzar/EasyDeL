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
"""Configuration dataclass for the SDPO trainer.

Defines :class:`SDPOConfig`, which extends :class:`GRPOConfig` with
the self-distillation knobs: feedback-length budget, KL/JSD loss
selection, and an inherited (defaulted-to-zero) ``beta`` for the
optional reference KL penalty.
"""

import math
from dataclasses import dataclass, field

from easydel.utils import Registry
from easydel.utils.compiling_utils import hash_fn

from ..group_relative_policy_optimization.grpo_config import GRPOConfig


@Registry.register("trainer-arguments", "sdpo")
@dataclass
class SDPOConfig(GRPOConfig):
    """Configuration for Self-Distillation Policy Optimization (SDPO).

    SDPO converts tokenized environment feedback into a dense learning signal
    without any external teacher or reward model by using the current policy
    as a self-teacher. The model is prompted with its original attempt plus
    feedback, and the resulting next-token distribution is distilled back into
    the student policy.

    This approach removes the information bottleneck of scalar outcome rewards
    (as in GRPO) by leveraging rich textual feedback - runtime errors, failing
    tests, or LLM judge evaluations - to provide token-level credit assignment.

    When no rich feedback function is supplied the trainer falls back to the
    paper's "learning without rich feedback" mode (Section 3): successful
    rollouts from the same group are used as implicit feedback for failed ones.

    Reference:
        "Reinforcement Learning via Self-Distillation" (arXiv:2601.20802)

    Key hyperparameters vs GRPO:
    - No reward-derived advantages: the self-teacher provides per-token
      advantages = log(teacher_logp / student_logp).
    - ``distillation_type``: loss variant used to match student to teacher.
    - ``max_feedback_length``: maximum tokens reserved for the feedback
      separator that is inserted between the prompt and the original
      completion in the teacher context.
    - ``beta``: optional KL penalty toward the reference model (frozen by default,
      updated with the teacher when EMA synchronization is enabled).

    Attributes:
        trainer_prefix (str | None): Default prefix for trainer logs,
            checkpoints, and wandb runs. Defaults to ``"SDPO"``.
        max_feedback_length (int): Maximum number of tokens reserved for the
            feedback separator inserted between the original prompt and the
            original completion in the teacher context. Longer feedback is
            truncated; the combined prompt + feedback prefix is left-padded so
            ``completion_ids[:, 0]`` is always conditioned on a real token.
            Defaults to ``256``.
        distillation_type (str): Loss used to match the student to the
            self-teacher. Sampled ``"kl"`` estimates reverse KL, while full
            logits use forward KL. Default ``"jsd"`` estimates symmetric JSD.
            The full divergence is in [0, log 2]. The sampled score uses a
            signed log ratio bounded above by log 2 with no lower bound.
        beta (float): KL penalty toward the reference model. With EMA enabled
            this follows the moving teacher. Defaults to ``0.0``.
    """

    trainer_prefix: str | None = field(
        default="SDPO",
        metadata={"help": "Default prefix name for the trainer checkpoint directory."},
    )

    max_feedback_length: int = field(
        default=256,
        metadata={
            "help": (
                "Maximum number of tokens reserved for the feedback separator "
                "that is inserted between the original prompt and the original "
                "completion in the teacher context. Feedback strings that are "
                "longer will be truncated; the combined prompt + feedback prefix "
                "is left-padded with the tokenizer's pad token."
            )
        },
    )

    distillation_type: str = field(
        default="jsd",
        metadata={
            "help": (
                "Loss used to match the student to the self-teacher. "
                "Sampled KL uses stop_gradient(log S - log T) * log S. Full KL uses KL(T || S). "
                "Sampled JSD uses stop_gradient(0.5 * log(S / M)) * log S for M=(S+T)/2. "
                "The ratio log(S / M) is bounded above by log 2 and unbounded below."
            )
        },
    )

    distillation_weight: float = field(
        default=1.0,
        metadata={"help": "Weight applied to the SDPO self-distillation loss term."},
    )
    distillation_alpha: float | None = field(
        default=None,
        metadata={
            "help": (
                "TRL-style divergence interpolation alias. None keeps `distillation_type`; "
                "0.5 selects JSD and 1.0 selects KL in EasyDeL's sampled-token SDPO path."
            )
        },
    )
    distillation_topk: int | None = field(
        default=None,
        metadata={"help": "Top-k teacher support used by full-logit SDPO distillation."},
    )
    full_logit_distillation: bool = field(
        default=False,
        metadata={"help": "Whether to compute SDPO divergence over the full vocabulary instead of sampled tokens."},
    )
    distillation_is_clip: float | None = field(
        default=None,
        metadata={"help": "Upper bound on the detached current-to-rollout token probability ratio."},
    )
    distillation_add_tail: bool = field(
        default=False,
        metadata={"help": "Add a tail probability bucket when `distillation_topk` is used."},
    )
    sdpo_policy_loss_mode: str = field(
        default="distillation_only",
        metadata={"help": "How to combine SDPO and policy losses. EasyDeL currently supports `distillation_only`."},
    )
    teacher_regularization: str = field(
        default="none",
        metadata={"help": "Teacher/reference update strategy. `ema` enables reference-model EMA sync."},
    )
    teacher_update_rate: float | None = field(
        default=None,
        metadata={"help": "EMA teacher update rate used when `teacher_regularization='ema'`."},
    )
    ema_update_rate: float = field(
        default=0.05,
        metadata={"help": "Deprecated TRL alias for `teacher_update_rate`."},
    )
    max_reprompt_len: int = field(
        default=10240,
        metadata={"help": "Maximum tokenized reprompt length before appending the sampled completion."},
    )
    use_successful_as_teacher: bool = field(
        default=True,
        metadata={"help": "Use successful rollouts from the same generation group as teacher demonstrations."},
    )
    success_reward_threshold: float = field(
        default=0.0,
        metadata={"help": "Strict reward threshold above which a rollout is considered successful."},
    )
    dont_reprompt_on_self_success: bool = field(
        default=False,
        metadata={"help": "If True, successful samples are not reprompted with the success marker."},
    )
    reprompt_template: str = field(
        default="{solution}{feedback}Correctly solve the original question.\n",
        metadata={"help": "Template used to combine solution and environment feedback text."},
    )
    solution_template: str = field(
        default="Correct solution:\n{successful_previous_attempt}\n\n",
        metadata={"help": "Template used to format a successful demonstration."},
    )
    feedback_template: str = field(
        default="The following is feedback from your unsuccessful earlier attempt:\n{feedback_raw}\n\n",
        metadata={"help": "Template used to format environment feedback."},
    )
    include_environment_feedback: bool = field(
        default=True,
        metadata={"help": "Whether rich feedback strings are included in SDPO reprompts."},
    )
    environment_feedback_only_without_solution: bool = field(
        default=False,
        metadata={"help": "Use environment feedback only when no successful same-group solution is available."},
    )
    remove_thinking_from_demonstration: bool = field(
        default=False,
        metadata={"help": "Remove `<think>...</think>` blocks from successful demonstrations."},
    )
    diagnostics_warning_interval: int = field(
        default=10,
        metadata={"help": "Emit SDPO feedback-signal diagnostics every N preprocessed batches. Set 0 to disable."},
    )
    diagnostics_flat_tolerance: float = field(
        default=1e-8,
        metadata={"help": "Tolerance used by SDPO diagnostics to treat fractions as zero."},
    )

    beta: float = field(
        default=0.0,
        metadata={
            "help": (
                "KL penalty toward the reference model, frozen unless reference updates are enabled. "
                "With teacher_regularization='ema', this is the moving teacher. Defaults to 0."
            )
        },
    )
    ref_model_sync_steps: int | None = field(
        default=None,
        metadata={
            "help": (
                "Optimizer-step interval between reference/EMA teacher updates. "
                "Defaults to 1 when `teacher_regularization='ema'` so the EMA teacher updates every step, "
                "and 64 otherwise."
            )
        },
    )

    def __post_init__(
        self,
        max_sequence_length: int | None,
        quantization_block: int | None,
    ):
        """Validate the distillation type and trim ``max_completion_length``.

        The teacher context must contain ``[prompt | feedback | completion]``
        within ``max_length``. When the requested budget exceeds it, the
        completion budget is reduced (rather than expanding ``max_length``)
        to keep allocation sizes stable.

        Args:
            max_sequence_length (int | None): Deprecated alias forwarded to
                the GRPO base class.
            quantization_block (int | None): Optional quantization block
                size forwarded to the base class.

        Raises:
            ValueError: If ``distillation_type`` is not ``'kl'`` or ``'jsd'``.
        """
        if self.teacher_update_rate is None:
            self.teacher_update_rate = self.ema_update_rate
        if self.distillation_alpha is not None:
            if self.distillation_alpha == 0.5:
                self.distillation_type = "jsd"
            elif self.distillation_alpha == 1.0:
                self.distillation_type = "kl"
            else:
                raise ValueError(
                    "EasyDeL SDPO only supports token-level `distillation_alpha` values 0.5 (JSD) and 1.0 (KL)."
                )
        if self.distillation_type not in ("kl", "jsd"):
            raise ValueError(f"`distillation_type` must be 'kl' or 'jsd', got '{self.distillation_type}'.")
        if self.distillation_weight < 0.0:
            raise ValueError("`distillation_weight` must be non-negative.")
        if self.distillation_topk is not None:
            if self.distillation_topk <= 0:
                raise ValueError("`distillation_topk` must be positive when set.")
            self.distillation_topk = int(self.distillation_topk)
            if self.distillation_topk == 1 and not self.distillation_add_tail:
                raise ValueError("`distillation_topk=1` requires `distillation_add_tail=True` to avoid zero loss.")
            self.full_logit_distillation = True
        if self.distillation_is_clip is not None:
            self.distillation_is_clip = float(self.distillation_is_clip)
            if not math.isfinite(self.distillation_is_clip) or self.distillation_is_clip <= 0.0:
                raise ValueError("`distillation_is_clip` must be finite and positive when set.")
        if self.distillation_add_tail and self.distillation_topk is None:
            raise ValueError(
                "`distillation_add_tail=True` requires `distillation_topk` so the non-top-k mass has a tail bucket."
            )
        if self.sdpo_policy_loss_mode != "distillation_only":
            raise ValueError("EasyDeL SDPO currently supports only `sdpo_policy_loss_mode='distillation_only'`.")
        if self.teacher_regularization not in {"none", "ema"}:
            raise ValueError("`teacher_regularization` must be either 'none' or 'ema'.")
        if not (0.0 <= self.teacher_update_rate <= 1.0):
            raise ValueError("`teacher_update_rate` must be in [0, 1].")
        if self.teacher_regularization == "ema":
            self.sync_ref_model = True
            self.ref_model_mixup_alpha = float(self.teacher_update_rate)
            if self.ref_model_sync_steps is None:
                self.ref_model_sync_steps = 1
        elif self.ref_model_sync_steps is None:
            self.ref_model_sync_steps = 64
        if self.max_reprompt_len <= 0:
            raise ValueError("`max_reprompt_len` must be positive.")
        if self.diagnostics_warning_interval < 0:
            raise ValueError("`diagnostics_warning_interval` must be non-negative.")
        if self.diagnostics_flat_tolerance < 0:
            raise ValueError("`diagnostics_flat_tolerance` must be non-negative.")
        # GRPO normalizes max_length to the student prompt+completion length.
        # Keep the caller's teacher-context cap separately so feedback allocation
        # neither discards explicitly available space nor consumes the entire
        # default generation budget.
        teacher_max_length = self.max_length if self.max_length is not None else max_sequence_length
        super().__post_init__(
            max_sequence_length=max_sequence_length,
            quantization_block=quantization_block,
        )
        if self.steps_per_generation != 1 or self.num_iterations != 1:
            raise ValueError("SDPO requires steps_per_generation=1 and num_iterations=1 for fresh teacher feedback.")
        if self.ref_bypass_loop_core:
            raise ValueError("SDPO does not support ref_bypass_loop_core. Use a separate reference state.")
        if not self.full_logit_distillation or self.distillation_is_clip is not None:
            self._validate_sampling_policy()
        if self.max_completion_length is not None and self.max_completion_length <= 0:
            raise ValueError("SDPO requires a positive completion budget (`max_completion_length` > 0).")
        if self.max_prompt_length is None or self.max_feedback_length is None or self.max_completion_length is None:
            return
        if teacher_max_length is not None:
            self.max_length = teacher_max_length
        elif self.max_length <= self.max_prompt_length + self.max_feedback_length:
            # An inferred cap must not erase the entire generation budget (as
            # happens with the defaults). Otherwise retain the base derived cap
            # and its positive completion-budget trimming.
            self.max_length = self.max_prompt_length + self.max_completion_length + self.max_feedback_length
        # The teacher context is [prompt | feedback | completion] and all three
        # must fit within max_length. Rather than growing an explicit max_length
        # (which would break allocations), shrink max_completion_length so that
        # prompt + feedback + completion == max_length.
        teacher_total = self.max_prompt_length + self.max_feedback_length + self.max_completion_length
        if self.max_length is not None and teacher_total > self.max_length:
            remaining_completion_length = self.max_length - self.max_prompt_length - self.max_feedback_length
            if remaining_completion_length <= 0:
                raise ValueError(
                    "`max_length` must leave a positive completion budget after "
                    "`max_prompt_length` and `max_feedback_length`."
                )
            self.max_completion_length = remaining_completion_length
        self.generation_max_new_tokens = min(self.generation_max_new_tokens, self.max_completion_length)
        for mapping in (self.generation_extra_kwargs, self.generation_config_overrides):
            for key in ("max_new_tokens", "max_tokens"):
                if mapping and mapping.get(key) is not None and int(mapping[key]) > self.max_completion_length:
                    raise ValueError(f"SDPO {key} exceeds the available teacher completion budget.")

    def _validate_sampling_policy(self) -> None:
        """The sampled score estimator requires draws from the unmodified model distribution."""
        # An unset sampling option would inherit eSurge's 0.7/64/0.95 defaults.
        if self.generation_temperature is None:
            self.generation_temperature = 1.0
        if self.generation_top_k is None:
            self.generation_top_k = 0
        if self.generation_top_p is None:
            self.generation_top_p = 1.0
        neutral = {
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "min_tokens": 0,
            "bad_words": [],
            "logit_bias": {},
            "allowed_token_ids": None,
            "guided_decoding": None,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
            "do_sample": True,
        }
        for name, required in neutral.items():
            settings = (
                getattr(self, f"generation_{name}", None),
                (self.generation_extra_kwargs or {}).get(name),
                (self.generation_config_overrides or {}).get(name),
            )
            if any(value is not None and value != required for value in settings):
                raise ValueError(
                    f"Sampled SDPO requires {name}={required} to match the scored policy. "
                    "Use full_logit_distillation=True without importance clipping for other sampling settings."
                )

    __hash__ = hash_fn
