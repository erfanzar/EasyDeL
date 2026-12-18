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

"""Configuration for Sparse (Gray-Box) Distillation.

Sparse distillation trains a student model using only the teacher's top-k
logprobs rather than full logit distributions.  This enables distillation
from API-based teachers that expose partial logprob information.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from easydel.utils import Registry
from easydel.utils.compiling_utils import hash_fn

from ..distillation_trainer.distillation_config import DistillationConfig


@Registry.register("trainer-arguments", "sparse_distillation")
@dataclass
class SparseDistillationConfig(DistillationConfig):
    """Configuration for sparse (gray-box) knowledge distillation.

    The teacher provides only its top-k logprobs for each token position.
    The student minimises a partial KL divergence between its own full
    distribution and the teacher's sparse top-k distribution.

    This is compatible with API-based teachers (e.g., OpenAI logprobs
    endpoint) that return a limited number of log-probabilities per token.

    Attributes:
        top_k_teacher: Number of top logprobs available from the teacher.
        max_prompt_length: Maximum number of tokens for prompts.
        max_completion_length: Maximum number of new tokens to generate.
        num_generations_per_prompt: How many completions to sample per prompt.
        temperature_sampling: Sampling temperature for generation.
        top_k: Top-k sampling parameter for generation.
        top_p: Top-p (nucleus) sampling parameter for generation.
        presence_penalty: Presence penalty for generation.
        frequency_penalty: Frequency penalty for generation.
        repetition_penalty: Repetition penalty for generation.
        skip_apply_chat_template: Whether to skip chat template application.
    """

    trainer_prefix: str | None = field(
        default="SparseDistillation",
        metadata={"help": "Prefix used for trainer logs, checkpoints, and wandb runs."},
    )
    alpha: float = field(
        default=1.0,
        metadata={
            "help": "Weight applied to the partial KL loss when hard labels are also provided "
            "(defaults to 1.0 for pure on-policy sparse distillation)."
        },
    )
    remove_unused_columns: bool | None = field(
        default=False,
        metadata={"help": "Whether to remove unused columns from the dataset."},
    )
    top_k_teacher: int = field(
        default=20,
        metadata={
            "help": "Number of top logprobs available from the teacher. "
            "Higher values give a more accurate approximation of the full "
            "KL divergence but require more bandwidth from the teacher API."
        },
    )
    max_prompt_length: int = field(
        default=512,
        metadata={"help": "Maximum number of tokens for prompts."},
    )
    max_completion_length: int = field(
        default=256,
        metadata={"help": "Maximum number of new tokens to generate per prompt."},
    )
    num_generations_per_prompt: int = field(
        default=1,
        metadata={"help": "How many completions to sample per prompt."},
    )
    temperature_sampling: float = field(
        default=0.7,
        metadata={
            "help": "Sampling temperature for generation. Separate from the "
            "distillation temperature which controls logit softening for KL loss."
        },
    )
    top_k: int | None = field(
        default=50,
        metadata={"help": "Top-k sampling parameter for generation. None disables top-k."},
    )
    top_p: float = field(
        default=0.95,
        metadata={"help": "Top-p (nucleus) sampling parameter for generation."},
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={"help": "Presence penalty applied during generation."},
    )
    frequency_penalty: float = field(
        default=0.0,
        metadata={"help": "Frequency penalty applied during generation."},
    )
    repetition_penalty: float = field(
        default=1.0,
        metadata={"help": "Repetition penalty applied during generation."},
    )
    skip_apply_chat_template: bool = field(
        default=False,
        metadata={"help": "Whether to skip chat template application on prompts."},
    )

    def __post_init__(
        self,
        max_sequence_length: int | None,
        quantization_block: int | None,
    ):
        """Validate top-k and prompt/completion length budgets.

        - Enforces ``top_k_teacher >= 1``.
        - Reconciles ``max_length`` with ``max_prompt_length`` /
          ``max_completion_length`` (deriving the completion budget when
          omitted, validating the sum otherwise).
        - Renormalizes ``max_length`` as the sum of the two parts.

        Args:
            max_sequence_length (int | None): Deprecated alias for
                ``max_length``; forwarded to the base class.
            quantization_block (int | None): Optional quantization block
                size forwarded to the base class.

        Raises:
            ValueError: If ``top_k_teacher`` is below 1, or if length
                budgets are inconsistent.
        """
        if self.top_k_teacher < 1:
            raise ValueError(f"`top_k_teacher` must be >= 1, got {self.top_k_teacher}.")

        self._handle_deprecated_max_sequence_length(max_sequence_length)
        default_prompt = type(self).__dataclass_fields__["max_prompt_length"].default
        default_completion = type(self).__dataclass_fields__["max_completion_length"].default
        if self.max_prompt_length is None:
            self.max_prompt_length = default_prompt
        if self.max_completion_length is None:
            self.max_completion_length = default_completion
        if self.max_length is not None:
            if self.max_length < self.max_prompt_length:
                raise ValueError(
                    f"`max_length` ({self.max_length}) must be >= `max_prompt_length` ({self.max_prompt_length})."
                )
            max_allowed_completion = self.max_length - self.max_prompt_length
            if self.max_completion_length == default_completion:
                self.max_completion_length = max_allowed_completion
            elif self.max_completion_length > max_allowed_completion:
                raise ValueError(
                    "`max_prompt_length + max_completion_length` "
                    f"({self.max_prompt_length} + {self.max_completion_length}) must be <= `max_length` "
                    f"({self.max_length})."
                )

        self.max_length = self.max_prompt_length + self.max_completion_length

        sparse_fields = {
            "max_prompt_length": self.max_prompt_length,
            "max_completion_length": self.max_completion_length,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }
        # Preserve user sampling defaults before offline DistillationConfig validation neutralizes them.
        if self.generation_top_p is None:
            self.generation_top_p = self.top_p
        if self.generation_top_k is None:
            self.generation_top_k = 0 if self.top_k is None else self.top_k
        self.max_prompt_length = None  # type: ignore[assignment]
        self.max_completion_length = None  # type: ignore[assignment]
        self.top_p = 1.0
        self.top_k = 0
        try:
            super().__post_init__(
                max_sequence_length=None,
                quantization_block=quantization_block,
            )
        finally:
            self.max_prompt_length = sparse_fields["max_prompt_length"]
            self.max_completion_length = sparse_fields["max_completion_length"]
            self.top_p = sparse_fields["top_p"]
            self.top_k = sparse_fields["top_k"]
        self._validate_rollout_distillation(allow_divergence_selectors=False)

    __hash__ = hash_fn
