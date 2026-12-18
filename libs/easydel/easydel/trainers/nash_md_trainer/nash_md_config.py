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
"""Configuration dataclass for the Nash-MD trainer.

Defines :class:`NashMDConfig`, which adds the mirror-descent step
size ``mixture_coef`` (reference-logit coefficient in the policy/reference
mixture), KL clipping, and judge/oracle handling to the GRPO base
config.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from easydel.utils import Registry
from easydel.utils.compiling_utils import hash_fn

from .._shared.preference_config_helpers import validate_online_pair_config
from ..group_relative_policy_optimization.grpo_config import GRPOConfig


@Registry.register("trainer-arguments", ["nash-md", "nash_md"])
@dataclass
class NashMDConfig(GRPOConfig):
    """Configuration for the :class:`~easydel.trainers.NashMDTrainer`.

    Nash-MD (Munos et al. 2024) frames RLHF as computing a Nash
    equilibrium between the policy and a frozen reference under a
    learned preference oracle. The trainer produces auxiliary
    completions from the *geometric mixture* of the policy and
    reference distributions. Following TRL's Nash-MD implementation,
    ``mixture_coef`` is the reference-logit coefficient:
    ``logits_mix = mixture_coef * logits_ref + (1 - mixture_coef) * logits_policy``,
    treats those mixture samples as the opposing player, and updates
    the policy via a mirror-descent style step regularised by the KL
    against the reference.

    Each update compares one fresh actor draw against the opponent.
    The score-function estimator requires unwarped sampling, so temperature
    and top-p must equal one and top-k filtering must be disabled.

    >>> cfg = NashMDConfig(beta=0.1, mixture_coef=0.5,
    ...                    missing_eos_penalty=0.0)

    Attributes:
        trainer_prefix: Default prefix used for checkpoints/logs
            (``"NashMD"``).
        beta: KL coefficient against the reference. Either a scalar
            (constant schedule) or a sequence consumed one entry per
            epoch (with the last entry reused thereafter). Default
            ``0.1``.
        mixture_coef: Geometric-mixture weight on the reference logits
            when sampling the opposing player. ``0`` recovers the
            policy, ``1`` recovers the reference. Either a scalar or
            an epoch-wise schedule. Default ``[0.5]``.
        missing_eos_penalty: Optional reward penalty subtracted from
            completions that do not emit an EOS token within
            ``max_completion_length``. Encourages early termination.
            ``None`` disables the penalty.
    """

    trainer_prefix: str | None = field(
        default="NashMD",
        metadata={"help": "default prefix name for trainer."},
    )

    beta: float | Sequence[float] = field(
        default=0.1,
        metadata={
            "help": "Scaling applied to the KL component. A single value keeps the coefficient fixed while a list "
            "allows epoch-wise scheduling following the TRL Nash-MD recipe."
        },
    )

    mixture_coef: float | Sequence[float] = field(
        default_factory=lambda: [0.5],
        metadata={
            "help": "Reference-logit mixture coefficient between the policy and reference models. Can be provided as a list to "
            "schedule the value across epochs."
        },
    )

    missing_eos_penalty: float | None = field(
        default=None,
        metadata={
            "help": "Penalty applied to the reward when a completion does not end with an EOS token. Set to `None` to "
            "disable the penalty."
        },
    )

    def __post_init__(
        self,
        max_sequence_length: int | None,
        quantization_block: int | None,
    ):
        """Forward to the GRPO base then unwrap singleton scalar schedules.

        ``mixture_coef`` and ``beta`` may be supplied as either scalars
        or single-element sequences; the latter is collapsed for
        backward compatibility.

        Args:
            max_sequence_length: Legacy alias for ``max_length``.
            quantization_block: Legacy alias for the quantization group
                size.
        """
        super().__post_init__(
            max_sequence_length=max_sequence_length,
            quantization_block=quantization_block,
        )
        from .._shared.esurge_generation import resolve_sampling

        validate_online_pair_config(self)
        # An unset eSurge top-k selects its own truncated default. Nash-MD's
        # score function requires unwarped draws from the scored policy.
        if self.generation_top_k is None:
            self.generation_top_k = 0
        sampling_overrides = dict(self.generation_config_overrides or {})
        sampling_overrides["num_return_sequences"] = 1
        sampling = resolve_sampling(self, sampling_overrides)
        hf_warper_neutral = {
            "typical_p": lambda v: v is None or float(v) == 1.0,
            "min_new_tokens": lambda v: v is None or int(v) == 0,
            "min_length": lambda v: v is None or int(v) == 0,
            "no_repeat_ngram_size": lambda v: v is None or int(v) == 0,
            "encoder_no_repeat_ngram_size": lambda v: v is None or int(v) == 0,
            "num_beams": lambda v: v is None or int(v) == 1,
            "diversity_penalty": lambda v: v is None or float(v) == 0.0,
            "epsilon_cutoff": lambda v: v is None or float(v) == 0.0,
            "eta_cutoff": lambda v: v is None or float(v) == 0.0,
            "penalty_alpha": lambda v: v is None or float(v) == 0.0,
            "suppress_tokens": lambda v: not v,
            "begin_suppress_tokens": lambda v: not v,
            "bad_words_ids": lambda v: not v,
        }
        has_hf_warper = any(
            not check(mapping[key])
            for mapping in (self.generation_extra_kwargs, self.generation_config_overrides)
            if isinstance(mapping, dict)
            for key, check in hf_warper_neutral.items()
            if key in mapping
        )
        if (
            sampling.temperature != 1.0
            or sampling.top_p != 1.0
            or sampling.top_k > 0
            or sampling.min_p != 0.0
            or sampling.repetition_penalty != 1.0
            or sampling.presence_penalty != 0.0
            or sampling.frequency_penalty != 0.0
            or sampling.min_tokens
            or sampling.logit_bias
            or sampling.allowed_token_ids
            or sampling.bad_words
            or sampling.guided_decoding is not None
            or has_hf_warper
        ):
            raise ValueError(
                "Nash-MD requires on-policy sampling with temperature=1, top_p=1, top_k=0, "
                "and no probability filters or penalties."
            )
        if isinstance(self.mixture_coef, Sequence) and len(self.mixture_coef) == 1:
            self.mixture_coef = self.mixture_coef[0]
        if isinstance(self.beta, Sequence) and len(self.beta) == 1:
            self.beta = self.beta[0]

    __hash__ = hash_fn
