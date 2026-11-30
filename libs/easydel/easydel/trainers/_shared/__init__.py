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

"""Cross-trainer helpers shared by preference / RLHF trainers.

Exposes the small set of utilities that DPO, CPO, KTO, ORPO, and BCO
all need but cannot tidily inherit because their config dataclasses
have their own MRO constraints:

* :func:`normalize_logprob_vocab_chunk_size` -- coerces the
  ``logprob_vocab_chunk_size`` config field to a positive int or
  ``None``, used by every preference config's ``__post_init__``.
* :func:`apply_paired_truncation` -- truncates parallel sequence
  tensors (``input_ids`` / ``attention_mask`` / ``loss_mask``) along
  axis 1 with a configurable keep-end / keep-start mode.
* :func:`gather_multimodal_kwargs` -- collects optional vision-tower
  inputs (``pixel_values``, ``pixel_attention_mask``, ``image_sizes``)
  and the MoE auxiliary-loss flag from a batch dict.
* :class:`OwnedPolicySnapshot` -- a params-only policy copy with an
  explicit release, used by asynchronous RL trainers whose rollouts
  cannot read the donated live training state.
* :func:`polyak_update_reference_graphstate` -- the ``sync_ref_model``
  reference refresh shared by GRPO, XPO, DPO, and SDPO.
* :func:`drop_optimizer_state` / :func:`copy_frozen_policy` -- keep frozen
  teacher/reference/target states parameters-only.
"""

from ..model_loading import zero_reward_func
from .continuous_rollout import (
    ContinuousRolloutSession,
    ContinuousTurnOutput,
    deserialize_request_outputs,
    is_gateway_environment,
    run_continuous_prompt_rollout,
    run_coordinated_esurge_session,
    run_heterogeneous_lockstep_partition,
    serialize_request_outputs,
)
from .environment import AgenticEnvironment, ResetResult, StepResult, ToolEnvWrapper, create_tool_call_parser
from .policy_losses import clipped_ppo_policy_loss, direct_importance_sampling_mask, sao_policy_loss
from .policy_snapshot import (
    OwnedPolicySnapshot,
    copy_frozen_policy,
    drop_optimizer_state,
    polyak_update_reference_graphstate,
)
from .preference_config_helpers import normalize_logprob_vocab_chunk_size
from .preference_forward_helpers import (
    apply_paired_truncation,
    gather_multimodal_kwargs,
)
from .preference_inputs import concatenated_inputs
from .sequence_bucketing import (
    bucket_right_padded_batch,
    normalize_sequence_length_buckets,
    resolve_dynamic_sequence_length,
    resolve_dynamic_sequence_widths,
    sync_max_int_across_hosts,
)
from .tools import function_to_json, make_tool

__all__ = [
    "AgenticEnvironment",
    "ContinuousRolloutSession",
    "ContinuousTurnOutput",
    "OwnedPolicySnapshot",
    "ResetResult",
    "StepResult",
    "ToolEnvWrapper",
    "apply_paired_truncation",
    "bucket_right_padded_batch",
    "clipped_ppo_policy_loss",
    "concatenated_inputs",
    "copy_frozen_policy",
    "create_tool_call_parser",
    "deserialize_request_outputs",
    "direct_importance_sampling_mask",
    "drop_optimizer_state",
    "function_to_json",
    "gather_multimodal_kwargs",
    "is_gateway_environment",
    "make_tool",
    "normalize_logprob_vocab_chunk_size",
    "normalize_sequence_length_buckets",
    "polyak_update_reference_graphstate",
    "resolve_dynamic_sequence_length",
    "resolve_dynamic_sequence_widths",
    "run_continuous_prompt_rollout",
    "run_coordinated_esurge_session",
    "run_heterogeneous_lockstep_partition",
    "sao_policy_loss",
    "serialize_request_outputs",
    "sync_max_int_across_hosts",
    "zero_reward_func",
]
