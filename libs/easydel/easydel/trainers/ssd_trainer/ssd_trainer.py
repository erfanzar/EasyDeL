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
"""SSD eSurge self-distillation trainer."""

from __future__ import annotations

import typing as tp

import jax
import numpy as np
from jax import numpy as jnp

from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._distillation_base import DistillationTeacherMixin, mask_truncated_completion_rows, resolve_distillation_ste
from ..base_trainer import TrainerConfigureFunctionOutput
from ..group_relative_policy_optimization import GRPOTrainer
from ..metrics import _host_mean_float, _host_scalar_float
from ..model_loading import zero_reward_func
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ._fn import ssd_step
from .ssd_config import SSDConfig


@Registry.register("trainer", "ssd")
class SSDTrainer(DistillationTeacherMixin, GRPOTrainer):
    """Simple self-distillation through eSurge generation and JAX CE loss."""

    _step_takes_teacher_state: tp.ClassVar[bool] = False
    arguments: SSDConfig

    def __init__(
        self,
        arguments: SSDConfig,
        model: object,
        train_dataset: object | None = None,
        eval_dataset: object | dict[str, object] | None = None,
        processing_class: object | None = None,
        data_tokenize_fn: tp.Callable[..., object] | None = None,
    ) -> None:
        if not isinstance(arguments, SSDConfig):
            raise TypeError(f"arguments must be SSDConfig, got {type(arguments)}")
        self.teacher_state = None
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=zero_reward_func,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=None,
            data_tokenize_fn=data_tokenize_fn,
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile SSD train/eval steps and return trainer runtime functions."""
        args = self.arguments
        ste = resolve_distillation_ste(args, resolve_straight_through_emulator)
        return self._compile_distillation_step_pair(
            ssd_step,
            train_static_args=(
                args.loss_config,
                self.scheduler,
                args.step_partition_spec,
                args.gradient_accumulation_steps,
                True,
                args.logprob_vocab_chunk_size,
                ste,
            ),
            eval_static_args=(
                args.loss_config,
                self.scheduler,
                args.step_partition_spec,
                1,
                False,
                args.logprob_vocab_chunk_size,
                ste,
            ),
            include_teacher_sharding=False,
            stamp_static_argnums=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )

    @staticmethod
    def _ssd_keep_completion_text(text: str) -> bool:
        stripped = text.strip()
        return bool(stripped) and (stripped.count("\n") > 0 or len(stripped) >= 10)

    def _filter_ssd_completion_mask(
        self, completion_ids: jax.Array, completion_mask: jax.Array, texts: list[str]
    ) -> jax.Array:
        del completion_ids
        if not getattr(self.arguments, "filter_empty", True):
            return completion_mask
        keep = np.asarray([self._ssd_keep_completion_text(t) for t in texts], dtype=np.int32)
        if keep.shape[0] != int(completion_mask.shape[0]):
            return completion_mask
        from .._shared.rollout_consistency import match_array_sharding

        keep_arr = match_array_sharding(completion_mask, keep, dtype=completion_mask.dtype)
        return completion_mask * keep_arr[:, None]

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Generate SSD completions and convert them into a CE model batch."""
        if is_train and (cached := self._take_buffered_grpo_batch()) is not None:
            return cached
        batch = self._purify_batch(self._apply_user_data_collator(batch))
        with capture_time() as prep_t:
            with capture_time() as gen_t:
                results = self.rollout(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    state=state,
                    apply_chat_template=False,
                    shard_inputs=False,
                    all_gather=False,
                )
            generation_time = gen_t()
            prompt_ids, prompt_mask, completion_ids = results.prompt_ids, results.prompt_mask, results.completion_ids
            completion_mask = self._make_attn_mask(completion_ids)
            if results.completion_mask is not None:
                completion_mask = completion_mask * results.completion_mask.astype(completion_mask.dtype)
            if getattr(self.arguments, "mask_truncated_completions", False):
                completion_mask = mask_truncated_completion_rows(
                    completion_ids, completion_mask, self._eos_token_id, getattr(results, "finish_reason", None)
                )
            texts = self._coerce_generation_texts(results.text, fallback=results.raw_text) or self._decode_prompt_batch(
                self.processing_class,
                np.asarray(jax.device_get(completion_ids), dtype=np.int64),
                skip_special_tokens=True,
                pad_token_id=self._pad_token_id,
                pop_pad_tokens=True,
                attention_mask=np.asarray(jax.device_get(completion_mask), dtype=np.int32),
            )
            completion_mask = self._filter_ssd_completion_mask(completion_ids, completion_mask, texts)
            prompt_ids, prompt_mask = self._all_gather(prompt_ids), self._all_gather(prompt_mask)
            completion_ids, completion_mask = self._all_gather(completion_ids), self._all_gather(completion_mask)

        lengths = jnp.sum(completion_mask, axis=-1)
        metrics_dict: dict[str, float | int | str] = {
            "generation_time": generation_time,
            "preprocessing_time": prep_t(),
            "completions/mean_length": _host_mean_float(lengths),
            "completions/min_length": _host_scalar_float(jnp.min(lengths)),
            "completions/max_length": _host_scalar_float(jnp.max(lengths)),
            "ssd/active_sample_ratio": _host_mean_float((lengths > 0).astype(jnp.float32)),
        }
        model_batch = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "num_items_in_batch": jnp.sum(completion_mask),
        }
        return self._store_buffered_grpo_batch(model_batch, metrics_dict) if is_train else (model_batch, metrics_dict)
