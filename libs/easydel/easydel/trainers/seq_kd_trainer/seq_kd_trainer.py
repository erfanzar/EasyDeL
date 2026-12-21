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

"""Sequence-level Knowledge Distillation (SeqKD) trainer."""

from __future__ import annotations

import typing as tp

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._distillation_base import (
    PromptDistillationMixin,
    prepare_student_and_teacher_states,
    resolve_tokenizer_pad_value,
    tokenize_with_padding_side,
)
from ..async_rollout_mixin import AsyncRolloutMixin
from ..metrics import _host_mean_float
from ..trainer import Trainer
from .seq_kd_config import SeqKDConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)


@Registry.register("trainer", "seq_kd")
class SeqKDTrainer(AsyncRolloutMixin, PromptDistillationMixin, Trainer):
    """Sequence-level Knowledge Distillation trainer over local or callable teachers."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    _step_takes_teacher_state: tp.ClassVar[bool] = False
    _preprocess_deepcopy_tokenizer: tp.ClassVar[bool] = True
    _preprocess_pass_tools: tp.ClassVar[bool] = True

    teacher_state: EasyDeLState | None
    teacher_fn: tp.Callable[[list[str]], list[str]] | None
    arguments: SeqKDConfig

    def __init__(
        self,
        arguments: SeqKDConfig,
        processing_class: ProcessingClassType,
        student_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_fn: tp.Callable[[list[str]], list[str]] | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
    ):
        self.padding_value = resolve_tokenizer_pad_value(processing_class, set_pad_to_eos=True)
        if not isinstance(arguments, SeqKDConfig):
            raise TypeError("passed argument must be a `SeqKDConfig`.")
        if teacher_model is None and teacher_fn is None:
            raise ValueError("Either `teacher_model` or `teacher_fn` must be provided.")

        self.arguments = arguments
        student_state, self.teacher_state = prepare_student_and_teacher_states(
            trainer=self,
            arguments=arguments,
            student_model=student_model,
            teacher_model=teacher_model,
            trainer_name="SeqKDTrainer",
            require_teacher=False,
        )
        self.teacher_fn = teacher_fn
        self.processing_class = processing_class

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=student_state,
            data_collator=None,
            processing_class=processing_class,
        )
        self._sync_teacher_esurge_scope()

    def _encode_teacher_fn_completions(self, completion_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Right-pad ``teacher_fn`` completion strings and append EOS when room permits."""
        completion_ids, completion_mask = tokenize_with_padding_side(
            self.processing_class,
            completion_texts,
            max_length=int(self.arguments.max_completion_length),
            padding_side="right",
            add_special_tokens=False,
        )
        raw_eos = getattr(self, "_eos_token_id", None)
        if raw_eos is None:
            tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
            raw_eos = getattr(tokenizer, "eos_token_id", None)
        if raw_eos is not None:
            if isinstance(raw_eos, (list, tuple)):
                eos_ids = [int(tok) for tok in raw_eos if tok is not None]
            elif isinstance(raw_eos, np.ndarray):
                eos_ids = [int(tok) for tok in raw_eos.reshape(-1).tolist()]
            else:
                eos_ids = [int(raw_eos)]
            if eos_ids:
                primary_eos, eos_set, seq_width = eos_ids[0], set(eos_ids), int(completion_ids.shape[1])
                for row_idx in range(int(completion_ids.shape[0])):
                    active_len = int(completion_mask[row_idx].sum())
                    already_has_eos = active_len > 0 and int(completion_ids[row_idx, active_len - 1]) in eos_set
                    if not already_has_eos and active_len < seq_width:
                        completion_ids[row_idx, active_len] = primary_eos
                        completion_mask[row_idx, active_len] = 1
        return completion_ids, completion_mask

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Generate completions from teacher and prepare a CE training batch."""
        batch = self._apply_user_data_collator(batch)
        batch = self._purify_batch(batch)

        with capture_time() as preprocessing_time_fn:
            prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
            generated_completions_text: list[str] | None = None

            if self.teacher_fn is not None:
                with capture_time() as generation_time_fn:
                    prompt_texts = self.processing_class.batch_decode(
                        np.asarray(jax.device_get(prompt_ids)), skip_special_tokens=True
                    )
                    gen_factor = max(
                        int(
                            getattr(self.arguments, "generation_num_return_sequences", None)
                            or getattr(self.arguments, "num_generations_per_prompt", 1)
                            or 1
                        ),
                        1,
                    )
                    expanded_prompt_texts = [p for p in prompt_texts for _ in range(gen_factor)]
                    if jax.process_count() > 1:
                        import pickle

                        from jax.experimental import multihost_utils

                        is_root = jax.process_index() == 0
                        payload_obj: dict[str, tp.Any] | None = None
                        if is_root:
                            try:
                                payload_obj = {"ok": True, "texts": list(self.teacher_fn(expanded_prompt_texts))}
                            except BaseException as exc:
                                payload_obj = {"ok": False, "type": type(exc).__name__, "message": str(exc)}
                        raw = pickle.dumps(payload_obj) if is_root else b""
                        n_bytes = int(
                            np.asarray(multihost_utils.broadcast_one_to_all(np.array([len(raw)], dtype=np.int64)))[0]
                        )
                        buf = np.frombuffer(raw, dtype=np.uint8) if is_root else np.zeros(n_bytes, dtype=np.uint8)
                        synced = pickle.loads(np.asarray(multihost_utils.broadcast_one_to_all(buf), dtype=np.uint8).tobytes())
                        if not synced["ok"]:
                            raise RuntimeError(
                                f"SeqKD teacher_fn failed on host 0 ({synced['type']}): {synced['message']}"
                            )
                        completion_texts = list(synced["texts"])
                    else:
                        completion_texts = list(self.teacher_fn(expanded_prompt_texts))
                    if len(completion_texts) != len(expanded_prompt_texts):
                        raise ValueError(
                            "`teacher_fn` must return exactly one completion per prompt. "
                            f"Expected {len(expanded_prompt_texts)} completions for "
                            f"{len(prompt_texts)} prompts with generation_factor={gen_factor}, "
                            f"but got {len(completion_texts)}."
                        )
                    completion_ids_np, completion_mask_np = self._encode_teacher_fn_completions(completion_texts)
                    generated_completions_text = completion_texts
                    from .._shared.rollout_consistency import match_array_sharding

                    completion_ids = match_array_sharding(prompt_ids, completion_ids_np)
                    completion_mask = match_array_sharding(prompt_mask, completion_mask_np)
                generation_time = generation_time_fn()
            else:
                with capture_time() as generation_time_fn:
                    results = self.rollout(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        state=self.teacher_state,
                        apply_chat_template=False,
                        shard_inputs=False,
                        all_gather=False,
                    )
                    prompt_ids, prompt_mask, completion_ids = (
                        results.prompt_ids,
                        results.prompt_mask,
                        results.completion_ids,
                    )
                    generated_completions_text = self._coerce_generation_texts(results.text)
                generation_time = generation_time_fn()

                completion_mask = self._make_attn_mask(completion_ids)
                if results.completion_mask is not None:
                    completion_mask = completion_mask * results.completion_mask.astype(completion_mask.dtype)

            generation_factor = max(completion_ids.shape[0] // max(prompt_mask.shape[0], 1), 1)
            expanded_prompt_ids = prompt_ids.repeat(generation_factor, 0) if generation_factor > 1 else prompt_ids
            expanded_prompt_mask = prompt_mask.repeat(generation_factor, 0) if generation_factor > 1 else prompt_mask
            input_ids_full = jnp.concatenate([expanded_prompt_ids, completion_ids], axis=1)
            attention_mask_full = jnp.concatenate([expanded_prompt_mask, completion_mask], axis=1)
            labels = jnp.concatenate(
                [
                    jnp.full_like(expanded_prompt_ids, -100),
                    jnp.where(completion_mask.astype(bool), completion_ids, -100),
                ],
                axis=1,
            )

            input_ids_full = self._all_gather(input_ids_full)
            attention_mask_full = self._all_gather(attention_mask_full)
            labels = self._all_gather(labels)

        preprocessing_time = preprocessing_time_fn()
        metrics_dict: dict[str, float | int | str] = {
            "completion_length": _host_mean_float(jnp.sum(completion_mask, -1)),
            "generation_time": generation_time,
            "preprocessing_time": preprocessing_time,
        }
        if is_train:
            self._log_training_generations_to_wandb(
                state=state,
                prompts=expanded_prompt_ids,
                prompt_mask=expanded_prompt_mask,
                completions=generated_completions_text,
                completion_ids=completion_ids,
                completion_mask=completion_mask,
                generation_time=generation_time,
                source="teacher",
            )
        return {"input_ids": input_ids_full, "attention_mask": attention_mask_full, "labels": labels}, metrics_dict
