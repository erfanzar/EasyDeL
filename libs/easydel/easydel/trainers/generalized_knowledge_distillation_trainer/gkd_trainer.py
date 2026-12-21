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

"""Generalized Knowledge Distillation (GKD) trainer."""

from __future__ import annotations

import random
import typing as tp

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._distillation_base import DistillationTeacherMixin, resolve_distillation_ste
from .._shared import copy_frozen_policy, drop_optimizer_state
from ..async_rollout_mixin import AsyncRolloutMixin
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..supervised_fine_tuning_trainer import SFTTrainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ..utils import DataCollatorForCompletionOnlyLM
from ._fn import gkd_step
from .gkd_config import GKDConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

logger = get_logger(__name__)
_STALE_SEQUENCE_KEYS = (
    "token_type_ids",
    "segment_ids",
    "assistant_masks",
    "loss_mask",
    "loss_token_weights",
    "loss_group_ids",
    "dataset_ids",
    "mask_info",
)


@Registry.register("trainer", "gkd")
class GKDTrainer(AsyncRolloutMixin, DistillationTeacherMixin, SFTTrainer):
    """Trainer for Generalized Knowledge Distillation (GKD)."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    arguments: GKDConfig

    def __init__(
        self,
        arguments: GKDConfig,
        processing_class: ProcessingClassType,
        model: EasyDeLBaseModule | EasyDeLState | None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        formatting_func: tp.Callable | None = None,
        data_collator: DataCollatorForCompletionOnlyLM | None = None,
    ):
        if not isinstance(arguments, GKDConfig):
            raise TypeError(f"`arguments` must be a `GKDConfig`, received {type(arguments)}.")
        if model is None:
            raise ValueError("`model` must be provided for GKDTrainer.")
        if isinstance(model, str):
            reject_string_model_id(model, role="student model")

        self._disable_packing_if_requested(arguments)
        student_state = (
            model if isinstance(model, EasyDeLState) else model.to_state(trainable_selector=arguments.trainable_selector)
        )
        self.lmbda = None if arguments.lmbda is None else float(arguments.lmbda)
        self.seq_kd = bool(arguments.seq_kd)
        raw_seed = getattr(arguments, "seed", None)
        self._on_policy_rng = random.Random(0 if raw_seed is None else int(raw_seed))
        self._warned_missing_prompt = False

        teacher_model = self._resolve_teacher_model(teacher_model=teacher_model)
        self_distillation = teacher_model is None
        if self_distillation:
            teacher_state = student_state
        elif isinstance(teacher_model, EasyDeLState):
            teacher_state = teacher_model
        else:
            teacher_model.eval()
            teacher_state = teacher_model.to_state()
        if arguments.disable_dropout:
            student_state = disable_state_dropout(student_state)
            teacher_state = student_state if self_distillation else disable_state_dropout(teacher_state)

        self.teacher_state = drop_optimizer_state(teacher_state)
        if not self_distillation and self.teacher_state is not None:
            self.teacher_state = self._share_esurge_cache_scope_if_compatible(
                self.teacher_state, primary_state=student_state
            )

        super().__init__(
            arguments=arguments,
            processing_class=processing_class,
            model=student_state,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            formatting_func=formatting_func,
            data_collator=data_collator,
        )
        if self_distillation:
            self.teacher_state = copy_frozen_policy(self.model_state)
        else:
            self._sync_teacher_esurge_scope()

        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            raise ValueError("GKDTrainer requires a tokenizer with a defined `pad_token_id`.")

    @staticmethod
    def _disable_packing_if_requested(arguments: tp.Any) -> None:
        if getattr(arguments, "packing", False):
            logger.warning("GKDTrainer does not support `packing=True`; ignoring the flag.")
            arguments.packing = False
            if getattr(arguments, "eval_packing", None):
                arguments.eval_packing = False

    def _generation_overrides(self) -> dict[str, tp.Any]:
        return {
            "max_new_tokens": int(self.arguments.max_new_tokens),
            "temperature": float(self.arguments.temperature),
            "do_sample": True,
            "top_k": 0,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
            "num_return_sequences": 1,
        }

    @staticmethod
    def _resolve_teacher_model(
        *, teacher_model: EasyDeLBaseModule | EasyDeLState | None
    ) -> EasyDeLBaseModule | EasyDeLState | None:
        if isinstance(teacher_model, str):
            reject_string_model_id(teacher_model, role="teacher model")
        return teacher_model

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build JIT-compiled GKD training and evaluation step functions."""
        args = self.arguments
        ste = resolve_distillation_ste(args, resolve_straight_through_emulator)
        tail = (float(args.beta), float(args.temperature))
        out = self._compile_distillation_step_pair(
            gkd_step,
            train_static_args=(
                args.loss_config,
                self.scheduler,
                args.step_partition_spec,
                args.gradient_accumulation_steps,
                True,
                *tail,
                ste,
            ),
            eval_static_args=(args.loss_config, self.scheduler, args.step_partition_spec, 1, False, *tail, None),
            include_teacher_sharding=True,
            stamp_static_argnums=True,
            record_teacher_flops=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )
        self.sharded_training_step_function = out.sharded_training_step_function
        self.sharded_evaluation_step_function = out.sharded_evaluation_step_function
        return out

    def _apply_preprocess_transforms(self) -> None:
        self._disable_packing_if_requested(self.arguments)
        super()._apply_preprocess_transforms()

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        batch, info = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        info = dict(info)
        if not is_train:
            return batch, info
        batch_copy = dict(batch)
        generated, meta = (
            self._apply_generation(state, batch_copy, source="student")
            if self._should_use_student_sampling()
            else (None, {})
        )
        if generated is None and self.seq_kd:
            generated, meta = self._apply_generation(self.teacher_state, batch_copy, source="teacher")
        if generated is not None:
            batch_copy = generated
            info.update(meta)
        return batch_copy, info

    def _should_use_student_sampling(self) -> bool:
        if self.lmbda is None or self.lmbda <= 0:
            return False
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils

            local_draw = np.array(
                [1 if (jax.process_index() == 0 and self._on_policy_rng.random() <= self.lmbda) else 0],
                dtype=np.int32,
            )
            return bool(int(np.asarray(multihost_utils.broadcast_one_to_all(local_draw))[0]))
        return bool(self._on_policy_rng.random() <= self.lmbda)

    def _apply_generation(
        self, generator_state: EasyDeLState, batch: dict[str, jax.Array], *, source: str
    ) -> tuple[dict[str, jax.Array] | None, dict[str, float]]:
        prompts = self._extract_prompts(batch)
        if prompts is None:
            if source == "teacher":
                raise ValueError("Sequence-KD requires prompt fields, completion_mask, or prompt-masked labels.")
            if not self._warned_missing_prompt:
                logger.warning(
                    "Unable to derive prompts from batch; on-policy sampling disabled until prompts are available."
                )
                self._warned_missing_prompt = True
            return None, {}
        prompt_ids, prompt_mask, _ = prompts
        try:
            results = self.rollout(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                state=generator_state,
                apply_chat_template=False,
                config_overrides=self._generation_overrides(),
            )
            sequences = jax.block_until_ready(results.sequences)
        except Exception as exc:  # pragma: no cover
            if source == "teacher" or jax.process_count() > 1:
                raise RuntimeError(f"GKD {source} generation failed.") from exc
            logger.warning("Failed to generate %s continuations: %s", source, exc)
            return None, {}

        new_batch = self._build_batch_from_sequences(
            batch,
            sequences,
            prompt_seq_len=int(prompt_ids.shape[1]),
            prompt_mask=getattr(results, "prompt_mask", None),
            completion_mask=getattr(results, "completion_mask", None),
        )
        cm_np, am_np = (
            np.asarray(new_batch["completion_mask"], dtype=np.int32),
            np.asarray(new_batch["attention_mask"], dtype=np.int32),
        )
        return new_batch, {
            f"gkd_completion_length_{source}": float(np.mean(cm_np.sum(axis=-1))),
            f"gkd_prompt_length_{source}": float(np.mean(np.maximum(am_np - cm_np, 0).sum(axis=-1))),
        }

    def _extract_prompts(self, batch: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array, np.ndarray] | None:
        if "prompt_input_ids" in batch and "prompt_attention_mask" in batch:
            p_ids, p_mask = (
                jnp.asarray(batch["prompt_input_ids"]),
                jnp.asarray(batch["prompt_attention_mask"]).astype(jnp.int32),
            )
            return p_ids, p_mask, np.asarray(np.sum(np.asarray(p_mask), axis=-1), dtype=np.int32)

        input_ids = np.asarray(batch["input_ids"])
        attn = batch.get("attention_mask")
        valid = ((input_ids != self.pad_token_id) if attn is None else np.asarray(attn)).astype(bool)
        if batch.get("completion_mask") is not None:
            comp_bool = valid & np.asarray(batch["completion_mask"]).astype(bool)
        elif batch.get("assistant_masks") is not None:
            comp_bool = valid & np.asarray(batch["assistant_masks"]).astype(bool)
        elif batch.get("labels") is not None:
            comp_bool = valid & (np.asarray(batch["labels"]) != -100)
        else:
            return None

        bs, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        row_tokens = [
            input_ids[i, : int(ci[0])][valid[i, : int(ci[0])]]
            if (ci := np.flatnonzero(comp_bool[i])).size > 0
            else input_ids[i][valid[i]]
            for i in range(bs)
        ]
        if not row_tokens or max((int(t.size) for t in row_tokens), default=0) <= 0:
            return None

        max_length, max_new = (
            getattr(self.arguments, "max_length", None),
            int(getattr(self.arguments, "max_new_tokens", 0) or 0),
        )
        width = (
            (int(max_length) - max_new if int(max_length) > max_new else int(max_length))
            if (max_length and int(max_length) > 0)
            else seq_len
        )
        p_ids_np = np.full((bs, width), self.pad_token_id, dtype=input_ids.dtype)
        p_mask_np, p_lens = np.zeros((bs, width), dtype=np.int32), np.zeros((bs,), dtype=np.int32)
        fallback_tok = getattr(self.tokenizer, "eos_token_id", None) if hasattr(self, "tokenizer") else None
        if isinstance(fallback_tok, (list, tuple)):
            fallback_tok = fallback_tok[0] if fallback_tok else None
        fallback_id = int(fallback_tok) if fallback_tok is not None else int(self.pad_token_id)
        for i, tokens in enumerate(row_tokens):
            if tokens.size > 0:
                length = int(min(tokens.size, width))
                p_ids_np[i, -length:], p_mask_np[i, -length:], p_lens[i] = tokens[-length:], 1, length
            elif width > 0:
                p_ids_np[i, -1], p_mask_np[i, -1], p_lens[i] = fallback_id, 1, 1
        return jnp.asarray(p_ids_np), jnp.asarray(p_mask_np), p_lens

    def _build_batch_from_sequences(
        self,
        original_batch: dict[str, jax.Array],
        sequences: jax.Array,
        *,
        prompt_seq_len: int,
        prompt_mask: jax.Array | np.ndarray | None = None,
        completion_mask: jax.Array | np.ndarray | None = None,
    ) -> dict[str, jax.Array]:
        seq_np = np.asarray(jax.device_get(sequences))
        seq_len, max_len, cutoff = int(seq_np.shape[1]), self.arguments.max_length, max(int(prompt_seq_len), 0)
        pm_np = None if prompt_mask is None else (np.asarray(jax.device_get(prompt_mask)) != 0).astype(np.int32)
        cm_np = None if completion_mask is None else (np.asarray(jax.device_get(completion_mask)) != 0).astype(np.int32)

        if pm_np is not None and cm_np is not None and pm_np.shape[1] + cm_np.shape[1] == seq_len:
            attn_mask = np.concatenate([pm_np, cm_np], axis=1)
            comp_mask = np.concatenate([np.zeros_like(pm_np), cm_np], axis=1)
        else:
            attn_mask = (seq_np != self.pad_token_id).astype(np.int32)
            if pm_np is not None and pm_np.shape[1] <= seq_len:
                attn_mask[:, : pm_np.shape[1]] = pm_np
            comp_mask = np.zeros_like(attn_mask)
            if cm_np is not None and cutoff + cm_np.shape[1] <= seq_len:
                attn_mask[:, cutoff : cutoff + cm_np.shape[1]] = cm_np
                comp_mask[:, cutoff : cutoff + cm_np.shape[1]] = cm_np
            elif cutoff < seq_len:
                comp_mask[:, cutoff:] = 1
            comp_mask *= attn_mask

        if max_len is not None and seq_len > max_len:
            start = seq_len - max_len
            seq_np, attn_mask, comp_mask = seq_np[:, start:], attn_mask[:, start:], comp_mask[:, start:]

        labels = seq_np.astype(np.asarray(original_batch.get("labels", seq_np)).dtype, copy=True)
        labels[(attn_mask == 0) | (comp_mask == 0)] = -100
        new_batch = {k: v for k, v in original_batch.items() if k not in _STALE_SEQUENCE_KEYS}
        attn_dtype = np.asarray(original_batch.get("attention_mask", attn_mask)).dtype
        has_mesh = getattr(getattr(self, "model", None), "mesh", None) is not None
        gather = self._all_gather if (has_mesh and callable(getattr(self, "_all_gather", None))) else jnp.asarray
        new_batch.update(
            {
                "input_ids": gather(seq_np.astype(np.asarray(original_batch["input_ids"]).dtype, copy=False)),
                "attention_mask": gather(attn_mask.astype(attn_dtype, copy=False)),
                "completion_mask": gather(comp_mask.astype(attn_dtype, copy=False)),
                "labels": gather(labels),
            }
        )
        if "position_ids" in original_batch:
            pos = np.cumsum(attn_mask, axis=-1, dtype=np.int32) - 1
            new_batch["position_ids"] = gather(np.where(attn_mask > 0, pos, 0).astype(np.int32))
        return new_batch
