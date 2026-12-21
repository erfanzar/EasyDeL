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
"""Online DPO trainer built over eSurge completions and EasyDeL's DPO loss."""

from __future__ import annotations

import collections.abc
import typing as tp
from itertools import chain

import jax
import numpy as np
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._preference_base import OnlinePreferenceMixin
from .._shared import drop_optimizer_state
from .._shared.preference_forward_helpers import preference_rewards, require_scored_pairs
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_reward_rows, match_array_sharding
from ..async_rollout_mixin import AsyncRolloutMixin
from ..direct_preference_optimization_trainer import DPOTrainer
from ..metrics import _host_mean_float, _host_scalar_float
from ..reward_protocol import (
    align_reward_sidechannels,
    normalize_reward_state,
    render_reward_texts,
    resolve_reward_weights,
    reward_model_forward,
)
from ..trainer import Trainer
from .online_dpo_config import OnlineDPOConfig


@Registry.register("trainer", "online_dpo")
class OnlineDPOTrainer(AsyncRolloutMixin, OnlinePreferenceMixin, DPOTrainer):
    """Online DPO trainer using eSurge generation and EasyDeL's JAX DPO loss."""

    arguments: OnlineDPOConfig

    def __init__(
        self,
        arguments: OnlineDPOConfig,
        model: EasyDeLBaseModule | EasyDeLState,
        reward_funcs: object | list[object],
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: object | None = None,
        eval_dataset: object | dict[str, object] | None = None,
        processing_class: object | None = None,
        reward_processing_classes: object | list[object] | None = None,
        data_collator: tp.Callable[..., object] | None = None,
    ) -> None:
        """Initialize online DPO reward routing and the inherited DPO trainer."""
        if not isinstance(arguments, OnlineDPOConfig):
            raise TypeError(f"arguments must be OnlineDPOConfig, got {type(arguments)}")
        reward_func_list = (
            list(reward_funcs)
            if isinstance(reward_funcs, collections.abc.Sequence) and not isinstance(reward_funcs, (str, bytes))
            else [reward_funcs]
        )
        if not reward_func_list:
            raise ValueError("`reward_funcs` must contain at least one callable or EasyDeL reward state.")
        if any(isinstance(rf, str) for rf in reward_func_list):
            raise ValueError(
                "EasyDeL OnlineDPO does not accept reward model ids. "
                "Pass an initialized EasyDeL reward state or a Python reward function."
            )
        reward_proc_list = (
            [None] * len(reward_func_list)
            if reward_processing_classes is None
            else (
                list(reward_processing_classes)
                if isinstance(reward_processing_classes, (list, tuple))
                else [reward_processing_classes]
            )
        )
        if len(reward_proc_list) != len(reward_func_list):
            raise ValueError("The number of reward processing classes must match the number of reward functions.")
        if arguments.reward_weights is not None and len(arguments.reward_weights) != len(reward_func_list):
            raise ValueError("`reward_weights` must match the number of reward functions.")

        for idx, rf in enumerate(reward_func_list):
            if isinstance(rf, EasyDeLBaseModule):
                rf = rf.to_state(trainable_selector=arguments.trainable_selector)
            if isinstance(rf, EasyDeLState):
                rf = normalize_reward_state(drop_optimizer_state(rf), forward=self._reward_model_forward)
            reward_func_list[idx] = rf

        self.reward_funcs = reward_func_list
        self.reward_processing_classes = reward_proc_list
        self.reward_func_names = [getattr(f, "__name__", None) or type(f).__name__ for f in reward_func_list]
        self.reward_weights = jnp.asarray(
            resolve_reward_weights(reward_func_list, arguments.reward_weights), dtype=jnp.float32
        )
        self._custom_data_collator = data_collator
        super().__init__(
            arguments=arguments,
            model=model,
            reference_model=reference_model,
            processing_class=processing_class,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )

    @staticmethod
    def _reward_model_forward(graphdef, graphstate, graphother, batch):
        return reward_model_forward(graphdef, graphstate, graphother, batch)

    @staticmethod
    def _online_prompt_collator(examples: list[dict[str, object]] | dict[str, object]) -> dict[str, object]:
        if isinstance(examples, dict):
            return dict(examples)
        if not examples:
            return {}
        return {key: [ex.get(key) for ex in examples] for key in set().union(*(ex.keys() for ex in examples))}

    def _resolve_online_collator(self) -> tp.Callable:
        custom = getattr(self, "_custom_data_collator", None)
        return custom if custom is not None else self._online_prompt_collator

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        return self._resolve_online_collator()

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        del max_sequence_length, truncation_mode
        return self._resolve_online_collator()

    def _build_source_from_dataset(self, dataset: object | None):
        return self._to_sharded_source(dataset)

    def _get_preprocess_transform(self) -> None:
        return None

    def configure_dataloaders(self):
        return Trainer.configure_dataloaders(self)

    def _online_generation_overrides(self) -> dict[str, object]:
        args = self.arguments
        overrides = {
            "num_return_sequences": 2,
            "max_new_tokens": args.generation_max_new_tokens,
            "temperature": args.generation_temperature,
            "top_p": args.generation_top_p,
            "top_k": args.generation_top_k,
            "repetition_penalty": args.generation_repetition_penalty,
        }
        return {k: v for k, v in overrides.items() if v is not None}

    @staticmethod
    def _make_online_dpo_labels(
        prompt_mask: jax.Array, completion_ids: jax.Array, completion_mask: jax.Array, *, label_pad_token_id: int
    ) -> jax.Array:
        prompt_labels = jnp.full(prompt_mask.shape, label_pad_token_id, dtype=completion_ids.dtype)
        return jnp.concatenate(
            [prompt_labels, jnp.where(completion_mask.astype(bool), completion_ids, label_pad_token_id)], axis=-1
        )

    def _score_online_dpo_rewards(
        self, *, prompts: list[object], completions: list[object], completion_ids: jax.Array, batch: dict[str, object]
    ) -> jax.Array:
        source_prompts = batch.get("prompt", batch.get("input_ids"))
        prompt_count = len(source_prompts) if source_prompts is not None else max(len(completions) // 2, 1)
        batch = align_reward_sidechannels(batch, prompt_count=prompt_count, completion_count=len(completions))
        sidechannels = {
            k: v
            for k, v in batch.items()
            if k not in {"prompt", "input_ids", "attention_mask", "prompt_input_ids", "prompt_attention_mask"}
        }
        reward_rows = []
        for rf, r_proc in zip(self.reward_funcs, self.reward_processing_classes, strict=False):
            if isinstance(rf, EasyDeLState):
                if r_proc is None:
                    raise ValueError("EasyDeLState reward functions require a matching reward processing class.")
                inputs = dict(
                    r_proc(
                        render_reward_texts(prompts, completions, r_proc, tools=self._reward_chat_template_tools()),
                        return_tensors="np",
                        padding="max_length",
                        padding_side="right",
                        add_special_tokens=False,
                        truncation=True,
                        return_attention_mask=True,
                        max_length=self.arguments.max_length,
                    )
                )
                vals = reward_scores(rf.apply_fn(rf.graphdef, rf.graphstate, rf.graphother, inputs).logits)
            else:
                vals = rf(
                    **self._build_reward_call_kwargs(
                        rf,
                        prompts=prompts,
                        completions=completions,
                        completion_ids=np.asarray(jax.device_get(completion_ids)).tolist(),
                        max_length=self.arguments.max_length,
                        batch=batch,
                        **sidechannels,
                    )
                )
            reward_rows.append(
                match_array_sharding(completion_ids, [np.nan if v is None else v for v in vals], dtype=np.float32)
            )
        check_reward_rows(self, *reward_rows)
        return preference_rewards(reward_rows, self.reward_weights)

    def _build_online_dpo_batch(
        self,
        *,
        prompt_ids: jax.Array,
        prompt_mask: jax.Array,
        completion_ids: jax.Array,
        completion_mask: jax.Array,
        rewards: jax.Array,
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        prompt_count = int(prompt_ids.shape[0])
        gen_factor = int(completion_ids.shape[0]) // max(prompt_count, 1)
        if gen_factor < 2:
            raise RuntimeError("OnlineDPO requires at least two generated completions per prompt.")
        eos_token_id = getattr(self, "_eos_token_id", None)
        eos_tokens = (
            None
            if eos_token_id is None
            else match_array_sharding(completion_ids, np.asarray(eos_token_id).reshape(-1))
        )
        adjusted = self._apply_missing_eos_penalty(
            rewards,
            completion_ids,
            completion_mask,
            None if eos_tokens is None or eos_tokens.size == 0 else np.asarray(jax.device_get(eos_tokens)).tolist(),
            self.arguments.missing_eos_penalty,
        )
        first_idx = match_array_sharding(completion_ids, np.arange(prompt_count, dtype=np.int32) * gen_factor)
        second_idx = first_idx + 1
        first_r, second_r = adjusted[first_idx], adjusted[second_idx]
        require_scored_pairs(first_r, second_r)
        is_tie = jnp.isclose(first_r, second_r, rtol=0.0, atol=1e-8)
        choose_first = first_r >= second_r
        chosen_idx, rejected_idx = (
            jnp.where(choose_first, first_idx, second_idx),
            jnp.where(choose_first, second_idx, first_idx),
        )
        c_ids, r_ids = completion_ids[chosen_idx], completion_ids[rejected_idx]
        c_mask, r_mask = completion_mask[chosen_idx], completion_mask[rejected_idx]
        pair_active = (~is_tie).astype(c_mask.dtype)[:, None]
        c_loss_mask, r_loss_mask = c_mask * pair_active, r_mask * pair_active
        if eos_tokens is not None and eos_tokens.size > 0:
            c_eos = jnp.any(jnp.isin(c_ids, eos_tokens) & c_mask.astype(bool), axis=-1)
            r_eos = jnp.any(jnp.isin(r_ids, eos_tokens) & r_mask.astype(bool), axis=-1)
        else:
            c_eos = r_eos = jnp.zeros((prompt_count,), dtype=jnp.bool_)

        lpad = self.arguments.label_pad_token_id
        out_batch: dict[str, jax.Array] = {
            "prompt_input_ids": prompt_ids,
            "prompt_attention_mask": prompt_mask,
            "chosen_input_ids": c_ids,
            "chosen_attention_mask": c_mask,
            "chosen_loss_mask": c_loss_mask,
            "chosen_labels": jnp.where(c_mask.astype(bool), c_ids, lpad),
            "rejected_input_ids": r_ids,
            "rejected_attention_mask": r_mask,
            "rejected_loss_mask": r_loss_mask,
            "rejected_labels": jnp.where(r_mask.astype(bool), r_ids, lpad),
        }
        has_mesh = getattr(getattr(self, "model", None), "mesh", None) is not None
        if has_mesh and callable(getattr(self, "_all_gather", None)):
            out_batch = {k: self._all_gather(v) for k, v in out_batch.items()}
        return out_batch, {
            "online_dpo/reward_margin": _host_scalar_float(jnp.nanmean(adjusted[chosen_idx] - adjusted[rejected_idx])),
            "online_dpo/chosen_reward": _host_scalar_float(jnp.nanmean(adjusted[chosen_idx])),
            "online_dpo/rejected_reward": _host_scalar_float(jnp.nanmean(adjusted[rejected_idx])),
            "online_dpo/chosen_contains_eos": _host_mean_float(c_eos.astype(jnp.float32)),
            "online_dpo/rejected_contains_eos": _host_mean_float(r_eos.astype(jnp.float32)),
            "online_dpo/tie_rate": _host_mean_float(is_tie.astype(jnp.float32)),
        }

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, object], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Generate, score, and collate online DPO pairs for one raw prompt batch."""
        batch = self._apply_user_data_collator(batch)
        if "chosen_input_ids" in batch and "rejected_input_ids" in batch:
            return super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)

        prompts, input_ids, attention_mask = batch.get("prompt"), batch.get("input_ids"), batch.get("attention_mask")
        if prompts is None and input_ids is None:
            raise ValueError("OnlineDPO batches must contain `prompt` text or pretokenized `input_ids`.")

        with capture_time() as gen_time_fn:
            results = self.rollout(
                input_ids=None if input_ids is None else jnp.asarray(input_ids),
                attention_mask=None if attention_mask is None else jnp.asarray(attention_mask),
                prompts=prompts,
                state=state,
                apply_chat_template=False,
                shard_inputs=False,
                all_gather=False,
                config_overrides=self._online_generation_overrides(),
            )
        comp_ids, comp_mask = results.completion_ids, results.completion_mask
        prompt_ids, prompt_mask = results.prompt_ids, results.prompt_mask

        comp_texts = self._coerce_generation_texts(results.text, fallback=results.raw_text) or self._decode_prompt_batch(
            self.processing_class,
            np.asarray(jax.device_get(comp_ids), dtype=np.int64),
            True,
            self._pad_token_id,
            True,
            np.asarray(jax.device_get(comp_mask), dtype=np.int32),
        )
        prompt_records = list(results.completion_prompts or [])
        if len(prompt_records) != int(comp_ids.shape[0]):
            base_prompts = (
                prompts
                if prompts is not None
                else self._decode_prompt_batch(
                    self.processing_class,
                    np.asarray(jax.device_get(prompt_ids), dtype=np.int64),
                    True,
                    self._pad_token_id,
                    True,
                    np.asarray(jax.device_get(prompt_mask), dtype=np.int32),
                )
            )
            prompt_list = list(base_prompts) if isinstance(base_prompts, list) else [base_prompts]
            gen_factor = int(comp_ids.shape[0]) // max(len(prompt_list), 1)
            prompt_records = list(chain.from_iterable([p] * gen_factor for p in prompt_list))

        with capture_time() as rew_time_fn:
            rewards = self._score_online_dpo_rewards(
                prompts=prompt_records, completions=comp_texts, completion_ids=comp_ids, batch=batch
            )
        dpo_batch, metrics = self._build_online_dpo_batch(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=comp_ids,
            completion_mask=comp_mask,
            rewards=rewards,
        )
        metrics["online_dpo/generation_time"] = gen_time_fn()
        metrics["online_dpo/rewarding_time"] = rew_time_fn()
        return dpo_batch, metrics
