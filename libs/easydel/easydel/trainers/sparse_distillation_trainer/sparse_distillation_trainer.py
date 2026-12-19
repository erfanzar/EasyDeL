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

"""Sparse (gray-box) knowledge distillation trainer."""

from __future__ import annotations

import contextlib
import typing as tp
from functools import partial

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from jax import numpy as jnp
from spectrax import with_sharding_constraint

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time

from .._distillation_base import (
    PromptDistillationMixin,
    build_rollout_completion_batch,
    prepare_distillation_call_kwargs,
    prepare_student_and_teacher_states,
    resolve_distillation_ste,
    resolve_tokenizer_pad_value,
)
from ..metrics import _host_mean_float
from ..trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator, stop_gradient_tree
from ._fn import sparse_distillation_step
from .sparse_distillation_config import SparseDistillationConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

SparseTeacherFn = tp.Callable[[jax.Array, jax.Array, list[str]], tuple[jax.Array, jax.Array]]
logger = get_logger(__name__)


@Registry.register("trainer", "sparse_distillation")
class SparseDistillationTrainer(PromptDistillationMixin, Trainer):
    """Sparse (gray-box) knowledge distillation trainer over local or callable top-k teachers."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    _step_takes_teacher_state: tp.ClassVar[bool] = False

    teacher_state: EasyDeLState | None
    teacher_fn: SparseTeacherFn | None
    arguments: SparseDistillationConfig

    def __init__(
        self,
        arguments: SparseDistillationConfig,
        processing_class: ProcessingClassType,
        student_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_fn: SparseTeacherFn | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
    ):
        self.padding_value = resolve_tokenizer_pad_value(processing_class, set_pad_to_eos=True)
        if not isinstance(arguments, SparseDistillationConfig):
            raise TypeError("passed argument must be a `SparseDistillationConfig`.")
        if teacher_model is None and teacher_fn is None:
            raise ValueError("Either `teacher_model` or `teacher_fn` must be provided.")

        self.arguments = arguments
        student_state, self.teacher_state = prepare_student_and_teacher_states(
            trainer=self,
            arguments=arguments,
            student_model=student_model,
            teacher_model=teacher_model,
            trainer_name="SparseDistillationTrainer",
            require_teacher=False,
        )
        self._eval_teacher_graphdef = None
        self.teacher_fn, self.processing_class = teacher_fn, processing_class
        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=student_state,
            data_collator=None,
            processing_class=processing_class,
        )
        self._sync_teacher_esurge_scope()

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile sparse-distillation steps and optional local top-k teacher scorer."""
        args = self.arguments
        ste = resolve_distillation_ste(args, resolve_straight_through_emulator)
        out = self._compile_distillation_step_pair(
            sparse_distillation_step,
            train_static_args=(
                args.loss_config,
                self.scheduler,
                args.step_partition_spec,
                args.gradient_accumulation_steps,
                True,
                args.temperature,
                args.alpha,
                ste,
            ),
            eval_static_args=(
                args.loss_config,
                self.scheduler,
                args.step_partition_spec,
                1,
                False,
                args.temperature,
                args.alpha,
                None,
            ),
            include_teacher_sharding=False,
            record_teacher_flops=True,
            compile_fn=compile_trainer_step,
            replicated_sharding_fn=replicated_named_sharding,
        )
        self._compute_teacher_topk_train = self._compute_teacher_topk_eval = None
        if self.teacher_state is not None:
            top_k, t_mesh = int(args.top_k_teacher), self.teacher_state.model.mesh
            t_empty = replicated_named_sharding(t_mesh)

            def _score_topk(
                graphtree: spx.State,
                graphother: spx.State,
                input_ids: jax.Array,
                attention_mask: jax.Array,
                graphdef: spx.GraphDef,
            ):
                tm = spx.bind(graphdef, graphtree.merge(stop_gradient_tree(graphother), copy=False))
                with tm.mesh:
                    ids = with_sharding_constraint(input_ids, args.step_partition_spec, mesh=tm.mesh, ignore_mpmd=True)
                    msk = with_sharding_constraint(
                        attention_mask, args.step_partition_spec, mesh=tm.mesh, ignore_mpmd=True
                    )
                    lps = jax.nn.log_softmax(
                        tm(
                            **prepare_distillation_call_kwargs(tm, {"input_ids": ids, "attention_mask": msk})
                        ).logits.astype(jnp.float32),
                        axis=-1,
                    )
                    vals, idx = jax.lax.top_k(lps, top_k)
                    return idx, vals

            in_sh = (self.teacher_state.shardings.graphstate, self.teacher_state.shardings.graphother, t_empty, t_empty)

            def _compile_topk(gd):
                return compile_trainer_step(
                    partial(_score_topk, graphdef=gd),
                    mesh=t_mesh,
                    static_argnames=("graphdef",),
                    in_shardings=in_sh,
                    out_shardings=(t_empty, t_empty),
                )

            self._compute_teacher_topk_train = _compile_topk(self.teacher_state.graphdef)
            eval_gd = getattr(self, "_eval_teacher_graphdef", None)
            self._compute_teacher_topk_eval = (
                _compile_topk(eval_gd) if eval_gd is not None else self._compute_teacher_topk_train
            )
        return out

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, tp.Any], is_train: bool
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        """Generate completions and score with teacher to obtain top-k logprobs."""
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
            exp_pids, exp_pmask, comp_mask, ids_full, attn_full, loss_mask = build_rollout_completion_batch(
                self,
                prompt_ids=results.prompt_ids,
                prompt_mask=results.prompt_mask,
                completion_ids=results.completion_ids,
                rollout_completion_mask=results.completion_mask,
            )
            with capture_time() as score_t:
                if self.teacher_fn is not None:
                    p_texts = self.processing_class.batch_decode(
                        np.asarray(jax.device_get(exp_pids)), skip_special_tokens=True
                    )
                    top_k_indices, top_k_logprobs = map(jnp.asarray, self.teacher_fn(ids_full, attn_full, p_texts))
                elif (
                    scorer := getattr(
                        self, "_compute_teacher_topk_train" if is_train else "_compute_teacher_topk_eval", None
                    )
                ) is not None:
                    top_k_indices, top_k_logprobs = scorer(
                        self.teacher_state.graphstate, self.teacher_state.graphother, ids_full, attn_full
                    )
                else:
                    tm = self.teacher_state.model
                    with getattr(tm, "mesh", None) or contextlib.nullcontext():
                        lps = jax.nn.log_softmax(
                            tm(
                                **prepare_distillation_call_kwargs(
                                    tm, {"input_ids": ids_full, "attention_mask": attn_full}
                                )
                            ).logits.astype(jnp.float32),
                            axis=-1,
                        )
                        top_k_logprobs, top_k_indices = jax.lax.top_k(lps, self.arguments.top_k_teacher)
            scoring_time = score_t()
            ids_full, attn_full, loss_mask = (
                self._all_gather(ids_full),
                self._all_gather(attn_full),
                self._all_gather(loss_mask),
            )
            top_k_indices, top_k_logprobs = self._all_gather(top_k_indices), self._all_gather(top_k_logprobs)

        metrics = {
            "completion_length": _host_mean_float(jnp.sum(comp_mask, -1)),
            "generation_time": generation_time,
            "scoring_time": scoring_time,
            "preprocessing_time": prep_t(),
        }
        if is_train:
            self._log_training_generations_to_wandb(
                state=state,
                prompts=exp_pids,
                prompt_mask=exp_pmask,
                completion_ids=results.completion_ids,
                completion_mask=comp_mask,
                generation_time=generation_time,
                source="student",
            )
        return {
            "input_ids": ids_full,
            "attention_mask": attn_full,
            "completion_mask": loss_mask,
            "teacher_top_k_indices": top_k_indices,
            "teacher_top_k_logprobs": top_k_logprobs,
        }, metrics
