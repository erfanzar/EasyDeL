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
"""Offline knowledge-distillation trainer."""

from __future__ import annotations

import typing as tp

import numpy as np
import spectrax as spx
from eformer.loggings import get_logger

from easydel.data.transforms.mixture import DATASET_ID_FIELD, DATASET_ID_TOKEN_FIELD
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .. import _distillation_base as _db
from .._distillation_base import DistillationTeacherMixin, resolve_distillation_ste, resolve_tokenizer_pad_value
from .._shared import drop_optimizer_state
from ..assistant_only_mask import AssistantOnlyMaskMixin
from ..batch_placement import release_batch_slot, replicated_batch_slot_spec, wrap_batch_placed
from ..execution_accumulation import build_execution_accumulation
from ..model_loading import disable_state_dropout, reject_string_model_id
from ..prompt_transforms import SFTPreprocessTransform
from ..trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_utils import compile_trainer_step, resolve_straight_through_emulator
from ..utils import DataCollatorForCompletionOnlyLM
from ._fn import distillation_step
from .distillation_config import DistillationConfig
from .loss_groups import (
    LOSS_GROUP_IDS_KEY,
    LOSS_TOKEN_WEIGHTS_KEY,
    loss_group_ids_from_dataset_ids,
    loss_group_token_weights,
    loss_supervision_mask,
)

if tp.TYPE_CHECKING:
    from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

    from ..buckets import BucketRule, TrainingBucket

logger = get_logger(__name__)
_selector_matching_graphstate = _db.selector_matching_graphstate
AUTO_LOGITS_CHUNK_SIZE = 4096


def auto_logits_chunk_size(seq_len: int) -> int:
    """Default ``logits_chunk_size`` on a tensor-parallel mesh when config leaves it ``None``."""
    seq_len = int(seq_len)
    num_chunks = -(-seq_len // AUTO_LOGITS_CHUNK_SIZE)
    chunk = -(-seq_len // num_chunks)
    return -(-chunk // 128) * 128 if num_chunks > 1 else chunk


@Registry.register("trainer", "distillation")
class DistillationTrainer(DistillationTeacherMixin, AssistantOnlyMaskMixin, Trainer):
    """Offline knowledge-distillation trainer supporting live, cached, and loop-bypass teachers."""

    teacher_state: EasyDeLState
    arguments: DistillationConfig
    _assistant_mask_fallback_on_empty: tp.ClassVar[bool] = False

    def __init__(
        self,
        arguments: DistillationConfig,
        processing_class: ProcessingClassType,
        student_model: EasyDeLBaseModule | EasyDeLState | None = None,
        teacher_model: EasyDeLBaseModule | EasyDeLState | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        data_collator: DataCollatorForCompletionOnlyLM | None = None,
        buckets: list[TrainingBucket] | None = None,
        bucket_rule: BucketRule | None = None,
        bucket_datasets: list | None = None,
    ):
        resolve_tokenizer_pad_value(processing_class, set_pad_to_eos=True)
        if not isinstance(arguments, DistillationConfig):
            raise TypeError("passed argument must be a `DistillationConfig`.")

        self.arguments = arguments
        student_model = self._resolve_student_model(student_model)
        teacher_cached = bool(getattr(arguments, "teacher_from_cache", False))
        self_distill_bypass = bool(getattr(arguments, "self_distill_bypass_loop_core", False))
        if teacher_cached and teacher_model is not None:
            raise ValueError(
                "`teacher_from_cache=True` and a `teacher_model` were both given; pass `teacher_model=None`."
            )
        if self_distill_bypass and teacher_model is not None:
            raise ValueError(
                "`self_distill_bypass_loop_core=True` and a `teacher_model` were both given; pass `teacher_model=None`."
            )
        if self_distill_bypass:
            student_module = student_model.model if isinstance(student_model, EasyDeLState) else student_model
            student_cfg = getattr(student_module, "config", None)
            text_cfg = student_cfg.get_text_config() if hasattr(student_cfg, "get_text_config") else student_cfg
            if (
                text_cfg is None
                or not bool(getattr(text_cfg, "is_looped", False))
                or str(getattr(text_cfg, "loop_mode", "shared") or "shared") != "expanded"
                or not bool(getattr(text_cfg, "loop_freeze_base_trunk", False))
            ):
                raise ValueError(
                    "`self_distill_bypass_loop_core=True` requires a PGLE expanded-loop student with "
                    "`loop_mode='expanded'`, `is_looped=True`, and `loop_freeze_base_trunk=True`."
                )
        if not teacher_cached and not self_distill_bypass:
            teacher_model = self._resolve_teacher_model(
                teacher_model=teacher_model, teacher_model_revision=arguments.teacher_model_revision
            )

        if not isinstance(student_model, EasyDeLState):
            sel = (
                student_model.trainable_selector
                if arguments.trainable_selector == "parameters" and student_model.trainable_selector != "parameters"
                else arguments.trainable_selector
            )
            student_model = student_model.to_state(trainable_selector=sel)
        if teacher_model is not None and not isinstance(teacher_model, EasyDeLState):
            teacher_model.eval()
            teacher_model = teacher_model.to_state()
        if arguments.disable_dropout:
            student_model = disable_state_dropout(student_model)
            if teacher_model is not None:
                teacher_model = disable_state_dropout(teacher_model)

        self.teacher_state = None if teacher_model is None else drop_optimizer_state(teacher_model)
        self._configure_distillation_model_configs(student_state=student_model, teacher_state=self.teacher_state)
        self._teacher_cache_reader = None
        if teacher_cached:
            from easydel.data.teacher_cache import TeacherCacheReader

            expect: dict[str, tp.Any] = {"segment_align": int(arguments.teacher_cache_segment_align)}
            if arguments.teacher_cache_teacher_uri:
                expect["teacher_uri"] = arguments.teacher_cache_teacher_uri
            if arguments.teacher_cache_tokenizer:
                expect["tokenizer"] = arguments.teacher_cache_tokenizer
            self._teacher_cache_reader = TeacherCacheReader(
                arguments.teacher_cache_path, expect=expect, topk=int(arguments.teacher_cache_topk or 0)
            )
            logger.info(
                "offline teacher cache: %d records, cache k=%d, training k=%d.",
                len(self._teacher_cache_reader),
                self._teacher_cache_reader.k_cache,
                self._teacher_cache_reader.topk,
            )

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=student_model,
            data_collator=data_collator,
            processing_class=processing_class,
            buckets=buckets,
            bucket_rule=bucket_rule,
            bucket_datasets=bucket_datasets,
        )

    @staticmethod
    def _resolve_student_model(
        student_model: EasyDeLBaseModule | EasyDeLState | None,
    ) -> EasyDeLBaseModule | EasyDeLState:
        if student_model is None:
            raise ValueError("`student_model` must be provided for EasyDeL distillation.")
        if isinstance(student_model, str):
            reject_string_model_id(student_model, role="student model")
        return student_model

    @staticmethod
    def _resolve_teacher_model(
        *, teacher_model: EasyDeLBaseModule | EasyDeLState | None, teacher_model_revision: str | None
    ) -> EasyDeLBaseModule | EasyDeLState:
        if teacher_model_revision is not None:
            raise ValueError("`teacher_model_revision` is only metadata for externally loaded teachers.")
        if isinstance(teacher_model, str):
            reject_string_model_id(teacher_model, role="teacher model")
        if teacher_model is None:
            raise ValueError("`teacher_model` must be provided for distillation.")
        return teacher_model

    def _configure_distillation_model_configs(
        self, *, student_state: EasyDeLState | None = None, teacher_state: EasyDeLState | None = None
    ) -> None:
        """Apply MTP freeze and TP>1 auto chunk defaults before bucket/eval graphdef copies."""
        student_model = (
            getattr(student_state, "model", None) if student_state is not None else getattr(self, "model", None)
        )
        if student_model is None:
            return
        t_state = self.teacher_state if teacher_state is None else teacher_state
        mesh, student_cfg = getattr(student_model, "mesh", None), getattr(student_model, "config", None)

        if not bool(self.arguments.mtp_distillation) and student_cfg is not None:
            for cfg in (student_cfg, getattr(student_cfg, "text_config", None)):
                if cfg is not None and float(getattr(cfg, "mtp_loss_coef", 0.0) or 0.0) > 0.0:
                    cfg.mtp_loss_coef = 0.0

        try:
            tp_size = int(mesh.shape["tp"]) if (mesh is not None and "tp" in getattr(mesh, "axis_names", ())) else 1
        except Exception:
            tp_size = 1
        if tp_size > 1:
            args = self.arguments
            adv_vocab = (
                args.beta is not None
                or args.cakld_gamma is not None
                or int(args.loss_top_k or 0) > 0
                or bool(args.loss_add_tail)
            )
            seq_len = int(getattr(args, "max_length", None) or 0)
            if args.logits_chunk_size is None and seq_len > 0 and not bool(args.mtp_distillation) and not adv_vocab:
                args.logits_chunk_size = auto_logits_chunk_size(seq_len)
                logger.info(
                    "Auto-enabled column-parallel distillation KL (logits_chunk_size=%d) on a TP=%d mesh.",
                    args.logits_chunk_size,
                    tp_size,
                )
            if student_cfg is not None and getattr(student_cfg, "lmhead_chunksize", None) is None:
                lh = min(seq_len, 2048) if seq_len > 0 else 2048
                try:
                    student_cfg.lmhead_chunksize = lh
                    t_model = getattr(t_state, "model", None)
                    if t_model is not None and getattr(t_model.config, "lmhead_chunksize", None) is None:
                        t_model.config.lmhead_chunksize = lh
                except Exception as exc:
                    logger.warning("Could not auto-set lmhead_chunksize: %s", exc)

    def _build_static_args(self, *, is_train: bool, ste: tp.Any) -> tuple[tp.Any, ...]:
        args = self.arguments
        return (
            args.loss_config,
            self.scheduler,
            args.step_partition_spec,
            args.gradient_accumulation_steps if is_train else 1,
            is_train,
            args.temperature,
            args.alpha,
            0.0 if args.hidden_state_loss_weight is None else float(args.hidden_state_loss_weight),
            args.hidden_state_layers,
            args.hidden_state_loss,
            0.0 if args.attention_loss_weight is None else float(args.attention_loss_weight),
            args.attention_layers,
            bool(args.attention_normalize),
            ste if is_train else None,
            args.logits_chunk_size,
            bool(args.checkpoint_kl_loss),
            args.beta,
            args.cakld_gamma,
            int(args.loss_top_k),
            bool(args.loss_add_tail),
            bool(args.mtp_distillation),
            float(args.mtp_kd_weight),
            int(args.mtp_draft_tokens),
            bool(args.teacher_matched_compilation),
            *self._teacher_cache_static_args(),
            self._num_loss_groups(),
            bool(args.self_distill_bypass_loop_core),
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Build JIT-compiled distillation training and evaluation step functions."""
        self._runtime_trace(
            "configure_functions.distillation",
            mpmd_scheduler=self.arguments.mpmd_scheduler,
            logits_chunk_size=self.arguments.logits_chunk_size,
            gradient_accumulation_steps=self.arguments.gradient_accumulation_steps,
        )
        mesh = self.model.mesh
        self._configure_distillation_model_configs()
        empty_sharding = replicated_named_sharding(mesh)
        ste = resolve_distillation_ste(self.arguments, resolve_straight_through_emulator)

        self._train_shared_fn_static_args = self._build_static_args(is_train=True, ste=ste)
        self._eval_shared_fn_static_args = self._build_static_args(is_train=False, ste=None)
        static_argnums = tuple(range(3, 3 + len(self._train_shared_fn_static_args)))
        self._bucket_static_argnums = static_argnums

        _step_jit_options: dict = (
            {"compiler_options": dict(self.arguments.xla_compiler_options)}
            if getattr(self.arguments, "xla_compiler_options", None)
            else {}
        )

        train_in = (self.state_shardings, empty_sharding, self._teacher_in_shardings())
        self._runtime_trace("train.compile_wrapper.begin")
        if self.arguments.mpmd_scheduler is None:
            batch_spec = replicated_batch_slot_spec(self.arguments, mesh, train_in)
            sharded_training_step_function = spx.jit(
                distillation_step,
                in_shardings=release_batch_slot(train_in, batch_spec),
                out_shardings=(self.state_shardings, empty_sharding),
                donate_argnums=(0,),
                static_argnums=static_argnums,
                **_step_jit_options,
            )
            sharded_training_step_function = wrap_batch_placed(sharded_training_step_function, batch_spec, mesh)
        else:
            sharded_training_step_function = compile_trainer_step(
                distillation_step,
                in_shardings=train_in,
                out_shardings=(self.state_shardings, empty_sharding),
                donate_argnums=(0,),
                static_argnums=static_argnums,
                mesh=mesh,
                schedule=self.arguments.mpmd_scheduler,
                arguments=self.arguments,
            )
        self._runtime_trace("train.compile_wrapper.end")
        self._execution_accumulation = build_execution_accumulation(
            self,
            step_fn=distillation_step,
            in_shardings=train_in,
            static_argnums=static_argnums,
            empty_sharding=empty_sharding,
            jit_options=_step_jit_options,
        )

        eval_teacher_state = getattr(self, "_eval_teacher_state", None) or self.teacher_state
        eval_in = (self.eval_state_shardings, empty_sharding, self._teacher_in_shardings(eval_teacher_state))
        self._runtime_trace("eval.compile_wrapper.begin")
        if self.arguments.mpmd_scheduler is None:
            eval_batch_spec = replicated_batch_slot_spec(self.arguments, mesh, eval_in)
            sharded_evaluation_step_function = spx.jit(
                distillation_step,
                in_shardings=release_batch_slot(eval_in, eval_batch_spec),
                out_shardings=empty_sharding,
                static_argnums=static_argnums,
                **_step_jit_options,
            )
            sharded_evaluation_step_function = wrap_batch_placed(sharded_evaluation_step_function, eval_batch_spec, mesh)
        else:
            sharded_evaluation_step_function = compile_trainer_step(
                distillation_step,
                in_shardings=eval_in,
                out_shardings=empty_sharding,
                static_argnums=static_argnums,
                mesh=mesh,
                schedule=self.arguments.mpmd_scheduler,
                arguments=self.arguments,
            )
        self._runtime_trace("eval.compile_wrapper.end")

        sharded_training_step_function.static_argnums_ = static_argnums
        sharded_evaluation_step_function.static_argnums_ = static_argnums
        self._extra_forward_flops_per_token = (
            self.teacher_state.model.flops_per_token(include_loss=False, include_backward=False)
            if self.teacher_state is not None
            else (
                self.model.flops_per_token(include_loss=False, include_backward=False)
                if bool(getattr(self.arguments, "self_distill_bypass_loop_core", False))
                else 0.0
            )
        )
        self._extra_backward_flops_per_token = 0.0
        self.arguments.ensure_checkpoint_path()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=mesh,
            checkpoint_manager=self.arguments.get_streaming_checkpointer(),
        )

    def _get_preprocess_transform(self) -> SFTPreprocessTransform | None:
        return (
            None
            if self._is_pretokenized()
            else self._build_sft_preprocess_transform(
                max_length=self.arguments.max_length, padding_free=self._user_data_collator
            )
        )

    def _build_sft_preprocess_transform(self, *, max_length: int, padding_free: bool) -> SFTPreprocessTransform:
        args = self.arguments
        comp_only = getattr(args, "completion_only_loss", None)
        mask_prompt = bool(getattr(args, "assistant_only_loss", False)) if comp_only is None else bool(comp_only)
        return SFTPreprocessTransform(
            tokenizer=self.processing_class,
            max_length=max_length,
            text_field=getattr(args, "dataset_text_field", None) or "text",
            mask_prompt=mask_prompt,
            padding=False if (bool(getattr(args, "sequence_packing", False)) or padding_free) else "max_length",
            truncation_mode=args.truncation_mode,
        )

    def _get_bucket_preprocess_transform(self, source, bucket=None):
        if self._source_is_pretokenized(source):
            return None
        return self._build_sft_preprocess_transform(
            max_length=getattr(bucket, "max_length", None) or self.arguments.max_length,
            padding_free=self._user_data_collator or (bucket is not None and bucket.data_collator is not None),
        )

    def _source_is_pretokenized(self, source) -> bool:
        if source is None or self._source_requires_row_preprocessing(source):
            return False
        try:
            return "input_ids" in next(iter(source.open_shard(source.shard_names[0])))
        except (StopIteration, IndexError):
            return False

    def _is_pretokenized(self) -> bool:
        return self._source_is_pretokenized(self._train_source)

    @staticmethod
    def _source_requires_row_preprocessing(source: tp.Any) -> bool:
        current, seen = source, set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if type(current).__name__ in {"MixedShardedSource", "ShuffledShardedSource"}:
                return True
            current = getattr(current, "_source", None)
        return False

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, tp.Any], is_train: bool
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        batch, infos = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        infos = dict(infos)
        group_source = (
            (batch.get(DATASET_ID_TOKEN_FIELD), batch.get(DATASET_ID_FIELD))
            if (self._num_loss_groups() and isinstance(batch, dict))
            else None
        )
        batch = self._apply_assistant_supervision(batch, infos)
        if group_source is not None:
            batch = self._attach_loss_groups(batch, infos, *group_source, is_train=is_train)
        if getattr(self, "_teacher_cache_reader", None) is not None and isinstance(batch, dict):
            batch = self._join_teacher_cache(batch, infos)
        return batch, infos

    def _num_loss_groups(self) -> int:
        weights = getattr(getattr(self, "arguments", None), "loss_group_weights", None)
        return len(weights) if weights else 0

    @property
    def supports_local_data_lane_batch(self) -> bool:
        """Disable host-local data-lane batching when global ``loss_group_weights`` normalization is active."""
        return not bool(self._num_loss_groups())

    def _attach_loss_groups(
        self, batch: dict[str, tp.Any], infos: dict[str, tp.Any], token_ids: tp.Any, row_ids: tp.Any, *, is_train: bool
    ) -> dict[str, tp.Any]:
        input_ids = np.asarray(batch["input_ids"] if batch.get("input_ids") is not None else batch.get("inputs_embeds"))
        if token_ids is not None:
            dataset_ids = np.asarray(token_ids)
        elif row_ids is not None:
            dataset_ids = np.repeat(
                np.asarray(row_ids).reshape(-1).astype(np.int64)[:, None], int(input_ids.shape[1]), axis=1
            )
        elif not is_train:
            return batch
        else:
            raise ValueError(
                f"`loss_group_weights` is configured, but the batch carries no dataset attribution "
                f"(`{DATASET_ID_TOKEN_FIELD}` or `{DATASET_ID_FIELD}`)."
            )
        group_ids = loss_group_ids_from_dataset_ids(
            dataset_ids,
            num_groups=self._num_loss_groups(),
            dataset_map=getattr(self.arguments, "loss_group_dataset_map", None),
        )
        loss_config = getattr(self.arguments, "loss_config", None)
        supervised = loss_supervision_mask(
            batch, shift_tokens=bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True
        )
        token_weights, stats = loss_group_token_weights(
            group_ids,
            supervised,
            self.arguments.loss_group_weights,
            max_multiplier=getattr(self.arguments, "loss_group_max_multiplier", None),
        )
        batch[LOSS_GROUP_IDS_KEY] = group_ids
        if is_train:
            batch[LOSS_TOKEN_WEIGHTS_KEY] = token_weights
        for g in range(self._num_loss_groups()):
            for name, vec in stats.items():
                infos[f"loss_group/{g}/{name}"] = float(vec[g])
        return batch

    def _teacher_cache_static_args(self) -> tuple[bool, int, bool]:
        return (
            bool(getattr(self.arguments, "teacher_from_cache", False)),
            int(getattr(self.arguments, "teacher_cache_topk", 0) or 0),
            bool(getattr(self.arguments, "teacher_cache_add_tail", True)),
        )

    def _teacher_in_shardings(self, teacher_state: EasyDeLState | None = None):
        state = self.teacher_state if teacher_state is None else teacher_state
        return None if state is None else state.shardings

    def _join_teacher_cache(self, batch: dict[str, tp.Any], infos: dict[str, tp.Any]) -> dict[str, tp.Any]:
        from easydel.data.teacher_cache import KEY_BYTES, LAYOUT_KEYS_FIELD, LAYOUT_SPAN_FIELD, key_to_array, row_key

        reader, input_ids = self._teacher_cache_reader, np.asarray(batch["input_ids"])
        n_windows, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        keys, span = batch.pop(LAYOUT_KEYS_FIELD, None), batch.pop(LAYOUT_SPAN_FIELD, None)
        if keys is None or span is None:
            docs: list[list[tuple[int, int]]] = []
            segment_ids, attention = batch.get("segment_ids"), batch.get("attention_mask")
            for w in range(n_windows):
                row_docs: list[tuple[int, int]] = []
                if segment_ids is not None:
                    seg = np.asarray(segment_ids)[w]
                    valid = np.flatnonzero(seg >= 0)
                    if valid.size:
                        row_docs = [
                            (int(p[0]), int(p[-1]) - int(p[0]) + 1)
                            for p in np.split(valid, np.flatnonzero(np.diff(seg[valid]) != 0) + 1)
                        ]
                else:
                    real = np.flatnonzero(np.ones(seq_len) if attention is None else np.asarray(attention)[w] > 0)
                    if real.size:
                        row_docs = [(int(real[0]), int(real[-1]) - int(real[0]) + 1)]
                docs.append(row_docs)
            slots = max(max((len(d) for d in docs), default=0), 1)
            keys = np.zeros((n_windows, slots, KEY_BYTES), dtype=np.uint8)
            span = np.zeros((n_windows, slots, 2), dtype=np.int32)
            for w, row_docs in enumerate(docs):
                for d, (off, n) in enumerate(row_docs):
                    keys[w, d], span[w, d] = key_to_array(row_key(input_ids[w, off : off + n])), (off, n)
        batch.update(reader.fill_windows(np.asarray(keys), np.asarray(span), seq_len=seq_len, input_ids=input_ids))
        infos["teacher_cache_documents"] = float(int((np.asarray(span)[..., 1] > 0).sum()))
        return batch

    def _configure_buckets(self):
        super()._configure_buckets()
        self._bucket_teacher_states: list[EasyDeLState | None] = []
        if not getattr(self, "_buckets", None) or self.teacher_state is None:
            return
        teacher_selector = _selector_matching_graphstate(self.teacher_state.graphstate)
        for idx, bucket in enumerate(self._buckets):
            bucket_cfg = getattr(bucket, "config", None)
            if isinstance(bucket_cfg, dict) and bucket_cfg:
                gdef = self._build_config_override_graphdef(
                    model=self.teacher_state.model,
                    overrides=bucket_cfg,
                    reference_graphstate=self.teacher_state.graphstate,
                    trainable_selector=teacher_selector,
                    label=f"bucket[{idx}].config (teacher)",
                    eval_mode=True,
                )
                self._bucket_teacher_states.append(self.teacher_state.replace(graphdef=gdef))
            else:
                self._bucket_teacher_states.append(self.teacher_state)

    def _bucket_teacher_state(self, i: int) -> EasyDeLState | None:
        bt = getattr(self, "_bucket_teacher_states", None)
        return bt[i] if (bt and i < len(bt)) else self.teacher_state

    def _resolve_bucket_step_args(self, i: int) -> tuple[tuple, tuple]:
        bucket, static = self._buckets[i], list(self._train_shared_fn_static_args)
        if bucket.loss_config is not None:
            static[0] = bucket.loss_config
        if bucket.step_partition_spec is not None:
            static[2] = bucket.step_partition_spec
        if bucket.gradient_accumulation_steps is not None:
            static[3] = bucket.gradient_accumulation_steps
        return (self._bucket_teacher_state(i),), tuple(static)

    def _bucket_step_compile_kwargs(self, i: int) -> dict:
        kwargs = super()._bucket_step_compile_kwargs(i)
        s_sh, empty_sh = kwargs["in_shardings"]
        kwargs["in_shardings"] = (s_sh, empty_sh, self._teacher_in_shardings(self._bucket_teacher_state(i)))
        return kwargs

    def _compile_one_bucket_step(self, i: int):
        return compile_trainer_step(distillation_step, **self._bucket_step_compile_kwargs(i))
