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
"""Direct Preference Optimization (DPO) trainer."""

from __future__ import annotations

import sys
import typing as tp
from functools import partial

from eformer.loggings import get_logger
from eformer.paths import ePath

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from .._preference_base import (
    PreferenceTrainerMixin,
    RefLogprobPrecomputerMixin,
    compile_preference_auxiliary,
    compile_preference_step_pair,
    resolve_ste,
)
from .._shared import (
    copy_frozen_policy as copy_frozen_policy,
)
from .._shared import (
    drop_optimizer_state,
    polyak_update_reference_graphstate,
)
from ..base_trainer import TrainerConfigureFunctionOutput  # pyright: ignore[reportPrivateLocalImportUsage]
from ..prompt_transforms import DPOPreprocessTransform
from ..trainer.trainer import Trainer
from ..training_configurations import MetricsType
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ..utils import DataCollatorForPreferenceGrain, DataCollatorForPreferenceTFDS
from ._fn import concatenated_forward, evaluation_step, training_step
from .dpo_config import DPOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

_DPO_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "truncation_mode",
    "aux_loss_enabled",
    "loss_type",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
    "use_weighting",
    "ld_alpha",
    "return_mean_logits",
)
_REF_LOGP_KEYS = (
    "ref_chosen_logps",
    "ref_rejected_logps",
    "reference_chosen_log_probs",
    "reference_rejected_log_probs",
)


@Registry.register("trainer", "dpo")
class DPOTrainer(PreferenceTrainerMixin, RefLogprobPrecomputerMixin, Trainer):
    """Trainer for Direct Preference Optimization (DPO) and its loss variants."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    _uses_reference_state: tp.ClassVar[bool] = True
    _ref_logps_columns: tp.ClassVar[tuple[tuple[str, ...], ...]] = (
        ("ref_chosen_logps", "ref_rejected_logps"),
        ("reference_chosen_log_probs", "reference_rejected_log_probs"),
    )
    arguments: DPOConfig

    def __init__(
        self,
        arguments: DPOConfig | None,
        model: EasyDeLBaseModule | EasyDeLState,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        processing_class: ProcessingClassType = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        data_collator: tp.Callable | None = None,
    ):
        """Initialize the DPO trainer, resolving policy/reference states and preference collators."""
        if arguments is None:
            raise ValueError("arguments cannot be None")
        if not isinstance(arguments, DPOConfig):
            raise TypeError(f"arguments must be DPOConfig, got {type(arguments)}")
        self._precomputed_train_ref_log_probs = False
        self._precomputed_eval_ref_log_probs = False
        self.padding_free = self._resolve_padding_free(arguments)
        model_state, _ = self._init_preference_common(
            arguments=arguments,
            config_cls=DPOConfig,
            model=model,
            reference_model=reference_model,
            processing_class=processing_class,
            data_collator=data_collator,
            tfds_cls=DataCollatorForPreferenceTFDS,
            grain_cls=DataCollatorForPreferenceGrain,
            collator_extra_kwargs={"pad_to_multiple_of": arguments.pad_to_multiple_of},
            with_reference=True,
            reference_free=bool(arguments.reference_free and not arguments.force_use_ref_model),
            pad_token_override=arguments.pad_token,
        )
        _m = model_state.model
        self._resume_ref_meta: dict[str, tp.Any] | None = {
            "dtype": _m.dtype,
            "param_dtype": _m.param_dtype,
            "precision": _m.precision,
            "partition_axis": _m.config.partition_axis,
            "sharding_axis_names": _m.config.sharding_axis_names,
            "sharding_axis_dims": _m.config.sharding_axis_dims,
            "sharding_dcn_axis_dims": _m.config.sharding_dcn_axis_dims,
            "model_task": _m.model_task,
        }
        del _m
        try:
            super().__init__(
                model_state=model_state,
                arguments=arguments,
                dataset_train=train_dataset,
                dataset_eval=eval_dataset,
                data_collator=None,
                processing_class=processing_class,
            )
        finally:
            self._resume_ref_meta = None

    def _effective_reference_free(self) -> bool:
        return bool(self.arguments.reference_free and not self.arguments.force_use_ref_model)

    @staticmethod
    def _apply_pad_token_override(processing_class: object, pad_token: str | None) -> None:
        if pad_token is not None:
            getattr(processing_class, "tokenizer", processing_class).pad_token = pad_token

    @staticmethod
    def _resolve_padding_free(arguments: DPOConfig) -> bool:
        if not arguments.padding_free:
            return False
        logger.warning(
            "`padding_free=True` is temporarily unavailable for DPO and is being disabled. "
            "Falling back to standard padded preference batches."
        )
        arguments.padding_free = False
        return False

    def _build_preprocess_transform(self) -> DPOPreprocessTransform:
        return DPOPreprocessTransform(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            tools=getattr(self.arguments, "tools", None),
            label_pad_token_id=self.arguments.label_pad_token_id,
        )

    def _build_partial_concatenated_forward(self) -> tp.Callable:
        args = self.arguments
        return partial(
            concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=args.aux_loss_enabled,
            loss_type=args.loss_type,
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
            use_weighting=args.use_weighting,
            ld_alpha=args.ld_alpha,
            return_mean_logits=False,
        )

    def _compile_concatenated_forward(
        self, *, partial_forward: tp.Callable | None = None, mesh: tp.Any = None, empty_sharding: tp.Any = None
    ) -> tp.Callable:
        return compile_preference_auxiliary(
            self._build_partial_concatenated_forward() if partial_forward is None else partial_forward,
            mesh=mesh,
            static_argnames=_DPO_AUX_STATIC_ARGNAMES,
            out_shardings=empty_sharding,
            module=sys.modules[__name__],
        )

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile DPO train/eval steps and the auxiliary concatenated forward."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        partial_forward = self._build_partial_concatenated_forward()
        jited_forward = self._compile_concatenated_forward(
            partial_forward=partial_forward, mesh=mesh, empty_sharding=empty_sharding
        )
        effective_ref_free = self._effective_reference_free()
        ref_sharding = self.reference_state.shardings if self.reference_state is not None else empty_sharding
        eval_ref_state = self._eval_shared_fn_extra_args[0]
        eval_ref_sharding = eval_ref_state.shardings if eval_ref_state is not None else empty_sharding

        shared_tail = (
            partial_forward,
            args.beta,
            args.label_smoothing,
            args.loss_type,
            args.loss_weights,
            args.f_divergence_type,
            args.f_alpha_divergence_coef,
            args.use_weighting,
            args.discopop_tau,
            args.ld_alpha,
            args.rpo_alpha,
            effective_ref_free,
        )
        self._train_shared_fn_static_args = (
            self.scheduler,
            *shared_tail,
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            ste,
        )
        self._eval_shared_fn_static_args = (*shared_tail, args.step_partition_spec)

        output = compile_preference_step_pair(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_in_shardings=(self.state_shardings, empty_sharding, ref_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding, eval_ref_sharding),
            train_static_argnums=tuple(range(3, 20)),
            eval_static_argnums=tuple(range(3, 16)),
            module=mod,
        )
        self.concatenated_forward = jited_forward
        self._extra_forward_flops_per_token = (
            self.reference_state.model.flops_per_token(include_loss=True, include_backward=False)
            if (not effective_ref_free and self.reference_state is not None)
            else 0.0
        )
        self._extra_backward_flops_per_token = 0.0
        return output

    def _needs_runtime_reference_state(self) -> bool:
        bema_cb = getattr(self, "bema_callback", None)
        return bool(getattr(self.arguments, "sync_ref_model", False)) or (
            bema_cb is not None and bool(getattr(bema_cb, "update_ref_model", False))
        )

    def configure_dataloaders(self):
        """Build train/eval dataloaders, optionally precomputing reference logps."""
        self._run_precompute_dataloaders(
            keep_reference_state=self._needs_runtime_reference_state(),
            train_batch_size=self.arguments.precompute_ref_batch_size or self.training_batch_size,
            eval_batch_size=self.arguments.precompute_ref_batch_size or self.evaluation_batch_size,
            track_flags=True,
        )
        return super().configure_dataloaders()

    def _precompute_reference_log_probs_for_split(
        self, *, dataset_attr: str, source_attr: str, batch_size: int, is_train: bool, desc: str
    ) -> bool:
        def _ensure_forward() -> None:
            if getattr(self, "concatenated_forward", None) is None:
                ref_state = getattr(self, "reference_state", None) or getattr(self, "model_state", None)
                mesh = getattr(getattr(ref_state, "model", None), "mesh", None)
                if mesh is not None:
                    self.concatenated_forward = self._compile_concatenated_forward(
                        mesh=mesh, empty_sharding=replicated_named_sharding(mesh)
                    )

        def _columns(padded_batch: dict) -> dict[str, tp.Any]:
            ref_chosen, ref_rejected = self.compute_reference_log_probs(padded_batch)
            return {"ref_chosen_logps": ref_chosen, "ref_rejected_logps": ref_rejected}

        return self._precompute_ref_log_probs_for_dataset_split(
            dataset_attr=dataset_attr,
            source_attr=source_attr,
            batch_size=batch_size,
            is_train=is_train,
            desc=desc,
            columns_fn=_columns,
            label="reference",
            prepare_fn=_ensure_forward,
        )

    def compute_reference_log_probs(self, padded_batch: dict) -> tuple[tp.Any, tp.Any]:
        """Score a preference batch under the frozen reference model."""
        reference_model = self.model_state.model if self.reference_state is None else self.reference_state.model
        reference_model.eval()
        forward_fn = getattr(self, "concatenated_forward", None)
        if forward_fn is None:
            args = self.arguments
            outs = concatenated_forward(
                reference_model,
                batch=padded_batch,
                is_encoder_decoder=args.is_encoder_decoder,
                label_pad_token_id=args.label_pad_token_id,
                padding_value=self.padding_value,
                max_length=args.max_length,
                truncation_mode=args.truncation_mode,
                aux_loss_enabled=args.aux_loss_enabled,
                loss_type=args.loss_type,
                logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
                use_weighting=args.use_weighting,
                ld_alpha=args.ld_alpha,
            )
        else:
            outs = forward_fn(reference_model, batch=padded_batch)
        return outs["chosen_logps"], outs["rejected_logps"]

    def _preprocess_batch_input(self, state, batch, is_train):
        batch, infos = super()._preprocess_batch_input(state, batch, is_train)
        if self.arguments.sync_ref_model:
            batch = {k: v for k, v in batch.items() if k not in _REF_LOGP_KEYS}
        return batch, infos

    def _save_state(
        self,
        state: EasyDeLState,
        save_directory: str | None = None,
        *args,
        merge_lora_before_save: bool = False,
        **kwargs,
    ) -> str:
        """Save policy state and, when ``sync_ref_model=True``, persist ``reference_state``."""
        directory = super()._save_state(
            state,
            save_directory,
            *args,
            merge_lora_before_save=merge_lora_before_save,
            **kwargs,
        )
        if bool(getattr(self.arguments, "sync_ref_model", False)) and getattr(self, "reference_state", None) is not None:
            ref_directory = ePath(directory) / "reference_state"
            self.reference_state.save_state(
                save_directory=ref_directory,
                float_dtype=self.reference_state.model.param_dtype,
                save_optimizer=False,
                merge_lora_before_save=False,
            )
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        """Restore persisted ``reference_state`` on resume when ``sync_ref_model=True``."""
        if not bool(getattr(self.arguments, "sync_ref_model", False)):
            return
        ref_directory = ePath(checkpoint_path) / "reference_state"
        if not ref_directory.exists():
            logger.warning(
                "Resuming `sync_ref_model=True` DPO checkpoint at %s without a saved `reference_state` subdirectory; "
                "keeping the newly initialized reference model state.",
                checkpoint_path,
            )
            return
        meta = getattr(self, "_resume_ref_meta", None)
        if meta is None:
            model_ref = getattr(getattr(self, "reference_state", None), "model", None) or getattr(
                getattr(self, "model_state", None), "model", None
            )
            if model_ref is None:
                return
            meta = {
                "dtype": model_ref.dtype,
                "param_dtype": model_ref.param_dtype,
                "precision": model_ref.precision,
                "partition_axis": model_ref.config.partition_axis,
                "sharding_axis_names": model_ref.config.sharding_axis_names,
                "sharding_axis_dims": model_ref.config.sharding_axis_dims,
                "sharding_dcn_axis_dims": model_ref.config.sharding_dcn_axis_dims,
                "model_task": model_ref.model_task,
            }
        loaded_ref = EasyDeLState.load_state(
            load_directory=str(ref_directory),
            dtype=meta["dtype"],
            param_dtype=meta["param_dtype"],
            precision=meta["precision"],
            auto_shard_model=True,
            partition_axis=meta["partition_axis"],
            sharding_axis_names=meta["sharding_axis_names"],
            sharding_axis_dims=meta["sharding_axis_dims"],
            sharding_dcn_axis_dims=meta["sharding_dcn_axis_dims"],
            model_task=meta["model_task"],
            verbose=False,
        )
        loaded_ref = drop_optimizer_state(loaded_ref)
        if getattr(self.arguments, "disable_dropout", False):
            (loaded_ref,) = self._disable_state_dropout(loaded_ref)
        self.reference_state = loaded_ref
        logger.info("Restored DPO `reference_state` from %s.", ref_directory)

    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        """Sync the reference model from the policy at the configured TR-DPO cadence."""
        if (
            self.arguments.sync_ref_model
            and self.reference_state is not None
            and (step % self.arguments.ref_model_sync_steps == 0)
        ):
            self.reference_state = self.reference_state.replace(
                graphstate=polyak_update_reference_graphstate(
                    self.reference_state.graphstate, state.graphstate, alpha=self.arguments.ref_model_mixup_alpha
                )
            )
        return state, metrics


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
