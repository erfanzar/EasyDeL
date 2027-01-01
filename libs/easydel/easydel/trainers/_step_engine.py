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
"""Unified SPMD/MPMD step execution and trainer compilation engine.

Consolidates the repeated training-step, evaluation-step, scheduled MPMD
adapter, and ``configure_functions`` wiring shared across EasyDeL trainers
(``Trainer``, ``SFTTrainer``, ``RewardTrainer``, ``PRMTrainer``,
``EmbeddingTrainer``, and custom subclasses).
"""

from __future__ import annotations

import collections.abc
import dataclasses
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.sharding import replicated_named_sharding, strip_axis_from_spec

from .dp_sharding import can_use_dp_spmd_vmap, dp_spmd_step_gradients
from .grad_sync import get_active_gradient_sync_mode
from .model_loading import (
    apply_chat_template_path,
    apply_tokenizer_overrides,
    disable_state_dropout,
    reject_string_model_id,
)
from .trainer_protocol import TrainerConfigureFunctionOutput
from .training_utils import (
    ScheduledLossAdapter,
    bind_scheduled_module,
    compile_trainer_step,
    constrain_batch_sharding,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    resolve_straight_through_emulator,
    scheduled_loss_cache_key,
    update_metrics,
    update_state_respectfully,
)


@dataclasses.dataclass(frozen=True)
class StepObjective:
    """Declarative specification of a trainer loss objective for :class:`StepEngine`.

    Attributes:
        name: Short scope name used for ``jax.named_scope`` annotations.
        compute_loss: Callable ``(module, minibatch, *, is_training, extra_ctx, **kwargs) -> (loss, LossMetrics)``.
        sharding_mode: ``"batch"`` uses :func:`constrain_batch_sharding`;
            ``"constraint"`` uses :func:`with_sharding_constraint`.
        validate_batch: Optional ``(batch, minibatch_size, is_training, **kwargs) -> None``
            validator run before sharding the batch.
        prepare_train_batch: Optional hook ``(state, batch, gradient_accumulation_steps, use_dp_spmd, **kwargs)``
            returning ``(prepared_batch, weight_fn, extra_ctx)``.
        use_dp_spmd: Whether training steps may use :func:`dp_spmd_step_gradients`.
        eval_assert_sizes: Whether eval steps validate batch sizes via
            :func:`make_assertions_and_get_sizes`.
    """

    name: str
    compute_loss: tp.Callable[..., tuple[jax.Array, LossMetrics]]
    sharding_mode: tp.Literal["batch", "constraint"] = "constraint"
    validate_batch: tp.Callable[..., None] | None = None
    prepare_train_batch: (
        tp.Callable[..., tuple[collections.abc.Mapping[str, jax.Array], tp.Callable | None, tp.Any]] | None
    ) = None
    use_dp_spmd: bool = False
    eval_assert_sizes: bool = True


def _apply_batch_sharding(
    batch: collections.abc.Mapping[str, jax.Array],
    partition_spec: PartitionSpec | None,
    mesh: tp.Any,
    mode: tp.Literal["batch", "constraint"],
):
    if mode == "batch":
        return constrain_batch_sharding(batch, partition_spec, mesh=mesh, ignore_mpmd=True)
    return with_sharding_constraint(batch, partition_spec, mesh=mesh, ignore_mpmd=True)


class StepEngine:
    """Composable SPMD/MPMD step executor and trainer wiring utilities."""

    def __init__(self, objective: StepObjective):
        self.objective = objective

    def __call__(
        self,
        state: EasyDeLState,
        batch: collections.abc.Mapping[str, jax.Array],
        *,
        is_training: bool = True,
        loss_config: LossConfig | None = None,
        learning_rate_fn: optax.Schedule | None = None,
        partition_spec: PartitionSpec | None = None,
        gradient_accumulation_steps: int = 1,
        gradient_sync_mode: str | None = None,
        straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
        objective_kwargs: dict[str, tp.Any] | None = None,
    ) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
        return self.run_step(
            self.objective,
            state,
            batch,
            is_training=is_training,
            loss_config=loss_config,
            learning_rate_fn=learning_rate_fn,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_sync_mode=gradient_sync_mode,
            straight_through_emulator=straight_through_emulator,
            objective_kwargs=objective_kwargs,
        )

    @staticmethod
    def run_step(
        objective: StepObjective,
        state: EasyDeLState,
        batch: collections.abc.Mapping[str, jax.Array],
        *,
        is_training: bool = True,
        loss_config: LossConfig | None = None,
        learning_rate_fn: optax.Schedule | None = None,
        partition_spec: PartitionSpec | None = None,
        gradient_accumulation_steps: int = 1,
        gradient_sync_mode: str | None = None,
        straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
        objective_kwargs: dict[str, tp.Any] | None = None,
    ) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
        """Execute a single SPMD training or evaluation step for ``objective``."""
        obj_kwargs = objective_kwargs or {}
        scope_root = f"easydel/trainer/{objective.name}/{'train_step' if is_training else 'eval_step'}"

        if not is_training and not objective.eval_assert_sizes:
            module = state.merge(state.graphstate)
            # Calling eval() even on an eval-mode module mutates SpectraX's structural epoch.
            if getattr(module, "training", True):
                module.eval()
            if objective.validate_batch is not None:
                objective.validate_batch(batch, None, False, **obj_kwargs)
            batch = _apply_batch_sharding(batch, partition_spec, module.mesh, objective.sharding_mode)
            _, metrics = objective.compute_loss(module, batch, is_training=False, extra_ctx=None, **obj_kwargs)
            return metrics

        with jax.named_scope(f"{scope_root}/prepare_batch"):
            batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
                batch=batch,
                gradient_accumulation_steps=gradient_accumulation_steps if is_training else 1,
                batch_partition_spec=partition_spec,
            )
            if objective.validate_batch is not None:
                objective.validate_batch(batch, minibatch_size, is_training, **obj_kwargs)
            batch = _apply_batch_sharding(batch, partition_spec, state.model.mesh, objective.sharding_mode)

        effective_sync_mode = get_active_gradient_sync_mode() if gradient_sync_mode is None else gradient_sync_mode
        use_dp_spmd = (
            is_training
            and objective.use_dp_spmd
            and not (effective_sync_mode != "per_microbatch" and gradient_accumulation_steps > 1)
            and can_use_dp_spmd_vmap(
                state=state,
                batch_size=batch_size,
                minibatch_size=minibatch_size,
                partition_spec=partition_spec,
                batch=batch,
            )
        )

        weight_fn = None
        extra_ctx = None
        if is_training and objective.prepare_train_batch is not None:
            batch, weight_fn, extra_ctx = objective.prepare_train_batch(
                state,
                batch,
                gradient_accumulation_steps,
                use_dp_spmd,
                **obj_kwargs,
            )

        def _make_loss_fn(target_state: EasyDeLState, *, apply_ste: bool, eval_mode: bool):
            def loss_fn(tree, minibatch):
                with jax.named_scope(f"{scope_root}/loss_fn"):
                    if apply_ste and straight_through_emulator is not None:
                        with jax.named_scope(f"{scope_root}/loss_fn/straight_through_emulator"):
                            tree = straight_through_emulator(tree)
                    with jax.named_scope(f"{scope_root}/loss_fn/merge_state"):
                        module = target_state.merge(tree)
                        if eval_mode and getattr(module, "training", True):
                            module.eval()
                    return objective.compute_loss(
                        module,
                        minibatch,
                        is_training=not eval_mode,
                        extra_ctx=extra_ctx,
                        **obj_kwargs,
                    )

            return loss_fn

        if not is_training:
            eval_loss_fn = _make_loss_fn(state, apply_ste=False, eval_mode=True)
            with jax.named_scope(f"{scope_root}/eval_call"):
                _, metrics = eval_loss_fn(state.graphstate, batch)
            return metrics

        microbatch_weight_fn = weight_fn if gradient_accumulation_steps > 1 else None
        with jax.named_scope(f"{scope_root}/grad_and_minibatch"):
            dp_out = None
            if use_dp_spmd:
                slice_ps = strip_axis_from_spec(partition_spec, "dp")
                mesh_obj = state.model.mesh
                jax_mesh = mesh_obj.jax_mesh if hasattr(mesh_obj, "jax_mesh") else mesh_obj
                slice_minibatch_size = minibatch_size // int(jax_mesh.shape["dp"])

                def _slice_grad_and_weight(s_st, _extra, b_slice):
                    b_slice = _apply_batch_sharding(b_slice, slice_ps, s_st.model.mesh, objective.sharding_mode)
                    slice_loss_fn = _make_loss_fn(s_st, apply_ste=True, eval_mode=False)
                    grads_s, mets_s = minibatch_call(
                        state=s_st,
                        batch=b_slice,
                        minibatch_size=slice_minibatch_size,
                        grad_fn=jax.value_and_grad(slice_loss_fn, has_aux=True),
                        microbatch_weight_fn=microbatch_weight_fn,
                    )
                    w_s = (
                        jnp.ones((), jnp.float32)
                        if weight_fn is None
                        else jnp.asarray(weight_fn(s_st.graphstate, b_slice), jnp.float32).reshape(())
                    )
                    return grads_s, mets_s, w_s

                dp_out = dp_spmd_step_gradients(
                    student_state=state,
                    batch=batch,
                    batch_size=batch_size,
                    minibatch_size=minibatch_size,
                    partition_spec=partition_spec,
                    slice_grad_and_weight_fn=_slice_grad_and_weight,
                    normalize_grads=True,
                )
            if dp_out is not None:
                gradients, metrics, _ = dp_out
            else:
                train_loss_fn = _make_loss_fn(state, apply_ste=True, eval_mode=False)
                gradients, metrics = minibatch_call(
                    state=state,
                    batch=batch,
                    minibatch_size=minibatch_size,
                    grad_fn=jax.value_and_grad(train_loss_fn, has_aux=True),
                    microbatch_weight_fn=microbatch_weight_fn,
                    gradient_sync_mode=effective_sync_mode,
                )

        with jax.named_scope(f"{scope_root}/update_state"):
            state = update_state_respectfully(
                state=state,
                gradients=gradients,
                loss_config=loss_config,
                metrics=update_metrics(
                    metrics=metrics,
                    learning_rate_fn=learning_rate_fn,
                    step=state.step,
                    gradients=gradients,
                ),
            )
        return state, metrics

    @staticmethod
    def build_scheduled_loss(
        call: tp.Any,
        *,
        name: str,
        compute_fn: tp.Callable[[tp.Any, collections.abc.Mapping[str, jax.Array]], tp.Any],
        partition_spec_key: str = "partition_spec",
    ) -> tp.Callable[[tp.Any, collections.abc.Mapping[str, jax.Array]], tp.Any]:
        """Wrap ``compute_fn(module, constrained_batch)`` in a scheduled MPMD loss closure."""
        partition_spec = call.get(partition_spec_key)
        bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
        scope_root = f"easydel/trainer/{name}/scheduled_loss"

        def scheduled_loss(tree, batch):
            with jax.named_scope(scope_root):
                with jax.named_scope(f"{scope_root}/bind_module"):
                    module = bind_module(tree)
                    constrained = constrain_scheduled_batch(module, batch, partition_spec)
                return compute_fn(module, constrained)

        return scheduled_loss

    @staticmethod
    def register_scheduled_adapter(
        step_fn: tp.Callable,
        *,
        name: str,
        make_loss: tp.Callable,
        make_cache_key: tp.Callable | None = None,
        value_fields: tuple[str, ...] = (),
        object_fields: tuple[str, ...] = (),
        has_aux: bool = False,
        prepare_batch: tp.Callable | None = None,
        make_microbatch_weight: tp.Callable | None = None,
    ) -> ScheduledLossAdapter:
        """Create and register a :class:`ScheduledLossAdapter` for ``step_fn``."""
        if make_cache_key is None:

            def make_cache_key(call):
                return scheduled_loss_cache_key(call, value_fields=value_fields, object_fields=object_fields)

        adapter = ScheduledLossAdapter(
            name=name,
            make_loss=make_loss,
            make_cache_key=make_cache_key,
            has_aux=has_aux,
            prepare_batch=prepare_batch,
            make_microbatch_weight=make_microbatch_weight,
        )
        register_scheduled_loss_adapter(step_fn=step_fn, adapter=adapter)
        return adapter

    @staticmethod
    def resolve_ste(arguments: tp.Any) -> tp.Callable[[tp.Any], tp.Any] | None:
        """Resolve the straight-through emulator from ``arguments``."""
        return resolve_straight_through_emulator(
            quantization_mode=getattr(arguments, "quantization_mode", None),
            quantization_group_size=getattr(arguments, "quantization_group_size", None),
            quantization_bits=getattr(arguments, "quantization_bits", None),
            tensor_straight_through=getattr(arguments, "tensor_straight_through", None),
            straight_through_emulator=getattr(arguments, "straight_through_emulator", None),
        )

    @staticmethod
    def compile_steps(
        trainer: tp.Any,
        *,
        train_fn: tp.Callable,
        eval_fn: tp.Callable,
        train_static_args: tuple[tp.Any, ...] = (),
        eval_static_args: tuple[tp.Any, ...] = (),
        train_static_argnums: tuple[int, ...] | None = None,
        eval_static_argnums: tuple[int, ...] | None = None,
        set_extra_args_empty: bool = False,
        set_static_argnums_attr: bool = False,
        set_bucket_static_argnums: bool = False,
        use_model_mesh: bool = False,
        trace: bool = False,
        compile_fn: tp.Callable = compile_trainer_step,
        replicated_sharding_fn: tp.Callable = replicated_named_sharding,
    ) -> TrainerConfigureFunctionOutput:
        """Compile train/eval steps and assemble :class:`TrainerConfigureFunctionOutput`."""
        empty_sharding = replicated_sharding_fn(trainer.model.mesh)
        compile_mesh = trainer.model.mesh if use_model_mesh else trainer.mesh

        if set_extra_args_empty:
            trainer._train_shared_fn_extra_args = ()
        trainer._train_shared_fn_static_args = train_static_args
        if set_bucket_static_argnums and train_static_argnums is not None:
            trainer._bucket_static_argnums = train_static_argnums

        train_kwargs: dict[str, tp.Any] = {
            "in_shardings": (trainer.state_shardings, empty_sharding),
            "out_shardings": (trainer.state_shardings, empty_sharding),
            "donate_argnums": (0,),
            "schedule": trainer.arguments.mpmd_scheduler,
            "arguments": trainer.arguments,
            "mesh": compile_mesh,
        }
        if train_static_argnums is not None:
            train_kwargs["static_argnums"] = train_static_argnums

        if trace:
            trainer._runtime_trace("train.compile_wrapper.begin")
        sharded_training_step_function = compile_fn(train_fn, **train_kwargs)
        if trace:
            trainer._runtime_trace("train.compile_wrapper.end")

        trainer._eval_shared_fn_static_args = eval_static_args
        eval_kwargs: dict[str, tp.Any] = {
            "in_shardings": (trainer.eval_state_shardings, empty_sharding),
            "out_shardings": empty_sharding,
            "schedule": trainer.arguments.mpmd_scheduler,
            "arguments": trainer.arguments,
            "mesh": compile_mesh,
        }
        if eval_static_argnums is not None:
            eval_kwargs["static_argnums"] = eval_static_argnums

        if trace:
            trainer._runtime_trace("eval.compile_wrapper.begin")
        sharded_evaluation_step_function = compile_fn(eval_fn, **eval_kwargs)
        if trace:
            trainer._runtime_trace("eval.compile_wrapper.end")

        if set_static_argnums_attr:
            if train_static_argnums is not None:
                sharded_training_step_function.static_argnums_ = train_static_argnums
            if eval_static_argnums is not None:
                sharded_evaluation_step_function.static_argnums_ = eval_static_argnums

        trainer.arguments.ensure_checkpoint_path()
        checkpoint_manager = trainer.arguments.get_streaming_checkpointer()
        return TrainerConfigureFunctionOutput(
            sharded_training_step_function=sharded_training_step_function,
            sharded_evaluation_step_function=sharded_evaluation_step_function,
            mesh=trainer.model.mesh,
            checkpoint_manager=checkpoint_manager,
        )

    @staticmethod
    def freeze_eval_graphdef(trainer: tp.Any, *, use_resolved_selector: bool = False) -> None:
        """Freeze evaluation mode into ``trainer._eval_graphdef`` outside the readonly JIT."""
        eval_state = trainer._eval_state_for_compiled_step(trainer.model_state)
        module = eval_state.model
        module.eval()
        selector = (
            trainer._resolve_trainable_selector(module)
            if use_resolved_selector
            else trainer.arguments.trainable_selector
        )
        trainer._eval_graphdef, _, _ = module.split_module(trainable_selector=selector)

    @staticmethod
    def prepare_tokenizer_and_state(
        arguments: tp.Any,
        processing_class: tp.Any,
        model: tp.Any,
        *,
        role: str,
        trainer_name: str,
        disable_dropout: bool = False,
        preserve_model_selector: bool = False,
    ) -> tuple[tp.Any, EasyDeLState]:
        """Configure tokenizer overrides/pad fallback and normalize ``model`` into an :class:`EasyDeLState`."""
        tokenizer = processing_class.tokenizer if hasattr(processing_class, "tokenizer") else processing_class
        apply_tokenizer_overrides(tokenizer, eos_token=arguments.eos_token, pad_token=arguments.pad_token)
        if arguments.chat_template_path is not None:
            apply_chat_template_path(tokenizer, arguments.chat_template_path)
        if getattr(tokenizer, "pad_token", None) is None and hasattr(tokenizer, "eos_token"):
            tokenizer.pad_token = tokenizer.eos_token

        if isinstance(model, str):
            reject_string_model_id(model, role=role)
        if model is None:
            raise ValueError(f"`model` must be provided to `{trainer_name}`.")
        if not isinstance(model, EasyDeLState):
            model_selector = getattr(model, "trainable_selector", "parameters")
            selector = (
                model_selector
                if preserve_model_selector
                and arguments.trainable_selector == "parameters"
                and model_selector != "parameters"
                else arguments.trainable_selector
            )
            model = model.to_state(trainable_selector=selector)
        if disable_dropout:
            model = disable_state_dropout(model)
        return tokenizer, model
