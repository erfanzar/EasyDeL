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
"""Binary Classifier Optimization (BCO) trainer."""

from __future__ import annotations

import json
import math
import sys
import typing as tp
from functools import partial

import jax
import numpy as np
from eformer.loggings import get_logger
from eformer.paths import ePath
from jax import numpy as jnp

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.sharding import replicated_named_sharding
from easydel.infra.utils import ProcessingClassType
from easydel.utils import is_remote_path
from easydel.utils.registery import Registry

from .._preference_base import (
    PreferenceTrainerMixin,
    RefLogprobPrecomputerMixin,
    compile_preference_auxiliary,
    compile_preference_step_pair,
    resolve_ste,
    strip_encoder_decoder_prefix_labels,
)
from ..prompt_transforms import BCOPreprocessTransform
from ..trainer.trainer import Trainer
from ..trainer_protocol import TrainerConfigureFunctionOutput
from ..training_configurations import MetricsType
from ..training_utils import compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator
from ..utils import BCODataCollatorGrain, BCODataCollatorTFDS
from ._fn import RunningMoments, concatenated_forward, evaluation_step, training_step
from .bco_config import BCOConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

BCO_RUNNING_MOMENTS_FILE = "bco_running_moments.json"
_UNARY_AUX_STATIC_ARGNAMES = (
    "is_encoder_decoder",
    "label_pad_token_id",
    "padding_value",
    "max_length",
    "truncation_mode",
    "aux_loss_enabled",
    "logprob_vocab_chunk_size",
    "vocab_shard_stage",
)


class _EncoderDecoderBCOPreprocessTransform(BCOPreprocessTransform):
    """Keep encoder prompts separate from completion-only decoder targets."""

    def __call__(self, example):
        for row in super().__call__(example):
            yield strip_encoder_decoder_prefix_labels(row, self._label_pad_token_id)


@Registry.register("trainer", "bco")
class BCOTrainer(PreferenceTrainerMixin, RefLogprobPrecomputerMixin, Trainer):
    """Trainer for Binary Classifier Optimization (BCO) with optional UDM density weighting."""

    supports_sequence_packing: tp.ClassVar[bool] = False
    _uses_reference_state: tp.ClassVar[bool] = True
    _ref_logps_columns: tp.ClassVar[tuple[tuple[str, ...], ...]] = (("reference_logps",),)
    arguments: BCOConfig

    def __init__(
        self,
        arguments: BCOConfig,
        model: EasyDeLBaseModule | EasyDeLState,
        reference_model: EasyDeLBaseModule | EasyDeLState | None = None,
        processing_class: ProcessingClassType | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        data_collator: BCODataCollatorTFDS | BCODataCollatorGrain | None = None,
        embedding_func: tp.Callable | None = None,
        embedding_tokenizer: ProcessingClassType | None = None,
    ):
        """Initialize the BCO trainer."""
        self.embedding_func = embedding_func
        self.embedding_tokenizer = embedding_tokenizer
        self.running = RunningMoments()
        self._class_moments: dict[str, RunningMoments] = {}
        self._precomputed_train_ref_log_probs = False
        self._precomputed_eval_ref_log_probs = False
        self.clf_weights: tuple[np.ndarray, float] | None = None

        model_state, _ = self._init_preference_common(
            arguments=arguments,
            config_cls=BCOConfig,
            model=model,
            reference_model=reference_model,
            processing_class=processing_class,
            data_collator=data_collator,
            tfds_cls=BCODataCollatorTFDS,
            grain_cls=BCODataCollatorGrain,
            with_reference=True,
            allow_eos_fallback=True,
            require_train_dataset=True,
            train_dataset=train_dataset,
        )
        self.beta = arguments.beta
        udm_seed = getattr(arguments, "seed", None)
        if udm_seed is None:
            udm_seed = int(getattr(arguments, "shuffle_seed_train", 0) or 0)
        self._rng = np.random.default_rng(int(udm_seed))
        self.max_length = arguments.max_length
        self.max_prompt_length = arguments.max_prompt_length
        self.max_completion_length = arguments.max_completion_length
        self.label_pad_token_id = arguments.label_pad_token_id

        if arguments.dataset_num_proc is not None:
            eager_transform = self._get_preprocess_transform()
            train_dataset = self._preprocess_dataset_parallel(train_dataset, eager_transform, arguments.dataset_num_proc)
            if isinstance(eval_dataset, dict):
                eval_dataset = {
                    name: self._preprocess_dataset_parallel(value, eager_transform, arguments.dataset_num_proc)
                    for name, value in eval_dataset.items()
                }
            else:
                eval_dataset = self._preprocess_dataset_parallel(
                    eval_dataset, eager_transform, arguments.dataset_num_proc
                )

        super().__init__(
            arguments=arguments,
            dataset_train=train_dataset,
            dataset_eval=eval_dataset,
            model_state=model_state,
            data_collator=self.input_data_collator_tfds,
            processing_class=processing_class,
        )
        if self.clf_weights is None and self.embedding_func is not None and self.embedding_tokenizer is not None:
            self._train_density_ratio_classifier()

    @staticmethod
    def _preprocess_dataset_parallel(dataset: tp.Any, transform: BCOPreprocessTransform, num_proc: int | None) -> tp.Any:
        from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

        if dataset is None or not isinstance(dataset, Dataset) or "prompt_input_ids" in dataset.column_names:
            return dataset
        column_names = list(dataset.column_names)

        def _expand(batch: dict[str, list]) -> dict[str, list]:
            keys = list(batch.keys())
            out_rows = [
                out
                for values in zip(*batch.values(), strict=True)
                for out in transform(dict(zip(keys, values, strict=True)))
            ]
            out_keys = list(dict.fromkeys(k for row in out_rows for k in row))
            return {key: [row.get(key) for row in out_rows] for key in out_keys}

        return dataset.map(
            _expand,
            batched=True,
            batch_size=64,
            remove_columns=column_names,
            num_proc=num_proc if num_proc is not None and num_proc > 1 else None,
            desc="BCO preprocessing",
        )

    def _get_preprocess_transform(self) -> BCOPreprocessTransform:
        cls = (
            _EncoderDecoderBCOPreprocessTransform
            if getattr(self.arguments, "is_encoder_decoder", False)
            else BCOPreprocessTransform
        )
        return cls(
            tokenizer=self.processing_class,
            max_prompt_length=self.arguments.max_prompt_length,
            max_completion_length=self.arguments.max_completion_length,
            label_pad_token_id=self.arguments.label_pad_token_id,
            embedding_tokenizer=self.embedding_tokenizer,
            tools=getattr(self.arguments, "tools", None),
        )

    def _build_source_from_dataset(
        self, dataset: Dataset | IterableDataset | ShardedDataSource | None
    ) -> ShardedDataSource | None:
        source = self._to_sharded_source(dataset)
        return None if source is None else source.transform(self._get_preprocess_transform())

    def _vectorize_prompt(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        """Embed prompt tokens via the UDM embedding callable."""
        if self.embedding_func is None or self.embedding_tokenizer is None:
            return np.array([])
        input_ids, attention_mask = np.asarray(input_ids), np.asarray(attention_mask)
        if input_ids.ndim == 1:
            input_ids, attention_mask = input_ids[None, :], attention_mask[None, :]
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("UDM input_ids and attention_mask must have matching [batch, seq] shapes.")
        emb_tok = getattr(self.embedding_tokenizer, "tokenizer", self.embedding_tokenizer)
        emb_pad_id = getattr(emb_tok, "pad_token_id", None)
        if emb_pad_id is None:
            emb_pad_id = getattr(emb_tok, "eos_token_id", None)
        if isinstance(emb_pad_id, (list, tuple)):
            emb_pad_id = emb_pad_id[0] if emb_pad_id else 0
        input_ids = np.where(
            attention_mask == 0,
            np.asarray(0 if emb_pad_id is None else int(emb_pad_id), dtype=input_ids.dtype),
            input_ids,
        )
        embeddings = self.embedding_func(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = np.asarray(embeddings[0] if isinstance(embeddings, tuple) else embeddings)
        if embeddings.ndim == 3 and embeddings.shape[:2] == input_ids.shape:
            mask = attention_mask.astype(embeddings.dtype)[..., None]
            embeddings = (embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        if embeddings.ndim != 2 or embeddings.shape[0] != input_ids.shape[0]:
            raise ValueError("UDM embedding_func must return [batch, seq, hidden] or [batch, hidden] embeddings.")
        return embeddings

    def _train_density_ratio_classifier(self):
        """Fit a class-balanced logistic regression over desirable/undesirable prompt embeddings."""
        sample_size = int(self.arguments.prompt_sample_size or 0)
        if self._train_source is None or sample_size <= 0:
            logger.warning("Cannot train UDM classifier: missing `_train_source` or non-positive `prompt_sample_size`.")
            return

        buckets: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
        seen = [0, 0]
        for shard_name in self._train_source.shard_names:
            for example in self._train_source.open_shard(shard_name):
                if "embedding_input_ids" not in example:
                    continue
                idx = 1 if bool(example.get("label", True)) else 0
                bucket = buckets[idx]
                if len(bucket) < sample_size:
                    emb = self._vectorize_prompt(
                        np.asarray(example["embedding_input_ids"], dtype=np.int32),
                        np.asarray(example["embedding_attention_mask"], dtype=np.int32),
                    )
                    if emb.size > 0:
                        bucket.append(emb[0])
                        seen[idx] += 1
                else:
                    seen[idx] += 1
                    slot = int(self._rng.integers(0, seen[idx]))
                    if slot < sample_size:
                        emb = self._vectorize_prompt(
                            np.asarray(example["embedding_input_ids"], dtype=np.int32),
                            np.asarray(example["embedding_attention_mask"], dtype=np.int32),
                        )
                        if emb.size > 0:
                            bucket[slot] = emb[0]
                if len(buckets[0]) >= sample_size and len(buckets[1]) >= sample_size:
                    break
            else:
                continue
            break

        undesirable, desirable = buckets
        if not desirable or not undesirable:
            logger.warning("UDM was requested but dataset does not include both desirable and undesirable samples.")
            return
        embeddings = np.concatenate([np.stack(desirable, axis=0), np.stack(undesirable, axis=0)], axis=0)
        labels = np.concatenate(
            [np.ones(len(desirable), dtype=np.float32), np.zeros(len(undesirable), dtype=np.float32)], axis=0
        )
        weights, bias = self._fit_logistic_regression(embeddings, labels)
        if jax.process_count() > 1 and callable(getattr(self, "_can_use_multihost_collectives", None)):
            if self._can_use_multihost_collectives():
                from jax.experimental import multihost_utils

                is_source = int(jax.process_index()) == 0
                weights = np.asarray(
                    multihost_utils.broadcast_one_to_all(np.asarray(weights, dtype=np.float32), is_source=is_source),
                    dtype=np.float32,
                )
                bias = float(
                    np.asarray(
                        multihost_utils.broadcast_one_to_all(np.asarray(bias, dtype=np.float32), is_source=is_source)
                    )
                    .reshape(())
                    .item()
                )
        self.clf_weights = (weights, bias)
        logger.info("Trained UDM classifier for BCO density ratio estimation.")

    def _fit_logistic_regression(
        self, embeddings: np.ndarray, labels: np.ndarray, lr: float = 0.1, max_iter: int = 500, tol: float = 1e-5
    ) -> tuple[np.ndarray, float]:
        weights, bias = np.zeros(embeddings.shape[1], dtype=np.float32), 0.0
        n_pos = np.count_nonzero(labels)
        n_neg = labels.size - n_pos
        weights_vec = np.where(
            labels == 1,
            0.5 if n_pos == 0 else 0.5 * labels.size / (2 * n_pos),
            0.5 if n_neg == 0 else 0.5 * labels.size / (2 * n_neg),
        )
        for _ in range(max_iter):
            error = (np.exp(-np.logaddexp(0.0, -(embeddings @ weights + bias))) - labels) * weights_vec
            w_prev, b_prev = weights.copy(), bias
            weights -= lr * (embeddings.T @ error / embeddings.shape[0])
            bias -= lr * error.mean()
            if np.linalg.norm(weights - w_prev) < tol and abs(bias - b_prev) < tol:
                break
        return weights.astype(np.float32), float(bias)

    def configure_functions(self) -> TrainerConfigureFunctionOutput:
        """Compile BCO train/eval steps and auxiliary concatenated forward."""
        mod = sys.modules[__name__]
        mesh = self.model.mesh
        empty_sharding = replicated_named_sharding(mesh)
        args = self.arguments
        ste = resolve_ste(args, module=mod)
        forward_fn = partial(
            concatenated_forward,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=bool(getattr(self.model_state.model, "output_router_logits", False)),
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )
        self.concatenated_forward = compile_preference_auxiliary(
            forward_fn, mesh=mesh, static_argnames=_UNARY_AUX_STATIC_ARGNAMES, module=mod
        )
        self._train_shared_fn_static_args = (
            self.scheduler,
            forward_fn,
            args.beta,
            args.loss_config,
            args.step_partition_spec,
            args.gradient_accumulation_steps,
            ste,
        )
        self._eval_shared_fn_static_args = (forward_fn, args.beta)
        ref_sharding = self.reference_state.shardings if self.reference_state is not None else empty_sharding
        eval_ref_state = self._eval_shared_fn_extra_args[0]
        eval_ref_sharding = eval_ref_state.shardings if eval_ref_state is not None else empty_sharding

        output = compile_preference_step_pair(
            self,
            train_fn=training_step,
            eval_fn=evaluation_step,
            train_in_shardings=(self.state_shardings, empty_sharding, ref_sharding),
            eval_in_shardings=(self.eval_state_shardings, empty_sharding, eval_ref_sharding),
            train_static_argnums=tuple(range(3, 10)),
            eval_static_argnums=(3, 4),
            module=mod,
        )
        self.sharded_training_step_function = output.sharded_training_step_function
        self.sharded_evaluation_step_function = output.sharded_evaluation_step_function
        return output

    def compute_reference_log_probs(self, batch: dict[str, np.ndarray]) -> jax.Array:
        """Score the reference model on ``batch`` and return completion logps."""
        reference_model = self.model_state.model if self.reference_state is None else self.reference_state.model
        if (forward_fn := getattr(self, "concatenated_forward", None)) is not None:
            return forward_fn(reference_model, batch)["completion_logps"]
        args = self.arguments
        return concatenated_forward(
            reference_model,
            batch,
            is_encoder_decoder=args.is_encoder_decoder,
            label_pad_token_id=args.label_pad_token_id,
            padding_value=self.padding_value,
            max_length=args.max_length,
            truncation_mode=args.truncation_mode,
            aux_loss_enabled=getattr(self.model_state.model, "output_router_logits", False),
            logprob_vocab_chunk_size=args.logprob_vocab_chunk_size,
        )["completion_logps"]

    def configure_dataloaders(self):
        """Build dataloaders, optionally materializing BCO reference logps."""
        self._run_precompute_dataloaders(
            keep_reference_state=False,
            train_batch_size=self.training_batch_size,
            eval_batch_size=self.evaluation_batch_size,
            track_flags=True,
        )
        return super().configure_dataloaders()

    def _precompute_reference_log_probs_for_split(
        self, *, dataset_attr: str, source_attr: str, batch_size: int, is_train: bool, desc: str
    ) -> bool:
        return self._precompute_ref_log_probs_for_dataset_split(
            dataset_attr=dataset_attr,
            source_attr=source_attr,
            batch_size=batch_size,
            is_train=is_train,
            desc=desc,
            columns_fn=lambda batch: {"reference_logps": self.compute_reference_log_probs(batch)},
            check_row_count=True,
            label="BCO reference",
        )

    def on_step_end(self, state: EasyDeLState, metrics: MetricsType, step: int) -> tuple[EasyDeLState, MetricsType]:
        """Fold this step's implicit rewards into the running BCO ``delta``."""
        state, metrics = super().on_step_end(state, metrics, step)
        other = getattr(metrics, "other_metrics", None) or {}
        names = ("chosen", "rejected")
        prefixes = (
            {n: f"reward_moments/{n}" for n in names}
            if "reward_moments/chosen/count" in other
            else {"pooled": "reward_moments"}
        )
        moments = {n: tuple(other.get(f"{p}/{k}") for k in ("count", "sum", "sumsq")) for n, p in prefixes.items()}
        if any(v is None for triple in moments.values() for v in triple):
            return state, metrics
        values = {n: tuple(map(float, triple)) for n, triple in jax.device_get(moments).items()}
        if not all(math.isfinite(x) for triple in values.values() for x in triple):
            return state, metrics
        steps = max(int(self.arguments.gradient_accumulation_steps), 1)
        if "pooled" not in values and not getattr(self, "_class_moments", None):
            self._class_moments = {n: RunningMoments() for n in names}
            if self.running.count >= 1:
                for stats in self._class_moments.values():
                    stats.update_from_moments(self.running.mean, self.running.var, self.running.count / 2)
        for name, (count, total, squares) in values.items():
            if count > 0:
                stats = self.running if name == "pooled" else self._class_moments[name]
                mean = total / count
                stats.update_from_moments(mean, squares / count - mean * mean, count * steps)
        if "pooled" not in values:
            seen = [s for s in self._class_moments.values() if s.count >= 0.5]
            if seen:
                self.running.mean = sum(s.mean for s in seen) / len(seen)
                self.running.var = sum(s.var + (s.mean - self.running.mean) ** 2 for s in seen) / len(seen)
                self.running.count = sum(s.count for s in seen)
        return state, metrics

    def _save_state(self, state: EasyDeLState, save_directory: str | None = None, *args, **kwargs) -> str:
        directory = super()._save_state(state, save_directory, *args, **kwargs)
        if not is_remote_path(directory) or jax.process_index() == 0:
            data: dict[str, tp.Any] = dict(self.running.as_dict())
            if classes := getattr(self, "_class_moments", None):
                data["classes"] = {n: s.as_dict() for n, s in classes.items()}
            if (clf_weights := getattr(self, "clf_weights", None)) is not None:
                weights, bias = clf_weights
                data["clf_weights"] = {
                    "weights": np.asarray(weights, dtype=np.float32).tolist(),
                    "bias": float(bias),
                }
            (ePath(directory) / BCO_RUNNING_MOMENTS_FILE).write_text(json.dumps(data))
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        moments_path = ePath(checkpoint_path) / BCO_RUNNING_MOMENTS_FILE
        if moments_path.exists():
            data = json.loads(moments_path.read_text())
            self.running.load_dict(data)
            self._class_moments = {}
            for name, values in data.get("classes", {}).items():
                stats = RunningMoments()
                stats.load_dict(values)
                self._class_moments[name] = stats
            clf = data.get("clf_weights")
            if isinstance(clf, dict) and "weights" in clf and "bias" in clf:
                self.clf_weights = (np.asarray(clf["weights"], dtype=np.float32), float(clf["bias"]))

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, np.ndarray], is_train: bool
    ) -> tuple[dict[str, np.ndarray], dict[str, tp.Any]]:
        """Inject the running BCO ``delta`` and optional UDM density weights into the batch."""
        batch = dict(self._purify_batch(self._apply_user_data_collator(batch)))
        batch["running_mean"] = jnp.asarray(self.running.mean, dtype=jnp.float32)
        informations: dict[str, tp.Any] = {}
        emb_ids, emb_mask = batch.pop("embedding_input_ids", None), batch.pop("embedding_attention_mask", None)
        if self.clf_weights is not None and emb_ids is not None and emb_mask is not None:
            weights, bias = self.clf_weights
            embeddings = self._vectorize_prompt(np.asarray(emb_ids), np.asarray(emb_mask))
            if embeddings.size > 0:
                prob = np.exp(-np.logaddexp(0.0, -(embeddings @ weights + bias)))
                ratio = np.clip(
                    prob / (1.0 - prob + 1e-8), self.arguments.min_density_ratio, self.arguments.max_density_ratio
                )
                batch["udm_weights"] = jnp.asarray(
                    np.where(np.asarray(batch["label"], dtype=bool), 1.0, ratio), dtype=jnp.float32
                )
                informations["udm_ratio_mean"] = float(ratio.mean())
        return batch, informations


_ = (compile_trainer_auxiliary, compile_trainer_step, resolve_straight_through_emulator)
