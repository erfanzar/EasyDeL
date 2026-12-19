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
"""Utility helpers for compiling and running EasyDeL training and evaluation steps."""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import dataclasses
import functools
import inspect
import time
import typing as tp
import warnings
import weakref

import jax
import numpy as np
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax import tree_util as tu
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.sequence_packing import fold_sequence_packing_segments
from easydel.infra.sharding import MeshLike
from easydel.utils.helpers import check_bool_flag, get_logger

logger = get_logger("EasyDeL-ScheduledTrainerStep")

if tp.TYPE_CHECKING:
    from easydel.infra.base_module import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers

SCAN_TRAINER = check_bool_flag("SCAN_TRAINER")
FAST_COMPILE = check_bool_flag("FAST_COMPILE")
_UNSPECIFIED = object()

QuantizationMode = tp.Literal["nf4", "affine", "mxfp8", "nvfp8", "mxfp4", "nvfp4"]
AFFINE_SUPPORTED_BITS = frozenset({2, 3, 4, 5, 6, 7, 8})
FIXED_QUANTIZATION_BITS_BY_MODE: dict[QuantizationMode, int] = {
    "nf4": 4,
    "mxfp4": 4,
    "nvfp4": 4,
    "mxfp8": 8,
    "nvfp8": 8,
}

GENERATION_MODEL_INPUT_KEYS = (
    "inputs_embeds",
    "position_ids",
    "token_type_ids",
    "cache_position",
    "decoder_position_ids",
    "pixel_values",
    "pixel_attention_mask",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "image_grid_hws",
    "image_sizes",
    "image_max_grid_size",
    "video_max_grid_size",
    "visual_pos_masks",
    "deepstack_visual_embeds",
    "rope_deltas",
    "mm_token_type_ids",
    "image_embeds",
    "video_embeds",
    "visual_embeds",
    "image_hidden_states",
    "video_hidden_states",
    "image_features",
    "video_features",
)
SHARED_GENERATION_MODEL_INPUT_KEYS = frozenset({"image_max_grid_size", "video_max_grid_size"})
PACKED_EMBED_PER_IMAGE_KEYS = frozenset({"image_grid_thw"})
_NON_BATCH_LEADING_KEYS = frozenset(
    {"image_embeds", "image_embed_positions", "image_embed_mask", *PACKED_EMBED_PER_IMAGE_KEYS}
    | SHARED_GENERATION_MODEL_INPUT_KEYS
)
GROUPED_MULTIMODAL_MODEL_INPUT_KEYS = frozenset(
    {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "image_grid_hws", "image_sizes"}
)
PROMPT_SCORING_EXTENSION_KEYS = frozenset(
    {"token_type_ids", "mm_token_type_ids", "pixel_attention_mask", "visual_pos_masks"}
)
PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS = frozenset(
    {"position_ids", "cache_position", "decoder_position_ids", "visual_pos_masks", "rope_deltas"}
)

_MODULE_CHILD_ATTRS = ("model", "base_model", "language_model", "visual")
_SUBCONFIG_ATTRS = ("text_config", "vision_config", "encoder_config", "decoder_config")

_ScheduledLossFn = tp.Callable[[tp.Any, collections.abc.Mapping[str, jax.Array]], jax.Array]
_ScheduledValueAndGradFn = tp.Callable[[tp.Any, dict], tuple[jax.Array, tp.Any, tp.Any]]
_SCHEDULED_LOSS_ADAPTERS: dict[tuple[str, str], ScheduledLossAdapter] = {}
_SCHEDULED_AUXILIARY_CACHE_MAXSIZE = 32
_SCHEDULED_AUX_PIPELINE_EXECUTOR: dict[bool, tp.Any] = {}
SCHEDULED_UPDATE_GATE_KEY = "update_gate"
_SCHEDULED_UPDATE_GATE_TOLERANCE = 1e-3
_SCHED_SECTION_LOG_BUDGET = [36]


def _path_dict_key(path: tuple[tp.Any, ...]) -> tp.Any:
    return next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)


def _iter_module_configs(module: tp.Any) -> tp.Iterator[tp.Any]:
    seen: set[int] = set()

    def _walk(cfg: tp.Any) -> tp.Iterator[tp.Any]:
        if cfg is None or id(cfg) in seen:
            return
        seen.add(id(cfg))
        yield cfg
        for attr in _SUBCONFIG_ATTRS:
            yield from _walk(getattr(cfg, attr, None))

    yield from _walk(getattr(module, "config", None))
    for attr in _MODULE_CHILD_ATTRS:
        yield from _walk(getattr(getattr(module, attr, None), "config", None))


def resolve_mask_prompt(arguments: tp.Any) -> bool:
    """Resolve assistant/completion-only loss options for prompt preprocessing."""
    completion_only_loss = getattr(arguments, "completion_only_loss", None)
    if not getattr(arguments, "train_on_inputs", True):
        if completion_only_loss is False:
            raise ValueError("train_on_inputs=False conflicts with completion_only_loss=False.")
        return True
    if completion_only_loss is not None:
        return bool(completion_only_loss)
    return bool(getattr(arguments, "assistant_only_loss", False))


def normalize_completion_masks_and_labels(
    batch: dict[str, tp.Any], *, assistant_mask_fallback_on_empty: bool = True
) -> dict[str, tp.Any]:
    """Normalize host-side completion masks and labels in place."""
    if "assistant_masks" in batch:
        if "completion_mask" not in batch or (
            assistant_mask_fallback_on_empty and not np.asarray(batch["completion_mask"]).any()
        ):
            batch["completion_mask"] = batch["assistant_masks"]
        batch.pop("assistant_masks", None)

    attention_mask = batch.get("attention_mask")
    completion_mask = batch.get("completion_mask")
    if completion_mask is not None:
        cm = np.asarray(completion_mask)
        if attention_mask is not None:
            cm = cm * np.asarray(attention_mask)
        batch["completion_mask"] = cm.astype(
            np.asarray(attention_mask).dtype if attention_mask is not None else cm.dtype, copy=False
        )
        if "labels" not in batch and "input_ids" in batch:
            labels = np.asarray(batch["input_ids"]).astype(np.int32, copy=True)
            labels[cm == 0] = -100
            if attention_mask is not None:
                labels[np.asarray(attention_mask) == 0] = -100
            batch["labels"] = labels

    if "labels" in batch and "completion_mask" not in batch:
        labels_np = np.asarray(batch["labels"])
        if (labels_np == -100).any():
            cm = (labels_np != -100).astype(np.int32)
            if attention_mask is not None:
                cm = cm * np.asarray(attention_mask)
            batch["completion_mask"] = cm
    return batch


def mask_input_labels(batch: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Enforce completion supervision on host batches, including pretokenized rows."""
    has_explicit_mask = batch.get("completion_mask") is not None or batch.get("assistant_masks") is not None
    batch = normalize_completion_masks_and_labels(batch)
    if "completion_mask" not in batch or "labels" not in batch:
        raise ValueError("train_on_inputs=False requires completion_mask, assistant_masks or prompt-masked labels.")
    labels = np.asarray(batch["labels"], dtype=np.int32).copy()
    keep = np.asarray(batch["completion_mask"], dtype=bool)
    active = np.asarray(batch.get("attention_mask", np.ones_like(keep)), dtype=bool)
    if labels.shape != keep.shape or active.shape != keep.shape:
        raise ValueError("train_on_inputs=False requires aligned causal labels and masks.")
    if not has_explicit_mask and np.any(active.any(axis=-1) & ~(active & (~keep | (labels == -100))).any(axis=-1)):
        raise ValueError("train_on_inputs=False requires a masked prompt in every nonempty row.")
    labels[~keep] = -100
    batch["labels"] = labels
    return batch


def validate_quantization_bits(quantization_mode: QuantizationMode | None, quantization_bits: int | None) -> None:
    """Validate an optional quantization bit width against its format."""
    if quantization_bits is None:
        return
    if quantization_bits <= 0:
        raise ValueError(f"`quantization_bits` must be > 0 when specified, got {quantization_bits}.")
    if quantization_mode == "affine" and quantization_bits not in AFFINE_SUPPORTED_BITS:
        bits_values = ", ".join(str(v) for v in sorted(AFFINE_SUPPORTED_BITS))
        raise ValueError(f"`quantization_bits` for `affine` must be one of {{{bits_values}}}, got {quantization_bits}.")
    required_bits = FIXED_QUANTIZATION_BITS_BY_MODE.get(quantization_mode)
    if required_bits is not None and quantization_bits != required_bits:
        raise ValueError(
            f"`quantization_bits` for `{quantization_mode}` must be {required_bits}, got {quantization_bits}."
        )


def slice_packed_embed_leaves(
    batch: tp.Any, batch_size: int, start_index: tp.Any, minibatch_size: int
) -> dict[str, tp.Any]:
    """Build the packed image-embed leaves of one microbatch of a packed multimodal batch."""
    if not isinstance(batch, collections.abc.Mapping) or "image_embeds" not in batch:
        return {}
    embeds = batch["image_embeds"]
    positions = batch.get("image_embed_positions")
    mask = batch.get("image_embed_mask")
    n_tok = batch.get("embed_n_tok")
    use_positions = positions is not None and mask is not None
    if not use_positions and n_tok is None:
        if positions is not None or mask is not None:
            raise ValueError("`image_embed_positions` and `image_embed_mask` must be provided together.")
        return {}
    if getattr(embeds, "ndim", 0) < 1:
        raise ValueError("packed `image_embeds` must have a leading embed-row axis.")
    if not use_positions and (getattr(n_tok, "ndim", 0) < 1 or int(n_tok.shape[0]) != int(batch_size)):
        raise ValueError(
            f"`embed_n_tok` must have one entry per batch row ({batch_size}) to slice packed image_embeds, "
            f"got shape {getattr(n_tok, 'shape', None)}."
        )

    owner_leaves = (positions, mask) if use_positions else (n_tok,)
    host = not isinstance(start_index, jax.core.Tracer) and all(
        isinstance(leaf, np.ndarray) for leaf in (embeds, *owner_leaves)
    )
    xp = np if host else jnp
    num_embeds = int(embeds.shape[0])
    rows = xp.arange(num_embeds, dtype=xp.int32)
    if use_positions:
        owner = xp.asarray(positions)[:, 0]
        valid = xp.asarray(mask) != 0
    else:
        ends = xp.cumsum(xp.asarray(n_tok).reshape(int(batch_size), -1).sum(axis=1), dtype=xp.int32)
        if host and int(ends[-1]) > num_embeds:
            raise ValueError(f"`embed_n_tok` sums to {int(ends[-1])} embed rows but `image_embeds` has {num_embeds}.")
        owner = xp.searchsorted(ends, rows, side="right")
        valid = rows < ends[-1]
    keep = valid & (owner >= start_index) & (owner < start_index + int(minibatch_size))

    if host:
        index = np.flatnonzero(keep)
        count = index.size

        def take(leaf):
            out_arr = np.zeros_like(leaf)
            out_arr[:count] = leaf[index]
            return out_arr
    else:
        index = jnp.nonzero(keep, size=num_embeds, fill_value=num_embeds)[0]
        count = keep.sum(dtype=jnp.int32)

        def take(leaf):
            return jnp.take(jnp.asarray(leaf), index, axis=0, mode="fill", fill_value=0)

    out = {"image_embeds": take(embeds)}
    if use_positions:
        taken = take(positions)
        shift = xp.where(rows < count, start_index, 0).astype(taken.dtype)
        out["image_embed_positions"] = xp.stack([taken[:, 0] - shift, taken[:, 1]], axis=1)
        out["image_embed_mask"] = (rows < count).astype(xp.asarray(mask).dtype)
    if "n_real_embeds" in batch:
        out["n_real_embeds"] = xp.asarray(count, dtype=xp.asarray(batch["n_real_embeds"]).dtype)
    return out


class _BoundedScheduledAuxCache(collections.abc.MutableMapping):
    """Bounded LRU cache for scheduled auxiliary forwards."""

    def __init__(self, maxsize: int = _SCHEDULED_AUXILIARY_CACHE_MAXSIZE) -> None:
        self._maxsize = max(int(maxsize), 1)
        self._entries: collections.OrderedDict[tp.Any, tp.Any] = collections.OrderedDict()

    def __getitem__(self, key: tp.Any) -> tp.Any:
        value = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key: tp.Any, value: tp.Any) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = value
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)

    def __delitem__(self, key: tp.Any) -> None:
        del self._entries[key]

    def __iter__(self) -> collections.abc.Iterator[tp.Any]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


_SCHEDULED_AUXILIARY_CACHE: collections.abc.MutableMapping[tp.Any, tp.Any] = _BoundedScheduledAuxCache()


def _scheduled_aux_pipeline_executor(use_workers: bool = True) -> tp.Any:
    """Return a cached :class:`spx.MpmdPipelineExecutor` for wavefront auxiliary forwards."""
    if use_workers in _SCHEDULED_AUX_PIPELINE_EXECUTOR:
        return _SCHEDULED_AUX_PIPELINE_EXECUTOR[use_workers]
    executor = None
    try:
        executor = spx.MpmdPipelineExecutor(use_workers=use_workers)
        try:
            if int(jax.process_index()) == 0:
                logger.info("cached_scheduled_auxiliary: MpmdPipelineExecutor(use_workers=%s)", use_workers)
        except Exception:
            pass
    except Exception:
        try:
            executor = spx.MpmdPipelineExecutor(use_workers=False)
        except Exception:
            executor = None
    _SCHEDULED_AUX_PIPELINE_EXECUTOR[use_workers] = executor
    return executor


def _log_sched_section(label: str, t0: float, block_on: tp.Any = None) -> None:
    """Log elapsed wall time for one scheduled-step section."""
    if _SCHED_SECTION_LOG_BUDGET[0] <= 0:
        return
    if block_on is not None:
        try:
            jax.block_until_ready(block_on)
        except Exception:
            pass
    elapsed = time.perf_counter() - t0
    try:
        if int(jax.process_index()) != 0:
            return
    except Exception:
        return
    _SCHED_SECTION_LOG_BUDGET[0] -= 1
    logger.debug("scheduled_training_step section %-34s : %.3fs", label, elapsed)


@dataclasses.dataclass(frozen=True)
class ScheduledStepCall:
    """Frozen snapshot of one trainer step invocation passed to scheduled-loss adapters."""

    step_fn: tp.Callable[..., tp.Any]
    state: EasyDeLState
    batch: collections.abc.Mapping[str, jax.Array]
    args: tuple[tp.Any, ...]
    kwargs: collections.abc.Mapping[str, tp.Any]
    bound_arguments: collections.abc.Mapping[str, tp.Any]
    schedule: tp.Any

    def get(self, name: str, default: tp.Any = None) -> tp.Any:
        return self.bound_arguments.get(name, default)


@dataclasses.dataclass(frozen=True)
class ScheduledLossAdapter:
    """Trainer-specific glue between a step function and ``spx.jit(schedule=...)``."""

    name: str
    make_loss: tp.Callable[[ScheduledStepCall], _ScheduledLossFn]
    make_cache_key: tp.Callable[[ScheduledStepCall], tuple[tp.Any, ...]]
    prepare_batch: tp.Callable[[ScheduledStepCall], collections.abc.Mapping[str, jax.Array]] | None = None
    has_aux: bool | tp.Callable[[ScheduledStepCall], bool] = False
    make_microbatch_weight: tp.Callable[[ScheduledStepCall], tp.Callable[..., tp.Any]] | None = None
    finalize_aux: tp.Callable[[ScheduledStepCall, dict[str, tp.Any] | None], dict[str, tp.Any] | None] | None = None

    def resolve_has_aux(self, call: ScheduledStepCall) -> bool:
        return bool(self.has_aux(call)) if callable(self.has_aux) else bool(self.has_aux)


@dataclasses.dataclass
class _ScheduledValueAndGradCompiler:
    """Per-step lazy compiler/cache for ``spx.jit(schedule=...)`` + ``sxvalue_and_grad``."""

    mesh: MeshLike
    schedule: tp.Any
    batch_argnums: int | tp.Sequence[int] | None
    adapter: ScheduledLossAdapter
    jit_kwargs: dict[str, tp.Any] = dataclasses.field(default_factory=dict)
    cached_key: tuple[tp.Any, ...] | None = None
    cached_value_and_grad: _ScheduledValueAndGradFn | None = None
    cached_microbatch_weight_fn: tp.Callable[..., tp.Any] | None = None

    def get(self, call: ScheduledStepCall) -> _ScheduledValueAndGradFn:
        batch_size = _infer_batch_size(call.batch)
        position_paths = frozenset(
            path
            for path, leaf in tu.tree_flatten_with_path(call.batch)[0]
            if path
            and isinstance(path[-1], tu.DictKey)
            and (path[-1].key == "position_ids" or str(path[-1].key).endswith("_position_ids"))
            and infer_prompt_batch_axis(leaf, batch_size, key=path[-1].key) == 1
        )
        key = (self.adapter.make_cache_key(call), position_paths)
        if self.cached_value_and_grad is not None and self.cached_key == key:
            return self.cached_value_and_grad

        loss_fn = self.adapter.make_loss(call)
        weight_fn = (
            self.adapter.make_microbatch_weight(call) if self.adapter.make_microbatch_weight is not None else None
        )

        def position_layout(batch, *, restore=False):
            if not position_paths:
                return batch
            src, dst = (0, 1) if restore else (1, 0)
            return tu.tree_map_with_path(
                lambda p, leaf: jnp.moveaxis(leaf, src, dst) if p in position_paths else leaf, batch
            )

        scheduled_loss = spx.jit(
            lambda tree, batch: loss_fn(tree, position_layout(batch, restore=True)),
            mesh=self.mesh,
            schedule=self.schedule,
            static_argnums=(),
            batch_argnums=self.batch_argnums,
            **self.jit_kwargs,
        )
        has_aux = self.adapter.resolve_has_aux(call)
        scheduled_vag = spx.sxvalue_and_grad(
            scheduled_loss,
            argnums=0,
            has_aux=has_aux,
            microbatch_weight_fn=(lambda tree, batch: weight_fn(tree, position_layout(batch, restore=True)))
            if weight_fn is not None
            else None,
        )

        def value_and_grad(tree, batch):
            batch = position_layout(batch)
            if has_aux:
                (loss, aux), (gradients,) = scheduled_vag(tree, batch)
                return loss, gradients, aux
            loss, (gradients,) = scheduled_vag(tree, batch)
            return loss, gradients, None

        self.cached_key = key
        self.cached_value_and_grad = value_and_grad
        self.cached_microbatch_weight_fn = weight_fn
        return value_and_grad


def filter_kwargs_for_callable(
    callable_obj: tp.Callable[..., tp.Any], kwargs: collections.abc.Mapping[str, tp.Any]
) -> dict[str, tp.Any]:
    """Filter kwargs so only parameters accepted by ``callable_obj`` are forwarded."""
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if (
        "segment_ids" in kwargs
        and ("input_ids" in kwargs or "inputs_embeds" in kwargs)
        and (has_var_kwargs or "mask_info" in parameters)
    ):
        kwargs = fold_sequence_packing_segments(kwargs)
    if has_var_kwargs:
        return dict(kwargs)
    accepted = set(parameters.keys())
    return {k: v for k, v in kwargs.items() if k in accepted}


def sanitize_model_call_kwargs(kwargs: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """Normalize model call kwargs to avoid incompatible combinations (preferring ``input_ids``)."""
    normalized = fold_sequence_packing_segments(kwargs)
    if normalized.get("input_ids") is not None and normalized.get("inputs_embeds") is not None:
        normalized.pop("inputs_embeds", None)
    return normalized


def register_scheduled_loss_adapter(
    step_fn: tp.Callable[..., tp.Any], adapter: ScheduledLossAdapter
) -> tp.Callable[..., tp.Any]:
    """Bind a :class:`ScheduledLossAdapter` to a trainer step function."""
    _SCHEDULED_LOSS_ADAPTERS[_scheduled_step_key(step_fn)] = adapter
    step_fn.__easydel_scheduled_loss_adapter__ = adapter
    return step_fn


def get_scheduled_loss_adapter(fn: tp.Callable[..., tp.Any]) -> ScheduledLossAdapter | None:
    """Return the :class:`ScheduledLossAdapter` registered for ``fn``, if any."""
    adapter = getattr(fn, "__easydel_scheduled_loss_adapter__", None)
    return adapter if adapter is not None else _SCHEDULED_LOSS_ADAPTERS.get(_scheduled_step_key(fn))


def scheduled_cache_token(value: tp.Any) -> tp.Hashable:
    """Return a stable hashable token for scheduled-loss cache keys."""
    try:
        hash(value)
    except TypeError:
        return id(value)
    return value


def scheduled_loss_cache_key(
    call: ScheduledStepCall,
    *,
    value_fields: collections.abc.Iterable[str] = (),
    object_fields: collections.abc.Iterable[str] = (),
    include_graph: bool = True,
) -> tuple[tp.Any, ...]:
    """Build a cache key for scheduled scalar-loss compilation."""
    pieces: list[tp.Any] = [id(call.state.graphdef), id(call.state.graphother)] if include_graph else []
    pieces.extend(scheduled_cache_token(call.get(name)) for name in value_fields)
    pieces.extend(id(call.get(name)) for name in object_fields)
    return tuple(pieces)


def sync_module_schedule_config(module: tp.Any, schedule: tp.Any) -> None:
    """Keep model-side PP marker generation in sync with the runtime schedule."""
    virtual_stages = getattr(schedule, "virtual_stages_per_rank", None)
    stage_layout = getattr(schedule, "stage_layout", None)
    for cfg in _iter_module_configs(module):
        if callable(virtual_stages) and hasattr(cfg, "pipeline_virtual_stages"):
            cfg.pipeline_virtual_stages = int(virtual_stages())
        if stage_layout is not None and hasattr(cfg, "pipeline_stage_layout"):
            cfg.pipeline_stage_layout = stage_layout


@contextlib.contextmanager
def sync_module_physical_stage_config(module: tp.Any) -> tp.Iterator[None]:
    """Temporarily configure auxiliary forwards for physical PP rank markers."""
    changes: list[tuple[tp.Any, tp.Any]] = []
    for cfg in _iter_module_configs(module):
        if hasattr(cfg, "pipeline_virtual_stages"):
            changes.append((cfg, cfg.pipeline_virtual_stages))
            cfg.pipeline_virtual_stages = 1
    try:
        yield
    finally:
        for cfg, old_val in reversed(changes):
            cfg.pipeline_virtual_stages = old_val


def make_scheduled_state_shell(call: ScheduledStepCall) -> tp.Any:
    """Return a weightless state shell derived from ``call.state`` without pinning live HBM buffers."""
    state = call.state
    replace_fn = getattr(state, "replace", None)
    if not callable(replace_fn):
        return state
    overrides = {
        k: v for k, v in (("step", 0), ("graphstate", None), ("opt_state", None), ("tx", None)) if hasattr(state, k)
    }
    if not overrides:
        return state
    try:
        return replace_fn(**overrides)
    except TypeError:
        for key in ("graphstate", "opt_state", "step", "tx"):
            if key in overrides:
                try:
                    state = state.replace(**{key: overrides[key]})
                except TypeError:
                    pass
        return state


def make_scheduled_module_binder(
    call: ScheduledStepCall,
    *,
    straight_through_field: str = "straight_through_emulator",
    binder_fn: tp.Callable[..., tp.Any] | None = None,
) -> tp.Callable[[tp.Any], tp.Any]:
    """Create a parameter-tree binder closure that never pins ``call`` or live HBM state."""
    schedule = getattr(call, "schedule", None)
    straight_through = call.get(straight_through_field) if hasattr(call, "get") else None

    if binder_fn is not None and binder_fn is not bind_scheduled_module:
        raw_state = getattr(call, "state", None)
        call_shell = ScheduledStepCall(
            step_fn=getattr(call, "step_fn", None),
            state=make_scheduled_state_shell(call) if raw_state is not None else None,
            batch={},
            args=(),
            kwargs={},
            bound_arguments={straight_through_field: straight_through} if straight_through is not None else {},
            schedule=schedule,
        )
        return lambda tree: binder_fn(call_shell, tree)

    state = call.state
    if isinstance(state, EasyDeLState) and type(state).merge is EasyDeLState.merge:
        graphdef, graphother = state.graphdef, state.graphother

        def _bind_module(tree: tp.Any) -> tp.Any:
            if straight_through is not None:
                tree = straight_through(tree)
            other = tu.tree_map(lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x, graphother)
            module = tp.cast("EasyDeLBaseModule", spx.bind(graphdef, tree.merge(other, copy=False)))
            sync_module_schedule_config(module, schedule)
            return module

        return _bind_module

    state_shell = make_scheduled_state_shell(call)

    def _bind_shell(tree: tp.Any) -> tp.Any:
        if straight_through is not None:
            tree = straight_through(tree)
        module = state_shell.merge(tree)
        sync_module_schedule_config(module, schedule)
        return module

    return _bind_shell


def bind_scheduled_module(
    call: ScheduledStepCall, tree: tp.Any, *, straight_through_field: str = "straight_through_emulator"
) -> tp.Any:
    """Merge a scheduled trainable tree and sync its PP marker config."""
    if (straight_through := call.get(straight_through_field)) is not None:
        tree = straight_through(tree)
    module = call.state.merge(tree)
    sync_module_schedule_config(module, call.schedule)
    return module


def constrain_scheduled_batch(
    module: tp.Any, batch: collections.abc.Mapping[str, tp.Any], partition_spec: tp.Any
) -> dict[str, tp.Any]:
    """Apply the standard EasyDeL scheduled batch sharding constraint."""
    return tp.cast(
        dict[str, tp.Any], spx.with_sharding_constraint(dict(batch), partition_spec, mesh=module.mesh, ignore_mpmd=True)
    )


def _aux_leading_batch_size(value: tp.Any) -> int | None:
    for leaf in tu.tree_leaves(value):
        shape = getattr(leaf, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
    return None


def _aux_slice_tree_leading_axis(value: tp.Any, start: int, size: int, full: int) -> tp.Any:
    return _slice_batch_for_scheduled_step(value, full, start, size, dynamic=False)


def _aux_concat_microbatch_outputs(microbatch_outputs: list[tp.Any], chunk: int) -> tp.Any:
    """Reassemble per-microbatch output trees using key-aware batch-axis resolution."""

    def _concat(path, *leaves: tp.Any) -> tp.Any:
        first = leaves[0]
        shape = getattr(first, "shape", None)
        if shape is None:
            return first
        if len(shape) == 0:
            dtype = getattr(first, "dtype", None)
            if dtype is not None and jnp.issubdtype(dtype, jnp.inexact):
                return (sum(jnp.asarray(leaf, jnp.float32) for leaf in leaves) / float(len(leaves))).astype(dtype)
            return first
        key = _path_dict_key(path)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS:
            return first
        axis = infer_prompt_batch_axis(first, chunk, key=key)
        return first if axis is None else jnp.concatenate(leaves, axis=axis)

    return tu.tree_map_with_path(_concat, *microbatch_outputs)


def _evict_scheduled_aux_cache_entry(
    cache_ref: weakref.ReferenceType[collections.abc.MutableMapping[tp.Any, tp.Any]], key: tp.Any
) -> None:
    if (cache := cache_ref()) is not None:
        cache.pop(key, None)


def _try_weakref(obj: tp.Any) -> tuple[bool, tp.Any]:
    try:
        return True, weakref.ref(obj)
    except TypeError:
        return False, obj


def _get_or_attach_aux_cache(obj: tp.Any) -> _BoundedScheduledAuxCache | None:
    cache = getattr(obj, "_easydel_scheduled_aux_cache", None)
    if isinstance(cache, _BoundedScheduledAuxCache):
        return cache
    try:
        cache = _BoundedScheduledAuxCache()
        obj._easydel_scheduled_aux_cache = cache
        return cache
    except (AttributeError, TypeError):
        return None


def _resolve_scheduled_aux_cache(
    fn: tp.Callable[..., tp.Any],
    mesh: MeshLike,
    microbatches: int,
    batch_argnums_t: tuple[int, ...],
    use_workers: bool,
) -> tuple[collections.abc.MutableMapping[tp.Any, tp.Any], tp.Any, tp.Any, bool]:
    tail = (id(mesh), microbatches, batch_argnums_t, use_workers)
    if not isinstance(_SCHEDULED_AUXILIARY_CACHE, _BoundedScheduledAuxCache):
        return _SCHEDULED_AUXILIARY_CACHE, (id(fn), *tail), fn, False
    if (fn_cache := _get_or_attach_aux_cache(fn)) is not None:
        return fn_cache, (None, *tail), fn, True
    bound_self, bound_func = getattr(fn, "__self__", None), getattr(fn, "__func__", None)
    if (
        bound_self is not None
        and bound_func is not None
        and (owner_cache := _get_or_attach_aux_cache(bound_self)) is not None
    ):
        return owner_cache, (id(bound_func), *tail), bound_func, True
    if (mesh_cache := _get_or_attach_aux_cache(mesh)) is not None:
        return mesh_cache, (id(fn), *tail), fn, True
    return _SCHEDULED_AUXILIARY_CACHE, (id(fn), *tail), fn, True


def cached_scheduled_auxiliary(
    fn: tp.Callable[..., tp.Any],
    mesh: MeshLike,
    *,
    microbatches: int = 1,
    batch_argnums: int | tp.Sequence[int] = 1,
    use_workers: bool = True,
) -> tp.Callable[..., tp.Any]:
    """Return a cached regular ``spx.jit`` for non-gradient auxiliary forwards, with optional microbatching."""
    batch_argnums_t = (batch_argnums,) if isinstance(batch_argnums, int) else tuple(int(i) for i in batch_argnums)
    microbatches = max(1, int(microbatches))
    cache_store, key, fn_target, verified = _resolve_scheduled_aux_cache(
        fn, mesh, microbatches, batch_argnums_t, use_workers
    )

    if (cached := cache_store.get(key)) is not None:
        if verified and isinstance(cached, tuple) and len(cached) == 5:
            fn_w, fn_h, mesh_w, mesh_h, cached_callable = cached
            if (fn_h() if fn_w else fn_h) is fn_target and (mesh_h() if mesh_w else mesh_h) is mesh:
                return cached_callable
            cache_store.pop(key, None)
        elif not verified:
            return cached

    def _store(result: tp.Callable[..., tp.Any]) -> tp.Callable[..., tp.Any]:
        if verified:
            fn_w, fn_h = _try_weakref(fn_target)
            mesh_w, mesh_h = _try_weakref(mesh)
            cache_store[key] = (fn_w, fn_h, mesh_w, mesh_h, result)
            try:
                cache_ref = weakref.ref(cache_store)
            except TypeError:
                cache_ref = None
            if cache_ref is not None:
                if mesh_w:
                    weakref.finalize(mesh, _evict_scheduled_aux_cache_entry, cache_ref, key)
                if cache_store is _SCHEDULED_AUXILIARY_CACHE and fn_w:
                    weakref.finalize(fn_target, _evict_scheduled_aux_cache_entry, cache_ref, key)
        else:
            cache_store[key] = result
        return result

    compiled = spx.jit(fn, mesh=mesh)
    if microbatches <= 1 or not batch_argnums_t:
        return _store(compiled)

    @functools.wraps(fn)
    def _microbatched(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        batch_sizes: list[int] = []
        for argnum in batch_argnums_t:
            if argnum >= len(args):
                raise ValueError(
                    f"cached_scheduled_auxiliary: batch_argnums contains {argnum} but only "
                    f"{len(args)} positional argument(s) were passed."
                )
            if (size := _aux_leading_batch_size(args[argnum])) is not None:
                batch_sizes.append(size)
        if not batch_sizes:
            return compiled(*args, **kwargs)
        batch_size = batch_sizes[0]
        if any(s != batch_size for s in batch_sizes):
            raise ValueError(
                f"cached_scheduled_auxiliary: batched arguments must share a leading size; got {tuple(batch_sizes)}."
            )
        if batch_size % microbatches != 0:
            raise ValueError(
                f"cached_scheduled_auxiliary: batch size {batch_size} is not divisible by microbatches {microbatches}."
            )
        chunk = batch_size // microbatches
        arg_batches = [
            tuple(
                _aux_slice_tree_leading_axis(a, mb * chunk, chunk, batch_size) if idx in batch_argnums_t else a
                for idx, a in enumerate(args)
            )
            for mb in range(microbatches)
        ]
        microbatch_outputs: list[tp.Any] | None = None
        used_wavefront = False
        executor = None
        if not kwargs and (executor := _scheduled_aux_pipeline_executor(use_workers=use_workers)) is not None:
            try:
                microbatch_outputs = list(executor.dispatch_many(compiled, arg_batches))
                used_wavefront = True
            except Exception as exc:
                if _SCHED_SECTION_LOG_BUDGET[0] > 0:
                    logger.info(
                        "cached_scheduled_auxiliary: dispatch_many unavailable (%s); using sequential calls", exc
                    )
        if microbatch_outputs is None:
            microbatch_outputs = [compiled(*ab, **kwargs) for ab in arg_batches]
        if _SCHED_SECTION_LOG_BUDGET[0] > 0:
            try:
                if int(jax.process_index()) == 0:
                    logger.info(
                        "cached_scheduled_auxiliary: %d microbatch(es) via %s",
                        microbatches,
                        "MpmdPipelineExecutor.dispatch_many (wavefront)"
                        if used_wavefront
                        else "sequential spx.jit calls",
                    )
                    if used_wavefront and (st := getattr(executor, "last_stats", None)) is not None:
                        logger.info(
                            "  dispatch_many stats: stage_launches=%s queue_wait=%.2fs dispatch=%.2fs "
                            "submit=%.2fs prepare=%.2fs assemble=%.2fs | per-stage assemble_ms=%s execute_ms=%s submit_ms=%s",
                            getattr(st, "stage_launches", None),
                            getattr(st, "queue_wait_time", 0.0) or 0.0,
                            getattr(st, "stage_dispatch_time", 0.0) or 0.0,
                            getattr(st, "submit_time", 0.0) or 0.0,
                            getattr(st, "prepare_time", 0.0) or 0.0,
                            getattr(st, "assemble_time", 0.0) or 0.0,
                            [round(x) for x in (getattr(st, "stage_assemble_times_ms", ()) or ())],
                            [round(x) for x in (getattr(st, "stage_execute_times_ms", ()) or ())],
                            [round(x) for x in (getattr(st, "stage_submit_times_ms", ()) or ())],
                        )
            except Exception:
                pass
        return _aux_concat_microbatch_outputs(microbatch_outputs, chunk)

    return _store(_microbatched)


def stop_gradient_tree(value: tp.Any) -> tp.Any:
    """Stop gradients for array leaves while preserving non-array metadata."""
    return tu.tree_map(lambda leaf: jax.lax.stop_gradient(leaf) if hasattr(leaf, "shape") else leaf, value)


def prepare_scheduled_reference_outputs(
    call: ScheduledStepCall,
    *,
    reference_state_field: str,
    forward_field: str,
    output_to_batch: collections.abc.Mapping[str, str],
    forward_kwargs: collections.abc.Mapping[str, tp.Any] | None = None,
    partition_spec_field: str = "partition_spec",
    skip_field: str | None = None,
    missing_error: str | None = None,
) -> dict[str, tp.Any]:
    """Precompute reference-model outputs as an auxiliary JIT before a scheduled VJP."""
    batch = dict(call.batch)
    if (skip_field is not None and bool(call.get(skip_field, False))) or all(
        k in batch for k in output_to_batch.values()
    ):
        return batch
    reference_state = call.get(reference_state_field)
    forward_fn = call.get(forward_field)
    if reference_state is None or forward_fn is None:
        raise RuntimeError(
            missing_error or f"scheduled MPMD training requires {reference_state_field!r} and {forward_field!r}."
        )
    ref_model = reference_state.model
    ref_model.eval()
    with sync_module_physical_stage_config(ref_model):
        constrained = spx.with_sharding_constraint(
            batch, call.get(partition_spec_field), mesh=ref_model.mesh, ignore_mpmd=True
        )
        ref_forward = cached_scheduled_auxiliary(
            forward_fn, ref_model.mesh, microbatches=getattr(call.schedule, "microbatches", 1), batch_argnums=1
        )
        ref_out = stop_gradient_tree(
            ref_forward(ref_model, constrained, **dict(forward_kwargs))
            if forward_kwargs
            else ref_forward(ref_model, constrained)
        )
    for out_k, batch_k in output_to_batch.items():
        batch[batch_k] = ref_out[out_k]
    return batch


def normalize_generation_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None, *, model_callable: tp.Callable[..., tp.Any] | None = None
) -> dict[str, tp.Any]:
    """Normalize model-side generation kwargs to a stable key set (filling missing keys with ``None``)."""
    normalized = {key: None for key in GENERATION_MODEL_INPUT_KEYS}
    if not kwargs:
        return normalized
    extracted = {k: v for k, v in kwargs.items() if k in normalized and v is not None}
    if model_callable is not None:
        extracted = filter_kwargs_for_callable(model_callable, extracted)
    normalized.update(extracted)
    return normalized


def compact_generation_model_kwargs(kwargs: collections.abc.Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Drop ``None`` leaves from normalized generation model kwargs."""
    return {k: v for k, v in kwargs.items() if v is not None} if kwargs else {}


def _flatten_grouped_multimodal_model_value(key: str, value: tp.Any) -> tp.Any:
    if key not in GROUPED_MULTIMODAL_MODEL_INPUT_KEYS or not hasattr(value, "shape"):
        return value
    if key == "pixel_values" and value.ndim >= 5:
        return jnp.reshape(value, (-1, *value.shape[2:]))
    if key == "pixel_values_videos" and value.ndim >= 6:
        return jnp.reshape(value, (-1, *value.shape[2:]))
    if key in {"image_grid_thw", "video_grid_thw"} and value.ndim >= 3 and value.shape[-1] == 3:
        return jnp.reshape(value, (-1, 3))
    if key in {"image_grid_hws", "image_sizes"} and value.ndim >= 3 and value.shape[-1] == 2:
        return jnp.reshape(value, (-1, 2))
    return value


def _extend_prompt_scoring_value_to_sequence_length(
    key: str, value: tp.Any, *, prompt_length: int | None, target_sequence_length: int | None
) -> tp.Any:
    if (
        key not in PROMPT_SCORING_EXTENSION_KEYS
        or not hasattr(value, "shape")
        or prompt_length is None
        or target_sequence_length is None
        or value.ndim == 0
    ):
        return value
    cur_len = value.shape[-1]
    if cur_len != prompt_length or target_sequence_length <= cur_len:
        return value
    pad_width = [(0, 0)] * (value.ndim - 1) + [(0, target_sequence_length - cur_len)]
    arr = jnp.asarray(value)
    return jnp.pad(
        arr, pad_width, mode="constant", constant_values=0.0 if jnp.issubdtype(arr.dtype, jnp.floating) else 0
    )


def prepare_generation_model_kwargs_for_call(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
    *,
    target_sequence_length: int | None = None,
    prompt_length: int | None = None,
    flatten_grouped_multimodal: bool = True,
) -> dict[str, tp.Any]:
    """Prepare generation kwargs for a model forward call."""
    return {
        key: _extend_prompt_scoring_value_to_sequence_length(
            key,
            _flatten_grouped_multimodal_model_value(key, value) if flatten_grouped_multimodal else value,
            prompt_length=prompt_length,
            target_sequence_length=target_sequence_length,
        )
        for key, value in compact_generation_model_kwargs(kwargs).items()
    }


def strip_prompt_only_scoring_model_kwargs(kwargs: collections.abc.Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Drop prompt-only sequence-control kwargs before full-sequence scoring."""
    compact = compact_generation_model_kwargs(kwargs)
    excluded = (
        PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS - {"visual_pos_masks"}
        if compact.get("deepstack_visual_embeds") is not None and compact.get("visual_pos_masks") is not None
        else PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS
    )
    return {k: v for k, v in compact.items() if k not in excluded}


def extract_generation_model_kwargs(
    batch: collections.abc.Mapping[str, tp.Any] | None, *, model_callable: tp.Callable[..., tp.Any] | None = None
) -> dict[str, tp.Any]:
    """Extract generation-related model inputs from a batch mapping."""
    return compact_generation_model_kwargs(normalize_generation_model_kwargs(batch, model_callable=model_callable))


def validate_prompt_aligned_generation_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None, *, prompt_batch_size: int | None
) -> None:
    """Validate that generation kwargs preserve prompt boundaries for GRPO-style scoring."""
    if prompt_batch_size is None or prompt_batch_size <= 0:
        return
    for key, value in compact_generation_model_kwargs(kwargs).items():
        if (
            key in SHARED_GENERATION_MODEL_INPUT_KEYS
            or infer_prompt_batch_axis(value, prompt_batch_size, key=key) is not None
        ):
            continue
        raise ValueError(
            "GRPO requires prompt-aligned generation kwargs for scoring. "
            f"Got `{key}` with shape {getattr(value, 'shape', None)!r}, which does not expose the prompt batch size "
            f"{prompt_batch_size} on any axis. Raw ragged multimodal inputs are not supported "
            "here; use prompt-batch-aligned embeddings/features or a single aligned item per prompt."
        )


def infer_prompt_batch_axis(value: tp.Any, prompt_batch_size: int | None, *, key: str | None = None) -> int | None:
    """Infer which axis of ``value`` is aligned with the prompt batch."""
    if prompt_batch_size is None or prompt_batch_size <= 0:
        return None
    if isinstance(value, (list, tuple)):
        return 0 if len(value) == prompt_batch_size else None
    shape = getattr(value, "shape", None)
    if not shape:
        return None
    if (
        isinstance(key, str)
        and (key == "position_ids" or key.endswith("_position_ids"))
        and len(shape) >= 3
        and shape[0] == 3
        and shape[1] == prompt_batch_size
    ):
        return 1
    return 0 if shape[0] == prompt_batch_size else None


def repeat_prompt_aligned_model_value(
    value: tp.Any, repeat_factor: int, *, prompt_batch_size: int | None = None, key: str | None = None
) -> tp.Any:
    """Repeat a prompt-aligned model input along its batch axis."""
    if repeat_factor <= 1 or (batch_axis := infer_prompt_batch_axis(value, prompt_batch_size, key=key)) is None:
        return value
    if isinstance(value, list):
        return [item for item in value for _ in range(repeat_factor)]
    if isinstance(value, tuple):
        return tuple(item for item in value for _ in range(repeat_factor))
    return jnp.repeat(jnp.asarray(value), repeat_factor, axis=batch_axis)


def slice_prompt_aligned_model_value(
    value: tp.Any, start: int, end: int, *, prompt_batch_size: int | None = None, key: str | None = None
) -> tp.Any:
    """Slice a prompt-aligned model input along its batch axis."""
    if (batch_axis := infer_prompt_batch_axis(value, prompt_batch_size, key=key)) is None:
        return value
    if isinstance(value, (list, tuple)):
        return value[start:end]
    index = [slice(None)] * value.ndim
    index[batch_axis] = slice(start, end)
    return value[tuple(index)]


def slice_prompt_aligned_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any], start: int, end: int, *, prompt_batch_size: int | None = None
) -> dict[str, tp.Any]:
    """Slice prompt-aligned model kwargs while preserving shared leaves."""
    return {
        k: v
        if (v is None or k in SHARED_GENERATION_MODEL_INPUT_KEYS)
        else slice_prompt_aligned_model_value(v, start, end, prompt_batch_size=prompt_batch_size, key=k)
        for k, v in kwargs.items()
    }


def repeat_prompt_aligned_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None, repeat_factor: int, *, prompt_batch_size: int | None = None
) -> dict[str, tp.Any]:
    """Repeat prompt-aligned model kwargs to match completion-aligned batches."""
    compact = compact_generation_model_kwargs(kwargs)
    if repeat_factor <= 1 or not compact:
        return dict(compact)
    return {
        k: repeat_prompt_aligned_model_value(v, repeat_factor, prompt_batch_size=prompt_batch_size, key=k)
        for k, v in compact.items()
    }


def _ste(x: jax.Array, q: jax.Array) -> jax.Array:
    """Straight-through estimator: ``q`` forward, identity backward."""
    return x + lax.stop_gradient(q.astype(x.dtype) - x)


def _resolve_deprecated_quantization_group_size(
    quantization_group_size: int | None, quantization_block: int | None
) -> int | None:
    if quantization_block is None:
        return quantization_group_size
    warnings.warn(
        "`quantization_block` is deprecated; use `quantization_group_size` instead.", FutureWarning, stacklevel=3
    )
    if quantization_group_size is None:
        return quantization_block
    if quantization_group_size != quantization_block:
        warnings.warn(
            f"Both `quantization_group_size` ({quantization_group_size}) and "
            f"`quantization_block` ({quantization_block}) are set; ignoring `quantization_block`.",
            FutureWarning,
            stacklevel=3,
        )
    return quantization_group_size


def make_default_tensor_straight_through(
    quantization_mode: QuantizationMode,
    quantization_group_size: int | None = None,
    quantization_bits: int | None = None,
    *,
    quantization_block: int | None = None,
) -> tp.Callable[[jax.Array], jax.Array]:
    """Create a per-tensor STE quantization function."""
    quantization_group_size = _resolve_deprecated_quantization_group_size(quantization_group_size, quantization_block)
    if quantization_bits is not None:
        quantization_bits = int(quantization_bits)
    validate_quantization_bits(quantization_mode, quantization_bits)

    from ejkernel.quantization import dequantize as ej_dequantize  # pyright: ignore[reportMissingTypeStubs]
    from ejkernel.quantization import quantize as ej_quantize  # pyright: ignore[reportMissingTypeStubs]

    from easydel.layers.quantization import QuantizationConfig
    from easydel.layers.quantization._configs import resolve_ejkernel_quant_params

    mode, group_size, bits, needs_biases = resolve_ejkernel_quant_params(
        QuantizationConfig(dtype=quantization_mode, group_size=quantization_group_size, bits=quantization_bits)
    )

    def _quantize_dequantize(y: jax.Array) -> jax.Array:
        input_dtype = y.dtype
        if y.ndim == 0:
            return y.astype(input_dtype)
        was_vector = y.ndim == 1
        if was_vector:
            y = y[None, :]
        orig_last = y.shape[-1]
        if orig_last % group_size != 0:
            pad_width = [(0, 0)] * (y.ndim - 1) + [(0, group_size - (orig_last % group_size))]
            y = jnp.pad(y, pad_width, mode="constant", constant_values=0)
        if needs_biases:
            wq, scales, biases = ej_quantize(y, group_size=group_size, bits=bits, mode=mode, axis="col")
        else:
            wq, scales = ej_quantize(y, group_size=group_size, bits=bits, mode=mode, axis="col")
            biases = None
        dq = ej_dequantize(wq, scales, biases, group_size=group_size, bits=bits, mode=mode, axis="col")
        if dq.shape[-1] != orig_last:
            dq = dq[..., :orig_last]
        if was_vector:
            dq = jnp.squeeze(dq, axis=0)
        return dq.astype(input_dtype)

    return lambda x: _ste(x, _quantize_dequantize(x)) if jnp.issubdtype(x.dtype, jnp.floating) else x


def resolve_straight_through_emulator(
    *,
    quantization_mode: QuantizationMode | None,
    quantization_group_size: int | None = None,
    quantization_bits: int | None = None,
    tensor_straight_through: tp.Callable[[jax.Array], jax.Array] | None,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None,
    quantization_block: int | None = None,
) -> tp.Callable[[tp.Any], tp.Any] | None:
    """Resolve the graphstate-level straight-through emulator callable."""
    quantization_group_size = _resolve_deprecated_quantization_group_size(quantization_group_size, quantization_block)
    if straight_through_emulator is not None:
        return straight_through_emulator
    if tensor_straight_through is None and quantization_mode is None:
        return None
    if tensor_straight_through is None:
        tensor_straight_through = make_default_tensor_straight_through(
            quantization_mode, quantization_group_size=quantization_group_size, quantization_bits=quantization_bits
        )
    return lambda graphstate: tu.tree_map(tensor_straight_through, graphstate)


def resolve_total_steps(
    *,
    forced_steps: int | None,
    total_data_len: int | None,
    batch_size: int,
    num_epochs: int,
    gradient_accumulation_steps: int,
    is_train: bool,
) -> int:
    """Resolve total train/eval steps from config and dataset length."""
    if forced_steps is not None:
        return int(forced_steps)
    if total_data_len is None:
        raise ValueError("`total_data_len` must be provided when `forced_steps` is None.")
    if batch_size <= 0:
        raise ValueError("`batch_size` must be > 0.")
    if num_epochs <= 0:
        return 0
    steps = ((total_data_len + batch_size - 1) // batch_size) * num_epochs
    if is_train:
        if gradient_accumulation_steps <= 0:
            raise ValueError("`gradient_accumulation_steps` must be > 0.")
        steps //= gradient_accumulation_steps
    return int(steps)


def _leaf_batch_partition_spec(
    shape: tuple[int, ...], partition_spec: PartitionSpec, axis_sizes: dict[str, int], *, key: str | None = None
) -> PartitionSpec:
    """Pick a rank-aware placement of a trainer (batch, seq, ...) spec for one leaf shape."""
    entries = tuple(partition_spec)
    if not shape or not entries:
        return PartitionSpec()

    def _ways(entry) -> int:
        if entry is None:
            return 1
        names = tuple(entry) if isinstance(entry, (tuple, list)) else (entry,)
        ways = 1
        for name in names:
            ways *= int(axis_sizes.get(name, 1))
        return ways

    def _fit(offset: int) -> PartitionSpec | None:
        placed: list = [None] * offset
        for i in range(len(shape) - offset):
            entry = entries[i] if i < len(entries) else None
            placed.append(entry if entry is not None and int(shape[offset + i]) % _ways(entry) == 0 else None)
        return None if all(e is None for e in placed) else PartitionSpec(*placed)

    if (
        isinstance(key, str)
        and (key == "position_ids" or key.endswith("_position_ids"))
        and len(shape) == 3
        and int(shape[0]) == 3
    ):
        return _fit(1) or PartitionSpec()

    batch_ways = _ways(entries[0])
    if batch_ways and int(shape[0]) % batch_ways == 0 and (spec := _fit(0)) is not None:
        return spec
    if batch_ways and len(shape) >= 3 and int(shape[1]) % batch_ways == 0 and (spec := _fit(1)) is not None:
        return spec
    return PartitionSpec()


def constrain_batch_sharding(
    batch: tp.Any, partition_spec: PartitionSpec | None, *, mesh: tp.Any, ignore_mpmd: bool = True
) -> tp.Any:
    """Apply a trainer batch spec leaf-by-leaf with rank-aware placement."""
    if partition_spec is None:
        return batch
    axis_sizes = {str(name): int(size) for name, size in dict(getattr(mesh, "shape", {}) or {}).items()}

    def _constrain(path: tuple[tp.Any, ...], leaf: tp.Any) -> tp.Any:
        if (shape := getattr(leaf, "shape", None)) is None:
            return leaf
        spec = _leaf_batch_partition_spec(
            tuple(int(d) for d in shape), partition_spec, axis_sizes, key=_path_dict_key(path)
        )
        return spx.with_sharding_constraint(leaf, spec, mesh=mesh, ignore_mpmd=ignore_mpmd)

    return tu.tree_map_with_path(_constrain, batch)


def make_assertions_and_get_sizes(
    batch: dict, gradient_accumulation_steps: int, batch_partition_spec: PartitionSpec | None = None
) -> tuple[int, int, PartitionSpec]:
    """Validate accumulation settings and return ``(batch_size, minibatch_size, batch_partition_spec)``."""
    if gradient_accumulation_steps <= 0:
        raise ValueError("`gradient_accumulation_steps` must be greater than 0.")
    batch_size = _infer_batch_size(batch)
    minibatch_size = batch_size // gradient_accumulation_steps
    if minibatch_size * gradient_accumulation_steps != batch_size:
        raise ValueError("Batch size must be divisible by gradient accumulation steps.")
    if batch_partition_spec is None:
        batch_partition_spec = PartitionSpec(("dp", "fsdp"), "sp")
    return batch_size, minibatch_size, batch_partition_spec


def _normalize_static_argnums(static_argnums: int | tp.Sequence[int] | None) -> tuple[int, ...]:
    if static_argnums is None:
        return ()
    return (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)


def compile_trainer_step(
    fn: tp.Callable[..., tp.Any],
    *,
    mutable: tp.Any = (),
    mesh: MeshLike | None = None,
    schedule: MpMdSchedulers | None = None,
    arguments: tp.Any | None = None,
    in_shardings: tp.Any = _UNSPECIFIED,
    out_shardings: tp.Any = _UNSPECIFIED,
    static_argnums: int | tp.Sequence[int] | None = None,
    static_argnames: str | tp.Iterable[str] | None = None,
    donate_argnums: int | tp.Sequence[int] | None = None,
    donate_argnames: str | tp.Iterable[str] | None = None,
    batch_argnums: int | tp.Sequence[int] | None = None,
    keep_unused: bool = False,
    **jit_kwargs,
) -> tp.Callable[..., tp.Any]:
    """Compile a trainer step with the SpectraX MPMD or SPMD path."""
    if schedule is None and arguments is not None:
        schedule = getattr(arguments, "mpmd_scheduler", None)
    if mesh is not None and not bool(getattr(mesh, "is_mpmd", False)):
        schedule = None
    scheduled_adapter = get_scheduled_loss_adapter(fn) if schedule is not None else None
    compiler_options = getattr(arguments, "xla_compiler_options", None) if arguments is not None else None

    if scheduled_adapter is not None:
        scheduled_jit_kwargs = dict(jit_kwargs)
        if compiler_options:
            scheduled_jit_kwargs.setdefault("compiler_options", dict(compiler_options))
        return _compile_scheduled_training_step(
            step_fn=fn,
            mesh=mesh,
            schedule=schedule,
            batch_argnums=(1,) if batch_argnums is None else batch_argnums,
            static_argnums=static_argnums,
            adapter=scheduled_adapter,
            jit_kwargs=scheduled_jit_kwargs,
        )

    from .batch_placement import release_batch_slot, replicated_batch_slot_spec, wrap_batch_placed

    batch_spec = replicated_batch_slot_spec(arguments, mesh, in_shardings)
    in_shardings = release_batch_slot(in_shardings, batch_spec)

    kwargs = {
        "mutable": mutable,
        "static_argnums": static_argnums,
        "static_argnames": static_argnames,
        "donate_argnums": donate_argnums,
        "donate_argnames": donate_argnames,
        "keep_unused": keep_unused,
        **jit_kwargs,
    }
    if compiler_options:
        kwargs.setdefault("compiler_options", dict(compiler_options))
    if mesh is not None:
        kwargs["mesh"] = mesh
    if in_shardings is not _UNSPECIFIED:
        kwargs["in_shardings"] = in_shardings
    if out_shardings is not _UNSPECIFIED:
        kwargs["out_shardings"] = out_shardings
    compiled = spx.jit(fn, **kwargs)
    compiled.static_argnums_ = _normalize_static_argnums(static_argnums)
    return wrap_batch_placed(compiled, batch_spec, mesh)


def _slice_axis_op(arr: tp.Any, start: tp.Any, size: int, axis: int, *, dynamic: bool) -> tp.Any:
    if dynamic:
        return lax.dynamic_slice_in_dim(arr, start, size, axis=axis)
    return lax.slice_in_dim(arr, start, start + size, axis=axis)


def _slice_batch_for_scheduled_step(
    batch: tp.Any,
    batch_size: int,
    start_index: int,
    minibatch_size: int,
    *,
    dynamic: bool = True,
    prompt_group_size: int | None = None,
) -> tp.Any:
    """Slice each leaf's named batch axis, preserving multimodal position-ID and packed-embed layouts."""
    prompt_batch_size = prompt_minibatch_size = prompt_start = None
    if prompt_group_size is not None and int(prompt_group_size) > 1:
        g = int(prompt_group_size)
        if int(batch_size) % g != 0 or int(minibatch_size) % g != 0:
            raise ValueError(
                f"`prompt_group_size` ({g}) must evenly divide both `batch_size` ({batch_size}) "
                f"and `minibatch_size` ({minibatch_size})."
            )
        prompt_batch_size, prompt_minibatch_size, prompt_start = (
            int(batch_size) // g,
            int(minibatch_size) // g,
            start_index // g,
        )

    packed = (
        slice_packed_embed_leaves(batch, batch_size, start_index if dynamic else int(start_index), minibatch_size)
        if int(minibatch_size) < int(batch_size)
        else {}
    )
    passthrough = (*packed, *PACKED_EMBED_PER_IMAGE_KEYS) if packed else ()

    def _slice_leaf(path, arr):
        if not hasattr(arr, "shape") or len(arr.shape) == 0:
            return arr
        key = _path_dict_key(path)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS or key in passthrough:
            return arr
        if (axis := infer_prompt_batch_axis(arr, batch_size, key=key)) is not None:
            return _slice_axis_op(arr, start_index, minibatch_size, axis, dynamic=dynamic)
        if prompt_batch_size is not None and prompt_minibatch_size is not None:
            if (p_axis := infer_prompt_batch_axis(arr, prompt_batch_size, key=key)) is not None:
                return _slice_axis_op(arr, prompt_start, prompt_minibatch_size, p_axis, dynamic=dynamic)
        return arr

    out = tu.tree_map_with_path(_slice_leaf, batch)
    return {**out, **packed} if packed else out


def _scheduled_step_key(fn: tp.Callable[..., tp.Any]) -> tuple[str, str]:
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "__module__", ""), getattr(fn, "__name__", "")


def _scheduled_step_name(fn: tp.Callable[..., tp.Any]) -> str:
    module, name = _scheduled_step_key(fn)
    return name or module or type(fn).__name__


def _scheduled_terminal_stage_rank(module: tp.Any, schedule: tp.Any) -> int | None:
    """Physical MPMD rank that hosts the terminal (loss) pipeline stage, or ``None``."""
    try:
        mesh = getattr(module, "mesh", None)
        n = getattr(mesh, "mpmd_dim", None)
        if n is None and hasattr(module, "_pipeline_physical_stage_count"):
            n = int(module._pipeline_physical_stage_count())
        if n is None or int(n) <= 1:
            return None
        loc = schedule.terminal_loc(int(n))
        return int(loc[0] if isinstance(loc, (tuple, list)) else loc)
    except Exception:
        return None


def _mpmd_host_replicate_scalar(value: tp.Any) -> tp.Any:
    """Broadcast a terminal-stage scheduled-MPMD scalar to all controller processes."""
    try:
        if int(jax.process_count()) <= 1:
            return value
    except Exception:
        return value
    sharding = getattr(value, "sharding", None)
    if sharding is None:
        return value
    try:
        owner_procs = sorted({int(d.process_index) for d in sharding.device_set})
    except Exception:
        return value
    if not owner_procs:
        return value
    from jax.experimental import multihost_utils

    is_source = int(jax.process_index()) == owner_procs[0]
    local = (
        np.asarray(jax.device_get(value)).astype(np.float32).reshape(()) if is_source else np.zeros((), dtype=np.float32)
    )
    return jnp.asarray(np.asarray(multihost_utils.broadcast_one_to_all(local, is_source=is_source)).reshape(()))


def _stage_local_gradients_finite(gradients: tp.Any) -> bool:
    """Host-side check that every floating leaf of a stage-local gradient tree is finite."""
    groups: dict[tp.Any, jax.Array] = {}
    for leaf in tu.tree_leaves(gradients):
        if not hasattr(leaf, "dtype") or not jnp.issubdtype(leaf.dtype, jnp.inexact):
            continue
        sharding = getattr(leaf, "sharding", None)
        key = frozenset(sharding.device_set) if sharding is not None else None
        flag = jnp.all(jnp.isfinite(leaf))
        groups[key] = flag if key not in groups else jnp.logical_and(groups[key], flag)
    return all(
        bool(jax.device_get(_mpmd_host_replicate_scalar(flag.astype(jnp.float32))) > 0.5) for flag in groups.values()
    )


def _delete_stage_local_gradients(gradients: tp.Any) -> None:
    for leaf in tu.tree_leaves(gradients):
        if callable(delete := getattr(leaf, "delete", None)):
            try:
                delete()
            except Exception:
                pass


def _resolve_scheduled_update_gate(aux: dict[str, tp.Any] | None) -> tuple[dict[str, tp.Any] | None, bool | None]:
    """Pop :data:`SCHEDULED_UPDATE_GATE_KEY` from host-replicated ``aux`` and decide the update."""
    if not aux or SCHEDULED_UPDATE_GATE_KEY not in aux:
        return aux, None
    aux = dict(aux)
    if (value := aux.pop(SCHEDULED_UPDATE_GATE_KEY)) is None:
        return aux, None
    host = float(np.asarray(jax.device_get(value), dtype=np.float64).reshape(()))
    return aux, bool(np.isfinite(host) and host >= 1.0 - _SCHEDULED_UPDATE_GATE_TOLERANCE)


def _apply_stage_local_gradients(
    *,
    state: EasyDeLState,
    gradients: tp.Any,
    loss: jax.Array,
    loss_config: LossConfig | None,
    learning_rate_fn: tp.Any,
    aux: collections.abc.Mapping[str, tp.Any] | None = None,
    update_gate: bool | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Apply stage-local gradients via the optimizer's PP-aware update path."""
    aux = aux or {}
    metrics = update_metrics(
        metrics=LossMetrics(
            loss=loss,
            z_loss=aux.get("z_loss"),
            accuracy=aux.get("accuracy"),
            weight_sum=aux.get("weight_sum"),
            other_metrics={k: v for k, v in aux.items() if k not in {"z_loss", "accuracy", "weight_sum"}},
        ),
        learning_rate_fn=learning_rate_fn,
        step=state.step,
        gradients=None,
    )
    if update_gate is not None:
        metrics = metrics.replace(
            other_metrics={
                **dict(metrics.other_metrics or {}),
                "step_skipped": jnp.asarray(0.0 if update_gate else 1.0, dtype=jnp.float32),
            }
        )
        if not update_gate:
            _delete_stage_local_gradients(gradients)
            return state, metrics
    if loss_config is not None and bool(getattr(loss_config, "skip_nonfinite_updates", False)):
        if not bool(jax.device_get(jnp.isfinite(loss))) or not _stage_local_gradients_finite(gradients):
            return state, metrics
    elif loss_config is not None and bool(getattr(loss_config, "break_on_nan", False)):
        if bool(jax.device_get(jnp.isnan(loss))):
            return state, metrics

    if state.tx is None:
        raise RuntimeError("mpmd_scheduler requires an initialized optimizer transformation.")
    if state.opt_state is None:
        raise RuntimeError("mpmd_scheduler requires initialized optimizer state.")
    apply_stage_local = getattr(state.tx, "apply_gradients_stage_local", None)
    if not callable(apply_stage_local):
        raise RuntimeError(
            "mpmd_scheduler produced stage-local gradients, but the optimizer does not expose "
            "`apply_gradients_stage_local`. Use an eFormer optimizer with PP stage-local support."
        )
    try:
        graphstate, opt_state = apply_stage_local(
            params=state.graphstate,
            grads=gradients,
            opt_state=state.opt_state,
            learning_rate_fn=learning_rate_fn,
            delete_grads=True,
        )
    except NotImplementedError as exc:
        raise RuntimeError(f"Optimizer does not support PP stage-local updates: {exc}") from exc
    return state.replace(step=state.step + 1, graphstate=graphstate, opt_state=opt_state), metrics


def _run_scheduled_value_and_grad(
    *,
    value_and_grad: _ScheduledValueAndGradFn,
    graphstate: tp.Any,
    batch: dict,
    batch_size: int,
    minibatch_size: int,
    microbatch_weight_fn: tp.Callable[..., tp.Any] | None = None,
) -> tuple[jax.Array, tp.Any, tp.Any]:
    """Accumulate scheduled calls using their share of the global objective weight."""
    num_accum_steps = batch_size // minibatch_size
    if num_accum_steps == 1:
        return value_and_grad(graphstate, batch)

    if microbatch_weight_fn is not None:
        weights_f = [
            float(
                jax.device_get(
                    _mpmd_host_replicate_scalar(
                        jnp.asarray(
                            microbatch_weight_fn(
                                graphstate,
                                _slice_batch_for_scheduled_step(batch, batch_size, idx * minibatch_size, minibatch_size),
                            ),
                            jnp.float32,
                        )
                    )
                )
            )
            for idx in range(num_accum_steps)
        ]
        total = sum(w for w in weights_f if w > 0.0)
        scales_f = [w / total if (total > 0.0 and w > 0.0) else 0.0 for w in weights_f]
    else:
        scales_f = [1.0 / float(num_accum_steps)] * num_accum_steps

    def _scale_fp32(x: tp.Any, s: float) -> tp.Any:
        arr = jnp.asarray(x)
        return (arr.astype(jnp.float32) if jnp.issubdtype(arr.dtype, jnp.inexact) else arr) * s

    def _restore(acc: tp.Any, template: tp.Any) -> tp.Any:
        dt = getattr(template, "dtype", None)
        return acc.astype(dt) if dt is not None and jnp.issubdtype(dt, jnp.inexact) else acc

    def _zero_safe(template: tp.Any) -> tp.Any:
        arr = jnp.asarray(template)
        return jnp.where(False, arr, jnp.zeros((), dtype=arr.dtype))

    loss_acc = grad_acc = aux_acc = weight_sum = template_loss = template_grads = template_aux = None
    gate_aux_acc: dict[str, tp.Any] = {}
    uniform_scale = 1.0 / float(num_accum_steps)
    for idx, scale_val in enumerate(scales_f):
        minibatch = _slice_batch_for_scheduled_step(batch, batch_size, idx * minibatch_size, minibatch_size)
        loss_i, grads_i, aux_i = value_and_grad(graphstate, minibatch)
        if template_loss is None:
            template_loss, template_grads, template_aux = loss_i, grads_i, aux_i
        if isinstance(aux_i, collections.abc.Mapping):
            if aux_i.get("weight_sum") is not None:
                count = jnp.asarray(aux_i["weight_sum"], jnp.float32)
                weight_sum = count if weight_sum is None else weight_sum + count
            if scale_val <= 0.0:
                for k, v in aux_i.items():
                    if isinstance(k, str) and k.startswith("grpo_gate_sums/"):
                        sg = _scale_fp32(v, uniform_scale)
                        gate_aux_acc[k] = sg if k not in gate_aux_acc else jnp.add(gate_aux_acc[k], sg)
        if scale_val <= 0.0:
            continue
        sl = _scale_fp32(loss_i, scale_val)
        sg = tu.tree_map(lambda x, s=scale_val: _scale_fp32(x, s), grads_i)
        loss_acc = sl if loss_acc is None else loss_acc + sl
        grad_acc = sg if grad_acc is None else tu.tree_map(jnp.add, grad_acc, sg)
        if aux_i is not None:
            sa = tu.tree_map(lambda x, s=scale_val: _scale_fp32(x, s), aux_i)
            aux_acc = sa if aux_acc is None else tu.tree_map(jnp.add, aux_acc, sa)

    if template_loss is None or template_grads is None:
        raise ValueError("Gradient accumulation produced no minibatches.")
    if loss_acc is None or grad_acc is None:
        loss_acc = _zero_safe(template_loss)
        grad_acc = tu.tree_map(_zero_safe, template_grads)
        if template_aux is not None:
            aux_acc = tu.tree_map(_zero_safe, template_aux)
            if gate_aux_acc and isinstance(aux_acc, collections.abc.Mapping):
                aux_acc = {**aux_acc, **{k: _restore(v, template_aux[k]) for k, v in gate_aux_acc.items()}}
    else:
        loss_acc = _restore(loss_acc, template_loss)
        grad_acc = tu.tree_map(_restore, grad_acc, template_grads)
        if aux_acc is not None and template_aux is not None:
            aux_acc = tu.tree_map(_restore, aux_acc, template_aux)
    if weight_sum is not None and aux_acc is not None:
        aux_acc = {**aux_acc, "weight_sum": weight_sum}
    return loss_acc, grad_acc, aux_acc


def _compile_scheduled_training_step(
    *,
    step_fn: tp.Callable[..., tp.Any],
    mesh: MeshLike | None,
    schedule: tp.Any,
    batch_argnums: int | tp.Sequence[int] | None,
    static_argnums: int | tp.Sequence[int] | None,
    adapter: ScheduledLossAdapter,
    jit_kwargs: dict[str, tp.Any] | None = None,
) -> tp.Callable[..., tp.Any]:
    """Build the scheduled-VJP version of a registered trainer step."""
    if mesh is None:
        raise ValueError("mpmd_scheduler requires compile_trainer_step(..., mesh=...).")
    step_sig = inspect.signature(step_fn)
    compiler = _ScheduledValueAndGradCompiler(
        mesh=mesh,
        schedule=schedule,
        batch_argnums=batch_argnums,
        adapter=adapter,
        jit_kwargs=dict(jit_kwargs or {}),
    )

    def scheduled_training_step(
        state: EasyDeLState,
        batch: collections.abc.Mapping[str, jax.Array],
        *step_args: tp.Any,
        **step_kwargs: tp.Any,
    ) -> tuple[EasyDeLState, LossMetrics]:
        batch = dict(batch)
        bound = step_sig.bind(state, batch, *step_args, **step_kwargs)
        bound.apply_defaults()
        bound_args = dict(bound.arguments)
        batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=bound_args.get("gradient_accumulation_steps", 1),
            batch_partition_spec=bound_args.get("partition_spec"),
        )
        bound_args["batch"] = batch
        bound_args["partition_spec"] = partition_spec
        call = ScheduledStepCall(
            step_fn=step_fn,
            state=state,
            batch=batch,
            args=step_args,
            kwargs=step_kwargs,
            bound_arguments=bound_args,
            schedule=schedule,
        )
        original_call = call
        if adapter.prepare_batch is not None:
            t_prep = time.perf_counter()
            batch = dict(adapter.prepare_batch(call))
            _log_sched_section("prepare_batch (teacher/ref fwd)", t_prep, batch)
            bound_args["batch"] = batch
            call = dataclasses.replace(call, batch=batch, bound_arguments=bound_args)

        value_and_grad = compiler.get(call)
        t_vag = time.perf_counter()
        loss, gradients, aux = _run_scheduled_value_and_grad(
            value_and_grad=value_and_grad,
            graphstate=state.graphstate,
            batch=batch,
            batch_size=batch_size,
            minibatch_size=minibatch_size,
            microbatch_weight_fn=compiler.cached_microbatch_weight_fn,
        )
        _log_sched_section("value_and_grad (student fwd+bwd)", t_vag, (loss, gradients))
        loss = _mpmd_host_replicate_scalar(loss)
        if aux is not None:
            aux = {k: _mpmd_host_replicate_scalar(v) for k, v in dict(aux).items()}
        if adapter.finalize_aux is not None:
            aux = adapter.finalize_aux(original_call, aux)
        aux, update_gate = _resolve_scheduled_update_gate(aux)
        t_opt = time.perf_counter()
        out = _apply_stage_local_gradients(
            state=state,
            gradients=gradients,
            loss=loss,
            loss_config=bound_args.get("loss_config"),
            learning_rate_fn=bound_args.get("learning_rate_fn"),
            aux=aux,
            update_gate=update_gate,
        )
        _log_sched_section("apply_stage_local_gradients (opt)", t_opt, out)
        return out

    scheduled_training_step.__name__ = f"{type(schedule).__name__}_{adapter.name}_{_scheduled_step_name(step_fn)}"
    scheduled_training_step.static_argnums_ = _normalize_static_argnums(static_argnums)
    return scheduled_training_step


def compile_trainer_auxiliary(
    fn: tp.Callable[..., tp.Any],
    *,
    mesh: MeshLike | None = None,
    arguments: tp.Any | None = None,
    in_shardings: tp.Any = _UNSPECIFIED,
    out_shardings: tp.Any = _UNSPECIFIED,
    **jit_kwargs,
) -> tp.Callable[..., tp.Any]:
    """Compile a nested trainer helper through :func:`compile_trainer_step`."""
    return compile_trainer_step(
        fn, mesh=mesh, arguments=arguments, in_shardings=in_shardings, out_shardings=out_shardings, **jit_kwargs
    )


def _infer_batch_size(batch: tp.Any) -> int:
    """Infer batch size from the most common leading dimension in ``batch``."""
    leaves = tu.tree_leaves(batch)
    leading_dims: list[int] = []
    fallback_dims: list[int] = []
    for path, leaf in tu.tree_leaves_with_path(batch):
        shape = tuple(getattr(leaf, "shape", ()) or ())
        if not shape:
            continue
        fallback_dims.append(int(shape[0]))
        key = _path_dict_key(path)
        if key in _NON_BATCH_LEADING_KEYS:
            continue
        leading_dims.append(
            int(shape[1]) if (key == "position_ids" and len(shape) >= 3 and int(shape[0]) == 3) else int(shape[0])
        )
    dims = leading_dims or fallback_dims
    if not dims:
        keys = list(batch.keys())[:8] if isinstance(batch, dict) else "n/a"
        leaf_types = sorted({type(leaf).__name__ for leaf in leaves[:64]})
        raise ValueError(
            "Unable to infer batch size from `batch`; expected at least one array leaf with a leading batch "
            f"dimension. Got batch type={type(batch).__name__}, keys={keys}, num_leaves={len(leaves)}, "
            f"leaf types={leaf_types} — non-array leaves usually mean the dataloader/collator emitted python "
            "lists or raw (untokenized) rows instead of stacked arrays."
        )
    return collections.Counter(dims).most_common(1)[0][0]


def update_metrics(
    metrics: LossMetrics, learning_rate_fn: tp.Callable, step: int | jax.Array, gradients: jax.Array | None
) -> LossMetrics:
    """Update ``metrics`` with current learning rate and gradient norms."""
    if learning_rate_fn is not None:
        metrics.learning_rate = learning_rate_fn(step)
    if gradients is not None:
        grad_norms = tu.tree_map(jnp.linalg.norm, gradients)
        metrics.max_grad_norm = tu.tree_reduce(jnp.maximum, grad_norms)
        metrics.mean_grad_norm = tu.tree_reduce(jnp.add, tu.tree_map(jnp.sum, grad_norms)) / tu.tree_reduce(
            jnp.add, tu.tree_map(jnp.size, grad_norms)
        )
        metrics.grad_norms = grad_norms
    return metrics


def _tree_all_finite(tree: tp.Any) -> jax.Array:
    flags = [
        jnp.all(jnp.isfinite(leaf))
        for leaf in tu.tree_leaves(tree)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.inexact)
    ]
    return functools.reduce(jnp.logical_and, flags) if flags else jnp.asarray(True)


def update_state_respectfully(
    state: EasyDeLState, gradients: jax.Array, loss_config: LossConfig | None, metrics: LossMetrics
) -> EasyDeLState:
    """Apply gradients unless ``loss_config`` guards against NaN or non-finite values."""
    guard_nonfinite = loss_config is not None and bool(getattr(loss_config, "skip_nonfinite_updates", False))
    if FAST_COMPILE and not guard_nonfinite:
        return state.apply_gradients(grads=gradients)
    should_update = jnp.asarray(True)
    if loss_config is not None:
        if guard_nonfinite:
            should_update = jnp.logical_and(jnp.all(jnp.isfinite(metrics.loss)), _tree_all_finite(gradients))
        elif loss_config.break_on_nan:
            should_update = jnp.logical_not(jnp.any(jnp.isnan(metrics.loss)))
    return lax.cond(should_update, lambda sg: sg[0].apply_gradients(grads=sg[1]), lambda sg: sg[0], (state, gradients))


def slice_host_minibatch(batch: tp.Any, batch_size: int, start_index: int, minibatch_size: int) -> tp.Any:
    """Host-side twin of :func:`_slice_batch_for_scheduled_step` for execution-mode accumulation."""
    start, stop = int(start_index), int(start_index) + int(minibatch_size)
    packed: dict[str, tp.Any] = {}
    if int(minibatch_size) < int(batch_size):
        packed = slice_packed_embed_leaves(batch, batch_size, start, minibatch_size)
        for key, value in packed.items():
            sharding = getattr(batch[key], "sharding", None)
            if isinstance(batch[key], jax.Array) and sharding is not None:
                packed[key] = jax.device_put(value, sharding)
    passthrough = (*packed, *PACKED_EMBED_PER_IMAGE_KEYS) if packed else ()

    def _slice_leaf(path, arr):
        if not hasattr(arr, "shape") or len(arr.shape) == 0:
            return arr
        key = _path_dict_key(path)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS or key in passthrough:
            return arr
        if (axis := infer_prompt_batch_axis(arr, batch_size, key=key)) is None:
            return arr
        if isinstance(arr, jax.Array):
            out_arr = lax.slice_in_dim(arr, start, stop, axis=axis)
            sharding = getattr(arr, "sharding", None)
            return out_arr if sharding is None else jax.device_put(out_arr, sharding)
        index = [slice(None)] * arr.ndim
        index[axis] = slice(start, stop)
        return arr[tuple(index)]

    out = tu.tree_map_with_path(_slice_leaf, batch)
    return {**out, **packed} if packed else out


def zero_gradient_accumulator(graphstate: tp.Any) -> dict[str, tp.Any]:
    """Fresh execution-mode accumulator: fp32 zeros shaped like ``graphstate`` plus weight/count scalars."""
    return {
        "grads": tu.tree_map(lambda x: jnp.zeros(tuple(x.shape), jnp.float32), graphstate),
        "weight": jnp.zeros((), jnp.float32),
        "count": jnp.zeros((), jnp.int32),
    }


def accumulate_microbatch(
    accumulator: dict[str, tp.Any],
    graphstate: tp.Any,
    minibatch: tp.Any,
    grad_fn: tp.Callable[[tp.Any, tp.Any], tuple[tuple[jax.Array, tp.Any], tp.Any]],
    microbatch_weight_fn: tp.Callable[[tp.Any, tp.Any], jax.Array] | None,
) -> tuple[dict[str, tp.Any], tp.Any, jax.Array]:
    """Add one microbatch's ``w * grads`` (fp32) into ``accumulator``."""
    weight = (
        jnp.ones((), jnp.float32)
        if microbatch_weight_fn is None
        else jnp.asarray(microbatch_weight_fn(graphstate, minibatch), jnp.float32).reshape(())
    )
    (_, step_metrics), step_grads = grad_fn(graphstate, minibatch)
    grads = tu.tree_map(
        lambda a, g: a + jnp.where(weight > 0, g.astype(jnp.float32) * weight, jnp.float32(0.0)),
        accumulator["grads"],
        step_grads,
    )
    return (
        {"grads": grads, "weight": accumulator["weight"] + weight, "count": accumulator["count"] + 1},
        step_metrics,
        weight,
    )


def fold_microbatch_metrics(acc_metrics: tp.Any, step_metrics: tp.Any, weight: jax.Array) -> tp.Any:
    """Fold one microbatch's metrics as ``acc + w * m`` in fp32; ``LossMetrics.weight_sum`` is summed plainly."""
    weight = jnp.asarray(weight, jnp.float32)
    weighted = lambda s: jnp.where(weight > 0, jnp.asarray(s, jnp.float32) * weight, jnp.float32(0.0))  # noqa: E731
    if acc_metrics is None:
        out = tu.tree_map(weighted, step_metrics)
        prev_ws = jnp.zeros((), jnp.float32)
    else:
        out = tu.tree_map(lambda a, s: a + weighted(s), acc_metrics, step_metrics)
        prev_ws = getattr(acc_metrics, "weight_sum", None)
    if isinstance(step_metrics, LossMetrics) and step_metrics.weight_sum is not None:
        out = out.replace(weight_sum=prev_ws + jnp.asarray(step_metrics.weight_sum, jnp.float32))
    return out


def finalize_accumulation(
    accumulator: dict[str, tp.Any], acc_metrics: tp.Any, graphstate: tp.Any
) -> tuple[tp.Any, tp.Any]:
    """Divide accumulated sums by total weight and cast gradients back to parameter dtypes."""
    total = accumulator["weight"]
    norm = jnp.where(total > 0, total, jnp.float32(1.0))
    grads = tu.tree_map(lambda g, p: (g / norm).astype(p.dtype), accumulator["grads"], graphstate)
    weight_sum = getattr(acc_metrics, "weight_sum", None) if isinstance(acc_metrics, LossMetrics) else None
    metrics = tu.tree_map(lambda m: m / norm, acc_metrics)
    return grads, (metrics.replace(weight_sum=weight_sum) if weight_sum is not None else metrics)


def minibatch_call(
    state: EasyDeLState,
    batch: dict,
    minibatch_size: int,
    grad_fn: tp.Callable[[jax.Array, dict], tuple[jax.Array, LossMetrics]],
    microbatch_weight_fn: tp.Callable[[tp.Any, dict], jax.Array] | None = None,
    prompt_group_size: int | None = None,
) -> tuple[jax.Array, LossMetrics]:
    """Process ``batch`` in microbatch chunks for gradient accumulation using ``jax.lax.scan``."""
    batch_size = _infer_batch_size(batch)
    if minibatch_size <= 0:
        raise ValueError(f"`minibatch_size` must be > 0, got {minibatch_size}.")
    num_accum_steps = batch_size // minibatch_size
    if num_accum_steps * minibatch_size != batch_size:
        raise ValueError(
            f"Batch size ({batch_size}) must be divisible by minibatch_size ({minibatch_size}) for gradient accumulation."
        )
    if num_accum_steps <= 1:
        (_, metrics), gradients = grad_fn(state.graphstate, batch)
        return gradients, metrics  # type: ignore[return-value]

    slice_mb = lambda tree, start_idx: _slice_batch_for_scheduled_step(  # noqa: E731
        tree, batch_size, start_idx, minibatch_size, prompt_group_size=prompt_group_size
    )
    (_, metrics_shape), grads_shape = jax.eval_shape(grad_fn, state.graphstate, slice_mb(batch, 0))
    has_weight_sum = isinstance(metrics_shape, LossMetrics) and metrics_shape.weight_sum is not None
    init_acc: dict[str, tp.Any] = {
        "grads": tu.tree_map(
            lambda x: jnp.zeros(x.shape, jnp.float32 if jnp.issubdtype(x.dtype, jnp.inexact) else x.dtype), grads_shape
        ),
        "metrics": tu.tree_map(lambda x: jnp.zeros(x.shape, jnp.float32), metrics_shape),
    }
    if has_weight_sum:
        init_acc["weight_sum"] = jnp.zeros(metrics_shape.weight_sum.shape, dtype=jnp.float32)

    start_indices = jnp.arange(num_accum_steps, dtype=jnp.int32) * minibatch_size
    if microbatch_weight_fn is None:
        scan_xs: tp.Any = start_indices
        denom = num_accum_steps
    else:
        raw_weights = jax.lax.map(
            lambda s: jnp.asarray(microbatch_weight_fn(state.graphstate, slice_mb(batch, s)), jnp.float32).reshape(()),
            start_indices,
        )
        total_w = jnp.sum(jnp.where(raw_weights > 0, raw_weights, jnp.float32(0.0)))
        safe_total = jnp.where(total_w > 0, total_w, jnp.float32(1.0))
        scales = jnp.where(
            total_w > 0, jnp.where(raw_weights > 0, raw_weights / safe_total, jnp.float32(0.0)), jnp.float32(0.0)
        )
        scan_xs = (start_indices, scales)
        denom = 1

    def _add_scaled(a, x, w):
        if microbatch_weight_fn is None:
            return a + jnp.asarray(x, a.dtype)
        return a + jnp.where(w > 0, jnp.asarray(x, a.dtype) * w.astype(a.dtype), jnp.zeros((), a.dtype))

    def _body(acc, xs):
        start_idx, scale = (xs, None) if microbatch_weight_fn is None else xs
        (_, step_aux), step_grads = grad_fn(state.graphstate, slice_mb(batch, start_idx))
        new_acc = {
            "grads": tu.tree_map(lambda a, g: _add_scaled(a, g, scale), acc["grads"], step_grads),
            "metrics": tu.tree_map(lambda a, m: _add_scaled(a, m, scale), acc["metrics"], step_aux),
        }
        if has_weight_sum:
            new_acc["weight_sum"] = acc["weight_sum"] + jnp.asarray(step_aux.weight_sum, jnp.float32)
        return new_acc, None

    final_acc, _ = jax.lax.scan(_body, init_acc, scan_xs, length=num_accum_steps)

    gradients = tu.tree_map(
        lambda x, s: ((x / denom) if denom != 1 else x).astype(s.dtype), final_acc["grads"], grads_shape
    )
    metrics = tu.tree_map(
        lambda x, s: (
            ((x / denom) if denom != 1 else x).astype(s.dtype)
            if jnp.issubdtype(s.dtype, jnp.inexact)
            else ((x / denom) if denom != 1 else x)
        ),
        final_acc["metrics"],
        metrics_shape,
    )
    if has_weight_sum:
        metrics = metrics.replace(weight_sum=final_acc["weight_sum"])
    return gradients, metrics  # type: ignore[return-value]


def can_dynamic_slice_mapping(mapping: collections.abc.Mapping[str, tp.Any] | None) -> bool:
    """Return whether every non-``None`` entry in ``mapping`` can be sliced inside ``jax.lax.scan``."""
    return not mapping or not any(isinstance(v, (list, tuple)) for v in mapping.values() if v is not None)


def slice_leading_axis(value: jax.Array | None, start: int | jax.Array, size: int, *, dynamic: bool) -> jax.Array | None:
    """Slice ``value`` along axis 0 with static length ``size``, supporting traced scan offsets."""
    if value is None:
        return None
    if dynamic:
        return lax.dynamic_slice_in_dim(value, start, size, axis=0)
    s = int(start)
    return lax.slice_in_dim(value, s, s + int(size), axis=0)


def _fp32_grad_zeros(leaf: tp.Any) -> jax.Array:
    dtype = getattr(leaf, "dtype", None)
    if dtype == jax.dtypes.float0:
        return lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), leaf.shape)
    return jnp.zeros(
        leaf.shape, dtype=jnp.float32 if (dtype is not None and jnp.issubdtype(dtype, jnp.inexact)) else dtype
    )


def _add_grad_leaf(acc_leaf: jax.Array, grad_leaf: jax.Array) -> jax.Array:
    return acc_leaf if acc_leaf.dtype == jax.dtypes.float0 else acc_leaf + grad_leaf.astype(acc_leaf.dtype)


def _cast_grad_leaf(acc_leaf: jax.Array, shape_leaf: tp.Any) -> jax.Array:
    dtype = getattr(shape_leaf, "dtype", None)
    if dtype == jax.dtypes.float0 or dtype is None or not jnp.issubdtype(dtype, jnp.inexact):
        return acc_leaf
    return acc_leaf.astype(dtype)


def _add_f32_tree(acc: tp.Any, delta: tp.Any) -> tp.Any:
    return tu.tree_map(lambda a, d: a + jnp.asarray(d, dtype=jnp.float32), acc, delta)


def scan_chunked_loss(
    *,
    batch_size: int,
    chunk_size: int,
    slice_chunk_fn: tp.Callable[[int | jax.Array, int, bool], tp.Any],
    chunk_loss_fn: tp.Callable[[tp.Any], tuple[jax.Array, tp.Any]],
    init_aux: tp.Any | None = None,
    allow_scan: bool = True,
) -> tuple[jax.Array, tp.Any]:
    """Sum additive per-chunk ``(loss, aux)`` outputs using ``jax.lax.scan`` when allowed."""
    total_rows, size = int(batch_size), int(chunk_size)
    if total_rows <= 0 or size <= 0:
        raise ValueError(f"`batch_size` ({total_rows}) and `chunk_size` ({size}) must both be > 0.")
    num_full, remainder = divmod(total_rows, size)

    if allow_scan and num_full > 1:
        aux_template = jax.eval_shape(chunk_loss_fn, slice_chunk_fn(0, size, False))[1] if init_aux is None else init_aux
        init_carry = {
            "loss": jnp.zeros((), dtype=jnp.float32),
            "aux": tu.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), aux_template),
        }

        def _body(carry, start_idx):
            c_loss, c_aux = chunk_loss_fn(slice_chunk_fn(start_idx, size, True))
            return {
                "loss": carry["loss"] + jnp.asarray(c_loss, jnp.float32),
                "aux": _add_f32_tree(carry["aux"], c_aux),
            }, None

        final_carry, _ = jax.lax.scan(_body, init_carry, jnp.arange(num_full, dtype=jnp.int32) * size, length=num_full)
        if remainder > 0:
            t_loss, t_aux = chunk_loss_fn(slice_chunk_fn(num_full * size, remainder, False))
            final_carry = {
                "loss": final_carry["loss"] + jnp.asarray(t_loss, jnp.float32),
                "aux": _add_f32_tree(final_carry["aux"], t_aux),
            }
        return final_carry["loss"], final_carry["aux"]

    total_loss: jax.Array | None = None
    total_aux: tp.Any = None
    for start in range(0, total_rows, size):
        c_loss, c_aux = chunk_loss_fn(slice_chunk_fn(start, min(size, total_rows - start), False))
        c_loss_f32 = jnp.asarray(c_loss, dtype=jnp.float32)
        if total_loss is None:
            total_loss = c_loss_f32
            total_aux = tu.tree_map(lambda d: jnp.asarray(d, dtype=jnp.float32), c_aux)
        else:
            total_loss = total_loss + c_loss_f32
            total_aux = _add_f32_tree(total_aux, c_aux)
    assert total_loss is not None
    return total_loss, total_aux


def scan_chunked_value_and_grad(
    *,
    tree: tp.Any,
    batch_size: int,
    chunk_size: int,
    slice_chunk_fn: tp.Callable[[int | jax.Array, int, bool], tp.Any],
    chunk_loss_fn: tp.Callable[[tp.Any, tp.Any], tuple[jax.Array, tp.Any]],
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    allow_scan: bool = True,
    allow_int: bool = False,
) -> tuple[tuple[jax.Array, tp.Any], tp.Any]:
    """Compute exact chunk-summed ``((loss, aux), grads)`` via per-chunk VJP inside ``jax.lax.scan``."""
    total_rows, size = int(batch_size), int(chunk_size)
    if total_rows <= 0 or size <= 0:
        raise ValueError(f"`batch_size` ({total_rows}) and `chunk_size` ({size}) must both be > 0.")

    active_tree, ste_vjp = (
        jax.vjp(straight_through_emulator, tree) if straight_through_emulator is not None else (tree, None)
    )
    chunk_vag = jax.value_and_grad(chunk_loss_fn, has_aux=True, allow_int=allow_int)
    num_full, remainder = divmod(total_rows, size)

    if allow_scan and num_full > 1:
        (loss_shape, aux_shape), grads_shape = jax.eval_shape(chunk_vag, active_tree, slice_chunk_fn(0, size, False))
        init_carry = {
            "loss": jnp.zeros(loss_shape.shape, dtype=jnp.float32),
            "aux": tu.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), aux_shape),
            "grads": tu.tree_map(_fp32_grad_zeros, grads_shape),
        }

        def _body(carry, start_idx):
            (c_loss, c_aux), c_grads = chunk_vag(active_tree, slice_chunk_fn(start_idx, size, True))
            return {
                "loss": carry["loss"] + jnp.asarray(c_loss, jnp.float32),
                "aux": _add_f32_tree(carry["aux"], c_aux),
                "grads": tu.tree_map(_add_grad_leaf, carry["grads"], c_grads),
            }, None

        final_carry, _ = jax.lax.scan(_body, init_carry, jnp.arange(num_full, dtype=jnp.int32) * size, length=num_full)
        if remainder > 0:
            (t_loss, t_aux), t_grads = chunk_vag(active_tree, slice_chunk_fn(num_full * size, remainder, False))
            final_carry = {
                "loss": final_carry["loss"] + jnp.asarray(t_loss, jnp.float32),
                "aux": _add_f32_tree(final_carry["aux"], t_aux),
                "grads": tu.tree_map(_add_grad_leaf, final_carry["grads"], t_grads),
            }
        loss_dtype_ref, grads_ref = loss_shape.dtype, grads_shape
        acc_loss, acc_aux, acc_grads = final_carry["loss"], final_carry["aux"], final_carry["grads"]
    else:
        acc_loss = acc_aux = acc_grads = grads_ref = loss_dtype_ref = None
        for start in range(0, total_rows, size):
            (c_loss, c_aux), c_grads = chunk_vag(
                active_tree, slice_chunk_fn(start, min(size, total_rows - start), False)
            )
            if acc_loss is None:
                loss_dtype_ref, grads_ref = c_loss.dtype, c_grads
                acc_loss = jnp.asarray(c_loss, dtype=jnp.float32)
                acc_aux = tu.tree_map(lambda d: jnp.asarray(d, dtype=jnp.float32), c_aux)
                acc_grads = tu.tree_map(
                    lambda g: g.astype(jnp.float32) if jnp.issubdtype(g.dtype, jnp.inexact) else g, c_grads
                )
            else:
                acc_loss = acc_loss + jnp.asarray(c_loss, dtype=jnp.float32)
                acc_aux = _add_f32_tree(acc_aux, c_aux)
                acc_grads = tu.tree_map(_add_grad_leaf, acc_grads, c_grads)
        assert acc_loss is not None

    total_loss = (
        acc_loss.astype(loss_dtype_ref)
        if (loss_dtype_ref is not None and jnp.issubdtype(loss_dtype_ref, jnp.inexact))
        else acc_loss
    )
    grads = tu.tree_map(_cast_grad_leaf, acc_grads, grads_ref)
    if ste_vjp is not None:
        (grads,) = ste_vjp(grads)
    return (total_loss, acc_aux), grads
