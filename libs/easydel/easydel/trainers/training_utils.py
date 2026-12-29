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
"""Utility helpers for compiling and running EasyDeL training/eval steps.

This module hosts the lower-level building blocks used by trainers:

* Quantization helpers and straight-through-estimator emulators for
  low-precision training (``mxfp8``, ``nvfp8``, ``nf4``, ...).
* :func:`compile_trainer_step`, the thin wrapper around ``jax.jit`` /
  ``jax.pjit`` that produces sharded and (optionally) scan-friendly step
  functions.
* Pipeline-parallel scheduling utilities (``scheduled_training_step`` and
  friends) that drive MPMD schedulers.
* Generation kwarg normalization helpers used by every trainer that calls
  into the model's ``generate`` / eSurge entry points.
* Misc utilities such as ``filter_kwargs_for_callable`` for safely
  dispatching to user-supplied reward callables.
"""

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


QuantizationMode = tp.Literal[
    "nf4",
    "affine",
    "mxfp8",
    "nvfp8",
    "mxfp4",
    "nvfp4",
]
AFFINE_SUPPORTED_BITS = frozenset({2, 3, 4, 5, 6, 7, 8})
FIXED_QUANTIZATION_BITS_BY_MODE: dict[QuantizationMode, int] = {
    "nf4": 4,
    "mxfp4": 4,
    "nvfp4": 4,
    "mxfp8": 8,
    "nvfp8": 8,
}


def resolve_mask_prompt(arguments: tp.Any) -> bool:
    """Resolve assistant/completion-only loss options for prompt preprocessing.

    Args:
        arguments: Trainer configuration exposing optional ``assistant_only_loss``
            and ``completion_only_loss`` attributes. An explicitly set completion
            option takes precedence, including when it is False.

    Returns:
        Whether prompt tokens should be excluded from the loss.
    """
    completion_only_loss = getattr(arguments, "completion_only_loss", None)
    if not getattr(arguments, "train_on_inputs", True):
        if completion_only_loss is False:
            raise ValueError("train_on_inputs=False conflicts with completion_only_loss=False.")
        return True
    if completion_only_loss is not None:
        return bool(completion_only_loss)
    return bool(getattr(arguments, "assistant_only_loss", False))


def normalize_completion_masks_and_labels(
    batch: dict[str, tp.Any],
    *,
    assistant_mask_fallback_on_empty: bool = True,
) -> dict[str, tp.Any]:
    """Normalize host-side completion masks and labels in place.

    Assistant masks fill a missing completion mask, and optionally an all-zero
    completion mask (the SFT convention). Completion masks are intersected with
    attention masks; missing labels are then copied from input IDs as int32 with
    excluded tokens set to -100. Existing labels are preserved. When only labels
    containing -100 are provided, recover the completion mask from those labels
    and intersect it with the attention mask.

    Args:
        batch: Host-side batch dictionary to update. Input arrays are not mutated.
        assistant_mask_fallback_on_empty: Whether assistant masks may replace an
            existing all-zero completion mask. Set False to retain speculative
            decoding's existing explicit-empty-mask behavior.

    Returns:
        The same batch dictionary with normalized masks and labels. The consumed
        ``assistant_masks`` key is removed.
    """
    if "assistant_masks" in batch:
        if "completion_mask" not in batch or (
            assistant_mask_fallback_on_empty and not np.asarray(batch["completion_mask"]).any()
        ):
            batch["completion_mask"] = batch["assistant_masks"]
        batch.pop("assistant_masks", None)

    attention_mask = batch.get("attention_mask")
    completion_mask = batch.get("completion_mask")
    if completion_mask is not None:
        completion_mask_np = np.asarray(completion_mask)
        if attention_mask is not None:
            completion_mask_np = completion_mask_np * np.asarray(attention_mask)
        completion_dtype = np.asarray(attention_mask).dtype if attention_mask is not None else completion_mask_np.dtype
        batch["completion_mask"] = completion_mask_np.astype(completion_dtype, copy=False)
        if "labels" not in batch and "input_ids" in batch:
            labels = np.asarray(batch["input_ids"]).astype(np.int32, copy=True)
            labels[completion_mask_np == 0] = -100
            if attention_mask is not None:
                labels[np.asarray(attention_mask) == 0] = -100
            batch["labels"] = labels

    if "labels" in batch and "completion_mask" not in batch:
        labels_np = np.asarray(batch["labels"])
        if (labels_np == -100).any():
            completion_mask_np = (labels_np != -100).astype(np.int32)
            if attention_mask is not None:
                completion_mask_np = completion_mask_np * np.asarray(attention_mask)
            batch["completion_mask"] = completion_mask_np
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
    # Padding alone is insufficient evidence of an input/response boundary on label-only batches.
    # Explicit completion/assistant masks (e.g. keep_end truncation or packed continuation chunks)
    # may legitimately mark every active token in a row as completion.
    if not has_explicit_mask and np.any(active.any(axis=-1) & ~(active & (~keep | (labels == -100))).any(axis=-1)):
        raise ValueError("train_on_inputs=False requires a masked prompt in every nonempty row.")
    labels[~keep] = -100
    batch["labels"] = labels
    return batch


def validate_quantization_bits(quantization_mode: QuantizationMode | None, quantization_bits: int | None) -> None:
    """Validate an optional quantization bit width against its format.

    Args:
        quantization_mode: Quantization format, or None if not selected yet.
        quantization_bits: Optional explicit bit width.

    Raises:
        ValueError: If the bit width is nonpositive or incompatible with the format.
    """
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

SHARED_GENERATION_MODEL_INPUT_KEYS = frozenset(
    {
        "image_max_grid_size",
        "video_max_grid_size",
    }
)

PACKED_EMBED_PER_IMAGE_KEYS = frozenset({"image_grid_thw"})

# Leaves indexed by embed row / image rather than batch row; they must not vote on the batch size.
_NON_BATCH_LEADING_KEYS = frozenset(
    {"image_embeds", "image_embed_positions", "image_embed_mask", *PACKED_EMBED_PER_IMAGE_KEYS}
    | SHARED_GENERATION_MODEL_INPUT_KEYS
)


def slice_packed_embed_leaves(
    batch: tp.Any,
    batch_size: int,
    start_index: tp.Any,
    minibatch_size: int,
) -> dict[str, tp.Any]:
    """Build the packed image-embed leaves of one microbatch of a packed multimodal batch.

    Packed batches carry ``image_embeds`` as a flat ``(E, D)`` buffer ordered by owning batch row and
    zero-padded to a static ``E``. Row ownership comes from ``image_embed_positions[:, 0]`` gated by
    ``image_embed_mask`` or, when those are absent, from per-row counts in ``embed_n_tok``. The
    microbatch keeps the embed rows owned by batch rows ``[start_index, start_index + minibatch_size)``,
    compacted to the front in order and zero-padded back to ``E`` so shapes stay static under jit.
    ``image_embed_positions[:, 0]`` is rebased to the microbatch and ``image_embed_mask`` /
    ``n_real_embeds`` are recomputed. Flat layout only: a window-blocked buffer is compacted to flat.

    Args:
        batch: Batch mapping; anything else yields no packed leaves.
        batch_size: Full batch size.
        start_index: First batch row of the microbatch (may be a traced scalar).
        minibatch_size: Rows per microbatch.

    Returns:
        Replacement leaves keyed by name; empty when the batch carries no packed embeds.

    Raises:
        ValueError: If row ownership markers are present but unusable, or ``embed_n_tok`` counts exceed
            the buffer.
    """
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
    size = int(minibatch_size)
    rows = xp.arange(num_embeds, dtype=xp.int32)
    if use_positions:
        owner = xp.asarray(positions)[:, 0]
        valid = xp.asarray(mask) != 0
    else:
        counts = xp.asarray(n_tok).reshape(int(batch_size), -1).sum(axis=1)
        ends = xp.cumsum(counts, dtype=xp.int32)
        if host and int(ends[-1]) > num_embeds:
            raise ValueError(f"`embed_n_tok` sums to {int(ends[-1])} embed rows but `image_embeds` has {num_embeds}.")
        owner = xp.searchsorted(ends, rows, side="right")
        valid = rows < ends[-1]
    keep = valid & (owner >= start_index) & (owner < start_index + size)

    if host:
        index = np.flatnonzero(keep)
        count = index.size

        def take(leaf):
            out = np.zeros_like(leaf)
            out[:count] = leaf[index]
            return out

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


GROUPED_MULTIMODAL_MODEL_INPUT_KEYS = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "image_grid_hws",
        "image_sizes",
    }
)

PROMPT_SCORING_EXTENSION_KEYS = frozenset(
    {
        "token_type_ids",
        "mm_token_type_ids",
        "pixel_attention_mask",
        "visual_pos_masks",
    }
)

PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS = frozenset(
    {
        "position_ids",
        "cache_position",
        "decoder_position_ids",
        "visual_pos_masks",
        "rope_deltas",
    }
)

_ScheduledLossFn = tp.Callable[[tp.Any, collections.abc.Mapping[str, jax.Array]], jax.Array]
_ScheduledValueAndGradFn = tp.Callable[[tp.Any, dict], tuple[jax.Array, tp.Any, tp.Any]]
_SCHEDULED_LOSS_ADAPTERS: dict[tuple[str, str], ScheduledLossAdapter] = {}
_SCHEDULED_AUXILIARY_CACHE_MAXSIZE = 32


class _BoundedScheduledAuxCache(collections.abc.MutableMapping):
    """Bounded LRU cache for scheduled auxiliary forwards with identity verification.

    Prevents unbounded module-level retention of compiled ``spx.jit`` executables
    and rejects false cache hits from Python ``id()`` reuse.
    """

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
_SCHEDULED_AUX_PIPELINE_EXECUTOR: dict[bool, tp.Any] = {}

SCHEDULED_UPDATE_GATE_KEY = "update_gate"
"""Aux key through which a scheduled loss gates the optimizer update.

A scheduled loss built with ``ScheduledLossAdapter(has_aux=...)`` may put a 0/1 scalar under this
key in its aux mapping, or the adapter's ``finalize_aux`` hook may add it after the per-microbatch
reduction. The scheduled training step pops the value (it never reaches the step metrics) and:

* applies the update when the reduced value is ``>= 1`` (within
  :data:`_SCHEDULED_UPDATE_GATE_TOLERANCE`);
* otherwise leaves parameters, optimizer state and the step counter of every pipeline stage
  unchanged.

Either way the step reports ``step_skipped`` (``0.0`` or ``1.0``). The aux value is reduced with
the same microbatch scales as the loss, so a gate reported per microbatch only stays open when
every weighted microbatch reports ``1``. The decision is taken once on the host from the
host-replicated value, so all pipeline stages (and all controller processes) agree. Losses that
do not report the key behave exactly as before.
"""
_SCHEDULED_UPDATE_GATE_TOLERANCE = 1e-3


def _scheduled_aux_pipeline_executor(use_workers: bool = True) -> tp.Any:
    """Return a cached :class:`spx.MpmdPipelineExecutor` for the auxiliary (teacher/ref) forward.

    Used by :func:`cached_scheduled_auxiliary` to wavefront-overlap the per-microbatch
    forward-only auxiliary MPMD pipeline. ``use_workers=True`` runs one resident daemon worker
    per physical pipeline rank so disjoint stage submeshes actually execute concurrently --
    ``use_workers=False`` (the previous setting) had the wavefront loop ``wait_stage(...)``-block
    on each stage's device output before building the next stage's inputs, so the host could
    never get ahead and the "pipeline" ran ~serially (~196s for a forward-only pass that should
    be ~10-25s). ``dispatch_many`` still wires its deterministic ordered-transport gate through
    to the workers, so multi-controller pair-mesh collectives stay in one global launch order.
    Pass ``use_workers=False`` to select the inline (single-thread) executor.
    Returns ``None`` if the executor cannot be constructed (then the caller falls back to
    plain sequential ``spx.jit`` calls).

    Args:
        use_workers: Whether stage dispatch uses resident rank workers.
    """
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


_SCHED_SECTION_LOG_BUDGET = [36]


def _log_sched_section(label: str, t0: float, block_on: tp.Any = None) -> None:
    """Log how long a scheduled-step section took (wall, after a device sync on ``block_on``)."""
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
    """Frozen snapshot of one trainer step invocation, passed to scheduled-loss adapters.

    When a training step decorated with :func:`compile_trainer_step` is invoked
    under an MPMD pipeline schedule, the wrapper packages the live arguments
    of *that* call into a ``ScheduledStepCall`` and forwards it to the adapter
    registered for the underlying step function (see
    :func:`register_scheduled_loss_adapter`). The adapter uses the snapshot
    to (a) build a *trainer-specific* scalar loss closure consumed by
    ``spx.jit(..., schedule=...)`` / :func:`spx.sxvalue_and_grad`, (b) compute
    a cache key so that repeated calls with the same shape/dtype signature
    reuse the compiled scheduled loss, and (c) optionally rewrite the batch
    that flows into the scheduled loss.

    Instances are frozen and hashable-by-identity; do not mutate the captured
    mappings - the contained pytrees are still live state from the caller.

    Attributes:
        step_fn (Callable[..., Any]): The original (undecorated) trainer step
            function whose adapter is being looked up. Used purely for
            adapter-registry lookups and naming; never invoked from inside
            the adapter.
        state (EasyDeLState): The current trainer state pytree (model graphdef
            + optimizer state + step counter). This is the differentiation
            target the resulting value-and-grad runs against.
        batch (Mapping[str, jax.Array]): The mini-batch dict as passed to the
            step function (may be modified by ``ScheduledLossAdapter.prepare_batch``
            before reaching the compiled loss).
        args (tuple[Any, ...]): The positional arguments the wrapper received,
            preserved verbatim so adapters can access trailer args (e.g.
            optional reference logps).
        kwargs (Mapping[str, Any]): The keyword arguments the wrapper received,
            preserved verbatim alongside ``args``.
        bound_arguments (Mapping[str, Any]): A flat ``name -> value`` mapping
            produced by binding ``args`` / ``kwargs`` against the wrapped
            step function's signature. Use :meth:`get` for safe lookup of
            optional parameters.
        schedule (Any): The active MPMD schedule object (typically an
            ``MpMdSchedulers`` instance) under which the scheduled loss will
            be compiled. Adapters use this to specialize compilation (e.g.
            change pipeline microbatch handling).
    """

    step_fn: tp.Callable[..., tp.Any]
    state: EasyDeLState
    batch: collections.abc.Mapping[str, jax.Array]
    args: tuple[tp.Any, ...]
    kwargs: collections.abc.Mapping[str, tp.Any]
    bound_arguments: collections.abc.Mapping[str, tp.Any]
    schedule: tp.Any

    def get(self, name: str, default: tp.Any = None) -> tp.Any:
        """Look up a bound argument by name.

        Args:
            name: The argument name as it appears in the original step
                function signature.
            default: Returned when ``name`` is not present in
                ``bound_arguments``.

        Returns:
            The bound argument value or ``default``.
        """
        return self.bound_arguments.get(name, default)


@dataclasses.dataclass(frozen=True)
class ScheduledLossAdapter:
    """Trainer-specific glue between a step function and ``spx.jit(schedule=...)``.

    A ``ScheduledLossAdapter`` is registered once per *step function flavor*
    (SFT, DPO, KTO, GRPO, …) via :func:`register_scheduled_loss_adapter`, and
    is consulted by :func:`_compile_scheduled_training_step` whenever that
    step function is compiled under a non-trivial MPMD schedule.

    The adapter must satisfy three responsibilities, modelled as the three
    callable fields below:

    1. **Build a scalar loss** the SpectraX scheduler can differentiate. The
       loss is what will be compiled with ``spx.jit(loss, schedule=...)`` and
       passed to :func:`spx.sxvalue_and_grad`, so it must take exactly
       ``(state_tree, batch_dict) -> scalar`` regardless of the underlying
       trainer's richer step signature.
    2. **Produce a cache key**. The compiled scheduled value-and-grad is
       expensive; the key returned here decides when it is safe to reuse the
       cached compilation versus retrace. Include any tensor shapes/dtypes
       and trainer flags that change the loss closure.
    3. **Optionally rewrite the batch**. If the trainer needs to inject extra
       tensors (reference logps, scheduling masks, …) before the compiled
       loss sees the batch, ``prepare_batch`` returns the modified mapping;
       the original ``batch`` on :class:`ScheduledStepCall` is left untouched.

    Adapters are stored in the module-level ``_SCHEDULED_LOSS_ADAPTERS``
    registry keyed by ``(module, qualname)`` of the step function.

    Attributes:
        name (str): Short, human-readable adapter tag (``"sft"``, ``"dpo"``,
            ``"grpo"``, …). Embedded into the generated step function's
            ``__name__`` for traceability in profiles and logs.
        make_loss (Callable[[ScheduledStepCall], _ScheduledLossFn]): Factory
            that, given the live call context, returns the scalar
            ``(tree, batch) -> jax.Array`` loss closure to be JIT-compiled
            under the schedule.
        make_cache_key (Callable[[ScheduledStepCall], tuple[Any, ...]]):
            Factory that returns a hashable cache key derived from the call
            context. Two calls returning equal keys must be safe to share
            the same compiled loss.
        prepare_batch (Callable[[ScheduledStepCall], Mapping[str, jax.Array]] | None):
            Optional pre-processor invoked on every call to produce the
            mapping that flows into the compiled loss. ``None`` means the
            untouched ``ScheduledStepCall.batch`` is forwarded as-is.
        has_aux (bool): When ``True``, ``make_loss`` builds a closure that
            returns ``(loss, aux_dict)`` where ``aux_dict`` maps metric
            names (e.g. ``"z_loss"``, ``"accuracy"``) to scalar arrays
            computed in the terminal pipeline stage. The scheduled VJP
            reduces them across microbatches with the same weights as the
            loss and threads them into the step's :class:`LossMetrics`.
            May also be a callable ``(ScheduledStepCall) -> bool`` deciding
            this per call (it must agree with ``make_loss`` for that call and
            the decision must be covered by ``make_cache_key``).
        finalize_aux (Callable | None): Optional host-side hook
            ``(ScheduledStepCall, aux) -> aux`` applied to the reduced,
            host-replicated aux mapping before metrics are built. It receives
            the call as seen *before* ``prepare_batch`` (the trainer's own
            batch, including host-only flags ``prepare_batch`` may strip from
            the pipelined inputs). Use it to
            turn additive per-microbatch sums into whole-batch statistics and,
            optionally, to set :data:`SCHEDULED_UPDATE_GATE_KEY`.
        make_microbatch_weight (Callable | None): Optional factory that,
            given the call context, returns a ``(tree, batch) -> Array``
            callable yielding one microbatch's scalar loss weight (its
            valid-token count for token-mean losses). When provided, the
            scheduled loss/gradients become the weight-weighted global
            mean over microbatches - matching the non-pipelined (SPMD)
            estimator instead of the uniform mean-of-means.
    """

    name: str
    make_loss: tp.Callable[[ScheduledStepCall], _ScheduledLossFn]
    make_cache_key: tp.Callable[[ScheduledStepCall], tuple[tp.Any, ...]]
    prepare_batch: tp.Callable[[ScheduledStepCall], collections.abc.Mapping[str, jax.Array]] | None = None
    has_aux: bool | tp.Callable[[ScheduledStepCall], bool] = False
    make_microbatch_weight: tp.Callable[[ScheduledStepCall], tp.Callable[..., tp.Any]] | None = None
    finalize_aux: tp.Callable[[ScheduledStepCall, dict[str, tp.Any] | None], dict[str, tp.Any] | None] | None = None

    def resolve_has_aux(self, call: ScheduledStepCall) -> bool:
        """Return whether the loss built for ``call`` returns ``(loss, aux)``."""
        if callable(self.has_aux):
            return bool(self.has_aux(call))
        return bool(self.has_aux)


@dataclasses.dataclass
class _ScheduledValueAndGradCompiler:
    """Per-step lazy compiler/cache for ``spx.jit(schedule=...)`` + ``sxvalue_and_grad``.

    One instance is created inside the closure of each scheduled training step
    produced by :func:`_compile_scheduled_training_step`. On every call the
    instance asks its adapter for a cache key built from the current
    :class:`ScheduledStepCall`; if that key matches the previously seen one,
    the cached compiled value-and-grad function is reused directly. Otherwise
    the compiler:

    1. Asks the adapter to materialise the scalar loss closure.
    2. Compiles it through ``spx.jit`` with the step's mesh, MPMD schedule,
       and ``batch_argnums`` (so the scheduler knows which positional argument
       carries the per-microbatch tensors).
    3. Wraps the compiled function with :func:`spx.sxvalue_and_grad` against
       the state tree (``argnums=0``) and stores it for future reuse.

    The class is mutable on purpose - mutation is the cache update. There is
    no thread safety here because each compiler lives behind a single
    ``scheduled_training_step`` closure that is invoked sequentially by the
    trainer loop.

    Attributes:
        mesh (MeshLike): Spectrax/JAX mesh the compiled loss runs on.
            Forwarded to ``spx.jit``.
        schedule (Any): MPMD schedule object passed to ``spx.jit(..., schedule=...)``.
        batch_argnums (int | Sequence[int] | None): Positional indices of the
            scheduled-loss arguments that carry per-microbatch data. ``None``
            disables microbatch slicing.
        adapter (ScheduledLossAdapter): Trainer-specific adapter used to build
            both the loss closure and the cache key.
        cached_key (tuple[Any, ...] | None): Last cache key returned by
            ``adapter.make_cache_key``. ``None`` until the first compilation.
        cached_value_and_grad (_ScheduledValueAndGradFn | None): Last
            compiled ``(tree, batch) -> (loss, gradients)`` function. ``None``
            until the first compilation; reused while ``cached_key`` matches.
    """

    mesh: MeshLike
    schedule: tp.Any
    batch_argnums: int | tp.Sequence[int] | None
    adapter: ScheduledLossAdapter
    jit_kwargs: dict[str, tp.Any] = dataclasses.field(default_factory=dict)
    cached_key: tuple[tp.Any, ...] | None = None
    cached_value_and_grad: _ScheduledValueAndGradFn | None = None
    cached_microbatch_weight_fn: tp.Callable[..., tp.Any] | None = None

    def get(self, call: ScheduledStepCall) -> _ScheduledValueAndGradFn:
        """Return a cached scheduled value-and-grad callable for ``call``.

        On a cache miss, builds a fresh ``spx.jit``-compiled loss with the
        configured schedule and wraps it in :func:`spx.sxvalue_and_grad`.
        Subsequent calls with the same adapter cache key and multimodal
        ``position_ids`` layout reuse the existing compiled callable.

        Args:
            call: The current scheduled step call context.

        Returns:
            A function ``(tree, batch) -> (loss, gradients)`` ready to be
            applied by the trainer.
        """
        # The generic pipeline runtime splits leading batch axes. Transport
        # multimodal (3, B, S) positions as (B, 3, S), then restore the model's
        # public layout inside the scheduled loss / weight closures. This also
        # disambiguates B == 3 without teaching SpectraX model-specific keys.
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
        weight_fn = None
        if self.adapter.make_microbatch_weight is not None:
            weight_fn = self.adapter.make_microbatch_weight(call)

        def position_layout(batch, *, restore=False):
            if not position_paths:
                return batch
            source, target = (0, 1) if restore else (1, 0)
            return tu.tree_map_with_path(
                lambda path, leaf: jnp.moveaxis(leaf, source, target) if path in position_paths else leaf,
                batch,
            )

        def pipeline_loss(tree, batch):
            return loss_fn(tree, position_layout(batch, restore=True))

        def pipeline_weight(tree, batch):
            return weight_fn(tree, position_layout(batch, restore=True))

        scheduled_loss = spx.jit(
            pipeline_loss,
            mesh=self.mesh,
            schedule=self.schedule,
            static_argnums=(),
            batch_argnums=self.batch_argnums,
            **self.jit_kwargs,
        )
        has_aux = self.adapter.resolve_has_aux(call)
        scheduled_value_and_grad = spx.sxvalue_and_grad(
            scheduled_loss,
            argnums=0,
            has_aux=has_aux,
            microbatch_weight_fn=pipeline_weight if weight_fn is not None else None,
        )

        def value_and_grad(tree, batch):
            """Run the scheduled value-and-grad and unwrap the gradient tuple.

            Args:
                tree: The state pytree to differentiate against.
                batch: The minibatch dictionary forwarded to the loss.

            Returns:
                A ``(loss, gradients, aux)`` tuple where ``gradients``
                matches the structure of ``tree`` and ``aux`` is the
                adapter's auxiliary-metric mapping (``None`` without
                ``has_aux``).
            """
            batch = position_layout(batch)
            if has_aux:
                (loss, aux), (gradients,) = scheduled_value_and_grad(tree, batch)
                return loss, gradients, aux
            loss, (gradients,) = scheduled_value_and_grad(tree, batch)
            return loss, gradients, None

        self.cached_key = key
        self.cached_value_and_grad = value_and_grad
        self.cached_microbatch_weight_fn = weight_fn
        return value_and_grad


def filter_kwargs_for_callable(
    callable_obj: tp.Callable[..., tp.Any],
    kwargs: collections.abc.Mapping[str, tp.Any],
) -> dict[str, tp.Any]:
    """Filter kwargs so only parameters accepted by ``callable_obj`` are forwarded.

    This prevents runtime failures when dataset batches carry auxiliary metadata
    fields (for example preference scores) that a model forward signature does
    not accept.
    """
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return dict(kwargs)

    parameters = signature.parameters
    has_var_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    model_like_packed_call = (
        "segment_ids" in kwargs
        and ("input_ids" in kwargs or "inputs_embeds" in kwargs)
        and (has_var_kwargs or "mask_info" in parameters)
    )
    if model_like_packed_call:
        kwargs = fold_sequence_packing_segments(kwargs)

    if has_var_kwargs:
        return dict(kwargs)

    accepted_keys = set(parameters.keys())
    return {key: value for key, value in kwargs.items() if key in accepted_keys}


def sanitize_model_call_kwargs(kwargs: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """Normalize model call kwargs to avoid known incompatible combinations.

    Causal LM forwards generally accept either ``input_ids`` or ``inputs_embeds``,
    but not both at the same time. Prefer token IDs when both are present.
    """
    normalized_kwargs = fold_sequence_packing_segments(kwargs)
    if normalized_kwargs.get("input_ids", None) is not None and normalized_kwargs.get("inputs_embeds", None) is not None:
        normalized_kwargs.pop("inputs_embeds", None)
    return normalized_kwargs


def register_scheduled_loss_adapter(
    step_fn: tp.Callable[..., tp.Any],
    adapter: ScheduledLossAdapter,
) -> tp.Callable[..., tp.Any]:
    """Bind a :class:`ScheduledLossAdapter` to a trainer step function.

    The registry maintained here lets :func:`_compile_scheduled_training_step`
    discover, given a raw step function, how to build the scalar loss that
    SpectraX's scheduled VJP needs. Concretely the adapter is the
    *trainer-specific* piece (DPO/KTO/PPO/SFT/...) that knows how to:

    * project the live ``state``/``batch`` into a
      ``(tree, batch) -> jax.Array`` scalar loss closure,
    * build a hashable cache key so equivalent calls reuse the compiled
      ``spx.jit(..., schedule=...)`` artifact, and
    * optionally pre-process the batch before it reaches the compiled loss.

    Everything else - gradient accumulation, scheduled VJP, stage-local
    gradient placement, and the optimizer update - stays in the shared
    pipeline-parallel path and is *not* the adapter's concern.

    Registration writes to two locations so lookups via
    :func:`get_scheduled_loss_adapter` succeed regardless of how the caller
    holds the function:

    1. The module-level ``_SCHEDULED_LOSS_ADAPTERS`` dict, keyed by
       ``(module, qualname)`` of ``step_fn``. This survives even when
       ``step_fn`` is wrapped or copied later.
    2. The function attribute ``step_fn.__easydel_scheduled_loss_adapter__``,
       a fast-path direct pointer used when the caller still has the
       original object.

    The function is intentionally usable as a decorator factory (returns
    ``step_fn`` unchanged) so trainers can write
    ``register_scheduled_loss_adapter(step_fn=step_fn, adapter=adapter)`` at
    module import time.

    Args:
        step_fn (Callable[..., Any]): The trainer's raw, unwrapped step
            function (e.g. the SFT ``training_step``, DPO ``training_step``,
            …) that will later be compiled under an MPMD schedule. Used only
            for registry-key derivation and attribute attachment; never
            invoked by this function.
        adapter (ScheduledLossAdapter): The trainer-specific adapter that
            knows how to materialise a scalar loss / cache key / batch
            override from a live :class:`ScheduledStepCall`. Stored by
            reference, so the caller must not mutate it after registration.

    Returns:
        Callable[..., Any]: The same ``step_fn`` object passed in,
        unmodified except for the freshly-attached
        ``__easydel_scheduled_loss_adapter__`` attribute. Returning
        ``step_fn`` lets this function be chained or used as a decorator.
    """

    _SCHEDULED_LOSS_ADAPTERS[_scheduled_step_key(step_fn)] = adapter
    step_fn.__easydel_scheduled_loss_adapter__ = adapter
    return step_fn


def get_scheduled_loss_adapter(fn: tp.Callable[..., tp.Any]) -> ScheduledLossAdapter | None:
    """Return the :class:`ScheduledLossAdapter` registered for ``fn``, if any.

    Adapters can be attached either directly via the
    ``__easydel_scheduled_loss_adapter__`` attribute or through
    :func:`register_scheduled_loss_adapter`.  Both lookup paths are
    consulted.

    Args:
        fn: A trainer step callable.

    Returns:
        The associated adapter, or ``None`` when none has been registered.
    """
    adapter = getattr(fn, "__easydel_scheduled_loss_adapter__", None)
    if adapter is not None:
        return adapter
    return _SCHEDULED_LOSS_ADAPTERS.get(_scheduled_step_key(fn))


def scheduled_cache_token(value: tp.Any) -> tp.Hashable:
    """Return a stable token for scheduled-loss cache keys."""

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
    """Build a cache key for scheduled scalar-loss compilation.

    ``value_fields`` are hashed by value when possible, while
    ``object_fields`` are keyed by identity.  This keeps trainer adapters from
    open-coding the same graph/config/function identity tuple.
    """

    pieces: list[tp.Any] = []
    if include_graph:
        pieces.extend((id(call.state.graphdef), id(call.state.graphother)))
    pieces.extend(scheduled_cache_token(call.get(name)) for name in value_fields)
    pieces.extend(id(call.get(name)) for name in object_fields)
    return tuple(pieces)


def _sync_schedule_config(config: tp.Any, schedule: tp.Any, seen: set[int]) -> None:
    """Keep a config and its nested sub-configs aligned with the runtime schedule."""
    if config is None:
        return
    config_id = id(config)
    if config_id in seen:
        return
    seen.add(config_id)

    virtual_stages = getattr(schedule, "virtual_stages_per_rank", None)
    if callable(virtual_stages) and hasattr(config, "pipeline_virtual_stages"):
        config.pipeline_virtual_stages = int(virtual_stages())
    stage_layout = getattr(schedule, "stage_layout", None)
    if stage_layout is not None and hasattr(config, "pipeline_stage_layout"):
        config.pipeline_stage_layout = stage_layout

    for attr_name in ("text_config", "vision_config", "encoder_config", "decoder_config"):
        _sync_schedule_config(getattr(config, attr_name, None), schedule, seen)


def sync_module_schedule_config(module: tp.Any, schedule: tp.Any) -> None:
    """Keep model-side PP marker generation in sync with the runtime schedule."""
    _sync_schedule_config(getattr(module, "config", None), schedule, set())

    for attr_name in ("model", "base_model", "language_model", "visual"):
        child = getattr(module, attr_name, None)
        _sync_schedule_config(getattr(child, "config", None), schedule, set())


def _sync_physical_stage_config(
    config: tp.Any,
    seen: set[int],
    changes: list[tuple[tp.Any, tp.Any]],
) -> None:
    """Keep auxiliary regular MPMD forwards on physical PP stage markers."""
    if config is None:
        return
    config_id = id(config)
    if config_id in seen:
        return
    seen.add(config_id)

    if hasattr(config, "pipeline_virtual_stages"):
        changes.append((config, config.pipeline_virtual_stages))
        config.pipeline_virtual_stages = 1

    for attr_name in ("text_config", "vision_config", "encoder_config", "decoder_config"):
        _sync_physical_stage_config(getattr(config, attr_name, None), seen, changes)


@contextlib.contextmanager
def sync_module_physical_stage_config(module: tp.Any) -> tp.Iterator[None]:
    """Temporarily configure auxiliary forwards for physical PP rank markers.

    Scheduled train losses use ``sync_module_schedule_config`` so virtual-stage
    schedules emit ``pp * V`` logical markers. Auxiliary forwards compiled as a
    regular ``spx.jit`` do not pass ``schedule=...`` and must therefore emit
    exactly ``pp`` physical-rank markers. The original config values are
    restored after the auxiliary call.
    """
    changes: list[tuple[tp.Any, tp.Any]] = []
    _sync_physical_stage_config(getattr(module, "config", None), set(), changes)

    for attr_name in ("model", "base_model", "language_model", "visual"):
        child = getattr(module, attr_name, None)
        _sync_physical_stage_config(getattr(child, "config", None), set(), changes)
    try:
        yield
    finally:
        for config, old_value in reversed(changes):
            config.pipeline_virtual_stages = old_value


def make_scheduled_state_shell(call: ScheduledStepCall) -> tp.Any:
    """Return a weightless state shell derived from ``call.state``.

    Replaces live device-resident leaves (``graphstate``, ``opt_state``, ``step``)
    and ``tx`` on ``call.state`` so cached scheduled-loss closures can call
    ``state_shell.replace(graphstate=tree)`` without pinning Step-0 parameters,
    optimizer buffers, or the full :class:`ScheduledStepCall` in HBM.

    Args:
        call: Live :class:`ScheduledStepCall` for the step being compiled.

    Returns:
        A lightweight state shell retaining only static graph metadata
        (``graphdef``, ``graphother``, ``apply_fn``, ``esurge_cache_scope_key``).
    """
    state = call.state
    replace_fn = getattr(state, "replace", None)
    if callable(replace_fn):
        overrides: dict[str, tp.Any] = {}
        if hasattr(state, "step"):
            overrides["step"] = 0
        if hasattr(state, "graphstate"):
            overrides["graphstate"] = None
        if hasattr(state, "opt_state"):
            overrides["opt_state"] = None
        if hasattr(state, "tx"):
            overrides["tx"] = None
        if overrides:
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
    return state


def make_scheduled_module_binder(
    call: ScheduledStepCall,
    *,
    straight_through_field: str = "straight_through_emulator",
    binder_fn: tp.Callable[..., tp.Any] | None = None,
) -> tp.Callable[[tp.Any], tp.Any]:
    """Create a parameter-tree binder closure that never pins ``call`` or live HBM state.

    Captures only the static ``(graphdef, graphother, schedule, straight_through_emulator)``
    metadata needed to materialize a module from a traced parameter ``tree`` inside a
    cached MPMD scheduled-loss closure. Unlike calling :func:`bind_scheduled_module`
    directly with ``call`` inside ``scheduled_loss``, the returned binder holds zero
    references to ``call``, ``call.state``, ``call.state.graphstate``,
    ``call.state.opt_state``, or ``call.batch``.

    Args:
        call: Live :class:`ScheduledStepCall` for the step being compiled.
        straight_through_field: Name of the bound argument supplying an optional
            straight-through quantization emulator callable.
        binder_fn: Optional module-level ``bind_scheduled_module`` reference from
            the caller's module. When left as ``None`` or equal to
            :func:`bind_scheduled_module`, the fast zero-pinning path is used.
            When monkeypatched in tests to a custom callable, delegates to
            ``binder_fn`` with a weightless :class:`ScheduledStepCall` shell.

    Returns:
        Callable ``(tree) -> module`` that merges ``tree`` and syncs the
        module's pipeline-stage schedule config.
    """
    schedule = getattr(call, "schedule", None)
    straight_through = call.get(straight_through_field) if hasattr(call, "get") else None

    if binder_fn is not None and binder_fn is not bind_scheduled_module:
        raw_state = getattr(call, "state", None)
        state_shell = make_scheduled_state_shell(call) if raw_state is not None else None
        call_shell = ScheduledStepCall(
            step_fn=getattr(call, "step_fn", None),
            state=state_shell,
            batch={},
            args=(),
            kwargs={},
            bound_arguments={},
            schedule=schedule,
        )

        def _bind_override(tree: tp.Any) -> tp.Any:
            if straight_through is not None:
                tree = straight_through(tree)
            return binder_fn(call_shell, tree)

        return _bind_override

    state = call.state
    if isinstance(state, EasyDeLState) and type(state).merge is EasyDeLState.merge:
        graphdef = state.graphdef
        graphother = state.graphother

        def _bind_module(tree: tp.Any) -> tp.Any:
            if straight_through is not None:
                tree = straight_through(tree)
            other = jax.tree_util.tree_map(
                lambda x: jax.lax.stop_gradient(x) if hasattr(x, "shape") else x,
                graphother,
            )
            full_state = tree.merge(other, copy=False)
            module = tp.cast("EasyDeLBaseModule", spx.bind(graphdef, full_state))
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
    call: ScheduledStepCall,
    tree: tp.Any,
    *,
    straight_through_field: str = "straight_through_emulator",
) -> tp.Any:
    """Merge a scheduled trainable tree and sync its PP marker config.

    Materialises the model module from the scheduled-step state tree,
    applying an optional straight-through quantization emulator and
    synchronising the resulting module's pipeline-stage configuration
    with the active MPMD schedule so subsequent stage markers match.

    Note:
        Scheduled-loss adapters whose returned closures are cached across steps
        should build a binder once outside ``scheduled_loss`` via
        :func:`make_scheduled_module_binder` rather than closing over ``call``.

    Args:
        call: Live :class:`ScheduledStepCall` for this scheduled step.
        tree: Differentiable parameter pytree to merge into ``call.state``.
        straight_through_field: Name of the bound argument that, when
            present and non-``None``, is applied to ``tree`` as a
            quantization STE before merging.

    Returns:
        The materialised model module ready for the scheduled forward.
    """

    straight_through = call.get(straight_through_field)
    if straight_through is not None:
        tree = straight_through(tree)
    module = call.state.merge(tree)
    sync_module_schedule_config(module, call.schedule)
    return module


def constrain_scheduled_batch(
    module: tp.Any,
    batch: collections.abc.Mapping[str, tp.Any],
    partition_spec: tp.Any,
) -> dict[str, tp.Any]:
    """Apply the standard EasyDeL scheduled batch sharding constraint.

    Forwards every leaf of ``batch`` through
    ``spx.with_sharding_constraint(..., ignore_mpmd=True)`` so the
    scheduled VJP path can see the intended data-parallel partitioning
    even when the MPMD scheduler would otherwise rewrite the constraint.

    Args:
        module: The materialised model module (its ``mesh`` attribute
            is used as the constraint mesh).
        batch: Input batch dict.
        partition_spec: The ``PartitionSpec`` to apply per leaf.

    Returns:
        A new dict with the same keys as ``batch`` and constrained
        sharding annotations on every leaf.
    """

    return tp.cast(
        dict[str, tp.Any],
        spx.with_sharding_constraint(
            dict(batch),
            partition_spec,
            mesh=module.mesh,
            ignore_mpmd=True,
        ),
    )


def _aux_leading_batch_size(value: tp.Any) -> int | None:
    """Return the leading-axis size of the first array leaf in ``value``, if any."""

    for leaf in tu.tree_leaves(value):
        shape = getattr(leaf, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
    return None


def _aux_slice_tree_leading_axis(value: tp.Any, start: int, size: int, full: int) -> tp.Any:
    """Slice batch-aligned leaves, including axis-one multimodal position IDs."""
    return _slice_batch_for_scheduled_step(value, full, start, size, dynamic=False)


def _aux_concat_microbatch_outputs(microbatch_outputs: list[tp.Any], chunk: int) -> tp.Any:
    """Reassemble per-microbatch output trees using key-aware batch-axis resolution.

    Batch-aligned leaves (including rank-3 ``(3, chunk, S)`` multimodal
    ``position_ids`` along axis 1) are concatenated along their batch axis.
    Shared non-batch keys are returned from the first microbatch unchanged, and
    0-d floating scalar outputs are averaged across microbatches instead of
    dropping microbatches ``1..M-1``.
    """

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
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS:
            return first
        axis = infer_prompt_batch_axis(first, chunk, key=key)
        if axis is None:
            return first
        return jnp.concatenate(leaves, axis=axis)

    return tu.tree_map_with_path(_concat, *microbatch_outputs)


def _evict_scheduled_aux_cache_entry(
    cache_ref: weakref.ReferenceType[collections.abc.MutableMapping[tp.Any, tp.Any]],
    key: tp.Any,
) -> None:
    """Remove ``key`` from a scheduled-auxiliary cache once its mesh or callable is GC'd."""
    cache = cache_ref()
    if cache is not None:
        cache.pop(key, None)


def _try_weakref(obj: tp.Any) -> tuple[bool, tp.Any]:
    """Return ``(True, weakref.ref(obj))`` when ``obj`` is weakrefable, else ``(False, obj)``."""
    try:
        return True, weakref.ref(obj)
    except TypeError:
        return False, obj


def _resolve_scheduled_aux_cache(
    fn: tp.Callable[..., tp.Any],
    mesh: MeshLike,
    microbatches: int,
    batch_argnums_t: tuple[int, ...],
    use_workers: bool,
) -> tuple[collections.abc.MutableMapping[tp.Any, tp.Any], tp.Any, tp.Any, bool]:
    """Select the cache mapping, lookup key, callable identity target, and verification mode.

    Prefers a bounded per-callable LRU stored on ``fn`` (or on ``fn.__self__`` for
    bound methods) so trainer-owned closures and ``functools.partial`` callables
    are garbage-collected with their trainer instead of being pinned in module-level
    globals when ``mesh`` is immutable (``jax.sharding.Mesh``, ``SpxMesh``, ``MpMdMesh``).
    """
    if not isinstance(_SCHEDULED_AUXILIARY_CACHE, _BoundedScheduledAuxCache):
        key = (id(fn), id(mesh), microbatches, batch_argnums_t, use_workers)
        return _SCHEDULED_AUXILIARY_CACHE, key, fn, False

    fn_cache = getattr(fn, "_easydel_scheduled_aux_cache", None)
    if not isinstance(fn_cache, _BoundedScheduledAuxCache):
        try:
            fn_cache = _BoundedScheduledAuxCache()
            fn._easydel_scheduled_aux_cache = fn_cache
        except (AttributeError, TypeError):
            fn_cache = None
    if fn_cache is not None:
        key = (None, id(mesh), microbatches, batch_argnums_t, use_workers)
        return fn_cache, key, fn, True

    bound_self = getattr(fn, "__self__", None)
    bound_func = getattr(fn, "__func__", None)
    if bound_self is not None and bound_func is not None:
        owner_cache = getattr(bound_self, "_easydel_scheduled_aux_cache", None)
        if not isinstance(owner_cache, _BoundedScheduledAuxCache):
            try:
                owner_cache = _BoundedScheduledAuxCache()
                bound_self._easydel_scheduled_aux_cache = owner_cache
            except (AttributeError, TypeError):
                owner_cache = None
        if owner_cache is not None:
            key = (id(bound_func), id(mesh), microbatches, batch_argnums_t, use_workers)
            return owner_cache, key, bound_func, True

    mesh_cache = getattr(mesh, "_easydel_scheduled_aux_cache", None)
    if not isinstance(mesh_cache, _BoundedScheduledAuxCache):
        try:
            mesh_cache = _BoundedScheduledAuxCache()
            mesh._easydel_scheduled_aux_cache = mesh_cache
        except (AttributeError, TypeError):
            mesh_cache = None
    if mesh_cache is not None:
        key = (id(fn), id(mesh), microbatches, batch_argnums_t, use_workers)
        return mesh_cache, key, fn, True

    key = (id(fn), id(mesh), microbatches, batch_argnums_t, use_workers)
    return _SCHEDULED_AUXILIARY_CACHE, key, fn, True


def cached_scheduled_auxiliary(
    fn: tp.Callable[..., tp.Any],
    mesh: MeshLike,
    *,
    microbatches: int = 1,
    batch_argnums: int | tp.Sequence[int] = 1,
    use_workers: bool = True,
) -> tp.Callable[..., tp.Any]:
    """Return a cached regular ``spx.jit`` for non-gradient auxiliary (teacher/reference) forwards.

    When ``microbatches > 1`` the returned wrapper runs the compiled MPMD forward once per
    schedule-sized leading-axis chunk of the batched positional argument(s) named by
    ``batch_argnums`` and concatenates the real array outputs. This mirrors the
    per-microbatch contract of the scheduled training step: the auxiliary forward is a *true*
    MPMD pipeline (the same per-rank stages, dispatched per microbatch), and no full-batch
    activation or hidden state is ever materialized - the largest live tensor inside the
    forward is ``(global_batch / microbatches, ...)``, and the reassembled output stays
    sharded over its producing stage submesh.

    ``microbatches <= 1`` (no MPMD schedule, or a 1-microbatch schedule) keeps the plain
    single-call ``spx.jit`` behavior. Pass ``use_workers=False`` to keep auxiliary
    pipeline dispatch inline rather than using resident rank workers.

    Args:
        fn: Auxiliary forward function to compile.
        mesh: Mesh used by the compiled forward.
        microbatches: Number of equal leading-axis chunks.
        batch_argnums: Positional arguments sliced along their leading axis.
        use_workers: Whether the auxiliary pipeline uses resident rank workers.

    Returns:
        A cached compiled forward, optionally wrapped for microbatching.
    """

    batch_argnums_t: tuple[int, ...]
    if isinstance(batch_argnums, int):
        batch_argnums_t = (batch_argnums,)
    else:
        batch_argnums_t = tuple(int(i) for i in batch_argnums)
    microbatches = max(1, int(microbatches))

    cache_store, key, fn_target, verified_entries = _resolve_scheduled_aux_cache(
        fn,
        mesh,
        microbatches,
        batch_argnums_t,
        use_workers,
    )

    cached = cache_store.get(key)
    if cached is not None:
        if verified_entries and isinstance(cached, tuple) and len(cached) == 5:
            fn_is_weak, fn_holder, mesh_is_weak, mesh_holder, cached_callable = cached
            cached_fn = fn_holder() if fn_is_weak else fn_holder
            cached_mesh = mesh_holder() if mesh_is_weak else mesh_holder
            if cached_fn is fn_target and cached_mesh is mesh:
                return cached_callable
            cache_store.pop(key, None)
        elif not verified_entries:
            return cached

    def _store_cached(result: tp.Callable[..., tp.Any]) -> tp.Callable[..., tp.Any]:
        if verified_entries:
            fn_is_weak, fn_holder = _try_weakref(fn_target)
            mesh_is_weak, mesh_holder = _try_weakref(mesh)
            cache_store[key] = (fn_is_weak, fn_holder, mesh_is_weak, mesh_holder, result)
            try:
                cache_ref = weakref.ref(cache_store)
            except TypeError:
                cache_ref = None
            if cache_ref is not None:
                if mesh_is_weak:
                    weakref.finalize(mesh, _evict_scheduled_aux_cache_entry, cache_ref, key)
                if cache_store is _SCHEDULED_AUXILIARY_CACHE and fn_is_weak:
                    weakref.finalize(fn_target, _evict_scheduled_aux_cache_entry, cache_ref, key)
        else:
            cache_store[key] = result
        return result

    compiled = spx.jit(fn, mesh=mesh)
    if microbatches <= 1 or not batch_argnums_t:
        return _store_cached(compiled)

    @functools.wraps(fn)
    def _microbatched(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Run the compiled forward once per microbatch and reassemble outputs.

        Slices each batched positional argument named by ``batch_argnums_t``
        along axis 0 into ``microbatches`` equal chunks, dispatches the
        ``spx.jit``-compiled forward per chunk (preferring the cached
        :class:`spx.MpmdPipelineExecutor` for wavefront overlap when
        available, otherwise sequential ``spx.jit`` calls), and concatenates
        per-microbatch real-array outputs along axis 0 with
        :func:`_aux_concat_microbatch_outputs`.

        Args:
            *args: Positional arguments forwarded to the compiled forward.
                Entries at indices in ``batch_argnums_t`` are sliced
                per-microbatch; all others are passed through unchanged.
            **kwargs: Keyword arguments forwarded verbatim. Note: the
                wavefront ``dispatch_many`` path is only used when there
                are no kwargs.

        Returns:
            The reassembled forward output with the same pytree structure
            as a single full-batch call.

        Raises:
            ValueError: If ``batch_argnums`` references positions outside
                ``args``, if batched arguments disagree on leading size,
                or if the batch size is not divisible by ``microbatches``.
        """
        batch_sizes: list[int] = []
        for argnum in batch_argnums_t:
            if argnum >= len(args):
                raise ValueError(
                    f"cached_scheduled_auxiliary: batch_argnums contains {argnum} but only "
                    f"{len(args)} positional argument(s) were passed."
                )
            size = _aux_leading_batch_size(args[argnum])
            if size is not None:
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
        arg_batches: list[tuple[tp.Any, ...]] = []
        for mb in range(microbatches):
            start = mb * chunk
            sliced = list(args)
            for argnum in batch_argnums_t:
                sliced[argnum] = _aux_slice_tree_leading_axis(sliced[argnum], start, chunk, batch_size)
            arg_batches.append(tuple(sliced))
        microbatch_outputs: list[tp.Any] | None = None
        used_wavefront = False
        executor = None
        if not kwargs:
            executor = _scheduled_aux_pipeline_executor(use_workers=use_workers)
            if executor is not None:
                try:
                    microbatch_outputs = list(executor.dispatch_many(compiled, arg_batches))
                    used_wavefront = True
                except Exception as exc:
                    if _SCHED_SECTION_LOG_BUDGET[0] > 0:
                        logger.info(
                            "cached_scheduled_auxiliary: dispatch_many unavailable (%s); using sequential calls", exc
                        )
                    microbatch_outputs = None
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
                    if used_wavefront:
                        st = getattr(executor, "last_stats", None)
                        if st is not None:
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

    return _store_cached(_microbatched)


def stop_gradient_tree(value: tp.Any) -> tp.Any:
    """Stop gradients for array leaves while preserving non-array metadata.

    Applies :func:`jax.lax.stop_gradient` to each leaf that exposes a
    ``shape`` attribute (i.e. JAX arrays), leaving Python scalars,
    strings, and other static metadata untouched. Used by scheduled
    reference forwards so that frozen-teacher outputs do not leak
    gradients back into the policy graph.

    Args:
        value: Arbitrary pytree.

    Returns:
        A pytree with the same structure as ``value`` and gradients
        cut on every array leaf.
    """

    return jax.tree_util.tree_map(
        lambda leaf: jax.lax.stop_gradient(leaf) if hasattr(leaf, "shape") else leaf,
        value,
    )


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
    """Precompute reference-model outputs before the scheduled VJP.

    Preference/RL trainers often need frozen reference log-probs.  Computing
    those inside the policy scheduled loss would trace two model forwards into a
    single PP graph, so this helper runs the reference forward once as a regular
    auxiliary JIT and appends its requested outputs to the batch.
    """

    batch = dict(call.batch)
    if skip_field is not None and bool(call.get(skip_field, False)):
        return batch
    if all(batch_key in batch for batch_key in output_to_batch.values()):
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
        constrained_batch = spx.with_sharding_constraint(
            batch,
            call.get(partition_spec_field),
            mesh=ref_model.mesh,
            ignore_mpmd=True,
        )
        ref_forward = cached_scheduled_auxiliary(
            forward_fn,
            ref_model.mesh,
            microbatches=getattr(call.schedule, "microbatches", 1),
            batch_argnums=1,
        )
        if forward_kwargs:
            ref_out = stop_gradient_tree(ref_forward(ref_model, constrained_batch, **dict(forward_kwargs)))
        else:
            ref_out = stop_gradient_tree(ref_forward(ref_model, constrained_batch))
    for output_key, batch_key in output_to_batch.items():
        batch[batch_key] = ref_out[output_key]
    return batch


def normalize_generation_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
    *,
    model_callable: tp.Callable[..., tp.Any] | None = None,
) -> dict[str, tp.Any]:
    """Normalize model-side generation kwargs to a stable key set.

    Generation JITs work best when auxiliary model inputs use a fixed pytree
    structure. This helper keeps only known model input keys, filters them
    against the model forward signature when available, and fills missing keys
    with ``None`` so callers can safely pass the result into cached compiled
    functions.

    Args:
        kwargs: Raw mapping of model keyword arguments. May be ``None``.
        model_callable: Optional model forward callable used to filter keys
            against its signature.

    Returns:
        dict: Normalized dictionary with all ``GENERATION_MODEL_INPUT_KEYS``
            present (missing ones set to ``None``).
    """

    normalized = {key: None for key in GENERATION_MODEL_INPUT_KEYS}
    if not kwargs:
        return normalized

    extracted = {key: value for key, value in kwargs.items() if key in normalized and value is not None}
    if model_callable is not None:
        extracted = filter_kwargs_for_callable(model_callable, extracted)
    normalized.update(extracted)
    return normalized


def compact_generation_model_kwargs(kwargs: collections.abc.Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Drop ``None`` leaves from normalized generation model kwargs.

    Args:
        kwargs: Normalized generation model kwargs mapping. May be ``None``.

    Returns:
        dict: Compact dictionary with only non-``None`` entries.
    """

    if not kwargs:
        return {}
    return {key: value for key, value in kwargs.items() if value is not None}


def _flatten_grouped_multimodal_model_value(key: str, value: tp.Any) -> tp.Any:
    """Flatten grouped multimodal leaves before the actual model call."""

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
    key: str,
    value: tp.Any,
    *,
    prompt_length: int | None,
    target_sequence_length: int | None,
) -> tp.Any:
    """Extend prompt-only token-type style tensors across generated text tokens."""

    if key not in PROMPT_SCORING_EXTENSION_KEYS or not hasattr(value, "shape"):
        return value
    if prompt_length is None or target_sequence_length is None or value.ndim == 0:
        return value
    current_length = value.shape[-1]
    if current_length != prompt_length or target_sequence_length <= current_length:
        return value

    pad_width = [(0, 0)] * value.ndim
    pad_width[-1] = (0, target_sequence_length - current_length)
    pad_value = 0.0 if jnp.issubdtype(jnp.asarray(value).dtype, jnp.floating) else 0
    return jnp.pad(jnp.asarray(value), pad_width, mode="constant", constant_values=pad_value)


def prepare_generation_model_kwargs_for_call(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
    *,
    target_sequence_length: int | None = None,
    prompt_length: int | None = None,
    flatten_grouped_multimodal: bool = True,
) -> dict[str, tp.Any]:
    """Prepare generation kwargs for a model call without losing prompt grouping upstream.

    Args:
        kwargs: Compact generation model kwargs mapping. May be ``None``.
        target_sequence_length: Target sequence length for extending prompt-only
            tensors. Defaults to ``None``.
        prompt_length: Length of the prompt portion. Defaults to ``None``.
        flatten_grouped_multimodal: Whether grouped multimodal leaves should be
            flattened to model-call layout immediately. Generation should keep
            prompt grouping until after any batch expansion.

    Returns:
        dict: Prepared dictionary ready for a model forward call.
    """

    prepared: dict[str, tp.Any] = {}
    for key, value in compact_generation_model_kwargs(kwargs).items():
        if flatten_grouped_multimodal:
            value = _flatten_grouped_multimodal_model_value(key, value)
        value = _extend_prompt_scoring_value_to_sequence_length(
            key,
            value,
            prompt_length=prompt_length,
            target_sequence_length=target_sequence_length,
        )
        prepared[key] = value
    return prepared


def strip_prompt_only_scoring_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
) -> dict[str, tp.Any]:
    """Drop prompt-only sequence-control kwargs before full-sequence scoring.

    Args:
        kwargs: Generation model kwargs mapping. May be ``None``.

    Returns:
        dict: Kwargs with prompt-only scoring keys removed.
    """

    compact_kwargs = compact_generation_model_kwargs(kwargs)
    if (
        compact_kwargs.get("deepstack_visual_embeds", None) is not None
        and compact_kwargs.get("visual_pos_masks", None) is not None
    ):
        excluded_keys = PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS - {"visual_pos_masks"}
    else:
        excluded_keys = PROMPT_ONLY_SCORING_MODEL_INPUT_KEYS
    return {key: value for key, value in compact_kwargs.items() if key not in excluded_keys}


def extract_generation_model_kwargs(
    batch: collections.abc.Mapping[str, tp.Any] | None,
    *,
    model_callable: tp.Callable[..., tp.Any] | None = None,
) -> dict[str, tp.Any]:
    """Extract generation-related model inputs from a larger batch mapping.

    Args:
        batch: Batch mapping potentially containing generation model inputs.
            May be ``None``.
        model_callable: Optional model forward callable used to filter keys
            against its signature.

    Returns:
        dict: Compact dictionary of generation-related model inputs.
    """

    return compact_generation_model_kwargs(
        normalize_generation_model_kwargs(batch, model_callable=model_callable),
    )


def validate_prompt_aligned_generation_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
    *,
    prompt_batch_size: int | None,
) -> None:
    """Validate that generation kwargs preserve prompt boundaries for GRPO-style scoring.

    Args:
        kwargs: Generation model kwargs to validate. May be ``None``.
        prompt_batch_size: Expected prompt batch size that kwargs should align with.

    Raises:
        ValueError: If any non-shared kwarg doesn't expose the prompt batch size
            on any axis.
    """

    compact_kwargs = compact_generation_model_kwargs(kwargs)
    if prompt_batch_size is None or prompt_batch_size <= 0:
        return

    for key, value in compact_kwargs.items():
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS:
            continue
        if infer_prompt_batch_axis(value, prompt_batch_size, key=key) is not None:
            continue

        shape = getattr(value, "shape", None)
        raise ValueError(
            "GRPO requires prompt-aligned generation kwargs for scoring. "
            f"Got `{key}` with shape {shape!r}, which does not expose the prompt batch size "
            f"{prompt_batch_size} on any axis. Raw ragged multimodal inputs are not supported "
            "here; use prompt-batch-aligned embeddings/features or a single aligned item per prompt."
        )


def infer_prompt_batch_axis(
    value: tp.Any,
    prompt_batch_size: int | None,
    *,
    key: str | None = None,
) -> int | None:
    """Infer which axis of ``value`` is aligned with the prompt batch.

    Args:
        value: Array, list, or tuple whose batch axis is to be inferred.
        prompt_batch_size: The expected prompt batch size.
        key: Optional key name for special-case handling (e.g. ``"position_ids"``).

    Returns:
        int | None: The axis index aligned with the prompt batch, or ``None``
            if no axis matches.
    """

    if prompt_batch_size is None or prompt_batch_size <= 0:
        return None

    if isinstance(value, (list, tuple)):
        return 0 if len(value) == prompt_batch_size else None

    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return None

    if (
        isinstance(key, str)
        and (key == "position_ids" or key.endswith("_position_ids"))
        and len(shape) >= 3
        and shape[0] == 3
        and shape[1] == prompt_batch_size
    ):
        return 1
    if shape[0] == prompt_batch_size:
        return 0
    return None


def repeat_prompt_aligned_model_value(
    value: tp.Any,
    repeat_factor: int,
    *,
    prompt_batch_size: int | None = None,
    key: str | None = None,
) -> tp.Any:
    """Repeat a prompt-aligned model input along its actual batch axis.

    Args:
        value: Array, list, or tuple to repeat.
        repeat_factor: Number of times to repeat each element.
        prompt_batch_size: Expected prompt batch size for axis inference.
        key: Optional key name for special-case axis inference.

    Returns:
        The repeated value along its batch axis, or the original value if
        ``repeat_factor <= 1`` or no batch axis is found.
    """

    if repeat_factor <= 1:
        return value

    batch_axis = infer_prompt_batch_axis(value, prompt_batch_size, key=key)
    if batch_axis is None:
        return value

    if isinstance(value, list):
        return [item for item in value for _ in range(repeat_factor)]
    if isinstance(value, tuple):
        return tuple(item for item in value for _ in range(repeat_factor))

    return jnp.repeat(jnp.asarray(value), repeat_factor, axis=batch_axis)


def slice_prompt_aligned_model_value(
    value: tp.Any,
    start: int,
    end: int,
    *,
    prompt_batch_size: int | None = None,
    key: str | None = None,
) -> tp.Any:
    """Slice a prompt-aligned model input along its actual batch axis.

    Args:
        value: Array, list, or tuple to slice.
        start: Start index of the slice.
        end: End index of the slice.
        prompt_batch_size: Expected prompt batch size for axis inference.
        key: Optional key name for special-case axis inference.

    Returns:
        The sliced value along its batch axis, or the original value if
        no batch axis is found.
    """

    batch_axis = infer_prompt_batch_axis(value, prompt_batch_size, key=key)
    if batch_axis is None:
        return value

    if isinstance(value, list):
        return value[start:end]
    if isinstance(value, tuple):
        return value[start:end]

    index = [slice(None)] * value.ndim
    index[batch_axis] = slice(start, end)
    return value[tuple(index)]


def slice_prompt_aligned_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any],
    start: int,
    end: int,
    *,
    prompt_batch_size: int | None = None,
) -> dict[str, tp.Any]:
    """Slice prompt-aligned model kwargs while preserving shared leaves.

    Args:
        kwargs: Mapping of model kwargs to slice.
        start: Start index of the slice.
        end: End index of the slice.
        prompt_batch_size: Expected prompt batch size for axis inference.

    Returns:
        dict: Sliced kwargs dictionary.
    """

    sliced: dict[str, tp.Any] = {}
    for key, value in kwargs.items():
        if value is None or key in SHARED_GENERATION_MODEL_INPUT_KEYS:
            sliced[key] = value
            continue
        sliced[key] = slice_prompt_aligned_model_value(
            value,
            start,
            end,
            prompt_batch_size=prompt_batch_size,
            key=key,
        )
    return sliced


def repeat_prompt_aligned_model_kwargs(
    kwargs: collections.abc.Mapping[str, tp.Any] | None,
    repeat_factor: int,
    *,
    prompt_batch_size: int | None = None,
) -> dict[str, tp.Any]:
    """Repeat prompt-aligned model kwargs to match completion-aligned batches.

    Args:
        kwargs: Mapping of model kwargs to repeat. May be ``None``.
        repeat_factor: Number of times to repeat each element along its batch axis.
        prompt_batch_size: Expected prompt batch size for axis inference.

    Returns:
        dict: Repeated kwargs dictionary.
    """

    compact_kwargs = compact_generation_model_kwargs(kwargs)
    if repeat_factor <= 1 or not compact_kwargs:
        return dict(compact_kwargs)

    repeated: dict[str, tp.Any] = {}
    for key, value in compact_kwargs.items():
        repeated[key] = repeat_prompt_aligned_model_value(
            value,
            repeat_factor,
            prompt_batch_size=prompt_batch_size,
            key=key,
        )
    return repeated


def _ste(x: jax.Array, q: jax.Array) -> jax.Array:
    """Straight-through estimator: ``q`` on the forward pass, identity on the backward pass.

    Args:
        x: The original (full-precision) tensor.
        q: A quantized approximation of ``x``.

    Returns:
        ``x + stop_gradient(q - x)``, equal to ``q`` numerically while
        passing gradients through unchanged.
    """
    q = q.astype(x.dtype)
    return x + lax.stop_gradient(q - x)


def make_default_tensor_straight_through(
    quantization_mode: QuantizationMode,
    quantization_group_size: int | None = None,
    quantization_bits: int | None = None,
    *,
    quantization_block: int | None = None,
) -> tp.Callable[[jax.Array], jax.Array]:
    """Create a per-tensor STE quantization function.

    Forward path uses a quantize->dequantize simulation, while gradients flow as
    if the transform is identity (STE).

    Notes:
        - `quantization_group_size` controls group-wise quantization where relevant.
        - `quantization_bits` controls bit-width for configurable formats (for example `affine`).
    """
    if quantization_block is not None:
        warnings.warn(
            "`quantization_block` is deprecated; use `quantization_group_size` instead.",
            FutureWarning,
            stacklevel=2,
        )
        if quantization_group_size is None:
            quantization_group_size = quantization_block
        elif quantization_group_size != quantization_block:
            warnings.warn(
                f"Both `quantization_group_size` ({quantization_group_size}) and "
                f"`quantization_block` ({quantization_block}) are set; ignoring `quantization_block`.",
                FutureWarning,
                stacklevel=2,
            )

    if quantization_bits is not None:
        quantization_bits = int(quantization_bits)
    validate_quantization_bits(quantization_mode, quantization_bits)

    from ejkernel.quantization import dequantize as ej_dequantize  # pyright: ignore[reportMissingTypeStubs]
    from ejkernel.quantization import quantize as ej_quantize  # pyright: ignore[reportMissingTypeStubs]

    from easydel.layers.quantization import QuantizationConfig
    from easydel.layers.quantization._configs import resolve_ejkernel_quant_params

    quantization_config = QuantizationConfig(
        dtype=quantization_mode,
        group_size=quantization_group_size,
        bits=quantization_bits,
    )
    mode, group_size, bits, needs_biases = resolve_ejkernel_quant_params(quantization_config)

    def _quantize_dequantize(y: jax.Array) -> jax.Array:
        """Simulate the quantize/dequantize round-trip for a single tensor leaf.

        Handles 0-d and 1-d edge cases, pads the last dim to a multiple of
        ``group_size``, and dispatches to the appropriate ejkernel quantizer
        (with or without zero-points / biases).

        Args:
            y: Float tensor to round-trip through the quantization scheme.

        Returns:
            A tensor of the same shape and dtype as ``y`` whose values are
            the quantize-then-dequantize image of ``y``.
        """
        input_dtype = y.dtype
        if y.ndim == 0:
            # Scalar leaves can appear in graphstate pytrees; keep them unchanged.
            return y.astype(input_dtype)
        was_vector = y.ndim == 1
        if was_vector:
            # ejkernel quantize expects rank >= 2.
            y = y[None, :]
        original_last_dim = y.shape[-1]
        if original_last_dim % group_size != 0:
            pad_amount = group_size - (original_last_dim % group_size)
            pad_width = [(0, 0)] * (y.ndim - 1) + [(0, pad_amount)]
            y = jnp.pad(y, pad_width, mode="constant", constant_values=0)

        if needs_biases:
            wq, scales, biases = ej_quantize(y, group_size=group_size, bits=bits, mode=mode, axis="col")
        else:
            wq, scales = ej_quantize(y, group_size=group_size, bits=bits, mode=mode, axis="col")
            biases = None
        dequantized = ej_dequantize(
            wq,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
            axis="col",
        )
        if dequantized.shape[-1] != original_last_dim:
            dequantized = dequantized[..., :original_last_dim]
        if was_vector:
            dequantized = jnp.squeeze(dequantized, axis=0)
        return dequantized.astype(input_dtype)

    def tensor_straight_through(x: jax.Array) -> jax.Array:
        """Apply STE quantization to a single tensor leaf.

        Non-floating tensors are returned unchanged so that integer
        bookkeeping leaves (e.g. step counters) are not perturbed.

        Args:
            x: Tensor leaf to quantize on the forward pass only.

        Returns:
            The straight-through quantized tensor.
        """
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return x
        return _ste(x, _quantize_dequantize(x))

    return tensor_straight_through


def resolve_straight_through_emulator(
    *,
    quantization_mode: QuantizationMode | None,
    quantization_group_size: int | None = None,
    quantization_bits: int | None = None,
    tensor_straight_through: tp.Callable[[jax.Array], jax.Array] | None,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None,
    quantization_block: int | None = None,
) -> tp.Callable[[tp.Any], tp.Any] | None:
    """Resolve the graphstate-level straight-through emulator callable.

    Priority:
      1) `straight_through_emulator` (user-provided)
      2) `tensor_straight_through` mapped over graphstate
      3) default tensor STE built from (`quantization_mode`, `quantization_group_size`, `quantization_bits`) and
         mapped over graphstate
      4) None (disabled)
    """
    if quantization_block is not None:
        warnings.warn(
            "`quantization_block` is deprecated; use `quantization_group_size` instead.",
            FutureWarning,
            stacklevel=2,
        )
        if quantization_group_size is None:
            quantization_group_size = quantization_block
        elif quantization_group_size != quantization_block:
            warnings.warn(
                f"Both `quantization_group_size` ({quantization_group_size}) and "
                f"`quantization_block` ({quantization_block}) are set; ignoring `quantization_block`.",
                FutureWarning,
                stacklevel=2,
            )

    if straight_through_emulator is not None:
        return straight_through_emulator

    if tensor_straight_through is None and quantization_mode is None:
        return None

    if tensor_straight_through is None:
        tensor_straight_through = make_default_tensor_straight_through(
            quantization_mode,
            quantization_group_size=quantization_group_size,
            quantization_bits=quantization_bits,
        )

    def _default_emulator(graphstate: tp.Any) -> tp.Any:
        """Apply ``tensor_straight_through`` over every leaf of ``graphstate``.

        Args:
            graphstate: Pytree of tensor leaves (typically the model's
                graph-state).

        Returns:
            A pytree of identical shape with each float leaf passed through
            the per-tensor STE.
        """
        return tu.tree_map(tensor_straight_through, graphstate)

    return _default_emulator


def resolve_total_steps(
    *,
    forced_steps: int | None,
    total_data_len: int | None,
    batch_size: int,
    num_epochs: int,
    gradient_accumulation_steps: int,
    is_train: bool,
) -> int:
    """Resolve total train/eval steps from config and dataset length.

    Notes:
        - `forced_steps` is interpreted as *optimizer update* steps for training (i.e., after gradient accumulation).
        - When `forced_steps` is not provided, training steps are derived from dataset length and then divided by
          `gradient_accumulation_steps` to convert micro-batches into optimizer updates.
    """
    if forced_steps is not None:
        return int(forced_steps)

    if total_data_len is None:
        raise ValueError("`total_data_len` must be provided when `forced_steps` is None.")
    if batch_size <= 0:
        raise ValueError("`batch_size` must be > 0.")
    if num_epochs <= 0:
        return 0

    steps_per_epoch = (total_data_len + batch_size - 1) // batch_size
    steps = steps_per_epoch * num_epochs

    if is_train:
        if gradient_accumulation_steps <= 0:
            raise ValueError("`gradient_accumulation_steps` must be > 0.")
        steps //= gradient_accumulation_steps

    return int(steps)


def _leaf_batch_partition_spec(
    shape: tuple[int, ...],
    partition_spec: PartitionSpec,
    axis_sizes: dict[str, int],
    *,
    key: str | None = None,
) -> PartitionSpec:
    """Pick a rank-aware placement of a trainer (batch, seq, ...) spec for one leaf shape.

    Tries the spec anchored at dim 0; if the batch axes do not divide dim 0,
    tries dim 1 with a leading ``None`` (covers ``(K, batch, seq)`` leaves like
    multimodal rope position ids). For rank-3 ``(3, B, S)`` ``position_ids``
    leaves, always anchors at dim 1 so pure-``sp`` (``batch_ways == 1``) or
    ``batch_ways == 3`` meshes never shard the 3 coordinate channels or shard
    the batch axis by ``"sp"``. Entries whose mesh ways do not divide the
    target dim are dropped to ``None`` instead of degrading the whole leaf.
    Returns a fully-replicated spec only when nothing fits.
    """
    if not shape:
        return PartitionSpec()

    def _names(entry) -> tuple:
        if entry is None:
            return ()
        if isinstance(entry, (tuple, list)):
            return tuple(entry)
        return (entry,)

    def _ways(entry) -> int:
        ways = 1
        for name in _names(entry):
            ways *= int(axis_sizes.get(name, 1))
        return ways

    entries = tuple(partition_spec)
    if not entries:
        return PartitionSpec()
    batch_ways = _ways(entries[0])

    def _fit(offset: int) -> PartitionSpec | None:
        placed: list = [None] * offset
        for i in range(len(shape) - offset):
            entry = entries[i] if i < len(entries) else None
            dim = int(shape[offset + i])
            placed.append(entry if entry is not None and dim % _ways(entry) == 0 else None)
        if all(entry is None for entry in placed):
            return None
        return PartitionSpec(*placed)

    is_mrope_positions = (
        isinstance(key, str)
        and (key == "position_ids" or key.endswith("_position_ids"))
        and len(shape) == 3
        and int(shape[0]) == 3
    )
    if is_mrope_positions:
        spec = _fit(1)
        return spec if spec is not None else PartitionSpec()

    if batch_ways and int(shape[0]) % batch_ways == 0:
        spec = _fit(0)
        if spec is not None:
            return spec
    # The offset=1 fallback is for genuinely rank>=3 (K, batch, seq) leaves
    # (e.g. multimodal rope position ids) where dim 0 is a non-batch leading
    # axis. It must not fire for an ordinary rank-2 (batch, seq) leaf whose
    # batch dim happens to be uneven (a partial/ragged batch): that would
    # silently place the BATCH spec onto the sequence axis and leave the
    # batch axis unsharded, instead of correctly falling through to a fully
    # replicated spec for that leaf.
    if batch_ways and len(shape) >= 3 and int(shape[1]) % batch_ways == 0:
        spec = _fit(1)
        if spec is not None:
            return spec
    return PartitionSpec()


def constrain_batch_sharding(
    batch: tp.Any,
    partition_spec: PartitionSpec | None,
    *,
    mesh: tp.Any,
    ignore_mpmd: bool = True,
) -> tp.Any:
    """Apply a trainer batch spec leaf-by-leaf with rank-aware placement.

    A trainer's ``batch_partition_spec`` (e.g. ``P(("dp","fsdp"), "sp")``)
    describes a ``(batch, sequence)`` layout, but collated batches also carry
    leaves it does not fit: rank-1 row tables from packed-embed collation,
    rank-3 ``(K, batch, seq)`` position ids, scalars, and nested containers
    such as ``deepstack_visual_embeds``. Constraining the whole tree with one
    spec makes the sharding fallback silently replicate those leaves on every
    device. This helper places the spec per leaf via
    :func:`_leaf_batch_partition_spec` so batch axes land on the dimension they
    actually divide.

    Args:
        batch: Batch pytree (typically a dict of arrays or nested containers).
        partition_spec: Trainer batch partition spec; ``None`` is a no-op.
        mesh: Mesh whose axis sizes decide divisibility.
        ignore_mpmd: Forwarded to ``spx.with_sharding_constraint``.

    Returns:
        The batch with per-leaf sharding constraints applied.
    """
    if partition_spec is None:
        return batch
    axis_sizes = {str(name): int(size) for name, size in dict(getattr(mesh, "shape", {}) or {}).items()}

    def _constrain(path: tuple[tp.Any, ...], leaf: tp.Any) -> tp.Any:
        shape = getattr(leaf, "shape", None)
        if shape is None:
            return leaf
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        spec = _leaf_batch_partition_spec(tuple(int(d) for d in shape), partition_spec, axis_sizes, key=key)
        return spx.with_sharding_constraint(leaf, spec, mesh=mesh, ignore_mpmd=ignore_mpmd)

    return tu.tree_map_with_path(_constrain, batch)


def make_assertions_and_get_sizes(
    batch: dict,
    gradient_accumulation_steps: int,
    batch_partition_spec: PartitionSpec | None = None,
) -> tuple[int, int, PartitionSpec]:
    """
    Validates the input parameters and computes the batch size, minibatch size, and batch partition specification.
    Args:
        batch (tp.Dict): A dictionary containing the batch data. The batch size is inferred from the
            dominant leading dimension across array leaves.
        gradient_accumulation_steps (int): The number of gradient accumulation steps. Must be greater than 0.
        batch_partition_spec (tp.Optional[PartitionSpec], optional): The partition specification for the batch.
            Defaults to None.
    Returns:
        tp.Tuple[int, int, PartitionSpec]: A tuple containing:
            - batch_size (int): The size of the batch.
            - minibatch_size (int): The size of the minibatch.
            - batch_partition_spec (PartitionSpec): The partition specification for the batch.
    Raises:
            ValueError: If `gradient_accumulation_steps` is not greater than 0.
            ValueError: If the batch size is not divisible by the gradient accumulation steps.
    """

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
    """Coerce a static_argnums spec into a tuple of ints.

    Args:
        static_argnums: Either a single int, an iterable of ints, or
            ``None``.

    Returns:
        A (possibly empty) tuple of ints.
    """
    if static_argnums is None:
        return ()
    if isinstance(static_argnums, int):
        return (static_argnums,)
    return tuple(static_argnums)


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
    """Compile a trainer step with the SpectraX MPMD path when the mesh requires it.

    When ``schedule`` is None, falls back to ``arguments.mpmd_scheduler`` if
    ``arguments`` is supplied -- so trainers can opt in to 1F1B / GPipe
    microbatching by setting ``TrainingArguments.mpmd_scheduler`` once,
    without touching every trainer's call site. Trainer steps that register a
    :class:`ScheduledLossAdapter` are run through the shared scheduled-VJP path;
    unregistered full trainer steps keep the regular marker-based JIT path.
    """

    if schedule is None and arguments is not None:
        schedule = getattr(arguments, "mpmd_scheduler", None)
    # A reusable training config may carry a pipeline schedule on an ordinary
    # SPMD mesh. Honor TrainingArguments' contract: ignore it in that case.
    if mesh is not None and not bool(getattr(mesh, "is_mpmd", False)):
        schedule = None

    def _build_regular_jit() -> tp.Callable[..., tp.Any]:
        from .batch_placement import release_batch_slot, replicated_batch_slot_spec, wrap_batch_placed

        batch_spec = replicated_batch_slot_spec(arguments, mesh, in_shardings)
        effective_in_shardings = release_batch_slot(in_shardings, batch_spec)

        static_nums = _normalize_static_argnums(static_argnums)
        kwargs = {
            "mutable": mutable,
            "static_argnums": static_argnums,
            "static_argnames": static_argnames,
            "donate_argnums": donate_argnums,
            "donate_argnames": donate_argnames,
            "keep_unused": keep_unused,
            **jit_kwargs,
        }
        if arguments is not None:
            _compiler_options = getattr(arguments, "xla_compiler_options", None)
            if _compiler_options:
                kwargs.setdefault("compiler_options", dict(_compiler_options))
        if mesh is not None:
            kwargs["mesh"] = mesh
        if effective_in_shardings is not _UNSPECIFIED:
            kwargs["in_shardings"] = effective_in_shardings
        if out_shardings is not _UNSPECIFIED:
            kwargs["out_shardings"] = out_shardings
        sync_mode = (
            getattr(arguments, "gradient_sync_mode", "per_microbatch") or "per_microbatch"
            if arguments is not None
            else "per_microbatch"
        )
        target_fn = fn
        if sync_mode != "per_microbatch":
            from .grad_sync import active_gradient_sync_mode

            bound_param_shardings = None
            if (
                effective_in_shardings is not _UNSPECIFIED
                and isinstance(effective_in_shardings, (tuple, list))
                and len(effective_in_shardings) > 0
            ):
                bound_param_shardings = getattr(effective_in_shardings[0], "graphstate", None)

            @functools.wraps(fn)
            def _wrapped_sync_fn(*a, **k):
                with active_gradient_sync_mode(sync_mode, param_shardings=bound_param_shardings):
                    return fn(*a, **k)

            target_fn = _wrapped_sync_fn
        compiled = spx.jit(target_fn, **kwargs)
        compiled.static_argnums_ = static_nums
        return wrap_batch_placed(compiled, batch_spec, mesh)

    scheduled_adapter = get_scheduled_loss_adapter(fn) if schedule is not None else None
    if scheduled_adapter is not None:
        scheduled_jit_kwargs = dict(jit_kwargs)
        if arguments is not None:
            _compiler_options = getattr(arguments, "xla_compiler_options", None)
            if _compiler_options:
                scheduled_jit_kwargs.setdefault("compiler_options", dict(_compiler_options))
        return _compile_scheduled_training_step(
            step_fn=fn,
            mesh=mesh,
            schedule=schedule,
            batch_argnums=(1,) if batch_argnums is None else batch_argnums,
            static_argnums=static_argnums,
            adapter=scheduled_adapter,
            jit_kwargs=scheduled_jit_kwargs,
            eval_fallback_factory=_build_regular_jit,
        )
    # SpectraX's schedule= path is a scalar-loss custom-VJP runtime. Whole
    # EasyDeL trainer steps usually return (state, metrics) or metrics, and
    # auxiliary forwards return logits/log-probs. Keep all unregistered
    # callables on the regular marker-based MPMD path so custom trainers keep
    # their full metrics and is_training behavior.
    return _build_regular_jit()


def _slice_batch_for_scheduled_step(
    batch: tp.Any,
    batch_size: int,
    start_index: int,
    minibatch_size: int,
    *,
    dynamic: bool = True,
    prompt_group_size: int | None = None,
) -> tp.Any:
    """Slice each leaf's named batch axis, preserving multimodal position-ID axes.

    The same layout contract is used by ordinary accumulation, scheduled
    accumulation and auxiliary forwards. Dynamic slices support scan indices;
    auxiliary forwards use static slices to keep their existing sharding path.

    When ``prompt_group_size`` (``G > 1``) is provided (e.g. prefix-shared GRPO
    with ``prompt_ids`` of leading dim ``B`` and completion leaves of leading
    dim ``B * G``), prompt-level leaves with leading dim ``B = batch_size // G``
    are sliced in lockstep by ``(start_index // G, minibatch_size // G)`` so
    every microbatch keeps whole prompt groups aligned with their completions.

    Packed image-embed leaves are re-selected per microbatch by :func:`slice_packed_embed_leaves`
    (static shapes, so the scan body compiles once).

    Raises:
        ValueError: If packed embed leaves carry unusable row-ownership markers,
            or ``prompt_group_size`` does not evenly divide ``batch_size`` and
            ``minibatch_size``.
    """
    prompt_batch_size: int | None = None
    prompt_minibatch_size: int | None = None
    prompt_start_index: tp.Any = None
    if prompt_group_size is not None and int(prompt_group_size) > 1:
        group_size = int(prompt_group_size)
        if int(batch_size) % group_size != 0 or int(minibatch_size) % group_size != 0:
            raise ValueError(
                f"`prompt_group_size` ({group_size}) must evenly divide both `batch_size` ({batch_size}) "
                f"and `minibatch_size` ({minibatch_size})."
            )
        prompt_batch_size = int(batch_size) // group_size
        prompt_minibatch_size = int(minibatch_size) // group_size
        prompt_start_index = start_index // group_size

    packed = {}
    if int(minibatch_size) < int(batch_size):
        packed = slice_packed_embed_leaves(
            batch, batch_size, start_index if dynamic else int(start_index), minibatch_size
        )
    passthrough = (*packed, *PACKED_EMBED_PER_IMAGE_KEYS) if packed else ()

    def _slice_leaf(path, arr):
        if not hasattr(arr, "shape") or len(arr.shape) == 0:
            return arr
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS or key in passthrough:
            return arr
        axis = infer_prompt_batch_axis(arr, batch_size, key=key)
        if axis is not None:
            if dynamic:
                return lax.dynamic_slice_in_dim(arr, start_index, minibatch_size, axis=axis)
            return lax.slice_in_dim(arr, start_index, start_index + minibatch_size, axis=axis)
        if prompt_batch_size is not None and prompt_minibatch_size is not None:
            prompt_axis = infer_prompt_batch_axis(arr, prompt_batch_size, key=key)
            if prompt_axis is not None:
                if dynamic:
                    return lax.dynamic_slice_in_dim(
                        arr,
                        prompt_start_index,
                        prompt_minibatch_size,
                        axis=prompt_axis,
                    )
                return lax.slice_in_dim(
                    arr,
                    prompt_start_index,
                    prompt_start_index + prompt_minibatch_size,
                    axis=prompt_axis,
                )
        return arr

    out = jax.tree_util.tree_map_with_path(_slice_leaf, batch)
    if packed:
        out = {**out, **packed}
    return out


def _scheduled_step_key(fn: tp.Callable[..., tp.Any]) -> tuple[str, str]:
    """Return a stable ``(module, qualname)`` key for an unwrapped step function.

    Unwraps :class:`functools.partial` so registrations made on the
    original function are still discoverable through partial wrappers.

    Args:
        fn: The trainer step callable.

    Returns:
        A tuple of strings suitable for use as a dictionary key.
    """
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "__module__", ""), getattr(fn, "__name__", "")


def _scheduled_step_name(fn: tp.Callable[..., tp.Any]) -> str:
    """Return a human-readable name for a (possibly partial) step function.

    Args:
        fn: The trainer step callable.

    Returns:
        The function name when available, otherwise its module name or
        the class name of the wrapper.
    """
    module, name = _scheduled_step_key(fn)
    return name or module or type(fn).__name__


def _scheduled_terminal_stage_rank(module: tp.Any, schedule: tp.Any) -> int | None:
    """Physical MPMD rank that hosts the terminal (loss) pipeline stage, or ``None``.

    Used by scheduled-loss closures so model-side ``spx.with_sharding_constraint``
    calls (e.g. inside :func:`module.make_lm_head_fn` or chunked-CE projectors)
    can name the right stage submesh. A bare constraint there would resolve
    per-process on a multi-stage mesh and miscompile, since the loss runs
    outside any ``spx.assign_stage`` context.

    Returns ``None`` when there is no multi-stage pipeline (single-rank,
    no mesh, or any inspection failure) -- callers should treat that as
    "no constraint" (safe no-op) rather than a miscompile.
    """
    try:
        mesh = getattr(module, "mesh", None)
        n = getattr(mesh, "mpmd_dim", None)
        if n is None and hasattr(module, "_pipeline_physical_stage_count"):
            n = int(module._pipeline_physical_stage_count())
        if n is None or int(n) <= 1:
            return None
        terminal_loc = schedule.terminal_loc(int(n))
        if isinstance(terminal_loc, (tuple, list)):
            return int(terminal_loc[0])
        return int(terminal_loc)
    except Exception:
        return None


def _mpmd_host_replicate_scalar(value: tp.Any) -> tp.Any:
    """Make a scheduled-MPMD scalar (e.g. the step loss) host-fetchable on every controller.

    The scheduled VJP computes its scalar loss on the *terminal* pipeline stage's device
    submesh. Under multi-controller (multi-host) execution every controller process that
    does not own a device of that submesh holds a ``jax.Array`` with **zero** addressable
    shards, so ``jax.device_get(loss)`` (used for the ``break_on_nan`` guard and by the
    trainer for metrics/logging) raises ``Fetching value for jax.Array that spans
    non-addressable (non process local) devices``.

    This broadcasts the value from the single lowest-indexed owning process to **all**
    processes through an all-processes psum (``broadcast_one_to_all``), so host-side
    bookkeeping works. ``NaN``/``Inf`` are preserved (``nan + 0 + ... == nan``), so the
    NaN guard still fires correctly. Single-process runs are returned unchanged.

    Note: we deliberately do **not** short-circuit on ``value.is_fully_addressable`` --
    that predicate is process-local, so doing so could make some controllers skip the
    collective while others enter it (deadlock). When ``process_count > 1`` every
    controller must take the same branch.
    """
    try:
        proc_count = int(jax.process_count())
    except Exception:
        return value
    if proc_count <= 1:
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

    src_proc = owner_procs[0]
    is_source = int(jax.process_index()) == src_proc
    if is_source:
        local = np.asarray(jax.device_get(value)).astype(np.float32).reshape(())
    else:
        local = np.zeros((), dtype=np.float32)
    gathered = multihost_utils.broadcast_one_to_all(local, is_source=is_source)
    return jnp.asarray(np.asarray(gathered).reshape(()))


def _stage_local_gradients_finite(gradients: tp.Any) -> bool:
    """Host-side check that every floating leaf of a stage-local gradient tree is finite.

    Leaves are reduced per device set (one pipeline stage each) and every stage's flag is made
    host-fetchable on all controllers, so each process takes the same skip decision.
    """
    groups: dict[tp.Any, jax.Array] = {}
    for leaf in tu.tree_leaves(gradients):
        if not hasattr(leaf, "dtype") or not jnp.issubdtype(leaf.dtype, jnp.inexact):
            continue
        sharding = getattr(leaf, "sharding", None)
        key = frozenset(sharding.device_set) if sharding is not None else None
        flag = jnp.all(jnp.isfinite(leaf))
        groups[key] = flag if key not in groups else jnp.logical_and(groups[key], flag)
    for flag in groups.values():
        value = _mpmd_host_replicate_scalar(flag.astype(jnp.float32))
        if not bool(jax.device_get(value) > 0.5):
            return False
    return True


def _delete_stage_local_gradients(gradients: tp.Any) -> None:
    """Best-effort release of stage-local gradient buffers of a skipped update."""
    for leaf in tu.tree_leaves(gradients):
        delete = getattr(leaf, "delete", None)
        if callable(delete):
            try:
                delete()
            except Exception:
                pass


def _resolve_scheduled_update_gate(aux: dict[str, tp.Any] | None) -> tuple[dict[str, tp.Any] | None, bool | None]:
    """Pop :data:`SCHEDULED_UPDATE_GATE_KEY` from host-replicated ``aux`` and decide the update.

    Returns:
        ``(aux_without_gate, gate)`` where ``gate`` is ``None`` when the loss reported no gate,
        else a host bool that every controller computes from the same broadcast value. A
        non-finite gate value closes the gate (fail closed).
    """
    if not aux or SCHEDULED_UPDATE_GATE_KEY not in aux:
        return aux, None
    aux = dict(aux)
    value = aux.pop(SCHEDULED_UPDATE_GATE_KEY)
    if value is None:
        return aux, None
    host = float(np.asarray(jax.device_get(value), dtype=np.float64).reshape(()))
    gate = bool(np.isfinite(host) and host >= 1.0 - _SCHEDULED_UPDATE_GATE_TOLERANCE)
    return aux, gate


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
    """Apply stage-local gradients via the optimizer's PP-aware update path.

    ``update_gate`` (a host bool, identical on every controller) gates the whole update:
    ``False`` returns the unchanged state on every stage and ``step_skipped = 1.0`` is added to
    the metrics; ``True`` adds ``step_skipped = 0.0``; ``None`` (no gate) keeps the historical
    behaviour and metrics.

    Used by the scheduled training-step path so each pipeline stage updates
    only its local shard of parameters and optimizer state.  Honors a
    ``break_on_nan`` LossConfig by returning the unchanged state when the
    loss is ``NaN``, and ``skip_nonfinite_updates`` by returning it when the
    loss or any floating gradient leaf is non-finite.

    Args:
        state: Current model/optimizer state.
        gradients: Stage-local gradient pytree.
        loss: Scalar loss value used for metrics and NaN detection.
        loss_config: Optional :class:`LossConfig`; ``break_on_nan`` is
            consulted.
        learning_rate_fn: Schedule function for the optimizer.
        aux: Optional auxiliary-metric mapping from the scheduled VJP
            (``z_loss``, ``accuracy``, ...) threaded into the returned
            :class:`LossMetrics`.

    Returns:
        ``(new_state, metrics)`` after applying the optimizer update; or
        ``(state, metrics)`` unchanged on a NaN loss when ``break_on_nan``
        is set.

    Raises:
        RuntimeError: If the state's optimizer is missing or does not
            implement :meth:`apply_gradients_stage_local`.
    """
    aux = aux or {}
    metrics = update_metrics(
        metrics=LossMetrics(
            loss=loss,
            z_loss=aux.get("z_loss"),
            accuracy=aux.get("accuracy"),
            weight_sum=aux.get("weight_sum"),
            other_metrics={key: value for key, value in aux.items() if key not in {"z_loss", "accuracy", "weight_sum"}},
        ),
        learning_rate_fn=learning_rate_fn,
        step=state.step,
        gradients=None,
    )
    if update_gate is not None:
        other_metrics = dict(metrics.other_metrics or {})
        other_metrics["step_skipped"] = jnp.asarray(0.0 if update_gate else 1.0, dtype=jnp.float32)
        metrics = metrics.replace(other_metrics=other_metrics)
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

    new_state = state.replace(step=state.step + 1, graphstate=graphstate, opt_state=opt_state)
    return new_state, metrics


def _run_scheduled_value_and_grad(
    *,
    value_and_grad: _ScheduledValueAndGradFn,
    graphstate: tp.Any,
    batch: dict,
    batch_size: int,
    minibatch_size: int,
    microbatch_weight_fn: tp.Callable[..., tp.Any] | None = None,
) -> tuple[jax.Array, tp.Any, tp.Any]:
    """Accumulate scheduled calls using their share of the global objective weight.

    SpectraX normalizes pipeline microbatch weights within each call. The outer
    accumulation must weight each resulting chunk mean by that chunk's total
    weight, not average the means uniformly. Adapters without a weight callable
    retain uniform reduction (including the separate CE/aux split objective).
    ``weight_sum`` is an additive counter and is never mean-reduced.

    Args:
        value_and_grad: The compiled scheduled value-and-grad callable.
        graphstate: The state pytree to differentiate against.
        batch: The full minibatch dictionary.
        batch_size: Total batch size (leading dimension of ``batch``).
        minibatch_size: Size of each accumulation step.
        microbatch_weight_fn: Same weight callable used by the pipeline runtime.

    Returns:
        ``(loss, gradients, aux)`` aggregated across all accumulation steps.
    """
    num_accum_steps = batch_size // minibatch_size
    if num_accum_steps == 1:
        return value_and_grad(graphstate, batch)

    scales_f = [1.0 / float(num_accum_steps)] * num_accum_steps
    if microbatch_weight_fn is not None:
        # Convert scalar weights to host Python floats (after host replication on
        # multi-host MPMD) so multiplying stage-local gradient leaves never mixes
        # committed single-device arrays across disjoint per-stage submeshes.
        weights_f = [
            float(
                jax.device_get(
                    _mpmd_host_replicate_scalar(
                        jnp.asarray(
                            microbatch_weight_fn(
                                graphstate,
                                _slice_batch_for_scheduled_step(
                                    batch, batch_size, index * minibatch_size, minibatch_size
                                ),
                            ),
                            jnp.float32,
                        )
                    )
                )
            )
            for index in range(num_accum_steps)
        ]
        total = sum(w for w in weights_f if w > 0.0)
        if total > 0.0:
            scales_f = [w / total if w > 0.0 else 0.0 for w in weights_f]
        else:
            scales_f = [0.0] * num_accum_steps

    def _scale_leaf_fp32(x: tp.Any, scale_val: float) -> tp.Any:
        arr = jnp.asarray(x)
        if jnp.issubdtype(arr.dtype, jnp.inexact):
            return arr.astype(jnp.float32) * scale_val
        return arr * scale_val

    def _restore_dtype(acc: tp.Any, template: tp.Any) -> tp.Any:
        dt = getattr(template, "dtype", None)
        if dt is not None and jnp.issubdtype(dt, jnp.inexact):
            return acc.astype(dt)
        return acc

    def _zero_like_safe(template: tp.Any) -> tp.Any:
        if isinstance(template, jax.Array):
            return jnp.zeros_like(template)
        arr = jnp.asarray(template)
        return jnp.zeros_like(arr)

    loss_acc = None
    grad_acc = None
    aux_acc = None
    weight_sum = None
    template_loss = None
    template_grads = None
    template_aux = None
    # Preserve unweighted gate-sum / presence indicators (e.g. ``grpo_gate_sums/*``)
    # via uniform averaging when all outer accumulation chunks have zero weight, so
    # zero-gradient all-discarded steps still report exact behaviour diagnostics and
    # do not zero out ``has_behavior`` / crash startup parity checks.
    gate_aux_acc: dict[str, tp.Any] = {}
    uniform_scale = 1.0 / float(num_accum_steps)
    for index, scale_val in enumerate(scales_f):
        minibatch = _slice_batch_for_scheduled_step(batch, batch_size, index * minibatch_size, minibatch_size)
        loss_i, gradients_i, aux_i = value_and_grad(graphstate, minibatch)
        if template_loss is None:
            template_loss = loss_i
            template_grads = gradients_i
            template_aux = aux_i
        if isinstance(aux_i, collections.abc.Mapping):
            if aux_i.get("weight_sum") is not None:
                count = jnp.asarray(aux_i["weight_sum"], jnp.float32)
                weight_sum = count if weight_sum is None else weight_sum + count
            if scale_val <= 0.0:
                for key, value in aux_i.items():
                    if isinstance(key, str) and key.startswith("grpo_gate_sums/"):
                        scaled_gate = _scale_leaf_fp32(value, uniform_scale)
                        gate_aux_acc[key] = (
                            scaled_gate if key not in gate_aux_acc else jnp.add(gate_aux_acc[key], scaled_gate)
                        )
        if scale_val <= 0.0:
            # Skip zero-weight chunks before multiplying so NaN/Inf on empty chunks
            # cannot poison the accumulated loss, gradients, or auxiliary metrics.
            continue
        scaled_loss = _scale_leaf_fp32(loss_i, scale_val)
        scaled_grads = jax.tree_util.tree_map(lambda x, s=scale_val: _scale_leaf_fp32(x, s), gradients_i)
        loss_acc = scaled_loss if loss_acc is None else loss_acc + scaled_loss
        grad_acc = scaled_grads if grad_acc is None else jax.tree_util.tree_map(jnp.add, grad_acc, scaled_grads)
        if aux_i is not None:
            scaled_aux = jax.tree_util.tree_map(lambda x, s=scale_val: _scale_leaf_fp32(x, s), aux_i)
            aux_acc = scaled_aux if aux_acc is None else jax.tree_util.tree_map(jnp.add, aux_acc, scaled_aux)

    if template_loss is None or template_grads is None:
        raise ValueError("Gradient accumulation produced no minibatches.")
    if loss_acc is None or grad_acc is None:
        loss_acc = _zero_like_safe(template_loss)
        grad_acc = jax.tree_util.tree_map(_zero_like_safe, template_grads)
        if template_aux is not None:
            aux_acc = jax.tree_util.tree_map(_zero_like_safe, template_aux)
            if gate_aux_acc and isinstance(aux_acc, collections.abc.Mapping):
                aux_acc = {
                    **aux_acc,
                    **{key: _restore_dtype(val, template_aux[key]) for key, val in gate_aux_acc.items()},
                }
    else:
        loss_acc = _restore_dtype(loss_acc, template_loss)
        grad_acc = jax.tree_util.tree_map(_restore_dtype, grad_acc, template_grads)
        if aux_acc is not None and template_aux is not None:
            aux_acc = jax.tree_util.tree_map(_restore_dtype, aux_acc, template_aux)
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
    eval_fallback_factory: tp.Callable[[], tp.Callable[..., tp.Any]] | None = None,
) -> tp.Callable[..., tp.Any]:
    """Build the scheduled-VJP version of a registered trainer step.

    Wraps the trainer-supplied ``step_fn`` with a SpectraX-scheduled
    value-and-grad path: gradient accumulation is run via
    :func:`_run_scheduled_value_and_grad` and the resulting stage-local
    gradients are applied through :func:`_apply_stage_local_gradients`.

    Args:
        step_fn: The original trainer step function.
        mesh: Device mesh used for the scheduled compilation.
        schedule: The MPMD pipeline schedule (e.g. 1F1B, GPipe).
        batch_argnums: Position(s) of batch-typed arguments inside the
            trainer step signature.
        static_argnums: Position(s) of static (compile-time constant)
            arguments.
        adapter: The :class:`ScheduledLossAdapter` describing how to
            extract the scalar loss from ``step_fn``.

    Returns:
        A callable with the same ``(state, batch, ...)`` signature as
        ``step_fn`` that runs through the scheduled VJP path.

    Raises:
        ValueError: If ``mesh`` is ``None``.
    """
    if mesh is None:
        raise ValueError("mpmd_scheduler requires compile_trainer_step(..., mesh=...).")

    step_signature = inspect.signature(step_fn)
    scheduled_vag = _ScheduledValueAndGradCompiler(
        mesh=mesh,
        schedule=schedule,
        batch_argnums=batch_argnums,
        adapter=adapter,
        jit_kwargs=dict(jit_kwargs or {}),
    )
    eval_fallback: tp.Callable[..., tp.Any] | None = None

    def scheduled_training_step(
        state: EasyDeLState,
        batch: collections.abc.Mapping[str, jax.Array],
        *step_args: tp.Any,
        **step_kwargs: tp.Any,
    ) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
        """Run one scheduled-VJP training step (or marker-based eval fallback when eval mode is requested)."""
        nonlocal eval_fallback
        bound = step_signature.bind(state, batch, *step_args, **step_kwargs)
        bound.apply_defaults()
        bound_arguments = dict(bound.arguments)
        is_eval_call = (
            bound_arguments.get("is_training") is False
            or bound_arguments.get("is_train") is False
            or bound_arguments.get("mode") == "eval"
        )
        if is_eval_call and eval_fallback_factory is not None:
            if eval_fallback is None:
                eval_fallback = eval_fallback_factory()
            return eval_fallback(state, batch, *step_args, **step_kwargs)
        batch = dict(batch)
        loss_config = bound_arguments.get("loss_config")
        learning_rate_fn = bound_arguments.get("learning_rate_fn")
        gradient_accumulation_steps = bound_arguments.get("gradient_accumulation_steps", 1)
        batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=gradient_accumulation_steps,
            batch_partition_spec=bound_arguments.get("partition_spec"),
        )
        bound_arguments["batch"] = batch
        bound_arguments["partition_spec"] = partition_spec
        call = ScheduledStepCall(
            step_fn=step_fn,
            state=state,
            batch=batch,
            args=step_args,
            kwargs=step_kwargs,
            bound_arguments=bound_arguments,
            schedule=schedule,
        )
        original_call = call
        if adapter.prepare_batch is not None:
            _t_prep = time.perf_counter()
            batch = dict(adapter.prepare_batch(call))
            _log_sched_section("prepare_batch (teacher/ref fwd)", _t_prep, batch)
            batch_size, minibatch_size, partition_spec = make_assertions_and_get_sizes(
                batch=batch,
                gradient_accumulation_steps=gradient_accumulation_steps,
                batch_partition_spec=bound_arguments.get("partition_spec"),
            )
            bound_arguments["batch"] = batch
            bound_arguments["partition_spec"] = partition_spec
            call = ScheduledStepCall(
                step_fn=step_fn,
                state=state,
                batch=batch,
                args=step_args,
                kwargs=step_kwargs,
                bound_arguments=bound_arguments,
                schedule=schedule,
            )

        value_and_grad = scheduled_vag.get(call)
        _t_vag = time.perf_counter()
        loss, gradients, aux = _run_scheduled_value_and_grad(
            value_and_grad=value_and_grad,
            graphstate=state.graphstate,
            batch=batch,
            batch_size=batch_size,
            minibatch_size=minibatch_size,
            microbatch_weight_fn=scheduled_vag.cached_microbatch_weight_fn,
        )
        _log_sched_section("value_and_grad (student fwd+bwd)", _t_vag, (loss, gradients))
        loss = _mpmd_host_replicate_scalar(loss)
        if aux is not None:
            aux = {key: _mpmd_host_replicate_scalar(value) for key, value in dict(aux).items()}
        if adapter.finalize_aux is not None:
            aux = adapter.finalize_aux(original_call, aux)
        aux, update_gate = _resolve_scheduled_update_gate(aux)
        _t_opt = time.perf_counter()
        out = _apply_stage_local_gradients(
            state=state,
            gradients=gradients,
            loss=loss,
            loss_config=loss_config,
            learning_rate_fn=learning_rate_fn,
            aux=aux,
            update_gate=update_gate,
        )
        _log_sched_section("apply_stage_local_gradients (opt)", _t_opt, out)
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
    """Compile a nested trainer helper through the shared SpectraX jit surface.

    Convenience wrapper around :func:`compile_trainer_step` for helpers
    that are not primary training/evaluation step functions (e.g.
    teacher/reference forwards, sample generators).

    Args:
        fn: The auxiliary helper callable.
        mesh: Optional device mesh override forwarded to ``spx.jit``.
        arguments: Optional :class:`TrainingArguments` instance used to
            inherit MPMD schedule configuration.
        in_shardings: Optional input sharding override.
        out_shardings: Optional output sharding override.
        **jit_kwargs: Additional keyword arguments forwarded verbatim
            to ``spx.jit``.

    Returns:
        A jit-compiled callable wrapping ``fn``.
    """

    return compile_trainer_step(
        fn,
        mesh=mesh,
        arguments=arguments,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        **jit_kwargs,
    )


def _infer_batch_size(batch: tp.Any) -> int:
    """Infer batch size from the most common leading dimension in the batch pytree.

    Walks the leaves of ``batch``, collects each leaf's leading axis
    size, and returns the mode. Robust to extra leaves whose first
    dimension does not represent the batch (e.g. scalar metadata or
    multimodal tensors with their own leading axis).

    Args:
        batch: Batch pytree (typically a dict of JAX arrays).

    Returns:
        The most frequent leading-axis size across array leaves.

    Raises:
        ValueError: If no array-typed leaf exposes a leading dimension.
    """

    leaves = tu.tree_leaves(batch)
    leading_dims: list[int] = []
    fallback_dims: list[int] = []
    for path, leaf in tu.tree_leaves_with_path(batch):
        shape = tuple(getattr(leaf, "shape", ()) or ())
        if not shape:
            continue
        fallback_dims.append(int(shape[0]))
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        if key in _NON_BATCH_LEADING_KEYS:
            continue
        if key == "position_ids" and len(shape) >= 3 and int(shape[0]) == 3:
            leading_dims.append(int(shape[1]))
            continue
        leading_dims.append(int(shape[0]))
    if not leading_dims:
        leading_dims = fallback_dims
    if not leading_dims:
        keys = list(batch.keys())[:8] if isinstance(batch, dict) else "n/a"
        leaf_types = sorted({type(leaf).__name__ for leaf in leaves[:64]})
        raise ValueError(
            "Unable to infer batch size from `batch`; expected at least one array leaf with a leading batch "
            f"dimension. Got batch type={type(batch).__name__}, keys={keys}, num_leaves={len(leaves)}, "
            f"leaf types={leaf_types} - non-array leaves usually mean the dataloader/collator emitted python "
            "lists or raw (untokenized) rows instead of stacked arrays."
        )
    return collections.Counter(leading_dims).most_common(1)[0][0]


def update_metrics(
    metrics: LossMetrics,
    learning_rate_fn: tp.Callable,
    step: int | jax.Array,
    gradients: jax.Array | None,
) -> LossMetrics:
    """
    Updates the given metrics with the current learning rate and gradient norms.

    Args:
            metrics (LossMetrics): An instance of LossMetrics to be updated.
            learning_rate_fn (tp.Callable): A callable that returns the learning rate given the current step.
            step (int | jax.Array): The current training step.
            gradients (Optional(jax.Array)): The gradients to compute norms from.

    Returns:
            LossMetrics: The updated metrics with learning rate and gradient norms.
    """
    if learning_rate_fn is not None:
        metrics.learning_rate = learning_rate_fn(step)
    if gradients is not None:
        grad_norms = tu.tree_map(jnp.linalg.norm, gradients)
        metrics.max_grad_norm = tu.tree_reduce(jnp.maximum, grad_norms)
        grad_size = tu.tree_reduce(jnp.add, tu.tree_map(jnp.size, grad_norms))
        grad_sum = tu.tree_reduce(jnp.add, tu.tree_map(jnp.sum, grad_norms))
        metrics.mean_grad_norm = grad_sum / grad_size
        metrics.grad_norms = grad_norms
    return metrics


def update_state_respectfully(
    state: EasyDeLState,
    gradients: jax.Array,
    loss_config: LossConfig | None,
    metrics: LossMetrics,
) -> EasyDeLState:
    """
    Updates the state of the model respectfully based on the provided gradients, loss configuration, and metrics.

    Args:
            state (EasyDeLState): The current state of the model.
            gradients (jax.Array): The gradients to be applied to the model's parameters.
            loss_config (LossConfig): Configuration for the loss, including conditions for breaking on NaN values.
            metrics (LossMetrics): Metrics containing the loss value.

    Returns:
            EasyDeLState: The updated state of the model.
    """
    guard_nonfinite = loss_config is not None and bool(getattr(loss_config, "skip_nonfinite_updates", False))
    if FAST_COMPILE and not guard_nonfinite:
        return state.apply_gradients(grads=gradients)
    else:

        def update_fn(args):
            """Apply ``gradients`` to ``state`` via ``apply_gradients``.

            Args:
                args: ``(state, gradients)`` tuple.

            Returns:
                The updated state.
            """
            state, gradients = args
            return state.apply_gradients(grads=gradients)

        def skip_fn(args):
            """Return ``state`` unchanged (used when the gradient step is skipped).

            Args:
                args: ``(state, gradients)`` tuple; gradients are ignored.

            Returns:
                The original state.
            """
            state, _ = args
            return state

        should_update = jnp.asarray(True)
        if loss_config is not None:
            if guard_nonfinite:
                should_update = jnp.all(jnp.isfinite(metrics.loss))
            elif loss_config.break_on_nan:
                should_update = jnp.logical_not(jnp.any(jnp.isnan(metrics.loss)))
            if guard_nonfinite:
                should_update = jnp.logical_and(should_update, _tree_all_finite(gradients))
        state = lax.cond(should_update, update_fn, skip_fn, (state, gradients))
        return state


def _tree_all_finite(tree: tp.Any) -> jax.Array:
    """Return a scalar bool that is True when every inexact leaf of ``tree`` is finite.

    Args:
        tree: Pytree of arrays (typically gradients). Non-floating leaves are ignored.

    Returns:
        A scalar boolean array.
    """
    flags = [
        jnp.all(jnp.isfinite(leaf))
        for leaf in tu.tree_leaves(tree)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.inexact)
    ]
    if not flags:
        return jnp.asarray(True)
    return functools.reduce(jnp.logical_and, flags)


def slice_host_minibatch(batch: tp.Any, batch_size: int, start_index: int, minibatch_size: int) -> tp.Any:
    """Host-side twin of :func:`_slice_batch_for_scheduled_step` for execution-mode accumulation.

    Same per-leaf rule (the leaf's batch axis is resolved by key, shared keys pass through), but numpy
    leaves are basic-sliced (views, no device transfer) and ``jax.Array`` leaves keep their own sharding.

    Args:
        batch: Host batch (dict of numpy arrays or jax arrays).
        batch_size: The full batch's leading dimension.
        start_index: First row of the microbatch.
        minibatch_size: Rows per microbatch.

    Packed image-embed leaves (``image_embeds`` indexed by embed row) are re-selected for the microbatch's
    batch rows by :func:`slice_packed_embed_leaves`; they keep their full static row count.

    Returns:
        The microbatch, same structure as ``batch``.

    Raises:
        ValueError: If packed embed leaves carry unusable row-ownership markers.
    """
    start = int(start_index)
    stop = start + int(minibatch_size)
    packed = {}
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
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS or key in passthrough:
            return arr
        axis = infer_prompt_batch_axis(arr, batch_size, key=key)
        if axis is None:
            return arr
        if isinstance(arr, jax.Array):
            out = lax.slice_in_dim(arr, start, stop, axis=axis)
            sharding = getattr(arr, "sharding", None)
            return out if sharding is None else jax.device_put(out, sharding)
        index = [slice(None)] * arr.ndim
        index[axis] = slice(start, stop)
        return arr[tuple(index)]

    out = jax.tree_util.tree_map_with_path(_slice_leaf, batch)
    if packed:
        out = {**out, **packed}
    return out


def zero_gradient_accumulator(graphstate: tp.Any) -> dict[str, tp.Any]:
    """Fresh execution-mode accumulator: fp32 zeros shaped like ``graphstate`` plus weight / count scalars.

    Args:
        graphstate: The parameter tree (arrays or ``ShapeDtypeStruct``s).

    Returns:
        ``{"grads": fp32 zeros, "weight": f32 0, "count": i32 0}``.
    """
    return {
        "grads": jax.tree_util.tree_map(lambda x: jnp.zeros(tuple(x.shape), jnp.float32), graphstate),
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
    """Add one microbatch's ``w * grads`` (fp32) into ``accumulator``.

    ``w`` is ``microbatch_weight_fn(graphstate, minibatch)`` (the same callable :func:`minibatch_call` takes)
    or ``1`` when it is ``None``, so dividing by the summed weight reproduces :func:`minibatch_call`.

    Returns:
        ``(accumulator, step_metrics, weight)``; the metrics are the microbatch's own.
    """
    if microbatch_weight_fn is None:
        weight = jnp.ones((), jnp.float32)
    else:
        weight = jnp.asarray(microbatch_weight_fn(graphstate, minibatch), jnp.float32).reshape(())
    (_, step_metrics), step_grads = grad_fn(graphstate, minibatch)
    grads = jax.tree_util.tree_map(
        lambda a, g: a + jnp.where(weight > 0, g.astype(jnp.float32) * weight, jnp.float32(0.0)),
        accumulator["grads"],
        step_grads,
    )
    new_acc = {"grads": grads, "weight": accumulator["weight"] + weight, "count": accumulator["count"] + 1}
    return new_acc, step_metrics, weight


def fold_microbatch_metrics(acc_metrics: tp.Any, step_metrics: tp.Any, weight: jax.Array) -> tp.Any:
    """Fold one microbatch's metrics as ``acc + w * m`` in fp32; ``LossMetrics.weight_sum`` is summed plainly.

    Args:
        acc_metrics: Running fold (``None`` for the first microbatch).
        step_metrics: The microbatch's metrics.
        weight: The microbatch weight returned by :func:`accumulate_microbatch`.

    Returns:
        The updated fold.
    """
    weight = jnp.asarray(weight, jnp.float32)

    def _weighted_metric(s: tp.Any) -> jax.Array:
        return jnp.where(weight > 0, jnp.asarray(s, jnp.float32) * weight, jnp.float32(0.0))

    if acc_metrics is None:
        out = jax.tree_util.tree_map(_weighted_metric, step_metrics)
        prev_weight_sum = jnp.zeros((), jnp.float32)
    else:
        out = jax.tree_util.tree_map(lambda a, s: a + _weighted_metric(s), acc_metrics, step_metrics)
        prev_weight_sum = getattr(acc_metrics, "weight_sum", None)
    if isinstance(step_metrics, LossMetrics) and step_metrics.weight_sum is not None:
        out = out.replace(weight_sum=prev_weight_sum + jnp.asarray(step_metrics.weight_sum, jnp.float32))
    return out


def finalize_accumulation(
    accumulator: dict[str, tp.Any], acc_metrics: tp.Any, graphstate: tp.Any
) -> tuple[tp.Any, tp.Any]:
    """Divide the accumulated sums by the summed weight; gradients are cast back to the parameter dtypes.

    A zero summed weight divides by one (every weighted term is then zero).

    Returns:
        ``(gradients, metrics)``.
    """
    total = accumulator["weight"]
    norm = jnp.where(total > 0, total, jnp.float32(1.0))
    grads = jax.tree_util.tree_map(lambda g, p: (g / norm).astype(p.dtype), accumulator["grads"], graphstate)
    weight_sum = getattr(acc_metrics, "weight_sum", None) if isinstance(acc_metrics, LossMetrics) else None
    metrics = jax.tree_util.tree_map(lambda m: m / norm, acc_metrics)
    if weight_sum is not None:
        metrics = metrics.replace(weight_sum=weight_sum)
    return grads, metrics


_GRAD_SYNC_PACKED_EMBED_KEYS: tp.Final[frozenset[str]] = frozenset(
    {"image_embeds", "image_embed_positions", "image_embed_mask", *PACKED_EMBED_PER_IMAGE_KEYS}
)


def _build_grad_sync_batch_pspecs(
    batch: tp.Any,
    batch_size: int,
    batch_sync_axis: str | tuple[str, ...],
    *,
    prompt_group_size: int | None = None,
) -> tuple[tp.Any, str | None]:
    """Build per-leaf ``PartitionSpec``s for ``shard_map`` gradient sync, or return an incompatibility reason.

    Matches :func:`infer_prompt_batch_axis` (handling mRoPE ``(3, B, S)`` position IDs
    by sharding axis 1) and :func:`dp_sharding._batch_compatible_with_dp_vmap`
    (replicating ``SHARED_GENERATION_MODEL_INPUT_KEYS`` and scalars, while rejecting
    ``prompt_group_size > 1``, packed-embed leaves, and non-scalar leaves unaligned
    with ``batch_size`` so callers fall back cleanly to ``"per_microbatch"``).
    """
    if prompt_group_size is not None and int(prompt_group_size) > 1:
        return None, f"prompt_group_size={prompt_group_size} > 1"

    incompatible: list[str] = []

    def _leaf_pspec(path, x):
        if x is None:
            return jax.sharding.PartitionSpec()
        shape = getattr(x, "shape", None)
        if shape is None or len(shape) == 0:
            return jax.sharding.PartitionSpec()
        key = next((entry.key for entry in reversed(path) if isinstance(entry, tu.DictKey)), None)
        if key in SHARED_GENERATION_MODEL_INPUT_KEYS:
            return jax.sharding.PartitionSpec()
        if key in _GRAD_SYNC_PACKED_EMBED_KEYS:
            incompatible.append(f"packed-embed key {key!r}")
            return jax.sharding.PartitionSpec()
        axis = infer_prompt_batch_axis(x, batch_size, key=key)
        if axis is None:
            incompatible.append(f"unaligned leaf {key!r} with shape {tuple(shape)!r}")
            return jax.sharding.PartitionSpec()
        spec: list[tp.Any] = [None] * len(shape)
        spec[axis] = batch_sync_axis
        return jax.sharding.PartitionSpec(*spec)

    pspecs = jax.tree_util.tree_map_with_path(_leaf_pspec, batch)
    if incompatible:
        return None, incompatible[0]
    return pspecs, None


def minibatch_call(
    state: EasyDeLState,
    batch: dict,
    minibatch_size: int,
    grad_fn: tp.Callable[[jax.Array, dict], tuple[jax.Array, LossMetrics]],
    microbatch_weight_fn: tp.Callable[[tp.Any, dict], jax.Array] | None = None,
    prompt_group_size: int | None = None,
    gradient_sync_mode: str | None = None,
    param_shardings: tp.Any = None,
) -> tuple[jax.Array, LossMetrics]:
    """
    Processes batch in smaller chunks for gradient accumulation using jax.lax.scan.

    ``microbatch_weight_fn(tree, minibatch) -> scalar`` optionally weights each
    microbatch (e.g. by its valid-token count). With weights ``w_i`` the result is
    ``sum_i w_i * g_i / sum_i w_i``, which reproduces the full-batch value of a
    token-mean loss even when microbatches hold different numbers of valid tokens
    (the uniform ``1/num_accum_steps`` average does not). This is the same
    estimator the scheduled MPMD path uses via ``sxvalue_and_grad(...,
    microbatch_weight_fn=...)``. When every weight is zero the uniform average is
    used.

    Rather than reshaping the whole batch into
    ``(num_accum_steps, minibatch_size, ...)``, this slices minibatches from the
    original batch inside the scan body. That is friendlier to sharded arrays
    coming from model forwards (for example cached teacher hidden states in
    distillation), where introducing a new leading accumulation axis can confuse
    downstream partitioned computations.

    Contract (IMPORTANT): the accumulated gradients and intensive metrics are
    **averaged** by ``1/num_accum_steps`` (or the optional normalized weights);
    ``LossMetrics.weight_sum`` is an additive counter and is summed instead.
    Averaging gradients is correct only for an *intensive* loss - one
    whose ``grad_fn`` normalizer scales with the microbatch (a per-example mean,
    or a masked mean over the microbatch's own tokens). Such losses reconstruct
    the full-batch value under averaging.

    An *extensive* loss - normalized by a GLOBAL batch-level scalar carried in the
    batch (e.g. ``num_items_in_batch = jnp.sum(completion_mask)`` computed over the
    full batch) - is silently scaled by ``1/num_accum_steps``: a 0-dim scalar is
    NOT sliced (see ``_slice_leaf`` below), so each microbatch divides its own
    token-sum by the *global* count, and the K per-microbatch gradients already
    sum to the correct full-batch gradient before the ``÷K`` average shrinks it.
    Trainers using the global ``num_items_in_batch`` convention (GRPO ``dapo`` /
    ``cispo`` / ``vespo`` / ``dppo``, SDPO) must therefore divide that global
    normalizer by ``gradient_accumulation_steps`` in their loss (see
    ``group_relative_policy_optimization._fn._global_token_normalizer``) so the
    average recombines correctly. Do NOT add a global-scalar normalizer to a loss
    without that compensation.
    """
    batch_size = _infer_batch_size(batch)
    if minibatch_size <= 0:
        raise ValueError(f"`minibatch_size` must be > 0, got {minibatch_size}.")

    num_accum_steps = batch_size // minibatch_size
    if num_accum_steps * minibatch_size != batch_size:
        raise ValueError(
            f"Batch size ({batch_size}) must be divisible by minibatch_size "
            f"({minibatch_size}) for gradient accumulation."
        )
    if num_accum_steps > 1:
        from .grad_sync import (
            VALID_GRADIENT_SYNC_MODES,
            all_gather_param_leaf_in_shard_map,
            get_active_gradient_sync_mode,
            get_active_gradient_sync_param_shardings,
            reduce_grad_tree_in_shard_map,
            resolve_grad_sync_plan,
            unwrap_value_and_grad_loss_fn,
            value_and_grad_zero2_streaming,
        )

        eff_sync_mode = get_active_gradient_sync_mode() if gradient_sync_mode is None else gradient_sync_mode
        if eff_sync_mode not in VALID_GRADIENT_SYNC_MODES:
            raise ValueError(f"`gradient_sync_mode` must be one of {VALID_GRADIENT_SYNC_MODES}, got {eff_sync_mode!r}.")

        sync_plan = None
        if eff_sync_mode != "per_microbatch":
            active_mesh = spx.get_incontext_mesh(raise_error=False)
            resolved_p_shardings = (
                param_shardings if param_shardings is not None else get_active_gradient_sync_param_shardings()
            )
            if resolved_p_shardings is None:
                leaf_shardings = jax.tree_util.tree_map(
                    lambda x: getattr(x, "sharding", jax.sharding.PartitionSpec()),
                    state.graphstate,
                )
                has_named = any(
                    isinstance(sh, jax.sharding.NamedSharding) for sh in jax.tree_util.tree_leaves(leaf_shardings)
                )
                if has_named:
                    resolved_p_shardings = leaf_shardings
                elif hasattr(state, "model") and hasattr(state.model, "resolve_sharding_for_tree"):
                    try:
                        resolved_p_shardings = state.model.resolve_sharding_for_tree(state.graphstate)
                    except Exception:
                        resolved_p_shardings = leaf_shardings
                else:
                    resolved_p_shardings = leaf_shardings
            if active_mesh is None:
                for sh in jax.tree_util.tree_leaves(resolved_p_shardings):
                    if hasattr(sh, "mesh"):
                        active_mesh = sh.mesh
                        break
            sync_plan = resolve_grad_sync_plan(
                eff_sync_mode,
                active_mesh,
                resolved_p_shardings,
                param_shapes=state.graphstate,
            )
            if sync_plan is None:
                logger.warn_once(
                    f"minibatch_call: gradient_sync_mode={eff_sync_mode!r} is ineligible on the active mesh; "
                    "falling back to 'per_microbatch'."
                )
            elif sync_plan.mode in ("zero1", "zero2", "ep_once") and minibatch_size % sync_plan.sync_size != 0:
                logger.warn_once(
                    f"minibatch_call: gradient_sync_mode={eff_sync_mode!r} requires minibatch_size "
                    f"({minibatch_size}) divisible by sync_size ({sync_plan.sync_size}); "
                    "falling back to 'per_microbatch'."
                )
                sync_plan = None

        batch_pspecs = None
        ep_once_unwrapped = None
        if sync_plan is not None and sync_plan.mode in ("zero1", "zero2", "ep_once"):
            batch_pspecs, batch_incompat = _build_grad_sync_batch_pspecs(
                batch,
                batch_size,
                sync_plan.batch_sync_axis,
                prompt_group_size=prompt_group_size,
            )
            if batch_incompat is not None:
                logger.warn_once(
                    f"minibatch_call: gradient_sync_mode={eff_sync_mode!r} is incompatible with batch "
                    f"({batch_incompat}); falling back to 'per_microbatch'."
                )
                sync_plan = None
        if sync_plan is not None and sync_plan.mode == "ep_once" and microbatch_weight_fn is not None:
            ep_once_unwrapped = unwrap_value_and_grad_loss_fn(grad_fn)
            if ep_once_unwrapped is None:
                logger.warn_once(
                    "minibatch_call: gradient_sync_mode='ep_once' with weighted microbatches requires "
                    "an unwrappable jax.value_and_grad(..., has_aux=True) grad_fn so expert gradients "
                    "are weighted before reverse all_to_all; falling back to 'per_microbatch'."
                )
                sync_plan = None

        if sync_plan is not None and sync_plan.mode in ("zero1", "zero2", "ep_once"):
            local_batch_size = batch_size // sync_plan.sync_size
            local_minibatch_size = minibatch_size // sync_plan.sync_size

            def _slice_local_minibatch(tree, start_index):
                return _slice_batch_for_scheduled_step(
                    tree,
                    local_batch_size,
                    start_index,
                    local_minibatch_size,
                    prompt_group_size=None,
                )

            def _shard_accum_body(p_local, batch_local):
                p_work = (
                    jax.tree_util.tree_map(
                        lambda p, sp: all_gather_param_leaf_in_shard_map(p, sp, sync_axes=sync_plan.sync_axes),
                        p_local,
                        sync_plan.param_pspecs,
                    )
                    if sync_plan.mode in ("zero1", "zero2")
                    else p_local
                )
                shape_mb_local = _slice_local_minibatch(batch_local, 0)
                (_, metrics_shape_loc), grads_shape_loc = jax.eval_shape(grad_fn, p_work, shape_mb_local)
                target_dtypes = jax.tree_util.tree_map(lambda s: s.dtype, grads_shape_loc)

                def _loc_metric_zeros(x):
                    return jnp.zeros(x.shape, jnp.float32)

                # Under zero2, keep the gradient accumulator FSDP-sharded
                # (matching ``p_local`` shapes, 1/N size) while preserving
                # ``float0`` / non-inexact tangent dtypes from ``grads_shape_loc``.
                grad_acc_shape_ref = (
                    jax.tree_util.tree_map(
                        lambda p_loc, g_sh: jax.ShapeDtypeStruct(p_loc.shape, g_sh.dtype),
                        p_local,
                        grads_shape_loc,
                    )
                    if sync_plan.mode == "zero2"
                    else grads_shape_loc
                )
                init_acc_loc = {
                    "grads": jax.tree_util.tree_map(_fp32_grad_zeros, grad_acc_shape_ref),
                    "metrics": jax.tree_util.tree_map(_loc_metric_zeros, metrics_shape_loc),
                }
                has_ws = isinstance(metrics_shape_loc, LossMetrics) and metrics_shape_loc.weight_sum is not None
                if has_ws:
                    init_acc_loc["weight_sum"] = jnp.zeros(metrics_shape_loc.weight_sum.shape, dtype=jnp.float32)

                loc_starts = jnp.arange(num_accum_steps, dtype=jnp.int32) * local_minibatch_size
                psum_axis = sync_plan.sync_axes if len(sync_plan.sync_axes) > 1 else sync_plan.sync_axes[0]
                zero2_unwrapped = unwrap_value_and_grad_loss_fn(grad_fn) if sync_plan.mode == "zero2" else None

                if microbatch_weight_fn is None:

                    def _acc_uniform(acc, start_idx):
                        mb_loc = _slice_local_minibatch(batch_local, start_idx)
                        if sync_plan.mode == "zero2" and zero2_unwrapped is not None:
                            raw_loss_fn, allow_int = zero2_unwrapped
                            (_, step_aux), step_grads = value_and_grad_zero2_streaming(
                                raw_loss_fn,
                                acc["grads"],
                                p_work,
                                sync_plan,
                                mb_loc,
                                has_aux=True,
                                divisor=1.0,
                                allow_int=allow_int,
                            )
                        else:
                            (_, step_aux), step_grads = grad_fn(p_work, mb_loc)
                            if sync_plan.mode == "zero2":
                                step_grads = reduce_grad_tree_in_shard_map(
                                    step_grads,
                                    sync_plan,
                                    divisor=1.0,
                                    target_dtypes=jax.tree_util.tree_map(lambda a: a.dtype, acc["grads"]),
                                    squeeze_leading=False,
                                    reduce_all=True,
                                )
                        nxt = {
                            "grads": jax.tree_util.tree_map(_add_grad_leaf, acc["grads"], step_grads),
                            "metrics": jax.tree_util.tree_map(
                                lambda a, m: a + jnp.asarray(m, jnp.float32), acc["metrics"], step_aux
                            ),
                        }
                        if has_ws:
                            nxt["weight_sum"] = acc["weight_sum"] + jnp.asarray(step_aux.weight_sum, jnp.float32)
                        return nxt, None

                    final_loc, _ = jax.lax.scan(_acc_uniform, init_acc_loc, loc_starts, length=num_accum_steps)
                    global_div = float(sync_plan.sync_size * num_accum_steps)
                    if sync_plan.mode == "zero2":

                        def _div_and_cast(g, s):
                            if (
                                getattr(g, "dtype", None) == jax.dtypes.float0
                                or getattr(s, "dtype", None) == jax.dtypes.float0
                            ):
                                return g
                            return _cast_grad_leaf(g / global_div, s)

                        grads_out = jax.tree_util.tree_map(_div_and_cast, final_loc["grads"], grads_shape_loc)
                    else:
                        grads_out = reduce_grad_tree_in_shard_map(
                            final_loc["grads"],
                            sync_plan,
                            divisor=global_div,
                            target_dtypes=target_dtypes,
                            squeeze_leading=False,
                        )
                    metrics_out = jax.tree_util.tree_map(
                        lambda x, s: (
                            (jax.lax.psum(x, psum_axis) / global_div).astype(s.dtype)
                            if jnp.issubdtype(s.dtype, jnp.inexact)
                            else (jax.lax.psum(x, psum_axis) / global_div)
                        ),
                        final_loc["metrics"],
                        metrics_shape_loc,
                    )
                else:
                    raw_w = jax.lax.map(
                        lambda s: jnp.asarray(
                            microbatch_weight_fn(p_work, _slice_local_minibatch(batch_local, s)), jnp.float32
                        ).reshape(()),
                        loc_starts,
                    )
                    pos_w = jnp.where(raw_w > 0, raw_w, jnp.float32(0.0))
                    global_total_w = jax.lax.psum(jnp.sum(pos_w), psum_axis)
                    safe_total_w = jnp.where(global_total_w > 0, global_total_w, jnp.float32(1.0))

                    def _w_add(a, x, w):
                        if (
                            getattr(a, "dtype", None) == jax.dtypes.float0
                            or getattr(x, "dtype", None) == jax.dtypes.float0
                        ):
                            return a
                        x_cast = jnp.asarray(x, a.dtype)
                        return a + jnp.where(w > 0, x_cast * w.astype(a.dtype), jnp.zeros((), a.dtype))

                    def _acc_weighted(acc, xs):
                        start_idx, w = xs
                        mb_loc = _slice_local_minibatch(batch_local, start_idx)
                        if sync_plan.mode == "zero2" and zero2_unwrapped is not None:
                            raw_loss_fn, allow_int = zero2_unwrapped
                            (_, step_aux), red_grads = value_and_grad_zero2_streaming(
                                raw_loss_fn,
                                acc["grads"],
                                p_work,
                                sync_plan,
                                mb_loc,
                                has_aux=True,
                                divisor=1.0,
                                pre_scale=w,
                                allow_int=allow_int,
                            )
                            next_grads = jax.tree_util.tree_map(_add_grad_leaf, acc["grads"], red_grads)
                        elif sync_plan.mode == "ep_once" and ep_once_unwrapped is not None:
                            # Weight the scalar loss BEFORE differentiating so each sending rank's
                            # weight w_r scales its activation cotangents prior to reverse all_to_all
                            # (avoiding mis-weighting expert gradients by the owning rank's weight).
                            raw_loss_fn, allow_int = ep_once_unwrapped

                            def _ep_weighted_loss(p_, mb_, w_):
                                loss_v, aux_v = raw_loss_fn(p_, mb_)
                                w_cast = jnp.where(w_ > 0, w_, jnp.float32(0.0)).astype(loss_v.dtype)
                                scaled_loss = jnp.where(w_ > 0, loss_v * w_cast, jnp.zeros_like(loss_v))
                                return scaled_loss, aux_v

                            (_, step_aux), step_grads = jax.value_and_grad(
                                _ep_weighted_loss,
                                argnums=0,
                                has_aux=True,
                                allow_int=allow_int,
                            )(p_work, mb_loc, w)
                            next_grads = jax.tree_util.tree_map(_add_grad_leaf, acc["grads"], step_grads)
                        else:
                            (_, step_aux), step_grads = grad_fn(p_work, mb_loc)
                            if sync_plan.mode == "zero2":

                                def _scale_grad(g):
                                    if getattr(g, "dtype", None) == jax.dtypes.float0:
                                        return g
                                    return jnp.where(w > 0, g.astype(jnp.float32) * w, jnp.zeros_like(g, jnp.float32))

                                w_grads = jax.tree_util.tree_map(_scale_grad, step_grads)
                                red_grads = reduce_grad_tree_in_shard_map(
                                    w_grads,
                                    sync_plan,
                                    divisor=1.0,
                                    target_dtypes=jax.tree_util.tree_map(lambda a: a.dtype, acc["grads"]),
                                    squeeze_leading=False,
                                    reduce_all=True,
                                )
                                next_grads = jax.tree_util.tree_map(_add_grad_leaf, acc["grads"], red_grads)
                            else:
                                next_grads = jax.tree_util.tree_map(
                                    lambda a, g: _w_add(a, g, w), acc["grads"], step_grads
                                )
                        nxt = {
                            "grads": next_grads,
                            "metrics": jax.tree_util.tree_map(lambda a, m: _w_add(a, m, w), acc["metrics"], step_aux),
                        }
                        if has_ws:
                            nxt["weight_sum"] = acc["weight_sum"] + jnp.asarray(step_aux.weight_sum, jnp.float32)
                        return nxt, None

                    final_loc, _ = jax.lax.scan(_acc_weighted, init_acc_loc, (loc_starts, pos_w), length=num_accum_steps)
                    if sync_plan.mode == "zero2":

                        def _w_div_and_cast(g, s):
                            if (
                                getattr(g, "dtype", None) == jax.dtypes.float0
                                or getattr(s, "dtype", None) == jax.dtypes.float0
                            ):
                                return g
                            return jnp.where(
                                global_total_w > 0,
                                _cast_grad_leaf(g / safe_total_w, s),
                                jnp.zeros(g.shape, s.dtype),
                            )

                        grads_out = jax.tree_util.tree_map(_w_div_and_cast, final_loc["grads"], grads_shape_loc)
                    else:
                        grads_out = reduce_grad_tree_in_shard_map(
                            final_loc["grads"],
                            sync_plan,
                            divisor=safe_total_w,
                            target_dtypes=target_dtypes,
                            squeeze_leading=False,
                        )
                        grads_out = jax.tree_util.tree_map(
                            lambda g: (
                                g
                                if getattr(g, "dtype", None) == jax.dtypes.float0
                                else jnp.where(global_total_w > 0, g, jnp.zeros_like(g))
                            ),
                            grads_out,
                        )
                    metrics_out = jax.tree_util.tree_map(
                        lambda x, s: (
                            jnp.where(
                                global_total_w > 0,
                                (jax.lax.psum(x, psum_axis) / safe_total_w).astype(s.dtype),
                                jnp.zeros(s.shape, s.dtype),
                            )
                            if jnp.issubdtype(s.dtype, jnp.inexact)
                            else jnp.where(
                                global_total_w > 0,
                                jax.lax.psum(x, psum_axis) / safe_total_w,
                                jnp.zeros(s.shape, jnp.float32),
                            )
                        ),
                        final_loc["metrics"],
                        metrics_shape_loc,
                    )

                if has_ws:
                    metrics_out = metrics_out.replace(weight_sum=jax.lax.psum(final_loc["weight_sum"], psum_axis))
                return grads_out, metrics_out

            # Resolve output metric PartitionSpec structure (replicated) via eval_shape.
            (_, metrics_out_shape), _ = jax.eval_shape(
                grad_fn,
                state.graphstate,
                _slice_batch_for_scheduled_step(
                    batch,
                    batch_size,
                    0,
                    minibatch_size,
                    prompt_group_size=prompt_group_size,
                ),
            )
            metrics_out_pspecs = jax.tree_util.tree_map(lambda _: jax.sharding.PartitionSpec(), metrics_out_shape)
            gradients, metrics = jax.shard_map(
                _shard_accum_body,
                mesh=sync_plan.jax_mesh,
                in_specs=(sync_plan.param_pspecs, batch_pspecs),
                out_specs=(sync_plan.param_pspecs, metrics_out_pspecs),
                check_vma=False,
            )(state.graphstate, batch)
            return gradients, metrics  # type: ignore[return-value]

        graphstate_for_scan = state.graphstate

        def slice_minibatch(tree, start_index):
            """Extract one minibatch while leaving shared/global leaves untouched."""
            return _slice_batch_for_scheduled_step(
                tree,
                batch_size,
                start_index,
                minibatch_size,
                prompt_group_size=prompt_group_size,
            )

        shape_minibatch = slice_minibatch(batch, 0)

        (_, metrics_shape), grads_shape = jax.eval_shape(
            grad_fn,
            graphstate_for_scan,
            shape_minibatch,
        )

        def _metric_zeros(x):
            """Zero accumulator in fp32 so weighted or uniform means never truncate."""
            return jnp.zeros(x.shape, jnp.float32)

        init_grads = jax.tree_util.tree_map(_fp32_grad_zeros, grads_shape)
        init_acc = {
            "grads": init_grads,
            "metrics": jax.tree_util.tree_map(_metric_zeros, metrics_shape),
        }
        # LossMetrics.weight_sum is an additive token counter, not an intensive
        # metric. Keep a separate accumulator so neither mean reduction can
        # scale it. Other pytrees and LossMetrics fields retain their semantics.
        has_weight_sum = isinstance(metrics_shape, LossMetrics) and metrics_shape.weight_sum is not None
        if has_weight_sum:
            init_acc["weight_sum"] = jnp.zeros(metrics_shape.weight_sum.shape, dtype=jnp.float32)

        start_indices = jnp.arange(num_accum_steps, dtype=jnp.int32) * minibatch_size

        if microbatch_weight_fn is None:

            def accumulate_gradients(acc, start_index):
                """Accumulate gradients (in fp32) and metrics for each minibatch."""
                minibatch = slice_minibatch(batch, start_index)
                (_, step_aux), step_grads = grad_fn(graphstate_for_scan, minibatch)
                new_acc = {
                    "grads": jax.tree_util.tree_map(_add_grad_leaf, acc["grads"], step_grads),
                    "metrics": jax.tree_util.tree_map(
                        lambda a, m: a + jnp.asarray(m, jnp.float32), acc["metrics"], step_aux
                    ),
                }
                if has_weight_sum:
                    new_acc["weight_sum"] = acc["weight_sum"] + jnp.asarray(step_aux.weight_sum, jnp.float32)
                return new_acc, step_aux

            final_acc, _aux = jax.lax.scan(
                accumulate_gradients,
                init_acc,
                start_indices,
                length=num_accum_steps,
            )
            gradients = jax.tree_util.tree_map(
                lambda x, s: (
                    x if getattr(x, "dtype", None) == jax.dtypes.float0 else _cast_grad_leaf(x / num_accum_steps, s)
                ),
                final_acc["grads"],
                grads_shape,
            )
            metrics = jax.tree_util.tree_map(
                lambda x, s: (
                    (x / num_accum_steps).astype(s.dtype)
                    if jnp.issubdtype(s.dtype, jnp.inexact)
                    else (x / num_accum_steps)
                ),
                final_acc["metrics"],
                metrics_shape,
            )
        else:
            # Normalized per-microbatch weights w_i / sum(w), computed up front so the scan
            # accumulates the final weighted mean in fp32. Zero-weight microbatches are
            # gated before multiplication so NaN/Inf on empty chunks cannot poison the step,
            # and all-zero batches return zeros (matching execution-mode ``finalize_accumulation``).
            raw_weights = jax.lax.map(
                lambda s: jnp.asarray(
                    microbatch_weight_fn(graphstate_for_scan, slice_minibatch(batch, s)), jnp.float32
                ).reshape(()),
                start_indices,
            )
            total_weight = jnp.sum(jnp.where(raw_weights > 0, raw_weights, jnp.float32(0.0)))
            safe_total = jnp.where(total_weight > 0, total_weight, jnp.float32(1.0))
            scales = jnp.where(
                total_weight > 0,
                jnp.where(raw_weights > 0, raw_weights / safe_total, jnp.float32(0.0)),
                jnp.float32(0.0),
            )

            def _weighted_add(a, x, w):
                if getattr(a, "dtype", None) == jax.dtypes.float0 or getattr(x, "dtype", None) == jax.dtypes.float0:
                    return a
                x_cast = jnp.asarray(x, a.dtype)
                return a + jnp.where(w > 0, x_cast * w.astype(a.dtype), jnp.zeros((), a.dtype))

            def accumulate_weighted(acc, xs):
                """Accumulate ``scale_i * (grads_i, metrics_i)`` in fp32 for one minibatch."""
                start_index, scale = xs
                minibatch = slice_minibatch(batch, start_index)
                (_, step_aux), step_grads = grad_fn(graphstate_for_scan, minibatch)
                new_acc = {
                    "grads": jax.tree_util.tree_map(lambda a, g: _weighted_add(a, g, scale), acc["grads"], step_grads),
                    "metrics": jax.tree_util.tree_map(lambda a, m: _weighted_add(a, m, scale), acc["metrics"], step_aux),
                }
                if has_weight_sum:
                    new_acc["weight_sum"] = acc["weight_sum"] + jnp.asarray(step_aux.weight_sum, jnp.float32)
                return new_acc, None

            final_acc, _ = jax.lax.scan(
                accumulate_weighted,
                init_acc,
                (start_indices, scales),
                length=num_accum_steps,
            )
            gradients = jax.tree_util.tree_map(_cast_grad_leaf, final_acc["grads"], grads_shape)
            metrics = jax.tree_util.tree_map(
                lambda m, s: m.astype(s.dtype) if jnp.issubdtype(s.dtype, jnp.inexact) else m,
                final_acc["metrics"],
                metrics_shape,
            )

        if has_weight_sum:
            metrics = metrics.replace(weight_sum=final_acc["weight_sum"])

    else:
        (_, metrics), gradients = grad_fn(state.graphstate, batch)

    return gradients, metrics  # type: ignore[return-value]


def can_dynamic_slice_mapping(mapping: collections.abc.Mapping[str, tp.Any] | None) -> bool:
    """Return whether every non-``None`` entry in ``mapping`` can be sliced inside ``jax.lax.scan``.

    Python ``list``/``tuple`` containers cannot be indexed with a traced scan offset; JAX/NumPy
    arrays and scalars can.
    """
    if not mapping:
        return True
    return not any(isinstance(value, (list, tuple)) for value in mapping.values() if value is not None)


def slice_leading_axis(
    value: jax.Array | None,
    start: int | jax.Array,
    size: int,
    *,
    dynamic: bool,
) -> jax.Array | None:
    """Slice ``value`` along axis 0 with static length ``size``, supporting traced scan offsets."""
    if value is None:
        return None
    if dynamic:
        return lax.dynamic_slice_in_dim(value, start, size, axis=0)
    start_int = int(start)
    return lax.slice_in_dim(value, start_int, start_int + int(size), axis=0)


def _fp32_grad_zeros(leaf: tp.Any) -> jax.Array:
    """Create a zero gradient accumulator in fp32 while preserving ``float0`` and non-inexact leaves."""
    dtype = getattr(leaf, "dtype", None)
    if dtype == jax.dtypes.float0:
        return lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), leaf.shape)
    if dtype is not None and jnp.issubdtype(dtype, jnp.inexact):
        return jnp.zeros(leaf.shape, dtype=jnp.float32)
    return jnp.zeros(leaf.shape, dtype=dtype)


def _add_grad_leaf(acc_leaf: jax.Array, grad_leaf: jax.Array) -> jax.Array:
    """Accumulate one chunk gradient leaf into an fp32/``float0`` accumulator."""
    if acc_leaf.dtype == jax.dtypes.float0:
        return acc_leaf
    return acc_leaf + grad_leaf.astype(acc_leaf.dtype)


def _cast_grad_leaf(acc_leaf: jax.Array, shape_leaf: tp.Any) -> jax.Array:
    """Cast an accumulated gradient leaf back to the parameter tangent dtype."""
    dtype = getattr(shape_leaf, "dtype", None)
    if dtype == jax.dtypes.float0:
        return acc_leaf
    if dtype is not None and jnp.issubdtype(dtype, jnp.inexact):
        return acc_leaf.astype(dtype)
    return acc_leaf


def scan_chunked_loss(
    *,
    batch_size: int,
    chunk_size: int,
    slice_chunk_fn: tp.Callable[[int | jax.Array, int, bool], tp.Any],
    chunk_loss_fn: tp.Callable[[tp.Any], tuple[jax.Array, tp.Any]],
    init_aux: tp.Any | None = None,
    allow_scan: bool = True,
) -> tuple[jax.Array, tp.Any]:
    """Sum additive per-chunk ``(loss, aux)`` outputs using ``jax.lax.scan`` instead of Python unrolling.

    When ``batch_size // chunk_size > 1`` and ``allow_scan`` is True, full-sized chunks run through a
    single compiled ``jax.lax.scan`` body (natively differentiable under outer ``jax.value_and_grad``),
    and any uneven tail slice runs once afterwards. Passing ``init_aux`` avoids an extra
    ``jax.eval_shape`` trace of ``chunk_loss_fn``. Callers on MPMD pipeline-parallel meshes
    (``mesh.is_mpmd``) must pass ``allow_scan=False`` so top-level ``sxstage_iter_p`` stage markers
    remain visible to SpectraX's MPMD splitter.

    Args:
        batch_size: Total leading rows to process (must be ``> 0``).
        chunk_size: Static chunk size along axis 0 (must be ``> 0``).
        slice_chunk_fn: Callable ``(start, size, dynamic) -> chunk`` extracting one chunk.
        chunk_loss_fn: Callable ``(chunk) -> (chunk_loss, chunk_aux)`` where both outputs are additive
            across chunks.
        init_aux: Optional zero-initialized pytree matching ``chunk_aux`` to skip ``jax.eval_shape``.
        allow_scan: Set ``False`` for MPMD meshes or when non-array Python inputs prevent dynamic slicing.

    Returns:
        ``(total_loss, total_aux)`` summed across all chunks in float32.
    """
    total_rows = int(batch_size)
    size = int(chunk_size)
    if total_rows <= 0 or size <= 0:
        raise ValueError(f"`batch_size` ({total_rows}) and `chunk_size` ({size}) must both be > 0.")

    num_full_chunks, remainder = divmod(total_rows, size)

    if allow_scan and num_full_chunks > 1:
        if init_aux is None:
            _, aux_shape = jax.eval_shape(chunk_loss_fn, slice_chunk_fn(0, size, False))
            init_aux_tree = jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), aux_shape)
        else:
            init_aux_tree = jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), init_aux)

        init_carry = {
            "loss": jnp.zeros((), dtype=jnp.float32),
            "aux": init_aux_tree,
        }
        start_indices = jnp.arange(num_full_chunks, dtype=jnp.int32) * size

        def _scan_body(carry, start_idx):
            chunk = slice_chunk_fn(start_idx, size, True)
            chunk_loss, chunk_aux = chunk_loss_fn(chunk)
            new_carry = {
                "loss": carry["loss"] + jnp.asarray(chunk_loss, dtype=jnp.float32),
                "aux": jax.tree_util.tree_map(
                    lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                    carry["aux"],
                    chunk_aux,
                ),
            }
            return new_carry, None

        final_carry, _ = jax.lax.scan(_scan_body, init_carry, start_indices, length=num_full_chunks)
        if remainder > 0:
            tail_chunk = slice_chunk_fn(num_full_chunks * size, remainder, False)
            tail_loss, tail_aux = chunk_loss_fn(tail_chunk)
            final_carry = {
                "loss": final_carry["loss"] + jnp.asarray(tail_loss, dtype=jnp.float32),
                "aux": jax.tree_util.tree_map(
                    lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                    final_carry["aux"],
                    tail_aux,
                ),
            }
        scan_loss: jax.Array = final_carry["loss"]
        return scan_loss, final_carry["aux"]

    total_loss: jax.Array | None = None
    total_aux: tp.Any = None
    for start in range(0, total_rows, size):
        cur_size = min(size, total_rows - start)
        chunk_loss, chunk_aux = chunk_loss_fn(slice_chunk_fn(start, cur_size, False))
        chunk_loss_f32 = jnp.asarray(chunk_loss, dtype=jnp.float32)
        if total_loss is None:
            total_loss = chunk_loss_f32
            total_aux = jax.tree_util.tree_map(lambda d: jnp.asarray(d, dtype=jnp.float32), chunk_aux)
        else:
            total_loss = total_loss + chunk_loss_f32
            total_aux = jax.tree_util.tree_map(
                lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                total_aux,
                chunk_aux,
            )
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
    """Compute exact chunk-summed ``((loss, aux), grads)`` via per-chunk VJP inside ``jax.lax.scan``.

    Because each chunk's loss contribution is additive (with any batch-level denominator precomputed
    outside ``chunk_loss_fn``), ``grad(sum_k l_k) == sum_k grad(l_k)``. Evaluating
    ``jax.value_and_grad(chunk_loss_fn)`` inside ``jax.lax.scan`` compiles the forward+backward body
    once instead of unrolling ``K`` copies in HLO, and frees each chunk's activations immediately after
    its backward pass so peak activation HBM scales with ``chunk_size`` rather than ``batch_size``.
    Callers on MPMD pipeline-parallel meshes (``mesh.is_mpmd``) must pass ``allow_scan=False`` so
    top-level ``sxstage_iter_p`` stage markers remain visible to SpectraX's MPMD splitter.

    Args:
        tree: Differentiable parameter pytree.
        batch_size: Total leading rows to process (must be ``> 0``).
        chunk_size: Static chunk size along axis 0 (must be ``> 0``).
        slice_chunk_fn: Callable ``(start, size, dynamic) -> chunk`` extracting one chunk.
        chunk_loss_fn: Callable ``(active_tree, chunk) -> (chunk_loss, chunk_aux)`` where both outputs
            are additive across chunks and ``chunk_loss`` is already divided by the minibatch denominator.
        straight_through_emulator: Optional QAT straight-through transform applied once to ``tree`` with
            its VJP applied after gradient accumulation.
        allow_scan: Set ``False`` for MPMD meshes or when non-array Python inputs prevent dynamic slicing.
        allow_int: Passed to ``jax.value_and_grad(..., allow_int=allow_int)`` to permit integer/boolean
            leaves (yielding ``float0`` tangents) in ``tree``.

    Returns:
        ``((total_loss, total_aux), grads)`` matching ``jax.value_and_grad``'s return contract.
    """
    total_rows = int(batch_size)
    size = int(chunk_size)
    if total_rows <= 0 or size <= 0:
        raise ValueError(f"`batch_size` ({total_rows}) and `chunk_size` ({size}) must both be > 0.")

    if straight_through_emulator is not None:
        active_tree, ste_vjp = jax.vjp(straight_through_emulator, tree)
    else:
        active_tree, ste_vjp = tree, None

    chunk_val_and_grad = jax.value_and_grad(chunk_loss_fn, has_aux=True, allow_int=allow_int)
    num_full_chunks, remainder = divmod(total_rows, size)

    if allow_scan and num_full_chunks > 1:
        shape_chunk = slice_chunk_fn(0, size, False)
        (loss_shape, aux_shape), grads_shape = jax.eval_shape(chunk_val_and_grad, active_tree, shape_chunk)
        init_carry = {
            "loss": jnp.zeros(loss_shape.shape, dtype=jnp.float32),
            "aux": jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), aux_shape),
            "grads": jax.tree_util.tree_map(_fp32_grad_zeros, grads_shape),
        }
        start_indices = jnp.arange(num_full_chunks, dtype=jnp.int32) * size

        def _scan_grad_body(carry, start_idx):
            chunk = slice_chunk_fn(start_idx, size, True)
            (chunk_loss, chunk_aux), chunk_grads = chunk_val_and_grad(active_tree, chunk)
            new_carry = {
                "loss": carry["loss"] + jnp.asarray(chunk_loss, dtype=jnp.float32),
                "aux": jax.tree_util.tree_map(
                    lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                    carry["aux"],
                    chunk_aux,
                ),
                "grads": jax.tree_util.tree_map(_add_grad_leaf, carry["grads"], chunk_grads),
            }
            return new_carry, None

        final_carry, _ = jax.lax.scan(_scan_grad_body, init_carry, start_indices, length=num_full_chunks)
        if remainder > 0:
            tail_chunk = slice_chunk_fn(num_full_chunks * size, remainder, False)
            (tail_loss, tail_aux), tail_grads = chunk_val_and_grad(active_tree, tail_chunk)
            final_carry = {
                "loss": final_carry["loss"] + jnp.asarray(tail_loss, dtype=jnp.float32),
                "aux": jax.tree_util.tree_map(
                    lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                    final_carry["aux"],
                    tail_aux,
                ),
                "grads": jax.tree_util.tree_map(_add_grad_leaf, final_carry["grads"], tail_grads),
            }
        total_loss = (
            final_carry["loss"].astype(loss_shape.dtype)
            if jnp.issubdtype(loss_shape.dtype, jnp.inexact)
            else final_carry["loss"]
        )
        total_aux = final_carry["aux"]
        grads = jax.tree_util.tree_map(_cast_grad_leaf, final_carry["grads"], grads_shape)
    else:
        acc_loss: jax.Array | None = None
        acc_aux: tp.Any = None
        acc_grads: tp.Any = None
        grads_shape_ref: tp.Any = None
        loss_dtype_ref = None
        for start in range(0, total_rows, size):
            cur_size = min(size, total_rows - start)
            (chunk_loss, chunk_aux), chunk_grads = chunk_val_and_grad(
                active_tree,
                slice_chunk_fn(start, cur_size, False),
            )
            if acc_loss is None:
                loss_dtype_ref = chunk_loss.dtype
                grads_shape_ref = chunk_grads
                acc_loss = jnp.asarray(chunk_loss, dtype=jnp.float32)
                acc_aux = jax.tree_util.tree_map(lambda d: jnp.asarray(d, dtype=jnp.float32), chunk_aux)
                acc_grads = jax.tree_util.tree_map(
                    lambda g: g.astype(jnp.float32) if jnp.issubdtype(g.dtype, jnp.inexact) else g,
                    chunk_grads,
                )
            else:
                acc_loss = acc_loss + jnp.asarray(chunk_loss, dtype=jnp.float32)
                acc_aux = jax.tree_util.tree_map(
                    lambda a, d: a + jnp.asarray(d, dtype=jnp.float32),
                    acc_aux,
                    chunk_aux,
                )
                acc_grads = jax.tree_util.tree_map(_add_grad_leaf, acc_grads, chunk_grads)
        assert acc_loss is not None
        total_loss = (
            acc_loss.astype(loss_dtype_ref)
            if loss_dtype_ref is not None and jnp.issubdtype(loss_dtype_ref, jnp.inexact)
            else acc_loss
        )
        total_aux = acc_aux
        grads = jax.tree_util.tree_map(_cast_grad_leaf, acc_grads, grads_shape_ref)

    if ste_vjp is not None:
        (grads,) = ste_vjp(grads)
    return (total_loss, total_aux), grads
