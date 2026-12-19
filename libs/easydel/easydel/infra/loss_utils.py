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

"""Loss computation utilities and strategies for EasyDeL models.

Provides :class:`LossConfig`, :class:`LossMetrics`, two-stage
:class:`BaseLossStrategy` wrappers, task losses (causal LM, sequence/token
classification, QA), MoE load-balancing loss, and thin adapters over ejkernel's
``fused_cross_entropy`` (including chunked LM-head FLCE).
"""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import enum
import inspect
import typing as tp
from dataclasses import fields

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.modules.operations import fused_cross_entropy as _fused_ce
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax import PartitionAxis, with_sharding_constraint
from spectrax.common_types import BATCH, LENGTH, MODE_TRAIN, VOCAB

from easydel.utils.compiling_utils import hash_fn


@dataclasses.dataclass(frozen=True)
class LossForwardPlan:
    """Forward-pass keyword overrides declared by a :class:`BaseLossStrategy`.

    Attributes:
        forward_kwargs: Extra kwargs merged into the model forward call (e.g.
            ``{"apply_lm_head": False}`` for chunked LM-head loss).
    """

    forward_kwargs: dict[str, tp.Any] = dataclasses.field(default_factory=dict)


_ACTIVE_LOSS_CONFIG: contextvars.ContextVar[LossConfig | None] = contextvars.ContextVar(
    "easydel_active_loss_config",
    default=None,
)


def get_active_loss_config() -> LossConfig | None:
    """Return the active :class:`LossConfig` bound by :func:`use_loss_config`, if any."""
    return _ACTIVE_LOSS_CONFIG.get()


@contextlib.contextmanager
def use_loss_config(loss_config: LossConfig | None) -> collections.abc.Iterator[LossConfig | None]:
    """Temporarily bind ``loss_config`` so auxiliary heads (e.g. MTP) can honor it."""
    token = _ACTIVE_LOSS_CONFIG.set(loss_config)
    try:
        yield loss_config
    finally:
        _ACTIVE_LOSS_CONFIG.reset(token)


def _resolve_module_vocab_size(module: tp.Any) -> int:
    """Resolve vocabulary size across text, multimodal, and unpadded-head configs."""
    config = getattr(module, "config", None)
    nested_text_configs: list[tp.Any] = []
    if config is not None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                nested_text_configs.append(get_text_config())
            except TypeError:
                nested_text_configs.append(get_text_config(True))
            except Exception:
                pass
        nested_text_configs.append(getattr(config, "text_config", None))

    candidates: list[tp.Any] = [
        getattr(config, "total_vocab_size", None),
        getattr(config, "unpadded_vocab_size", None),
        getattr(module, "unpadded_vocab_size", None),
        *(getattr(tc, "unpadded_vocab_size", None) for tc in nested_text_configs),
        getattr(config, "vocab_size", None),
        getattr(module, "vocab_size", None),
        *(getattr(tc, "vocab_size", None) for tc in nested_text_configs),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return int(candidate)
        except (TypeError, ValueError):
            continue

    raise AttributeError(
        f"Could not resolve vocabulary size from module {type(module).__name__}; "
        "expected one of `config.total_vocab_size`, `config.unpadded_vocab_size`, `config.vocab_size`, "
        "`config.text_config.vocab_size`, `config.get_text_config().vocab_size`, or `module.vocab_size`."
    )


def _resolve_compute_dtype(
    config: LossConfig | None,
    fallback: jnp.dtype | tp.Callable[[], jnp.dtype],
) -> jnp.dtype:
    """Resolve explicit ``config.compute_dtype`` (``fp32``/``bf16``) or fall back lazily."""
    req = config.compute_dtype if config is not None else None
    if req == "fp32":
        return jnp.float32
    if req == "bf16":
        return jnp.bfloat16
    return fallback() if callable(fallback) else jnp.dtype(fallback)


def _shift_causal_inputs(
    values: jax.Array,
    labels: jax.Array,
    attention_mask: jax.Array | None,
    shift_tokens: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Shift ``[B, T, ...]`` predictions and ``[B, T]`` targets/mask for next-token prediction."""
    if not shift_tokens:
        return values, labels, attention_mask
    return (
        values[:, :-1, :],
        labels[:, 1:],
        attention_mask[:, 1:] if attention_mask is not None else None,
    )


def _safe_nonzero(x: float | Array) -> Array:
    """Replace zero divisors with ``1`` so fully-masked batches stay finite."""
    return jnp.where(x == 0, 1, x)


class BaseLossStrategy:
    """Two-stage loss protocol: ``plan_forward`` before model call, ``compute`` after."""

    __name__ = "BaseLossStrategy"

    def plan_forward(
        self,
        *,
        module: tp.Any,
        labels: jax.Array | None,
        loss_config: LossConfig | None,
        batch: collections.abc.Mapping[str, Array],
        loss_kwargs: dict[str, tp.Any],
    ) -> LossForwardPlan:
        """Return forward-pass overrides for the upcoming model call."""
        del module, labels, loss_config, batch, loss_kwargs
        return LossForwardPlan()

    def compute(
        self,
        *,
        module: tp.Any,
        outputs: tp.Any,
        labels: jax.Array | None,
        loss_config: LossConfig | None,
        batch: collections.abc.Mapping[str, Array],
        loss_kwargs: dict[str, tp.Any],
        paxis: PartitionAxis | None,
        forward_plan: LossForwardPlan,
    ) -> LossMetrics:
        """Compute loss metrics from model outputs and batch."""
        del module, outputs, labels, loss_config, batch, loss_kwargs, paxis, forward_plan
        raise NotImplementedError


class FunctionalLossStrategy(BaseLossStrategy):
    """Adapter wrapping a plain post-forward loss callable as a :class:`BaseLossStrategy`."""

    def __init__(self, loss_fn: tp.Callable[..., LossMetrics]):
        self.loss_fn = loss_fn
        self.__name__ = getattr(loss_fn, "__name__", type(loss_fn).__name__)

    def compute(
        self,
        *,
        module: tp.Any,
        outputs: tp.Any,
        labels: jax.Array | None,
        loss_config: LossConfig | None,
        batch: collections.abc.Mapping[str, Array],
        loss_kwargs: dict[str, tp.Any],
        paxis: PartitionAxis | None,
        forward_plan: LossForwardPlan,
    ) -> LossMetrics:
        """Delegate directly to the wrapped loss callable."""
        del module, forward_plan
        return self.loss_fn(
            labels=labels,
            config=loss_config,
            paxis=paxis,
            **loss_kwargs,
            **outputs,
            **batch,
        )


@enum.unique
class SpecialLossNormalizingFactor(enum.Enum):
    """Dynamic batch-dependent loss normalization strategies."""

    NO_WEIGHT_NUM_REAL_TARGET_TOKENS = 0
    NUM_REAL_TARGET_TOKENS = 1
    NUM_TOTAL_TARGET_TOKENS = 2
    AVERAGE_PER_SEQUENCE = 3


SLNF = SpecialLossNormalizingFactor
FACTOR_TYPE = float | int | str | SLNF | None


@auto_pytree
class LossConfig:
    """Configuration for loss computation, regularization, normalization, and chunking.

    Attributes:
        ignore_index: Target sentinel excluded from loss and normalization (default ``-100``).
        label_smoothing: Label smoothing factor in ``[0, 1)``.
        z_loss: Coefficient for ``z_loss * logsumexp(logits) ** 2`` stabilization.
        loss_normalizing_factor: Constant divisor or :class:`SpecialLossNormalizingFactor` name/value.
        num_labels: Number of labels for classification tasks.
        problem_type: ``"regression"``, ``"single_label_classification"``, or ``"multi_label_classification"``.
        divide_weight_sum: Additionally divide loss by weight sum after normalization.
        shift_tokens: Shift logits and labels for autoregressive next-token prediction.
        break_on_nan: Raise ``EasyDeLBreakRequest`` on NaN losses.
        reduction: Optional PyTorch-style reduction (``"none"``, ``"mean"``, ``"sum"``).
        num_classification_labels: Alias for ``num_labels``.
        classification_problem_type: Alias for ``problem_type``.
        chunk_vocab_size: Stream vocabulary in chunks of this size (two-pass LSE).
        chunk_token_size: Token chunk size for chunked LM-head FLCE.
        chunk_block_size: Stream vocabulary in online-LSE blocks (takes precedence over ``chunk_vocab_size``).
        compute_dtype: Explicit loss compute dtype (``"fp32"`` or ``"bf16"``); ``None`` keeps input dtype.
        cross_entropy_platform: Optional ejkernel backend override (``None`` keeps XLA default).
        mtp_only: Skip primary causal-LM CE when training only MTP heads.
        sparse_loss: Skip trailing all-masked chunks in chunked LM-head FLCE.
        skip_nonfinite_updates: Skip optimizer updates when loss or gradients are non-finite.
    """

    ignore_index: int = -100
    label_smoothing: float = 0.0
    z_loss: float = 0.0
    loss_normalizing_factor: FACTOR_TYPE = "NUM_REAL_TARGET_TOKENS"
    num_labels: int | None = None
    problem_type: str | None = None
    divide_weight_sum: bool = False
    shift_tokens: bool = True
    break_on_nan: bool = True
    reduction: tp.Literal["none", "mean", "sum"] | None = None
    num_classification_labels: int | None = None
    classification_problem_type: (
        tp.Literal["regression", "single_label_classification", "multi_label_classification"] | None
    ) = None
    chunk_vocab_size: int | None = None
    chunk_token_size: int | None = None
    chunk_block_size: int | None = None
    compute_dtype: tp.Literal["fp32", "bf16"] | None = None
    cross_entropy_platform: tp.Literal["auto", "xla", "pallas", "tilelang", "triton", "cuda", "cute"] | None = None
    mtp_only: bool = False
    sparse_loss: bool = False
    skip_nonfinite_updates: bool = False

    def __repr__(self):
        """Return multi-line string representation of all configuration fields."""
        field_lines = [f"    {f.name}: {getattr(self, f.name)!r}".replace("\n", "\n    ") for f in fields(self)]
        return f"{self.__class__.__name__}(\n" + "\n".join(field_lines) + "\n)"

    __str__ = __repr__
    __hash__ = hash_fn


@auto_pytree
class LossMetrics:
    """Container for scalar loss, regularization terms, accuracy, and training diagnostics."""

    loss: float | Array | None = None
    z_loss: float | Array | None = None
    weight_sum: float | Array | None = None
    accuracy: float | Array | None = None
    learning_rate: float | Array | None = None
    max_grad_norm: spx.Module | None = None
    mean_grad_norm: spx.Module | None = None
    grad_norms: spx.Module | None = None
    chosen_rewards: jax.Array | None = None
    rejected_rewards: jax.Array | None = None
    other_metrics: collections.abc.Mapping[str, jax.Array] | None = None
    execution_time: float | None = None


def cross_entropy_blockwise_logits(
    logits: jax.Array,
    targets: jax.Array,
    weights: jax.Array | None = None,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    block_size: int = 8192,
    dtype: jnp.dtype | None = jnp.float32,
    checkpoint: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Memory-efficient blockwise sparse cross-entropy delegating to ejkernel.

    Args:
        logits: ``[B, T, V]`` or ``[N, V]`` logits.
        targets: ``[B, T]`` or ``[N]`` integer target ids.
        weights: Optional per-token weights matching ``targets``.
        ignore_index: Target sentinel to exclude.
        label_smoothing: Label smoothing factor in ``[0, 1)``.
        z_loss: Z-loss regularization coefficient.
        block_size: Positive vocabulary block size.
        dtype: Optional compute dtype (``None`` keeps input dtype).
        checkpoint: Recompute per-block intermediates during backward when ``True``.

    Returns:
        Tuple ``(total_loss, total_z_loss, weight_sum, accuracy)`` with SUM-reduced losses.
    """
    out = _fused_ce(
        logits,
        targets,
        weights,
        chunk_size=int(block_size),
        chunk_strategy="block",
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        z_loss=z_loss,
        reduction="sum",
        compute_dtype=(jnp.dtype(dtype) if dtype is not None else None),
        checkpoint=checkpoint,
    )
    return out.loss, out.z_loss, out.weight_sum, out.accuracy


def sigmoid_cross_entropy_with_logits(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    label_smoothing: float = 0.0,
    axis: int | tuple | None = None,
) -> jnp.ndarray:
    """Compute numerically stable binary/multi-label sigmoid cross-entropy loss.

    Args:
        logits: Unnormalized logits of arbitrary shape.
        labels: Targets in ``[0, 1]`` with the same shape as ``logits``.
        weights: Optional per-element weights.
        label_smoothing: Smoothing factor toward ``0.5`` in ``[0, 1)``.
        axis: Reduction axis or axes (``None`` reduces over all elements).

    Returns:
        Mean sigmoid cross-entropy loss.
    """
    if label_smoothing > 0.0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing

    loss = -labels * jax.nn.log_sigmoid(logits) - (1.0 - labels) * jax.nn.log_sigmoid(-logits)
    if weights is not None:
        loss *= weights
    return jnp.mean(loss) if axis is None else jnp.mean(loss, axis=axis)


def cross_entropy_loss_and_accuracy(
    source,
    target,
    valid=None,
    compute_dtype: jnp.dtype = jnp.float32,
):
    """Compute mean sparse cross-entropy loss and accuracy over valid positions.

    Args:
        source: Logits of shape ``[..., num_classes]``.
        target: Integer targets of shape ``[...]``.
        valid: Optional validity mask of shape ``[...]`` (all ones if ``None``).
        compute_dtype: Floating dtype for computation.

    Returns:
        Tuple ``(loss, accuracy)`` of scalar arrays.
    """
    source = source.astype(compute_dtype)
    valid = jnp.ones_like(target, dtype=compute_dtype) if valid is None else valid.astype(compute_dtype)

    lse = jax.scipy.special.logsumexp(source, axis=-1)
    # Ignored positions carry out-of-range labels (e.g. -100); gather a safe index so NaN * 0 cannot poison grads.
    safe_target = jnp.where((target >= 0) & (target < source.shape[-1]), target, 0)
    logit_y = jnp.take_along_axis(source, safe_target[..., None], axis=-1)[..., 0]
    nll = jnp.where(valid > 0, lse - logit_y, 0.0) * valid
    weight_sum = jnp.maximum(jnp.sum(valid), 1e-8)
    loss = jnp.sum(nll) / weight_sum

    correct = (jnp.argmax(source, axis=-1) == target).astype(compute_dtype) * valid
    return loss, jnp.sum(correct) / weight_sum


def convert_special_loss_normalizing_factor_to_enum(x: str) -> SLNF:
    """Convert a case-insensitive string name to :class:`SpecialLossNormalizingFactor`.

    Args:
        x: Enum member name (e.g. ``"NUM_REAL_TARGET_TOKENS"``).

    Returns:
        Corresponding :class:`SpecialLossNormalizingFactor` enum member.

    Raises:
        ValueError: If ``x`` does not match any enum member.
    """
    key = x.upper()
    try:
        return SLNF[key]
    except KeyError as exc:
        raise ValueError(f'Could not convert string "{key}" to SpecialLossNormalizingFactor') from exc


@jax.vmap
def _sum_weights_per_segment(
    positions: Array,
    segment_ids: Array,
    weights: Array,
) -> Array:
    """Sum per-token weights within each packed segment (vmapped over batch)."""

    def _repeat_last_nonnegative(xs, reverse=False):
        def fn(prev, x):
            y = jnp.where(x == 0, prev, x)
            return y, y

        return jax.lax.scan(fn, jnp.zeros_like(xs[0]), xs, reverse=reverse)[1]

    start_positions = positions == 0
    final_positions = jnp.concatenate([start_positions[1:], jnp.ones(1)]) * (segment_ids != 0)
    final_cumulative_weights = final_positions * jnp.cumsum(weights)
    final_total_weights = jnp.concatenate(
        [final_cumulative_weights[0:1], jnp.diff(_repeat_last_nonnegative(final_cumulative_weights))]
    )
    return _repeat_last_nonnegative(final_total_weights, reverse=True)


def get_factor_and_weight(
    loss_normalizing_factor: FACTOR_TYPE,
    batch: collections.abc.Mapping[str, Array],
    compute_dtype: jnp.dtype = jnp.float32,
) -> tuple[float | Array | None, Array | None]:
    """Resolve dynamic or constant loss normalizing factor and per-token weights.

    Args:
        loss_normalizing_factor: ``None``, numeric constant, or :class:`SpecialLossNormalizingFactor` name/enum.
        batch: Batch mapping containing ``decoder_target_tokens`` and optional weights/segment metadata.
        compute_dtype: Dtype used when synthesizing weights from ``decoder_target_tokens``.

    Returns:
        Tuple ``(normalizing_factor, loss_weights)``.

    Raises:
        ValueError: If an unsupported enum value is provided.
    """
    loss_weights = batch.get("decoder_loss_weights", None)
    if loss_normalizing_factor is None or not isinstance(loss_normalizing_factor, (str, SLNF)):
        return loss_normalizing_factor, loss_weights

    if isinstance(loss_normalizing_factor, str):
        loss_normalizing_factor = convert_special_loss_normalizing_factor_to_enum(loss_normalizing_factor)

    if loss_weights is None:
        loss_weights = jnp.asarray(batch["decoder_target_tokens"] > 0, compute_dtype)

    if loss_normalizing_factor == SLNF.NUM_REAL_TARGET_TOKENS:
        output_normalizing_factor = jnp.sum(loss_weights)
    elif loss_normalizing_factor == SLNF.NUM_TOTAL_TARGET_TOKENS:
        # Static element count; jnp.prod rejects the shape tuple on current JAX.
        output_normalizing_factor = jnp.asarray(jnp.asarray(batch["decoder_target_tokens"]).size, jnp.float32)
    elif loss_normalizing_factor == SLNF.AVERAGE_PER_SEQUENCE:
        if "decoder_segment_ids" in batch:
            norm_vec = _sum_weights_per_segment(batch["decoder_positions"], batch["decoder_segment_ids"], loss_weights)
        else:
            norm_vec = jnp.sum(loss_weights, axis=-1, keepdims=True)
        loss_weights = jnp.nan_to_num(loss_weights / norm_vec, nan=0, posinf=0, neginf=0)
        output_normalizing_factor = jnp.sum(loss_weights)
    else:
        raise ValueError(f"Unsupported value of loss_normalizing_factor: {loss_normalizing_factor}")

    return output_normalizing_factor, loss_weights


def _segment_sum(data: Array, segment_ids: Array, num_segments: int) -> Array:
    """Accumulate ``data`` into ``num_segments`` bins without materializing one-hot tensors."""
    segment_sum_fn = getattr(getattr(jax, "ops", None), "segment_sum", None)
    if segment_sum_fn is not None:
        return segment_sum_fn(data, segment_ids, num_segments=num_segments)
    out = jnp.zeros((num_segments,), dtype=data.dtype)
    jnp.add.at(out, segment_ids, data)
    return out


def auxiliary_load_balancing_loss_func(
    gate_logits: Array | tuple[Array, ...] | None,
    num_experts: int | None,
    top_k: int,
    attention_mask: Array | None = None,
    compute_dtype: jnp.dtype = jnp.float32,
) -> jax.Array | int:
    """Compute Switch Transformer auxiliary load-balancing loss for MoE routing.

    Accumulates per-expert counts and router probabilities in ``O(num_experts)``
    via :func:`jax.ops.segment_sum` without materializing one-hot tensors.

    Args:
        gate_logits: Router logits as a single array, tuple/list of per-layer arrays, or ``None``.
        num_experts: Total number of routed experts.
        top_k: Number of experts selected per token.
        attention_mask: Optional ``[B, T]`` validity mask.
        compute_dtype: Compute dtype for token count accumulation.

    Returns:
        Scalar float32 load-balancing loss, or ``0`` if ``gate_logits is None``.

    Raises:
        ValueError: If ``num_experts`` is missing or ``attention_mask`` shape is invalid.
        TypeError: If ``gate_logits`` has an unsupported type.
    """
    if gate_logits is None:
        return 0
    if num_experts is None:
        raise ValueError("num_experts must be specified if gate_logits is provided.")

    if isinstance(gate_logits, (tuple, list)):
        if len(gate_logits) == 0:
            return jnp.asarray(0.0, dtype=jnp.float32)
        raw_layers = [jnp.asarray(layer_gate).reshape(-1, num_experts) for layer_gate in gate_logits]
    elif isinstance(gate_logits, jnp.ndarray):
        raw_layers = [gate_logits.reshape(-1, num_experts)]
    else:
        raise TypeError(f"gate_logits must be a JAX array, tuple/list of JAX arrays, or None. Got {type(gate_logits)}")

    if attention_mask is not None:
        attention_mask = jnp.asarray(attention_mask)
        if attention_mask.ndim != 2:
            raise ValueError(f"attention_mask must have shape [batch_size, sequence_length], got {attention_mask.shape}")

        batch_size, sequence_length = attention_mask.shape
        total_tokens_per_layer = batch_size * sequence_length
        num_effective_tokens = sum(int(layer.shape[0]) for layer in raw_layers)
        if total_tokens_per_layer == 0 or num_effective_tokens % total_tokens_per_layer != 0:
            raise ValueError(
                f"Total tokens in gate_logits ({num_effective_tokens}) is not divisible by "
                f"batch_size*sequence_length ({total_tokens_per_layer}). Ensure gate_logits are correctly concatenated."
            )

        if all(int(layer.shape[0]) % total_tokens_per_layer == 0 for layer in raw_layers):
            layer_gates: list[Array] = []
            for layer in raw_layers:
                n_tokens = int(layer.shape[0])
                if n_tokens == total_tokens_per_layer:
                    layer_gates.append(layer)
                else:
                    for offset in range(0, n_tokens, total_tokens_per_layer):
                        layer_gates.append(layer[offset : offset + total_tokens_per_layer])
        else:
            stacked = jnp.concatenate(raw_layers, axis=0)
            layer_gates = [
                stacked[offset : offset + total_tokens_per_layer]
                for offset in range(0, num_effective_tokens, total_tokens_per_layer)
            ]

        mask_flat = attention_mask.reshape(-1)
        mask_counts = mask_flat.astype(compute_dtype)
        mask_probs = mask_flat.astype(jnp.float32)
        layer_denom = jnp.sum(mask_probs)
    else:
        layer_gates = raw_layers
        mask_counts = mask_probs = layer_denom = None

    # TPU token-sharded k=1 top_k lowering can return zero indices; request k=2 and slice [:1].
    selection_k = 2 if top_k == 1 and num_experts > 1 else top_k
    tokens_per_expert_numerator = jnp.zeros((num_experts,), dtype=compute_dtype)
    router_prob_numerator = jnp.zeros((num_experts,), dtype=jnp.float32)
    total_denom = jnp.asarray(0.0, dtype=jnp.float32)

    for layer_gate in layer_gates:
        _, selected_experts = jax.lax.top_k(layer_gate, k=selection_k)
        selected_experts = selected_experts[..., :top_k]
        routing_weights = jax.nn.softmax(layer_gate.astype(jnp.float32), axis=-1)
        flat_selected = selected_experts.reshape(-1)

        if mask_counts is None:
            flat_weights = jnp.ones((flat_selected.shape[0],), dtype=compute_dtype)
            router_prob_numerator = router_prob_numerator + jnp.sum(routing_weights, axis=0)
            total_denom = total_denom + jnp.asarray(layer_gate.shape[0], dtype=jnp.float32)
        else:
            flat_weights = jnp.broadcast_to(mask_counts[:, None], selected_experts.shape).reshape(-1)
            router_prob_numerator = router_prob_numerator + jnp.sum(routing_weights * mask_probs[:, None], axis=0)
            total_denom = total_denom + layer_denom

        tokens_per_expert_numerator = tokens_per_expert_numerator + _segment_sum(
            flat_weights, flat_selected, num_experts
        )

    safe_denom = jnp.where(total_denom == 0, 1.0, total_denom)
    tokens_per_expert = tokens_per_expert_numerator / safe_denom.astype(compute_dtype)
    router_prob_per_expert = router_prob_numerator / safe_denom
    return jnp.asarray(jnp.sum(tokens_per_expert * router_prob_per_expert) * num_experts, dtype=jnp.float32)


def _ejkernel_cross_entropy(
    source: Array,
    target: Array,
    weights: Array,
    config: LossConfig,
    compute_dtype: jnp.dtype,
    platform: str,
    *,
    reduction: str = "sum",
    z_loss: float | None = None,
    paxis: PartitionAxis | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Sparse cross-entropy via ejkernel's fused-loss kernel (dense, vocab-parallel, or chunked)."""
    # Zero weights on ignored rows so dense and vocab-parallel cores agree on ignore_index semantics.
    weights = weights * (target != config.ignore_index).astype(weights.dtype)
    ce_mesh = ce_in_specs = ce_out_specs = None
    _orig_leading = source.shape[:-1]
    _pad_leading: list[int] | None = None
    if paxis is not None:
        ce_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
        _eff_z_loss = config.z_loss if z_loss is None else z_loss
        if (
            ce_mesh is not None
            and "tp" in ce_mesh.axis_names
            and int(ce_mesh.shape["tp"]) > 1
            and (config.label_smoothing or 0.0) == 0.0
            and (_eff_z_loss or 0.0) == 0.0
            and config.chunk_block_size is None
            and config.chunk_vocab_size is None
        ):
            _pm = spx.PartitionManager(paxis=paxis)
            _logit_spec = _pm.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN)
            _token_spec = _pm.resolve([BATCH, LENGTH], MODE_TRAIN)

            def _axis_prod(entry):
                names = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
                prod = 1
                for nm in names:
                    if nm in ce_mesh.shape:
                        prod *= int(ce_mesh.shape[nm])
                return prod

            _vocab_div = _axis_prod(_logit_spec[-1]) if len(_logit_spec) > 0 else 1
            if (
                source.ndim != len(_logit_spec)
                or target.ndim != len(_token_spec)
                or _vocab_div <= 1
                or int(source.shape[-1]) % _vocab_div != 0
            ):
                ce_mesh = None
            else:
                ce_in_specs = (_logit_spec, _token_spec, _token_spec)
                ce_out_specs = _token_spec if reduction == "none" else PartitionSpec()
                pads = [
                    (-int(dim)) % max(_axis_prod(_token_spec[i]) if i < len(_token_spec) else 1, 1)
                    for i, dim in enumerate(_orig_leading)
                ]
                if any(p > 0 for p in pads):
                    _pad_leading = pads
                    source = jnp.pad(source, [(0, p) for p in pads] + [(0, 0)])
                    target = jnp.pad(target, [(0, p) for p in pads], constant_values=config.ignore_index)
                    weights = jnp.pad(weights, [(0, p) for p in pads])
        else:
            ce_mesh = None

    chunk_kwargs: dict[str, tp.Any] = {}
    chunk_size = config.chunk_block_size if config.chunk_block_size is not None else config.chunk_vocab_size
    if chunk_size is not None:
        if int(chunk_size) <= 0:
            raise ValueError(f"Cross-entropy chunk size must be positive, got {chunk_size}")
        chunk_kwargs = {
            "chunk_size": min(int(chunk_size), source.shape[-1]),
            "chunk_strategy": "block" if config.chunk_block_size is not None else "vocab",
        }
        if config.chunk_block_size is not None:
            source = source.reshape(-1, source.shape[-1])
            target = target.reshape(-1)
            weights = weights.reshape(-1)

    out = _fused_ce(
        source.astype(compute_dtype),
        target.astype(jnp.int32),
        weights.astype(jnp.float32),
        **chunk_kwargs,
        ignore_index=config.ignore_index,
        label_smoothing=config.label_smoothing,
        z_loss=(config.z_loss if z_loss is None else z_loss),
        # Chunk kernels return z_loss as a sum even for mean reduction; normalize both below.
        reduction="sum" if chunk_kwargs and reduction == "mean" else reduction,
        platform=(None if platform == "auto" else platform),
        mesh=ce_mesh,
        in_specs=ce_in_specs,
        out_specs=ce_out_specs,
    )
    total_loss = out.loss.astype(compute_dtype)
    if _pad_leading is not None and reduction == "none":
        total_loss = total_loss[tuple(slice(0, d) for d in _orig_leading)]
    total_z_loss = out.z_loss.astype(compute_dtype)
    if chunk_kwargs and reduction == "none":
        total_loss = total_loss.reshape(_orig_leading)
        total_z_loss = total_z_loss.reshape(_orig_leading)
    weight_sum = out.weight_sum.astype(compute_dtype)
    if chunk_kwargs and reduction == "mean":
        denominator = jnp.maximum(out.weight_sum, 1e-8)
        total_loss = (out.loss / denominator).astype(compute_dtype)
        total_z_loss = (out.z_loss / denominator).astype(compute_dtype)
    if out.accuracy is not None:
        accuracy = out.accuracy.astype(compute_dtype)
    elif reduction != "none" and target.ndim == source.ndim - 1:
        # Vocab-parallel shard_map returns accuracy=None; recompute via cross-shard argmax.
        preds = jnp.argmax(source, axis=-1)
        accuracy = (
            jnp.sum((preds == target).astype(compute_dtype) * weights) / jnp.maximum(jnp.sum(weights), 1e-8)
        ).astype(compute_dtype)
    else:
        accuracy = jnp.asarray(0.0, compute_dtype)
    return total_loss, total_z_loss, weight_sum, accuracy


def fixed_cross_entropy(
    source: jax.Array | None,
    target: jax.Array | None,
    attention_mask: jax.Array | None = None,
    config: LossConfig | None = None,
    num_items_in_batch: int | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    paxis: PartitionAxis | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute configurable sparse cross-entropy loss with normalization and regularization.

    Args:
        source: Model logits ``[..., vocab_size]``.
        target: Integer target labels ``[...]``.
        attention_mask: Optional validity mask matching ``target``.
        config: :class:`LossConfig` instance (defaults to ``LossConfig()``).
        num_items_in_batch: Optional batch-level divisor applied after token normalization.
        batch: Optional batch mapping for dynamic normalization factors.
        paxis: Optional :class:`PartitionAxis` enabling vocab-parallel CE under TP.
        **kwargs: Unused compatibility kwargs.

    Returns:
        :class:`LossMetrics` with ``loss``, ``z_loss``, ``weight_sum``, and ``accuracy``.

    Raises:
        ValueError: If ``source`` or ``target`` is ``None``.
    """
    if config is None:
        config = LossConfig()
    if source is None or target is None:
        raise ValueError("Logits and labels cannot be None")
    compute_dtype = _resolve_compute_dtype(config, source.dtype)
    mask = attention_mask if attention_mask is not None else (target != config.ignore_index)
    # AND with label validity so completion-only SFT drops ignore_index tokens from numerator and normalizer.
    mask = mask * (target != config.ignore_index).astype(mask.dtype)
    loss_factor = config.loss_normalizing_factor
    if isinstance(loss_factor, str):
        loss_factor = convert_special_loss_normalizing_factor_to_enum(loss_factor)
    platform = config.cross_entropy_platform or "xla"

    if config.reduction is not None:
        loss, total_z_loss, _, _ = _ejkernel_cross_entropy(
            source,
            target,
            mask.astype(compute_dtype),
            config,
            compute_dtype,
            platform,
            reduction=config.reduction,
            paxis=paxis,
        )
        w = mask.astype(compute_dtype)
        w_sum = jnp.maximum(jnp.sum(w), 1e-8)
        weight_sum = w if config.reduction == "none" else w_sum
        accuracy = jnp.sum((jnp.argmax(source, axis=-1) == target).astype(compute_dtype) * w) / w_sum

    elif loss_factor in (SLNF.NO_WEIGHT_NUM_REAL_TARGET_TOKENS, SLNF.NO_WEIGHT_NUM_REAL_TARGET_TOKENS.value):
        total_loss, total_z_loss, weight_sum, accuracy = _ejkernel_cross_entropy(
            source, target, mask.astype(compute_dtype), config, compute_dtype, platform, paxis=paxis
        )
        denom = jnp.maximum(weight_sum, 1e-8)
        total_loss = total_loss / denom
        total_z_loss = total_z_loss / denom
        if num_items_in_batch is not None:
            extra_denom = _safe_nonzero(num_items_in_batch)
        elif config.divide_weight_sum:
            extra_denom = denom
        else:
            extra_denom = 1
        loss = total_loss / extra_denom

    else:
        effective_batch = dict(batch or {})
        caller_weights = effective_batch.get("decoder_loss_weights")
        effective_weights = mask.astype(compute_dtype)
        if caller_weights is not None:
            effective_weights = effective_weights * jnp.asarray(caller_weights, dtype=compute_dtype)
        effective_batch["decoder_target_tokens"] = target
        effective_batch["decoder_loss_weights"] = effective_weights

        loss_normalizing_factor, loss_weights = get_factor_and_weight(config.loss_normalizing_factor, effective_batch)
        total_loss, total_z_loss, weight_sum, accuracy = _ejkernel_cross_entropy(
            source, target, loss_weights, config, compute_dtype, platform, paxis=paxis
        )
        if loss_normalizing_factor is not None:
            safe_factor = _safe_nonzero(loss_normalizing_factor)
            total_loss = total_loss / safe_factor
            total_z_loss = total_z_loss / safe_factor

        if num_items_in_batch is not None:
            loss = total_loss / _safe_nonzero(num_items_in_batch)
        elif config.divide_weight_sum:
            loss = total_loss / jnp.maximum(weight_sum, 1e-8)
        else:
            loss = total_loss

    return LossMetrics(loss=loss, z_loss=total_z_loss, weight_sum=weight_sum, accuracy=accuracy)


def _infer_lm_head_output_dtype(
    hidden_states: jax.Array,
    lm_head_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
    logit_cap_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> jnp.dtype:
    """Infer the dtype returned by ``lm_head_fn`` (and ``logit_cap_fn``) via ``jax.eval_shape``."""
    base_dtype = jnp.dtype(hidden_states.dtype)
    if lm_head_fn is None:
        return base_dtype

    def _probe(probe_hidden: jax.Array) -> jax.Array:
        logits = lm_head_fn(probe_hidden)
        return logit_cap_fn(logits) if logit_cap_fn is not None else logits

    probe_arg: tp.Any = (
        hidden_states
        if isinstance(hidden_states, (jax.Array, jax.core.Tracer, jax.ShapeDtypeStruct))
        else jax.ShapeDtypeStruct(hidden_states.shape, base_dtype)
    )
    try:
        return jnp.dtype(jax.eval_shape(_probe, probe_arg).dtype)
    except Exception:
        return base_dtype


def resolve_causal_lm_chunk_token_size(
    hidden_states: jax.Array,
    vocab_size: int,
    config: LossConfig | None = None,
    *,
    lm_head_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
    logit_cap_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> int:
    """Choose a power-of-two token chunk size targeting a ~16 GiB temporary logits budget.

    Args:
        hidden_states: Model hidden states ``[B, T, H]``.
        vocab_size: Vocabulary size ``V``.
        config: Optional :class:`LossConfig` whose ``chunk_token_size`` overrides the heuristic.
        lm_head_fn: Optional LM-head projection callable probed for output dtype.
        logit_cap_fn: Optional logit post-processing callable composed after ``lm_head_fn``.

    Returns:
        Positive token chunk size clamped to ``[1, min(4096, T)]``.
    """
    if config is not None and config.chunk_token_size is not None:
        return max(1, min(int(config.chunk_token_size), int(hidden_states.shape[1])))

    batch_size = max(1, int(hidden_states.shape[0]))
    seq_len = max(1, int(hidden_states.shape[1]))
    vocab_size = max(1, int(vocab_size))
    projection_dtype = _resolve_compute_dtype(
        config,
        lambda: _infer_lm_head_output_dtype(hidden_states, lm_head_fn=lm_head_fn, logit_cap_fn=logit_cap_fn),
    )
    dtype_bytes = max(1, jnp.dtype(hidden_states.dtype).itemsize, jnp.dtype(projection_dtype).itemsize)
    raw_chunk = max(1, (16 * 1024 * 1024 * 1024) // max(1, batch_size * vocab_size * dtype_bytes))
    chunk = min(4096, 1 << max(0, raw_chunk.bit_length() - 1))
    return min(chunk, seq_len)


def causal_lm_loss_chunked_lm_head(
    hidden_states: jax.Array | None,
    labels: jax.Array | None,
    lm_head_fn: tp.Callable[[jax.Array], jax.Array],
    *,
    vocab_size: int,
    attention_mask: jax.Array | None = None,
    config: LossConfig | None = None,
    num_items_in_batch: int | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    logit_cap_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
    token_chunk_size: int | None = None,
    checkpoint: bool = True,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute causal-LM loss by projecting hidden states in token chunks via ejkernel FLCE.

    Args:
        hidden_states: Model hidden states ``[B, T, H]``.
        labels: Target token IDs ``[B, T]``.
        lm_head_fn: Trace-safe projection ``[B, chunk, H] -> [B, chunk, V]``.
        vocab_size: Vocabulary size for chunk budgeting.
        attention_mask: Optional ``[B, T]`` validity mask.
        config: :class:`LossConfig` controlling shifting, smoothing, z-loss, and normalization.
        num_items_in_batch: Optional batch-level divisor applied after global normalization.
        batch: Optional training batch mapping.
        logit_cap_fn: Optional logit post-processing callable folded into ``lm_head_fn``.
        token_chunk_size: Explicit chunk size (clamped to the safe memory budget).
        checkpoint: Rematerialize each token chunk during backward when ``True``.
        **kwargs: Unused compatibility kwargs.

    Returns:
        Aggregated :class:`LossMetrics`.

    Raises:
        ValueError: If inputs are ``None`` or have incompatible shapes.
    """
    if hidden_states is None or labels is None:
        raise ValueError("hidden_states and labels cannot be None")
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            "causal_lm_loss_chunked_lm_head expects hidden_states [B, T, H] and labels [B, T], "
            f"got {hidden_states.shape} and {labels.shape}."
        )

    if config is None:
        config = LossConfig()

    shift_hidden_states, shift_labels, shift_attn_m = _shift_causal_inputs(
        hidden_states, labels, attention_mask, config.shift_tokens
    )
    if shift_hidden_states.shape[1] == 0:
        zero = jnp.array(0.0, dtype=shift_hidden_states.dtype)
        return LossMetrics(loss=zero, z_loss=zero, weight_sum=zero, accuracy=zero)

    if logit_cap_fn is None:
        projection_fn = lm_head_fn
    else:

        def projection_fn(chunk_hidden_states):
            return logit_cap_fn(lm_head_fn(chunk_hidden_states))

    compute_dtype = _resolve_compute_dtype(
        config,
        lambda: _infer_lm_head_output_dtype(shift_hidden_states, lm_head_fn=projection_fn),
    )
    global_loss_batch = dict(batch or {})
    global_loss_batch["decoder_target_tokens"] = (
        jnp.asarray(global_loss_batch["decoder_target_tokens"])
        if "decoder_target_tokens" in global_loss_batch
        else shift_labels
    )
    # Keep per-token loss weights and normalizing factor in fp32 so token sums do not round in bf16.
    if "decoder_loss_weights" in global_loss_batch:
        shift_loss_weights = jnp.asarray(global_loss_batch["decoder_loss_weights"], jnp.float32)
        if config.shift_tokens and shift_loss_weights.shape == labels.shape:
            shift_loss_weights = shift_loss_weights[:, 1:]
        elif shift_loss_weights.shape != shift_labels.shape:
            raise ValueError(
                "decoder_loss_weights must match labels or shifted labels, "
                f"got {shift_loss_weights.shape}, labels {labels.shape}, shifted {shift_labels.shape}."
            )
        if shift_attn_m is not None:
            shift_loss_weights = shift_loss_weights * shift_attn_m.astype(jnp.float32)
        global_loss_batch["decoder_loss_weights"] = shift_loss_weights
    elif shift_attn_m is not None:
        global_loss_batch["decoder_loss_weights"] = shift_attn_m.astype(jnp.float32)
    else:
        global_loss_batch["decoder_loss_weights"] = (shift_labels != config.ignore_index).astype(jnp.float32)

    global_loss_batch["decoder_loss_weights"] = global_loss_batch["decoder_loss_weights"] * (
        shift_labels != config.ignore_index
    ).astype(jnp.float32)

    global_loss_factor, _ = get_factor_and_weight(
        config.loss_normalizing_factor, global_loss_batch, compute_dtype=jnp.float32
    )
    # Clamp explicit chunk sizes against the auto-resolver's budget to avoid backward OOM.
    safe_chunk = resolve_causal_lm_chunk_token_size(
        hidden_states=shift_hidden_states,
        vocab_size=vocab_size,
        config=config,
        lm_head_fn=projection_fn,
    )
    chunk_size = safe_chunk if not token_chunk_size else min(int(token_chunk_size), safe_chunk)
    loss_weights = jnp.asarray(global_loss_batch["decoder_loss_weights"], jnp.float32)

    flce_out = _fused_ce(
        hidden=shift_hidden_states,
        targets=shift_labels,
        weights=loss_weights,
        lm_head_fn=projection_fn,
        ignore_index=config.ignore_index,
        label_smoothing=config.label_smoothing,
        z_loss=config.z_loss,
        reduction="sum",
        chunk_size=int(chunk_size),
        compute_dtype=compute_dtype,
        checkpoint=checkpoint,
        platform=config.cross_entropy_platform,
        sparse_skip=config.sparse_loss,
    )
    total_loss, total_z_loss = flce_out.loss, flce_out.z_loss
    if global_loss_factor is not None:
        safe_factor = _safe_nonzero(global_loss_factor)
        total_loss = total_loss / safe_factor
        total_z_loss = total_z_loss / safe_factor
    if num_items_in_batch is not None:
        total_loss = total_loss / _safe_nonzero(num_items_in_batch)

    return LossMetrics(loss=total_loss, z_loss=total_z_loss, weight_sum=flce_out.weight_sum, accuracy=flce_out.accuracy)


def _should_chunk_causal_lm_loss(
    *,
    module: tp.Any,
    labels: jax.Array | None,
    loss_config: LossConfig | None,
    token_chunk_size: int | None = None,
) -> bool:
    """Return whether chunked LM-head loss should be used for this step."""
    if labels is None or not _supports_chunked_causal_lm_forward(module):
        return False

    config = loss_config or LossConfig()
    if config.reduction is not None or config.divide_weight_sum:
        return False

    loss_factor = config.loss_normalizing_factor
    if hasattr(loss_factor, "name"):
        loss_factor = loss_factor.name
    if isinstance(loss_factor, str) and loss_factor.upper() in {
        "NO_WEIGHT_NUM_REAL_TARGET_TOKENS",
        "AVERAGE_PER_SEQUENCE",
    }:
        return False
    if labels.ndim < 2:
        return False

    model_chunk_size = module.config.lmhead_chunksize
    explicit_chunk = token_chunk_size is not None or config.chunk_token_size is not None or model_chunk_size is not None
    effective_seq_len = max(1, int(labels.shape[1]) - (1 if config.shift_tokens else 0))
    projected_logit_elements = int(labels.shape[0]) * effective_seq_len * _resolve_module_vocab_size(module)
    return explicit_chunk or projected_logit_elements >= (1 << 28)


def _supports_chunked_causal_lm_forward(module: tp.Any) -> bool:
    """Return whether ``module`` exposes ``compute_lm_logits`` and ``forward(..., apply_lm_head=...)``."""
    if not hasattr(module, "compute_lm_logits"):
        return False

    forward = getattr(module, "forward", None)
    if forward is None and callable(module):
        forward = module
    if forward is None:
        return False
    try:
        call_signature = inspect.signature(forward)
    except (TypeError, ValueError):
        return False
    if "apply_lm_head" in call_signature.parameters:
        return True
    # Wrapper subclasses (e.g. VLM MTP heads) may delegate via `**kwargs` to a base `forward`.
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_signature.parameters.values()):
        for base_cls in type(module).__mro__[1:]:
            base_forward = base_cls.__dict__.get("forward")
            if base_forward is None:
                continue
            try:
                base_sig = inspect.signature(base_forward)
            except (TypeError, ValueError):
                continue
            if "apply_lm_head" in base_sig.parameters:
                return True
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in base_sig.parameters.values()):
                break
    return False


class CausalLMLossStrategy(BaseLossStrategy):
    """Planning-aware causal-LM loss strategy switching between dense and chunked LM-head paths."""

    __name__ = "ForCausalLMLoss"

    def plan_forward(
        self,
        *,
        module: tp.Any,
        labels: jax.Array | None,
        loss_config: LossConfig | None,
        batch: collections.abc.Mapping[str, Array],
        loss_kwargs: dict[str, tp.Any],
    ) -> LossForwardPlan:
        """Request ``apply_lm_head=False`` when chunked loss or ``mtp_only`` applies."""
        del batch
        if bool(getattr(loss_config, "mtp_only", False)) and _supports_chunked_causal_lm_forward(module):
            return LossForwardPlan(forward_kwargs={"apply_lm_head": False})
        token_chunk_size = loss_kwargs.get("token_chunk_size")
        if token_chunk_size is None:
            token_chunk_size = module.config.lmhead_chunksize
        if _should_chunk_causal_lm_loss(
            module=module,
            labels=labels,
            loss_config=loss_config,
            token_chunk_size=token_chunk_size,
        ):
            return LossForwardPlan(forward_kwargs={"apply_lm_head": False})
        return LossForwardPlan()

    def compute(
        self,
        *,
        module: tp.Any,
        outputs: tp.Any,
        labels: jax.Array | None,
        loss_config: LossConfig | None,
        batch: collections.abc.Mapping[str, Array],
        loss_kwargs: dict[str, tp.Any],
        paxis: PartitionAxis | None,
        forward_plan: LossForwardPlan,
    ) -> LossMetrics:
        """Compute dense or chunked causal-LM loss according to ``forward_plan``.

        Raises:
            TypeError: If chunked loss was planned but ``outputs.last_hidden_state`` is missing.
        """
        if forward_plan.forward_kwargs.get("apply_lm_head", True):
            return ForCausalLMLoss(
                labels=labels,
                config=loss_config,
                paxis=paxis,
                **loss_kwargs,
                **outputs,
                **batch,
            )
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if last_hidden_state is None:
            raise TypeError(
                f"{type(module).__name__} opted into chunked causal-LM loss but did not return "
                "`last_hidden_state` when `apply_lm_head=False`."
            )

        chunked_loss_kwargs = dict(loss_kwargs)
        if "num_items_in_batch" not in chunked_loss_kwargs and "num_items_in_batch" in batch:
            chunked_loss_kwargs["num_items_in_batch"] = batch["num_items_in_batch"]
        if chunked_loss_kwargs.get("token_chunk_size") is None:
            model_chunk_size = module.config.lmhead_chunksize
            if model_chunk_size is not None:
                chunked_loss_kwargs["token_chunk_size"] = model_chunk_size

        lm_head_inputs = (
            module.prepare_lm_head_inputs(last_hidden_state)
            if hasattr(module, "prepare_lm_head_inputs")
            else last_hidden_state
        )
        # Prefer the trace-safe bypass to avoid nn.remat TraceContextError inside fori_loop / jax.checkpoint.
        _lm_head_fn = module.make_lm_head_fn() if hasattr(module, "make_lm_head_fn") else module.compute_lm_logits
        return causal_lm_loss_chunked_lm_head(
            hidden_states=lm_head_inputs,
            labels=labels,
            lm_head_fn=_lm_head_fn,
            vocab_size=_resolve_module_vocab_size(module),
            attention_mask=batch.get("attention_mask"),
            config=loss_config,
            batch=batch,
            **chunked_loss_kwargs,
        )


def resolve_loss_strategy(loss_fn: tp.Callable[..., LossMetrics]) -> BaseLossStrategy:
    """Wrap a loss callable in :class:`CausalLMLossStrategy` or :class:`FunctionalLossStrategy`."""
    if isinstance(loss_fn, BaseLossStrategy):
        return loss_fn
    try:
        unwrapped_loss_fn = inspect.unwrap(loss_fn)
    except (AttributeError, TypeError, ValueError):
        unwrapped_loss_fn = loss_fn
    return CausalLMLossStrategy() if unwrapped_loss_fn is ForCausalLMLoss else FunctionalLossStrategy(loss_fn)


def ForCausalLMLoss(
    logits: jax.Array | None,
    labels: jax.Array | None,
    attention_mask: jax.Array | None = None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    num_items_in_batch: int | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute causal language modeling (next-token prediction) cross-entropy loss.

    Args:
        logits: Model logits ``[B, T, V]``.
        labels: Target token IDs ``[B, T]``.
        attention_mask: Optional ``[B, T]`` validity mask.
        config: :class:`LossConfig` (defaults to ``LossConfig()``).
        paxis: Optional :class:`PartitionAxis` for sharding constraints and vocab-parallel CE.
        num_items_in_batch: Optional batch-level normalization factor.
        batch: Optional batch mapping for dynamic normalization.
        **kwargs: Forwarded to :func:`fixed_cross_entropy`.

    Returns:
        :class:`LossMetrics` with ``loss``, ``z_loss``, ``weight_sum``, and ``accuracy``.

    Raises:
        ValueError: If ``logits`` or ``labels`` is ``None``.
    """
    if logits is None or labels is None:
        raise ValueError("Logits and labels cannot be None")
    labels = jnp.asarray(labels)
    if paxis is not None:
        logits = with_sharding_constraint(
            logits, PartitionSpec(paxis.batch_axis, paxis.sequence_axis, paxis.hidden_state_axis)
        )
        labels = with_sharding_constraint(labels, PartitionSpec(paxis.batch_axis, paxis.sequence_axis))
    if config is None:
        config = LossConfig()
    shift_logits, shift_labels, shift_attn_m = _shift_causal_inputs(logits, labels, attention_mask, config.shift_tokens)
    return fixed_cross_entropy(
        source=shift_logits,
        target=shift_labels,
        attention_mask=shift_attn_m,
        config=config,
        num_items_in_batch=num_items_in_batch,
        batch=batch,
        paxis=paxis,
        **kwargs,
    )


def ForSequenceClassificationLoss(
    logits: jax.Array | None,
    labels: jax.Array | None,
    attention_mask: jax.Array | None = None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute regression, single-label, or multi-label sequence classification loss.

    Args:
        logits: Model logits ``[B, num_labels]`` (or ``[B, 1]``/``[B]`` for regression).
        labels: Targets matching the inferred or configured problem type.
        attention_mask: Optional 1-D sequence-level mask (2-D token masks are ignored).
        config: :class:`LossConfig` specifying ``num_labels`` and optional ``problem_type``.
        paxis: Unused compatibility argument.
        batch: Optional batch mapping for dynamic normalization.
        **kwargs: Forwarded to :func:`fixed_cross_entropy` for single-label classification.

    Returns:
        :class:`LossMetrics`.

    Raises:
        ValueError: If inputs are ``None``, ``num_labels`` is invalid/unset, or ``problem_type`` is invalid.
    """
    if logits is None or labels is None:
        raise ValueError("Logits and labels cannot be None")
    if config is None:
        config = LossConfig()

    num_labels = config.num_labels if config.num_labels is not None else config.num_classification_labels
    if isinstance(num_labels, str):
        try:
            num_labels = int(num_labels)
        except ValueError as exc:
            raise ValueError(f"num_labels must be an int, got {num_labels!r}") from exc
    if num_labels is None:
        raise ValueError("num_labels must be set for sequence classification loss")

    problem_type = config.problem_type or config.classification_problem_type
    if problem_type is None:
        if num_labels == 1:
            problem_type = "regression"
        elif num_labels > 1 and labels.dtype in (jnp.int32, jnp.int64):
            problem_type = "single_label_classification"
        else:
            problem_type = "multi_label_classification"

    if problem_type == "regression":
        return LossMetrics(loss=jnp.mean((logits.squeeze() - labels.squeeze()) ** 2))
    if problem_type == "single_label_classification":
        if attention_mask is not None and attention_mask.ndim != 1:
            attention_mask = None
        return fixed_cross_entropy(
            source=logits.reshape(-1, num_labels),
            target=labels.reshape(-1),
            attention_mask=attention_mask,
            config=config,
            batch=batch,
            **kwargs,
        )
    if problem_type == "multi_label_classification":
        return LossMetrics(
            loss=jnp.mean(
                sigmoid_cross_entropy_with_logits(logits=logits, labels=labels, label_smoothing=config.label_smoothing)
            )
        )
    raise ValueError(f"Invalid problem_type: {problem_type}")


def ForQuestionAnsweringLoss(
    start_logits: jax.Array | None,
    end_logits: jax.Array | None,
    start_positions: jax.Array | None,
    end_positions: jax.Array | None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute extractive QA span loss as the mean of start and end cross-entropy losses.

    Args:
        start_logits: Start position logits ``[B, T]``.
        end_logits: End position logits ``[B, T]``.
        start_positions: Ground-truth start indices ``[B]``.
        end_positions: Ground-truth end indices ``[B]``.
        config: Optional :class:`LossConfig` (``ignore_index`` is overridden with ``T``).
        paxis: Unused compatibility argument.
        batch: Optional batch mapping for dynamic normalization.
        **kwargs: Forwarded to :func:`fixed_cross_entropy`.

    Returns:
        Averaged :class:`LossMetrics`.

    Raises:
        ValueError: If any required input is ``None``.
    """
    if start_logits is None or end_logits is None or start_positions is None or end_positions is None:
        raise ValueError("Logits and labels cannot be None")

    ignored_index = start_logits.shape[1]
    start_positions = jnp.clip(start_positions, 0, ignored_index)
    end_positions = jnp.clip(end_positions, 0, ignored_index)
    cfg = dataclasses.replace(config or LossConfig(), ignore_index=ignored_index)

    start_loss = fixed_cross_entropy(source=start_logits, target=start_positions, config=cfg, batch=batch, **kwargs)
    end_loss = fixed_cross_entropy(source=end_logits, target=end_positions, config=cfg, batch=batch, **kwargs)
    return LossMetrics(
        loss=(start_loss.loss + end_loss.loss) / 2,
        accuracy=(start_loss.accuracy + end_loss.accuracy) / 2,
        z_loss=(start_loss.z_loss + end_loss.z_loss) / 2,
        weight_sum=(start_loss.weight_sum + end_loss.weight_sum) / 2,
    )


def ForTokenClassification(
    logits: jax.Array | None,
    labels: jax.Array | None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute token-level classification cross-entropy loss.

    Args:
        logits: Token logits ``[B, T, num_labels]``.
        labels: Token labels ``[B, T]``.
        config: Optional :class:`LossConfig`.
        paxis: Unused compatibility argument.
        batch: Optional batch mapping for dynamic normalization.
        **kwargs: Forwarded to :func:`fixed_cross_entropy`.

    Returns:
        :class:`LossMetrics`.

    Raises:
        ValueError: If ``logits`` or ``labels`` is ``None``.
    """
    if logits is None or labels is None:
        raise ValueError("Logits and labels cannot be None")
    return fixed_cross_entropy(source=logits, target=labels, config=config, batch=batch, **kwargs)


LOSS_MAPPING = {
    "ForCausalLM": ForCausalLMLoss,
    "ForQuestionAnswering": ForQuestionAnsweringLoss,
    "ForSequenceClassification": ForSequenceClassificationLoss,
    "ForTokenClassification": ForTokenClassification,
}
