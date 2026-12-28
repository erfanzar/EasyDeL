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

"""Loss computation utilities for EasyDeL models.

This module provides a comprehensive suite of loss functions optimized for large-scale
language model training and inference. It includes memory-efficient implementations
using chunking strategies, custom VJP for gradient computation, and support for
various normalization and regularization techniques.

Classes:
    SpecialLossNormalizingFactor: Enum for dynamic loss normalization strategies.
    LossConfig: Configuration class for customizing loss computation behavior.
    LossMetrics: Container for loss metrics and auxiliary training information.

Loss Functions:
    ForCausalLMLoss: Causal language modeling with token shifting.
    ForSequenceClassificationLoss: Single/multi-label classification and regression.
    ForQuestionAnsweringLoss: Span-based question answering (SQuAD-style).
    ForTokenClassification: Token-level classification (NER, POS tagging).

Utility Functions:
    cross_entropy_blockwise_logits: Memory-efficient CE for large vocabularies
        (thin adapter over ejkernel's chunked fused cross-entropy).
    causal_lm_loss_chunked_lm_head: LM-head-chunked causal-LM loss (delegates the
        projection + CE math to ejkernel's fused linear cross-entropy / FLCE).
    auxiliary_load_balancing_loss_func: MoE load balancing loss.

Note:
    The chunked cross-entropy variants (vocab / token / block chunking) and the
    fused-linear (LM-head-chunked) cross-entropy now live in ejkernel's XLA path
    (``ejkernel.modules.operations.fused_cross_entropy``) so the implementation
    is shared and maintained in one place; the EasyDeL functions here are thin
    adapters that keep the historical signatures.

Key Features:
    - Memory-efficient chunking for large vocabulary/sequence lengths.
    - Flexible loss normalization (per-token, per-sequence, weighted).
    - Label smoothing and z-loss regularization.
    - Custom VJP for efficient gradient computation.
    - Support for packed sequences and attention masking.
    - Mixed precision computation support.
    - MoE auxiliary loss for expert load balancing.

Example:
    >>> from easydel.infra import LossConfig, ForCausalLMLoss
    >>>
    >>> # Configure loss with label smoothing and z-loss
    >>> config = LossConfig(
    ...     label_smoothing=0.1,
    ...     z_loss=1e-4,
    ...     loss_normalizing_factor="NUM_REAL_TARGET_TOKENS",
    ...     chunk_vocab_size=8192  # Enable vocabulary chunking
    ... )
    >>>
    >>> # Compute loss for language modeling
    >>> metrics = ForCausalLMLoss(
    ...     logits=model_output,  # [batch, seq_len, vocab_size]
    ...     labels=targets,        # [batch, seq_len]
    ...     attention_mask=mask,   # [batch, seq_len]
    ...     config=config
    ... )
    >>> print(f"Loss: {metrics.loss}, Accuracy: {metrics.accuracy}")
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
    """Forward-pass requirements declared by a loss strategy.

    A frozen dataclass that communicates how the forward pass should be
    configured before the loss is computed. Strategies inspect the model,
    labels, and config in ``plan_forward`` and return a plan whose
    ``forward_kwargs`` are merged into the model invocation.

    For example, ``CausalLMLossStrategy`` returns
    ``LossForwardPlan(forward_kwargs={"apply_lm_head": False})`` so that
    the model skips the dense LM-head projection when the strategy will
    handle it in memory-efficient token chunks instead.

    Attributes:
        forward_kwargs: Extra keyword arguments injected into the model
            forward call. An empty dict (the default) means "run the
            model normally with no overrides".
    """

    forward_kwargs: dict[str, tp.Any] = dataclasses.field(default_factory=dict)


_ACTIVE_LOSS_CONFIG: contextvars.ContextVar["LossConfig | None"] = contextvars.ContextVar(
    "easydel_active_loss_config",
    default=None,
)


def get_active_loss_config() -> "LossConfig | None":
    """Return the active :class:`LossConfig` bound by :func:`use_loss_config`, if any."""
    return _ACTIVE_LOSS_CONFIG.get()


@contextlib.contextmanager
def use_loss_config(loss_config: "LossConfig | None") -> collections.abc.Iterator["LossConfig | None"]:
    """Temporarily bind ``loss_config`` so auxiliary heads (e.g. MTP) can honor it."""
    token = _ACTIVE_LOSS_CONFIG.set(loss_config)
    try:
        yield loss_config
    finally:
        _ACTIVE_LOSS_CONFIG.reset(token)


def _resolve_module_vocab_size(module: tp.Any) -> int:
    """Resolve vocab size for text and multimodal configs.

    A config's explicit ``total_vocab_size`` describes a joint output vocabulary
    and takes precedence over its text-only ``vocab_size``. When a model or
    config exposes an explicit ``unpadded_vocab_size`` (for an unpadded LM
    head), prefer that over the padded ``vocab_size``. Otherwise preserve the
    root config, module, and nested text-config lookup order.
    """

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


class BaseLossStrategy:
    """Two-stage loss interface: plan the forward pass, then consume outputs.

    Subclasses implement a two-phase protocol used by the training loop:

    1. **plan_forward** - inspect the model, labels, and loss config *before*
       the forward pass and return a ``LossForwardPlan`` whose
       ``forward_kwargs`` are merged into the model call. This lets the
       strategy disable expensive operations (e.g. the LM-head projection)
       when it will handle them more efficiently during loss computation.
    2. **compute** - receive the model outputs (possibly modified by the plan)
       and produce a ``LossMetrics`` scalar.

    The base class returns a no-op plan and raises ``NotImplementedError``
    from ``compute`` so that every concrete strategy is forced to provide
    its own loss logic.
    """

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
        """Return forward-pass overrides for the upcoming model call.

        Args:
            module: The EasyDeL model instance.
            labels: Target token IDs (may be ``None`` at inference time).
            loss_config: Loss configuration, or ``None`` for defaults.
            batch: Full training batch mapping.
            loss_kwargs: Extra keyword arguments destined for the loss.

        Returns:
            A ``LossForwardPlan``. The default implementation returns an
            empty plan (no overrides).
        """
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
        """Compute the loss from model outputs.

        Args:
            module: The EasyDeL model instance.
            outputs: Model forward-pass outputs (a namespace with ``logits``,
                ``last_hidden_state``, etc.).
            labels: Target token IDs.
            loss_config: Loss configuration.
            batch: Full training batch mapping.
            loss_kwargs: Extra keyword arguments for loss computation.
            paxis: Partition axis spec for distributed sharding, or ``None``.
            forward_plan: The plan returned by ``plan_forward`` for this step.

        Returns:
            A ``LossMetrics`` dataclass with ``loss``, ``z_loss``,
            ``weight_sum``, and ``accuracy``.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        del module, outputs, labels, loss_config, batch, loss_kwargs, paxis, forward_plan
        raise NotImplementedError


class FunctionalLossStrategy(BaseLossStrategy):
    """Compatibility adapter that wraps a plain loss callable as a strategy.

    Many existing loss functions (e.g. ``ForCausalLMLoss``,
    ``ForSequenceClassificationLoss``) follow a simple post-forward
    signature::

        loss_fn(labels=..., config=..., paxis=..., **outputs, **batch)

    This adapter makes any such callable usable through the two-stage
    ``BaseLossStrategy`` protocol by delegating ``compute`` directly to
    the wrapped function. ``plan_forward`` is inherited unchanged (no-op),
    so the model runs its full default forward pass.

    Args:
        loss_fn: A callable that accepts keyword arguments and returns
            ``LossMetrics``.
    """

    def __init__(self, loss_fn: tp.Callable[..., LossMetrics]):
        """Wrap a plain loss callable as a ``BaseLossStrategy``.

        Args:
            loss_fn: A callable that accepts keyword arguments (``labels``,
                ``config``, ``paxis``, plus model outputs and batch entries)
                and returns a ``LossMetrics`` instance.
        """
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
        """Delegate to the wrapped loss callable, ignoring the forward plan.

        The wrapped function receives ``labels``, ``config``, ``paxis``,
        plus all entries from ``loss_kwargs``, ``outputs``, and ``batch``
        unpacked as keyword arguments.
        """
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
    """Enumeration for dynamic loss normalization strategies.

    This enum specifies how the loss should be normalized based on properties
    of the input batch, rather than using a fixed constant. These strategies
    are particularly useful for handling variable-length sequences and packed
    batches where padding tokens should not contribute to the loss.

    Attributes:
        NO_WEIGHT_NUM_REAL_TARGET_TOKENS: Divides the loss by the number of
            non-padding target tokens, ignoring any provided loss weights.
            Useful when you want to normalize purely by token count without
            considering importance weights.
        NUM_REAL_TARGET_TOKENS: Divides the loss by the number of non-padding
            target tokens, considering provided loss weights. This is the
            default and most commonly used normalization strategy.
        NUM_TOTAL_TARGET_TOKENS: Divides the loss by the total number of target
            tokens, including padding. Use this when you want consistent
            normalization regardless of padding.
        AVERAGE_PER_SEQUENCE: Computes the average loss per sequence in the
            batch. This normalizes each sequence independently before averaging,
            which can be useful for variable-length sequences to prevent longer
            sequences from dominating the gradient.

    Example:
        >>> from easydel.infra.loss_utils import SpecialLossNormalizingFactor as SLNF
        >>> config = LossConfig(loss_normalizing_factor=SLNF.NUM_REAL_TARGET_TOKENS)
        >>> # Or using string representation
        >>> config = LossConfig(loss_normalizing_factor="NUM_REAL_TARGET_TOKENS")
    """

    NO_WEIGHT_NUM_REAL_TARGET_TOKENS = 0
    NUM_REAL_TARGET_TOKENS = 1
    NUM_TOTAL_TARGET_TOKENS = 2
    AVERAGE_PER_SEQUENCE = 3


SLNF = SpecialLossNormalizingFactor

# Type alias for loss normalizing factor that can be a float, int, string, or enum.
FACTOR_TYPE = float | int | str | SLNF | None


@auto_pytree
class LossConfig:
    """Configuration class for customizing loss computation behavior.

    This class encapsulates all configurable parameters for loss computation,
    including regularization techniques (label smoothing, z-loss), normalization
    strategies, and memory optimization options (chunking).

    Attributes:
        ignore_index: Target value that is ignored and does not contribute to
            the loss or gradient. Commonly set to -100 for padding tokens.
        label_smoothing: Smoothing factor in [0, 1). When > 0, replaces hard
            one-hot targets with soft targets where the true class has
            probability (1 - label_smoothing) and other classes share the
            remaining probability. Helps prevent overconfidence.
        z_loss: Coefficient for z-loss regularization term, which penalizes
            large logits and encourages the log-partition function (logsumexp)
            to remain small. Helps stabilize training for large models.
        loss_normalizing_factor: Strategy for normalizing the loss. Can be:
            - A float/int constant
            - A string matching a SpecialLossNormalizingFactor name
            - A SpecialLossNormalizingFactor enum value
        num_labels: Number of labels for classification tasks. Required for
            sequence classification.
        problem_type: Type of classification problem. One of "regression",
            "single_label_classification", or "multi_label_classification".
        divide_weight_sum: If True, additionally divides loss by sum of weights
            after applying loss_normalizing_factor.
        shift_tokens: If True (default for causal LM), shifts logits and labels
            so the model predicts the next token. Set to False for non-autoregressive
            tasks.
        break_on_nan: If True, raises EasyDeLBreakRequest when NaN is encountered.
        reduction: Reduction method for the loss. One of "none", "mean", or "sum".
            If None, uses the default for the specific loss function.
        num_classification_labels: Alias for num_labels for sequence classification.
        classification_problem_type: Alias for problem_type.
        chunk_vocab_size: If set, cross-entropy streams the vocabulary axis in
            chunks of this size (two-pass log-sum-exp). Reduces memory for large
            vocabularies. Takes precedence over the automatic vocab-parallel path.
        chunk_token_size: If set, enables token-dimension chunking with this
            chunk size. Reduces memory for long sequences.
        chunk_block_size: If set, the dense cross-entropy streams the vocabulary
            axis in blocks of this size with an online log-sum-exp (takes
            precedence over ``chunk_vocab_size``). Same applicability as
            ``chunk_vocab_size`` (default=None).
        compute_dtype: Data type for computation. One of "fp32" or "bf16".
            If None, uses the input dtype.
        cross_entropy_platform: Optional ejkernel backend override for sparse
            cross entropy. ``None`` preserves the current XLA default; set to
            ``"pallas"`` or ``"auto"`` to opt into registered alternatives via
            config instead of environment flags.
        mtp_only: If True, model wrappers that expose ``outputs.mtp_loss``
            can skip the ordinary task loss and train only against the MTP
            objective. This is intended for MTP-head-only fine-tunes where the
            base model parameters are frozen and the main causal-LM CE would
            only be a misleading diagnostic.
        sparse_loss: If True, the chunked LM-head (FLCE) loss skips fully-masked
            token chunks (all ``ignore_index`` / zero-weight) -- it stops the
            ``fori_loop`` after the last chunk containing a real token, so the
            trailing-padding chunks pay no LM-head projection or softmax. A win
            for heavily right-padded / packed batches (forward is dense-neutral
            and up to ~3x faster; full fwd+bwd is ~1.4-1.9x at >50% padding but
            ~1.7x slower on dense, since differentiating the gate costs even when
            nothing is skipped). Default False -- enable only for padded inputs.
        skip_nonfinite_updates: If True, ``update_state_respectfully`` skips the optimizer update
            whenever the loss or any floating-point gradient leaf is non-finite (NaN or Inf). The
            guard runs even when the ``FAST_COMPILE`` flag short-circuits the default update path.
            Default False.

    Example:
        >>> # Standard configuration with label smoothing
        >>> config = LossConfig(
        ...     label_smoothing=0.1,
        ...     z_loss=1e-4,
        ...     loss_normalizing_factor="NUM_REAL_TARGET_TOKENS"
        ... )
        >>>
        >>> # Memory-efficient configuration for large vocabulary
        >>> config = LossConfig(
        ...     chunk_vocab_size=8192,
        ...     compute_dtype="bf16"
        ... )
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
        """Return a detailed string representation of the configuration.

        Returns:
            str: Multi-line string showing all configuration fields and values.
        """
        cls_name = self.__class__.__name__
        field_lines = [f"    {f.name}: {getattr(self, f.name)!r}".replace("\n", "\n    ") for f in fields(self)]
        return f"{cls_name}(\n" + "\n".join(field_lines) + "\n)"

    __str__ = __repr__
    __hash__ = hash_fn


@auto_pytree
class LossMetrics:
    """Container for loss metrics and auxiliary training information.

    This class aggregates various metrics computed during loss calculation,
    providing a unified interface for accessing loss values, regularization
    terms, and diagnostic information useful for monitoring training.

    Attributes:
        loss: The primary computed loss value. This is the value that should
            be used for backpropagation.
        z_loss: The computed z-loss regularization term. Included in the total
            loss but tracked separately for monitoring.
        weight_sum: Sum of weights used in loss calculation. Useful for
            verifying normalization and debugging.
        accuracy: Computed accuracy as fraction of correct predictions,
            weighted by the loss weights if applicable.
        learning_rate: Learning rate used for the current step. Populated
            during training for logging purposes.
        max_grad_norm: Maximum gradient norm observed across all parameters.
            Useful for detecting exploding gradients.
        mean_grad_norm: Mean gradient norm across all parameters.
        grad_norms: PyTree containing gradient norms for each parameter.
            Useful for detailed gradient analysis.
        chosen_rewards: Rewards for chosen sequences in preference-based
            training (e.g., DPO, RLHF).
        rejected_rewards: Rewards for rejected sequences in preference-based
            training.
        other_metrics: Dictionary for storing additional custom metrics
            specific to certain training scenarios.
        execution_time: Wall-clock time taken for the computation step
            in seconds.

    Example:
        >>> metrics = ForCausalLMLoss(logits, labels, config=config)
        >>> print(f"Loss: {metrics.loss:.4f}")
        >>> print(f"Accuracy: {metrics.accuracy:.2%}")
        >>> if metrics.z_loss is not None:
        ...     print(f"Z-Loss: {metrics.z_loss:.6f}")
    """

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
    """Memory-efficient blockwise sparse cross-entropy (delegates to ejkernel).

    Thin adapter over ejkernel's ``fused_cross_entropy`` with
    ``chunk_strategy="block"``: streams the vocab axis in ``block_size`` blocks
    via an online log-sum-exp whose per-block body is (by default)
    ``jax.checkpoint``-wrapped, so the backward recomputes each ``[N, block]``
    slab instead of storing it.

    The chunked cross-entropy math now lives in ejkernel (one home, reusable);
    this preserves EasyDeL's historical signature and SUM reduction so existing
    callers and tests are unaffected.

    Args:
        logits: ``[B, T, V]`` or ``[N, V]`` logits.
        targets: ``[B, T]`` or ``[N]`` token ids (``ignore_index`` masked out).
        weights: Optional per-token weights matching ``targets``.
        ignore_index: Ignored-target sentinel.
        label_smoothing: ``alpha in [0, 1)`` (dense one-hot parity).
        z_loss: Coefficient for ``z_loss * logsumexp(logits) ** 2``.
        block_size: Vocab block size (must be > 0).
        dtype: Compute dtype (``None`` uses the input dtype).
        checkpoint: When ``True`` (default) recompute each block in the backward
            (lowest peak memory); ``False`` keeps block residuals live (faster).

    Returns:
        ``(total_loss, total_z_loss, weight_sum, accuracy)`` - loss is the
        weighted SUM (divide by ``weight_sum`` for the mean); ``accuracy`` is the
        weight-weighted fraction of correct argmax predictions.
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
    """Compute sigmoid cross-entropy loss for multi-label classification.

    This function computes the binary cross-entropy loss using sigmoid activation,
    suitable for multi-label classification where each class is independent and
    not mutually exclusive. Each output is treated as a separate binary
    classification problem.

    The loss is computed as: -labels * log(sigmoid(logits)) - (1-labels) * log(1-sigmoid(logits))

    This is numerically stable and avoids computing the sigmoid explicitly.

    Args:
        logits: Model logits with arbitrary shape. Each element is treated as
            an independent binary classification.
        labels: Target labels with same shape as logits. Values should be in
            [0, 1] for binary labels, or soft labels for label smoothing.
        weights: Optional weights with same shape as logits. If provided,
            the loss for each position is multiplied by the corresponding weight.
        label_smoothing: Label smoothing factor in [0, 1). When > 0, labels are
            smoothed toward 0.5: labels * (1 - eps) + 0.5 * eps.
        axis: Axis or axes along which to compute the mean. If None, computes
            the mean over all elements.

    Returns:
        Scalar or array containing the mean loss. Shape depends on axis parameter.

    Example:
        >>> # Multi-label classification with 5 classes
        >>> logits = jnp.randn(32, 5)
        >>> labels = jnp.array([[1, 0, 1, 0, 1], ...])  # Multi-hot encoding
        >>> loss = sigmoid_cross_entropy_with_logits(logits, labels)
    """
    if label_smoothing > 0.0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing

    log_p = jax.nn.log_sigmoid(logits)
    log_not_p = jax.nn.log_sigmoid(-logits)
    loss = -labels * log_p - (1.0 - labels) * log_not_p

    if weights is not None:
        loss *= weights

    if axis is None:
        return jnp.mean(loss)
    else:
        return jnp.mean(loss, axis=axis)


def cross_entropy_loss_and_accuracy(
    source,
    target,
    valid=None,
    compute_dtype: jnp.dtype = jnp.float32,
):
    """Compute cross-entropy loss and accuracy with optional masking.

    This is a simple and efficient implementation for computing both loss and
    accuracy in a single pass through the data. Unlike other functions in this
    module, it uses a straightforward approach without label smoothing or z-loss,
    making it suitable for simple use cases or validation.

    Args:
        source: Model logits with shape [..., num_classes].
        target: Integer labels with shape [...].
        valid: Optional boolean mask with shape [...] indicating valid positions.
            If None, all positions are considered valid.
        compute_dtype: Data type for computation.

    Returns:
        Tuple of (loss, accuracy) as scalar values. Loss is the mean negative
        log-likelihood over valid positions. Accuracy is the fraction of valid
        positions where the predicted class matches the target.

    Example:
        >>> logits = jnp.randn(8, 128, 32000)
        >>> targets = jnp.randint(0, 32000, (8, 128))
        >>> mask = targets != -100  # Mask padding
        >>> loss, acc = cross_entropy_loss_and_accuracy(logits, targets, valid=mask)
    """
    source = source.astype(compute_dtype)
    if valid is None:
        valid = jnp.ones_like(target, dtype=compute_dtype)
    else:
        valid = valid.astype(compute_dtype)

    lse = jax.scipy.special.logsumexp(source, axis=-1)
    # Ignored positions carry out-of-range labels (e.g. -100); JAX's default gather fills those
    # with NaN, and NaN * 0 would poison the loss and its gradient. Gather a safe index instead.
    safe_target = jnp.where((target >= 0) & (target < source.shape[-1]), target, 0)
    logit_y = jnp.take_along_axis(source, safe_target[..., None], axis=-1)[..., 0]
    nll = jnp.where(valid > 0, lse - logit_y, 0.0) * valid
    weight_sum = jnp.maximum(jnp.sum(valid), 1e-8)
    loss = jnp.sum(nll) / weight_sum

    preds = jnp.argmax(source, axis=-1)
    correct = (preds == target).astype(compute_dtype) * valid
    accuracy = jnp.sum(correct) / weight_sum
    return loss, accuracy


def convert_special_loss_normalizing_factor_to_enum(x: str) -> SLNF:
    """Convert a string to SpecialLossNormalizingFactor enum.

    This utility function converts string representations of loss normalizing
    factors to their corresponding enum values, enabling configuration from
    strings (e.g., from config files or command line arguments).

    Args:
        x: String representation of the enum value. Case-insensitive. Valid
            values are: "NUM_REAL_TARGET_TOKENS", "NUM_TOTAL_TARGET_TOKENS",
            "AVERAGE_PER_SEQUENCE", "NO_WEIGHT_NUM_REAL_TARGET_TOKENS".

    Returns:
        The corresponding SpecialLossNormalizingFactor enum value.

    Raises:
        ValueError: If the string does not match any valid enum value.

    Example:
        >>> factor = convert_special_loss_normalizing_factor_to_enum("NUM_REAL_TARGET_TOKENS")
        >>> factor == SpecialLossNormalizingFactor.NUM_REAL_TARGET_TOKENS
        True
    """
    x = x.upper()
    if x == "NUM_REAL_TARGET_TOKENS":
        return SLNF.NUM_REAL_TARGET_TOKENS
    if x == "NUM_TOTAL_TARGET_TOKENS":
        return SLNF.NUM_TOTAL_TARGET_TOKENS
    if x == "AVERAGE_PER_SEQUENCE":
        return SLNF.AVERAGE_PER_SEQUENCE
    if x == "NO_WEIGHT_NUM_REAL_TARGET_TOKENS":
        return SLNF.NO_WEIGHT_NUM_REAL_TARGET_TOKENS
    raise ValueError(f'Could not convert string "{x}" to SpecialLossNormalizingFactor')


@jax.vmap
def _sum_weights_per_segment(
    positions: Array,
    segment_ids: Array,
    weights: Array,
) -> Array:
    """Sum weights per segment for packed sequence normalization.

    This function is used for handling packed sequences where multiple sequences
    are concatenated together. It computes the sum of weights for each segment
    to enable per-sequence normalization when using AVERAGE_PER_SEQUENCE
    loss normalization.

    The function operates by:
    1. Identifying segment boundaries from position resets
    2. Computing cumulative weights within each segment
    3. Propagating the final cumulative weight back to all positions

    Args:
        positions: Position indices within each segment with shape (seq_len,).
            A value of 0 indicates the start of a new segment.
        segment_ids: Segment identifiers with shape (seq_len,). Non-zero values
            indicate valid positions; zero indicates padding.
        weights: Weights to sum per segment with shape (seq_len,).

    Returns:
        Array with shape (seq_len,) containing the total weight for the segment
        that each position belongs to. This can be used to normalize each
        position's contribution by its segment's total weight.

    Note:
        This function is vmapped over the batch dimension, so it operates on
        individual sequences.
    """

    def _repeat_last_nonnegative(xs, reverse=False):
        """Propagate the last non-zero value through zeros in the array.

        This helper function replaces zeros with the most recent non-zero value,
        either scanning forward (default) or backward (reverse=True).

        Args:
            xs: Input array with shape (seq_len,).
            reverse: If True, scan from right to left.

        Returns:
            Array with zeros replaced by propagated non-zero values.
        """

        def fn(prev, x):
            """Scan step that propagates the previous non-zero value forward.

            Args:
                prev: Carry value from the previous scan step.
                x: Current element of the scanned array.

            Returns:
                Tuple of (new_carry, output) where zeros in ``x`` are
                replaced by ``prev``.
            """
            y = jnp.where(x == 0, prev, x)
            return y, y

        return jax.lax.scan(fn, jnp.zeros_like(xs[0]), xs, reverse=reverse)[1]

    start_positions = positions == 0
    final_positions = jnp.concatenate([start_positions[1:], jnp.ones(1)])
    final_positions *= segment_ids != 0
    final_cumulative_weights = final_positions * jnp.cumsum(weights)
    final_total_weights = jnp.concatenate(
        [
            final_cumulative_weights[0:1],
            jnp.diff(_repeat_last_nonnegative(final_cumulative_weights)),
        ]
    )
    normalizer = _repeat_last_nonnegative(final_total_weights, reverse=True)
    return normalizer


def get_factor_and_weight(
    loss_normalizing_factor: FACTOR_TYPE,
    batch: collections.abc.Mapping[str, Array],
    compute_dtype: jnp.dtype = jnp.float32,
) -> tuple[float | Array | None, Array | None]:
    """Get loss normalizing factor and weights from batch data.

    This function resolves dynamic loss normalization factors based on batch
    properties. It handles both constant factors and special enum-based factors
    that depend on the actual batch content (e.g., number of non-padding tokens).

    Args:
        loss_normalizing_factor: The normalization strategy to use. Can be:
            - None: Return (None, existing weights or None)
            - A float/int constant: Return (constant, existing weights)
            - A string or SLNF enum: Compute dynamic factor from batch
        batch: Dictionary containing batch data. Expected keys:
            - "decoder_target_tokens": Target tokens for computing masks
            - "decoder_loss_weights" (optional): Pre-computed loss weights
            - "decoder_segment_ids" (optional): Segment IDs for packed sequences
            - "decoder_positions" (optional): Position indices for packed sequences
        compute_dtype: Data type for computed weights.

    Returns:
        Tuple of (normalizing_factor, loss_weights):
            - normalizing_factor: Float value to divide the loss by, or None.
            - loss_weights: Array of per-token weights, or None.

    Raises:
        ValueError: If an unsupported loss_normalizing_factor value is provided.

    Example:
        >>> batch = {
        ...     "decoder_target_tokens": jnp.array([[1, 2, 0, 0], [1, 2, 3, 0]]),
        ...     "decoder_loss_weights": jnp.array([[1, 1, 0, 0], [1, 1, 1, 0]]),
        ... }
        >>> factor, weights = get_factor_and_weight("NUM_REAL_TARGET_TOKENS", batch)
        >>> # factor is the sum of non-zero weights
    """
    loss_weights = batch.get("decoder_loss_weights", None)
    if loss_normalizing_factor is None or not isinstance(loss_normalizing_factor, (str, SLNF)):
        return loss_normalizing_factor, loss_weights

    if isinstance(loss_normalizing_factor, str):
        loss_normalizing_factor = convert_special_loss_normalizing_factor_to_enum(loss_normalizing_factor)

    if loss_weights is None:
        loss_weights = jnp.asarray(batch["decoder_target_tokens"] > 0, compute_dtype)

    output_normalizing_factor = None
    if loss_normalizing_factor == SLNF.NUM_REAL_TARGET_TOKENS:
        output_normalizing_factor = jnp.sum(loss_weights)
    elif loss_normalizing_factor == SLNF.NUM_TOTAL_TARGET_TOKENS:
        # Static element count; ``jnp.prod`` rejects the shape tuple on current JAX.
        output_normalizing_factor = jnp.asarray(jnp.asarray(batch["decoder_target_tokens"]).size, jnp.float32)
    elif loss_normalizing_factor == SLNF.AVERAGE_PER_SEQUENCE:
        if "decoder_segment_ids" in batch:
            norm_vec = _sum_weights_per_segment(
                batch["decoder_positions"],
                batch["decoder_segment_ids"],
                loss_weights,
            )
        else:
            norm_vec = jnp.sum(loss_weights, axis=-1, keepdims=True)
        loss_weights = jnp.nan_to_num(loss_weights / norm_vec, nan=0, posinf=0, neginf=0)
        output_normalizing_factor = jnp.sum(loss_weights)
    else:
        raise ValueError(f"Unsupported value of loss_normalizing_factor: {loss_normalizing_factor}")

    return output_normalizing_factor, loss_weights


def _segment_sum(data: Array, segment_ids: Array, num_segments: int) -> Array:
    """Accumulate ``data`` into ``num_segments`` bins without materializing one-hot tensors."""
    ops = getattr(jax, "ops", None)
    segment_sum_fn = getattr(ops, "segment_sum", None)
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
    """Compute auxiliary load balancing loss for Mixture-of-Experts models.

    This function implements the load balancing loss from the Switch Transformer
    paper (https://arxiv.org/abs/2101.03961), equations (4)-(6). The loss
    penalizes unbalanced routing between experts, encouraging the model to
    utilize all experts equally.

    The loss is computed as:
        loss = num_experts * sum_i(f_i * P_i)

    where:
        - f_i is the fraction of tokens routed to expert i
        - P_i is the fraction of router probability assigned to expert i

    This loss is minimized when routing is perfectly balanced (f_i = P_i = 1/num_experts).
    Counts and probabilities are accumulated per layer in ``O(num_experts)`` via
    :func:`jax.ops.segment_sum` without concatenating across layers or
    materializing ``[L * N, top_k, num_experts]`` one-hot tensors.

    Args:
        gate_logits: Router logits from the MoE layers. Can be:
            - A tuple/list of arrays, one per layer, each with shape
              [batch_size * sequence_length, num_experts]
            - A single stacked array with shape
              [num_layers * batch_size * sequence_length, num_experts]
            - None, in which case 0 is returned
        num_experts: Total number of experts in the MoE layer. Required if
            gate_logits is not None.
        top_k: Number of experts selected per token. This affects how the
            expert mask is computed.
        attention_mask: Optional attention mask with shape [batch_size, sequence_length].
            If provided, masked positions are excluded from the loss computation.
        compute_dtype: Data type for intermediate computations.

    Returns:
        The auxiliary load balancing loss as a scalar JAX array, or 0 if
        gate_logits is None.

    Raises:
        ValueError: If num_experts is None when gate_logits is provided, or if
            attention_mask has invalid shape.
        TypeError: If gate_logits is not a valid type.

    Example:
        >>> # Single layer gate logits
        >>> gate_logits = jnp.randn(32 * 128, 8)  # batch*seq, num_experts
        >>> loss = auxiliary_load_balancing_loss_func(gate_logits, num_experts=8, top_k=2)
        >>>
        >>> # Multiple layers
        >>> gate_logits = [jnp.randn(32 * 128, 8) for _ in range(24)]
        >>> loss = auxiliary_load_balancing_loss_func(gate_logits, num_experts=8, top_k=2)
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
        mask_counts = None
        mask_probs = None
        layer_denom = None

    # Softmax can round distinct logits to equal probabilities, even in fp32.
    # Select from the original logits so expert assignments retain their ordering.
    # The TPU token-sharded k=1 lowering can return zero indices for every token.
    # Request two candidates then retain the first to avoid that lowering while
    # preserving native top-k ordering (including low-index ties) and sharding.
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
            flat_weights,
            flat_selected,
            num_experts,
        )

    safe_denom = jnp.where(total_denom == 0, 1.0, total_denom)
    tokens_per_expert = tokens_per_expert_numerator / safe_denom.astype(compute_dtype)
    router_prob_per_expert = router_prob_numerator / safe_denom
    per_expert_loss_terms = tokens_per_expert * router_prob_per_expert
    overall_loss = jnp.sum(per_expert_loss_terms)
    final_loss = overall_loss * num_experts

    return jnp.asarray(final_loss, dtype=jnp.float32)


def _ejkernel_cross_entropy(
    source: Array,
    target: Array,
    weights: Array,
    config: "LossConfig",
    compute_dtype: jnp.dtype,
    platform: str,
    *,
    reduction: str = "sum",
    z_loss: float | None = None,
    paxis: PartitionAxis | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Sparse cross-entropy via the ejkernel fused-loss kernel.

    The single cross-entropy backend for :func:`fixed_cross_entropy`. The fused kernel streams
    the softmax over the vocabulary in tiles (no ``[..., V]`` one-hot / log-softmax
    materialization), exploits a per-block sparse early-exit for fully-masked (zero-weight)
    rows, and provides an analytic gradient matching the native ``softmax - target`` VJP. It
    runs in ``compute_dtype`` (the input dtype by default - no forced fp32; only the per-row
    log-sum-exp accumulates in fp32, which never materializes a ``[..., V]`` fp32 tensor). The
    per-token ``weights`` carry the loss/attention mask, so masked (padding / prompt) rows get
    zero loss and gradient and trigger the kernel's sparse skip.

    ``platform="auto"`` lets ejkernel pick the backend (XLA on TPU/CPU, TileLang/CUTE on
    NVIDIA GPU); it is never hard-pinned here.

    Returns ``(total_loss, total_z_loss, weight_sum, accuracy)``. With ``reduction="sum"`` the
    losses are token sums (the caller divides by the normalizing factor); ``"mean"``/``"none"``
    mirror the PyTorch-style reduction. ``z_loss`` (``z_loss * logsumexp(logits) ** 2``) is
    folded into ``total_loss`` and returned separately; ``accuracy`` is the weight-weighted
    fraction of correct argmax predictions.
    """
    # ``ignore_index`` tokens must never contribute to the loss or its normalizer. The fused CE kernel does
    # not zero ignored rows internally -- it relies on ``weights`` -- and the dense vs vocab-parallel cores
    # produce *different* garbage for a ``weight != 0`` ignored row (dense gathers ``logit[clip(-100)->0]``;
    # vp gathers ``0`` since the clipped target is on no shard). Enforce zero weight on ignored rows here so
    # both paths agree and match standard CE semantics. Idempotent for the common ``mask = labels != -100``
    # case; only changes a caller that passes a raw ``attention_mask`` that is 1 over ``-100`` (prompt-masked
    # / assistant-only SFT), where it correctly drops the prompt tokens from the loss + normalizer.
    weights = weights * (target != config.ignore_index).astype(weights.dtype)
    ce_mesh = None
    ce_in_specs = None
    ce_out_specs = None
    _orig_leading = source.shape[:-1]
    _pad_leading: list[int] | None = None
    if paxis is not None:
        ce_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
        _eff_z_loss = config.z_loss if z_loss is None else z_loss

        # Vocab-parallel CE only engages with a real (>1) ``tp`` axis -- at ``tp == 1`` there is no vocab
        # dimension to shard, so it is a pure-overhead no-op. The vocab-parallel core also does not support
        # ``label_smoothing``/``z_loss``; those fall back to the dense (full-vocab) path here -- the
        # non-chunked CE is only used for small vocabularies, so the full softmax is cheap regardless.
        def _axis_prod(entry):
            names = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
            prod = 1
            for nm in names:
                if nm in ce_mesh.shape:
                    prod *= int(ce_mesh.shape[nm])
            return prod

        _use_tp_ce = (
            ce_mesh is not None
            and "tp" in ce_mesh.axis_names
            and int(ce_mesh.shape["tp"]) > 1
            and (config.label_smoothing or 0.0) == 0.0
            and (_eff_z_loss or 0.0) == 0.0
            and config.chunk_block_size is None
            and config.chunk_vocab_size is None
        )
        _use_gpu_batch_ce = (
            not _use_tp_ce
            and ce_mesh is not None
            and getattr(ce_mesh, "size", 1) > 1
            and platform != "xla"
            and jax.default_backend() == "gpu"
            and config.chunk_block_size is None
            and config.chunk_vocab_size is None
        )
        if _use_tp_ce:
            _pm = spx.PartitionManager(paxis=paxis)
            _logit_spec = _pm.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN)
            _token_spec = _pm.resolve([BATCH, LENGTH], MODE_TRAIN)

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
        elif _use_gpu_batch_ce:
            _pm = spx.PartitionManager(paxis=paxis)
            _token_spec = (
                _pm.resolve([BATCH, LENGTH], MODE_TRAIN)
                if source.ndim == 3
                else _pm.resolve([BATCH], MODE_TRAIN)
                if source.ndim == 2
                else None
            )
            _vocab_spec = (
                _pm.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN)
                if source.ndim == 3
                else _pm.resolve([BATCH, VOCAB], MODE_TRAIN)
                if source.ndim == 2
                else None
            )
            _vocab_div = _axis_prod(_vocab_spec[-1]) if (_vocab_spec is not None and len(_vocab_spec) > 0) else 1
            if _token_spec is not None and _vocab_div <= 1 and target.ndim == len(_token_spec):
                _lead_divs = [max(_axis_prod(_token_spec[i]), 1) for i in range(len(_token_spec))]
                if any(d > 1 for d in _lead_divs) and all(
                    int(_orig_leading[i]) % _lead_divs[i] == 0 for i in range(len(_token_spec))
                ):
                    _logit_spec = PartitionSpec(*_token_spec, None)
                    ce_in_specs = (_logit_spec, _token_spec, _token_spec)
                    ce_out_specs = _token_spec if reduction == "none" else PartitionSpec()
                else:
                    ce_mesh = None
            else:
                ce_mesh = None
        else:
            ce_mesh = None

    # Explicit chunking takes precedence over automatic vocab-parallel dispatch. Flatten token axes for
    # the block kernel, then restore per-token output shapes for reduction="none".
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
        # Chunk kernels return z_loss as a sum even for mean reduction. Request
        # sums explicitly and normalize both outputs below for one stable contract.
        reduction="sum" if chunk_kwargs and reduction == "mean" else reduction,
        platform=(None if platform == "auto" else platform),
        mesh=ce_mesh,
        in_specs=ce_in_specs,
        out_specs=ce_out_specs,
    )
    total_loss = out.loss.astype(compute_dtype)
    if _pad_leading is not None and reduction == "none":
        # Drop the masked padding rows so the per-token loss matches the caller's [*leading] shape.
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
        # Vocab-parallel: the kernel cannot return accuracy from inside shard_map (it comes back ``None``,
        # which would surface as a misleading 0.0 on TP dashboards). Recompute it from a cross-shard argmax
        # over the vocab axis -- a cheap [B, S] collective that never materializes [B, S, V]. Weight by the
        # same ``weights`` the kernel saw (already zeroed on ignore_index + padded rows) so the metric matches
        # the dense kernel's ``sum(correct * loss_weights) / sum(loss_weights)`` exactly.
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
    """Compute cross-entropy loss with comprehensive configuration options.

    This is the main entry point for cross-entropy loss computation in EasyDeL.
    It supports multiple computation strategies (chunked, blockwise, standard),
    various normalization modes, and additional regularization terms.

    The function automatically selects the appropriate computation strategy
    based on the LossConfig settings, optimizing for memory efficiency when
    chunking is enabled.

    Args:
        source: Model logits with shape (batch_size, num_classes) or
            (batch_size * seq_len, num_classes) or (batch_size, seq_len, num_classes).
        target: Target labels with shape matching source's leading dimensions.
            Must be integer indices for sparse cross-entropy.
        attention_mask: Optional boolean mask indicating valid positions. If None,
            positions where target != ignore_index are considered valid.
        config: LossConfig object specifying loss computation parameters. If None,
            uses default configuration.
        num_items_in_batch: Optional number of items for batch-level normalization.
            If provided, divides the final loss by this value.
        batch: Optional batch dictionary for dynamic loss normalization. Used when
            loss_normalizing_factor is a SpecialLossNormalizingFactor.
        **kwargs: Additional keyword arguments (unused, for API compatibility).

    Returns:
        LossMetrics object containing:
            - loss: The computed loss value
            - z_loss: Z-loss regularization term (if z_loss > 0 in config)
            - weight_sum: Sum of loss weights
            - accuracy: Prediction accuracy

    Raises:
        ValueError: If source or target is None.

    Example:
        >>> config = LossConfig(
        ...     label_smoothing=0.1,
        ...     z_loss=1e-4,
        ...     loss_normalizing_factor="NUM_REAL_TARGET_TOKENS"
        ... )
        >>> metrics = fixed_cross_entropy(logits, targets, config=config)
        >>> print(f"Loss: {metrics.loss}, Accuracy: {metrics.accuracy}")
    """
    if config is None:
        config = LossConfig()
    if source is None or target is None:
        raise ValueError("Logits and labels cannot be None")
    compute_dtype = (
        jnp.float32
        if config.compute_dtype == "fp32"
        else (jnp.bfloat16 if config.compute_dtype == "bf16" else source.dtype)
    )
    mask = attention_mask if attention_mask is not None else (target != config.ignore_index)
    # ignore_index tokens must never contribute to the loss OR its normalizer. AND the loss mask with label
    # validity so completion-only SFT (labels = -100 on prompt, attention_mask = 1 there) drops the prompt
    # tokens from both the numerator and the NUM_REAL_TARGET_TOKENS normalizer -- standard CE semantics.
    # Idempotent when the mask already excludes them (attention_mask=None / full-sequence / completion mask).
    mask = mask * (target != config.ignore_index).astype(mask.dtype)
    loss_factor = config.loss_normalizing_factor
    # String factors (config files / CLI) must select the same branch as the enum; without this,
    # "NO_WEIGHT_NUM_REAL_TARGET_TOKENS" skipped its branch and crashed in get_factor_and_weight.
    if isinstance(loss_factor, str):
        loss_factor = convert_special_loss_normalizing_factor_to_enum(loss_factor)

    default_ce_platform = config.cross_entropy_platform or ("auto" if jax.default_backend() == "gpu" else "xla")

    if config.reduction is not None:
        # PyTorch-style reduction through the fused ejkernel kernel (honors z_loss and
        # label_smoothing via config; runs in compute_dtype).
        loss, total_z_loss, _ej_weight_sum, _ej_accuracy = _ejkernel_cross_entropy(
            source,
            target,
            mask.astype(compute_dtype),
            config,
            compute_dtype,
            default_ce_platform,
            reduction=config.reduction,
            paxis=paxis,
        )
        w = mask.astype(compute_dtype)
        # per-element weights for "none", else the floored weight sum
        norm = w if config.reduction == "none" else jnp.maximum(jnp.sum(w), 1e-8)
        weight_sum = norm
        preds = jnp.argmax(source, axis=-1)
        correct = (preds == target).astype(compute_dtype) * w
        # Accuracy is always the weighted fraction over ALL valid tokens; with reduction="none" ``norm``
        # is per-token, so dividing by it gave values > 1 (r12 S10-1).
        accuracy = jnp.sum(correct) / jnp.maximum(jnp.sum(w), 1e-8)

    elif (
        loss_factor == SLNF.NO_WEIGHT_NUM_REAL_TARGET_TOKENS
        or loss_factor == SLNF.NO_WEIGHT_NUM_REAL_TARGET_TOKENS.value
    ):
        # Unit weights (the validity mask) through the same fused kernel as every other mode, so
        # ``label_smoothing`` / ``z_loss`` / chunking apply identically regardless of the normalizer. The kernel
        # returns token SUMs; dividing by the number of real target tokens gives the unweighted mean.
        total_loss, total_z_loss, weight_sum, accuracy = _ejkernel_cross_entropy(
            source,
            target,
            mask.astype(compute_dtype),
            config,
            compute_dtype,
            default_ce_platform,
            paxis=paxis,
        )
        denom = jnp.maximum(weight_sum, 1e-8)
        total_loss = total_loss / denom
        total_z_loss = total_z_loss / denom
        if num_items_in_batch is not None:
            # As in the other normalization modes, batch-level normalization is
            # applied after the real-token mean, not instead of it.
            extra_denom = jnp.where(num_items_in_batch == 0, 1, num_items_in_batch)
        elif config.divide_weight_sum:
            extra_denom = denom
        else:
            extra_denom = 1
        loss = total_loss / extra_denom

    else:
        # Resolve dynamic normalizers from exactly the same effective weights
        # used by the kernel, without mutating the caller's batch. In particular
        # ignored targets and invisible tokens cannot inflate the denominator.
        effective_batch = dict(batch or {})
        caller_weights = effective_batch.get("decoder_loss_weights")
        effective_weights = mask.astype(compute_dtype)
        if caller_weights is not None:
            effective_weights = effective_weights * jnp.asarray(caller_weights, dtype=compute_dtype)
        effective_batch["decoder_target_tokens"] = target
        effective_batch["decoder_loss_weights"] = effective_weights

        loss_normalizing_factor, loss_weights = get_factor_and_weight(config.loss_normalizing_factor, effective_batch)

        # All sparse-target cross-entropy runs on the ejkernel fused kernel: it streams the
        # vocab softmax in tiles (no [..., V] one-hot / log-softmax materialization), exploits a
        # per-block sparse early-exit on masked (zero-weight) rows, and provides an analytic
        # gradient matching the native softmax-minus-target VJP. It runs in compute_dtype (the
        # input dtype by default - no forced fp32). This subsumes the former dense and
        # vocab-/token-/block-chunked CE paths; ``chunk_block_size`` / ``chunk_vocab_size`` select the
        # kernel's streamed-vocab mode (see ``_ejkernel_cross_entropy``) and ``chunk_token_size`` still
        # sizes the distinct LM-head chunking. The kernel returns a SUM-reduced loss, so divide by the
        # normalizing factor here.
        total_loss, total_z_loss, weight_sum, accuracy = _ejkernel_cross_entropy(
            source, target, loss_weights, config, compute_dtype, default_ce_platform, paxis=paxis
        )
        if loss_normalizing_factor is not None:
            # NUM_REAL_TARGET_TOKENS is zero when every target is ignored.
            safe_factor = jnp.where(loss_normalizing_factor == 0, 1, loss_normalizing_factor)
            total_loss = total_loss / safe_factor
            total_z_loss = total_z_loss / safe_factor

        if num_items_in_batch is not None:
            # A fully ignored batch carries a zero item count; keep its loss and gradient finite.
            loss = total_loss / jnp.where(num_items_in_batch == 0, 1, num_items_in_batch)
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
        if logit_cap_fn is not None:
            logits = logit_cap_fn(logits)
        return logits

    probe_arg: tp.Any = (
        hidden_states
        if isinstance(hidden_states, (jax.Array, jax.core.Tracer, jax.ShapeDtypeStruct))
        else jax.ShapeDtypeStruct(hidden_states.shape, base_dtype)
    )
    try:
        out_struct = jax.eval_shape(_probe, probe_arg)
    except Exception:
        return base_dtype
    return jnp.dtype(out_struct.dtype)


def resolve_causal_lm_chunk_token_size(
    hidden_states: jax.Array,
    vocab_size: int,
    config: LossConfig | None = None,
    *,
    lm_head_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
    logit_cap_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
) -> int:
    """Choose an optimal token-dimension chunk size for chunked LM-head loss.

    When computing causal-LM loss without materializing the full
    ``[B, T, V]`` logits tensor, the token dimension is split into chunks
    of this size. Each chunk independently projects hidden states through
    the LM head and computes cross-entropy, keeping peak memory bounded
    to roughly ``B * chunk * V * dtype_bytes``.

    The heuristic targets a ~16 GiB temporary logits buffer, rounds down
    to a power of two, and clamps to ``[1, 4096]`` without exceeding
    the computed budget. If
    ``config.chunk_token_size`` is already set, that value is used
    directly (clamped to the actual sequence length).

    Args:
        hidden_states: Model hidden states with shape ``[B, T, H]``.
        vocab_size: Vocabulary size (V).
        config: Optional ``LossConfig``. If its ``chunk_token_size`` field
            is set, that value takes priority.
        lm_head_fn: Optional LM-head projection callable probed via
            ``jax.eval_shape`` when ``config.compute_dtype`` is ``None`` so
            fp32-logit / softcapped heads are budgeted at 4 bytes/logit.
        logit_cap_fn: Optional logit post-processing callable composed after
            ``lm_head_fn`` when probing the output dtype.

    Returns:
        Token chunk size as a positive integer, never exceeding ``T``.
    """
    if config is not None and config.chunk_token_size is not None:
        return max(1, min(int(config.chunk_token_size), int(hidden_states.shape[1])))

    batch_size = max(1, int(hidden_states.shape[0]))
    seq_len = max(1, int(hidden_states.shape[1]))
    vocab_size = max(1, int(vocab_size))

    # The outer chunked LM-head path materializes [B, chunk, V] logits before
    # fixed_cross_entropy consumes them, so the chunk must not exceed the target
    # memory budget. Use the widest dtype implied by the hidden states, the
    # requested loss compute dtype, and (when compute_dtype is None) the actual
    # LM-head output dtype to avoid 2x oversize chunks on fp32-logit heads.
    if config is not None and config.compute_dtype == "fp32":
        projection_dtype = jnp.float32
    elif config is not None and config.compute_dtype == "bf16":
        projection_dtype = jnp.bfloat16
    else:
        projection_dtype = _infer_lm_head_output_dtype(
            hidden_states,
            lm_head_fn=lm_head_fn,
            logit_cap_fn=logit_cap_fn,
        )
    dtype_bytes = max(1, jnp.dtype(hidden_states.dtype).itemsize, jnp.dtype(projection_dtype).itemsize)
    target_bytes = 16 * 1024 * 1024 * 1024
    raw_chunk = max(1, target_bytes // max(1, batch_size * vocab_size * dtype_bytes))
    chunk = 1 << max(0, raw_chunk.bit_length() - 1)
    chunk = min(4096, chunk)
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
    paxis: PartitionAxis | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute causal-LM cross-entropy by projecting hidden states through the
    LM head in token-dimension chunks, avoiding the full ``[B, T, V]`` logit
    materialization.

    This is a thin training-loop wrapper: after token shifting, loss-weight
    resolution, and computing the global normalizing factor, it delegates the
    chunked projection + cross-entropy (and its memory-bounded, checkpointed
    backward) to ejkernel's fused linear cross-entropy (FLCE). The LM head is
    projected in ``chunk_size`` token chunks so the full ``[B, T, V]`` logits
    are never materialized - only ``[B, chunk, V]`` at a time - and the backward
    recomputes each chunk's logits instead of storing them. Any ``logit_cap_fn``
    is folded into the projection callable handed to ejkernel.

    Args:
        hidden_states: Model hidden states, shape ``[B, T, H]``.
        labels: Target token IDs, shape ``[B, T]``.
        lm_head_fn: Callable that maps ``[B, chunk, H] -> [B, chunk, V]``
            (the model's LM-head projection). Must be trace-safe to call inside
            ``jax.checkpoint`` (no ``nn.remat`` at call time).
        vocab_size: Vocabulary size, used for automatic chunk sizing.
        attention_mask: Optional ``[B, T]`` mask (1 = valid, 0 = padding).
        config: ``LossConfig`` controlling shifting, smoothing, z-loss,
            normalizing factor, etc. Defaults to ``LossConfig()``.
        num_items_in_batch: If set, the total loss is divided by this value
            after the global normalizing factor is applied.
        batch: Full training batch mapping. ``decoder_loss_weights`` and
            ``decoder_target_tokens`` are extracted if present.
        logit_cap_fn: Optional callable applied to logits before loss
            (e.g. ``tanh`` capping for Gemma-2 style models).
        token_chunk_size: Explicit chunk size. If ``None``, chosen
            automatically via ``resolve_causal_lm_chunk_token_size``.
        checkpoint: When ``True`` (default) each token chunk is rematerialized
            in the backward (the memory-bounded FLCE behaviour); ``False`` keeps
            each chunk's ``[B, chunk, V]`` logits live for the backward - faster
            but defeats the point of chunking unless the residuals fit in memory.
        **kwargs: Accepted for API compatibility; ignored.

    Returns:
        ``LossMetrics`` with aggregated ``loss``, ``z_loss``,
        ``weight_sum``, and ``accuracy`` across all chunks.

    Raises:
        ValueError: If ``hidden_states`` or ``labels`` is ``None``, or if
            their shapes are not ``[B, T, H]`` and ``[B, T]`` respectively.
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

    shift_attn_m = attention_mask
    if config.shift_tokens:
        shift_hidden_states = hidden_states[:, :-1, :]
        shift_labels = labels[:, 1:]
        if attention_mask is not None:
            shift_attn_m = attention_mask[:, 1:]
    else:
        shift_hidden_states = hidden_states
        shift_labels = labels

    if shift_hidden_states.shape[1] == 0:
        zero = jnp.array(0.0, dtype=shift_hidden_states.dtype)
        return LossMetrics(loss=zero, z_loss=zero, weight_sum=zero, accuracy=zero)

    if logit_cap_fn is None:
        projection_fn = lm_head_fn
    else:

        def projection_fn(chunk_hidden_states):
            return logit_cap_fn(lm_head_fn(chunk_hidden_states))

    if config.compute_dtype == "fp32":
        compute_dtype = jnp.float32
    elif config.compute_dtype == "bf16":
        compute_dtype = jnp.bfloat16
    else:
        # Preserve the LM head's native output dtype (e.g. fp32 softcapped or
        # fp32-head models) instead of silently downcasting to bf16 hidden dtype.
        compute_dtype = _infer_lm_head_output_dtype(shift_hidden_states, lm_head_fn=projection_fn)
    global_loss_batch = dict(batch or {})
    if "decoder_target_tokens" not in global_loss_batch:
        global_loss_batch["decoder_target_tokens"] = shift_labels
    else:
        global_loss_batch["decoder_target_tokens"] = jnp.asarray(global_loss_batch["decoder_target_tokens"])
    # Per-token loss weights and the normalizing factor stay fp32 regardless of ``compute_dtype``: a
    # bf16 token-count sum rounds (65535 -> 65536) and the FLCE kernel accumulates in fp32 anyway.
    # Only the [B, chunk, V] logits math runs in ``compute_dtype``.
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
    else:
        if shift_attn_m is not None:
            global_loss_batch["decoder_loss_weights"] = shift_attn_m.astype(jnp.float32)
        else:
            global_loss_batch["decoder_loss_weights"] = (shift_labels != config.ignore_index).astype(jnp.float32)

    # ignore_index tokens must never contribute to the loss or its normalizer; AND the weights with label
    # validity so a raw ``attention_mask`` that is 1 over ``-100`` (completion-only SFT) drops those tokens
    # from both. Idempotent when the weights already exclude them (explicit completion mask / attn=None).
    global_loss_batch["decoder_loss_weights"] = global_loss_batch["decoder_loss_weights"] * (
        shift_labels != config.ignore_index
    ).astype(jnp.float32)

    global_loss_factor, _ = get_factor_and_weight(
        config.loss_normalizing_factor,
        global_loss_batch,
        compute_dtype=jnp.float32,
    )
    # Clamp against the auto-resolver's budget even when the user provides
    # an explicit chunk size - a manually-specified 4096 with a 248k vocab
    # produces ~30 GB logit tensors that OOM during backward recomputation.
    safe_chunk = resolve_causal_lm_chunk_token_size(
        hidden_states=shift_hidden_states,
        vocab_size=vocab_size,
        config=config,
        lm_head_fn=projection_fn,
    )
    chunk_size = safe_chunk if not token_chunk_size else min(int(token_chunk_size), safe_chunk)

    # The chunked projection + per-chunk cross-entropy (and its memory-bounded,
    # checkpointed backward) now live in ejkernel's fused linear cross-entropy
    # (FLCE). EasyDeL keeps the training-loop orchestration here - token
    # shifting, loss weighting, and the global normalizing factor - and hands
    # the math to ejkernel: the LM head is projected in `chunk_size` token
    # chunks so the full [B, T, V] logits are never materialized, and the
    # backward recomputes each chunk's logits instead of storing them. Any
    # logit cap is folded into the projection callable. Inner vocab/block CE
    # chunking is intentionally not applied - it cannot shrink the dominant
    # [B, chunk, V] allocation and only adds a redundant loop.
    loss_weights = jnp.asarray(global_loss_batch["decoder_loss_weights"], jnp.float32)

    default_ce_platform = config.cross_entropy_platform or ("auto" if jax.default_backend() == "gpu" else None)

    flce_mesh = None
    flce_in_specs = None
    if paxis is not None and default_ce_platform != "xla" and jax.default_backend() == "gpu":
        ce_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
        if ce_mesh is not None and getattr(ce_mesh, "size", 1) > 1:
            _raw_mesh = getattr(ce_mesh, "jax_mesh", ce_mesh)

            def _flce_axis_prod(entry):
                names = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
                prod = 1
                for nm in names:
                    if nm in _raw_mesh.shape:
                        prod *= int(_raw_mesh.shape[nm])
                return prod

            _pm = spx.PartitionManager(paxis=paxis)
            _token_spec = _pm.resolve([BATCH, LENGTH], MODE_TRAIN)
            _vocab_spec = _pm.resolve([BATCH, LENGTH, VOCAB], MODE_TRAIN)
            _vocab_div = _flce_axis_prod(_vocab_spec[-1]) if len(_vocab_spec) > 0 else 1
            if _vocab_div <= 1 and len(_token_spec) == 2:
                _b_div = max(_flce_axis_prod(_token_spec[0]), 1)
                _s_div = max(_flce_axis_prod(_token_spec[1]), 1)
                if (
                    (_b_div > 1 or _s_div > 1)
                    and int(shift_hidden_states.shape[0]) % _b_div == 0
                    and int(chunk_size) % _s_div == 0
                ):
                    flce_mesh = _raw_mesh
                    flce_in_specs = (PartitionSpec(*_token_spec, None), _token_spec, _token_spec)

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
        platform=default_ce_platform,
        sparse_skip=config.sparse_loss,
        mesh=flce_mesh,
        in_specs=flce_in_specs,
    )
    total_loss = flce_out.loss
    total_z_loss = flce_out.z_loss
    weight_sum = flce_out.weight_sum
    accuracy = flce_out.accuracy

    if global_loss_factor is not None:
        # A fully masked batch has zero valid tokens; keep its zero loss and gradient finite.
        safe_factor = jnp.where(global_loss_factor == 0, 1, global_loss_factor)
        total_loss = total_loss / safe_factor
        total_z_loss = total_z_loss / safe_factor

    if num_items_in_batch is not None:
        # A fully ignored batch carries a zero item count; keep its loss and gradient finite.
        total_loss = total_loss / jnp.where(num_items_in_batch == 0, 1, num_items_in_batch)

    return LossMetrics(loss=total_loss, z_loss=total_z_loss, weight_sum=weight_sum, accuracy=accuracy)


def _should_chunk_causal_lm_loss(
    *,
    module: tp.Any,
    labels: jax.Array | None,
    loss_config: LossConfig | None,
    token_chunk_size: int | None = None,
) -> bool:
    """Decide whether the chunked LM-head loss path should be activated.

    Returns ``True`` when all of the following hold:

    * ``labels`` is not ``None`` and has at least 2 dimensions.
    * The module supports the chunked protocol (has ``compute_lm_logits``
      and an ``apply_lm_head`` parameter in ``forward``).
    * The loss config does not use features incompatible with the chunked
      path (custom ``reduction``, ``divide_weight_sum``, or per-sequence
      normalizing factors).
    * Either an explicit ``token_chunk_size`` / ``config.chunk_token_size``
      is set, *or* the projected logit tensor would exceed 2^28 elements
      (~1 GiB in fp32), making the unchunked path memory-prohibitive.

    Args:
        module: The EasyDeL model instance.
        labels: Target token IDs, or ``None``.
        loss_config: Loss configuration, or ``None`` for defaults.
        token_chunk_size: Explicit chunk size override, if any.

    Returns:
        ``True`` if the chunked path should be used.
    """
    if labels is None:
        return False
    if not _supports_chunked_causal_lm_forward(module):
        return False

    config = loss_config or LossConfig()
    if config.reduction is not None or config.divide_weight_sum:
        return False

    loss_factor = config.loss_normalizing_factor
    if hasattr(loss_factor, "name"):
        loss_factor = loss_factor.name
    if isinstance(loss_factor, str):
        loss_factor = loss_factor.upper()
    if loss_factor in {"NO_WEIGHT_NUM_REAL_TARGET_TOKENS", "AVERAGE_PER_SEQUENCE"}:
        return False

    if labels.ndim < 2:
        return False

    model_chunk_size = module.config.lmhead_chunksize
    explicit_chunk = token_chunk_size is not None or config.chunk_token_size is not None or model_chunk_size is not None

    effective_seq_len = max(1, int(labels.shape[1]) - (1 if config.shift_tokens else 0))
    projected_logit_elements = int(labels.shape[0]) * effective_seq_len * _resolve_module_vocab_size(module)
    return explicit_chunk or projected_logit_elements >= (1 << 28)


def _supports_chunked_causal_lm_forward(module: tp.Any) -> bool:
    """Check whether *module* exposes the API needed for chunked LM-head loss.

    The chunked path requires two things from the model:

    1. A ``compute_lm_logits`` method that projects hidden states to vocab
       logits (used as the per-chunk LM-head callable).
    2. An ``apply_lm_head`` parameter in ``forward`` so the forward pass
       can be told to skip the built-in LM-head projection.

    Args:
        module: The model instance to inspect.

    Returns:
        ``True`` if both requirements are satisfied.
    """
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
    # Wrapper subclasses (e.g. VLM MTP heads) may delegate via `def forward(self, *args, **kwargs):`
    # to a base class `forward` that declares `apply_lm_head`.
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
    """Planning-aware loss strategy for causal language modelling.

    This strategy has two operating modes chosen automatically in
    ``plan_forward``:

    **Dense mode** (default fallback) - the model runs its full forward
    pass including the LM-head projection. Loss is computed by the
    existing ``ForCausalLMLoss`` function on the materialised logits.

    **Chunked mode** - when the projected logit tensor would be very
    large (or the user explicitly sets ``chunk_token_size``), the plan
    tells the model to skip the LM-head (``apply_lm_head=False``).
    ``compute`` then calls ``causal_lm_loss_chunked_lm_head`` which
    projects hidden states through the LM head in small token-dimension
    chunks, keeping peak memory bounded.

    The strategy name is set to ``"ForCausalLMLoss"`` so that
    ``resolve_loss_strategy`` can match it by name.
    """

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
        """Decide whether to request the chunked (headless) forward path.

        If ``_should_chunk_causal_lm_loss`` returns ``True``, the plan
        sets ``apply_lm_head=False`` so that the model returns raw hidden
        states instead of logits. Otherwise an empty plan is returned and
        the model runs normally.
        """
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
        """Compute causal-LM loss, dispatching to dense or chunked path.

        If the forward plan left ``apply_lm_head`` as ``True`` (or
        absent), this delegates to the existing ``ForCausalLMLoss``
        function which expects pre-computed logits in *outputs*.

        Otherwise it extracts ``last_hidden_state`` from *outputs*,
        optionally runs ``module.prepare_lm_head_inputs``, and calls
        ``causal_lm_loss_chunked_lm_head`` to project + compute loss in
        token chunks.

        Raises:
            TypeError: If the chunked path was selected but the model did
                not return ``last_hidden_state``.
        """
        effective_paxis = paxis
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if forward_plan.forward_kwargs.get("apply_lm_head", True):
            return ForCausalLMLoss(
                labels=labels,
                config=loss_config,
                paxis=effective_paxis,
                **loss_kwargs,
                **outputs,
                **batch,
            )
        if last_hidden_state is None:
            raise TypeError(
                f"{type(module).__name__} opted into chunked causal-LM loss but did not return "
                "`last_hidden_state` when `apply_lm_head=False`."
            )

        chunked_loss_kwargs = dict(loss_kwargs)
        if "num_items_in_batch" not in chunked_loss_kwargs and "num_items_in_batch" in batch:
            chunked_loss_kwargs["num_items_in_batch"] = batch["num_items_in_batch"]
        if "token_chunk_size" not in chunked_loss_kwargs or chunked_loss_kwargs["token_chunk_size"] is None:
            model_chunk_size = module.config.lmhead_chunksize
            if model_chunk_size is not None:
                chunked_loss_kwargs["token_chunk_size"] = model_chunk_size

        lm_head_inputs = (
            module.prepare_lm_head_inputs(last_hidden_state)
            if hasattr(module, "prepare_lm_head_inputs")
            else last_hidden_state
        )

        # Use the trace-safe projection bypass.  module.compute_lm_logits
        # goes through lm_head.forward which carries nn.remat - calling it
        # from inside fori_loop / jax.checkpoint triggers TraceContextError.
        _lm_head_fn = module.make_lm_head_fn() if hasattr(module, "make_lm_head_fn") else module.compute_lm_logits

        return causal_lm_loss_chunked_lm_head(
            hidden_states=lm_head_inputs,
            labels=labels,
            lm_head_fn=_lm_head_fn,
            vocab_size=_resolve_module_vocab_size(module),
            attention_mask=batch.get("attention_mask"),
            config=loss_config,
            batch=batch,
            paxis=effective_paxis,
            **chunked_loss_kwargs,
        )


def resolve_loss_strategy(loss_fn: tp.Callable[..., LossMetrics]) -> BaseLossStrategy:
    """Wrap a loss callable in the appropriate ``BaseLossStrategy``.

    If *loss_fn* is the standard ``ForCausalLMLoss`` (including common
    ``functools.wraps`` wrappers), returns a ``CausalLMLossStrategy``
    that can optionally skip the dense LM-head projection for memory
    savings. For all other callables, returns a
    ``FunctionalLossStrategy`` that simply delegates ``compute`` to the
    original function.

    Args:
        loss_fn: Any callable that produces ``LossMetrics``.

    Returns:
        A ``BaseLossStrategy`` instance wrapping *loss_fn*.
    """
    if isinstance(loss_fn, BaseLossStrategy):
        return loss_fn
    try:
        unwrapped_loss_fn = inspect.unwrap(loss_fn)
    except (AttributeError, TypeError, ValueError):
        unwrapped_loss_fn = loss_fn
    if unwrapped_loss_fn is ForCausalLMLoss:
        return CausalLMLossStrategy()
    return FunctionalLossStrategy(loss_fn)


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
    """Compute loss for causal language modeling (next-token prediction).

    This function implements the standard causal language modeling loss where
    the model predicts the next token at each position. It handles the necessary
    shifting of logits and labels so that position i predicts token i+1.

    The function supports distributed training through optional sharding
    constraints on the logits and labels.

    Args:
        logits: Model output logits with shape (batch_size, seq_len, vocab_size).
        labels: Target token IDs with shape (batch_size, seq_len). Positions with
            value equal to ignore_index (default -100) are not included in loss.
        attention_mask: Optional mask with shape (batch_size, seq_len) indicating
            valid positions (1) vs padding (0).
        config: LossConfig specifying loss parameters. If None, uses defaults.
            Note: config.shift_tokens controls whether to shift logits/labels
            (default True for causal LM).
        paxis: Optional PartitionAxis for distributed training. If provided,
            applies sharding constraints to logits and labels.
        num_items_in_batch: Optional batch-level normalization factor.
        batch: Optional batch dictionary for dynamic normalization.
        **kwargs: Additional arguments passed to fixed_cross_entropy.

    Returns:
        LossMetrics containing loss, z_loss, weight_sum, and accuracy.

    Raises:
        ValueError: If logits or labels is None.

    Example:
        >>> # Standard causal LM loss
        >>> logits = model(input_ids)  # (batch, seq_len, vocab_size)
        >>> labels = input_ids.copy()
        >>> labels = labels.at[:, :-1].set(input_ids[:, 1:])
        >>> metrics = ForCausalLMLoss(logits, labels)
        >>>
        >>> # With custom config
        >>> config = LossConfig(label_smoothing=0.1, z_loss=1e-4)
        >>> metrics = ForCausalLMLoss(logits, labels, config=config)
    """
    if logits is None or labels is None:
        raise ValueError("Logits and labels cannot be None")
    # Callers legitimately hand in NumPy labels (collators build them on the
    # host). The fused cross-entropy kernels are jaxtyping-checked against
    # ``Int[Array, ...]``, which rejects ``np.ndarray`` outright, so normalise
    # here rather than letting the kernel raise several frames down.
    labels = jnp.asarray(labels)
    if paxis is not None:
        logits = with_sharding_constraint(
            logits,
            PartitionSpec(
                paxis.batch_axis,
                paxis.sequence_axis,
                paxis.hidden_state_axis,
            ),
        )
        labels = with_sharding_constraint(
            labels,
            PartitionSpec(
                paxis.batch_axis,
                paxis.sequence_axis,
            ),
        )
    shift_attn_m = attention_mask
    if config is None:
        config = LossConfig()
    assert logits is not None and labels is not None
    if config.shift_tokens:
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        if attention_mask is not None:
            shift_attn_m = attention_mask[:, 1:]
    else:
        shift_logits = logits
        shift_labels = labels

        if attention_mask is not None:
            shift_attn_m = attention_mask

    loss = fixed_cross_entropy(
        source=shift_logits,
        target=shift_labels,
        attention_mask=shift_attn_m,
        config=config,
        num_items_in_batch=num_items_in_batch,
        batch=batch,
        paxis=paxis,
        **kwargs,
    )
    return loss


def ForSequenceClassificationLoss(
    logits: jax.Array | None,
    labels: jax.Array | None,
    attention_mask: jax.Array | None = None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute loss for sequence classification tasks.

    This function supports three types of sequence classification:
    - Regression: Mean squared error for continuous targets
    - Single-label classification: Cross-entropy for mutually exclusive classes
    - Multi-label classification: Sigmoid cross-entropy for independent labels

    The problem type is automatically inferred from num_labels and label dtype
    if not explicitly specified in the config.

    Args:
        logits: Model output logits with shape:
            - (batch_size, num_labels) for classification
            - (batch_size, 1) or (batch_size,) for regression
        labels: Target values with shape:
            - (batch_size,) integer labels for single-label classification
            - (batch_size, num_labels) multi-hot for multi-label classification
            - (batch_size,) or (batch_size, 1) floats for regression
        attention_mask: Optional mask. Note: For sequence classification, this
            is typically not used as the loss is per-sequence, not per-token.
        config: LossConfig with required num_labels field. problem_type is
            inferred if not set.
        paxis: Optional PartitionAxis for distributed training.
        batch: Optional batch dictionary for dynamic normalization.
        **kwargs: Additional arguments passed to fixed_cross_entropy.

    Returns:
        LossMetrics containing the computed loss. For regression and multi-label
        classification, only loss is populated. For single-label classification,
        includes accuracy and other metrics.

    Raises:
        ValueError: If logits or labels is None, num_labels is not set, or
            problem_type is invalid.

    Example:
        >>> # Single-label classification
        >>> config = LossConfig(num_labels=3)
        >>> logits = jnp.randn(8, 3)
        >>> labels = jnp.array([0, 1, 2, 0, 1, 2, 0, 1])
        >>> metrics = ForSequenceClassificationLoss(logits, labels, config=config)
        >>>
        >>> # Multi-label classification
        >>> config = LossConfig(num_labels=5, problem_type="multi_label_classification")
        >>> logits = jnp.randn(8, 5)
        >>> labels = jnp.array([[1, 0, 1, 0, 0], ...])  # Multi-hot
        >>> metrics = ForSequenceClassificationLoss(logits, labels, config=config)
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
    problem_type = config.problem_type
    if problem_type is None and config.classification_problem_type is not None:
        problem_type = config.classification_problem_type
    if problem_type is None:
        if num_labels == 1:
            problem_type = "regression"
        elif num_labels > 1 and (labels.dtype == jnp.int32 or labels.dtype == jnp.int64):
            problem_type = "single_label_classification"
        else:
            problem_type = "multi_label_classification"

    if problem_type == "regression":
        loss = jnp.mean((logits.squeeze() - labels.squeeze()) ** 2)
    elif problem_type == "single_label_classification":
        # `attention_mask` is typically token-level (batch, seq_len) for encoder models.
        # Sequence classification loss is computed per-sequence, so masking should not be applied here.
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
    elif problem_type == "multi_label_classification":
        loss = jnp.mean(
            sigmoid_cross_entropy_with_logits(
                logits=logits,
                labels=labels,
                label_smoothing=config.label_smoothing,
            )
        )
    else:
        raise ValueError(f"Invalid problem_type: {problem_type}")
    return LossMetrics(loss=loss)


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
    """Compute loss for extractive question answering (SQuAD-style).

    This function implements the standard extractive QA loss where the model
    predicts the start and end positions of the answer span within the context.
    The total loss is the average of the start and end position cross-entropy losses.

    Positions that exceed the sequence length are clipped and treated as the
    ignore index, handling cases where the answer is not in the context.

    Args:
        start_logits: Logits for start position prediction with shape
            (batch_size, seq_len).
        end_logits: Logits for end position prediction with shape
            (batch_size, seq_len).
        start_positions: Ground truth start positions with shape (batch_size,).
            Values should be in [0, seq_len) or a special value for "no answer".
        end_positions: Ground truth end positions with shape (batch_size,).
        config: LossConfig specifying loss parameters. The ignore_index is
            automatically set to seq_len for out-of-range positions.
        paxis: Optional PartitionAxis for distributed training.
        batch: Optional batch dictionary for dynamic normalization.
        **kwargs: Additional arguments passed to fixed_cross_entropy.

    Returns:
        LossMetrics containing averaged loss, z_loss, weight_sum, and accuracy
        from both start and end position predictions.

    Raises:
        ValueError: If any required input is None.

    Example:
        >>> # Batch of 4 samples, sequence length 384
        >>> start_logits = jnp.randn(4, 384)
        >>> end_logits = jnp.randn(4, 384)
        >>> start_positions = jnp.array([10, 50, 100, 200])
        >>> end_positions = jnp.array([15, 55, 110, 210])
        >>> metrics = ForQuestionAnsweringLoss(
        ...     start_logits, end_logits, start_positions, end_positions
        ... )
    """
    if start_logits is None or end_logits is None or start_positions is None or end_positions is None:
        raise ValueError("Logits and labels cannot be None")

    ignored_index = start_logits.shape[1]
    start_positions = jnp.clip(start_positions, 0, ignored_index)
    end_positions = jnp.clip(end_positions, 0, ignored_index)

    cfg = dataclasses.replace(config or LossConfig(), ignore_index=ignored_index)

    start_loss = fixed_cross_entropy(source=start_logits, target=start_positions, config=cfg, batch=batch, **kwargs)
    end_loss = fixed_cross_entropy(source=end_logits, target=end_positions, config=cfg, batch=batch, **kwargs)
    loss = (start_loss.loss + end_loss.loss) / 2
    accuracy = (start_loss.accuracy + end_loss.accuracy) / 2
    z_loss = (start_loss.z_loss + end_loss.z_loss) / 2
    weight_sum = (start_loss.weight_sum + end_loss.weight_sum) / 2
    return LossMetrics(
        loss=loss,
        accuracy=accuracy,
        z_loss=z_loss,
        weight_sum=weight_sum,
    )


def ForTokenClassification(
    logits: jax.Array | None,
    labels: jax.Array | None,
    config: LossConfig | None = None,
    paxis: PartitionAxis | None = None,
    batch: collections.abc.Mapping[str, Array] | None = None,
    **kwargs: tp.Any,
) -> LossMetrics:
    """Compute loss for token classification tasks.

    This function implements loss computation for token-level classification
    tasks such as Named Entity Recognition (NER), Part-of-Speech (POS) tagging,
    or any task where each token receives an independent label.

    Unlike sequence classification, the loss is computed for each token position
    independently, with support for masking special tokens (e.g., [CLS], [SEP],
    padding) via the ignore_index mechanism.

    Args:
        logits: Model output logits with shape (batch_size, seq_len, num_labels).
        labels: Target labels with shape (batch_size, seq_len). Positions with
            value equal to ignore_index are not included in the loss.
        config: LossConfig specifying loss parameters including num_labels and
            ignore_index.
        paxis: Optional PartitionAxis for distributed training.
        batch: Optional batch dictionary for dynamic normalization.
        **kwargs: Additional arguments passed to fixed_cross_entropy.

    Returns:
        LossMetrics containing loss, z_loss, weight_sum, and accuracy.

    Raises:
        ValueError: If logits or labels is None.

    Example:
        >>> # NER with BIO tagging (9 labels: O, B-PER, I-PER, B-LOC, etc.)
        >>> config = LossConfig(num_labels=9, ignore_index=-100)
        >>> logits = jnp.randn(8, 128, 9)  # batch, seq_len, num_labels
        >>> labels = jnp.randint(-100, 9, (8, 128))  # -100 for special tokens
        >>> metrics = ForTokenClassification(logits, labels, config=config)
    """
    if logits is None or labels is None:
        raise ValueError("Logits and labels cannot be None")

    loss = fixed_cross_entropy(
        source=logits,
        target=labels,
        config=config,
        batch=batch,
        **kwargs,
    )
    return loss


# Mapping from task name suffix to loss function for automatic selection.
LOSS_MAPPING = {
    "ForCausalLM": ForCausalLMLoss,
    "ForQuestionAnswering": ForQuestionAnsweringLoss,
    "ForSequenceClassification": ForSequenceClassificationLoss,
    "ForTokenClassification": ForTokenClassification,
}
