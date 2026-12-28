# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Shared top-k expert selection for MoE routers.

The families listed in :func:`moe_group_topk_select` route through this one implementation, installed as a
:attr:`MoeFusedHooks.select_hook`.

The pipeline, in order:

1. Turn router logits into scores (``sigmoid``, ``softmax``, or pass through
   already-scored logits).
2. Add the selection bias, if any (per expert, or per token and expert).
   **The bias steers selection only** - the returned weights are gathered from
   the *unbiased* scores. This is what makes the routing auxiliary-loss-free:
   the bias moves load between experts without perturbing the values that
   reach the combine.
3. Optionally restrict the candidates to the ``topk_group`` best expert groups,
   where a group scores as the sum of its top-``group_topk_k`` members (or as
   its single best member). Experts outside the kept groups rank below every
   eligible expert and carry zero weight, so a ``k`` above the kept groups'
   capacity yields zero-weight slots.
4. Take a flat top-``k`` over the survivors, gather the unbiased scores, and
   optionally renormalise and rescale them.

Every knob exists because some family needed it; none is speculative. See
:func:`moe_group_topk_select` for which family uses which setting.
"""

from __future__ import annotations

import functools
import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax.common_types import Replicated

from easydel.infra.sharding import inference_mode_forces_decode, sharding_for_layout

_GPU_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)

ScoreFn = tp.Literal["sigmoid", "softmax", "none"]
GroupScore = tp.Literal["topk_sum", "max"]

__all__ = (
    "TopKRouter",
    "fp32_router_logits",
    "make_group_topk_select_hook",
    "make_sigmoid_bias_select_hook",
    "moe_group_topk_select",
    "normalize_selected_weights",
    "normalize_topk_weights",
)


def fp32_router_logits(
    hidden_states: Array,
    weight: Array,
    hidden_size: int,
    *,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "tokens experts"]:
    """Router projection in float32, flattened to ``[tokens, experts]`` and tagged ``moe_router_logits``.

    The GLM routers keep this matmul in fp32 whatever the activation dtype: the gap between selected and rejected
    experts can fall below bfloat16 resolution near initialisation. Default matmul precision.

    Args:
        hidden_states: Token activations whose last axis is ``hidden_size``.
        weight: Router weight ``[hidden_size, num_experts]`` (any dtype).
        hidden_size: Model width used to flatten ``hidden_states``.
        precision: Optional JAX matmul precision hint. Defaults to ``None``.

    Returns:
        fp32 logits ``[tokens, num_experts]``.
    """
    logits = jnp.matmul(hidden_states.astype(jnp.float32), weight.astype(jnp.float32), precision=precision)
    return checkpoint_name(
        logits.reshape(-1, weight.shape[-1]),
        "moe_router_logits",
    )


class TopKRouter(spx.Module):
    """Standalone MoE top-k router projection with optional selection-bias buffer.

    Intentionally a standalone :class:`spectrax.Module` (NOT a
    :class:`ParallelLinear` subclass and exposing no ``to_quantized`` hook) so
    post-training quantization passes never quantize MoE router weights.

    Parameters preserve the standard HuggingFace / EasyDeL router layout:

    - ``weight``: ``(hidden_size, num_experts)`` projection matrix, replicated.
    - ``e_score_correction_bias`` (allocated only when
      ``use_score_correction_bias=True``): ``float32`` ``(num_experts,)``
      zero-initialized load-balancing bias, replicated.

    Attributes:
        hidden_size (int): Input feature dimension.
        num_experts (int): Number of routed experts.
        dtype (jnp.dtype): Declared activation compute dtype metadata.
        param_dtype (jnp.dtype): Storage dtype for ``weight``.
        precision (jax.lax.PrecisionLike): JAX matmul precision hint.
        compute_dtype (jnp.dtype | None): Precision for the router matmul when
            ``input_cast_mode="compute_dtype"`` (default ``jnp.float32``), or
            preferred accumulation/output dtype when
            ``input_cast_mode="weight_to_input"``.
        input_cast_mode (Literal["compute_dtype", "to_weight", "weight_to_input"]):
            Operand casting contract prior to the matmul.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        compute_dtype: jnp.dtype | None = jnp.float32,
        input_cast_mode: tp.Literal["compute_dtype", "to_weight", "weight_to_input"] = "compute_dtype",
        use_score_correction_bias: bool = True,
        init_method: str = "normal",
        init_kwargs: dict[str, tp.Any] | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        """Initialize the MoE top-k router projection.

        Args:
            hidden_size: Width of input token activations.
            num_experts: Number of routed experts.
            dtype: Activation compute dtype metadata. Defaults to ``jnp.bfloat16``.
            param_dtype: Storage dtype for ``weight``. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            compute_dtype: Dtype in which ``hidden_states @ weight`` executes when
                ``input_cast_mode == "compute_dtype"`` (defaults to ``jnp.float32``),
                or ``preferred_element_type`` when ``input_cast_mode == "weight_to_input"``.
                Pass ``None`` (or ``input_cast_mode="to_weight"``) to run in
                ``weight.dtype``.
            input_cast_mode: ``"compute_dtype"`` (default) casts both operands to
                ``compute_dtype``; ``"to_weight"`` casts ``hidden_states`` to
                ``weight.dtype`` without forcing float32; ``"weight_to_input"``
                rounds ``weight`` to ``hidden_states.dtype`` and accumulates into
                ``compute_dtype`` (matching HF ``ErgoTopkRouter``).
            use_score_correction_bias: When ``True`` (default), allocates a float32
                zero-initialized ``e_score_correction_bias`` parameter of shape
                ``(num_experts,)``. When ``False``, the attribute is omitted.
            init_method: ``ArrayParam`` initializer name for ``weight`` (e.g.
                ``"normal"`` or ``"kaiming_uniform"``). Defaults to ``"normal"``.
            init_kwargs: Optional keyword arguments for ``init_method`` (e.g.
                ``{"stddev": config.initializer_range}``).
            rngs: SpecTrax random number generators. Creates seed-0 default if None.

        Raises:
            ValueError: If ``input_cast_mode`` is not one of ``"compute_dtype"``,
                ``"to_weight"``, or ``"weight_to_input"``.
        """
        if input_cast_mode not in ("compute_dtype", "to_weight", "weight_to_input"):
            raise ValueError(
                f"Invalid input_cast_mode={input_cast_mode!r}; "
                "expected 'compute_dtype', 'to_weight', or 'weight_to_input'."
            )
        from easydel.infra.utils import ArrayParam

        if rngs is None:
            rngs = spx.Rngs(0)
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.compute_dtype = compute_dtype
        self.input_cast_mode: tp.Literal["compute_dtype", "to_weight", "weight_to_input"] = input_cast_mode
        self.use_score_correction_bias = bool(use_score_correction_bias)

        self.weight = ArrayParam.bound(
            shape=(self.hidden_size, self.num_experts),
            dtype=param_dtype,
            init_method=init_method,
            init_kwargs=dict(init_kwargs) if init_kwargs is not None else {},
            key=rngs.param,
            sharding=sharding_for_layout(Replicated),
        )
        if self.use_score_correction_bias:
            self.e_score_correction_bias = ArrayParam.bound(
                shape=(self.num_experts,),
                dtype=jnp.float32,
                init_method="zeros",
                key=rngs.param,
                sharding=sharding_for_layout(Replicated),
            )

    def project_logits(self, hidden_states: Float[Array, "... hidden_dim"]) -> Array:
        """Project token activations to per-expert router logits while preserving leading batch/sequence axes.

        Keeping leading ``(batch, seq_len)`` axes intact through the matmul prevents GSPMD from
        all-gathering sequence-sharded activations across ``sp`` prior to the router projection.
        """
        weight = self.weight.value
        if self.input_cast_mode == "weight_to_input":
            eff_precision = (
                jax.lax.Precision.HIGHEST
                if (
                    self.compute_dtype is not None
                    and jnp.dtype(hidden_states.dtype) == jnp.float32
                    and self.precision is None
                )
                else self.precision
            )
            logits = jnp.matmul(
                hidden_states,
                weight.astype(hidden_states.dtype),
                precision=eff_precision,
                preferred_element_type=self.compute_dtype,
            )
        elif self.input_cast_mode == "to_weight" or self.compute_dtype is None:
            logits = jnp.matmul(hidden_states.astype(weight.dtype), weight, precision=self.precision)
        else:
            logits = jnp.matmul(
                hidden_states.astype(self.compute_dtype),
                weight.astype(self.compute_dtype),
                precision=self.precision,
            )
        return checkpoint_name(logits, "moe_router_logits")

    def forward(
        self,
        hidden_states: Float[Array, "... hidden_dim"],
        *,
        flatten: bool = True,
    ) -> Array:
        """Project token activations to per-expert router logits.

        Args:
            hidden_states: Token activations whose trailing axis is ``hidden_size``.
            flatten: When ``True`` (default), flatten leading axes to
                ``(num_tokens, num_experts)``. Pass ``False`` to preserve
                leading ``(batch, seq_len)`` axes for sequence-sharded MoE
                routing.

        Returns:
            Router logits tagged ``"moe_router_logits"`` of shape
            ``(num_tokens, num_experts)`` when ``flatten=True`` or
            ``(*hidden_states.shape[:-1], num_experts)`` when ``flatten=False``.
        """
        logits = self.project_logits(hidden_states)
        return logits.reshape(-1, self.num_experts) if flatten else logits


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _normalize(weights: Array, eps: float) -> Array:
    """Row-normalize ``weights``; an all-zero row keeps the constant denominator ``1``."""
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.where(mass == 0, 1.0, mass + eps)


@_normalize.defjvp
def _normalize_jvp(eps: float, primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    """Differentiate the quotient through its normalized output instead of ``denominator ** -2``.

    The division rule forms ``denominator ** -2``, which overflows float32 for a selected mass below about ``1e-19``
    (saturated sigmoid scores). This equivalent linear rule stays finite there; an all-zero row keeps its constant
    denominator, so its mass tangent is dropped.
    """
    (weights,), (weights_dot,) = primals, tangents
    mass = jnp.sum(weights, axis=-1, keepdims=True)
    denominator = jnp.where(mass == 0, 1.0, mass + eps)
    normalized = _normalize(weights, eps)
    mass_dot = jnp.where(mass == 0, 0.0, jnp.sum(weights_dot, axis=-1, keepdims=True))
    return normalized, (weights_dot - normalized * mass_dot) / denominator


def normalize_topk_weights(weights: Float[Array, "tokens k"], eps: float = 1e-20) -> Float[Array, "tokens k"]:
    """Divide each row of selected expert weights by its sum plus ``eps``; an all-zero row stays zero.

    The derivative is taken through the normalized output, which keeps it finite for a tiny selected mass, where
    differentiating the plain quotient overflows float32.

    Args:
        weights: Selected expert weights ``(num_tokens, k)``.
        eps: Added to each row sum. ``0.0`` divides by the bare sum.

    Returns:
        The normalized weights.
    """
    return _normalize(weights, float(eps))


def normalize_selected_weights(weights: Float[Array, "... k"], eps: float = 1e-8) -> Float[Array, "... k"]:
    """Normalize selected expert probabilities over the last axis with a floor denominator.

    Computes ``weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), eps)``.
    Shared by Qwen3-VL-MoE, Qwen4-Exp, and Qwen4-MoE ``refine_weights_hook`` paths
    (including top-1 routing).

    Args:
        weights: Selected expert probabilities with experts on the last axis.
        eps: Lower bound on the row sum to prevent division by zero. Defaults to ``1e-8``.

    Returns:
        Normalized probabilities with the same shape as ``weights``.
    """
    return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), eps)


def _take_topk(scores: Array, indices: Array) -> Array:
    """``jnp.take_along_axis(scores, indices, axis=-1)`` as a one-hot select-and-sum.

    Each output is one selected score plus exact zeros, so values match the gather. TPU lowers the
    ``[tokens, experts] -> [tokens, k]`` lookup as a batched gather, and its transpose as a scatter-add.
    The select-and-sum avoids both: the select fuses into the sum, and its transpose is a masked broadcast.

    Args:
        scores: ``(tokens, experts)`` scores.
        indices: ``(tokens, k)`` integer expert ids.

    Returns:
        ``(tokens, k)`` scores at ``indices``.
    """
    hit = indices[..., None] == jnp.arange(scores.shape[-1], dtype=indices.dtype)
    return jnp.sum(jnp.where(hit, scores[..., None, :], jnp.zeros((), scores.dtype)), axis=-1)


# Picks made one ``argmax`` at a time (see :func:`_topk_indices`); a larger ``k`` uses ``lax.top_k``.
_ARGMAX_TOPK_MAX_K = 8

# Inside eSurge's decode-layout programs (:func:`~easydel.infra.sharding.decode_mode_specs`) a small selection ranks
# every expert in one pass instead (:func:`_ranked_topk_indices`). That pass makes ``tokens * experts**2`` compares
# where the argmax picks make ``k`` dependent reductions over ``tokens * experts``. On one TPU v5p chip (k 2, 4 and 8;
# 64 to 512 experts; 16 to 128 tokens) it was the faster form in every case with
# ``tokens * experts**2 <= (k - 2) * 700_000`` (for example 9.67 against 15.54 us per selection at 32 tokens, 288 experts
# and k = 8); outside that bound it was slower, or at most 12% faster.
_RANKED_TOPK_COMPARES_PER_PICK = 700_000


def _ranked_topk_pays(num_tokens: int, num_experts: int, k: int) -> bool:
    """Whether one-pass ranking beats the argmax picks for this selection (see :data:`_RANKED_TOPK_COMPARES_PER_PICK`)."""
    return num_tokens * num_experts * num_experts <= (k - 2) * _RANKED_TOPK_COMPARES_PER_PICK


def _ranked_topk_indices(scores: Array, k: int) -> Int[Array, "tokens k"]:
    """The argmax picks of :func:`_topk_indices` in one pass: every expert's rank by pairwise comparison.

    An expert's rank counts the experts ahead of it (a higher key, or the same key and a lower index); the experts of
    ranks ``0 .. k - 1`` are read off in order. Keys are the argmax picks' (``-inf`` raised to the lowest finite
    value), so a row without NaN gets the same indices. NaN scores rank as ``+inf`` (ties to the lower index), so every
    row yields ``k`` distinct experts; on a row with NaN the indices can differ from the argmax picks'.

    Args:
        scores: ``(tokens, experts)`` floating-point selection scores.
        k: Entries kept per row.

    Returns:
        ``(tokens, k)`` int32 indices.
    """
    key = jnp.where(jnp.isnan(scores), jnp.inf, jnp.maximum(scores, jnp.finfo(scores.dtype).min))
    ids = jnp.arange(key.shape[-1], dtype=jnp.int32)
    other, mine = key[..., None, :], key[..., :, None]
    ahead = (other > mine) | ((other == mine) & (ids[None, :] < ids[:, None]))
    rank = jnp.sum(ahead, axis=-1, dtype=jnp.int32)
    hit = rank[..., None, :] == jnp.arange(k, dtype=jnp.int32)[:, None]
    return jnp.sum(jnp.where(hit, ids, 0), axis=-1, dtype=jnp.int32)


def _topk_indices(scores: Array, k: int) -> Int[Array, "tokens k"]:
    """Indices of the ``k`` largest scores per row, in descending order and the lower index first on ties.

    On TPU, ``jax.lax.top_k`` over an operand sharded along the token axis outside ``shard_map`` (an auxiliary loss,
    the unfused MoE path, a direct call) returns wrong indices with correct values at ``k == 1`` and at small ``k``
    on wide rows. ``argmax`` does not, so up to :data:`_ARGMAX_TOPK_MAX_K` entries are picked one ``argmax`` at a
    time, each pick removed before the next. ``-inf`` scores are first raised to the lowest finite value, so they rank
    after every finite score and before removed entries: slots past a row's finite entries take the excluded experts
    in index order, as ``top_k`` does. Inside eSurge's decode-layout scope a selection small enough
    (:func:`_ranked_topk_pays`) ranks every expert in one pass (:func:`_ranked_topk_indices`), with the same indices
    on rows without NaN; every other trace, training included, keeps the argmax picks.

    Args:
        scores: ``(tokens, experts)`` floating-point selection scores.
        k: Entries kept per row.

    Returns:
        ``(tokens, k)`` int32 indices.
    """
    if k > _ARGMAX_TOPK_MAX_K:
        return jax.lax.top_k(scores, k=k)[1]
    num_tokens = math.prod(int(d) for d in scores.shape[:-1])
    if inference_mode_forces_decode() and _ranked_topk_pays(num_tokens, int(scores.shape[-1]), k):
        return _ranked_topk_indices(scores, k)
    ids = jnp.arange(scores.shape[-1], dtype=jnp.int32)
    key = jnp.maximum(scores, jnp.finfo(scores.dtype).min)
    picks = []
    for _ in range(k):
        pick = jnp.argmax(key, axis=-1, keepdims=True).astype(jnp.int32)
        picks.append(pick)
        key = jnp.where(ids == pick, -jnp.inf, key)
    return jnp.concatenate(picks, axis=-1)


def _score(gate_logits: Array, score_fn: ScoreFn) -> Array:
    """Map raw router logits to per-expert scores in fp32."""
    logits = gate_logits.astype(jnp.float32)
    if score_fn == "sigmoid":
        return jax.nn.sigmoid(logits)
    if score_fn == "softmax":
        return jax.nn.softmax(logits, axis=-1)
    if score_fn == "none":
        return logits
    raise ValueError(f"unknown score_fn {score_fn!r}; expected 'sigmoid', 'softmax' or 'none'")


def _group_eligibility(
    scores_for_choice: Array,
    *,
    n_routed_experts: int,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: GroupScore,
) -> Bool[Array, "tokens experts"]:
    """Mark the experts inside each token's ``topk_group`` best groups.

    Args:
        scores_for_choice: Selection scores ``(num_tokens, n_routed_experts)``.
        n_routed_experts: Total routed experts; must divide by ``n_group``.
        n_group: Number of equal-sized expert groups.
        topk_group: Groups kept per token.
        group_topk_k: Members summed to score a group (``group_score='topk_sum'``).
        group_score: How a group is scored from its members.

    Returns:
        Boolean eligibility ``(num_tokens, n_routed_experts)``.
    """
    num_tokens = scores_for_choice.shape[0]
    group_size = n_routed_experts // n_group
    grouped = scores_for_choice.reshape(num_tokens, n_group, group_size)

    if group_score == "max":
        group_scores = jnp.max(grouped, axis=-1)
    elif group_score == "topk_sum":
        group_scores = jnp.sum(jax.lax.top_k(grouped, k=min(group_topk_k, group_size))[0], axis=-1)
    else:
        raise ValueError(f"unknown group_score {group_score!r}; expected 'topk_sum' or 'max'")

    # A stable sort keeps each group paired with its score on token-sharded operands, where ``top_k`` indices are
    # unreliable (see :func:`_topk_indices`); ties keep the lower group first, as ``top_k`` does.
    group_ids = jnp.broadcast_to(jnp.arange(n_group, dtype=jnp.int32), group_scores.shape)
    _, ranked = jax.lax.sort_key_val(-group_scores, group_ids, dimension=-1, is_stable=True)
    group_idx = ranked[:, : min(topk_group, n_group)]
    group_mask = jnp.sum(jax.nn.one_hot(group_idx, n_group, dtype=scores_for_choice.dtype), axis=1)
    return jnp.repeat(group_mask > 0, group_size, axis=1)


def _in_shard_map_context() -> bool:
    """Return whether execution is currently traced inside ``jax.shard_map``.

    Checks ``jax.sharding.get_abstract_mesh().manual_axes`` (which works under
    both ``jax.set_mesh`` and legacy ``with mesh:``, and avoids false positives
    when inside a mesh context outside ``shard_map``). Requires every non-trivial
    mesh axis to be manual so single-device TileLang FFI kernels never receive a
    still-sharded tracer under partial ``shard_map``.
    """
    try:
        mesh = jax.sharding.get_abstract_mesh()
        if mesh is not None and not mesh.empty and len(mesh.manual_axes) > 0:
            return all(ax in mesh.manual_axes or int(mesh.shape[ax]) <= 1 for ax in mesh.axis_names)
        return False
    except Exception:
        pass
    try:
        axis_env = jax.core.thread_local_state.trace_state.axis_env
        if getattr(axis_env, "names", None):
            return True
    except Exception:
        pass
    return False


def _is_multi_device_sharded(*arrays: Array | None) -> bool:
    """Return whether any array/tracer is placed across more than one device."""
    for arr in arrays:
        if arr is None:
            continue
        sharding = getattr(arr, "sharding", None)
        if sharding is None:
            sharding = getattr(getattr(arr, "aval", None), "sharding", None)
        if sharding is None:
            continue
        mesh = getattr(sharding, "mesh", None)
        mesh_size = getattr(mesh, "size", None)
        if mesh_size is not None:
            if int(mesh_size) > 1:
                return True
            continue
        num_devices = getattr(sharding, "num_devices", None)
        if num_devices is not None:
            if int(num_devices) > 1:
                return True
            continue
        try:
            device_set = getattr(sharding, "device_set", None)
        except ValueError:
            device_set = None
        if device_set is not None and len(device_set) > 1:
            return True
    return False


def _is_batch_or_jvp_tracer(*arrays: Array | None) -> bool:
    """Return whether any array is a ``jax.vmap`` ``BatchTracer`` or forward-mode ``JVPTracer``."""
    from jax._src.interpreters import ad, batching

    return any(isinstance(arr, (batching.BatchTracer, ad.JVPTracer)) for arr in arrays if arr is not None)


def _has_active_multi_device_mesh() -> bool:
    """Return True when an active Auto/Explicit mesh spans >1 device outside manual ``shard_map``."""
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and int(getattr(ambient, "size", 1)) > 1:
        return True
    stage_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    if stage_mesh is not None and int(getattr(stage_mesh, "size", 1)) > 1:
        return True
    return False


def _try_gpu_tilelang_group_topk_select(
    gate_logits: Array,
    e_score_correction_bias: Array | None,
    *,
    k: int,
    n_routed_experts: int,
    score_fn: ScoreFn,
    n_group: int,
    topk_group: int,
    group_topk_k: int,
    group_score: GroupScore,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float,
) -> tuple[Array, Array] | None:
    """Dispatch to the fused TileLang GPU router when shapes, dtypes, and sharding qualify."""
    from easydel.utils.helpers import check_bool_flag

    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if gate_logits.ndim != 2:
        return None
    tokens, experts = int(gate_logits.shape[0]), int(gate_logits.shape[1])
    k_int = int(k)
    n_group_int = int(n_group)
    if (
        experts != int(n_routed_experts)
        or score_fn not in ("sigmoid", "softmax", "none")
        or (n_group_int > 1 and group_score not in ("topk_sum", "max"))
        or int(topk_group) < 1
        or int(group_topk_k) < 1
        or jnp.dtype(gate_logits.dtype) not in _GPU_TILELANG_SUPPORTED_DTYPES
    ):
        return None
    if e_score_correction_bias is not None:
        if jnp.dtype(e_score_correction_bias.dtype) not in _GPU_TILELANG_SUPPORTED_DTYPES:
            return None
        if tuple(int(d) for d in e_score_correction_bias.shape) not in ((experts,), (1, experts), (tokens, experts)):
            return None
    if _is_batch_or_jvp_tracer(gate_logits, e_score_correction_bias):
        return None
    if not _in_shard_map_context() and (
        _has_active_multi_device_mesh() or _is_multi_device_sharded(gate_logits, e_score_correction_bias)
    ):
        return None

    from ejkernel.modules.operations.moe_group_topk_select import (
        TILELANG_MAX_EXPERTS,
        TILELANG_MAX_GROUPS,
        TILELANG_MAX_K,
        moe_group_topk_select_tilelang_available,
    )
    from ejkernel.modules.operations.moe_group_topk_select import (
        moe_group_topk_select as ejkernel_moe_group_topk_select,
    )

    if not (
        1 <= experts <= TILELANG_MAX_EXPERTS
        and 1 <= k_int <= TILELANG_MAX_K
        and k_int <= experts
        and 1 <= n_group_int <= TILELANG_MAX_GROUPS
        and experts % n_group_int == 0
        and moe_group_topk_select_tilelang_available()
    ):
        return None

    return ejkernel_moe_group_topk_select(
        gate_logits,
        e_score_correction_bias,
        k=k_int,
        score_fn=score_fn,
        n_group=n_group_int,
        topk_group=int(topk_group),
        group_topk_k=int(group_topk_k),
        group_score=group_score,
        norm_topk_prob=bool(norm_topk_prob),
        routed_scaling_factor=float(routed_scaling_factor),
        norm_eps=float(norm_eps),
        platform="tilelang",
    )


def moe_group_topk_select(
    gate_logits: Float[Array, "tokens experts"],
    pre_bias_logits: Array | None,
    k: int,
    *,
    n_routed_experts: int,
    score_fn: ScoreFn = "sigmoid",
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: GroupScore = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
) -> tuple[Float[Array, "tokens k"], Int[Array, "tokens k"]]:
    """Select ``k`` experts per token and return their combine weights.

    Usable directly as a :attr:`MoeFusedHooks.select_hook` via
    ``functools.partial``. Bind ``e_score_correction_bias`` to the *live*
    parameter value inside ``forward`` - binding it once at construction time
    freezes the zero-initialised tensor and silently disables load balancing.

    Settings by family:

    - GLM-4-MoE / GLM-4-MoE-Lite / GLM-MoE-DSA / GLM-5-Next, DeepSeek-V3:
      ``score_fn='sigmoid'``, ``group_score='topk_sum'`` (grouped when ``n_group > 1``).
    - Kimi-Linear: ``score_fn`` from the config, ``group_score='topk_sum'``.
    - DeepSeek-V2: ``score_fn='softmax'``, ``group_score='max'`` (grouped for
      ``group_limited_greedy``).
    - Mistral-4: ``score_fn='none'`` (the MoE softmaxes the logits first), grouped.
    - DeepSeek-V4 / V4.1: ``score_fn='none'`` (the gate already scores), flat;
      V4.1 vision tokens pass a per-token bias.
    - Hunyuan-V3: flat, ``score_fn='sigmoid'``.
    - MiniMax-M3-VL: flat, ``score_fn='sigmoid'``, ``norm_eps=0.0``.

    Args:
        gate_logits: Router logits ``(num_tokens, n_routed_experts)``.
        pre_bias_logits: Accepted and ignored; part of the ``select_hook``
            signature that some callers pass positionally.
        k: Routed experts selected per token.
        n_routed_experts: Total routed experts.
        score_fn: ``'sigmoid'``, ``'softmax'``, or ``'none'`` when the caller
            already produced scores.
        e_score_correction_bias: Selection bias ``(n_routed_experts,)`` or per
            token ``(num_tokens, n_routed_experts)``, or ``None`` for no bias.
            Added to the selection scores only; never to the returned weights.
        n_group: Expert groups. ``1`` disables the group stage entirely.
        topk_group: Groups kept per token.
        group_topk_k: Members summed to score a group under ``'topk_sum'``.
        group_score: ``'topk_sum'`` or ``'max'``.
        norm_topk_prob: Divide the selected weights by their sum (see
            :func:`normalize_topk_weights`).
        routed_scaling_factor: Final multiplier on the weights.
        norm_eps: Added to the normalisation denominator. ``1e-20`` guards a
            vanishing sum; pass ``0.0`` to divide by the bare sum. An all-zero
            row stays zero either way.

    Returns:
        ``(topk_weights, topk_indices)``, both ``(num_tokens, k)``. Slots past
        the kept groups' capacity carry zero weight.
    """
    del pre_bias_logits

    is_gpu = jax.default_backend() == "gpu"
    if is_gpu:
        fused = _try_gpu_tilelang_group_topk_select(
            gate_logits,
            e_score_correction_bias,
            k=k,
            n_routed_experts=n_routed_experts,
            score_fn=score_fn,
            n_group=n_group,
            topk_group=topk_group,
            group_topk_k=group_topk_k,
            group_score=group_score,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
            norm_eps=norm_eps,
        )
        if fused is not None:
            return fused

    scores = _score(gate_logits, score_fn)

    if e_score_correction_bias is None:
        scores_for_choice = scores
    else:
        scores_for_choice = scores + e_score_correction_bias.astype(jnp.float32)

    eligible = None
    if n_group > 1:
        eligible = _group_eligibility(
            scores_for_choice,
            n_routed_experts=n_routed_experts,
            n_group=n_group,
            topk_group=topk_group,
            group_topk_k=group_topk_k,
            group_score=group_score,
        )
        scores_for_choice = jnp.where(eligible, scores_for_choice, -jnp.inf)

    combine = scores if eligible is None else jnp.where(eligible, scores, jnp.zeros((), scores.dtype))
    if is_gpu:
        # Avoid TPU k-loop argmax and O(T*K*E) one-hot broadcast on GPU fallback.
        key = jnp.maximum(scores_for_choice, jnp.finfo(scores_for_choice.dtype).min)
        topk_indices = jax.lax.top_k(key, k=k)[1].astype(jnp.int32)
        topk_weights = jnp.take_along_axis(combine, topk_indices, axis=-1)
    else:
        topk_indices = _topk_indices(scores_for_choice, k)
        topk_weights = _take_topk(combine, topk_indices)

    if norm_topk_prob:
        topk_weights = normalize_topk_weights(topk_weights, norm_eps)

    return topk_weights * routed_scaling_factor, topk_indices


def make_group_topk_select_hook(
    *,
    n_routed_experts: int,
    score_fn: ScoreFn = "sigmoid",
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: GroupScore = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    round_weights_dtype: jnp.dtype | None = None,
) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
    """Build a :attr:`MoeFusedHooks.select_hook` delegating to :func:`moe_group_topk_select`.

    Callers with a learned ``e_score_correction_bias`` must invoke this factory
    inside ``forward`` with the live parameter value (never cached in ``__init__``)
    so trained load-balancing biases reach routing.

    Args:
        n_routed_experts: Total number of routed experts.
        score_fn: ``"sigmoid"``, ``"softmax"``, or ``"none"``.
        e_score_correction_bias: Live selection-bias tensor ``(n_routed_experts,)``
            or ``(num_tokens, n_routed_experts)``, or ``None``.
        n_group: Number of expert groups (``1`` disables group filtering).
        topk_group: Groups kept per token when ``n_group > 1``.
        group_topk_k: Members summed per group under ``group_score="topk_sum"``.
        group_score: ``"topk_sum"`` or ``"max"``.
        norm_topk_prob: Whether to renormalize selected expert weights.
        routed_scaling_factor: Scalar multiplier applied to returned weights.
        norm_eps: Epsilon forwarded to :func:`normalize_topk_weights`.
        round_weights_dtype: Optional dtype to round combine weights through before
            upcasting back to ``float32`` (e.g. Amazon Ergo's branch-dtype rounding).
            When ``None`` (default), returns a ``functools.partial`` directly.

    Returns:
        A ``select_hook(gate_logits, pre_bias_logits, k) -> (topk_weights, topk_indices)`` callable.
    """
    base_select = functools.partial(
        moe_group_topk_select,
        n_routed_experts=n_routed_experts,
        score_fn=score_fn,
        e_score_correction_bias=e_score_correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
    )
    if round_weights_dtype is None:
        return base_select

    def _rounded_select(gate_logits: Array, pre_bias_logits: Array | None, k: int) -> tuple[Array, Array]:
        weights, indices = base_select(gate_logits, pre_bias_logits, k)
        return weights.astype(round_weights_dtype).astype(jnp.float32), indices

    return _rounded_select


def make_sigmoid_bias_select_hook(
    *,
    n_routed_experts: int,
    e_score_correction_bias: Array | None = None,
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    round_weights_dtype: jnp.dtype | None = None,
) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
    """Build an auxiliary-loss-free sigmoid + bias top-k ``select_hook``.

    Convenience wrapper over :func:`make_group_topk_select_hook` with
    ``score_fn="sigmoid"`` and ``group_score="topk_sum"`` (shared by DeepSeek-V3,
    GLM-4-MoE / GLM-5-Next, Nemotron-H, Ergo, Hunyuan-V3, and MiniMax-M3-VL).

    Args:
        n_routed_experts: Total number of routed experts.
        e_score_correction_bias: Live selection-bias tensor or ``None``.
        n_group: Number of expert groups (``1`` disables group filtering).
        topk_group: Groups kept per token when ``n_group > 1``.
        group_topk_k: Members summed per group when ``n_group > 1``.
        norm_topk_prob: Whether to renormalize selected expert weights.
        routed_scaling_factor: Scalar multiplier applied to returned weights.
        norm_eps: Epsilon forwarded to :func:`normalize_topk_weights`.
        round_weights_dtype: Optional branch-dtype rounding prior to float32 upcast.

    Returns:
        A ``select_hook(gate_logits, pre_bias_logits, k) -> (topk_weights, topk_indices)`` callable.
    """
    return make_group_topk_select_hook(
        n_routed_experts=n_routed_experts,
        score_fn="sigmoid",
        e_score_correction_bias=e_score_correction_bias,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score="topk_sum",
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        round_weights_dtype=round_weights_dtype,
    )
