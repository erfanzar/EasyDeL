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

"""Flash Attention V2 implementation for EasyDeL.

This module provides optimized Flash Attention V2 implementations for TPU and GPU
backends using JAX's Pallas operations and Triton kernels respectively. Flash Attention
is a memory-efficient attention mechanism that reduces memory usage from O(N²) to O(N)
by computing attention in blocks and avoiding materialization of the full attention matrix.

Key Features:
- TPU implementation using JAX Pallas operations
- GPU implementation using Triton kernels
- Support for causal masking
- Support for attention bias
- Efficient handling of multi-query and grouped-query attention
- Automatic sharding for distributed computation

The implementation follows the Flash Attention V2 algorithm which:
1. Processes attention in blocks to minimize HBM access
2. Uses online softmax computation to avoid storing the full attention matrix
3. Achieves significant speedup and memory savings compared to standard attention

Note: This implementation does not support CPU execution as Flash Attention
relies on specialized hardware features available only on TPUs and GPUs.

Example:
    >>> from easydel.layers.attention_operator import OperationMetadata
    >>> from easydel.layers.attention_operator.modules import FlashAttn
    >>>
    >>> metadata = OperationMetadata(
    ...     runtime_dtype=jnp.float16,
    ...     softmax_scale=1.0 / math.sqrt(head_dim),
    ...     blocksize_q=512,
    ...     blocksize_k=1024
    ... )
    >>> flash_attn = FlashAttn(metadata)
    >>> output = flash_attn(query, key, value, causal=True)
"""

import typing as tp

import jax
from eformer.loggings import get_logger
from ejkernel.modules import flash_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
from jax import random as jr
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import common_types, with_sharding_constraint

from easydel.caching import TransformerCacheView

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationMetadata, OperationRegistry, axis_entry_shard_factor
from .._operation_meta import normalize_head_sinks
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
)
from ._mask_info import align_mask_info_to_qkv_specs, constrain_mask_info_to_qkv_specs
from .scaled_dot_product_attention import ScaledDotProductAttn
from .vanilla_attention import VanillaAttn

logger = get_logger(__name__)


@OperationRegistry.register
class FlashAttn(OperationImpl):
    """
    An implementation of Flash Attention V2 using specialized JAX primitives.

    This class leverages `jax.experimental.pallas.ops.tpu.flash_attention` for TPUs
    and a Triton kernel (`triton_flash_attention`) for GPUs (CUDA). It is registered
    under the name "flash_attn2". CPU execution is not supported and will raise an error.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str]:
        """
        Returns the registered name of this attention implementation.

        Returns:
            The string "flash_attn2".
        """
        return "flash_attn2"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Returns requirements for FlashAttn.

        FlashAttention requires basic metadata and uses TransformerCacheView
        for KV-cache management.
        """
        return OperationRequirements.create(
            name="flash",
            required_metadata=MetadataField.basic(),
            supported_cache=CacheType.TRANSFORMER | CacheType.HYBRID,
            cache_view_class=TransformerCacheView,
        )

    def forward_native(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        mask_info: MaskInfo | None = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        softmax_scale: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        dropout_seed: int | None = None,
        cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,  # noqa
        cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,  # noqa
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        normalize_output: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        **ignore,
    ) -> AttentionOutput:
        """Run Flash Attention V2 via the Pallas (TPU) or Triton (GPU) kernel.

        Flash Attention V2 is a memory-efficient attention mechanism that
        reduces peak memory from ``O(N^2)`` to ``O(N)`` by streaming the
        softmax denominator and avoiding materialization of the full
        attention matrix. Variable-length packing, sliding windows,
        attention sinks, and soft-cap logits are all supported.

        Args:
            query: Query tensor of shape ``(batch, seq_len_q, num_heads,
                head_dim)``.
            key: Key tensor of shape ``(batch, seq_len_k, num_kv_heads,
                head_dim)``.
            value: Value tensor of shape ``(batch, seq_len_k, num_kv_heads,
                head_dim)``.
            mask_info: Optional :class:`MaskInfo` describing the attention
                pattern (segment ids, positions, custom mask). Axis names
                are stamped from the resolved query/key sharding.
            bias: Optional attention-bias tensor of shape
                ``(batch, num_heads, seq_len_q, seq_len_k)`` added to logits
                before softmax.
            softmax_scale: Scaling factor for attention logits. Defaults to
                ``1 / sqrt(head_dim)`` when ``None``.
            dropout_prob: Dropout probability applied to attention weights.
                Defaults to 0.0.
            causal: If ``True`` apply causal masking. Forced to ``False`` in
                decode mode.
            dropout_seed: Optional integer seed for dropout PRNG.
            cum_seqlens_q: Cumulative query sequence lengths (length
                ``batch + 1``) for variable-length packing.
            cum_seqlens_k: Cumulative key/value sequence lengths (length
                ``batch + 1``) for variable-length packing.
            sliding_window: ``int`` for symmetric window or ``(left, right)``
                tuple. ``None`` disables sliding-window masking.
            logits_soft_cap: Optional logits soft-cap.
            softmax_aux: Optional sink-token logits of shape
                ``(num_heads, num_sinks)`` or ``(num_sinks,)``.
            normalize_output: When ``False``, skip the final ``1/Z``
                normalization. Defaults to ``True``.
            precision: JAX precision setting forwarded to the matmul ops.
            **ignore: Forward-compatibility kwargs (ignored).

        Returns:
            AttentionOutput: ``attention_outputs`` of shape ``(batch,
            seq_len_q, num_heads, head_dim)``. ``attention_weights`` is
            ``None`` because Flash Attention does not materialize them.

        Raises:
            ValueError: If a fallback path is requested for a packed-attention
                multi-host TPU configuration whose features are unsupported by
                the chosen fallback.
        """
        head_dim: int = query.shape[-1]
        softmax_scale_computed: float = softmax_scale if softmax_scale is not None else head_dim**-0.5
        query_dim: int = query.shape[-1]
        key_dim: int = key.shape[-1]
        value_dim: int = value.shape[-1]
        dims_incompatible: bool = not (query_dim == key_dim == value_dim)

        def _fallback_attention(
            *,
            warning_message: str | None = None,
            preserve_varlen_semantics: bool = False,
        ) -> AttentionOutput:
            """Run a non-Flash attention path when FlashAttention cannot be used.

            Captures the enclosing ``forward_native`` arguments by closure
            and re-invokes either :class:`ScaledDotProductAttn` (when
            variable-length packing must be preserved) or
            :class:`VanillaAttn` (otherwise). Validates feature support
            before delegating so that unsupported combinations fail with a
            clear ``ValueError`` rather than silently dropping inputs.

            Args:
                warning_message: Optional warning to log once before the
                    fallback runs.
                preserve_varlen_semantics: When ``True`` the variable-length
                    cumulative-sequence-length arrays must be honored, so
                    the SDPA path is used and ``softmax_aux`` /
                    ``logits_soft_cap`` / ``dropout_prob`` /
                    ``normalize_output`` are validated against SDPA's
                    capabilities.

            Returns:
                AttentionOutput: Result produced by the chosen fallback.

            Raises:
                ValueError: When the fallback cannot honor the requested
                    feature set (e.g. packed attention with mismatched head
                    dimensions, or SDPA with unsupported features).
            """
            if not preserve_varlen_semantics and (cum_seqlens_q is not None or cum_seqlens_k is not None):
                raise ValueError(
                    "FLASH_ATTN2 cannot fall back to VANILLA on multi-host TPU for packed attention "
                    "when query/key/value head dimensions differ."
                )
            if preserve_varlen_semantics:
                unsupported_sdpa_features = ScaledDotProductAttn.get_unsupported_fallback_features(
                    softmax_aux=softmax_aux,
                    logits_soft_cap=logits_soft_cap,
                    dropout_prob=dropout_prob,
                    normalize_output=normalize_output,
                )
                if unsupported_sdpa_features:
                    raise ValueError(
                        "FLASH_ATTN2 cannot fall back to SDPA on multi-host TPU for packed attention "
                        f"when {', '.join(unsupported_sdpa_features)} are requested."
                    )
            if warning_message is not None:
                logger.warning_once(warning_message)
            if preserve_varlen_semantics:
                fallback_attn: ScaledDotProductAttn | VanillaAttn = ScaledDotProductAttn(self.metadata)
            else:
                fallback_attn = VanillaAttn(self.metadata)
            fallback_kwargs: dict[str, tp.Any] = dict(
                query=query,
                key=key,
                value=value,
                bias=bias,
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale_computed,
                sliding_window=sliding_window,
                dropout_prob=dropout_prob,
                causal=causal,
                normalize_output=normalize_output,
                precision=precision,
            )
            if preserve_varlen_semantics:
                fallback_kwargs["cum_seqlens_q"] = cum_seqlens_q
                fallback_kwargs["cum_seqlens_k"] = cum_seqlens_k
            else:
                fallback_kwargs.update(ignore)
                # Flash dropout is controlled by probability/seed, not Vanilla's
                # deterministic default. Match the XLA Flash default seed of zero.
                fallback_kwargs["deterministic"] = dropout_prob == 0.0
                fallback_kwargs["dropout_rng"] = (
                    jax.random.PRNGKey(0 if dropout_seed is None else dropout_seed) if dropout_prob > 0.0 else None
                )
            return fallback_attn(**fallback_kwargs)

        is_packed_attention = cum_seqlens_q is not None or cum_seqlens_k is not None
        if dims_incompatible:
            return _fallback_attention()

        if jax.default_backend() == "tpu" and jax.process_count() > 1:
            return _fallback_attention(
                warning_message="FLASH_ATTN2 is not supported on multi-host TPU; falling back to a portable attention kernel.",
                preserve_varlen_semantics=is_packed_attention,
            )

        dtype: jnp.dtype = getattr(self.metadata, "runtime_dtype", query.dtype)
        model_mode: common_types.RUNTIME_MODE_TYPES = self.get_mode(query=query, BTHD=True)  # type: ignore
        # Canonical sinks: (Hq,) per-query-head, other 1-D shared, per-KV rows expanded to
        # (Hq, S); shared sinks whose length could equal a local head count inside
        # shard_map are made explicit per-head so no kernel can misread them.
        softmax_aux, _ = normalize_head_sinks(
            softmax_aux,
            num_q_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            per_head_2d=False,
            head_shard_factor=self.metadata.head_shard_factor(model_mode, query.shape[2]),
        )
        shardings = self.metadata.get_shardings(
            model_mode,
            layout="bthd",
            softmax_aux=softmax_aux,
            num_q_heads=query.shape[2],
            num_kv_heads=key.shape[2],
        )

        is_decode_mode = model_mode == common_types.MODE_DECODE
        causal_computed: bool = causal if not is_decode_mode else False

        query: Float[Array, "batch seq_len_q num_heads head_dim"] = query.astype(dtype)
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"] = key.astype(dtype)
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"] = value.astype(dtype)
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = (
            bias.astype(dtype) if bias is not None else None
        )

        seq_axis_name = self.metadata.sequence_axis_name
        can_preserve_sp = (
            not is_decode_mode
            and query.shape[1] == key.shape[1]
            and not is_packed_attention
            and bias is None
            and seq_axis_name is not None
        )
        qkv_preserved = [0, 1, 2] if can_preserve_sp else [0, 2]

        query_sharding = self.create_stable_sharding(
            shardings.query,
            tensor=query,
            preserved_indices=qkv_preserved,
        )
        # GQA under shard_map: ensure KV heads shard evenly across the query TP head axis.
        # Inside shard_map, ejkernel's Ulysses SP path handles local_kv_heads vs sp_size
        # optimally (all_to_all / all_gather / repeat_all_to_all) without global KV duplication.
        key, value = self.expand_kv_heads_for_shard(
            key, value, head_axis=2, query_sharding=query_sharding, query_head_axis=2
        )
        if qkv_preserved == [0, 1, 2] and self.metadata.mesh is not None and query_sharding is not None:
            q_seq_entry = query_sharding[1] if len(query_sharding) > 1 else None
            sp_factor = axis_entry_shard_factor(self.metadata.mesh, q_seq_entry)
            if sp_factor > 1:
                tp_factor = axis_entry_shard_factor(
                    self.metadata.mesh,
                    query_sharding[2] if len(query_sharding) > 2 else None,
                )
                sp_matches_seq = q_seq_entry == seq_axis_name or (
                    isinstance(q_seq_entry, tuple) and len(q_seq_entry) == 1 and q_seq_entry[0] == seq_axis_name
                )
                local_q_heads = query.shape[2] // tp_factor
                local_kv_heads = key.shape[2] // tp_factor if key.shape[2] % tp_factor == 0 else key.shape[2]
                pure_ulysses_ok = local_q_heads % sp_factor == 0
                op_cfg_probe = self.metadata.get_operation_config("flash_attn2")
                cfg_plat_raw = (
                    (
                        op_cfg_probe.get("platform", "auto")
                        if isinstance(op_cfg_probe, dict)
                        else getattr(op_cfg_probe, "platform", "auto")
                    )
                    if op_cfg_probe is not None
                    else "auto"
                )
                cfg_plat = str(getattr(cfg_plat_raw, "value", cfg_plat_raw)).lower()
                has_dense_mask = mask_info is not None and getattr(mask_info, "_attention_mask", None) is not None
                precision_is_default = precision in (lax.Precision.DEFAULT, "default") or (
                    isinstance(precision, int) and int(precision) == 0
                )
                hybrid_pallas_ok = (
                    jax.default_backend() == "tpu"
                    and cfg_plat in ("auto", "pallas")
                    and bias is None
                    and not has_dense_mask
                    and cum_seqlens_q is None
                    and cum_seqlens_k is None
                    and dropout_prob == 0.0
                    and normalize_output
                    and precision_is_default
                    and query.shape[1] % sp_factor == 0
                    and (query.shape[1] // sp_factor) >= 128
                    and (query.shape[1] // sp_factor) % 128 == 0
                    and head_dim >= 128
                    and head_dim % 128 == 0
                    and value.shape[3] >= 128
                    and value.shape[3] % 128 == 0
                )
                can_run_ulysses = (
                    sp_matches_seq
                    and query.shape[2] % tp_factor == 0
                    and (pure_ulysses_ok or hybrid_pallas_ok)
                    and local_kv_heads > 0
                    and local_q_heads % local_kv_heads == 0
                )
                if not can_run_ulysses:
                    qkv_preserved = [0, 2]
                    query_sharding = self.create_stable_sharding(
                        shardings.query,
                        tensor=query,
                        preserved_indices=qkv_preserved,
                    )
        key_sharding = self.create_stable_sharding(
            shardings.key,
            tensor=key,
            preserved_indices=qkv_preserved,
        )
        value_sharding = self.create_stable_sharding(
            shardings.value,
            tensor=value,
            preserved_indices=qkv_preserved,
        )
        bias_sharding = self.create_stable_sharding(
            shardings.bias,
            dep=bias,
            tensor=bias,
            preserved_indices=[0, 1],
        )
        cum_seqlens_q_sharding = self.create_stable_sharding(
            PartitionSpec(None),
            dep=cum_seqlens_q,
            tensor=cum_seqlens_q,
        )
        cum_seqlens_k_sharding = self.create_stable_sharding(
            PartitionSpec(None),
            dep=cum_seqlens_k,
            tensor=cum_seqlens_k,
        )
        softmax_aux_sharding = self.create_stable_sharding(
            shardings.softmax_aux,
            dep=softmax_aux,
            tensor=softmax_aux,
        )
        output_sharding = self.create_stable_sharding(
            shardings.output,
            tensor=query,
            preserved_indices=qkv_preserved,
        )
        mask_info = align_mask_info_to_qkv_specs(
            mask_info,
            query_spec=query_sharding,
            key_spec=key_sharding,
            layout="bthd",
        )
        mask_info = constrain_mask_info_to_qkv_specs(
            mask_info,
            mesh=self.metadata.mesh,
            query_spec=query_sharding,
            key_spec=key_sharding,
            layout="bthd",
        )

        op_cfg = self.metadata.get_operation_config("flash_attn2")
        # Pallas TPU FlashAttention uses 128-token Q tiles and rejects q_len == 1 decode.
        # Route single-token TPU decode through XLA while keeping the shard_map/spec contract intact.
        decode_platform = "xla" if (jax.default_backend() == "tpu" and is_decode_mode and op_cfg is None) else None

        attn: Float[Array, "batch seq_len_q num_heads head_dim"] = flash_attention(
            query,
            key,
            value,
            bias,
            cum_seqlens_q,
            cum_seqlens_k,
            softmax_aux,
            mask_info=mask_info,
            softmax_scale=softmax_scale_computed,
            dropout_prob=dropout_prob,
            causal=causal_computed,
            dropout_seed=dropout_seed,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            normalize_output=normalize_output,
            precision=precision,
            platform=decode_platform,
            cfg=op_cfg,
            mesh=self.metadata.mesh,
            in_specs=(
                query_sharding,
                key_sharding,
                value_sharding,
                bias_sharding,
                cum_seqlens_q_sharding,
                cum_seqlens_k_sharding,
                softmax_aux_sharding,
            ),
            out_specs=output_sharding,
            sequence_axis_name=seq_axis_name if qkv_preserved == [0, 1, 2] else None,
        )

        attn_sharded: Float[Array, "batch seq_len_q num_heads head_dim"] = with_sharding_constraint(
            arr=attn, sharding=shardings.output, mesh=self.metadata.mesh
        )
        output: AttentionOutput = AttentionOutput(attention_weights=None, attention_outputs=attn_sharded)
        return output

    def forward_cuda(self, *args, **kwargs) -> AttentionOutput:
        """CUDA dispatch path. Forwards to :meth:`forward_gpu`.

        Args:
            *args: Positional arguments for the attention calculation.
            **kwargs: Keyword arguments for the attention calculation.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_gpu(*args, **kwargs)

    @jax.named_scope("easydel-flash-attnimpl-tpu")
    def forward_tpu(self, *args, **kwargs) -> AttentionOutput:
        """TPU dispatch path. Forwards to :meth:`forward_native`.

        On TPU, ``forward_native`` runs the Pallas Flash Attention kernel
        through ``ejkernel.modules.flash_attention``.

        Args:
            *args: Positional arguments for the attention calculation.
            **kwargs: Keyword arguments for the attention calculation.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    def forward_cpu(self, *args, **kwargs) -> AttentionOutput:
        """CPU dispatch path. Forwards to :meth:`forward_native`.

        Flash Attention does not have a true CPU kernel; ``forward_native``
        will fall back to a portable kernel (vanilla or SDPA) when the
        underlying ``flash_attention`` implementation is unavailable.

        Args:
            *args: Positional arguments for the attention calculation.
            **kwargs: Keyword arguments for the attention calculation.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    @jax.named_scope("easydel-flash-attnimpl-gpu-cuda-rocm")
    def forward_gpu(self, *args, **kwargs) -> AttentionOutput:
        """GPU dispatch path. Forwards to :meth:`forward_native`.

        On GPU, ``forward_native`` runs the Triton Flash Attention V2 kernel
        through ``ejkernel.modules.flash_attention``.

        Args:
            *args: Positional arguments for the attention calculation.
            **kwargs: Keyword arguments for the attention calculation.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    def forward_rocm(self, *args, **kwargs) -> AttentionOutput:
        """
        ROCm GPU forward pass.

        Currently delegates to the standard GPU implementation. Future versions
        may include ROCm-specific optimizations using hipFlashAttention or similar.

        Args:
            *args: Positional arguments for the attention calculation.
            **kwargs: Keyword arguments for the attention calculation.

        Returns:
            An `AttentionOutput` object containing the attention results.
        """
        # ROCm would require a specific hipFlashAttention kernel or similar
        return self.forward_gpu(*args, **kwargs)

    def __call__(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        mask_info: MaskInfo | None = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        softmax_scale: float | None = None,
        dropout_prob: float = 0.0,
        causal: bool = False,
        dropout_seed: int | None = None,
        cum_seqlens_q: Int[Array, "batch_plus_one"] | None = None,  # noqa
        cum_seqlens_k: Int[Array, "batch_plus_one"] | None = None,  # noqa
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        normalize_output: bool = True,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        **ignore,
    ) -> AttentionOutput:
        """Execute Flash Attention V2, dispatching to the backend impl.

        Selects the optimal forward path (``forward_native``,
        ``forward_gpu`` or ``forward_tpu``) based on
        ``jax.default_backend()`` via :meth:`OperationImpl.__call__`.

        Args:
            query: Query tensor ``(batch, seq_len_q, num_heads, head_dim)``.
            key: Key tensor ``(batch, seq_len_k, num_kv_heads, head_dim)``.
            value: Value tensor ``(batch, seq_len_k, num_kv_heads, head_dim)``.
            mask_info: Optional :class:`MaskInfo` describing the attention
                pattern.
            bias: Optional attention bias ``(batch, num_heads, seq_len_q,
                seq_len_k)``.
            softmax_scale: Logit scaling factor; defaults to
                ``1 / sqrt(head_dim)`` when ``None``.
            dropout_prob: Dropout probability on attention weights.
            causal: Whether to apply causal masking.
            dropout_seed: Optional dropout PRNG seed.
            cum_seqlens_q: Cumulative query sequence lengths for packed
                attention.
            cum_seqlens_k: Cumulative key sequence lengths for packed
                attention.
            sliding_window: Window size or ``(left, right)`` tuple for
                local attention.
            logits_soft_cap: Optional soft-cap applied to logits.
            softmax_aux: Optional sink-token logits.
            normalize_output: Whether to apply the final ``1/Z`` softmax
                normalization.
            precision: JAX precision for matmul ops.
            **ignore: Additional kwargs accepted for forward-compatibility.

        Returns:
            AttentionOutput: ``attention_outputs`` carrying the attended
            representations. ``attention_weights`` is always ``None``.
        """
        return super().__call__(
            query=query,
            key=key,
            value=value,
            bias=bias,
            softmax_aux=softmax_aux,
            cum_seqlens_k=cum_seqlens_k,
            cum_seqlens_q=cum_seqlens_q,
            mask_info=mask_info,
            softmax_scale=softmax_scale,
            dropout_prob=dropout_prob,
            causal=causal,
            dropout_seed=dropout_seed,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            normalize_output=normalize_output,
            precision=precision,
        )


if __name__ == "__main__":
    from easydel.infra import EasyDeLBaseConfig

    b, qs, ks, qh, kh, d, vd = 4, 1024, 1024, 32, 32, 128, 128
    query = jr.normal(jr.key(0), (b, qs, qh, d), "f4")
    key = jr.normal(jr.key(1), (b, ks, kh, d), "f4")
    value = jr.normal(jr.key(2), (b, ks, kh, vd), "f4")
    a = jnp.astype(jr.randint(jr.key(3), (b, 1, qs, ks), 0, 4) > 2, "b1")
    metadata = OperationMetadata(
        runtime_dtype=jnp.bfloat16,
        base_config=EasyDeLBaseConfig(sharding_axis_dims=(1, 1, 1, 1, -1, 1)),
    )
    attn = FlashAttn(metadata)
    vanilla = VanillaAttn(metadata)
    fout = attn(query=query, key=key, value=value, attention_mask=a, causal=False).attention_outputs
    vout = vanilla(query=query, key=key, value=value, attention_mask=a).attention_outputs
    if fout is None or vout is None:
        raise RuntimeError("attention outputs must not be None")
    print(fout[-1, -1, -1, -5:])
    print(vout[-1, -1, -1, -5:])
