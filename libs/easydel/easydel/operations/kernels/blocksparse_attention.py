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

"""Splash Attention implementation for TPU acceleration.

This module provides the Splash Attention implementation, a TPU-optimized
attention mechanism that leverages the Pallas framework for maximum performance.
Splash Attention is specifically designed to take advantage of TPU's matrix
multiplication units and memory hierarchy.

Key features:
- TPU-specific optimization using Pallas kernels
- Support for Multi-Query Attention (MQA) and Grouped-Query Attention (GQA)
- Efficient handling of causal masks
- Automatic fallback to vanilla attention for unsupported configurations
- Optimized for sequences with lengths divisible by 128

Implementation details:
- Uses `make_splash_mqa_single_device` primitive from JAX experimental
- Requires specific block sizes for optimal TPU utilization
- Falls back to vanilla attention for:
  * Single token generation (seq_len = 1)
  * Non-causal attention patterns
  * Sequences not divisible by 128

Example:
    >>> from easydel.layers.attention_operator import OperationMetadata
    >>> from easydel.layers.attention_operator.modules import BlockSparseAttn
    >>>
    >>> # Configure for TPU execution
    >>> metadata = OperationMetadata(
    ...     runtime_dtype=jnp.bfloat16,
    ...     softmax_scale=1.0 / math.sqrt(head_dim),
    ...     blocksize_q=256,
    ...     blocksize_k=512
    ... )
    >>> splash_attn = BlockSparseAttn(metadata)
    >>>
    >>> # Use with sequences divisible by 128
    >>> output = splash_attn(query, key, value, causal=True)

Note:
    Splash Attention is only available on TPU devices and will raise
    NotImplementedError on CPU or GPU backends.

References:
    - JAX Pallas documentation for TPU kernels
    - Google Research papers on TPU-optimized attention
"""

from __future__ import annotations

import typing as tp

import jax
from eformer.loggings import get_logger
from ejkernel.modules import BlockSparseAttentionConfig, blocksparse_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.ops import BwdParams, FwdParams  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax import random as jr
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float
from spectrax import common_types, with_sharding_constraint

from easydel.caching import TransformerCacheView
from easydel.caching.transformer import TransformerMetadata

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
from .vanilla_attention import VanillaAttn

logger = get_logger("EasyDeL-BlockSparseAttn")


@OperationRegistry.register
class BlockSparseAttn(OperationImpl):
    """
    An attention implementation using the Pallas Splash Attention kernel for TPUs.

    Splash Attention is an optimized attention mechanism designed for TPUs.
    This implementation provides a wrapper around the `make_splash_mqa_single_device`
    primitive.

    Note:
        - This implementation is primarily intended for TPUs.
        - It falls back to `VanillaAttn` under certain conditions:
            - Query sequence length is 1 (generation mode).
            - `causal` is False.
            - Query sequence length is not divisible by 128 (kernel constraint).
        - Non-TPU forward methods (`forward_native`, `forward_gpu`, etc.) are not
          implemented and will raise `NotImplementedError`.

    Registered under the name "blocksparse".
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str]:
        """
        Returns the registered name of this attention implementation.

        Returns:
            The string "blocksparse".
        """
        return "blocksparse"

    @classmethod
    def get_requirements(
        cls,
        mode: ExecutionMode = ExecutionMode.MIXED,
    ) -> OperationRequirements:
        """Returns requirements for BlockSparseAttn (Splash Attention).

        BlockSparse/Splash attention requires basic metadata and uses
        TransformerCacheView for KV-cache management.
        """
        return OperationRequirements.create(
            name="splash",
            required_metadata=MetadataField.basic(),
            supported_cache=CacheType.TRANSFORMER | CacheType.HYBRID,
            cache_view_class=TransformerCacheView,
        )

    def forward_native(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch kv_num_heads kv_len head_dim"],
        value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        mask_info: MaskInfo | None = None,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        cache_metadata: TransformerMetadata | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Performs Splash/Block-Sparse Attention via the Pallas/Triton kernel.

        Handles fallback logic, mask-info processing, block size configuration,
        and sharding through ``shard_map``. Expects inputs in BTHD layout and
        internally transposes them to BHTD for the kernel.

        Args:
            query: Query tensor of shape ``(B, T, Hq, D)``.
            key: Key tensor of shape ``(B, S, Hkv, D)``.
            value: Value tensor of shape ``(B, S, Hkv, Dv)``.
            softmax_aux: Optional attention-sink logits broadcast onto the
                softmax denominator, of shape ``(num_kv_heads, num_sinks)`` or
                ``(num_sinks,)``. Reshaped to a flat 1-D vector before the
                kernel call.
            mask_info: Optional ``MaskInfo`` describing the attention pattern
                (e.g. block-sparse mask). Axis names are filled in from the
                resolved query/key sharding before the kernel runs.
            logits_soft_cap: Optional logit soft-cap value applied inside the
                kernel for numerical stability.
            softmax_scale: Optional scalar multiplier applied to the logits.
                Defaults to ``head_dim ** -0.5`` when ``None``.
            sliding_window: Optional sliding-window size. Either an ``int`` for
                a symmetric window, or a ``(left, right)`` tuple. ``None``
                disables sliding-window masking.
            causal: If ``True`` apply causal masking via the kernel; ignored
                in decode mode and may trigger the vanilla fallback for
                ill-shaped block sizes.
            fused_backward: If ``True``, request the kernel's fused-backward
                code path during training.
            cache_metadata: Optional transformer-cache metadata; passed
                through to the vanilla fallback when used.
            **ignore: Additional keyword arguments are accepted and ignored
                for forward-compatibility with other operators.

        Returns:
            AttentionOutput: ``attention_outputs`` of shape
            ``(B, T, Hq, Dv)`` in BTHD layout. ``attention_weights`` is always
            ``None`` for this kernel.
        """

        def _run_vanilla_fallback() -> AttentionOutput:
            """Re-run the call against :class:`VanillaAttn` with the same args.

            Used when block-sparse / Splash kernel constraints (head dim,
            block size, decode mode) cannot be satisfied. Captures the
            enclosing ``forward_native`` arguments by closure.

            Returns:
                AttentionOutput: Result produced by the vanilla fallback.
            """
            vanilla_attn = VanillaAttn(self.metadata)
            fallback_kwargs = dict(ignore)
            fallback_kwargs["allow_memory_efficient_fallback"] = False
            return vanilla_attn(
                query=query,
                key=key,
                value=value,
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                causal=causal,
                cache_metadata=cache_metadata,
                **fallback_kwargs,
            )

        def _extract_block_size(
            cfg_obj: tp.Any,
            *field_names: str,
        ) -> int | None:
            """Read the first int-castable block size from ``cfg_obj``.

            Walks ``field_names`` in order on the supplied config object
            and returns the first attribute whose value can be coerced to
            an ``int``. Used to support multiple historical aliases for
            block-size attributes (e.g. ``q_block_size`` /
            ``block_size_q`` / ``blocksize_q``).

            Args:
                cfg_obj: Config-like object or ``None``. Missing attributes
                    are skipped.
                *field_names: Attribute names to probe, in priority order.

            Returns:
                int | None: The first integer found, or ``None`` if none of
                the names resolved to an int-castable value.
            """
            if cfg_obj is None:
                return None
            for field_name in field_names:
                value = getattr(cfg_obj, field_name, None)
                if value is None:
                    continue
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
            return None

        query_length: int = query.shape[1]
        key_length: int = key.shape[1]

        query_dim: int = query.shape[-1]
        key_dim: int = key.shape[-1]
        value_dim: int = value.shape[-1]
        dims_incompatible: bool = not (query_dim == key_dim == value_dim)

        if dims_incompatible:
            return _run_vanilla_fallback()

        current_backend: str = jax.default_backend()
        is_tpu: bool = current_backend == "tpu"
        is_gpu: bool = current_backend == "gpu"

        tpu_constraints_failed: bool = query_length == 1

        query_dim_mod_16: int = query_dim % 16
        value_dim_mod_16: int = value_dim % 16
        gpu_constraints_failed: bool = query_dim_mod_16 != 0 or value_dim_mod_16 != 0

        blocksparse_cfg = self.metadata.get_operation_config("blocksparse")
        if blocksparse_cfg is None and is_tpu:
            q_blk_fwd = 1024 if query_length % 1024 == 0 else 512
            k_blk_fwd = 1024 if key_length % 1024 == 0 else 512
            q_blk_bwd = 1024 if query_length % 1024 == 0 else 512
            k_blk_bwd = 512 if (query_dim >= 256 or key_length % 1024 != 0) else 1024
            blocksparse_cfg = BlockSparseAttentionConfig(
                fwd_params=FwdParams(q_blocksize=q_blk_fwd, kv_blocksize=k_blk_fwd),
                bwd_params=BwdParams(q_blocksize=q_blk_bwd, kv_blocksize=k_blk_bwd),
            )
        base_cfg = self.metadata.base_config
        q_block_size = _extract_block_size(
            blocksparse_cfg,
            "q_block_size",
            "block_size_q",
            "blocksize_q",
        )
        if q_block_size is None:
            q_block_size = _extract_block_size(
                base_cfg,
                "q_block_size",
                "block_size_q",
                "blocksize_q",
            )
        k_block_size = _extract_block_size(
            blocksparse_cfg,
            "k_block_size",
            "block_size_k",
            "blocksize_k",
        )
        if k_block_size is None:
            k_block_size = _extract_block_size(
                base_cfg,
                "k_block_size",
                "block_size_k",
                "blocksize_k",
            )
        invalid_q_block = q_block_size is not None and q_block_size > 0 and query_length % q_block_size != 0
        invalid_k_block = k_block_size is not None and k_block_size > 0 and key_length % k_block_size != 0
        blockshape_constraints_failed = invalid_q_block or invalid_k_block

        should_fallback: bool = (
            (tpu_constraints_failed and is_tpu) or (gpu_constraints_failed and is_gpu) or blockshape_constraints_failed
        )

        if should_fallback:
            if blockshape_constraints_failed:
                logger.warning(
                    "Falling back to vanilla attention due to incompatible block-sparse shape "
                    "(q_seq_len=%s, k_seq_len=%s, q_block_size=%s, k_block_size=%s).",
                    query_length,
                    key_length,
                    q_block_size,
                    k_block_size,
                )
            return _run_vanilla_fallback()

        head_dim: int = query.shape[-1]
        softmax_scale_computed: float = softmax_scale if softmax_scale is not None else head_dim**-0.5
        dtype: jnp.dtype = self.metadata.runtime_dtype
        # The query is still BTHD here (it is transposed to BHTD below); reading axis 2 would
        # mistake a single query head for a single token and drop causality in prefill.
        model_mode = self.get_mode(query=query, BTHD=True)
        is_decode_mode = model_mode == common_types.MODE_DECODE
        causal_computed: bool = causal if not is_decode_mode else False
        # Never reshape(-1): that flattens multi-sink (Hq, S) layouts. (Hq,) stays 1-D
        # (the Pallas TPU kernel requires it); per-KV rows expand to (Hq, S); shared
        # sinks that could collide with a local head count become explicit per-head.
        softmax_aux, _ = normalize_head_sinks(
            softmax_aux,
            num_q_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            per_head_2d=False,
            head_shard_factor=self.metadata.head_shard_factor(model_mode, query.shape[2]),
        )
        shardings = self.metadata.get_shardings(
            mode=model_mode,
            layout="bhtd",
            qkv_mni_sharding=True,
            softmax_aux=softmax_aux,
            # Per-query-head (Hq,) sinks must be head-sharded like the query so the
            # kernel sees local-head-length sinks inside shard_map.
            num_q_heads=query.shape[2],
            num_kv_heads=key.shape[2],
        )

        # Transpose from BTHD to BHTD format and cast to runtime dtype
        query_transposed: Float[Array, "batch num_heads seq_len head_dim"] = query.transpose(0, 2, 1, 3).astype(dtype)
        key_transposed: Float[Array, "batch kv_num_heads kv_len head_dim"] = key.transpose(0, 2, 1, 3).astype(dtype)
        value_transposed: Float[Array, "batch kv_num_heads kv_len vhead_dim"] = value.transpose(0, 2, 1, 3).astype(dtype)

        seq_axis_name = self.metadata.sequence_axis_name
        can_preserve_sp = not is_decode_mode and query_length == key_length and seq_axis_name is not None
        qkv_preserved = [0, 1, 2] if can_preserve_sp else [0, 1]

        query_sharding = self.create_stable_sharding(
            shardings.query,
            dep=query_transposed,
            tensor=query_transposed,
            preserved_indices=qkv_preserved,
        )

        # GQA + shard_map consistency: the kernel regroups query heads onto KV
        # heads *inside each shard* as ``local_h // (local_q_heads / local_kv_heads)``.
        # That local regrouping only matches the global blocked GQA mapping when
        # the KV-head axis is sharded by exactly the same factor as the
        # query-head axis. When the KV head count is not divisible by the
        # query-head shard factor, the spec sanitizer silently *replicates* the
        # KV heads while the query heads stay sharded, and every shard then
        # attends half (or more) of its query heads to the wrong KV head.
        # Repair: block-repeat the KV heads by the minimal factor that makes
        # the count divisible by the shard factor (lcm expansion). Blocked
        # ``jnp.repeat`` keeps the global q->kv mapping intact.
        key_transposed, value_transposed = self.expand_kv_heads_for_shard(
            key_transposed, value_transposed, head_axis=1, query_sharding=query_sharding, query_head_axis=1
        )

        # Verify Ulysses SP eligibility on BHTD layout (heads=dim 1, seq=dim 2):
        # ejkernel's single-pass Ulysses ``all_to_all`` handles GQA KV heads
        # optimally (all_to_all / all_gather / repeat_all_to_all) as long as
        # local query heads are divisible by ``sp_size`` and by local KV heads.
        if qkv_preserved == [0, 1, 2] and self.metadata.mesh is not None and query_sharding is not None:
            sp_entry = query_sharding[2] if len(query_sharding) > 2 else None
            sp_factor = axis_entry_shard_factor(self.metadata.mesh, sp_entry)
            if sp_factor > 1:
                tp_factor = axis_entry_shard_factor(
                    self.metadata.mesh,
                    query_sharding[1] if len(query_sharding) > 1 else None,
                )
                sp_matches_seq = sp_entry == seq_axis_name or (
                    isinstance(sp_entry, tuple) and len(sp_entry) == 1 and sp_entry[0] == seq_axis_name
                )
                local_q_heads = query_transposed.shape[1] // tp_factor
                local_kv_heads = (
                    key_transposed.shape[1] // tp_factor
                    if key_transposed.shape[1] % tp_factor == 0
                    else key_transposed.shape[1]
                )
                pure_ulysses_ok = local_q_heads % sp_factor == 0
                cfg_plat_raw = (
                    (
                        blocksparse_cfg.get("platform", "auto")
                        if isinstance(blocksparse_cfg, dict)
                        else getattr(blocksparse_cfg, "platform", "auto")
                    )
                    if blocksparse_cfg is not None
                    else "auto"
                )
                cfg_plat = str(getattr(cfg_plat_raw, "value", cfg_plat_raw)).lower()
                sp_mode_raw = (
                    (
                        blocksparse_cfg.get("sequence_parallel_mode", "auto")
                        if isinstance(blocksparse_cfg, dict)
                        else getattr(blocksparse_cfg, "sequence_parallel_mode", "auto")
                    )
                    if blocksparse_cfg is not None
                    else "auto"
                )
                sp_mode = str(getattr(sp_mode_raw, "value", sp_mode_raw)).lower()
                has_dense_mask = mask_info is not None and getattr(mask_info, "_attention_mask", None) is not None
                has_raw_pos_without_seg = (
                    mask_info is not None
                    and not has_dense_mask
                    and (
                        (
                            getattr(mask_info, "q_positions", None) is not None
                            and getattr(mask_info, "_q_segment_ids", None) is None
                        )
                        or (
                            getattr(mask_info, "kv_positions", None) is not None
                            and getattr(mask_info, "_kv_segment_ids", None) is None
                        )
                    )
                )
                hybrid_pallas_ok = (
                    is_tpu
                    and cfg_plat in ("auto", "pallas")
                    and sp_mode != "native"
                    and not has_raw_pos_without_seg
                    and query_length % sp_factor == 0
                    and (query_length // sp_factor) >= 128
                    and (query_length // sp_factor) % 128 == 0
                    and query_dim >= 128
                    and query_dim % 128 == 0
                    and value_transposed.shape[3] >= 128
                    and value_transposed.shape[3] % 128 == 0
                )
                can_run_ulysses = (
                    sp_matches_seq
                    and sp_mode != "native"
                    and query_transposed.shape[1] % tp_factor == 0
                    and (pure_ulysses_ok or hybrid_pallas_ok)
                    and local_kv_heads > 0
                    and local_q_heads % local_kv_heads == 0
                )
                if not can_run_ulysses:
                    qkv_preserved = [0, 1]
                    query_sharding = self.create_stable_sharding(
                        shardings.query,
                        dep=query_transposed,
                        tensor=query_transposed,
                        preserved_indices=qkv_preserved,
                    )

        key_sharding = self.create_stable_sharding(
            shardings.key,
            dep=key_transposed,
            tensor=key_transposed,
            preserved_indices=qkv_preserved,
        )
        value_sharding = self.create_stable_sharding(
            shardings.value,
            dep=value_transposed,
            tensor=value_transposed,
            preserved_indices=qkv_preserved,
        )
        softmax_aux_sharding = self.create_stable_sharding(
            shardings.softmax_aux,
            dep=softmax_aux,
            tensor=softmax_aux,
        )
        output_sharding = self.create_stable_sharding(
            shardings.output,
            tensor=query_transposed,
            preserved_indices=qkv_preserved,
        )
        mask_info = align_mask_info_to_qkv_specs(
            mask_info,
            query_spec=query_sharding,
            key_spec=key_sharding,
            layout="bhtd",
        )
        mask_info = constrain_mask_info_to_qkv_specs(
            mask_info,
            mesh=self.metadata.mesh,
            query_spec=query_sharding,
            key_spec=key_sharding,
            layout="bhtd",
        )

        outputs_bhtd: Float[Array, "batch num_heads seq_len head_dim"] = blocksparse_attention(
            query_transposed,
            key_transposed,
            value_transposed,
            softmax_aux,
            None,
            mask_info=mask_info,
            logits_soft_cap=logits_soft_cap,
            softmax_scale=softmax_scale_computed,
            sliding_window=sliding_window,
            causal=causal_computed,
            fused_backward=fused_backward,
            cfg=blocksparse_cfg,
            mesh=self.metadata.mesh,
            out_specs=output_sharding,
            in_specs=(
                query_sharding,
                key_sharding,
                value_sharding,
                softmax_aux_sharding,
                PartitionSpec(None),
            ),
            sequence_axis_name=seq_axis_name if qkv_preserved == [0, 1, 2] else None,
        )

        # Transpose back from BHTD to BTHD format and restore full output sharding
        # (including any sequence-parallel axis stripped by blocksparse's shard_map).
        outputs: Float[Array, "batch seq_len num_heads head_dim"] = outputs_bhtd.transpose(0, 2, 1, 3)
        if self.metadata.mesh is not None and shardings.output is not None and len(shardings.output) == 4:
            bthd_output_spec = self.create_stable_sharding(
                PartitionSpec(
                    shardings.output[0],
                    shardings.output[2],
                    shardings.output[1],
                    shardings.output[3],
                ),
                tensor=outputs,
            )
            if bthd_output_spec is not None:
                outputs = with_sharding_constraint(arr=outputs, sharding=bthd_output_spec, mesh=self.metadata.mesh)

        result: AttentionOutput = AttentionOutput(attention_weights=None, attention_outputs=outputs)
        return result

    def forward_gpu(self, *args, **kwargs) -> AttentionOutput:
        """GPU dispatch path. Delegates to :meth:`forward_native`.

        Args:
            *args: Forwarded positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            AttentionOutput: The attention result produced by the unified
            :meth:`forward_native` implementation.
        """
        return self.forward_native(*args, **kwargs)

    def forward_tpu(self, *args, **kwargs) -> AttentionOutput:
        """TPU dispatch path. Delegates to :meth:`forward_native`.

        Args:
            *args: Forwarded positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            AttentionOutput: The attention result produced by the unified
            :meth:`forward_native` implementation.
        """
        return self.forward_native(*args, **kwargs)

    def forward_cpu(self, *args, **kwargs) -> AttentionOutput:
        """CPU dispatch path. Delegates to :meth:`forward_native`.

        Block-sparse/splash attention is TPU/GPU oriented; on CPU the
        ``forward_native`` body will typically take the vanilla fallback.

        Args:
            *args: Forwarded positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    def forward_cuda(self, *args, **kwargs) -> AttentionOutput:
        """CUDA dispatch path. Delegates to :meth:`forward_native`.

        Args:
            *args: Forwarded positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    def forward_rocm(self, *args, **kwargs) -> AttentionOutput:
        """ROCm dispatch path. Delegates to :meth:`forward_native`.

        Args:
            *args: Forwarded positional arguments.
            **kwargs: Forwarded keyword arguments.

        Returns:
            AttentionOutput: The attention result.
        """
        return self.forward_native(*args, **kwargs)

    def __call__(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch kv_num_heads kv_len head_dim"],
        value: Float[Array, "batch kv_num_heads kv_len vhead_dim"],
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        mask_info: MaskInfo | None = None,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        cache_metadata: TransformerMetadata | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Run Splash/Block-Sparse attention with automatic fallback.

        Dispatches to the backend-specific forward method via
        :meth:`OperationImpl.__call__`, which in turn forwards to
        :meth:`forward_native`. The native implementation contains the
        fallback logic to ``VanillaAttn`` when the kernel constraints cannot
        be met.

        Args:
            query: Query tensor of shape ``(B, T, Hq, D)``.
            key: Key tensor of shape ``(B, S, Hkv, D)``.
            value: Value tensor of shape ``(B, S, Hkv, Dv)``.
            softmax_aux: Optional attention-sink logits (see
                :meth:`forward_native`).
            mask_info: Optional mask metadata describing the attention
                pattern.
            logits_soft_cap: Optional soft-cap for logits.
            softmax_scale: Optional logit scaling factor.
            sliding_window: Optional sliding-window size or ``(left, right)``
                tuple.
            causal: Whether to apply causal masking.
            fused_backward: Whether to use the kernel's fused backward path.
            cache_metadata: Optional transformer-cache metadata for KV-cache
                inference flows.
            **ignore: Forward-compatibility kwargs (ignored).

        Returns:
            AttentionOutput: Attention results with ``attention_outputs`` of
            shape ``(B, T, Hq, Dv)``.
        """
        return super().__call__(
            query=query,
            key=key,
            value=value,
            causal=causal,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            softmax_aux=softmax_aux,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            softmax_scale=softmax_scale,
            fused_backward=fused_backward,
            **ignore,
        )


if __name__ == "__main__":
    from easydel.infra import EasyDeLBaseConfig

    test_cases = [
        # (batch_size, q_seq_len, k_seq_len, q_heads, k_heads)
        (1, 2048, 2048, 8, 8),
        # (2, 2**13, 2**13, 32, 8),
        # (4, 2**14, 2**14, 16, 8),
        # (4, 2**13, 2**14, 16, 4),
    ]

    metadata = OperationMetadata(
        runtime_dtype=jnp.bfloat16,
        base_config=EasyDeLBaseConfig(sharding_axis_dims=(1, 1, 1, 1, 1, -1)),
    )

    splash_attn = BlockSparseAttn(metadata)
    vanilla_attn = VanillaAttn(metadata)

    for idx, (b, qs, ks, qh, kh) in enumerate(test_cases):
        d, vd = 128, 128
        print(
            f"Running test case {idx + 1}/{len(test_cases)}: b={b}, qs={qs}, ks={ks}, qh={qh}, kh={kh}, d={d}, vd={vd}"
        )
        key_q, key_k, key_v = jr.split(jr.PRNGKey(0), 3)

        query = jr.normal(key_q, (b, qs, qh, d), dtype=jnp.bfloat16)
        key = jr.normal(key_k, (b, ks, kh, d), dtype=jnp.bfloat16)
        value = jr.normal(key_v, (b, ks, kh, vd), dtype=jnp.bfloat16)
        mask_info = MaskInfo.from_random(b, qs, ks)
        splash_out = splash_attn(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            causal=False,
            sliding_window=None,
        ).attention_outputs
        vanilla_out = vanilla_attn(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            causal=False,
            sliding_window=None,
        ).attention_outputs
        is_close = jnp.allclose(splash_out, vanilla_out, atol=0.125)
        max_diff = jnp.max(jnp.abs(splash_out - vanilla_out))

        print(f"Test case {idx + 1} result: {'PASS' if is_close else 'FAIL'}")
        print(f"Maximum absolute difference: {max_diff}\n")
