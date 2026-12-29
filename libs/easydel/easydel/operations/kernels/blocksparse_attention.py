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

"""Splash / Block-Sparse Attention operation adapter over eJKernel ``blocksparse_attention``."""

from __future__ import annotations

import typing as tp

import jax
from eformer.loggings import get_logger
from ejkernel.callib import has_tilelang_ffi_support  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.callib._cute_ffi import has_cute_ffi_support  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules import BlockSparseAttentionConfig, blocksparse_attention  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.ops import BwdParams, FwdParams  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float

from easydel.caching.transformer import TransformerMetadata
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationCapabilities, OperationRegistry
from ._dense_common import BaseDenseAttentionOp, cfg_field_str
from .vanilla_attention import VanillaAttn

logger = get_logger("EasyDeL-BlockSparseAttn")


def _is_cute_fa4_blocksparse_ok(
    *,
    query: Array,
    key: Array,
    value: Array,
    eff_dtype: tp.Any,
    mask_info: MaskInfo | None,
    sliding_window: int | tuple[int, int] | None,
    logits_soft_cap: float | None,
    softmax_aux: Array | None,
    require_large_dim: bool,
) -> bool:
    """Return True iff this call genuinely qualifies for Blackwell SM100 CuTe FA4."""
    if not has_cute_ffi_support():
        return False
    query_length, key_length = int(query.shape[1]), int(key.shape[1])
    query_dim, value_dim = int(query.shape[-1]), int(value.shape[-1])
    if require_large_dim and max(query_dim, value_dim) <= 128:
        return False
    if mask_info is not None:
        is_trivial_all_valid = (
            getattr(mask_info, "_attention_mask", None) is None
            and bool(getattr(mask_info, "all_valid", False))
            and not bool(getattr(mask_info, "causal_mask_baked_in", False))
            and not bool(getattr(mask_info, "sliding_window_baked_in", False))
            and not bool(getattr(mask_info, "chunked_mask_baked_in", False))
            and not bool(getattr(mask_info, "token_type_ids_baked_in", False))
            and getattr(mask_info, "q_positions", None) is None
            and getattr(mask_info, "kv_positions", None) is None
            and query_length == key_length
        )
        if not is_trivial_all_valid:
            return False
    try:
        from ejkernel.kernels._cute.flash_attention._sm100_fa4 import is_cute_fa4_eligible
    except Exception:
        return False
    return is_cute_fa4_eligible(
        dtype=eff_dtype,
        head_dim_qk=query_dim,
        head_dim_v=value_dim,
        num_heads=int(query.shape[2]),
        num_kv_heads=int(key.shape[2]),
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        softmax_aux=softmax_aux,
    )


def _extract_block_size(cfg_obj: tp.Any, *field_names: str) -> int | None:
    if cfg_obj is None:
        return None
    for field_name in field_names:
        val = getattr(cfg_obj, field_name, None)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
    return None


@OperationRegistry.register
class BlockSparseAttn(BaseDenseAttentionOp):
    """Pallas/TileLang/Triton Splash / Block-Sparse Attention adapter registered as ``"blocksparse"``."""

    impl_name = "blocksparse"
    requirements_name = "splash"
    capabilities = OperationCapabilities(accepts_return_attention_weights=True, supports_prefix_shared=True)

    def forward_native(
        self,
        query: Float[Array, "batch seq_len num_heads head_dim"],
        key: Float[Array, "batch kv_len kv_num_heads head_dim"],
        value: Float[Array, "batch kv_len kv_num_heads vhead_dim"],
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa: F821
        mask_info: MaskInfo | None = None,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
        fused_backward: bool = False,
        cache_metadata: TransformerMetadata | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Perform Splash/Block-Sparse Attention with automatic fallback to :class:`VanillaAttn`."""

        def _vanilla_fallback() -> AttentionOutput:
            fallback_kwargs = {**ignore, "allow_memory_efficient_fallback": False}
            return VanillaAttn(self.metadata)(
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

        query_length, key_length = query.shape[1], key.shape[1]
        query_dim, key_dim, value_dim = query.shape[-1], key.shape[-1], value.shape[-1]
        if query_dim != key_dim:
            return _vanilla_fallback()

        backend = jax.default_backend()
        is_tpu, is_gpu = backend == "tpu", backend == "gpu"
        blocksparse_cfg = self.metadata.get_operation_config("blocksparse")
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        cfg_plat = "xla" if force_xla else cfg_field_str(blocksparse_cfg, "platform")
        gpu_cute_ok = (
            is_gpu
            and cfg_plat in ("auto", "cute")
            and _is_cute_fa4_blocksparse_ok(
                query=query,
                key=key,
                value=value,
                eff_dtype=getattr(self.metadata, "runtime_dtype", query.dtype),
                mask_info=mask_info,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                softmax_aux=softmax_aux,
                require_large_dim=(cfg_plat == "auto"),
            )
        )
        gpu_tilelang_ok = is_gpu and ((has_tilelang_ffi_support() and cfg_plat in ("auto", "tilelang")) or gpu_cute_ok)

        # Native TileLang (and Triton/XLA) on GPU support ``query_dim != value_dim``
        # directly; only TPU Pallas and legacy CUDA C++ require matching Q/V dims.
        if query_dim != value_dim and (not is_gpu or cfg_plat == "cuda"):
            return _vanilla_fallback()

        if blocksparse_cfg is None and is_tpu:
            q_blk = 1024 if query_length % 1024 == 0 else 512
            k_blk_fwd = 1024 if key_length % 1024 == 0 else 512
            k_blk_bwd = 512 if (query_dim >= 256 or key_length % 1024 != 0) else 1024
            blocksparse_cfg = BlockSparseAttentionConfig(
                fwd_params=FwdParams(q_blocksize=q_blk, kv_blocksize=k_blk_fwd),
                bwd_params=BwdParams(q_blocksize=q_blk, kv_blocksize=k_blk_bwd),
            )

        base_cfg = self.metadata.base_config
        q_block = _extract_block_size(
            blocksparse_cfg, "q_block_size", "block_size_q", "blocksize_q"
        ) or _extract_block_size(base_cfg, "q_block_size", "block_size_q", "blocksize_q")
        k_block = _extract_block_size(
            blocksparse_cfg, "k_block_size", "block_size_k", "blocksize_k"
        ) or _extract_block_size(base_cfg, "k_block_size", "block_size_k", "blocksize_k")
        # Native TileLang blocksparse attention on GPU supports arbitrary unaligned
        # sequence lengths (no 512-token TPU Pallas block-divisibility requirement).
        bad_blocks = (not gpu_tilelang_ok) and (
            (q_block is not None and q_block > 0 and query_length % q_block != 0)
            or (k_block is not None and k_block > 0 and key_length % k_block != 0)
        )
        gpu_unaligned_dim = is_gpu and (not gpu_tilelang_ok) and (query_dim % 16 != 0 or value_dim % 16 != 0)
        if (is_tpu and query_length == 1) or gpu_unaligned_dim or bad_blocks:
            if bad_blocks:
                logger.warning(
                    "Falling back to vanilla attention due to incompatible block-sparse shape "
                    "(q_seq_len=%s, k_seq_len=%s, q_block_size=%s, k_block_size=%s).",
                    query_length,
                    key_length,
                    q_block,
                    k_block,
                )
            return _vanilla_fallback()

        sp_mode = cfg_field_str(blocksparse_cfg, "sequence_parallel_mode")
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

        def _ulysses_ok(sp_factor: int, _tp: int, local_q: int, _local_kv: int) -> bool:
            if sp_mode == "native":
                return False
            if local_q % sp_factor == 0:
                return True
            return (
                is_tpu
                and cfg_plat in ("auto", "pallas")
                and not has_raw_pos_without_seg
                and query_length % sp_factor == 0
                and (query_length // sp_factor) >= 128
                and (query_length // sp_factor) % 128 == 0
                and query_dim >= 128
                and query_dim % 128 == 0
                and value_dim >= 128
                and value_dim % 128 == 0
            )

        seq_axis_name = self.metadata.sequence_axis_name
        plan = self.prepare_dense_attention(
            query,
            key,
            value,
            layout="bhtd",
            softmax_scale=softmax_scale,
            causal=causal,
            softmax_aux=softmax_aux,
            mask_info=mask_info,
            qkv_mni_sharding=True,
            allow_sp=(query_length != 1 and query_length == key_length and seq_axis_name is not None),
            sp_eligibility_fn=_ulysses_ok,
        )

        outputs_bhtd = blocksparse_attention(
            plan.query,
            plan.key,
            plan.value,
            plan.softmax_aux,
            None,
            mask_info=plan.mask_info,
            logits_soft_cap=logits_soft_cap,
            softmax_scale=plan.softmax_scale,
            sliding_window=sliding_window,
            causal=plan.causal,
            fused_backward=fused_backward,
            platform="xla" if force_xla else None,
            cfg=blocksparse_cfg,
            mesh=self.metadata.mesh,
            out_specs=plan.output_sharding,
            in_specs=(
                plan.query_sharding,
                plan.key_sharding,
                plan.value_sharding,
                plan.softmax_aux_sharding,
                PartitionSpec(None),
            ),
            sequence_axis_name=seq_axis_name if plan.sp_active else None,
        )
        return AttentionOutput(
            attention_weights=None,
            attention_outputs=self.constrain_bthd_output(outputs_bhtd, plan.shardings, from_bhtd=True),
        )
