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
"""EasyDeL operation adapter for eJKernel ragged GDN v2."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
from ejkernel.modules.operations.ragged_gated_delta_rule_v2 import (
    ragged_gated_delta_rule,
    ragged_gated_delta_rule_decode_only,
    ragged_gated_delta_rule_mixed_prefill,
    ragged_gated_delta_rule_v2_op,
    ragged_gdn_conv_decode_head_sharded,
    set_gdn_kernel_tile_policy,
)
from ejkernel.modules.operations.ragged_gated_delta_rule_v2 import (
    ragged_gated_delta_rule_v2 as _ejkernel_ragged_gated_delta_rule_v2,
)
from ejkernel.modules.operations.ragged_gated_delta_rule_v2 import (
    ragged_gated_delta_rule_v2_with_window_states as _ejkernel_ragged_gdn_v2_with_window_states,
)

from easydel.utils.helpers import check_bool_flag

from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField

_UNSET: tp.Final[object] = object()


def _normalize_ejkernel_platform(platform: object | None, *, keep_auto: bool = False) -> str | None:
    """Normalize an EasyDeL/eJKernel platform enum or string for eJKernel dispatch."""
    if platform is None:
        return None
    raw = str(getattr(platform, "value", platform)).strip().lower()
    if not raw:
        return None
    if raw in ("auto", "jax"):
        return "auto" if keep_auto else None
    return raw


@OperationRegistry.register
class RaggedGatedDeltaRule(OperationImpl):
    """Packed-inference GDN operation used by Qwen3 Next / eSurge paths."""

    impl_name = "ragged_gated_delta_rule_v2"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID

    def _resolve_runtime(
        self,
        tensor: jnp.ndarray,
        mesh: object,
        head_axis: object,
        platform: str | None = None,
    ):
        resolved_mesh = self.metadata.mesh if mesh is _UNSET else mesh
        if head_axis is _UNSET:
            mode = self.get_mode(query=jnp.expand_dims(tensor, 0), BTHD=False)
            shardings_bthd = self.metadata.get_shardings(mode, layout="bthd")
            resolved_head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
        else:
            resolved_head_axis = head_axis
        cfg = self.metadata.get_operation_config("ragged_gated_delta_rule_v2")
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            resolved_platform = "xla"
        elif platform is not None:
            resolved_platform = _normalize_ejkernel_platform(platform, keep_auto=True)
        elif _normalize_ejkernel_platform(getattr(cfg, "platform", None)) is not None:
            resolved_platform = None
        else:
            resolved_platform = _normalize_ejkernel_platform(getattr(self.metadata, "platform", None))
        return resolved_mesh, resolved_head_axis, cfg, resolved_platform

    @jax.named_scope("easydel-ragged-gated-delta-rule-native")
    def forward_native(
        self,
        mixed_qkv: jnp.ndarray,
        b: jnp.ndarray,
        a: jnp.ndarray,
        recurrent_state: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        has_initial_state: jnp.ndarray | None = None,
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        chunk_size: int = 64,
        use_qk_norm_in_gdn: bool = True,
        pre_sharded_mixed_qkv: bool = False,
        flat_tp_shard: bool = False,
        apply_silu_in_gdr: bool = False,
        use_recurrent_scan_prefill: bool = False,
        mask_initial_state: bool = False,
        mesh: object = _UNSET,
        head_axis: object = _UNSET,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run ragged GDN v2 through the public eJKernel operation."""
        resolved_mesh, resolved_head_axis, cfg, platform = self._resolve_runtime(mixed_qkv, mesh, head_axis)
        return _ejkernel_ragged_gated_delta_rule_v2(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            recurrent_state=recurrent_state,
            A_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            distribution=distribution,
            has_initial_state=has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            pre_sharded_mixed_qkv=pre_sharded_mixed_qkv,
            flat_tp_shard=flat_tp_shard,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=self.metadata.runtime_dtype,
            mesh=resolved_mesh,
            head_axis=resolved_head_axis,
            platform=platform,
            cfg=cfg,
        )

    def forward_with_window_states(
        self,
        mixed_qkv: jnp.ndarray,
        b: jnp.ndarray,
        a: jnp.ndarray,
        recurrent_state: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        window_positions: jnp.ndarray,
        window_valid: jnp.ndarray,
        has_initial_state: jnp.ndarray | None = None,
        *,
        num_base_slots: int,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        chunk_size: int = 64,
        use_qk_norm_in_gdn: bool = True,
        pre_sharded_mixed_qkv: bool = False,
        flat_tp_shard: bool = False,
        apply_silu_in_gdr: bool = False,
        use_recurrent_scan_prefill: bool = False,
        mask_initial_state: bool = False,
        mesh: object = _UNSET,
        head_axis: object = _UNSET,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Ragged GDN v2 plus the speculative-window state scan in one ``shard_map`` region."""
        resolved_mesh, resolved_head_axis, cfg, platform = self._resolve_runtime(mixed_qkv, mesh, head_axis)
        return _ejkernel_ragged_gdn_v2_with_window_states(
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            window_positions,
            window_valid,
            has_initial_state,
            num_base_slots=num_base_slots,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            pre_sharded_mixed_qkv=pre_sharded_mixed_qkv,
            flat_tp_shard=flat_tp_shard,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=self.metadata.runtime_dtype,
            mesh=resolved_mesh,
            head_axis=resolved_head_axis,
            platform=platform,
            cfg=cfg,
        )

    @jax.named_scope("easydel-ragged-gdn-conv-decode")
    def forward_conv_decode(
        self,
        conv_input: jnp.ndarray,
        b_raw: jnp.ndarray,
        a_raw: jnp.ndarray,
        conv_weight: jnp.ndarray,
        conv_pool: jnp.ndarray,
        recurrent_pool: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        token_slots: jnp.ndarray,
        token_init: jnp.ndarray,
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        use_qk_l2norm: bool = True,
        apply_silu: bool = True,
        conv_output_dtype: jax.typing.DTypeLike | None = None,
        out_dtype: jax.typing.DTypeLike = jnp.float32,
        pre_sharded: bool = False,
        mesh: object = _UNSET,
        head_axis: object = _UNSET,
        allow_axis_fallback: bool | None = None,
        platform: str | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run fused causal Conv1D + SiLU + L2Norm + GDN single-token decode."""
        resolved_mesh, resolved_head_axis, cfg, resolved_platform = self._resolve_runtime(
            conv_input, mesh, head_axis, platform
        )
        if platform is None and resolved_platform is None and not check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            resolved_platform = _normalize_ejkernel_platform(getattr(cfg, "platform", None))
        resolved_allow_axis_fallback = (
            (head_axis is not None) if allow_axis_fallback is None else bool(allow_axis_fallback)
        )
        return ragged_gdn_conv_decode_head_sharded(
            conv_input,
            b_raw,
            a_raw,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            token_slots,
            token_init,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            conv_output_dtype=conv_output_dtype,
            out_dtype=out_dtype,
            pre_sharded=pre_sharded,
            mesh=resolved_mesh,
            head_axis=resolved_head_axis,
            allow_axis_fallback=resolved_allow_axis_fallback,
            platform=tp.cast(tp.Any, resolved_platform),
        )


__all__ = (
    "RaggedGatedDeltaRule",
    "ragged_gated_delta_rule",
    "ragged_gated_delta_rule_decode_only",
    "ragged_gated_delta_rule_mixed_prefill",
    "ragged_gated_delta_rule_v2_op",
    "ragged_gdn_conv_decode_head_sharded",
    "set_gdn_kernel_tile_policy",
)
