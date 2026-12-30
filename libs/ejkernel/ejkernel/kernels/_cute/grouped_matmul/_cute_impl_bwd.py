# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Backward pass (``dlhs`` + ``drhs``) and ``jax.custom_vjp`` for CuTe Blackwell grouped matmul."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from ._cute_impl_fwd import (
    CuteGmmTileSpec,
    _apply_fuse_act_jax,
    grouped_matmul_cute_fwd,
    grouped_matmul_cute_gated_act_fwd,
)
from ._cute_kernels import (
    CuteGatedActBwdKernel,
    CuteGatedActMaskedBwdKernel,
    CuteGmmDrhsKernel,
    _build_cute_gmm_ffi_call,
    _get_persistent_num_sms,
    _normalize_cute_fuse_act,
    has_blackwell_cute_gmm_support,
)

_GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_CUBIC_COEFF = 0.044715


def _fuse_act_bwd_from_pre_jax(pre: jax.Array, dout: jax.Array, fuse_act: str) -> jax.Array:
    """Compute exact FP32 pre-activation gradient ``dL/d(pre)`` for supported ``fuse_act``."""
    pre_f32 = pre.astype(jnp.float32)
    dout_f32 = dout.astype(jnp.float32)
    if fuse_act == "relu2":
        return dout_f32 * (2.0 * jnp.maximum(pre_f32, 0.0))
    if fuse_act == "silu":
        sig = jax.nn.sigmoid(pre_f32)
        return dout_f32 * sig * (1.0 + pre_f32 * (1.0 - sig))
    if fuse_act == "gelu":
        inner = _GELU_SQRT_2_OVER_PI * (pre_f32 + _GELU_CUBIC_COEFF * pre_f32 * pre_f32 * pre_f32)
        t = jnp.tanh(inner)
        sech2 = 1.0 - t * t
        d_gelu = 0.5 * (1.0 + t) + 0.5 * pre_f32 * sech2 * _GELU_SQRT_2_OVER_PI * (
            1.0 + 3.0 * _GELU_CUBIC_COEFF * pre_f32 * pre_f32
        )
        return dout_f32 * d_gelu
    if fuse_act == "swiglu":
        gate, up = jnp.split(pre_f32, 2, axis=-1)
        sig = jax.nn.sigmoid(gate)
        silu_gate = gate * sig
        d_gate = dout_f32 * up * sig * (1.0 + gate * (1.0 - sig))
        d_up = dout_f32 * silu_gate
        return jnp.concatenate([d_gate, d_up], axis=-1)
    if fuse_act == "geglu":
        gate, up = jnp.split(pre_f32, 2, axis=-1)
        inner = _GELU_SQRT_2_OVER_PI * (gate + _GELU_CUBIC_COEFF * gate * gate * gate)
        t = jnp.tanh(inner)
        sech2 = 1.0 - t * t
        gelu_gate = 0.5 * gate * (1.0 + t)
        d_gelu = 0.5 * (1.0 + t) + 0.5 * gate * sech2 * _GELU_SQRT_2_OVER_PI * (
            1.0 + 3.0 * _GELU_CUBIC_COEFF * gate * gate
        )
        d_gate = dout_f32 * up * d_gelu
        d_up = dout_f32 * gelu_gate
        return jnp.concatenate([d_gate, d_up], axis=-1)
    raise ValueError(f"Unsupported fuse_act for CuTe backward: {fuse_act!r}")


@jax.named_scope("ejk_grouped_matmul_cute_gated_act_bwd")
def grouped_matmul_cute_gated_act_bwd(
    pre: jax.Array,
    dout: jax.Array,
    fuse_act: str,
    *,
    group_sizes: jax.Array | None = None,
) -> jax.Array:
    """Apply persistent 128-bit Blackwell CuTe SwiGLU/GeGLU backward when eligible, else JAX.

    Reads ``pre=[gate, up]`` and ``dout`` once and writes ``dpre=[d_gate, d_up]``
    directly into the concatenated ``[M, 2*I]`` output buffer, eliminating XLA's
    ``input_concatenate_fusion``. When ``group_sizes`` is provided, skips reads
    on unassigned capacity-padding tail rows and zeroes them with streaming
    128-bit stores.
    """
    dout_bf16 = dout if dout.dtype == jnp.bfloat16 else dout.astype(jnp.bfloat16)
    if (
        CuteGatedActBwdKernel is not None
        and has_blackwell_cute_gmm_support()
        and fuse_act in ("swiglu", "geglu")
        and pre.ndim == 2
        and dout_bf16.ndim == 2
        and pre.dtype == jnp.bfloat16
        and int(pre.shape[0]) > 0
        and int(pre.shape[0]) == int(dout_bf16.shape[0])
        and int(pre.shape[1]) == 2 * int(dout_bf16.shape[1])
        and (int(dout_bf16.shape[1]) % 8) == 0
        and int(dout_bf16.shape[1]) >= 8
    ):
        m_rows = int(dout_bf16.shape[0])
        i_cols = int(dout_bf16.shape[1])
        num_sms = _get_persistent_num_sms()
        pre_sd = jax.ShapeDtypeStruct((m_rows, 2 * i_cols), jnp.bfloat16)
        dout_sd = jax.ShapeDtypeStruct((m_rows, i_cols), jnp.bfloat16)
        if group_sizes is not None and CuteGatedActMaskedBwdKernel is not None:
            gs = jnp.asarray(group_sizes, dtype=jnp.int32)
            gs_sd = jax.ShapeDtypeStruct((int(gs.shape[0]),), jnp.int32)
            ffi_call = _build_cute_gmm_ffi_call(
                CuteGatedActMaskedBwdKernel(fuse_act=fuse_act, num_sms=num_sms),
                in_specs=(pre_sd, dout_sd, gs_sd),
                out_specs=(pre_sd,),
                tag=f"gated_mbwd_{fuse_act}_sm{num_sms}",
            )
            (dpre,) = ffi_call(pre, dout_bf16, gs)
            return dpre
        ffi_call = _build_cute_gmm_ffi_call(
            CuteGatedActBwdKernel(fuse_act=fuse_act, num_sms=num_sms),
            in_specs=(pre_sd, dout_sd),
            out_specs=(pre_sd,),
            tag=f"gated_bwd_{fuse_act}_sm{num_sms}",
        )
        (dpre,) = ffi_call(pre, dout_bf16)
        return dpre
    return _fuse_act_bwd_from_pre_jax(pre, dout, fuse_act).astype(jnp.bfloat16)


def _select_drhs_tile(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    *,
    transpose_rhs: bool = False,
    tiling: tuple[int, int, int] | None = None,
    cluster_n: int = 1,
) -> CuteGmmTileSpec:
    """Deterministically select a zero-spill Blackwell SM100+ tile spec for ``drhs``.

    Uses B300-verified adaptive tile selection:
    - Shallow per-expert reduction (``avg_rows < 1024``, e.g. Qwen4-MoE /
      Qwen4-Exp FSDP ``E=512, avg=640`` where 1-CTA ``128x256`` beat 2-CTA
      ``256x256`` by +7.9% to +8.7% on B300) OR shallow ``dm < 1024`` at
      ``avg_rows == 1024`` (e.g. Qwen3.5 FSDP ``dn_drhs dm=512`` where 1-CTA
      ``128x256`` beat 2-CTA ``256x256`` by +3.1%) OR narrow ``dm < 256`` with
      ``dn >= 256``: 1-CTA ``128x256`` (4 AB stages, dynamic scheduler) for
      zero cross-CTA sync overhead and finer work-stealing granularity.
    - Deep per-expert reduction (``dm >= 1024 and avg_rows >= 1024``, or
      ``dm >= 256 and avg_rows > 1024``, covering all EP=8 shapes, Kimi-K3
      FSDP, Qwen3.5 FSDP ``up_drhs``, and Nemotron 3.5 FSDP) with ``dn >= 256``:
      * When ``avg_rows >= 16384`` (per-expert activations exceed L2) and
        ``cdiv(dn, 128) * 128`` saves >=6% N-padding over ``256`` (e.g.
        Nemotron 3.5 EP=8 ``up_drhs dn=1856`` where 2-CTA ``256x128`` 8-stage
        measured +2.0% faster than ``256x256``): 2-CTA ``256x128`` (8 AB stages,
        4 TMEM stages).
      * When ``dn <= 2048`` and ``cdiv(dn, 192) * 192`` saves at least 15%
        padding over ``cdiv(dn, 256) * 256`` (e.g. ``dn == 384``): 2-CTA
        ``256x192`` (6 AB stages, ``bn_cta=96`` ``MN_SW64``).
      * Otherwise: 2-CTA ``256x256`` (6 AB stages, ``MN_SW128``, 225 KiB SMEM,
        +50% L2 TMA arithmetic intensity vs 1-CTA ``128x256``).
    - ``dn == 192``: 2-CTA ``256x192`` (6 AB stages, ``bn_cta=96`` ``MN_SW64``).
    - ``dn == 128``: 2-CTA ``256x128`` (8 AB stages, 4 TMEM stages, ``bn_cta=64``).
    """
    dm = n if transpose_rhs else k
    dn = k if transpose_rhs else n
    avg_rows = float(m) / float(max(1, num_groups))
    cn = int(cluster_n)

    if tiling is not None:
        tm, _, tn = tiling
        if tn == 128:
            if tm == 128:
                return CuteGmmTileSpec(
                    use_2cta=False,
                    bm_tile=128,
                    bn_tile=128,
                    bk=64,
                    ab_stages=6,
                    acc_stages=4,
                    panel_m=8,
                    dynamic_sched=True,
                    cluster_n=1,
                )
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=128,
                bk=64,
                ab_stages=8,
                acc_stages=4,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=cn,
            )
        if tn == 192:
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=192,
                bk=64,
                ab_stages=6,
                acc_stages=2,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=cn,
            )
        if tn >= 256:
            if tm == 128:
                return CuteGmmTileSpec(
                    use_2cta=False,
                    bm_tile=128,
                    bn_tile=256,
                    bk=64,
                    ab_stages=4,
                    acc_stages=2,
                    panel_m=8,
                    dynamic_sched=True,
                    cluster_n=1,
                )
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=256,
                bk=64,
                ab_stages=6,
                acc_stages=2,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=cn,
            )

    if dn >= 256:
        use_2cta_shape = (dm >= 1024 and avg_rows >= 1024.0) or (dm >= 256 and avg_rows > 1024.0)
        if not use_2cta_shape:
            return CuteGmmTileSpec(
                use_2cta=False,
                bm_tile=128,
                bn_tile=256,
                bk=64,
                ab_stages=4,
                acc_stages=2,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=1,
            )
        pad_128 = ((dn + 127) // 128) * 128
        pad_192 = ((dn + 191) // 192) * 192
        pad_256 = ((dn + 255) // 256) * 256
        if avg_rows >= 16384.0 and pad_128 * 106 <= pad_256 * 100:
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=128,
                bk=64,
                ab_stages=8,
                acc_stages=4,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=cn,
            )
        if dn <= 2048 and pad_192 * 115 <= pad_256 * 100:
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=192,
                bk=64,
                ab_stages=6,
                acc_stages=2,
                panel_m=8,
                dynamic_sched=True,
                cluster_n=cn,
            )
        return CuteGmmTileSpec(
            use_2cta=True,
            bm_tile=256,
            bn_tile=256,
            bk=64,
            ab_stages=6,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
            cluster_n=cn,
        )
    if dn == 192:
        return CuteGmmTileSpec(
            use_2cta=True,
            bm_tile=256,
            bn_tile=192,
            bk=64,
            ab_stages=6,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
            cluster_n=cn,
        )
    return CuteGmmTileSpec(
        use_2cta=True,
        bm_tile=256,
        bn_tile=128,
        bk=64,
        ab_stages=8,
        acc_stages=4,
        panel_m=8,
        dynamic_sched=True,
        cluster_n=cn,
    )


@jax.named_scope("ejk_grouped_matmul_cute_drhs")
def grouped_matmul_cute_drhs(
    lhs: jax.Array,
    dout: jax.Array,
    group_sizes: jax.Array,
    *,
    num_groups: int,
    transpose_rhs: bool = False,
    tiling: tuple[int, int, int] | None = None,
    cluster_n: int = 1,
    dynamic_sched: bool | None = None,
    use_reg_reconfig: bool = False,
    prepack_epi: bool = True,
    panel_m: int | None = None,
) -> jax.Array:
    """Execute the persistent Blackwell SM100+ CuTe weight-gradient ``drhs`` kernel.

    Computes ``dRHS[g] = LHS[g_rows]^T @ dY[g_rows]`` (or
    ``dY[g_rows]^T @ LHS[g_rows]`` when ``transpose_rhs=True``), handling
    arbitrary ragged ``group_sizes`` via async Warp-7 128-bit ``STS.128``
    SMEM tail-row zeroing and zero-writing empty experts.

    Args:
        lhs: Input activations of shape ``[m, k]`` in ``bfloat16``.
        dout: Output gradients of shape ``[m, n]`` in ``bfloat16``.
        group_sizes: Per-group row counts of shape ``[num_groups_or_shards]``.
        num_groups: Number of expert groups in the weight tensor.
        transpose_rhs: If ``True``, returns ``[num_groups, n, k]`` instead of
            ``[num_groups, k, n]``.
        tiling: Optional concrete ``(tm, tk, tn)`` tile override for ``drhs``.
        cluster_n: Cluster size along the N axis (``1`` default, ``2`` for
            4-CTA ``cluster=(2, 2, 1)`` A-operand TMA multicast).
        dynamic_sched: Optional override for persistent work scheduling.
        use_reg_reconfig: Whether to emit ``setmaxnreg`` reconfiguration
            (default ``False``: 256 threads fit full 255 regs/thr on SM100).
        prepack_epi: Whether to pre-pack FP32 accumulators into BF16x2 in registers
            before waiting on TMA store drain (default ``True`` on ``drhs``).
        panel_m: Optional override for M-panel swizzle height.

    Returns:
        Weight gradients of shape ``[num_groups, n, k]`` if ``transpose_rhs``
        else ``[num_groups, k, n]``, in ``bfloat16``.
    """
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(dout.shape[1])
    g = int(num_groups)

    spec = _select_drhs_tile(m, k, n, g, transpose_rhs=bool(transpose_rhs), tiling=tiling, cluster_n=cluster_n)
    eff_dyn = spec.dynamic_sched if dynamic_sched is None else bool(dynamic_sched)
    eff_panel_m = spec.panel_m if panel_m is None else max(1, int(panel_m))
    eff_reg_cfg = bool(use_reg_reconfig)
    eff_prepack = bool(prepack_epi)
    num_sms = _get_persistent_num_sms()
    kernel_obj = CuteGmmDrhsKernel(
        use_2cta=spec.use_2cta,
        cluster_n=spec.cluster_n,
        bm_tile=spec.bm_tile,
        bn_tile=spec.bn_tile,
        bk_red=spec.bk,
        ab_stages=spec.ab_stages,
        acc_stages=spec.acc_stages,
        panel_m=eff_panel_m,
        dynamic_sched=eff_dyn,
        use_reg_reconfig=eff_reg_cfg,
        prepack_epi=eff_prepack,
        num_sms=num_sms,
    )

    dm = n if transpose_rhs else k
    dn = k if transpose_rhs else n
    num_m_tiles = (dm + spec.bm_tile - 1) // spec.bm_tile
    num_n_tiles = (dn + spec.bn_tile - 1) // spec.bn_tile
    num_n_work = (num_n_tiles + kernel_obj.cluster_n - 1) // kernel_obj.cluster_n
    exp_work = max(1, num_m_tiles * num_n_work)

    x_sd = jax.ShapeDtypeStruct((m, dm), jnp.bfloat16)
    y_sd = jax.ShapeDtypeStruct((m, dn), jnp.bfloat16)
    gs_sd = jax.ShapeDtypeStruct((g,), jnp.int32)
    tile_mn_sd = jax.ShapeDtypeStruct((exp_work,), jnp.int32)
    meta_sd = jax.ShapeDtypeStruct((4,), jnp.int32)
    w_sd = jax.ShapeDtypeStruct((g, dm, dn), jnp.bfloat16)

    tag = (
        f"drhs_c{kernel_obj.cluster_m}x{kernel_obj.cluster_n}_bm{spec.bm_tile}_bn{spec.bn_tile}"
        f"_s{spec.ab_stages}_a{spec.acc_stages}_pm{eff_panel_m}"
        f"_dyn{int(eff_dyn)}_rc{int(eff_reg_cfg)}_pp{int(eff_prepack)}_tr{int(transpose_rhs)}_sm{kernel_obj.grid_ctas}"
    )
    ffi_call = _build_cute_gmm_ffi_call(
        kernel_obj,
        in_specs=(x_sd, y_sd, gs_sd),
        out_specs=(gs_sd, gs_sd, gs_sd, tile_mn_sd, meta_sd, w_sd),
        tag=tag,
    )
    gs = jnp.asarray(group_sizes, dtype=jnp.int32)[:g]
    x_in, y_in = (dout, lhs) if transpose_rhs else (lhs, dout)
    _, _, _, _, _, out_w = ffi_call(x_in, y_in, gs)
    return out_w


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _grouped_matmul_cute_vjp(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    fuse_act: str | None,
) -> jax.Array:
    """Differentiable CuTe grouped matmul primal with static-only ``nondiff_argnums``."""
    return grouped_matmul_cute_fwd(
        lhs,
        rhs,
        group_sizes,
        transpose_rhs=transpose_rhs,
        fuse_act=fuse_act,
        tiling=tiling,
    )


def _grouped_matmul_cute_fwd_rule(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    fuse_act: str | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]]:
    """Custom VJP forward rule with zero extra HBM storage for ``fuse_act="relu2"``."""
    if fuse_act is None:
        out = grouped_matmul_cute_fwd(
            lhs,
            rhs,
            group_sizes,
            transpose_rhs=transpose_rhs,
            fuse_act=None,
            tiling=tiling,
        )
        return out, (lhs, rhs, group_sizes, None)

    if fuse_act == "relu2":
        # y = relu(z)^2 >= 0 uniquely determines relu(z) = sqrt(y), so d/dz = 2*sqrt(y)
        # without saving a separate pre-activation buffer in HBM.
        out = grouped_matmul_cute_fwd(
            lhs,
            rhs,
            group_sizes,
            transpose_rhs=transpose_rhs,
            fuse_act="relu2",
            tiling=tiling,
        )
        out = jax.ad_checkpoint.checkpoint_name(out, "moe_up_fwd")
        return out, (lhs, rhs, group_sizes, out)

    pre = grouped_matmul_cute_fwd(
        lhs,
        rhs,
        group_sizes,
        transpose_rhs=transpose_rhs,
        fuse_act=None,
        tiling=tiling,
    )
    pre = jax.ad_checkpoint.checkpoint_name(pre, "moe_up_fwd")
    if fuse_act in ("swiglu", "geglu"):
        gs_g = jnp.asarray(group_sizes, dtype=jnp.int32)[: int(rhs.shape[0])]
        out = grouped_matmul_cute_gated_act_fwd(pre, fuse_act, group_sizes=gs_g)
    else:
        out = _apply_fuse_act_jax(pre, fuse_act).astype(jnp.bfloat16)
    return out, (lhs, rhs, group_sizes, pre)


def _grouped_matmul_cute_bwd_rule(
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    fuse_act: str | None,
    residual: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
    dout: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
    """Custom VJP backward rule computing ``(dlhs, drhs, None)`` via native CuTe kernels."""
    _ = tiling
    lhs, rhs, group_sizes, saved = residual
    if fuse_act is None:
        dout_cast = dout.astype(jnp.bfloat16)
    elif fuse_act == "relu2":
        assert saved is not None
        y_f32 = jnp.maximum(saved.astype(jnp.float32), 0.0)
        dout_cast = (dout.astype(jnp.float32) * (2.0 * jnp.sqrt(y_f32))).astype(jnp.bfloat16)
    elif fuse_act in ("swiglu", "geglu"):
        assert saved is not None
        gs_g = jnp.asarray(group_sizes, dtype=jnp.int32)[: int(rhs.shape[0])]
        dout_cast = grouped_matmul_cute_gated_act_bwd(saved, dout, fuse_act, group_sizes=gs_g)
    else:
        assert saved is not None
        dout_cast = _fuse_act_bwd_from_pre_jax(saved, dout, fuse_act).astype(jnp.bfloat16)

    dlhs = grouped_matmul_cute_fwd(
        dout_cast,
        rhs,
        group_sizes,
        transpose_rhs=not transpose_rhs,
        fuse_act=None,
        tiling=None,
    )
    drhs = grouped_matmul_cute_drhs(
        lhs,
        dout_cast,
        group_sizes,
        num_groups=int(rhs.shape[0]),
        transpose_rhs=transpose_rhs,
    )
    return dlhs, drhs, None


_grouped_matmul_cute_vjp.defvjp(_grouped_matmul_cute_fwd_rule, _grouped_matmul_cute_bwd_rule)


def grouped_matmul_cute(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    tiling: tuple[int, int, int] | None = None,
    transpose_rhs: bool = False,
    fuse_act: str | None = None,
) -> jax.Array:
    """Execute differentiable Blackwell SM100+ CuTe grouped matmul via ``jax.custom_vjp``."""
    canonical_act, act_mode, _ = _normalize_cute_fuse_act(fuse_act)
    if act_mode < 0:
        raise ValueError(f"CuTe grouped matmul does not support fuse_act={fuse_act!r}.")
    return _grouped_matmul_cute_vjp(
        lhs,
        rhs,
        jnp.asarray(group_sizes, dtype=jnp.int32),
        tiling,
        bool(transpose_rhs),
        canonical_act,
    )


__all__ = (
    "_fuse_act_bwd_from_pre_jax",
    "_grouped_matmul_cute_vjp",
    "_select_drhs_tile",
    "grouped_matmul_cute",
    "grouped_matmul_cute_drhs",
)
