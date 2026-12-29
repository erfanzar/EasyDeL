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

"""Forward execution and deterministic tile selection for CuTe Blackwell grouped matmul."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ._cute_kernels import (
    CuteGmmFwdKernel,
    _build_cute_gmm_ffi_call,
    _get_persistent_num_sms,
    _normalize_cute_fuse_act,
)

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]


@dataclass(frozen=True)
class CuteGmmTileSpec:
    """Deterministic Blackwell SM100+ tile and pipeline specification."""

    use_2cta: bool
    bm_tile: int
    bn_tile: int
    bk: int
    ab_stages: int
    acc_stages: int
    panel_m: int = 8
    dynamic_sched: bool = True


def _resolve_tiling_hint(
    tiling: tuple[int, int, int] | LutFn | None,
    m: int,
    k: int,
    n: int,
) -> tuple[int, int, int] | None:
    """Resolve an optional ``(tm, tk, tn)`` tuple or lookup callback into a concrete hint."""
    if tiling is None:
        return None
    if callable(tiling):
        resolved = tiling(m, k, n)
        if resolved is None:
            return None
        tm, tk, tn = resolved
    else:
        tm, tk, tn = tiling
    if int(tm) <= 0 or int(tk) <= 0 or int(tn) <= 0:
        return None
    return (int(tm), int(tk), int(tn))


def _apply_fuse_act_jax(x: jax.Array, fuse_act: str) -> jax.Array:
    """Apply supported FP32 fused activations in JAX (for VJP pre-act and XLA fallback)."""
    xf = x.astype(jnp.float32)
    if fuse_act == "relu2":
        r = jnp.maximum(xf, 0.0)
        return r * r
    if fuse_act == "silu":
        return jax.nn.silu(xf)
    if fuse_act == "gelu":
        return jax.nn.gelu(xf, approximate=True)
    if fuse_act == "swiglu":
        gate, up = jnp.split(xf, 2, axis=-1)
        return jax.nn.silu(gate) * up
    if fuse_act == "geglu":
        gate, up = jnp.split(xf, 2, axis=-1)
        return jax.nn.gelu(gate, approximate=True) * up
    raise ValueError(f"Unsupported fuse_act: {fuse_act!r}")


def _select_fwd_tile(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    tiling: tuple[int, int, int] | None = None,
) -> CuteGmmTileSpec:
    """Deterministically select a zero-spill Blackwell SM100+ tile spec for FWD/dLHS.

    Minimizes N-tile padding waste across MoE shapes:
    - ``n == 128``: 2-CTA ``256x128`` (7 AB stages, 4 TMEM stages).
    - ``cdiv(n, 192) * 192 < cdiv(n, 256) * 256`` (e.g. Nemotron 3.5 ``N=1856`` and
      ``N=2688``): 2-CTA ``256x192`` (6 AB stages, 2 TMEM stages).
    - Otherwise (e.g. ``N=2048``, ``N=3712``): 2-CTA ``256x256`` (6 AB stages, 2 TMEM stages).
    """
    _ = m, k, num_groups
    if tiling is not None:
        tm, _, tn = tiling
        if tn == 128:
            if tm == 128:
                return CuteGmmTileSpec(
                    use_2cta=False,
                    bm_tile=128,
                    bn_tile=128,
                    bk=64,
                    ab_stages=5,
                    acc_stages=4,
                    panel_m=8,
                    dynamic_sched=True,
                )
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=128,
                bk=64,
                ab_stages=7,
                acc_stages=4,
                panel_m=8,
                dynamic_sched=True,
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
            )
        if tn >= 256:
            return CuteGmmTileSpec(
                use_2cta=True,
                bm_tile=256,
                bn_tile=256,
                bk=64,
                ab_stages=6,
                acc_stages=2,
                panel_m=8,
                dynamic_sched=True,
            )

    if n == 128:
        return CuteGmmTileSpec(
            use_2cta=True,
            bm_tile=256,
            bn_tile=128,
            bk=64,
            ab_stages=7,
            acc_stages=4,
            panel_m=8,
            dynamic_sched=True,
        )

    pad_256 = ((n + 255) // 256) * 256
    pad_192 = ((n + 191) // 192) * 192
    if pad_192 < pad_256:
        return CuteGmmTileSpec(
            use_2cta=True,
            bm_tile=256,
            bn_tile=192,
            bk=64,
            ab_stages=6,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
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
    )


@jax.named_scope("ejk_grouped_matmul_cute_fwd")
def grouped_matmul_cute_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    transpose_rhs: bool = False,
    fuse_act: str | None = None,
    tiling: tuple[int, int, int] | None = None,
) -> jax.Array:
    """Execute the persistent Blackwell SM100+ CuTe grouped matmul forward/``dlhs`` kernel.

    Args:
        lhs: Input activations of shape ``[m, k]`` in ``bfloat16``.
        rhs: Per-group weights of shape ``[num_groups, k, n]`` (or
            ``[num_groups, n, k]`` when ``transpose_rhs=True``) in ``bfloat16``.
        group_sizes: Group token counts of shape ``[num_groups_or_shards]``.
        transpose_rhs: Whether ``rhs`` is stored transposed as ``[num_groups, n, k]``.
        fuse_act: Optional fused FP32 epilogue activation (``None``, ``"relu2"``,
            ``"silu"``, or ``"gelu"``).
        tiling: Optional concrete ``(tm, tk, tn)`` hint.

    Returns:
        Output matrix of shape ``[m, n]`` in ``bfloat16``.
    """
    canonical_act, act_mode, is_gated = _normalize_cute_fuse_act(fuse_act)
    if act_mode < 0:
        raise ValueError(f"CuTe grouped matmul forward does not support fuse_act={fuse_act!r}.")
    if is_gated:
        pre = grouped_matmul_cute_fwd(
            lhs,
            rhs,
            group_sizes,
            transpose_rhs=transpose_rhs,
            fuse_act=None,
            tiling=tiling,
        )
        return _apply_fuse_act_jax(pre, canonical_act).astype(jnp.bfloat16)

    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])

    spec = _select_fwd_tile(m, k, n, num_groups, tiling=tiling)
    num_sms = _get_persistent_num_sms()
    kernel_obj = CuteGmmFwdKernel(
        transpose_rhs=bool(transpose_rhs),
        fuse_act=canonical_act,
        use_2cta=spec.use_2cta,
        bm_tile=spec.bm_tile,
        bn_tile=spec.bn_tile,
        bk=spec.bk,
        ab_stages=spec.ab_stages,
        acc_stages=spec.acc_stages,
        panel_m=spec.panel_m,
        dynamic_sched=spec.dynamic_sched,
        num_sms=num_sms,
    )

    num_n_tiles = (n + spec.bn_tile - 1) // spec.bn_tile
    max_m_tiles = max(1, ((m + spec.bm_tile - 1) // spec.bm_tile) + num_groups)
    max_total_work = max(1, max_m_tiles * num_n_tiles)

    a_sd = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
    b_shape = (num_groups, n, k) if transpose_rhs else (num_groups, k, n)
    b_sd = jax.ShapeDtypeStruct(b_shape, jnp.bfloat16)
    gs_sd = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    tile_sd = jax.ShapeDtypeStruct((max_m_tiles,), jnp.int32)
    work_sd = jax.ShapeDtypeStruct((max_total_work,), jnp.int32)
    meta_sd = jax.ShapeDtypeStruct((4,), jnp.int32)
    c_sd = jax.ShapeDtypeStruct((m, n), jnp.bfloat16)

    act_tag = canonical_act if canonical_act is not None else "none"
    tag = (
        f"fwd_c{kernel_obj.cluster_m}_bm{spec.bm_tile}_bn{spec.bn_tile}_s{spec.ab_stages}_a{spec.acc_stages}"
        f"_dyn{int(spec.dynamic_sched)}_tr{int(transpose_rhs)}_{act_tag}_sm{kernel_obj.grid_ctas}"
    )
    ffi_call = _build_cute_gmm_ffi_call(
        kernel_obj,
        in_specs=(a_sd, b_sd, gs_sd),
        out_specs=(tile_sd, tile_sd, tile_sd, work_sd, meta_sd, c_sd),
        tag=tag,
    )
    gs = jnp.asarray(group_sizes, dtype=jnp.int32)[:num_groups]
    _, _, _, _, _, out = ffi_call(lhs, rhs, gs)
    return out


__all__ = (
    "CuteGmmTileSpec",
    "LutFn",
    "_apply_fuse_act_jax",
    "_resolve_tiling_hint",
    "_select_fwd_tile",
    "grouped_matmul_cute_fwd",
)
