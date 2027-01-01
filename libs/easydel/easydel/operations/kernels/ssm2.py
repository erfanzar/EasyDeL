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

"""SSM2 (Mamba2-style) Selective State Space operation for EasyDeL."""

from __future__ import annotations

import math
import typing as tp

import jax
import jax.numpy as jnp
from eformer.pytree import auto_pytree
from ejkernel.modules import state_space_v2  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.modules.operations.configs import StateSpaceV2Config  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax.sharding import AxisType, PartitionSpec
from jaxtyping import Array, Float
from spectrax import common_types

from easydel.caching import RecurrentCacheView
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.layers._gpu_dispatch import array_sharding
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField

_EXP_CLAMP_MAX: float = 80.0


def _single_step_ssm2_fwd(
    x: Float[Array, "batch num_heads head_dim"],
    A: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "batch n_groups ssm_state_size"],
    C: Float[Array, "batch n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "batch num_heads"],
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"],
    n_groups: int = 1,
) -> tuple[Float[Array, "batch num_heads head_dim"], Float[Array, "batch num_heads head_dim ssm_state_size"]]:
    """Single-step SSM2 (Mamba2) forward pass."""
    heads_per_group = x.shape[1] // n_groups
    dA = jnp.exp(dt[:, :, None, None] * A[None, :, None, None])
    B_exp = jnp.repeat(B, heads_per_group, axis=1)
    C_exp = jnp.repeat(C, heads_per_group, axis=1)
    dBx = x[:, :, :, None] * (dt[:, :, None, None] * B_exp[:, :, None, :])
    ssm_state_new = dA * ssm_state + dBx
    y = jnp.sum(C_exp[:, :, None, :] * ssm_state_new, axis=-1) + D[None, :, None] * x
    return y, ssm_state_new


def packed_ssm2_fwd(
    x: Float[Array, "slots width num_heads head_dim"],
    A_real: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "slots width n_groups ssm_state_size"],
    C: Float[Array, "slots width n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "slots width num_heads"],
    valid: Array,
    ssm_state: Float[Array, "slots num_heads head_dim ssm_state_size"],
    n_groups: int = 1,
) -> tuple[Float[Array, "slots width num_heads head_dim"], Float[Array, "slots num_heads head_dim ssm_state_size"]]:
    """Run SSM2 over slot-major packed grids, leaving padding states unchanged."""

    def step(state, values):
        x_t, b_t, c_t, dt_t, is_valid = values
        y, updated = _single_step_ssm2_fwd(x_t, A_real, b_t, c_t, D, dt_t, state, n_groups)
        return jnp.where(is_valid[:, None, None, None], updated, state), jnp.where(
            is_valid[:, None, None], y, jnp.zeros_like(y)
        )

    final_state, outputs = jax.lax.scan(
        step, ssm_state.astype(jnp.float32), tuple(v.swapaxes(0, 1) for v in (x, B, C, dt, valid))
    )
    return outputs.swapaxes(0, 1), final_state


_packed_ssm2_fwd = packed_ssm2_fwd


def _segmented_ssm2_fwd(
    x: Float[Array, "batch seq_len num_heads head_dim"],
    A_real: Float[Array, "num_heads"],  # noqa: F821
    B: Float[Array, "batch seq_len n_groups ssm_state_size"],
    C: Float[Array, "batch seq_len n_groups ssm_state_size"],
    D: Float[Array, "num_heads"],  # noqa: F821
    dt: Float[Array, "batch seq_len num_heads"],
    segment_ids: Array,
    *,
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None,
    n_groups: int = 1,
) -> tuple[Float[Array, "batch seq_len num_heads head_dim"], Float[Array, "batch num_heads head_dim ssm_state_size"]]:
    """Continue the first document's state, resetting only subsequent packed runs."""
    batch_size, seq_len, num_heads, head_dim = x.shape
    segment_ids = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
    state0 = (
        jnp.zeros((batch_size, num_heads, head_dim, B.shape[-1]), dtype=jnp.float32)
        if ssm_state is None
        else ssm_state.astype(jnp.float32)
    )

    def _step(carry, step_inputs):
        state, prev_segment, seen = carry
        x_t, b_t, c_t, dt_t, segment_t = step_inputs
        valid = segment_t >= 0
        state = jnp.where(
            (valid & seen & (segment_t != prev_segment))[:, None, None, None], jnp.zeros_like(state), state
        )
        y_t, next_state = _single_step_ssm2_fwd(
            x=x_t, A=A_real, B=b_t, C=c_t, D=D, dt=dt_t, ssm_state=state, n_groups=n_groups
        )
        y_t = jnp.where(valid[:, None, None], y_t, jnp.zeros_like(y_t))
        next_state = jnp.where(valid[:, None, None, None], next_state, state)
        return (next_state, jnp.where(valid, segment_t, -1), seen | valid), y_t

    (final_state, _, _), outputs = jax.lax.scan(
        _step,
        (state0, jnp.full((batch_size,), -1, dtype=segment_ids.dtype), jnp.zeros((batch_size,), dtype=jnp.bool_)),
        tuple(v.swapaxes(0, 1) for v in (x, B, C, dt, segment_ids)),
    )
    return outputs.swapaxes(0, 1), final_state


def _sanitize_explicit_axis_entry(mesh: tp.Any, entry: tp.Any, array: Array, axis_dim: int) -> tp.Any:
    axis_types = getattr(mesh, "axis_types", None)
    if entry is None or axis_types is None:
        return entry
    axis_names = getattr(mesh, "axis_names", ())
    spec = getattr(array_sharding(array), "spec", None)
    ae = spec[axis_dim] if (spec is not None and len(spec) > axis_dim) else None
    arr_axes = set(ae) if isinstance(ae, tuple) else ({ae} if ae is not None else set())
    names = (entry,) if isinstance(entry, str) else (entry if isinstance(entry, tuple) else ())
    kept = tuple(
        a
        for a in names
        if a is not None
        and (a not in axis_names or axis_types[axis_names.index(a)] != AxisType.Explicit or a in arr_axes)
    )
    return None if not kept else (kept[0] if len(kept) == 1 else kept)


def _apply_ssm2_output_gate(
    y: Array, gate: Array | None, *, use_gated_rmsnorm: bool, rmsnorm_eps: float, head_axis_name: tp.Any = None
) -> Array:
    if gate is None:
        return y
    flat_y = y.reshape(*y.shape[:2], -1).astype(jnp.float32)
    if use_gated_rmsnorm:
        var = jnp.mean(jnp.square(flat_y), axis=-1, keepdims=True)
        if head_axis_name is not None:
            var = lax.pmean(var, axis_name=head_axis_name)
        flat_y = flat_y * lax.rsqrt(var + rmsnorm_eps)
    return (flat_y * jax.nn.silu(gate.reshape(flat_y.shape).astype(jnp.float32))).reshape(y.shape)


def _ssm2_sp_step(
    lx,
    lA,
    lB,
    lC,
    lD,
    ldt,
    lgate,
    lH0,
    lseg,
    *,
    sp_axis: str,
    sp_size: int,
    head_axis,
    op_kws: dict[str, tp.Any],
    use_gated_rmsnorm: bool,
    return_4d: bool,
) -> tuple[Array, Array]:
    dtype, (b, s, h, p), (g, n) = lx.dtype, lx.shape, (lB.shape[2], lB.shape[3])
    y_loc, h_end, _ = state_space_v2(
        lx,
        lA,
        lB,
        lC,
        lD,
        ldt,
        gate=None,
        initial_state=None,
        conv_state=None,
        act_fn=None,
        use_gated_rmsnorm=False,
        segment_ids=lseg,
        **op_kws,
    )
    h_curr = jnp.zeros((b, h, p, n), jnp.float32) if lH0 is None else lH0.astype(jnp.float32)
    da = ldt.astype(jnp.float32) * lA.astype(jnp.float32)[None, None, :]
    if lseg is None:
        dec_start = jnp.exp(jnp.minimum(jnp.cumsum(da, axis=1), _EXP_CLAMP_MAX))
        all_h = lax.all_gather(h_end.astype(jnp.float32), axis_name=sp_axis, axis=0)
        all_dec = lax.all_gather(dec_start[:, -1, :], axis_name=sp_axis, axis=0)
        h_ins = []
        for r in range(sp_size):
            h_ins.append(h_curr)
            h_curr = all_dec[r][:, :, None, None] * h_curr + all_h[r]
    else:
        valid = lseg >= 0
        has_v, f_idx = jnp.any(valid, axis=1), jnp.argmax(valid, axis=1)
        f_seg = jnp.take_along_axis(lseg, f_idx[:, None], axis=1)[:, 0]
        prev = jnp.concatenate([jnp.full((b, 1), -1, dtype=lseg.dtype), lseg[:, :-1]], axis=1)
        run_id = jnp.cumsum(
            (valid & (jnp.cumsum(valid.astype(jnp.int32), axis=1) > valid.astype(jnp.int32)) & (lseg != prev)).astype(
                jnp.int32
            ),
            axis=1,
        )
        in_first = valid & (run_id == 0)
        cs = jnp.cumsum(jnp.where(in_first[:, :, None], da, 0.0), axis=1)
        dec_start = jnp.where(in_first[:, :, None], jnp.exp(jnp.minimum(cs, _EXP_CLAMP_MAX)), 0.0)
        tot_dec = jnp.where((run_id[:, -1] > 0)[:, None], 0.0, jnp.exp(jnp.minimum(cs[:, -1, :], _EXP_CLAMP_MAX)))
        all_h, all_dec, all_v, all_fi, all_fs, all_ls = (
            lax.all_gather(t, axis_name=sp_axis, axis=0)
            for t in (h_end.astype(jnp.float32), tot_dec, has_v, f_idx, f_seg, lseg[:, -1])
        )
        seen_any, h_ins = jnp.zeros((b,), jnp.bool_), []
        for r in range(sp_size):
            rst = (
                jnp.zeros((b,), jnp.bool_)
                if r == 0
                else all_v[r] & seen_any & (all_fs[r] != jnp.where(all_fi[r] == 0, all_ls[r - 1], -1))
            )
            h_in_r = jnp.where(rst[:, None, None, None], 0.0, h_curr)
            h_ins.append(h_in_r)
            h_curr, seen_any = all_dec[r][:, :, None, None] * h_in_r + all_h[r], seen_any | all_v[r]
    h_rank = jnp.stack(h_ins, axis=0)[lax.axis_index(sp_axis)]
    ch = jnp.einsum("bsgn,bgrpn->bsgrp", lC.astype(jnp.float32), h_rank.reshape(b, g, h // g, p, n)).reshape(b, s, h, p)
    y_tot = _apply_ssm2_output_gate(
        y_loc.reshape(b, s, h, p).astype(jnp.float32) + ch * dec_start[:, :, :, None],
        lgate,
        use_gated_rmsnorm=use_gated_rmsnorm,
        rmsnorm_eps=op_kws["rmsnorm_eps"],
        head_axis_name=head_axis,
    )
    return (y_tot if return_4d else y_tot.reshape(b, s, h * p)).astype(dtype), h_curr.astype(dtype)


@auto_pytree
class SSM2Output(AttentionOutput):
    """Output container for SSM2 operation."""

    conv_state: Float[Array, "batch conv_dim d_conv"] | None = None
    ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None


@OperationRegistry.register
class SSM2Op(OperationImpl):
    """SSM2 (Mamba2-style) selective state space operation."""

    impl_name = ("ssm2", "mamba2")
    requirements_name = "ssm2"
    required_metadata = (
        MetadataField.SEQ_LENS | MetadataField.POSITIONS | MetadataField.HAS_INITIAL_STATE | MetadataField.STATE_INDICES
    )
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RECURRENT | CacheType.HYBRID
    cache_view_class = RecurrentCacheView

    @jax.named_scope("easydel-ssm2-ejkernel")
    def forward_native(
        self,
        x: Float[Array, "batch seq_len num_heads head_dim"],
        A: Float[Array, "num_heads"],  # noqa: F821
        B: Float[Array, "batch seq_len n_groups ssm_state_size"],
        C: Float[Array, "batch seq_len n_groups ssm_state_size"],
        D: Float[Array, "num_heads"],  # noqa: F821
        dt: Float[Array, "batch seq_len num_heads"],
        gate: Float[Array, "batch seq_len intermediate_size"] | None = None,
        conv_state: Float[Array, "batch conv_dim d_conv"] | None = None,
        ssm_state: Float[Array, "batch num_heads head_dim ssm_state_size"] | None = None,
        segment_ids: Array | None = None,
        n_groups: int = 1,
        use_gated_rmsnorm: bool = False,
        rmsnorm_eps: float = 1e-5,
        precision: lax.Precision | None = None,
        chunk_size: int | None = None,
        **kwargs,
    ) -> SSM2Output:
        """Forward pass for SSM2 operation using eJKernel with native SP and packed segments."""
        del kwargs
        dtype, (batch_size, seq_len, num_heads, _) = x.dtype, x.shape
        A_real, return_4d = -jnp.exp(A.astype(jnp.float32)), segment_ids is not None
        norm_seg = (
            normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False).astype(jnp.int32)
            if segment_ids is not None
            else None
        )
        raw_cfg = self.metadata.get_operation_config("ssm2") if hasattr(self.metadata, "get_operation_config") else None
        op_cfg = raw_cfg if isinstance(raw_cfg, StateSpaceV2Config) else None
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            plat: str | None = "xla"
        elif raw_cfg is not None and not isinstance(raw_cfg, StateSpaceV2Config):
            p = getattr(raw_cfg, "platform", None)
            plat = None if p in (None, "auto") else str(p)
        else:
            plat = None

        seq_ax = getattr(self.metadata, "sequence_axis_name", "sp")
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            if seq_ax and seq_ax in ambient.manual_axes and int(ambient.shape[seq_ax]) > 1:
                y_out, new_st = _ssm2_sp_step(
                    x,
                    A_real,
                    B,
                    C,
                    D,
                    dt,
                    gate,
                    ssm_state,
                    norm_seg,
                    sp_axis=seq_ax,
                    sp_size=int(ambient.shape[seq_ax]),
                    head_axis=None,
                    local_n_groups=int(n_groups),
                    use_gated_rmsnorm=use_gated_rmsnorm,
                    rmsnorm_eps=rmsnorm_eps,
                    precision=precision,
                    platform=plat,
                    chunk_size=chunk_size,
                    op_cfg=op_cfg,
                    return_4d=return_4d,
                )
                return SSM2Output(
                    attention_outputs=y_out, attention_weights=None, conv_state=conv_state, ssm_state=new_st
                )
            y_raw, new_st, new_conv = state_space_v2(
                x,
                A_real,
                B,
                C,
                D,
                dt,
                gate=gate,
                initial_state=ssm_state,
                conv_state=conv_state,
                n_groups=n_groups,
                act_fn=jax.nn.silu if gate is not None else None,
                use_gated_rmsnorm=use_gated_rmsnorm,
                rmsnorm_eps=rmsnorm_eps,
                precision=precision,
                platform=plat,
                segment_ids=norm_seg,
                chunk_size=chunk_size,
                cfg=op_cfg,
            )
            return SSM2Output(
                attention_outputs=(y_raw.reshape(x.shape) if return_4d else y_raw).astype(dtype),
                attention_weights=None,
                conv_state=new_conv,
                ssm_state=new_st.astype(dtype),
            )

        raw_mesh = getattr(self.metadata, "mesh", None)
        st_mesh = resolve_stage_mesh(raw_mesh, arr=x) if raw_mesh is not None else None
        jmesh = getattr(st_mesh, "jax_mesh", st_mesh)
        if jmesh is not None and getattr(jmesh, "size", 1) > 1:
            res = getattr(self.metadata, "runtime_sharding_resolver", None)
            if res is not None:
                qs = res.with_mesh(st_mesh).resolve(dynamic_axes=common_types.AttnQSharding, shape=x.shape)
                b_ax, sp_ax, h_ax = (qs[0], qs[1], qs[2]) if len(qs) == 4 else (None, None, None)
            else:
                b_ax, h_ax, sp_ax = None, None, (seq_ax if seq_ax in getattr(jmesh, "axis_names", ()) else None)
            b_ax, sp_ax, h_ax = (
                _sanitize_explicit_axis_entry(jmesh, a, x, i) for i, a in enumerate((b_ax, sp_ax, h_ax))
            )
            b_sz, sp_sz, h_sz = (int(mesh_axis_size(st_mesh, a)) for a in (b_ax, sp_ax, h_ax))
            ub = b_ax if (b_sz > 1 and batch_size % b_sz == 0) else None
            uh = h_ax if (h_sz > 1 and num_heads % h_sz == 0) else None
            usp = (
                seq_ax
                if (
                    sp_sz > 1
                    and seq_ax is not None
                    and sp_ax in (seq_ax, (seq_ax,))
                    and seq_len > 1
                    and seq_len % sp_sz == 0
                )
                else None
            )
            h_eff, bc_rep, ubc, loc_ng = (h_sz if uh is not None else 1), 1, None, int(n_groups)
            if h_eff > 1 and n_groups != 1:
                if n_groups % h_eff == 0:
                    ubc, loc_ng = uh, n_groups // h_eff
                elif num_heads % (n_groups * (reps := h_eff // math.gcd(n_groups, h_eff))) == 0:
                    bc_rep, ubc, loc_ng = reps, uh, (n_groups * reps) // h_eff
                else:
                    uh = None
            if usp is not None or ub is not None or uh is not None or jax.default_backend() == "gpu":
                B_in, C_in = (jnp.repeat(B, bc_rep, axis=2), jnp.repeat(C, bc_rep, axis=2)) if bc_rep > 1 else (B, C)
                st_ps = PartitionSpec(ub, uh, None, None)
                y_ps = PartitionSpec(ub, usp, uh, None) if return_4d else PartitionSpec(ub, usp, uh)
                dyn_args: list[Array] = [x, A_real, B_in, C_in, D, dt]
                in_ps: list[PartitionSpec] = [
                    PartitionSpec(ub, usp, uh, None),
                    PartitionSpec(uh),
                    PartitionSpec(ub, usp, ubc, None),
                    PartitionSpec(ub, usp, ubc, None),
                    PartitionSpec(uh),
                    PartitionSpec(ub, usp, uh),
                ]
                opt = (gate is not None, ssm_state is not None, norm_seg is not None)
                for a, p in ((gate, PartitionSpec(ub, usp, uh)), (ssm_state, st_ps), (norm_seg, PartitionSpec(ub, usp))):
                    if a is not None:
                        dyn_args.append(a)
                        in_ps.append(p)

                op_kws = dict(
                    n_groups=loc_ng,
                    rmsnorm_eps=rmsnorm_eps,
                    precision=precision,
                    platform=plat,
                    chunk_size=chunk_size,
                    cfg=op_cfg,
                )

                def _shmap(*args: Array) -> tuple[Array, Array]:
                    lx, lA, lB, lC, lD, ldt = args[:6]
                    it = iter(args[6:])
                    lg, lh0, lsg = (next(it) if f else None for f in opt)
                    if usp is not None:
                        return _ssm2_sp_step(
                            lx,
                            lA,
                            lB,
                            lC,
                            lD,
                            ldt,
                            lg,
                            lh0,
                            lsg,
                            sp_axis=usp,
                            sp_size=sp_sz,
                            head_axis=uh,
                            op_kws=op_kws,
                            use_gated_rmsnorm=use_gated_rmsnorm,
                            return_4d=return_4d,
                        )
                    defer = lg is not None and use_gated_rmsnorm and uh is not None
                    yl, stl, _ = state_space_v2(
                        lx,
                        lA,
                        lB,
                        lC,
                        lD,
                        ldt,
                        gate=None if defer else lg,
                        initial_state=lh0,
                        conv_state=None,
                        act_fn=jax.nn.silu if (lg is not None and not defer) else None,
                        use_gated_rmsnorm=False if defer else use_gated_rmsnorm,
                        segment_ids=lsg,
                        **op_kws,
                    )
                    if defer:
                        yl = _apply_ssm2_output_gate(
                            yl, lg, use_gated_rmsnorm=True, rmsnorm_eps=rmsnorm_eps, head_axis_name=uh
                        )
                    return (yl.reshape(lx.shape) if return_4d else yl).astype(dtype), stl.astype(dtype)

                y_out, new_st = jax.shard_map(
                    _shmap, mesh=jmesh, in_specs=tuple(in_ps), out_specs=(y_ps, st_ps), check_vma=False
                )(*dyn_args)
                return SSM2Output(
                    attention_outputs=y_out, attention_weights=None, conv_state=conv_state, ssm_state=new_st
                )

        y, new_st, new_conv = state_space_v2(
            x,
            A_real,
            B,
            C,
            D,
            dt,
            gate=gate,
            initial_state=ssm_state,
            conv_state=conv_state,
            n_groups=n_groups,
            act_fn=jax.nn.silu if gate is not None else None,
            use_gated_rmsnorm=use_gated_rmsnorm,
            rmsnorm_eps=rmsnorm_eps,
            precision=precision,
            platform=plat,
            segment_ids=norm_seg,
            chunk_size=chunk_size,
            cfg=op_cfg,
        )
        return SSM2Output(
            attention_outputs=(y.reshape(x.shape) if return_4d else y).astype(dtype),
            attention_weights=None,
            conv_state=new_conv,
            ssm_state=new_st.astype(dtype),
        )
