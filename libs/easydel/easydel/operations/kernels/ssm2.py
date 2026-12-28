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
    state0 = ssm_state.astype(jnp.float32)
    if x.shape[1] == 1:
        is_valid = valid[:, 0]
        y, updated = _single_step_ssm2_fwd(x[:, 0], A_real, B[:, 0], C[:, 0], D, dt[:, 0], state0, n_groups)
        final_state = jnp.where(is_valid[:, None, None, None], updated, state0)
        outputs = jnp.where(is_valid[:, None, None], y, jnp.zeros_like(y))[:, None]
        return outputs, final_state

    def step(state, values):
        x_t, b_t, c_t, dt_t, is_valid = values
        y, updated = _single_step_ssm2_fwd(x_t, A_real, b_t, c_t, D, dt_t, state, n_groups)
        return jnp.where(is_valid[:, None, None, None], updated, state), jnp.where(
            is_valid[:, None, None], y, jnp.zeros_like(y)
        )

    final_state, outputs = jax.lax.scan(step, state0, tuple(v.swapaxes(0, 1) for v in (x, B, C, dt, valid)))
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


def _sp_axis_matches(entry: tp.Any, seq_axis_name: str | None) -> bool:
    """Return True if PartitionSpec ``entry`` refers exclusively to ``seq_axis_name``."""
    if seq_axis_name is None:
        return False
    return entry == seq_axis_name or (isinstance(entry, tuple) and len(entry) == 1 and entry[0] == seq_axis_name)


def _axis_is_explicit(mesh: tp.Any, axis_name: str) -> bool:
    """Return whether ``axis_name`` is declared with ``AxisType.Explicit`` on ``mesh``."""
    axis_names = getattr(mesh, "axis_names", ())
    axis_types = getattr(mesh, "axis_types", None)
    if axis_types is None or axis_name not in axis_names:
        return False
    return axis_types[axis_names.index(axis_name)] == AxisType.Explicit


def _array_shards_axis(array: Array | None, axis_dim: int, axis_name: str) -> bool:
    """Return whether ``array`` carries ``axis_name`` on dimension ``axis_dim``."""
    if array is None:
        return True
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        try:
            sharding = jax.typeof(array).sharding
        except Exception:
            return False
    spec = getattr(sharding, "spec", None)
    if spec is None or len(spec) <= axis_dim:
        return False
    entry = spec[axis_dim]
    if isinstance(entry, tuple):
        return axis_name in entry
    return entry == axis_name


def _sanitize_explicit_axis_entry(
    mesh: tp.Any,
    entry: tp.Any,
    array: Array,
    axis_dim: int,
) -> tp.Any:
    """Drop any ``AxisType.Explicit`` axis names that do not actually shard ``array[axis_dim]``."""
    if entry is None:
        return None
    if isinstance(entry, str):
        if _axis_is_explicit(mesh, entry) and not _array_shards_axis(array, axis_dim, entry):
            return None
        return entry
    if isinstance(entry, tuple):
        kept = tuple(
            ax
            for ax in entry
            if ax is not None and not (_axis_is_explicit(mesh, ax) and not _array_shards_axis(array, axis_dim, ax))
        )
        if not kept:
            return None
        return kept[0] if len(kept) == 1 else kept
    return entry


def _apply_ssm2_output_gate(
    y: Array,
    gate: Array | None,
    *,
    use_gated_rmsnorm: bool,
    rmsnorm_eps: float,
    head_axis_name: tp.Any = None,
) -> Array:
    """Apply optional SiLU / RMSNorm-SiLU output gating, exact across head-sharded TP."""
    if gate is None:
        return y
    y_shape = y.shape
    flat_y = y.reshape(*y_shape[:2], -1).astype(jnp.float32)
    if use_gated_rmsnorm:
        variance = jnp.mean(jnp.square(flat_y), axis=-1, keepdims=True)
        if head_axis_name is not None:
            variance = lax.pmean(variance, axis_name=head_axis_name)
        flat_y = flat_y * lax.rsqrt(variance + rmsnorm_eps)
    gated = flat_y * jax.nn.silu(gate.reshape(flat_y.shape).astype(jnp.float32))
    return gated.reshape(y_shape)


def _ssm2_sp_step(
    lx: Array,
    lA: Array,
    lB: Array,
    lC: Array,
    lD: Array,
    ldt: Array,
    lgate: Array | None,
    lH0: Array | None,
    lseg: Array | None,
    *,
    sp_axis: str,
    sp_size: int,
    head_axis: tp.Any,
    local_n_groups: int,
    use_gated_rmsnorm: bool,
    rmsnorm_eps: float,
    precision: lax.Precision | None,
    platform: str | None,
    chunk_size: int | None,
    op_cfg: StateSpaceV2Config | None,
    return_4d: bool,
) -> tuple[Array, Array]:
    """Exact sequence-parallel SSM-2 body executed inside ``jax.shard_map``.

    Each SP rank computes local chunked SSD with ``H0 = 0``, exchanges only the
    rank-end state ``(B_loc, H_loc, P, N)`` and scalar chunk decay via
    ``jax.lax.all_gather`` over ``sp_axis``, resolves each rank's exact incoming
    state ``H_in_rank`` in ``sp_size`` steps, and adds the exact linear
    correction ``exp(cumsum(dt * A)) * (C @ H_in_rank)`` (masked to the rank's
    first valid segment run when ``segment_ids`` is present). Reverse-mode AD
    through ``all_gather`` produces exact global gradients automatically.
    """
    dtype = lx.dtype
    b_loc, s_loc, h_loc, p_loc = lx.shape
    g_loc, n_loc = lB.shape[2], lB.shape[3]
    rep = h_loc // g_loc

    y_loc_flat, h_end_loc, _ = state_space_v2(
        lx,
        lA,
        lB,
        lC,
        lD,
        ldt,
        gate=None,
        initial_state=None,
        conv_state=None,
        n_groups=local_n_groups,
        act_fn=None,
        use_gated_rmsnorm=False,
        rmsnorm_eps=rmsnorm_eps,
        precision=precision,
        platform=platform,
        segment_ids=lseg,
        chunk_size=chunk_size,
        cfg=op_cfg,
    )

    h0_f32 = jnp.zeros((b_loc, h_loc, p_loc, n_loc), dtype=jnp.float32) if lH0 is None else lH0.astype(jnp.float32)
    a_f32 = lA.astype(jnp.float32)
    dt_f32 = ldt.astype(jnp.float32)

    if lseg is None:
        cs = jnp.cumsum(dt_f32 * a_f32[None, None, :], axis=1)
        dec_start = jnp.exp(jnp.minimum(cs, _EXP_CLAMP_MAX))
        tot_dec = dec_start[:, -1, :]

        all_h = lax.all_gather(h_end_loc.astype(jnp.float32), axis_name=sp_axis, axis=0)
        all_dec = lax.all_gather(tot_dec, axis_name=sp_axis, axis=0)

        h_curr = h0_f32
        h_ins = []
        for r in range(sp_size):
            h_ins.append(h_curr)
            h_curr = all_dec[r][:, :, None, None] * h_curr + all_h[r]
        h_final = h_curr
        h_in_rank = jnp.stack(h_ins, axis=0)[lax.axis_index(sp_axis)]
    else:
        valid = lseg >= 0
        has_valid = jnp.any(valid, axis=1)
        first_idx = jnp.argmax(valid, axis=1)
        first_seg = jnp.take_along_axis(lseg, first_idx[:, None], axis=1)[:, 0]
        last_seg = lseg[:, -1]
        prev_seg = jnp.concatenate(
            [jnp.full((b_loc, 1), -1, dtype=lseg.dtype), lseg[:, :-1]],
            axis=1,
        )
        seen_before = jnp.cumsum(valid.astype(jnp.int32), axis=1) > valid.astype(jnp.int32)
        int_reset = valid & seen_before & (lseg != prev_seg)
        run_id = jnp.cumsum(int_reset.astype(jnp.int32), axis=1)
        in_first_run = valid & (run_id == 0)
        has_break = run_id[:, -1] > 0

        dt_first = jnp.where(in_first_run[:, :, None], dt_f32, 0.0)
        cs = jnp.cumsum(dt_first * a_f32[None, None, :], axis=1)
        dec_start = jnp.where(in_first_run[:, :, None], jnp.exp(jnp.minimum(cs, _EXP_CLAMP_MAX)), 0.0)
        tot_dec = jnp.where(has_break[:, None], 0.0, jnp.exp(jnp.minimum(cs[:, -1, :], _EXP_CLAMP_MAX)))

        all_h = lax.all_gather(h_end_loc.astype(jnp.float32), axis_name=sp_axis, axis=0)
        all_dec = lax.all_gather(tot_dec, axis_name=sp_axis, axis=0)
        all_has_valid = lax.all_gather(has_valid, axis_name=sp_axis, axis=0)
        all_first_idx = lax.all_gather(first_idx, axis_name=sp_axis, axis=0)
        all_first_seg = lax.all_gather(first_seg, axis_name=sp_axis, axis=0)
        all_last_seg = lax.all_gather(last_seg, axis_name=sp_axis, axis=0)

        h_curr = h0_f32
        seen_any = jnp.zeros((b_loc,), dtype=jnp.bool_)
        h_ins = []
        for r in range(sp_size):
            if r == 0:
                reset_in = jnp.zeros((b_loc,), dtype=jnp.bool_)
            else:
                prev_tok_seg = jnp.where(all_first_idx[r] == 0, all_last_seg[r - 1], -1)
                reset_in = all_has_valid[r] & seen_any & (all_first_seg[r] != prev_tok_seg)
            h_in_r = jnp.where(reset_in[:, None, None, None], 0.0, h_curr)
            h_ins.append(h_in_r)
            h_curr = all_dec[r][:, :, None, None] * h_in_r + all_h[r]
            seen_any = seen_any | all_has_valid[r]
        h_final = h_curr
        h_in_rank = jnp.stack(h_ins, axis=0)[lax.axis_index(sp_axis)]

    ch = jnp.einsum(
        "bsgn,bgrpn->bsgrp",
        lC.astype(jnp.float32),
        h_in_rank.reshape(b_loc, g_loc, rep, p_loc, n_loc),
    ).reshape(b_loc, s_loc, h_loc, p_loc)
    y_tot = y_loc_flat.reshape(b_loc, s_loc, h_loc, p_loc).astype(jnp.float32) + ch * dec_start[:, :, :, None]
    y_tot = _apply_ssm2_output_gate(
        y_tot,
        lgate,
        use_gated_rmsnorm=use_gated_rmsnorm,
        rmsnorm_eps=rmsnorm_eps,
        head_axis_name=head_axis,
    )
    if not return_4d:
        y_tot = y_tot.reshape(b_loc, s_loc, h_loc * p_loc)
    return y_tot.astype(dtype), h_final.astype(dtype)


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
        dtype = x.dtype
        batch_size, seq_len, num_heads, _head_dim = x.shape
        A_real = -jnp.exp(A.astype(jnp.float32))
        return_4d = segment_ids is not None
        norm_seg_ids = (
            normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False).astype(jnp.int32)
            if segment_ids is not None
            else None
        )

        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        raw_cfg = self.metadata.get_operation_config("ssm2") if hasattr(self.metadata, "get_operation_config") else None
        op_cfg = raw_cfg if isinstance(raw_cfg, StateSpaceV2Config) else None
        if force_xla:
            resolved_platform: str | None = "xla"
        elif raw_cfg is not None and not isinstance(raw_cfg, StateSpaceV2Config):
            cfg_plat = getattr(raw_cfg, "platform", None)
            resolved_platform = None if cfg_plat in (None, "auto") else str(cfg_plat)
        else:
            resolved_platform = None

        seq_axis_name = getattr(self.metadata, "sequence_axis_name", "sp")
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            if (
                seq_axis_name is not None
                and seq_axis_name in ambient.manual_axes
                and int(ambient.shape[seq_axis_name]) > 1
            ):
                y_out, new_ssm_state = _ssm2_sp_step(
                    x,
                    A_real,
                    B,
                    C,
                    D,
                    dt,
                    gate,
                    ssm_state,
                    norm_seg_ids,
                    sp_axis=seq_axis_name,
                    sp_size=int(ambient.shape[seq_axis_name]),
                    head_axis=None,
                    local_n_groups=int(n_groups),
                    use_gated_rmsnorm=use_gated_rmsnorm,
                    rmsnorm_eps=rmsnorm_eps,
                    precision=precision,
                    platform=resolved_platform,
                    chunk_size=chunk_size,
                    op_cfg=op_cfg,
                    return_4d=return_4d,
                )
                return SSM2Output(
                    attention_outputs=y_out,
                    attention_weights=None,
                    conv_state=conv_state,
                    ssm_state=new_ssm_state,
                )
            y_raw, new_ssm_state, new_conv_state = state_space_v2(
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
                platform=resolved_platform,
                segment_ids=norm_seg_ids,
                chunk_size=chunk_size,
                cfg=op_cfg,
            )
            y_out = y_raw.reshape(x.shape) if return_4d else y_raw
            return SSM2Output(
                attention_outputs=y_out.astype(dtype),
                attention_weights=None,
                conv_state=new_conv_state,
                ssm_state=new_ssm_state.astype(dtype),
            )

        raw_mesh = getattr(self.metadata, "mesh", None)
        stage_mesh = resolve_stage_mesh(raw_mesh, arr=x) if raw_mesh is not None else None
        jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)

        if jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
            resolver = getattr(self.metadata, "runtime_sharding_resolver", None)
            if resolver is not None:
                q_spec = resolver.with_mesh(stage_mesh).resolve(
                    dynamic_axes=common_types.AttnQSharding,
                    shape=x.shape,
                )
                b_ax, sp_ax, h_ax = (q_spec[0], q_spec[1], q_spec[2]) if len(q_spec) == 4 else (None, None, None)
            else:
                b_ax, h_ax = None, None
                sp_ax = seq_axis_name if (seq_axis_name in getattr(jax_mesh, "axis_names", ())) else None

            b_ax = _sanitize_explicit_axis_entry(jax_mesh, b_ax, x, 0)
            sp_ax = _sanitize_explicit_axis_entry(jax_mesh, sp_ax, x, 1)
            h_ax = _sanitize_explicit_axis_entry(jax_mesh, h_ax, x, 2)

            b_size = int(mesh_axis_size(stage_mesh, b_ax))
            sp_size = int(mesh_axis_size(stage_mesh, sp_ax))
            h_size = int(mesh_axis_size(stage_mesh, h_ax))

            use_b_ax = b_ax if (b_size > 1 and batch_size % b_size == 0) else None
            use_h_ax = h_ax if (h_size > 1 and num_heads % h_size == 0) else None
            use_sp_ax = (
                seq_axis_name
                if (sp_size > 1 and _sp_axis_matches(sp_ax, seq_axis_name) and seq_len > 1 and seq_len % sp_size == 0)
                else None
            )

            h_eff = h_size if use_h_ax is not None else 1
            bc_repeats = 1
            if h_eff > 1:
                if n_groups == 1:
                    use_bc_h_ax = None
                    local_n_groups = 1
                elif n_groups % h_eff == 0:
                    use_bc_h_ax = use_h_ax
                    local_n_groups = n_groups // h_eff
                else:
                    reps = h_eff // math.gcd(n_groups, h_eff)
                    if num_heads % (n_groups * reps) == 0:
                        bc_repeats = reps
                        use_bc_h_ax = use_h_ax
                        local_n_groups = (n_groups * reps) // h_eff
                    else:
                        use_h_ax = None
                        use_bc_h_ax = None
                        local_n_groups = int(n_groups)
            else:
                use_bc_h_ax = None
                local_n_groups = int(n_groups)

            need_shard_map = (
                use_sp_ax is not None or use_b_ax is not None or use_h_ax is not None or jax.default_backend() == "gpu"
            )
            if need_shard_map:
                B_in = jnp.repeat(B, bc_repeats, axis=2) if bc_repeats > 1 else B
                C_in = jnp.repeat(C, bc_repeats, axis=2) if bc_repeats > 1 else C

                x_spec = PartitionSpec(use_b_ax, use_sp_ax, use_h_ax, None)
                a_spec = PartitionSpec(use_h_ax)
                bc_spec = PartitionSpec(use_b_ax, use_sp_ax, use_bc_h_ax, None)
                d_spec = PartitionSpec(use_h_ax)
                dt_spec = PartitionSpec(use_b_ax, use_sp_ax, use_h_ax)
                state_spec = PartitionSpec(use_b_ax, use_h_ax, None, None)
                y_out_spec = (
                    PartitionSpec(use_b_ax, use_sp_ax, use_h_ax, None)
                    if return_4d
                    else PartitionSpec(use_b_ax, use_sp_ax, use_h_ax)
                )

                dyn_args: list[Array] = [x, A_real, B_in, C_in, D, dt]
                in_specs: list[PartitionSpec] = [x_spec, a_spec, bc_spec, bc_spec, d_spec, dt_spec]
                has_gate = gate is not None
                has_state = ssm_state is not None
                has_seg = norm_seg_ids is not None
                if has_gate:
                    dyn_args.append(gate)
                    in_specs.append(PartitionSpec(use_b_ax, use_sp_ax, use_h_ax))
                if has_state:
                    dyn_args.append(ssm_state)
                    in_specs.append(state_spec)
                if has_seg:
                    dyn_args.append(norm_seg_ids)
                    in_specs.append(PartitionSpec(use_b_ax, use_sp_ax))

                def _shmap_body(*args: Array) -> tuple[Array, Array]:
                    lx, lA, lB, lC, lD, ldt = args[:6]
                    idx = 6
                    lgate = args[idx] if has_gate else None
                    if has_gate:
                        idx += 1
                    lH0 = args[idx] if has_state else None
                    if has_state:
                        idx += 1
                    lseg = args[idx] if has_seg else None

                    if use_sp_ax is not None:
                        return _ssm2_sp_step(
                            lx,
                            lA,
                            lB,
                            lC,
                            lD,
                            ldt,
                            lgate,
                            lH0,
                            lseg,
                            sp_axis=use_sp_ax,
                            sp_size=sp_size,
                            head_axis=use_h_ax,
                            local_n_groups=local_n_groups,
                            use_gated_rmsnorm=use_gated_rmsnorm,
                            rmsnorm_eps=rmsnorm_eps,
                            precision=precision,
                            platform=resolved_platform,
                            chunk_size=chunk_size,
                            op_cfg=op_cfg,
                            return_4d=return_4d,
                        )

                    defer_gate = lgate is not None and use_gated_rmsnorm and use_h_ax is not None
                    y_loc, st_loc, _ = state_space_v2(
                        lx,
                        lA,
                        lB,
                        lC,
                        lD,
                        ldt,
                        gate=None if defer_gate else lgate,
                        initial_state=lH0,
                        conv_state=None,
                        n_groups=local_n_groups,
                        act_fn=jax.nn.silu if (lgate is not None and not defer_gate) else None,
                        use_gated_rmsnorm=False if defer_gate else use_gated_rmsnorm,
                        rmsnorm_eps=rmsnorm_eps,
                        precision=precision,
                        platform=resolved_platform,
                        segment_ids=lseg,
                        chunk_size=chunk_size,
                        cfg=op_cfg,
                    )
                    if defer_gate:
                        y_loc = _apply_ssm2_output_gate(
                            y_loc,
                            lgate,
                            use_gated_rmsnorm=True,
                            rmsnorm_eps=rmsnorm_eps,
                            head_axis_name=use_h_ax,
                        )
                    if return_4d:
                        y_loc = y_loc.reshape(lx.shape)
                    return y_loc.astype(dtype), st_loc.astype(dtype)

                y_out, new_ssm_state = jax.shard_map(
                    _shmap_body,
                    mesh=jax_mesh,
                    in_specs=tuple(in_specs),
                    out_specs=(y_out_spec, state_spec),
                    check_vma=False,
                )(*dyn_args)
                return SSM2Output(
                    attention_outputs=y_out,
                    attention_weights=None,
                    conv_state=conv_state,
                    ssm_state=new_ssm_state,
                )

        y, new_ssm_state, new_conv_state = state_space_v2(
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
            platform=resolved_platform,
            segment_ids=norm_seg_ids,
            chunk_size=chunk_size,
            cfg=op_cfg,
        )
        y_out = y.reshape(x.shape) if return_4d else y
        return SSM2Output(
            attention_outputs=y_out.astype(dtype),
            attention_weights=None,
            conv_state=new_conv_state,
            ssm_state=new_ssm_state.astype(dtype),
        )
