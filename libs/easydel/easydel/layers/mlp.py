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

"""Shared gated-MLP forward for the model zoo.

Every modeling MLP that follows the standard shape (fused ``gate_up_proj``
column projection -> activation-gated combine -> ``down_proj`` row
projection, or the two-projection ``gate_proj``/``up_proj`` variant)
delegates its forward to :func:`gated_mlp_forward`. The helper owns the
routing decision in ONE place for the whole zoo:

* **dense bf16, supported sharding** -> the ejkernel ``fused_mlp`` Pallas
  path (single-dispatch fused kernel, measured 1.01-1.02x model-level on the
  layouts where it engages; the ejkernel resolver enforces the never-slower
  policy: tp / K-sharded fsdp weights / decode row counts all fall back);
* **per-channel symmetric int8 quantized linears** -> the ejkernel
  ``fused_mlp`` channelwise integer path (fused-upcast / int-MXU dots) -
  inference only: the frozen-weight ``custom_vjp`` would zero trainable
  ``quant_scales`` gradients during training;
* **anything else** (biases, grouped/affine quantization, separate
  projections, unknown activation, sequence-parallel activations, pipeline
  stages) -> the exact composition the modeling files ran before this
  helper existed, byte-identical, including the ``checkpoint_name`` tags
  remat name-policies rely on.

Training under a *name-based* remat policy (``MLP_NOTSAVEABLE`` family,
``SAVE_ONLY/EXCEPT_THESE_NAMES``) always takes the unfused composition -
the fused ``custom_vjp`` would silently defeat those policies - and
``FORCE_NATIVE_RUNTIME`` (the repo-wide XLA-reference flag) forces the
unfused composition everywhere so the standard bisect covers this route.

The specs handed to ejkernel describe how EasyDeL's partition rules
ACTUALLY shard the arrays (rows over ``("dp","fsdp")``; column weight
``(("fsdp","sp"),"tp")``; row weight ``("tp",("fsdp","sp"))``); nothing is
re-replicated and the output keeps the input's row sharding.
"""

from __future__ import annotations

import functools
import math
import typing as tp

import jax
import spectrax as spx
from ejkernel.modules import direct_moe_decode, direct_moe_decode_tilelang_available, resolve_mlp_combine
from ejkernel.modules.operations.fused_mlp import resolve_dense_sharded_plan
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from spectrax import apply_logical_sharding, common_types

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.sharding import inference_mode_forces_decode
from easydel.layers.layouts import dense_gate_up_layout, split_fused_gate_up_projection, tensor_parallel_size
from easydel.layers.linears import (
    W4A4_FUSED_PAIR_MIN_PACKED_BYTES,
    ColumnParallelLinear,
    ParallelLinearQuantized,
    RowParallelLinear,
    gather_shared_input,
    resolve_gather_shared_projection_input,
)
from easydel.utils.helpers import check_bool_flag
from easydel.utils.inference_mode import is_inference_mode

if tp.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

__all__ = [
    "GatedMLP",
    "UngatedMLP",
    "clamped_swiglu",
    "gated_mlp_forward",
    "moe_gated_expert_forward",
    "softcapped_swiglu",
    "swiglu_oai",
]


def moe_gated_expert_forward(
    experts,
    hidden_states: jax.Array,
    group_sizes: jax.Array,
    sorted_experts: jax.Array | None = None,
    *,
    activations_in_float32: bool = False,
    combine_fn: tp.Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Shared forward of a fused gate/up expert stack: ``down(act(gate) * up)`` over grouped tokens.

    Args:
        experts: Expert-stack module with ``config``, ``act_fn``, a fused ``gate_up_proj`` and ``down_proj`` (both
            ParallelMoELinear layers taking ``(x, group_sizes, sorted_experts)``).
        hidden_states: Routed tokens.
        group_sizes: Tokens per expert.
        sorted_experts: Optional sorted expert ids.
        activations_in_float32: When ``True``, cast ``gate`` and ``up`` to ``float32`` before applying the
            activation/combine step and cast back to ``getattr(experts, "dtype", gate.dtype)`` before ``down_proj``.
        combine_fn: Optional binary combine callable ``(gate, up) -> intermediate`` overriding
            ``experts.act_fn(gate) * up`` (e.g. :func:`softcapped_swiglu`, :func:`clamped_swiglu`, :func:`swiglu_oai`).

    Returns:
        Expert outputs, same leading shape as ``hidden_states``.
    """
    gate_up = experts.gate_up_proj(hidden_states, group_sizes, sorted_experts)
    # The fused kernel is TP-interleaved; the config-aware split keeps gate and up columns apart for tp > 1.
    gate, up = split_fused_gate_up_projection(gate_up, config=experts.config)
    if combine_fn is not None:
        if activations_in_float32:
            out_dtype = getattr(experts, "dtype", gate.dtype)
            intermediate = combine_fn(gate.astype(jnp.float32), up.astype(jnp.float32)).astype(out_dtype)
        else:
            intermediate = combine_fn(gate, up)
    elif activations_in_float32:
        out_dtype = getattr(experts, "dtype", gate.dtype)
        intermediate = (experts.act_fn(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(out_dtype)
    else:
        intermediate = experts.act_fn(gate) * up
    return experts.down_proj(intermediate, group_sizes, sorted_experts)


#: Remat policies that select residuals by ``checkpoint_name``. The ejkernel
#: fused route replaces the checkpoint_name-tagged composition with a
#: ``custom_vjp`` that pins its own residuals, so these policies would
#: silently lose effect on the MLP - training falls back to the unfused
#: composition when one is active (inference is unaffected).
_LEGACY_NAME_BASED_REMAT_POLICIES: frozenset[str] = frozenset(
    str(policy)
    for policy in (
        EasyDeLGradientCheckPointers.SAVE_ANYTHING_EXCEPT_THESE_NAMES,
        EasyDeLGradientCheckPointers.SAVE_ANY_NAMES_BUT_THESE,
        EasyDeLGradientCheckPointers.SAVE_ONLY_THESE_NAMES,
        EasyDeLGradientCheckPointers.MLP_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.ATTN_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.MLP_ATTN_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.LMHEAD_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.ATTN_LMHEAD_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.MLP_LMHEAD_NOTSAVEABLE,
        EasyDeLGradientCheckPointers.SAVE_FROM_BOTH_POLICIES,
    )
)


@functools.lru_cache(maxsize=1)
def _name_based_remat_policies() -> frozenset[str]:
    """Return all name-based remat policies, including every selective-fwd preset."""
    from easydel.infra.utils import SELECTIVE_FWD_REMAT_POLICIES

    return _LEGACY_NAME_BASED_REMAT_POLICIES | frozenset(str(policy) for policy in SELECTIVE_FWD_REMAT_POLICIES)


def _uses_name_based_remat(config: EasyDeLBaseConfig) -> bool:
    """Whether the config's gradient-checkpointing policy is name-based."""
    policy = getattr(config, "gradient_checkpointing", None)
    if policy is None:
        return False
    return str(policy) in _name_based_remat_policies()


#: HF ``hidden_act`` names the ejkernel fused kernels support, mapped to the
#: shared ejkernel activation table.
_ACT_NAME_MAP: dict[str, str] = {
    "silu": "silu",
    "swish": "silu",
    "gelu": "gelu",
    "gelu_new": "gelu_tanh",
    "gelu_pytorch_tanh": "gelu_tanh",
    "relu": "relu",
    "sigmoid": "sigmoid",
}

#: Fallback weight specs matching EasyDeL's stock partition rules; used only
#: when a parameter carries no resolvable sharding metadata.
_COLUMN_W_SPEC = PartitionSpec(("fsdp", "sp"), "tp")
_ROW_W_SPEC = PartitionSpec("tp", ("fsdp", "sp"))


def _flatten_entries(*entries) -> tuple[str, ...] | None:
    """Merge PartitionSpec entries into one compound entry (or ``None``)."""
    names: list[str] = []
    for entry in entries:
        if entry is None:
            continue
        if isinstance(entry, str):
            names.append(entry)
        else:
            names.extend(a for a in entry if a is not None)
    return tuple(names) if names else None


def _resolved_specs(mlp, config, hidden_states):
    """Resolve the ACTUAL specs the model's sharding machinery assigns.

    Mirrors how the XLA path gets its shardings: the hidden-state spec comes
    from the same ``PartitionManager`` resolution ``apply_logical_sharding``
    uses (``(BATCH, QUERY_LENGTH, EMBED)``); weight specs resolve from each
    parameter's declared ``spx.Sharding`` axis names through the same manager.

    The activation mode is taken from the ambient
    :func:`~easydel.infra.sharding.decode_mode_specs` scope first and only
    then from the shape. Both matter: ``_partition_spec_for_axis_names``
    takes an ALREADY-resolved mode and so bypasses the scope-aware
    ``_resolve_mode``, and eSurge packs decode as ``[1, N]`` tokens - which
    shape-classifies as training. Deriving the mode from ``shape[1]`` alone
    therefore handed the fused kernel train-mode (tp-sharded) in_specs for a
    residual stream the rest of the trace had already replicated.

    Returns:
        ``(x2d_spec, wf_spec, wd_spec)`` where the x spec merges the batch
        and sequence entries for the ``[B, S, H] -> [B*S, H]`` flatten, or
        ``None`` when resolution is unavailable.
    """
    pm = getattr(config, "runtime_sharding_resolver", None)
    if pm is None:
        return None
    if inference_mode_forces_decode() or (hidden_states.ndim >= 2 and hidden_states.shape[1] == 1):
        mode = common_types.MODE_DECODE
    else:
        mode = common_types.MODE_TRAIN
    try:
        if hasattr(pm, "resolve_spec"):  # spectrax PartitionManager
            spec3 = pm.resolve_spec(axes=list(common_types.HiddenStateSharding.axes), mode=mode)
        else:  # EasyDeL RuntimeShardingResolver
            spec3 = pm._partition_spec_for_axis_names(list(common_types.HiddenStateSharding.axes), mode)
    except Exception:
        return None
    entries = tuple(spec3) + (None,) * (3 - len(spec3))
    rows = _flatten_entries(entries[0], entries[1])
    x2d_spec = PartitionSpec(rows, entries[2])

    def param_spec(param, fallback):
        names = getattr(getattr(param, "sharding", None), "axis_names", None)
        if not names:
            return fallback
        try:
            if hasattr(pm, "resolve_spec"):
                return pm.resolve_spec(axes=list(names), mode=common_types.MODE_TRAIN)
            return pm._partition_spec_for_axis_names(list(names), common_types.MODE_TRAIN)
        except Exception:
            return fallback

    wf_spec = param_spec(getattr(mlp.gate_up_proj, "weight", None), _COLUMN_W_SPEC)
    wd_spec = param_spec(getattr(mlp.down_proj, "weight", None), _ROW_W_SPEC)
    return (x2d_spec, wf_spec, wd_spec)


def _axis_size(mesh, name: str) -> int:
    try:
        return int(dict(getattr(mesh, "jax_mesh", mesh).shape)[name])
    except (KeyError, TypeError, AttributeError):
        return 1


def _mesh_supported(config: EasyDeLBaseConfig):
    """The mesh regimes the fused route understands today.

    ``pp > 1`` runs layers under stage meshes - fall back to the legacy
    composition there. Sequence sharding is fine: the flatten merges the
    batch and sequence entries into the rows entry of the x spec.
    """
    mesh = getattr(config, "mesh", None)
    if mesh is None:
        return None
    if _axis_size(mesh, "pp") != 1:
        return None
    return getattr(mesh, "jax_mesh", mesh)


def _declared_combine(mlp) -> tuple[str, tuple[float, ...]] | None:
    """Model-declared combine: ``mlp.fused_act_name`` / ``mlp.fused_act_params``.

    Families whose gate/up combine is not a unary activation (clamped
    SwiGLU, muP-scaled silu, SITU, ...) declare it explicitly in
    ``__init__``; the declaration bypasses the ``ACT2FN`` identity guard
    because the model is stating - not implying - what it computes. The
    name/params must resolve in ejkernel's combine table or the declaration
    is ignored (safe fallback would be wrong here, so we validate eagerly).
    """
    name = getattr(mlp, "fused_act_name", None)
    if name is None:
        return None
    params = tuple(float(v) for v in getattr(mlp, "fused_act_params", ()) or ())
    resolve_mlp_combine(name, params)
    return name, params


def _act_name(config: EasyDeLBaseConfig, mlp=None) -> str | None:
    """Activation name for the fused kernels, or ``None`` to fall back.

    Guards the wrong-activation hazard: some families derive ``act_fn`` from
    a different config field than ``hidden_act`` (gemma-v1 reads
    ``hidden_activation``, xerxes reads ``swish_run``). The fused route only
    engages when the module's own ``act_fn`` is exactly the callable
    ``ACT2FN[hidden_act]`` would give - an identity mismatch means we cannot
    prove the kernel computes the same function, so the legacy composition
    (which calls ``mlp.act_fn`` itself) runs instead.
    """
    from easydel.infra.utils import ACT2FN

    for field in ("hidden_act", "hidden_activation"):
        hidden_act = str(getattr(config, field, "") or "").lower()
        name = _ACT_NAME_MAP.get(hidden_act)
        if name is None:
            continue
        if mlp is None:
            return name
        try:
            expected = ACT2FN[hidden_act]
        except Exception:
            continue
        if getattr(mlp, "act_fn", None) is expected:
            return name
    return None


def _dense_fused_call(mlp, config, x2d: jax.Array, specs) -> jax.Array | None:
    """Dense bf16 route: ejkernel fused_mlp when the plan engages."""
    gate_up_proj = getattr(mlp, "gate_up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if gate_up_proj is None or down_proj is None:
        return None
    if isinstance(gate_up_proj, ParallelLinearQuantized) or isinstance(down_proj, ParallelLinearQuantized):
        return None
    # Dense fusion reads the master weights directly; only the projections'
    # forwards implement their quantized forward/backward contraction rules.
    if any(spx.quantization.rule_for(proj, "dot_general") is not None for proj in (gate_up_proj, down_proj)):
        return None
    if getattr(gate_up_proj, "bias", None) is not None or getattr(down_proj, "bias", None) is not None:
        return None
    declared = _declared_combine(mlp)
    act, act_params = declared if declared is not None else (_act_name(config, mlp), ())
    mesh = _mesh_supported(config)
    if act is None or mesh is None:
        return None
    wf = getattr(getattr(gate_up_proj, "weight", None), "value", None)
    wd = getattr(getattr(down_proj, "weight", None), "value", None)
    if wf is None or wd is None or not jnp.issubdtype(wf.dtype, jnp.floating):
        return None
    if wf.ndim != 2 or wd.ndim != 2 or wf.shape[1] != 2 * wd.shape[0] or wd.shape[1] != wf.shape[0]:
        return None

    if specs is None:
        return None
    segments = max(1, int(tensor_parallel_size(config, arr=wf)))
    layout = "interleaved" if segments > 1 else "concat"
    plan = resolve_dense_sharded_plan(
        x2d,
        wf,
        wd,
        mesh=mesh,
        in_specs=specs,
        activation=act,
        act_params=act_params,
        layout=layout,
        segments=segments,
    )
    if plan is None:
        return None
    from easydel.operations import resolve_operation

    fused_mlp_op = resolve_operation("fused_mlp", config, runtime_dtype=x2d.dtype)
    return fused_mlp_op(
        x2d,
        gate_up=wf,
        w_down=wd,
        gate_up_layout=layout,
        gate_up_segments=segments,
        activation=act,
        act_params=act_params,
        mesh=mesh,
        in_specs=specs,
    )


def _quantized_fused_call(mlp, config, x2d: jax.Array) -> jax.Array | None:
    """Per-channel symmetric int8 route through the fused integer path."""
    gate_up_proj = getattr(mlp, "gate_up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if not isinstance(gate_up_proj, ParallelLinearQuantized) or not isinstance(down_proj, ParallelLinearQuantized):
        return None
    if getattr(gate_up_proj, "use_bias", False) or getattr(down_proj, "use_bias", False):
        return None
    if getattr(gate_up_proj, "output_scale", 1.0) != 1.0 or getattr(down_proj, "output_scale", 1.0) != 1.0:
        return None  # The fused kernel has no output scale; compose the linears so each applies its own.
    for proj in (gate_up_proj, down_proj):
        runtime_cfg = getattr(proj, "_runtime_config", None)
        if runtime_cfg is not None and runtime_cfg() is not None:
            return None  # A distinct runtime format re-packs weights per call; only the linear's own forward does.
    declared = _declared_combine(mlp)
    act, act_params = declared if declared is not None else (_act_name(config, mlp), ())
    if act is None or _mesh_supported(config) is None:
        return None

    def per_channel_codes(linear):
        try:
            mode, _group_size, bits, needs_biases = linear._resolve_ejkernel_params()
        except Exception:
            return None
        if needs_biases or bits not in (4, 8):
            return None
        codes = getattr(linear.quant_kernel, "value", linear.quant_kernel)
        scales = getattr(linear.quant_scales, "value", linear.quant_scales)
        if codes is None or scales is None or codes.ndim != 2:
            return None
        if bits == 8 and codes.dtype != jnp.int8:
            return None
        if bits == 4 and codes.dtype != jnp.int4:
            return None
        # Per-output-channel: exactly one scale group along the contraction.
        if mode != "channelwise" or int(scales.size) != int(codes.shape[-1]):
            return None
        packed = getattr(getattr(linear, "quant_kernel_packed", None), "value", None)
        return codes, scales.reshape(1, codes.shape[-1]).astype(jnp.float32), bits, packed

    gu = per_channel_codes(gate_up_proj)
    dn = per_channel_codes(down_proj)
    if gu is None or dn is None:
        return None
    gu_codes, gu_scales, gu_bits, gu_packed = gu
    dn_codes, dn_scales, dn_bits, dn_packed = dn
    if gu_bits != dn_bits:
        return None
    if gu_codes.shape[1] != 2 * dn_codes.shape[0] or dn_codes.shape[1] != gu_codes.shape[0]:
        return None

    segments = max(1, int(tensor_parallel_size(config, arr=gu_codes)))
    layout = "interleaved" if segments > 1 else "concat"

    from easydel.layers.quantization._configs import explicit_activation_kwargs

    gu_config = getattr(gate_up_proj, "config", None)
    dn_config = getattr(down_proj, "config", None)
    act_bits = getattr(gu_config, "activation_bits", None)
    policy = getattr(gu_config, "activation_policy", "auto")
    if (policy, act_bits) != (
        getattr(dn_config, "activation_policy", "auto"),
        getattr(dn_config, "activation_bits", None),
    ):
        return None  # Compose the linears so each honors its own contract.
    kwargs: dict = explicit_activation_kwargs(gu_config)
    if not kwargs and act_bits is not None:
        kwargs["quantize_activations"] = True
        kwargs["activation_bits"] = int(act_bits)
    packed_bytes = (gu_packed.size + dn_packed.size) if (gu_packed is not None and dn_packed is not None) else 0
    if (
        gu_bits == 4
        and (policy != "explicit" or act_bits == 4)
        and gu_packed is not None
        and dn_packed is not None
        and not act_params
        # The fused W4A4 decode kernel wins where packed-weight INGEST
        # dominates its dispatch cost (measured ~2x at 27B decode shapes);
        # at small-model shapes it measured 0.79x vs bf16 (v5p, 4B) -
        # never-slower gates it to big per-shard weights. Below the gate,
        # decode runs the W4A16 fused-upcast path (measured 1.17x) and
        # prefill still uses the int4 MXU dots. The same floor gates
        # whether a quantized linear materializes its packed companion at
        # all (``should_pack_int4_companion``).
        and packed_bytes >= W4A4_FUSED_PAIR_MIN_PACKED_BYTES
    ):
        # Packed gate/up halves come from splitting the packed fused array
        # along its columns (rows are packed K-pairs, so the column split
        # matches the unpacked layout exactly).
        from ejkernel.modules import split_gate_up as _split_packed

        gate_packed, up_packed = _split_packed(gu_packed, layout=layout, segments=segments)
        kwargs["packed_weights"] = (gate_packed, up_packed, dn_packed)
    from easydel.operations import resolve_operation

    fused_mlp_op = resolve_operation("fused_mlp", config, runtime_dtype=x2d.dtype)
    return fused_mlp_op(
        x2d,
        gate_up=gu_codes,
        w_down=dn_codes,
        gate_up_layout=layout,
        gate_up_segments=segments,
        gate_scale=gu_scales,
        down_scale=dn_scales,
        activation=act,
        act_params=act_params,
        **kwargs,
    )


def _legacy_composition(
    mlp,
    config,
    hidden_states: jax.Array,
    *,
    activations_in_float32: bool = False,
) -> jax.Array:
    """The exact composition the modeling files ran before the helper.

    Declared-combine families (SITU, clamped SwiGLU, ...) run their combine
    here too - for them ``act_fn(gate) * up`` would be wrong math, so the
    same declared combine executes on both the fused and fallback paths.
    """
    gate_proj = getattr(mlp, getattr(mlp, "_gate_proj_name", "gate_proj"), None)
    up_proj = getattr(mlp, getattr(mlp, "_up_proj_name", "up_proj"), None)
    down_proj = getattr(mlp, getattr(mlp, "_down_proj_name", "down_proj"))
    if gate_proj is not None and up_proj is not None:
        gate_raw = checkpoint_name(gate_proj(hidden_states), "mlp_gate_raw")
        up = checkpoint_name(up_proj(hidden_states), "mlp_up")
    else:
        gate_up_proj = getattr(mlp, getattr(mlp, "_gate_up_proj_name", "gate_up_proj"))
        gate_up = checkpoint_name(gate_up_proj(hidden_states), "mlp_gate_up")
        gate_raw, up = split_fused_gate_up_projection(gate_up, config=config)
    declared = _declared_combine(mlp)
    if declared is not None:
        name, params = declared
        hidden = checkpoint_name(resolve_mlp_combine(name, params)(gate_raw, up), "mlp_gate")
        return checkpoint_name(down_proj(hidden), "mlp_down")
    if activations_in_float32:
        out_dtype = getattr(mlp, "dtype", hidden_states.dtype)
        gate_f32 = checkpoint_name(mlp.act_fn(gate_raw.astype(jnp.float32)), "mlp_gate")
        hidden = (gate_f32 * up.astype(jnp.float32)).astype(out_dtype)
        return checkpoint_name(down_proj(hidden), "mlp_down")
    gate = checkpoint_name(mlp.act_fn(gate_raw), "mlp_gate")
    return checkpoint_name(down_proj(gate * up), "mlp_down")


def _try_gpu_gated_direct_decode(
    mlp,
    config: EasyDeLBaseConfig,
    hidden_states: jax.Array,
    *,
    activations_in_float32: bool = False,
) -> jax.Array | None:
    """Dispatch tiny-batch (``1 <= T <= 2``) GPU inference gated MLPs to TileLang ``direct_moe_decode`` (E=1, K=1).

    Replaces XLA's ~1.8 TB/s ``input_reduce_fusion`` GEMV lowering on dense and
    shared-expert gated MLPs (DeepSeek, Qwen, GLM-5, Kimi — including
    ``clamped_swiglu``) with a ~6 TB/s Blackwell-tuned split-K TileLang GEMV
    kernel; for ``T >= 4`` cuBLAS Tensor-Core GEMM reads weights once and wins.
    """
    del activations_in_float32  # direct_moe_decode always computes activation in fp32
    if (
        not is_inference_mode()
        or jax.default_backend() != "gpu"
        or hidden_states.ndim < 2
        or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        or _mlp_is_batch_or_jvp_tracer(hidden_states)
    ):
        return None

    num_tokens = math.prod(int(d) for d in hidden_states.shape[:-1])
    if not (1 <= num_tokens <= 2):
        return None

    act_limit: float | None = None
    declared = _declared_combine(mlp)
    if declared is not None:
        decl_name, decl_params = declared
        if decl_name == "clamped_swiglu" and len(decl_params) == 1:
            limit_f = float(decl_params[0])
            if math.isfinite(limit_f) and limit_f > 0.0:
                direct_act = "clamped_swiglu"
                act_limit = limit_f
            else:
                return None
        else:
            return None
    else:
        act = _act_name(config, mlp)
        if act == "silu":
            direct_act = "swiglu"
        elif act == "gelu_tanh":
            direct_act = "geglu"
        else:
            return None

    gate_up_proj = getattr(mlp, getattr(mlp, "_gate_up_proj_name", "gate_up_proj"), None)
    down_proj = getattr(mlp, getattr(mlp, "_down_proj_name", "down_proj"), None)
    if gate_up_proj is None or down_proj is None:
        return None
    if isinstance(gate_up_proj, ParallelLinearQuantized) or isinstance(down_proj, ParallelLinearQuantized):
        return None
    if any(spx.quantization.rule_for(proj, "dot_general") is not None for proj in (gate_up_proj, down_proj)):
        return None
    if getattr(gate_up_proj, "lora_a", None) is not None or getattr(down_proj, "lora_a", None) is not None:
        return None
    if getattr(gate_up_proj, "quant_config", None) is not None or getattr(down_proj, "quant_config", None) is not None:
        return None
    if getattr(gate_up_proj, "output_scale", 1.0) != 1.0 or getattr(down_proj, "output_scale", 1.0) != 1.0:
        return None
    if getattr(gate_up_proj, "scale", None) is not None or getattr(down_proj, "scale", None) is not None:
        return None

    wf_param = getattr(gate_up_proj, "weight", None)
    if wf_param is None:
        wf_param = getattr(gate_up_proj, "kernel", None)
    wd_param = getattr(down_proj, "weight", None)
    if wd_param is None:
        wd_param = getattr(down_proj, "kernel", None)
    if wf_param is None or wd_param is None:
        return None
    wf = getattr(wf_param, "value", wf_param)
    wd = getattr(wd_param, "value", wd_param)
    if not isinstance(wf, jax.Array) or not isinstance(wd, jax.Array):
        return None
    if tensor_parallel_size(config, arr=wf) > 1:
        return None
    hidden_dim = int(hidden_states.shape[-1])
    if wf.ndim != 2 or wd.ndim != 2:
        return None
    if int(wf.shape[0]) != hidden_dim or int(wd.shape[1]) != hidden_dim or int(wf.shape[1]) != 2 * int(wd.shape[0]):
        return None

    supported = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
    if (
        jnp.dtype(hidden_states.dtype) not in supported
        or jnp.dtype(wf.dtype) not in supported
        or jnp.dtype(wd.dtype) not in supported
    ):
        return None
    if _mlp_is_batch_or_jvp_tracer(hidden_states, wf, wd) or _mlp_is_multi_device_sharded(
        hidden_states, wf, wd, config=config
    ):
        return None
    if not direct_moe_decode_tilelang_available():
        return None

    gu_b_param = getattr(gate_up_proj, "bias", None)
    dn_b_param = getattr(down_proj, "bias", None)
    gu_b = None if gu_b_param is None else getattr(gu_b_param, "value", gu_b_param)
    dn_b = None if dn_b_param is None else getattr(dn_b_param, "value", dn_b_param)
    if (gu_b is not None and not isinstance(gu_b, jax.Array)) or (dn_b is not None and not isinstance(dn_b, jax.Array)):
        return None

    compute_dtype = getattr(mlp, "dtype", None) or hidden_states.dtype
    x2d = hidden_states.reshape(num_tokens, hidden_dim).astype(compute_dtype)
    topk_ids = jnp.zeros((num_tokens, 1), dtype=jnp.int32)
    topk_weights = jnp.ones((num_tokens, 1), dtype=jnp.float32)
    out2d = direct_moe_decode(
        x2d,
        topk_ids,
        topk_weights,
        wf[None, :, :].astype(compute_dtype),
        wd[None, :, :].astype(compute_dtype),
        activation=direct_act,
        act_limit=act_limit,
        w_up_bias=None if gu_b is None else gu_b[None, :].astype(compute_dtype),
        w_down_bias=None if dn_b is None else dn_b[None, :].astype(compute_dtype),
        transpose_weights=False,
        platform="tilelang",
    )
    return out2d.reshape(hidden_states.shape)


def gated_mlp_forward(
    mlp,
    hidden_states: jax.Array,
    *,
    dropout: tp.Callable[[jax.Array], jax.Array] | None = None,
    output_scale: float | None = None,
    activations_in_float32: bool = False,
) -> jax.Array:
    """Shared forward for standard gated MLP blocks.

    Args:
        mlp: The modeling MLP module. Expected attributes: ``config``,
            ``act_fn``, ``down_proj``, and either ``gate_up_proj`` (fused)
            or ``gate_proj``/``up_proj`` (separate).
        hidden_states: Activations ``[..., hidden]``.
        dropout: Optional callable applied after the down projection
            (e.g. ``self.dropout`` for families that keep MLP dropout).
        output_scale: Optional scalar multiplier applied right after the
            down projection (Falcon-H1's muP ``down_multiplier``).

    Returns:
        ``[..., hidden]`` activations, logical-sharded, tagged
        ``"mlp_output"``.
    """
    config = mlp.config
    hidden_states = apply_logical_sharding(
        hidden_states,
        dynamic_axes=common_types.HiddenStateSharding,
        partition_manager=config.runtime_sharding_resolver,
    )

    out = None
    # ``use_fused_mlp`` is a declared EasyDeLBaseConfig field (default True);
    # setting it False forces the legacy unfused composition. The repo-wide
    # ``FORCE_NATIVE_RUNTIME`` convention (same flag the FusedMlpOp adapter
    # honors) also forces the unfused native composition so the standard
    # numerics bisection covers this route.
    fused_route_allowed = (
        config.use_fused_mlp
        and getattr(mlp, "gate_up_proj", None) is not None
        and hidden_states.ndim >= 2
        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
    )
    inference = is_inference_mode()
    if fused_route_allowed and not inference and _uses_name_based_remat(config):
        # The fused route's custom_vjp pins two bf16 [m, intermediate]
        # residuals and drops the checkpoint_name tags, so name-based remat
        # policies (MLP_NOTSAVEABLE family, SAVE_ONLY/EXCEPT_THESE_NAMES)
        # would silently lose effect during training. Inference has no
        # backward pass and keeps the fused route.
        fused_route_allowed = False
    if fused_route_allowed:
        if (
            inference
            and isinstance(mlp.gate_up_proj, ParallelLinearQuantized)
            and resolve_gather_shared_projection_input(config, hidden_states)
        ):
            # The quantized fused route carries no shardings of its own: with a feature-sharded input the
            # partitioner moves the gate/up contraction onto another mesh axis and all-reduces int32 partial sums
            # across it. Gathered over tensor parallelism once, gate/up contract locally. The bf16 route keeps its
            # input as is: its shard_map in_specs are resolved from the hidden-state layout.
            hidden_states = gather_shared_input(hidden_states, config)
        lead = hidden_states.shape[:-1]
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        specs = _resolved_specs(mlp, config, hidden_states)
        out2d = _dense_fused_call(mlp, config, x2d, specs)
        if out2d is None and inference:
            # QUANT fused route is inference-only: its frozen-weight
            # custom_vjp gives hard-zero gradients to trainable quant_scales
            # leaves, and there is no per-leaf requires-grad signal at trace
            # time to detect whether scales are being trained (the STE
            # trainer decides the differentiation set outside this module).
            # bf16 fused stays available for training above.
            out2d = _quantized_fused_call(mlp, config, x2d)
        if out2d is not None:
            out = checkpoint_name(out2d.reshape(*lead, out2d.shape[-1]), "mlp_down")

    if out is None and inference and config.use_fused_mlp:
        direct_out = _try_gpu_gated_direct_decode(
            mlp,
            config,
            hidden_states,
            activations_in_float32=activations_in_float32,
        )
        if direct_out is not None:
            out = checkpoint_name(direct_out, "mlp_down")

    if out is None:
        out = _legacy_composition(
            mlp,
            config,
            hidden_states,
            activations_in_float32=activations_in_float32,
        )

    if output_scale is not None:
        out = out * output_scale
    if dropout is not None:
        out = dropout(out)
    out = apply_logical_sharding(
        out,
        dynamic_axes=common_types.HiddenStateSharding,
        partition_manager=config.runtime_sharding_resolver,
    )
    return checkpoint_name(out, "mlp_output")


class GatedMLP(spx.Module):
    """Parameterized dense gated MLP supporting fused and separate gate/up layouts.

    Projections live directly under the configured attribute names (default
    ``gate_up_proj`` and ``down_proj`` for fused layouts, or ``gate_proj``,
    ``up_proj``, and ``down_proj`` for unfused layouts) so model-specific
    subclasses preserve their exact checkpoint parameter paths. The shared
    forward preserves fused-kernel dispatch, logical sharding, optional
    residual dropout, and remat tags.
    """

    _fused_gate_up: bool = True
    _source_is_fused: bool = False
    _use_bias: bool = False
    _use_bias_attr: str | None = None
    _hidden_act_attr: str = "hidden_act"
    _hidden_size_attr: str = "hidden_size"
    _intermediate_size_attr: str = "intermediate_size"
    _initializer_range_attr: str = "initializer_range"
    _dropout_rate_attr: str | None = None
    _gate_proj_name: str = "gate_proj"
    _up_proj_name: str = "up_proj"
    _down_proj_name: str = "down_proj"
    _gate_up_proj_name: str = "gate_up_proj"
    _down_proj_class: type | None = None
    _include_bias_in_reform: bool | None = None
    _default_dtype: jnp.dtype = jnp.bfloat16
    _default_param_dtype: jnp.dtype = jnp.bfloat16
    _default_precision: jax.lax.PrecisionLike = None

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype | None = None,
        param_dtype: jnp.dtype | None = None,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        kernel_init: jax.nn.initializers.Initializer | None = None,
        use_bias: bool | None = None,
        hidden_act: str | None = None,
        act_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
        layer_idx: int | None = None,
        source_is_fused: bool | None = None,
        include_bias_in_reform: bool | None = None,
        fused_gate_up: bool | None = None,
        dropout_rate: float | None = None,
        gate_proj_name: str | None = None,
        up_proj_name: str | None = None,
        down_proj_name: str | None = None,
        gate_up_proj_name: str | None = None,
        down_proj_class: type | None = None,
    ):
        """Initialize column/row-parallel gated projections.

        Args:
            config: Configuration providing hidden/intermediate sizes, activation,
                initializer range, and runtime sharding settings.
            dtype: Activation computation dtype (defaults to ``_default_dtype``).
            param_dtype: Parameter storage dtype (defaults to ``_default_param_dtype``).
            precision: Matmul precision (defaults to ``_default_precision`` when None).
            rngs: Random number streams.
            hidden_size: Optional input/output-width override.
            intermediate_size: Optional intermediate-width override.
            kernel_init: Initializer for all projections. Defaults to
                ``normal(getattr(config, _initializer_range_attr))``.
            use_bias: Whether projections include learnable biases. ``None`` reads
                ``_use_bias_attr`` from ``config`` if set, else ``_use_bias``.
            hidden_act: Optional activation name override; ignored when ``act_fn`` is set.
            act_fn: Optional explicit activation callable overriding ``ACT2FN[hidden_act]``.
            layer_idx: Optional layer index accepted for API parity with layer builders.
            source_is_fused: Whether upstream HF checkpoints store ``gate_up_proj`` pre-fused.
            include_bias_in_reform: Explicit ``include_bias`` override for ``build_reform_param``.
            fused_gate_up: Whether to fuse gate and up projections into one linear (default True).
            dropout_rate: Optional output dropout rate applied after ``down_proj``.
            gate_proj_name: Attribute name for separate gate projection (default ``"gate_proj"``).
            up_proj_name: Attribute name for separate up projection (default ``"up_proj"``).
            down_proj_name: Attribute name for down projection (default ``"down_proj"``).
            gate_up_proj_name: Attribute name for fused gate/up projection (default ``"gate_up_proj"``).
            down_proj_class: Optional linear class override for ``down_proj`` (default ``RowParallelLinear``).
        """
        from easydel.infra.utils import ACT2FN

        if dtype is None:
            dtype = self._default_dtype
        if param_dtype is None:
            param_dtype = self._default_param_dtype
        if precision is None and self._default_precision is not None:
            precision = self._default_precision

        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        hidden_size = hidden_size or getattr(config, self._hidden_size_attr)
        self.hidden_size = hidden_size
        intermediate_size = intermediate_size or getattr(config, self._intermediate_size_attr)
        self.intermediate_size = intermediate_size

        if use_bias is None:
            use_bias = bool(getattr(config, self._use_bias_attr, False)) if self._use_bias_attr else self._use_bias
        if source_is_fused is None:
            source_is_fused = self._source_is_fused
        if fused_gate_up is None:
            fused_gate_up = self._fused_gate_up
        self._fused_gate_up = fused_gate_up
        if include_bias_in_reform is not None:
            self._include_bias_in_reform = include_bias_in_reform

        if gate_proj_name is not None:
            self._gate_proj_name = gate_proj_name
        if up_proj_name is not None:
            self._up_proj_name = up_proj_name
        if down_proj_name is not None:
            self._down_proj_name = down_proj_name
        if gate_up_proj_name is not None:
            self._gate_up_proj_name = gate_up_proj_name

        if kernel_init is None:
            kernel_init = jax.nn.initializers.normal(getattr(config, self._initializer_range_attr))

        down_cls = down_proj_class or self._down_proj_class or RowParallelLinear

        if fused_gate_up:
            setattr(
                self,
                self._gate_up_proj_name,
                ColumnParallelLinear(
                    hidden_size,
                    (intermediate_size, intermediate_size),
                    dtype=dtype,
                    param_dtype=param_dtype,
                    use_bias=use_bias,
                    kernel_init=kernel_init,
                    precision=precision,
                    rngs=rngs,
                    layout=dense_gate_up_layout(intermediate_size, source_is_fused=source_is_fused),
                ),
            )
        else:
            setattr(
                self,
                self._gate_proj_name,
                ColumnParallelLinear(
                    hidden_size,
                    intermediate_size,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    use_bias=use_bias,
                    kernel_init=kernel_init,
                    precision=precision,
                    rngs=rngs,
                ),
            )
            setattr(
                self,
                self._up_proj_name,
                ColumnParallelLinear(
                    hidden_size,
                    intermediate_size,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    use_bias=use_bias,
                    kernel_init=kernel_init,
                    precision=precision,
                    rngs=rngs,
                ),
            )

        setattr(
            self,
            self._down_proj_name,
            down_cls(
                intermediate_size,
                hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                use_bias=use_bias,
                kernel_init=kernel_init,
                precision=precision,
                rngs=rngs,
            ),
        )

        if dropout_rate is None and self._dropout_rate_attr is not None:
            dropout_rate = getattr(config, self._dropout_rate_attr, None)
        if dropout_rate is not None:
            self.dropout = spx.nn.Dropout(rate=dropout_rate, rngs=rngs)

        if act_fn is not None:
            self.act_fn = act_fn
        else:
            act_name = hidden_act if hidden_act is not None else getattr(config, self._hidden_act_attr)
            self.act_fn = ACT2FN[act_name]

    @property
    def reform_param(self):
        """Checkpoint rules fusing gate/up weights without adding a path prefix."""
        if not self._fused_gate_up:
            return {}
        proj = getattr(self, self._gate_up_proj_name)
        if self._include_bias_in_reform is None:
            return proj.build_reform_param(self._gate_up_proj_name, config=self.config)
        return proj.build_reform_param(
            self._gate_up_proj_name,
            config=self.config,
            include_bias=self._include_bias_in_reform,
        )

    def forward(self, hidden_states: jax.Array) -> jax.Array:
        """Apply the gated MLP with shared fused/unfused dispatch.

        Args:
            hidden_states: Input activations ``[..., hidden_size]``.

        Returns:
            Transformed activations with the same shape as the input.
        """
        return gated_mlp_forward(self, hidden_states, dropout=getattr(self, "dropout", None))


def _canonical_ungated_direct_act(name: str | None) -> str | None:
    """Map EasyDeL activation names to ``direct_moe_decode`` canonical ungated names."""
    if not isinstance(name, str):
        return None
    low = name.strip().lower()
    if low in ("relu2", "relu_squared", "squared_relu"):
        return "relu2"
    if low in ("silu", "swish"):
        return "silu"
    if low in ("gelu_new", "gelu_pytorch_tanh", "gelu_approx"):
        return "gelu"
    return None


def _mlp_is_batch_or_jvp_tracer(*arrays: jax.Array | None) -> bool:
    """Return True when any operand is inside ``jax.vmap`` or forward-mode ``jax.jvp``."""
    from jax._src.interpreters import ad, batching

    return any(isinstance(arr, (batching.BatchTracer, ad.JVPTracer)) for arr in arrays if arr is not None)


def _mlp_is_multi_device_sharded(*arrays: jax.Array | None, config: tp.Any = None) -> bool:
    """Return True if any array, tracer, or active non-manual mesh spans >1 device."""
    ambient = jax.sharding.get_abstract_mesh()
    in_full_manual = (
        not ambient.empty
        and bool(ambient.manual_axes)
        and not any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
    )
    if not in_full_manual:
        if not ambient.empty and int(getattr(ambient, "size", 1)) > 1:
            return True
        stage_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
        if stage_mesh is not None and int(getattr(stage_mesh, "size", 1)) > 1:
            return True
        cfg_mesh = getattr(config, "mesh", None) if config is not None else None
        if cfg_mesh is not None:
            raw_mesh = getattr(cfg_mesh, "jax_mesh", cfg_mesh)
            if int(getattr(raw_mesh, "size", 1)) > 1:
                return True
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


class UngatedMLP(spx.Module):
    """Shared ungated two-layer feed-forward block (``down_proj(act_fn(up_proj(x)))``).

    Mirrors :class:`GatedMLP` for architectures whose MLP applies a single
    expansion projection followed by an activation (e.g. Phi, Falcon, GPT-J,
    GPT-NeoX, MPT, GIDD, GPT-2). Projection attribute names are configurable
    so model subclasses preserve exact checkpoint parameter paths.
    """

    _up_proj_name: str = "up_proj"
    _down_proj_name: str = "down_proj"
    _up_proj_class: type | None = None
    _down_proj_class: type | None = None
    _use_bias: bool = False
    _use_bias_attr: str | None = None
    _hidden_act_attr: str = "hidden_act"
    _hidden_size_attr: str = "hidden_size"
    _intermediate_size_attr: str = "intermediate_size"
    _intermediate_multiplier: int | None = None
    _initializer_range_attr: str = "initializer_range"
    _dropout_rate_attr: str | None = None
    _dropout_attr_name: str = "dropout"
    _scale: str | None = None
    _act_attr_name: str = "act_fn"
    _apply_logical_sharding_in_forward: bool = True
    _checkpoint_names: tuple[str | None, str | None, str | None, str | None] = (
        "mlp_up",
        "mlp_act",
        "mlp_down",
        "mlp_output",
    )

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        kernel_init: jax.nn.initializers.Initializer | None = None,
        use_bias: bool | None = None,
        hidden_act: str | None = None,
        act_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
        apply_logical_sharding_in_forward: bool | None = None,
        checkpoint_names: tuple[str | None, str | None, str | None, str | None] | None = None,
        up_proj_name: str | None = None,
        down_proj_name: str | None = None,
        dropout_rate: float | None = None,
        dropout_attr_name: str | None = None,
        scale: str | None = None,
        up_proj_class: type | None = None,
        down_proj_class: type | None = None,
        up_proj_kwargs: dict[str, tp.Any] | None = None,
        down_proj_kwargs: dict[str, tp.Any] | None = None,
    ):
        """Initialize column/row-parallel ungated projections.

        Args:
            config: Model configuration.
            dtype: Activation computation dtype.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision.
            rngs: Random number streams, consumed by up then down projection.
            hidden_size: Optional input/output-width override.
            intermediate_size: Optional intermediate-width override.
            kernel_init: Initializer for both projections.
            use_bias: Whether projections include biases. ``None`` resolves via
                ``_use_bias_attr`` / ``_use_bias``.
            hidden_act: Optional activation name override; ignored when ``act_fn`` is set.
            act_fn: Optional explicit activation callable overriding ``ACT2FN[hidden_act]``.
            apply_logical_sharding_in_forward: Whether to constrain input/output with
                ``HiddenStateSharding`` in :meth:`forward`.
            checkpoint_names: 4-tuple ``(up_name, act_name, down_name, output_name)``.
            up_proj_name: Attribute name for up projection (default ``"up_proj"``).
            down_proj_name: Attribute name for down projection (default ``"down_proj"``).
            dropout_rate: Optional dropout rate applied after down projection.
            dropout_attr_name: Attribute name for dropout module (default ``"dropout"``).
            scale: Optional linear scale mode (e.g. ``"fan_in"`` for GIDD).
            up_proj_class: Optional class override for up projection (default ``ColumnParallelLinear``).
            down_proj_class: Optional class override for down projection (default ``RowParallelLinear``).
            up_proj_kwargs: Extra kwargs forwarded to ``up_proj_class``.
            down_proj_kwargs: Extra kwargs forwarded to ``down_proj_class``.
        """
        from easydel.infra.utils import ACT2FN

        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        if up_proj_name is not None:
            self._up_proj_name = up_proj_name
        if down_proj_name is not None:
            self._down_proj_name = down_proj_name
        if dropout_attr_name is not None:
            self._dropout_attr_name = dropout_attr_name

        resolved_hidden = int(hidden_size or getattr(config, self._hidden_size_attr))
        self.hidden_size = resolved_hidden
        if intermediate_size is not None:
            resolved_inter = int(intermediate_size)
        else:
            cfg_inter = getattr(config, self._intermediate_size_attr, None)
            if cfg_inter is not None:
                resolved_inter = int(cfg_inter)
            elif self._intermediate_multiplier is not None:
                resolved_inter = resolved_hidden * self._intermediate_multiplier
            else:
                resolved_inter = 4 * resolved_hidden
        self.intermediate_size = resolved_inter

        if apply_logical_sharding_in_forward is None:
            apply_logical_sharding_in_forward = self._apply_logical_sharding_in_forward
        self.apply_logical_sharding_in_forward = bool(apply_logical_sharding_in_forward)
        self.checkpoint_names = self._checkpoint_names if checkpoint_names is None else checkpoint_names

        if use_bias is None:
            use_bias = bool(getattr(config, self._use_bias_attr, False)) if self._use_bias_attr else self._use_bias
        if scale is None:
            scale = self._scale

        if kernel_init is None:
            init_std = getattr(config, self._initializer_range_attr, 0.02)
            kernel_init = jax.nn.initializers.normal(init_std)

        up_cls = up_proj_class or self._up_proj_class or ColumnParallelLinear
        down_cls = down_proj_class or self._down_proj_class or RowParallelLinear

        base_up_kw: dict[str, tp.Any] = {
            "use_bias": use_bias,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "kernel_init": kernel_init,
            "rngs": rngs,
        }
        base_down_kw: dict[str, tp.Any] = {
            "use_bias": use_bias,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "precision": precision,
            "kernel_init": kernel_init,
            "rngs": rngs,
        }
        if scale is not None:
            base_up_kw["scale"] = scale
            base_down_kw["scale"] = scale
        if up_proj_kwargs:
            base_up_kw.update(up_proj_kwargs)
        if down_proj_kwargs:
            base_down_kw.update(down_proj_kwargs)

        setattr(self, self._up_proj_name, up_cls(self.hidden_size, self.intermediate_size, **base_up_kw))
        setattr(self, self._down_proj_name, down_cls(self.intermediate_size, self.hidden_size, **base_down_kw))

        if dropout_rate is None and self._dropout_rate_attr is not None:
            dropout_rate = getattr(config, self._dropout_rate_attr, None)
        if dropout_rate is not None:
            setattr(self, self._dropout_attr_name, spx.nn.Dropout(rate=dropout_rate, rngs=rngs))

        resolved_act_name = hidden_act or getattr(config, self._hidden_act_attr, None)
        resolved_act = act_fn if act_fn is not None else ACT2FN[resolved_act_name]
        setattr(self, self._act_attr_name, resolved_act)
        self._direct_decode_act: str | None = (
            _canonical_ungated_direct_act(resolved_act_name) if act_fn is None else None
        )
        self._direct_decode_scale = scale

    def _try_gpu_direct_decode(self, hidden_states: jax.Array) -> jax.Array | None:
        """Dispatch tiny-batch (``1 <= T <= 2``) GPU inference to TileLang ``direct_moe_decode`` (E=1, K=1).

        Avoids XLA's slow ``input_reduce_fusion`` GEMV lowering (~1.8 TB/s) on dense and
        shared-expert MLPs during single/pair-token decode, saturating Blackwell HBM
        bandwidth (~5.5-6.5 TB/s); ``T >= 4`` routes to cuBLAS Tensor Cores.
        """
        if (
            not is_inference_mode()
            or not getattr(self.config, "use_fused_mlp", True)
            or jax.default_backend() != "gpu"
            or self._direct_decode_act is None
            or self._direct_decode_scale is not None
            or getattr(self, self._dropout_attr_name, None) is not None
            or hidden_states.ndim < 2
            or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            or tensor_parallel_size(self.config) > 1
            or _mlp_is_batch_or_jvp_tracer(hidden_states)
        ):
            return None

        num_tokens = math.prod(int(d) for d in hidden_states.shape[:-1])
        if not (1 <= num_tokens <= 2):
            return None

        up_proj = getattr(self, self._up_proj_name)
        down_proj = getattr(self, self._down_proj_name)
        if isinstance(up_proj, ParallelLinearQuantized) or isinstance(down_proj, ParallelLinearQuantized):
            return None
        if any(spx.quantization.rule_for(proj, "dot_general") is not None for proj in (up_proj, down_proj)):
            return None
        if getattr(up_proj, "lora_a", None) is not None or getattr(down_proj, "lora_a", None) is not None:
            return None
        if getattr(up_proj, "quant_config", None) is not None or getattr(down_proj, "quant_config", None) is not None:
            return None
        if getattr(up_proj, "output_scale", 1.0) != 1.0 or getattr(down_proj, "output_scale", 1.0) != 1.0:
            return None

        up_k_param = getattr(up_proj, "weight", None)
        if up_k_param is None:
            up_k_param = getattr(up_proj, "kernel", None)
        down_k_param = getattr(down_proj, "weight", None)
        if down_k_param is None:
            down_k_param = getattr(down_proj, "kernel", None)
        if up_k_param is None or down_k_param is None:
            return None
        up_w = getattr(up_k_param, "value", up_k_param)
        down_w = getattr(down_k_param, "value", down_k_param)
        if not isinstance(up_w, jax.Array) or not isinstance(down_w, jax.Array):
            return None
        if up_w.ndim != 2 or down_w.ndim != 2:
            return None
        if int(up_w.shape[0]) != int(hidden_states.shape[-1]) or int(down_w.shape[0]) != int(up_w.shape[1]):
            return None
        if int(down_w.shape[1]) != int(hidden_states.shape[-1]):
            return None

        supported = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
        if (
            jnp.dtype(hidden_states.dtype) not in supported
            or jnp.dtype(up_w.dtype) not in supported
            or jnp.dtype(down_w.dtype) not in supported
        ):
            return None

        if _mlp_is_batch_or_jvp_tracer(hidden_states, up_w, down_w) or _mlp_is_multi_device_sharded(
            hidden_states, up_w, down_w, config=self.config
        ):
            return None
        if not direct_moe_decode_tilelang_available():
            return None

        up_b_param = getattr(up_proj, "bias", None)
        down_b_param = getattr(down_proj, "bias", None)
        up_b = None if up_b_param is None else getattr(up_b_param, "value", up_b_param)
        down_b = None if down_b_param is None else getattr(down_b_param, "value", down_b_param)
        if (up_b is not None and not isinstance(up_b, jax.Array)) or (
            down_b is not None and not isinstance(down_b, jax.Array)
        ):
            return None

        x2d = hidden_states.reshape(num_tokens, int(hidden_states.shape[-1])).astype(self.dtype)
        topk_ids = jnp.zeros((num_tokens, 1), dtype=jnp.int32)
        topk_weights = jnp.ones((num_tokens, 1), dtype=jnp.float32)
        out2d = direct_moe_decode(
            x2d,
            topk_ids,
            topk_weights,
            up_w[None, :, :].astype(self.dtype),
            down_w[None, :, :].astype(self.dtype),
            activation=self._direct_decode_act,
            w_up_bias=None if up_b is None else up_b[None, :].astype(self.dtype),
            w_down_bias=None if down_b is None else down_b[None, :].astype(self.dtype),
            transpose_weights=False,
            platform="tilelang",
        )
        return out2d.reshape(hidden_states.shape)

    def forward(self, hidden_states: jax.Array, deterministic: bool = True) -> jax.Array:
        """Apply ``down_proj(act_fn(up_proj(hidden_states)))`` with optional dropout.

        Args:
            hidden_states: Input activations ``[..., hidden_size]``.
            deterministic: Unused compatibility parameter retained for callers
                passing ``deterministic=True`` (dropout mode is controlled via
                Spectrax eval/train state).

        Returns:
            Transformed activations with the same shape as ``hidden_states``.
        """
        del deterministic
        up_tag, act_tag, down_tag, out_tag = self.checkpoint_names
        if self.apply_logical_sharding_in_forward:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        direct_out = self._try_gpu_direct_decode(hidden_states)
        if direct_out is not None:
            down = checkpoint_name(direct_out, down_tag) if down_tag is not None else direct_out
        else:
            act_fn = getattr(self, self._act_attr_name)
            # On GPU inference, EasyDeL sets ``--xla_gpu_triton_gemm_any=true``. Because cuBLASLt has no native
            # ``relu2`` epilogue, XLA fuses ``up_proj + relu2`` (or ``relu2 + down_proj`` if only ``up`` is fenced)
            # into a slow Triton ``gemm_fusion_dot`` (~419 us vs ~184 us cuBLAS on Blackwell B300). Fencing both
            # sides of ``relu2`` during GPU inference keeps both dense GEMMs on cuBLASLt with zero effect on TPU,
            # training, or activations with native cuBLASLt epilogues.
            fence_gpu_relu2 = (
                is_inference_mode()
                and jax.default_backend() == "gpu"
                and (self._direct_decode_act == "relu2" or getattr(act_fn, "__name__", None) == "relu2")
            )
            up = getattr(self, self._up_proj_name)(hidden_states)
            if up_tag is not None:
                up = checkpoint_name(up, up_tag)
            if fence_gpu_relu2:
                up = jax.lax.optimization_barrier(up)
            act = act_fn(up)
            if act_tag is not None:
                act = checkpoint_name(act, act_tag)
            if fence_gpu_relu2:
                act = jax.lax.optimization_barrier(act)
            down = getattr(self, self._down_proj_name)(act)
            if down_tag is not None:
                down = checkpoint_name(down, down_tag)
            dropout = getattr(self, self._dropout_attr_name, None)
            if dropout is not None:
                down = dropout(down)
        if self.apply_logical_sharding_in_forward:
            down = apply_logical_sharding(
                down,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        if out_tag is not None:
            down = checkpoint_name(down, out_tag)
        return down


def clamped_swiglu(gate, up, *, limit: float, act_fn):
    """SwiGLU with both branches clamped before the product.

    ``act_fn(clip(gate, max=limit)) * clip(up, -limit, +limit)``.

    Note this is **not** the OAI variant: there is no ``+1`` shift on the up
    branch and no sigmoid gain. Use :func:`swiglu_oai` for that one -- the two
    were mistaken for each other during a duplication survey, and they are not
    interchangeable.

    Args:
        gate: Gate projection output.
        up: Up projection output.
        limit: Clamp bound; gate is clamped from above only, up on both sides.
        act_fn: Activation applied to the clamped gate.

    Returns:
        Activated intermediate tensor, same shape as ``gate``.
    """
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return act_fn(gate) * up


def swiglu_oai(gate, up, *, alpha: float, limit: float):
    """OAI-style clamped SwiGLU with a shifted up branch.

    ``(clip(up, -limit, limit) + 1) * (g * sigmoid(g * alpha))`` where
    ``g = clip(gate, max=limit)``. The ``+1`` keeps the multiplicative path
    well-defined when ``up`` is exactly zero.

    Distinct from :func:`clamped_swiglu`; see the note there.

    Args:
        gate: Gate projection output.
        up: Up projection output.
        alpha: Sigmoid gain of the Swish-style gate.
        limit: Clamp bound.

    Returns:
        Activated intermediate tensor, same shape as ``gate``.
    """
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return (up + 1) * (gate * jax.nn.sigmoid(gate * alpha))


def softcapped_swiglu(
    gate,
    up,
    *,
    gate_cap: float,
    up_cap: float | None = None,
    linear_beta: float | None = None,
):
    """SwiGLU with tanh softcap on the gate branch and optional softcap on the up branch (Inkling 2 / Kimi SITU).

    Computes ``(tanh(g / gate_cap) * gate_cap) * sigmoid(g) * u_eff`` in float32 and
    casts back to ``gate.dtype``, where ``u_eff = tanh(u / cap) * cap`` when a non-zero
    up-branch cap is provided via ``up_cap`` or its Kimi alias ``linear_beta``, and
    ``u_eff = u`` otherwise. Notably, ``sigmoid`` receives the *uncapped* gate ``g``.

    Args:
        gate: Gate projection output.
        up: Up (linear) projection output.
        gate_cap: Tanh softcap applied to the linear gate factor (Kimi SITU ``beta``).
        up_cap: Optional tanh softcap applied to the up branch. ``None`` or ``0.0``
            leaves ``up`` uncapped. Mutually exclusive with ``linear_beta``.
        linear_beta: Optional alias for ``up_cap`` matching Kimi Linear's SITU
            parameterization (``None`` or ``0.0`` disables up-branch softcapping).

    Returns:
        Activated intermediate tensor, same shape and dtype as ``gate``.

    Raises:
        ValueError: If both ``up_cap`` and ``linear_beta`` are specified.
    """
    if up_cap is not None and linear_beta is not None:
        raise ValueError("Specify at most one of `up_cap` or `linear_beta`.")
    eff_up_cap = up_cap if up_cap is not None else linear_beta
    input_dtype = gate.dtype
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    activated = (jnp.tanh(g / gate_cap) * gate_cap) * jax.nn.sigmoid(g)
    if eff_up_cap:
        u = jnp.tanh(u / eff_up_cap) * eff_up_cap
    return (activated * u).astype(input_dtype)
