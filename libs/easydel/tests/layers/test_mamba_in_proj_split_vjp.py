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

"""Tests for Mamba-2 zero-concat ``in_proj`` custom VJP and split depthwise conv1d."""

from __future__ import annotations

import functools
import math
import re
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx
from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.utils import _save_ssm_fwd_policy
from easydel.layers.linear_attention import Mamba2Mixer
from easydel.layers.linear_attention._mamba import _in_proj_and_split
from easydel.layers.linears import ColumnParallelLinear, eLoRA
from easydel.modules.nemotron_h import NemotronHConfig, NemotronHForCausalLM
from easydel.operations.kernels.ssm2 import SSM2Output
from ejkernel.types import MaskInfo
from jax._src.ad_checkpoint import saved_residuals
from jax.ad_checkpoint import checkpoint_name


def _extract_stablehlo_concats(hlo_text: str) -> list[tuple[int, int, str, str]]:
    """Parse ``stablehlo.concatenate`` ops as ``(numel, dim, shape_str, line)``."""
    concats: list[tuple[int, int, str, str]] = []
    for line in hlo_text.splitlines():
        if "stablehlo.concatenate" not in line:
            continue
        shape_match = re.search(r"->\s*tensor<([^>]+)>", line)
        dim_match = re.search(r"dim\s*=\s*(\d+)", line)
        if shape_match is None or dim_match is None:
            continue
        shape_str = shape_match.group(1)
        dims = [int(tok) for tok in shape_str.split("x")[:-1] if tok.isdigit()]
        numel = math.prod(dims) if dims else 0
        concats.append((numel, int(dim_match.group(1)), shape_str, line.strip()))
    return concats


@jax.custom_vjp
def _opaque_ssm2_stub(x: jax.Array, b: jax.Array, c: jax.Array, dt: jax.Array) -> tuple[jax.Array, jax.Array]:
    y = x * (1.0 + jnp.mean(b, axis=(-2, -1), keepdims=True) + jnp.mean(c, axis=(-2, -1), keepdims=True))
    dA = jnp.mean(dt, axis=1)
    return y, dA


def _opaque_ssm2_stub_fwd(
    x: jax.Array,
    b: jax.Array,
    c: jax.Array,
    dt: jax.Array,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    y, dA = _opaque_ssm2_stub(x, b, c, dt)
    y = checkpoint_name(y, "ssm_fwd_out")
    dA = checkpoint_name(dA, "ssm_fwd_dA_cumsum")
    return (y, dA), (x, b, c, dt, y, dA)


def _opaque_ssm2_stub_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    cotangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    x, b, c, dt, _y, dA = res
    gy, _gdA = cotangents
    scale = jnp.sum(dA).astype(x.dtype)
    return (
        gy + scale * 0.0,
        b * 0.0 + jnp.mean(gy, axis=(2, 3), keepdims=True).astype(b.dtype),
        c * 0.0 + jnp.mean(gy, axis=(2, 3), keepdims=True).astype(c.dtype),
        dt * 0.0 + jnp.mean(gy, axis=-1).astype(dt.dtype),
    )


_opaque_ssm2_stub.defvjp(_opaque_ssm2_stub_fwd, _opaque_ssm2_stub_bwd)


def _make_opaque_ssm_op():
    def _ssm_op(*, x, A, B, C, D, dt, **kwargs):
        del A, D, kwargs
        y, _ = _opaque_ssm2_stub(x, B, C, dt)
        return SSM2Output(
            attention_outputs=y,
            ssm_state=jnp.zeros((x.shape[0], x.shape[2], x.shape[3], B.shape[3]), dtype=jnp.float32),
        )

    return _ssm_op


def _make_nemotron_mamba2_config(
    *,
    num_hidden_layers: int = 2,
    use_bias: bool = False,
    use_conv_bias: bool = True,
    gradient_checkpointing: EasyDeLGradientCheckPointers = EasyDeLGradientCheckPointers.SAVE_ATTN_SSM_FWD,
) -> NemotronHConfig:
    return NemotronHConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_hidden_layers,
        hybrid_override_pattern="M" * num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=16,
        mamba_head_dim=32,
        ssm_state_size=32,
        n_groups=4,
        chunk_size=64,
        use_bias=use_bias,
        use_conv_bias=use_conv_bias,
        gradient_checkpointing=gradient_checkpointing,
    )


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    ("use_bias", "use_conv_bias"),
    [
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test_nemotron_h_mamba2_stablehlo_has_zero_large_activation_concats(use_bias: bool, use_conv_bias: bool):
    """Pure-abstract StableHLO check: 2L Mamba-2 NemotronH at S=8192 has zero large activation concats."""
    cfg = _make_nemotron_mamba2_config(
        num_hidden_layers=2,
        use_bias=use_bias,
        use_conv_bias=use_conv_bias,
    )
    model = NemotronHForCausalLM.lazy_init(
        config=cfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    # Stub ssm_op with an opaque custom_vjp (mirroring GPU TileLang ssm2) so the
    # CPU XLA fallback's sequence-axis associative scan does not mask mixer concats.
    for layer in model.model.layers:
        layer.mixer.ssm_op = _make_opaque_ssm_op()

    graphdef, graphstate, graphother = model.split_module()
    input_ids = jax.ShapeDtypeStruct((1, 8192), jnp.int32)

    def loss_fn(state, ids):
        m = model.merge_module(graphdef, state, graphother)
        out = m(input_ids=ids)
        return jnp.mean(out.logits.astype(jnp.float32))

    traced = jax.jit(jax.value_and_grad(loss_fn)).trace(graphstate, input_ids)
    _, grad_aval = traced.out_info
    for layer_idx in range(2):
        layer_params = graphstate["parameters"]["model"]["layers"][layer_idx]["mixer"]
        layer_grads = grad_aval["parameters"]["model"]["layers"][layer_idx]["mixer"]
        for proj_name in ("in_proj", "conv1d"):
            for param_key, param_aval in layer_params[proj_name].items():
                grad_leaf = layer_grads[proj_name][param_key]
                assert grad_leaf.shape == param_aval.shape
                assert grad_leaf.dtype == param_aval.dtype

    hlo = traced.lower().as_text()
    concats = _extract_stablehlo_concats(hlo)
    large_concats = [entry for entry in concats if entry[0] >= 1_000_000]
    assert large_concats == [], f"Unexpected large activation-sized concats: {large_concats}"

    # Verify the compact 2D d_in_proj_kernel concat (128x1296 = 165,888 elems) is emitted once per layer.
    weight_grad_concats = [entry for entry in concats if entry[2] == "128x1296xbf16"]
    assert len(weight_grad_concats) == 2


@pytest.mark.cpu_ok
def test_nemotron_h_mamba2_unmodified_model_has_zero_minor_axis_activation_concats():
    """Real unmodified 2L Mamba-2 NemotronH at S=8192 emits zero large minor-axis (dim=2) concats."""
    cfg = _make_nemotron_mamba2_config(num_hidden_layers=2, use_bias=False, use_conv_bias=True)
    model = NemotronHForCausalLM.lazy_init(
        config=cfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    graphdef, graphstate, graphother = model.split_module()
    input_ids = jax.ShapeDtypeStruct((1, 8192), jnp.int32)

    def loss_fn(state, ids):
        m = model.merge_module(graphdef, state, graphother)
        out = m(input_ids=ids)
        return jnp.mean(out.logits.astype(jnp.float32))

    hlo = jax.jit(jax.value_and_grad(loss_fn)).trace(graphstate, input_ids).lower().as_text()
    large_minor_concats = [entry for entry in _extract_stablehlo_concats(hlo) if entry[1] == 2 and entry[0] >= 1_000_000]
    assert large_minor_concats == [], f"Unexpected large minor-axis concats: {large_minor_concats}"


@pytest.mark.cpu_ok
@pytest.mark.parametrize("use_segments", [False, True])
def test_mamba2_gpu_fused_conv_split_path_traces_with_zero_large_concats(use_segments: bool):
    """Verify the GPU ``use_fused_conv=True`` 3-way split conv path lowers cleanly with zero large concats."""
    import ejkernel.modules as ejm

    cfg = _make_nemotron_mamba2_config(num_hidden_layers=2, use_bias=False, use_conv_bias=True)
    model = NemotronHForCausalLM.lazy_init(
        config=cfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    for layer in model.model.layers:
        layer.mixer.ssm_op = _make_opaque_ssm_op()

    graphdef, graphstate, graphother = model.split_module()
    input_ids = jax.ShapeDtypeStruct((1, 8192), jnp.int32)
    segment_ids = jax.ShapeDtypeStruct((1, 8192), jnp.int32) if use_segments else None

    orig_causal_conv1d = ejm.causal_conv1d
    recorded_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _spy_causal_conv1d(*args, **kwargs):
        recorded_shapes.append((tuple(args[0].shape), tuple(args[1].shape)))
        kwargs["platform"] = "xla"
        return orig_causal_conv1d(*args, **kwargs)

    def loss_fn(state, ids, segs):
        m = model.merge_module(graphdef, state, graphother)
        if segs is not None:
            out = m(input_ids=ids, mask_info=MaskInfo.from_segments(segs))
        else:
            out = m(input_ids=ids)
        return jnp.mean(out.logits.astype(jnp.float32))

    with (
        mock.patch("jax.default_backend", return_value="gpu"),
        mock.patch("ejkernel.modules.causal_conv1d", side_effect=_spy_causal_conv1d),
    ):
        hlo = jax.jit(jax.value_and_grad(loss_fn)).trace(graphstate, input_ids, segment_ids).lower().as_text()

    # 2 layers * 3 channel segments (x: 512, B: 128, C: 128) = 6 calls.
    assert (
        recorded_shapes
        == [
            ((1, 8192, 512), (512, 4)),
            ((1, 8192, 128), (128, 4)),
            ((1, 8192, 128), (128, 4)),
        ]
        * 2
    )
    large_concats = [entry for entry in _extract_stablehlo_concats(hlo) if entry[0] >= 1_000_000]
    assert large_concats == [], f"Unexpected large concats on GPU fused-conv path: {large_concats}"


@pytest.mark.cpu_ok
def test_mamba2_in_proj_split_preserves_selective_remat_policies():
    """Verify ``_save_ssm_fwd_policy`` and ``save_only_these_names`` retain exact checkpoint semantics."""
    cfg = _make_nemotron_mamba2_config(
        num_hidden_layers=1,
        use_bias=True,
        use_conv_bias=True,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )
    model = NemotronHForCausalLM.lazy_init(
        config=cfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    model.model.layers[0].mixer.ssm_op = _make_opaque_ssm_op()
    graphdef, graphstate, graphother = model.split_module()

    def run_mixer(state, hidden):
        m = model.merge_module(graphdef, state, graphother)
        y, _ = m.model.layers[0].mixer(hidden)
        return y

    h_spec = jax.ShapeDtypeStruct((1, 8192, 128), jnp.bfloat16)

    # 1) _save_ssm_fwd_policy: must save ONLY block input + ssm_fwd_out (no in_proj or conv_out leaks).
    ssm_fwd_res = saved_residuals(
        functools.partial(jax.remat, policy=_save_ssm_fwd_policy)(run_mixer), graphstate, h_spec
    )
    seq_res_ssm = [(tuple(v.shape), v.dtype) for v, _ in ssm_fwd_res if 8192 in v.shape]
    assert ((1, 8192, 128), jnp.dtype(jnp.bfloat16)) in seq_res_ssm
    assert ((1, 8192, 16, 32), jnp.dtype(jnp.bfloat16)) in seq_res_ssm
    assert len(seq_res_ssm) == 2

    # 2) save_only_these_names("ssm_input_proj"): must save all 5 split projection outputs.
    in_proj_policy = jax.checkpoint_policies.save_only_these_names("ssm_input_proj")
    in_proj_res = saved_residuals(functools.partial(jax.remat, policy=in_proj_policy)(run_mixer), graphstate, h_spec)
    seq_res_in_proj = [tuple(v.shape) for v, _ in in_proj_res if 8192 in v.shape]
    assert seq_res_in_proj.count((1, 8192, 512)) == 2
    assert seq_res_in_proj.count((1, 8192, 128)) >= 3  # input h + b_raw + c_raw
    assert (1, 8192, 16) in seq_res_in_proj

    # 3) save_only_these_names("ssm_conv_out"): must save all 3 split conv outputs.
    conv_policy = jax.checkpoint_policies.save_only_these_names("ssm_conv_out")
    conv_res = saved_residuals(functools.partial(jax.remat, policy=conv_policy)(run_mixer), graphstate, h_spec)
    seq_res_conv = [tuple(v.shape) for v, _ in conv_res if 8192 in v.shape]
    assert (1, 8192, 512) in seq_res_conv
    assert seq_res_conv.count((1, 8192, 128)) >= 3  # input h + ssm_b + ssm_c


@pytest.mark.cpu_ok
def test_mamba2_in_proj_split_guards_fallback_for_nonstandard_linears():
    """Verify ``_can_use_fused_in_proj_split`` declines LoRA, QAT, non-unit scale, and ``extra > 0``."""
    cfg = _make_nemotron_mamba2_config(
        num_hidden_layers=1,
        use_bias=False,
        use_conv_bias=True,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )
    model = NemotronHForCausalLM.lazy_init(
        config=cfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        rngs=spx.Rngs(0),
    )
    h_spec = jax.ShapeDtypeStruct((1, 64, 128), jnp.bfloat16)
    # Check via lazy_init model tracing (pure abstract, zero array compute).
    gd, gs, go = model.split_module()

    def _eval_guard(mutate_fn):
        flags: list[bool] = []

        def _fn(state, h):
            m = model.merge_module(gd, state, go)
            mx = m.model.layers[0].mixer
            mutate_fn(mx)
            flags.append(mx._can_use_fused_in_proj_split(h))
            return h

        jax.eval_shape(_fn, gs, h_spec)
        return flags[0]

    assert _eval_guard(lambda _mx: None) is True
    assert _eval_guard(lambda mx: setattr(mx.in_proj, "output_scale", 0.5)) is False
    assert _eval_guard(lambda mx: setattr(mx.in_proj, "distributed_matmul", object())) is False
    assert _eval_guard(lambda mx: setattr(mx.in_proj, "input_cast_mode", "to_weight")) is False

    # LoRA wrapper replaces ColumnParallelLinear -> must decline custom VJP.
    def _wrap_lora(mx):
        mx.in_proj = jax.eval_shape(
            lambda: eLoRA(
                d_in=mx.hidden_size,
                rank=4,
                d_out=mx.intermediate_size + mx.conv_dim + mx.num_heads,
                base_module=mx.in_proj,
                rngs=spx.Rngs(0),
            )
        )

    assert _eval_guard(_wrap_lora) is False

    # Wider in_proj (extra > 0) -> must decline custom VJP.
    def _widen_in_proj(mx):
        mx.in_proj = jax.eval_shape(
            lambda: ColumnParallelLinear(
                mx.hidden_size,
                mx.intermediate_size + mx.conv_dim + mx.num_heads + 32,
                use_bias=False,
                dtype=jnp.bfloat16,
                param_dtype=jnp.bfloat16,
                rngs=spx.Rngs(0),
            )
        )

    assert _eval_guard(_widen_in_proj) is False

    # Active SpectraX quantization rule -> must decline custom VJP.
    with mock.patch("spectrax.quantization.rule_for", return_value=object()):
        assert _eval_guard(lambda _mx: None) is False


# ---------------------------------------------------------------------------
# Hardware (GPU / TPU) numerical forward + backward parity tests
# (Intentionally NOT marked ``cpu_ok`` so conftest enforces accelerator execution.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize(
    "split_sizes",
    [
        (32, 48, 8),  # 3-way (gate, conv_in, dt)
        (32, 32, 8, 8, 8),  # 5-way (gate, x_raw, b_raw, c_raw, dt)
    ],
)
def test_in_proj_and_split_custom_vjp_numerical_parity(
    dtype: jnp.dtype,
    use_bias: bool,
    split_sizes: tuple[int, ...],
):
    """Verify ``_in_proj_and_split`` forward & backward gradients match naive ``jnp.split``."""
    key = jax.random.PRNGKey(17)
    k_x, k_w, k_b, k_g = jax.random.split(key, 4)
    in_dim = 24
    out_dim = sum(split_sizes)
    precision = jax.lax.Precision.HIGHEST if dtype == jnp.float32 else None

    x = jax.random.normal(k_x, (2, 128, in_dim), dtype=jnp.float32).astype(dtype)
    kernel = (jax.random.normal(k_w, (in_dim, out_dim), dtype=jnp.float32) * 0.1).astype(dtype)
    bias = (jax.random.normal(k_b, (out_dim,), dtype=jnp.float32) * 0.05).astype(dtype) if use_bias else None

    offsets: list[int] = []
    acc = 0
    for sz in split_sizes[:-1]:
        acc += sz
        offsets.append(acc)

    part_weights = tuple(
        jax.random.normal(jax.random.fold_in(k_g, idx), (2, 128, sz), dtype=jnp.float32).astype(dtype)
        for idx, sz in enumerate(split_sizes)
    )

    def naive_fn(x_in, w_in, b_in):
        proj = jnp.einsum("...i,io->...o", x_in, w_in, precision=precision)
        if b_in is not None:
            proj = proj + b_in
        parts = tuple(jnp.split(proj, offsets, axis=-1))
        loss = sum(
            jnp.sum(p.astype(jnp.float32) * w.astype(jnp.float32)) for p, w in zip(parts, part_weights, strict=True)
        )
        return loss, parts

    def custom_fn(x_in, w_in, b_in):
        bias_dtype = b_in.dtype if b_in is not None else None
        parts = _in_proj_and_split(x_in, w_in, b_in, split_sizes, precision, bias_dtype)
        loss = sum(
            jnp.sum(p.astype(jnp.float32) * w.astype(jnp.float32)) for p, w in zip(parts, part_weights, strict=True)
        )
        return loss, parts

    argnums = (0, 1, 2) if use_bias else (0, 1)
    (ref_loss, ref_parts), ref_grads = jax.jit(jax.value_and_grad(naive_fn, argnums=argnums, has_aux=True))(
        x, kernel, bias
    )
    (got_loss, got_parts), got_grads = jax.jit(jax.value_and_grad(custom_fn, argnums=argnums, has_aux=True))(
        x, kernel, bias
    )

    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    np.testing.assert_allclose(np.asarray(got_loss), np.asarray(ref_loss), rtol=tol, atol=tol)
    for got_p, ref_p in zip(got_parts, ref_parts, strict=True):
        np.testing.assert_allclose(
            np.asarray(got_p.astype(jnp.float32)),
            np.asarray(ref_p.astype(jnp.float32)),
            rtol=1e-5 if dtype == jnp.float32 else 1e-3,
            atol=1e-5 if dtype == jnp.float32 else 1e-3,
        )
    for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
        np.testing.assert_allclose(
            np.asarray(got_g.astype(jnp.float32)),
            np.asarray(ref_g.astype(jnp.float32)),
            rtol=tol,
            atol=tol,
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("use_conv_bias", [True, False])
@pytest.mark.parametrize(
    ("seq_len", "use_q_mask", "use_segment_ids"),
    [
        (64, False, False),  # 3-way _in_proj_and_split + unified conv
        (64, True, True),  # 3-way + q_mask + packed segment_ids
        (4096, False, False),  # 5-way _in_proj_and_split + 3-way split causal_conv1d
        (4096, True, True),  # 5-way + 3-way split conv + q_mask + packed segment_ids
    ],
)
def test_mamba2_mixer_end_to_end_forward_and_grad_parity(
    monkeypatch,
    dtype: jnp.dtype,
    use_bias: bool,
    use_conv_bias: bool,
    seq_len: int,
    use_q_mask: bool,
    use_segment_ids: bool,
):
    """Verify full ``Mamba2Mixer`` forward + ``(d_hidden, d_in_proj, d_conv)`` parity vs naive ``jnp.split``."""
    precision = jax.lax.Precision.HIGHEST if dtype == jnp.float32 else None
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        hybrid_override_pattern="M",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        chunk_size=64,
        use_bias=use_bias,
        use_conv_bias=use_conv_bias,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )
    mixer = Mamba2Mixer(
        cfg,
        layer_idx=0,
        dtype=dtype,
        param_dtype=dtype,
        precision=precision,
        rngs=spx.Rngs(42),
    )

    key = jax.random.PRNGKey(123)
    k_h, k_w = jax.random.split(key)
    batch_size = 1
    hidden_states = (jax.random.normal(k_h, (batch_size, seq_len, cfg.hidden_size), dtype=jnp.float32) * 0.25).astype(
        dtype
    )
    out_weight = (jax.random.normal(k_w, (batch_size, seq_len, cfg.hidden_size), dtype=jnp.float32) * 0.1).astype(
        jnp.float32
    )

    attention_mask = None
    if use_q_mask:
        valid_len = seq_len - (seq_len // 8)
        attention_mask = (jnp.arange(seq_len)[None, :] < valid_len).astype(jnp.int32)

    segment_ids = None
    if use_segment_ids:
        half = seq_len // 2
        segs = jnp.where(jnp.arange(seq_len) < half, jnp.int32(0), jnp.int32(1))
        if use_q_mask:
            valid_len = seq_len - (seq_len // 8)
            segs = jnp.where(jnp.arange(seq_len) < valid_len, segs, jnp.int32(-1))
        segment_ids = segs[None, :]

    def _run_and_grads(mod: Mamba2Mixer):
        graphdef, full_state = spx.export(mod)
        params_state = full_state.filter("parameters", copy=True)
        other_state = full_state.exclude("parameters", copy=True)

        def _loss(h, params):
            m = spx.bind(graphdef, other_state.overlay(params))
            y, _ = m(h, attention_mask=attention_mask, segment_ids=segment_ids)
            loss = jnp.mean(y.astype(jnp.float32) * out_weight)
            return loss, y

        return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(hidden_states, params_state)

    (_, got_y), (got_dh, got_params) = _run_and_grads(mixer)

    # Disable both optimizations to obtain the exact naive jnp.split + unified conv reference.
    monkeypatch.setattr(Mamba2Mixer, "_can_use_fused_in_proj_split", lambda _self, _h: False)
    monkeypatch.setattr(Mamba2Mixer, "_can_use_split_conv1d", lambda _self: False)
    (_, ref_y), (ref_dh, ref_params) = _run_and_grads(mixer)

    tol = 1e-4 if dtype == jnp.float32 else 3e-2
    np.testing.assert_allclose(
        np.asarray(got_y.astype(jnp.float32)),
        np.asarray(ref_y.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(got_dh.astype(jnp.float32)),
        np.asarray(ref_dh.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )

    grad_keys = ["in_proj.weight", "conv1d.weight"]
    if use_bias:
        grad_keys.append("in_proj.bias")
    if use_conv_bias:
        grad_keys.append("conv1d.bias")
    for param_path in grad_keys:
        got_grad = got_params.get("parameters", param_path)
        ref_grad = ref_params.get("parameters", param_path)
        np.testing.assert_allclose(
            np.asarray(got_grad.astype(jnp.float32)),
            np.asarray(ref_grad.astype(jnp.float32)),
            rtol=tol,
            atol=tol,
            err_msg=f"Gradient mismatch for {param_path}",
        )


@pytest.mark.parametrize("seq_len", [64, 4096])
def test_mamba2_mixer_ssm_multipliers_forward_and_grad_parity(monkeypatch, seq_len: int):
    """Verify Falcon-H1 5-region ``ssm_multipliers`` parity across both 3-way and 5-way paths."""
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        hybrid_override_pattern="M",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        chunk_size=64,
        use_bias=True,
        use_conv_bias=True,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )
    mixer = Mamba2Mixer(
        cfg,
        layer_idx=0,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        ssm_multipliers=(0.5, 1.25, 0.75, 1.5, 0.8),
        rngs=spx.Rngs(7),
    )

    k_h, k_w = jax.random.split(jax.random.PRNGKey(99))
    hidden_states = jax.random.normal(k_h, (1, seq_len, cfg.hidden_size), dtype=jnp.float32) * 0.25
    out_weight = jax.random.normal(k_w, (1, seq_len, cfg.hidden_size), dtype=jnp.float32) * 0.1

    def _run_and_grads(mod: Mamba2Mixer):
        graphdef, full_state = spx.export(mod)
        params_state = full_state.filter("parameters", copy=True)
        other_state = full_state.exclude("parameters", copy=True)

        def _loss(h, params):
            m = spx.bind(graphdef, other_state.overlay(params))
            y, _ = m(h)
            return jnp.mean(y * out_weight), y

        return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(hidden_states, params_state)

    (_, got_y), (got_dh, got_params) = _run_and_grads(mixer)
    monkeypatch.setattr(Mamba2Mixer, "_can_use_fused_in_proj_split", lambda _self, _h: False)
    monkeypatch.setattr(Mamba2Mixer, "_can_use_split_conv1d", lambda _self: False)
    (_, ref_y), (ref_dh, ref_params) = _run_and_grads(mixer)

    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(got_dh), np.asarray(ref_dh), rtol=1e-4, atol=1e-4)
    for param_path in ("in_proj.weight", "in_proj.bias", "conv1d.weight", "conv1d.bias"):
        np.testing.assert_allclose(
            np.asarray(got_params.get("parameters", param_path)),
            np.asarray(ref_params.get("parameters", param_path)),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Gradient mismatch for {param_path}",
        )
