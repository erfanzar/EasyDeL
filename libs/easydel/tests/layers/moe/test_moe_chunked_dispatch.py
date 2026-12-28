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

"""Chunk-scanned fused-MoE dispatch (``moe_chunk_size``).

The fused MoE dispatch materializes a ``[local_tokens * k, H]`` permuted
buffer per core; at production shapes (v5p-2048, 131k buckets) that buffer is
4-17 GB per core with ~3 copies live across fwd+bwd. ``moe_chunk_size``
(set, or chosen per call on TPU when ``None``) processes the local token
stream in fixed-size chunks under ``jax.lax.scan`` + ``jax.checkpoint``,
capping every live dispatch buffer at ``chunk * k * H`` regardless of
batch/sequence size.

Chunking over tokens is mathematically exact for token-choice top-k routing:
each token's output depends only on its own k experts, so splitting the
stream can only change float accumulation order. These tests pin:

* the default (``moe_chunk_size=None``) is bit-identical to a config that
  predates the knob entirely,
* the automatic chunks of the ring dispatch are sized from the tokens one
  expert shard holds,
* chunked outputs and input-gradients match the single-pass dispatch on the
  ep=1 all-to-all mesh and the ring fsdp2/ep2/tp2 mesh, including
  non-dividing chunk sizes (tail padding) and chunk > tokens (single padded
  chunk),
* the shard_map body really does see chunk-sized buffers,
* the non-ring ep>1 chunked branch traces (per-chunk ``ragged_all_to_all``
  parameter plumbing) - XLA:CPU cannot *execute* ragged_all_to_all, so that
  branch's runtime numerics remain TPU-only.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
import spectrax as spx

AXIS_NAMES = ("pp", "dp", "fsdp", "ep", "tp", "sp")
TOL = 1e-5


def _require_fake_mesh():
    """Skip unless the fake 8-device CPU host mesh is available."""
    if jax.device_count() < 8:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")


def _ep1_mesh_dims():
    """Keep FSDP and TP nontrivial on four devices; retain fsdp4/tp2 on eight."""
    if jax.device_count() < 4:
        pytest.skip("needs at least 4 devices for fsdp2 x tp2")
    fsdp = 4 if jax.device_count() >= 8 else 2
    return (1, 1, fsdp, 1, 2, 1)


def _build_gptoss_block(
    *,
    sharding_axis_dims,
    ring: bool,
    moe_chunk_size: int | None = None,
    num_experts: int = 8,
    seed: int = 123,
):
    """Instantiate a GptOssMLP (fused MoE) under a mesh.

    Same scaffold as ``test_moe_fsdp_batch_sharding``; identical seeds give
    identical weights across meshes and chunk settings, so chunked-vs-single
    comparisons isolate the dispatch pipeline.

    Args:
        sharding_axis_dims: 6-tuple of mesh dims in ``(pp,dp,fsdp,ep,tp,sp)``
            order.
        ring: Whether to enable ring-of-experts (the ep>1 variant that lowers
            on XLA:CPU).
        moe_chunk_size: Chunk size for the scanned dispatch (``0``: single
            pass; ``None``: automatic).
        num_experts: Number of routed experts.
        seed: Parameter init seed.

    Returns:
        A ``GptOssMLP`` module built under the requested mesh.
    """
    from easydel.modules.gpt_oss.gpt_oss_configuration import GptOssConfig
    from easydel.modules.gpt_oss.modeling_gpt_oss import GptOssMLP

    config = GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        num_local_experts=num_experts,
        num_experts_per_tok=2,
        moe_method="fused_moe",
        moe_force_xla_gmm=True,
        sharding_axis_dims=sharding_axis_dims,
        sharding_axis_names=AXIS_NAMES,
        scan_layers=False,
    )
    config.add_basic_configurations(
        use_ring_of_experts=ring,
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        moe_chunk_size=moe_chunk_size,
    )
    return GptOssMLP(config=config, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(seed))


def _input(hidden_size: int = 32):
    """Deterministic (8, 4, hidden) test batch shared by all meshes."""
    return jax.random.normal(jax.random.PRNGKey(0), (8, 4, hidden_size), dtype=jnp.float32)


def test_chunk_none_is_bit_identical_to_knob_absent():
    """moe_chunk_size=None (automatic) must equal a config that predates the knob, bitwise.

    ``delattr`` simulates configs serialized before ``moe_chunk_size``
    existed: the module reads the knob via ``getattr(..., None)``, so both
    blocks must take the identical single-pass dispatch trace.
    """
    dims = _ep1_mesh_dims()

    explicit_none = _build_gptoss_block(sharding_axis_dims=dims, ring=False, moe_chunk_size=None)
    legacy = _build_gptoss_block(sharding_axis_dims=dims, ring=False, moe_chunk_size=None)
    delattr(legacy.config, "moe_chunk_size")
    x = _input()

    with explicit_none.config.mesh:
        out_none, _ = explicit_none(x)
    with legacy.config.mesh:
        out_legacy, _ = legacy(x)

    assert out_none.shape == x.shape
    assert bool(jnp.array_equal(out_none, out_legacy)), (
        "moe_chunk_size=None must be bit-identical to a config without the attribute"
    )


def test_chunked_shard_map_body_sees_chunk_sized_buffers():
    """The permute inside the scan must observe (chunk, hidden) local buffers.

    ``permute`` invokes ``refine_inputs_hook`` on the flattened local tokens;
    under the chunk scan the hook is traced once with the chunk-shaped
    buffer, proving the chunked path is active and its working set is capped
    at ``chunk`` rows (times k after replication) instead of the full local
    stream.
    """
    from easydel.layers.moe._communication_utils import MoeFusedHooks

    dims = _ep1_mesh_dims()

    chunk = 4
    block = _build_gptoss_block(sharding_axis_dims=dims, ring=False, moe_chunk_size=chunk)
    seen: list[tuple[int, ...]] = []

    def spy(inputs_2d, weights, inputs_shape):
        seen.append(tuple(inputs_2d.shape))
        return inputs_2d

    block.moe_hooks = MoeFusedHooks(refine_inputs_hook=spy)
    x = _input()

    with block.config.mesh:
        out, _ = block(x)

    assert out.shape == x.shape
    # Full local stream is 8 (fsdp4) or 16 (fsdp2) tokens; the hook must never see it.
    assert set(seen) == {(chunk, x.shape[-1])}, (
        f"chunked dispatch must permute (chunk={chunk}, H) buffers, saw {set(seen)}"
    )


def test_automatic_ring_chunks_are_sized_from_the_shard_tokens(monkeypatch):
    """With ``moe_chunk_size=None`` the ring dispatch sizes its chunks from the tokens one expert shard holds.

    Under the ring of experts every expert shard holds the same share of the batch, here all 32 tokens. With the
    dispatch buffer capped at 24 tokens' rows and chunks aligned to 8 tokens, those 32 tokens run in two chunks of
    16; counting them once per expert shard (64 tokens) would give chunks of 24.
    """
    if jax.default_backend() != "tpu" or jax.device_count() < 4:
        pytest.skip("the automatic chunk size applies on TPU; needs 4 devices for ep2 x tp2")
    from easydel.layers.moe import _layout_planner
    from easydel.layers.moe._communication_utils import MoeFusedHooks

    hidden, top_k = 32, 2
    monkeypatch.setattr(_layout_planner, "AUTO_CHUNK_BUFFER_BYTES", 24 * top_k * hidden * 4)
    monkeypatch.setattr(_layout_planner, "AUTO_CHUNK_ALIGN", 8)
    block = _build_gptoss_block(sharding_axis_dims=(1, 1, 1, 2, 2, 1), ring=True, moe_chunk_size=None)
    seen: list[tuple[int, ...]] = []

    def spy(inputs_2d, weights, inputs_shape):
        seen.append(tuple(inputs_2d.shape))
        return inputs_2d

    block.moe_hooks = MoeFusedHooks(refine_inputs_hook=spy)
    x = _input(hidden)

    with block.config.mesh:
        out, _ = block(x)

    assert out.shape == x.shape
    assert set(seen) == {(16, hidden)}, seen


@pytest.mark.parametrize(
    ("candidate_dims", "ring", "chunk"),
    [
        # ep=1: fsdp4/tp2 on eight devices, fsdp2/tp2 on four (8 or 16 local tokens).
        pytest.param(None, False, 4, id="noring-fsdp-tp2-chunk4"),
        pytest.param(None, False, 3, id="noring-fsdp-tp2-chunk3-tailpad"),
        pytest.param(None, False, 999, id="noring-fsdp-tp2-chunk-gt-T"),
        # ring mesh: tokens replicated over the expert axis.
        pytest.param((1, 1, 2, 2, 2, 1), True, 8, id="ring-fsdp2-ep2-tp2-chunk8"),
        pytest.param((1, 1, 2, 2, 2, 1), True, 5, id="ring-fsdp2-ep2-tp2-chunk5-tailpad"),
        pytest.param((1, 1, 2, 2, 2, 1), True, 999, id="ring-fsdp2-ep2-tp2-chunk-gt-T"),
    ],
)
def test_chunked_matches_unchunked_outputs_and_grads(candidate_dims, ring, chunk):
    """Chunked dispatch must reproduce single-pass outputs AND input grads.

    Identical weights (same seed), identical mesh - only the dispatch
    pipeline differs. Non-dividing chunks exercise the zero-padded tail
    (padded rows carry zero combine weights); chunk > tokens exercises the
    degenerate single padded chunk. Gradients flow through the scan +
    ``jax.checkpoint`` body, the tail slice, and (in ring mode) the
    expert-axis ``psum_scatter`` combine.
    """
    if ring:
        _require_fake_mesh()
    else:
        candidate_dims = _ep1_mesh_dims()

    single = _build_gptoss_block(sharding_axis_dims=candidate_dims, ring=ring, moe_chunk_size=0)
    chunked = _build_gptoss_block(sharding_axis_dims=candidate_dims, ring=ring, moe_chunk_size=chunk)
    x = _input()

    with single.config.mesh:
        out_single, _ = single(x)
    with chunked.config.mesh:
        out_chunked, _ = chunked(x)

    assert out_chunked.shape == out_single.shape
    assert bool(jnp.all(jnp.isfinite(out_chunked)))
    max_abs_diff = float(jnp.max(jnp.abs(out_chunked - out_single)))
    assert max_abs_diff < TOL, f"chunked forward diverges on {candidate_dims} chunk={chunk}: {max_abs_diff:.3e}"

    gdef_s, state_s = spx.export(single)
    gdef_c, state_c = spx.export(chunked)

    def loss_with_params(gdef, st, xin):
        out, _ = spx.bind(gdef, st)(xin)
        return jnp.sum(out * out)

    with single.config.mesh:
        grad_state_single, grad_single = jax.grad(
            lambda st, xin: loss_with_params(gdef_s, st, xin), argnums=(0, 1), allow_int=True
        )(state_s, x)
    with chunked.config.mesh:
        grad_state_chunked, grad_chunked = jax.grad(
            lambda st, xin: loss_with_params(gdef_c, st, xin), argnums=(0, 1), allow_int=True
        )(state_c, x)

    assert grad_chunked.shape == grad_single.shape
    assert bool(jnp.all(jnp.isfinite(grad_chunked)))
    grad_diff = float(jnp.max(jnp.abs(grad_chunked - grad_single)))
    assert grad_diff < TOL, f"chunked input-grad diverges on {candidate_dims} chunk={chunk}: {grad_diff:.3e}"

    for leaf_s, leaf_c in zip(
        jax.tree_util.tree_leaves(grad_state_single),
        jax.tree_util.tree_leaves(grad_state_chunked),
        strict=True,
    ):
        if not jnp.issubdtype(jnp.asarray(leaf_s).dtype, jnp.inexact):
            continue
        assert leaf_c.shape == leaf_s.shape
        assert bool(jnp.all(jnp.isfinite(leaf_c)))
        pdiff = float(jnp.max(jnp.abs(leaf_c - leaf_s)))
        assert pdiff < TOL, f"chunked param-grad diverges on {candidate_dims} chunk={chunk}: {pdiff:.3e}"


def test_stacked_remat_chunked_layers_do_not_hoist_zero_init_copies():
    """Stacked rematted chunked MoE layers must not hoist ENTRY copies across layers.

    With unanchored ``jax.lax.scan``, XLA ``HloCSE`` + ``CopyInsertion`` merge
    zero-initialized ``while``-loop accumulators across layers and hoist copies
    to ``ENTRY``, blowing up HBM linearly with layer count. ``_anchored_chunk_map``
    must produce zero hoisted array copies in ``ENTRY`` and exactly ``2 * L``
    chunk loops (1 forward + 1 backward per layer).
    """
    import re

    dims = _ep1_mesh_dims()
    num_layers = 4
    blocks = [
        _build_gptoss_block(sharding_axis_dims=dims, ring=False, moe_chunk_size=4, seed=10 + i)
        for i in range(num_layers)
    ]
    gdefs, states = zip(*(spx.export(b) for b in blocks), strict=True)
    x = _input()

    def loss(sts, xin):
        h = xin
        for gdef, st in zip(gdefs, sts, strict=True):

            def _layer(st_l, h_l, _gdef=gdef):
                out_l, _ = spx.bind(_gdef, st_l)(h_l)
                return h_l + out_l

            h = jax.checkpoint(_layer, policy=jax.checkpoint_policies.nothing_saveable)(st, h)
        return jnp.sum(h * h)

    with blocks[0].config.mesh, jax.checking_leaks():
        lowered = jax.jit(jax.grad(loss, argnums=(0, 1), allow_int=True)).lower(states, x)
        compiled = lowered.compile()
        grad_states, grad_x = compiled(states, x)

    assert grad_x.shape == x.shape
    assert bool(jnp.all(jnp.isfinite(grad_x)))
    for leaf in jax.tree_util.tree_leaves(grad_states):
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact):
            assert bool(jnp.all(jnp.isfinite(leaf)))

    # Check chunk while-loop count in lowered StableHLO before backend-specific
    # small-trip-count unrolling (XLA:GPU unrolls 2-iteration test while loops),
    # and check post-optimization compiled HLO for zero hoisted ENTRY copies.
    mlir_text = lowered.as_text("stablehlo")
    assert mlir_text.count("stablehlo.while(") == 2 * num_layers, (
        f"expected {2 * num_layers} while loops (1 fwd + 1 bwd per layer), found {mlir_text.count('stablehlo.while(')}"
    )

    hlo = compiled.as_text()
    m_entry = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo, re.S)
    assert m_entry is not None
    entry_body = m_entry.group(1)
    hoisted_copies = re.findall(r"=\s*(?:bf16|f16|f32)\[[^\]]+\]\s+copy\(", entry_body)
    assert len(hoisted_copies) == 0, f"expected 0 hoisted ENTRY copies, found {len(hoisted_copies)}"


@pytest.mark.cpu_ok
@pytest.mark.parametrize(
    ("dims", "ring", "ep_carries_batch", "num_layers", "allow_int"),
    [
        pytest.param((1, 1, 4, 1, 2, 1), False, False, 4, True, id="4L-noring-ep1-allow-int"),
        pytest.param((1, 1, 4, 1, 2, 1), False, False, 4, False, id="4L-noring-ep1-disallow-int"),
        pytest.param((1, 1, 2, 2, 2, 1), True, False, 2, True, id="2L-ring-ep2"),
        pytest.param((1, 1, 2, 2, 2, 1), False, False, 2, True, id="2L-nonring-ep2"),
        pytest.param((1, 1, 1, 4, 2, 1), False, True, 2, True, id="2L-ep-carries-batch"),
    ],
)
def test_stacked_remat_chunked_layers_aot_lowering_has_no_leaked_consts(
    dims,
    ring,
    ep_carries_batch,
    num_layers,
    allow_int,
):
    """AOT ``trace().lower()`` of stacked rematted chunked MoE layers must have zero leaked tracers.

    Pure abstract tracing/lowering check (no compilation or array execution):
    verifies that ``_anchored_chunk_map`` hoists non-differentiable tracers such
    as ``expert_shard_id`` and ``group_starts``/``group_ends`` instead of leaking
    them into ``traced._consts``, which previously caused a ``+1`` input-count
    mismatch per MoE layer in ``lower().compile()``.
    """
    _require_fake_mesh()
    from easydel.modules.gpt_oss.gpt_oss_configuration import GptOssConfig
    from easydel.modules.gpt_oss.modeling_gpt_oss import GptOssMLP

    configs = []
    gdefs = []
    states_sds = []
    for i in range(num_layers):
        config = GptOssConfig(
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            num_local_experts=8,
            num_experts_per_tok=2,
            moe_method="fused_moe",
            moe_force_xla_gmm=True,
            sharding_axis_dims=dims,
            sharding_axis_names=AXIS_NAMES,
            scan_layers=False,
        )
        config.add_basic_configurations(
            use_ring_of_experts=ring,
            fsdp_is_ep_bound=False,
            sp_is_ep_bound=False,
            moe_chunk_size=4,
            moe_ep_carries_batch=ep_carries_batch,
        )
        mod_abs = spx.eval_shape(
            lambda c=config, s=10 + i: GptOssMLP(config=c, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(s))
        )
        gdef, st_sds = spx.export(mod_abs)
        configs.append(config)
        gdefs.append(gdef)
        states_sds.append(st_sds)

    x_sds = jax.ShapeDtypeStruct((8, 4, 32), jnp.float32)

    def loss(sts, xin):
        h = xin
        for gdef, st in zip(gdefs, sts, strict=True):

            def _layer(st_l, h_l, _gdef=gdef):
                out_l, _ = spx.bind(_gdef, st_l)(h_l)
                return h_l + out_l

            h = jax.checkpoint(_layer, policy=jax.checkpoint_policies.nothing_saveable)(st, h)
        return jnp.sum(h * h)

    with configs[0].mesh, jax.checking_leaks():
        traced = jax.jit(jax.grad(loss, argnums=(0, 1), allow_int=allow_int)).trace(tuple(states_sds), x_sds)
        lowered = traced.lower()

    all_in_avals = lowered._lowering.compile_args["all_args_info"].in_avals
    const_args = lowered._lowering.const_args
    assert len(traced._consts) == 0, f"leaked tracers in traced._consts: {traced._consts!r}"
    assert len(all_in_avals) == len(const_args) + lowered.in_tree.num_leaves, (
        f"AOT input-count mismatch: compiled for {len(all_in_avals)} inputs, "
        f"called with {len(const_args)} const_args + {lowered.in_tree.num_leaves} user args"
    )
    mlir_text = lowered.as_text("stablehlo")
    # In the standard path unpermute lives inside _anchored_chunk_map, so DCE drops
    # the forward chunk loop from remat2 (exact 2 * L while loops). In ep_carries_batch,
    # unpermute lives outside _anchored_chunk_map and needs `combined` for d_weights
    # under nothing_saveable (3 * L while loops: fwd + remat-fwd + bwd).
    expected_whiles = 3 * num_layers if ep_carries_batch else 2 * num_layers
    assert mlir_text.count("stablehlo.while(") == expected_whiles, (
        f"expected {expected_whiles} chunk while loops in StableHLO, found {mlir_text.count('stablehlo.while(')}"
    )
    assert mlir_text.count("stablehlo.optimization_barrier") >= expected_whiles, (
        "expected anchored optimization_barrier for every forward/backward chunk loop"
    )


def test_chunked_nonring_ep2_traces():
    """The chunked non-ring ep>1 branch (per-chunk ragged a2a) must trace.

    XLA:CPU cannot execute ``ragged_all_to_all`` (unsupported by the CPU
    thunk emitter), so runtime numerics for this branch are TPU-only;
    abstract evaluation still validates the per-chunk all-to-all parameter
    plumbing, static chunk count, and output shapes.
    """
    _require_fake_mesh()

    block = _build_gptoss_block(sharding_axis_dims=(1, 1, 2, 2, 2, 1), ring=False, moe_chunk_size=4)
    x = _input()

    with block.config.mesh:
        out_struct = jax.eval_shape(lambda xin: block(xin)[0], x)

    assert tuple(out_struct.shape) == tuple(x.shape)


def test_negative_chunk_size_is_rejected():
    """A negative chunk size must fail loudly at config or dispatch time (``0`` is the single pass)."""
    dims = _ep1_mesh_dims()

    block = _build_gptoss_block(sharding_axis_dims=dims, ring=False, moe_chunk_size=None)
    block.config.moe_chunk_size = -1  # bypass config validation on purpose
    x = _input()

    with block.config.mesh, pytest.raises(ValueError, match="moe_chunk_size"):
        block(x)


if __name__ == "__main__":
    pytest.main([__file__, "-s"])
