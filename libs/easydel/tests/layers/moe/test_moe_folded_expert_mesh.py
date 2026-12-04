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

"""Regression: fused MoE on folded expert meshes and unbound sequence-parallel meshes.

When fsdp or sp is bound into expert parallelism (``fsdp_is_ep_bound``, default
True, or ``sp_is_ep_bound``, default False / explicit opt-in) with size > 1,
``_sparse_moe_call`` runs its ``shard_map`` with a compound expert axis
spanning ``ep * bound_axes`` devices. The body must use the compound axis size
rather than the physical ``ep`` size alone.

When ``sp_is_ep_bound=False`` and ``sp > 1``, ``_sparse_moe_call`` must keep
the sequence dimension sharded over ``sp`` inside the ``shard_map`` (when
divisible) so tokens are not all-gathered over ``sp`` on entry and forward and
backward gradients match an unsharded reference.

The non-ring path dispatches with ``ragged_all_to_all``, which XLA:CPU cannot
lower, so those cases require an accelerator.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx

AXIS_NAMES = ("pp", "dp", "fsdp", "ep", "tp", "sp")


def _block(
    dims,
    *,
    fsdp_is_ep_bound,
    sp_is_ep_bound,
    ring=False,
    fsdp_shard_weights=False,
    ep_carries_batch=False,
    use_init_sharding=False,
):
    from easydel.infra.base_module import _parameter_init_sharding_context
    from easydel.modules.gpt_oss.gpt_oss_configuration import GptOssConfig
    from easydel.modules.gpt_oss.modeling_gpt_oss import GptOssMLP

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
        fsdp_is_ep_bound=fsdp_is_ep_bound,
        sp_is_ep_bound=sp_is_ep_bound,
        moe_fsdp_shard_expert_weights=fsdp_shard_weights,
        moe_ep_carries_batch=ep_carries_batch,
    )
    if use_init_sharding:
        with _parameter_init_sharding_context(config):
            return GptOssMLP(
                config=config,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
                rngs=spx.Rngs(123),
            )
    return GptOssMLP(
        config=config,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(123),
    )


def _output_and_gradients(block, x):
    graphdef, state = spx.export(block)
    weights = jnp.linspace(-1.0, 1.0, x.size, dtype=jnp.float32).reshape(x.shape)

    def loss(x, state):
        out, _ = spx.bind(graphdef, state)(x)
        return jnp.sum(out * weights), out

    with block.config.mesh:
        (_, out), (dx, dstate) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x, state)
    return jax.device_get((out, dx, dstate.flatten()))


@pytest.mark.parametrize(
    ("dims", "plain_dims", "fsdp_bound", "sp_bound", "ring"),
    [
        pytest.param((1, 1, 4, 1, 1, 1), (1, 1, 1, 4, 1, 1), True, True, False, id="fsdp4-bound"),
        pytest.param((1, 1, 2, 2, 1, 1), (1, 1, 1, 4, 1, 1), True, True, False, id="fsdp2-ep2-bound"),
        pytest.param((1, 1, 1, 2, 1, 2), (1, 1, 1, 4, 1, 1), True, True, False, id="ep2-sp2-bound"),
        pytest.param((1, 1, 1, 1, 2, 2), (1, 1, 1, 2, 2, 1), False, True, False, id="tp2-sp2-bound"),
        pytest.param((1, 1, 2, 2, 1, 1), (1, 1, 1, 4, 1, 1), True, True, True, id="ring-fsdp2-ep2-bound"),
        pytest.param((1, 1, 1, 1, 2, 2), (1, 1, 1, 2, 2, 1), False, True, True, id="ring-tp2-sp2-bound"),
    ],
)
def test_folded_expert_mesh_matches_plain_expert_parallel_layout(dims, plain_dims, fsdp_bound, sp_bound, ring):
    """A folded expert axis of size N must compute what a physical ``ep=N`` axis does.

    The plain layout places the same number of expert shards on the physical
    ``ep`` axis (with the same tp), which never takes the folded path.
    """
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    if not ring and jax.default_backend() == "cpu":
        pytest.skip("ragged_all_to_all is not implemented by XLA:CPU")
    x = jax.random.normal(jax.random.PRNGKey(0), (8, 4, 32), dtype=jnp.float32)
    plain = _block(plain_dims, fsdp_is_ep_bound=fsdp_bound, sp_is_ep_bound=sp_bound, ring=ring)
    folded = _block(dims, fsdp_is_ep_bound=fsdp_bound, sp_is_ep_bound=sp_bound, ring=ring)
    with folded.config.mesh:
        expert_mesh = folded._active_auto_expert_mesh(arr=None)
        group = folded._expert_axis_group(expert_mesh)
    # Bound axes stay on the stage mesh and join the expert axis as a compound name (one abstract mesh per program).
    assert isinstance(group, tuple) and group[0] == "ep", f"case must use a compound expert axis, got {group}"
    assert expert_mesh.jax_mesh.abstract_mesh.axis_names == folded.config.mesh.abstract_mesh.axis_names
    with plain.config.mesh:
        plain_mesh = plain._active_auto_expert_mesh(arr=None)
    sizes = dict(expert_mesh.jax_mesh.shape)
    assert int(np.prod([sizes[name] for name in group])) == dict(plain_mesh.jax_mesh.shape)["ep"]

    want_out, want_dx, want_dstate = _output_and_gradients(plain, x)
    got_out, got_dx, got_dstate = _output_and_gradients(folded, x)
    np.testing.assert_allclose(got_out, want_out, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(got_dx, want_dx, rtol=1e-6, atol=1e-7)
    assert got_dstate.keys() == want_dstate.keys()
    for key, want in want_dstate.items():
        np.testing.assert_allclose(got_dstate[key], want, rtol=1e-6, atol=1e-7, err_msg=key)


@pytest.mark.parametrize("dims", [(1, 1, 4, 1, 1, 1), (1, 1, 2, 2, 1, 1)], ids=["fsdp4-bound", "fsdp2-ep2-bound"])
def test_bound_expert_axis_compiles_with_host_callback(dims):
    """Params as jit arguments + a host callback in the same program on an fsdp-bound mesh.

    The fused MoE used to run on a separate folded ``(dp, ep, tp)`` mesh; JAX rejects two abstract meshes in a program
    holding a host callback ("mesh should be the same across the entire program"). The output must also match the
    callback-free program.
    """
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    if jax.default_backend() == "cpu":
        pytest.skip("ragged_all_to_all is not implemented by XLA:CPU")
    block = _block(dims, fsdp_is_ep_bound=True, sp_is_ep_bound=True)
    graphdef, state = spx.export(block)
    x = jax.random.normal(jax.random.PRNGKey(1), (8, 4, 32), dtype=jnp.float32)

    def run(state, x, with_callback):
        if with_callback:
            x = x + jax.pure_callback(lambda v: np.zeros_like(np.asarray(v)), jax.ShapeDtypeStruct(x.shape, x.dtype), x)
        out, _ = spx.bind(graphdef, state)(x)
        return out + x

    with block.config.mesh:
        placed = jax.device_put(x, jax.sharding.NamedSharding(block.config.mesh, jax.sharding.PartitionSpec("dp")))
        plain = np.asarray(jax.jit(run, static_argnums=2)(state, placed, False))
        with_cb = np.asarray(jax.jit(run, static_argnums=2)(state, placed, True))
    assert np.isfinite(plain).all()
    np.testing.assert_allclose(with_cb, plain, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dims", "fsdp_shard_weights", "ep_carries_batch"),
    [
        pytest.param((1, 1, 2, 1, 1, 2), False, False, id="fsdp2-sp2"),
        pytest.param((1, 1, 2, 1, 1, 2), True, False, id="fsdp2-sp2-zero3-experts"),
        pytest.param((1, 1, 1, 2, 1, 2), False, False, id="ep2-sp2"),
        pytest.param((1, 1, 1, 2, 1, 2), False, True, id="ep2-sp2-ep-carries-batch"),
    ],
)
def test_unbound_sp_shards_sequence_inside_moe_and_matches_reference(dims, fsdp_shard_weights, ep_carries_batch):
    """Unbound ``sp > 1`` shards the sequence dim inside MoE ``shard_map`` with exact forward/backward parity."""
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    if dims[3] > 1 and jax.default_backend() == "cpu":
        pytest.skip("ragged_all_to_all is not implemented by XLA:CPU")

    x = jax.random.normal(jax.random.PRNGKey(7), (8, 8, 32), dtype=jnp.float32)
    ref = _block(
        (1, 1, 4, 1, 1, 1),
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        use_init_sharding=True,
    )
    cand = _block(
        dims,
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        fsdp_shard_weights=fsdp_shard_weights,
        ep_carries_batch=ep_carries_batch,
        use_init_sharding=True,
    )

    seen_shapes: list[tuple[int, ...]] = []

    def _record_shape(x2d, weights, inputs_shape):
        del weights
        seen_shapes.append(tuple(inputs_shape))
        return x2d

    cand.moe_hooks = cand.moe_hooks.replace(refine_inputs_hook=_record_shape)

    want_out, want_dx, want_dstate = _output_and_gradients(ref, x)
    got_out, got_dx, got_dstate = _output_and_gradients(cand, x)

    assert seen_shapes, "refine_inputs_hook should observe the shard_map-local input shape"
    assert all(shape[1] == x.shape[1] // dims[5] for shape in seen_shapes), (
        f"expected sequence dim sharded by sp={dims[5]} ({x.shape[1] // dims[5]}), got {seen_shapes}"
    )
    np.testing.assert_allclose(got_out, want_out, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_dx, want_dx, rtol=1e-5, atol=1e-6)
    assert got_dstate.keys() == want_dstate.keys()
    for key, want in want_dstate.items():
        np.testing.assert_allclose(got_dstate[key], want, rtol=1e-5, atol=1e-6, err_msg=key)


def test_unbound_sp_indivisible_seq_len_falls_back_cleanly():
    """When ``seq_len % sp != 0``, MoE falls back to replicated sequence inside ``shard_map`` with exact parity."""
    if jax.device_count() < 4:
        pytest.skip("needs four devices")

    x = jax.random.normal(jax.random.PRNGKey(9), (8, 5, 32), dtype=jnp.float32)
    ref = _block((1, 1, 4, 1, 1, 1), fsdp_is_ep_bound=False, sp_is_ep_bound=False, use_init_sharding=True)
    cand = _block((1, 1, 2, 1, 1, 2), fsdp_is_ep_bound=False, sp_is_ep_bound=False, use_init_sharding=True)

    seen_shapes: list[tuple[int, ...]] = []
    cand.moe_hooks = cand.moe_hooks.replace(
        refine_inputs_hook=lambda x2d, _w, shape: (seen_shapes.append(tuple(shape)), x2d)[1]
    )

    want_out, want_dx, want_dstate = _output_and_gradients(ref, x)
    got_out, got_dx, got_dstate = _output_and_gradients(cand, x)

    assert seen_shapes and all(shape[1] == 5 for shape in seen_shapes), seen_shapes
    np.testing.assert_allclose(got_out, want_out, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_dx, want_dx, rtol=1e-5, atol=1e-6)
    for key, want in want_dstate.items():
        np.testing.assert_allclose(got_dstate[key], want, rtol=1e-5, atol=1e-6, err_msg=key)


def test_unbound_sp_ep1_hlo_eliminates_sequence_all_gather_and_a2a():
    """On ``ep=1, sp>1`` with ``sp_is_ep_bound=False``, compiled HLO emits no EP a2a or sequence all-gather."""
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    if jax.default_backend() == "cpu":
        pytest.skip("ragged_all_to_all comparison requires an accelerator")

    from jax.sharding import NamedSharding, PartitionSpec

    dims = (1, 1, 2, 1, 1, 2)
    x = jax.random.normal(jax.random.PRNGKey(11), (8, 12, 32), dtype=jnp.float32)

    def _compile_hlo(sp_bound: bool) -> str:
        block = _block(
            dims,
            fsdp_is_ep_bound=False,
            sp_is_ep_bound=sp_bound,
            fsdp_shard_weights=False,
            use_init_sharding=True,
        )
        graphdef, state = spx.export(block)
        in_spec = PartitionSpec("fsdp", "sp", None)

        def _fwd(x_in, st):
            out, _ = spx.bind(graphdef, st)(x_in)
            return spx.with_sharding_constraint(out, in_spec, mesh=block.config.mesh)

        with block.config.mesh:
            jax_mesh = getattr(block.config.mesh, "jax_mesh", block.config.mesh)
            x_sharded = jax.device_put(x, NamedSharding(jax_mesh, in_spec))
            return jax.jit(_fwd).lower(x_sharded, state).compile().as_text()

    unbound_hlo = _compile_hlo(sp_bound=False)
    bound_hlo = _compile_hlo(sp_bound=True)

    assert "ragged-all-to-all" not in unbound_hlo
    assert "ragged-all-to-all" in bound_hlo
    # Full-sequence per-FSDP-shard activation shape [4, 12, 32] must never be all-gathered when sp is unbound.
    for line in unbound_hlo.splitlines():
        if "all-gather(" in line:
            assert "[4,12,32]" not in line and "[48,32]" not in line, f"unexpected sequence all-gather: {line}"


def test_unbound_sp_topk_router_hlo_has_zero_token_collectives():
    """On ``ep=1, sp>1`` with ``TopKRouter``, 3D router projection compiles with zero token collectives."""
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    if jax.default_backend() == "cpu":
        pytest.skip("HLO collective check requires an accelerator")

    from easydel.layers.moe._communication_utils import MoeFusedHooks
    from easydel.layers.moe._routing import TopKRouter
    from jax.sharding import NamedSharding, PartitionSpec

    block = _block(
        (1, 1, 2, 1, 1, 2),
        fsdp_is_ep_bound=False,
        sp_is_ep_bound=False,
        fsdp_shard_weights=False,
        use_init_sharding=True,
    )
    block.gate = TopKRouter(hidden_size=32, num_experts=8, dtype=jnp.float32, param_dtype=jnp.float32, rngs=spx.Rngs(0))
    block.moe_hooks = MoeFusedHooks(normalize_gate_logits=lambda logits: logits)
    graphdef, state = spx.export(block)
    in_spec = PartitionSpec("fsdp", "sp", None)

    def _fwd(x_in, st):
        out, _ = spx.bind(graphdef, st)(x_in)
        return spx.with_sharding_constraint(out, in_spec, mesh=block.config.mesh)

    with block.config.mesh:
        jax_mesh = getattr(block.config.mesh, "jax_mesh", block.config.mesh)
        x_sharded = jax.device_put(
            jax.random.normal(jax.random.PRNGKey(13), (8, 12, 32), dtype=jnp.float32),
            NamedSharding(jax_mesh, in_spec),
        )
        hlo = jax.jit(_fwd).lower(x_sharded, state).compile().as_text()

    for line in hlo.splitlines():
        assert not any(op in line for op in ("all-gather(", "all-reduce(", "all-to-all(", "ragged-all-to-all(")), (
            f"unexpected collective in TopKRouter unbound-SP HLO: {line}"
        )
